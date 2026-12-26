"""Transactional durable source inventory used by reconciliation workers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import NamedTuple, cast

import duckdb

from recall.core.models import NORMALIZATION_CHECKPOINT_BYTES_MAX
from recall.core.source_path import SourcePath
from recall.core.types import Source
from recall.db.mutations import execute_count
from recall.db.queries import _bound_identifiers
from recall.db.source_keywords import KEYWORD_OWNERS, KeywordMembership, keyword_membership

# A bounded typed JSON vector avoids per-value Python/DuckDB parameter binding.
# BIGINT retains nanosecond signatures exactly, including above float precision.
_OBSERVATION_TYPES = (
    ("source_key", "VARCHAR"),
    ("source_path", "VARCHAR"),
    ("source", "VARCHAR"),
    ("root_path", "VARCHAR"),
    ("dev", "BIGINT"),
    ("inode", "BIGINT"),
    ("ctime_ns", "BIGINT"),
    ("mtime_ns", "BIGINT"),
    ("size", "BIGINT"),
    ("sidecar_mtime_ns", "BIGINT"),
    ("sidecar_signature", "VARCHAR"),
    ("desired_generation", "BIGINT"),
    ("first_pending_at", "DOUBLE"),
    ("observed_at", "DOUBLE"),
)
_OBSERVATION_COLUMNS = tuple(name for name, _ in _OBSERVATION_TYPES)
_OBSERVATION_SHAPE = json.dumps([dict(_OBSERVATION_TYPES)])

# One projection for every SourceFile read; `_file` positions follow this order.
_SOURCE_FILE_COLUMNS = (
    "source_path, source, root_path, desired_generation, committed_generation, "
    "first_pending_at, retry_count, next_retry_at, last_serviced_seq, missing, "
    "committed_offset, committed_prefix_sha256, content_epoch, last_error, "
    "CAST(diagnostics AS VARCHAR), dev, inode, ctime_ns, mtime_ns, size, "
    "sidecar_mtime_ns, sidecar_signature, normalization_checkpoint, session_id"
)
_SOURCE_FILE_COLUMNS_SLIM = (
    "source_path, source, root_path, desired_generation, committed_generation, "
    "first_pending_at, retry_count, next_retry_at, last_serviced_seq, missing, "
    "committed_offset, committed_prefix_sha256, content_epoch, last_error, "
    "NULL, dev, inode, ctime_ns, mtime_ns, size, "
    "sidecar_mtime_ns, sidecar_signature, NULL, session_id, "
    "normalization_checkpoint IS NOT NULL"
)

# A source owed reconciliation now. Lane reads and claims share this text, so a
# source a lane offers is exactly a source `claimable` can return.
_PENDING = (
    "(desired_generation > committed_generation OR committed_offset < size"
    " OR last_error IS NOT NULL) AND missing = FALSE"
)
_PENDING_NOW = f"{_PENDING} AND next_retry_at <= ?"

# Sentinel retry deadline for sources parked until bytes or parser revision change.
PARKED_RETRY_AT = 1e308
_PARKED_RETRY_FLOOR = 1e300

# Actively parked unsupported rows (not missing, not reopened for retry).
SOURCE_PARKED_UNSUPPORTED = (
    f"NOT missing AND last_error = 'unsupported' AND next_retry_at >= {_PARKED_RETRY_FLOOR}"
)

# Null-safe predicate for deterministic capture-limit parks (REQ-PARSE-035).
# Narrowly scoped so legacy unsupported_record parks with unacknowledged bytes
# still keep pending/raw_indexing_ready truthful per REQ-RECON-029.
SOURCE_PARKED_UNSUPPORTED_LIMIT = (
    f"{SOURCE_PARKED_UNSUPPORTED}"
    " AND COALESCE(json_extract_string(diagnostics, '$.records[0].kind'), '') "
    "= 'unsupported_limit'"
)

# Nothing observed is left to commit. `first_pending_at` is NULL then, unless the
# source failed: it dates the wait that status reports, not the last service.
_CAUGHT_UP = "desired_generation = committed_generation AND committed_offset = size"

# Coverage and inventory share the committed-boundary definition. Unsupported
# records limit what the parser understood, not whether it published these bytes.
SOURCE_CURRENT = (
    "NOT missing AND committed_generation > 0"
    f" AND {_CAUGHT_UP}"
    " AND (last_error IS NULL OR last_error = 'unsupported')"
)


class HeldTranscript(NamedTuple):
    """One present transcript as the catalog last observed it."""

    source: str
    path: str
    root: str
    dev: int | None
    inode: int | None
    ctime_ns: int
    mtime_ns: int
    size: int
    sidecar_signature: str


# In the order of `HeldTranscript`'s fields.
HELD_COLUMNS = (
    "source, source_path, root_path, dev, inode, ctime_ns, mtime_ns, size, sidecar_signature"
)


@dataclass(frozen=True)
class SourceSignature:
    dev: int | None
    inode: int | None
    ctime_ns: int
    mtime_ns: int
    size: int
    sidecar_mtime_ns: int = 0
    sidecar_signature: str = ""


# `SourceSignature` fields, named as their `source_files` columns, whose change
# means new content to read. See `content_identity`.
_CONTENT_FIELDS = ("inode", "ctime_ns", "mtime_ns", "size", "sidecar_mtime_ns", "sidecar_signature")
assert set(_CONTENT_FIELDS) < {field.name for field in fields(SourceSignature)}


@dataclass(frozen=True)
class SourceFile:
    source_path: str
    source: str
    root_path: str
    desired_generation: int
    committed_generation: int
    first_pending_at: float | None
    retry_count: int
    next_retry_at: float
    last_serviced_seq: int
    missing: bool
    committed_offset: int = 0
    committed_prefix_sha256: str | None = None
    # The encoded resume proof for `committed_offset`, or None when none exists.
    # `prepare_raw_sources` runs without a connection, so the resume decision can
    # only see what this carries (REQ-INDEX-025).
    normalization_checkpoint: str | None = None
    content_epoch: int = 0
    last_error: str | None = None
    diagnostics: str | None = None
    signature: SourceSignature | None = None
    session_id: str | None = None
    has_checkpoint: bool = False

    @property
    def current(self) -> bool:
        return (
            not self.missing
            and self.last_error in (None, "unsupported")
            and self.committed_generation > 0
            and self.desired_generation == self.committed_generation
            and self.signature is not None
            and self.committed_offset == self.signature.size
        )


@dataclass(frozen=True)
class SourceProgress:
    """Narrow catalog facts needed to await a captured generation."""

    source: str
    source_path: str
    desired_generation: int
    committed_generation: int
    last_serviced_seq: int
    last_error: str | None
    next_retry_at: float
    current: bool
    capture_limit_parked: bool


@dataclass(frozen=True)
class PresentSource:
    """What one catalogued source under a walked root holds right now."""

    identity: tuple[object, ...]
    current: bool
    capture_limit_parked: bool
    keywords: KeywordMembership


@dataclass(frozen=True)
class RootCensus:
    entries: Mapping[str, PresentSource]
    unattributed_keywords: bool


@dataclass(frozen=True)
class RootScan:
    """The durable record of a root's latest scan."""

    generation: int
    complete: bool
    started_at: float


@dataclass(frozen=True)
class DueWork:
    """What the raw scheduler could be offered, now and later."""

    ready: bool
    # When the next source outside `ready` comes due (epoch seconds).
    next_at: float | None


@dataclass(frozen=True)
class ScheduleLanes:
    """All three scheduling lanes and the earliest retry deadline from one catalog scan."""

    active: list[PendingSource]
    recent: list[PendingSource]
    oldest: list[PendingSource]
    next_retry_at: float | None
    claimed_by_key: dict[str, SourceFile] = field(default_factory=dict)


@dataclass(frozen=True)
class PendingSource:
    """A pending source's place in a scheduling lane: its identity and active eligibility.

    Lanes are read by scanning the catalog, and a scan that projects a whole
    `SourceFile` reads every present row's resume proof (up to 64 KiB each)
    before the pending predicate discards it. On an aged catalog that made one
    selection cost hundreds of milliseconds of writer time while selecting
    nothing. A `SourceFile` comes only from a keyed read (`claimable`, `get`).
    """

    source: str
    source_path: str
    is_active: bool = False

    @property
    def key(self) -> str:
        return source_key(self.source, self.source_path)


_CURSOR_V2_PREFIX = "v2:"
_CURSOR_B64_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class CatalogCursor:
    """The position after one catalogued source, in `source_key` order.

    Wire tokens emit printable ASCII (`v2:<urlsafe-b64-no-pad>` over the internal
    `<source>\\x1f<source_path>` key) so JSON output contains no control characters.
    Legacy `<source>\\x1f<source_path>` tokens remain accepted on input. A string
    becomes a position only through `SourceCatalog.issued_cursor`: a malformed,
    non-canonical, or absent-row token is rejected before paging.
    """

    source: Source
    source_path: str

    @classmethod
    def parse(cls, token: str) -> CatalogCursor:
        if token.startswith(_CURSOR_V2_PREFIX):
            encoded = token[len(_CURSOR_V2_PREFIX) :]
            if not encoded or _CURSOR_B64_RE.fullmatch(encoded) is None:
                raise ValueError(
                    "malformed source page cursor; pass next_cursor exactly as it was returned"
                )
            padded = encoded + ("=" * ((4 - (len(encoded) % 4)) % 4))
            try:
                raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
                decoded = raw_bytes.decode("utf-8")
            except (binascii.Error, UnicodeDecodeError, ValueError) as err:
                raise ValueError(
                    "malformed source page cursor; pass next_cursor exactly as it was returned"
                ) from err
            canonical = _CURSOR_V2_PREFIX + base64.urlsafe_b64encode(raw_bytes).decode(
                "ascii"
            ).rstrip("=")
            if canonical != token:
                raise ValueError(
                    "malformed source page cursor; pass next_cursor exactly as it was returned"
                )
            source, separator, source_path = decoded.partition("\x1f")
        else:
            source, separator, source_path = token.partition("\x1f")
        if not separator or not source_path:
            raise ValueError(
                "malformed source page cursor; pass next_cursor exactly as it was returned"
            )
        try:
            return cls(Source(source), source_path)
        except ValueError as err:
            raise ValueError(f"source page cursor names an unknown source: {source!r}") from err

    @property
    def db_key(self) -> str:
        return source_key(self.source, self.source_path)

    @property
    def token(self) -> str:
        encoded = base64.urlsafe_b64encode(self.db_key.encode("utf-8")).decode("ascii").rstrip("=")
        return f"{_CURSOR_V2_PREFIX}{encoded}"


@dataclass(frozen=True)
class CatalogPage:
    rows: tuple[SourceFile, ...]
    next_cursor: CatalogCursor | None


def prefix_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_key(source: str, source_path: str) -> str:
    return f"{source}\x1f{source_path}"


def content_identity(signature: SourceSignature) -> tuple[object, ...]:
    """The transcript and sidecar facts whose change means new content to read.

    The device number is absent: macOS can renumber a volume across a reboot or
    remount without touching a byte, and treating that as a change re-reads the
    whole catalog. The inode, timestamps and size still witness a replacement.
    The parser revision is deliberately absent too: a parser build change
    re-parses supported content only when its own bytes change next, never the
    whole corpus. Unsupported parks separately become retryable when their
    parser changes. Rebuilding history is a versioned index migration
    (`REQ-RECON-010`).
    """
    return tuple(getattr(signature, field) for field in _CONTENT_FIELDS)


def observation_identity(signature: SourceSignature) -> tuple[object, ...]:
    """Every stored observation fact, in `source_files` column order.

    A difference here means the catalog row needs a write; only a difference in
    `content_identity` makes the source pending.
    """
    return (signature.dev, *content_identity(signature))


_LAST_SERVICED_SEQ = "SELECT COALESCE(MAX(last_serviced_seq), 0) FROM source_files"

# Up to this many known sources are updated by key, one statement each. On a
# 10,000-row catalog with four DuckDB threads one costs 0.9 ms of process CPU
# against 2.6 ms for the merge; past five sources the merge is cheaper.
_KEYED_OBSERVATIONS_MAX = 4


def _identity_assignments(observed: Callable[[str], str]) -> str:
    """Store where a source was seen, leaving what is pending alone."""
    return f"""root_path = {observed("root_path")}, dev = {observed("dev")},
        missing = FALSE, observed_at = {observed("observed_at")}"""


def _content_assignments(observed: Callable[[str], str], *, first_pending_seq: str) -> str:
    """Store new content facts and make the source pending, keeping its first pending age."""
    facts = ", ".join(f"{column} = {observed(column)}" for column in _CONTENT_FIELDS)
    return f"""{_identity_assignments(observed)}, {facts},
        desired_generation = source_files.desired_generation + 1,
        first_pending_at = COALESCE(
            source_files.first_pending_at, {observed("first_pending_at")}),
        first_pending_seq = CASE WHEN source_files.first_pending_at IS NULL
            THEN {first_pending_seq} ELSE source_files.first_pending_seq END,
        next_retry_at = 0"""


def _lane_scope(
    eligible_roots: tuple[tuple[str, str], ...] | None,
    requested_paths: tuple[SourcePath, ...],
    excluded_keys: tuple[str, ...],
) -> tuple[str, list[str]]:
    """The condition, and its arguments, on every row a scheduling lane may offer."""
    scope = ""
    scope_args: list[str] = []
    if eligible_roots is not None:
        clauses = ["(source = ? AND root_path = ?)" for _ in eligible_roots]
        scope_args = [value for pair in eligible_roots for value in pair]
        if requested_paths:
            clauses.append("source_key IN (" + ", ".join("?" for _ in requested_paths) + ")")
            scope_args.extend(source_key(key.source, key.path) for key in requested_paths)
        scope = " AND (" + (" OR ".join(clauses) or "FALSE") + ")"
    if excluded_keys:
        scope += " AND source_key NOT IN (" + ", ".join("?" for _ in excluded_keys) + ")"
        scope_args.extend(excluded_keys)
    return scope, scope_args


class SourceCatalog:
    """Catalog mutations; callers own the transaction around content + ack."""

    def __init__(self, conn: duckdb.DuckDBPyConnection, *, clock: Callable[[], float]) -> None:
        self._conn = conn
        self._clock = clock

    def observe(
        self, source: str, root_path: str, source_path: str, signature: SourceSignature
    ) -> int:
        self.observe_batch([(source, root_path, source_path, signature)])
        row = self._conn.execute(
            "SELECT desired_generation FROM source_files WHERE source_key = ?",
            [source_key(source, source_path)],
        ).fetchone()
        assert row is not None
        return int(row[0])

    def notification_sources(
        self, observations: Sequence[tuple[str, str, str, SourceSignature]]
    ) -> list[tuple[str, str, str, SourceSignature]]:
        """Catalogued paths retain source identity; uncatalogued paths admit every claimant."""
        paths = sorted({path for _, _, path, _ in observations})
        if not paths:
            return []
        assert len(paths) <= 256
        rows = self._conn.execute(
            "SELECT source_path, source FROM source_files WHERE source_path IN (SELECT unnest(?))",
            [paths],
        ).fetchall()
        known: dict[str, set[str]] = {}
        for path, source in rows:
            known.setdefault(str(path), set()).add(str(source))
        return [item for item in observations if item[2] not in known or item[0] in known[item[2]]]

    def observe_batch(
        self,
        observations: Sequence[tuple[str, str, str, SourceSignature]],
    ) -> tuple[str, ...]:
        """Persist at most 256 observations; return existing paths whose content changed.

        The generation, retry and pending-age rules are shared by notifications
        and inventory. Existing ownership is preserved until `reassign_roots`.
        Only new, changed, renumbered or returning sources are written: every
        root is walked on a timer, and re-observing an unchanged source must
        cost a read, not a row rewrite. A renumbered device is stored without
        making the source pending.
        """
        if not 1 <= len(observations) <= 256:
            raise ValueError("observation batch must contain 1..256 paths")
        keys = [source_key(source, path) for source, _, path, _ in observations]
        if len(set(keys)) != len(keys):
            # Aliases can resolve to one path. Preserve sequential observations
            # of that identity instead of letting an upsert discard a change.
            changed: set[str] = set()
            for observation in observations:
                changed.update(self.observe_batch([observation]))
            return tuple(sorted(changed))
        placeholders = ", ".join("?" for _ in keys)
        persisted = {
            str(row[0]): row[1:]
            for row in self._conn.execute(
                f"""SELECT source_key, root_path, missing, dev, inode,
                           ctime_ns, mtime_ns, size, sidecar_mtime_ns, sidecar_signature
                    FROM source_files WHERE source_key IN ({placeholders})""",
                keys,
            ).fetchall()
        }
        writes: list[tuple[str, str, str, SourceSignature]] = []
        changed_keys: set[str] = set()
        changed_paths: list[str] = []
        for key, observation in zip(keys, observations, strict=True):
            _source, _root, path, signature = observation
            row = persisted.get(key)
            if row is None:
                writes.append(observation)
                continue
            root_path, missing, dev, *content = row
            # Observations admit content; only complete inventory transfers ownership.
            observation = (_source, str(root_path), path, signature)
            content_changed = tuple(content) != content_identity(signature)
            if content_changed:
                changed_paths.append(path)
                changed_keys.add(key)
            if content_changed or missing or dev != signature.dev:
                writes.append(observation)
        if not writes:
            return ()
        if all(source_key(item[0], item[2]) in persisted for item in writes) and (
            len(writes) <= _KEYED_OBSERVATIONS_MAX
        ):
            # Observations are independent and re-observing is harmless, so
            # these need no shared transaction.
            for observation in writes:
                self._update_observation(
                    observation,
                    content_changed=source_key(observation[0], observation[2]) in changed_keys,
                )
        else:
            self._merge_observations(writes)
        return tuple(sorted(changed_paths))

    def _update_observation(
        self, observation: tuple[str, str, str, SourceSignature], *, content_changed: bool
    ) -> None:
        source, root, path, signature = observation
        values: dict[str, object] = {
            "source_key": source_key(source, path),
            "root_path": root,
            "dev": signature.dev,
            "observed_at": self._clock(),
        }
        if content_changed:
            values["first_pending_at"] = values["observed_at"]
            values |= {column: getattr(signature, column) for column in _CONTENT_FIELDS}
            assignments = _content_assignments(
                lambda column: f"${column}", first_pending_seq=f"({_LAST_SERVICED_SEQ})"
            )
        else:
            assignments = _identity_assignments(lambda column: f"${column}")
        self._conn.execute(
            f"UPDATE source_files SET {assignments} WHERE source_key = $source_key", values
        )

    def _merge_observations(
        self, observations: Sequence[tuple[str, str, str, SourceSignature]]
    ) -> None:
        now = self._clock()
        records: list[dict[str, object]] = []
        for source, root, path, signature in observations:
            values = (
                source_key(source, path),
                path,
                source,
                root,
                signature.dev,
                signature.inode,
                signature.ctime_ns,
                signature.mtime_ns,
                signature.size,
                signature.sidecar_mtime_ns,
                signature.sidecar_signature,
                1,
                now,
                now,
            )
            records.append(dict(zip(_OBSERVATION_COLUMNS, values, strict=True)))
        columns = ", ".join(_OBSERVATION_COLUMNS)
        selection = ", ".join(f"observation.{column}" for column in _OBSERVATION_COLUMNS)
        changed = " OR ".join(
            f"source_files.{column} IS DISTINCT FROM excluded.{column}"
            for column in _CONTENT_FIELDS
        )
        # Naming an indexed column in UPDATE rewrites the row on DuckDB 1.5.5.
        # Separate MERGE arms keep a returning or re-rooted source off the indexes
        # while preserving one atomic statement for mixed existing/new sources.
        inserted = ", ".join(f"excluded.{column}" for column in _OBSERVATION_COLUMNS)
        content_assignments = _content_assignments(
            lambda column: f"excluded.{column}", first_pending_seq="excluded.first_pending_seq"
        )
        identity_assignments = _identity_assignments(lambda column: f"excluded.{column}")
        self._conn.execute(
            f"""WITH incoming AS (
                SELECT unnest(json_transform_strict(?, '{_OBSERVATION_SHAPE}')) AS observation
            )
            MERGE INTO source_files USING (
                SELECT {selection},
                    ({_LAST_SERVICED_SEQ}) AS first_pending_seq
                FROM incoming
            ) AS excluded ON source_files.source_key = excluded.source_key
            WHEN MATCHED AND ({changed}) THEN UPDATE SET {content_assignments}
            WHEN MATCHED THEN UPDATE SET {identity_assignments}
            WHEN NOT MATCHED THEN INSERT ({columns}, first_pending_seq)
                VALUES ({inserted}, excluded.first_pending_seq)
            """,
            [json.dumps(records, separators=(",", ":"))],
        )

    def bind_session(self, source: str, source_path: str, session_id: str) -> None:
        """Attach the source to the session committed by an ingestion transaction."""
        key = source_key(source, source_path)
        row = self._conn.execute(
            "SELECT session_id FROM source_files WHERE source_key = ?", [key]
        ).fetchone()
        if row is not None and row[0] != session_id:
            self._conn.execute(
                "UPDATE source_files SET session_id = ? WHERE source_key = ?",
                [session_id, key],
            )

    def get(
        self, source: str, source_path: str, *, include_payload: bool = True
    ) -> SourceFile | None:
        columns = _SOURCE_FILE_COLUMNS if include_payload else _SOURCE_FILE_COLUMNS_SLIM
        row = self._conn.execute(
            f"""SELECT {columns}
               FROM source_files WHERE source_key = ?""",
            [source_key(source, source_path)],
        ).fetchone()
        return self._file(row) if row is not None else None

    def outcome(self, source: str, source_path: str) -> tuple[int, str | None] | None:
        """Read committed generation and error for one source without wide columns."""
        row = self._conn.execute(
            "SELECT committed_generation, last_error FROM source_files WHERE source_key = ?",
            [source_key(source, source_path)],
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), (str(row[1]) if row[1] is not None else None)

    def progress(self, keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], SourceProgress]:
        """Read at most 256 exact identities without their normalization payloads."""
        if not 1 <= len(keys) <= 256:
            raise ValueError("progress batch must contain 1..256 sources")
        rows = self._conn.execute(
            f"""SELECT source, source_path, desired_generation, committed_generation,
                       last_serviced_seq, last_error, next_retry_at, ({SOURCE_CURRENT}),
                       ({SOURCE_PARKED_UNSUPPORTED_LIMIT})
                FROM source_files WHERE source_key IN (SELECT UNNEST(?))""",
            [[source_key(source, path) for source, path in keys]],
        ).fetchall()
        return {(row[0], row[1]): SourceProgress(*row) for row in rows}

    def acknowledge(
        self,
        source: str,
        source_path: str,
        generation: int,
        offset: int,
        prefix: str,
        *,
        semantic_rewrite: bool = False,
        checkpoint: str | None = None,
        full_parse: bool = True,
        current: SourceFile | None = None,
        observed: tuple[str, SourceSignature] | None = None,
        acknowledge_observed: bool = False,
    ) -> bool:
        """Commit the prefix this generation reconciled, with its resume proof.

        `checkpoint` is the encoded envelope describing exactly `offset`, and it
        moves in this statement or not at all. Omitting it clears any stored
        proof: an adapter that declined to resume must not leave one pointing at
        an older offset beside the newer committed one (REQ-INDEX-025).

        A suffix may replace a proof only while the catalog still carries one.
        An explicit reparse clears it to revoke suffix authorization; a suffix
        already in flight must not silently restore it. A full parse needs no
        prior proof and may always stamp the boundary it just established.
        """
        if offset < 0 or len(prefix) != 64:
            raise ValueError("acknowledgment requires a complete non-negative offset and SHA-256")
        if checkpoint is not None and len(checkpoint) > NORMALIZATION_CHECKPOINT_BYTES_MAX:
            raise ValueError("acknowledgment checkpoint exceeds the durable size bound")
        key = source_key(source, source_path)
        if current is not None and current.signature is not None:
            desired_gen = current.desired_generation
            committed_gen = current.committed_generation
            committed_off = current.committed_offset
            last_error = current.last_error
            size = current.signature.size
            first_pending_at = current.first_pending_at
            has_checkpoint = current.has_checkpoint
            current_sig = current.signature
        else:
            row = self._conn.execute(
                """SELECT desired_generation, committed_generation, committed_offset, last_error,
                          size, first_pending_at, normalization_checkpoint IS NOT NULL
                   FROM source_files WHERE source_key = ?""",
                [key],
            ).fetchone()
            if row is None:
                return False
            (
                desired_gen,
                committed_gen,
                committed_off,
                last_error,
                size,
                first_pending_at,
                has_checkpoint,
            ) = row
            current_sig = None

        obs_root: str | None = None
        obs_sig: SourceSignature | None = None
        if observed is not None:
            obs_root, obs_sig = observed
            content_changed = current_sig is None or content_identity(
                current_sig
            ) != content_identity(obs_sig)
            if content_changed:
                desired_gen += 1
                if acknowledge_observed:
                    generation = desired_gen
            size = obs_sig.size

        if not (
            desired_gen >= generation
            and committed_gen <= generation
            and (committed_gen < generation or committed_off < offset or last_error is not None)
        ):
            return False
        stored_checkpoint = checkpoint if (full_parse or has_checkpoint) else None
        now = self._clock()
        next_pending_at = (
            None
            if desired_gen == generation and size == offset
            else (first_pending_at if first_pending_at is not None else now)
        )
        if obs_sig is not None and obs_root is not None:
            count = execute_count(
                self._conn,
                """UPDATE source_files SET
                       root_path = ?, dev = ?, inode = ?, ctime_ns = ?,
                       mtime_ns = ?, size = ?, sidecar_mtime_ns = ?,
                       sidecar_signature = ?, missing = FALSE,
                       observed_at = ?, desired_generation = ?,
                       committed_generation = ?, committed_offset = ?,
                       committed_prefix_sha256 = ?, normalization_checkpoint = ?,
                       retry_count = 0, next_retry_at = 0,
                       last_error = NULL, diagnostics = NULL,
                       content_epoch = content_epoch + ?,
                       last_serviced_seq = (SELECT COALESCE(MAX(last_serviced_seq), 0) + 1
                                            FROM source_files),
                       first_pending_at = ?
                   WHERE source_key = ?
                """,
                [
                    obs_root,
                    obs_sig.dev,
                    obs_sig.inode,
                    obs_sig.ctime_ns,
                    obs_sig.mtime_ns,
                    obs_sig.size,
                    obs_sig.sidecar_mtime_ns,
                    obs_sig.sidecar_signature,
                    now,
                    desired_gen,
                    generation,
                    offset,
                    prefix,
                    stored_checkpoint,
                    1 if semantic_rewrite else 0,
                    next_pending_at,
                    key,
                ],
            )
        else:
            count = execute_count(
                self._conn,
                """UPDATE source_files SET committed_generation = ?, committed_offset = ?,
                       committed_prefix_sha256 = ?, normalization_checkpoint = ?,
                       retry_count = 0, next_retry_at = 0,
                       last_error = NULL, diagnostics = NULL,
                       content_epoch = content_epoch + ?,
                       last_serviced_seq = (SELECT COALESCE(MAX(last_serviced_seq), 0) + 1
                                            FROM source_files),
                       first_pending_at = ?
                   WHERE source_key = ?
                """,
                [
                    generation,
                    offset,
                    prefix,
                    stored_checkpoint,
                    1 if semantic_rewrite else 0,
                    next_pending_at,
                    key,
                ],
            )
        assert count == 1
        return True

    def fail(
        self,
        source: str,
        source_path: str,
        error: str,
        diagnostics: dict[str, object] | None = None,
        *,
        present: bool = False,
    ) -> None:
        """Record a retryable failure; `present` also clears absence for a source that exists."""
        row = self._conn.execute(
            "SELECT retry_count FROM source_files WHERE source_key = ?",
            [source_key(source, source_path)],
        ).fetchone()
        if row is None:
            raise KeyError(source_path)
        retries = min(int(row[0]) + 1, 8)
        delay = min(300.0, float(2**retries))
        self._conn.execute(
            """UPDATE source_files SET retry_count = ?, next_retry_at = ?,
                   last_error = ?, diagnostics = ?,
                   first_pending_at = COALESCE(first_pending_at, ?),
                   missing = missing AND NOT ?,
                   last_serviced_seq = (SELECT COALESCE(MAX(last_serviced_seq), 0) + 1
                                        FROM source_files)
               WHERE source_key = ?""",
            [
                retries,
                self._clock() + delay,
                error,
                json.dumps(diagnostics or {}),
                self._clock(),
                present,
                source_key(source, source_path),
            ],
        )

    def defer_unsupported(
        self,
        source: str,
        source_path: str,
        diagnostics: dict[str, object],
        *,
        parser_revision: str,
        expected_generation: int,
    ) -> bool:
        """Keep unsupported content visible until its source/parser changes or an explicit retry."""
        assert parser_revision
        return self.defer_until_changed(
            source,
            source_path,
            "unsupported",
            {**diagnostics, "parser_revision": parser_revision},
            expected_generation=expected_generation,
        )

    def defer_until_changed(
        self,
        source: str,
        source_path: str,
        error: str,
        diagnostics: dict[str, object],
        *,
        expected_generation: int,
    ) -> bool:
        """A stable incomplete/unsupported input needs changed bytes/parser or an explicit retry.

        `expected_generation` is the newest generation whose bytes the caller read.
        Nothing offers a parked source again until its bytes change, so a source
        that has already moved past that generation stays pending instead, and
        this returns False.
        """
        key = source_key(source, source_path)
        count = execute_count(
            self._conn,
            f"""UPDATE source_files SET last_error = ?, diagnostics = ?,
                   retry_count = 0,
                   first_pending_at = CASE WHEN {_CAUGHT_UP} THEN NULL
                                           ELSE COALESCE(first_pending_at, ?) END,
                   next_retry_at = ?,
                   last_serviced_seq = (SELECT COALESCE(MAX(last_serviced_seq), 0) + 1
                                        FROM source_files)
               WHERE source_key = ? AND desired_generation = ?""",
            [
                error,
                json.dumps(diagnostics),
                self._clock(),
                PARKED_RETRY_AT,
                key,
                expected_generation,
            ],
        )
        if count == 0 and self.get(source, source_path) is None:
            raise KeyError(key)
        return count > 0

    def force_reconcile(self, source: str, source_path: str) -> None:
        """Record an explicit full reparse as a new desired generation."""
        self.force_reconcile_batch([(source, source_path)])

    def force_reconcile_batch(self, requests: Sequence[tuple[str, str]]) -> None:
        """Record 1..256 distinct reparse requests in the caller's transaction.

        A batch shares one pending timestamp. Existing pending age and service
        order survive; missing or repeated identities reject before any write.

        The resume proof is cleared here, and this is the one statement besides
        the acknowledgement allowed to touch it (REQ-INDEX-025). A reparse
        raises the same desired generation an ordinary append raises, so
        without the clear a turn that no longer holds the request answers the
        rebuild with a suffix and acknowledges it. Clearing only ever costs a
        full parse the caller already asked for. The committed offset and
        digest stay put: a later turn still needs them to tell an append from
        a rewrite.
        """
        if not 1 <= len(requests) <= 256:
            raise ValueError("reparse batch must contain 1..256 paths")
        keys = [source_key(source, path) for source, path in requests]
        if len(set(keys)) != len(keys):
            raise ValueError("reparse batch must contain distinct source paths")
        with _bound_identifiers(self._conn, keys):
            existing = {
                row[0]
                for row in self._conn.execute(
                    "SELECT source_key FROM source_files "
                    "WHERE source_key IN (SELECT id FROM _recall_bound_ids)"
                ).fetchall()
            }
            missing = next((key for key in keys if key not in existing), None)
            if missing is not None:
                raise KeyError(missing)
            count = execute_count(
                self._conn,
                """UPDATE source_files SET desired_generation = desired_generation + 1,
                       normalization_checkpoint = NULL,
                       first_pending_seq = CASE WHEN first_pending_at IS NULL
                           THEN (SELECT COALESCE(MAX(last_serviced_seq), 0) FROM source_files)
                           ELSE first_pending_seq END,
                       first_pending_at = COALESCE(first_pending_at, ?), next_retry_at = 0
                   WHERE source_key IN (SELECT id FROM _recall_bound_ids)""",
                [self._clock()],
            )
            assert count == len(keys), "catalog changed outside its transaction owner"

    def retry_now(self, source: str, source_path: str) -> None:
        self.retry_now_batch([(source, source_path)])

    def retry_now_batch(self, keys: Sequence[tuple[str, str]]) -> None:
        if not 1 <= len(keys) <= 256 or len(set(keys)) != len(keys):
            raise ValueError("retry batch must contain 1..256 distinct sources")
        count = execute_count(
            self._conn,
            "UPDATE source_files SET next_retry_at = 0 WHERE source_key IN (SELECT UNNEST(?))",
            [[source_key(source, path) for source, path in keys]],
        )
        if count != len(keys):
            raise KeyError("source missing from retry batch")

    def present_count(self, source: str, root_path: str | None) -> int:
        row = self._conn.execute(
            """SELECT COUNT(*) FROM source_files
               WHERE source = ? AND (? IS NULL OR root_path = ?) AND missing = FALSE""",
            [source, root_path, root_path],
        ).fetchone()
        assert row is not None
        return int(row[0])

    def root_census(
        self, source: str, root_path: str, *, respect_capture_limit_parks: bool = False
    ) -> RootCensus:
        """Read identity, currency, parks and keyword obligations once per walked root."""
        rows = self._conn.execute(
            f"""WITH {KEYWORD_OWNERS}
            SELECT sf.source_path, sf.dev, sf.inode, sf.ctime_ns, sf.mtime_ns, sf.size,
                   sf.sidecar_mtime_ns, sf.sidecar_signature,
                   ({SOURCE_CURRENT}) AS current,
                   s.id IS NOT NULL AS bound,
                   EXISTS(SELECT 1 FROM keyword_owners k WHERE k.session_id=s.id) AS pending,
                   unattributed.unknown,
                   ({SOURCE_PARKED_UNSUPPORTED_LIMIT}) AS capture_limit_parked
            FROM source_files sf
            LEFT JOIN sessions s ON s.id=sf.session_id
            RIGHT JOIN unattributed ON sf.source=? AND sf.root_path=? AND NOT sf.missing""",
            [source, root_path],
        ).fetchall()
        assert rows, "root census lost its global keyword obligation"
        entries = {
            str(row[0]): PresentSource(
                identity=tuple(row[1:8]),
                current=bool(row[8]),
                capture_limit_parked=bool(row[12]),
                keywords=keyword_membership(
                    SourcePath(source, str(row[0])),
                    bound=bool(row[9]),
                    pending=bool(row[10]),
                    unknown=bool(row[11]),
                    requires_session=not (respect_capture_limit_parks and row[12]),
                ),
            )
            for row in rows
            if row[0] is not None
        }
        return RootCensus(MappingProxyType(entries), bool(rows[0][11]))

    def present_page(
        self, source: str, root_path: str | None, *, after_key: str | None, limit: int = 256
    ) -> list[tuple[str, str]]:
        """Return `(source_key, source_path)` of present sources after `after_key`."""
        if not 1 <= limit <= 256:
            raise ValueError("limit must be between 1 and 256")
        rows = self._conn.execute(
            """SELECT source_key, source_path FROM source_files
               WHERE source = ? AND (? IS NULL OR root_path = ?) AND missing = FALSE
                 AND source_key > COALESCE(?, '')
               ORDER BY source_key LIMIT ?""",
            [source, root_path, root_path, after_key, limit],
        ).fetchall()
        return [(str(key), str(path)) for key, path in rows]

    def present_scope_page(
        self, source: str, root_path: str | None, *, after_key: str | None, limit: int = 256
    ) -> list[tuple[str, str, str]]:
        """Page source membership, including former configured owners."""
        if not 1 <= limit <= 256:
            raise ValueError("limit must be between 1 and 256")
        rows = self._conn.execute(
            """SELECT source_key, source_path, root_path FROM source_files
               WHERE source = ? AND (? IS NULL OR root_path = ?) AND missing = FALSE
                 AND source_key > COALESCE(?, '')
               ORDER BY source_key LIMIT ?""",
            [source, root_path, root_path, after_key, limit],
        ).fetchall()
        return [(str(key), str(path), str(root)) for key, path, root in rows]

    def reassign_roots(self, assignments: Sequence[tuple[str, str]]) -> None:
        """Transfer bounded discovery ownership without touching content or generations."""
        if not 1 <= len(assignments) <= 256:
            raise ValueError("ownership batch must contain 1..256 sources")
        self._conn.execute(
            """UPDATE source_files SET root_path = incoming.root, observed_at = $observed_at
               FROM (SELECT unnest($keys) AS key, unnest($roots) AS root) AS incoming
               WHERE source_key = incoming.key AND root_path != incoming.root""",
            {
                "observed_at": self._clock(),
                "keys": [key for key, _ in assignments],
                "roots": [root for _, root in assignments],
            },
        )

    def mark_missing(self, keys: Sequence[str]) -> None:
        if not 1 <= len(keys) <= 256:
            raise ValueError("missing batch must contain 1..256 sources")
        placeholders = ", ".join("?" for _ in keys)
        self._conn.execute(
            f"UPDATE source_files SET missing = TRUE WHERE source_key IN ({placeholders})",
            list(keys),
        )

    def root_identities(self, source: str, root_path: str) -> dict[str, tuple[object, ...]]:
        """Read observation identities for one walked root without joining sessions."""
        rows = self._conn.execute(
            """SELECT source_path, dev, inode, ctime_ns, mtime_ns, size,
                      sidecar_mtime_ns, sidecar_signature
               FROM source_files
               WHERE source = ? AND root_path = ? AND NOT missing""",
            [source, root_path],
        ).fetchall()
        return {str(row[0]): tuple(row[1:8]) for row in rows}

    def present_paths(self, source: str) -> list[tuple[str, str]]:
        """Every present `(source_path, root_path)` for one source."""
        rows = self._conn.execute(
            "SELECT source_path, root_path FROM source_files WHERE source = ? AND NOT missing",
            [source],
        ).fetchall()
        return [(str(path), str(root)) for path, root in rows]

    def present_transcripts(
        self, *, source: str | None = None
    ) -> dict[str, dict[str, HeldTranscript]]:
        """Every present transcript under any root, by source and path."""
        held: dict[str, dict[str, HeldTranscript]] = {}
        if source is None:
            rows = self._conn.execute(
                f"SELECT {HELD_COLUMNS} FROM source_files WHERE NOT missing"
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT {HELD_COLUMNS} FROM source_files WHERE source = ? AND NOT missing",
                [source],
            ).fetchall()
        for row in rows:
            item = HeldTranscript._make(row)
            held.setdefault(item.source, {})[item.path] = item
        return held

    def root_scans(self) -> dict[tuple[str, str], RootScan]:
        """The latest durable scan of each `(source, root)` that ever began one."""
        rows = self._conn.execute(
            """SELECT source, root_path, scan_generation, scan_complete, scan_started_at
               FROM reconciliation_roots WHERE scan_started_at IS NOT NULL"""
        ).fetchall()
        return {
            (str(row[0]), str(row[1])): RootScan(int(row[2]), bool(row[3]), float(row[4]))
            for row in rows
        }

    def start_scan(self, source: str, root_path: str, started_at: float) -> int:
        """Own one transaction so the returned generation belongs to this scan."""
        self._conn.execute("BEGIN")
        try:
            # Avoid UPDATE ... RETURNING: DuckDB 1.5.5 turns RETURNING updates into
            # delete+insert, replacing rowid and accumulating dead rows.
            updated = execute_count(
                self._conn,
                """UPDATE reconciliation_roots
                   SET scan_started_at = ?,
                       scan_complete = FALSE,
                       scan_generation = scan_generation + 1
                   WHERE source = ? AND root_path = ?""",
                [started_at, source, root_path],
            )
            if updated == 0:
                self._conn.execute(
                    """INSERT INTO reconciliation_roots (
                           source, root_path, scan_started_at, scan_complete, scan_generation)
                       VALUES (?, ?, ?, FALSE, 1)
                       ON CONFLICT (source, root_path) DO UPDATE SET
                           scan_started_at = excluded.scan_started_at,
                           scan_complete = FALSE,
                           scan_generation = reconciliation_roots.scan_generation + 1""",
                    [source, root_path, started_at],
                )
            row = self._conn.execute(
                "SELECT scan_generation FROM reconciliation_roots "
                "WHERE source = ? AND root_path = ?",
                [source, root_path],
            ).fetchone()
            assert row is not None
            generation = cast(int, row[0])
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return generation

    def pending(self, *, limit: int = 256) -> list[SourceFile]:
        if not 1 <= limit <= 256:
            raise ValueError("limit must be between 1 and 256")
        claimed = (
            self.claimable(item)
            for item in self._query_pending(
                "", [], limit, "first_pending_at, last_serviced_seq, source_path"
            )
        )
        return [item for item in claimed if item is not None]

    def due_work(
        self,
        *,
        eligible_roots: tuple[tuple[str, str], ...],
        requested_paths: tuple[SourcePath, ...] = (),
        excluded_keys: tuple[str, ...] = (),
    ) -> DueWork:
        """Whether the lanes of `priority_pending` hold anything, and when they next will.

        One pass over the catalog, so a turn with nothing to serve does not
        build the scheduler's three lanes to learn it.
        """
        scope, scope_args = _lane_scope(eligible_roots, requested_paths, excluded_keys)
        now = self._clock()
        row = self._conn.execute(
            f"""SELECT COUNT(*) FILTER (next_retry_at <= ?),
                       MIN(next_retry_at) FILTER (next_retry_at > ?)
                FROM source_files WHERE {_PENDING} AND next_retry_at < ?{scope}""",
            [now, now, _PARKED_RETRY_FLOOR, *scope_args],
        ).fetchone()
        assert row is not None
        return DueWork(row[0] > 0, None if row[1] is None else float(row[1]))

    def claimable(self, pending: PendingSource) -> SourceFile | None:
        """The whole catalog row for a lane's source, or None once it is no longer pending."""
        row = self._conn.execute(
            f"""SELECT {_SOURCE_FILE_COLUMNS}
               FROM source_files WHERE source_key = ? AND {_PENDING_NOW}""",
            [pending.key, self._clock()],
        ).fetchone()
        return self._file(row) if row is not None else None

    def schedule_lanes(
        self,
        active_paths: set[str],
        *,
        limit: int = 256,
        eligible_roots: tuple[tuple[str, str], ...] | None = None,
        requested_paths: tuple[SourcePath, ...] = (),
        active_since_ns: int | None = None,
        excluded_keys: tuple[str, ...] = (),
    ) -> ScheduleLanes:
        """Build all three bounded lanes and the next retry deadline in one catalog scan."""
        if not 1 <= limit <= 256:
            raise ValueError("limit must be between 1 and 256")
        limit = min(limit, 256 // 3)
        scope, scope_args = _lane_scope(eligible_roots, requested_paths, excluded_keys)
        now = self._clock()

        # Fast path for ordinary operation (<= 256 pending rows): narrow scan of
        # pending keys only, followed by a PK lookup for non-excluded candidates.
        narrow_rows = self._conn.execute(
            f"""SELECT source_key
                FROM source_files
                WHERE {_PENDING} AND next_retry_at < ?
                LIMIT 257""",
            [_PARKED_RETRY_FLOOR],
        ).fetchall()
        if len(narrow_rows) <= 256:
            excluded_set = set(excluded_keys)
            candidate_keys = [
                cast(str, row[0]) for row in narrow_rows if cast(str, row[0]) not in excluded_set
            ]
            if not candidate_keys:
                return ScheduleLanes([], [], [], None)
            placeholders = ", ".join("?" for _ in candidate_keys)
            fast_rows = self._conn.execute(
                f"""SELECT {_SOURCE_FILE_COLUMNS}, source_key, first_pending_seq
                    FROM source_files
                    WHERE source_key IN ({placeholders})""",
                candidate_keys,
            ).fetchall()
            requested_keys = {source_key(key.source, key.path) for key in requested_paths}
            roots_set = set(eligible_roots) if eligible_roots is not None else None
            next_retry_at: float | None = None
            active_items: list[tuple[tuple[int, float, str, str], PendingSource]] = []
            recent_items: list[tuple[tuple[int, float, str, str], PendingSource]] = []
            oldest_items: list[tuple[tuple[int, float, str, str], PendingSource]] = []
            claimed_by_key: dict[str, SourceFile] = {}
            for row in fast_rows:
                path = cast(str, row[0])
                src = cast(str, row[1])
                root_path = cast(str, row[2])
                skey = cast(str, row[24])
                if (
                    roots_set is not None
                    and (src, root_path) not in roots_set
                    and skey not in requested_keys
                ):
                    continue
                retry_at = float(row[7])
                if retry_at > now:
                    if next_retry_at is None or retry_at < next_retry_at:
                        next_retry_at = retry_at
                    continue
                desired_gen = int(row[3])
                committed_gen = int(row[4])
                first_pending_at = float("inf") if row[5] is None else float(row[5])
                last_serviced_seq = int(row[8])
                committed_offset = int(row[10])
                mtime_ns = int(row[18])
                size = int(row[19])
                sidecar_mtime_ns = int(row[20])
                first_pending_seq = int(row[25])
                latest_mtime = max(mtime_ns, sidecar_mtime_ns)
                is_recent = active_since_ns is None or latest_mtime >= active_since_ns
                caught_up = desired_gen == committed_gen and committed_offset == size
                has_activity_evidence = (
                    not caught_up
                    and (path in active_paths or (active_since_ns is not None and is_recent))
                ) or (skey in requested_keys)
                is_active = committed_gen > 0 and has_activity_evidence
                pending = PendingSource(src, path, is_active)
                claimed_by_key[skey] = self._file(row[:24])
                fair_key = (max(last_serviced_seq, first_pending_seq), first_pending_at, src, path)
                if is_active:
                    active_items.append((fair_key, pending))
                elif is_recent:
                    recent_key = (
                        -latest_mtime,
                        -first_pending_at if row[5] is not None else float("inf"),
                        src,
                        path,
                    )
                    recent_items.append((recent_key, pending))
                oldest_items.append((fair_key, pending))
            active_items.sort(key=lambda pair: pair[0])
            recent_items.sort(key=lambda pair: pair[0])
            oldest_items.sort(key=lambda pair: pair[0])
            return ScheduleLanes(
                [item for _, item in active_items[:limit]],
                [item for _, item in recent_items[:limit]],
                [item for _, item in oldest_items[:limit]],
                next_retry_at,
                claimed_by_key,
            )

        recent = "TRUE"
        recent_args: list[object] = []
        activity_args: list[object] = []
        if active_paths:
            activity_evidence = "source_path IN (SELECT UNNEST(CAST(? AS VARCHAR[])))"
            activity_args.append(list(active_paths))
        else:
            activity_evidence = "FALSE"
        if active_since_ns is not None:
            recent = "GREATEST(mtime_ns, sidecar_mtime_ns) >= ?"
            recent_args.append(active_since_ns)
            activity_evidence += f" OR ({recent})"
            activity_args.append(active_since_ns)
        # A reread that owes no bytes is not live work, however recent its file:
        # an upgrade reopens every park at once, and appends must not queue behind them.
        activity_evidence = f"NOT ({_CAUGHT_UP}) AND ({activity_evidence})"
        if requested_paths:
            placeholders_requested = ", ".join("?" for _ in requested_paths)
            activity_evidence += f" OR source_key IN ({placeholders_requested})"
            activity_args.extend(source_key(key.source, key.path) for key in requested_paths)
        activity = f"committed_generation > 0 AND ({activity_evidence})"
        # Durable capture, rather than notification origin, owns active eligibility.
        # Imports can carry the same modification events as existing appends.
        # A recent modification also supplies activity evidence without a watch
        # event; inventory observation time alone cannot make old history active.
        # Recent arrivals may overtake each other; the oldest lane retains durable
        # admission/service order and bounds waiting through its reserved slot.
        fair_order = (
            "GREATEST(last_serviced_seq, first_pending_seq), first_pending_at, source, source_path"
        )
        rows = self._conn.execute(
            f"""WITH scoped AS (
                    SELECT source, source_path, source_key,
                           mtime_ns, sidecar_mtime_ns,
                           first_pending_at, first_pending_seq, last_serviced_seq,
                           next_retry_at,
                           ({activity}) AS is_active
                    FROM source_files
                    WHERE {_PENDING} AND next_retry_at < ?{scope}
                ),
                due AS (
                    SELECT source, source_path, mtime_ns, sidecar_mtime_ns,
                           first_pending_at, first_pending_seq, last_serviced_seq,
                           is_active
                    FROM scoped
                    WHERE next_retry_at <= ?
                )
                (SELECT 1 AS lane, source, source_path, is_active, NULL::DOUBLE AS retry_at
                 FROM due
                 WHERE is_active
                 ORDER BY {fair_order}
                 LIMIT ?)
                UNION ALL
                (SELECT 2 AS lane, source, source_path, is_active, NULL::DOUBLE AS retry_at
                 FROM due
                 WHERE NOT is_active AND ({recent})
                 ORDER BY GREATEST(mtime_ns, sidecar_mtime_ns) DESC, first_pending_at DESC,
                          source, source_path
                 LIMIT ?)
                UNION ALL
                (SELECT 3 AS lane, source, source_path, is_active, NULL::DOUBLE AS retry_at
                 FROM due
                 ORDER BY {fair_order}
                 LIMIT ?)
                UNION ALL
                (SELECT 0 AS lane, NULL::VARCHAR AS source, NULL::VARCHAR AS source_path,
                        FALSE AS is_active, MIN(next_retry_at) AS retry_at
                 FROM scoped
                 WHERE next_retry_at > ?)""",
            [
                *activity_args,
                _PARKED_RETRY_FLOOR,
                *scope_args,
                now,
                limit,
                *recent_args,
                limit,
                limit,
                now,
            ],
        ).fetchall()
        active: list[PendingSource] = []
        recent_rows: list[PendingSource] = []
        oldest: list[PendingSource] = []
        next_retry_at_cte: float | None = None
        for lane, src, path, is_active, retry_at in rows:
            if lane == 1:
                active.append(PendingSource(cast(str, src), cast(str, path), bool(is_active)))
            elif lane == 2:
                recent_rows.append(PendingSource(cast(str, src), cast(str, path), bool(is_active)))
            elif lane == 3:
                oldest.append(PendingSource(cast(str, src), cast(str, path), bool(is_active)))
            elif lane == 0 and retry_at is not None:
                next_retry_at_cte = float(retry_at)
        return ScheduleLanes(active, recent_rows, oldest, next_retry_at_cte)

    def priority_pending(
        self,
        active_paths: set[str],
        *,
        limit: int = 256,
        eligible_roots: tuple[tuple[str, str], ...] | None = None,
        requested_paths: tuple[SourcePath, ...] = (),
        active_since_ns: int | None = None,
        excluded_keys: tuple[str, ...] = (),
    ) -> tuple[list[PendingSource], list[PendingSource], list[PendingSource]]:
        """Keep all three lanes inside one 256-row preparation roster."""
        lanes = self.schedule_lanes(
            active_paths,
            limit=limit,
            eligible_roots=eligible_roots,
            requested_paths=requested_paths,
            active_since_ns=active_since_ns,
            excluded_keys=excluded_keys,
        )
        return lanes.active, lanes.recent, lanes.oldest

    def _query_pending(
        self,
        clause: str,
        args: Sequence[str | int],
        limit: int,
        order: str = "first_pending_at, last_serviced_seq, source_path",
    ) -> list[PendingSource]:
        return [
            PendingSource(cast(str, row[0]), cast(str, row[1]))
            for row in self._pending_rows(clause, args, limit, order)
        ]

    def _pending_rows(
        self,
        clause: str,
        args: Sequence[str | int],
        limit: int,
        order: str,
        *,
        activity: str | None = None,
        activity_args: Sequence[str | int] = (),
    ) -> list[tuple[object, ...]]:
        columns = "source, source_path"
        if activity is not None:
            columns += f", ({activity}) AS is_active"
        return self._conn.execute(
            f"""SELECT {columns}
                FROM source_files
                WHERE {_PENDING_NOW} {clause} ORDER BY {order} LIMIT ?""",
            [*activity_args, self._clock(), *args, limit],
        ).fetchall()

    @staticmethod
    def _file(row: tuple[object, ...]) -> SourceFile:
        signature = SourceSignature(
            cast(int | None, row[15]),
            cast(int | None, row[16]),
            cast(int, row[17]),
            cast(int, row[18]),
            cast(int, row[19]),
            cast(int, row[20]),
            sidecar_signature=cast(str, row[21]),
        )
        return SourceFile(
            source_path=cast(str, row[0]),
            source=cast(str, row[1]),
            root_path=cast(str, row[2]),
            desired_generation=cast(int, row[3]),
            committed_generation=cast(int, row[4]),
            first_pending_at=cast(float | None, row[5]),
            retry_count=cast(int, row[6]),
            next_retry_at=cast(float, row[7]),
            last_serviced_seq=cast(int, row[8]),
            missing=cast(bool, row[9]),
            committed_offset=cast(int, row[10]),
            committed_prefix_sha256=cast(str | None, row[11]),
            content_epoch=cast(int, row[12]),
            last_error=cast(str | None, row[13]),
            diagnostics=cast(str | None, row[14]),
            normalization_checkpoint=cast(str | None, row[22]),
            session_id=cast(str | None, row[23]),
            signature=signature,
            has_checkpoint=bool(row[24]) if len(row) > 24 else (row[22] is not None),
        )

    def issued_cursor(self, token: str) -> CatalogCursor:
        """The position a `next_cursor` token names, if this catalog could have issued it.

        A page's cursor names its last row, and catalog rows are never deleted
        (a vanished file is marked missing), so every issued cursor names a
        catalogued file. A well-formed token naming none was truncated, edited
        or forged; as a keyset position it would select another page.
        """
        cursor = CatalogCursor.parse(token)
        row = self._conn.execute(
            "SELECT 1 FROM source_files WHERE source_key = ?", [cursor.db_key]
        ).fetchone()
        if row is None:
            raise ValueError(
                "source page cursor names no catalogued file; "
                "pass next_cursor exactly as it was returned"
            )
        return cursor

    def status_page(self, *, limit: int = 100, cursor: CatalogCursor | None = None) -> CatalogPage:
        """Stable bounded catalog listing for a future RPC/status projection."""
        if not 1 <= limit <= 256:
            raise ValueError("limit must be between 1 and 256")
        # Choose the page by key first, then read the wide columns for those
        # rows alone: a top-N over the full projection reads every row's
        # checkpoint text before the limit applies. One statement keeps the
        # key choice and the hydration on one snapshot, so a concurrent delete
        # cannot shorten a page that still reports a next cursor.
        rows = self._conn.execute(
            f"""WITH page AS (
                   SELECT source_key FROM source_files
                   WHERE source_key > COALESCE(?, '') ORDER BY source_key LIMIT ?)
               SELECT {_SOURCE_FILE_COLUMNS}
               FROM page JOIN source_files USING (source_key)
               ORDER BY source_key""",
            [cursor.db_key if cursor is not None else None, limit + 1],
        ).fetchall()
        page = tuple(self._file(row) for row in rows[:limit])
        next_cursor = (
            CatalogCursor(Source(page[-1].source), page[-1].source_path)
            if len(rows) > limit
            else None
        )
        return CatalogPage(rows=page, next_cursor=next_cursor)

    def record_scan(
        self,
        source: str,
        root_path: str,
        *,
        started_at: float,
        finished_at: float,
        discovered_count: int,
        failures: list[str],
        failure_count: int | None = None,
        complete: bool = True,
    ) -> None:
        resolved_failures = len(failures) if failure_count is None else failure_count
        serialized_failures = json.dumps(failures)
        count = execute_count(
            self._conn,
            """UPDATE reconciliation_roots
               SET scan_started_at = ?, scan_finished_at = ?,
                   discovered_count = ?, failure_count = ?,
                   failures = ?, scan_complete = ?
               WHERE source = ? AND root_path = ?""",
            [
                started_at,
                finished_at,
                discovered_count,
                resolved_failures,
                serialized_failures,
                complete,
                source,
                root_path,
            ],
        )
        if count > 0:
            return
        self._conn.execute(
            """INSERT INTO reconciliation_roots (
                   source, root_path, scan_started_at, scan_finished_at,
                   discovered_count, failure_count, failures, scan_complete)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (source, root_path) DO UPDATE SET
                   scan_started_at = excluded.scan_started_at,
                   scan_finished_at = excluded.scan_finished_at,
                   discovered_count = excluded.discovered_count,
                   failure_count = excluded.failure_count,
                   failures = excluded.failures, scan_complete = excluded.scan_complete""",
            [
                source,
                root_path,
                started_at,
                finished_at,
                discovered_count,
                resolved_failures,
                serialized_failures,
                complete,
            ],
        )
