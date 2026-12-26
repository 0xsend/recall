"""Raw reconciliation control shared by poll and watch daemon paths.

The marker deliberately lives beside the daemon socket rather than in the
database: it must be readable before a damaged database is opened and must
survive a daemon restart.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import duckdb

from recall.core.config import AppConfig, SourceConfig
from recall.core.daemon_status import IndexRunCounts, ReconciliationCoverage, SourcePage
from recall.core.failure_observation import FailureObserver
from recall.core.models import (
    ClaudeUsageFull,
    NormalizationCheckpoint,
    ParseResult,
    Session,
    StoredPrefix,
)
from recall.core.source_io import open_source, read_blocks
from recall.core.source_path import SourcePath
from recall.core.telemetry import Stage, measured
from recall.core.transcripts import require_transcript_path, transcript_file, transcript_identity
from recall.core.types import UNATTRIBUTED_HOST, Source, default_session_host
from recall.db import claude_usage
from recall.db.fts_sidecar_stage import OwnedKeywordTurn, Publication, SidecarPublicationSession
from recall.db.lease import DbLease, StandaloneLifetime
from recall.db.source_files import (
    HELD_COLUMNS,
    SOURCE_CURRENT,
    SOURCE_PARKED_UNSUPPORTED,
    SOURCE_PARKED_UNSUPPORTED_LIMIT,
    CatalogCursor,
    HeldTranscript,
    SourceCatalog,
    SourceFile,
    SourceSignature,
    content_identity,
    source_key,
)
from recall.db.source_keywords import PendingKeywords
from recall.parsers import SessionParser, all_parsers
from recall.parsers.checkpoint import (
    ChunkTarget,
    UnsupportedResumeState,
    storable_checkpoint,
)
from recall.parsers.compressed import CompressedCaptureLimitError
from recall.parsers.discovery import DiscoveryScope, current_scope
from recall.parsers.revision import parser_revision
from recall.services.indexer import StoredPrefixRewritten
from recall.services.moves import (
    MovedDuplicate,
    plan_vanished_moves,
    supersede_moved_duplicate,
)
from recall.services.reconciler import (
    READY_LIMIT,
    Admission,
    CapturedSource,
    FairScheduler,
    InventoryBatch,
    InventoryRefusal,
    InventoryResult,
    InventoryRootScope,
    RefusedSource,
    ScheduledSource,
    SourceObservation,
    begin_inventory_scan,
    capture_source_observation,
    finish_inventory_scan,
    inventory_root_scopes,
    iter_inventory_batches,
    persist_inventory_batch,
)
from recall.services.run_completion import (
    Cancelled,
    Failed,
    RunAttempt,
    RunContext,
    RunRecord,
    RunScope,
    SourceBatch,
    record_completion_on,
    report_completion_failure,
)
from recall.services.unsupported_diagnostics import diagnostic_payload, unsupported_summary
from recall.services.watcher import (
    _ContextCounters,
    index_single_session_on,
)

logger = logging.getLogger(__name__)

RESUMED_APPEND_TARGET = ChunkTarget(identities=512, bytes=8 * 1024 * 1024)

OBSERVATION_BATCH_LIMIT = 128
WATCH_OBSERVATION_LIMIT = READY_LIMIT // len(Source)

# Move proofs one reconciliation walk examines, by count and by the transcript
# bytes they cover.  Each re-reads a file prefix and a proven one rewrites a
# session inside the walk's writer turn, so a mass move is collapsed a bounded
# slice per walk instead of in one long turn.  16 MiB is about 40k messages,
# roughly a second of writer time.
_MOVE_PROOFS_PER_WALK_MAX = 64
_MOVE_PROOF_BYTES_PER_WALK_MAX = 16 * 1024 * 1024

_PAUSE_FILE = "reconciliation-paused"


def pause_path(config: AppConfig) -> Path:
    return config.data_dir / _PAUSE_FILE


PAUSED_MESSAGE = "reconciliation is paused; resume it with `recall daemon resume`"


def is_paused(config: AppConfig) -> bool:
    return os.path.isfile(os.path.join(config.data_dir, _PAUSE_FILE))


class ReconciliationPausedError(RuntimeError):
    """The operator has withheld reconciliation and destructive reset authority."""


def require_reconciliation(config: AppConfig) -> None:
    """Honor the durable operator pause before reconciliation or recreation."""
    if is_paused(config):
        raise ReconciliationPausedError(PAUSED_MESSAGE)


def set_paused(config: AppConfig, paused: bool) -> bool:
    """Persist operator maintenance intent atomically."""
    path = pause_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    if paused:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text("paused\n", encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        path.unlink(missing_ok=True)
    return is_paused(config)


@dataclass(frozen=True)
class ReconciliationSnapshot:
    paused: bool
    runtime_mode: str
    rpc_ready: bool
    catalog_scan_complete: bool = False
    pending: int = 0
    error: str | None = None
    coverage: tuple[dict[str, object], ...] = ()


def _eligible_roots(config: AppConfig) -> set[tuple[str, str]]:
    """The configured or default roots whose files count toward the backlog."""
    return {
        (scope.source, str(scope.root_path))
        for parser in all_parsers(config.sources)
        for scope in inventory_root_scopes(parser)
        if scope.configuration != "disabled"
    }


def source_page(
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    limit: int,
    cursor: CatalogCursor | None,
) -> SourcePage:
    """One page of catalogued files, each marked with whether it counts toward the backlog."""
    from dataclasses import asdict

    page = SourceCatalog(conn, clock=time.time).status_page(limit=limit, cursor=cursor)
    eligible_roots = _eligible_roots(config)
    rows = []
    for row in page.rows:
        fields = asdict(row)
        del fields["session_id"]  # The binding is internal to catalog preparation.
        fields["eligible"] = (row.source, row.root_path) in eligible_roots
        rows.append(fields)
    return {
        "source_page": rows,
        "next_cursor": page.next_cursor.token if page.next_cursor is not None else None,
    }


@dataclass(frozen=True)
class _RootScan:
    started_at: float | None = None
    finished_at: float | None = None
    complete: bool = False
    failure_count: int = 0
    errors: str | None = None


def _root_scans(conn: duckdb.DuckDBPyConnection) -> dict[tuple[str, str], _RootScan]:
    rows = conn.execute("""
        SELECT source, root_path, scan_started_at, scan_finished_at, scan_complete,
               failure_count, CAST(failures AS VARCHAR) FROM reconciliation_roots
    """).fetchall()
    return {
        (source, root): _RootScan(started, finished, bool(complete), failures, errors)
        for source, root, started, finished, complete, failures, errors in rows
    }


def _scope_scan(scope: InventoryRootScope, scans: dict[tuple[str, str], _RootScan]) -> _RootScan:
    return scans.get(
        (scope.source, str(scope.root_path)),
        _RootScan(complete=scope.configuration == "disabled"),
    )


def catalog_scan_complete(config: AppConfig, *, conn: duckdb.DuckDBPyConnection) -> bool:
    """Read root census completeness without materializing unrelated coverage reports."""
    scans = _root_scans(conn)
    return all(
        _scope_scan(scope, scans).complete
        for parser in all_parsers(config.sources)
        for scope in inventory_root_scopes(parser)
    )


def reconciliation_status(
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    limit: int = 100,
    cursor: CatalogCursor | None = None,
) -> ReconciliationCoverage:
    """Return bounded coverage as of durable observations, separate from readiness."""
    page = source_page(config, conn=conn, limit=limit, cursor=cursor)
    rows = conn.execute(f"""
        SELECT source, root_path, COUNT(*),
          COUNT(*) FILTER (WHERE {SOURCE_CURRENT}),
          COUNT(*) FILTER (
              WHERE NOT missing AND NOT ({SOURCE_CURRENT})
                AND NOT ({SOURCE_PARKED_UNSUPPORTED_LIMIT})
          ),
          COUNT(*) FILTER (WHERE retry_count > 0),
          COUNT(*) FILTER (WHERE {SOURCE_PARKED_UNSUPPORTED}),
          COUNT(*) FILTER (WHERE missing),
          MIN(first_pending_at) FILTER (
              WHERE NOT missing AND NOT ({SOURCE_CURRENT})
                AND NOT ({SOURCE_PARKED_UNSUPPORTED_LIMIT})
          )
        FROM source_files GROUP BY source, root_path
    """).fetchall()
    counts = {(row[0], row[1]): row[2:] for row in rows}
    scans = _root_scans(conn)
    coverage: list[dict[str, object]] = []
    for parser in all_parsers(config.sources):
        for scope in inventory_root_scopes(parser):
            key = (scope.source, str(scope.root_path))
            scan = _scope_scan(scope, scans)
            count = counts.get(key, (0, 0, 0, 0, 0, 0, None))
            coverage.append(
                {
                    "source": scope.source,
                    "root_path": str(scope.root_path) if scope.root_path else None,
                    "configuration": scope.configuration,
                    "available": scope.available,
                    "scan_started_at": scan.started_at,
                    "scan_finished_at": scan.finished_at,
                    "scan_complete": scan.complete,
                    "failure_count": scan.failure_count,
                    "errors": scan.errors,
                    **dict(
                        zip(
                            ("discovered", "current", "pending", "retry", "unsupported", "missing"),
                            count[:6],
                            strict=True,
                        )
                    ),
                    "oldest_pending_age": max(0, time.time() - count[6])
                    if count[6] is not None
                    else None,
                }
            )
    eligible_roots = _eligible_roots(config)
    pending = sum(int(count[2]) for key, count in counts.items() if key in eligible_roots)
    scan_complete = all(row["scan_complete"] for row in coverage)
    sidecar_pending = conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone()
    assert sidecar_pending is not None
    return {
        "coverage": coverage,
        "pending": pending,
        "out_of_scope_discovered": sum(
            int(count[0]) for key, count in counts.items() if key not in eligible_roots
        ),
        "out_of_scope_pending": sum(
            int(count[2]) for key, count in counts.items() if key not in eligible_roots
        ),
        "catalog_scan_complete": scan_complete,
        "raw_indexing_ready": scan_complete and pending == 0,
        "keyword_search_ready": scan_complete and sidecar_pending[0] == 0,
        **page,
        "index_only_sessions": index_only_sessions(conn),
        "unsupported_summary": unsupported_summary(conn),
        "index_migration": _index_migration_status(conn, config),
    }


def index_only_sessions(conn: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Count this host's indexed sessions whose transcript survives nowhere on disk.

    A session is backed when any row sharing its source session identity maps to
    a present catalog file, so a transcript moved to a new path (and indexed there
    again) is not counted as lost. Rows imported for another host are excluded:
    their transcripts were never expected on this disk. See REQ-RECON-028.
    """
    rows = conn.execute(
        """
        WITH local_sessions AS (
            SELECT s.source, COALESCE(s.source_session_id, s.id) AS identity, s.source_path
            FROM sessions s JOIN session_state st ON st.session_id = s.id
            WHERE st.host IS NULL OR st.host IN (?, ?)
        ), backed AS (
            SELECT DISTINCT l.source, l.identity
            FROM local_sessions l JOIN source_files f
              ON f.source = l.source AND f.source_path = l.source_path AND NOT f.missing
        )
        SELECT l.source, COUNT(DISTINCT l.identity)
        FROM local_sessions l
        ANTI JOIN backed b ON b.source = l.source AND b.identity = l.identity
        GROUP BY l.source
        """,
        [default_session_host(), UNATTRIBUTED_HOST],
    ).fetchall()
    return {str(source): int(count) for source, count in sorted(rows)}


def _index_migration_status(
    conn: duckdb.DuckDBPyConnection, config: AppConfig
) -> dict[str, object]:
    from dataclasses import asdict as dataclass_asdict

    from recall.services.index_migration import migration_status
    from recall.services.migration_backup import backup_presence

    migration = migration_status(conn)
    status = dataclass_asdict(migration)
    # Presence is an observation, separate from job identity and plan digests.
    status["backup_path_present"] = backup_presence(config, migration.backup_path)
    return status


@dataclass(frozen=True)
class PreparedRawSource:
    item: SourceFile
    parser: SessionParser
    result: ParseResult | None
    error: str | None = None
    observed: tuple[str, str, SourceSignature] | None = None
    # Whether `result` read everything `observed` describes. The commit records
    # the observation either way, but claims its generation only when it did.
    read_observed: bool = False
    unsupported_limit: str | None = None


@dataclass(frozen=True)
class IndexRequestScope:
    full: bool = False
    recreate: bool = False
    since: datetime | None = None
    project: str | None = None
    home_root: Path | None = None
    host: str | None = None
    embed: bool = False
    # The context mode this request pinned, if any. Per-path options live only
    # while the request is in flight, so a request that pinned one must serve
    # every source it observes itself (`REQ-RECON-025`).
    context: str | None = None

    def owns_every_observed_source(self) -> bool:
        """Whether this request's options must ride with each source it observes."""
        return (
            self.full
            or self.recreate
            or any(
                option is not None
                for option in (self.since, self.project, self.home_root, self.host, self.context)
            )
        )


@dataclass
class RawIndexRequest:
    """Per-path options and results owned by a bounded shared-queue request."""

    config: AppConfig | None
    parser: SessionParser
    full: bool = False
    host: str | None = None
    respect_capture_limit_parks: bool = False
    changed: bool = False
    context: _ContextCounters = field(default_factory=_ContextCounters)


def config_with_home_root(config: AppConfig, home_root: Path | None) -> AppConfig:
    """Resolve default roots before work crosses an executor's context boundary."""
    if home_root is None:
        return config
    from recall.parsers.common import use_home_root

    with use_home_root(home_root):
        sources = {
            parser.source.value: SourceConfig(
                roots=tuple(
                    scope.root_path
                    for scope in inventory_root_scopes(parser)
                    if scope.root_path is not None
                )
            )
            for parser in all_parsers(config.sources)
        }
    return replace(config, sources=sources)


@dataclass(frozen=True)
class PreparedRawCycle:
    parser: SessionParser
    root: Path
    event: InventoryBatch | InventoryResult | None


def prepare_raw_cycle(
    config: AppConfig,
    *,
    source: Source | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Iterator[PreparedRawCycle]:
    """Establish source ownership before streaming bounded captures for its roots."""
    from recall.parsers.discovery import DiscoveryScope

    for parser in all_parsers(config.sources):
        if source is not None and parser.source is not source:
            continue
        discovery = DiscoveryScope.build(parser, cancelled=cancelled)
        results: list[InventoryResult] = []
        for root in discovery.roots:
            yield PreparedRawCycle(parser, root, None)
            for event in iter_inventory_batches(
                parser,
                root,
                clock=time.time,
                scope=discovery,
                validate=False,
            ):
                if isinstance(event, InventoryResult):
                    results.append(event)
                else:
                    yield PreparedRawCycle(parser, root, event)
        discovery.revalidate()
        for index, result in enumerate(results):
            result = replace(
                result,
                failures=tuple(discovery.failures),
                failure_count=discovery.failure_count,
                finalize_scope=index == len(results) - 1,
            )
            yield PreparedRawCycle(parser, Path(result.root_path), result)
        for root, diagnostic in sorted(discovery.unresolved_roots.items()):
            now = time.time()
            yield PreparedRawCycle(parser, root, None)
            yield PreparedRawCycle(
                parser,
                root,
                InventoryResult(
                    parser.source.value,
                    str(root),
                    now,
                    now,
                    0,
                    (diagnostic,),
                    1,
                    scope=discovery,
                ),
            )
        if not results and not discovery.unresolved_roots:
            now = time.time()
            yield PreparedRawCycle(
                parser,
                Path("."),
                InventoryResult(
                    parser.source.value,
                    "",
                    now,
                    now,
                    0,
                    tuple(discovery.failures),
                    discovery.failure_count,
                    scope=discovery,
                    finalize_scope=True,
                ),
            )


def persist_prepared_inventory(
    prepared: PreparedRawCycle,
    generation: int | None,
    *,
    conn: duckdb.DuckDBPyConnection,
    on_enrichment_change: Callable[[], None] | None = None,
    confirmed_count: int | None = None,
) -> tuple[int, tuple[str, ...]]:
    """Persist one inventory event; return the scan generation and changed existing paths."""
    catalog = SourceCatalog(conn, clock=time.time)
    if prepared.event is None:
        started = begin_inventory_scan(
            catalog, prepared.parser.source.value, str(prepared.root), time.time()
        )
        return started, ()
    if isinstance(prepared.event, InventoryBatch):
        if generation is None:
            raise RuntimeError("inventory batch has no durable scan generation")
        return generation, persist_inventory_batch(catalog, prepared.event)
    finish_inventory_scan(
        catalog,
        prepared.event,
        confirmed_count=confirmed_count,
        on_vanished=_MovedAwaySuperseder(
            conn, catalog, host=default_session_host(), on_enrichment_change=on_enrichment_change
        ),
    )
    return generation or 0, ()


class _MovedAwaySuperseder:
    """Retire rows whose transcript was copied elsewhere before it vanished (REQ-INDEX-027).

    A copy-then-delete move indexes the copy while the original still exists,
    so the insert-time proof fails; the original's disappearance completes it.
    One walk examines a bounded number of proofs, all in one writer turn; the
    paths it did not reach stay present for the next walk.
    """

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        catalog: SourceCatalog,
        *,
        host: str,
        on_enrichment_change: Callable[[], None] | None = None,
    ):
        self._on_enrichment_change = on_enrichment_change
        self._conn = conn
        self._catalog = catalog
        self._host = host
        self._proofs_left = _MOVE_PROOFS_PER_WALK_MAX
        self._proof_bytes_left = _MOVE_PROOF_BYTES_PER_WALK_MAX

    def __call__(self, source: str, vanished_paths: list[str]) -> frozenset[str]:
        moves = plan_vanished_moves(
            self._conn,
            source=source,
            vanished_paths=vanished_paths,
            host=self._host,
            proofs_max=self._proofs_left,
            proof_bytes_max=self._proof_bytes_left,
        )
        self._proofs_left -= moves.proofs
        self._proof_bytes_left -= moves.proof_bytes
        if moves.plans:
            # Absence is recorded before any attempt, so a supersession that
            # fails, even by aborting the process, is never retried by a walk.
            self._catalog.mark_missing(
                [source_key(source, plan.predecessor_path) for plan in moves.plans]
            )
        for plan in moves.plans:
            self._supersede(plan)
        if moves.deferred_paths:
            logger.info(
                "deferred %d moved-away candidate(s) to the next walk source=%s",
                len(moves.deferred_paths),
                source,
            )
        return moves.deferred_paths

    def _supersede(self, plan: MovedDuplicate) -> None:
        try:
            supersede_moved_duplicate(self._conn, plan, queue_sidecar_deletes=True)
        except duckdb.FatalException:
            raise
        except Exception as err:
            logger.warning(
                "moved-away supersession failed; left for `recall db supersede-moved`"
                " predecessor_id=%s predecessor_path=%s successor_id=%s error=%s: %s",
                plan.predecessor_id,
                plan.predecessor_path,
                plan.successor_id,
                type(err).__name__,
                err,
            )
            return
        if self._on_enrichment_change is not None:
            self._on_enrichment_change()
        logger.info(
            "superseded moved-away session predecessor_id=%s successor_id=%s",
            plan.predecessor_id,
            plan.successor_id,
        )


def capture_path(
    parser: SessionParser,
    path: Path | SourcePath,
    *,
    scope: DiscoveryScope | None = None,
) -> tuple[str, str, SourceSignature]:
    expected = path if isinstance(path, SourcePath) else None
    observation = _capture_path_observation(
        parser,
        Path(path.path) if isinstance(path, SourcePath) else path,
        scope=scope,
        expected=expected,
    )
    if not isinstance(observation, CapturedSource):
        raise observation.error
    return observation.root_path, observation.source_path, observation.signature


def _capture_path_observation(
    parser: SessionParser,
    path: Path,
    *,
    scope: DiscoveryScope | None = None,
    expected: SourcePath | None = None,
) -> SourceObservation:
    if expected is not None:
        assert expected.source == parser.source.value
        require_transcript_path(path)
    discovery = scope or current_scope(parser, path=path)
    try:
        located = discovery.locate(path)
    except FileNotFoundError as error:
        if expected is not None and error.filename is None:
            require_transcript_path(path)
        raise
    if expected is not None and located.path != path:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), expected.path)
    physical = transcript_file(located.path)
    observation = capture_source_observation(
        parser, located.path, located.root, physical, physical.stat()
    )
    if expected is not None:
        require_transcript_path(path)
    return observation


def observe_path(
    parser: SessionParser,
    captured: tuple[str, str, SourceSignature],
    *,
    conn: duckdb.DuckDBPyConnection,
) -> SourceFile:
    root, path, signature = captured
    catalog = SourceCatalog(conn, clock=time.time)
    catalog.observe(parser.source.value, root, path, signature)
    item = catalog.get(parser.source.value, path)
    assert item is not None
    return item


@dataclass(frozen=True)
class ActiveObservationPage:
    targets: tuple[HeldTranscript, ...]
    next_cursor: str | None


def active_observation_page(
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    cursor: str | None,
    now: float,
    roots: tuple[tuple[str, str], ...] | None = None,
) -> ActiveObservationPage:
    """Page known active paths independently of notification subscriptions."""
    if roots is None:
        roots = tuple(
            (scope.source, str(scope.root_path))
            for parser in all_parsers(config.sources)
            for scope in inventory_root_scopes(parser)
            if scope.root_path is not None
        )
    if not roots:
        return ActiveObservationPage((), None)
    cutoff_ns = int((now - config.daemon.live_idle_threshold) * 1e9)
    if cursor is None:
        fast_rows = conn.execute(
            f"""SELECT {HELD_COLUMNS}
                FROM source_files
                WHERE mtime_ns >= ? AND NOT missing
                LIMIT ?""",
            [cutoff_ns, OBSERVATION_BATCH_LIMIT + 1],
        ).fetchall()
        if len(fast_rows) <= OBSERVATION_BATCH_LIMIT:
            roots_set = set(roots)
            matched = [
                HeldTranscript._make(row) for row in fast_rows if (row[0], row[2]) in roots_set
            ]
            matched.sort(key=lambda item: source_key(item.source, item.path))
            return ActiveObservationPage(tuple(matched), None)
    scope = " OR ".join("(source = ? AND root_path = ?)" for _ in roots)
    rows = conn.execute(
        f"""SELECT {HELD_COLUMNS}
            FROM source_files
            WHERE source_key > COALESCE(?, '') AND mtime_ns >= ? AND NOT missing
              AND ({scope}) ORDER BY source_key LIMIT ?""",
        [
            cursor,
            cutoff_ns,
            *(value for root in roots for value in root),
            OBSERVATION_BATCH_LIMIT + 1,
        ],
    ).fetchall()
    targets = tuple(HeldTranscript._make(row) for row in rows[:OBSERVATION_BATCH_LIMIT])
    next_cursor = (
        source_key(targets[-1].source, targets[-1].path)
        if len(rows) > OBSERVATION_BATCH_LIMIT
        else None
    )
    return ActiveObservationPage(targets, next_cursor)


@measured(Stage.INVENTORY)
def capture_known_sources(
    config: AppConfig, targets: tuple[SourcePath, ...]
) -> tuple[InventoryBatch, tuple[str, ...]]:
    """Capture one bounded stat/sidecar batch without holding a database connection."""
    parsers = {parser.source.value: parser for parser in all_parsers(config.sources)}
    batch, failures = _capture_observations(
        tuple((parsers[target.source], Path(target.path)) for target in targets)
    )
    return batch, tuple(
        f"{failure.source}:{failure.path}: {failure.detail}" for failure in failures[:32]
    )


@dataclass(frozen=True)
class WatchCaptureFailure:
    path: str
    detail: str


@dataclass(frozen=True)
class WatchObservations:
    inventory: InventoryBatch
    absent_paths: tuple[str, ...]
    failures: tuple[WatchCaptureFailure, ...]


@measured(Stage.INVENTORY)
def capture_watch_observations(config: AppConfig, paths: tuple[str, ...]) -> WatchObservations:
    """Capture bounded notification metadata independently of content preparation."""
    assert len(paths) <= WATCH_OBSERVATION_LIMIT
    parsers = all_parsers(config.sources)
    targets: list[tuple[SessionParser, Path]] = []
    failures: list[WatchCaptureFailure] = []
    absent: list[str] = []
    scopes = {parser.source: current_scope(parser) for parser in parsers}
    for path in paths:
        try:
            canonical = transcript_identity(Path(path))
        except FileNotFoundError:
            absent.append(path)
            continue
        except OSError as error:
            failures.append(WatchCaptureFailure(path, f"{type(error).__name__}: {error}"))
            continue
        if str(canonical) != path:
            absent.append(path)
            continue
        matches = [
            parser for parser in parsers if scopes[parser.source].owner(canonical) is not None
        ]
        if not matches:
            failures.append(WatchCaptureFailure(path, "no configured parser"))
        for parser in matches:
            targets.append((parser, canonical))
    batch, capture_failures = _capture_observations(tuple(targets))
    for failure in capture_failures:
        if isinstance(failure.error, FileNotFoundError):
            absent.append(failure.path)
        else:
            failures.append(
                WatchCaptureFailure(failure.path, f"{failure.source}: {failure.detail}")
            )
    return WatchObservations(batch, tuple(absent), tuple(failures))


@dataclass(frozen=True)
class _ObservationCaptureFailure:
    source: str
    path: str
    error: OSError

    @property
    def detail(self) -> str:
        return f"{type(self.error).__name__}: {self.error}"


def _capture_observations(
    targets: tuple[tuple[SessionParser, Path], ...],
) -> tuple[InventoryBatch, tuple[_ObservationCaptureFailure, ...]]:
    assert len(targets) <= READY_LIMIT
    files: list[CapturedSource] = []
    failures: list[_ObservationCaptureFailure] = []
    refused: list[InventoryRefusal] = []
    scopes = {parser.source: current_scope(parser, path=path) for parser, path in targets}
    for parser, path in targets:
        try:
            observation = _capture_path_observation(
                parser,
                path,
                scope=scopes[parser.source],
                expected=SourcePath(parser.source.value, str(path)),
            )
            if isinstance(observation, CapturedSource):
                files.append(observation)
            else:
                refused.append(observation)
        except OSError as error:
            failures.append(_ObservationCaptureFailure(parser.source.value, str(path), error))
    return InventoryBatch(tuple(files), refused=tuple(refused)), tuple(failures)


def raw_eligible_roots(parser_by_source: dict[str, SessionParser]) -> tuple[tuple[str, str], ...]:
    """The `(source, root)` pairs whose catalogued sources may be served."""
    return tuple(
        (scope.source, str(scope.root_path))
        for parser in parser_by_source.values()
        for scope in inventory_root_scopes(parser)
        if scope.root_path is not None
    )


@measured(Stage.RAW_SELECT)
def select_raw_sources(
    parser_by_source: dict[str, SessionParser],
    *,
    conn: duckdb.DuckDBPyConnection,
    scheduler: FairScheduler,
    active_paths: set[str],
    limit: int = 1,
    max_bytes: int | None = None,
    requested_paths: tuple[SourcePath, ...] = (),
    active_since_ns: int | None = None,
    excluded_keys: tuple[str, ...] = (),
    can_admit: Callable[[ScheduledSource, RefusedSource | None], Admission] | None = None,
) -> tuple[ScheduledSource, ...]:
    catalog = SourceCatalog(conn, clock=time.time)
    eligible_roots = raw_eligible_roots(parser_by_source)
    selected = scheduler.select(
        catalog,
        active_paths,
        limit=limit,
        max_bytes=max_bytes,
        # A line written during a turn waits for the rest of it, so only active
        # sessions share one; history and first captures are served one a turn.
        inactive_alone=True,
        eligible_roots=eligible_roots,
        requested_paths=requested_paths,
        active_since_ns=active_since_ns,
        excluded_keys=excluded_keys,
        can_admit=can_admit,
    )
    return tuple(selected)


def _holds(path: Path, stored: StoredPrefix) -> bool:
    """Whether the source still begins with the stored prefix."""
    digest = hashlib.sha256()
    try:
        with open_source(path) as source:
            for block in read_blocks(source, stored.offset):
                digest.update(block)
    except OSError:
        return False
    return digest.hexdigest() == stored.sha256


def _resume_checkpoint(
    item: SourceFile, parser: SessionParser, size: int
) -> NormalizationCheckpoint | None:
    """The stored checkpoint, when a suffix parse from it is worth trying.

    Preparation runs outside the writer with no connection, so the catalog
    values this compares against are the ones the acknowledgement committed in
    the same statement as the envelope (REQ-INDEX-025). A proof that describes
    a different offset or digest than the acknowledged prefix came from an
    older generation and is worth nothing.

    Only rereading the bytes separates an append from a rewrite that happens
    to have grown. The writer has to do that immediately before it publishes,
    whatever was read here, so its reread is the one that decides.

    Returning None is the full reference parse, never an error: no fallback
    here costs rows, only time.
    """
    if item.session_id is None:
        return None
    checkpoint = NormalizationCheckpoint.decode(item.normalization_checkpoint)
    if checkpoint is None:
        return None
    if checkpoint.parser_revision != parser_revision(type(parser)):
        return None
    if checkpoint.offset <= 0 or checkpoint.offset != item.committed_offset:
        return None
    if checkpoint.prefix_sha256 != item.committed_prefix_sha256:
        return None
    if item.signature is None or item.signature.dev is None or item.signature.inode is None:
        return None
    if (
        checkpoint.source_dev != item.signature.dev
        or checkpoint.source_inode != item.signature.inode
    ):
        return None
    # Equal is not enough: a source pending with no bytes past the acknowledged
    # prefix owes its generation to something the transcript does not carry --
    # an explicit reparse, a sidecar edit, a retry -- and an empty suffix would
    # answer none of them. Shorter is the truncation REQ-INDEX-012 names.
    if size <= checkpoint.offset:
        return None
    return checkpoint


@measured(Stage.PARSE)
def _parse_verified_source(
    parser: SessionParser, path: Path, item: SourceFile, size: int, *, full: bool
) -> ParseResult:
    """Normalize the suffix after the stored prefix, else the whole source.

    The suffix names the prefix it extends and the writer proves it, so nothing
    here rereads the bytes before it.

    A suffix that a record stopped is discarded rather than committed: only a
    parse that saw the whole file can say what the source really holds.
    Publishing the speculative rows first and reconciling later would put them
    in front of a reader (REQ-INDEX-025).

    An unsupported record stops nothing: a full parse skips it the same way,
    and the suffix reports it beside the ones its checkpoint carried.

    An unterminated tail is not such a record either. The capture stopped before it
    without yielding it, so the suffix ends at the same complete boundary a
    full parse of these bytes reaches, with the rows that parse would append
    after the proven prefix. It is the steady state of a session being
    written, and reparsing the whole history for it is what held the writer.
    """
    if full or transcript_file(path).name.endswith(".jsonl.zst"):
        return parser.parse(path, offset=0)
    checkpoint = _resume_checkpoint(item, parser, size)
    if checkpoint is None:
        return parser.parse(path, offset=0)
    stored = StoredPrefix(checkpoint.offset, checkpoint.prefix_sha256)
    try:
        suffix = parser.parse(
            path,
            offset=checkpoint.offset,
            message_idx_base=checkpoint.message_idx_base,
            orphan_tool_call_idx_base=checkpoint.orphan_tool_call_idx_base,
            resume_state=checkpoint.adapter_state,
            target=RESUMED_APPEND_TARGET,
        )
    except UnsupportedResumeState:
        # This build cannot read the state the envelope carries. That is a
        # checkpoint this adapter no longer honors, not a parser defect, so
        # the source takes the reference path instead of failing.
        return parser.parse(path, offset=0)
    except Exception:
        # A rewritten source can put the offset anywhere, even past its end.
        # The error is the parser's own only if the stored prefix is intact.
        if _holds(path, stored):
            raise
        return parser.parse(path, offset=0)
    # The catalog was checked before the parser opened the path, so the file
    # may have been replaced in between.
    if (
        suffix.source_dev != checkpoint.source_dev
        or suffix.source_inode != checkpoint.source_inode
        or any(diagnostic.stops_capture for diagnostic in suffix.diagnostics)
    ):
        return parser.parse(path, offset=0)
    return replace(suffix, stored_prefix=stored)


def _read_all_of(result: ParseResult, before: SourceSignature, observed: SourceSignature) -> bool:
    """Whether the parse between two observations read every byte the later one describes.

    A live writer can append after the parse took its end of file. A parse that
    stopped early does not say which end it took, so only an unchanged file
    proves that it saw this one.
    """
    if result.reached_end:
        return result.captured_size == observed.size
    return content_identity(before) == content_identity(observed)


@measured(Stage.RAW_PREPARE)
def prepare_raw_sources(
    selected: tuple[SourceFile, ...],
    parser_by_source: dict[str, SessionParser],
    *,
    full: bool = False,
) -> tuple[PreparedRawSource, ...]:
    return prepare_raw_sources_on(
        selected, parser_by_source, full=full, observer=StandaloneLifetime()
    )


def prepare_raw_sources_on(
    selected: tuple[SourceFile, ...],
    parser_by_source: dict[str, SessionParser],
    *,
    full: bool = False,
    observer: FailureObserver,
) -> tuple[PreparedRawSource, ...]:
    """Parse at most two complete source captures outside the writer.

    `full` is the in-flight request's own reparse option (`REQ-RECON-025`). The
    catalog cannot infer it: an explicit reparse of a source that also grew
    raises the same desired generation an ordinary append does, and answering
    it with a suffix would leave the history the caller asked to rebuild.
    """
    ready: list[PreparedRawSource] = []
    for item in selected[:2]:
        parser = parser_by_source[item.source]
        before = None
        observed = None
        try:
            expected = SourcePath(item.source, item.source_path)
            before = capture_path(parser, expected)
            result = _parse_verified_source(
                parser, Path(expected.path), item, before[2].size, full=full
            )
            observed = capture_path(parser, expected)
            if before[2].sidecar_signature != observed[2].sidecar_signature:
                raise RuntimeError("source sidecars changed during preparation")
            ready.append(
                PreparedRawSource(
                    item,
                    parser,
                    result,
                    observed=observed,
                    read_observed=_read_all_of(result, before[2], observed[2]),
                )
            )
        except CompressedCaptureLimitError as err:
            ready.append(
                PreparedRawSource(
                    item,
                    parser,
                    None,
                    str(err),
                    observed=before,
                    unsupported_limit=str(err),
                )
            )
        except Exception as err:
            if observer.observe(err, "prepare_raw_sources"):
                raise
            ready.append(PreparedRawSource(item, parser, None, str(err), observed=observed))
    return tuple(ready)


@dataclass(frozen=True)
class RawRunRecord:
    """The daemon run a raw turn completes, recorded with the turn's retirement."""

    attempt: RunAttempt
    scope: RunScope


@dataclass(frozen=True)
class SettledSource:
    item: SourceFile
    error: None = field(default=None, init=False)


@dataclass(frozen=True)
class UnsettledSource:
    item: SourceFile
    error: str | None

    @property
    def reason(self) -> str:
        return self.error or "captured source generation remains pending"


type RawSourceOutcome = SettledSource | UnsettledSource


@dataclass(frozen=True)
class SettledGeneration:
    path: SourcePath
    generation: int

    def __post_init__(self) -> None:
        assert self.generation > 0, "settled generation must have been captured"


@dataclass(frozen=True)
class UnsettledGeneration:
    path: SourcePath
    generation: int | None
    reason: str


type GenerationReceipt = SettledGeneration | UnsettledGeneration


@dataclass(frozen=True)
class RawCommitResult:
    receipts: tuple[GenerationReceipt, ...] = ()
    changed: int = 0
    searchable_changed: bool = False
    sources: tuple[RawSourceOutcome, ...] = ()
    publication: Publication = field(default_factory=lambda: Publication("nothing"))
    migration_running: bool = False


def commit_prepared_raw_sources(
    prepared: tuple[PreparedRawSource, ...],
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    request: RawIndexRequest | None = None,
    run_record: RawRunRecord | None = None,
    attempt_publication: bool = True,
) -> RawCommitResult:
    with StandaloneLifetime().lease(conn) as lease:
        return commit_prepared_raw_sources_on(
            lease,
            prepared=prepared,
            config=config,
            request=request,
            run_record=run_record,
            attempt_publication=attempt_publication,
        )


@measured(Stage.RAW_COMMIT)
def commit_prepared_raw_sources_on(
    lease: DbLease,
    prepared: tuple[PreparedRawSource, ...],
    config: AppConfig,
    *,
    request: RawIndexRequest | None = None,
    run_record: RawRunRecord | None = None,
    attempt_publication: bool = True,
    migrating: bool | None = None,
    sidecar_session: SidecarPublicationSession | None = None,
    retire_publication: bool = True,
) -> RawCommitResult:
    return lease.call(
        "commit_prepared_raw_sources",
        lambda conn: _commit_prepared_raw_sources(
            lease,
            conn=conn,
            prepared=prepared,
            config=config,
            request=request,
            run_record=run_record,
            attempt_publication=attempt_publication,
            migrating=migrating,
            sidecar_session=sidecar_session,
            retire_publication=retire_publication,
        ),
    )


def _commit_prepared_raw_sources(
    lease: DbLease,
    prepared: tuple[PreparedRawSource, ...],
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    request: RawIndexRequest | None = None,
    run_record: RawRunRecord | None = None,
    attempt_publication: bool = True,
    migrating: bool | None = None,
    sidecar_session: SidecarPublicationSession | None = None,
    retire_publication: bool = True,
) -> RawCommitResult:
    """Produce the finite capture, then acknowledge its one completion separately."""
    if is_paused(config):
        return RawCommitResult()
    assert len(prepared) <= 2, "a raw turn commits at most two prepared captures"
    scope = run_record.scope if run_record is not None else None
    if scope is not None and prepared:
        # The declared scope is this finite captured batch, not the root census.
        scope.declare_sources(
            SourceBatch(
                tuple(
                    SourcePath(capture.item.source, capture.item.source_path)
                    for capture in prepared
                )
            )
        )
        scope.inventory_completed()
        for capture in prepared:
            if capture.error is not None or capture.result is None:
                scope.incomplete(capture.error or "source capture is missing")
            elif not capture.result.reached_end or any(
                diagnostic.kind != "unsupported_record" for diagnostic in capture.result.diagnostics
            ):
                scope.incomplete("a selected parser capture is incomplete")
    started = time.monotonic()
    try:
        result = _commit_raw_content(
            lease,
            conn=conn,
            prepared=prepared,
            config=config,
            request=request,
            scope=scope,
            attempt_publication=attempt_publication,
            migrating=migrating,
            sidecar_session=sidecar_session,
        )
    except asyncio.CancelledError as origin:
        if scope is not None:
            scope.cancel("cancelled: raw producer was interrupted")
        _report_raw_failure(lease, config, run_record, origin)
        raise
    except Exception as origin:
        _report_raw_failure(lease, config, run_record, origin)
        raise
    publication = result.publication
    sources = result.sources
    committed = result.changed
    searchable_changed = result.searchable_changed
    duration = time.monotonic() - started
    receipts: tuple[GenerationReceipt, ...] = ()
    if run_record is not None:
        receipts = complete_raw_turn_on(
            lease,
            config=config,
            prepared=prepared,
            sources=sources,
            changed=committed,
            searchable_changed=searchable_changed,
            duration=duration,
            publication=publication,
            run_record=run_record,
            scope_already_declared=True,
        )
    elif retire_publication and publication.applied:
        with lease.transaction("source_commit:retirement") as transaction:
            publication.retire_on(transaction)
    return RawCommitResult(
        receipts=receipts,
        changed=committed,
        searchable_changed=searchable_changed,
        sources=sources,
        publication=publication,
        migration_running=result.migration_running,
    )


def complete_raw_turn_on(
    lease: DbLease,
    *,
    config: AppConfig,
    prepared: tuple[PreparedRawSource, ...],
    sources: tuple[RawSourceOutcome, ...],
    changed: int,
    searchable_changed: bool,
    duration: float,
    publication: Publication,
    run_record: RawRunRecord,
    scope_already_declared: bool = False,
) -> tuple[GenerationReceipt, ...]:
    """Acknowledge one raw turn's completion and retire its published keyword intents once."""
    scope = run_record.scope
    if not scope_already_declared and prepared:
        scope.declare_sources(
            SourceBatch(
                tuple(
                    SourcePath(capture.item.source, capture.item.source_path)
                    for capture in prepared
                )
            )
        )
        scope.inventory_completed()
        for capture in prepared:
            if capture.error is not None or capture.result is None:
                scope.incomplete(capture.error or "source capture is missing")
            elif not capture.result.reached_end or any(
                diagnostic.kind != "unsupported_record" for diagnostic in capture.result.diagnostics
            ):
                scope.incomplete("a selected parser capture is incomplete")
    elif not scope_already_declared:
        scope.inventory_completed()
    for source in sources:
        if isinstance(source, UnsettledSource):
            scope.incomplete(source.reason)
    if config.fts.backend == "duckdb" and config.fts.fields and searchable_changed:
        scope.incomplete("the captured scope still needs its DuckDB keyword rebuild")
    failed = sum(source.error is not None for source in sources)
    record = RunRecord(
        run_record.attempt.run_kind,
        run_record.attempt.attempted_at,
        IndexRunCounts(
            total=len(prepared),
            indexed=changed,
            changed=changed,
            skipped=max(0, len(prepared) - changed - failed),
            failed=failed,
            total_seconds=duration,
        ),
        RunContext(),
    )
    acknowledged = record_completion_on(
        lease,
        run_record.attempt.permit,
        scope.prepare(record, publication),
        data_dir=config.data_dir,
    )
    memberships = {membership.path: membership for membership in acknowledged.memberships}
    member_receipts: list[GenerationReceipt] = []
    for capture, source in zip(prepared, sources, strict=True):
        path = SourcePath(capture.item.source, capture.item.source_path)
        membership = memberships[path]
        reason = None
        if capture.error is not None or capture.result is None:
            reason = capture.error or "source capture is missing"
        elif not capture.result.reached_end or any(
            diagnostic.kind != "unsupported_record" for diagnostic in capture.result.diagnostics
        ):
            reason = "a selected parser capture is incomplete"
        elif isinstance(source, UnsettledSource):
            reason = source.reason
        elif isinstance(membership, PendingKeywords):
            reason = membership.reason
        member_receipts.append(
            SettledGeneration(path, capture.item.desired_generation)
            if reason is None
            else UnsettledGeneration(path, capture.item.desired_generation, reason)
        )
    return tuple(member_receipts)


def _report_raw_failure(
    lease: DbLease, config: AppConfig, run: RawRunRecord | None, origin: BaseException
) -> None:
    if (
        lease.observe(origin, "source_commit:producer")
        or run is None
        or lease.completion_unresolved
    ):
        return
    completion = (
        Cancelled(run.attempt.record(), "cancelled: raw producer was interrupted")
        if isinstance(origin, asyncio.CancelledError)
        else Failed(run.attempt.record(), str(origin))
    )
    try:
        record_completion_on(lease, run.attempt.permit, completion, data_dir=config.data_dir)
    except BaseException as reporting:
        report_completion_failure(lease.observer, origin, reporting, "source_commit")


def _commit_raw_content(
    lease: DbLease,
    *,
    conn: duckdb.DuckDBPyConnection,
    prepared: tuple[PreparedRawSource, ...],
    config: AppConfig,
    request: RawIndexRequest | None,
    scope: RunScope | None,
    attempt_publication: bool,
    migrating: bool | None = None,
    sidecar_session: SidecarPublicationSession | None = None,
) -> RawCommitResult:
    turn = OwnedKeywordTurn.for_config(lease, config)
    from recall.db.source_files import source_key as catalog_key
    from recall.services.index_migration import (
        mark_captured_complete_in_tx,
        migration_running,
        require_original_backup,
    )

    # A migration starts and completes in writer turns of its own, never inside this one.
    if migrating is None:
        migrating = migration_running(conn)
    if migrating:
        require_original_backup(conn, config)
    catalog = SourceCatalog(conn, clock=time.time)
    committed = 0
    searchable_changed = False
    known_outcomes: dict[str, RawSourceOutcome] = {}

    for capture in prepared:
        if is_paused(config):
            if scope is not None:
                scope.incomplete("reconciliation paused before the captured batch settled")
            break
        item = capture.item
        item_key = catalog_key(item.source, item.source_path)
        deferred_observation: tuple[str, str, SourceSignature] | None = None
        try:
            current = catalog.get(item.source, item.source_path, include_payload=False)
            if current is None or (
                current.committed_generation != item.committed_generation
                or current.session_id != item.session_id
                or current.content_epoch != item.content_epoch
                or current.committed_offset != item.committed_offset
                or current.committed_prefix_sha256 != item.committed_prefix_sha256
            ):
                raise RuntimeError("committed source generation changed during preparation")
            if capture.unsupported_limit is not None:
                if current.desired_generation != item.desired_generation:
                    continue
                try:
                    after = capture_path(capture.parser, SourcePath(item.source, item.source_path))
                except FileNotFoundError:
                    continue
                except OSError:
                    catalog.fail(item.source, item.source_path, capture.unsupported_limit, {})
                    continue
                if capture.observed is not None and after[2] != capture.observed[2]:
                    observe_path(capture.parser, after, conn=conn)
                    continue
                # If the file grew/changed before preparation and before a catalog
                # observation (e.g. a reopened unsupported_record park that later
                # crossed the 96 MiB ceiling), record the observed physical
                # signature first so desired_generation advances above
                # committed_generation and the row never reads as SOURCE_CURRENT.
                park_generation = item.desired_generation
                if current.signature != after[2]:
                    current = observe_path(capture.parser, after, conn=conn)
                    park_generation = current.desired_generation
                catalog.defer_unsupported(
                    item.source,
                    item.source_path,
                    {
                        "records": [
                            {
                                "kind": "unsupported_limit",
                                "detail": capture.unsupported_limit,
                                "byte_offset": 0,
                            }
                        ]
                    },
                    parser_revision=parser_revision(type(capture.parser)),
                    expected_generation=park_generation,
                )
                continue
            if (
                capture.observed is not None
                and current.desired_generation == item.desired_generation
            ):
                # Carry the capture's observation forward only if the catalog has
                # not seen a later change. An older verified generation can commit
                # while later appends remain pending; observations never move back.
                # Prefix validation below still rejects growth plus a prefix edit.
                if current.missing or current.signature != capture.observed[2]:
                    if (
                        capture.read_observed
                        and capture.error is None
                        and capture.result is not None
                    ):
                        deferred_observation = capture.observed
                    else:
                        current = observe_path(capture.parser, capture.observed, conn=conn)
                        if capture.read_observed:
                            item = current
                elif capture.read_observed:
                    item = current
            elif (
                capture.observed is not None
                and capture.read_observed
                and not current.missing
                and current.signature == capture.observed[2]
                and capture.result is not None
                and not capture.result.is_full_parse
                and current.has_checkpoint
            ):
                # A write observed while this source waited in the turn's batch
                # was already read by preparation; acknowledge its generation so
                # the same bytes are not committed a second time. A reparse
                # request raises the same generation but clears the resume proof
                # (REQ-INDEX-025): without the proof the source stays owed.
                item = current
            if capture.error is not None or capture.result is None:
                raise RuntimeError(capture.error or "raw preparation produced no capture")
            # A current parked source may have been explicitly reopened to
            # refresh an older diagnostic. Its bytes are current, but that
            # requested publication must still carry the captured diagnostic.
            if current.current and current.last_error is None and deferred_observation is None:
                continue

            def acknowledge(
                session: Session,
                result: ParseResult,
                rewrite: bool,
                *,
                source: SourceFile = item,
                current_row: SourceFile = current,
                obs: tuple[str, str, SourceSignature] | None = deferred_observation,
                key_for_outcome: str = item_key,
                prepared_item: SourceFile = capture.item,
                revision: str = parser_revision(type(capture.parser)),
            ) -> None:
                nonlocal deferred_observation
                prefix = result.committed_prefix_sha256
                if prefix is None:
                    raise RuntimeError("raw reconciliation requires a captured prefix digest")
                boundary = result.normalization_checkpoint
                checkpoint = boundary.proven(prefix) if boundary is not None else None
                # Only a full parse opens a usage scope. A suffix carries the one
                # its own checkpoint named, so a chunk stores the state its cut
                # was judged on.
                if checkpoint is not None and isinstance(result.claude_usage, ClaudeUsageFull):
                    checkpoint = claude_usage.bind_checkpoint(conn, session.id, checkpoint)
                if source.session_id != session.id:
                    catalog.bind_session(source.source, source.source_path, session.id)
                ack_gen = (
                    source.desired_generation if result.reached_end else source.committed_generation
                )
                if not catalog.acknowledge(
                    source.source,
                    source.source_path,
                    ack_gen,
                    result.next_byte_offset,
                    prefix,
                    semantic_rewrite=rewrite,
                    # The proof rides in the acknowledgement that commits the
                    # rows it describes, so no later turn can read one beside
                    # an offset it does not belong to (REQ-INDEX-025).
                    checkpoint=storable_checkpoint(checkpoint, path=Path(source.source_path))
                    if checkpoint is not None
                    else None,
                    full_parse=result.is_full_parse,
                    current=current_row,
                    observed=(obs[0], obs[2]) if obs is not None else None,
                    acknowledge_observed=obs is not None and result.reached_end,
                ):
                    raise RuntimeError("catalog generation changed before acknowledgement")
                deferred_observation = None
                effective_gen = (
                    ack_gen + 1
                    if obs is not None
                    and result.reached_end
                    and (
                        current_row.signature is None
                        or content_identity(current_row.signature) != content_identity(obs[2])
                    )
                    else ack_gen
                )
                # The park rides in the same transaction, so committed bytes
                # and their parser limitation become visible together. A
                # bounded chunk is not parked, because the rest of its suffix
                # is still owed; its checkpoint carries the diagnostics to the
                # chunk that reaches the end. The catalog likewise refuses to
                # park a source it has seen change since this capture.
                owes_suffix = not result.is_full_parse and not result.reached_end
                if result.diagnostics and not owes_suffix:
                    details = diagnostic_payload(result.diagnostics)
                    if any(d.is_unsupported_record for d in result.diagnostics):
                        catalog.defer_unsupported(
                            source.source,
                            source.source_path,
                            details,
                            parser_revision=revision,
                            expected_generation=effective_gen,
                        )
                    else:
                        catalog.defer_until_changed(
                            source.source,
                            source.source_path,
                            "incomplete capture",
                            {**details, "parser_revision": revision},
                            expected_generation=effective_gen,
                        )
                if result.reached_end and migrating:
                    mark_captured_complete_in_tx(
                        conn, catalog_key(source.source, source.source_path)
                    )
                if effective_gen >= prepared_item.desired_generation:
                    known_outcomes[key_for_outcome] = SettledSource(prepared_item)

            result = index_single_session_on(
                lease,
                Path(item.source_path),
                capture.parser,
                config,
                lightweight_context=True,
                turn=turn,
                on_commit=acknowledge,
                prepared_result=capture.result,
                host=request.host if request else None,
                context_counts=request.context if request else None,
                known_session_id=current.session_id,
            )
            committed += int(result.changed)
            searchable_changed = searchable_changed or result.searchable_changed
        except StoredPrefixRewritten:
            if deferred_observation is not None:
                observe_path(capture.parser, deferred_observation, conn=conn)
            # Nothing was published, and no later suffix can be either. Asking
            # for an explicit reparse keeps the source owed without an error or
            # a retry delay, and makes its next turn a full parse.
            logger.info("stored prefix rewritten, reparsing in full path=%s", item.source_path)
            catalog.force_reconcile(item.source, item.source_path)
        except Exception as err:
            if deferred_observation is not None:
                observe_path(capture.parser, deferred_observation, conn=conn)
            if lease.observe(err, "source_commit"):
                raise
            # An unsupported record alone never rejects a capture, so the
            # error names what did and the source stays retryable.
            details = diagnostic_payload(capture.result.diagnostics) if capture.result else {}
            if isinstance(err, claude_usage.UnprovedClaudeScope):
                # Leave the old acknowledgement intact, but require preparation
                # from zero on the next turn. No file parse occurs in the writer.
                conn.execute(
                    "UPDATE source_files SET normalization_checkpoint = NULL WHERE source_key = ?",
                    [catalog_key(item.source, item.source_path)],
                )
            catalog.fail(item.source, item.source_path, str(err), details)
    publication = turn.publish(attempt=attempt_publication, sidecar_session=sidecar_session)
    sources = tuple(
        known_outcomes.get(catalog_key(capture.item.source, capture.item.source_path))
        or _raw_source_outcome(catalog, capture.item)
        for capture in prepared
    )
    return RawCommitResult(
        changed=committed,
        searchable_changed=searchable_changed,
        sources=sources,
        publication=publication,
        migration_running=migrating,
    )


def _raw_source_outcome(catalog: SourceCatalog, prepared: SourceFile) -> RawSourceOutcome:
    outcome = catalog.outcome(prepared.source, prepared.source_path)
    if outcome is None:
        return UnsettledSource(prepared, "source disappeared from catalog")
    committed_generation, last_error = outcome
    if committed_generation >= prepared.desired_generation:
        # Published. A park the acknowledgement recorded (an unsupported
        # record, a torn tail) describes the source, not this attempt.
        return SettledSource(prepared)
    return UnsettledSource(prepared, last_error)
