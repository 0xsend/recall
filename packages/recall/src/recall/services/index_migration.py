"""Versioned historical index migration, separate from normal reconciliation."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import batched
from pathlib import Path
from typing import Literal, TypedDict

import duckdb

from recall.core.config import AppConfig
from recall.core.durability import sync_directory
from recall.core.failure_observation import FailureObserver, rollback_on_failure
from recall.core.time import utcnow_naive
from recall.core.transcripts import physical_leaf_spelling, plain_transcript_path, transcript_file
from recall.db.connection import (
    STORAGE_VERSION,
    connect_existing_owned,
    storage_upgrade_needed,
    storage_version,
)
from recall.db.lease import DbLifetime, StandaloneLifetime, owned_connection
from recall.db.mutations import execute_count
from recall.db.read_snapshot import SCHEMA_MISMATCH_ERRORS
from recall.db.repair import FENCE_VERSION
from recall.db.schema import INDEX_MIGRATION_VERSION, SCHEMA_VERSION
from recall.db.source_files import (
    SOURCE_CURRENT,
    SOURCE_PARKED_UNSUPPORTED_LIMIT,
    SourceCatalog,
    SourceFile,
)
from recall.db.source_files import (
    source_key as catalog_key,
)
from recall.db.source_keywords import KEYWORD_OWNERS
from recall.parsers import SessionParser, all_parsers
from recall.parsers.discovery import DiscoveryScope
from recall.parsers.revision import parser_revision
from recall.services.migration_backup import UnqualifiedBackup, access_backup, original_backup
from recall.services.reconciler import CapturedSource, capture_source_observation
from recall.services.recovery_admission import RecoveryAdmission, offline_file_lifetime
from recall.services.recreation import (
    consistent_backup,
    preserve_failed_set,
    restore_consistent_backup,
)

_SPELLING_PAGE_SIZE = 256
_PARK_PARSER_REVISION = "json_extract_string(source_files.diagnostics, '$.parser_revision')"

Phase = Literal["idle", "backup", "running", "verifying", "failed"]


class _JobState(TypedDict):
    phase: Phase
    backup_path: str | None
    captured_count: int
    completed_count: int
    started_at: datetime | None
    error: str | None
    target_version: int
    storage_target: str | None
    storage_attempt: int


@dataclass(frozen=True)
class IndexMigrationStatus:
    phase: Phase
    applied_version: int
    target_version: int
    captured: int
    completed: int
    remaining: int
    backup_path: str | None
    started_at: datetime | None
    error: str | None
    eligible: bool
    storage_version: str | None
    storage_target: str | None
    storage_attempt: int
    storage_eligible: bool


@dataclass(frozen=True)
class StorageMigrationPlan:
    operation_id: str
    plan_id: str
    db_path: str
    desired_storage_version: str
    migration: IndexMigrationStatus


def plan_storage_migration(
    conn: duckdb.DuckDBPyConnection, config: AppConfig
) -> StorageMigrationPlan:
    """Inspect the singleton format operation and bind its file/job generation."""
    status = migration_status(conn)
    if status.phase != "idle":
        require_original_backup(conn, config)
    path = config.db_path.resolve()
    stat = path.stat()
    operation = hashlib.sha256(f"{path}:{STORAGE_VERSION}".encode()).hexdigest()[:32]
    generation = (
        operation,
        stat.st_dev,
        stat.st_ino,
        status.storage_version,
        status.applied_version,
        status.phase,
        status.backup_path,
        str(status.started_at),
        status.captured,
        status.storage_attempt,
    )
    digest = hashlib.sha256(json.dumps(generation).encode()).hexdigest()
    return StorageMigrationPlan(operation, digest, str(path), STORAGE_VERSION, status)


def applied_version(conn: duckdb.DuckDBPyConnection) -> int:
    row = conn.execute(
        "SELECT index_migration_version FROM runtime_state WHERE singleton"
    ).fetchone()
    if row is None or row[0] is None:
        return 0
    return int(row[0])


def is_eligible(conn: duckdb.DuckDBPyConnection) -> bool:
    job = _job(conn)
    if job["phase"] != "idle" and job["captured_count"] > 0:
        return True
    return applied_version(conn) < INDEX_MIGRATION_VERSION


def migration_status(conn: duckdb.DuckDBPyConnection) -> IndexMigrationStatus:
    job = _job(conn)
    captured = int(job["captured_count"])
    completed = int(job["completed_count"])
    remaining = max(0, captured - completed)
    applied = applied_version(conn)
    current_storage = storage_version(conn)
    return IndexMigrationStatus(
        phase=job["phase"],
        applied_version=applied,
        target_version=INDEX_MIGRATION_VERSION,
        captured=captured,
        completed=completed,
        remaining=remaining,
        backup_path=job["backup_path"],
        started_at=job["started_at"],
        error=job["error"],
        eligible=is_eligible(conn),
        storage_version=current_storage,
        storage_target=job["storage_target"],
        storage_attempt=job["storage_attempt"],
        storage_eligible=storage_upgrade_needed(current_storage),
    )


def migration_running(conn: duckdb.DuckDBPyConnection) -> bool:
    """Whether captured sources still owe a reparse; `migration_status` has the detail."""
    row = conn.execute("SELECT phase FROM index_migration_jobs WHERE singleton").fetchone()
    if row is None:
        return _job(conn)["phase"] == "running"
    return row[0] == "running"


def captured_keys(conn: duckdb.DuckDBPyConnection) -> tuple[str, ...]:
    rows = conn.execute(
        "SELECT source_key FROM index_migration_scope ORDER BY source_key"
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def begin_migration(
    conn: duckdb.DuckDBPyConnection, config: AppConfig, *, observer: FailureObserver
) -> IndexMigrationStatus:
    from recall.services.coordinator import is_paused

    if is_paused(config):
        raise RuntimeError("reconciliation is paused")
    job = _job(conn)
    if job["phase"] != "idle":
        require_original_backup(conn, config)
        if job["captured_count"] == 0:
            raise RuntimeError("storage maintenance must complete before index migration")
        target = STORAGE_VERSION if storage_upgrade_needed(storage_version(conn)) else None
        conn.execute(
            """UPDATE index_migration_jobs SET phase='running', error=NULL,
                   storage_target=COALESCE(storage_target, ?) WHERE singleton""",
            [target],
        )
        return migration_status(conn)
    if not is_eligible(conn):
        raise RuntimeError("index migration is not eligible")

    backup = _create_backup(conn, config, kind="index-migration", observer=observer)
    conn.execute("BEGIN")
    with rollback_on_failure(observer, "index_migration", lambda: conn.execute("ROLLBACK")):
        conn.execute("DELETE FROM index_migration_scope")
        conn.execute(
            """INSERT INTO index_migration_scope (source_key, source, source_path, completed)
               SELECT source_key, source, source_path, FALSE
               FROM source_files WHERE NOT missing"""
        )
        catalog = SourceCatalog(conn, clock=_now)
        requests = [
            (str(source), str(path))
            for source, path in conn.execute(
                "SELECT source, source_path FROM index_migration_scope ORDER BY source_key"
            ).fetchall()
        ]
        for batch in batched(requests, 256):
            catalog.force_reconcile_batch(batch)
        captured = conn.execute("SELECT COUNT(*) FROM index_migration_scope").fetchone()
        assert captured is not None
        captured_count = int(captured[0])
        if captured_count <= 0:
            raise RuntimeError("captured scope is empty")
        target = STORAGE_VERSION if storage_upgrade_needed(storage_version(conn)) else None
        conn.execute(
            """UPDATE index_migration_jobs
               SET phase = 'running', backup_path = ?, captured_count = ?, completed_count = 0,
                   error = NULL, target_version = ?, started_at = ?,
                   storage_target = ?, storage_attempt = 0
               WHERE singleton""",
            [str(backup), captured_count, INDEX_MIGRATION_VERSION, utcnow_naive(), target],
        )
        conn.execute("COMMIT")
    return migration_status(conn)


def begin_storage_migration(
    conn: duckdb.DuckDBPyConnection, config: AppConfig, *, observer: FailureObserver
) -> IndexMigrationStatus:
    """Capture explicit storage intent after backup, without authorizing a reparse."""
    job = _job(conn)
    if job["phase"] != "idle":
        require_original_backup(conn, config)
        phase = "running" if job["captured_count"] else "verifying"
        conn.execute(
            """UPDATE index_migration_jobs SET storage_target = ?, phase = ?, error = NULL
               WHERE singleton""",
            [job["storage_target"] or STORAGE_VERSION, phase],
        )
        return migration_status(conn)
    if not storage_upgrade_needed(storage_version(conn)):
        return migration_status(conn)
    backup = _create_backup(conn, config, kind="storage-migration", observer=observer)
    conn.execute(
        """UPDATE index_migration_jobs SET target_version = ?, phase = 'verifying',
               backup_path = ?, captured_count = 0, completed_count = 0,
               started_at = ?, error = NULL,
               storage_target = ?, storage_attempt = 0 WHERE singleton""",
        [applied_version(conn), str(backup), utcnow_naive(), STORAGE_VERSION],
    )
    return migration_status(conn)


def perform_storage_transition(config: AppConfig) -> None:
    perform_storage_transition_owned(config, lifetime=StandaloneLifetime())


def perform_storage_transition_owned(config: AppConfig, *, lifetime: DbLifetime) -> None:
    """Convert under exclusive file ownership; the caller closes/reopens shared handles.

    A durable attempt transition creates legitimate maintenance WAL even after
    interruption. A requested ATTACH tag alone is not proof of persisted format.
    The owner must reopen normally and verify the persisted format afterward.
    """
    admission = RecoveryAdmission(config, lifetime)
    with owned_connection(
        lifetime,
        "storage_inspect",
        lambda: admission.open_preserving(read_only=True),
    ) as lease:
        job = lease.call("storage_intent", _job)
        lease.call("storage_original_backup", lambda conn: require_original_backup(conn, config))
        if job["phase"] == "idle" or job["storage_target"] != STORAGE_VERSION:
            raise RuntimeError("no active fixed-format storage maintenance intent")
        if not storage_upgrade_needed(lease.call("storage_version", storage_version)):
            return
    with owned_connection(
        lifetime,
        "storage_transition",
        lambda: admission.open_preserving(read_only=False, storage_target=STORAGE_VERSION),
    ) as lease:
        lease.call(
            "storage_attempt",
            lambda conn: conn.execute(
                """UPDATE index_migration_jobs SET storage_attempt = storage_attempt + 1,
                   error = NULL WHERE singleton"""
            ).fetchone(),
        )
        lease.call(
            "storage_checkpoint", lambda conn: conn.execute("CHECKPOINT maintenance").fetchone()
        )


def mark_captured_complete_in_tx(
    conn: duckdb.DuckDBPyConnection,
    source_key: str,
    *,
    refresh_indexed_at: bool = True,
) -> None:
    """Mark one captured migration source complete inside an already-open transaction.

    When ``refresh_indexed_at`` is true, refreshes ``session_state.indexed_at``
    to naive UTC on the ``FALSE -> TRUE`` transition so even legacy sessions
    whose other columns hit the no-op guard (e.g. timestamp-less sessions)
    finish version-2 migration with UTC ``indexed_at`` without touching any
    secondary ART index. Capture-limit park settlement passes
    ``refresh_indexed_at=False`` because no content was indexed.
    """
    # A rebind can require a reparse while an earlier generation is in flight.
    # Only a current raw acknowledgement can discharge the transferred work.
    current_alias = f"AND (scope.source_key = files.source_key OR ({SOURCE_CURRENT}))"
    changed = execute_count(
        conn,
        f"""UPDATE index_migration_scope scope SET completed = TRUE
            FROM source_files files
            WHERE files.source_key = ?
              AND scope.source = files.source AND scope.source_path = files.source_path
              AND NOT scope.completed
              {current_alias if refresh_indexed_at else ""}""",
        [source_key],
    )
    if changed == 0:
        return
    if refresh_indexed_at:
        conn.execute(
            """UPDATE session_state SET indexed_at = ?
               WHERE session_id = (
                   SELECT session_id FROM source_files WHERE source_key = ?
               )""",
            [utcnow_naive(), source_key],
        )
    conn.execute(
        """UPDATE index_migration_jobs
           SET completed_count = (
               SELECT COUNT(*) FROM index_migration_scope WHERE completed
           )
           WHERE singleton"""
    )


def _settle_limit_parked_scope(
    conn: duckdb.DuckDBPyConnection, *, observer: FailureObserver
) -> int:
    """Settle open captured keys actively limit-parked under the current parser.

    Private to ``maybe_complete_migration`` so park settlement always runs
    behind its running-phase, pause-deferral, original-backup, and
    storage-target boundaries (REQ-RECON-012, REQ-RECON-014, REQ-RECON-033).
    """
    revisions = [(parser.source.value, parser_revision(type(parser))) for parser in all_parsers()]
    placeholders = ", ".join("(?, ?)" for _ in revisions)
    keys = [
        str(row[0])
        for row in conn.execute(
            f"""SELECT DISTINCT source_files.source_key
                FROM index_migration_scope scope
                JOIN source_files USING (source, source_path)
                JOIN (VALUES {placeholders}) AS parser(source, revision)
                  ON source_files.source = parser.source
                WHERE NOT scope.completed AND ({SOURCE_PARKED_UNSUPPORTED_LIMIT})
                  AND {_PARK_PARSER_REVISION} = parser.revision
                ORDER BY source_files.source_key""",
            [value for revision in revisions for value in revision],
        ).fetchall()
    ]
    if not keys:
        return 0
    conn.execute("BEGIN")
    with rollback_on_failure(observer, "index_migration", lambda: conn.execute("ROLLBACK")):
        for key in keys:
            mark_captured_complete_in_tx(conn, key, refresh_indexed_at=False)
        conn.execute("COMMIT")
    return len(keys)


def _observed_spelling(
    catalog: SourceCatalog, parser: SessionParser, scope: DiscoveryScope, path: str
) -> SourceFile | None:
    """Return the covering walk's observation of the same physical leaf."""
    try:
        original = Path(path)
        physical = transcript_file(original)
        corrected = physical_leaf_spelling(physical)
        if corrected == physical:
            return None
        location = scope.locate(original)
        canonical = location.path
        if canonical != plain_transcript_path(corrected) or transcript_file(canonical) != corrected:
            return None
        destination = catalog.get(scope.source, str(canonical))
        if destination is None or destination.missing:
            return None
        observation = capture_source_observation(
            parser, canonical, location.root, corrected, corrected.lstat()
        )
        if (
            isinstance(observation, CapturedSource)
            and destination.signature == observation.signature
            and physical_leaf_spelling(physical) == corrected
        ):
            return destination
    except OSError:
        # The next complete walk can retry unavailable or racing paths.
        return None
    return None


def _rebind_missing_spellings(
    conn: duckdb.DuckDBPyConnection,
    parser: SessionParser,
    scope: DiscoveryScope,
    *,
    observer: FailureObserver,
) -> None:
    catalog = SourceCatalog(conn, clock=_now)
    revision = parser_revision(type(parser))
    after_path = ""
    while page := conn.execute(
        """SELECT DISTINCT scope.source_path
           FROM index_migration_scope scope
           JOIN source_files USING (source, source_path)
           WHERE scope.source = ? AND scope.source_path > ?
             AND NOT scope.completed AND source_files.missing
           ORDER BY scope.source_path LIMIT ?""",
        [scope.source, after_path, _SPELLING_PAGE_SIZE],
    ).fetchall():
        after_path = str(page[-1][0])
        for (path,) in page:
            destination = _observed_spelling(catalog, parser, scope, path)
            if destination is None:
                continue
            key = catalog_key(scope.source, destination.source_path)
            conn.execute("BEGIN")
            with rollback_on_failure(observer, "index_migration", lambda: conn.execute("ROLLBACK")):
                receipt = conn.execute(
                    f"""SELECT EXISTS (
                            SELECT 1 FROM index_migration_scope
                            WHERE source = ? AND source_path = ? AND completed
                        ), EXISTS (
                            SELECT 1 FROM index_migration_scope
                            WHERE source = ? AND source_path = ? AND NOT completed
                        ), (({SOURCE_PARKED_UNSUPPORTED_LIMIT}) AND {_PARK_PARSER_REVISION} = ?)
                        FROM source_files WHERE source_key = ?""",
                    [
                        scope.source,
                        destination.source_path,
                        scope.source,
                        destination.source_path,
                        revision,
                        key,
                    ],
                ).fetchone()
                assert receipt is not None
                verified, pending, park = receipt
                conn.execute(
                    """UPDATE index_migration_scope SET source_path = ?
                       WHERE source = ? AND source_path = ? AND NOT completed""",
                    [destination.source_path, scope.source, path],
                )
                if verified and destination.current:
                    mark_captured_complete_in_tx(conn, key, refresh_indexed_at=False)
                elif not pending and not park:
                    # The binding itself records that the destination owns
                    # this work, including when another alias binds next.
                    catalog.force_reconcile(scope.source, destination.source_path)
                conn.execute("COMMIT")


def mark_captured_complete(conn: duckdb.DuckDBPyConnection, source_key: str) -> None:
    """Atomically mark one captured migration source complete for standalone callers."""
    conn.execute("BEGIN")
    try:
        mark_captured_complete_in_tx(conn, source_key)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def complete_storage_migration(conn: duckdb.DuckDBPyConnection) -> None:
    """Finish a format-only job after the owner reopens the database."""
    status = migration_status(conn)
    assert status.storage_target is not None and status.captured == 0
    if status.storage_version is None or storage_upgrade_needed(
        status.storage_version, status.storage_target
    ):
        raise RuntimeError("persisted storage format has not been verified")
    conn.execute(
        """UPDATE index_migration_jobs
           SET phase = 'idle', error = NULL, completed_count = 0 WHERE singleton"""
    )


def maybe_complete_migration(
    conn: duckdb.DuckDBPyConnection,
    config: AppConfig,
    *,
    keyword_index_ready: bool,
    observer: FailureObserver,
    inventory: tuple[SessionParser, DiscoveryScope] | None = None,
) -> IndexMigrationStatus:
    """Evaluate the captured scope in the writer turn that verified keyword readiness."""
    from recall.services.coordinator import is_paused

    status = migration_status(conn)
    if status.phase != "running" or status.captured <= 0 or is_paused(config):
        return status
    require_original_backup(conn, config)
    if status.storage_target is not None and (
        status.storage_version is None
        or storage_upgrade_needed(status.storage_version, status.storage_target)
    ):
        return status
    if status.remaining > 0 and inventory is not None:
        _rebind_missing_spellings(conn, *inventory, observer=observer)
        status = migration_status(conn)
    if status.remaining > 0 and _settle_limit_parked_scope(conn, observer=observer) > 0:
        status = migration_status(conn)
    if status.remaining > 0 or not keyword_index_ready:
        return status
    if not _captured_catalog_current(conn):
        return status
    if config.fts.backend == "sqlite_sidecar" and _captured_keyword_intents_pending(conn):
        return status

    completed_target = _job(conn)["target_version"]
    if completed_target <= 0:
        raise RuntimeError("active index migration has no valid target version")
    conn.execute("BEGIN")
    with rollback_on_failure(observer, "index_migration", lambda: conn.execute("ROLLBACK")):
        conn.execute(
            """UPDATE runtime_state
               SET index_migration_version = GREATEST(COALESCE(index_migration_version, 0), ?)
               WHERE singleton""",
            [completed_target],
        )
        conn.execute("DELETE FROM index_migration_scope")
        conn.execute(
            """UPDATE index_migration_jobs
               SET phase = 'idle', error = NULL, completed_count = captured_count
               WHERE singleton"""
        )
        conn.execute("COMMIT")
    return migration_status(conn)


def _captured_keyword_intents_pending(conn: duckdb.DuckDBPyConnection) -> bool:
    row = conn.execute(
        f"""WITH {KEYWORD_OWNERS}, captured_sources AS (
                SELECT source_key FROM index_migration_scope
                UNION ALL
                SELECT files.source_key
                FROM index_migration_scope JOIN source_files files USING (source, source_path)
            )
            SELECT unknown OR EXISTS (
                SELECT 1 FROM keyword_owners owners
                JOIN source_files files USING (session_id)
                JOIN captured_sources USING (source_key)
            )
            FROM unattributed"""
    ).fetchone()
    assert row is not None
    return bool(row[0])


def rollback_migration(config: AppConfig, *, preserve: Path) -> Path:
    """Restore same-schema migration files into a held, non-authoritative state.

    The caller names a unique archive outside the data directory. All failed
    files and pinned restore inputs are retained before effects. Post-backup
    recovery and its per-item ledger must be settled before explicit release;
    this copy does not grant that authority or permit a logical downgrade.
    """
    from recall.services.self_repair import refusal_marker_path, write_refusal_marker

    assert SCHEMA_VERSION >= FENCE_VERSION
    with offline_file_lifetime(config) as (owner, admission):

        def inspect_schema(lease, version):
            admission.observe_schema(version)
            if version != SCHEMA_VERSION:
                raise RuntimeError("migration rollback requires the current fenced schema")

        with owned_connection(
            owner,
            "restore:inspect",
            lambda: connect_existing_owned(
                config,
                lifetime=owner,
                read_only=True,
                admission=inspect_schema,
            ),
        ) as lease:
            row = lease.call(
                "restore:recorded_backup",
                lambda conn: conn.execute(
                    "SELECT backup_path FROM index_migration_jobs WHERE singleton"
                ).fetchone(),
            )
        if row is None or not row[0]:
            raise RuntimeError("no index-migration backup to restore")
        recorded = str(row[0])
        with original_backup(config, recorded) as inputs:
            archive = owner.call_db(
                "restore:preserve_failed_set",
                lambda: preserve_failed_set(config, preserve, inputs),
            )

            def same_schema(lease, version):
                if version != SCHEMA_VERSION:
                    raise RuntimeError(
                        "migration rollback cannot lower the logical schema; "
                        "use the matched old-install restore procedure"
                    )

            with owned_connection(
                owner,
                "restore:matched_schema",
                lambda: connect_existing_owned(
                    replace(config, db_path=archive / "matched-input.duckdb"),
                    lifetime=owner,
                    read_only=True,
                    admission=same_schema,
                ),
            ):
                pass
            message = (
                "restored files remain non-authoritative: post-backup acknowledged work "
                "and the per-item recovery ledger must be settled before manual release; "
                f"preserved failed set: {archive}"
            )
            if not write_refusal_marker(config.data_dir, message):
                raise RuntimeError("cannot persist the restore hold; original files retained")
            with refusal_marker_path(config.data_dir).open("rb") as stream:
                os.fsync(stream.fileno())
            sync_directory(config.data_dir)
            owner.call_db("restore:pinned_files", lambda: restore_consistent_backup(config, inputs))
        return Path(recorded)


def _job(conn: duckdb.DuckDBPyConnection) -> _JobState:
    row = conn.execute(
        """SELECT phase, backup_path, captured_count, completed_count, started_at, error,
                  target_version, storage_target, storage_attempt
           FROM index_migration_jobs WHERE singleton"""
    ).fetchone()
    if row is None:
        conn.execute(
            """INSERT INTO index_migration_jobs (singleton, target_version, phase)
               VALUES (TRUE, 0, 'idle')"""
        )
        row = conn.execute(
            """SELECT phase, backup_path, captured_count, completed_count, started_at, error,
                      target_version, storage_target, storage_attempt
               FROM index_migration_jobs WHERE singleton"""
        ).fetchone()
    assert row is not None
    allowed: set[str] = {"idle", "backup", "running", "verifying", "failed"}
    phase: Phase = row[0] if row[0] in allowed else "idle"
    return {
        "phase": phase,
        "backup_path": str(row[1]) if row[1] else None,
        "captured_count": int(row[2] or 0),
        "completed_count": int(row[3] or 0),
        "started_at": row[4],
        "error": str(row[5]) if row[5] else None,
        "target_version": int(row[6] or 0),
        "storage_target": str(row[7]) if row[7] else None,
        "storage_attempt": int(row[8] or 0),
    }


def _create_backup(
    conn: duckdb.DuckDBPyConnection,
    config: AppConfig,
    *,
    kind: Literal["index-migration", "storage-migration"],
    observer: FailureObserver,
) -> Path:
    # A newly owned backup must record a canonical local reference even when
    # the selected root is relative or linked. Existing records stay metadata.
    root = (Path.cwd() / config.data_dir).resolve(strict=True)
    backup = consistent_backup(
        conn, replace(config, data_dir=root), kind=kind, recovery=True, observer=observer
    )
    with original_backup(config, str(backup)):
        pass
    return backup


def require_original_backup(conn: duckdb.DuckDBPyConnection, config: AppConfig) -> None:
    """Requalify the recorded backup while the caller owns migration admission."""
    with original_backup(config, _job(conn)["backup_path"]):
        pass


def failed_migration_has_unqualified_backup(
    conn: duckdb.DuckDBPyConnection, config: AppConfig
) -> bool:
    """Classify a failed job for offline guidance without creating a job row."""
    try:
        row = conn.execute(
            "SELECT backup_path FROM index_migration_jobs WHERE singleton AND phase = 'failed'"
        ).fetchone()
    except SCHEMA_MISMATCH_ERRORS:
        return False
    if row is None or not row[0]:
        return False
    with access_backup(config, row[0]) as backup:
        return isinstance(backup, UnqualifiedBackup)


def _captured_catalog_current(conn: duckdb.DuckDBPyConnection) -> bool:
    row = conn.execute(
        """
        SELECT COUNT(*) FROM index_migration_scope scope
        JOIN source_files files USING (source, source_path)
        WHERE NOT (
            files.missing
            OR files.last_error IS NOT NULL
            OR (
                files.desired_generation = files.committed_generation
                AND files.committed_offset = files.size
            )
        )
        """
    ).fetchone()
    return row is not None and int(row[0]) == 0


def _now() -> float:
    return time.time()
