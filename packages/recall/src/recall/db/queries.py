from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter, OrderedDict
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from itertools import batched
from threading import Lock
from typing import TYPE_CHECKING, Literal
from weakref import WeakKeyDictionary

import duckdb

from recall.core.config import FtsConfig
from recall.core.failure_observation import FailureObserver, observe_failure
from recall.core.fts_text import derive_fts_text, sql_derive_fts
from recall.core.models import Message, Session, StopMarker, ToolCall
from recall.core.time import to_naive_utc, utcnow_naive
from recall.db.connection import (
    is_aborted_transaction_error,
    is_no_active_transaction_error,
    registered_relation,
)
from recall.db.lease import TransactionCapability
from recall.db.mutations import execute_count
from recall.db.pending_embeds import (
    _pending_by_session_for_ids,
    delete_session_pending_embeds,
    record_pending_embed_deltas,
    track_pending_embeds,
)

if TYPE_CHECKING:
    import pyarrow as pa

from recall.db.semantic_repair import insert_message_embeddings as insert_message_embeddings
from recall.db.semantic_repair import insert_tool_call_embeddings as insert_tool_call_embeddings

logger = logging.getLogger(__name__)
_sidecar_rebuild_skip_logged = False

# Bound on one IN-list when resolving harness ids for a single parse chunk.
_ID_LOOKUP_CHUNK = 500

# Small write batches execute direct parameterized VALUES statements to avoid
# per-commit PyArrow table construction and DuckDB view registration overhead.
_SMALL_INSERT_MAX = 16

# Newest `tool_use_ids` rows searched before the whole table. On 3.2M rows the tail
# costs about 1 ms of CPU and the whole table about 80 ms.
_RECENT_TOOL_USE_ROWS = 16_384

# Ids recall generates are sha256 hex, but historical and synthetic rows carry
# hand-written ones and some harnesses join two ids with `|`, so the token set is
# the widest that still cannot close a string literal, escape one, or end a statement.
_LITERAL_SAFE_ID = re.compile(r"\A[A-Za-z0-9_.:+@|-]{1,128}\Z")


class FtsRebuildOutOfMemoryError(RuntimeError):
    """Raised when an FTS rebuild exhausts DuckDB memory and needs recovery."""


class FtsSettingsRestoreError(RuntimeError):
    """Raised when FTS session settings cannot be restored after a rebuild failure."""


def load_fts_extension(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("INSTALL fts")
    conn.execute("LOAD fts")


def _read_fts_session_settings(
    conn: duckdb.DuckDBPyConnection,
) -> dict[str, object]:
    """Read the database-wide settings restored after every rebuild attempt.

    DuckDB SET values are shared by the database instance, so restore is required
    after rebuild to avoid changing subsequent write/read behavior.
    """
    prior = {
        "threads": _current_setting(conn, "threads"),
        "preserve_insertion_order": _current_setting(conn, "preserve_insertion_order"),
    }
    return prior


def _apply_fts_session_settings(conn: duckdb.DuckDBPyConnection, prior: dict[str, object]) -> None:
    host_threads = max(2, os.cpu_count() or 4)
    fts_threads = max(2, min(8, host_threads // 2))
    conn.execute("SET preserve_insertion_order=false")
    conn.execute(f"SET threads = {fts_threads}")
    logger.info(
        "create_fts_indexes: applied session settings "
        "(preserve_insertion_order=false, threads=%d; prior: %s)",
        fts_threads,
        prior,
    )


def _current_setting(conn: duckdb.DuckDBPyConnection, name: str) -> object:
    row = conn.execute(f"SELECT current_setting('{name}')").fetchone()
    if row is None:
        raise RuntimeError(f"DuckDB current_setting({name!r}) returned no row")
    return row[0]


def _restore_fts_session_settings(
    conn: duckdb.DuckDBPyConnection, prior: dict[str, object], *, observer: FailureObserver
) -> None:
    """Restore database-wide settings changed for FTS rebuild.

    DuckDB rejects SET while a transaction is aborted. Roll back that poisoned
    transaction once, then retry so callers never reuse FTS-tuned settings.
    """
    rollback_needed = False
    try:
        with observe_failure(observer, "fts:restore_settings"):
            _set_fts_session_settings(conn, prior)
    except duckdb.TransactionException as err:
        if not is_aborted_transaction_error(err):
            _raise_fts_settings_restore_error(prior, err, err)
        rollback_needed = True
        try:
            with observe_failure(observer, "fts:restore_rollback"):
                conn.execute("ROLLBACK")
        except duckdb.TransactionException as rollback_err:
            if not is_no_active_transaction_error(rollback_err):
                _raise_fts_settings_restore_error(prior, err, rollback_err)
        except Exception as rollback_err:
            _raise_fts_settings_restore_error(prior, err, rollback_err)
        try:
            with observe_failure(observer, "fts:restore_retry"):
                _set_fts_session_settings(conn, prior)
        except Exception as retry_err:
            _raise_fts_settings_restore_error(prior, err, retry_err)
    except Exception as err:
        _raise_fts_settings_restore_error(prior, err, err)

    if rollback_needed:
        logger.info("create_fts_indexes: FTS settings restored after rollback (prior: %s)", prior)
    else:
        logger.info("create_fts_indexes: FTS settings restored without rollback (prior: %s)", prior)


def _set_fts_session_settings(conn: duckdb.DuckDBPyConnection, prior: dict[str, object]) -> None:
    conn.execute(f"SET preserve_insertion_order = {prior['preserve_insertion_order']}")
    conn.execute(f"SET threads = {prior['threads']}")


def _raise_fts_settings_restore_error(
    prior: dict[str, object], first_err: Exception, retry_err: Exception
) -> None:
    first_err_class = first_err.__class__.__name__
    retry_err_class = retry_err.__class__.__name__
    message = (
        "failed to restore FTS settings after rollback "
        f"(prior={prior!r}, first_error={first_err_class}: {first_err}, "
        f"retry_error={retry_err_class}: {retry_err})"
    )
    error = FtsSettingsRestoreError(message)
    if retry_err is not first_err:
        logger.warning(
            "create_fts_indexes: failed to restore prior settings %s after rollback: %s",
            prior,
            retry_err,
        )
        raise error from retry_err
    logger.warning(
        "create_fts_indexes: failed to restore prior settings %s: %s",
        prior,
        first_err,
    )
    raise error from first_err


def create_fts_indexes(
    conn: duckdb.DuckDBPyConnection,
    fts: FtsConfig,
    *,
    observer: FailureObserver,
    refresh_columns: bool = True,
) -> None:
    if fts.backend == "sqlite_sidecar":
        _log_sidecar_rebuild_skip_once()
        return
    if not fts.fields:
        return
    with observe_failure(observer, "fts:read_settings"):
        prior = _read_fts_session_settings(conn)
    try:
        try:
            with observe_failure(observer, "fts:rebuild"):
                _apply_fts_session_settings(conn, prior)
                load_fts_extension(conn)
                if refresh_columns:
                    refreshed = refresh_message_fts_columns(conn)
                    if refreshed:
                        logger.info(
                            "create_fts_indexes: backfilled %d out-of-sync "
                            "fts_content/fts_thinking rows",
                            refreshed,
                        )
                message_fields = [
                    _MESSAGE_FTS_COLUMNS[field]
                    for field in ("content", "thinking")
                    if field in fts.fields
                ]
                if message_fields:
                    columns = ", ".join(message_fields)
                    conn.execute(
                        "PRAGMA create_fts_index(message_state, message_id, "
                        f"{columns}, stemmer='porter', stopwords='english', overwrite=1)"
                    )
                if "bash" in fts.fields:
                    conn.execute(
                        "PRAGMA create_fts_index(tool_calls, id, bash_command, "
                        "stemmer='porter', stopwords='english', overwrite=1)"
                    )
                # why: PRAGMA create_fts_index with overwrite=1 writes a DROP SCHEMA op that
                # DuckDB 1.5.5 failed to replay after replacing a persisted FTS schema
                # (DependencyException on shadow tables inside the FTS schema).
                # Force a checkpoint here so the drop+recreate is materialized into the
                # main DB file and never has to replay on daemon restart.
                # Retire only when test_create_fts_indexes_checkpoints_unreplayable_
                # shadow_schema_drop passes without this guard on supported runtimes.
                conn.execute("CHECKPOINT")
        except duckdb.OutOfMemoryException as err:
            raise FtsRebuildOutOfMemoryError("FTS rebuild exhausted DuckDB memory_limit") from err
    finally:
        _restore_fts_session_settings(conn, prior, observer=observer)


_MESSAGE_FTS_COLUMNS = {
    "content": "fts_content",
    "thinking": "fts_thinking",
}


def _log_sidecar_rebuild_skip_once() -> None:
    global _sidecar_rebuild_skip_logged
    if _sidecar_rebuild_skip_logged:
        return
    logger.info("skipping DuckDB FTS rebuild because fts.backend=sqlite_sidecar is active")
    _sidecar_rebuild_skip_logged = True


def refresh_message_fts_columns(conn: duckdb.DuckDBPyConnection) -> int:
    """Backfill `message_state.fts_content` / `fts_thinking` only for rows
    whose derived columns are out of sync with their source columns
    (REQ-FTS-INC-002).

    Under REQ-FTS-INC-001 every write site (`insert_messages`,
    `_upsert_messages`) populates the derived columns eagerly, so on a
    converged DB the WHERE predicate matches zero rows and the call
    skips the DELETE+INSERT churn that previously dominated large-DB
    FTS rebuild memory pressure.

    Returns the number of rows updated.
    """
    content_expr = sql_derive_fts("context_text", "content")
    thinking_expr = sql_derive_fts("context_text", "thinking")
    content_stale = f"fts_content IS DISTINCT FROM ({content_expr})"
    thinking_stale = f"fts_thinking IS DISTINCT FROM ({thinking_expr})"
    both_updated = execute_count(
        conn,
        f"""
        UPDATE message_state
        SET
            fts_content = {content_expr},
            fts_thinking = {thinking_expr}
        WHERE ({content_stale}) AND ({thinking_stale})
        """,
    )
    content_only = execute_count(
        conn,
        f"""
        UPDATE message_state
        SET fts_content = {content_expr}
        WHERE ({content_stale}) AND NOT ({thinking_stale})
        """,
    )
    thinking_only = execute_count(
        conn,
        f"""
        UPDATE message_state
        SET fts_thinking = {thinking_expr}
        WHERE NOT ({content_stale}) AND ({thinking_stale})
        """,
    )
    return both_updated + content_only + thinking_only


SidecarPendingKind = Literal["message", "tool_call"]
SidecarPendingOp = Literal["upsert", "delete"]

_VALID_SIDECAR_PENDING_KINDS = {"message", "tool_call"}
_VALID_SIDECAR_PENDING_OPS = {"upsert", "delete"}


def delete_session(transaction: TransactionCapability, session_id: str) -> None:
    """Delete a session's rows; keyword rows follow through queued intents or ghost removal."""

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute("DELETE FROM semantic_repair_queue WHERE session_id = ?", [session_id])
        msg_subquery = "SELECT id FROM messages WHERE session_id = ?"
        tc_subquery = "SELECT id FROM tool_calls WHERE session_id = ?"
        conn.execute(
            f"DELETE FROM tool_call_embeddings WHERE tool_call_id IN ({tc_subquery})",
            [session_id],
        )
        conn.execute(
            f"DELETE FROM message_embeddings WHERE message_id IN ({msg_subquery})",
            [session_id],
        )
        # `tool_results` is reachable only through `tool_use_ids` (see
        # `delete_tool_call_tail_facts`), so scoping the delete by the mapping —
        # not by `tool_calls` — also reaches results whose call row is already gone.
        conn.execute(
            "DELETE FROM tool_results WHERE tool_call_id IN"
            " (SELECT tool_call_id FROM tool_use_ids WHERE session_id = ?)",
            [session_id],
        )
        conn.execute("DELETE FROM tool_use_ids WHERE session_id = ?", [session_id])
        conn.execute("DELETE FROM session_stop_markers WHERE session_id = ?", [session_id])
        _forget_stop_marker_high_water(conn, session_id)
        conn.execute("DELETE FROM tool_calls WHERE session_id = ?", [session_id])
        conn.execute(
            f"DELETE FROM message_state WHERE message_id IN ({msg_subquery})",
            [session_id],
        )
        conn.execute("DELETE FROM messages WHERE session_id = ?", [session_id])
        from recall.db.claude_usage import delete_scope

        delete_scope(conn, session_id)
        conn.execute("DELETE FROM session_state WHERE session_id = ?", [session_id])
        conn.execute("DELETE FROM sessions WHERE id = ?", [session_id])

    transaction.call("queries:delete_session", work)
    delete_session_pending_embeds(transaction, session_id)


def enqueue_sidecar_pending(
    conn: duckdb.DuckDBPyConnection,
    kind: SidecarPendingKind,
    ids: Iterable[str],
    op: SidecarPendingOp,
) -> None:
    from recall.core.time import utcnow_naive

    _validate_sidecar_pending(kind, op)
    queued_at = utcnow_naive()
    rows = [(kind, pending_id, op, queued_at) for pending_id in dict.fromkeys(ids)]
    if not rows:
        return
    conn.executemany(
        """
        INSERT INTO fts_sidecar_pending(kind, id, op, queued_at)
        VALUES (?, ?, ?, ?)
        """,
        rows,
    )


def enqueue_session_sidecar_deletes(conn: duckdb.DuckDBPyConnection, session_id: str) -> None:
    """Queue every keyword-search row of a session for deletion.

    Set-based: DuckDB 1.5.5 retries a failed `import pandas` for each bound
    parameter, so queueing a large session one bound id at a time costs
    seconds of CPU inside the writer's transaction.
    """
    from recall.core.time import utcnow_naive

    queued_at = utcnow_naive()
    for kind, table in (("message", "messages"), ("tool_call", "tool_calls")):
        conn.execute(
            f"INSERT INTO fts_sidecar_pending(kind, id, op, queued_at)"
            f" SELECT '{kind}', id, 'delete', ? FROM {table} WHERE session_id = ?",
            [queued_at, session_id],
        )


def drain_sidecar_pending(
    conn: duckdb.DuckDBPyConnection,
    kind: str,
    ids: Iterable[str],
) -> int:
    materialized = list(dict.fromkeys(ids))
    if not materialized:
        return 0
    placeholders = ", ".join("?" for _ in materialized)
    return execute_count(
        conn,
        f"""
        DELETE FROM fts_sidecar_pending
        WHERE kind = ? AND id IN ({placeholders})
        """,
        [kind, *materialized],
    )


def _validate_sidecar_pending(kind: str, op: str) -> None:
    if kind not in _VALID_SIDECAR_PENDING_KINDS:
        raise ValueError("sidecar pending kind must be one of: message, tool_call")
    if op not in _VALID_SIDECAR_PENDING_OPS:
        raise ValueError("sidecar pending op must be one of: upsert, delete")


def insert_session(
    conn: duckdb.DuckDBPyConnection, session: Session, *, last_byte_offset: int = 0
) -> None:
    conn.execute(
        """
        INSERT INTO sessions (id, source, source_path, source_session_id)
        VALUES (?, ?, ?, ?)
        """,
        [
            session.id,
            session.source.value,
            session.source_path,
            session.source_session_id,
        ],
    )
    conn.execute(
        """
        INSERT INTO session_state (
            session_id, started_at, ended_at, duration_seconds,
            model, cwd, git_repo, git_branch,
            message_count, tool_count, input_tokens, output_tokens,
            cached_input_tokens,
            is_complete, file_mtime, file_size, sidecar_mtime,
            last_byte_offset, indexed_at
        ) VALUES (
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?,
            ?, ?, ?, ?,
            ?, ?
        )
        """,
        [
            session.id,
            to_naive_utc(session.started_at) if session.started_at is not None else None,
            to_naive_utc(session.ended_at) if session.ended_at is not None else None,
            session.duration_seconds,
            session.model,
            session.cwd,
            session.git_repo,
            session.git_branch,
            session.message_count,
            session.tool_count,
            session.input_tokens,
            session.output_tokens,
            session.cached_input_tokens,
            session.is_complete,
            session.file_mtime,
            session.file_size,
            session.sidecar_mtime,
            last_byte_offset,
            to_naive_utc(session.indexed_at) if session.indexed_at is not None else utcnow_naive(),
        ],
    )


def path_set_relation(paths: Sequence[str], *, parameter: str = "?") -> tuple[str, str]:
    """A typed SQL relation and one JSON binding for an arbitrary path set.

    `parameter` is a placeholder chosen by the query author. Paths always
    remain data, including quotes, wildcard characters and non-ASCII names.
    """
    relation = f"SELECT unnest(json_transform_strict({parameter}, '[\"VARCHAR\"]')) AS source_path"
    return relation, json.dumps(paths, ensure_ascii=False)


def id_set_predicate(column: str, identifiers: Sequence[str]) -> tuple[str, list[str]]:
    """Render ``column IN (...)`` for a writer-owned id set, plus its parameters.

    DuckDB 1.5.5 searches for an absent optional ``pandas`` twice for every
    bound non-NULL parameter, and Python caches nothing about a failed import,
    so a 256-id primary-key lookup pays 512 filesystem import searches. One
    commit of a 2.9k-message session paid ~25k of them (REQ-RECON-027).

    Ids drawn from the literal-safe token set go into the statement instead of
    being bound; every other value keeps the parameterized form, so this stays
    a representation change rather than a new escaping rule. The alternatives
    measured worse or unsafe: a ``sys.modules["pandas"]`` sentinel makes DuckDB
    read ``__version__`` off it and fails the write transaction, and binding the
    ids as a registered Arrow table turned these primary-key lookups into full
    scans. Retire this when a DuckDB release caches the failed import.
    """
    assert identifiers, "an id-set predicate needs at least one id"
    if all(_LITERAL_SAFE_ID.match(identifier) for identifier in identifiers):
        literals = ", ".join(f"'{identifier}'" for identifier in identifiers)
        return f"{column} IN ({literals})", []
    placeholders = ", ".join("?" for _ in identifiers)
    return f"{column} IN ({placeholders})", list(identifiers)


@contextmanager
def _bound_identifiers(
    conn: duckdb.DuckDBPyConnection, identifiers: Sequence[str]
) -> Generator[None, None, None]:
    """Bind a bounded writer-owned ID set without per-scalar Python conversion."""
    import pyarrow as pa

    assert 0 < len(identifiers) <= _ID_LOOKUP_CHUNK
    table = pa.table({"id": pa.array(identifiers, type=pa.string())})
    with registered_relation(conn, "_recall_bound_ids", table):
        yield


def _clear_message_rows(conn: duckdb.DuckDBPyConnection, message_ids: list[str]) -> Counter[str]:
    """Drop any rows already standing on the ids about to be written.

    The prior-row inner join cannot see a message without its state, or state
    without its message. Clearing both owned identities prevents duplicate-key
    errors when repairing such historical inconsistencies. DuckDB raises
    ConstraintException without this cleanup in test_orphan_message_state.
    Retire it only when another writer-owned path reconciles orphan companions
    before insertion and those real-database repair cases still pass.

    New messages have no such rows, so one keyed read finds the tables that do:
    an empty delete still scans its table. Returns the pre-delete unembedded
    message counts per session so callers can maintain `session_pending_embeds`
    without re-probing `messages` and `message_embeddings`.
    """
    owned = {
        table: id_set_predicate(key, message_ids)
        for table, key in (
            ("semantic_repair_queue", "kind = 'message' AND target_id"),
            ("message_embeddings", "message_id"),
            ("message_state", "message_id"),
            ("messages", "id"),
        )
    }
    rows = conn.execute(
        " UNION ALL ".join(
            f"(SELECT '{table}' FROM {table} WHERE {predicate} LIMIT 1)"
            for table, (predicate, _) in owned.items()
        ),
        [value for _, parameters in owned.values() for value in parameters],
    ).fetchall()
    occupied = {row[0] for row in rows}
    before_pending: Counter[str] = Counter()
    if "messages" in occupied:
        before_pending = _pending_by_session_for_ids(
            conn, "messages", "message_embeddings", "message_id", message_ids
        )
    for table, (predicate, parameters) in owned.items():
        if table in occupied:
            conn.execute(f"DELETE FROM {table} WHERE {predicate}", parameters)
    return before_pending


def _insert_values_rows(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
) -> None:
    """Insert a small row batch via direct multi-row VALUES without Arrow registration."""
    if not rows:
        return
    row_placeholder = "(" + ", ".join("?" for _ in columns) + ")"
    values_clause = ", ".join(row_placeholder for _ in rows)
    params = [value for row in rows for value in row]
    conn.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES {values_clause}",
        params,
    )


def insert_messages(
    transaction: TransactionCapability,
    messages: Iterable[Message],
    *,
    context_text: str = "",
    context_mode: str = "off",
    context_by_message: Mapping[str, tuple[str, str]] | None = None,
) -> None:
    """Replace message rows, optionally with a complete per-message context map."""
    materialized = list(messages)
    if not materialized:
        return

    def work(conn: duckdb.DuckDBPyConnection) -> Counter[str]:
        # Clear all owned identities before inserting: a replacement may move an
        # existing (session_id, idx) onto an id in a different batch.
        before_pending: Counter[str] = Counter()
        for batch in batched(materialized, 256):
            before_pending += _clear_message_rows(conn, [message.id for message in batch])
        if len(materialized) <= _SMALL_INSERT_MAX:
            msg_rows: list[tuple[object, ...]] = []
            state_rows: list[tuple[object, ...]] = []
            for message in materialized:
                text, mode = (
                    context_by_message[message.id]
                    if context_by_message is not None
                    else (context_text, context_mode)
                )
                stamp = message.timestamp
                msg_rows.append((message.id, message.session_id, message.idx, message.agent_id))
                state_rows.append(
                    (
                        message.id,
                        message.role.value,
                        message.content,
                        message.thinking,
                        to_naive_utc(stamp) if stamp is not None else None,
                        message.has_thinking,
                        text,
                        mode,
                        derive_fts_text(text or "", message.content),
                        derive_fts_text(text or "", message.thinking),
                    )
                )
            _insert_values_rows(conn, "messages", ("id", "session_id", "idx", "agent_id"), msg_rows)
            _insert_values_rows(
                conn,
                "message_state",
                (
                    "message_id",
                    "role",
                    "content",
                    "thinking",
                    "timestamp",
                    "has_thinking",
                    "context_text",
                    "context_mode",
                    "fts_content",
                    "fts_thinking",
                ),
                state_rows,
            )
            return before_pending

        import pyarrow as pa

        schema = pa.schema(
            [
                ("id", pa.string()),
                ("session_id", pa.string()),
                ("idx", pa.int64()),
                ("agent_id", pa.string()),
                ("role", pa.string()),
                ("content", pa.string()),
                ("thinking", pa.string()),
                ("timestamp", pa.timestamp("us")),
                ("has_thinking", pa.bool_()),
                ("context_text", pa.string()),
                ("context_mode", pa.string()),
                ("fts_content", pa.string()),
                ("fts_thinking", pa.string()),
            ]
        )
        for batch in batched(materialized, 256):
            rows = []
            for message in batch:
                text, mode = (
                    context_by_message[message.id]
                    if context_by_message is not None
                    else (context_text, context_mode)
                )
                stamp = message.timestamp
                rows.append(
                    (
                        message.id,
                        message.session_id,
                        message.idx,
                        message.agent_id,
                        message.role.value,
                        message.content,
                        message.thinking,
                        to_naive_utc(stamp) if stamp is not None else None,
                        message.has_thinking,
                        text,
                        mode,
                        derive_fts_text(text or "", message.content),
                        derive_fts_text(text or "", message.thinking),
                    )
                )
            table = pa.Table.from_arrays(
                [
                    pa.array(column, type=field.type)
                    for column, field in zip(zip(*rows, strict=True), schema, strict=True)
                ],
                schema=schema,
            )
            with registered_relation(conn, "_recall_message_inserts", table):
                conn.execute(
                    "INSERT INTO messages (id, session_id, idx, agent_id) "
                    "SELECT id, session_id, idx, agent_id FROM _recall_message_inserts"
                )
                conn.execute(
                    """
                    INSERT INTO message_state (
                        message_id, role, content, thinking, timestamp, has_thinking,
                        context_text, context_mode, fts_content, fts_thinking
                    )
                    SELECT id, role, content, thinking, timestamp, has_thinking,
                        context_text, context_mode, fts_content, fts_thinking
                    FROM _recall_message_inserts
                    """
                )
        return before_pending

    before_pending = transaction.call("queries:insert_messages", work)
    # `_clear_message_rows` deleted any prior `message_embeddings` for these ids,
    # so every newly inserted message is currently unembedded.
    after_pending = Counter(message.session_id for message in materialized)
    deltas = {
        sid: after_pending.get(sid, 0) - before_pending.get(sid, 0)
        for sid in set(after_pending) | set(before_pending)
    }
    record_pending_embed_deltas(transaction, message_deltas=deltas)


def insert_tool_calls(transaction: TransactionCapability, tool_calls: Iterable[ToolCall]) -> None:
    materialized = list(tool_calls)
    if not materialized:
        return

    tool_columns = (
        "id",
        "session_id",
        "message_id",
        "idx",
        "tool_name",
        "tool_input",
        "bash_command",
        "bash_base",
        "bash_sub",
        "is_compound",
        "agent_id",
        "subagent_type",
        "subagent_description",
        "subagent_model",
        "skill_name",
    )

    def work(conn: duckdb.DuckDBPyConnection) -> set[str]:
        embedded: set[str] = set()
        if len(materialized) <= _SMALL_INSERT_MAX:
            rows = [
                (
                    tool.id,
                    tool.session_id,
                    tool.message_id,
                    tool.idx,
                    tool.tool_name,
                    json.dumps(tool.tool_input) if tool.tool_input is not None else None,
                    tool.bash_command,
                    tool.bash_base,
                    tool.bash_sub,
                    tool.is_compound,
                    tool.agent_id,
                    tool.subagent_type,
                    tool.subagent_description,
                    tool.subagent_model,
                    tool.skill_name,
                )
                for tool in materialized
            ]
            _insert_values_rows(conn, "tool_calls", tool_columns, rows)
            pred, params = id_set_predicate("tool_call_id", [tool.id for tool in materialized])
            embedded.update(
                str(row[0])
                for row in conn.execute(
                    f"SELECT tool_call_id FROM tool_call_embeddings WHERE {pred}", params
                ).fetchall()
            )
            return embedded

        import pyarrow as pa

        schema = pa.schema(
            [
                ("id", pa.string()),
                ("session_id", pa.string()),
                ("message_id", pa.string()),
                ("idx", pa.int64()),
                ("tool_name", pa.string()),
                ("tool_input", pa.string()),
                ("bash_command", pa.string()),
                ("bash_base", pa.string()),
                ("bash_sub", pa.string()),
                ("is_compound", pa.bool_()),
                ("agent_id", pa.string()),
                ("subagent_type", pa.string()),
                ("subagent_description", pa.string()),
                ("subagent_model", pa.string()),
                ("skill_name", pa.string()),
            ]
        )
        for batch in batched(materialized, 256):
            rows = [
                (
                    tool.id,
                    tool.session_id,
                    tool.message_id,
                    tool.idx,
                    tool.tool_name,
                    json.dumps(tool.tool_input) if tool.tool_input is not None else None,
                    tool.bash_command,
                    tool.bash_base,
                    tool.bash_sub,
                    tool.is_compound,
                    tool.agent_id,
                    tool.subagent_type,
                    tool.subagent_description,
                    tool.subagent_model,
                    tool.skill_name,
                )
                for tool in batch
            ]
            table = pa.Table.from_arrays(
                [
                    pa.array(column, type=field.type)
                    for column, field in zip(zip(*rows, strict=True), schema, strict=True)
                ],
                schema=schema,
            )
            with registered_relation(conn, "_recall_tool_inserts", table):
                conn.execute(
                    """
                    INSERT INTO tool_calls (
                        id, session_id, message_id, idx, tool_name, tool_input,
                        bash_command, bash_base, bash_sub, is_compound,
                        agent_id, subagent_type, subagent_description, subagent_model, skill_name
                    )
                    SELECT id, session_id, message_id, idx, tool_name, tool_input,
                        bash_command, bash_base, bash_sub, is_compound,
                        agent_id, subagent_type, subagent_description, subagent_model, skill_name
                    FROM _recall_tool_inserts
                    """
                )
            pred, params = id_set_predicate("tool_call_id", [tool.id for tool in batch])
            embedded.update(
                str(row[0])
                for row in conn.execute(
                    f"SELECT tool_call_id FROM tool_call_embeddings WHERE {pred}", params
                ).fetchall()
            )
        return embedded

    # Primary-key insertion proves none of these ids existed in `tool_calls`
    # before, so the delta is every newly inserted call without an existing
    # embedding row.
    embedded = transaction.call("queries:insert_tool_calls", work)
    deltas = Counter(tool.session_id for tool in materialized if tool.id not in embedded)
    record_pending_embed_deltas(transaction, tool_call_deltas=deltas)


def _insert_arrow_rows(
    conn: duckdb.DuckDBPyConnection,
    rows: Iterable[Sequence[object]],
    schema: pa.Schema,
    statement: str,
) -> None:
    """Bind bounded typed row batches without per-row SQL parameter conversion."""
    import pyarrow as pa

    for batch in batched(rows, 256):
        table = pa.Table.from_arrays(
            [
                pa.array(column, type=field.type)
                for column, field in zip(zip(*batch, strict=True), schema, strict=True)
            ],
            schema=schema,
        )
        with registered_relation(conn, "_recall_insert_rows", table):
            conn.execute(statement)


def _insert_absent_rows(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    rows: Iterable[Sequence[object]],
    schema: pa.Schema,
) -> None:
    """Insert each row whose key, the first column, `table` does not hold yet.

    The first row presented for a key wins, as with `INSERT OR IGNORE`. That
    statement merges the batch into the table: 3-4 ms of CPU for one row, and a
    scan of every stored key for a few hundred. Reading the batch's keys through
    the primary key and inserting the rest costs about 1 ms and does not grow with
    the table. The primary key still refuses a duplicate this read could not see.
    """
    key = schema.names[0]
    columns = ", ".join(schema.names)
    for batch in batched(rows, 256):
        presented: dict[str, Sequence[object]] = {}
        for row in batch:
            presented.setdefault(str(row[0]), row)
        predicate, parameters = id_set_predicate(key, list(presented))
        stored = {
            row[0]
            for row in conn.execute(
                f"SELECT {key} FROM {table} WHERE {predicate}", parameters
            ).fetchall()
        }
        absent = [row for identifier, row in presented.items() if identifier not in stored]
        if len(absent) <= _SMALL_INSERT_MAX:
            _insert_values_rows(conn, table, schema.names, absent)
        else:
            _insert_arrow_rows(
                conn,
                absent,
                schema,
                f"INSERT INTO {table} ({columns}) SELECT {columns} FROM _recall_insert_rows",
            )


def insert_tool_use_ids(
    conn: duckdb.DuckDBPyConnection,
    rows: Iterable[tuple[str, str, str]],
    *,
    assume_absent: bool = False,
) -> None:
    """Map recall tool_call ids to their harness tool_use ids (REQ-LIVE-006).

    Insert-only, so an unchanged re-index writes no new row version and keeps
    the churn `tool_use_ids` exists to keep off `tool_calls` off this table
    too. A mapping that genuinely changed — a rewritten transcript reusing a
    positional tool_call id for a different harness call — is retired by
    `delete_tool_call_tail_facts` before this runs, never updated in place.
    """
    if assume_absent:
        materialized = list(rows)
        if not materialized:
            return
        if len(materialized) <= _SMALL_INSERT_MAX:
            _insert_values_rows(
                conn, "tool_use_ids", ("tool_call_id", "session_id", "tool_use_id"), materialized
            )
            return
        import pyarrow as pa

        _insert_arrow_rows(
            conn,
            materialized,
            pa.schema(
                [
                    ("tool_call_id", pa.string()),
                    ("session_id", pa.string()),
                    ("tool_use_id", pa.string()),
                ]
            ),
            "INSERT INTO tool_use_ids (tool_call_id, session_id, tool_use_id) "
            "SELECT tool_call_id, session_id, tool_use_id FROM _recall_insert_rows",
        )
        return

    import pyarrow as pa

    _insert_absent_rows(
        conn,
        "tool_use_ids",
        rows,
        pa.schema(
            [
                ("tool_call_id", pa.string()),
                ("session_id", pa.string()),
                ("tool_use_id", pa.string()),
            ]
        ),
    )


def insert_tool_results(
    conn: duckdb.DuckDBPyConnection,
    rows: Iterable[tuple[str, str, bool, datetime | None]],
    *,
    update_completed_at: bool = False,
) -> None:
    """Record tool results against their recall tool_call id (REQ-LIVE-006).

    Ordinary/suffix writes stay insert-only, so first-wins
    semantics hold across append batches. Full reparses pass
    `update_completed_at=True`: the batch is first-wins deduplicated in Python
    and an existing row updates ONLY `completed_at` when distinct (so version-2
    UTC migration repairs historical timestamps without overwriting result
    content or churning unchanged rows, REQ-INDEX-017).
    """
    import pyarrow as pa

    schema = pa.schema(
        [
            ("tool_call_id", pa.string()),
            ("result_summary", pa.string()),
            ("is_error", pa.bool_()),
            ("completed_at", pa.timestamp("us")),
        ]
    )
    normalized = (
        (tool_id, summary, is_error, to_naive_utc(stamp) if stamp is not None else None)
        for tool_id, summary, is_error, stamp in rows
    )
    if not update_completed_at:
        _insert_absent_rows(conn, "tool_results", normalized, schema)
        return
    first: dict[str, Sequence[object]] = {}
    for row in normalized:
        first.setdefault(row[0], row)
    _insert_arrow_rows(
        conn,
        first.values(),
        schema,
        "INSERT INTO tool_results (tool_call_id, result_summary, is_error, completed_at) "
        "SELECT tool_call_id, result_summary, is_error, completed_at FROM _recall_insert_rows "
        "ON CONFLICT (tool_call_id) DO UPDATE SET completed_at = excluded.completed_at "
        "WHERE tool_results.completed_at IS DISTINCT FROM excluded.completed_at",
    )


def retire_stop_markers(
    conn: duckdb.DuckDBPyConnection, session_id: str, markers: Iterable[StopMarker]
) -> None:
    """Drop markers a full re-parse of the session no longer produces.

    A rewritten or truncated transcript keeps its session id, so every position
    its old tail occupied survives the upsert that writes the new ones. The row
    set must equal what reconciling the same bytes from scratch commits, which
    for a shortened transcript means no marker on a message index it no longer
    has (REQ-INDEX-026).

    Append-only writes never call this: a suffix knows only its own positions.

    The kept indices travel as one JSON array rather than one bound parameter
    each, because DuckDB pays a per-parameter cost that a long-running session's
    marker list would make visible.
    """
    kept = sorted({marker.idx for marker in markers})
    conn.execute(
        """DELETE FROM session_stop_markers WHERE session_id = ?
           AND message_idx NOT IN (
               SELECT unnest(json_transform_strict(?, '["BIGINT"]')))""",
        [session_id, json.dumps(kept, separators=(",", ":"))],
    )


# Per-connection monotonic upper bound on persisted `session_stop_markers.message_idx`.
# DuckDB scans the composite primary key on SELECT, so tracking a proven high-water
# mark per active session lets append-only commits insert markers beyond it without
# scanning the table. Rollbacks and deletes only leave fewer rows, keeping the bound
# sound (`idx > high_water` implies no row exists).
_STOP_MARKER_CACHE_MAX = 4096
_stop_marker_high_water: WeakKeyDictionary[duckdb.DuckDBPyConnection, OrderedDict[str, int]] = (
    WeakKeyDictionary()
)
_stop_marker_lock = Lock()


def _get_stop_marker_high_water(conn: duckdb.DuckDBPyConnection, session_id: str) -> int | None:
    with _stop_marker_lock:
        try:
            cache = _stop_marker_high_water.get(conn)
        except TypeError:
            return None
        if cache is None or session_id not in cache:
            return None
        cache.move_to_end(session_id)
        return cache[session_id]


def _record_stop_marker_high_water(
    conn: duckdb.DuckDBPyConnection, session_id: str, high_water: int
) -> None:
    with _stop_marker_lock:
        try:
            cache = _stop_marker_high_water.get(conn)
            if cache is None:
                cache = OrderedDict()
                _stop_marker_high_water[conn] = cache
        except TypeError:
            return
        previous = cache.get(session_id)
        if previous is None or high_water > previous:
            cache[session_id] = high_water
        cache.move_to_end(session_id)
        while len(cache) > _STOP_MARKER_CACHE_MAX:
            cache.popitem(last=False)


def _forget_stop_marker_high_water(conn: duckdb.DuckDBPyConnection, session_id: str) -> None:
    with _stop_marker_lock:
        try:
            cache = _stop_marker_high_water.get(conn)
        except TypeError:
            return
        if cache is not None:
            cache.pop(session_id, None)


def clear_stop_marker_high_water(conn: duckdb.DuckDBPyConnection) -> None:
    """Drop all cached stop-marker bounds for `conn` (e.g., after a transaction rollback)."""
    with _stop_marker_lock:
        try:
            _stop_marker_high_water.pop(conn, None)
        except TypeError:
            return


def upsert_stop_markers(
    conn: duckdb.DuckDBPyConnection, session_id: str, markers: Iterable[StopMarker]
) -> None:
    """Record the latest harness lifecycle event at each message (REQ-LIVE-005).

    A task can complete without another message, replacing its open marker at
    the same position, so the last marker presented for a position wins. Only new
    and changed facts are written; presenting an unchanged marker remains a no-op.
    The reader excludes markers beyond a rewritten message tail.
    """
    final = {marker.idx: (marker.reason, marker.ends_turn) for marker in markers}
    if not final:
        return
    lo = min(final)
    hi = max(final)
    high_water = _get_stop_marker_high_water(conn, session_id)
    if high_water is None:
        # First write for this session on this connection: read every marker at
        # or above `lo` in one pass so we know both what overlaps `final` and
        # the exact upper bound above which no marker exists.
        rows = conn.execute(
            "SELECT message_idx, reason, ends_turn FROM session_stop_markers "
            "WHERE session_id = ? AND message_idx >= ?",
            [session_id, lo],
        ).fetchall()
        stored = {idx: (reason, ends_turn) for idx, reason, ends_turn in rows if idx in final}
        high_water = max((int(idx) for idx, _, _ in rows), default=lo - 1)
    elif lo <= high_water:
        check_hi = min(hi, high_water)
        stored = {
            idx: (reason, ends_turn)
            for idx, reason, ends_turn in conn.execute(
                "SELECT message_idx, reason, ends_turn FROM session_stop_markers "
                "WHERE session_id = ? AND message_idx BETWEEN ? AND ?",
                [session_id, lo, check_hi],
            ).fetchall()
        }
    else:
        stored = {}
    to_insert = [(session_id, idx, *fact) for idx, fact in final.items() if idx not in stored]
    to_update = [
        (session_id, idx, *fact)
        for idx, fact in final.items()
        if idx in stored and stored[idx] != fact
    ]
    try:
        if len(to_insert) <= _SMALL_INSERT_MAX:
            _insert_values_rows(
                conn,
                "session_stop_markers",
                ("session_id", "message_idx", "reason", "ends_turn"),
                to_insert,
            )
            to_insert = []
        if to_insert or to_update:
            import pyarrow as pa

            schema = pa.schema(
                [
                    ("session_id", pa.string()),
                    ("message_idx", pa.int64()),
                    ("reason", pa.string()),
                    ("ends_turn", pa.bool_()),
                ]
            )
            if to_insert:
                _insert_arrow_rows(
                    conn,
                    to_insert,
                    schema,
                    "INSERT INTO session_stop_markers (session_id, message_idx, reason, ends_turn) "
                    "SELECT session_id, message_idx, reason, ends_turn FROM _recall_insert_rows",
                )
            if to_update:
                _insert_arrow_rows(
                    conn,
                    to_update,
                    schema,
                    "UPDATE session_stop_markers AS marker "
                    "SET reason = latest.reason, ends_turn = latest.ends_turn "
                    "FROM _recall_insert_rows AS latest "
                    "WHERE marker.session_id = latest.session_id "
                    "AND marker.message_idx = latest.message_idx",
                )
    except BaseException:
        # Forget this session's bound so any retry after a PK conflict or
        # aborted write re-reads `session_stop_markers` from DuckDB.
        _forget_stop_marker_high_water(conn, session_id)
        raise
    _record_stop_marker_high_water(conn, session_id, max(high_water, hi))


def resolve_tool_call_ids(
    conn: duckdb.DuckDBPyConnection, session_id: str, tool_use_ids: Sequence[str]
) -> dict[str, str]:
    """Look up recall tool_call ids for harness tool_use ids within one session.

    DuckDB does not use the two-column `idx_tool_use_ids_lookup` for this read, so
    it scans. A result lands soon after its call, so the newest rows are searched
    first and only ids they lack cost a scan of the whole table. A session that
    repeats a harness id resolves to its newest row either way.

    The ID binding is bounded even for a very active session.
    """
    if not tool_use_ids:
        return {}
    # Deleted rows keep their positions, so a count can only widen the tail.
    row = conn.execute("SELECT count(*) FROM tool_use_ids").fetchone()
    assert row is not None
    recent_from = max(0, int(row[0]) - _RECENT_TOOL_USE_ROWS)

    def find(wanted: Sequence[str], first_row: int) -> dict[str, str]:
        found: dict[str, str] = {}
        for chunk in batched(wanted, _ID_LOOKUP_CHUNK):
            predicate, parameters = id_set_predicate("tool_use_id", chunk)
            rows = conn.execute(
                "SELECT tool_use_id, tool_call_id FROM tool_use_ids "
                f"WHERE rowid >= ? AND session_id = ? AND {predicate}",
                [first_row, session_id, *parameters],
            ).fetchall()
            found.update({str(row[0]): str(row[1]) for row in rows})
        return found

    resolved = find(tool_use_ids, recent_from)
    older = [identifier for identifier in tool_use_ids if identifier not in resolved]
    if older and recent_from > 0:
        resolved |= find(older, 0)
    return resolved


def fetch_tool_use_ids(
    conn: duckdb.DuckDBPyConnection, tool_call_ids: Sequence[str]
) -> dict[str, str]:
    """Return the stored harness tool_use id for each recall tool_call id.

    The inverse of `resolve_tool_call_ids`, and chunked for the same reason.
    """
    stored: dict[str, str] = {}
    for chunk in batched(tool_call_ids, _ID_LOOKUP_CHUNK):
        predicate, parameters = id_set_predicate("tool_call_id", chunk)
        rows = conn.execute(
            f"SELECT tool_call_id, tool_use_id FROM tool_use_ids WHERE {predicate}", parameters
        ).fetchall()
        stored.update({str(row[0]): str(row[1]) for row in rows})
    return stored


def delete_tool_call_tail_facts(
    conn: duckdb.DuckDBPyConnection, tool_call_ids: Sequence[str]
) -> None:
    """Retire the mapping and any paired result for these recall tool_call ids.

    The two rows always go together: recall tool_call ids are positional, so a
    result left behind after its call is removed or repointed is adopted by
    whatever call next lands on that id. Deleting results first keeps the
    invariant every other query relies on — a `tool_results` row is reachable
    through `tool_use_ids`.
    """
    if not tool_call_ids:
        return
    for start in range(0, len(tool_call_ids), _ID_LOOKUP_CHUNK):
        chunk = tool_call_ids[start : start + _ID_LOOKUP_CHUNK]
        with _bound_identifiers(conn, chunk):
            conn.execute(
                "DELETE FROM tool_results WHERE tool_call_id IN (SELECT id FROM _recall_bound_ids)"
            )
            conn.execute(
                "DELETE FROM tool_use_ids WHERE tool_call_id IN (SELECT id FROM _recall_bound_ids)"
            )


def delete_removed_messages(transaction: TransactionCapability, message_ids: Sequence[str]) -> None:
    """Delete removed messages and their companions inside `transaction`."""
    if not message_ids:
        return

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        for batch in batched(message_ids, 256):
            owned, params = id_set_predicate("message_id", batch)
            queue_keys, queue_params = id_set_predicate("target_id", batch)
            conn.execute(
                f"DELETE FROM semantic_repair_queue WHERE kind = 'message' AND {queue_keys}",
                queue_params,
            )
            conn.execute(f"DELETE FROM message_embeddings WHERE {owned}", params)
            conn.execute(f"DELETE FROM message_state WHERE {owned}", params)
            removed, r_params = id_set_predicate("id", batch)
            conn.execute(f"DELETE FROM messages WHERE {removed}", r_params)

    with track_pending_embeds(transaction, message_ids=message_ids):
        transaction.call("queries:delete_removed_messages", work)


def delete_removed_tool_calls(
    transaction: TransactionCapability, tool_call_ids: Sequence[str]
) -> None:
    """Delete removed tool calls and their companions inside `transaction`."""
    if not tool_call_ids:
        return

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        for batch in batched(tool_call_ids, 256):
            owned, params = id_set_predicate("tool_call_id", batch)
            queue_keys, queue_params = id_set_predicate("target_id", batch)
            conn.execute(
                f"DELETE FROM semantic_repair_queue WHERE kind = 'tool_call' AND {queue_keys}",
                queue_params,
            )
            conn.execute(f"DELETE FROM tool_call_embeddings WHERE {owned}", params)
            delete_tool_call_tail_facts(conn, list(batch))
            removed, r_params = id_set_predicate("id", batch)
            conn.execute(f"DELETE FROM tool_calls WHERE {removed}", r_params)

    with track_pending_embeds(transaction, tool_call_ids=tool_call_ids):
        transaction.call("queries:delete_removed_tool_calls", work)
