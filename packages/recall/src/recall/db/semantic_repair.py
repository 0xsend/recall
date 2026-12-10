"""Own companion writes and classify their missing fields in the same transaction."""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched
from typing import Final

import duckdb

from recall.core.enrichment_capacity import (
    BATCH_BYTES_MAX,
    ITEM_BYTES_MAX,
    TARGET_ROWS_MAX,
    UTF8_BYTES_PER_CHARACTER,
)
from recall.core.fts_text import sql_is_non_blank
from recall.core.semantic_repair import (
    ExcludedItem,
    RepairKey,
    RepairKind,
    SemanticRepairStatus,
)
from recall.core.time import utcnow_naive
from recall.db.connection import registered_relation, session_setting
from recall.db.lease import DbLease, TransactionCapability
from recall.db.mutations import execute_count
from recall.db.pending_embeds import track_pending_embeds

logger = logging.getLogger(__name__)

SEMANTIC_AUDIT_VERSION: Final = 1
SEMANTIC_REPAIR_QUEUE_DDL: Final = """
CREATE TABLE IF NOT EXISTS semantic_repair_queue (
    kind TEXT NOT NULL CHECK (kind IN ('message', 'tool_call')),
    target_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    queued_at TIMESTAMP NOT NULL,
    excluded_reason TEXT,
    PRIMARY KEY (kind, target_id)
)
"""
AUDIT_SESSIONS_PER_PAGE: Final = 16
# Messages plus tool calls per audit page. A page always takes its first session whole,
# because REQ-ADAPT-024 commits a session's enqueues and the cursor together.
AUDIT_TARGETS_PER_PAGE: Final = 32768
EXCLUSION_PAGE_SIZE: Final = 8
EXCLUDED_CAPACITY_REASON: Final = f"enrichment input exceeds the {ITEM_BYTES_MAX} byte capacity"
_COMPANION_WRITE_BATCH: Final = 256
# Ids per primary-key lookup. Vector columns cost more per statement than per row when
# fetched through an index (aem5: 23,745 rows took 7.1 s in 1,024-id statements and 0.85 s
# in one), so lookups are as large as the index-scan threshold below allows.
KEY_BATCH: Final = 32768
# DuckDB plans an index scan only while a filter matches at most this many rows (default
# 2,048, or 0.1% of the table); above it the same statement scans every row group.
_INDEX_SCAN_ROWS_MAX: Final = 2 * KEY_BATCH
_MESSAGE_PAYLOAD_BYTES: Final = f"""{UTF8_BYTES_PER_CHARACTER} * (
    COALESCE(length(content), 0) + COALESCE(length(thinking), 0)
    + COALESCE(length(context_text), 0)
)"""
_TOOL_PAYLOAD_BYTES: Final = f"{UTF8_BYTES_PER_CHARACTER} * COALESCE(length(bash_command), 0)"


class _IndexedReads:
    """Read the large tables only by key, so every statement is an index scan.

    A filter on any other column of these tables, or a join that drives one, makes DuckDB
    scan the whole table (gigabytes on a large index) however few rows qualify. Missing-field
    tests and sizes are projected columns and are decided in Python instead.
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self.conn = conn

    def lookup(
        self, table: str, key: str, columns: Sequence[str], ids: Sequence[str]
    ) -> list[tuple]:
        from recall.db.queries import id_set_predicate

        rows: list[tuple] = []
        for batch in batched(ids, KEY_BATCH):
            predicate, parameters = id_set_predicate(key, batch)
            rows += self.conn.execute(
                f"SELECT {key}, {', '.join(columns)} FROM {table} WHERE {predicate}", parameters
            ).fetchall()
        return rows

    def session_targets(self, table: str, session_id: str) -> list[str]:
        from recall.db.queries import id_set_predicate

        predicate, parameters = id_set_predicate("session_id", [session_id])
        return [
            row[0]
            for row in self.conn.execute(
                f"SELECT id FROM {table} WHERE {predicate}", parameters
            ).fetchall()
        ]


@contextmanager
def _indexed_reads(conn: duckdb.DuckDBPyConnection) -> Generator[_IndexedReads, None, None]:
    with session_setting(conn, "index_scan_max_count", _INDEX_SCAN_ROWS_MAX):
        yield _IndexedReads(conn)


@dataclass(frozen=True)
class _Gap:
    """A companion field that is NULL beside non-blank input."""

    session_id: str
    payload_bytes: int

    @property
    def excluded_reason(self) -> str | None:
        return EXCLUDED_CAPACITY_REASON if self.payload_bytes > ITEM_BYTES_MAX else None


def _message_gaps(reads: _IndexedReads, ids: Sequence[str]) -> dict[str, _Gap]:
    empty = {
        message_id: (content, thinking)
        for message_id, content, thinking in reads.lookup(
            "message_embeddings",
            "message_id",
            ("content_embedding IS NULL", "thinking_embedding IS NULL"),
            ids,
        )
        if content or thinking
    }
    if not empty:
        return {}
    payloads = {
        message_id: payload_bytes
        for message_id, has_content, has_thinking, payload_bytes in reads.lookup(
            "message_state",
            "message_id",
            (sql_is_non_blank("content"), sql_is_non_blank("thinking"), _MESSAGE_PAYLOAD_BYTES),
            list(empty),
        )
        if (empty[message_id][0] and has_content) or (empty[message_id][1] and has_thinking)
    }
    if not payloads:
        return {}
    return {
        message_id: _Gap(session_id, payloads[message_id])
        for message_id, session_id in reads.lookup(
            "messages", "id", ("session_id",), list(payloads)
        )
    }


def _tool_call_gaps(reads: _IndexedReads, ids: Sequence[str]) -> dict[str, _Gap]:
    empty = [
        tool_call_id
        for tool_call_id, missing in reads.lookup(
            "tool_call_embeddings", "tool_call_id", ("bash_embedding IS NULL",), ids
        )
        if missing
    ]
    if not empty:
        return {}
    return {
        tool_call_id: _Gap(session_id, payload_bytes)
        for tool_call_id, session_id, has_command, payload_bytes in reads.lookup(
            "tool_calls",
            "id",
            ("session_id", sql_is_non_blank("bash_command"), _TOOL_PAYLOAD_BYTES),
            empty,
        )
        if has_command
    }


_GAPS: Final = {RepairKind.MESSAGE: _message_gaps, RepairKind.TOOL_CALL: _tool_call_gaps}
_TARGET_TABLES: Final = {RepairKind.MESSAGE: "messages", RepairKind.TOOL_CALL: "tool_calls"}
_COMPANION_TABLES: Final = {
    RepairKind.MESSAGE: ("message_embeddings", "message_id"),
    RepairKind.TOOL_CALL: ("tool_call_embeddings", "tool_call_id"),
}


def _queue_source(ids: Sequence[str], gaps: dict[str, _Gap]) -> object:
    import pyarrow as pa

    found = [gaps.get(identifier) for identifier in ids]
    return pa.table(
        {
            "target_id": pa.array(ids, type=pa.string()),
            "session_id": pa.array([gap and gap.session_id for gap in found], type=pa.string()),
            "excluded_reason": pa.array(
                [gap and gap.excluded_reason for gap in found], type=pa.string()
            ),
        }
    )


def _enqueue(reads: _IndexedReads, kind: RepairKind, ids: Sequence[str]) -> int:
    """Discover historical gaps without changing rows the writer already classified."""
    gaps = _GAPS[kind](reads, ids)
    if not gaps:
        return 0
    with registered_relation(reads.conn, "_semantic_repair_found", _queue_source(list(gaps), gaps)):
        return execute_count(
            reads.conn,
            """
            INSERT INTO semantic_repair_queue
                (kind, target_id, session_id, queued_at, excluded_reason)
            SELECT ?, target_id, session_id, ?, excluded_reason FROM _semantic_repair_found
            ON CONFLICT (kind, target_id) DO NOTHING
            """,
            [kind.value, utcnow_naive()],
        )


def _reconcile(reads: _IndexedReads, kind: RepairKind, ids: Iterable[str]) -> None:
    """Make each id's queue row match its current gap: insert, reclassify or delete."""
    for batch in batched(dict.fromkeys(ids), KEY_BATCH):
        source = _queue_source(batch, _GAPS[kind](reads, batch))
        with registered_relation(reads.conn, "_semantic_repair_classified", source):
            reads.conn.execute(
                """
                MERGE INTO semantic_repair_queue q
                USING _semantic_repair_classified s
                ON q.kind = ? AND q.target_id = s.target_id
                WHEN MATCHED AND s.session_id IS NULL THEN DELETE
                WHEN MATCHED AND (
                    q.session_id IS DISTINCT FROM s.session_id
                    OR q.excluded_reason IS DISTINCT FROM s.excluded_reason
                ) THEN UPDATE SET session_id = s.session_id, excluded_reason = s.excluded_reason
                WHEN NOT MATCHED AND s.session_id IS NOT NULL THEN
                    INSERT (kind, target_id, session_id, queued_at, excluded_reason)
                    VALUES (?, s.target_id, s.session_id, ?, s.excluded_reason)
                """,
                [kind.value, kind.value, utcnow_naive()],
            )


def reclassify_message_embeddings(
    transaction: TransactionCapability, message_ids: Sequence[str]
) -> None:
    """Reconcile changed input whose stored pair still has the same bytes."""
    if not message_ids:
        return

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        with _indexed_reads(conn) as reads:
            _reconcile(reads, RepairKind.MESSAGE, message_ids)

    transaction.call("semantic_repair:reclassify_messages", work)


def insert_message_embeddings(
    transaction: TransactionCapability,
    rows: list[tuple[str, list[float] | None, list[float] | None]],
    *,
    replace: bool = False,
) -> None:
    """Publish explicit pairs, preserving existing companions unless replacing."""
    if not rows:
        return
    import pyarrow as pa

    ids = [row[0] for row in rows]
    columns = pa.table(
        {
            "message_id": pa.array(ids, type=pa.string()),
            "content_embedding": pa.array([row[1] for row in rows], type=pa.list_(pa.float32())),
            "thinking_embedding": pa.array([row[2] for row in rows], type=pa.list_(pa.float32())),
        }
    )

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        with registered_relation(conn, "_emb_batch", columns):
            conflict = "REPLACE" if replace else "IGNORE"
            conn.execute(f"INSERT OR {conflict} INTO message_embeddings SELECT * FROM _emb_batch")
        with _indexed_reads(conn) as reads:
            _reconcile(reads, RepairKind.MESSAGE, ids)

    with track_pending_embeds(transaction, message_ids=ids):
        transaction.call("semantic_repair:insert_message", work)


def insert_tool_call_embeddings(
    transaction: TransactionCapability,
    rows: list[tuple[str, list[float] | None]],
) -> None:
    """Publish changed vectors while avoiding dead row versions for identical input."""
    if not rows:
        return
    import pyarrow as pa

    from recall.db.queries import id_set_predicate

    ids = [row[0] for row in rows]
    selected, parameters = id_set_predicate("tool_call_id", ids)
    columns = pa.table(
        {
            "tool_call_id": pa.array(ids, type=pa.string()),
            "bash_embedding": pa.array([row[1] for row in rows], type=pa.list_(pa.float32())),
        }
    )

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        with registered_relation(conn, "_tc_emb_batch", columns):
            conn.execute(
                f"""
                INSERT OR REPLACE INTO tool_call_embeddings
                SELECT b.tool_call_id, b.bash_embedding
                FROM _tc_emb_batch b
                LEFT JOIN (
                    SELECT tool_call_id, bash_embedding FROM tool_call_embeddings WHERE {selected}
                ) e ON e.tool_call_id = b.tool_call_id
                WHERE e.tool_call_id IS NULL OR e.bash_embedding IS DISTINCT FROM b.bash_embedding
                """,
                parameters,
            )
        with _indexed_reads(conn) as reads:
            _reconcile(reads, RepairKind.TOOL_CALL, ids)

    with track_pending_embeds(transaction, tool_call_ids=ids):
        transaction.call("semantic_repair:insert_tool_call", work)


def invalidate_message_embeddings(
    transaction: TransactionCapability,
    message_ids: Iterable[str],
    *,
    content: bool = True,
    thinking: bool = True,
    retire_unqueued: bool = True,
) -> None:
    """Invalidate changed fields, keeping every queued companion and valid sibling."""
    fields = tuple(
        name
        for changed, name in ((content, "content_embedding"), (thinking, "thinking_embedding"))
        if changed
    )
    assert fields
    _invalidate(transaction, RepairKind.MESSAGE, message_ids, fields, retire_unqueued)


def invalidate_tool_call_embeddings(
    transaction: TransactionCapability, tool_call_ids: Iterable[str]
) -> None:
    _invalidate(transaction, RepairKind.TOOL_CALL, tool_call_ids, ("bash_embedding",), True)


def _invalidate(
    transaction: TransactionCapability,
    kind: RepairKind,
    ids: Iterable[str],
    fields: tuple[str, ...],
    retire_unqueued: bool,
) -> None:
    keys = list(dict.fromkeys(ids))
    if not keys:
        return
    from recall.db.queries import id_set_predicate

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        for batch in batched(keys, _COMPANION_WRITE_BATCH):
            scope, parameters = id_set_predicate(_COMPANION_TABLES[kind][1], batch)
            _clear_companion_fields(conn, kind, scope, parameters, fields, retire_unqueued)
        with _indexed_reads(conn) as reads:
            _reconcile(reads, kind, keys)

    if retire_unqueued:
        with track_pending_embeds(
            transaction,
            message_ids=keys if kind == RepairKind.MESSAGE else (),
            tool_call_ids=keys if kind == RepairKind.TOOL_CALL else (),
        ):
            transaction.call("semantic_repair:invalidate", work)
    else:
        transaction.call("semantic_repair:invalidate_fields", work)


def _clear_companion_fields(
    conn: duckdb.DuckDBPyConnection,
    kind: RepairKind,
    scope: str,
    parameters: Sequence[object],
    fields: tuple[str, ...],
    retire_unqueued: bool,
) -> None:
    table, id_column = _COMPANION_TABLES[kind]
    if retire_unqueued:
        conn.execute(
            f"""
            DELETE FROM {table}
            WHERE {scope} AND {id_column} NOT IN (
                SELECT target_id FROM semantic_repair_queue WHERE kind = '{kind.value}'
            )
            """,
            parameters,
        )
    assignments = ", ".join(f"{field} = NULL" for field in fields)
    has_vector = " OR ".join(f"{field} IS NOT NULL" for field in fields)
    conn.execute(
        f"UPDATE {table} SET {assignments} WHERE {scope} AND ({has_vector})",
        parameters,
    )


def initialize_semantic_audit(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "UPDATE runtime_state SET semantic_audit_version = ? WHERE singleton",
        [SEMANTIC_AUDIT_VERSION],
    )


def _audit_state(conn: duckdb.DuckDBPyConnection) -> tuple[bool, str | None]:
    row = conn.execute(
        "SELECT semantic_audit_version, semantic_audit_cursor FROM runtime_state WHERE singleton"
    ).fetchone()
    assert row is not None
    return int(row[0] or 0) >= SEMANTIC_AUDIT_VERSION, row[1]


@dataclass(frozen=True)
class _AuditPage:
    sessions: tuple[str, ...]
    targets: dict[RepairKind, list[str]]

    @property
    def target_count(self) -> int:
        return sum(len(ids) for ids in self.targets.values())


def _audit_page(reads: _IndexedReads, candidates: Sequence[str]) -> _AuditPage:
    """Take whole sessions in order while their targets fit, and always the first."""
    # WAIVER(audit writer bound): REQ-ADAPT-024 commits one session's enqueues with the
    # cursor, so a session above AUDIT_TARGETS_PER_PAGE is one transaction whose hold grows
    # about 40 us per target (the largest aem5 session, 30,726 targets, classifies in
    # 1.1-1.7 s; the 5 s floor is projected near 100,000). Approved by the maintainer at
    # plan review, 2026-12-10T13:58:42Z. Debt: removed by amending REQ-ADAPT-024 to let
    # one session span consecutive transactions, the cursor advancing in the last.
    assert candidates
    sessions: list[str] = []
    targets: dict[RepairKind, list[str]] = {kind: [] for kind in RepairKind}
    for session_id in candidates:
        found = {
            kind: reads.session_targets(_TARGET_TABLES[kind], session_id) for kind in RepairKind
        }
        size = sum(len(ids) for ids in found.values())
        page_size = sum(len(ids) for ids in targets.values())
        if sessions and page_size + size > AUDIT_TARGETS_PER_PAGE:
            break
        sessions.append(session_id)
        for kind, ids in found.items():
            targets[kind] += ids
    return _AuditPage(tuple(sessions), targets)


def advance_semantic_audit(lease: DbLease) -> bool:
    """Classify one page and its cursor atomically. Return whether a page ran."""
    complete, cursor = lease.call("semantic_repair:audit_state", _audit_state)
    if complete:
        return False

    def audit(conn: duckdb.DuckDBPyConnection) -> tuple[_AuditPage | None, int]:
        candidates = [
            row[0]
            for row in conn.execute(
                "SELECT id FROM sessions WHERE ? IS NULL OR id > ? ORDER BY id LIMIT ?",
                [cursor, cursor, AUDIT_SESSIONS_PER_PAGE],
            ).fetchall()
        ]
        if not candidates:
            initialize_semantic_audit(conn)
            return None, 0
        with _indexed_reads(conn) as reads:
            page = _audit_page(reads, candidates)
            classified = sum(_enqueue(reads, kind, ids) for kind, ids in page.targets.items())
        conn.execute(
            "UPDATE runtime_state SET semantic_audit_cursor = ? WHERE singleton",
            [page.sessions[-1]],
        )
        return page, classified

    with lease.transaction("semantic_repair:audit_page") as tx:
        page, classified = tx.call("semantic_repair:audit_page", audit)
    if page is None:
        logger.info("semantic audit complete")
        return False
    if page.target_count > AUDIT_TARGETS_PER_PAGE:
        logger.warning(
            "semantic audit session %s has %d targets, above the %d-target page bound",
            page.sessions[0],
            page.target_count,
            AUDIT_TARGETS_PER_PAGE,
        )
    logger.info(
        "semantic audit page sessions=%d targets=%d classified=%d first=%s last=%s",
        len(page.sessions),
        page.target_count,
        classified,
        page.sessions[0],
        page.sessions[-1],
    )
    return True


def read_semantic_repair_status(
    conn: duckdb.DuckDBPyConnection,
    *,
    enabled: bool,
    after: RepairKey | None = None,
    offline: bool = False,
) -> SemanticRepairStatus | None:
    """Read repair progress inside the caller's coverage and pending snapshot."""
    if offline:
        from recall.db.schema import check_schema_compatibility

        version = check_schema_compatibility(conn)
        if version is None or version < 46:
            return None
    complete, cursor = _audit_state(conn)
    counts = conn.execute(
        """
        SELECT count(*) FILTER (WHERE excluded_reason IS NULL),
               count(*) FILTER (WHERE excluded_reason IS NOT NULL)
        FROM semantic_repair_queue
        """
    ).fetchone()
    assert counts is not None
    queued, excluded = counts
    session_counts = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE id <= ?) FROM sessions", [cursor]
    ).fetchone()
    assert session_counts is not None
    total, audited = session_counts
    rows = (
        conn.execute(
            """
        SELECT kind, target_id, session_id, excluded_reason
        FROM semantic_repair_queue
        WHERE excluded_reason IS NOT NULL AND (? IS NULL OR (kind, target_id) > (?, ?))
        ORDER BY kind, target_id LIMIT ?
        """,
            [
                after.kind.value if after else None,
                after.kind.value if after else None,
                after.id if after else None,
                EXCLUSION_PAGE_SIZE + 1,
            ],
        ).fetchall()
        if excluded
        else []
    )
    items: list[ExcludedItem] = [
        {"kind": RepairKind(kind), "id": identifier, "session_id": session_id, "reason": reason}
        for kind, identifier, session_id, reason in rows[:EXCLUSION_PAGE_SIZE]
    ]
    result: SemanticRepairStatus = {
        "state": "complete",
        "queued": queued,
        "excluded": excluded,
        "excluded_items": items,
        "excluded_next": (
            RepairKey(items[-1]["kind"], items[-1]["id"]).token()
            if len(rows) > EXCLUSION_PAGE_SIZE
            else None
        ),
        "audited_sessions": None if offline else total if complete else audited,
        "total_sessions": total,
    }
    if not enabled:
        result["state"] = "disabled"
    elif not complete:
        result["state"] = "auditing"
    elif queued:
        result["state"] = "repairing"
    return result


@dataclass(frozen=True)
class MessageRepair:
    id: str
    session_id: str
    content: str | None
    thinking: str | None
    context_text: str
    context_mode: str
    missing_content: bool
    missing_thinking: bool


@dataclass(frozen=True)
class ToolRepair:
    id: str
    session_id: str
    command: str


@dataclass(frozen=True)
class RepairBatch:
    messages: tuple[MessageRepair, ...]
    tools: tuple[ToolRepair, ...]
    reclassify: tuple[RepairKey, ...]


def select_semantic_repairs(conn: duckdb.DuckDBPyConnection) -> RepairBatch:
    """Limit identities and payload bytes before reading text into Python."""
    rows = conn.execute(
        """
        SELECT kind, target_id FROM semantic_repair_queue
        WHERE excluded_reason IS NULL
        ORDER BY queued_at, kind, target_id LIMIT ?
        """,
        [TARGET_ROWS_MAX],
    ).fetchall()
    keys = [RepairKey(RepairKind(kind), identifier) for kind, identifier in rows]
    with _indexed_reads(conn) as reads:
        sizes: dict[RepairKey, int] = {}
        for kind in RepairKind:
            identifiers = [key.id for key in keys if key.kind == kind]
            for identifier, gap in _GAPS[kind](reads, identifiers).items():
                sizes[RepairKey(kind, identifier)] = gap.payload_bytes

        admitted: dict[RepairKind, list[str]] = {kind: [] for kind in RepairKind}
        reclassify: list[RepairKey] = []
        total = 0
        for key in keys:
            size = sizes.get(key)
            if size is None or size > ITEM_BYTES_MAX:
                reclassify.append(key)
            elif total and total + size > BATCH_BYTES_MAX:
                break
            else:
                admitted[key.kind].append(key.id)
                total += size

        return RepairBatch(
            _read_message_repairs(reads, admitted[RepairKind.MESSAGE]),
            _read_tool_repairs(reads, admitted[RepairKind.TOOL_CALL]),
            tuple(reclassify),
        )


def _read_message_repairs(reads: _IndexedReads, ids: Sequence[str]) -> tuple[MessageRepair, ...]:
    if not ids:
        return ()
    sessions = dict(reads.lookup("messages", "id", ("session_id",), ids))
    inputs = {
        row[0]: row[1:]
        for row in reads.lookup(
            "message_state",
            "message_id",
            (
                "content",
                "thinking",
                "COALESCE(context_text, '')",
                "COALESCE(context_mode, 'off')",
                sql_is_non_blank("content"),
                sql_is_non_blank("thinking"),
            ),
            ids,
        )
    }
    empty = {
        row[0]: row[1:]
        for row in reads.lookup(
            "message_embeddings",
            "message_id",
            ("content_embedding IS NULL", "thinking_embedding IS NULL"),
            ids,
        )
    }
    repairs = []
    for message_id in ids:
        if message_id not in sessions or message_id not in inputs or message_id not in empty:
            continue
        content, thinking, context_text, context_mode, has_content, has_thinking = inputs[
            message_id
        ]
        content_empty, thinking_empty = empty[message_id]
        repairs.append(
            MessageRepair(
                message_id,
                sessions[message_id],
                content,
                thinking,
                context_text,
                context_mode,
                content_empty and has_content,
                thinking_empty and has_thinking,
            )
        )
    return tuple(repairs)


def _read_tool_repairs(reads: _IndexedReads, ids: Sequence[str]) -> tuple[ToolRepair, ...]:
    if not ids:
        return ()
    empty = {
        tool_call_id
        for tool_call_id, missing in reads.lookup(
            "tool_call_embeddings", "tool_call_id", ("bash_embedding IS NULL",), ids
        )
        if missing
    }
    calls = {
        tool_call_id: (session_id, command)
        for tool_call_id, session_id, command, has_command in reads.lookup(
            "tool_calls",
            "id",
            ("session_id", "bash_command", sql_is_non_blank("bash_command")),
            ids,
        )
        if has_command and tool_call_id in empty
    }
    return tuple(
        ToolRepair(tool_call_id, *calls[tool_call_id])
        for tool_call_id in ids
        if tool_call_id in calls
    )


@dataclass(frozen=True)
class MessageRepairResult:
    input: MessageRepair
    content: list[float] | None
    thinking: list[float] | None


@dataclass(frozen=True)
class ToolRepairResult:
    input: ToolRepair
    embedding: list[float] | None


@dataclass(frozen=True)
class GeneratedRepairs:
    messages: tuple[MessageRepairResult, ...]
    tools: tuple[ToolRepairResult, ...]
    reclassify: tuple[RepairKey, ...]


_MESSAGE_FIELDS: Final = ("content_embedding", "thinking_embedding")


def _queue_rows(
    conn: duckdb.DuckDBPyConnection, kind: RepairKind, ids: Sequence[str]
) -> dict[str, tuple[str, str | None]]:
    """Return each queued id's session and exclusion reason."""
    from recall.db.queries import id_set_predicate

    predicate, parameters = id_set_predicate("target_id", ids)
    return {
        target_id: (session_id, excluded_reason)
        for target_id, session_id, excluded_reason in conn.execute(
            f"""
            SELECT target_id, session_id, excluded_reason FROM semantic_repair_queue
            WHERE kind = '{kind.value}' AND {predicate}
            """,
            parameters,
        ).fetchall()
    }


def _matching_inputs(
    conn: duckdb.DuckDBPyConnection, query: str, key: str, snapshot: object, ids: Sequence[str]
) -> list[tuple]:
    """Compare stored input with the snapshot inside DuckDB, by primary key.

    No current text is copied out under the writer: the query projects only the comparison.
    The primary-key list keeps the read an index scan; the join only supplies the snapshot.
    """
    from recall.db.queries import id_set_predicate

    predicate, parameters = id_set_predicate(key, ids)
    with registered_relation(conn, "_semantic_repair_snapshot", snapshot):
        return conn.execute(f"{query} WHERE {predicate}", parameters).fetchall()


def _publish_messages(reads: _IndexedReads, items: Sequence[MessageRepairResult]) -> int:
    import pyarrow as pa

    if not items:
        return 0
    conn = reads.conn
    ids = [item.input.id for item in items]
    snapshot = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "content": pa.array([item.input.content for item in items], type=pa.string()),
            "thinking": pa.array([item.input.thinking for item in items], type=pa.string()),
            "context_text": pa.array([item.input.context_text for item in items], type=pa.string()),
            "context_mode": pa.array([item.input.context_mode for item in items], type=pa.string()),
        }
    )
    unchanged = {
        message_id
        for message_id, same in _matching_inputs(
            conn,
            """
            SELECT ms.message_id,
                   ms.content IS NOT DISTINCT FROM s.content
                   AND ms.thinking IS NOT DISTINCT FROM s.thinking
                   AND COALESCE(ms.context_text, '') = s.context_text
                   AND COALESCE(ms.context_mode, 'off') = s.context_mode
            FROM message_state ms JOIN _semantic_repair_snapshot s ON s.id = ms.message_id
            """,
            "ms.message_id",
            snapshot,
            ids,
        )
        if same
    }
    sessions = dict(reads.lookup("messages", "id", ("session_id",), ids))
    queued = _queue_rows(conn, RepairKind.MESSAGE, ids)
    empty = {
        row[0]: dict(zip(_MESSAGE_FIELDS, row[1:], strict=True))
        for row in reads.lookup(
            "message_embeddings", "message_id", tuple(f"{f} IS NULL" for f in _MESSAGE_FIELDS), ids
        )
    }
    by_fields: dict[tuple[str, ...], list[tuple[str, dict[str, list[float]]]]] = {}
    for item in items:
        original = item.input
        vectors = {
            field: vector
            for field, vector in zip(_MESSAGE_FIELDS, (item.content, item.thinking), strict=True)
            if vector is not None
        }
        assert vectors
        current = empty.get(original.id)
        queue_row = queued.get(original.id)
        valid = (
            original.id in unchanged
            and sessions.get(original.id) == original.session_id
            and queue_row is not None
            and queue_row[1] is None
            and current is not None
            and all(current[field] for field in vectors)
        )
        if valid:
            by_fields.setdefault(tuple(vectors), []).append((original.id, vectors))
    committed = 0
    for fields, group in by_fields.items():
        committed += _update_vectors(conn, "message_embeddings", "message_id", fields, group)
    return committed


def _publish_tools(reads: _IndexedReads, items: Sequence[ToolRepairResult]) -> int:
    import pyarrow as pa

    if not items:
        return 0
    conn = reads.conn
    ids = [item.input.id for item in items]
    snapshot = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "command": pa.array([item.input.command for item in items], type=pa.string()),
        }
    )
    stored = {
        tool_call_id: session_id
        for tool_call_id, session_id, same in _matching_inputs(
            conn,
            """
            SELECT t.id, t.session_id, t.bash_command = s.command
            FROM tool_calls t JOIN _semantic_repair_snapshot s ON s.id = t.id
            """,
            "t.id",
            snapshot,
            ids,
        )
        if same
    }
    queued = _queue_rows(conn, RepairKind.TOOL_CALL, ids)
    empty = {
        tool_call_id
        for tool_call_id, missing in reads.lookup(
            "tool_call_embeddings", "tool_call_id", ("bash_embedding IS NULL",), ids
        )
        if missing
    }
    oversized: list[str] = []
    filled: list[tuple[str, dict[str, list[float]]]] = []
    for item in items:
        original = item.input
        if original.id not in stored or original.id not in empty or original.id not in queued:
            continue
        queue_session, excluded_reason = queued[original.id]
        if item.embedding is None:
            if queue_session == original.session_id:
                oversized.append(original.id)
        elif stored[original.id] == original.session_id and excluded_reason is None:
            filled.append((original.id, {"bash_embedding": item.embedding}))
    if oversized:
        from recall.db.queries import id_set_predicate

        predicate, parameters = id_set_predicate("target_id", oversized)
        conn.execute(
            f"""
            UPDATE semantic_repair_queue SET excluded_reason = ?
            WHERE kind = '{RepairKind.TOOL_CALL.value}' AND {predicate}
            """,
            [EXCLUDED_CAPACITY_REASON, *parameters],
        )
    if not filled:
        return 0
    return _update_vectors(
        conn, "tool_call_embeddings", "tool_call_id", ("bash_embedding",), filled
    )


def _update_vectors(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    key: str,
    fields: tuple[str, ...],
    rows: Sequence[tuple[str, dict[str, list[float]]]],
) -> int:
    """Set exactly these fields on these rows in one statement."""
    import pyarrow as pa

    from recall.db.queries import id_set_predicate

    ids = [identifier for identifier, _vectors in rows]
    columns = {"id": pa.array(ids, type=pa.string())} | {
        field: pa.array([vectors[field] for _id, vectors in rows], type=pa.list_(pa.float32()))
        for field in fields
    }
    predicate, parameters = id_set_predicate(f"e.{key}", ids)
    setters = ", ".join(f"{field} = v.{field}" for field in fields)
    with registered_relation(conn, "_semantic_repair_vectors", pa.table(columns)):
        return execute_count(
            conn,
            f"UPDATE {table} e SET {setters} FROM _semantic_repair_vectors v "
            f"WHERE {predicate} AND e.{key} = v.id",
            parameters,
        )


def publish_semantic_repairs(lease: DbLease, repairs: GeneratedRepairs) -> int:
    """Fill only NULL fields whose text, context and ownership still match."""
    if not (repairs.messages or repairs.tools or repairs.reclassify):
        return 0

    def publish(conn: duckdb.DuckDBPyConnection) -> int:
        reconcile: dict[RepairKind, list[str]] = {
            kind: [key.id for key in repairs.reclassify if key.kind == kind] for kind in RepairKind
        }
        # A tool result without a vector marks its row excluded; reclassifying it from input
        # size alone would undo that, so only filled tool calls are reconciled.
        reconcile[RepairKind.MESSAGE] += [item.input.id for item in repairs.messages]
        reconcile[RepairKind.TOOL_CALL] += [
            item.input.id for item in repairs.tools if item.embedding is not None
        ]
        with _indexed_reads(conn) as reads:
            committed = _publish_messages(reads, repairs.messages)
            committed += _publish_tools(reads, repairs.tools)
            for kind, ids in reconcile.items():
                _reconcile(reads, kind, ids)
        return committed

    with lease.transaction("semantic_repair:publish") as tx:
        return tx.call("semantic_repair:publish", publish)


_CARRIED_CONTENT_NON_BLANK: Final = sql_is_non_blank("ss.content")
_CARRIED_THINKING_NON_BLANK: Final = sql_is_non_blank("ss.thinking")


def carried_message_vectors_select(*, has_repair_queue: bool) -> str:
    queued = (
        """
        OR EXISTS (
            SELECT 1 FROM semantic_repair_queue q
            WHERE q.kind = 'message' AND q.target_id = p.id
        )
    """
        if has_repair_queue
        else ""
    )
    return f"""
    SELECT
        s.id AS successor_message,
        CASE WHEN {_CARRIED_CONTENT_NON_BLANK} THEN e.content_embedding ELSE NULL END,
        CASE WHEN {_CARRIED_THINKING_NON_BLANK} THEN e.thinking_embedding ELSE NULL END
    FROM messages p
    JOIN message_state ps ON ps.message_id = p.id
    JOIN message_embeddings e ON e.message_id = p.id
    JOIN messages s ON s.session_id = ? AND s.idx = p.idx
    JOIN message_state ss ON ss.message_id = s.id
    LEFT JOIN message_embeddings target ON target.message_id = s.id
    WHERE p.session_id = ? AND target.message_id IS NULL
      AND ss.role = ps.role
      AND ss.content IS NOT DISTINCT FROM ps.content
      AND ss.thinking IS NOT DISTINCT FROM ps.thinking
      AND COALESCE(ss.context_text, '') = COALESCE(ps.context_text, '')
      AND COALESCE(ss.context_mode, 'off') = COALESCE(ps.context_mode, 'off')
      AND (
          ({_CARRIED_CONTENT_NON_BLANK} AND e.content_embedding IS NOT NULL)
          OR ({_CARRIED_THINKING_NON_BLANK} AND e.thinking_embedding IS NOT NULL)
          {queued}
      )
"""


CARRIED_TOOL_VECTORS_SELECT: Final = """
    SELECT s.id AS successor_tool_call, e.bash_embedding
    FROM tool_calls p
    JOIN tool_call_embeddings e ON e.tool_call_id = p.id
    JOIN tool_calls s ON s.session_id = ? AND s.idx = p.idx
    LEFT JOIN messages pm ON pm.id = p.message_id
    LEFT JOIN messages sm ON sm.id = s.message_id
    LEFT JOIN tool_call_embeddings target ON target.tool_call_id = s.id
    WHERE p.session_id = ? AND target.tool_call_id IS NULL
      AND s.bash_command IS NOT DISTINCT FROM p.bash_command
      AND ((p.message_id IS NULL AND s.message_id IS NULL) OR pm.idx = sm.idx)
"""


def carry_move_embeddings(
    transaction: TransactionCapability, predecessor_id: str, successor_id: str
) -> None:
    """Keep vectors and gaps whose inputs match across the move."""

    def carry(conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute(
            "INSERT INTO message_embeddings "
            + carried_message_vectors_select(has_repair_queue=True),
            [successor_id, predecessor_id],
        )
        conn.execute(
            "INSERT INTO tool_call_embeddings " + CARRIED_TOOL_VECTORS_SELECT,
            [successor_id, predecessor_id],
        )
        with _indexed_reads(conn) as reads:
            for kind, table in _TARGET_TABLES.items():
                _reconcile(reads, kind, reads.session_targets(table, successor_id))

    transaction.call("semantic_repair:carry_move_embeddings", carry)


def carry_move_context_embeddings(transaction: TransactionCapability) -> None:
    """Replace embeddings for context already transferred to the surviving message."""

    def carry(conn: duckdb.DuckDBPyConnection) -> None:
        keys = "SELECT successor_message FROM carried_contexts"
        _clear_companion_fields(
            conn,
            RepairKind.MESSAGE,
            f"message_id IN ({keys})",
            (),
            ("content_embedding", "thinking_embedding"),
            True,
        )
        content = sql_is_non_blank("ms.content")
        thinking = sql_is_non_blank("ms.thinking")
        conn.execute(
            f"""
            INSERT OR REPLACE INTO message_embeddings
            SELECT c.successor_message,
                CASE WHEN {content} THEN e.content_embedding ELSE NULL END,
                CASE WHEN {thinking} THEN e.thinking_embedding ELSE NULL END
            FROM carried_contexts c
            JOIN message_embeddings e ON e.message_id = c.predecessor_message
            JOIN message_state ms ON ms.message_id = c.successor_message
            WHERE ({content} AND e.content_embedding IS NOT NULL)
               OR ({thinking} AND e.thinking_embedding IS NOT NULL)
               OR EXISTS (
                   SELECT 1 FROM semantic_repair_queue q
                   WHERE q.kind = 'message' AND q.target_id = c.predecessor_message
               )
            """
        )
        successors = [row[0] for row in conn.execute(keys).fetchall()]
        with _indexed_reads(conn) as reads:
            _reconcile(reads, RepairKind.MESSAGE, successors)

    transaction.call("semantic_repair:carry_move_context_embeddings", carry)


def adopt_move_embeddings(
    transaction: TransactionCapability, kind: RepairKind, session_id: str
) -> None:
    """Move companion and queue keys together into the predecessor's namespace."""
    table, id_column = _COMPANION_TABLES[kind]

    def adopt(conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute(
            f"""
            UPDATE {table} SET {id_column} = m.id
            FROM move_ids m WHERE {id_column} = m.old_id
            """
        )
        conn.execute(
            """
            UPDATE semantic_repair_queue q SET target_id = m.id, session_id = ?
            FROM move_ids m WHERE q.kind = ? AND q.target_id = m.old_id
            """,
            [session_id, kind.value],
        )

    transaction.call("semantic_repair:adopt_move_embeddings", adopt)


def restore_queue_companions_after_resize(transaction: TransactionCapability) -> None:
    """Keep queued processed markers while replacing incompatible vector storage."""

    def restore(conn: duckdb.DuckDBPyConnection) -> None:
        from recall.db.migrations import table_exists

        if table_exists(conn, "semantic_repair_queue"):
            for kind, (table, id_column) in _COMPANION_TABLES.items():
                keys = f"SELECT target_id FROM semantic_repair_queue WHERE kind = '{kind.value}'"
                conn.execute(f"INSERT INTO {table} ({id_column}) {keys}")
                queued = [row[0] for row in conn.execute(keys).fetchall()]
                with _indexed_reads(conn) as reads:
                    _reconcile(reads, kind, queued)

    transaction.call("semantic_repair:restore_queue_companions_after_resize", restore)
