"""Own companion writes and classify their missing fields in the same transaction."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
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
from recall.db.connection import registered_relation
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
EXCLUSION_PAGE_SIZE: Final = 8
EXCLUDED_CAPACITY_REASON: Final = f"enrichment input exceeds the {ITEM_BYTES_MAX} byte capacity"
_COMPANION_WRITE_BATCH: Final = 256


@dataclass(frozen=True)
class _Companion:
    table: str
    id_column: str
    target: str
    joins: str
    missing: tuple[str, ...]
    payload_bytes: str

    def gaps(self, scope: str) -> str:
        return f"""
            SELECT {self.target}.id AS target_id, {self.target}.session_id,
                   {self.payload_bytes} AS payload_bytes
            {self.joins}
            WHERE ({scope}) AND ({" OR ".join(self.missing)})
        """


_MESSAGE = _Companion(
    table="message_embeddings",
    id_column="message_id",
    target="m",
    joins="""
        FROM messages m
        JOIN message_state ms ON ms.message_id = m.id
        JOIN message_embeddings e ON e.message_id = m.id
    """,
    missing=(
        f"e.content_embedding IS NULL AND {sql_is_non_blank('ms.content')}",
        f"e.thinking_embedding IS NULL AND {sql_is_non_blank('ms.thinking')}",
    ),
    payload_bytes=f"""{UTF8_BYTES_PER_CHARACTER} * (
        COALESCE(length(ms.content), 0) + COALESCE(length(ms.thinking), 0)
        + COALESCE(length(ms.context_text), 0)
    )""",
)
_TOOL_CALL = _Companion(
    table="tool_call_embeddings",
    id_column="tool_call_id",
    target="t",
    joins="FROM tool_calls t JOIN tool_call_embeddings e ON e.tool_call_id = t.id",
    missing=(f"e.bash_embedding IS NULL AND {sql_is_non_blank('t.bash_command')}",),
    payload_bytes=f"{UTF8_BYTES_PER_CHARACTER} * COALESCE(length(t.bash_command), 0)",
)
_COMPANIONS: Final = {RepairKind.MESSAGE: _MESSAGE, RepairKind.TOOL_CALL: _TOOL_CALL}


def _classify(conn: duckdb.DuckDBPyConnection, kind: RepairKind, scope: str) -> int:
    """Discover historical gaps without changing rows the writer already classified."""
    companion = _COMPANIONS[kind]
    gaps = companion.gaps(f"{companion.target}.{scope}")
    return execute_count(
        conn,
        f"""
        INSERT INTO semantic_repair_queue (kind, target_id, session_id, queued_at, excluded_reason)
        SELECT ?, target_id, session_id, ?,
               CASE WHEN payload_bytes > ? THEN ? END
        FROM ({gaps})
        ON CONFLICT (kind, target_id) DO NOTHING
        """,
        [kind.value, utcnow_naive(), ITEM_BYTES_MAX, EXCLUDED_CAPACITY_REASON],
    )


def _reconcile(
    conn: duckdb.DuckDBPyConnection,
    kind: RepairKind,
    keys: str,
    parameters: Sequence[object] = (),
) -> None:
    companion = _COMPANIONS[kind]
    gaps = companion.gaps(f"{companion.target}.id IN (SELECT target_id FROM affected)")
    conn.execute(
        f"""
        MERGE INTO semantic_repair_queue q
        USING (
            WITH affected(target_id) AS ({keys}), gaps AS ({gaps})
            SELECT affected.target_id, gaps.session_id,
                   CASE WHEN gaps.payload_bytes > ? THEN ? END AS excluded_reason
            FROM affected LEFT JOIN gaps USING (target_id)
        ) s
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
        [
            *parameters,
            ITEM_BYTES_MAX,
            EXCLUDED_CAPACITY_REASON,
            kind.value,
            kind.value,
            utcnow_naive(),
        ],
    )


def reclassify_message_embeddings(
    transaction: TransactionCapability, message_ids: Sequence[str]
) -> None:
    """Reconcile changed input whose stored pair still has the same bytes."""
    if not message_ids:
        return

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        for batch in batched(message_ids, _COMPANION_WRITE_BATCH):
            _reconcile(conn, RepairKind.MESSAGE, "SELECT unnest(?::VARCHAR[])", [list(batch)])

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
            _reconcile(conn, RepairKind.MESSAGE, "SELECT message_id FROM _emb_batch")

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
            _reconcile(conn, RepairKind.TOOL_CALL, "SELECT tool_call_id FROM _tc_emb_batch")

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
            scope, parameters = id_set_predicate(_COMPANIONS[kind].id_column, batch)
            _clear_companion_fields(conn, kind, scope, parameters, fields, retire_unqueued)
            _reconcile(conn, kind, "SELECT unnest(?::VARCHAR[])", [list(batch)])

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
    companion = _COMPANIONS[kind]
    if retire_unqueued:
        conn.execute(
            f"""
            DELETE FROM {companion.table}
            WHERE {scope} AND {companion.id_column} NOT IN (
                SELECT target_id FROM semantic_repair_queue WHERE kind = '{kind.value}'
            )
            """,
            parameters,
        )
    assignments = ", ".join(f"{field} = NULL" for field in fields)
    has_vector = " OR ".join(f"{field} IS NOT NULL" for field in fields)
    conn.execute(
        f"UPDATE {companion.table} SET {assignments} WHERE {scope} AND ({has_vector})",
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


def advance_semantic_audit(lease: DbLease) -> bool:
    """Classify one page and its cursor atomically. Return whether a page ran."""
    complete, cursor = lease.call("semantic_repair:audit_state", _audit_state)
    if complete:
        return False

    def audit(conn: duckdb.DuckDBPyConnection) -> tuple[int, int]:
        page = conn.execute(
            "SELECT id FROM sessions WHERE ? IS NULL OR id > ? ORDER BY id LIMIT ?",
            [cursor, cursor, AUDIT_SESSIONS_PER_PAGE],
        ).fetchall()
        if not page:
            initialize_semantic_audit(conn)
            return 0, 0
        import pyarrow as pa

        with registered_relation(
            conn,
            "_semantic_audit_sessions",
            pa.table({"id": pa.array([row[0] for row in page], type=pa.string())}),
        ):
            scope = "session_id IN (SELECT id FROM _semantic_audit_sessions)"
            classified = sum(_classify(conn, kind, scope) for kind in RepairKind)
        conn.execute(
            "UPDATE runtime_state SET semantic_audit_cursor = ? WHERE singleton",
            [page[-1][0]],
        )
        return len(page), classified

    with lease.transaction("semantic_repair:audit_page") as tx:
        sessions, classified = tx.call("semantic_repair:audit_page", audit)
    logger.info("semantic audit page sessions=%d classified=%d", sessions, classified)
    return bool(sessions)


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


def _repair_scope(ids: Sequence[str], alias: str) -> tuple[str, list[str]]:
    from recall.db.queries import id_set_predicate

    assert len(ids) <= TARGET_ROWS_MAX
    return id_set_predicate(f"{alias}.id", ids)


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
    sizes: dict[RepairKey, int] = {}
    for kind, companion in _COMPANIONS.items():
        identifiers = [key.id for key in keys if key.kind == kind]
        if identifiers:
            scope, parameters = _repair_scope(identifiers, companion.target)
            for identifier, _session, size in conn.execute(
                companion.gaps(scope), parameters
            ).fetchall():
                sizes[RepairKey(kind, identifier)] = size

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
        _read_message_repairs(conn, admitted[RepairKind.MESSAGE]),
        _read_tool_repairs(conn, admitted[RepairKind.TOOL_CALL]),
        tuple(reclassify),
    )


def _read_message_repairs(
    conn: duckdb.DuckDBPyConnection, ids: Sequence[str]
) -> tuple[MessageRepair, ...]:
    if not ids:
        return ()
    scope, parameters = _repair_scope(ids, _MESSAGE.target)
    missing_content, missing_thinking = _MESSAGE.missing
    rows = conn.execute(
        f"""
        SELECT m.id, m.session_id, ms.content, ms.thinking,
               COALESCE(ms.context_text, ''), COALESCE(ms.context_mode, 'off'),
               ({missing_content}), ({missing_thinking})
        {_MESSAGE.joins} WHERE {scope}
        """,
        parameters,
    ).fetchall()
    return tuple(MessageRepair(*row) for row in rows)


def _read_tool_repairs(
    conn: duckdb.DuckDBPyConnection, ids: Sequence[str]
) -> tuple[ToolRepair, ...]:
    if not ids:
        return ()
    scope, parameters = _repair_scope(ids, _TOOL_CALL.target)
    rows = conn.execute(
        f"""
        SELECT t.id, t.session_id, t.bash_command
        {_TOOL_CALL.joins} WHERE {scope} AND ({_TOOL_CALL.missing[0]})
        """,
        parameters,
    ).fetchall()
    return tuple(ToolRepair(*row) for row in rows)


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


def publish_semantic_repairs(lease: DbLease, repairs: GeneratedRepairs) -> int:
    """Fill only NULL fields whose text, context and ownership still match."""
    if not (repairs.messages or repairs.tools or repairs.reclassify):
        return 0

    def publish(conn: duckdb.DuckDBPyConnection) -> int:
        reconcile: dict[RepairKind, list[str]] = {kind: [] for kind in RepairKind}
        for key in repairs.reclassify:
            reconcile[key.kind].append(key.id)
        committed = 0
        for item in repairs.messages:
            original = item.input
            values = {
                field: embedding
                for field, embedding in (
                    ("content_embedding", item.content),
                    ("thinking_embedding", item.thinking),
                )
                if embedding is not None
            }
            assert values
            setters = ", ".join(f"{field} = ?" for field in values)
            needs_vector = " AND ".join(f"e.{field} IS NULL" for field in values)
            committed += execute_count(
                conn,
                f"""
                UPDATE message_embeddings e SET {setters}
                FROM messages m JOIN message_state ms ON ms.message_id = m.id
                JOIN semantic_repair_queue q ON q.target_id = m.id AND q.kind = 'message'
                WHERE e.message_id = ? AND m.id = e.message_id AND m.session_id = ?
                  AND q.excluded_reason IS NULL AND ({needs_vector})
                  AND ms.content IS NOT DISTINCT FROM ? AND ms.thinking IS NOT DISTINCT FROM ?
                  AND COALESCE(ms.context_text, '') = ? AND COALESCE(ms.context_mode, 'off') = ?
                """,
                [
                    *values.values(),
                    original.id,
                    original.session_id,
                    original.content,
                    original.thinking,
                    original.context_text,
                    original.context_mode,
                ],
            )
            reconcile[RepairKind.MESSAGE].append(original.id)
        for item in repairs.tools:
            original = item.input
            if item.embedding is None:
                conn.execute(
                    """
                    UPDATE semantic_repair_queue q SET excluded_reason = ?
                    FROM tool_calls t JOIN tool_call_embeddings e ON e.tool_call_id = t.id
                    WHERE q.kind = 'tool_call' AND q.target_id = ? AND q.target_id = t.id
                      AND q.session_id = ? AND t.bash_command = ? AND e.bash_embedding IS NULL
                    """,
                    [EXCLUDED_CAPACITY_REASON, original.id, original.session_id, original.command],
                )
            else:
                committed += execute_count(
                    conn,
                    """
                    UPDATE tool_call_embeddings e SET bash_embedding = ?
                    FROM tool_calls t
                    JOIN semantic_repair_queue q ON q.target_id = t.id AND q.kind = 'tool_call'
                    WHERE e.tool_call_id = ? AND t.id = e.tool_call_id AND t.session_id = ?
                      AND q.excluded_reason IS NULL AND e.bash_embedding IS NULL
                      AND t.bash_command = ?
                    """,
                    [item.embedding, original.id, original.session_id, original.command],
                )
                reconcile[RepairKind.TOOL_CALL].append(original.id)
        for kind, ids in reconcile.items():
            if ids:
                _reconcile(conn, kind, "SELECT DISTINCT unnest(?::VARCHAR[])", [ids])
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
        for kind, table in ((RepairKind.MESSAGE, "messages"), (RepairKind.TOOL_CALL, "tool_calls")):
            _reconcile(conn, kind, f"SELECT id FROM {table} WHERE session_id = ?", [successor_id])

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
        _reconcile(conn, RepairKind.MESSAGE, keys)

    transaction.call("semantic_repair:carry_move_context_embeddings", carry)


def adopt_move_embeddings(
    transaction: TransactionCapability, kind: RepairKind, session_id: str
) -> None:
    """Move companion and queue keys together into the predecessor's namespace."""
    companion = _COMPANIONS[kind]

    def adopt(conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute(
            f"""
            UPDATE {companion.table} SET {companion.id_column} = m.id
            FROM move_ids m WHERE {companion.id_column} = m.old_id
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
            for kind, companion in _COMPANIONS.items():
                keys = f"SELECT target_id FROM semantic_repair_queue WHERE kind = '{kind.value}'"
                conn.execute(f"INSERT INTO {companion.table} ({companion.id_column}) {keys}")
                _reconcile(conn, kind, keys)

    transaction.call("semantic_repair:restore_queue_companions_after_resize", restore)
