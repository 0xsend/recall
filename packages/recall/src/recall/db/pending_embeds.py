"""Durable per-session pending embedding counts (`session_pending_embeds`).

Maintains exact counts of unembedded `messages` and `tool_calls` per session
inside the caller's `TransactionCapability`, so `count_pending_split` and
`find_pending_embeds` read a small per-session summary table instead of running
corpus-wide anti-joins at status time.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from threading import Lock
from typing import Final, Literal
from weakref import WeakKeyDictionary

import duckdb

from recall.db.lease import DbLease, TransactionCapability

logger = logging.getLogger("recall.pending_embeds")

SESSION_PENDING_EMBEDS_DDL: Final = """
CREATE TABLE IF NOT EXISTS session_pending_embeds (
    session_id TEXT PRIMARY KEY,
    pending_messages BIGINT NOT NULL CHECK (pending_messages >= 0),
    pending_tool_calls BIGINT NOT NULL CHECK (pending_tool_calls >= 0),
    CHECK (pending_messages > 0 OR pending_tool_calls > 0)
)
"""

MAX_BACKFILL_BUCKETS: Final = 64
MAX_SKEW_DEPTH: Final = 4
MIN_BUCKET_BUDGET_BYTES: Final = 256 * 1024
_ID_BATCH_SIZE: Final = 256
PENDING_RECONCILE_BATCH_SIZE: Final = 4
PENDING_RECONCILE_PAGE_IDS: Final = 1024
PENDING_RECONCILE_FAST_LIMIT: Final = 4096
PENDING_RECONCILE_CPU_BUDGET_SECONDS: Final = 0.25

_LITERAL_SAFE_ID = re.compile(r"\A[A-Za-z0-9_.:+@-]{1,128}\Z")
_MEMORY_SETTING_RE = re.compile(
    r"^\s*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>(?:[kmgt]i?)?b)\s*$",
    re.IGNORECASE,
)

_HashClause = tuple[str | None, int, int]
_LeafPredicate = tuple[_HashClause, ...]


class PendingBackfillBudgetError(RuntimeError):
    """Raised when `session_pending_embeds` backfill exceeds its bounded pass cap."""

    def __init__(
        self,
        *,
        applied_limit: str,
        required_buckets: int,
        max_buckets: int = MAX_BACKFILL_BUCKETS,
        reason: str = "backfill bucket cap exceeded",
    ) -> None:
        self.applied_limit = applied_limit
        self.required_buckets = required_buckets
        self.max_buckets = max_buckets
        super().__init__(
            f"session_pending_embeds {reason}: requires {required_buckets} buckets "
            f"(max {max_buckets}) under DuckDB memory_limit={applied_limit}; "
            "raise [duckdb] memory_limit or RECALL_DUCKDB_MEMORY_LIMIT and retry"
        )


def _id_set_predicate(column: str, identifiers: Sequence[str]) -> tuple[str, list[str]]:
    assert identifiers, "an id-set predicate needs at least one id"
    if all(_LITERAL_SAFE_ID.match(identifier) for identifier in identifiers):
        literals = ", ".join(f"'{identifier}'" for identifier in identifiers)
        return f"{column} IN ({literals})", []
    placeholders = ", ".join("?" for _ in identifiers)
    return f"{column} IN ({placeholders})", list(identifiers)


def _session_id_predicate(session_id: str) -> tuple[str, list[str]]:
    """Literal equality when safe so DuckDB uses the `session_id` ART index."""
    if _LITERAL_SAFE_ID.match(session_id):
        return f"session_id = '{session_id}'", []
    return "session_id = ?", [session_id]


def _txid_current(conn: duckdb.DuckDBPyConnection) -> int:
    row = conn.execute("SELECT txid_current()").fetchone()
    assert row is not None
    return int(row[0])


def _parse_duckdb_memory_bytes(setting: str) -> int:
    match = _MEMORY_SETTING_RE.fullmatch(setting)
    if match is None:
        raise ValueError(f"unrecognized DuckDB memory_limit setting: {setting!r}")
    unit = match.group("unit").lower()
    exponent = "bkmgt".index(unit[0])
    base = 1024 if "i" in unit else 1000
    return int(Decimal(match.group("number")) * (base**exponent))


def _bucket_budget_bytes(conn: duckdb.DuckDBPyConnection) -> tuple[int, str]:
    limit_row = conn.execute("SELECT current_setting('memory_limit')").fetchone()
    assert limit_row is not None and limit_row[0] is not None
    applied_limit = str(limit_row[0])
    limit_bytes = _parse_duckdb_memory_bytes(applied_limit)
    used_row = conn.execute(
        "SELECT COALESCE(SUM(memory_usage_bytes), 0) FROM duckdb_memory() WHERE tag != 'BASE_TABLE'"
    ).fetchone()
    assert used_row is not None
    non_evictable_used = int(used_row[0] or 0)
    available = max(0, limit_bytes - non_evictable_used)
    return max(MIN_BUCKET_BUDGET_BYTES, available // 3), applied_limit


def _pending_by_session_for_ids(
    conn: duckdb.DuckDBPyConnection,
    source_table: Literal["messages", "tool_calls"],
    emb_table: Literal["message_embeddings", "tool_call_embeddings"],
    emb_id_col: Literal["message_id", "tool_call_id"],
    identifiers: Sequence[str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for start in range(0, len(identifiers), _ID_BATCH_SIZE):
        batch = identifiers[start : start + _ID_BATCH_SIZE]
        pred, params = _id_set_predicate("id", batch)
        id_to_session = {
            str(row[0]): str(row[1])
            for row in conn.execute(
                f"SELECT id, session_id FROM {source_table} WHERE {pred}",
                params,
            ).fetchall()
        }
        if not id_to_session:
            continue
        emb_pred, emb_params = _id_set_predicate(emb_id_col, list(id_to_session))
        embedded = {
            str(row[0])
            for row in conn.execute(
                f"SELECT {emb_id_col} FROM {emb_table} WHERE {emb_pred}",
                emb_params,
            ).fetchall()
        }
        for row_id, session_id in id_to_session.items():
            if row_id not in embedded:
                counts[session_id] += 1
    return counts


def _write_session_pending_row(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
    new_messages: int,
    new_tool_calls: int,
    *,
    existed: bool,
    cur_messages: int = 0,
    cur_tool_calls: int = 0,
) -> None:
    assert new_messages >= 0 and new_tool_calls >= 0, (
        f"session_pending_embeds underflow for {session_id}: ({new_messages}, {new_tool_calls})"
    )
    if new_messages == 0 and new_tool_calls == 0:
        if existed:
            conn.execute("DELETE FROM session_pending_embeds WHERE session_id = ?", [session_id])
        return
    if not existed:
        conn.execute(
            "INSERT INTO session_pending_embeds (session_id, pending_messages, pending_tool_calls) "
            "VALUES (?, ?, ?)",
            [session_id, new_messages, new_tool_calls],
        )
        return
    if (new_messages, new_tool_calls) != (cur_messages, cur_tool_calls):
        conn.execute(
            "UPDATE session_pending_embeds "
            "SET pending_messages = ?, pending_tool_calls = ? "
            "WHERE session_id = ?",
            [new_messages, new_tool_calls, session_id],
        )


@dataclass
class _PendingDeltaBatch:
    messages: Counter[str] = field(default_factory=Counter)
    tool_calls: Counter[str] = field(default_factory=Counter)


_delta_batches_lock = Lock()
_delta_batches: WeakKeyDictionary[TransactionCapability, _PendingDeltaBatch] = WeakKeyDictionary()


def _active_delta_batch(transaction: TransactionCapability) -> _PendingDeltaBatch | None:
    with _delta_batches_lock:
        return _delta_batches.get(transaction)


@contextmanager
def batch_pending_embeds(transaction: TransactionCapability) -> Generator[None, None, None]:
    """Coalesce per-session pending-embed deltas across mutations in one transaction."""
    with _delta_batches_lock:
        existing = _delta_batches.get(transaction)
        if existing is not None:
            # Nested batch defers flush to the outermost scope in the same transaction.
            owned = False
            batch = existing
        else:
            owned = True
            batch = _PendingDeltaBatch()
            _delta_batches[transaction] = batch
    try:
        yield
        if owned and (batch.messages or batch.tool_calls):
            delta_m = dict(batch.messages)
            delta_tc = dict(batch.tool_calls)
            batch.messages.clear()
            batch.tool_calls.clear()
            transaction.call(
                "pending_embeds:flush",
                lambda conn: _apply_pending_delta_maps(conn, delta_m, delta_tc),
            )
    finally:
        if owned:
            with _delta_batches_lock:
                _delta_batches.pop(transaction, None)


def record_pending_embed_deltas(
    transaction: TransactionCapability,
    *,
    message_deltas: Mapping[str, int] = {},
    tool_call_deltas: Mapping[str, int] = {},
) -> None:
    """Apply or queue known per-session pending-embed deltas inside `transaction`."""
    if not message_deltas and not tool_call_deltas:
        return
    batch = _active_delta_batch(transaction)
    if batch is not None:
        for session_id, delta in message_deltas.items():
            if delta:
                batch.messages[session_id] += delta
        for session_id, delta in tool_call_deltas.items():
            if delta:
                batch.tool_calls[session_id] += delta
        return
    transaction.call(
        "pending_embeds:after",
        lambda conn: _apply_pending_delta_maps(conn, message_deltas, tool_call_deltas),
    )


def _apply_pending_deltas(
    conn: duckdb.DuckDBPyConnection,
    before_m: Mapping[str, int],
    after_m: Mapping[str, int],
    before_tc: Mapping[str, int],
    after_tc: Mapping[str, int],
) -> None:
    delta_m = {
        sid: after_m.get(sid, 0) - before_m.get(sid, 0) for sid in set(before_m) | set(after_m)
    }
    delta_tc = {
        sid: after_tc.get(sid, 0) - before_tc.get(sid, 0) for sid in set(before_tc) | set(after_tc)
    }
    _apply_pending_delta_maps(conn, delta_m, delta_tc)


def _apply_pending_delta_maps(
    conn: duckdb.DuckDBPyConnection,
    delta_m_map: Mapping[str, int],
    delta_tc_map: Mapping[str, int],
) -> None:
    touched = sorted(set(delta_m_map) | set(delta_tc_map))
    for session_id in touched:
        _bump_session_write_epoch(session_id)
        delta_m = delta_m_map.get(session_id, 0)
        delta_tc = delta_tc_map.get(session_id, 0)
        if delta_m == 0 and delta_tc == 0:
            continue
        row = conn.execute(
            "SELECT pending_messages, pending_tool_calls "
            "FROM session_pending_embeds WHERE session_id = ?",
            [session_id],
        ).fetchone()
        if row is None:
            existed, cur_m, cur_tc = False, 0, 0
        else:
            existed, cur_m, cur_tc = True, int(row[0]), int(row[1])
        new_m = cur_m + delta_m
        new_tc = cur_tc + delta_tc
        if new_m < 0 or new_tc < 0:
            actual_m, actual_tc = _count_session_pending_exact(conn, session_id)
            logger.warning(
                "repaired session_pending_embeds underflow during write session_id=%s "
                "stored=(%d, %d) delta=(%d, %d) recomputed=(%d, %d)",
                session_id,
                cur_m,
                cur_tc,
                delta_m,
                delta_tc,
                actual_m,
                actual_tc,
            )
            new_m, new_tc = actual_m, actual_tc
        _write_session_pending_row(
            conn,
            session_id,
            new_m,
            new_tc,
            existed=existed,
            cur_messages=cur_m,
            cur_tool_calls=cur_tc,
        )


@contextmanager
def track_pending_embeds(
    transaction: TransactionCapability,
    *,
    message_ids: Iterable[str] = (),
    tool_call_ids: Iterable[str] = (),
) -> Generator[None, None, None]:
    """Keep `session_pending_embeds` exact across mutations to the named IDs.

    Requires an active `TransactionCapability` so row mutations and count
    updates always commit or roll back atomically.
    """
    m_ids = tuple(dict.fromkeys(message_ids))
    tc_ids = tuple(dict.fromkeys(tool_call_ids))
    if not m_ids and not tc_ids:
        yield
        return

    def read_snapshot(conn: duckdb.DuckDBPyConnection) -> tuple[int, Counter[str], Counter[str]]:
        txid = _txid_current(conn)
        bm = (
            _pending_by_session_for_ids(conn, "messages", "message_embeddings", "message_id", m_ids)
            if m_ids
            else Counter()
        )
        btc = (
            _pending_by_session_for_ids(
                conn, "tool_calls", "tool_call_embeddings", "tool_call_id", tc_ids
            )
            if tc_ids
            else Counter()
        )
        return txid, bm, btc

    txid_before, before_m, before_tc = transaction.call("pending_embeds:before", read_snapshot)
    yield

    def apply_after(conn: duckdb.DuckDBPyConnection) -> None:
        assert _txid_current(conn) == txid_before, (
            "transaction changed during tracked pending-embed mutation"
        )
        after_m = (
            _pending_by_session_for_ids(conn, "messages", "message_embeddings", "message_id", m_ids)
            if m_ids
            else Counter()
        )
        after_tc = (
            _pending_by_session_for_ids(
                conn, "tool_calls", "tool_call_embeddings", "tool_call_id", tc_ids
            )
            if tc_ids
            else Counter()
        )
        batch = _active_delta_batch(transaction)
        if batch is not None:
            for sid in set(before_m) | set(after_m):
                delta = after_m.get(sid, 0) - before_m.get(sid, 0)
                if delta:
                    batch.messages[sid] += delta
            for sid in set(before_tc) | set(after_tc):
                delta = after_tc.get(sid, 0) - before_tc.get(sid, 0)
                if delta:
                    batch.tool_calls[sid] += delta
            return
        _apply_pending_deltas(conn, before_m, after_m, before_tc, after_tc)

    transaction.call("pending_embeds:after", apply_after)


def delete_session_pending_embeds(transaction: TransactionCapability, session_id: str) -> None:
    """Remove a deleted session's durable pending-count row inside `transaction`."""
    _bump_session_write_epoch(session_id)
    batch = _active_delta_batch(transaction)
    if batch is not None:
        batch.messages.pop(session_id, None)
        batch.tool_calls.pop(session_id, None)
    transaction.call(
        "pending_embeds:delete_session",
        lambda conn: conn.execute(
            "DELETE FROM session_pending_embeds WHERE session_id = ?", [session_id]
        ).fetchone(),
    )


def _count_session_pending_exact(
    conn: duckdb.DuckDBPyConnection, session_id: str
) -> tuple[int, int]:
    """Compute exact `(pending_messages, pending_tool_calls)` for one session via PK batches."""
    sid_pred, sid_params = _session_id_predicate(session_id)
    m_ids = [
        str(row[0])
        for row in conn.execute(f"SELECT id FROM messages WHERE {sid_pred}", sid_params).fetchall()
    ]
    embedded_m = 0
    for start in range(0, len(m_ids), _ID_BATCH_SIZE):
        pred, params = _id_set_predicate("message_id", m_ids[start : start + _ID_BATCH_SIZE])
        row = conn.execute(
            f"SELECT COUNT(*) FROM message_embeddings WHERE {pred}", params
        ).fetchone()
        assert row is not None
        embedded_m += int(row[0])

    tc_ids = [
        str(row[0])
        for row in conn.execute(
            f"SELECT id FROM tool_calls WHERE {sid_pred}", sid_params
        ).fetchall()
    ]
    embedded_tc = 0
    for start in range(0, len(tc_ids), _ID_BATCH_SIZE):
        pred, params = _id_set_predicate("tool_call_id", tc_ids[start : start + _ID_BATCH_SIZE])
        row = conn.execute(
            f"SELECT COUNT(*) FROM tool_call_embeddings WHERE {pred}", params
        ).fetchone()
        assert row is not None
        embedded_tc += int(row[0])

    return len(m_ids) - embedded_m, len(tc_ids) - embedded_tc


def recompute_session_pending_embeds(
    transaction: TransactionCapability, session_id: str
) -> tuple[int, int]:
    """Recompute and persist exact pending counts for one session inside `transaction`."""
    _bump_session_write_epoch(session_id)

    def work(conn: duckdb.DuckDBPyConnection) -> tuple[int, int]:
        actual_m, actual_tc = _count_session_pending_exact(conn, session_id)
        row = conn.execute(
            "SELECT pending_messages, pending_tool_calls "
            "FROM session_pending_embeds WHERE session_id = ?",
            [session_id],
        ).fetchone()
        if row is None:
            existed, cur_m, cur_tc = False, 0, 0
        else:
            existed, cur_m, cur_tc = True, int(row[0]), int(row[1])
        _write_session_pending_row(
            conn,
            session_id,
            actual_m,
            actual_tc,
            existed=existed,
            cur_messages=cur_m,
            cur_tool_calls=cur_tc,
        )
        return actual_m, actual_tc

    return transaction.call("pending_embeds:recompute_session", work)


_MAX_RECONCILE_CONFIRM_ATTEMPTS: Final = 2
_rebuild_epoch: int = 0
_session_write_epochs: dict[str, int] = {}


def _bump_session_write_epoch(session_id: str) -> None:
    _session_write_epochs[session_id] = _session_write_epochs.get(session_id, 0) + 1


def _bump_rebuild_epoch() -> None:
    global _rebuild_epoch
    _rebuild_epoch += 1


def _session_write_epoch(session_id: str) -> tuple[int, int]:
    return (_rebuild_epoch, _session_write_epochs.get(session_id, 0))


def _id_digest_128(row_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(row_id.encode("utf-8"), digest_size=16).digest(), "big")


@dataclass(frozen=True)
class PendingReconcileState:
    """Resumable cursor for bounded round-robin `session_pending_embeds` verification."""

    last_completed_session_id: str | None = None
    session_id: str | None = None
    phase: Literal["messages", "tool_calls"] = "messages"
    last_id: str | None = None
    pending_ids: tuple[str, ...] = ()
    paged: bool = False
    more_pages: bool = False
    acc_messages: int = 0
    acc_tool_calls: int = 0
    digest_messages: int = 0
    digest_tool_calls: int = 0
    multi_tick: bool = False
    confirm_target: tuple[tuple[int, int], tuple[int, int]] | None = None
    confirm_stored: tuple[int, int] | None = None
    confirm_attempts: int = 0
    started_session_epoch: tuple[int, int] | None = None


def _load_reconcile_phase_page(
    conn: duckdb.DuckDBPyConnection,
    *,
    session_id: str,
    phase: Literal["messages", "tool_calls"],
    paged: bool,
    last_id: str | None,
    page_ids: int,
) -> tuple[tuple[str, ...], bool, str | None, bool]:
    source_table = "messages" if phase == "messages" else "tool_calls"
    sid_pred, sid_params = _session_id_predicate(session_id)
    if not paged and last_id is None:
        count_col = "message_count" if phase == "messages" else "tool_count"
        est_row = conn.execute(
            f"SELECT {count_col} FROM session_state WHERE session_id = ?", [session_id]
        ).fetchone()
        if (
            est_row is not None
            and est_row[0] is not None
            and int(est_row[0]) > PENDING_RECONCILE_FAST_LIMIT
        ):
            paged = True
    if not paged:
        rows = conn.execute(
            f"SELECT id FROM {source_table} WHERE {sid_pred}", sid_params
        ).fetchall()
        if len(rows) <= PENDING_RECONCILE_FAST_LIMIT:
            return tuple(str(r[0]) for r in rows), False, None, False
        paged = True

    if last_id is None:
        rows = conn.execute(
            f"SELECT id FROM {source_table} WHERE {sid_pred} ORDER BY id LIMIT ?",
            [*sid_params, page_ids + 1],
        ).fetchall()
    else:
        rows = conn.execute(
            f"SELECT id FROM {source_table} WHERE {sid_pred} AND id > ? ORDER BY id LIMIT ?",
            [*sid_params, last_id, page_ids + 1],
        ).fetchall()
    has_more = len(rows) > page_ids
    page = tuple(str(r[0]) for r in rows[:page_ids])
    next_last_id = page[-1] if page else last_id
    return page, True, next_last_id, has_more


def reconcile_pending_embeds_batch(
    lease: DbLease,
    *,
    cursor: PendingReconcileState | str | None,
    batch_size: int = PENDING_RECONCILE_BATCH_SIZE,
    page_ids: int = PENDING_RECONCILE_PAGE_IDS,
    cpu_budget_seconds: float = PENDING_RECONCILE_CPU_BUDGET_SECONDS,
    work_generation: object | None = None,
) -> tuple[PendingReconcileState, int]:
    """Verify sessions incrementally in round-robin order and repair any drift.

    Reads first so healthy ticks perform zero writes; opens a write transaction
    only when an overcount or undercount is confirmed. Large sessions are
    verified across bounded keyset pages (never skipped), unrelated commits to
    other sessions never restart an in-progress scan, and any multi-tick
    mismatch requires a session-scoped 128-bit membership-digest confirmation
    pass so torn same-cardinality moves between pages cannot corrupt summaries.
    """
    del work_generation  # Invalidation is session-scoped via membership digest, not DB-wide.
    assert batch_size > 0 and page_ids > 0 and cpu_budget_seconds > 0
    if isinstance(cursor, PendingReconcileState):
        state = cursor
    elif isinstance(cursor, str):
        state = PendingReconcileState(last_completed_session_id=cursor)
    else:
        state = PendingReconcileState()

    # If a tracked Recall write touched the session currently being scanned (e.g.
    # an ABA delete+insert across pages), retry up to `_MAX_RECONCILE_CONFIRM_ATTEMPTS`
    # then advance past the actively written session so successors are never starved.
    if (
        state.session_id is not None
        and state.started_session_epoch is not None
        and _session_write_epoch(state.session_id) != state.started_session_epoch
    ):
        if state.confirm_attempts + 1 < _MAX_RECONCILE_CONFIRM_ATTEMPTS:
            state = PendingReconcileState(
                last_completed_session_id=state.last_completed_session_id,
                confirm_attempts=state.confirm_attempts + 1,
            )
        else:
            state = PendingReconcileState(
                last_completed_session_id=state.session_id,
            )

    def inspect(
        conn: duckdb.DuckDBPyConnection,
    ) -> tuple[
        PendingReconcileState,
        list[tuple[str, tuple[int, int], tuple[int, int], tuple[int, int]]],
    ]:
        cpu_start = time.process_time()
        last_completed = state.last_completed_session_id
        session_id = state.session_id
        phase = state.phase
        last_id = state.last_id
        pending_ids = state.pending_ids
        paged = state.paged
        more_pages = state.more_pages
        acc_m = state.acc_messages
        acc_tc = state.acc_tool_calls
        dig_m = state.digest_messages
        dig_tc = state.digest_tool_calls
        multi_tick = state.multi_tick or (session_id is not None)
        confirm_target = state.confirm_target
        confirm_stored = state.confirm_stored
        confirm_attempts = state.confirm_attempts
        started_epoch = state.started_session_epoch
        mismatches: list[tuple[str, tuple[int, int], tuple[int, int], tuple[int, int]]] = []
        completed_sessions = 0
        steps = 0

        def _reset_session() -> None:
            nonlocal session_id, phase, last_id, pending_ids, paged, more_pages
            nonlocal acc_m, acc_tc, dig_m, dig_tc, multi_tick
            nonlocal confirm_target, confirm_stored, confirm_attempts, started_epoch
            session_id = None
            phase = "messages"
            last_id = None
            pending_ids = ()
            paged = False
            more_pages = False
            acc_m = 0
            acc_tc = 0
            dig_m = 0
            dig_tc = 0
            multi_tick = False
            confirm_target = None
            confirm_stored = None
            confirm_attempts = 0
            started_epoch = None

        while completed_sessions < batch_size:
            if steps > 0 and (time.process_time() - cpu_start) >= cpu_budget_seconds:
                break
            if session_id is None:
                if last_completed is None:
                    row = conn.execute("SELECT id FROM sessions ORDER BY id LIMIT 1").fetchone()
                else:
                    row = conn.execute(
                        "SELECT id FROM sessions WHERE id > ? ORDER BY id LIMIT 1",
                        [last_completed],
                    ).fetchone()
                if row is None:
                    last_completed = None
                    break
                sid = str(row[0])
                session_id = sid
                phase = "messages"
                last_id = None
                pending_ids = ()
                paged = False
                more_pages = False
                acc_m = 0
                acc_tc = 0
                dig_m = 0
                dig_tc = 0
                multi_tick = False
                confirm_target = None
                confirm_stored = None
                # Preserve attempt counter when retrying after an epoch reset on this session.
                started_epoch = _session_write_epoch(sid)
                pending_ids, paged, last_id, more_pages = _load_reconcile_phase_page(
                    conn,
                    session_id=sid,
                    phase="messages",
                    paged=False,
                    last_id=None,
                    page_ids=page_ids,
                )
                steps += 1
                if pending_ids and (time.process_time() - cpu_start) >= cpu_budget_seconds:
                    break
            else:
                sid = session_id

            if pending_ids:
                batch = pending_ids[:_ID_BATCH_SIZE]
                pending_ids = pending_ids[_ID_BATCH_SIZE:]
                emb_table = "message_embeddings" if phase == "messages" else "tool_call_embeddings"
                emb_col = "message_id" if phase == "messages" else "tool_call_id"
                pred, params = _id_set_predicate(emb_col, batch)
                embedded = {
                    str(r[0])
                    for r in conn.execute(
                        f"SELECT {emb_col} FROM {emb_table} WHERE {pred}", params
                    ).fetchall()
                }
                for row_id in batch:
                    if row_id not in embedded:
                        if phase == "messages":
                            acc_m += 1
                            dig_m ^= _id_digest_128(row_id)
                        else:
                            acc_tc += 1
                            dig_tc ^= _id_digest_128(row_id)
                steps += 1
                continue

            if paged and more_pages:
                pending_ids, paged, last_id, more_pages = _load_reconcile_phase_page(
                    conn,
                    session_id=sid,
                    phase=phase,
                    paged=True,
                    last_id=last_id,
                    page_ids=page_ids,
                )
                steps += 1
                continue

            if phase == "messages":
                phase = "tool_calls"
                last_id = None
                paged = False
                more_pages = False
                pending_ids, paged, last_id, more_pages = _load_reconcile_phase_page(
                    conn,
                    session_id=sid,
                    phase="tool_calls",
                    paged=False,
                    last_id=None,
                    page_ids=page_ids,
                )
                steps += 1
                continue

            # Both phases finished for `sid`: compare against durable summary row.
            stored_row = conn.execute(
                "SELECT pending_messages, pending_tool_calls "
                "FROM session_pending_embeds WHERE session_id = ?",
                [sid],
            ).fetchone()
            stored = (int(stored_row[0]), int(stored_row[1])) if stored_row is not None else (0, 0)
            actual = (acc_m, acc_tc)
            digest = (dig_m, dig_tc)

            if actual == stored:
                last_completed = sid
                _reset_session()
                completed_sessions += 1
                steps += 1
                continue

            if not multi_tick:
                assert started_epoch is not None
                mismatches.append((sid, stored, actual, started_epoch))
                last_completed = sid
                _reset_session()
                completed_sessions += 1
                steps += 1
                continue

            if confirm_target == (actual, digest) and confirm_stored == stored:
                # Two independent complete passes over `sid` observed the exact
                # same set of unembedded message and tool-call IDs; safe to publish.
                assert started_epoch is not None
                mismatches.append((sid, stored, actual, started_epoch))
                last_completed = sid
                _reset_session()
                completed_sessions += 1
                steps += 1
                continue

            if confirm_attempts < _MAX_RECONCILE_CONFIRM_ATTEMPTS:
                # Re-scan this session from page 0 to confirm the membership digest
                # (immune to unrelated commits on other sessions, rejects torn moves).
                confirm_target = (actual, digest)
                confirm_stored = stored
                confirm_attempts += 1
                phase = "messages"
                last_id = None
                pending_ids = ()
                paged = False
                more_pages = False
                acc_m = 0
                acc_tc = 0
                dig_m = 0
                dig_tc = 0
                multi_tick = True
                started_epoch = _session_write_epoch(sid)
                pending_ids, paged, last_id, more_pages = _load_reconcile_phase_page(
                    conn,
                    session_id=sid,
                    phase="messages",
                    paged=False,
                    last_id=None,
                    page_ids=page_ids,
                )
                steps += 1
                continue

            # Exhausted confirmation attempts (session is under continuous mutation);
            # advance so successor sessions are not starved.
            last_completed = sid
            _reset_session()
            completed_sessions += 1
            steps += 1

        next_state = PendingReconcileState(
            last_completed_session_id=last_completed,
            session_id=session_id,
            phase=phase,
            last_id=last_id,
            pending_ids=pending_ids,
            paged=paged,
            more_pages=more_pages,
            acc_messages=acc_m,
            acc_tool_calls=acc_tc,
            digest_messages=dig_m,
            digest_tool_calls=dig_tc,
            multi_tick=multi_tick or (session_id is not None),
            confirm_target=confirm_target,
            confirm_stored=confirm_stored,
            confirm_attempts=confirm_attempts,
            started_session_epoch=started_epoch,
        )
        return next_state, mismatches

    next_state, mismatches = lease.call("pending_embeds:reconcile_inspect", inspect)
    if not mismatches:
        return next_state, 0

    with lease.transaction("pending_embeds:reconcile_repair") as transaction:

        def apply_repairs(conn: duckdb.DuckDBPyConnection) -> int:
            applied = 0
            for session_id, expected_stored, actual, expected_epoch in mismatches:
                if _session_write_epoch(session_id) != expected_epoch:
                    continue
                row = conn.execute(
                    "SELECT pending_messages, pending_tool_calls "
                    "FROM session_pending_embeds WHERE session_id = ?",
                    [session_id],
                ).fetchone()
                existed = row is not None
                cur = (int(row[0]), int(row[1])) if row is not None else (0, 0)
                if cur != expected_stored:
                    continue
                _bump_session_write_epoch(session_id)
                _write_session_pending_row(
                    conn,
                    session_id,
                    actual[0],
                    actual[1],
                    existed=existed,
                    cur_messages=cur[0],
                    cur_tool_calls=cur[1],
                )
                logger.warning(
                    "repaired session_pending_embeds drift session_id=%s "
                    "stored=%s actual=%s recomputed=%s",
                    session_id,
                    expected_stored,
                    actual,
                    actual,
                )
                applied += 1
            return applied

        repaired_count = transaction.call("pending_embeds:reconcile_apply", apply_repairs)
    return next_state, repaired_count


def _render_leaf_predicate(column: str, leaf: _LeafPredicate) -> tuple[str, list[object]]:
    parts: list[str] = []
    params: list[object] = []
    for salt, modulo, remainder in leaf:
        if salt is None:
            parts.append(f"(hash({column}) % ?) = ?")
            params.extend([modulo, remainder])
        else:
            parts.append(f"(hash(concat({column}, ?)) % ?) = ?")
            params.extend([salt, modulo, remainder])
    return " AND ".join(parts), params


def _estimate_build_bytes(row_count: int, key_bytes: int) -> int:
    return 48 * row_count + int(1.5 * key_bytes)


class _BackfillPassBudget:
    """Single migration-wide pass budget across both sources, sizing, and grouping passes."""

    def __init__(self, max_passes: int = MAX_BACKFILL_BUCKETS) -> None:
        self.max_passes = max_passes
        self.used = 0

    def reserve(
        self,
        passes: int,
        *,
        applied_limit: str,
        reason: str = "backfill bucket cap exceeded",
    ) -> None:
        if self.used + passes > self.max_passes:
            raise PendingBackfillBudgetError(
                applied_limit=applied_limit,
                required_buckets=self.used + passes,
                max_buckets=self.max_passes,
                reason=reason,
            )
        self.used += passes


def _plan_embedding_buckets(
    conn: duckdb.DuckDBPyConnection,
    emb_table: Literal["message_embeddings", "tool_call_embeddings"],
    emb_id_col: Literal["message_id", "tool_call_id"],
    *,
    emb_count: int,
    emb_key_bytes: int,
    bucket_budget: int,
    applied_limit: str,
    pass_budget: _BackfillPassBudget,
) -> list[_LeafPredicate]:
    initial_k = max(1, math.ceil(_estimate_build_bytes(emb_count, emb_key_bytes) / bucket_budget))
    if pass_budget.used + initial_k > pass_budget.max_passes:
        raise PendingBackfillBudgetError(
            applied_limit=applied_limit,
            required_buckets=pass_budget.used + initial_k,
            max_buckets=pass_budget.max_passes,
        )
    if initial_k == 1:
        return [()]

    leaves: list[_LeafPredicate] = []

    def expand(prefix: _LeafPredicate, modulo: int, depth: int) -> None:
        pass_budget.reserve(
            1,
            applied_limit=applied_limit,
            reason="embedding bucket sizing exceeds budget",
        )
        salt = None if depth == 0 else f"#{depth}"
        if prefix:
            where_sql, where_params = _render_leaf_predicate(emb_id_col, prefix)
            where_clause = f"WHERE {where_sql}"
        else:
            where_clause = ""
            where_params = []
        if salt is None:
            bucket_expr = f"(hash({emb_id_col}) % ?)"
            bucket_params: list[object] = [modulo]
        else:
            bucket_expr = f"(hash(concat({emb_id_col}, ?)) % ?)"
            bucket_params = [salt, modulo]
        rows = conn.execute(
            f"SELECT {bucket_expr} AS b, COUNT(*), COALESCE(SUM(strlen({emb_id_col})), 0) "
            f"FROM {emb_table} {where_clause} GROUP BY b ORDER BY b",
            [*bucket_params, *where_params],
        ).fetchall()
        by_bucket = {int(row[0]): (int(row[1]), int(row[2])) for row in rows}
        for remainder in range(modulo):
            cnt, key_bytes = by_bucket.get(remainder, (0, 0))
            if cnt == 0:
                clause = (salt, modulo, remainder)
                leaves.append((*prefix, clause))
                if pass_budget.used + len(leaves) > pass_budget.max_passes:
                    raise PendingBackfillBudgetError(
                        applied_limit=applied_limit,
                        required_buckets=pass_budget.used + len(leaves),
                        max_buckets=pass_budget.max_passes,
                    )
                continue
            est = _estimate_build_bytes(cnt, key_bytes)
            clause = (salt, modulo, remainder)
            candidate = (*prefix, clause)
            if est <= bucket_budget:
                leaves.append(candidate)
                if pass_budget.used + len(leaves) > pass_budget.max_passes:
                    raise PendingBackfillBudgetError(
                        applied_limit=applied_limit,
                        required_buckets=pass_budget.used + len(leaves),
                        max_buckets=pass_budget.max_passes,
                    )
                continue
            sub_k = max(2, math.ceil(est / bucket_budget))
            if (
                depth + 1 >= MAX_SKEW_DEPTH
                or pass_budget.used + len(leaves) + sub_k > pass_budget.max_passes
            ):
                raise PendingBackfillBudgetError(
                    applied_limit=applied_limit,
                    required_buckets=max(
                        pass_budget.used + len(leaves) + sub_k, pass_budget.max_passes + 1
                    ),
                    max_buckets=pass_budget.max_passes,
                    reason="skewed embedding bucket exceeds budget",
                )
            expand(candidate, sub_k, depth + 1)

    expand((), initial_k, 0)
    return leaves


def _has_any_pending_row(conn: duckdb.DuckDBPyConnection) -> bool:
    row = conn.execute("SELECT EXISTS(SELECT 1 FROM session_pending_embeds)").fetchone()
    assert row is not None
    return bool(row[0])


def _size_session_slices(
    conn: duckdb.DuckDBPyConnection,
    source_table: Literal["messages", "tool_calls"],
    *,
    src_rows: int,
    distinct_sessions: int,
    avg_sid_len: float,
    bucket_budget: int,
    applied_limit: str,
    pass_budget: _BackfillPassBudget,
) -> int:
    est_groups = min(src_rows, max(2, 2 * distinct_sessions))
    est_bytes = est_groups * (64 + 2 * int(avg_sid_len))
    slices = max(1, math.ceil(est_bytes / bucket_budget))
    if pass_budget.used + slices > pass_budget.max_passes:
        raise PendingBackfillBudgetError(
            applied_limit=applied_limit,
            required_buckets=pass_budget.used + slices,
            max_buckets=pass_budget.max_passes,
        )
    while pass_budget.used + slices <= pass_budget.max_passes:
        if slices == 1:
            return 1
        pass_budget.reserve(
            1,
            applied_limit=applied_limit,
            reason="session slice sizing exceeds budget",
        )
        rows = conn.execute(
            f"SELECT (hash(session_id) % ?) AS sb, "
            f"approx_count_distinct(session_id), COALESCE(AVG(strlen(session_id)), 32) "
            f"FROM {source_table} GROUP BY sb",
            [slices],
        ).fetchall()
        max_slice_bytes = max(
            (max(1, 2 * int(r[1])) * (64 + 2 * int(float(r[2]))) for r in rows),
            default=0,
        )
        if max_slice_bytes <= bucket_budget:
            if pass_budget.used + slices > pass_budget.max_passes:
                raise PendingBackfillBudgetError(
                    applied_limit=applied_limit,
                    required_buckets=pass_budget.used + slices,
                    max_buckets=pass_budget.max_passes,
                )
            return slices
        slices *= 2
    raise PendingBackfillBudgetError(
        applied_limit=applied_limit,
        required_buckets=pass_budget.used + slices,
        max_buckets=pass_budget.max_passes,
    )


def _insert_or_upsert_clause(*, is_messages: bool, use_plain_insert: bool) -> str:
    if use_plain_insert:
        return ""
    col = "pending_messages" if is_messages else "pending_tool_calls"
    return (
        f" ON CONFLICT (session_id) DO UPDATE "
        f"SET {col} = session_pending_embeds.{col} + excluded.{col}"
    )


def _rebuild_one_source(
    conn: duckdb.DuckDBPyConnection,
    *,
    source_table: Literal["messages", "tool_calls"],
    emb_table: Literal["message_embeddings", "tool_call_embeddings"],
    emb_id_col: Literal["message_id", "tool_call_id"],
    is_messages: bool,
    destination_empty: bool,
    pass_budget: _BackfillPassBudget,
    on_bucket_done: Callable[[str, int], None] | None,
) -> bool:
    bucket_budget, applied_limit = _bucket_budget_bytes(conn)
    emb_row = conn.execute(
        f"SELECT COUNT(*), COALESCE(SUM(strlen({emb_id_col})), 0) FROM {emb_table}"
    ).fetchone()
    assert emb_row is not None
    emb_count, emb_key_bytes = int(emb_row[0]), int(emb_row[1])

    select_counts = "COUNT(*), 0" if is_messages else "0, COUNT(*)"

    if emb_count == 0:
        summary = conn.execute(
            f"SELECT COUNT(*), MIN(session_id), MAX(session_id), "
            f"approx_count_distinct(session_id), COALESCE(AVG(strlen(session_id)), 32) "
            f"FROM {source_table}"
        ).fetchone()
        assert summary is not None
        src_rows = int(summary[0])
        if src_rows == 0:
            return destination_empty
        min_sid, max_sid = str(summary[1]), str(summary[2])
        if min_sid == max_sid:
            pass_budget.reserve(1, applied_limit=applied_limit)
            vals = (min_sid, src_rows, 0) if is_messages else (min_sid, 0, src_rows)
            conflict = _insert_or_upsert_clause(
                is_messages=is_messages, use_plain_insert=destination_empty
            )
            conn.execute(
                "INSERT INTO session_pending_embeds "
                "(session_id, pending_messages, pending_tool_calls) "
                f"VALUES (?, ?, ?){conflict}",
                list(vals),
            )
            if on_bucket_done is not None:
                on_bucket_done(source_table, 0)
            return False

        slices = _size_session_slices(
            conn,
            source_table,
            src_rows=src_rows,
            distinct_sessions=int(summary[3]),
            avg_sid_len=float(summary[4]),
            bucket_budget=bucket_budget,
            applied_limit=applied_limit,
            pass_budget=pass_budget,
        )
        pass_budget.reserve(slices, applied_limit=applied_limit)
        # All slices are pairwise disjoint by session_id, so plain INSERT is safe
        # across the entire source when destination started empty.
        conflict = _insert_or_upsert_clause(
            is_messages=is_messages, use_plain_insert=destination_empty
        )
        for sb in range(slices):
            if slices == 1:
                conn.execute(
                    "INSERT INTO session_pending_embeds "
                    "(session_id, pending_messages, pending_tool_calls) "
                    f"SELECT session_id, {select_counts} FROM {source_table} "
                    f"GROUP BY session_id{conflict}"
                )
            else:
                conn.execute(
                    "INSERT INTO session_pending_embeds "
                    "(session_id, pending_messages, pending_tool_calls) "
                    f"SELECT session_id, {select_counts} FROM {source_table} "
                    f"WHERE (hash(session_id) % ?) = ? "
                    f"GROUP BY session_id{conflict}",
                    [slices, sb],
                )
            if on_bucket_done is not None:
                on_bucket_done(source_table, sb)
        return not _has_any_pending_row(conn) if destination_empty else False

    src_summary = conn.execute(
        f"SELECT COUNT(*), approx_count_distinct(session_id), "
        f"COALESCE(AVG(strlen(session_id)), 32) FROM {source_table}"
    ).fetchone()
    assert src_summary is not None
    src_rows = int(src_summary[0])
    if src_rows == 0:
        return destination_empty
    est_src_groups = min(src_rows, max(1, 2 * int(src_summary[1])))
    est_src_group_bytes = est_src_groups * (64 + 2 * int(float(src_summary[2])))

    leaves = _plan_embedding_buckets(
        conn,
        emb_table,
        emb_id_col,
        emb_count=emb_count,
        emb_key_bytes=emb_key_bytes,
        bucket_budget=bucket_budget,
        applied_limit=applied_limit,
        pass_budget=pass_budget,
    )

    for idx, leaf in enumerate(leaves):
        if leaf:
            emb_sql, emb_params = _render_leaf_predicate(f"e.{emb_id_col}", leaf)
            src_sql, src_params = _render_leaf_predicate("s.id", leaf)
            on_extra = f" AND {emb_sql}"
            where_prefix = src_sql
        else:
            emb_params = []
            src_params = []
            on_extra = ""
            where_prefix = ""

        if est_src_group_bytes <= bucket_budget:
            s_unmatched = 1
        else:
            pass_budget.reserve(
                1,
                applied_limit=applied_limit,
                reason="backfill sizing and grouping passes exceed budget",
            )
            where_clause = f"WHERE {where_prefix}" if where_prefix else ""
            u_row = conn.execute(
                f"SELECT approx_count_distinct(s.session_id), "
                f"COALESCE(AVG(strlen(s.session_id)), 32) "
                f"FROM {source_table} s "
                f"ANTI JOIN {emb_table} e ON e.{emb_id_col} = s.id{on_extra} "
                f"{where_clause}",
                [*emb_params, *src_params],
            ).fetchone()
            assert u_row is not None
            d_unmatched = int(u_row[0])
            if d_unmatched == 0:
                if on_bucket_done is not None:
                    on_bucket_done(source_table, idx)
                continue
            est_u_bytes = max(1, 2 * d_unmatched) * (64 + 2 * int(float(u_row[1])))
            s_unmatched = max(1, math.ceil(est_u_bytes / bucket_budget))

        pass_budget.reserve(
            s_unmatched,
            applied_limit=applied_limit,
            reason="combined backfill passes exceed budget",
        )

        use_plain = destination_empty
        conflict = _insert_or_upsert_clause(is_messages=is_messages, use_plain_insert=use_plain)
        for sb in range(s_unmatched):
            where_parts: list[str] = []
            where_params: list[object] = []
            if where_prefix:
                where_parts.append(where_prefix)
                where_params.extend(src_params)
            if s_unmatched > 1:
                where_parts.append("(hash(s.session_id) % ?) = ?")
                where_params.extend([s_unmatched, sb])
            where_clause = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
            conn.execute(
                "INSERT INTO session_pending_embeds "
                "(session_id, pending_messages, pending_tool_calls) "
                f"SELECT s.session_id, {select_counts} "
                f"FROM {source_table} s "
                f"ANTI JOIN {emb_table} e ON e.{emb_id_col} = s.id{on_extra} "
                f"{where_clause} "
                f"GROUP BY s.session_id{conflict}",
                [*emb_params, *where_params],
            )
        if destination_empty:
            destination_empty = not _has_any_pending_row(conn)
        if on_bucket_done is not None:
            on_bucket_done(source_table, idx)

    return destination_empty


def rebuild_session_pending_embeds(
    transaction: TransactionCapability,
    *,
    on_bucket_done: Callable[[str, int], None] | None = None,
) -> None:
    """Rebuild `session_pending_embeds` from canonical tables inside `transaction`."""

    def work(conn: duckdb.DuckDBPyConnection) -> None:
        _bump_rebuild_epoch()
        conn.execute("DELETE FROM session_pending_embeds")
        pass_budget = _BackfillPassBudget(MAX_BACKFILL_BUCKETS)
        destination_empty = True
        destination_empty = _rebuild_one_source(
            conn,
            source_table="messages",
            emb_table="message_embeddings",
            emb_id_col="message_id",
            is_messages=True,
            destination_empty=destination_empty,
            pass_budget=pass_budget,
            on_bucket_done=on_bucket_done,
        )
        _rebuild_one_source(
            conn,
            source_table="tool_calls",
            emb_table="tool_call_embeddings",
            emb_id_col="tool_call_id",
            is_messages=False,
            destination_empty=destination_empty,
            pass_budget=pass_budget,
            on_bucket_done=on_bucket_done,
        )

    transaction.call("pending_embeds:rebuild", work)
