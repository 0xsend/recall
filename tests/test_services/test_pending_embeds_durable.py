"""Durable `session_pending_embeds` parity, Scenario 4 16MB regression,
bidirectional self-healing, and concurrent status-snapshot coherence."""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
from recall import _native
from recall.cli.db import _rebuild_payload
from recall.core.config import (
    AppConfig,
    CliConfig,
    ContextConfig,
    DaemonConfig,
    EmbeddingConfig,
    FtsConfig,
    SourceConfig,
)
from recall.core.models import Message, Session, TailFacts, ToolCall
from recall.core.types import DaemonMode, Role, Source
from recall.db.lease import StandaloneLifetime
from recall.db.maintenance import rebuild_indexes
from recall.db.pending_embeds import PendingReconcileState, reconcile_pending_embeds_batch
from recall.db.queries import delete_session, insert_message_embeddings
from recall.db.schema import (
    ensure_schema,
    recreate_embedding_tables,
    recreate_embedding_tables_in,
)
from recall.services.compaction import compact
from recall.services.daemon import daemon_status
from recall.services.embed_phase import (
    EmbedPhaseState,
    PendingSplit,
    commit_prepared_embed_cycle,
    count_pending_split,
    generate_prepared_embed_cycle,
    prepare_embed_cycle,
)
from recall.services.indexer import _write_session, recompute_context_for_rows
from recall.services.moves import MovedDuplicate, supersede_moved_duplicate
from recall.services.rpc_server import RpcServer
from recall.services.system_state import EmbedPreconditionResult

from tests.keyword_turns import without_keyword_index


def _app_config(tmp_path: Path, *, embed_dim: int = 8) -> AppConfig:
    data_dir = tmp_path / ".local" / "share" / "recall"
    data_dir.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        data_dir=data_dir,
        db_path=data_dir / "recall.duckdb",
        lock_path=data_dir / "recall.lock",
        config_path=tmp_path / ".config" / "recall" / "config.toml",
        fts=FtsConfig(),
        embedding=EmbeddingConfig(dimensions=embed_dim),
        daemon=DaemonConfig(mode=DaemonMode.POLL, embed_idle_session=0),
        cli=CliConfig(),
    )


class _DeterministicBackend:
    def __init__(self, dimensions: int = 8) -> None:
        self.dimensions = dimensions
        self.model_id = "test-durable-pending"
        self.query_prefix = ""
        self.calls: list[list[str]] = []

    def is_available(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.25] * self.dimensions for _ in texts]

    def unload(self) -> None:
        return None


def _independent_oracle(conn: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, int]]:
    rows = conn.execute(
        """
        WITH msg_p AS (
            SELECT m.session_id, COUNT(*) AS cnt
            FROM messages m
            ANTI JOIN message_embeddings me ON me.message_id = m.id
            GROUP BY m.session_id
        ),
        tc_p AS (
            SELECT tc.session_id, COUNT(*) AS cnt
            FROM tool_calls tc
            ANTI JOIN tool_call_embeddings tce ON tce.tool_call_id = tc.id
            GROUP BY tc.session_id
        )
        SELECT COALESCE(msg_p.session_id, tc_p.session_id) AS sid,
               COALESCE(msg_p.cnt, 0) AS m,
               COALESCE(tc_p.cnt, 0) AS tc
        FROM msg_p
        FULL OUTER JOIN tc_p ON msg_p.session_id = tc_p.session_id
        WHERE COALESCE(msg_p.cnt, 0) > 0 OR COALESCE(tc_p.cnt, 0) > 0
        ORDER BY sid
        """
    ).fetchall()
    return {str(r[0]): (int(r[1]), int(r[2])) for r in rows}


def _stored_pending(conn: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, int]]:
    rows = conn.execute(
        "SELECT session_id, pending_messages, pending_tool_calls "
        "FROM session_pending_embeds ORDER BY session_id"
    ).fetchall()
    return {str(r[0]): (int(r[1]), int(r[2])) for r in rows}


def _assert_parity(conn: duckdb.DuckDBPyConnection) -> None:
    assert _stored_pending(conn) == _independent_oracle(conn)


def _make_session(
    session_id: str,
    *,
    num_messages: int = 2,
    num_tools: int = 1,
    mtime: float = 100.0,
    content_prefix: str = "body",
    msg_id_prefix: str = "m",
    source_path: str | None = None,
) -> Session:
    messages = [
        Message(
            id=f"{session_id}-{msg_id_prefix}{i}",
            session_id=session_id,
            idx=i,
            role=Role.USER if i % 2 == 0 else Role.ASSISTANT,
            content=f"{content_prefix} {i}",
        )
        for i in range(num_messages)
    ]
    orphan_tools = [
        ToolCall(
            id=f"{session_id}-t{i}",
            session_id=session_id,
            message_id=None,
            idx=i,
            tool_name="Bash",
            bash_command=f"echo {content_prefix} {i}",
        )
        for i in range(num_tools)
    ]
    return Session(
        id=session_id,
        source=Source.CODEX,
        source_path=source_path or f"/tmp/{session_id}.jsonl",
        file_mtime=mtime,
        file_size=100,
        message_count=len(messages),
        tool_count=len(orphan_tools),
        messages=messages,
        orphan_tool_calls=orphan_tools,
    )


def test_scenario_4_status_pending_counts_succeed_under_16mb_limit(tmp_path: Path) -> None:
    """Scenario 4 regression: under a tight 16MB DuckDB memory_limit on a populated
    schema-45 DB (240k messages / 180k embedded — proven to OOM on main 04a20fb8 at
    16MB with `failed to pin block of size 256.0 KiB`), `count_pending_split` and
    read-only `daemon_status` succeed with exact counts and leave the snapshot
    transaction intact (no OOM / #231 abort)."""
    config = _app_config(tmp_path, embed_dim=8)
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=8)
        # 240,000 messages across 200 sessions (1,200/session), 180,000 embedded -> 60,000 pending.
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "SELECT 's-' || lpad(CAST(i AS VARCHAR), 4, '0'), 'codex', '/tmp/s-' || i "
            "FROM range(200) t(i)"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "SELECT 's-' || lpad(CAST(i AS VARCHAR), 4, '0'), "
            "CASE WHEN i < 150 THEN 100.0 ELSE 9999999999.0 END, 100, 1200, 0 "
            "FROM range(200) t(i)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'm-' || lpad(CAST(i AS VARCHAR), 8, '0'), "
            "'s-' || lpad(CAST(i % 200 AS VARCHAR), 4, '0'), i // 200 "
            "FROM range(240000) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, array_value(" + ", ".join(["0.1::FLOAT"] * 8) + ") "
            "FROM messages WHERE idx < 900"
        )
        from recall.db.pending_embeds import rebuild_session_pending_embeds

        with (
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:scenario4_rebuild") as tx,
        ):
            rebuild_session_pending_embeds(tx)
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    spill = tmp_path / "spill_s4"
    spill.mkdir(parents=True, exist_ok=True)
    ro = _native.duckdb_connect(str(config.db_path), read_only=True)
    try:
        ro.execute(f"SET temp_directory = '{str(spill).replace(chr(39), chr(39) * 2)}'")
        ro.execute("SET memory_limit = '16MB'")
        ro.execute("SET threads = 2")

        split = count_pending_split(ro, 600, now=10_000.0)
        assert split == PendingSplit(eligible=150 * 300, held=50 * 300, measured_at=10_000.0)

        ro.execute("BEGIN TRANSACTION READ ONLY")
        try:
            status = daemon_status(
                replace(config, daemon=replace(config.daemon, embed_idle_session=600)),
                conn=ro,
            )
            # Transaction must stay healthy (not aborted by OOM / #231).
            assert ro.execute("SELECT COUNT(*) FROM sessions").fetchone() == (200,)
        finally:
            ro.execute("ROLLBACK")

        assert status.embed_pending_eligible == 150 * 300
        assert status.embed_pending_held == 50 * 300
        assert status.embed_pending_measured_at is not None
    finally:
        ro.close()


def test_write_paths_maintain_exact_parity_with_anti_join_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every write path keeps `session_pending_embeds` equal to the independent oracle:
    insert, incremental append, rewrite/delete, embed commit, recompute_context_for_rows,
    delete_session, supersede_moved_duplicate, recreate_embedding_tables + rollback,
    compact, and rebuild_indexes (with unchanged JSON payload)."""
    config = _app_config(tmp_path, embed_dim=8)
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=8)

        # 1) _insert_new_session
        s1 = _make_session("s1", num_messages=3, num_tools=2, mtime=100.0)
        _write_session(conn, s1, tail_facts=TailFacts(), turn=without_keyword_index())
        _assert_parity(conn)
        assert _stored_pending(conn) == {"s1": (3, 2)}

        # 2) _incremental_write_session (append 2 messages + 1 tool call)
        s1_appended = _make_session("s1", num_messages=5, num_tools=3, mtime=110.0)
        _write_session(conn, s1_appended, tail_facts=TailFacts(), turn=without_keyword_index())
        _assert_parity(conn)
        assert _stored_pending(conn) == {"s1": (5, 3)}

        # 3) commit_prepared_embed_cycle -> drains s1 completely (sparse row deleted)
        backend = _DeterministicBackend(dimensions=8)
        state = EmbedPhaseState(_config=config, backend=backend)
        prepared = prepare_embed_cycle(config, state, conn=conn)
        generate_prepared_embed_cycle(config, state, prepared)
        assert commit_prepared_embed_cycle(prepared, conn=conn) == 8
        _assert_parity(conn)
        assert _stored_pending(conn) == {}

        # 4) _sync_existing_session: rewrite s1 changing content of m0, dropping m4 & t2, adding t3
        s1_rewritten = _make_session("s1", num_messages=4, num_tools=2, mtime=120.0)
        s1_rewritten.messages[0].content = "changed content 0"
        s1_rewritten.orphan_tool_calls.append(
            ToolCall(
                id="s1-t3",
                session_id="s1",
                message_id=None,
                idx=3,
                tool_name="Bash",
                bash_command="echo new",
            )
        )
        _write_session(conn, s1_rewritten, tail_facts=TailFacts(), turn=without_keyword_index())
        _assert_parity(conn)
        assert _stored_pending(conn) == {"s1": (1, 1)}

        # 5) recompute_context_for_rows: template context change without embed invalidates
        # existing embeddings -> pending rises; then with embed=True restores them!
        ctx_cfg = replace(
            config,
            embedding=replace(
                config.embedding,
                context=ContextConfig(mode="template", min_chars=0),
            ),
        )
        recompute_context_for_rows(
            config=ctx_cfg,
            embed=False,
            persist_runtime_state=False,
            conn=conn,
        )
        _assert_parity(conn)
        assert _stored_pending(conn)["s1"][0] >= 3

        recompute_context_for_rows(
            config=ctx_cfg,
            embed=True,
            get_backend=lambda _ec: backend,
            persist_runtime_state=False,
            conn=conn,
        )
        _assert_parity(conn)
        assert _stored_pending(conn)["s1"][0] == 0

        # 6) supersede_moved_duplicate: successor replaces predecessor, carrying over embeddings
        pred = _make_session(
            "pred", num_messages=2, num_tools=1, mtime=100.0, source_path="/a/p.jsonl"
        )
        succ = _make_session(
            "succ", num_messages=3, num_tools=1, mtime=105.0, source_path="/b/p.jsonl"
        )
        _write_session(conn, pred, tail_facts=TailFacts(), turn=without_keyword_index())
        _write_session(conn, succ, tail_facts=TailFacts(), turn=without_keyword_index())
        # Embed pred's m0 and m1
        with (
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:embed_pred") as tx,
        ):
            insert_message_embeddings(
                tx, [("pred-m0", [0.1] * 8, None), ("pred-m1", [0.1] * 8, None)]
            )
        _assert_parity(conn)
        plan = MovedDuplicate(
            predecessor_id="pred",
            successor_id="succ",
            predecessor_path="/a/p.jsonl",
            successor_path="/b/p.jsonl",
        )
        supersede_moved_duplicate(conn, plan, queue_sidecar_deletes=False)
        _assert_parity(conn)
        assert "succ" not in _stored_pending(conn)

        # 7) delete_session removes pending row cleanly
        s_del = _make_session("s-del", num_messages=2, num_tools=1, mtime=100.0)
        _write_session(conn, s_del, tail_facts=TailFacts(), turn=without_keyword_index())
        assert "s-del" in _stored_pending(conn)
        with (
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:delete_s_del") as tx,
        ):
            delete_session(tx, "s-del")
        _assert_parity(conn)
        assert "s-del" not in _stored_pending(conn)

        # 8) recreate_embedding_tables rollback preserves prior counts; commit rebuilds all
        before_reset = _stored_pending(conn)
        with (
            pytest.raises(RuntimeError, match="abort reset"),
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:reset_rollback") as tx,
        ):
            recreate_embedding_tables_in(tx, embed_dim=16)
            raise RuntimeError("abort reset")
        assert _stored_pending(conn) == before_reset
        _assert_parity(conn)

        recreate_embedding_tables(conn, embed_dim=8)
        _assert_parity(conn)

        # 9) rebuild_indexes repairs injected drift while keeping CLI JSON schema unchanged
        conn.execute(
            "UPDATE session_pending_embeds SET pending_messages = 999 WHERE session_id = 's1'"
        )
        assert _stored_pending(conn) != _independent_oracle(conn)
        result = rebuild_indexes(conn)
        _assert_parity(conn)
        payload = _rebuild_payload(result)
        assert set(payload.keys()) == {"dropped", "created", "healed", "elapsed_seconds"}

        expected_before_compact = _stored_pending(conn)
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    # 10) recall compact preserves session_pending_embeds rows and CHECK constraints
    compact(config)
    conn2 = _native.duckdb_connect(str(config.db_path))
    try:
        assert _stored_pending(conn2) == expected_before_compact
        _assert_parity(conn2)
        with pytest.raises(duckdb.ConstraintException):
            conn2.execute("INSERT INTO session_pending_embeds VALUES ('bad-zero', 0, 0)")
        with pytest.raises(duckdb.ConstraintException):
            conn2.execute("INSERT INTO session_pending_embeds VALUES ('bad-neg', -1, 1)")
    finally:
        conn2.close()


def test_bidirectional_self_healing_snapshot_overcount_and_timer_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: `_run_owned_embed_batch` (max_sessions=1) repairs an injected overcount on the
    oldest session and immediately embeds the next session in the same cycle.
    B2: round-robin timer sweep repairs BOTH an injected overcount AND an injected undercount,
    invalidating `_idle_snapshot` and driving `enrichment_ready` back to `false` until embedded."""
    config = _app_config(tmp_path, embed_dim=8)
    config = replace(config, daemon=replace(config.daemon, embed_idle_session=0))
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=8)
        s_oldest = _make_session("a-oldest", num_messages=1, num_tools=0, mtime=100.0)
        s_next = _make_session("b-next", num_messages=1, num_tools=0, mtime=200.0)
        _write_session(conn, s_oldest, tail_facts=TailFacts(), turn=without_keyword_index())
        _write_session(conn, s_next, tail_facts=TailFacts(), turn=without_keyword_index())
        # Embed a-oldest completely, then inject a stale overcount for it.
        with (
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:embed_oldest") as tx,
        ):
            insert_message_embeddings(tx, [("a-oldest-m0", [0.25] * 8, None)])
        conn.execute("INSERT INTO session_pending_embeds VALUES ('a-oldest', 3, 0)")
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    # Part A (B1): RpcServer._run_owned_embed_batch uses max_sessions=1
    server = RpcServer(config)
    backend = _DeterministicBackend(dimensions=8)
    state = EmbedPhaseState(_config=config, backend=backend)
    server._embed_state = state
    monkeypatch.setattr(server, "_get_embed_backend", lambda: backend)
    monkeypatch.setattr(state, "load_backend", lambda: backend)
    monkeypatch.setattr("recall.services.coordinator.is_paused", lambda _cfg: False)
    monkeypatch.setattr(
        "recall.services.system_state.check_load",
        lambda _t: EmbedPreconditionResult(ok=True),
    )
    # Pause round-robin sweep on Part A so we isolate B1's snapshot-path stale repair!
    monkeypatch.setattr(
        "recall.services.embed_phase.reconcile_pending_embeds_batch",
        lambda _lease, *, cursor, **_kw: (cursor, 0),
    )

    conn_s1 = _native.duckdb_connect(str(config.db_path))
    try:
        server._database._connection = conn_s1
        result = asyncio.run(server._run_owned_embed_batch(config, state))
        assert result.drained == 1
        assert server._database.call("check_pending", _stored_pending) == {}
        assert server._database.call("check_oracle", _independent_oracle) == {}
    finally:
        server._database._connection = None
        conn_s1.close()

    # Part B (B2): Re-enable round-robin sweep, seed clean + overcount + undercount,
    # prime _idle_snapshot on an RpcServer, and verify BOTH drifts are repaired &
    # reconciliation.enrichment_ready flips True -> False -> True!
    monkeypatch.setattr(
        "recall.services.embed_phase.reconcile_pending_embeds_batch",
        reconcile_pending_embeds_batch,
    )
    held_cfg = replace(
        config,
        daemon=replace(config.daemon, embed_idle_session=600, embed=True),
        sources={source.value: SourceConfig(roots=()) for source in Source},
    )
    conn2 = _native.duckdb_connect(str(config.db_path))
    try:
        s_under = _make_session("c-under", num_messages=2, num_tools=0, mtime=time.time() + 3600.0)
        _write_session(conn2, s_under, tail_facts=TailFacts(), turn=without_keyword_index())
        # Delete c-under's pending row so DB looks completely drained.
        conn2.execute("DELETE FROM session_pending_embeds WHERE session_id = 'c-under'")
        conn2.execute("CHECKPOINT")
    finally:
        conn2.close()

    server2 = RpcServer(held_cfg)
    state2 = EmbedPhaseState(_config=held_cfg, backend=backend)
    server2._embed_state = state2
    server2._inventory_complete = True
    monkeypatch.setattr(server2, "_get_embed_backend", lambda: backend)
    monkeypatch.setattr(state2, "load_backend", lambda: backend)
    conn_s2 = _native.duckdb_connect(str(config.db_path))
    try:
        server2._database._connection = conn_s2
        # Prime _idle_snapshot while DB appears idle (cursor past c-under so first tick wraps).
        state2._reconcile_cursor = PendingReconcileState(last_completed_session_id="c-under")
        first = asyncio.run(server2._run_owned_embed_batch(held_cfg, state2))
        assert first.drained == 0
        assert state2._idle_snapshot is not None
        assert state2._reconcile_cursor == PendingReconcileState()

        # Before repair: undercount hides c-under so enrichment_ready falsely reads True.
        st_before = asyncio.run(server2._handle_daemon_status({}, None))
        assert st_before["embed_pending_held"] == 0
        assert st_before["reconciliation"]["enrichment_ready"] is True

        # Inject overcount on a-oldest while c-under remains undercounted.
        server2._database.call(
            "inject_overcount",
            lambda c: c.execute(
                "INSERT INTO session_pending_embeds VALUES ('a-oldest', 5, 0)"
            ).fetchone(),
        )

        # Advance past `embed_interval` so the next timer tick runs the round-robin sweep
        # BEFORE the `_idle_snapshot` short-circuit!
        assert state2._last_reconcile_at is not None
        state2._last_reconcile_at -= float(held_cfg.daemon.embed_interval)
        repaired_tick = asyncio.run(server2._run_owned_embed_batch(held_cfg, state2))
        assert repaired_tick.drained == 0  # c-under is held (future mtime)

        # Both drifts repaired: a-oldest overcount gone, c-under undercount restored!
        assert server2._database.call("check_repaired", _stored_pending) == {"c-under": (2, 0)}
        assert server2._database.call("check_oracle", _independent_oracle) == {"c-under": (2, 0)}

        # Status now sees held == 2 and reconciliation.enrichment_ready flips back to False!
        st_repaired = asyncio.run(server2._handle_daemon_status({}, None))
        assert st_repaired["embed_pending_eligible"] == 0
        assert st_repaired["embed_pending_held"] == 2
        assert st_repaired["reconciliation"]["enrichment_ready"] is False

        # Once c-under ages past idle threshold (via a tracked write that bumps
        # enrichment_generation, matching real indexer/session writes), the next
        # embed batch embeds it and enrichment_ready returns to True.
        asyncio.run(
            server2._writer_call(
                lambda: server2._database.call(
                    "age_c_under",
                    lambda c: c.execute(
                        "UPDATE session_state SET file_mtime = 100.0 WHERE session_id = 'c-under'"
                    ).fetchone(),
                ),
                "age c-under",
                affects_enrichment=True,
            )
        )
        drained_tick = asyncio.run(server2._run_owned_embed_batch(held_cfg, state2))
        assert drained_tick.drained == 2
        assert server2._database.call("check_done", _stored_pending) == {}
        st_done = asyncio.run(server2._handle_daemon_status({}, None))
        assert st_done["embed_pending_eligible"] == 0
        assert st_done["embed_pending_held"] == 0
        assert st_done["reconciliation"]["enrichment_ready"] is True

        # Healthy tick performs zero repairs.
        repaired_count = server2._database.run(
            "healthy_reconcile",
            lambda lease: reconcile_pending_embeds_batch(lease, cursor=None)[1],
        )
        assert repaired_count == 0
    finally:
        server2._database._connection = None
        conn_s2.close()


def test_status_snapshot_mvcc_coherence_under_concurrent_commit(tmp_path: Path) -> None:
    """Deterministic barrier interleaving between a read-only status snapshot and a
    concurrent commit verifies coherent MVCC counts (`REQ-ADAPT-022`, `REQ-RPC-025`)."""
    config = _app_config(tmp_path, embed_dim=8)
    writer = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(writer, embed_dim=8)
        s1 = _make_session("s1", num_messages=3, num_tools=1, mtime=100.0)
        _write_session(writer, s1, tail_facts=TailFacts(), turn=without_keyword_index())
        writer.execute("CHECKPOINT")

        # Open a second connection on the same in-process database (same MVCC catalog).
        reader = writer.cursor()
        snapshot_started = threading.Event()
        commit_done = threading.Event()
        observed: dict[str, Any] = {}

        def reader_thread() -> None:
            reader.execute("BEGIN TRANSACTION READ ONLY")
            try:
                # Materialize snapshot before writer commits.
                msg_count = reader.execute("SELECT COUNT(*) FROM messages").fetchone()
                emb_count = reader.execute("SELECT COUNT(*) FROM message_embeddings").fetchone()
                snapshot_started.set()
                assert commit_done.wait(timeout=10), "writer did not commit in time"
                # Read pending counts inside the SAME snapshot AFTER writer committed!
                split = count_pending_split(reader, 0)
                status = daemon_status(config, conn=reader)
                observed["msg_count"] = int(msg_count[0]) if msg_count else -1
                observed["emb_count"] = int(emb_count[0]) if emb_count else -1
                observed["split"] = split
                observed["eligible"] = status.embed_pending_eligible
                observed["held"] = status.embed_pending_held
                observed["measured_at"] = status.embed_pending_measured_at
            finally:
                reader.execute("ROLLBACK")
                reader.close()

        thread = threading.Thread(target=reader_thread)
        thread.start()
        try:
            assert snapshot_started.wait(timeout=10)
            # Commit a count-changing transaction (embed all 3 messages of s1)
            # while the reader holds its snapshot open.
            with (
                StandaloneLifetime().lease(writer) as lease,
                lease.transaction("test:concurrent_embed") as tx,
            ):
                insert_message_embeddings(
                    tx,
                    [
                        ("s1-m0", [0.1] * 8, None),
                        ("s1-m1", [0.1] * 8, None),
                        ("s1-m2", [0.1] * 8, None),
                    ],
                )
            commit_done.set()
            thread.join(timeout=10)
            assert not thread.is_alive()
        finally:
            commit_done.set()

        # The in-flight snapshot saw the pre-commit state consistently: 3 messages, 0 embedded,
        # 4 pending total (3 messages + 1 tool call).
        assert observed["msg_count"] == 3
        assert observed["emb_count"] == 0
        assert observed["eligible"] == 4
        assert observed["held"] == 0
        assert observed["measured_at"] is not None

        # Fresh snapshot after commit observes the updated count (only 1 tool call pending).
        after = daemon_status(config, conn=writer)
        assert after.embed_pending_eligible == 1
        assert after.embed_pending_held == 0
    finally:
        writer.close()


def test_public_cli_rebuild_indexes_repairs_pending_drift_and_keeps_json_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public `recall db rebuild-indexes --json` repairs `session_pending_embeds` drift
    under ManualRepair ownership while keeping its CLI JSON payload contract unchanged."""
    import json

    from recall.cli.app import app as cli_app
    from recall.db.fts_sidecar import open_sidecar, sidecar_path
    from typer.testing import CliRunner

    config = _app_config(tmp_path, embed_dim=8)
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=8)
        s1 = _make_session("s-cli-rebuild", num_messages=2, num_tools=1, mtime=100.0)
        _write_session(conn, s1, tail_facts=TailFacts(), turn=without_keyword_index())
        # Inject missing summary row drift (status wrongly sees 0 eligible).
        conn.execute("DELETE FROM session_pending_embeds WHERE session_id = 's-cli-rebuild'")
        conn.execute("CHECKPOINT")
    finally:
        conn.close()
    open_sidecar(sidecar_path(config.data_dir)).close()

    ro_before = _native.duckdb_connect(str(config.db_path), read_only=True)
    try:
        assert daemon_status(config, conn=ro_before).embed_pending_eligible == 0
    finally:
        ro_before.close()

    monkeypatch.setenv("RECALL_CONFIG_PATH", str(config.config_path))
    monkeypatch.setenv("RECALL_DATA_DIR", str(config.data_dir))
    monkeypatch.setenv("RECALL_DB_PATH", str(config.db_path))
    monkeypatch.setenv("RECALL_LOCK_PATH", str(config.lock_path))

    runner = CliRunner()
    res = runner.invoke(cli_app, ["db", "rebuild-indexes", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert set(payload.keys()) == {"dropped", "created", "healed", "elapsed_seconds"}
    assert payload["created"] > 0

    ro_after = _native.duckdb_connect(str(config.db_path), read_only=True)
    try:
        assert _stored_pending(ro_after) == {"s-cli-rebuild": (2, 1)}
        assert daemon_status(config, conn=ro_after).embed_pending_eligible == 3
    finally:
        ro_after.close()


def test_public_cli_rebuild_indexes_retries_cleanly_after_post_release_checkpoint_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-time fault at `manual:post_release_checkpoint` after committing corrected counts
    must not strand the database; retry clears any hold, preserves canonical rows, and returns
    the unchanged JSON schema with exact counts after reopen."""
    import json

    from recall.cli.app import app as cli_app
    from recall.db.fts_sidecar import open_sidecar, sidecar_path
    from recall.db.lease import DbLease
    from typer.testing import CliRunner

    config = _app_config(tmp_path, embed_dim=8)
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=8)
        s1 = _make_session("s-ckpt-fault", num_messages=1, num_tools=0, mtime=100.0)
        _write_session(conn, s1, tail_facts=TailFacts(), turn=without_keyword_index())
        before_msgs = conn.execute(
            "SELECT id, session_id, idx FROM messages ORDER BY id"
        ).fetchall()
        # Inject missing summary row drift.
        conn.execute("DELETE FROM session_pending_embeds WHERE session_id = 's-ckpt-fault'")
        conn.execute("CHECKPOINT")
    finally:
        conn.close()
    open_sidecar(sidecar_path(config.data_dir)).close()

    monkeypatch.setenv("RECALL_CONFIG_PATH", str(config.config_path))
    monkeypatch.setenv("RECALL_DATA_DIR", str(config.data_dir))
    monkeypatch.setenv("RECALL_DB_PATH", str(config.db_path))
    monkeypatch.setenv("RECALL_LOCK_PATH", str(config.lock_path))

    orig_call = DbLease.call
    faulted = False

    def fail_once_on_post_release_ckpt(self: DbLease, operation: str, work: Any) -> Any:
        nonlocal faulted
        if operation == "manual:post_release_checkpoint" and not faulted:
            faulted = True
            raise RuntimeError("injected one-time post-release checkpoint failure")
        return orig_call(self, operation, work)

    runner = CliRunner()
    with monkeypatch.context() as m:
        m.setattr(DbLease, "call", fail_once_on_post_release_ckpt)
        first = runner.invoke(cli_app, ["db", "rebuild-indexes", "--json"])
        assert first.exit_code != 0
        assert faulted is True

    # Must NOT have stranded the database with a refusal marker.
    assert not (config.data_dir / "daemon-refused").exists()

    # Retry succeeds cleanly with unchanged JSON keys, preserved canonical rows, and exact counts.
    retry = runner.invoke(cli_app, ["db", "rebuild-indexes", "--json"])
    assert retry.exit_code == 0, retry.output
    payload = json.loads(retry.output)
    assert set(payload.keys()) == {"dropped", "created", "healed", "elapsed_seconds"}
    assert not (config.data_dir / "daemon-refused").exists()

    ro = _native.duckdb_connect(str(config.db_path), read_only=True)
    try:
        assert (
            ro.execute("SELECT id, session_id, idx FROM messages ORDER BY id").fetchall()
            == before_msgs
        )
        assert _stored_pending(ro) == {"s-ckpt-fault": (1, 0)}
        assert daemon_status(config, conn=ro).embed_pending_eligible == 1
    finally:
        ro.close()


def test_large_session_over_16384_paged_repair_and_underflow_recovery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sessions exceeding 16,384 items are verified across bounded pages (never skipped),
    and positive undercounts recover cleanly inside write transactions without rolling back."""
    import logging

    config = _app_config(tmp_path, embed_dim=2)
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=2)
        total_msgs = 16_385
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "VALUES ('mammoth', 'codex', '/tmp/mammoth.jsonl')"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "VALUES ('mammoth', 100.0, 1000, ?, 0)",
            [total_msgs],
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'mm-' || lpad(CAST(i AS VARCHAR), 6, '0'), 'mammoth', i "
            f"FROM range({total_msgs}) t(i)"
        )
        # Embed all except the last two messages (mm-016383, mm-016384).
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages WHERE idx < ?",
            [total_msgs - 2],
        )
        # Part A: missing summary row (undercount = 0 vs actual = 2).
        assert _stored_pending(conn) == {}

        # Each reading of the CPU clock costs 1 ms, so a 5 ms tick holds the same
        # few steps however fast the host is.
        cpu_milliseconds = itertools.count()
        monkeypatch.setattr(
            "recall.db.pending_embeds.time",
            SimpleNamespace(process_time=lambda: next(cpu_milliseconds) / 1000),
        )
        cursor = PendingReconcileState()
        repaired_total = 0
        ticks = 0
        with StandaloneLifetime().lease(conn) as lease:
            while ticks < 100:
                ticks += 1
                cursor, repaired = reconcile_pending_embeds_batch(
                    lease, cursor=cursor, page_ids=2048, cpu_budget_seconds=0.005
                )
                repaired_total += repaired
                if repaired_total > 0:
                    break
        assert repaired_total == 1
        assert ticks > 1, "expected large session sweep to span multiple bounded ticks"
        assert _stored_pending(conn) == {"mammoth": (2, 0)}
        assert daemon_status(config, conn=conn).embed_pending_eligible == 2

        # Part B: positive undercount (stored=1, actual=2) -> embedding BOTH remaining
        # messages recovers cleanly inside the write transaction without underflow crash.
        conn.execute(
            "UPDATE session_pending_embeds SET pending_messages = 1 WHERE session_id = 'mammoth'"
        )
        with (
            caplog.at_level(logging.WARNING, logger="recall.pending_embeds"),
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:mammoth_underflow_recovery") as tx,
        ):
            insert_message_embeddings(
                tx,
                [
                    ("mm-016383", [0.3, 0.4], None),
                    ("mm-016384", [0.5, 0.6], None),
                ],
            )
        assert _stored_pending(conn) == {}
        assert _independent_oracle(conn) == {}
        assert any("underflow" in rec.getMessage() for rec in caplog.records)
        assert daemon_status(config, conn=conn).embed_pending_eligible == 0
    finally:
        conn.close()


def test_reconcile_unrelated_commits_and_same_cardinality_untracked_move(tmp_path: Path) -> None:
    """1) Continuous unrelated work_generation bumps between ticks do not starve repair of a
    large session or its successor.
    2) An untracked same-cardinality companion move between pages never corrupts a correct
    summary row."""
    config = _app_config(tmp_path, embed_dim=2)
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        ensure_schema(conn, embed_dim=2)
        # Seed a-large (5,000 msgs, 2 pending, missing) and b-next (1 pending, missing).
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) VALUES "
            "('a-large', 'codex', '/tmp/a.jsonl'), ('b-next', 'codex', '/tmp/b.jsonl')"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) VALUES "
            "('a-large', 100.0, 100, 5000, 0), ('b-next', 100.0, 100, 1, 0)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'al-' || lpad(CAST(i AS VARCHAR), 6, '0'), 'a-large', i "
            "FROM range(5000) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages WHERE session_id = 'a-large' AND idx < 4998"
        )
        conn.execute("INSERT INTO messages (id, session_id, idx) VALUES ('bn-0', 'b-next', 0)")

        # Part 1: unrelated work_generation changes on every single tick!
        cursor = PendingReconcileState()
        with StandaloneLifetime().lease(conn) as lease:
            for _ in range(400):
                cursor, _ = reconcile_pending_embeds_batch(
                    lease,
                    cursor=cursor,
                    page_ids=512,
                    cpu_budget_seconds=0.0001,
                    work_generation=object(),
                )
                if _stored_pending(conn) == {"a-large": (2, 0), "b-next": (1, 0)}:
                    break
        assert _stored_pending(conn) == {"a-large": (2, 0), "b-next": (1, 0)}

        # Part 2: same-cardinality untracked companion move between pages on a correct summary.
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "VALUES ('c-move', 'codex', '/tmp/c.jsonl')"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "VALUES ('c-move', 100.0, 100, 5000, 0)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'cm-' || lpad(CAST(i AS VARCHAR), 6, '0'), 'c-move', i "
            "FROM range(5000) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages WHERE session_id = 'c-move' AND idx > 0"
        )
        conn.execute("INSERT INTO session_pending_embeds VALUES ('c-move', 1, 0)")

        cursor2 = PendingReconcileState(last_completed_session_id="b-next")
        moved = False
        with StandaloneLifetime().lease(conn) as lease:
            for _ in range(400):
                cursor2, _ = reconcile_pending_embeds_batch(
                    lease,
                    cursor=cursor2,
                    page_ids=512,
                    cpu_budget_seconds=0.0001,
                )
                if not moved and cursor2.session_id == "c-move" and cursor2.acc_messages == 1:
                    # Untracked move preserving row count: embed cm-000000, unembed cm-004999.
                    conn.execute("DELETE FROM message_embeddings WHERE message_id = 'cm-004999'")
                    conn.execute(
                        "INSERT INTO message_embeddings (message_id, content_embedding) "
                        "VALUES ('cm-000000', [0.1, 0.2])"
                    )
                    moved = True
                assert _stored_pending(conn)["c-move"] == (1, 0)
                if moved and cursor2.session_id is None:
                    break
        assert moved and cursor2.session_id is None
        assert _stored_pending(conn)["c-move"] == (1, 0)

        # Part 3: tracked ABA (delete + insert via Recall's tracked helpers on the same session)
        # between pages invalidates only this session's scan epoch so it cannot publish a torn 0.
        from recall.db.semantic_repair import invalidate_message_embeddings

        cursor3 = PendingReconcileState(last_completed_session_id="b-next")
        aba_done = False
        with StandaloneLifetime().lease(conn) as lease:
            for _ in range(400):
                cursor3, _ = reconcile_pending_embeds_batch(
                    lease,
                    cursor=cursor3,
                    page_ids=512,
                    cpu_budget_seconds=0.0001,
                )
                if not aba_done and cursor3.session_id == "c-move" and cursor3.last_id is not None:
                    with lease.transaction("test:tracked_aba") as tx:
                        invalidate_message_embeddings(tx, ["cm-000000"])
                        insert_message_embeddings(tx, [("cm-004999", [0.1, 0.2], None)])
                    aba_done = True
                assert _stored_pending(conn)["c-move"] == (1, 0)
                if aba_done and cursor3.session_id is None:
                    break
        assert aba_done and cursor3.session_id is None
        assert _stored_pending(conn)["c-move"] == (1, 0)

        # Part 4: continuously active large session receiving tracked writes on every tick
        # does not starve successor sessions (advances past after _MAX_RECONCILE_CONFIRM_ATTEMPTS).
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "VALUES ('d-after-active', 'codex', '/tmp/d.jsonl')"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "VALUES ('d-after-active', 100.0, 100, 1, 0)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) VALUES ('da-0', 'd-after-active', 0)"
        )
        cursor4 = PendingReconcileState(last_completed_session_id="b-next")
        with StandaloneLifetime().lease(conn) as lease:
            for step in range(40):
                cursor4, _ = reconcile_pending_embeds_batch(
                    lease, cursor=cursor4, page_ids=512, cpu_budget_seconds=0.0001
                )
                if cursor4.session_id == "c-move":
                    # Simulate continuous tracked writes to active session c-move every tick.
                    with lease.transaction(f"test:active_write_{step}") as tx:
                        insert_message_embeddings(tx, [("cm-000000", [0.1, 0.2], None)])
                if _stored_pending(conn).get("d-after-active") == (1, 0):
                    break
        assert _stored_pending(conn).get("d-after-active") == (1, 0)
    finally:
        conn.close()
