"""Semantic repair through the real index writer, audit and embed publisher."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest
from recall.core.models import Message, Session, TailFacts, ToolCall
from recall.core.semantic_repair import RepairKey
from recall.core.types import Role, Source
from recall.db import semantic_repair
from recall.db.lease import StandaloneLifetime
from recall.db.schema import ensure_schema
from recall.db.semantic_repair import (
    advance_semantic_audit,
    insert_message_embeddings,
    insert_tool_call_embeddings,
    publish_semantic_repairs,
    read_semantic_repair_status,
    select_semantic_repairs,
)
from recall.services.compaction import compact
from recall.services.embed_phase import count_pending_split
from recall.services.embeddings import generate_semantic_repairs
from recall.services.indexer import _write_session
from recall.services.moves import MovedDuplicate, supersede_moved_duplicate

from tests.keyword_turns import without_keyword_index
from tests.test_services.test_embed_phase import RecordingBackend, _app_config

_CONTENT = [0.25] * 384
_THINKING = [0.5] * 384


@pytest.fixture
def conn() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect(":memory:") as conn:
        ensure_schema(conn)
        yield conn


def _session(sid: str = "s", *, content: str = "old content", thinking: str | None = "thought"):
    return Session(
        id=sid,
        source=Source.CODEX,
        source_path=f"/owned/{sid}.jsonl",
        file_size=1,
        file_mtime=1.0,
        messages=[
            Message(
                id=f"{sid}:msg",
                session_id=sid,
                role=Role.ASSISTANT,
                idx=0,
                content=content,
                thinking=thinking,
                has_thinking=thinking is not None,
                context_text="[stored] ",
                context_mode="template",
            ),
        ],
        orphan_tool_calls=[
            ToolCall(
                id=f"{sid}:tool",
                session_id=sid,
                message_id=None,
                idx=0,
                tool_name="Bash",
                bash_command="echo 123456",
            ),
        ],
    )


def _write(conn: duckdb.DuckDBPyConnection, session: Session) -> None:
    _write_session(conn, session, tail_facts=TailFacts(), turn=without_keyword_index())


def _pair(conn: duckdb.DuckDBPyConnection, mid: str = "s:msg"):
    return conn.execute(
        "SELECT content_embedding, thinking_embedding FROM message_embeddings WHERE message_id = ?",
        [mid],
    ).fetchone()


def _queue(conn: duckdb.DuckDBPyConnection):
    return conn.execute(
        "SELECT kind, target_id, session_id, excluded_reason FROM semantic_repair_queue "
        "ORDER BY kind, target_id"
    ).fetchall()


def _seed_pair(conn: duckdb.DuckDBPyConnection, session: Session) -> None:
    message = session.messages[0]
    message.content_embedding = _CONTENT
    message.thinking_embedding = _THINKING if message.thinking is not None else None
    session.orphan_tool_calls[0].bash_embedding = _CONTENT
    _write(conn, session)


def _clear_vectors(session: Session) -> None:
    session.messages[0].content_embedding = None
    session.messages[0].thinking_embedding = None
    session.orphan_tool_calls[0].bash_embedding = None


@pytest.mark.parametrize("changed", ["content", "thinking"])
def test_req_sem_020_one_field_edit_keeps_sibling_and_queues(conn, changed: str) -> None:
    session = _session()
    _seed_pair(conn, session)
    _clear_vectors(session)
    setattr(session.messages[0], changed, "edited input")
    _write(conn, session)

    expected = (None, tuple(_THINKING)) if changed == "content" else (tuple(_CONTENT), None)
    assert _pair(conn) == expected
    assert _queue(conn) == [("message", "s:msg", "s", None)]
    pending = count_pending_split(conn, idle_threshold=1)
    assert (pending.eligible, pending.held) == (0, 0)


def test_req_sem_020_edit_to_empty_field_is_not_queued(conn) -> None:
    session = _session()
    _seed_pair(conn, session)
    _clear_vectors(session)
    session.messages[0].thinking = "\u2003"
    _write(conn, session)
    assert _pair(conn) == (tuple(_CONTENT), None)
    assert _queue(conn) == []

    session.messages[0].thinking = "nonempty again"
    _write(conn, session)
    assert _pair(conn) == (tuple(_CONTENT), None)
    assert _queue(conn) == [("message", "s:msg", "s", None)]


def _set_small_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(semantic_repair, "ITEM_BYTES_MAX", 128)


def test_req_sem_020_queue_rows_are_classified_on_write(
    conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_small_limit(monkeypatch)
    session = _session(content="oversized " * 8)
    _write(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companion") as tx:
        insert_message_embeddings(tx, [("s:msg", None, _THINKING)])
        insert_tool_call_embeddings(tx, [("s:tool", None)])
    rows = _queue(conn)
    assert len(rows) == 2
    assert rows[0][3] == semantic_repair.EXCLUDED_CAPACITY_REASON
    assert rows[1] == ("tool_call", "s:tool", "s", None)


def test_req_sem_020_edited_excluded_tool_stays_excluded(
    conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_small_limit(monkeypatch)
    session = _session()
    session.orphan_tool_calls[0].bash_command = "echo " * 12
    _seed_pair(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companion") as tx:
        insert_tool_call_embeddings(tx, [("s:tool", None)])
    _clear_vectors(session)
    session.orphan_tool_calls[0].bash_command = "printf " * 15
    _write(conn, session)
    assert conn.execute("SELECT bash_embedding FROM tool_call_embeddings").fetchall() == [(None,)]
    assert _queue(conn) == [("tool_call", "s:tool", "s", semantic_repair.EXCLUDED_CAPACITY_REASON)]

    session.orphan_tool_calls[0].bash_command = "echo 123456"
    _write(conn, session)
    assert _queue(conn) == [("tool_call", "s:tool", "s", None)]


@pytest.mark.parametrize("thinking", ["thought", None])
def test_req_sem_020_edited_excluded_message_stays_excluded(
    conn, monkeypatch: pytest.MonkeyPatch, thinking: str | None
) -> None:
    _set_small_limit(monkeypatch)
    session = _session(content="oversized " * 9, thinking=thinking)
    _seed_pair(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companion") as tx:
        insert_message_embeddings(tx, [("s:msg", None, None)], replace=True)
    _clear_vectors(session)
    session.messages[0].content = "different and still oversized " * 8
    _write(conn, session)
    assert _pair(conn) == (None, None)
    assert _queue(conn) == [("message", "s:msg", "s", semantic_repair.EXCLUDED_CAPACITY_REASON)]
    pending = count_pending_split(conn, idle_threshold=1)
    assert (pending.eligible, pending.held) == (0, 0)

    session.messages[0].content = "admissible"
    _write(conn, session)
    assert _queue(conn) == [("message", "s:msg", "s", None)]


@pytest.mark.parametrize("queued", [True, False])
def test_req_sem_020_queued_target_keeps_companion_on_context_change(conn, queued: bool) -> None:
    session = _session()
    _seed_pair(conn, session)
    if queued:
        with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companion") as tx:
            insert_message_embeddings(tx, [("s:msg", None, _THINKING)], replace=True)
    _clear_vectors(session)
    session.messages[0].context_text = "[changed] "
    _write(conn, session)
    if queued:
        assert _pair(conn) == (None, None)
        assert _queue(conn) == [("message", "s:msg", "s", None)]
    else:
        assert _pair(conn) is None
        assert _queue(conn) == []


def test_req_sem_020_writers_never_store_unqueued_null_beside_text(conn) -> None:
    session = _session()
    # A carried or supplied vector may cover just one of the two inputs.
    session.messages[0].content_embedding = _CONTENT
    _write(conn, session)
    assert _pair(conn) == (tuple(_CONTENT), None)
    assert _queue(conn) == [("message", "s:msg", "s", None)]


def test_req_sem_020_moves_and_compaction_carry_queue_rows(tmp_path: Path) -> None:
    config = _app_config(tmp_path)
    config.data_dir.mkdir(parents=True)
    with duckdb.connect(str(config.db_path)) as conn:
        ensure_schema(conn)
        pred = _session("pred")
        _seed_pair(conn, pred)
        _write(conn, _session("succ"))
        with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companions") as tx:
            insert_message_embeddings(tx, [("pred:msg", None, None)], replace=True)
            insert_tool_call_embeddings(tx, [("pred:tool", None)])
        move = MovedDuplicate("pred", pred.source_path, "succ", "/owned/succ.jsonl")
        supersede_moved_duplicate(conn, move, queue_sidecar_deletes=True)
        assert conn.execute("SELECT id FROM sessions").fetchall() == [("pred",)]
        queued = _queue(conn)
        assert [(kind, sid) for kind, _id, sid, _reason in queued] == [
            ("message", "pred"),
            ("tool_call", "pred"),
        ]
        assert _pair(conn, queued[0][1]) == (None, None)

    assert compact(config).replaced
    with duckdb.connect(str(config.db_path), read_only=True) as conn:
        assert _queue(conn) == queued
        assert _pair(conn, queued[0][1]) == (None, None)
        assert conn.execute("SELECT bash_embedding FROM tool_call_embeddings").fetchall() == [
            (None,)
        ]


def test_req_adapt_023_repair_fills_missing_field_preserving_sibling_and_context(conn) -> None:
    session = _session()
    _seed_pair(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companions") as tx:
        insert_message_embeddings(tx, [("s:msg", None, _THINKING)], replace=True)
        insert_tool_call_embeddings(tx, [("s:tool", None)])
    keyword_and_context = (
        "SELECT context_text, context_mode, fts_content, fts_thinking FROM message_state"
    )
    before = conn.execute(keyword_and_context).fetchall()
    backend = RecordingBackend()
    repairs = generate_semantic_repairs(select_semantic_repairs(conn), backend, 16)
    assert backend.calls == [["[stored] old content", "echo <num>"]]
    with StandaloneLifetime().lease(conn) as lease:
        assert publish_semantic_repairs(lease, repairs) == 2
    assert _pair(conn) == ((1.0,) * 384, tuple(_THINKING))
    assert conn.execute(keyword_and_context).fetchall() == before
    assert conn.execute("SELECT bash_embedding FROM tool_call_embeddings").fetchall() == [
        ((1.0,) * 384,)
    ]
    assert _queue(conn) == []


def test_req_adapt_023_stale_repair_is_discarded(conn) -> None:
    session = _session()
    _seed_pair(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companion") as tx:
        insert_message_embeddings(tx, [("s:msg", None, _THINKING)], replace=True)
    repairs = generate_semantic_repairs(select_semantic_repairs(conn), RecordingBackend(), 16)
    _clear_vectors(session)
    session.messages[0].content = "changed while the backend was working"
    _write(conn, session)
    with StandaloneLifetime().lease(conn) as lease:
        assert publish_semantic_repairs(lease, repairs) == 0
    assert _pair(conn) == (None, tuple(_THINKING))
    assert _queue(conn) == [("message", "s:msg", "s", None)]


def test_req_adapt_023_stale_items_leave_the_rest_of_a_batch_published(conn) -> None:
    sessions = {sid: _session(sid) for sid in ("a", "b")}
    for session in sessions.values():
        _seed_pair(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companions") as tx:
        insert_message_embeddings(
            tx, [(f"{sid}:msg", None, _THINKING) for sid in sessions], replace=True
        )
        insert_tool_call_embeddings(tx, [(f"{sid}:tool", None) for sid in sessions])
    repairs = generate_semantic_repairs(select_semantic_repairs(conn), RecordingBackend(), 16)
    for session in sessions.values():
        _clear_vectors(session)
    sessions["a"].messages[0].content = "changed while the backend was working"
    _write(conn, sessions["a"])
    sessions["b"].orphan_tool_calls[0].bash_command = "echo changed meanwhile"
    _write(conn, sessions["b"])

    with StandaloneLifetime().lease(conn) as lease:
        assert publish_semantic_repairs(lease, repairs) == 2
    assert _pair(conn, "a:msg") == (None, tuple(_THINKING))
    assert _pair(conn, "b:msg") == ((1.0,) * 384, tuple(_THINKING))
    tools = conn.execute(
        "SELECT tool_call_id, bash_embedding FROM tool_call_embeddings ORDER BY tool_call_id"
    ).fetchall()
    assert tools == [("a:tool", (1.0,) * 384), ("b:tool", None)]
    assert _queue(conn) == [("message", "a:msg", "a", None), ("tool_call", "b:tool", "b", None)]


def test_req_adapt_023_oversized_repair_is_excluded_with_reason(
    conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _session(content="bigger than the repair budget " * 10)
    _seed_pair(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant companion") as tx:
        insert_message_embeddings(tx, [("s:msg", None, _THINKING)], replace=True)
    _set_small_limit(monkeypatch)
    backend = RecordingBackend()
    repairs = generate_semantic_repairs(select_semantic_repairs(conn), backend, 16)
    assert backend.calls == []
    with StandaloneLifetime().lease(conn) as lease:
        assert publish_semantic_repairs(lease, repairs) == 0
    assert _pair(conn) == (None, tuple(_THINKING))
    assert _queue(conn) == [("message", "s:msg", "s", semantic_repair.EXCLUDED_CAPACITY_REASON)]
    assert not select_semantic_repairs(conn).reclassify


def _history(conn: duckdb.DuckDBPyConnection, sid: str) -> None:
    # Seed the states a pre-46 database could have written, bypassing the new writer.
    session = _session(sid)
    _seed_pair(conn, session)
    conn.execute(
        "UPDATE message_embeddings SET content_embedding = NULL WHERE message_id = ?",
        [f"{sid}:msg"],
    )
    conn.execute(
        "UPDATE tool_call_embeddings SET bash_embedding = NULL WHERE tool_call_id = ?",
        [f"{sid}:tool"],
    )
    conn.execute("UPDATE runtime_state SET semantic_audit_version = 0")


def test_req_adapt_024_audit_enqueues_historical_gaps(conn) -> None:
    _history(conn, "s")
    assert _queue(conn) == []
    with StandaloneLifetime().lease(conn) as lease:
        assert advance_semantic_audit(lease)
    assert _queue(conn) == [("message", "s:msg", "s", None), ("tool_call", "s:tool", "s", None)]
    assert _pair(conn) == (None, tuple(_THINKING))
    pending = count_pending_split(conn, idle_threshold=1)
    assert (pending.eligible, pending.held) == (0, 0)


def test_req_adapt_024_audit_preserves_empty_markers_and_complete_pairs(conn) -> None:
    _history(conn, "s")
    session = _session("empty", content="content", thinking="\u2002")
    session.orphan_tool_calls[0].bash_command = "\u0085"
    session.messages[0].content_embedding = _CONTENT
    _write(conn, session)
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant empty marker") as tx:
        insert_tool_call_embeddings(tx, [("empty:tool", None)])
    _seed_pair(conn, _session("full"))
    with StandaloneLifetime().lease(conn) as lease:
        assert advance_semantic_audit(lease)
        assert not advance_semantic_audit(lease)
        assert not advance_semantic_audit(lease)
    assert _pair(conn, "empty:msg") == (tuple(_CONTENT), None)
    assert _pair(conn, "full:msg") == (tuple(_CONTENT), tuple(_THINKING))
    assert _queue(conn) == [("message", "s:msg", "s", None), ("tool_call", "s:tool", "s", None)]


def test_req_adapt_024_audit_resumes_from_cursor_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "recall.duckdb"
    monkeypatch.setattr(semantic_repair, "AUDIT_SESSIONS_PER_PAGE", 1)
    with duckdb.connect(str(db)) as conn:
        ensure_schema(conn)
        _history(conn, "a")
        _history(conn, "b")
        with StandaloneLifetime().lease(conn) as lease:
            assert advance_semantic_audit(lease)
        assert [row[2] for row in _queue(conn)] == ["a", "a"]

    with duckdb.connect(str(db)) as conn, StandaloneLifetime().lease(conn) as lease:
        status = read_semantic_repair_status(conn, enabled=True)
        assert status is not None
        assert (status["audited_sessions"], status["state"]) == (1, "auditing")
        assert advance_semantic_audit(lease)
        assert not advance_semantic_audit(lease)
        status = read_semantic_repair_status(conn, enabled=True)
        assert status is not None
        assert (status["audited_sessions"], status["state"]) == (2, "repairing")
        assert [row[2] for row in _queue(conn)] == ["a", "b", "a", "b"]


def test_req_adapt_024_audit_page_ends_between_sessions_at_its_text_bound(
    conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    _history(conn, "a")
    _history(conn, "b")
    # Each session's NULL companions sit beside 38 bytes of stored text.
    monkeypatch.setattr(semantic_repair, "AUDIT_TEXT_BYTES_PER_PAGE", 50)
    with StandaloneLifetime().lease(conn) as lease:
        assert advance_semantic_audit(lease)
        assert [row[2] for row in _queue(conn)] == ["a", "a"]
        status = read_semantic_repair_status(conn, enabled=True)
        assert status is not None
        assert status["audited_sessions"] == 1
        assert advance_semantic_audit(lease)
        assert not advance_semantic_audit(lease)
    assert [row[2] for row in _queue(conn)] == ["a", "b", "a", "b"]


def test_req_sem_020_repair_work_stays_within_memory_on_a_large_index(tmp_path: Path) -> None:
    # Shipped bug: classification joined every message row to every companion row before
    # applying its key scope, so one companion write ran out of memory on a large index.
    db = str(tmp_path / "recall.duckdb")
    messages = 40_000
    with duckdb.connect(db) as conn:
        ensure_schema(conn)
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "SELECT 's' || i, 'codex', '/owned/' || i FROM range(?) t(i)",
            [messages // 500],
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'm' || i, 's' || (i // 500), i FROM range(?) t(i)",
            [messages],
        )
        conn.execute(
            "INSERT INTO message_state (message_id, role, content) "
            "SELECT 'm' || i, 'user', repeat(md5(i::VARCHAR), 64) FROM range(?) t(i)",
            [messages],
        )
        conn.execute(
            "INSERT INTO message_embeddings "
            "SELECT 'm' || i, repeat([0.5::FLOAT], 384)::FLOAT[384], NULL FROM range(?) t(i)",
            [messages],
        )
        conn.execute("UPDATE runtime_state SET semantic_audit_version = 0")
        conn.execute("CHECKPOINT")

    # The text alone is about 80 MB; without spilling, the bound is the memory limit.
    # The daemon runs at most 4 threads; each thread holds its own working memory.
    with duckdb.connect(
        db, config={"memory_limit": "48MB", "temp_directory": "", "threads": 4}
    ) as conn:
        with StandaloneLifetime().lease(conn) as lease:
            with lease.transaction("plant companion") as tx:
                insert_message_embeddings(tx, [("m7", None, None)], replace=True)
            assert _queue(conn) == [("message", "m7", "s0", None)]
            assert advance_semantic_audit(lease)
            repairs = generate_semantic_repairs(
                select_semantic_repairs(conn), RecordingBackend(), 16
            )
            assert publish_semantic_repairs(lease, repairs) == 1
        assert _pair(conn, "m7") == ((1.0,) * 384, None)
        assert _queue(conn) == []


def test_req_adapt_022_excluded_items_page_by_kind_and_id(
    conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_small_limit(monkeypatch)
    ids = [f"s{i}:overlong" for i in range(8)]
    with StandaloneLifetime().lease(conn) as lease, lease.transaction("plant exclusions") as tx:
        for i, identifier in enumerate(ids):
            sid = f"s{i}"
            conn.execute(
                "INSERT INTO sessions (id, source, source_path) VALUES (?, 'codex', ?)",
                [sid, f"/owned/{sid}.jsonl"],
            )
            conn.execute("INSERT INTO messages VALUES (?, ?, 0, NULL)", [identifier, sid])
            conn.execute(
                "INSERT INTO message_state (message_id, role, content) "
                "VALUES (?, 'assistant', repeat('a', 40))",
                [identifier],
            )
        insert_message_embeddings(tx, [(identifier, None, None) for identifier in ids])
        conn.execute(
            "INSERT INTO tool_calls (id, session_id, idx, tool_name, bash_command) "
            "VALUES (?, 's7', 0, 'Bash', repeat('a', 40))",
            [ids[-1]],
        )
        insert_tool_call_embeddings(tx, [(ids[-1], None)])
    status = read_semantic_repair_status(conn, enabled=True)
    assert status is not None
    assert (status["state"], status["excluded"], status["queued"]) == ("complete", 9, 0)
    assert [item["id"] for item in status["excluded_items"]] == ids
    token = status["excluded_next"]
    assert token == "message:s7:overlong"
    page_two = read_semantic_repair_status(conn, enabled=True, after=RepairKey.parse(token))
    assert page_two is not None
    assert page_two["excluded_next"] is None
    assert [(item["kind"], item["id"]) for item in page_two["excluded_items"]] == [
        ("tool_call", "s7:overlong")
    ]
