"""Keyword publication follows DuckDB COMMIT, once per raw writer turn.

`REQ-FTS-SIDECAR-006` and `REQ-FTS-SIDECAR-018`: the sidecar never holds a
change DuckDB has not committed, a raw turn publishes its keyword changes in
one SQLite commit after its last DuckDB COMMIT, and a busy or locked sidecar
never fails or stalls the DuckDB write beyond one bounded deadline.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pytest
from lane_harness import HANG_TIMEOUT_SECONDS, Lane, build_lane
from recall import _native
from recall.core import telemetry
from recall.core.config import AppConfig
from recall.core.rpc_types import APP_LOCKED, RpcError
from recall.db import connect, fts_sidecar, fts_sidecar_stage
from recall.db.fts_sidecar import (
    KeywordIndexFailure,
    content_fingerprint,
    open_sidecar,
    scope_message_fts_columns,
    search_messages_fts,
    sidecar_path,
)
from recall.db.fts_sidecar_stage import Publication
from recall.db.source_files import SourceCatalog
from recall.parsers.codex import CodexParser
from recall.services.coordinator import (
    RawCommitResult,
    capture_path,
    commit_prepared_raw_sources,
    observe_path,
    persist_prepared_inventory,
    prepare_raw_cycle,
    prepare_raw_sources,
)
from recall.services.daemon import run_startup_fts_sidecar_sync
from recall.services.embed_phase import PreparedEmbedCycle

SESSION_META: dict[str, object] = {
    "type": "session_meta",
    "payload": {
        "id": "keyword-turn",
        "timestamp": "2026-11-06T12:00:00Z",
        "cwd": "/work/keyword-repo",
        "git": {"branch": "main", "root": "/work/keyword-repo"},
    },
}


def _record(record: dict[str, object]) -> bytes:
    return (json.dumps(record) + "\n").encode()


def _user(text: str) -> bytes:
    return _record(
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": text}}
    )


def _shell(call_id: str, command: str) -> bytes:
    return _record(
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "name": "shell_command",
                "arguments": json.dumps({"cmd": command}),
                "call_id": call_id,
            },
        }
    )


def _transcript(*records: bytes) -> bytes:
    return _record(SESSION_META) + b"".join(records)


@dataclass
class RawTurns:
    """One Codex transcript committed through the daemon's raw-turn boundary."""

    config: AppConfig
    conn: duckdb.DuckDBPyConnection
    path: Path
    parser: CodexParser

    @property
    def sidecar(self) -> Path:
        return sidecar_path(self.config.data_dir)

    def turn(self, content: bytes) -> RawCommitResult:
        self.path.write_bytes(content)
        item = observe_path(self.parser, capture_path(self.parser, self.path), conn=self.conn)
        prepared = prepare_raw_sources((item,), {self.parser.source.value: self.parser})
        return commit_prepared_raw_sources(prepared, self.config, conn=self.conn)

    def message_id(self, text: str) -> str:
        row = self.conn.execute(
            "SELECT message_id FROM message_state WHERE content = ?", [text]
        ).fetchone()
        assert row is not None, text
        return str(row[0])

    def pending(self) -> list[tuple[str, str]]:
        return [
            (str(kind), str(entity))
            for kind, entity in self.conn.execute(
                "SELECT kind, id FROM fts_sidecar_pending ORDER BY kind, id"
            ).fetchall()
        ]


def _raw_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    environment = {
        "HOME": str(tmp_path),
        "RECALL_DATA_DIR": str(tmp_path / "data"),
        "RECALL_CONFIG_PATH": str(tmp_path / "config.toml"),
        "RECALL_CONTEXT_MODE": "off",
    }
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    return environment


def _start_keyword_index(config: AppConfig) -> None:
    """Create and bootstrap the keyword index as daemon startup does before serving.

    A completed bootstrap is what makes a later startup sync a reconciliation
    pass rather than a full rebuild that would hide drift.
    """
    result = run_startup_fts_sidecar_sync(config)
    assert result.error is None


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RawTurns]:
    _raw_environment(tmp_path, monkeypatch)
    config = AppConfig.load()
    _start_keyword_index(config)
    conn = connect(config)
    try:
        yield RawTurns(
            config, conn, tmp_path / "rollout-keyword.jsonl", CodexParser(roots=(tmp_path,))
        )
    finally:
        conn.close()


def _change_counter(path: Path) -> int:
    """SQLite's file change counter: one increment per committed write transaction."""
    with path.open("rb") as handle:
        handle.seek(24)
        return int.from_bytes(handle.read(4), "big")


def _sidecar_fingerprints(sidecar: Path) -> tuple[dict[str, str], dict[str, str]]:
    with closing(_native.sqlite_connect(sidecar)) as conn:
        messages = dict(
            conn.execute("SELECT message_id, content_fingerprint FROM message_fts_rowid")
        )
        tools = dict(
            conn.execute("SELECT tool_call_id, content_fingerprint FROM tool_calls_fts_rowid")
        )
    return messages, tools


def _assert_sidecar_matches_duckdb(conn: duckdb.DuckDBPyConnection, sidecar: Path) -> None:
    """Membership both ways and every id's fingerprint equal DuckDB's scoped columns."""
    messages = {
        str(message_id): content_fingerprint(
            scope_message_fts_columns(content or "", thinking or "", None)
        )
        for message_id, content, thinking in conn.execute(
            "SELECT message_id, fts_content, fts_thinking FROM message_state"
        ).fetchall()
    }
    tools = {
        str(tool_id): content_fingerprint((command,))
        for tool_id, command in conn.execute(
            "SELECT id, bash_command FROM tool_calls WHERE bash_command IS NOT NULL"
        ).fetchall()
    }
    assert _sidecar_fingerprints(sidecar) == (messages, tools)


def _keyword_hits(sidecar: Path, query: str) -> list[str]:
    with closing(_native.sqlite_connect(sidecar)) as conn:
        return [key for key, _score in search_messages_fts(conn, query, [], 10)]


def _counter(recorder: telemetry.Recorder, name: str) -> int:
    return recorder.counters.get(name, 0)


@pytest.fixture
def recorder() -> Iterator[telemetry.Recorder]:
    recorder = telemetry.Recorder()
    token = telemetry.current.set(recorder)
    try:
        yield recorder
    finally:
        telemetry.current.reset(token)


def test_req_fts_sidecar_018_rolled_back_rewrite_never_reaches_keyword_search(
    raw: RawTurns, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw.turn(_transcript(_user("alpha original wording")))
    message_id = raw.message_id("alpha original wording")
    alpha = _sidecar_fingerprints(raw.sidecar)[0][message_id]

    # The acknowledgement runs last inside the rewrite's transaction; refusing
    # it rolls the rewrite back.
    monkeypatch.setattr(SourceCatalog, "acknowledge", lambda *_args, **_kwargs: False)
    raw.turn(_transcript(_user("omega replacement wording")))

    assert raw.message_id("alpha original wording") == message_id
    assert _keyword_hits(raw.sidecar, "omega") == []
    assert _sidecar_fingerprints(raw.sidecar)[0][message_id] == alpha


def test_req_fts_sidecar_018_one_commit_per_raw_turn(raw: RawTurns) -> None:
    raw.turn(
        _transcript(
            _user("first question about alpha"),
            _shell("call-zero", "echo zero"),
            _shell("call-one", "echo first"),
        )
    )
    before = _change_counter(raw.sidecar)

    # New message, rewritten message, rewritten and new tool calls, removed tool call.
    raw.turn(
        _transcript(
            _user("first question rewritten as omega"),
            _shell("call-one", "printf second"),
            _shell("call-two", "ls newer"),
            _user("second question about gamma"),
        )
    )

    assert _change_counter(raw.sidecar) - before == 1
    _assert_sidecar_matches_duckdb(raw.conn, raw.sidecar)
    assert raw.pending() == []


_CRASH_CHILD = """
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from recall.core.config import AppConfig
from recall.db import connect, fts_sidecar
from recall.parsers.codex import CodexParser
from recall.services.coordinator import (
    capture_path,
    commit_prepared_raw_sources,
    observe_path,
    prepare_raw_sources,
)

kill_point, transcript, root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
publish = fts_sidecar.publish_sidecar


@contextmanager
def publish_then_exit(conn, **kwargs):
    if kill_point == "before_publication":
        os._exit(17)
    with publish(conn, **kwargs) as publication:
        yield publication
    os._exit(17)


fts_sidecar.publish_sidecar = publish_then_exit
config = AppConfig.load()
parser = CodexParser(roots=(root,))
conn = connect(config)
item = observe_path(parser, capture_path(parser, transcript), conn=conn)
commit_prepared_raw_sources(
    prepare_raw_sources((item,), {parser.source.value: parser}), config, conn=conn
)
sys.exit(3)
"""


@pytest.mark.parametrize("kill_point", ["before_publication", "after_sqlite_commit"])
def test_req_fts_sidecar_018_crash_at_the_publication_boundary_heals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_point: str
) -> None:
    environment = _raw_environment(tmp_path, monkeypatch)
    config = AppConfig.load()
    _start_keyword_index(config)
    conn = connect(config)
    raw = RawTurns(config, conn, tmp_path / "rollout-keyword.jsonl", CodexParser(roots=(tmp_path,)))
    try:
        raw.turn(_transcript(_user("alpha before the crash")))
    finally:
        conn.close()
    raw.path.write_bytes(_transcript(_user("omega after the crash")))
    child = tmp_path / "crash_child.py"
    child.write_text(_CRASH_CHILD)

    killed = subprocess.run(
        [sys.executable, "-I", str(child), kill_point, str(raw.path), str(tmp_path)],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert killed.returncode == 17, killed.stderr

    run_startup_fts_sidecar_sync(config)
    with closing(connect(config)) as healed:
        assert healed.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone() == (0,)
        _assert_sidecar_matches_duckdb(healed, raw.sidecar)


_RECOMPUTE_CHILD = """
import os
import sys

from recall.core.config import AppConfig
from recall.db import fts_sidecar
from recall.services.indexer import recompute_context_for_rows


def exit_before_publication(*_args, **_kwargs):
    os._exit(17)


fts_sidecar.publish_sidecar = exit_before_publication
recompute_context_for_rows(config=AppConfig.load(), only_mode="off")
sys.exit(3)
"""


def test_recompute_context_for_rows_crash_after_commit_heals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _raw_environment(tmp_path, monkeypatch)
    config = AppConfig.load()
    _start_keyword_index(config)
    conn = connect(config)
    raw = RawTurns(config, conn, tmp_path / "rollout-keyword.jsonl", CodexParser(roots=(tmp_path,)))
    try:
        raw.turn(_transcript(_user("recompute keeps this wording")))
    finally:
        conn.close()
    child = tmp_path / "recompute_child.py"
    child.write_text(_RECOMPUTE_CHILD)

    killed = subprocess.run(
        [sys.executable, "-I", str(child)],
        env={**os.environ, **environment, "RECALL_CONTEXT_MODE": "template"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert killed.returncode == 17, killed.stderr

    run_startup_fts_sidecar_sync(config)
    with closing(connect(config)) as healed:
        assert healed.execute(
            "SELECT context_mode FROM message_state WHERE content = 'recompute keeps this wording'"
        ).fetchone() == ("template",)
        assert healed.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone() == (0,)
        _assert_sidecar_matches_duckdb(healed, raw.sidecar)


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Lane]:
    lane = build_lane(tmp_path, monkeypatch)
    yield lane
    asyncio.run(lane.server.stop())


@contextmanager
def _exclusive_lock(path: Path) -> Generator[None, None, None]:
    holder = _native.sqlite_connect(path, isolation_level=None, timeout=0)
    try:
        holder.execute("BEGIN EXCLUSIVE")
        yield
        holder.execute("ROLLBACK")
    finally:
        holder.close()


def _reconciliation(lane: Lane) -> dict[str, object]:
    status = asyncio.run(lane.server._handle_daemon_status({}, None))
    return status["reconciliation"]


def test_req_fts_sidecar_018_locked_sidecar_commits_raw_turn_and_defers_keyword_work(
    lane: Lane, recorder: telemetry.Recorder
) -> None:
    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)

    def scan(conn: duckdb.DuckDBPyConnection) -> None:
        generation = None
        for item in prepare_raw_cycle(server._config):
            generation, _ = persist_prepared_inventory(item, generation, conn=conn)

    server._database.call("fixture:inventory", scan)
    assert sidecar.exists()
    assert server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone()
    ) == (0,)
    before = _reconciliation(lane)
    assert before["keyword_search_state"] == "ready"
    assert before["keyword_publish_error"] is None
    deferrals = _counter(recorder, "keyword_publish_deferrals")

    with _exclusive_lock(sidecar):
        lane.append(lane.watched, "lockedtoken appended message", uuid="locked-append")
        started = time.monotonic()
        asyncio.run(server.index_session_now(lane.watched))
        elapsed = time.monotonic() - started

        assert elapsed < 3.0
        assert server._database.call(
            "fixture",
            lambda conn: conn.execute(
                "SELECT COUNT(*) FROM message_state WHERE content = 'lockedtoken appended message'"
            ).fetchone(),
        ) == (1,)
        source = server._database.call(
            "fixture",
            lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(lane.watched)),
        )
        assert source is not None
        assert source.committed_generation == source.desired_generation
        assert source.last_error is None
        pending = server._database.call(
            "fixture",
            lambda conn: conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone(),
        )
        assert pending is not None and pending[0] > 0
        assert _counter(recorder, "keyword_publish_deferrals") == deferrals + 1
        held = _reconciliation(lane)
        assert held["keyword_publish_error"] is not None
        assert held["keyword_search_state"] == "unready"
        assert held["keyword_search_ready"] is False

    server._keyword_gate.due_at = 0.0
    server._next_fts_repair_at = 0.0
    asyncio.run(server._repair_keyword_batch())

    with closing(_native.sqlite_connect(sidecar)) as reader:
        assert [key for key, _ in search_messages_fts(reader, "lockedtoken", [], 10)] != []
    assert server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone()
    ) == (0,)
    released = _reconciliation(lane)
    assert released["keyword_publish_error"] is None
    assert released["keyword_search_state"] == "ready"


@dataclass
class PublicationWaits:
    """Advance a controlled clock while real SQLite holds the reader locks."""

    now: float = 0.0
    release_reader: sqlite3.Connection | None = None

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if self.release_reader is None:
            self.now += seconds
        else:
            # The first reader consumes 0.7 s of the budget and then releases
            # its lock. The next batch must receive only the remainder.
            self.now += 0.7
            self.release_reader.execute("COMMIT")
            self.release_reader = None


@pytest.fixture
def publication_waits(monkeypatch: pytest.MonkeyPatch) -> PublicationWaits:
    waits = PublicationWaits()

    class ControlledDeadline(fts_sidecar.PublicationDeadline):
        def __init__(self) -> None:
            super().__init__(clock=waits.clock, sleep=waits.sleep)

    monkeypatch.setattr(fts_sidecar_stage, "PublicationDeadline", ControlledDeadline)
    return waits


def test_req_fts_sidecar_018_publication_wait_is_one_deadline(
    raw: RawTurns,
    monkeypatch: pytest.MonkeyPatch,
    recorder: telemetry.Recorder,
    publication_waits: PublicationWaits,
) -> None:
    monkeypatch.setattr(fts_sidecar, "FTS_SIDECAR_BATCH_SIZE", 2)
    raw.turn(_transcript(_user("seed message")))
    content = _transcript(
        _user("seed message"),
        _user("batch wording one"),
        _user("batch wording two"),
        _user("batch wording three"),
        _user("batch wording four"),
    )
    raw.path.write_bytes(content)
    item = observe_path(raw.parser, capture_path(raw.parser, raw.path), conn=raw.conn)
    prepared = prepare_raw_sources((item,), {raw.parser.source.value: raw.parser})
    deferrals = _counter(recorder, "keyword_publish_deferrals")
    commits = _counter(recorder, "keyword_publish_commits")

    first_reader = _native.sqlite_connect(
        raw.sidecar, isolation_level=None, check_same_thread=False
    )
    first_reader.execute("BEGIN")
    first_reader.execute("SELECT COUNT(*) FROM message_fts_rowid").fetchone()
    second_reader = _native.sqlite_connect(
        raw.sidecar, isolation_level=None, check_same_thread=False
    )
    publish = fts_sidecar.publish_sidecar
    calls = 0

    @contextmanager
    def publish_with_second_reader(
        conn: sqlite3.Connection, **kwargs: Any
    ) -> Generator[object, None, None]:
        nonlocal calls
        calls += 1
        if calls == 2:
            second_reader.execute("BEGIN")
            second_reader.execute("SELECT COUNT(*) FROM message_fts_rowid").fetchone()
        with publish(conn, **kwargs) as publication:
            yield publication

    monkeypatch.setattr(fts_sidecar, "publish_sidecar", publish_with_second_reader)
    publication_waits.release_reader = first_reader
    try:
        commit_prepared_raw_sources(prepared, raw.config, conn=raw.conn)
    finally:
        if second_reader.in_transaction:
            second_reader.execute("ROLLBACK")
        second_reader.close()
        first_reader.close()

    assert publication_waits.release_reader is None
    assert publication_waits.now == 1.0
    staged = [raw.message_id(f"batch wording {word}") for word in ("one", "two", "three", "four")]
    published = set(_sidecar_fingerprints(raw.sidecar)[0])
    pending = {entity for _kind, entity in raw.pending()}
    assert len([key for key in staged if key in published]) == 2
    assert all((key in published) != (key in pending) for key in staged)
    assert _counter(recorder, "keyword_publish_deferrals") == deferrals + 1
    assert _counter(recorder, "keyword_publish_commits") == commits + 1


@pytest.mark.parametrize(
    ("wake_at", "committed"),
    [(0.0009, True), (0.001, False), (0.0011, False)],
    ids=["before-deadline", "at-deadline", "after-deadline"],
)
def test_req_fts_sidecar_018_commit_admission_and_late_success(
    tmp_path: Path, wake_at: float, committed: bool
) -> None:
    path = sidecar_path(tmp_path)
    open_sidecar(path).close()
    now = 0.0
    reader_released = False

    with (
        closing(_native.sqlite_connect(path, isolation_level=None)) as reader,
        closing(fts_sidecar.open_sidecar_for_publication(path)) as writer,
    ):
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM message_fts_rowid").fetchone()

        def wake(seconds: float) -> None:
            nonlocal now, reader_released
            assert seconds == pytest.approx(0.001)
            reader.execute("COMMIT")
            reader_released = True
            now = wake_at

        def finish_late(sql: str) -> None:
            nonlocal now
            if sql == "COMMIT" and reader_released:
                now = 0.002

        writer.set_trace_callback(finish_late)
        deadline = fts_sidecar.PublicationDeadline(
            remaining_seconds=0.001, clock=lambda: now, sleep=wake
        )

        def publish() -> None:
            with fts_sidecar.publish_sidecar(writer, deadline=deadline) as publication:
                publication.messages([("new", "publishedtoken", "")])

        if committed:
            publish()
            assert now == 0.002
        else:
            with pytest.raises(fts_sidecar.PublicationDeadlineExceededError) as caught:
                publish()
            assert str(caught.value.__cause__) == "database is locked"
        assert reader_released
        assert deadline.exhausted
        assert not writer.in_transaction

    assert _keyword_hits(path, "publishedtoken") == (["new"] if committed else [])


def _changed_context_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sessions: dict[str, int]
) -> tuple[AppConfig, duckdb.DuckDBPyConnection, PreparedEmbedCycle]:
    """An enrichment cycle generated for `sessions` (id -> message count) with changed context."""
    import types

    from recall.core.config import ContextConfig, EmbeddingConfig
    from recall.core.models import Message, Session
    from recall.core.types import Role, Source
    from recall.db.queries import insert_messages, insert_session
    from recall.db.schema import ensure_schema
    from recall.services.embed_phase import (
        EmbedPhaseState,
        generate_prepared_embed_cycle,
        prepare_embed_cycle,
    )
    from recall.services.indexer import SessionContextStats

    from tests.test_services.test_embed_phase import RecordingBackend, _allow_embedding, _app_config

    base = _app_config(tmp_path)
    config = AppConfig(
        data_dir=base.data_dir,
        db_path=base.db_path,
        lock_path=base.lock_path,
        config_path=base.config_path,
        fts=base.fts,
        embedding=EmbeddingConfig(context=ContextConfig(mode="llm-local")),
        daemon=base.daemon,
        cli=base.cli,
    )
    open_sidecar(sidecar_path(config.data_dir)).close()
    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn)
    for session_id, count in sessions.items():
        session = Session(
            id=session_id,
            source=Source.CODEX,
            source_path=f"/tmp/{session_id}.jsonl",
            file_mtime=1.0,
            file_size=1,
            messages=[
                Message(
                    id=f"{session_id}-m{idx}",
                    session_id=session_id,
                    idx=idx,
                    role=Role.ASSISTANT,
                    content=f"body {idx}",
                )
                for idx in range(count)
            ],
            message_count=count,
        )
        from recall.db.lease import StandaloneLifetime

        with (
            StandaloneLifetime().lease(conn) as lease,
            lease.transaction("test:keyword_publication_seed") as tx,
        ):
            insert_session(conn, session)
            insert_messages(tx, session.messages)
    state = EmbedPhaseState(_config=config)
    _allow_embedding(monkeypatch, state, RecordingBackend())
    monkeypatch.setattr(
        "recall.services.indexer._prepare_context_run",
        lambda _config: types.SimpleNamespace(config=_config, backend=None),
    )

    def contextualize(
        session: Session,
        _config: ContextConfig,
        _backend: object,
        *,
        targets: list[Message],
        observer: object,
    ) -> SessionContextStats:
        for message in targets:
            message.context_text = "[generated] "
            message.context_mode = "llm-local"
        return SessionContextStats(messages=len(targets))

    monkeypatch.setattr(
        "recall.services.indexer._resolve_session_message_contexts_on", contextualize
    )
    prepared = generate_prepared_embed_cycle(
        config, state, prepare_embed_cycle(config, state, conn=conn)
    )
    return config, conn, prepared


def test_req_fts_sidecar_006_embed_publication_failure_keeps_intents_and_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.services.embed_phase import publish_prepared_embed_cycle

    config, conn, prepared = _changed_context_cycle(tmp_path, monkeypatch, {"locked": 1})

    with _exclusive_lock(sidecar_path(config.data_dir)):
        committed = publish_prepared_embed_cycle(prepared, config, conn=conn)

    assert committed == 1
    assert conn.execute(
        "SELECT context_text FROM message_state WHERE message_id = 'locked-m0'"
    ).fetchone() == ("[generated] ",)
    assert conn.execute("SELECT kind, id, op FROM fts_sidecar_pending").fetchall() == [
        ("message", "locked-m0", "upsert")
    ]


def test_req_fts_sidecar_006_uncontended_embed_cycle_publishes_every_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: telemetry.Recorder
) -> None:
    from recall.services.embed_phase import publish_prepared_embed_cycle

    sessions = {f"wide-{index}": 60 for index in range(4)}
    config, conn, prepared = _changed_context_cycle(tmp_path, monkeypatch, sessions)
    deferrals = _counter(recorder, "keyword_publish_deferrals")

    publish_prepared_embed_cycle(prepared, config, conn=conn)

    changed = conn.execute(
        "SELECT COUNT(*) FROM message_state WHERE context_text = '[generated] '"
    ).fetchone()
    assert changed is not None and changed[0] >= 200
    _assert_sidecar_matches_duckdb(conn, sidecar_path(config.data_dir))
    assert conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone() == (0,)
    assert _counter(recorder, "keyword_publish_deferrals") == deferrals
    assert prepared.keyword_publication.outcome == "published"


def test_req_fts_sidecar_018_publishing_turn_leaves_no_intents(lane: Lane) -> None:
    server = lane.server
    lane.append(lane.watched, "publishedtoken appended message", uuid="published-append")

    asyncio.run(server.index_session_now(lane.watched))

    # A poll lexical read refuses while any intent remains (REQ-FTS-SIDECAR-006).
    assert server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone()
    ) == (0,)
    assert _keyword_hits(sidecar_path(server._config.data_dir), "publishedtoken") != []


def test_req_fts_sidecar_018_foreign_intent_survives_turn(raw: RawTurns) -> None:
    from recall.db.fts_sidecar import open_sidecar_for_publication
    from recall.db.queries import enqueue_sidecar_pending
    from recall.services.fts_sidecar_reconcile import repair_pending_batch

    raw.turn(_transcript(_user("foreign alpha"), _user("neighbour alpha")))
    foreign = raw.message_id("foreign alpha")
    neighbour = raw.message_id("neighbour alpha")
    enqueue_sidecar_pending(raw.conn, "message", [foreign], "delete")
    enqueue_sidecar_pending(raw.conn, "message", [foreign], "upsert")

    raw.turn(_transcript(_user("foreign omega"), _user("neighbour omega")))

    assert raw.conn.execute(
        "SELECT op FROM fts_sidecar_pending WHERE id = ? ORDER BY op", [foreign]
    ).fetchall() == [("delete",), ("upsert",), ("upsert",)]
    assert ("message", neighbour) not in raw.pending()
    with closing(open_sidecar_for_publication(raw.sidecar)) as sidecar:
        repair_pending_batch(raw.conn, sidecar)
    assert raw.pending() == []
    _assert_sidecar_matches_duckdb(raw.conn, raw.sidecar)


def test_req_fts_sidecar_018_partial_publication_retires_committed_batches(
    raw: RawTurns, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fts_sidecar, "FTS_SIDECAR_BATCH_SIZE", 2)
    publish = fts_sidecar.publish_sidecar
    calls = 0

    @contextmanager
    def fail_second_batch(conn: sqlite3.Connection, **kwargs: Any) -> Generator[object, None, None]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise sqlite3.OperationalError("second batch refused")
        with publish(conn, **kwargs) as publication:
            yield publication

    monkeypatch.setattr(fts_sidecar, "publish_sidecar", fail_second_batch)
    raw.turn(_transcript(*(_user(f"partial wording {word}") for word in ("a", "b", "c", "d"))))

    staged = [raw.message_id(f"partial wording {word}") for word in ("a", "b", "c", "d")]
    published = set(_sidecar_fingerprints(raw.sidecar)[0])
    pending = {entity for _kind, entity in raw.pending()}
    assert len(published & set(staged)) == 2
    assert pending == set(staged) - published


def test_req_fts_sidecar_018_raised_turn_leaves_intents_for_repair(
    raw: RawTurns, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from recall.db.fts_sidecar import open_sidecar_for_publication
    from recall.services.fts_sidecar_reconcile import repair_pending_batch

    other = raw.path.with_name("rollout-other.jsonl")
    other.write_bytes(_transcript(_user("other transcript")))
    raw.path.write_bytes(_transcript(_user("raisedtoken committed wording")))
    items = [
        observe_path(raw.parser, capture_path(raw.parser, path), conn=raw.conn)
        for path in (raw.path, other)
    ]
    committed, failing = prepare_raw_sources(tuple(items), {raw.parser.source.value: raw.parser})
    failing = replace(failing, result=None, error="capture lost")

    def fail_recording(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("catalog write failed")

    monkeypatch.setattr(SourceCatalog, "fail", fail_recording)
    with pytest.raises(RuntimeError, match="catalog write failed"):
        commit_prepared_raw_sources((committed, failing), raw.config, conn=raw.conn)

    assert _keyword_hits(raw.sidecar, "raisedtoken") == []
    assert ("message", raw.message_id("raisedtoken committed wording")) in raw.pending()
    with closing(open_sidecar_for_publication(raw.sidecar)) as sidecar:
        repair_pending_batch(raw.conn, sidecar)
    assert raw.pending() == []
    assert _keyword_hits(raw.sidecar, "raisedtoken") != []


def test_req_fts_sidecar_018_missing_sidecar_defers_without_creating(
    lane: Lane, recorder: telemetry.Recorder
) -> None:
    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)
    for suffix in ("", "-journal"):
        sidecar.with_name(sidecar.name + suffix).unlink(missing_ok=True)
    deferrals = _counter(recorder, "keyword_publish_deferrals")
    lane.append(lane.watched, "missingtoken appended message", uuid="missing-append")

    asyncio.run(server.index_session_now(lane.watched))

    assert server._database.call(
        "fixture",
        lambda conn: conn.execute(
            "SELECT COUNT(*) FROM message_state WHERE content = 'missingtoken appended message'"
        ).fetchone(),
    ) == (1,)
    source = server._database.call(
        "fixture",
        lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(lane.watched)),
    )
    assert source is not None and source.committed_generation == source.desired_generation
    assert _counter(recorder, "keyword_publish_deferrals") == deferrals + 1
    assert not sidecar.exists()
    error = _reconciliation(lane)["keyword_publish_error"]
    assert isinstance(error, str) and "unable to open database file" in error
    assert not sidecar.exists()
    with pytest.raises(RuntimeError, match="does not exist"):
        asyncio.run(server._handle_search({"query": "missingtoken", "mode": "keyword"}, None))
    assert not sidecar.exists()

    intents = "SELECT kind, id, op FROM fts_sidecar_pending ORDER BY kind, id"
    before = server._database.call("fixture", lambda conn: conn.execute(intents).fetchall())
    assert before
    cursor = server._fts_repair_cursor
    server._keyword_gate.due_at = 0.0
    server._next_fts_repair_at = 0.0
    asyncio.run(server._repair_keyword_batch())

    assert not sidecar.exists()
    assert server._database.call("fixture", lambda conn: conn.execute(intents).fetchall()) == before
    assert server._fts_repair_cursor == cursor
    assert _reconciliation(lane)["keyword_publish_error"] is not None


def test_req_fts_sidecar_018_compaction_preserves_a_missing_sidecar(
    lane: Lane,
) -> None:
    from recall.services.compaction import compact

    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)
    sidecar.unlink()
    lane.append(lane.watched, "compactmissingtoken appended message", uuid="compact-missing")
    asyncio.run(server.index_session_now(lane.watched))
    intents = "SELECT kind, id, op FROM fts_sidecar_pending ORDER BY kind, id"
    before = server._database.call("fixture", lambda conn: conn.execute(intents).fetchall())
    assert before
    assert not sidecar.exists()

    with server.database_maintenance():
        result = compact(server._config)

    assert result.replaced
    assert not sidecar.exists()
    server._keyword_gate.due_at = 0.0
    server._next_fts_repair_at = 0.0
    asyncio.run(server._repair_keyword_batch())

    assert not sidecar.exists()
    assert server._database.call("fixture", lambda conn: conn.execute(intents).fetchall()) == before
    assert _reconciliation(lane)["keyword_publish_error"] is not None
    with server.database_maintenance():
        run_startup_fts_sidecar_sync(server._config)
    assert server._database.call("fixture", lambda conn: conn.execute(intents).fetchall()) == []
    server._database.call("fixture", lambda conn: _assert_sidecar_matches_duckdb(conn, sidecar))
    assert _keyword_hits(sidecar, "compactmissingtoken") != []


def test_req_fts_sidecar_018_held_lock_repair_waits_for_the_gate(
    lane: Lane, recorder: telemetry.Recorder
) -> None:
    from recall.db.queries import enqueue_sidecar_pending

    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)
    ghosts = [f"ghost-{index}" for index in range(300)]
    with closing(open_sidecar(sidecar)) as writer:
        fts_sidecar.upsert_message_fts_batch(
            writer, [(ghost, f"ghost wording {ghost}", "") for ghost in ghosts]
        )
    server._database.call(
        "fixture", lambda conn: enqueue_sidecar_pending(conn, "message", ghosts, "upsert")
    )
    deferrals = _counter(recorder, "keyword_publish_deferrals")
    reader = _native.sqlite_connect(sidecar, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM message_fts_rowid").fetchone()
    try:
        server._keyword_gate.due_at = 0.0
        server._next_fts_repair_at = 0.0
        started = time.monotonic()
        asyncio.run(server._serve_raw_turn())
        asyncio.run(server._repair_keyword_batch())
        first_deferral = time.monotonic()
        asyncio.run(server._serve_raw_turn())
        assert time.monotonic() - first_deferral < 1.0, "host too slow for the gate's first step"
        asyncio.run(server._repair_keyword_batch())
        elapsed = time.monotonic() - started
    finally:
        reader.execute("ROLLBACK")
        reader.close()

    assert _counter(recorder, "keyword_publish_deferrals") == deferrals + 1
    assert elapsed < 1.0 + 0.5
    assert server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone()
    ) == (300,)
    assert len(set(_sidecar_fingerprints(sidecar)[0]) & set(ghosts)) == 300
    assert server._fts_repair_cursor is None
    assert server._next_fts_repair_at == server._keyword_gate.due_at


async def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + HANG_TIMEOUT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, "scenario did not reach its interleaving"
        await asyncio.sleep(0.001)


def test_req_fts_sidecar_018_queued_repair_honours_a_deferral_ahead_of_it(
    lane: Lane, recorder: telemetry.Recorder
) -> None:
    from recall.db.queries import enqueue_sidecar_pending

    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)
    server._database.call(
        "fixture",
        lambda conn: enqueue_sidecar_pending(conn, "message", ["queued-a", "queued-b"], "upsert"),
    )
    deferrals = _counter(recorder, "keyword_publish_deferrals")
    server._keyword_gate.due_at = 0.0
    server._next_fts_repair_at = 0.0
    publishing = threading.Event()
    lock_found_held = threading.Event()
    locked = KeywordIndexFailure("publication deferred", "OperationalError", "database is locked")

    def publication_ahead() -> None:
        publishing.set()
        assert lock_found_held.wait(HANG_TIMEOUT_SECONDS)
        server._record_keyword_publication(
            Publication("deferred", error=locked),
            server._config,
        )

    async def scenario() -> int:
        ahead = asyncio.create_task(
            server._writer_call(publication_ahead, "publication ahead", affects_enrichment=False)
        )
        await _until(publishing.is_set)
        repair = asyncio.create_task(server._repair_keyword_batch())
        await _until(lambda: len(server._database_admission._waiting) == 1)
        lock_found_held.set()
        await ahead
        return await repair

    with _exclusive_lock(sidecar):
        applied = asyncio.run(scenario())

    gate = server._keyword_gate
    assert applied == 0
    assert _counter(recorder, "keyword_publish_deferrals") == deferrals
    assert (gate.step_seconds, gate.error) == (1.0, locked)
    assert server._next_fts_repair_at == gate.due_at
    assert server._fts_repair_cursor is None
    assert server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM fts_sidecar_pending").fetchone()
    ) == (2,)


def test_req_fts_sidecar_018_locked_sidecar_at_startup_defers_the_keyword_sync(
    socket_dir: Path, monkeypatch: pytest.MonkeyPatch, recorder: telemetry.Recorder
) -> None:
    from recall.services.rpc_server import RpcServer

    for key, value in {
        "HOME": str(socket_dir),
        "RECALL_DATA_DIR": "d",
        "RECALL_CONFIG_PATH": str(socket_dir / "config.toml"),
        "RECALL_CONTEXT_MODE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    config = AppConfig.load()
    _start_keyword_index(config)
    sidecar = sidecar_path(config.data_dir)
    sessions = socket_dir / ".codex" / "sessions"
    sessions.mkdir(parents=True)
    turns = RawTurns(
        config, connect(config), sessions / "rollout-keyword.jsonl", CodexParser(roots=(sessions,))
    )
    try:
        with _exclusive_lock(sidecar):
            turns.turn(_transcript(_user("startuplockedtoken committed while the index was held")))
        assert turns.pending() != []
    finally:
        turns.conn.close()
    server = RpcServer(config)
    deferrals = _counter(recorder, "keyword_publish_deferrals")

    async def reconciliation() -> dict[str, Any]:
        return (await server._handle_daemon_status({}, None))["reconciliation"]

    async def scenario() -> None:
        deadline = time.monotonic() + HANG_TIMEOUT_SECONDS
        daemon = asyncio.create_task(server.start(watch=False))
        try:
            with _exclusive_lock(sidecar):
                # The startup sync, then one keyword repair retry, find the lock held.
                while _counter(recorder, "keyword_publish_deferrals") == deferrals:
                    assert not daemon.done(), "daemon exited while the index was held"
                    assert time.monotonic() < deadline, "keyword repair never retried the sync"
                    await asyncio.sleep(0.05)
                held = await reconciliation()
                assert not daemon.done()
                assert held["rpc_ready"] is True
                assert held["keyword_search_ready"] is False
                assert held["keyword_publish_error"] == (
                    "keyword index sync deferred: OperationalError: database is locked"
                )
            while not (released := await reconciliation())["keyword_search_ready"]:
                assert not daemon.done(), "daemon exited after the index was released"
                assert time.monotonic() < deadline, f"keyword search never became ready: {released}"
                await asyncio.sleep(0.05)
            assert released["keyword_publish_error"] is None
            assert _keyword_hits(sidecar, "startuplockedtoken") != []
        finally:
            server.request_shutdown()
            await asyncio.wait_for(daemon, timeout=HANG_TIMEOUT_SECONDS)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("holder_begin", "contended_sql"),
    [("BEGIN IMMEDIATE", "BEGIN IMMEDIATE"), ("BEGIN", "COMMIT")],
    ids=["metadata-begin", "metadata-commit"],
)
def test_req_fts_sidecar_018_startup_metadata_write_survives_released_lock(
    tmp_path: Path, holder_begin: str, contended_sql: str
) -> None:
    path = sidecar_path(tmp_path)
    with closing(open_sidecar(path)) as conn:
        fts_sidecar.set_fts_fields_signature(conn, ("content", "thinking"))
        fts_sidecar.set_rescope_in_progress(conn, ("message",))

    with closing(_native.sqlite_connect(path, isolation_level=None, timeout=0)) as holder:

        def complete_rescope(conn: sqlite3.Connection, existed: bool) -> None:
            assert existed
            holder.execute(holder_begin)
            holder.execute("SELECT value FROM fts_sidecar_meta").fetchall()
            contended_attempts = 0

            def release_on_retry(sql: str) -> None:
                nonlocal contended_attempts
                if sql == contended_sql:
                    contended_attempts += 1
                    if contended_attempts == 2:
                        holder.rollback()

            conn.set_trace_callback(release_on_retry)
            fts_sidecar.complete_rescope(conn, ("content",))
            assert not holder.in_transaction

        fts_sidecar.initialize_sidecar(path, complete_rescope, lock_wait_s=1.0)

    with closing(_native.sqlite_connect(path)) as reader:
        assert fts_sidecar.get_fts_fields_signature(reader) == "content|v3"
        assert fts_sidecar.get_rescope_in_progress(reader) == frozenset()


def test_req_fts_sidecar_018_locked_keyword_read_reports_search_unready(lane: Lane) -> None:
    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)
    lane.append(lane.watched, "readlocktoken indexed before the lock", uuid="read-lock")
    asyncio.run(server.index_session_now(lane.watched))
    search = {"query": "readlocktoken", "mode": "keyword"}
    assert asyncio.run(server._handle_search(search, None)) != []
    assert _reconciliation(lane)["keyword_repair_error"] is None
    ready = _reconciliation(lane)["keyword_search_ready"]

    with _exclusive_lock(sidecar):
        with pytest.raises(
            RpcError, match=r"keyword index read failed: .*database is locked"
        ) as caught:
            asyncio.run(server._handle_search(search, None))
        assert caught.value.code == APP_LOCKED
        assert caught.value.data == {"kind": "keyword_index_locked", "retryable": True}
        assert str(sidecar.resolve()) in caught.value.message
        held = _reconciliation(lane)
        assert held["keyword_search_ready"] is False
        assert str(held["keyword_repair_error"]).startswith("keyword index read failed: ")
        # Nothing was written, so no publication failed.
        assert held["keyword_publish_error"] is None
        server._keyword_read_gate.due_at = 0.0
        assert asyncio.run(server._probe_keyword_read()) is False
        assert _reconciliation(lane)["keyword_search_ready"] is False

    server._keyword_read_gate.due_at = 0.0
    assert asyncio.run(server._probe_keyword_read()) is True
    released = _reconciliation(lane)
    assert (released["keyword_search_ready"], released["keyword_repair_error"]) == (ready, None)
    assert asyncio.run(server._handle_search(search, None)) != []


def test_req_fts_sidecar_018_idle_lock_reports_search_unready(
    socket_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.services.rpc_server import RpcServer

    for key, value in {
        "HOME": str(socket_dir),
        "RECALL_DATA_DIR": "d",
        "RECALL_CONFIG_PATH": str(socket_dir / "config.toml"),
        "RECALL_CONTEXT_MODE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    config = AppConfig.load()
    _start_keyword_index(config)
    server = RpcServer(config)

    async def scenario() -> None:
        daemon = asyncio.create_task(server.start(watch=False))

        async def wait_ready(expected: bool, timeout: float) -> dict[str, Any]:
            deadline = time.monotonic() + timeout
            while True:
                assert not daemon.done(), "daemon exited during the quiet lock scenario"
                started = time.monotonic()
                status = (await server._handle_daemon_status({}, None))["reconciliation"]
                assert time.monotonic() - started < 2.0, "status waited on the keyword lock"
                if status["keyword_search_ready"] is expected:
                    return status
                assert time.monotonic() < deadline, status
                await asyncio.sleep(0.05)

        try:
            await wait_ready(True, 30)
            # No search or publication encounters this lock before the idle probe.
            with _exclusive_lock(sidecar_path(config.data_dir)):
                held = await wait_ready(False, 12)
                assert held["keyword_publish_error"] is None
                assert held["keyword_repair_error"] == (
                    "keyword index read failed: OperationalError: database is locked"
                )
            released = await wait_ready(True, 12)
            assert released["keyword_repair_error"] is None
        finally:
            server.request_shutdown()
            await asyncio.wait_for(daemon, timeout=HANG_TIMEOUT_SECONDS)

    asyncio.run(scenario())


def test_req_fts_sidecar_018_idle_probe_ignores_own_writer_lock(lane: Lane) -> None:
    server = lane.server

    async def scenario() -> None:
        async with server._write_lock:
            with _exclusive_lock(sidecar_path(server._config.data_dir)):
                await server._probe_keyword_read(idle=True)
                status = await server._handle_daemon_status({}, None)
                assert status["reconciliation"]["keyword_repair_error"] is None

    asyncio.run(scenario())


def test_req_fts_sidecar_018_deferred_publication_errors_name_the_keyword_index(
    lane: Lane,
) -> None:
    server = lane.server
    sidecar = sidecar_path(server._config.data_dir)

    with _exclusive_lock(sidecar):
        lane.append(lane.watched, "nametoken appended while locked", uuid="name-lock")
        asyncio.run(server.index_session_now(lane.watched))
        turn_error = _reconciliation(lane)["keyword_publish_error"]
        server._keyword_gate.due_at = 0.0
        server._next_fts_repair_at = 0.0
        asyncio.run(server._repair_keyword_batch())
        repair_error = _reconciliation(lane)["keyword_publish_error"]

    assert turn_error == (
        "keyword index publication deferred: OperationalError: database is locked"
    )
    assert re.fullmatch(
        r"keyword index publication of \d+ pending rows deferred: "
        r"OperationalError: database is locked",
        str(repair_error),
    )
