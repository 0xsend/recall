"""REQ-RECON-008 and REQ-RESIL-021 against real database and worker lifetimes."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import duckdb
import pytest
from lane_harness import build_lane
from recall.core.rpc_types import APP_LOCKED, RpcError
from recall.core.source_path import SourcePath
from recall.services import embed_phase
from recall.services.embed_phase import EmbedPhaseState
from recall.services.rpc_server import EmbedBatchResult, RpcServer
from recall.services.scheduling import demoted_threads
from recall.services.system_state import EmbedPreconditionResult, LoadThreshold


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RpcServer]:
    lane = build_lane(tmp_path, monkeypatch)
    # Model ownership includes idle unloads and subsequent cold loads.
    monkeypatch.setattr(
        "recall.services.embeddings.get_backend",
        lambda config: DeterministicBackend(config.dimensions),
    )
    srv = lane.server
    srv._config = replace(
        srv._config, daemon=replace(srv._config.daemon, embed=True, embed_idle_session=0)
    )
    # The lane fixture is deliberately future-dated; these tests exercise idle enrichment.
    srv._database.call(
        "fixture", lambda conn: conn.execute("UPDATE session_state SET file_mtime = 1").fetchall()
    )
    monkeypatch.setattr(
        "recall.services.system_state.check_power", lambda: EmbedPreconditionResult(ok=True)
    )
    monkeypatch.setattr(
        "recall.services.system_state.check_load", lambda _: EmbedPreconditionResult(ok=True)
    )
    yield srv
    asyncio.run(srv.stop())


def test_aborted_writer_is_rolled_back_before_the_next_job(server: RpcServer) -> None:
    def invalid_write() -> None:
        server._database.call("fixture", lambda conn: conn.execute("BEGIN TRANSACTION").fetchall())
        server._database.call(
            "fixture",
            lambda conn: conn.execute("UPDATE session_state SET file_size = 999999").fetchall(),
        )
        server._database.call(
            "fixture",
            lambda conn: conn.execute("SELECT CAST('invalid-number' AS INTEGER)").fetchall(),
        )

    async def scenario() -> None:
        with pytest.raises(duckdb.ConversionException):
            await server._writer_call(invalid_write, "injected invalid transaction")
        sizes = await server._writer_call(
            lambda: server._database.call(
                "fixture",
                lambda conn: conn.execute("SELECT file_size FROM session_state").fetchall(),
            ),
            "next writer reads committed state",
        )
        assert all(row[0] != 999999 for row in sizes)
        await server._writer_call(
            lambda: server._database.call(
                "fixture",
                lambda conn: conn.execute("UPDATE session_state SET file_size = 17").fetchall(),
            ),
            "next writer commits",
        )
        assert await server._run_readonly(
            lambda conn: conn.execute("SELECT DISTINCT file_size FROM session_state").fetchall()
        ) == [(17,)]

    asyncio.run(scenario())


@pytest.mark.parametrize("resume", [False, True], ids=["busy", "superseded"])
def test_unsuccessful_pause_leaves_no_marker(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    if not resume:
        monkeypatch.setattr("recall.services.rpc_server._PAUSE_WRITER_WAIT_SECONDS", 0.01)

    async def scenario() -> None:
        entered = asyncio.Event()

        async def request_pause() -> dict[str, bool]:
            entered.set()
            return await server._handle_daemon_pause({}, None)

        async with asyncio.timeout(5):
            async with server._write_lock:
                pause = asyncio.create_task(request_pause())
                await entered.wait()
                if resume:
                    assert await server._handle_daemon_resume({}, None) == {"paused": False}
                else:
                    with pytest.raises(RpcError) as busy:
                        await pause
                    assert busy.value.code == APP_LOCKED
                    assert busy.value.data == {
                        "kind": "daemon_busy",
                        "phase": "pause_writer",
                        "retryable": True,
                    }
            if resume:
                with pytest.raises(RpcError) as superseded:
                    await pause
                assert superseded.value.code == APP_LOCKED
                assert superseded.value.data == {
                    "kind": "reconciliation_pause_superseded",
                    "retryable": False,
                }
            status = await server._handle_daemon_status({}, None)
            assert status["reconciliation"]["paused"] is False
            assert await server._handle_daemon_pause({}, None) == {"paused": True}

    asyncio.run(scenario())


def test_writer_wakes_checkpoint_monitor_after_releasing_lock(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.connection import WalCheckpointResult

    checkpoint_started = threading.Event()
    release_checkpoint = threading.Event()
    checkpoint_calls = 0

    def checkpoint(_conn: object, _path: Path) -> WalCheckpointResult:
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        if checkpoint_calls > 1:
            return WalCheckpointResult(False, 0, 0, 0.0)
        checkpoint_started.set()
        assert release_checkpoint.wait(timeout=2)
        return WalCheckpointResult(True, 70 * 1024**2, 0, 0.01)

    monkeypatch.setattr("recall.db.checkpoint_wal_if_due", checkpoint)
    monkeypatch.setattr(
        "recall.db.connection.wal_size_bytes",
        lambda _path: 70 * 1024**2 if checkpoint_calls == 0 else 0,
    )

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        try:
            await server._writer_call(lambda: None, "test write")
            assert await asyncio.to_thread(checkpoint_started.wait, 1)
            queued = asyncio.create_task(server._writer_call(lambda: "next", "queued writer"))
            await asyncio.sleep(0.02)
            assert queued.done() is False
            release_checkpoint.set()
            assert await queued == "next"
            for _ in range(50):
                if server._checkpoint_status["successes"] == 1:
                    break
                await asyncio.sleep(0.01)
            assert server._checkpoint_status == {
                "attempts": 1,
                "successes": 1,
                "running": False,
                "last_started_at": server._checkpoint_status["last_started_at"],
                "last_completed_at": server._checkpoint_status["last_completed_at"],
                "last_duration_seconds": 0.01,
                "last_wal_bytes_before": 70 * 1024**2,
                "last_wal_bytes_after": 0,
                "last_error": None,
            }
        finally:
            server._shutdown_event.set()
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("wal_bytes", "active_allowed"),
    [(70 * 1024**2, True), (200 * 1024**2, False)],
)
def test_checkpoint_contention_throttles_admission_without_connection_recovery(
    server: RpcServer,
    monkeypatch: pytest.MonkeyPatch,
    wal_bytes: int,
    active_allowed: bool,
) -> None:
    from recall.db.connection import WalCheckpointResult

    monkeypatch.setattr("recall.db.connection.wal_size_bytes", lambda _path: wal_bytes)
    monkeypatch.setattr(
        "recall.db.checkpoint_wal_if_due",
        lambda _conn, _path: WalCheckpointResult(True, wal_bytes, wal_bytes, 0.01, contended=True),
    )
    recover = Mock(side_effect=AssertionError("checkpoint contention triggered recovery"))
    monkeypatch.setattr(server, "_recover_shared_conn", recover)
    server._checkpoint_retry_seconds = 10.0

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        try:
            server._checkpoint_wakeup.set()
            async with asyncio.timeout(1):
                while server._checkpoint_status["attempts"] == 0:
                    await asyncio.sleep(0.01)
            assert server._checkpoint_status["successes"] == 0
            assert "deferred" in server._checkpoint_status["last_error"]
            from recall.db.source_files import SourceCatalog

            candidate = server._database.call(
                "fixture",
                lambda conn: SourceCatalog(conn, clock=time.time).status_page(limit=1).rows[0],
            )
            assert (
                server._raw_candidate_admitted(candidate, is_active=True).admitted is active_allowed
            )
            assert not server._raw_candidate_admitted(candidate, is_active=False).admitted
            assert recover.call_count == 0
        finally:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor

    asyncio.run(scenario())


def test_checkpoint_contention_waits_for_reader_drain_after_three_attempts(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.connection import WalCheckpointResult

    wal_bytes = 70 * 1024**2
    calls = 0
    reader_entered = threading.Event()
    reader_release = threading.Event()

    def checkpoint(_conn: object, _path: Path) -> WalCheckpointResult:
        nonlocal calls
        calls += 1
        if calls <= 3:
            return WalCheckpointResult(True, wal_bytes, wal_bytes, 0.001, contended=True)
        return WalCheckpointResult(True, wal_bytes, 0, 0.001)

    def held_read(conn: object) -> None:
        reader_entered.set()
        assert reader_release.wait(5)

    monkeypatch.setattr("recall.db.connection.wal_size_bytes", lambda _path: wal_bytes)
    monkeypatch.setattr("recall.db.checkpoint_wal_if_due", checkpoint)
    server._checkpoint_retry_seconds = 0

    async def scenario() -> None:
        reader = asyncio.create_task(server._run_readonly(held_read))
        monitor = asyncio.create_task(server._checkpoint_monitor())
        try:
            assert await asyncio.to_thread(reader_entered.wait, 1)
            async with asyncio.timeout(1):
                while calls < 3:
                    server._checkpoint_wakeup.set()
                    await asyncio.sleep(0.01)
            server._checkpoint_wakeup.set()
            await asyncio.sleep(0.05)
            assert calls == 3
            assert server._checkpoint_status["successes"] == 0
            reader_release.set()
            async with asyncio.timeout(1):
                while server._checkpoint_status["successes"] == 0:
                    await asyncio.sleep(0.01)
            assert calls == 4
        finally:
            reader_release.set()
            await reader
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor

    asyncio.run(scenario())


def test_checkpoint_monitor_records_failure_and_keeps_retrying(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.connection import WalCheckpointResult

    calls = 0

    def checkpoint(_conn: object, _path: Path) -> WalCheckpointResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise duckdb.IOException("injected checkpoint failure")
        return WalCheckpointResult(True, 70 * 1024**2, 0, 0.02)

    monkeypatch.setattr("recall.db.checkpoint_wal_if_due", checkpoint)
    monkeypatch.setattr("recall.db.connection.wal_size_bytes", lambda _path: 70 * 1024**2)
    server._checkpoint_retry_seconds = 0.1

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        try:
            server._checkpoint_wakeup.set()
            for _ in range(100):
                if server._checkpoint_status["last_error"] is not None:
                    break
                await asyncio.sleep(0.01)
            assert "injected checkpoint failure" in server._checkpoint_status["last_error"]
            await server._writer_call(lambda: None, "wake during cooldown")
            await asyncio.sleep(0.03)
            assert calls == 1
            for _ in range(100):
                if server._checkpoint_status["successes"] == 1:
                    break
                await asyncio.sleep(0.01)
            assert server._checkpoint_status["attempts"] == 2
            assert server._checkpoint_status["last_error"] is None
        finally:
            server._shutdown_event.set()
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor

    asyncio.run(scenario())


def test_checkpoint_monitor_clears_running_when_locked_recheck_is_noop(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.connection import WalCheckpointResult

    monkeypatch.setattr("recall.db.connection.wal_size_bytes", lambda _path: 70 * 1024**2)
    rechecked = threading.Event()

    def checkpoint(_conn: object, _path: Path) -> WalCheckpointResult:
        rechecked.set()
        return WalCheckpointResult(False, 0, 0, 0.0)

    monkeypatch.setattr("recall.db.checkpoint_wal_if_due", checkpoint)

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        server._checkpoint_wakeup.set()
        assert await asyncio.to_thread(rechecked.wait, 1)
        await asyncio.sleep(0.02)
        assert server._checkpoint_status["running"] is False
        assert server._checkpoint_status["attempts"] == 0
        assert monitor.done() is False
        server._shutdown_event.set()
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor

    asyncio.run(scenario())


def test_checkpoint_monitor_records_wal_stat_failure_and_survives(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(_path: Path) -> int:
        raise OSError("injected WAL stat failure")

    monkeypatch.setattr("recall.db.connection.wal_size_bytes", unreadable)
    server._checkpoint_retry_seconds = 10.0

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        server._checkpoint_wakeup.set()
        for _ in range(100):
            if server._checkpoint_status["last_error"] is not None or monitor.done():
                break
            await asyncio.sleep(0.01)
        assert "injected WAL stat failure" in server._checkpoint_status["last_error"]
        assert server._checkpoint_status["attempts"] == 1
        assert server._checkpoint_status["running"] is False
        assert monitor.done() is False
        server._shutdown_event.set()
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_final_stat", [False, True])
def test_checkpoint_monitor_cancellation_waits_for_inflight_turn(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, fail_final_stat: bool
) -> None:
    from recall.db.connection import WalCheckpointResult

    started = threading.Event()
    release = threading.Event()

    def checkpoint(_conn: object, _path: Path) -> WalCheckpointResult:
        started.set()
        assert release.wait(timeout=2)
        return WalCheckpointResult(True, 70 * 1024**2, 0, 0.01)

    def wal_size(_path: Path) -> int:
        if fail_final_stat and started.is_set():
            raise PermissionError("WAL unavailable after cancellation")
        return 70 * 1024**2

    monkeypatch.setattr("recall.db.checkpoint_wal_if_due", checkpoint)
    monkeypatch.setattr("recall.db.connection.wal_size_bytes", wal_size)

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        server._checkpoint_wakeup.set()
        assert await asyncio.to_thread(started.wait, 1)
        monitor.cancel()
        queued = asyncio.create_task(server._writer_call(lambda: "available", "queued writer"))
        await asyncio.sleep(0.02)
        assert monitor.done() is False
        assert queued.done() is False
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await monitor
        assert await queued == "available"
        assert await server._writer_call(lambda: "reused", "lock reuse") == "reused"
        assert server._checkpoint_status["running"] is False

    asyncio.run(scenario())


def test_checkpoint_monitor_runs_while_paused_and_preserves_real_wal_rows(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.connection import checkpoint_wal_if_due, wal_size_bytes
    from recall.services.coordinator import set_paused

    db_path = server._config.db_path
    monkeypatch.setattr("recall.db.connection.WAL_CHECKPOINT_HIGH_WATER_BYTES", 1)
    monkeypatch.setattr(
        "recall.db.checkpoint_wal_if_due",
        lambda conn, path: checkpoint_wal_if_due(conn, path, high_water_bytes=1),
    )
    assert set_paused(server._config, True) is True

    async def scenario() -> None:
        monitor = asyncio.create_task(server._checkpoint_monitor())
        try:
            await server._writer_call(
                lambda: server._database.call(
                    "fixture",
                    lambda conn: conn.execute(
                        "CREATE TABLE checkpoint_probe AS SELECT range AS id FROM range(10000)"
                    ).fetchall(),
                ),
                "real WAL write",
            )
            for _ in range(200):
                if server._checkpoint_status["successes"] == 1:
                    break
                await asyncio.sleep(0.01)
            assert server._checkpoint_status["successes"] == 1
            assert server._checkpoint_status["last_wal_bytes_before"] > 0
            assert server._checkpoint_status["last_wal_bytes_after"] == wal_size_bytes(db_path)
            assert wal_size_bytes(db_path) == 0
            assert await server._run_readonly(
                lambda conn: conn.execute("SELECT COUNT(*) FROM checkpoint_probe").fetchone()
            ) == (10000,)
        finally:
            server._shutdown_event.set()
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor

    asyncio.run(scenario())


class DeterministicBackend:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.model_id = "lifecycle-verifier"
        self.query_prefix = ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.25] * self.dimensions for _ in texts]


@pytest.mark.parametrize("on_ac", [True, False])
def test_detached_enrichment_respects_load_and_recovers(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, on_ac: bool
) -> None:
    state = EmbedPhaseState(_config=server._config)
    state.backend = DeterministicBackend(server._config.embedding.dimensions)
    server._embed_state = state
    monkeypatch.setattr(
        "recall.services.system_state.check_power",
        lambda: EmbedPreconditionResult(ok=on_ac, reason="battery" if not on_ac else ""),
    )
    thresholds: list[LoadThreshold] = []

    def busy(threshold: LoadThreshold) -> EmbedPreconditionResult:
        thresholds.append(threshold)
        return EmbedPreconditionResult(ok=False, reason="injected load above threshold")

    monkeypatch.setattr("recall.services.system_state.check_load", busy)

    async def scenario() -> None:
        assert (await server._run_embed_batch(server._config, state)).drained == -1
        status = await server._handle_daemon_status({}, None)
        assert "injected load" in status["reconciliation"]["enrichment_deferred"]
        assert status["reconciliation"]["enrichment_error"] is None
        assert server._database.call(
            "fixture",
            lambda conn: conn.execute("SELECT COUNT(*) FROM message_embeddings").fetchone(),
        ) == (0,)
        await server._writer_call(
            lambda: server._database.call(
                "fixture",
                lambda conn: conn.execute("UPDATE session_state SET file_size = 31").fetchall(),
            ),
            "raw write while enrichment deferred",
        )
        monkeypatch.setattr(
            "recall.services.system_state.check_load", lambda _: EmbedPreconditionResult(ok=True)
        )
        assert (await server._run_embed_batch(server._config, state)).drained > 0
        status = await server._handle_daemon_status({}, None)
        assert status["reconciliation"]["enrichment_deferred"] is None

    asyncio.run(scenario())
    daemon = server._config.daemon
    # The ceiling the power state put in force, and the words the deferral
    # reason uses to name it (REQ-ADAPT-006).
    assert [threshold.fraction for threshold in thresholds] == [
        daemon.load_threshold if on_ac else daemon.battery_threshold
    ]
    assert [threshold.name for threshold in thresholds] == [
        "load threshold" if on_ac else "battery threshold"
    ]


def test_enrichment_inference_runs_on_a_demoted_thread_and_writer_work_does_not(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    inference_threads: set[str] = set()

    class RecordingBackend(DeterministicBackend):
        def embed(self, texts: list[str]) -> list[list[float]]:
            inference_threads.add(threading.current_thread().name)
            return super().embed(texts)

    state = EmbedPhaseState(_config=server._config)
    state.backend = RecordingBackend(server._config.embedding.dimensions)
    monkeypatch.setattr(
        "recall.services.system_state.check_load", lambda _: EmbedPreconditionResult(ok=True)
    )

    async def scenario() -> str:
        assert (await server._run_embed_batch(server._config, state)).drained > 0
        return await server._writer_call(lambda: threading.current_thread().name, "thread probe")

    writer_thread = asyncio.run(scenario())

    demoted = demoted_threads()
    assert inference_threads
    assert inference_threads <= demoted.keys()
    assert writer_thread not in demoted
    expected = "applied" if sys.platform == "darwin" else "unsupported"
    assert {demoted[name] for name in inference_threads} == {expected}


def test_pending_selection_materializes_only_the_requested_session_bound(server: RpcServer) -> None:

    def select(conn):
        class BoundedResult:
            def execute(self, *args, **kwargs):
                conn.execute(*args, **kwargs)
                return self

            def fetchone(self):
                return conn.fetchone()

            def fetchall(self):
                rows = conn.fetchall()
                assert len(rows) <= 1, "pending discovery materialized the entire session roster"
                return rows

        return embed_phase.find_pending_embeds(cast(Any, BoundedResult()), 0, max_sessions=1)

    pending = server._database.call("fixture", select)
    assert len(pending.session_ids) == 1
    assert pending.message_count == server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM messages").fetchall()[0][0]
    )
    assert pending.tool_call_count == server._database.call(
        "fixture", lambda conn: conn.execute("SELECT COUNT(*) FROM tool_calls").fetchall()[0][0]
    )


def test_detached_enrichment_counts_drain_and_backs_off_stalled_publication(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RecordingBackend(DeterministicBackend):
        calls = 0

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return super().embed(texts)

    state = EmbedPhaseState(_config=server._config)
    backend = RecordingBackend(server._config.embedding.dimensions)
    state.backend = backend
    # An acknowledged but lost vector write must not manufacture progress or spin models.
    from recall.services import indexer

    original = indexer._insert_session_embeddings
    monkeypatch.setattr(indexer, "_insert_session_embeddings", lambda *_args, **_kwargs: None)

    async def scenario() -> None:
        assert (await server._run_embed_batch(server._config, state)).drained == 0
        assert state.last_batch_size == 0
        calls = backend.calls
        assert calls > 0
        assert (await server._run_embed_batch(server._config, state)).drained == 0
        assert backend.calls == calls
        assert state.last_pending is not None and state.stalled_for(state.last_pending) > 0
        monkeypatch.setattr(indexer, "_insert_session_embeddings", original)
        state.stalled_until = time.monotonic() - 1
        before = server._database.call(
            "fixture", lambda conn: embed_phase.find_pending_embeds(conn, 0).total
        )
        drained = (await server._run_embed_batch(server._config, state)).drained
        after = server._database.call(
            "fixture", lambda conn: embed_phase.find_pending_embeds(conn, 0).total
        )
        assert drained == before - after > 0
        assert state.stalled_pending_signature is None

    asyncio.run(scenario())


def test_concurrent_batches_share_model_ownership_without_duplicate_work(
    server: RpcServer,
) -> None:
    # These transcripts share example commands. Give each document distinct
    # model input so repeated text from different sessions is not a false duplicate.
    server._database.call(
        "fixture",
        lambda conn: conn.execute(
            "UPDATE message_state SET content = "
            "message_id || ':' || content WHERE content IS NOT NULL"
        ).fetchall(),
    )
    server._database.call(
        "fixture",
        lambda conn: conn.execute(
            "UPDATE tool_calls SET bash_command = id || ':' || bash_command "
            "WHERE bash_command IS NOT NULL"
        ).fetchall(),
    )
    entered, release = threading.Event(), threading.Event()

    class RecordingBackend(DeterministicBackend):
        batches: list[tuple[str, ...]]

        def __init__(self, dimensions: int) -> None:
            super().__init__(dimensions)
            self.batches = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.batches.append(tuple(texts))
            entered.set()
            assert release.wait(3)
            return super().embed(texts)

    state = EmbedPhaseState(_config=server._config)
    backend = RecordingBackend(server._config.embedding.dimensions)
    state.backend = backend

    async def scenario() -> None:
        first = asyncio.create_task(server._run_embed_batch(server._config, state))
        assert await asyncio.to_thread(entered.wait, 2)
        second = asyncio.create_task(server._run_embed_batch(server._config, state))
        try:
            await server._writer_call(
                lambda: server._database.call(
                    "fixture",
                    lambda conn: conn.execute("UPDATE session_state SET file_size = 47").fetchall(),
                ),
                "raw writer during competing enrichment requests",
            )
        finally:
            release.set()
            results = await asyncio.gather(first, second)
        assert all(result.drained > 0 for result in results)
        assert len(backend.batches) == len(set(backend.batches)), "same inputs generated twice"
        assert (
            server._database.call(
                "fixture", lambda conn: embed_phase.find_pending_embeds(conn, 0).total
            )
            == 0
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["snapshot", "generation", "commit"])
def test_cancellation_waits_for_active_work_and_keeps_writer_ownership(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    state = EmbedPhaseState(_config=server._config)
    state.backend = DeterministicBackend(server._config.embedding.dimensions)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    function_name = {
        "snapshot": "prepare_embed_cycle_on",
        "generation": "generate_prepared_embed_cycle_on",
        "commit": "commit_prepared_embed_cycle_on",
    }[stage]
    original = getattr(embed_phase, function_name)

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5), "verifier did not release active work"
        try:
            return original(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(embed_phase, function_name, blocked)

    async def scenario() -> None:
        task = asyncio.create_task(server._run_embed_batch(server._config, state))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            assert server._write_lock.locked() is (stage != "generation")
            if stage == "generation":
                # Raw writer can commit while the model is blocked.
                await server._writer_call(
                    lambda: server._database.call(
                        "fixture",
                        lambda conn: conn.execute(
                            "UPDATE session_state SET file_size = 23"
                        ).fetchall(),
                    ),
                    "raw progress during model work",
                )
                assert await server._run_readonly(
                    lambda conn: conn.execute(
                        "SELECT DISTINCT file_size FROM session_state"
                    ).fetchall()
                ) == [(23,)]
            task.cancel()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=0.02)
            assert server._write_lock.locked() is (stage != "generation")
        finally:
            release.set()
            with suppress(asyncio.CancelledError):
                await task
        assert finished.is_set()
        assert not server._write_lock.locked()
        assert server._database.call(
            "fixture", lambda conn: conn.execute("SELECT 1").fetchone()
        ) == (1,)
        if stage != "commit":
            assert server._database.call(
                "fixture",
                lambda conn: conn.execute("SELECT COUNT(*) FROM message_embeddings").fetchone(),
            ) == (0,)

    asyncio.run(scenario())


def test_backend_failure_is_visible_and_a_later_batch_recovers(server: RpcServer) -> None:
    class FailingBackend(DeterministicBackend):
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("injected unavailable backend")

    state = EmbedPhaseState(_config=server._config)
    state.backend = FailingBackend(server._config.embedding.dimensions)
    server._embed_state = state

    async def scenario() -> None:
        assert (await server._run_embed_batch(server._config, state)).drained == -1
        status = await server._handle_daemon_status({}, None)
        assert "injected unavailable backend" in status["reconciliation"]["enrichment_error"]
        assert status["reconciliation"]["enrichment_ready"] is False
        assert server._database.call(
            "fixture",
            lambda conn: conn.execute("SELECT COUNT(*) FROM message_embeddings").fetchone(),
        ) == (0,)
        state.backend = DeterministicBackend(server._config.embedding.dimensions)
        assert (await server._run_embed_batch(server._config, state)).drained > 0
        status = await server._handle_daemon_status({}, None)
        assert status["reconciliation"]["enrichment_error"] is None
        assert state.last_batch_size > 0
        assert (
            server._database.call(
                "fixture",
                lambda conn: conn.execute("SELECT COUNT(*) FROM message_embeddings").fetchall()[0][
                    0
                ],
            )
            > 0
        )

    asyncio.run(scenario())


def test_enrichment_is_not_ready_while_a_session_waits_out_the_idle_hold(
    server: RpcServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop's cached count is eligible-only, so it reads 0 while a fresh
    session sits inside `embed_idle_session`; readiness must not (REQ-ADAPT-022)."""
    monkeypatch.setattr(
        "recall.services.embeddings.get_backend",
        lambda config: DeterministicBackend(config.dimensions),
    )
    idle = 600
    server._config = replace(
        server._config, daemon=replace(server._config.daemon, embed_idle_session=idle)
    )
    state = EmbedPhaseState(_config=server._config)
    state.backend = DeterministicBackend(server._config.embedding.dimensions)
    server._embed_state = state

    async def age_sessions(seconds_since_write: float) -> None:
        mtime = time.time() - seconds_since_write
        await server._writer_call(
            lambda: server._database.call(
                "fixture",
                lambda conn: conn.execute(
                    "UPDATE session_state SET file_mtime = ?", [mtime]
                ).fetchall(),
            ),
            "set session age",
        )

    async def scenario() -> None:
        # Enrichment is drained only once raw indexing is (REQ-DAEMON-079).
        await complete_one_inventory_walk(server)
        await age_sessions(0)
        assert (await server._run_embed_batch(server._config, state)).drained == 0
        held = await server._handle_daemon_status({}, None)
        assert held["embed_pending"] == 0
        assert held["embed_pending_eligible"] == 0
        assert held["embed_pending_held"] > 0
        assert held["reconciliation"]["enrichment_ready"] is False

        await age_sessions(idle + 1)
        eligible = await server._handle_daemon_status({}, None)
        assert eligible["embed_pending_eligible"] == held["embed_pending_held"]
        assert eligible["embed_pending_held"] == 0
        assert eligible["reconciliation"]["enrichment_ready"] is False

        for _ in range(16):
            if (await server._run_embed_batch(server._config, state)).drained == 0:
                break
        drained = await server._handle_daemon_status({}, None)
        assert drained["embed_pending"] == 0
        assert (drained["embed_pending_eligible"], drained["embed_pending_held"]) == (0, 0)
        assert drained["embed_pending_measured_at"] >= eligible["embed_pending_measured_at"]
        assert drained["reconciliation"]["enrichment_ready"] is True

    asyncio.run(scenario())


def test_enrichment_is_ready_with_embedding_disabled_whatever_is_unembedded(
    server: RpcServer,
) -> None:
    """Work that will never be embedded is nothing to wait for (REQ-ADAPT-022)."""
    server._config = replace(server._config, daemon=replace(server._config.daemon, embed=False))

    status = asyncio.run(server._handle_daemon_status({}, None))

    assert status["embed_pending_eligible"] + status["embed_pending_held"] > 0
    assert status["reconciliation"]["enrichment_ready"] is True


def test_req_adapt_022_enrichment_waits_for_semantic_repair(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.semantic_repair import advance_semantic_audit

    monkeypatch.setattr(
        "recall.services.embeddings.get_backend",
        lambda config: DeterministicBackend(config.dimensions),
    )
    state = EmbedPhaseState(_config=server._config)
    server._embed_state = state

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        # Drain ordinary work before placing a companion that legacy writers left.
        await server._writer_call(
            lambda: server._database.call(
                "fixture:age",
                lambda conn: conn.execute("UPDATE session_state SET file_mtime = 1").fetchall(),
            ),
            "age sessions",
        )
        for _ in range(16):
            if (await server._run_embed_batch(server._config, state)).drained == 0:
                break

        def plant(conn: duckdb.DuckDBPyConnection) -> None:
            conn.execute(
                """UPDATE message_embeddings SET content_embedding = NULL WHERE message_id = (
                    SELECT message_id FROM message_embeddings
                    WHERE content_embedding IS NOT NULL ORDER BY message_id LIMIT 1
                )"""
            )
            conn.execute("UPDATE runtime_state SET semantic_audit_version = 0")

        await server._writer_call(
            lambda: server._database.call("fixture:gap", plant), "plant legacy gap"
        )
        auditing = await server._handle_daemon_status({}, None)
        assert (auditing["embed_pending_eligible"], auditing["embed_pending_held"]) == (0, 0)
        assert auditing["reconciliation"]["semantic_repair"]["state"] == "auditing"
        assert auditing["reconciliation"]["enrichment_ready"] is False

        def advance(lease) -> None:
            assert advance_semantic_audit(lease)
            assert not advance_semantic_audit(lease)

        await server._writer_call(
            lambda: server._database.run("fixture:advance", advance), "complete legacy audit"
        )
        repairing = await server._handle_daemon_status({}, None)
        assert repairing["reconciliation"]["semantic_repair"]["state"] == "repairing"
        assert repairing["reconciliation"]["semantic_repair"]["queued"] == 1
        assert repairing["reconciliation"]["enrichment_ready"] is False

        assert (await server._run_embed_batch(server._config, state)).repaired == 1
        complete = await server._handle_daemon_status({}, None)
        assert complete["reconciliation"]["semantic_repair"]["state"] == "complete"
        assert complete["reconciliation"]["enrichment_ready"] is True

    asyncio.run(scenario())


def test_acknowledged_pause_keeps_a_generated_semantic_repair_queued(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.semantic_repair import insert_message_embeddings
    from recall.services import embeddings

    generate = embeddings.generate_semantic_repairs
    generated = threading.Event()
    publish = threading.Event()

    def held_generation(*args):
        result = generate(*args)
        generated.set()
        assert publish.wait(10), "repair generation was not released"
        return result

    monkeypatch.setattr(embeddings, "generate_semantic_repairs", held_generation)
    monkeypatch.setattr(
        embeddings, "get_backend", lambda config: DeterministicBackend(config.dimensions)
    )
    state = EmbedPhaseState(_config=server._config)

    @server._database.leased_unit("seed repair")
    def seed(lease):
        row = lease.call(
            "target",
            lambda conn: conn.execute(
                "SELECT message_id FROM message_state WHERE content <> '' LIMIT 1"
            ).fetchone(),
        )
        assert row is not None
        with lease.transaction("seed gap") as tx:
            insert_message_embeddings(tx, [(row[0], None, None)])
        return row[0]

    async def scenario() -> None:
        target = await server._writer_call(seed, "seed repair")
        cycle = asyncio.create_task(server._run_embed_batch(server._config, state))
        pause_waiting = asyncio.Event()

        async def pause():
            pause_waiting.set()
            return await server._handle_daemon_pause({}, None)

        try:
            assert await asyncio.to_thread(generated.wait, 5)
            async with server._write_lock:
                pause_requested = asyncio.create_task(pause())
                await pause_waiting.wait()
                publish.set()
                await wait_until(lambda: state.stage == "semantic-repair-commit")
                assert not pause_requested.done()
            assert await pause_requested == {"paused": True}
            assert (await cycle).repaired == 0
            gap = await server._run_readonly(
                lambda conn: conn.execute(
                    """SELECT e.content_embedding IS NULL, q.excluded_reason
                       FROM message_embeddings e
                       JOIN semantic_repair_queue q ON q.target_id=e.message_id
                       WHERE e.message_id=? AND q.kind='message'""",
                    [target],
                ).fetchone()
            )
            assert gap == (True, None)
        finally:
            publish.set()
            await asyncio.gather(cycle, return_exceptions=True)

    asyncio.run(scenario())


def test_repair_failure_backs_off_while_ordinary_embedding_continues(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.semantic_repair import insert_message_embeddings
    from recall.services import embeddings

    generate = embeddings.generate_semantic_repairs
    failed_attempts = 0
    fail = True

    def generate_repair(*args):
        nonlocal failed_attempts
        if fail:
            failed_attempts += 1
            raise RuntimeError("injected repair input failure")
        return generate(*args)

    monkeypatch.setattr(embeddings, "generate_semantic_repairs", generate_repair)
    state = EmbedPhaseState(_config=server._config)
    server._embed_state = state

    @server._database.leased_unit("seed repair")
    def seed(lease):
        target = lease.call(
            "target",
            lambda conn: conn.execute(
                "SELECT message_id FROM message_state WHERE content <> '' LIMIT 1"
            ).fetchone(),
        )
        assert target is not None
        with lease.transaction("seed gap") as tx:
            insert_message_embeddings(tx, [(target[0], None, None)])

    async def scenario() -> None:
        nonlocal fail
        await server._writer_call(seed, "seed repair")
        assert (await server._run_embed_batch(server._config, state)).drained > 0
        await server._run_embed_batch(server._config, state)
        assert failed_attempts == 1
        reconciliation = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert reconciliation["semantic_repair"]["queued"] == 1
        assert reconciliation["enrichment_ready"] is False
        assert "injected repair input failure" in reconciliation["enrichment_error"]

        fail = False
        state.semantic_repair_retry_at = 0.0
        writer_call = server._enrichment_writer_call

        async def pause_before_selection(work, label, *, affects_enrichment=True):
            if label == "semantic repair snapshot":
                await server._handle_daemon_pause({}, None)
            return await writer_call(work, label, affects_enrichment=affects_enrichment)

        with monkeypatch.context() as race:
            race.setattr(server, "_enrichment_writer_call", pause_before_selection)
            assert (await server._run_embed_batch(server._config, state)).repaired == 0
        paused = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert paused["paused"] is True
        assert paused["enrichment_error"] == reconciliation["enrichment_error"]
        await server._handle_daemon_resume({}, None)

        assert (await server._run_embed_batch(server._config, state)).repaired == 1
        reconciliation = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert reconciliation["semantic_repair"]["queued"] == 0
        assert reconciliation["enrichment_error"] is None

    asyncio.run(scenario())


async def complete_one_inventory_walk(server: RpcServer) -> None:
    task = asyncio.create_task(server._run_inventory_loop())
    try:
        await wait_until(lambda: server._inventory_complete)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize(
    "change", ["unchanged", "delete", "replace", "move", "detach", "reconfigure"]
)
def test_inventory_proves_present_membership_without_a_second_file_stat_pass(
    server: RpcServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from recall.core.config import SourceConfig
    from recall.core.types import Source

    root = tmp_path / "membership"
    root.mkdir()
    target = tmp_path / "linked"
    target.mkdir()
    path = target / "history.jsonl"
    path.write_text("{}\n")
    entrance = root / "delegated"
    entrance.symlink_to(target, target_is_directory=True)
    server._config = replace(
        server._config,
        sources={
            source.value: SourceConfig(roots=(root,) if source is Source.CLAUDE_CODE else ())
            for source in Source
        },
    )
    lstat = os.lstat
    reads = []

    def count(path, *args, **kwargs):
        if str(path).endswith("history.jsonl"):
            reads.append(str(path))
        return lstat(path, *args, **kwargs)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        if change == "delete":
            path.unlink()
        elif change == "replace":
            path.unlink()
            (target / "replacement.jsonl").write_text("{}\n")
        elif change == "move":
            path.rename(target / "moved.jsonl")
        elif change == "detach":
            entrance.unlink()
        elif change == "reconfigure":
            server._config = replace(
                server._config, sources={source.value: SourceConfig(roots=()) for source in Source}
            )
        server._inventory_complete = False
        monkeypatch.setattr(os, "lstat", count)
        await complete_one_inventory_walk(server)
        assert server._inventory_error is None
        missing = await server._run_readonly(
            lambda conn: conn.execute(
                "SELECT missing FROM source_files WHERE source = 'claude_code' AND source_path = ?",
                [str(path)],
            ).fetchone()
        )
        assert missing == (change != "unchanged",)
        if change == "unchanged":
            assert reads == []

    asyncio.run(scenario())


async def wait_until(predicate, *, timeout: float = 5) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


def test_inventory_recovers_an_aborted_write_and_finishes_its_scan(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.services import coordinator

    server._config = replace(server._config, daemon=replace(server._config.daemon, interval=1))
    original = coordinator.persist_prepared_inventory
    injected = False

    def invalid_first_batch(*args, **kwargs):
        nonlocal injected
        if not injected:
            injected = True
            conn = kwargs["conn"]
            conn.execute("BEGIN TRANSACTION")
            conn.execute("SELECT CAST('invalid-inventory' AS INTEGER)")
        return original(*args, **kwargs)

    monkeypatch.setattr(coordinator, "persist_prepared_inventory", invalid_first_batch)

    async def scenario() -> None:
        task = asyncio.create_task(server._run_inventory_loop())
        try:
            await wait_until(lambda: server._inventory_complete)
            assert injected
            assert server._inventory_error is None
            rows = await server._run_readonly(
                lambda conn: conn.execute(
                    "SELECT discovered_count, scan_complete FROM reconciliation_roots "
                    "WHERE source = 'claude_code'"
                ).fetchall()
            )
            assert rows == [(2, True)]
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_inventory_catalogues_an_old_import_on_its_next_walk(server: RpcServer) -> None:
    """REQ-RECON-002: only the walk finds an old-mtime import in a directory nothing
    watches, including when every other source under the root is unchanged."""
    import os

    from recall.db.source_files import SourceCatalog

    server._config = replace(server._config, daemon=replace(server._config.daemon, interval=1))
    imported = Path.home() / ".claude" / "projects" / "imported" / "old-session.jsonl"

    def catalogued(conn: duckdb.DuckDBPyConnection) -> bool:
        catalog = SourceCatalog(conn, clock=time.time)
        return catalog.get("claude_code", str(imported.resolve())) is not None

    async def scenario() -> None:
        task = asyncio.create_task(server._run_inventory_loop())
        try:
            await wait_until(lambda: server._inventory_complete)
            imported.parent.mkdir(parents=True)
            imported.write_text("{}\n", encoding="utf-8")
            os.utime(imported, (1, 1))
            async with asyncio.timeout(10):
                while not await server._run_readonly(catalogued):
                    await asyncio.sleep(0.05)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_inventory_finds_an_append_and_a_delete_that_no_event_reported(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-RECON-002: with no watcher at all, only the inventory can notice either."""
    from recall.db.source_files import SourceCatalog, SourceFile
    from recall.services import coordinator

    server._config = replace(server._config, daemon=replace(server._config.daemon, interval=1))
    project = Path.home() / ".claude" / "projects" / "quiet"
    project.mkdir(parents=True)
    appended, deleted = project / "appended.jsonl", project / "deleted.jsonl"
    for path in (appended, deleted):
        path.write_text("{}\n", encoding="utf-8")
        os.utime(path, (1, 1))
    walked: list[object] = []
    prepare = coordinator.prepare_raw_cycle

    def counted(*args, **kwargs):
        walked.append(kwargs["source"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(coordinator, "prepare_raw_cycle", counted)

    async def catalogued(path: Path, condition: Callable[[SourceFile], bool]) -> None:
        source_path = str(path.resolve())
        async with asyncio.timeout(10):
            while True:
                row = await server._run_readonly(
                    lambda conn: SourceCatalog(conn, clock=time.time).get(
                        "claude_code", source_path
                    )
                )
                if row is not None and condition(row):
                    return
                await asyncio.sleep(0.05)

    async def scenario() -> None:
        task = asyncio.create_task(server._run_inventory_loop())
        try:
            await wait_until(lambda: server._inventory_complete)
            walks = len(walked)
            with appended.open("a", encoding="utf-8") as transcript:
                transcript.write("{}\n")
            os.utime(appended, (1, 1))
            size = appended.stat().st_size
            await catalogued(
                appended, lambda row: row.signature is not None and row.signature.size == size
            )
            assert len(walked) == walks, "an append must not cost a walk"
            deleted.unlink()
            await catalogued(deleted, lambda row: row.missing)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_paused_keyword_repair_does_not_keep_the_poll_loop_awake(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = 0
    repair = server._repair_keyword_batch

    async def counted() -> int:
        nonlocal turns
        turns += 1
        return await repair()

    monkeypatch.setattr(server, "_repair_keyword_batch", counted)
    monkeypatch.setattr("recall.services.coordinator.is_paused", lambda _config: True)

    async def scenario() -> None:
        task = asyncio.create_task(server._run_reconciliation_poll_loop())
        try:
            await wait_until(lambda: server._inventory_complete and turns > 0)
            settled = turns
            await asyncio.sleep(0.5)
            assert turns - settled <= 2
        finally:
            server._shutdown_event.set()
            await task

    asyncio.run(scenario())


def test_watch_commit_updates_durable_runtime_metrics(server: RpcServer) -> None:
    import json

    from recall.services.daemon import run_startup_fts_sidecar_sync_on
    from recall.services.watcher import get_live_snapshot

    server._runtime_watch = True
    server._config = replace(
        server._config, daemon=replace(server._config.daemon, embed=False, debounce=0)
    )
    keyword_sync = server._database.run(
        "fixture:startup_keyword_sync",
        lambda lease: run_startup_fts_sidecar_sync_on(lease, server._config),
    )
    server._record_keyword_sync(keyword_sync, server._config)
    path = Path.home() / ".codex/sessions/rollout-metrics.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"type": "session_meta", "payload": {"id": "watch-metrics"}})
        + "\n"
        + json.dumps(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "watch runtime metrics"}],
                },
            }
        )
        + "\n"
    )

    async def scenario() -> None:
        runtime = await server._construct_watch_runtime()
        drain = server._start_watch_mode(runtime)
        raw = None
        try:
            await wait_until(lambda: str(path) in get_live_snapshot().live_session_paths)
            with server._session_indexed.subscribe(str(path)) as sub:
                runtime.queue.mark(str(path), now=0)
                raw = asyncio.create_task(server._run_reconciliation_poll_loop())
                event = await sub.wait(timeout=5)
                assert event is not None
                assert event.high_water_idx == 0
            status = await server._handle_daemon_status({}, None)
            assert status["watch_total_indexed"] >= 1
            assert status["runtime_status"]["last_run_kind"] == "daemon-watch"
            assert status["runtime_status"]["last_index_summary"]["indexed"] == 1
            assert status["runtime_status"]["last_index_summary"]["failed"] == 0
            assert status["runtime_status"]["last_successful_at"] is not None
        finally:
            if raw is not None:
                raw.cancel()
                with suppress(asyncio.CancelledError):
                    await raw
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain
            await server._stop_watch_mode(runtime)

    asyncio.run(scenario())


def test_watch_fts_rebuild_recovers_and_searches_committed_content(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recall.db
    from recall.core.config import FtsConfig

    server._config = replace(
        server._config,
        fts=FtsConfig(backend="duckdb", fields=("content",)),
        daemon=replace(server._config.daemon, embed=False, fts_debounce=0),
    )
    server._database.call(
        "fixture",
        lambda conn: conn.execute("UPDATE message_state SET content = 'recoverytoken' ").fetchall(),
    )
    original = recall.db.create_fts_indexes
    injected, rebuilt = threading.Event(), threading.Event()

    def fail_first(conn, config, *, observer):
        if not injected.is_set():
            injected.set()
            conn.execute("BEGIN TRANSACTION")
            conn.execute("SELECT CAST('broken-fts' AS INTEGER)")
        original(conn, config, observer=observer)
        rebuilt.set()

    monkeypatch.setattr(recall.db, "create_fts_indexes", fail_first)

    async def scenario() -> None:
        runtime = await server._construct_watch_runtime()
        drain = server._start_watch_mode(runtime)
        server._keyword_dirty = True
        raw = asyncio.create_task(server._run_reconciliation_poll_loop())
        try:
            assert await asyncio.to_thread(rebuilt.wait, 5)
            rows = await server._run_readonly(
                lambda conn: conn.execute(
                    "SELECT COUNT(*) FROM message_state WHERE "
                    "fts_main_message_state.match_bm25(message_id, 'recoverytoken', "
                    "fields := 'fts_content') IS NOT NULL"
                ).fetchone()
            )
            assert rows == (6,)
            assert injected.is_set()
        finally:
            raw.cancel()
            with suppress(asyncio.CancelledError):
                await raw
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain
            await server._stop_watch_mode(runtime)

    asyncio.run(scenario())


def test_watch_keyword_repair_keeps_oom_backoff_until_a_successful_retry(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recall.db as db
    from recall.services.watcher import build_live_watch_runtime

    server._config = replace(server._config, fts=replace(server._config.fts, backend="duckdb"))
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    server._keyword_dirty = True
    create_fts_indexes = db.create_fts_indexes

    def oom(*args, **kwargs):
        raise db.FtsRebuildOutOfMemoryError("keyword memory exhausted")

    monkeypatch.setattr(db, "create_fts_indexes", oom)

    async def scenario() -> None:
        with pytest.raises(db.FtsRebuildOutOfMemoryError, match="keyword memory exhausted"):
            await server._repair_keyword_batch()
        assert server._keyword_dirty
        assert server._next_fts_repair_at > time.monotonic() + 59
        assert runtime.fts_debouncer.oom_count == 1
        assert runtime.fts_debouncer.ready() is False
        assert await server._repair_keyword_batch() == 0
        assert runtime.fts_debouncer.oom_count == 1

        monkeypatch.setattr(db, "create_fts_indexes", create_fts_indexes)
        server._next_fts_repair_at = 0
        assert await server._repair_keyword_batch() == 1
        assert server._keyword_dirty is False
        assert runtime.fts_debouncer.oom_count == 0
        assert runtime.fts_debouncer.next_retry_at_mono is None
        assert runtime.fts_debouncer.last_oom_reason == "keyword memory exhausted"

    asyncio.run(scenario())


def test_watch_harvest_recovers_after_observation_and_database_failures(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.services import usage_harvest, watcher

    server._config = replace(
        server._config, daemon=replace(server._config.daemon, live_discovery_interval=1)
    )
    tick_failed, harvested = threading.Event(), threading.Event()
    original_tick = watcher.run_live_discovery_tick
    attempts = 0

    def fail_first_tick(runtime, look):
        if not tick_failed.is_set():
            tick_failed.set()
            raise OSError("injected observer failure")
        original_tick(runtime, look)

    def harvest(lease, batch, *, host) -> None:
        def apply(conn) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                conn.execute("BEGIN TRANSACTION")
                conn.execute("SELECT CAST('broken-harvest' AS INTEGER)")
            conn.execute("UPDATE session_state SET file_size = 29")
            harvested.set()

        lease.call("fixture:harvest", apply)

    monkeypatch.setattr(watcher, "run_live_discovery_tick", fail_first_tick)
    monkeypatch.setattr(usage_harvest, "read_grok_usage_batch_on", lambda lease, path: object())
    monkeypatch.setattr(usage_harvest, "commit_grok_usage_batch_on", harvest)

    async def scenario() -> None:
        runtime = await server._construct_watch_runtime()
        drain = server._start_watch_mode(runtime)
        try:
            assert await asyncio.to_thread(harvested.wait, 5)
            assert tick_failed.is_set()
            assert attempts == 2
            assert await server._run_readonly(
                lambda conn: conn.execute("SELECT DISTINCT file_size FROM session_state").fetchall()
            ) == [(29,)]
        finally:
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain
            await server._stop_watch_mode(runtime)

    asyncio.run(scenario())


def test_readiness_waits_for_a_noticed_write_to_be_observed(server: RpcServer) -> None:
    """REQ-DAEMON-079: between a write the watcher reports and its observation the
    catalog still reads current, so no readiness flag may read true."""
    from recall.services.watcher import get_live_snapshot

    # The drain loop must not reach the path on its own while the window is probed.
    server._config = replace(server._config, daemon=replace(server._config.daemon, debounce=600))
    state = EmbedPhaseState(_config=server._config)
    state.backend = DeterministicBackend(server._config.embedding.dimensions)
    server._embed_state = state
    transcript = Path.home() / ".claude" / "projects" / "proj" / "live.jsonl"
    flags = ("raw_indexing_ready", "keyword_search_ready", "enrichment_ready")

    async def reconciliation() -> dict[str, Any]:
        return (await server._handle_daemon_status({}, None))["reconciliation"]

    async def embed_all() -> None:
        for _ in range(16):
            if (await server._run_embed_batch(server._config, state)).drained == 0:
                return
        raise AssertionError("embedding did not drain")

    async def scenario() -> None:
        # Recently written, so watch start seeds it into the live set however
        # long ago the lane was built.
        os.utime(transcript)
        await server.index_session_now(transcript)
        inventory = asyncio.create_task(server._run_inventory_loop())
        runtime = await server._construct_watch_runtime()
        drain = server._start_watch_mode(runtime)
        try:
            await wait_until(lambda: server._inventory_complete)
            await wait_until(lambda: str(transcript) in get_live_snapshot().live_session_paths)
            await embed_all()
            settled = await reconciliation()
            assert all(settled[flag] for flag in flags), settled
            assert settled["keyword_search_state"] == "ready"

            with transcript.open("a", encoding="utf-8") as handle:
                handle.write(transcript.read_text(encoding="utf-8").splitlines()[-1] + "\n")
            await wait_until(lambda: runtime.queue.pending_count() == 1)
            noticed = await reconciliation()
            assert not any(noticed[flag] for flag in flags), noticed
            assert noticed["noticed_pending"] == 1
            # Only a noticed write is missing, so keyword coverage itself is sound.
            assert noticed["keyword_search_state"] == "recent_writes"

            await server.index_session_now(transcript)
            indexed = await reconciliation()
            assert indexed["noticed_pending"] == 0
            assert indexed["raw_indexing_ready"] is True
            await embed_all()
            assert (await reconciliation())["enrichment_ready"] is True
        finally:
            drain.cancel()
            inventory.cancel()
            for task in (drain, inventory):
                with suppress(asyncio.CancelledError):
                    await task
            await server._stop_watch_mode(runtime)

    asyncio.run(scenario())


def test_a_restarted_daemon_is_not_ready_before_its_own_inventory_walk(server: RpcServer) -> None:
    """REQ-DAEMON-079: the scan records a previous process left say nothing about
    what was written while no daemon was running."""

    server._config = replace(server._config, daemon=replace(server._config.daemon, embed=False))
    transcript = Path.home() / ".claude" / "projects" / "proj" / "other.jsonl"
    flags = ("raw_indexing_ready", "keyword_search_ready")

    async def first_run() -> dict[str, Any]:
        await complete_one_inventory_walk(server)
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        await server.stop()
        return status

    before_stop = asyncio.run(first_run())
    assert all(before_stop[flag] for flag in flags), before_stop

    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(transcript.read_text(encoding="utf-8").splitlines()[-1] + "\n")
    restarted = RpcServer(server._config)

    async def second_run() -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            before_walk = (await restarted._handle_daemon_status({}, None))["reconciliation"]
            await complete_one_inventory_walk(restarted)
            after_walk = (await restarted._handle_daemon_status({}, None))["reconciliation"]
            return before_walk, after_walk
        finally:
            await restarted.stop()

    before_walk, after_walk = asyncio.run(second_run())
    assert before_walk["catalog_scan_complete"] is True
    assert all(row["scan_current_process"] is False for row in before_walk["coverage"])
    assert all(row["scan_current_process"] is True for row in after_walk["coverage"])
    assert not any(before_walk[flag] for flag in flags), before_walk
    # The walk found the append, so raw indexing is pending while the healthy
    # keyword sidecar (0 pending intents) stays ready.
    assert after_walk["pending"] == 1
    assert after_walk["raw_indexing_ready"] is False
    assert after_walk["keyword_search_ready"] is True


@pytest.mark.parametrize("queue_name", ["queue", "discovered"])
@pytest.mark.parametrize("already_noticed", [True, False])
def test_status_does_not_mix_coverage_with_a_later_watcher_settlement(
    server: RpcServer,
    monkeypatch: pytest.MonkeyPatch,
    queue_name: str,
    already_noticed: bool,
) -> None:
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    transcript = Path.home() / ".claude/projects/proj/live.jsonl"
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    queue = getattr(runtime, queue_name)
    coverage_read = threading.Event()
    release_read = threading.Event()
    original = coordinator.reconciliation_status

    def paused_coverage(*args, **kwargs):
        result = original(*args, **kwargs)
        coverage_read.set()
        assert release_read.wait(timeout=5)
        return result

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        if already_noticed:
            queue.mark(str(transcript))
        monkeypatch.setattr(coordinator, "reconciliation_status", paused_coverage)
        status_task = asyncio.create_task(server._handle_daemon_status({}, None))
        try:
            assert await asyncio.to_thread(coverage_read.wait, 5)
            with transcript.open("a") as handle:
                handle.write(transcript.read_text().splitlines()[-1] + "\n")
            if not already_noticed:
                queue.mark(str(transcript))
            observed_from = time.monotonic()
            await server._observe_requested_sources(
                (SourcePath.resolve("claude_code", transcript),), server._config, None
            )
            runtime.settle(str(transcript), observed_from)
        finally:
            release_read.set()
            status = await status_task
        reconciliation = status["reconciliation"]
        assert reconciliation["noticed_pending"] == 0
        assert reconciliation["raw_indexing_ready"] is False
        assert reconciliation["keyword_search_ready"] is False
        assert reconciliation["enrichment_ready"] is False
        monkeypatch.setattr(coordinator, "reconciliation_status", original)
        pending = await server._handle_daemon_status({}, None)
        assert pending["reconciliation"]["pending"] == 1
        await server.index_session_now(transcript)
        assert (await server._handle_daemon_status({}, None))["reconciliation"][
            "raw_indexing_ready"
        ] is True

    asyncio.run(scenario())


def test_status_does_not_mix_embedding_counts_with_later_raw_publication(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.services import daemon

    transcript = Path.home() / ".claude/projects/proj/live.jsonl"
    state = EmbedPhaseState(_config=server._config)
    state.backend = DeterministicBackend(server._config.embedding.dimensions)
    server._embed_state = state
    counts_read = threading.Event()
    release_read = threading.Event()
    original = daemon.count_pending_split

    def paused_counts(*args, **kwargs):
        result = original(*args, **kwargs)
        counts_read.set()
        assert release_read.wait(timeout=5)
        return result

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        for _ in range(16):
            if (await server._run_embed_batch(server._config, state)).drained == 0:
                break
        assert (await server._handle_daemon_status({}, None))["reconciliation"][
            "enrichment_ready"
        ] is True
        with transcript.open("a") as handle:
            handle.write(transcript.read_text().splitlines()[-1] + "\n")
        await server.index_session_now(transcript, await_service=False)
        monkeypatch.setattr(daemon, "count_pending_split", paused_counts)
        status_task = asyncio.create_task(server._handle_daemon_status({}, None))
        try:
            assert await asyncio.to_thread(counts_read.wait, 5)
            await server.index_session_now(transcript)
        finally:
            release_read.set()
            status = await status_task
        assert status["embed_pending_eligible"] + status["embed_pending_held"] == 0
        assert status["reconciliation"]["enrichment_ready"] is False
        monkeypatch.setattr(daemon, "count_pending_split", original)
        published = await server._handle_daemon_status({}, None)
        assert published["embed_pending_eligible"] + published["embed_pending_held"] > 0
        assert published["reconciliation"]["enrichment_ready"] is False

    asyncio.run(scenario())


def _admission_backend(server: RpcServer, monkeypatch: pytest.MonkeyPatch) -> EmbedPhaseState:
    from recall.db.queries import insert_message_embeddings

    backend = DeterministicBackend(server._config.embedding.dimensions)
    state = EmbedPhaseState(_config=server._config, backend=backend)
    server._embed_state = state
    monkeypatch.setattr(server, "_get_embed_backend", lambda: backend)

    def seed_embedding(lease) -> None:
        rows = lease.call(
            "fixture:select_msg",
            lambda conn: conn.execute(
                "SELECT m.id FROM messages m JOIN sessions s ON s.id = m.session_id "
                "WHERE s.source_session_id = 'live-mid-tool' ORDER BY m.idx LIMIT 1"
            ).fetchall(),
        )
        if rows:
            with lease.transaction("fixture:seed_embedding") as tx:
                insert_message_embeddings(
                    tx, [(str(rows[0][0]), [0.25] * backend.dimensions, None)]
                )

    server._database.run("fixture", seed_embedding)
    return state


@pytest.mark.parametrize("phase", ["snapshot", "commit"])
@pytest.mark.parametrize(
    ("mode", "session"), [("vector", None), ("hybrid", None), ("vector", "live-mid-tool")]
)
def test_memory_admission_search_waits_for_enrichment_and_returns(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, phase: str, mode: str, session: str | None
) -> None:
    """REQ-RPC-020: heavy reads wait while keyword and scalar reads remain available."""
    import importlib

    from recall.services.rpc_server import _READ_REQUEST_TIMEOUT

    search_module = importlib.import_module("recall.services.search")
    state = _admission_backend(server, monkeypatch)
    if session is not None:
        session = server._database.call(
            "fixture",
            lambda conn: conn.execute(
                "SELECT id FROM sessions WHERE source_session_id = ?", [session]
            ).fetchall()[0][0],
        )
    entered = threading.Event()
    release = threading.Event()
    active = threading.Event()
    original_scan = search_module._vector_search_all
    operation = (
        "prepare_embed_cycle_on" if phase == "snapshot" else "publish_prepared_embed_cycle_on"
    )
    original_enrichment = getattr(embed_phase, operation)

    def held_enrichment(*args, **kwargs):
        active.set()
        entered.set()
        try:
            release.wait()
            return original_enrichment(*args, **kwargs)
        finally:
            active.clear()

    def vector_scan(*args, **kwargs):
        if active.is_set():
            raise duckdb.OutOfMemoryException("overlapping enrichment and vector scans")
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(embed_phase, operation, held_enrichment)
    monkeypatch.setattr(search_module, "_vector_search_all", vector_scan)

    async def scenario() -> None:
        enrichment = asyncio.create_task(server._run_embed_batch(server._config, state))
        searches = []
        status = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            # Waiting clients must not fill the ordinary read pool.
            searches = [
                asyncio.create_task(
                    asyncio.wait_for(
                        server._handle_search(
                            {"query": "test suite", "mode": mode, "session": session}, None
                        ),
                        timeout=_READ_REQUEST_TIMEOUT,
                    )
                )
                for _ in range(8)
            ]
            keyword = await asyncio.wait_for(
                server._handle_search({"query": "test suite", "mode": "keyword"}, None), 2
            )
            assert keyword
            assert (await server._handle_stats({}, None))["messages"] > 0
            status = asyncio.create_task(server._handle_daemon_status({}, None))
            assert (await asyncio.wait_for(status, 2))["embed_pending_eligible"] > 0
            admission = server._database_admission
            await wait_until(
                lambda: (
                    len(admission._waiting) == len(searches)
                    or any(search.done() for search in searches)
                )
            )
            assert active.is_set() and admission._writer and admission._scan
            assert not any(search.done() for search in searches), (
                "heavy reads must wait while enrichment owns memory"
            )
            assert len(admission._waiting) == len(searches)
            assert all(
                claim.scan and not claim.writer and not claim.ready.done()
                for claim in admission._waiting
            )
            release.set()
            assert all(await asyncio.gather(*searches))
            assert (await asyncio.wait_for(status, 2))["embed_pending_eligible"] > 0
            assert (await asyncio.wait_for(enrichment, 2)).drained > 0
            assert state.last_error is None
        finally:
            release.set()
            await asyncio.gather(
                enrichment, *searches, *([status] if status else []), return_exceptions=True
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("requested", [False, True])
def test_memory_admission_serializes_scans_and_prevents_collision_backoff(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, requested: bool
) -> None:
    """A concurrent reader cannot cause a snapshot OOM and its 300-second retry delay."""
    import importlib

    search_module = importlib.import_module("recall.services.search")
    state = _admission_backend(server, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    active = threading.Event()
    original_scan = search_module._vector_search_all
    original_prepare = embed_phase.prepare_embed_cycle_on
    collisions = []

    def vector_scan(*args, **kwargs):
        if active.is_set():
            collisions.append("vector")
            raise duckdb.OutOfMemoryException("overlapping vector scans")
        active.set()
        entered.set()
        try:
            assert release.wait(5)
            return original_scan(*args, **kwargs)
        finally:
            active.clear()

    def prepare(*args, **kwargs):
        if active.is_set():
            collisions.append("snapshot")
            raise duckdb.OutOfMemoryException("reader collision in embed snapshot")
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(search_module, "_vector_search_all", vector_scan)
    monkeypatch.setattr(embed_phase, "prepare_embed_cycle_on", prepare)

    async def scenario() -> None:
        first = asyncio.create_task(
            server._handle_search({"query": "test", "mode": "vector"}, None)
        )
        tasks = [first]
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            second = asyncio.create_task(
                server._handle_search({"query": "test", "mode": "hybrid"}, None)
            )
            tasks.append(second)
            if requested:
                enrichment = asyncio.create_task(
                    server._generate_requested_enrichment(
                        server._config,
                        lambda: server._database.run(
                            "fixture",
                            lambda lease: prepare(
                                lease,
                                server._config,
                                state,
                                max_sessions=1,
                            ),
                        ),
                    )
                )
            else:
                enrichment = asyncio.create_task(server._run_embed_batch(server._config, state))
            tasks.append(enrichment)
            status = asyncio.create_task(server._handle_daemon_status({}, None))
            tasks.append(status)
            assert (await asyncio.wait_for(status, 2))["embed_pending_eligible"] > 0
            # A queued memory owner must not block raw writers or reserve their lock.
            assert await server._writer_call(lambda: 17, "raw writer during admission") == 17
            completed, _ = await asyncio.wait({second, enrichment}, timeout=0.05)
            assert not completed, "heavy operations must wait for the active scan"
            release.set()
            assert await asyncio.wait_for(first, 2)
            assert await asyncio.wait_for(second, 2)
            result = await asyncio.wait_for(enrichment, 2)
            if requested:
                assert isinstance(result, embed_phase.PreparedEmbedCycle)
                assert result.committed_session_ids
            else:
                assert isinstance(result, EmbedBatchResult)
                assert result.drained > 0
            assert collisions == []
            assert state.last_error is None
            assert state.stalled_until == 0
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())


def test_memory_admission_retains_permit_until_cancelled_scan_closes(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    search_module = importlib.import_module("recall.services.search")
    _admission_backend(server, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    active = threading.Event()
    original = search_module._vector_search_all
    collisions = []

    def scan(*args, **kwargs):
        if active.is_set():
            collisions.append("overlap")
        active.set()
        entered.set()
        try:
            assert release.wait(5)
            return original(*args, **kwargs)
        finally:
            active.clear()

    monkeypatch.setattr(search_module, "_vector_search_all", scan)

    async def scenario() -> None:
        first = asyncio.create_task(
            server._handle_search({"query": "test", "mode": "vector"}, None)
        )
        second = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            first.cancel()
            second = asyncio.create_task(
                server._handle_search({"query": "test", "mode": "vector"}, None)
            )
            completed, _ = await asyncio.wait({first, second}, timeout=0.05)
            assert not completed, "cancellation must drain the worker before releasing admission"
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert await asyncio.wait_for(second, 2)
            assert collisions == []
        finally:
            release.set()
            await asyncio.gather(first, *([second] if second else []), return_exceptions=True)

    asyncio.run(scenario())


def test_memory_admission_search_resumes_when_background_drain_becomes_idle(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admission_backend(server, monkeypatch)
    server._background_enrichment_idle.clear()

    async def scenario() -> None:
        search = asyncio.create_task(
            server._handle_search({"query": "test", "mode": "vector"}, None)
        )
        try:
            assert await server._handle_search({"query": "test suite", "mode": "keyword"}, None)
            assert (await server._handle_daemon_status({}, None))["embed_pending_eligible"] > 0
            completed, _ = await asyncio.wait({search}, timeout=0.05)
            assert not completed
            server._background_enrichment_idle.set()
            assert await asyncio.wait_for(search, 2)
        finally:
            server._background_enrichment_idle.set()
            await asyncio.gather(search, return_exceptions=True)

    asyncio.run(scenario())


def test_memory_admission_search_yield_expires_without_failing(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admission_backend(server, monkeypatch)
    monkeypatch.setattr("recall.services.rpc_server._SEARCH_ENRICHMENT_WAIT_SECONDS", 0.05)
    server._background_enrichment_idle.clear()

    async def scenario() -> None:
        assert await asyncio.wait_for(
            server._handle_search({"query": "test", "mode": "vector"}, None), 2
        )
        assert not server._background_enrichment_idle.is_set()

    asyncio.run(scenario())


def test_status_reads_while_enrichment_waits_on_unrelated_writer(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _admission_backend(server, monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    def unrelated_write() -> None:
        server._database.call("fixture", lambda conn: conn.execute("SELECT 1").fetchone())
        entered.set()
        assert release.wait(5)

    async def scenario() -> None:
        raw = asyncio.create_task(server._writer_call(unrelated_write, "held raw writer"))
        enrichment = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            enrichment = asyncio.create_task(server._run_embed_batch(server._config, state))
            await wait_until(lambda: state.stage == "snapshot")
            status = await asyncio.wait_for(server._handle_daemon_status({}, None), 1)
            assert status["embed_pending_eligible"] > 0
            assert not enrichment.done()
            release.set()
            await raw
            assert (await asyncio.wait_for(enrichment, 2)).drained > 0
        finally:
            release.set()
            await asyncio.gather(raw, *([enrichment] if enrichment else []), return_exceptions=True)

    asyncio.run(scenario())


def test_later_watch_notice_is_catalogued_while_raw_service_is_blocked(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Notice observation must not wait for any earlier transcript to be served."""
    from recall.db.source_files import SourceCatalog

    server._config = replace(
        server._config,
        daemon=replace(server._config.daemon, debounce=0.01, live_discovery_interval=600),
    )
    from recall.services.reconciler import Admission

    # Model preparation back-pressure without replacing observation or persistence.
    monkeypatch.setattr(
        server, "_raw_candidate_admitted", lambda *args, **kwargs: Admission("preparation")
    )
    root = Path.home() / ".claude/projects/proj"
    first = root / "arrival-first.jsonl"
    later = root / "arrival-later.jsonl"
    body = (root / "live.jsonl").read_text()

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        runtime = await server._construct_watch_runtime()
        drain = server._start_watch_mode(runtime)
        await server._raw_slots.acquire()
        await server._raw_slots.acquire()
        try:
            first.write_text(body)
            runtime.queue.mark(str(first), time.monotonic() - 1)

            async def observed(path: Path) -> bool:
                return await server._run_readonly(
                    lambda conn: (
                        SourceCatalog(conn, clock=time.time).get("claude_code", str(path))
                        is not None
                    )
                )

            async def wait_for_observation(path: Path) -> None:
                async with asyncio.timeout(5):
                    while not await observed(path):
                        await asyncio.sleep(0.01)

            await wait_for_observation(first)
            later.write_text(body)
            runtime.queue.mark(str(later), time.monotonic() - 1)
            await wait_for_observation(later)
            await wait_until(lambda: runtime.noticed_pending() == 0)
            status = (await server._handle_daemon_status({}, None))["reconciliation"]
            assert status["pending"] == 2
            assert status["raw_indexing_ready"] is False
            # Keyword sidecar has no pending intents or errors while raw files wait
            assert status["keyword_search_ready"] is True
        finally:
            server._shutdown_event.set()
            server._raw_slots.release()
            server._raw_slots.release()
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain
            await server._stop_watch_mode(runtime)

    asyncio.run(scenario())


def test_watch_observation_retains_notices_when_its_database_epoch_expires(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.source_files import SourceCatalog
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/epoch-arrival.jsonl"
    path.write_text((path.parent / "live.jsonl").read_text())
    runtime = build_live_watch_runtime(config=server._config)
    runtime.queue.mark(str(path))
    runtime.discovered.mark(str(path))
    entered, release = threading.Event(), threading.Event()
    capture = coordinator.capture_watch_observations

    def held_capture(*args):
        result = capture(*args)
        entered.set()
        assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(coordinator, "capture_watch_observations", held_capture)

    async def scenario() -> None:
        observation = asyncio.create_task(server._observe_watch_paths(runtime, (str(path),)))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            server._database_epoch += 1
        finally:
            release.set()
        assert await observation is False
        assert runtime.noticed_pending() == 1
        assert (
            server._database.call(
                "fixture",
                lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(path)),
            )
            is None
        )
        monkeypatch.setattr(coordinator, "capture_watch_observations", capture)
        assert await server._observe_watch_paths(runtime, (str(path),)) is True
        assert runtime.noticed_pending() == 0
        pending = server._database.call(
            "fixture",
            lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(path)),
        )
        assert pending is not None and not pending.current

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["snapshot", "commit"])
def test_status_reads_fresh_counts_during_long_enrichment_writer(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """REQ-RPC-020: a busy enrichment writer cannot delay fresh status counts."""
    state = _admission_backend(server, monkeypatch)
    operation = (
        "prepare_embed_cycle_on" if phase == "snapshot" else "publish_prepared_embed_cycle_on"
    )
    original = getattr(embed_phase, operation)
    entered, release = threading.Event(), threading.Event()
    total = server._database.call(
        "fixture",
        lambda conn: conn.execute(
            "SELECT (SELECT COUNT(*) FROM messages) + (SELECT COUNT(*) FROM tool_calls) "
            "- (SELECT COUNT(*) FROM message_embeddings) "
            "- (SELECT COUNT(*) FROM tool_call_embeddings)"
        ).fetchall()[0][0],
    )
    assert total > 0
    # An idle loop's cached zero must never override fresh database counts.
    state.record_pending(embed_phase.PendingEmbeds(0, 0, []))

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        return original(*args, **kwargs)

    monkeypatch.setattr(embed_phase, operation, held)

    async def scenario() -> None:
        enrichment = asyncio.create_task(server._run_embed_batch(server._config, state))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            started = time.time()
            status = await asyncio.wait_for(server._handle_daemon_status({}, None), 2)
            assert status["embed_pending_eligible"] == total
            assert status["embed_pending_held"] == 0
            assert started <= status["embed_pending_measured_at"] <= time.time()
            completed, _ = await asyncio.wait({enrichment}, timeout=11)
            assert not completed, "status must complete during the held writer, not after it"
            release.set()
            drained = (await asyncio.wait_for(enrichment, 3)).drained
            assert drained > 0
            status = await asyncio.wait_for(server._handle_daemon_status({}, None), 2)
            assert status["embed_pending_eligible"] == total - drained
            assert status["embed_pending_held"] == 0
        finally:
            release.set()
            await asyncio.gather(enrichment, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("new_name", ["Live.jsonl", "live.JSONL"])
def test_watch_settles_a_case_renamed_write_under_its_admitted_path(
    server: RpcServer, new_name: str
) -> None:
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/live.jsonl"
    renamed = path.with_name(new_name)
    if not renamed.exists():
        pytest.skip("requires a case-insensitive filesystem")
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        with path.open("a") as handle:
            handle.write(path.read_text().splitlines()[-1] + "\n")
        runtime.queue.mark(str(path))
        runtime.discovered.mark(str(path))
        path.rename(renamed)
        in_pattern = new_name.endswith(".jsonl")
        if in_pattern:
            runtime.queue.mark(str(renamed))
            runtime.discovered.mark(str(renamed))

        assert not await server._observe_watch_paths(runtime, (str(path),))
        expected = {str(renamed)} if in_pattern else set()
        assert runtime.queue.paths() == runtime.discovered.paths() == expected
        if in_pattern:
            status = (await server._handle_daemon_status({}, None))["reconciliation"]
            assert status["noticed_pending"] == 1
            assert not status["raw_indexing_ready"]
            assert await server._observe_watch_paths(runtime, (str(renamed),))
            await server.index_session_now(renamed)
        server._inventory_complete = False
        await complete_one_inventory_walk(server)
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["noticed_pending"] == 0
        assert status["raw_indexing_ready"]
        assert status["error"] is None

    asyncio.run(scenario())


def test_watch_capture_retries_keep_readiness_false_until_observed(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.db.source_files import SourceCatalog
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/live.jsonl"
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    capture_failed, release = threading.Event(), threading.Event()
    capture = coordinator._capture_path_observation
    attempts = 0

    def transient_capture(parser, target: Path, **kwargs):
        nonlocal attempts
        if target == path:
            attempts += 1
            if attempts == 1:
                capture_failed.set()
                raise PermissionError("transient stat failure")
            assert release.wait(timeout=5)
        return capture(parser, target, **kwargs)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        before = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert before["raw_indexing_ready"] is True
        old_size = path.stat().st_size
        with path.open("a") as handle:
            handle.write(path.read_text().splitlines()[-1] + "\n")
        runtime.queue.mark(str(path))
        runtime.discovered.mark(str(path))
        monkeypatch.setattr(coordinator, "_capture_path_observation", transient_capture)
        observation = asyncio.create_task(server._observe_watch_paths(runtime, (str(path),)))
        try:
            assert await asyncio.to_thread(capture_failed.wait, 5)
            status = (await server._handle_daemon_status({}, None))["reconciliation"]
            assert status["noticed_pending"] == 1
            assert status["raw_indexing_ready"] is False
            assert status["keyword_search_ready"] is False
            assert status["keyword_search_state"] == "recent_writes"
            item = await server._run_readonly(
                lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(path))
            )
            assert item is not None and item.signature is not None
            assert item.signature.size == old_size < path.stat().st_size
        finally:
            release.set()
            await observation
        assert await observation is True
        assert attempts == 2
        assert runtime.noticed_pending() == 0
        await server.index_session_now(path)
        indexed = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert indexed["raw_indexing_ready"] is True
        assert indexed["error"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize("failure_kind", ["stat", "no_parser"])
@pytest.mark.parametrize("recovery", ["write", "delete"])
def test_watch_capture_gives_up_with_visible_limitation_and_can_recover(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, failure_kind: str, recovery: str
) -> None:
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/live.jsonl"
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    capture = coordinator._capture_path_observation
    attempts = 0

    def unavailable_capture(parser, target: Path, **kwargs):
        nonlocal attempts
        if target == path:
            attempts += 1
            raise PermissionError("permanent stat failure")
        return capture(parser, target, **kwargs)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        with path.open("a") as handle:
            handle.write(path.read_text().splitlines()[-1] + "\n")
        runtime.queue.mark(str(path))
        runtime.discovered.mark(str(path))
        with monkeypatch.context() as failing:
            if failure_kind == "stat":
                failing.setattr(coordinator, "_capture_path_observation", unavailable_capture)
            else:
                from dataclasses import replace

                from recall.core.config import SourceConfig

                disabled = replace(
                    server._config,
                    sources={
                        source: SourceConfig(roots=())
                        for source in ("claude_code", "codex", "pi_agent", "grok", "kimi_code")
                    },
                )
                failing.setattr(server, "_load_runtime_config", lambda: disabled)
            assert await server._observe_watch_paths(runtime, (str(path),)) is False
        assert attempts == (3 if failure_kind == "stat" else 0)
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["noticed_pending"] == 0
        assert status["raw_indexing_ready"] is True
        assert str(path) in status["error"]
        assert "gave up after 3 attempts" in status["error"]
        reason = "permanent stat failure" if failure_kind == "stat" else "no configured parser"
        assert reason in status["error"]
        other = path.parent / "other.jsonl"
        assert await server._observe_watch_paths(runtime, (str(other),)) is True
        await server.index_session_now(other)
        assert (await server._handle_daemon_status({}, None))["reconciliation"]["error"]
        if recovery == "delete":
            from recall.services.watcher import SourceRootHandler
            from watchdog.events import FileDeletedEvent

            path.unlink()
            handler = SourceRootHandler(
                runtime.discovered,
                str(path.parent),
                "*.jsonl",
                content=runtime.handler,
                clock=runtime.clock,
                topology=runtime.topology,
            )
            handler.on_deleted(FileDeletedEvent(str(path)))
            assert str(path) in runtime.discovered.paths()
            assert (
                await server._observe_watch_paths(runtime, tuple(runtime.discovered.paths()))
                is False
            )
            server._inventory_complete = False
            await complete_one_inventory_walk(server)
        else:
            assert await server._observe_watch_paths(runtime, (str(path),)) is True
            await server.index_session_now(path)
        recovered = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert recovered["raw_indexing_ready"] is True, {
            key: recovered[key] for key in ("pending", "noticed_pending", "error")
        }
        assert recovered["error"] is None

    asyncio.run(scenario())


def test_requested_capture_failure_keeps_watch_notice_for_bounded_retry(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/live.jsonl"
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    capture = coordinator._capture_path_observation

    def unavailable_capture(parser, target: Path, **kwargs):
        if target == path:
            raise PermissionError("requested stat failure")
        return capture(parser, target, **kwargs)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        runtime.queue.mark(str(path))
        with monkeypatch.context() as failing:
            failing.setattr(coordinator, "_capture_path_observation", unavailable_capture)
            with pytest.raises(PermissionError, match="requested stat failure"):
                await server.index_session_now(path)
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["noticed_pending"] == 1
        assert status["raw_indexing_ready"] is False
        await server.index_session_now(path)
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["noticed_pending"] == 0
        assert status["raw_indexing_ready"] is True

    asyncio.run(scenario())


def test_watch_capture_failure_overflow_settles_all_paths_with_truncation_visible(
    server: RpcServer,
) -> None:
    from recall.services.watcher import build_live_watch_runtime

    root = Path.home() / ".claude/projects/proj"
    paths = tuple(str(root / f"unavailable-{index}.jsonl") for index in range(40))
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        for path in paths:
            Path(path).symlink_to(path)
            runtime.queue.mark(path)
        assert await server._observe_watch_paths(runtime, paths) is False
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["noticed_pending"] == 0
        assert status["raw_indexing_ready"] is True
        assert status["error"].count("gave up after 3 attempts") == 32
        assert "additional watch capture failures omitted" in status["error"]

    asyncio.run(scenario())


@pytest.mark.parametrize("concurrent_change", ["new_notice", "successful_observation"])
def test_exhausted_watch_capture_cannot_discard_a_newer_notice_or_observation(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, concurrent_change: str
) -> None:
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/live.jsonl"
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    entered, release = threading.Event(), threading.Event()
    capture = coordinator._capture_path_observation
    attempts = 0

    def unavailable_capture(parser, target: Path, **kwargs):
        nonlocal attempts
        if target == path:
            attempts += 1
            if attempts == 3:
                entered.set()
                assert release.wait(timeout=5)
            raise PermissionError("stat failure")
        return capture(parser, target, **kwargs)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        runtime.queue.mark(str(path))
        monkeypatch.setattr(coordinator, "_capture_path_observation", unavailable_capture)
        observation = asyncio.create_task(server._observe_watch_paths(runtime, (str(path),)))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if concurrent_change == "new_notice":
                runtime.queue.mark(str(path))
            else:
                monkeypatch.setattr(coordinator, "_capture_path_observation", capture)
                await server.index_session_now(path)
        finally:
            release.set()
            await observation
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["error"] is None
        if concurrent_change == "new_notice":
            assert status["noticed_pending"] == 1
            assert status["raw_indexing_ready"] is False
        else:
            assert status["noticed_pending"] == 0
            assert status["raw_indexing_ready"] is True

    asyncio.run(scenario())


def test_vector_and_hybrid_finish_during_checkpoint_with_enrichment_waiting(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-RPC-020: checkpoint waits leave scan capacity and useful deadline budget."""
    state = _admission_backend(server, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    server._background_enrichment_idle.clear()

    def checkpoint() -> None:
        server._database.call("fixture", lambda conn: conn.execute("SELECT 1").fetchone())
        entered.set()
        assert release.wait(40)
        server._database.call("fixture", lambda conn: conn.execute("CHECKPOINT").fetchall())

    async def scenario() -> None:
        writer = asyncio.create_task(server._writer_call(checkpoint, "held checkpoint"))
        tasks = [writer]
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            enrichment = asyncio.create_task(server._run_embed_batch(server._config, state))
            tasks.append(enrichment)
            await wait_until(lambda: state.stage == "snapshot")
            searches = [
                asyncio.create_task(server._handle_search({"query": "test", "mode": mode}, None))
                for mode in ("vector", "hybrid")
            ]
            tasks.extend(searches)
            assert all(await asyncio.wait_for(asyncio.gather(*searches), 30))
            assert not writer.done()
            assert not enrichment.done()
            # The preference itself must leave useful budget, not consume most of it.
            # A second request still completes with 20 s of its deadline reserved.
            assert await asyncio.wait_for(
                server._handle_search({"query": "test", "mode": "vector"}, None), 10
            )
            release.set()
            await writer
            assert (await asyncio.wait_for(enrichment, 3)).drained > 0
            assert state.last_error is None
        finally:
            release.set()
            server._background_enrichment_idle.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("checkpoint_contended", [False, True])
def test_inventory_catchup_leaves_active_service_for_captured_appends(
    server: RpcServer, checkpoint_contended: bool
) -> None:
    """Old captured history found by a walk cannot consume append preference."""
    import json

    from recall.db.source_files import SourceCatalog

    paths = server._database.call(
        "fixture",
        lambda conn: conn.execute(
            "SELECT source_path FROM source_files ORDER BY last_serviced_seq"
        ).fetchall(),
    )
    history, active = (Path(row[0]) for row in paths)
    # Restoring old bytes changes the observed metadata, so they still need
    # reconciliation, but their old mtime supplies no current activity evidence.
    os.utime(history, (1, 1))
    with active.open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "type": "user",
                    "uuid": "active-after-history-restore",
                    "sessionId": "live-end-turn",
                    "timestamp": "2026-09-07T18:05:00Z",
                    "message": {"role": "user", "content": "appended during catch-up"},
                }
            )
            + "\n"
        )
    server._checkpoint_contention_retries = int(checkpoint_contended)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        assert await server._serve_raw_turn()
        appended = server._database.call(
            "fixture",
            lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(active)),
        )
        catching_up = server._database.call(
            "fixture",
            lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(history)),
        )
        assert appended is not None and appended.current
        assert catching_up is not None and not catching_up.current
        assert server._database.call(
            "fixture",
            lambda conn: conn.execute(
                "SELECT count(*) FROM message_state WHERE content = 'appended during catch-up'"
            ).fetchone(),
        ) == (1,)
        # The same oldest obligation remains serviceable after maintenance.
        server._checkpoint_contention_retries = 0
        assert await server._serve_raw_turn()
        caught_up = server._database.call(
            "fixture",
            lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(history)),
        )
        assert caught_up is not None and caught_up.current

    asyncio.run(scenario())


def test_codex_watch_capture_settles_lost_access_without_publishing_sibling(
    server: RpcServer, tmp_path: Path
) -> None:
    from recall.core.config import SourceConfig
    from recall.core.ids import session_id
    from recall.parsers.compressed import zstd
    from recall.services.watcher import build_live_watch_runtime

    root = tmp_path / "codex"
    root.mkdir()
    path = root / "rollout-marked.jsonl"
    neighbor = root / "rollout-neighbor.jsonl"
    raw = (
        b'{"type":"session_meta","payload":{"id":"marked"}}\n'
        b'{"type":"event_msg","payload":{"type":"user_message","message":"retained"}}\n'
    )
    path.write_bytes(raw)
    neighbor.write_bytes(raw.replace(b"marked", b"neighbor"))
    path.with_suffix(".jsonl.zst").write_bytes(zstd.compress(raw.replace(b"retained", b"obsolete")))
    server._config = replace(server._config, sources={"codex": SourceConfig(roots=(root,))})
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    sid = session_id("codex", str(path))

    async def messages():
        return await server._run_readonly(
            lambda conn: conn.execute(
                "SELECT m.id, st.content FROM messages m "
                "JOIN message_state st ON st.message_id = m.id "
                "WHERE m.session_id = ? ORDER BY m.idx",
                [sid],
            ).fetchall()
        )

    async def scenario() -> None:
        await server.index_session_now(path)
        before = await messages()
        assert len(before) == 1 and before[0][1] == "retained"
        runtime.queue.mark(str(path))
        runtime.discovered.mark(str(path))
        path.unlink()
        path.symlink_to(path)
        assert await server._observe_watch_paths(runtime, (str(path), str(neighbor))) is True
        assert runtime.noticed_pending() == 0
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert "gave up after 3 attempts" in status["error"]
        assert str(path) in status["error"]
        assert await messages() == before
        await server._handle_live({"all": True}, None)
        runtime.queue.mark(str(path))
        with pytest.raises(OSError):
            await server.index_session_now(path)
        assert runtime.noticed_pending() == 1
        path.unlink()
        path.write_bytes(raw)
        assert await server._observe_watch_paths(runtime, (str(path),)) is True
        await server.index_session_now(path)
        assert runtime.noticed_pending() == 0
        assert runtime.observation_error() is None
        assert await messages() == before

    asyncio.run(scenario())


@pytest.mark.parametrize("remove_during_capture", [False, True])
def test_deleted_transcript_settles_watch_notice_without_losing_history(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, remove_during_capture: bool
) -> None:
    from recall.db.source_files import SourceCatalog
    from recall.services import coordinator
    from recall.services.watcher import build_live_watch_runtime

    path = Path.home() / ".claude/projects/proj/live.jsonl"
    runtime = build_live_watch_runtime(config=server._config)
    server._watch_runtime = runtime
    capture = coordinator._capture_path_observation

    def unlink_before_capture(parser, target: Path, **kwargs):
        if target == path:
            path.unlink(missing_ok=True)
        return capture(parser, target, **kwargs)

    async def scenario() -> None:
        await complete_one_inventory_walk(server)
        before = await server._handle_search({"query": "test suite", "mode": "keyword"}, None)
        assert before
        runtime.queue.mark(str(path))
        runtime.discovered.mark(str(path))
        if remove_during_capture:
            monkeypatch.setattr(coordinator, "_capture_path_observation", unlink_before_capture)
        else:
            path.unlink()
        assert await server._observe_watch_paths(runtime, (str(path),)) is False
        assert runtime.noticed_pending() == 0
        status = (await server._handle_daemon_status({}, None))["reconciliation"]
        assert status["error"] is None
        server._inventory_complete = False
        await complete_one_inventory_walk(server)
        item = server._database.call(
            "fixture",
            lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", str(path)),
        )
        assert item is not None and item.missing
        after = await server._handle_search({"query": "test suite", "mode": "keyword"}, None)
        assert after == before

    asyncio.run(scenario())
