"""Usage-capture ENOSPC must mark index verification during an active writer turn."""

from __future__ import annotations

import asyncio
import errno
from contextlib import closing
from pathlib import Path
from threading import Event

import duckdb
import pytest
from recall.core.config import AppConfig
from recall.db.lease import DbLease
from recall.services import usage_harvest
from recall.services.rpc_server import RpcServer
from recall.services.runtime_state import set_needs_index_verification
from recall.services.self_repair import read_failure_marker


@pytest.mark.parametrize(
    ("concurrent_writer", "shutting_down"),
    [(False, False), (True, False), (True, True)],
    ids=["idle", "busy", "shutdown"],
)
def test_usage_capture_enospc_marks_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    concurrent_writer: bool,
    shutting_down: bool,
) -> None:
    config = AppConfig.load()
    server = RpcServer(config)
    caplog.set_level("DEBUG", logger="recall.rpc_server")

    def fail_disk_read(_lease: DbLease, _path: Path | None) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(usage_harvest, "read_grok_usage_batch_on", fail_disk_read)

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        writer_entered = asyncio.Event()
        writer_release = Event()
        stop_on_fatal = server._stop_on_fatal_db

        def let_writer_finish_after_error_handling_returns(
            error: BaseException, label: str
        ) -> bool:
            result = stop_on_fatal(error, label)
            # The busy statement stays active through synchronous error handling.
            # A handler that waits for a writer turn lets this callback release it.
            if shutting_down:
                server.request_shutdown()
            loop.call_soon(writer_release.set)
            return result

        monkeypatch.setattr(
            server, "_stop_on_fatal_db", let_writer_finish_after_error_handling_returns
        )

        def pause_statement(value: int) -> int:
            loop.call_soon_threadsafe(writer_entered.set)
            if not writer_release.wait(10):
                raise TimeoutError("writer statement was not released")
            return value

        def query(conn: duckdb.DuckDBPyConnection) -> tuple[int]:
            conn.create_function("pause_statement", pause_statement, [int], int)
            row = conn.execute("SELECT pause_statement(1)").fetchall()
            assert len(row) == 1
            return row[0]

        writer = None
        try:
            server._database.call("fixture", lambda conn: set_needs_index_verification(conn, False))
            if concurrent_writer:
                writer = asyncio.create_task(
                    server._writer_call(lambda: server._database.call("writer", query), "writer")
                )
                await asyncio.wait_for(writer_entered.wait(), 5)
            result = await asyncio.wait_for(
                server._harvest_usage_once(tmp_path / "unified.jsonl", None, "usage harvest"), 5
            )
            assert result is None
        finally:
            writer_release.set()
            if writer is not None:
                assert await writer == (1,)
            await server.stop()

    asyncio.run(scenario())
    marker = read_failure_marker(config.data_dir)
    assert marker is not None and marker.needs_index_verification
    assert persisted_verification(config) is not shutting_down


def persisted_verification(config: AppConfig) -> bool:
    with closing(duckdb.connect(str(config.db_path), read_only=True)) as conn:
        row = conn.execute("SELECT needs_index_verification FROM runtime_state").fetchone()
        assert row is not None
        return bool(row[0])


@pytest.mark.parametrize(
    ("discard", "fail_reopen"),
    [(False, False), (True, False), (True, True)],
    ids=["rollback", "reopen", "reopen-enospc"],
)
def test_usage_commit_enospc_folds_verification_after_transaction_recovery(
    monkeypatch: pytest.MonkeyPatch, discard: bool, fail_reopen: bool
) -> None:
    config = AppConfig.load()
    server = RpcServer(config)

    def aborted_commit(conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute("BEGIN").fetchall()
        try:
            conn.execute("SELECT CAST('invalid' AS INTEGER)").fetchall()
        except duckdb.ConversionException as error:
            raise duckdb.TransactionException("No space left on device") from error
        raise AssertionError("the fixture must leave an aborted transaction")

    def commit_batch(lease: DbLease, _batch: object, *, host: str | None) -> None:
        lease.call("test:usage_write", aborted_commit)

    monkeypatch.setattr(usage_harvest, "read_grok_usage_batch_on", lambda _lease, _path: object())
    monkeypatch.setattr(usage_harvest, "commit_grok_usage_batch_on", commit_batch)
    if discard:
        recover = server._database.recover
        opener = server._database._opener

        def cannot_open() -> duckdb.DuckDBPyConnection:
            monkeypatch.setattr(server._database, "_opener", opener)
            raise OSError(errno.ENOSPC, "No space left on device")

        def discard_parent(**_: bool) -> str:
            path = recover(discard=True)
            if fail_reopen:
                monkeypatch.setattr(server._database, "_opener", cannot_open)
            return path

        monkeypatch.setattr(server._database, "recover", discard_parent)

    async def scenario() -> None:
        try:
            server._database.call("fixture", lambda conn: set_needs_index_verification(conn, False))
            assert await server._harvest_usage_once(None, None, "usage harvest") is None
            assert not server._shutdown_event.is_set()
            assert await server._run_readonly(lambda conn: conn.execute("SELECT 1").fetchone()) == (
                1,
            )
        finally:
            await server.stop()

    asyncio.run(scenario())
    marker = read_failure_marker(config.data_dir)
    assert marker is not None and marker.needs_index_verification
    assert persisted_verification(config) is not fail_reopen


def test_usage_commit_oserror_folds_verification_after_writer_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AppConfig.load()
    server = RpcServer(config)

    def fail_commit(_lease: DbLease, _batch: object, *, host: str | None) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(usage_harvest, "read_grok_usage_batch_on", lambda _lease, _path: object())
    monkeypatch.setattr(usage_harvest, "commit_grok_usage_batch_on", fail_commit)

    async def scenario() -> None:
        try:
            assert await server._harvest_usage_once(None, None, "usage harvest") is None
        finally:
            await server.stop()

    asyncio.run(scenario())
    assert persisted_verification(config)


def test_usage_capture_enospc_defers_flag_while_storage_maintenance_owns_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AppConfig.load()
    server = RpcServer(config)

    def fail_capture(_lease: DbLease, _path: Path | None) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(usage_harvest, "read_grok_usage_batch_on", fail_capture)

    async def scenario() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_maintenance_turn() -> None:
            async with server._write_lock:
                entered.set()
                await release.wait()

        server._database.call("fixture", lambda conn: set_needs_index_verification(conn, False))
        maintenance = asyncio.create_task(hold_maintenance_turn())
        server._storage_maintenance_task = maintenance
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert (
                await asyncio.wait_for(server._harvest_usage_once(None, None, "usage harvest"), 5)
                is None
            )
        finally:
            release.set()
            await maintenance
            await server.stop()

    asyncio.run(scenario())
    marker = read_failure_marker(config.data_dir)
    assert marker is not None and marker.needs_index_verification
    assert not persisted_verification(config)
