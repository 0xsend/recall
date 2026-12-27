from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
import recall.services.daemon as daemon_module
from recall import _native
from recall.core.config import DEFAULT_COMPACTION_BLOAT_THRESHOLD, AppConfig, CompactionConfig
from recall.db.connection import STORAGE_VERSION
from recall.db.schema import ensure_schema
from recall.services.compact_schedule import CompactCheckSchedule
from recall.services.compaction import CompactionError, estimate_bloat_ratio
from recall.services.rpc_server import RpcServer
from test_compaction import _seed_fresh_rows

from conftest import _can_acquire_duckdb_lock

# One DuckDB row group holds 122,880 rows, so this table is a single row group
# and every commit that touches it makes the next checkpoint rewrite all of
# it: the shape of a small host whose busiest tables fit in one row group.
_EMBEDDING_DIMENSIONS = 128
_SINGLE_ROW_GROUP_ROWS = 60_000
_requires_duckdb_lock = pytest.mark.skipif(
    not _can_acquire_duckdb_lock(),
    reason="DuckDB lock acquisition denied in this environment",
)


def _config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    compaction: CompactionConfig | None = None,
) -> AppConfig:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RECALL_DATA_DIR", str(tmp_path / ".local/share/recall"))
    monkeypatch.setenv("RECALL_CONFIG_PATH", str(tmp_path / ".config/recall/config.toml"))
    monkeypatch.setenv("RECALL_EMBED_BACKEND", "onnx")
    monkeypatch.delenv("RECALL_COMPACTION_AUTO", raising=False)
    monkeypatch.delenv("RECALL_COMPACTION_THRESHOLD", raising=False)
    monkeypatch.delenv("RECALL_COMPACTION_INTERVAL_HOURS", raising=False)
    config = AppConfig.load()
    if compaction is None:
        return config
    return replace(config, compaction=compaction)


def _connect_schema(config: AppConfig) -> duckdb.DuckDBPyConnection:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    conn = _native.duckdb_connect(
        str(config.db_path), config={"storage_compatibility_version": STORAGE_VERSION}
    )
    ensure_schema(conn, embed_dim=config.embedding.dimensions)
    return conn


def _close_server(server: RpcServer) -> None:
    if server._database._connection is not None:
        server._database._connection.close()
        server._database._connection = None


def _single_row_group_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    base = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(
            min_bytes=0,
            bloat_ratio_threshold=DEFAULT_COMPACTION_BLOAT_THRESHOLD,
            check_interval_hours=1,
        ),
    )
    return replace(base, embedding=replace(base.embedding, dimensions=_EMBEDDING_DIMENSIONS))


def _seed_single_row_group(config: AppConfig) -> None:
    """Build a freshly written file: one dense row group, no free blocks."""
    conn = _connect_schema(config)
    try:
        # Generate one repeatable vector stream for the checkpoint-headroom scenario.
        conn.execute("SET threads = 1")
        conn.execute("SELECT setseed(0)")
        conn.execute(
            f"""
            INSERT INTO tool_call_embeddings
            SELECT 'tc' || i,
                   list_transform(
                       range(0, {_EMBEDDING_DIMENSIONS}), lambda x: (random() + i)::FLOAT
                   )::FLOAT[{_EMBEDDING_DIMENSIONS}]
            FROM range(0, {_SINGLE_ROW_GROUP_ROWS}) t(i)
            """
        )
    finally:
        conn.close()


def _rewrite_one_embedding(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO tool_call_embeddings "
        "SELECT * FROM tool_call_embeddings WHERE tool_call_id = 'tc5'"
    )


def _table_fingerprints(db_path: Path) -> dict[str, tuple[int, int]]:
    with _native.duckdb_connect(str(db_path), read_only=True) as conn:
        tables = [
            str(row[0])
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            ).fetchall()
        ]
        fingerprints = {}
        for table in tables:
            row = conn.execute(
                f'SELECT count(*), coalesce(bit_xor(hash(t)), 0) FROM main."{table}" AS t'
            ).fetchone()
            assert row is not None
            fingerprints[table] = (int(row[0]), int(row[1]))
        return fingerprints


def test_auto_compact_disabled_when_auto_trigger_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(auto_trigger=False, bloat_ratio_threshold=0.0),
    )
    server = RpcServer(config=config)
    compact_calls = 0

    def compact_spy(_config: AppConfig, *, lifetime) -> Any:
        nonlocal compact_calls
        compact_calls += 1
        raise AssertionError("compact must not be called when auto-trigger is disabled")

    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)

    asyncio.run(daemon_module._maybe_run_auto_compact(server, config))

    assert compact_calls == 0


@_requires_duckdb_lock
def test_auto_compact_skipped_when_ratio_below_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=999.0),
    )
    conn = _connect_schema(config)
    try:
        _seed_fresh_rows(conn)
    finally:
        conn.close()
    server = RpcServer(config=config)
    compact_calls = 0

    def compact_spy(_config: AppConfig, *, lifetime) -> Any:
        nonlocal compact_calls
        compact_calls += 1
        raise AssertionError("compact must not be called below threshold")

    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)

    original = server._database._open()
    try:
        asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
        assert server._database._connection is original
        assert server._last_bloat_ratio is not None
    finally:
        _close_server(server)

    assert compact_calls == 0
    assert server.compact_checks.begin() is None


def test_auto_compact_skipped_when_interval_not_elapsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=0.0, check_interval_hours=1),
    )
    server = RpcServer(config=config)
    decided = server.compact_checks.begin()
    assert decided is not None
    decided.decided = True
    server.compact_checks.finish(decided)
    compact_calls = 0

    def compact_spy(_config: AppConfig, *, lifetime) -> Any:
        nonlocal compact_calls
        compact_calls += 1
        raise AssertionError("compact must not be called before interval elapses")

    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)

    asyncio.run(daemon_module._maybe_run_auto_compact(server, config))

    assert compact_calls == 0


@_requires_duckdb_lock
def test_auto_compact_fires_on_dead_row_churn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _single_row_group_config(tmp_path, monkeypatch)
    _seed_single_row_group(config)
    # INSERT OR REPLACE leaves the replaced versions dead inside row groups
    # that still hold live rows: the churn behind every real bloat incident.
    conn = _native.duckdb_connect(str(config.db_path))
    try:
        for _ in range(3):
            conn.execute(
                "INSERT OR REPLACE INTO tool_call_embeddings "
                "SELECT * FROM tool_call_embeddings "
                f"WHERE tool_call_id IN "
                f"(SELECT 'tc' || i FROM range(0, {_SINGLE_ROW_GROUP_ROWS // 2}) t(i))"
            )
            conn.execute("CHECKPOINT")
    finally:
        conn.close()
    before = estimate_bloat_ratio(config.db_path, config)
    assert before.ratio >= DEFAULT_COMPACTION_BLOAT_THRESHOLD
    expected = _table_fingerprints(config.db_path)
    server = RpcServer(config=config)
    server._database.call("fixture", lambda conn: None)
    compact_results = []
    actual_compact = daemon_module.compact_owned

    def compact_spy(config_arg: AppConfig, *, lifetime) -> Any:
        result = actual_compact(config_arg, lifetime=lifetime)
        compact_results.append(result)
        return result

    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)

    try:
        asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
    finally:
        _close_server(server)

    after = estimate_bloat_ratio(config.db_path, config)
    assert len(compact_results) == 1
    assert after.ratio < DEFAULT_COMPACTION_BLOAT_THRESHOLD
    assert after.file_size < before.file_size
    assert compact_results[0].after.ratio == pytest.approx(after.ratio)
    assert _table_fingerprints(config.db_path) == expected
    # The cached bloat ratio (surfaced by CLI health notices) must be refreshed
    # to the post-compaction value, not left at the pre-compaction ratio — else
    # `daemon status` keeps warning about bloat the compaction already reclaimed.
    assert server._last_bloat_ratio == pytest.approx(compact_results[0].after.ratio)


@_requires_duckdb_lock
def test_auto_compact_check_does_not_compact_its_own_checkpoint_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live checkpoint leaves reusable blocks after an ordinary write.

    That checkpoint rewrites every row group a commit touched into fresh blocks
    before freeing the old ones, so after one ordinary write the file is about
    twice the live data while holding no dead rows. A check that counted the
    freed blocks compacted, and compaction leaves no free blocks, so the next
    write repeated it at every check.
    """
    compact_calls = 0

    def compact_spy(_config: AppConfig, *, lifetime) -> Any:
        nonlocal compact_calls
        compact_calls += 1
        raise CompactionError("compact must not run on checkpoint headroom")

    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)
    file_sizes = []
    fresh_live_bytes = []
    for cycle in range(3):
        # Each case starts without free blocks from an earlier checkpoint. A
        # reused file can reuse that tail and no longer exercise headroom.
        config = _single_row_group_config(tmp_path / str(cycle), monkeypatch)
        _seed_single_row_group(config)
        fresh = estimate_bloat_ratio(config.db_path, config)
        server = RpcServer(config=config)
        try:
            server._database.call("fixture", lambda conn: _rewrite_one_embedding(conn))
            original = server._database._connection
            assert original is not None
            original.execute("CHECKPOINT")
            asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
            file_sizes.append(config.db_path.stat().st_size)
            fresh_live_bytes.append(fresh.live_bytes)
            assert compact_calls == 0
            assert server._database._connection is original
            assert server._last_bloat_ratio == pytest.approx(fresh.ratio, abs=0.1)
        finally:
            _close_server(server)

    assert min(file_sizes) > DEFAULT_COMPACTION_BLOAT_THRESHOLD * max(fresh_live_bytes)


@_requires_duckdb_lock
def test_auto_compact_failure_does_not_crash_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=0.0, check_interval_hours=1),
    )
    conn = _connect_schema(config)
    conn.close()
    server = RpcServer(config=config)

    def fail_compact(_config: AppConfig, *, lifetime) -> Any:
        raise CompactionError("simulated compaction failure")

    monkeypatch.setattr(daemon_module, "compact_owned", fail_compact)

    try:
        asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
    finally:
        _close_server(server)

    retry = server.compact_checks.monitor_delay()
    assert retry is not None and 0 < retry <= 300


@_requires_duckdb_lock
def test_auto_compact_releases_and_reopens_db_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=0.0, check_interval_hours=1),
    )
    conn = _connect_schema(config)
    conn.close()
    server = RpcServer(config=config)
    original_conn = server._database._open()
    observed_closed_during_compact: list[bool] = []

    def estimate_spy(_db_path: Path, _config: AppConfig, *, lifetime) -> Any:
        # file_size must clear CompactionConfig.min_bytes, or the size floor
        # short-circuits before the ratio is ever compared.
        return SimpleNamespace(ratio=2.0, file_size=8 * 1024 * 1024 * 1024)

    def compact_spy(_config: AppConfig, *, lifetime) -> Any:
        observed_closed_during_compact.append(server._database._connection is None)
        return SimpleNamespace(after=SimpleNamespace(ratio=1.0))

    monkeypatch.setattr(daemon_module, "estimate_bloat_ratio_owned", estimate_spy)
    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)

    try:
        asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
        assert observed_closed_during_compact == [True]
        assert server._database._connection is not None
        assert server._database._connection is not original_conn
        assert server._database._connection.execute("SELECT 1").fetchone() == (1,)
    finally:
        _close_server(server)


@_requires_duckdb_lock
def test_auto_compact_clears_bloat_ratio_below_min_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Databases below min_bytes are skipped by auto-compact, so they must not
    cache a block-granularity ratio that triggers false auto-compact notices."""
    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(
            min_bytes=256 * 1024 * 1024, bloat_ratio_threshold=1.5, check_interval_hours=1
        ),
    )
    conn = _connect_schema(config)
    conn.close()
    server = RpcServer(config=config)
    server._last_bloat_ratio = 3.1

    original = server._database._open()
    original.execute("CREATE TABLE dirty AS SELECT 1 AS value")
    wal = Path(f"{config.db_path}.wal")
    dirty = wal.stat().st_size
    try:
        asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
        assert server._last_bloat_ratio is None
        assert wal.stat().st_size == dirty > 0
        assert server._database._connection is original
    finally:
        _close_server(server)


def test_folded_storage_matches_separate_block_and_row_counts(tmp_path: Path) -> None:
    """Compare the ratio against independent scans, including overflow and dead rows."""
    from recall.db.lease import StandaloneLifetime
    from recall.services.compaction import estimate_bloat_ratio_on

    path = tmp_path / "counts.duckdb"
    with _native.duckdb_connect(str(path)) as conn:
        conn.execute("""
            CREATE TABLE sample AS
            SELECT i, [i, i]::FLOAT[2] AS v,
                   CASE WHEN i < 8 THEN repeat(md5(i::VARCHAR), 12000) END AS payload
            FROM range(10000) t(i)
        """)
        conn.execute("CHECKPOINT")
        conn.execute("DELETE FROM sample WHERE i >= 8000")
        block_size, used = conn.execute("""
            SELECT block_size, used_blocks FROM pragma_database_size()
            WHERE database_name=current_database()
        """).fetchall()[0]
        blocks = conn.execute("""
            SELECT count(*) FROM (
                SELECT block_id AS id FROM pragma_storage_info('sample')
                UNION SELECT unnest(additional_block_ids) FROM pragma_storage_info('sample')
            ) WHERE id >= 0
        """).fetchall()[0][0]
        physical = conn.execute("""
            SELECT min(n) FROM (
                SELECT sum(count) AS n FROM pragma_storage_info('sample')
                WHERE segment_type != 'VALIDITY' GROUP BY column_name
            )
        """).fetchall()[0][0]
        assert physical == 10000
        expected = int(blocks * block_size * (8000 / physical))
        with StandaloneLifetime().lease(conn) as lease:
            stats = estimate_bloat_ratio_on(lease, path)
        assert stats.live_bytes == expected
        assert stats.ratio == used * block_size / expected


def test_auto_compact_rechecks_high_estimate_before_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _single_row_group_config(tmp_path, monkeypatch)
    _seed_single_row_group(config)
    fresh = estimate_bloat_ratio(config.db_path, config)
    server = RpcServer(config=config)
    original = server._database._open()
    monkeypatch.setattr(
        daemon_module, "estimate_bloat_ratio_on", lambda *_: replace(fresh, ratio=3.0)
    )
    monkeypatch.setattr(
        daemon_module,
        "compact_owned",
        lambda *a, **kw: pytest.fail("stale estimate triggered rebuild"),
    )
    try:
        asyncio.run(daemon_module._maybe_run_auto_compact(server, config))
        assert server._last_bloat_ratio == fresh.ratio
        assert server._database._connection is not original
        assert server._database.call("health", lambda c: c.execute("SELECT 1").fetchone()) == (1,)
    finally:
        _close_server(server)


def test_recovery_interrupts_background_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.core.read_cancellation import check_read_cancelled
    from recall.db.lease import DbLease

    config = _single_row_group_config(tmp_path, monkeypatch)
    _connect_schema(config).close()
    server = RpcServer(config=config)
    started = threading.Event()
    finish = threading.Event()

    def estimate(lease: DbLease, path: Path) -> None:
        started.set()
        for _ in range(600):
            if finish.wait(0.005):
                break
            check_read_cancelled()
        pytest.fail("recovery failed to cancel estimate")

    monkeypatch.setattr(daemon_module, "estimate_bloat_ratio_on", estimate)

    async def run() -> None:
        tick = asyncio.create_task(daemon_module._maybe_run_auto_compact(server, config))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            with pytest.raises(duckdb.CatalogException):
                await asyncio.wait_for(
                    server._writer_call(
                        lambda: server._database.call(
                            "bad statement", lambda c: c.execute("INSERT INTO missing VALUES (1)")
                        ),
                        "failed write",
                    ),
                    2,
                )
            await tick
            assert await server._run_readonly_on(
                lambda lease: lease.call("health", lambda c: c.execute("SELECT 1").fetchone())
            ) == (1,)
        finally:
            finish.set()
            await tick
            await server.stop()

    asyncio.run(run())


def test_cancel_waits_for_maintenance_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(
        tmp_path, monkeypatch, compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=0)
    )
    _connect_schema(config).close()
    server = RpcServer(config=config)
    entered = threading.Event()
    release = threading.Event()

    def compact(*args, **kwargs):
        entered.set()
        if not release.wait(3):
            pytest.fail("maintenance was never released")
        raise CompactionError("simulated failure before replacement")

    monkeypatch.setattr(daemon_module, "compact_owned", compact)

    async def run() -> None:
        tick = asyncio.create_task(daemon_module._maybe_run_auto_compact(server, config))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            tick.cancel()
            await asyncio.sleep(0)
            assert not tick.done()
            assert server._write_lock.locked()
            assert server._database._connection is None
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await tick
            assert server._database._connection is not None
            assert not server._write_lock.locked()
        finally:
            release.set()
            await server.stop()

    asyncio.run(run())


@_requires_duckdb_lock
@pytest.mark.parametrize("monitored", [False, True])
def test_run_cycle_warns_when_compact_check_does_not_finish(
    socket_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    monitored: bool,
) -> None:
    config = _config(socket_dir, monkeypatch, compaction=CompactionConfig(min_bytes=0))
    server = RpcServer(config=config)

    def failed_estimate(*args: Any) -> None:
        raise duckdb.OutOfMemoryException("simulated pressure")

    monkeypatch.setattr(daemon_module, "estimate_bloat_ratio_on", failed_estimate)

    async def run() -> None:
        monitor = asyncio.create_task(server._compact_monitor()) if monitored else None
        try:
            await server.run_cycle({"once": True, "embed": False})
        finally:
            if monitor is not None:
                server._shutdown_event.set()
                await monitor

    asyncio.run(run())
    assert [
        record.message
        for record in caplog.records
        if record.levelname == "WARNING" and "auto-compact: check did not finish" in record.message
    ] == ["auto-compact: check did not finish; it will be tried again"]


@pytest.mark.parametrize("ending", ["client_leaves", "writer_fails", "estimate_fails", "refused"])
def test_unfinished_check_is_retried_before_the_next_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ending: str,
) -> None:
    """A check that never reached a decision runs again within minutes, not after the interval."""
    from recall.core.read_cancellation import check_read_cancelled
    from recall.db.lease import DbLease
    from recall.services.compaction import estimate_bloat_ratio_on

    config = _config(
        tmp_path,
        monkeypatch,
        compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=0.0, check_interval_hours=6),
    )
    _connect_schema(config).close()
    server = RpcServer(config=config)
    clock = 1000.0
    server.compact_checks = CompactCheckSchedule(6 * 3600, clock=lambda: clock)
    started = threading.Event()
    compactions = 0

    def interrupted_estimate(lease: DbLease, path: Path) -> Any:
        if ending == "estimate_fails":
            raise duckdb.OutOfMemoryException("simulated pressure")
        if ending == "refused":
            return estimate_bloat_ratio_on(lease, path)
        started.set()
        for _ in range(600):
            threading.Event().wait(0.005)
            check_read_cancelled()
        pytest.fail("the estimate was never interrupted")

    def compact_spy(_config: AppConfig, *, lifetime) -> Any:
        nonlocal compactions
        compactions += 1
        return SimpleNamespace(after=SimpleNamespace(ratio=1.0))

    monkeypatch.setattr(daemon_module, "compact_owned", compact_spy)

    async def run() -> None:
        nonlocal clock
        monitor = asyncio.create_task(server._compact_monitor())
        try:
            with monkeypatch.context() as broken:
                broken.setattr(daemon_module, "estimate_bloat_ratio_on", interrupted_estimate)
                if ending == "refused":
                    broken.setattr(server, "_storage_maintenance_running", lambda: True)
                tick = asyncio.create_task(daemon_module._maybe_run_auto_compact(server, config))
                if ending == "client_leaves":
                    assert await asyncio.to_thread(started.wait, 2)
                    tick.cancel()
                elif ending == "writer_fails":
                    assert await asyncio.to_thread(started.wait, 2)
                    with pytest.raises(duckdb.CatalogException):
                        await server._writer_call(
                            lambda: server._database.call(
                                "bad statement",
                                lambda c: c.execute("INSERT INTO missing VALUES (1)"),
                            ),
                            "failed write",
                        )
                await asyncio.gather(tick, return_exceptions=True)
            assert compactions == 0

            clock += 299
            await daemon_module._maybe_run_auto_compact(server, config)
            assert compactions == 0
            clock += 2
            await daemon_module._maybe_run_auto_compact(server, config)
            assert compactions == 1

            # That one decided, so the interval applies again.
            clock += 6 * 3600 - 1
            await daemon_module._maybe_run_auto_compact(server, config)
            assert compactions == 1
            clock += 2
            await daemon_module._maybe_run_auto_compact(server, config)
            assert compactions == 2
            assert any(
                record.levelname == "WARNING"
                and record.message == "auto-compact: check did not finish; it will be tried again"
                for record in caplog.records
            )
        finally:
            server._shutdown_event.set()
            await monitor
            await server.stop()

    asyncio.run(run())


def test_unfinished_checks_back_off_to_the_interval_and_a_decision_resets() -> None:
    clock = 0.0
    checks = CompactCheckSchedule(3600, clock=lambda: clock)
    delays = []
    for decided in (False, False, False, False, False, False, True, False):
        check = checks.begin()
        assert check is not None
        # A second caller, even one that finds the check due, cannot overlap it.
        assert checks.begin() is None
        assert checks.monitor_delay() is None
        check.decided = decided
        delays.append(checks.finish(check))
        assert checks.begin() is None
        clock += delays[-1]
    assert delays == [300, 600, 1200, 2400, 3600, 3600, 3600, 300]


def test_monitor_retries_a_check_that_another_caller_left_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The monitor sleeps for hours, so an interrupted daemon run has to wake it."""
    config = _config(tmp_path, monkeypatch)
    server = RpcServer(config=config)
    monkeypatch.setattr("recall.services.compact_schedule._FIRST_RETRY_SECONDS", 0.05)
    checks = server.compact_checks

    async def run() -> None:
        retried = asyncio.Event()

        async def check_spy(state: RpcServer, _config: AppConfig) -> None:
            check = state.compact_checks.begin()
            assert check is not None
            check.decided = True
            state.compact_checks.finish(check)
            retried.set()

        monkeypatch.setattr(daemon_module, "_maybe_run_auto_compact", check_spy)
        monitor = asyncio.create_task(server._compact_monitor())
        try:
            await asyncio.sleep(0)
            interrupted = checks.begin()
            assert interrupted is not None
            checks.finish(interrupted)
            await asyncio.wait_for(retried.wait(), 5)
        finally:
            server._shutdown_event.set()
            await monitor
            await server.stop()

    asyncio.run(run())


@_requires_duckdb_lock
def test_resident_startup_failed_daemon_run_warns_and_retries(
    socket_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failing daemon_run during resident startup emits the unified warning and still retries."""
    from recall.core.rpc_client import RpcClient
    from recall.services.compaction import BloatStats

    base = _config(
        socket_dir,
        monkeypatch,
        compaction=CompactionConfig(min_bytes=0, bloat_ratio_threshold=2.0, check_interval_hours=6),
    )
    config = replace(base, daemon=replace(base.daemon, embed=False))
    _connect_schema(config).close()
    monkeypatch.setattr("recall.services.compact_schedule._FIRST_RETRY_SECONDS", 0.05)

    gc_started = threading.Event()
    gc_release = threading.Event()

    def blocked_gc(_cfg: AppConfig) -> None:
        gc_started.set()
        assert gc_release.wait(10), "startup snapshot GC was never released"

    attempts = 0
    retried = threading.Event()

    def estimate_then_succeed(_lease: Any, _path: Path) -> BloatStats:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise duckdb.OutOfMemoryException("simulated pressure")
        retried.set()
        return BloatStats(
            file_size=1024, used_bytes=1024, live_bytes=1024, ratio=1.0, block_size=262144
        )

    monkeypatch.setattr(daemon_module, "run_startup_snapshot_gc", blocked_gc)
    monkeypatch.setattr(daemon_module, "estimate_bloat_ratio_on", estimate_then_succeed)

    server = RpcServer(config=config)

    def send_daemon_run() -> Any:
        client = RpcClient(config)
        client.connect(auto_fork=False)
        try:
            return client.call("recall.daemon_run", {"once": True, "embed": False})
        finally:
            client.close()

    async def run() -> None:
        daemon_task = asyncio.create_task(server.start(watch=False))
        try:
            assert await asyncio.to_thread(gc_started.wait, 10)
            response = await asyncio.to_thread(send_daemon_run)
            assert response["index_summary"]["failed"] == 0
            assert attempts == 1
            gc_release.set()
            assert await asyncio.to_thread(retried.wait, 10)
            assert attempts == 2
        finally:
            gc_release.set()
            server._shutdown_event.set()
            await asyncio.wait_for(daemon_task, 10)

    asyncio.run(run())
    assert [
        record.message
        for record in caplog.records
        if record.levelname == "WARNING" and "auto-compact: check did not finish" in record.message
    ] == ["auto-compact: check did not finish; it will be tried again"]
