from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from recall import _native
from recall.db import RecallLockError, advisory_lock


def _probe_advisory_lock(lock_path: Path) -> subprocess.CompletedProcess[str]:
    script = """
import sys
from pathlib import Path

from recall.db import RecallLockError, advisory_lock

try:
    with advisory_lock(Path(sys.argv[1])):
        pass
except RecallLockError:
    raise SystemExit(23)
"""
    return subprocess.run(
        [sys.executable, "-c", script, str(lock_path)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_advisory_lock_reentrant_same_thread(tmp_path: Path) -> None:
    lock_path = tmp_path / "recall.lock"

    with advisory_lock(lock_path), advisory_lock(lock_path):
        pass

    result = _probe_advisory_lock(lock_path)

    assert result.returncode == 0, result.stderr


def test_advisory_lock_blocks_other_process(tmp_path: Path) -> None:
    lock_path = tmp_path / "recall.lock"

    with advisory_lock(lock_path):
        result = _probe_advisory_lock(lock_path)

    assert result.returncode == 23, result.stderr


def test_advisory_lock_blocks_cross_thread_in_same_process(tmp_path: Path) -> None:
    lock_path = tmp_path / "recall.lock"
    first_holding_lock = threading.Event()
    release_first = threading.Event()
    second_done = threading.Event()
    second_acquired_lock: list[bool] = []
    thread_errors: list[BaseException] = []

    def hold_lock() -> None:
        try:
            with advisory_lock(lock_path):
                first_holding_lock.set()
                if not release_first.wait(timeout=5):
                    raise TimeoutError("timed out waiting to release advisory lock")
        except BaseException as err:
            thread_errors.append(err)

    def contend_for_lock() -> None:
        try:
            if not first_holding_lock.wait(timeout=5):
                raise TimeoutError("timed out waiting for first advisory lock holder")
            with advisory_lock(lock_path):
                second_acquired_lock.append(True)
        except RecallLockError:
            pass
        except BaseException as err:
            thread_errors.append(err)
        finally:
            second_done.set()

    first = threading.Thread(target=hold_lock)
    second = threading.Thread(target=contend_for_lock)
    first.start()
    try:
        assert first_holding_lock.wait(timeout=5)
        second.start()
        assert second_done.wait(timeout=5)
    finally:
        release_first.set()
        first.join(timeout=5)
        second.join(timeout=5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert thread_errors == []
    assert second_acquired_lock == []


def test_runtime_pragmas_bound_native_workers_and_allocator_retention(tmp_path: Path) -> None:
    import duckdb as duckdb
    from recall.core.config import (
        AppConfig,
        CliConfig,
        DaemonConfig,
        EmbeddingConfig,
        FtsConfig,
    )
    from recall.db.connection import _apply_runtime_pragmas

    config = AppConfig(
        data_dir=tmp_path,
        db_path=tmp_path / "recall.duckdb",
        lock_path=tmp_path / "recall.lock",
        config_path=tmp_path / "config.toml",
        fts=FtsConfig(),
        embedding=EmbeddingConfig(),
        daemon=DaemonConfig(),
        cli=CliConfig(),
    )
    for initial, expected in ((1, 1), (2, 2), (32, 4)):
        with _native.duckdb_connect(":memory:", config={"threads": initial}) as conn:
            _apply_runtime_pragmas(conn, config)
            assert conn.execute(
                "SELECT current_setting('disabled_compression_methods')"
            ).fetchone() == ("Roaring",)
            assert conn.execute("SELECT current_setting('threads')").fetchone() == (expected,)
            assert conn.execute(
                "SELECT current_setting('allocator_flush_threshold'), "
                "current_setting('allocator_bulk_deallocation_flush_threshold')"
            ).fetchone() == ("1MiB", "1.0 MiB")


def test_registered_relation_handles_undrained_fetchone_and_aborted_transaction() -> None:
    import gc
    import weakref

    import duckdb
    import pyarrow as pa
    import pytest
    from recall.db.connection import registered_relation

    with _native.duckdb_connect(":memory:") as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO items VALUES (1)")

        # Undrained single-row fetchone() before register() and inside body must not fail.
        assert conn.execute("SELECT id FROM items LIMIT 1").fetchone() == (1,)
        with registered_relation(conn, "_test_items", pa.table({"id": [2]})):
            assert conn.execute("SELECT id FROM _test_items LIMIT 1").fetchone() == (2,)
            conn.execute("INSERT INTO items SELECT id FROM _test_items")

        # Aborted transaction must preserve the primary ConstraintException rather than
        # masking it with TransactionException from unregister(); ROLLBACK must release
        # both the temporary view and the Python Arrow table reference.
        duplicate = pa.table({"id": [1]})
        table_ref = weakref.ref(duplicate)
        conn.execute("BEGIN")
        with (
            pytest.raises(duckdb.ConstraintException),
            registered_relation(conn, "_test_dup", duplicate),
        ):
            del duplicate
            conn.execute("INSERT INTO items SELECT id FROM _test_dup")
        conn.execute("ROLLBACK")
        gc.collect()
        assert table_ref() is None
        with pytest.raises(duckdb.CatalogException):
            conn.execute("SELECT * FROM _test_dup").fetchall()


def test_batched_read_batches_aborts_tail_and_preserves_primary_error() -> None:
    import duckdb
    import pyarrow as pa
    import pytest
    from recall.db.connection import batched_read_batches, registered_relation

    with _native.duckdb_connect(":memory:") as conn:
        conn.execute("CREATE TABLE nums (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO nums SELECT i FROM range(20) t(i)")

        # Early exit inside an explicit write transaction discards unread rows without
        # aborting the transaction and leaves conn clean for a subsequent register().
        conn.execute("BEGIN")
        conn.execute("INSERT INTO nums VALUES (100)")
        seen: list[int] = []
        with batched_read_batches(conn, "SELECT id FROM nums ORDER BY id", [], 3) as batches:
            first = next(batches)
            seen.extend(int(row[0]) for row in first)
        assert seen == [0, 1, 2]
        with registered_relation(conn, "_after_batch", pa.table({"id": [101]})):
            conn.execute("INSERT INTO nums SELECT id FROM _after_batch")
        conn.execute("COMMIT")
        assert conn.execute("SELECT COUNT(*) FROM nums WHERE id >= 100").fetchone() == (2,)

        # A primary error that aborts the transaction must not be masked by abort() cleanup.
        conn.execute("BEGIN")
        with (
            pytest.raises(duckdb.InvalidInputException, match="boom"),
            batched_read_batches(
                conn,
                "SELECT CASE WHEN i > 2050 THEN error('boom') ELSE i END FROM range(5000) t(i)",
                [],
                100,
            ) as batches,
        ):
            for _ in batches:
                pass
        conn.execute("ROLLBACK")
