"""Abrupt process death exercises actual WAL replay and matching-backup recovery."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb as duckdb
import pytest
from recall import _native
from recall.core.config import AppConfig
from recall.services.coordinator import set_paused
from recall.services.index_migration import migration_status, rollback_migration
from recall.services.rpc_server import RpcServer

_CHILD = r"""
import asyncio, json, os, sys
from pathlib import Path
import duckdb as duckdb
from recall import _native
from recall.core.config import AppConfig
from recall.services import index_migration
from recall.services.recovery_admission import RecoveryAdmission
from recall.services.rpc_server import RpcServer

cfg = AppConfig.load()
phase = sys.argv[1]
server = RpcServer(config=cfg)
server._database.call("fixture", lambda conn: None)
real_transition = index_migration.perform_storage_transition_owned
real_connect = duckdb.connect
real_storage_connect = RecoveryAdmission.open_preserving

def die(conn):
    row = conn.execute("SELECT backup_path, storage_attempt FROM index_migration_jobs").fetchone()
    with (cfg.data_dir / 'interruption.json').open('w') as handle:
        json.dump({'phase':phase, 'backup_path':row[0], 'attempt':row[1]}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os._exit(23)

class ObservedConnection:
    def __init__(self, conn): self.conn = conn
    def __enter__(self): return self
    def __exit__(self, *args): return self.conn.__exit__(*args)
    def close(self): self.conn.close()
    def execute(self, sql, *args):
        result = self.conn.execute(sql, *args)
        if 'storage_attempt = storage_attempt + 1' in sql:
            die(self.conn)
        return result

def transition(config, *, lifetime):
    if phase == 'before':
        with real_connect(str(config.db_path), read_only=True) as conn: die(conn)
    if phase == 'wal':
        def observe_storage(admission, **kwargs):
            conn = real_storage_connect(admission, **kwargs)
            return ObservedConnection(conn) if kwargs.get('storage_target') else conn
        RecoveryAdmission.open_preserving = observe_storage
    real_transition(config, lifetime=lifetime)
    if phase == 'after':
        with real_connect(str(config.db_path), read_only=True) as conn: die(conn)
    raise AssertionError('interruption point was not reached')

index_migration.perform_storage_transition_owned = transition
asyncio.run(server._run_storage_maintenance())
"""


@pytest.mark.parametrize("phase", ["before", "wal", "after"])
def test_storage_interruption_resumes_original_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    config_file = tmp_path / "config.toml"
    config_file.write_text("[daemon]\nembed=false\n[embedding.context]\nmode='template'\n")
    monkeypatch.setenv("RECALL_DATA_DIR", str(data))
    monkeypatch.setenv("RECALL_CONFIG_PATH", str(config_file))
    cfg = AppConfig.load()
    with _native.duckdb_connect(
        str(cfg.db_path), config={"storage_compatibility_version": "v1.0.0"}
    ) as conn:
        conn.execute("CREATE TABLE owned_marker AS SELECT 73 AS value")
    set_paused(cfg, True)
    child = subprocess.run(
        [sys.executable, "-c", _CHILD, phase],
        capture_output=True,
        text=True,
        timeout=15,
        env=os.environ.copy(),
    )
    (tmp_path / "child.stdout").write_text(child.stdout)
    (tmp_path / "child.stderr").write_text(child.stderr)
    assert child.returncode == 23, child.stderr
    receipt = json.loads((data / "interruption.json").read_text())
    if phase == "wal":
        assert Path(str(cfg.db_path) + ".wal").stat().st_size > 0
        assert receipt["attempt"] == 1
    server = RpcServer(config=cfg)
    asyncio.run(server._maybe_begin_index_migration())
    status = server._database.call("fixture", lambda conn: migration_status(conn))
    assert status.phase == "idle"
    assert status.storage_version == "v1.2.0+"
    assert status.storage_attempt >= max(1, receipt["attempt"])
    assert status.backup_path == receipt["backup_path"]
    from recall.db.schema import INDEX_MIGRATION_VERSION

    assert status.applied_version == INDEX_MIGRATION_VERSION
    assert status.captured == 0
    assert server._database.call(
        "fixture", lambda conn: conn.execute("SELECT value FROM owned_marker").fetchone()
    ) == (73,)
    with server.database_maintenance():
        pass

    # Restore into another owned directory; retain the successfully resumed file.
    from dataclasses import replace
    from shutil import copy2, copytree

    rollback_dir = tmp_path / "rollback"
    rollback_dir.mkdir()
    rollback_config = replace(
        cfg,
        data_dir=rollback_dir,
        db_path=rollback_dir / "recall.duckdb",
        lock_path=rollback_dir / "recall.lock",
    )
    copy2(cfg.db_path, rollback_config.db_path)
    from tests.backup_access_guard import ForeignAccessGuard

    before = rollback_config.db_path.read_bytes()
    with monkeypatch.context() as patch:
        guard = ForeignAccessGuard(patch, cfg.data_dir)
        with pytest.raises(RuntimeError, match="foreign or unqualified"):
            rollback_migration(rollback_config, preserve=tmp_path / "failed-set")
        assert guard.attempts == []
        assert rollback_config.db_path.read_bytes() == before

    # A deliberate local copy and reference repair authorizes local recovery.
    local_backup = rollback_dir / "snapshots" / "original"
    copytree(receipt["backup_path"], local_backup)
    with _native.duckdb_connect(str(rollback_config.db_path)) as conn:
        conn.execute("UPDATE index_migration_jobs SET backup_path=?", [str(local_backup)])
    rollback_migration(rollback_config, preserve=tmp_path / "failed-set")
    with _native.duckdb_connect(str(rollback_config.db_path), read_only=True) as conn:
        restored = migration_status(conn)
        assert restored.phase == "idle"
        assert restored.storage_version == "v1.0.0+"
        assert conn.execute("SELECT value FROM owned_marker").fetchone() == (73,)
