from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest
from recall import _native
from recall.db.fts_sidecar import (
    KEYWORD_SYNC_LOCK_WAIT_S,
    FtsSidecarUnavailableError,
    initialize_sidecar,
    open_sidecar,
    probe_sqlite_fts5_support,
    search_messages_fts,
    upsert_message_fts,
)


def test_open_sidecar_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "recall.fts.sqlite"
    first = open_sidecar(path)
    first.close()

    second = open_sidecar(path)
    second.close()


def test_req_fts_sidecar_018_startup_open_bounds_held_lock(tmp_path: Path) -> None:
    path = tmp_path / "keywords.sqlite"
    open_sidecar(path).close()

    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        with pytest.raises(sqlite3.OperationalError) as caught:
            initialize_sidecar(
                path, lambda _conn, _existed: None, lock_wait_s=KEYWORD_SYNC_LOCK_WAIT_S
            )
        elapsed = time.monotonic() - started

    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert elapsed < 1.5, f"startup open waited {elapsed:.3f}s for a held lock"


def test_probe_raises_when_fts5_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 42, 0))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.42.0")

    with pytest.raises(FtsSidecarUnavailableError) as exc_info:
        probe_sqlite_fts5_support()

    message = str(exc_info.value)
    assert "3.43" in message
    assert 'backend = "duckdb"' in message


def test_fingerprint_schema_rejects_prior_writers_even_for_existing_ids(tmp_path: Path) -> None:
    conn = open_sidecar(tmp_path / "keywords.sqlite")
    try:
        upsert_message_fts(conn, "m", "needle", "")
        before = conn.execute("SELECT hex(block) FROM message_fts_data WHERE id=1").fetchone()
        for key in ("m", "another"):
            with pytest.raises(sqlite3.IntegrityError, match="fingerprint-aware"), conn:
                conn.execute(
                    "INSERT OR IGNORE INTO message_fts_rowid(message_id) VALUES (?)", [key]
                )
        assert (
            conn.execute("SELECT hex(block) FROM message_fts_data WHERE id=1").fetchone() == before
        )
    finally:
        conn.close()


def test_legacy_open_requires_explicit_initialization_without_mutation(tmp_path: Path) -> None:
    path = tmp_path / "keywords.sqlite"
    with _native.sqlite_connect(path) as conn:
        conn.execute(
            "CREATE TABLE message_fts_rowid(rowid INTEGER PRIMARY KEY, message_id TEXT UNIQUE)"
        )
    before = path.read_bytes()
    with pytest.raises(FtsSidecarUnavailableError, match="explicit canonical initialization"):
        open_sidecar(path)
    assert path.read_bytes() == before


def test_initialization_recovers_corruption_reported_on_first_use(tmp_path: Path) -> None:
    path = tmp_path / "keywords.sqlite"
    with closing(open_sidecar(path)) as conn:
        upsert_message_fts(conn, "m", "needle", "")
        with conn:
            conn.execute("UPDATE message_fts_data SET block=x'00' WHERE id > 10")
    before = path.read_bytes()

    def initialize(conn: sqlite3.Connection, _existed: bool) -> list[str]:
        hits = search_messages_fts(conn, "needle", ["content"], 10)
        if not hits:
            upsert_message_fts(conn, "m", "needle", "")
            hits = search_messages_fts(conn, "needle", ["content"], 10)
        return [key for key, _ in hits]

    assert initialize_sidecar(path, initialize) == ["m"]
    retained = list(tmp_path.glob("keywords.sqlite.corrupt-*/keywords.sqlite"))
    assert len(retained) == 1
    assert retained[0].read_bytes() == before


def test_initialization_does_not_rebuild_for_callers_sql_error(tmp_path: Path) -> None:
    path = tmp_path / "keywords.sqlite"
    with closing(open_sidecar(path)) as conn:
        upsert_message_fts(conn, "m", "needle", "")
    before = path.read_bytes()

    def initialize(conn: sqlite3.Connection, _existed: bool) -> None:
        conn.execute("SELECT * FROM unrelated_missing_table")

    with pytest.raises(sqlite3.OperationalError, match="unrelated_missing_table"):
        initialize_sidecar(path, initialize)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("keywords.sqlite.corrupt-*"))
