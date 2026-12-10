from __future__ import annotations

import duckdb
import pytest
from recall import _native
from recall.db.lease import StandaloneLifetime
from recall.db.migrations import get_migrations, run_pending_migrations
from recall.db.schema import SCHEMA_VERSION, get_schema_version


def _legacy(path, *, reject_version=False):
    conn = _native.duckdb_connect(str(path))
    version_constraint = "CHECK (version <= 32)" if reject_version else ""
    conn.execute(f"CREATE TABLE schema_version (version INTEGER PRIMARY KEY {version_constraint})")
    conn.execute("INSERT INTO schema_version VALUES (32)")
    conn.execute("CREATE TABLE runtime_state (singleton BOOLEAN PRIMARY KEY)")
    conn.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL, "
        "source_path TEXT UNIQUE NOT NULL, source_session_id TEXT)"
    )
    conn.execute("CREATE INDEX idx_sessions_source ON sessions(source)")
    conn.execute(
        "INSERT INTO sessions (id, source, source_path, source_session_id)"
        " VALUES ('retained', 'claude_code', '/shared', 'native')"
    )
    conn.execute("CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT, content TEXT)")
    conn.execute("INSERT INTO messages VALUES ('child', 'retained', 'preserved content')")
    return conn


_IDENTITY = "SELECT id, source, source_path, source_session_id FROM sessions ORDER BY id"


def test_source_path_migration_preserves_rows_and_source_uniqueness_after_restart(tmp_path):
    path = tmp_path / "recall.duckdb"
    with _legacy(path) as conn:
        before = conn.execute(_IDENTITY).fetchall()
        run_pending_migrations(conn, 32)
        assert get_schema_version(conn) == SCHEMA_VERSION
        assert conn.execute(_IDENTITY).fetchall() == before
        assert conn.execute("SELECT * FROM messages").fetchall() == [
            ("child", "retained", "preserved content")
        ]
        migration = next(m for m in get_migrations() if m.id == "0035_source_path_identity")
        with StandaloneLifetime().lease(conn) as lease:
            assert migration.upgrade(lease)
        run_pending_migrations(conn, 32)
        assert conn.execute(
            "SELECT migration_id FROM schema_migrations ORDER BY migration_id"
        ).fetchall() == [
            ("0035_source_path_identity",),
            ("0036_usage_file_identity",),
            ("0041_daemon_index_repair",),
            ("0042_claude_response_usage",),
            ("0043_utc_timestamps",),
            ("0044_session_lineage",),
            ("0045_session_pending_embeds",),
            ("0046_semantic_repair",),
        ]
    with _native.duckdb_connect(str(path)) as reopened:
        reopened.execute(
            "INSERT INTO sessions (id, source, source_path, source_session_id)"
            " VALUES ('other', 'codex', '/shared', 'native')"
        )
        with pytest.raises(duckdb.ConstraintException):
            reopened.execute(
                "INSERT INTO sessions (id, source, source_path, source_session_id)"
                " VALUES ('duplicate', 'codex', '/shared', NULL)"
            )
        assert reopened.execute("SELECT id FROM sessions ORDER BY id").fetchall() == [
            ("other",),
            ("retained",),
        ]


def test_source_path_migration_rolls_back_all_ddl_if_version_advance_fails(tmp_path):
    with _legacy(tmp_path / "recall.duckdb", reject_version=True) as conn:
        run_pending_migrations(conn, 32)
        assert get_schema_version(conn) == 32
        assert conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone() == (0,)
        assert conn.execute(_IDENTITY).fetchall() == [
            ("retained", "claude_code", "/shared", "native")
        ]
        with pytest.raises(duckdb.ConstraintException):
            conn.execute(
                "INSERT INTO sessions (id, source, source_path, source_session_id)"
                " VALUES ('other', 'codex', '/shared', NULL)"
            )
        assert conn.execute("SELECT * FROM messages").fetchall() == [
            ("child", "retained", "preserved content")
        ]
