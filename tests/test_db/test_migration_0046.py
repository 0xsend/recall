"""REQ-MIG-014 schema-46 migration transaction and fresh bootstrap."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import duckdb
import pytest
from recall.db.lease import StandaloneLifetime
from recall.db.migrations import get_migrations, table_exists
from recall.db.schema import ensure_schema, get_schema_version


def _version_45(conn: duckdb.DuckDBPyConnection) -> None:
    ensure_schema(conn, embed_dim=2)
    conn.execute("DROP TABLE semantic_repair_queue")
    conn.execute("ALTER TABLE runtime_state DROP COLUMN semantic_audit_version")
    conn.execute("ALTER TABLE runtime_state DROP COLUMN semantic_audit_cursor")
    conn.execute("UPDATE schema_version SET version = 45")
    conn.execute("INSERT INTO message_embeddings VALUES ('legacy-message', NULL, [0.25, 0.5])")
    conn.execute("INSERT INTO tool_call_embeddings VALUES ('legacy-tool', [0.75, 1.0])")
    conn.execute("UPDATE runtime_state SET last_index_total = 7")


def test_migration_0046_is_additive_and_replay_preserves_progress(tmp_path: Path) -> None:
    db = tmp_path / "index.duckdb"
    with duckdb.connect(str(db)) as conn:
        _version_45(conn)

    with duckdb.connect(str(db)) as conn:
        ensure_schema(conn, embed_dim=2)
        assert get_schema_version(conn) == 46
        assert conn.execute("SELECT * FROM message_embeddings").fetchall() == [
            ("legacy-message", None, (0.25, 0.5))
        ]
        assert conn.execute("SELECT * FROM tool_call_embeddings").fetchall() == [
            ("legacy-tool", (0.75, 1.0))
        ]
        assert conn.execute("SELECT * FROM semantic_repair_queue").fetchall() == []
        assert conn.execute(
            "SELECT last_index_total, semantic_audit_version, semantic_audit_cursor "
            "FROM runtime_state"
        ).fetchone() == (7, 0, None)
        assert conn.execute(
            "SELECT migration_id FROM schema_migrations WHERE migration_id LIKE '0046%'"
        ).fetchall() == [("0046_semantic_repair",)]
        conn.execute("UPDATE runtime_state SET semantic_audit_cursor = 'saved'")

        migration = next(
            migration for migration in get_migrations() if migration.target_version == 46
        )
        with StandaloneLifetime().lease(conn) as lease:
            assert migration.upgrade(lease)
        assert conn.execute("SELECT semantic_audit_cursor FROM runtime_state").fetchone() == (
            "saved",
        )
        assert conn.execute(
            "SELECT count(*) FROM schema_version WHERE version = 46"
        ).fetchone() == (1,)


def test_migration_0046_rolls_back_ddl_with_the_version_on_audit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "index.duckdb"
    with duckdb.connect(str(db)) as conn:
        _version_45(conn)
        module = import_module("recall.db.migrations.0046_semantic_repair")

        def refuse_audit(conn: duckdb.DuckDBPyConnection, migration_id: str) -> None:
            raise RuntimeError("test audit failure")

        with monkeypatch.context() as patch:
            patch.setattr(module, "record_migration_audit", refuse_audit)
            with pytest.raises(RuntimeError, match="test audit failure"):
                ensure_schema(conn, embed_dim=2)

    with duckdb.connect(str(db)) as conn:
        assert get_schema_version(conn) == 45
        assert not table_exists(conn, "semantic_repair_queue")
        with pytest.raises(duckdb.BinderException, match="semantic_audit_cursor"):
            conn.execute("SELECT semantic_audit_cursor FROM runtime_state")
        ensure_schema(conn, embed_dim=2)
        assert get_schema_version(conn) == 46


def test_fresh_schema_46_starts_with_audit_applied() -> None:
    with duckdb.connect() as conn:
        ensure_schema(conn)
        assert conn.execute(
            "SELECT semantic_audit_version, semantic_audit_cursor FROM runtime_state"
        ).fetchone() == (1, None)
        assert conn.execute("SELECT count(*) FROM semantic_repair_queue").fetchone() == (0,)
