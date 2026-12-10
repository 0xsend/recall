"""Schema 45 adds durable per-session pending counts (`session_pending_embeds`, REQ-MIG-013)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest
from recall import _native
from recall.core.config import (
    AppConfig,
    CliConfig,
    DaemonConfig,
    EmbeddingConfig,
    FtsConfig,
)
from recall.core.types import DaemonMode
from recall.db.lease import StandaloneLifetime
from recall.db.migrations import get_migrations, run_pending_migrations
from recall.db.pending_embeds import (
    MAX_BACKFILL_BUCKETS,
    PendingBackfillBudgetError,
)
from recall.db.schema import (
    SCHEMA_VERSION,
    ensure_schema,
    get_schema_version,
    recreate_embedding_tables,
)


def _independent_oracle(conn: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, int]]:
    """Independent partitioned anti-join recount used as the test oracle."""
    rows = conn.execute(
        """
        WITH msg_p AS (
            SELECT m.session_id, COUNT(*) AS cnt
            FROM messages m
            ANTI JOIN message_embeddings me ON me.message_id = m.id
            GROUP BY m.session_id
        ),
        tc_p AS (
            SELECT tc.session_id, COUNT(*) AS cnt
            FROM tool_calls tc
            ANTI JOIN tool_call_embeddings tce ON tce.tool_call_id = tc.id
            GROUP BY tc.session_id
        )
        SELECT COALESCE(msg_p.session_id, tc_p.session_id) AS sid,
               COALESCE(msg_p.cnt, 0) AS m,
               COALESCE(tc_p.cnt, 0) AS tc
        FROM msg_p
        FULL OUTER JOIN tc_p ON msg_p.session_id = tc_p.session_id
        WHERE COALESCE(msg_p.cnt, 0) > 0 OR COALESCE(tc_p.cnt, 0) > 0
        ORDER BY sid
        """
    ).fetchall()
    return {str(r[0]): (int(r[1]), int(r[2])) for r in rows}


def _stored_pending(conn: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, int]]:
    rows = conn.execute(
        "SELECT session_id, pending_messages, pending_tool_calls "
        "FROM session_pending_embeds ORDER BY session_id"
    ).fetchall()
    return {str(r[0]): (int(r[1]), int(r[2])) for r in rows}


def _configure_spill_and_limit(
    conn: duckdb.DuckDBPyConnection, limit: str, spill_dir: Path
) -> None:
    spill_dir.mkdir(parents=True, exist_ok=True)
    escaped = str(spill_dir).replace("'", "''")
    conn.execute(f"SET temp_directory = '{escaped}'")
    conn.execute(f"SET memory_limit = '{limit}'")
    conn.execute("SET threads = 2")


def _build_schema_44_db(path: Path, *, embed_dim: int = 4) -> duckdb.DuckDBPyConnection:
    conn = _native.duckdb_connect(str(path))
    ensure_schema(conn, embed_dim=embed_dim)
    conn.execute("DROP TABLE session_pending_embeds")
    conn.execute("DELETE FROM schema_migrations WHERE migration_id = '0045_session_pending_embeds'")
    conn.execute("DELETE FROM schema_version WHERE version > 44")
    conn.execute("INSERT OR IGNORE INTO schema_version(version) VALUES (44)")
    return conn


def _seed_session_rows(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
    *,
    num_messages: int,
    embedded_messages: int,
    num_tool_calls: int,
    embedded_tool_calls: int,
    embed_dim: int = 4,
    mtime: float = 100.0,
) -> None:
    conn.execute(
        "INSERT INTO sessions (id, source, source_path) VALUES (?, 'claude_code', ?)",
        [session_id, f"/tmp/{session_id}.jsonl"],
    )
    conn.execute(
        "INSERT INTO session_state (session_id, file_mtime, file_size, message_count, tool_count) "
        "VALUES (?, ?, 100, ?, ?)",
        [session_id, mtime, num_messages, num_tool_calls],
    )
    vec = [0.25] * embed_dim
    for i in range(num_messages):
        mid = f"{session_id}-m{i}"
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) VALUES (?, ?, ?)",
            [mid, session_id, i],
        )
        conn.execute(
            "INSERT INTO message_state (message_id, role, content) VALUES (?, 'user', 'body')",
            [mid],
        )
        if i < embedded_messages:
            conn.execute(
                "INSERT INTO message_embeddings (message_id, content_embedding) VALUES (?, ?)",
                [mid, vec],
            )
    for i in range(num_tool_calls):
        tid = f"{session_id}-t{i}"
        conn.execute(
            "INSERT INTO tool_calls (id, session_id, message_id, idx, tool_name, bash_command) "
            "VALUES (?, ?, NULL, ?, 'Bash', 'echo hi')",
            [tid, session_id, i],
        )
        if i < embedded_tool_calls:
            conn.execute(
                "INSERT INTO tool_call_embeddings (tool_call_id, bash_embedding) VALUES (?, ?)",
                [tid, vec],
            )


@pytest.mark.parametrize(
    "case",
    ["both_populated", "msg_embedded_tc_empty", "msg_empty_tc_embedded"],
)
def test_migration_0045_upgrades_schema_44_preserves_rows_and_replays(
    tmp_path: Path, case: str
) -> None:
    """REQ-MIG-013: 44->45 matches anti-join oracle across mixed companion emptiness,
    mutates zero existing rows, and replays idempotently."""
    db_path = tmp_path / f"v44_{case}.duckdb"
    conn = _build_schema_44_db(db_path)
    try:
        if case == "both_populated":
            _seed_session_rows(
                conn,
                "s-partial",
                num_messages=5,
                embedded_messages=2,
                num_tool_calls=4,
                embedded_tool_calls=1,
            )
            _seed_session_rows(
                conn,
                "s-done",
                num_messages=3,
                embedded_messages=3,
                num_tool_calls=2,
                embedded_tool_calls=2,
            )
            _seed_session_rows(
                conn,
                "s-all-pending",
                num_messages=4,
                embedded_messages=0,
                num_tool_calls=3,
                embedded_tool_calls=0,
            )
        elif case == "msg_embedded_tc_empty":
            _seed_session_rows(
                conn,
                "s1",
                num_messages=4,
                embedded_messages=2,
                num_tool_calls=3,
                embedded_tool_calls=0,
            )
            _seed_session_rows(
                conn,
                "s2",
                num_messages=2,
                embedded_messages=2,
                num_tool_calls=2,
                embedded_tool_calls=0,
            )
        else:
            _seed_session_rows(
                conn,
                "s1",
                num_messages=4,
                embedded_messages=0,
                num_tool_calls=3,
                embedded_tool_calls=2,
            )
            _seed_session_rows(
                conn,
                "s2",
                num_messages=2,
                embedded_messages=0,
                num_tool_calls=2,
                embedded_tool_calls=2,
            )

        before_sessions = conn.execute("SELECT * FROM sessions ORDER BY id").fetchall()
        before_messages = conn.execute("SELECT * FROM messages ORDER BY id").fetchall()
        before_tool_calls = conn.execute("SELECT * FROM tool_calls ORDER BY id").fetchall()
        before_me = conn.execute("SELECT message_id FROM message_embeddings ORDER BY 1").fetchall()
        before_tce = conn.execute(
            "SELECT tool_call_id FROM tool_call_embeddings ORDER BY 1"
        ).fetchall()
        expected = _independent_oracle(conn)

        ensure_schema(conn, embed_dim=4)

        assert get_schema_version(conn) == SCHEMA_VERSION == 46
        assert _stored_pending(conn) == expected
        assert conn.execute("SELECT * FROM sessions ORDER BY id").fetchall() == before_sessions
        assert conn.execute("SELECT * FROM messages ORDER BY id").fetchall() == before_messages
        assert conn.execute("SELECT * FROM tool_calls ORDER BY id").fetchall() == before_tool_calls
        assert (
            conn.execute("SELECT message_id FROM message_embeddings ORDER BY 1").fetchall()
            == before_me
        )
        assert (
            conn.execute("SELECT tool_call_id FROM tool_call_embeddings ORDER BY 1").fetchall()
            == before_tce
        )
        assert conn.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE migration_id = '0045_session_pending_embeds'"
        ).fetchone() == (1,)

        # Replay preserves live rows and keeps a single audit row.
        conn.execute("INSERT INTO session_pending_embeds VALUES ('live-only', 9, 0)")
        migration = next(m for m in get_migrations() if m.target_version == 45)
        with StandaloneLifetime().lease(conn) as lease:
            assert migration.upgrade(lease)
        run_pending_migrations(conn, 44)
        assert _stored_pending(conn)["live-only"] == (9, 0)
        assert conn.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE migration_id = '0045_session_pending_embeds'"
        ).fetchone() == (1,)
    finally:
        conn.close()


def test_migration_0045_sigkill_mid_backfill_rolls_back_atomically_and_retries(
    tmp_path: Path,
) -> None:
    """A kill before COMMIT leaves schema 44 untouched and permits retry."""
    db_path = tmp_path / "sigkill_v44.duckdb"
    conn = _build_schema_44_db(db_path)
    try:
        for idx in range(25):
            _seed_session_rows(
                conn,
                f"s-{idx:03d}",
                num_messages=4,
                embedded_messages=1,
                num_tool_calls=2,
                embedded_tool_calls=1,
            )
        expected = _independent_oracle(conn)
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    ready_r, ready_w = os.pipe()
    hold_r, hold_w = os.pipe()
    os.set_inheritable(ready_w, True)
    os.set_inheritable(hold_r, True)

    child_code = """
import os, sys
import recall.db.migrations.0045_session_pending_embeds as m0045
"""
    # Use importlib since module name starts with digits.
    child_code = f"""
import importlib, os
from recall import _native
from recall.db.pending_embeds import rebuild_session_pending_embeds
from recall.db.schema import ensure_schema

m0045 = importlib.import_module("recall.db.migrations.0045_session_pending_embeds")
ready_w = {ready_w}
hold_r = {hold_r}
orig_rebuild = rebuild_session_pending_embeds
notified = False

def hooked_rebuild(tx):
    def on_bucket_done(source_table, bucket_idx):
        global notified
        if not notified:
            notified = True
            os.write(ready_w, b"bucket0\\n")
            os.close(ready_w)
            os.read(hold_r, 16)
    return orig_rebuild(tx, on_bucket_done=on_bucket_done)

m0045.rebuild_session_pending_embeds = hooked_rebuild
conn = _native.duckdb_connect({str(db_path)!r})
ensure_schema(conn, embed_dim=4)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        pass_fds=(ready_w, hold_r),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    os.close(ready_w)
    os.close(hold_r)
    try:
        signal_bytes = b""
        while not signal_bytes.endswith(b"\n"):
            chunk = os.read(ready_r, 64)
            if not chunk:
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise AssertionError(f"child exited before bucket-0 barrier: {stderr}")
            signal_bytes += chunk
        assert signal_bytes == b"bucket0\n"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        os.close(ready_r)
        os.close(hold_w)

    # Fresh read-only reopen must observe clean schema 44 with no partial table or audit row.
    ro = _native.duckdb_connect(str(db_path), read_only=True)
    try:
        assert get_schema_version(ro) == 44
        tables = {
            str(r[0])
            for r in ro.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert "session_pending_embeds" not in tables
        assert ro.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE migration_id = '0045_session_pending_embeds'"
        ).fetchone() == (0,)
    finally:
        ro.close()

    # Retry succeeds with exact counts and single audit row.
    rw = _native.duckdb_connect(str(db_path))
    try:
        ensure_schema(rw, embed_dim=4)
        assert get_schema_version(rw) == SCHEMA_VERSION
        assert _stored_pending(rw) == expected
        assert rw.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE migration_id = '0045_session_pending_embeds'"
        ).fetchone() == (1,)
    finally:
        rw.close()


def test_empty_companion_backfill_and_recreate_embedding_tables_variants(tmp_path: Path) -> None:
    """Empty companion & recreate_embedding_tables cover S>1, single-session MIN==MAX,
    and tight 16MB reset with <2 MiB headroom."""
    # 1) Single-session (MIN == MAX) fast path + recreate_embedding_tables
    single_db = tmp_path / "single.duckdb"
    conn = _native.duckdb_connect(str(single_db))
    try:
        _configure_spill_and_limit(conn, "16MB", tmp_path / "spill_single")
        ensure_schema(conn, embed_dim=4)
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "VALUES ('only', 'codex', '/tmp/only.jsonl')"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "VALUES ('only', 100.0, 10, 2000, 500)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'm-' || i, 'only', i FROM range(2000) t(i)"
        )
        conn.execute(
            "INSERT INTO tool_calls (id, session_id, message_id, idx, tool_name) "
            "SELECT 't-' || i, 'only', NULL, i, 'Bash' FROM range(500) t(i)"
        )
        recreate_embedding_tables(conn, embed_dim=8)
        assert _stored_pending(conn) == {"only": (2000, 500)}
    finally:
        conn.close()

    # 2) Many short sessions (S > 1) and tight 16MB reset with low non-evictable headroom
    many_db = tmp_path / "many_reset.duckdb"
    conn = _native.duckdb_connect(str(many_db))
    try:
        ensure_schema(conn, embed_dim=4)
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "SELECT 'sess-' || lpad(CAST(i AS VARCHAR), 6, '0'), 'codex', '/tmp/s-' || i "
            "FROM range(3000) t(i)"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "SELECT 'sess-' || lpad(CAST(i AS VARCHAR), 6, '0'), 100.0, 10, 1, 1 "
            "FROM range(3000) t(i)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'm-' || i, 'sess-' || lpad(CAST(i AS VARCHAR), 6, '0'), 0 "
            "FROM range(3000) t(i)"
        )
        conn.execute(
            "INSERT INTO tool_calls (id, session_id, message_id, idx, tool_name) "
            "SELECT 't-' || i, 'sess-' || lpad(CAST(i AS VARCHAR), 6, '0'), NULL, 0, 'Bash' "
            "FROM range(3000) t(i)"
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    # Reopen under tight 16MB limit with < 2 MiB non-evictable headroom (temp table pins ~14 MiB)
    # and verify reset still succeeds rather than refusing prematurely.
    conn = _native.duckdb_connect(str(many_db))
    try:
        _configure_spill_and_limit(conn, "16MB", tmp_path / "spill_many")
        conn.execute(
            "CREATE TEMP TABLE _pin AS SELECT i, repeat('x', 1024) AS pad FROM range(13500) t(i)"
        )
        used_row = conn.execute(
            "SELECT COALESCE(SUM(memory_usage_bytes), 0) "
            "FROM duckdb_memory() WHERE tag != 'BASE_TABLE'"
        ).fetchone()
        assert used_row is not None
        limit_bytes = 16_000_000
        # Confirm we actually exercised the low-headroom regime (< 2 MiB available)
        # or close to the limit without premature refusal.
        assert int(used_row[0]) > limit_bytes - 4 * 1024 * 1024
        recreate_embedding_tables(conn, embed_dim=8)
        row = conn.execute(
            "SELECT COUNT(*), SUM(pending_messages), SUM(pending_tool_calls) "
            "FROM session_pending_embeds"
        ).fetchone()
        assert row == (3000, 3000, 3000)
    finally:
        conn.close()


def test_bounded_backfill_45k_pending_at_24mb_and_10k_k_gt_1_at_16mb(tmp_path: Path) -> None:
    """Zero-staging plain INSERT (45k+1 @ 24MB) and ON CONFLICT K>1 (10k @ 16MB) on file DBs."""
    # Case A: 45,000 pending messages + 1 embedded companion @ 24MB
    db_45k = tmp_path / "pending_45k.duckdb"
    conn = _build_schema_44_db(db_45k, embed_dim=2)
    try:
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'msg-' || lpad(CAST(i AS VARCHAR), 8, '0'), "
            "'session-' || lpad(CAST(i AS VARCHAR), 8, '0'), 0 "
            "FROM range(45000) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "VALUES ('msg-00000000', [0.1, 0.2])"
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    conn = _native.duckdb_connect(str(db_45k))
    try:
        _configure_spill_and_limit(conn, "24MB", tmp_path / "spill_45k")
        ensure_schema(conn, embed_dim=2)
        assert get_schema_version(conn) == SCHEMA_VERSION
    finally:
        conn.close()

    ro = _native.duckdb_connect(str(db_45k), read_only=True)
    try:
        assert ro.execute(
            "SELECT COUNT(*), SUM(pending_messages), SUM(pending_tool_calls) "
            "FROM session_pending_embeds"
        ).fetchone() == (44999, 44999, 0)
    finally:
        ro.close()

    # Case B: 10,000 sessions with K > 1 under 16MB (file-backed with spill + fresh reopen)
    db_10k = tmp_path / "k_gt_1_10k.duckdb"
    conn = _build_schema_44_db(db_10k, embed_dim=2)
    try:
        # 60,000 messages across 10,000 sessions, 40,000 embedded -> forces K > 1 at 16MB.
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'm-' || lpad(CAST(i AS VARCHAR), 8, '0') || '-pad-0123456789abcdef0123456789', "
            "'s-' || lpad(CAST(i % 10000 AS VARCHAR), 6, '0'), i // 10000 "
            "FROM range(60000) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages WHERE idx < 4"
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    conn = _native.duckdb_connect(str(db_10k))
    try:
        _configure_spill_and_limit(conn, "16MB", tmp_path / "spill_10k")
        ensure_schema(conn, embed_dim=2)
        assert get_schema_version(conn) == SCHEMA_VERSION
    finally:
        conn.close()

    ro = _native.duckdb_connect(str(db_10k), read_only=True)
    try:
        assert ro.execute(
            "SELECT COUNT(*), SUM(pending_messages), MIN(pending_messages), MAX(pending_messages) "
            "FROM session_pending_embeds"
        ).fetchone() == (10000, 20000, 2, 2)
    finally:
        ro.close()


def test_backfill_handles_skewed_buckets_and_densely_embedded_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skewed buckets sub-partition cleanly; densely embedded large source emits 0 pending rows."""
    import recall.db.pending_embeds as pe

    # 1) Densely embedded source (0 pending) across many sessions at tight budget
    dense_db = tmp_path / "dense.duckdb"
    conn = _build_schema_44_db(dense_db, embed_dim=2)
    try:
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'dm-' || i, 'ds-' || i, 0 FROM range(15000) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages"
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    conn = _native.duckdb_connect(str(dense_db))
    try:
        _configure_spill_and_limit(conn, "16MB", tmp_path / "spill_dense")
        ensure_schema(conn, embed_dim=2)
        assert get_schema_version(conn) == SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM session_pending_embeds").fetchone() == (0,)
    finally:
        conn.close()

    # 2) Skewed bucket expansion: force tight bucket_budget so bucket 0/1 sub-partitions with salt
    skew_db = tmp_path / "skew.duckdb"
    conn = _build_schema_44_db(skew_db, embed_dim=2)
    try:
        # 500 messages with 350 embedded; force tiny budget to trigger multi-bucket + salted split.
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'sk-' || lpad(CAST(i AS VARCHAR), 6, '0'), 'ss-' || (i % 25), i // 25 "
            "FROM range(500) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages WHERE idx < 14"
        )
        expected = _independent_oracle(conn)
        monkeypatch.setattr(pe, "_bucket_budget_bytes", lambda _c: (6_000, "16.0 MiB"))
        ensure_schema(conn, embed_dim=2)
        assert get_schema_version(conn) == SCHEMA_VERSION
        assert _stored_pending(conn) == expected
    finally:
        conn.close()


def test_budget_exceeded_surfaces_actionable_error_and_rolls_back_to_schema_44(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Budget-exceeded error propagates PendingBackfillBudgetError directly (never masked as
    generic schema version mismatch) and rolls back cleanly to schema 44."""
    import recall.db.pending_embeds as pe

    db_path = tmp_path / "budget_exceeded.duckdb"
    conn = _build_schema_44_db(db_path, embed_dim=2)
    try:
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'bm-' || i, 'bs-' || (i % 10), i // 10 FROM range(500) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages"
        )
        # Budget of 100 bytes requires > MAX_BACKFILL_BUCKETS for 500 embeddings.
        monkeypatch.setattr(pe, "_bucket_budget_bytes", lambda _c: (100, "16.0 MiB"))

        with pytest.raises(PendingBackfillBudgetError) as exc_info:
            ensure_schema(conn, embed_dim=2)

        msg = str(exc_info.value)
        assert "16.0 MiB" in msg
        assert f"max {MAX_BACKFILL_BUCKETS}" in msg
        assert "RECALL_DUCKDB_MEMORY_LIMIT" in msg
        assert "[duckdb] memory_limit" in msg
        assert "schema version mismatch" not in msg.lower()

        assert get_schema_version(conn) == 44
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert "session_pending_embeds" not in tables
        assert conn.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE migration_id = '0045_session_pending_embeds'"
        ).fetchone() == (0,)
    finally:
        conn.close()


def test_schema_44_read_only_daemon_status_returns_null_pending_without_aborting(
    tmp_path: Path,
) -> None:
    """REQ-ADAPT-022: read-only status on an unupgraded schema-44 DB returns null fresh counts
    without aborting the snapshot transaction."""
    from recall.services.daemon import daemon_status

    data_dir = tmp_path / ".local" / "share" / "recall"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "recall.duckdb"
    conn = _build_schema_44_db(db_path, embed_dim=4)
    try:
        _seed_session_rows(
            conn,
            "s-v44",
            num_messages=3,
            embedded_messages=1,
            num_tool_calls=2,
            embedded_tool_calls=0,
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    config = AppConfig(
        data_dir=data_dir,
        db_path=db_path,
        lock_path=data_dir / "recall.lock",
        config_path=tmp_path / "config.toml",
        fts=FtsConfig(),
        embedding=EmbeddingConfig(),
        daemon=DaemonConfig(mode=DaemonMode.POLL),
        cli=CliConfig(),
    )
    from recall.db.connection import connect_readonly
    from recall.db.read_snapshot import read_snapshot

    ro = connect_readonly(config)
    try:

        def _read(active: duckdb.DuckDBPyConnection):
            st = daemon_status(config, conn=active)
            # Transaction must remain usable after missing-table bind error.
            assert active.execute("SELECT COUNT(*) FROM sessions").fetchone() == (1,)
            return st

        status = read_snapshot(ro, _read)
        assert status.embed_pending_eligible is None
        assert status.embed_pending_held is None
        assert status.embed_pending_measured_at is None
        assert status.runtime_unavailable_reason is None
    finally:
        ro.close()


@pytest.mark.parametrize("case", ["two_sources_combined", "sizing_plus_grouped"])
def test_combined_leaves_and_grouping_slices_respect_max_backfill_buckets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """One migration-wide 64-pass cap covers both sources, bucket sizing, and grouping slices."""
    import recall.db.pending_embeds as pe

    db_path = tmp_path / f"combined_cap_{case}.duckdb"
    conn = _build_schema_44_db(db_path, embed_dim=2)
    try:
        if case == "two_sources_combined":
            # 5,000 rows + 3,000 companions per source @ 6,000-byte budget:
            # each source alone is < 64 passes, but combined across both sources exceeds 64.
            conn.execute(
                "INSERT INTO messages (id, session_id, idx) "
                "SELECT 'cm-' || lpad(CAST(i AS VARCHAR), 6, '0'), "
                "'cs-' || lpad(CAST(i % 200 AS VARCHAR), 4, '0'), i // 200 "
                "FROM range(5000) t(i)"
            )
            conn.execute(
                "INSERT INTO message_embeddings (message_id, content_embedding) "
                "SELECT id, [0.1, 0.2] FROM messages WHERE idx < 15"
            )
            conn.execute(
                "INSERT INTO tool_calls (id, session_id, message_id, idx, tool_name) "
                "SELECT 'ct-' || lpad(CAST(i AS VARCHAR), 6, '0'), "
                "'cs-' || lpad(CAST(i % 200 AS VARCHAR), 4, '0'), NULL, i // 200, 'Bash' "
                "FROM range(5000) t(i)"
            )
            conn.execute(
                "INSERT INTO tool_call_embeddings (tool_call_id, bash_embedding) "
                "SELECT id, [0.1, 0.2] FROM tool_calls WHERE idx < 15"
            )
        else:
            # Messages-only: leaves < 64 and per-leaf grouping < 64, yet sizing + grouped > 64.
            conn.execute(
                "INSERT INTO messages (id, session_id, idx) "
                "SELECT 'cm-' || lpad(CAST(i AS VARCHAR), 6, '0'), "
                "'cs-' || lpad(CAST(i % 3000 AS VARCHAR), 5, '0'), i // 3000 "
                "FROM range(7000) t(i)"
            )
            conn.execute(
                "INSERT INTO message_embeddings (message_id, content_embedding) "
                "SELECT id, [0.1, 0.2] FROM messages WHERE idx = 0 AND hash(id) % 2 = 0"
            )
        monkeypatch.setattr(pe, "_bucket_budget_bytes", lambda _c: (6_000, "16.0 MiB"))

        with pytest.raises(PendingBackfillBudgetError) as exc_info:
            ensure_schema(conn, embed_dim=2)

        assert f"max {MAX_BACKFILL_BUCKETS}" in str(exc_info.value)
        assert get_schema_version(conn) == 44
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert "session_pending_embeds" not in tables
        assert conn.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE migration_id = '0045_session_pending_embeds'"
        ).fetchone() == (0,)
    finally:
        conn.close()


def test_interrupted_schema_44_manual_rebuild_recovers_before_upgrading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted schema-44 armed rebuild completes verification against its saved
    schema-44 content oracle before upgrading."""
    import recall.db.schema as schema_mod
    from recall.db.fts_sidecar import open_sidecar, sidecar_path
    from recall.db.repair import load_repair_row
    from recall.services.manual_repair import ManualRepair

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "recall.duckdb"
    conn = _build_schema_44_db(db_path, embed_dim=4)
    try:
        _seed_session_rows(
            conn,
            "s-recover",
            num_messages=3,
            embedded_messages=1,
            num_tool_calls=2,
            embedded_tool_calls=0,
        )
        expected = _independent_oracle(conn)
        conn.execute("CHECKPOINT")
    finally:
        conn.close()
    open_sidecar(sidecar_path(data_dir)).close()

    config = AppConfig(
        data_dir=data_dir,
        db_path=db_path,
        lock_path=data_dir / "recall.lock",
        config_path=tmp_path / "config.toml",
        fts=FtsConfig(backend="sqlite_sidecar"),
        embedding=EmbeddingConfig(dimensions=4),
        daemon=DaemonConfig(mode=DaemonMode.POLL),
        cli=CliConfig(),
    )

    # Simulate a schema-44 binary arming a manual rebuild and dying right after arming
    # (leaving a schema-44 content oracle, running repair row, and refusal marker).
    def interrupt_after_arm(name: str) -> None:
        if name == "after_manual_arm_commit":
            raise RuntimeError("simulated schema-44 interruption after arm")

    with monkeypatch.context() as m:
        m.setattr(schema_mod, "SCHEMA_VERSION", 44)
        with pytest.raises(Exception, match=r"simulated schema-44 interruption|manual recovery"):
            ManualRepair(config, barrier=interrupt_after_arm).execute()

    ro = _native.duckdb_connect(str(db_path), read_only=True)
    try:
        assert get_schema_version(ro) == 44
        assert load_repair_row(ro).phase == "running"
    finally:
        ro.close()
    assert (data_dir / "daemon-refused").exists()

    # The candidate completes recovery against the saved schema-44 oracle,
    # releases recovery, upgrades the schema, and populates exact `session_pending_embeds`.
    result = ManualRepair(config).execute()
    assert result.created > 0
    assert not (data_dir / "daemon-refused").exists()

    ro2 = _native.duckdb_connect(str(db_path), read_only=True)
    try:
        assert get_schema_version(ro2) == SCHEMA_VERSION
        assert load_repair_row(ro2).phase == "verified"
        assert _stored_pending(ro2) == expected
    finally:
        ro2.close()


def test_offline_rebuild_budget_error_propagates_without_refusal_hold_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle schema-44 DB hitting PendingBackfillBudgetError via offline rebuild propagates
    the typed budget error without leaving a daemon-refused hold, so raising the limit lets
    ordinary startup succeed cleanly."""
    import recall.db.pending_embeds as pe
    from recall.db.connection import connect
    from recall.db.fts_sidecar import open_sidecar, sidecar_path
    from recall.services.manual_repair import ManualRepair

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "recall.duckdb"
    conn = _build_schema_44_db(db_path, embed_dim=2)
    try:
        conn.execute(
            "INSERT INTO sessions (id, source, source_path) "
            "VALUES ('s-idle', 'codex', '/tmp/s-idle.jsonl')"
        )
        conn.execute(
            "INSERT INTO session_state "
            "(session_id, file_mtime, file_size, message_count, tool_count) "
            "VALUES ('s-idle', 100.0, 100, 500, 0)"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, idx) "
            "SELECT 'im-' || i, 's-idle', i FROM range(500) t(i)"
        )
        conn.execute(
            "INSERT INTO message_embeddings (message_id, content_embedding) "
            "SELECT id, [0.1, 0.2] FROM messages WHERE idx < 490"
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()
    open_sidecar(sidecar_path(data_dir)).close()

    config = AppConfig(
        data_dir=data_dir,
        db_path=db_path,
        lock_path=data_dir / "recall.lock",
        config_path=tmp_path / "config.toml",
        fts=FtsConfig(backend="sqlite_sidecar"),
        embedding=EmbeddingConfig(dimensions=2),
        daemon=DaemonConfig(mode=DaemonMode.POLL),
        cli=CliConfig(),
    )

    with monkeypatch.context() as m:
        m.setattr(pe, "_bucket_budget_bytes", lambda _c: (100, "16.0 MiB"))
        with pytest.raises(PendingBackfillBudgetError):
            ManualRepair(config).execute()

    # Rolled back cleanly to schema 44 with NO daemon-refused hold.
    assert not (data_dir / "daemon-refused").exists()
    ro = _native.duckdb_connect(str(db_path), read_only=True)
    try:
        assert get_schema_version(ro) == 44
    finally:
        ro.close()

    # Also verify daemon startup self-repair propagates PendingBackfillBudgetError
    # without writing `daemon-refused`, so raising the limit lets startup succeed!
    import asyncio

    from recall.services.rpc_server import RpcServer

    server = RpcServer(config)
    with monkeypatch.context() as m:
        m.setattr(pe, "_bucket_budget_bytes", lambda _c: (100, "16.0 MiB"))
        with pytest.raises(PendingBackfillBudgetError):
            asyncio.run(server._run_startup_self_repair())
    assert not (data_dir / "daemon-refused").exists()

    # With the normal budget restored, startup reaches the current schema.
    asyncio.run(server._run_startup_self_repair())
    server._database.close()
    reopened = connect(config)
    try:
        assert get_schema_version(reopened) == SCHEMA_VERSION
        assert _stored_pending(reopened) == {"s-idle": (10, 0)}
    finally:
        reopened.close()


def test_supersede_moved_apply_upgrades_schema_44_cleanly(tmp_path: Path) -> None:
    """`recall db supersede-moved --apply` on an unupgraded schema-44 database upgrades
    cleanly to the current schema, executes `supersede_moved_duplicate` (`delete_session` against
    `session_pending_embeds`), and matches the independent recount."""
    import hashlib

    from recall.cli.db import _supersede_moved_locally
    from recall.db.fts_sidecar import open_sidecar, sidecar_path

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "recall.duckdb"
    succ_dir = tmp_path / "new"
    succ_dir.mkdir(parents=True, exist_ok=True)
    succ_file = succ_dir / "moved.jsonl"
    payload = b'{"type":"user","content":"moved transcript prefix"}\n'
    succ_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    pred_path = str(tmp_path / "old" / "moved.jsonl")
    st = succ_file.stat()

    conn = _build_schema_44_db(db_path, embed_dim=4)
    try:
        _seed_session_rows(
            conn,
            "s-v44-pred",
            num_messages=2,
            embedded_messages=1,
            num_tool_calls=0,
            embedded_tool_calls=0,
        )
        _seed_session_rows(
            conn,
            "s-v44-succ",
            num_messages=3,
            embedded_messages=0,
            num_tool_calls=0,
            embedded_tool_calls=0,
        )
        conn.execute(
            "UPDATE sessions SET source = 'codex', source_path = ?, source_session_id = 'mv-1' "
            "WHERE id = 's-v44-pred'",
            [pred_path],
        )
        conn.execute(
            "UPDATE sessions SET source = 'codex', source_path = ?, source_session_id = 'mv-1' "
            "WHERE id = 's-v44-succ'",
            [str(succ_file)],
        )
        for key, path, sid, missing in (
            ("codex:" + pred_path, pred_path, "s-v44-pred", True),
            ("codex:" + str(succ_file), str(succ_file), "s-v44-succ", False),
        ):
            conn.execute(
                "INSERT INTO source_files ("
                "source_key, source, source_path, root_path, session_id, dev, inode, "
                "ctime_ns, mtime_ns, size, desired_generation, committed_generation, "
                "committed_offset, committed_prefix_sha256, missing, observed_at"
                ") VALUES (?, 'codex', ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?, 100.0)",
                [
                    key,
                    path,
                    str(tmp_path),
                    sid,
                    int(st.st_dev),
                    int(st.st_ino),
                    int(st.st_ctime_ns),
                    int(st.st_mtime_ns),
                    len(payload),
                    len(payload),
                    digest,
                    missing,
                ],
            )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()
    open_sidecar(sidecar_path(data_dir)).close()

    config = AppConfig(
        data_dir=data_dir,
        db_path=db_path,
        lock_path=data_dir / "recall.lock",
        config_path=tmp_path / "config.toml",
        fts=FtsConfig(backend="sqlite_sidecar"),
        embedding=EmbeddingConfig(dimensions=4),
        daemon=DaemonConfig(mode=DaemonMode.POLL),
        cli=CliConfig(),
    )
    _plans, _census, superseded = _supersede_moved_locally(config, apply=True)
    assert superseded == 1

    ro = _native.duckdb_connect(str(db_path), read_only=True)
    try:
        assert get_schema_version(ro) == SCHEMA_VERSION
        assert _stored_pending(ro) == _independent_oracle(ro)
        assert "s-v44-succ" not in _stored_pending(ro)
    finally:
        ro.close()


def test_manual_rebuild_refuses_when_keyword_maintenance_marker_held(tmp_path: Path) -> None:
    """`ManualRepair._open` with `ensure_schema=False` still enforces `keyword-maintenance.json`
    before opening an existing database, leaving the database file byte-identical."""
    import hashlib

    from recall.core.keyword_maintenance import MARKER_NAME
    from recall.services.manual_repair import ManualRepair
    from recall.services.self_repair import DaemonStartupRefused

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "recall.duckdb"
    conn = _native.duckdb_connect(str(db_path))
    try:
        ensure_schema(conn, embed_dim=4)
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    (data_dir / MARKER_NAME).write_text('{"state": "building"}\n', encoding="utf-8")

    config = AppConfig(
        data_dir=data_dir,
        db_path=db_path,
        lock_path=data_dir / "recall.lock",
        config_path=tmp_path / "config.toml",
        fts=FtsConfig(backend="duckdb"),
        embedding=EmbeddingConfig(dimensions=4),
        daemon=DaemonConfig(mode=DaemonMode.POLL),
        cli=CliConfig(),
    )
    with pytest.raises((DaemonStartupRefused, RuntimeError), match="Keyword maintenance is held"):
        ManualRepair(config).execute()

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_sha
