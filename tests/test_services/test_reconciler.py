from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest
from recall import _native
from recall.services import reconciler
from recall.services.reconciler import (
    Coalescer,
    FairScheduler,
    inventory_root,
    inventory_root_scopes,
)


def test_catalog_persists_pending_and_does_not_ack_newer_generation() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        first = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=4, size=5)
        second = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=6, size=7)
        first_generation = catalog.observe("codex", "/root", "/root/a.jsonl", first)
        second_generation = catalog.observe("codex", "/root", "/root/a.jsonl", second)

        assert second_generation == first_generation + 1
        assert catalog.acknowledge("codex", "/root/a.jsonl", first_generation, 5, "a" * 64)
        pending = catalog.pending(limit=1)
        assert len(pending) == 1
        assert pending[0].desired_generation == second_generation
        assert pending[0].committed_generation == first_generation
        assert pending[0].first_pending_at == 100.0
    finally:
        conn.close()


def test_renumbered_device_is_stored_without_making_the_source_pending() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        before = SourceSignature(dev=16777233, inode=2, ctime_ns=3, mtime_ns=4, size=5)
        generation = catalog.observe("codex", "/root", "/root/a.jsonl", before)
        assert catalog.acknowledge("codex", "/root/a.jsonl", generation, 5, "a" * 64)

        after = replace(before, dev=16777232)
        changed = catalog.observe_batch([("codex", "/root", "/root/a.jsonl", after)])

        assert changed == ()
        source = catalog.get("codex", "/root/a.jsonl")
        assert source is not None and source.current
        assert source.desired_generation == generation
        assert source.first_pending_at is None
        assert source.signature is not None and source.signature.dev == 16777232
    finally:
        conn.close()


def test_an_observation_is_stored_alike_whatever_the_size_of_its_batch() -> None:
    """A few known sources are updated by key and many are merged; the rows must agree."""
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    before = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=4, size=5)
    paths = [f"/root/{index:02}.jsonl" for index in range(40)]
    after = {
        paths[0]: replace(before, size=6, sidecar_mtime_ns=7, sidecar_signature="s"),
        paths[1]: replace(before, dev=9),
        paths[2]: replace(before, inode=8),
        paths[3]: before,
    }

    def stored(batch_size: int) -> list[tuple[object, ...]]:
        now = [100.0]
        conn = _native.duckdb_connect(":memory:")
        try:
            ensure_schema(conn, embed_dim=8)
            catalog = SourceCatalog(conn, clock=lambda: now[0])
            catalog.observe_batch([("codex", "/root", path, before) for path in paths])
            for path in paths:
                if path != paths[2]:
                    assert catalog.acknowledge("codex", path, 1, 5, "a" * 64)
            conn.execute("UPDATE source_files SET missing = TRUE WHERE source_path = ?", [paths[3]])
            now[0] = 200.0
            observations = [
                ("codex", "/moved", path, after.get(path, replace(before, size=9)))
                for path in paths
            ]
            for start in range(0, len(observations), batch_size):
                catalog.observe_batch(observations[start : start + batch_size])
            return conn.execute("SELECT * FROM source_files ORDER BY source_key").fetchall()
        finally:
            conn.close()

    assert stored(1) == stored(len(paths))


def test_scheduler_reserves_oldest_work_under_active_pressure() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    now = [100.0]
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=4, size=5)
        catalog.observe("codex", "/root", "/root/old.jsonl", signature)
        for index in range(8):
            now[0] += 1
            catalog.observe("codex", "/root", f"/root/live-{index}.jsonl", signature)

        scheduled = FairScheduler(clock=lambda: now[0]).select(
            catalog, {f"/root/live-{index}.jsonl" for index in range(8)}, limit=7
        )
        assert [item.source.source_path for item in scheduled][-1] == "/root/old.jsonl"
        assert [item.lane for item in scheduled] == [
            "active",
            "active",
            "active",
            "active",
            "recent",
            "recent",
            "oldest",
        ]
    finally:
        conn.close()


def test_failed_work_retries_after_bounded_backoff_and_survives_restart(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    database = tmp_path / "catalog.duckdb"
    now = [100.0]
    signature = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=4, size=5)
    conn = _native.duckdb_connect(str(database))
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        catalog.observe("codex", "/root", "/root/a.jsonl", signature)
        catalog.fail("codex", "/root/a.jsonl", "parse failed", {"record": 4})
        assert catalog.pending() == []
    finally:
        conn.close()

    now[0] = 102.0
    conn = _native.duckdb_connect(str(database))
    try:
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        pending = catalog.pending()
        assert [(item.source_path, item.retry_count) for item in pending] == [("/root/a.jsonl", 1)]
    finally:
        conn.close()


def test_acknowledgment_rolls_back_with_content_transaction() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        generation = catalog.observe(
            "codex", "/root", "/root/a.jsonl", SourceSignature(1, 2, 3, 4, 5)
        )
        conn.execute("BEGIN")
        assert catalog.acknowledge("codex", "/root/a.jsonl", generation, 5, "b" * 64)
        conn.execute("ROLLBACK")
        assert catalog.pending()[0].committed_generation == 0
    finally:
        conn.close()


def test_status_page_is_bounded_and_uses_a_stable_cursor() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe("codex", "/root", "/root/a.jsonl", signature)
        catalog.observe("codex", "/root", "/root/b.jsonl", signature)
        first = catalog.status_page(limit=1)
        second = catalog.status_page(limit=1, cursor=first.next_cursor)
        assert [item.source_path for item in first.rows] == ["/root/a.jsonl"]
        assert first.next_cursor is not None
        assert first.next_cursor.db_key == "codex\x1f/root/a.jsonl"
        assert first.next_cursor.token.startswith("v2:")
        assert "\x1f" not in first.next_cursor.token
        assert [item.source_path for item in second.rows] == ["/root/b.jsonl"]
        assert second.next_cursor is None
    finally:
        conn.close()


def test_status_pages_carry_each_file_record_whole_in_key_order() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        keys = [
            ("claude_code", "/claude/x.jsonl"),
            ("codex", "/root/c.jsonl"),
            ("codex", "/root/a.jsonl"),
            ("codex", "/root/b.jsonl"),
            ("pi_agent", "/pi/y.jsonl"),
        ]
        generations = {
            key: catalog.observe(key[0], "/root", key[1], SourceSignature(1, 2, 3, 4, 5))
            for key in keys
        }
        assert catalog.acknowledge(
            "codex",
            "/root/b.jsonl",
            generations[("codex", "/root/b.jsonl")],
            5,
            "c" * 64,
            checkpoint='{"version":3}',
        )

        pages = [catalog.status_page(limit=2)]
        while pages[-1].next_cursor is not None:
            pages.append(catalog.status_page(limit=2, cursor=pages[-1].next_cursor))

        assert [len(page.rows) for page in pages] == [2, 2, 1]
        assert [row for page in pages for row in page.rows] == [
            catalog.get(source, path) for source, path in sorted(keys)
        ]
        checkpoints = [row.normalization_checkpoint for page in pages for row in page.rows]
        assert checkpoints == [None, None, '{"version":3}', None, None]
    finally:
        conn.close()


def test_scheduler_is_work_conserving_for_each_single_lane() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe("codex", "/root", "/root/history.jsonl", signature)
        selected = FairScheduler(clock=lambda: 100.0).select(catalog, set(), limit=1)
        assert [item.source.source_path for item in selected] == ["/root/history.jsonl"]
        assert FairScheduler(clock=lambda: 100.0).select(catalog, {"/root/history.jsonl"}, limit=1)
    finally:
        conn.close()


def test_active_path_after_deep_history_is_selected_without_losing_oldest() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    now = [0.0]
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(1, 2, 3, 4, 5)
        for index in range(1000):
            now[0] += 1
            catalog.observe("codex", "/root", f"/root/old-{index:04}.jsonl", signature)
        catalog.observe("codex", "/root", "/root/active.jsonl", signature)
        scheduled = FairScheduler(clock=lambda: now[0]).select(
            catalog, {"/root/active.jsonl"}, limit=7
        )
        paths = [item.source.source_path for item in scheduled]
        assert paths[0] == "/root/active.jsonl"
        assert "/root/old-0000.jsonl" in paths
    finally:
        conn.close()


def test_append_does_not_change_epoch_but_semantic_ack_does() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        first = SourceSignature(1, 2, 3, 4, 5)
        append = SourceSignature(1, 2, 3, 5, 8)
        generation = catalog.observe("codex", "/root", "/root/a.jsonl", first)
        catalog.acknowledge("codex", "/root/a.jsonl", generation, 5, "a" * 64)
        generation = catalog.observe("codex", "/root", "/root/a.jsonl", append)
        assert catalog.pending()[0].content_epoch == 0
        catalog.acknowledge(
            "codex", "/root/a.jsonl", generation, 8, "b" * 64, semantic_rewrite=True
        )
        assert catalog.status_page().rows[0].content_epoch == 1
    finally:
        conn.close()


def test_coalescer_obeys_quiet_and_maximum_windows_under_steady_marks() -> None:
    now = [0.0]
    coalescer = Coalescer(clock=lambda: now[0])
    assert coalescer.mark("/root/a.jsonl")
    for tick in (4.0, 8.0):
        now[0] = tick
        assert coalescer.mark("/root/a.jsonl")
        assert not coalescer.ready("/root/a.jsonl")
    now[0] = 10.0
    assert coalescer.ready("/root/a.jsonl")
    coalescer.consume("/root/a.jsonl")
    assert coalescer.ready("/root/a.jsonl")


def test_coalescer_fingerprint_bypass_and_flush() -> None:
    now = [100.0]
    coalescer = Coalescer(clock=lambda: now[0])
    assert coalescer.mark("a", fingerprint=(1, 100))
    assert coalescer.waiting() == ("a",)
    assert coalescer.waiting(bypass={"a"}) == ()
    assert coalescer.next_ready_at() == 105.0

    # Unchanged fingerprint does not push back the quiet deadline.
    now[0] = 103.0
    assert coalescer.mark("a", fingerprint=(1, 100))
    assert coalescer.ready_at("a") == 105.0

    # Changed fingerprint extends quiet window up to the 10 s cap from first mark.
    now[0] = 104.0
    assert coalescer.mark("a", fingerprint=(2, 200))
    assert coalescer.ready_at("a") == 109.0

    now[0] = 107.0
    assert coalescer.mark("a", fingerprint=(3, 300))
    assert coalescer.ready_at("a") == 110.0

    # Flushing releases the held key immediately.
    assert coalescer.flush(["a", "missing"]) == ("a",)
    assert coalescer.waiting() == ()
    assert coalescer.next_ready_at() is None


def test_coalescer_aligns_held_keys_downwards_when_one_non_immediate_is_due() -> None:
    now = [100.0]
    coalescer = Coalescer(clock=lambda: now[0])
    assert coalescer.mark("a", fingerprint=1)
    now[0] = 100.5
    assert coalescer.mark("quiet", fingerprint=1)
    now[0] = 102.0
    assert coalescer.mark("b", fingerprint=1)
    now[0] = 104.0
    assert coalescer.mark("a", fingerprint=2)
    assert coalescer.mark("b", fingerprint=2)
    # None is due yet; all three are held back.
    assert set(coalescer.waiting()) == {"a", "b", "quiet"}

    # A quiet-window expiration releases only the quiet session, not active ones.
    now[0] = 105.5
    assert set(coalescer.waiting()) == {"a", "b"}
    coalescer.consume("quiet")

    # An immediate mark (resumed first write) becomes due right away without
    # pulling non-immediate held sessions ahead of their deadline.
    now[0] = 106.0
    assert coalescer.mark("resumed", fingerprint=1, immediate=True)
    assert set(coalescer.waiting()) == {"a", "b"}
    assert coalescer.next_ready_at() == 106.0
    coalescer.consume("resumed")

    # Add another active session "c" at t=108; keep "b" active so its own
    # deadline is 112.0. When "a" hits its 10 s max deadline at t=110.0, all
    # non-immediate held keys ("b" and "c") align downwards into the same turn.
    now[0] = 108.0
    assert coalescer.mark("a", fingerprint=3)
    assert coalescer.mark("b", fingerprint=3)
    assert coalescer.mark("c", fingerprint=1)
    now[0] = 110.0
    assert coalescer.waiting() == ()


def test_fair_scheduler_respects_max_bytes_without_advancing_unserved_slot(
    tmp_path: Path,
) -> None:
    import duckdb
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature, source_key
    from recall.services.reconciler import FairScheduler

    conn = duckdb.connect(":memory:")
    ensure_schema(conn, embed_dim=8)
    catalog = SourceCatalog(conn, clock=lambda: 100.0)
    root = str(tmp_path)
    for idx, size in enumerate((100, 100, 200)):
        catalog.observe(
            "claude_code",
            root,
            f"{root}/s{idx}.jsonl",
            SourceSignature(1, idx + 1, 100, 100 - idx, size),
        )
    scheduler = FairScheduler(clock=lambda: 100.0)

    # First two sources fit inside 250 bytes; the third (200 bytes) waits for the next turn.
    first = scheduler.select(catalog, set(), limit=10, max_bytes=250)
    assert len(first) == 2
    assert scheduler.last_has_more_due is True

    # An oversized single source is still admitted when selected is empty.
    second = scheduler.select(
        catalog,
        set(),
        limit=10,
        max_bytes=50,
        excluded_keys=tuple(
            source_key(item.source.source, item.source.source_path) for item in first
        ),
    )
    assert len(second) == 1
    assert second[0].source.signature is not None
    assert second[0].source.signature.size == 200
    conn.close()


@pytest.mark.parametrize("compressed_present", [False, True])
def test_inventory_selects_compressed_sibling_of_dangling_plain_alias(
    tmp_path: Path, compressed_present: bool
) -> None:
    from recall.parsers.codex import CodexParser
    from recall.parsers.compressed import zstd
    from recall.services.reconciler import InventoryBatch, InventoryResult, iter_inventory_batches

    plain = tmp_path / "rollout-dangling.jsonl"
    plain.symlink_to(tmp_path / "missing.jsonl")
    compressed = plain.with_suffix(".jsonl.zst")
    if compressed_present:
        compressed.write_bytes(zstd.compress(b"{}\n"))
    events = list(iter_inventory_batches(CodexParser(), tmp_path, clock=lambda: 0.0))
    result = events[-1]
    assert isinstance(result, InventoryResult)
    if compressed_present:
        assert result.complete and result.discovered_count == 1
        batch = events[0]
        assert isinstance(batch, InventoryBatch)
        assert len(batch.files) == 1
        assert batch.files[0].source_path == str(plain)
        assert batch.files[0].signature.size == compressed.stat().st_size
    else:
        assert not result.complete and result.discovered_count == 0
        assert str(plain) in result.failures[0]


def test_inventory_compressed_alias_selects_authoritative_plain_identity(tmp_path: Path) -> None:
    from recall.parsers.codex import CodexParser
    from recall.parsers.compressed import zstd
    from recall.services.reconciler import InventoryBatch, InventoryResult, iter_inventory_batches

    target = tmp_path / "actual.jsonl"
    target.write_bytes(b"{}\n")
    plain = tmp_path / "rollout-target.jsonl"
    plain.symlink_to(target)
    compressed = plain.with_suffix(".jsonl.zst")
    compressed.write_bytes(zstd.compress(b'{"obsolete":true}\n'))
    (tmp_path / "rollout-alias.jsonl.zst").symlink_to(compressed)
    events = list(iter_inventory_batches(CodexParser(), tmp_path, clock=lambda: 0.0))
    result = events[-1]
    assert isinstance(result, InventoryResult) and result.complete
    paths = {
        item.source_path
        for event in events
        if isinstance(event, InventoryBatch)
        for item in event.files
    }
    assert paths == {str(target)}


def test_two_sources_account_for_the_same_canonical_path_independently() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe("codex", "/root", "/root/shared.jsonl", signature)
        catalog.observe("grok", "/root", "/root/shared.jsonl", signature)
        rows = catalog.status_page().rows
        assert [(row.source, row.source_path) for row in rows] == [
            ("codex", "/root/shared.jsonl"),
            ("grok", "/root/shared.jsonl"),
        ]
    finally:
        conn.close()


def test_inventory_streams_old_import_and_accounts_for_disappeared_root(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    class Parser:
        source = "codex"
        file_pattern = "*.jsonl"

        @staticmethod
        def sidecar_paths(path: Path) -> list[Path]:
            return [path.with_suffix(".meta")]

    root = tmp_path / "configured"
    root.mkdir()
    old = root / "old.jsonl"
    old.write_text("{}\n")
    old.with_suffix(".meta").write_text("metadata")
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        assert inventory_root(catalog, Parser(), root, clock=lambda: 100.0, chunk_size=1) == 1
        old.unlink()
        old.with_suffix(".meta").unlink()
        root.rmdir()

        # An absent root completes empty and marks catalog membership missing;
        # indexed history is owned separately from the source catalog.
        assert inventory_root(catalog, Parser(), root, clock=lambda: 101.0) == 0
        row = catalog.status_page().rows[0]
        assert row.missing
        scan = conn.execute(
            "SELECT scan_complete, failure_count FROM reconciliation_roots"
        ).fetchone()
        assert scan == (True, 0)
    finally:
        conn.close()


class _JsonlParser:
    source = "codex"
    file_pattern = "*.jsonl"

    @staticmethod
    def sidecar_paths(path: Path) -> list[Path]:
        return []


def _catalog_rows(conn: duckdb.DuckDBPyConnection) -> list[tuple[object, ...]]:
    return conn.execute("SELECT * FROM source_files ORDER BY source_key").fetchall()


def test_walk_of_unchanged_tree_leaves_catalog_rows_untouched(tmp_path) -> None:
    """REQ-RECON-019: the daemon walks every root on a timer, so a walk that finds
    nothing new must not rewrite the catalog."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    root = tmp_path / "sessions"
    root.mkdir()
    for index in range(300):
        (root / f"session-{index:03}.jsonl").write_text("{}\n", encoding="utf-8")
    conn = _native.duckdb_connect(str(tmp_path / "recall.duckdb"))
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        assert inventory_root(catalog, _JsonlParser(), root, clock=lambda: now[0]) == 300
        before = _catalog_rows(conn)

        now[0] = 200.0
        assert inventory_root(catalog, _JsonlParser(), root, clock=lambda: now[0]) == 300

        assert _catalog_rows(conn) == before
    finally:
        conn.close()


def test_complete_walk_marks_removed_files_missing_and_restores_returning_ones(tmp_path) -> None:
    """REQ-RECON-001: absence is established by a complete walk, and a file that
    returns is present again."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    root = tmp_path / "sessions"
    root.mkdir()
    for name in ("kept", "removed"):
        (root / f"{name}.jsonl").write_text("{}\n", encoding="utf-8")
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)

        def walk() -> dict[str, bool]:
            inventory_root(catalog, _JsonlParser(), root, clock=lambda: 100.0)
            return {Path(row.source_path).stem: row.missing for row in catalog.status_page().rows}

        assert walk() == {"kept": False, "removed": False}
        (root / "removed.jsonl").unlink()
        assert walk() == {"kept": False, "removed": True}
        (root / "removed.jsonl").write_text("{}\n", encoding="utf-8")
        assert walk() == {"kept": False, "removed": False}
    finally:
        conn.close()


def test_walk_hands_the_writer_only_sources_the_catalog_does_not_hold(tmp_path) -> None:
    """REQ-RECON-019: a walk over an unchanged root sends the writer nothing, and every
    source whose observation would change the catalog still reaches it."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog
    from recall.services.reconciler import InventoryBatch, iter_inventory_batches, unobserved

    root = tmp_path / "sessions"
    root.mkdir()
    for name in ("same", "appended", "returning"):
        (root / f"{name}.jsonl").write_text("{}\n", encoding="utf-8")
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)

        def walk() -> None:
            inventory_root(catalog, _JsonlParser(), root, clock=lambda: 100.0)

        def unobserved_names() -> set[str]:
            present = catalog.root_census("codex", str(root.resolve())).entries
            return {
                Path(item.source_path).stem
                for event in iter_inventory_batches(_JsonlParser(), root, clock=lambda: 100.0)
                if isinstance(event, InventoryBatch)
                for item in unobserved(event, present).files
            }

        assert unobserved_names() == {"same", "appended", "returning"}
        walk()
        assert unobserved_names() == set()

        # A file that leaves and comes back unmodified keeps its identity, but its
        # row now says missing.
        (root / "returning.jsonl").rename(tmp_path / "away.jsonl")
        walk()
        (tmp_path / "away.jsonl").rename(root / "returning.jsonl")
        with (root / "appended.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("{}\n")
        (root / "new.jsonl").write_text("{}\n", encoding="utf-8")

        assert unobserved_names() == {"appended", "returning", "new"}
    finally:
        conn.close()


def test_capture_catalogues_a_symlinked_transcript_under_its_target(tmp_path) -> None:
    """A symlink is catalogued at the path it resolves to and counted as an alias, so
    absence detection does not trust the discovered count; a symlinked root is not."""
    from recall.services.reconciler import InventoryBatch, InventoryResult, iter_inventory_batches

    root = tmp_path / "sessions"
    (root / "day").mkdir(parents=True)
    target = root / "day" / "real.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    (root / "link.jsonl").symlink_to(target)
    (root / "notes.txt").write_text("not a transcript", encoding="utf-8")
    (tmp_path / "linked-root").symlink_to(root)

    for walked in (root, tmp_path / "linked-root"):
        events = list(iter_inventory_batches(_JsonlParser(), walked, clock=lambda: 100.0))
        captured = [
            (item.root_path, item.source_path)
            for event in events
            if isinstance(event, InventoryBatch)
            for item in event.files
        ]
        result = events[-1]
        assert isinstance(result, InventoryResult)
        assert captured == [(str(root.resolve()), str(target.resolve()))]
        assert (result.discovered_count, result.aliased_count) == (1, 1)


def test_inventory_walk_error_does_not_mark_unseen_rows_missing(tmp_path, monkeypatch) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    class Parser:
        source = "codex"
        file_pattern = "*.jsonl"

        @staticmethod
        def sidecar_paths(path: Path) -> list[Path]:
            return []

    def broken_walk(root: Path) -> object:
        raise PermissionError("denied")

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        catalog.observe(
            "codex", str(tmp_path), str(tmp_path / "prior.jsonl"), SourceSignature(1, 2, 3, 4, 5)
        )
        monkeypatch.setattr(reconciler.os, "scandir", broken_walk)
        assert inventory_root(catalog, Parser(), tmp_path, clock=lambda: 101.0) == 0
        assert not catalog.status_page().rows[0].missing
        assert conn.execute(
            "SELECT scan_complete, failure_count FROM reconciliation_roots"
        ).fetchone() == (
            False,
            1,
        )
    finally:
        conn.close()


def test_error_and_retry_are_scoped_to_source_for_shared_paths() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe("codex", "/root", "/root/shared.jsonl", signature)
        catalog.observe("grok", "/root", "/root/shared.jsonl", signature)
        catalog.fail("codex", "/root/shared.jsonl", "parse failed")
        catalog.retry_now("grok", "/root/shared.jsonl")
        assert [(row.source, row.retry_count) for row in catalog.status_page().rows] == [
            ("codex", 1),
            ("grok", 0),
        ]
    finally:
        conn.close()


def test_inventory_root_scopes_distinguish_default_disabled_and_missing(tmp_path) -> None:
    class Parser:
        source = "codex"

        def __init__(self, roots: tuple[Path, ...] | None) -> None:
            self.roots = roots

        def default_roots(self) -> list[Path]:
            return [tmp_path / "default"]

    default = inventory_root_scopes(Parser(None))
    disabled = inventory_root_scopes(Parser(()))
    configured = inventory_root_scopes(Parser((tmp_path / "missing",)))
    assert (default[0].configuration, default[0].available) == ("default", False)
    assert (disabled[0].configuration, disabled[0].root_path) == ("disabled", None)
    assert (configured[0].configuration, configured[0].available) == ("configured", False)


def test_service_sequence_rotates_oldest_work_across_scheduler_restart(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    database = tmp_path / "rotation.duckdb"
    conn = _native.duckdb_connect(str(database))
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        for index in range(8):
            catalog.observe("codex", "/root", f"/root/{index}.jsonl", signature)
        first = (
            FairScheduler(clock=lambda: 1.0)
            .select(catalog, set(), limit=1, active_since_ns=10**9)[0]
            .source
        )
        assert catalog.acknowledge("codex", first.source_path, 1, 5, "a" * 64)
        catalog.observe("codex", "/root", first.source_path, SourceSignature(1, 2, 3, 5, 6))
    finally:
        conn.close()

    conn = _native.duckdb_connect(str(database))
    try:
        second = (
            FairScheduler(clock=lambda: 1.0)
            .select(SourceCatalog(conn, clock=lambda: 1.0), set(), limit=1, active_since_ns=10**9)[
                0
            ]
            .source
        )
        assert second.source_path != first.source_path
        assert second.last_serviced_seq == 0
    finally:
        conn.close()


def test_scheduler_reserves_one_historical_service_in_every_seven_under_active_churn() -> None:
    """New active writes cannot keep an old pending source out of a seven-slot window."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    now = [0.0]
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        old_paths = [f"/root/history-{index}.jsonl" for index in range(4)]
        active_paths = {f"/root/active-{index}.jsonl" for index in range(4)}
        signature = SourceSignature(1, 2, 3, 4, 5)
        for path in old_paths:
            catalog.observe("codex", "/root", path, signature)
        for path in sorted(active_paths):
            catalog.observe("codex", "/root", path, signature)
            assert catalog.acknowledge("codex", path, 1, 5, "a" * 64)
            catalog.observe("codex", "/root", path, SourceSignature(1, 2, 3, 5, 6))

        scheduler = FairScheduler(clock=lambda: now[0])
        selected: list[str] = []
        for slot in range(28):
            item = scheduler.select(catalog, active_paths, limit=1)[0].source
            selected.append(item.source_path)
            assert catalog.acknowledge(
                "codex", item.source_path, item.desired_generation, 5, "a" * 64
            )
            now[0] += 1
            catalog.observe(
                "codex",
                "/root",
                item.source_path,
                SourceSignature(1, 2, 3, 4 + slot, 6 + slot),
            )
            newest = f"/root/active-new-{slot}.jsonl"
            active_paths.add(newest)
            catalog.observe("codex", "/root", newest, signature)
            assert catalog.acknowledge("codex", newest, 1, 5, "a" * 64)
            catalog.observe("codex", "/root", newest, SourceSignature(1, 2, 3, 100 + slot, 6))

        for start in range(0, 28, 7):
            assert any(path in old_paths for path in selected[start : start + 7])
    finally:
        conn.close()


def test_scheduler_does_not_merge_same_canonical_path_from_two_sources() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe("codex", "/root", "/root/shared.jsonl", signature)
        catalog.observe("grok", "/root", "/root/shared.jsonl", signature)

        selected = FairScheduler(clock=lambda: 1.0).select(catalog, set(), limit=2)
        assert [(item.source.source, item.source.source_path) for item in selected] == [
            ("codex", "/root/shared.jsonl"),
            ("grok", "/root/shared.jsonl"),
        ]
    finally:
        conn.close()


def test_rewritten_active_source_rotates_behind_unserved_active_source() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        signature = SourceSignature(1, 2, 3, 4, 5)
        active_paths = {"/root/a.jsonl", "/root/b.jsonl"}
        for path in sorted(active_paths):
            catalog.observe("codex", "/root", path, signature)
            assert catalog.acknowledge("codex", path, 1, 5, "a" * 64)
            catalog.observe("codex", "/root", path, SourceSignature(1, 2, 3, 5, 6))

        prior_sequences = {row.source_path: row.last_serviced_seq for row in catalog.pending()}
        scheduler = FairScheduler(clock=lambda: 1.0)
        first = scheduler.select(catalog, active_paths, limit=1)[0].source
        assert catalog.acknowledge(
            "codex", first.source_path, first.desired_generation, 5, "a" * 64
        )
        catalog.observe("codex", "/root", first.source_path, SourceSignature(1, 2, 3, 6, 7))
        second = scheduler.select(catalog, active_paths, limit=1)[0].source
        assert second.source_path != first.source_path
        assert second.last_serviced_seq == prior_sequences[second.source_path]
    finally:
        conn.close()


def test_stale_completion_cannot_replace_a_newer_committed_generation() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        first = catalog.observe("codex", "/root", "/root/a.jsonl", SourceSignature(1, 2, 3, 4, 5))
        second = catalog.observe("codex", "/root", "/root/a.jsonl", SourceSignature(1, 2, 3, 5, 6))
        assert catalog.acknowledge("codex", "/root/a.jsonl", second, 6, "b" * 64)
        assert not catalog.acknowledge("codex", "/root/a.jsonl", first, 5, "a" * 64)
        row = catalog.status_page().rows[0]
        assert (row.committed_generation, row.committed_offset, row.committed_prefix_sha256) == (
            second,
            6,
            "b" * 64,
        )
    finally:
        conn.close()


def test_committed_content_and_ack_survive_restart_but_uncommitted_pair_does_not(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    database = tmp_path / "atomic-content.duckdb"
    conn = _native.duckdb_connect(str(database))
    try:
        ensure_schema(conn, embed_dim=8)
        conn.execute("CREATE TABLE owned_content (generation BIGINT PRIMARY KEY, body TEXT)")
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        generation = catalog.observe(
            "codex", "/root", "/root/a.jsonl", SourceSignature(1, 2, 3, 4, 5)
        )
        conn.execute("BEGIN")
        conn.execute("INSERT INTO owned_content VALUES (?, ?)", [generation, "before-crash"])
        assert catalog.acknowledge("codex", "/root/a.jsonl", generation, 5, "a" * 64)
        conn.execute("ROLLBACK")
        assert conn.execute("SELECT * FROM owned_content").fetchall() == []
        assert catalog.pending()[0].committed_generation == 0

        conn.execute("BEGIN")
        conn.execute("INSERT INTO owned_content VALUES (?, ?)", [generation, "after-commit"])
        assert catalog.acknowledge("codex", "/root/a.jsonl", generation, 5, "a" * 64)
        conn.execute("COMMIT")
    finally:
        conn.close()

    conn = _native.duckdb_connect(str(database))
    try:
        catalog = SourceCatalog(conn, clock=lambda: 2.0)
        assert conn.execute("SELECT body FROM owned_content").fetchall() == [("after-commit",)]
        assert catalog.pending() == []
    finally:
        conn.close()


def test_interrupted_inventory_records_exact_failures_and_bounded_details(
    tmp_path, monkeypatch
) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    class Parser:
        source = "codex"
        file_pattern = "*.jsonl"

        @staticmethod
        def sidecar_paths(path: Path) -> list[Path]:
            return []

    original_scandir = reconciler.os.scandir
    for index in range(40):
        (tmp_path / f"denied-{index}").mkdir()

    def interrupted_walk(root: Path) -> object:
        if root != tmp_path:
            raise PermissionError(f"{root.name}: " + "x" * 300)
        return original_scandir(root)

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        catalog.observe(
            "codex", str(tmp_path), str(tmp_path / "prior.jsonl"), SourceSignature(1, 2, 3, 4, 5)
        )
        monkeypatch.setattr(reconciler.os, "scandir", interrupted_walk)
        assert inventory_root(catalog, Parser(), tmp_path, clock=lambda: 2.0) == 0
        scan = conn.execute(
            "SELECT scan_complete, failure_count, failures FROM reconciliation_roots"
        ).fetchone()
        assert scan is not None
        scan_complete, failure_count, failures = scan
        assert (scan_complete, failure_count) == (False, 40)
        assert len(json.loads(failures)) == 32
        assert all(len(detail) <= 256 for detail in json.loads(failures))
        assert not catalog.status_page().rows[0].missing
    finally:
        conn.close()


def test_every_original_pending_source_is_serviced_within_seven_times_population() -> None:
    """A continually dirty oldest path yields to every other original pending path."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    now = [1.0]
    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        originals = {f"/root/original-{index}.jsonl" for index in range(8)}
        for path in sorted(originals):
            catalog.observe("codex", "/root", path, SourceSignature(1, 2, 3, 4, 5))
            now[0] += 1
        scheduler = FairScheduler(clock=lambda: now[0])
        serviced: set[str] = set()
        for slot in range(56):
            item = scheduler.select(catalog, set(), limit=1)[0].source
            # A write arrives during preparation, so acknowledgment never clears
            # this source's original pending age.
            catalog.observe(
                "codex",
                "/root",
                item.source_path,
                SourceSignature(1, 2, 100 + slot, 100 + slot, 6 + slot),
            )
            assert catalog.acknowledge(
                "codex", item.source_path, item.desired_generation, 5, "a" * 64
            )
            serviced.add(item.source_path)
            now[0] += 1
            catalog.observe(
                "codex", "/root", f"/root/new-{slot}.jsonl", SourceSignature(1, 2, 3, 4, 5)
            )
        assert originals <= serviced
    finally:
        conn.close()


def test_process_death_preserves_atomic_content_and_catalog_checkpoint(tmp_path: Path) -> None:
    """Kill at the actual transaction boundary, then recover through DuckDB WAL."""
    import selectors
    import subprocess
    import sys

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    program = """
import sys
import duckdb
from recall import _native
from recall.db.source_files import SourceCatalog
conn = _native.duckdb_connect(sys.argv[1])
conn.execute('BEGIN')
conn.execute("INSERT INTO owned_content VALUES ('captured-generation')")
assert SourceCatalog(conn, clock=lambda: 1.0).acknowledge('codex', '/root/a', 1, 5, 'a' * 64)
if sys.argv[2] == 'commit':
    conn.execute('COMMIT')
print('boundary', flush=True)
sys.stdin.readline()
"""
    for committed in (False, True):
        database = tmp_path / f"death-{committed}.duckdb"
        conn = _native.duckdb_connect(str(database))
        ensure_schema(conn, embed_dim=8)
        conn.execute("CREATE TABLE owned_content (body TEXT)")
        SourceCatalog(conn, clock=lambda: 1.0).observe(
            "codex", "/root", "/root/a", SourceSignature(1, 2, 3, 4, 5)
        )
        conn.close()
        process = subprocess.Popen(
            [sys.executable, "-c", program, str(database), "commit" if committed else "open"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert process.stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=10), "child did not reach the transaction boundary"
                assert process.stdout.readline() == b"boundary\n"
            process.kill()
            process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)
        conn = _native.duckdb_connect(str(database))
        try:
            expected = [("captured-generation",)] if committed else []
            assert conn.execute("SELECT * FROM owned_content").fetchall() == expected
            row = SourceCatalog(conn, clock=lambda: 2.0).status_page().rows[0]
            assert row.committed_generation == (1 if committed else 0)
            assert row.desired_generation == 1
        finally:
            conn.close()


def test_sidecar_same_size_same_mtime_rewrite_creates_pending_generation(tmp_path: Path) -> None:
    import os

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    sidecar = tmp_path / "metadata.json"
    sidecar.write_text('{"title":"old"}')
    (tmp_path / "rollout.jsonl").write_text("{}\n")

    class Parser:
        source = "codex"
        file_pattern = "*.jsonl"

        @staticmethod
        def sidecar_paths(path: Path) -> list[Path]:
            return [sidecar]

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        inventory_root(catalog, Parser(), tmp_path, clock=lambda: 1.0)
        first = catalog.status_page().rows[0]
        assert catalog.acknowledge("codex", first.source_path, 1, 3, "a" * 64)
        before = sidecar.stat()
        sidecar.write_text('{"title":"new"}')
        os.utime(sidecar, ns=(before.st_atime_ns, before.st_mtime_ns))
        inventory_root(catalog, Parser(), tmp_path, clock=lambda: 2.0)
        assert catalog.status_page().rows[0].desired_generation == 2
    finally:
        conn.close()


def test_batched_observations_preserve_generation_retry_and_membership() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(None, None, 3, 4, 5, 0, "sidecars")
        observations = [
            ("codex", "/root", f"/root/{name}", signature) for name in ("same", "changed")
        ]
        catalog.observe_batch(observations)
        catalog.acknowledge("codex", "/root/same", 1, 5, "a" * 64)
        catalog.fail("codex", "/root/changed", "blocked")
        now[0] = 110.0
        catalog.observe_batch(observations)
        same = catalog.get("codex", "/root/same")
        changed = catalog.get("codex", "/root/changed")
        assert same is not None and same.current and same.first_pending_at is None
        assert changed is not None and changed.desired_generation == 1
        assert changed.retry_count == 1 and changed.next_retry_at == 102.0
        assert changed.first_pending_at == 100.0
        catalog.observe_batch(
            [("codex", "/new-root", "/root/changed", replace(signature, sidecar_signature="new"))],
        )
        changed = catalog.get("codex", "/root/changed")
        assert changed is not None and changed.desired_generation == 2
        assert changed.root_path == "/root"
        catalog.reassign_roots([("codex\x1f/root/changed", "/new-root")])
        rerooted = catalog.get("codex", "/root/changed")
        assert rerooted is not None and rerooted.root_path == "/new-root"
        assert changed.next_retry_at == 0 and changed.first_pending_at == 100.0
        assert changed.last_error == "blocked" and changed.committed_generation == 0
    finally:
        conn.close()


def test_inventory_refresh_preserves_indexed_rows_for_unchanged_signatures() -> None:
    """REQ-RECON-019: refreshing scan membership must not rewrite unchanged indexes."""
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(None, None, 3, 4, 5, 0, "sidecars")
        catalog.observe_batch(
            [("codex", "/root", f"/root/{name}", signature) for name in ("same", "changed")],
        )
        assert catalog.acknowledge("codex", "/root/same", 1, 5, "a" * 64)
        catalog.fail("codex", "/root/changed", "blocked")
        before = dict(conn.execute("SELECT source_path, rowid FROM source_files").fetchall())
        now[0] = 110.0
        catalog.observe_batch(
            [
                ("codex", "/new-root", "/root/same", signature),
                ("codex", "/root", "/root/changed", replace(signature, size=6)),
            ],
        )
        catalog.reassign_roots([("codex\x1f/root/same", "/new-root")])
        same = catalog.get("codex", "/root/same")
        changed = catalog.get("codex", "/root/changed")
        assert same is not None and same.current and same.root_path == "/new-root"
        assert same.first_pending_at is None
        assert changed is not None and changed.desired_generation == 2
        assert changed.retry_count == 1 and changed.next_retry_at == 0
        assert changed.last_error == "blocked" and changed.first_pending_at == 100.0
        assert conn.execute(
            "SELECT observed_at FROM source_files ORDER BY source_path"
        ).fetchall() == [(110.0,), (110.0,)]
        # Neither row moves. DuckDB rewrites a row whose UPDATE names an indexed
        # column, so before REQ-MIG-010 retired idx_source_files_pending the
        # changed row was physically reinserted on every refresh; dropping that
        # index makes the same logical update an in-place write.
        after = dict(conn.execute("SELECT source_path, rowid FROM source_files").fetchall())
        assert after["/root/same"] == before["/root/same"]
        assert after["/root/changed"] == before["/root/changed"]
    finally:
        conn.close()


def test_mixed_inventory_refresh_respects_caller_rollback() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe_batch(
            [("codex", "/root", f"/root/{name}", signature) for name in ("same", "changed")],
        )
        assert catalog.acknowledge("codex", "/root/changed", 1, 5, "a" * 64)
        before = conn.execute("SELECT * FROM source_files ORDER BY source_key").fetchall()
        conn.execute("BEGIN TRANSACTION")
        now[0] = 110.0
        catalog.observe_batch(
            [
                ("codex", "/new-root", "/root/same", signature),
                ("codex", "/root", "/root/changed", replace(signature, size=6)),
                ("codex", "/root", "/root/new", signature),
            ],
        )
        catalog.reassign_roots([("codex\x1f/root/same", "/new-root")])
        assert conn.execute(
            "SELECT source_path, root_path, desired_generation, first_pending_at "
            "FROM source_files ORDER BY source_key"
        ).fetchall() == [
            ("/root/changed", "/root", 2, 110.0),
            ("/root/new", "/root", 1, 110.0),
            ("/root/same", "/new-root", 1, 100.0),
        ]
        conn.execute("ROLLBACK")
        assert conn.execute("SELECT * FROM source_files ORDER BY source_key").fetchall() == before
        # The handle remains usable, and an unchanged re-observation writes nothing.
        catalog.observe_batch([("codex", "/root", "/root/changed", signature)])
        assert conn.execute("SELECT * FROM source_files ORDER BY source_key").fetchall() == before
    finally:
        conn.close()


def test_batched_aliases_preserve_each_observed_change() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        first = SourceSignature(1, 2, 3, 4, 5)
        catalog.observe_batch(
            [
                ("codex", "/root", "/root/same", first),
                ("codex", "/root", "/root/same", replace(first, size=6)),
                ("codex", "/root", "/root/same", replace(first, size=7)),
            ]
        )
        result = catalog.get("codex", "/root/same")
        assert result is not None and result.desired_generation == 3
        assert result.signature is not None and result.signature.size == 7
        assert result.first_pending_at == 100.0
    finally:
        conn.close()


def test_batched_signatures_retain_integer_precision_above_float_range() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        first = SourceSignature(None, None, 2**60 + 1, 2**60 + 3, 5, 2**60 + 7, "s")
        catalog.observe_batch([("codex", "/root", "/root/session", first)])
        row = catalog.get("codex", "/root/session")
        assert row is not None and row.signature == first
        second = replace(first, mtime_ns=first.mtime_ns + 1)
        catalog.observe_batch([("codex", "/root", "/root/session", second)])
        row = catalog.get("codex", "/root/session")
        assert row is not None and row.signature == second and row.desired_generation == 2
    finally:
        conn.close()


def test_inventory_refresh_cannot_outrank_a_pending_source_write() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [1000.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(1, 2, 3, 1000 * 10**9, 5)
        catalog.observe("codex", "/root", "/root/writing", signature)
        catalog.acknowledge("codex", "/root/writing", 1, 5, "a" * 64)
        now[0] = 1001.0
        catalog.observe("codex", "/root", "/root/writing", replace(signature, size=6))
        history = [
            ("codex", "/root", f"/root/old-{index}", replace(signature, mtime_ns=1))
            for index in range(100)
        ]
        now[0] = 1002.0
        catalog.observe_batch(history)
        now[0] = 1003.0
        catalog.observe_batch(history)
        selected = FairScheduler(clock=lambda: now[0]).select(catalog, set(), limit=7)
        assert "/root/writing" in {item.source.source_path for item in selected}
        assert any(item.source.source_path.startswith("/root/old-") for item in selected)
    finally:
        conn.close()


def test_already_serviced_pending_work_keeps_its_bound_under_new_arrivals() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [1000.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(1, 2, 3, 1000 * 10**9, 5)
        target = "/root/resumed"
        catalog.observe("codex", "/root", target, signature)
        catalog.acknowledge("codex", target, 1, 5, "a" * 64)
        now[0] += 1
        catalog.observe("codex", "/root", target, replace(signature, size=6))
        active = {target}
        scheduler = FairScheduler(clock=lambda: now[0])
        serviced = []
        for number in range(7):
            now[0] += 1
            incoming = f"/root/arrival-{number}"
            catalog.observe("codex", "/root", incoming, signature)
            active.add(incoming)
            item = scheduler.select(catalog, active, limit=1)[0].source
            serviced.append(item.source_path)
            assert item.signature is not None
            catalog.acknowledge(
                "codex", item.source_path, item.desired_generation, item.signature.size, "a" * 64
            )
        assert target in serviced, "new arrivals starved work pending before their arrival"
    finally:
        conn.close()


def test_recent_mtime_uses_recent_lane_without_activity_evidence() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1000.0)
        signature = SourceSignature(1, 2, 3, 990 * 10**9, 5)
        catalog.observe_batch(
            [("codex", "/root", f"/root/active-{index}", signature) for index in range(100)]
        )
        catalog.observe_batch(
            [
                ("codex", "/root", f"/root/old-{index}", replace(signature, mtime_ns=1))
                for index in range(100)
            ]
        )
        active, recent, oldest = catalog.priority_pending(set(), active_since_ns=900 * 10**9)
        assert active == []
        assert recent
        assert all(item.source_path.startswith("/root/active-") for item in recent)
        assert oldest
    finally:
        conn.close()


def _v29_catalog_conn(to_schema_v29) -> duckdb.DuckDBPyConnection:
    """An in-memory catalog still shaped like schema version 29 (REQ-MIG-010)."""
    from recall.db.schema import ensure_schema

    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn, embed_dim=8)
    return to_schema_v29(conn)


def test_migrated_catalog_keeps_pending_ack_and_missing_convergence(
    tmp_path, to_schema_v29
) -> None:
    """REQ-MIG-010: version 30 preserves every reconciliation invariant."""
    from dataclasses import replace

    from recall.db.schema import SCHEMA_VERSION, _get_schema_version, ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _v29_catalog_conn(to_schema_v29)
    try:
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        signature = SourceSignature(None, None, 3, 4, 5, 0, "sidecars")
        present = tmp_path / "present.jsonl"
        present.write_text("{}\n", encoding="utf-8")
        gone = tmp_path / "gone.jsonl"
        root = str(tmp_path)
        catalog.observe_batch(
            [
                ("codex", root, str(present), signature),
                ("codex", root, str(gone), signature),
            ]
        )
        assert catalog.acknowledge("codex", str(present), 1, 5, "a" * 64)
        catalog.fail("codex", str(gone), "blocked")
        now[0] = 110.0
        catalog.observe_batch([("codex", root, str(present), replace(signature, size=6))])
        before_pending = [row.source_path for row in catalog.pending(limit=8)]
        assert before_pending == [str(gone), str(present)]

        ensure_schema(conn, embed_dim=8)

        # The invariants below only mean anything once the migration has run.
        assert _get_schema_version(conn) == SCHEMA_VERSION == 46
        assert "inventory_generation" not in {
            str(row[1]) for row in conn.execute("PRAGMA table_info('source_files')").fetchall()
        }

        migrated = SourceCatalog(conn, clock=lambda: now[0])
        assert [row.source_path for row in migrated.pending(limit=8)] == before_pending
        assert migrated.acknowledge("codex", str(present), 2, 6, "b" * 64)
        assert [row.source_path for row in migrated.pending(limit=8)] == [str(gone)]
        current = migrated.get("codex", str(present))
        assert current is not None and current.current
        failed = migrated.get("codex", str(gone))
        assert failed is not None and failed.last_error == "blocked"

        # Missing-source convergence still runs off the catalog, not the walk.
        result = reconciler.InventoryResult(
            source="codex",
            root_path=root,
            started_at=110.0,
            finished_at=111.0,
            discovered_count=1,
            failures=(),
            failure_count=0,
        )
        reconciler.mark_vanished_sources(migrated, result)
        vanished = migrated.get("codex", str(gone))
        assert vanished is not None and vanished.missing
        assert migrated.present_count("codex", root) == 1
    finally:
        conn.close()


def test_selected_source_is_the_whole_catalog_row_including_its_resume_proof() -> None:
    from dataclasses import replace

    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        signature = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=4, size=5)
        generation = catalog.observe("codex", "/root", "/root/a.jsonl", signature)
        assert catalog.acknowledge(
            "codex", "/root/a.jsonl", generation, 5, "a" * 64, checkpoint="proof-at-5"
        )
        catalog.observe("codex", "/root", "/root/a.jsonl", replace(signature, size=9))

        (scheduled,) = FairScheduler(clock=lambda: 100.0).select(
            catalog, {"/root/a.jsonl"}, limit=1, eligible_roots=(("codex", "/root"),)
        )

        assert scheduled.source == catalog.get("codex", "/root/a.jsonl")
        assert scheduled.source.normalization_checkpoint == "proof-at-5"
    finally:
        conn.close()


def test_source_no_longer_pending_when_claimed_yields_its_turn_to_the_next() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import PendingSource, SourceCatalog, SourceSignature

    class AcknowledgedAfterLaneRead(SourceCatalog):
        def priority_pending(
            self, active_paths: set[str], **options
        ) -> tuple[list[PendingSource], list[PendingSource], list[PendingSource]]:
            lanes = super().priority_pending(active_paths, **options)
            served = self.get("codex", "/root/live.jsonl")
            assert served is not None
            assert self.acknowledge(
                "codex", served.source_path, served.desired_generation, 5, "a" * 64
            )
            return lanes

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = AcknowledgedAfterLaneRead(conn, clock=lambda: 100.0)
        signature = SourceSignature(dev=1, inode=2, ctime_ns=3, mtime_ns=4, size=5)
        catalog.observe("codex", "/root", "/root/live.jsonl", signature)
        catalog.observe("codex", "/root", "/root/history.jsonl", signature)

        scheduled = FairScheduler(clock=lambda: 100.0).select(
            catalog, {"/root/live.jsonl"}, limit=2
        )

        assert [(item.source.source_path, item.lane) for item in scheduled] == [
            ("/root/history.jsonl", "active")
        ]
        assert not scheduled[0].source.current
    finally:
        conn.close()


def test_captured_append_precedes_activity_tagged_arrivals() -> None:
    """A root modification event on a first capture cannot consume append preference."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        append_path = "/root/existing.jsonl"
        original = SourceSignature(1, 2, 3, 100, 5)
        catalog.observe("codex", "/root", append_path, original)
        assert catalog.acknowledge("codex", append_path, 1, 5, "a" * 64)
        arrivals = {f"/root/arrival-{i:03}.jsonl" for i in range(300)}
        for path in sorted(arrivals):
            catalog.observe("codex", "/root", path, original)
        now[0] += 1
        catalog.observe("codex", "/root", append_path, SourceSignature(1, 2, 4, 101, 6))

        selected = FairScheduler(clock=lambda: now[0]).select(
            catalog, arrivals | {append_path}, limit=1
        )
        assert selected[0].source.source_path == append_path
    finally:
        conn.close()


@pytest.mark.parametrize("sidecar", [False, True])
@pytest.mark.parametrize("size", [5, 6])
def test_recent_captured_changes_precede_arrivals_without_notifications(
    sidecar: bool, size: int
) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 100.0)
        path = "/root/captured.jsonl"
        catalog.observe("codex", "/root", path, SourceSignature(1, 2, 1, 1, 5))
        assert catalog.acknowledge("codex", path, 1, 5, "a" * 64)
        catalog.observe(
            "codex",
            "/root",
            path,
            SourceSignature(1, 2, 90, 1 if sidecar else 90, size, 90 if sidecar else 0),
        )
        # An even newer first capture has no right to the captured activity slots.
        catalog.observe("codex", "/root", "/root/arrival.jsonl", SourceSignature(1, 3, 99, 99, 5))
        selected = FairScheduler(clock=lambda: 100.0).select(
            catalog, set(), limit=1, active_since_ns=80
        )
        assert selected[0].source.source_path == path
        assert selected[0].is_active
    finally:
        conn.close()


def test_new_transcripts_after_fresh_burst_receive_service_within_seven_slots() -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        burst = {f"/root/burst-{i:03}.jsonl" for i in range(150)}
        for path in sorted(burst):
            catalog.observe("codex", "/root", path, SourceSignature(1, 2, 3, 100, 5))
        scheduler = FairScheduler(clock=lambda: now[0])
        first = scheduler.select(catalog, burst, limit=1)[0].source
        assert catalog.acknowledge("codex", first.source_path, 1, 5, "a" * 64)
        now[0] += 3
        probes = {("claude_code", "/root/late-claude.jsonl"), ("codex", "/root/late-codex.jsonl")}
        for source, path in sorted(probes):
            catalog.observe(source, "/root", path, SourceSignature(1, 3, 4, 103, 5))
        # The same policy covers either discovery-only or event-tagged arrivals.
        active = burst | {path for _, path in probes}
        served = set()
        for _ in range(7):
            item = scheduler.select(catalog, active, limit=1)[0].source
            served.add((item.source, item.source_path))
            assert catalog.acknowledge(item.source, item.source_path, 1, 5, "a" * 64)
        assert probes <= served
    finally:
        conn.close()


@pytest.mark.parametrize("mtime_ns", [1, 100_000_000_000])
def test_original_backlog_finishes_within_bound_under_continuous_arrivals(mtime_ns: int) -> None:
    """Both moved-in old history and fresh bursts retain their oldest reserved service."""
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature

    conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(conn, embed_dim=8)
        now = [100.0]
        catalog = SourceCatalog(conn, clock=lambda: now[0])
        original = {f"/root/original-{i:03}.jsonl" for i in range(12)}
        for path in sorted(original):
            catalog.observe("codex", "/root", path, SourceSignature(1, 2, 3, mtime_ns, 5))
        scheduler = FairScheduler(clock=lambda: now[0])
        active = set(original)
        served = set()
        for slot in range(7 * len(original)):
            now[0] += 1
            arrival = f"/root/new-{slot:03}.jsonl"
            active.add(arrival)
            catalog.observe(
                "codex",
                "/root",
                arrival,
                SourceSignature(1, 3, 4, int(now[0] * 1e9), 5),
            )
            item = scheduler.select(catalog, active, limit=1, active_since_ns=50_000_000_000)[
                0
            ].source
            served.add(item.source_path)
            assert catalog.acknowledge(item.source, item.source_path, 1, 5, "a" * 64)
            if original <= served:
                break
        assert original <= served
    finally:
        conn.close()


def test_directory_link_removal_changes_membership_without_losing_target(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    transcript = target / "session.jsonl"
    transcript.write_text("{}\n")
    first, second = root / "first", root / "second"
    first.symlink_to(target, target_is_directory=True)
    second.symlink_to(target, target_is_directory=True)
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        for removed in (None, first, second):
            if removed is not None:
                removed.unlink()
            inventory_root(catalog, _JsonlParser(), root, clock=lambda: 1.0)
            item = catalog.get("codex", str(transcript))
            assert item is not None
            assert item.missing is (removed == second)
            assert item.desired_generation == 1
            assert transcript.exists()


def test_incomplete_link_walk_preserves_previous_membership(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    root = tmp_path / "root"
    root.mkdir()
    transcript = root / "session.jsonl"
    transcript.write_text("{}\n")
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        inventory_root(catalog, _JsonlParser(), root, clock=lambda: 1.0)
        transcript.unlink()
        broken = root / "broken"
        broken.symlink_to(tmp_path / "absent", target_is_directory=True)
        inventory_root(catalog, _JsonlParser(), root, clock=lambda: 2.0)
        item = catalog.get("codex", str(transcript))
        assert item is not None and not item.missing
        assert conn.execute(
            "SELECT scan_complete, failure_count FROM reconciliation_roots"
        ).fetchone() == (False, 1)
        broken.unlink()
        inventory_root(catalog, _JsonlParser(), root, clock=lambda: 3.0)
        item = catalog.get("codex", str(transcript))
        assert item is not None and item.missing


@pytest.mark.parametrize(
    "limit",
    [
        "ROOT_LIMIT",
        "DIRECTORY_LIMIT",
        "FILE_LINK_LIMIT",
        "DEPTH_LIMIT",
        "DIRECTORY_ENTRY_LIMIT",
        "SCAN_ENTRY_LIMIT",
    ],
)
def test_traversal_limits_leave_prior_membership_incomplete(tmp_path, monkeypatch, limit) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature
    from recall.parsers import discovery

    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "external"
    target.mkdir()
    (target / "session.jsonl").write_text("{}\n")
    (root / "directory").mkdir()
    (root / "file.jsonl").symlink_to(target / "session.jsonl")
    monkeypatch.setattr(discovery, limit, 0)
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        prior = str(root / "prior.jsonl")
        catalog.observe("codex", str(root), prior, SourceSignature(1, 2, 3, 4, 5))
        inventory_root(catalog, _JsonlParser(), root, clock=lambda: 2.0)
        item = catalog.get("codex", prior)
        assert item is not None and not item.missing
        row = conn.execute(
            "SELECT scan_complete, failure_count, failures FROM reconciliation_roots"
        ).fetchone()
        assert row is not None and row[0] is False and row[1] > 0
        assert "limit=" in row[2]


def test_topology_change_during_capture_cannot_finalize_absence(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature
    from recall.services.reconciler import (
        InventoryBatch,
        finish_inventory_scan,
        iter_inventory_batches,
        persist_inventory_batch,
    )

    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    (target / "session.jsonl").write_text("{}\n")
    link = root / "link"
    link.symlink_to(target, target_is_directory=True)
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        prior = str(root / "prior.jsonl")
        catalog.observe("codex", str(root), prior, SourceSignature(1, 2, 3, 4, 5))
        events = iter(iter_inventory_batches(_JsonlParser(), root, clock=lambda: 1.0, chunk_size=1))
        event = next(events)
        assert isinstance(event, InventoryBatch)
        persist_inventory_batch(catalog, event)
        link.unlink()
        for result in events:
            assert not isinstance(result, InventoryBatch)
            assert not result.complete
            finish_inventory_scan(catalog, result)
        item = catalog.get("codex", prior)
        assert item is not None and not item.missing


def test_file_replaced_by_link_transfers_canonical_membership(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog

    root = tmp_path / "root"
    root.mkdir()
    original = root / "session.jsonl"
    original.write_text("{}\n")
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        inventory_root(catalog, _JsonlParser(), root, clock=lambda: 1.0)
        moved = tmp_path / "external.jsonl"
        original.rename(moved)
        original.symlink_to(moved)
        inventory_root(catalog, _JsonlParser(), root, clock=lambda: 2.0)
        prior = catalog.get("codex", str(original))
        current = catalog.get("codex", str(moved))
        assert prior is not None and prior.missing
        assert current is not None and not current.missing
        assert current.root_path == str(root)


def test_notification_cannot_transfer_inventory_ownership(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog
    from recall.services.reconciler import (
        CapturedSource,
        InventoryBatch,
        persist_inventory_batch,
        stat_signature,
    )

    target = tmp_path / "target.jsonl"
    target.write_text("{}\n")
    signature = stat_signature(target)
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        catalog.observe("codex", "/original-root", str(target), signature)
        batch = InventoryBatch((CapturedSource("codex", "/other-root", str(target), signature),))
        persist_inventory_batch(catalog, batch, notification=True)
        item = catalog.get("codex", str(target))
        assert item is not None and item.root_path == "/original-root"
        assert item.desired_generation == 1 and not item.missing


def test_cancelled_capture_retains_prior_membership(tmp_path) -> None:
    from recall.db.schema import ensure_schema
    from recall.db.source_files import SourceCatalog, SourceSignature
    from recall.parsers.discovery import discovery_cancellation
    from recall.services.reconciler import (
        InventoryBatch,
        finish_inventory_scan,
        iter_inventory_batches,
        persist_inventory_batch,
    )

    root = tmp_path / "root"
    root.mkdir()
    for index in range(3):
        (root / f"{index}.jsonl").write_text("{}\n")
    cancelled = False
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=8)
        catalog = SourceCatalog(conn, clock=lambda: 1.0)
        prior = str(root / "prior.jsonl")
        catalog.observe("codex", str(root), prior, SourceSignature(1, 2, 3, 4, 5))
        with discovery_cancellation(lambda: cancelled):
            events = iter(
                iter_inventory_batches(_JsonlParser(), root, clock=lambda: 1.0, chunk_size=1)
            )
            first = next(events)
            assert isinstance(first, InventoryBatch) and len(first.files) == 1
            persist_inventory_batch(catalog, first)
            cancelled = True
            remaining = list(events)
        assert len(remaining) == 1 and not isinstance(remaining[0], InventoryBatch)
        result = remaining[0]
        assert not result.complete and "cancelled" in result.failures[0]
        finish_inventory_scan(catalog, result)
        item = catalog.get("codex", prior)
        assert item is not None and not item.missing
