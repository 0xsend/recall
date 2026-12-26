"""Metadata IO floors for periodic inventories and live discovery."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pytest
from recall.core.types import Source
from recall.parsers import get_parser
from recall.parsers.codex import CodexParser
from recall.parsers.discovery import DiscoveryScope
from recall.services.reconciler import InventoryBatch, InventoryResult, iter_inventory_batches


def test_inventory_reuses_directory_entry_metadata(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rollout-history.jsonl"
    path.write_text("{}\n")
    parser = CodexParser(roots=(tmp_path,))
    stat = Path.stat
    reads = []

    def count(path: Path, **kwargs):
        if path.name == "rollout-history.jsonl":
            reads.append(path)
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", count)
    batches = list(iter_inventory_batches(parser, tmp_path, clock=lambda: 1.0))
    captures = [
        item for batch in batches if isinstance(batch, InventoryBatch) for item in batch.files
    ]
    assert [(item.source_path, item.signature.size) for item in captures] == [(str(path), 3)]
    # The directory entry supplies the first observation; one fresh stat after
    # sidecar capture proves it stayed stable. Plain Codex selection needs no IO.
    assert len(reads) <= 1


def test_live_sweep_reuses_metadata_without_restatting_history(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rollout-history.jsonl"
    path.write_text("{}\n")
    os.utime(path, (1, 1))
    parser = CodexParser(roots=(tmp_path,))
    stat = Path.stat
    reads = []

    def count(path: Path, **kwargs):
        if path.name == "rollout-history.jsonl":
            reads.append(path)
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", count)
    assert parser.live_candidates(now=datetime.fromtimestamp(1000), idle_threshold=100) == []
    assert reads == []


def test_plain_representation_appearing_during_linked_capture_is_not_acknowledged(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "outside" / "rollout-linked.jsonl"
    target.parent.mkdir()
    compressed = target.with_suffix(".jsonl.zst")
    compressed.write_bytes(b"compressed representation")
    (root / "rollout-entrance.jsonl").symlink_to(compressed)

    class Parser(CodexParser):
        def sidecar_paths(self, path: Path) -> list[Path]:
            # Force plain-first selection to change outside the directory scope
            # while metadata is captured, without modifying the link entrance.
            target.write_bytes(b"authoritative plain representation")
            return []

    events = list(iter_inventory_batches(Parser(roots=(root,)), root, clock=lambda: 1.0))
    assert not [event for event in events if isinstance(event, InventoryBatch)]
    result = next(event for event in events if isinstance(event, InventoryResult))
    assert not result.complete
    assert any("source changed during capture" in failure for failure in result.failures)


@pytest.mark.parametrize("operation", ["append", "rewrite", "create", "move", "delete", "link"])
@pytest.mark.parametrize("source", list(Source))
def test_periodic_inventory_finds_changes_without_notifications(
    tmp_path: Path, operation: str, source: Source
):
    root = tmp_path / "root"
    root.mkdir()
    name = {
        Source.CODEX: "rollout-history.jsonl",
        Source.GROK: "chat_history.jsonl",
        Source.KIMI_CODE: "wire.jsonl",
        Source.ANTIGRAVITY_CLI: "transcript_full.jsonl",
    }.get(source, "history.jsonl")
    path = root / name
    path.write_text("{}\n")
    parser = get_parser(source)
    parser.roots = (root,)

    def inventory():
        batches = list(iter_inventory_batches(parser, root, clock=lambda: 1.0))
        return {
            item.source_path: item.signature.size
            for batch in batches
            if isinstance(batch, InventoryBatch)
            for item in batch.files
        }

    assert inventory() == {str(path): 3}
    directory_mtime = root.stat().st_mtime_ns
    if operation == "append":
        with path.open("a") as stream:
            stream.write("{}\n")
        assert root.stat().st_mtime_ns == directory_mtime
        expected = {str(path): 6}
    elif operation == "rewrite":
        path.write_text("[]\n[]\n")
        assert root.stat().st_mtime_ns == directory_mtime
        expected = {str(path): 6}
    elif operation == "create":
        (root / "new").mkdir()
        created = root / "new" / name
        created.write_text("[]\n")
        expected = {str(path): 3, str(created): 3}
    elif operation == "move":
        (root / "moved").mkdir()
        moved = root / "moved" / name
        path.rename(moved)
        expected = {str(moved): 3}
    elif operation == "delete":
        path.unlink()
        expected = {}
    else:
        target = tmp_path / "outside"
        target.mkdir()
        linked = target / name
        linked.write_text("[]\n")
        (root / "delegated").symlink_to(target, target_is_directory=True)
        expected = {str(path): 3, str(linked): 3}
    assert inventory() == expected
    scope = DiscoveryScope.build(parser)
    assert scope.revalidate()


def test_inventory_lists_each_directory_once(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "01").mkdir()
    (tmp_path / "02").mkdir()
    (tmp_path / "01" / "rollout-01.jsonl").write_text("{}\n")
    (tmp_path / "02" / "rollout-02.jsonl.zst").write_bytes(b"compressed representation")
    parser = CodexParser(roots=(tmp_path,))
    scandir = os.scandir
    listed = []

    def count(path):
        listed.append(Path(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", count)
    events = list(iter_inventory_batches(parser, tmp_path, clock=lambda: 1.0))
    captures = [
        item.source_path
        for event in events
        if isinstance(event, InventoryBatch)
        for item in event.files
    ]
    assert sorted(captures) == [
        str(tmp_path / day / f"rollout-{day}.jsonl") for day in ("01", "02")
    ]
    assert sorted(listed) == sorted({tmp_path, tmp_path / "01", tmp_path / "02"})


def test_plain_representation_appearing_after_listing_fails_revalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.parsers import discovery

    root = tmp_path.resolve()
    root_str = str(root)
    compressed = root / "rollout-history.jsonl.zst"
    plain = root / "rollout-history.jsonl"
    compressed.write_bytes(b"compressed representation")
    directory_status = root.stat()
    orig_stat = discovery._stat_directory

    def same_tick(path: str) -> os.stat_result:
        if path == root_str:
            return directory_status
        return orig_stat(path)

    monkeypatch.setattr(discovery, "_stat_directory", same_tick)
    parser = CodexParser(roots=(root,))
    scope = DiscoveryScope.build(parser)
    plain.write_text("{}\n")
    # The listing predates the plain file, so it still selects the compressed
    # bytes; revalidation is what reports that the selection is stale.
    assert [item.physical for item in scope.iter_observations()] == [compressed]
    assert not scope.revalidate()
    assert any("directory changed during scan" in failure for failure in scope.failures)

    fresh = DiscoveryScope.build(parser)
    assert [item.physical for item in fresh.iter_observations()] == [plain]
    assert fresh.revalidate()
