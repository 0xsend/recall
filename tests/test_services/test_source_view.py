"""A retained view of a walked source finds what changed without another walk."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from recall.core.config import AppConfig
from recall.core.types import Source
from recall.parsers.claude_code import ClaudeCodeParser
from recall.services.coordinator import capture_path, prepare_raw_cycle
from recall.services.reconciler import CapturedSource, InventoryBatch, InventoryResult
from recall.services.source_view import SourceView, refresh_source

OLD = (1_000_000_000, 1_000_000_000)


def _write(path: Path, text: str = "{}\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, OLD)
    return path


class Tree:
    """One walked source under an isolated home, and the view its walk left."""

    def __init__(self, home: Path) -> None:
        self.project = home / ".claude" / "projects" / "proj"
        self.first = _write(self.project / "first.jsonl")
        self.second = _write(self.project / "second.jsonl")
        self.parser = ClaudeCodeParser()
        captured: list[CapturedSource] = []
        scope = None
        for prepared in prepare_raw_cycle(AppConfig.load(), source=Source.CLAUDE_CODE):
            if isinstance(prepared.event, InventoryBatch):
                captured.extend(prepared.event.files)
            elif isinstance(prepared.event, InventoryResult):
                scope = prepared.event.scope
        assert scope is not None
        self.view = SourceView(self.parser, scope, captured)

    def look(self, *, files: bool = True) -> set[Path]:
        found = refresh_source(self.view, self.parser, files=files)
        assert found.walk_reason is None
        return {Path(path) for path in found.changed}

    def walk_reason(self) -> str | None:
        return refresh_source(self.view, self.parser, files=False).walk_reason

    def record(self, path: Path) -> None:
        root, source_path, signature = capture_path(self.parser, path)
        self.view.record([CapturedSource(self.parser.source.value, root, source_path, signature)])


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RECALL_DATA_DIR", str(tmp_path / "data"))
    return Tree(tmp_path)


def test_a_source_nothing_touched_is_neither_observed_nor_walked(tree: Tree) -> None:
    assert tree.look() == set()


def test_an_import_with_an_old_time_stays_due_until_it_is_observed(tree: Tree) -> None:
    imported = _write(tree.project / "nested" / "import.jsonl")

    assert tree.look(files=False) == {imported}
    assert tree.look(files=False) == {imported}
    tree.record(imported)
    assert tree.look() == set()


def test_a_rewrite_that_keeps_size_and_time_is_found(tree: Tree) -> None:
    _write(tree.first, "[]\n")

    assert tree.look() == {tree.first}
    tree.record(tree.first)
    assert tree.look() == set()


def test_a_sidecar_that_appears_or_changes_makes_its_transcript_due(tree: Tree) -> None:
    agent = _write(tree.project / "session" / "subagents" / "agent-a.jsonl")
    tree.look()
    tree.record(agent)
    sidecar = agent.with_name("agent-a.meta.json")

    for content in ("{}", '{"agentType": "x"}'):
        sidecar.write_text(content, encoding="utf-8")
        assert tree.look() == {agent}
        tree.record(agent)
        assert tree.look() == set()


def test_unrelated_files_make_nothing_due(tree: Tree) -> None:
    (tree.project / "notes.txt").write_text("x", encoding="utf-8")

    assert tree.look() == set()


def test_a_directory_named_like_a_transcript_is_not_one(tree: Tree) -> None:
    (tree.project / "nested" / "odd.jsonl").mkdir(parents=True)
    imported = _write(tree.project / "nested" / "import.jsonl")

    assert tree.look() == {imported}


@pytest.mark.parametrize(
    "change", ["delete", "rename", "link", "link-in-new-directory", "directory-replaced"]
)
def test_what_a_view_cannot_explain_asks_for_a_walk(tree: Tree, change: str) -> None:
    """Only a complete walk may conclude that a source is gone or moved (REQ-RECON-001)."""
    match change:
        case "delete":
            tree.first.unlink()
        case "rename":
            tree.first.rename(tree.project / "renamed.jsonl")
        case "link":
            (tree.project.parent / "alias").symlink_to(tree.project)
        case "link-in-new-directory":
            outside = _write(tree.project.parents[2] / "outside" / "linked.jsonl")
            added = tree.project / "added"
            added.mkdir()
            (added / "linked.jsonl").symlink_to(outside)
        case "directory-replaced":
            tree.project.rename(tree.project.with_name("aside"))
            _write(tree.first)

    assert tree.walk_reason() is not None
