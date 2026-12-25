"""A retained view of a walked source finds what changed without another walk."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from recall._native import duckdb_connect
from recall.core.config import AppConfig
from recall.core.types import Source
from recall.db.schema import ensure_schema
from recall.db.source_files import SourceCatalog
from recall.parsers.claude_code import ClaudeCodeParser
from recall.services.coordinator import capture_path, persist_prepared_inventory, prepare_raw_cycle
from recall.services.reconciler import CapturedSource, InventoryBatch, InventoryResult
from recall.services.source_view import (
    CompleteWalk,
    Explained,
    SourceView,
    SourceViews,
    Unexplained,
    look_at,
)

OLD = (1_000_000_000, 1_000_000_000)


def _write(path: Path, text: str = "{}\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, OLD)
    return path


class Tree:
    """One source under an isolated home, walked into a real catalog."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.project = home / ".claude" / "projects" / "proj"
        self.first = _write(self.project / "first.jsonl")
        self.second = _write(self.project / "second.jsonl")
        self.parser = ClaudeCodeParser()
        self.conn = duckdb_connect(":memory:")
        ensure_schema(self.conn, embed_dim=8)
        self.catalog = SourceCatalog(self.conn, clock=time.time)
        self.views = SourceViews()

    def walk(self, *, process_started_at: float = 0.0) -> SourceView | None:
        """Walk and catalog the source, and keep the view that the walk supports."""
        captured: list[CapturedSource] = []
        scope = None
        generation = None
        for prepared in prepare_raw_cycle(AppConfig.load(), source=Source.CLAUDE_CODE):
            generation, _ = persist_prepared_inventory(prepared, generation, conn=self.conn)
            if isinstance(prepared.event, InventoryBatch):
                captured.extend(prepared.event.files)
            elif isinstance(prepared.event, InventoryResult):
                scope = prepared.event.scope
        assert scope is not None
        if not scope.complete or scope.irregular is not None:
            return None
        walk = CompleteWalk.of(self.parser, scope, captured, database_epoch=0, walked_at=0.0)
        view = walk.view(self.catalog, process_started_at=process_started_at)
        if view is not None:
            self.views.install(view)
        return view

    @property
    def view(self) -> SourceView | None:
        return self.views.get(self.parser, database_epoch=0)

    def look(self, *, files: bool = True) -> set[Path]:
        """What a look finds due; everything due is then observed, as the daemon does."""
        found = look_at(self.view, files=files)
        assert isinstance(found, Explained), found
        for path in found.due:
            root, source_path, signature = capture_path(self.parser, Path(path), scope=found.scope)
            item = CapturedSource(self.parser.source.value, root, source_path, signature)
            self.catalog.observe(item.source, root, source_path, signature)
            self.views.record([item])
        self.views.advance(found)
        return {Path(path) for path in found.due}


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Tree]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RECALL_DATA_DIR", str(tmp_path / "data"))
    tree = Tree(tmp_path)
    yield tree
    tree.conn.close()


@pytest.fixture
def walked(tree: Tree) -> Tree:
    assert tree.walk() is not None
    return tree


def test_a_source_nothing_touched_is_neither_observed_nor_walked(walked: Tree) -> None:
    assert walked.look() == set()


def test_an_import_with_an_old_time_is_found_from_its_directory(walked: Tree) -> None:
    imported = _write(walked.project / "nested" / "import.jsonl")

    assert walked.look(files=False) == {imported}
    assert walked.look() == set()


def test_an_unobserved_import_stays_due(walked: Tree) -> None:
    imported = _write(walked.project / "nested" / "import.jsonl")

    for _ in range(2):
        found = look_at(walked.view)
        assert isinstance(found, Explained)
        assert found.due == (str(imported),)


def test_a_rewrite_that_keeps_size_and_time_is_found(walked: Tree) -> None:
    _write(walked.first, "[]\n")

    assert walked.look() == {walked.first}
    assert walked.look() == set()


def test_a_write_between_the_walk_and_its_view_is_found(tree: Tree) -> None:
    """An event may catalog a transcript again before the walk's view is installed."""
    persist = tree.catalog.present_signatures

    def overtaken(source: str):
        with tree.first.open("a", encoding="utf-8") as transcript:
            transcript.write("{}\n")
        root, path, signature = capture_path(tree.parser, tree.first)
        tree.catalog.observe(source, root, path, signature)
        return persist(source)

    tree.catalog.present_signatures = overtaken
    view = tree.walk()
    assert view is not None

    # The look at active transcripts must not wait for the look at every one.
    assert view.changed_since(time.time()) == [str(tree.first)]
    assert tree.look() == {tree.first}


def test_a_sidecar_that_appears_or_changes_makes_its_transcript_due(walked: Tree) -> None:
    agent = _write(walked.project / "session" / "subagents" / "agent-a.jsonl")
    assert walked.look() == {agent}
    sidecar = agent.with_name("agent-a.meta.json")

    for content in ("{}", '{"agentType": "x"}'):
        sidecar.write_text(content, encoding="utf-8")
        assert walked.look() == {agent}
        assert walked.look() == set()


def test_unrelated_files_make_nothing_due(walked: Tree) -> None:
    (walked.project / "notes.txt").write_text("x", encoding="utf-8")

    assert walked.look() == set()


def _delete(tree: Tree) -> None:
    tree.first.unlink()


def _rename(tree: Tree) -> None:
    tree.first.rename(tree.project / "renamed.jsonl")


def _replace_directory(tree: Tree) -> None:
    tree.project.rename(tree.project.with_name("aside"))
    _write(tree.first)


def _become_a_directory(tree: Tree) -> None:
    tree.first.unlink()
    tree.first.mkdir()


def _link_directory(tree: Tree) -> None:
    (tree.project.parent / "alias").symlink_to(tree.project)


def _link_in_new_directory(tree: Tree) -> None:
    outside = _write(tree.home / "outside" / "linked.jsonl")
    (tree.project / "added").mkdir()
    (tree.project / "added" / "linked.jsonl").symlink_to(outside)


def _link_to_nothing_of_interest(tree: Tree) -> None:
    (tree.project / "notes").symlink_to(_write(tree.home / "outside" / "notes.txt"))


@pytest.mark.parametrize(
    "change",
    [
        _delete,
        _rename,
        _replace_directory,
        _become_a_directory,
        _link_directory,
        _link_in_new_directory,
        _link_to_nothing_of_interest,
    ],
)
def test_what_a_view_cannot_explain_asks_for_a_walk(
    walked: Tree, change: Callable[[Tree], None]
) -> None:
    """Only a complete walk may conclude that a source is gone or moved (REQ-RECON-001)."""
    change(walked)

    assert isinstance(look_at(walked.view, files=False), Unexplained)


@pytest.mark.parametrize(
    "entry", [_link_directory, _link_in_new_directory, _link_to_nothing_of_interest]
)
def test_a_tree_with_a_link_supports_no_view(tree: Tree, entry: Callable[[Tree], None]) -> None:
    """What a link leads to can change without a trace in any directory of the tree."""
    entry(tree)

    assert tree.walk() is None


@pytest.mark.parametrize("parent_becomes", ["a file", "unreadable"])
def test_an_absent_root_that_cannot_be_examined_asks_for_a_walk(
    tree: Tree, monkeypatch: pytest.MonkeyPatch, parent_becomes: str
) -> None:
    """Absence is one answer; an error is another, and the walk must report it."""
    volume = tree.home / "volume"
    volume.mkdir()
    monkeypatch.setattr(
        ClaudeCodeParser, "default_roots", lambda _self: [tree.project, volume / "root"]
    )
    assert tree.walk() is not None
    assert tree.look() == set()

    if parent_becomes == "a file":
        volume.rmdir()
        volume.write_text("", encoding="utf-8")
    else:
        volume.chmod(0)
    try:
        assert isinstance(look_at(tree.view), Unexplained)
    finally:
        volume.chmod(0o700)


def test_a_scan_begun_before_the_process_supports_no_view(tree: Tree) -> None:
    """Readiness discounts such a scan, so its source must be walked again (REQ-DAEMON-079)."""
    assert tree.walk(process_started_at=time.time() + 60) is None


def test_a_catalog_that_holds_more_than_the_walk_saw_supports_no_view(tree: Tree) -> None:
    """A walk can leave a departed source for a later one; until then only walks see it."""
    root, path, signature = capture_path(tree.parser, tree.first)
    departed = str(Path(path).with_name("departed.jsonl"))
    persist = tree.catalog.present_signatures

    def with_departed(source: str):
        tree.catalog.observe(source, root, departed, signature)
        return persist(source)

    tree.catalog.present_signatures = with_departed

    assert tree.walk() is None


@pytest.mark.parametrize("name", ["new.jsonl", "nested/deep/new.jsonl"])
def test_a_session_created_during_a_walk_does_not_cost_the_view(tree: Tree, name: str) -> None:
    """Its event may catalog it before the walk ends; the next look must still find it."""
    created: list[Path] = []
    present_signatures = tree.catalog.present_signatures

    def with_created(source: str):
        path = _write(tree.project / name)
        root, source_path, signature = capture_path(tree.parser, path)
        tree.catalog.observe(source, root, source_path, signature)
        created.append(Path(source_path))
        return present_signatures(source)

    tree.catalog.present_signatures = with_created

    assert tree.walk() is not None
    assert tree.look(files=False) == set(created)
    assert tree.look() == set()


@pytest.mark.parametrize("name", ["brief.jsonl", "nested/brief.jsonl"])
def test_a_session_that_leaves_before_the_first_look_after_a_walk_asks_for_a_walk(
    tree: Tree, name: str
) -> None:
    """The directory holds again what the walk listed, but the catalog holds more."""
    present_signatures = tree.catalog.present_signatures
    brief = tree.project / name

    def with_brief(source: str):
        _write(brief)
        root, source_path, signature = capture_path(tree.parser, brief)
        tree.catalog.observe(source, root, source_path, signature)
        return present_signatures(source)

    tree.catalog.present_signatures = with_brief
    assert tree.walk() is not None

    brief.unlink()

    assert isinstance(look_at(tree.view, files=False), Unexplained)
    assert isinstance(look_at(tree.view), Unexplained)


def test_a_view_is_not_changed_by_what_happens_after_it_was_read(walked: Tree) -> None:
    before = walked.view
    assert before is not None
    held, directories = dict(before.files), dict(before.scope.directories)

    imported = _write(walked.project / "nested" / "import.jsonl")
    _write(walked.first, "[]\n")
    assert walked.look() == {imported, walked.first}

    assert walked.view is not before
    assert before.files == held
    assert before.scope.directories == directories
