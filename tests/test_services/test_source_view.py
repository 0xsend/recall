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
from recall.db.source_files import SourceCatalog, source_key
from recall.parsers import discovery
from recall.parsers.claude_code import ClaudeCodeParser
from recall.services.coordinator import capture_path, persist_prepared_inventory, prepare_raw_cycle
from recall.services.reconciler import InventoryRefusal, InventoryResult
from recall.services.source_view import (
    CatalogSnapshot,
    Explained,
    SourceLook,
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

    def walk(
        self, *, process_started_at: float = 0.0, before_view: Callable[[], object] = lambda: None
    ) -> SourceView | None:
        """Walk and catalog the source, and keep the view that the walk supports."""
        scope = None
        generation = None
        scans_started: dict[str, float] = {}
        refused: dict[str, InventoryRefusal] = {}
        for prepared in prepare_raw_cycle(AppConfig.load(), source=Source.CLAUDE_CODE):
            generation, _ = persist_prepared_inventory(prepared, generation, conn=self.conn)
            if isinstance(prepared.event, InventoryResult):
                scope = prepared.event.scope
                scans_started[prepared.event.root_path] = prepared.event.started_at
            elif prepared.event is not None:
                refused.update((item.source_path, item) for item in prepared.event.refused)
        assert scope is not None
        if not scope.accounted or scope.irregular is not None:
            return None
        before_view()
        view = SourceView.after_walk(
            self.parser,
            scope,
            self.catalog,
            database_epoch=0,
            walked_at=0.0,
            process_started_at=process_started_at,
            scans_started=scans_started,
            refused=refused,
        )
        if view is not None:
            self.views.install(view)
        return view

    @property
    def view(self) -> SourceView | None:
        return self.views.get(self.parser, database_epoch=0)

    def observe(self, path: Path) -> None:
        """Catalog a transcript as an event, a request or a commit would."""
        root, source_path, signature = capture_path(self.parser, path)
        self.catalog.observe(self.parser.source.value, root, source_path, signature)

    def compare(self, *, files: bool = True) -> SourceLook:
        held = self.catalog.present_transcripts().get(self.parser.source.value, {})
        return look_at(self.view, held, files=files)

    def look(self, *, files: bool = True) -> set[Path]:
        """What a look finds due; everything due is then observed, as the daemon does."""
        found = self.compare(files=files)
        assert isinstance(found, Explained), found
        for path in found.due:
            root, source_path, signature = capture_path(self.parser, Path(path), scope=found.scope)
            self.catalog.observe(self.parser.source.value, root, source_path, signature)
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
        found = walked.compare()
        assert isinstance(found, Explained)
        assert found.due == (str(imported),)


def test_a_rewrite_that_keeps_size_and_time_is_found(walked: Tree) -> None:
    _write(walked.first, "[]\n")

    assert walked.look() == {walked.first}
    assert walked.look() == set()


def test_a_write_after_an_observation_the_view_was_not_told_of_is_found(walked: Tree) -> None:
    """An event, a request or a commit may observe a transcript between two looks."""
    _write(walked.first, "{}\n{}\n")
    walked.observe(walked.first)
    assert walked.look() == set()

    _write(walked.first, "{}\n{}\n{}\n")

    assert walked.look() == {walked.first}


def test_a_transcript_back_under_its_name_is_found(walked: Tree) -> None:
    """The directory lists the same names as before, but the catalog holds the source missing."""
    path = str(walked.first)
    walked.catalog.mark_missing([source_key(walked.parser.source.value, path)])

    assert walked.look() == {walked.first}
    assert path in walked.catalog.present_transcripts()[walked.parser.source.value]


def test_what_another_root_brought_into_the_catalog_is_not_looked_at(
    walked: Tree, tmp_path: Path
) -> None:
    """`recall index --root` catalogs transcripts the daemon's own roots do not hold."""
    foreign = _write(tmp_path / "other" / "projects" / "p" / "foreign.jsonl")
    _, _, signature = capture_path(walked.parser, walked.first)
    walked.catalog.observe(
        walked.parser.source.value, str(tmp_path / "other"), str(foreign), signature
    )

    found = walked.compare()

    assert isinstance(found, Explained)
    assert found.due == ()
    assert foreign not in set(found.recent(0))


def test_a_transcript_cataloged_under_another_root_asks_for_a_walk(walked: Tree) -> None:
    """Only a complete walk may give it to the root that lists it (REQ-RECON-031)."""
    imported = _write(walked.project / "imported.jsonl")
    _, path, signature = capture_path(walked.parser, imported)
    walked.catalog.observe(walked.parser.source.value, str(walked.project), path, signature)

    assert isinstance(walked.compare(), Unexplained)
    assert walked.walk() is not None
    assert walked.look() == set()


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

    assert isinstance(walked.compare(files=False), Unexplained)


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
        assert isinstance(tree.compare(), Unexplained)
    finally:
        volume.chmod(0o700)


@pytest.fixture
def locked(tree: Tree) -> Iterator[Path]:
    """A folder that held one cataloged transcript and can no longer be read."""
    folder = tree.project / "locked"
    _write(folder / "hidden.jsonl")
    tree.walk()
    folder.chmod(0)
    yield folder
    folder.chmod(0o700)


needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")


@needs_permissions
@pytest.mark.parametrize("mode", [0o000, 0o300, 0o600])
def test_an_unreadable_folder_costs_one_walk_and_hides_only_itself(
    tree: Tree, locked: Path, mode: int
) -> None:
    locked.chmod(mode)
    assert isinstance(tree.compare(), Unexplained)
    assert tree.walk() is not None

    assert tree.look() == set()
    imported = _write(tree.project / "nested" / "import.jsonl")
    _write(tree.first, "{}\n{}\n")
    assert tree.look() == {imported, tree.first}
    assert tree.look() == set()
    assert str(locked / "hidden.jsonl") in tree.catalog.present_transcripts()["claude_code"]


@needs_permissions
def test_a_folder_that_can_be_read_again_asks_for_a_walk(tree: Tree, locked: Path) -> None:
    tree.walk()
    locked.chmod(0o700)

    assert isinstance(tree.compare(files=False), Unexplained)
    view = tree.walk()
    assert view is not None and view.scope.complete


def test_unreadable_probe_checks_search_before_listing_and_bounds_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probing an unreadable folder checks traversal first, bounds reads, and honors cancel."""
    from recall.core.transcripts import DIRECTORY_ENTRY_LIMIT

    folder = tmp_path / "folder"
    folder.mkdir()

    # 1. Listable but not enterable: search check rejects before scandir is opened.
    scandir_calls = 0

    def forbid_scandir(_path: object) -> object:
        nonlocal scandir_calls
        scandir_calls += 1
        raise AssertionError("scandir should not run when folder cannot be entered")

    with monkeypatch.context() as patch:
        patch.setattr(
            discovery,
            "_require_search",
            lambda _path: (_ for _ in ()).throw(PermissionError("no search")),
        )
        patch.setattr(os, "scandir", forbid_scandir)
        assert discovery._can_be_read(folder) is False
        assert scandir_calls == 0

    # 2. Enterable and readable with more entries than DIRECTORY_ENTRY_LIMIT:
    # the probe must not drain the iterator past the walker's limit.
    yielded = 0

    class FakeScandir:
        def __enter__(self) -> Iterator[object]:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def __iter__(self) -> Iterator[object]:
            return self

        def __next__(self) -> object:
            nonlocal yielded
            if yielded >= DIRECTORY_ENTRY_LIMIT + 2:
                raise StopIteration
            yielded += 1
            return object()

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", lambda _path: FakeScandir())
        assert discovery._can_be_read(folder) is True
        assert yielded < DIRECTORY_ENTRY_LIMIT

    # 3. Cancellation stops the probe without opening scandir.
    scandir_calls = 0
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", forbid_scandir)
        with discovery.discovery_cancellation(lambda: True):
            assert discovery._can_be_read(folder) is False
        assert scandir_calls == 0

    # 4. Missing folder still asks for a walk; a file is unreadable.
    assert discovery._can_be_read(tmp_path / "gone") is True
    regular_file = _write(tmp_path / "plain.jsonl")
    assert discovery._can_be_read(regular_file) is False


@needs_permissions
def test_listable_unenterable_folder_does_not_open_scandir_on_look(
    tree: Tree, locked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked.chmod(0o600)
    assert tree.walk() is not None

    real_scandir = os.scandir
    probed: list[Path] = []

    def tracking_scandir(path: str | os.PathLike[str]):
        target = Path(os.fspath(path))
        if target == locked:
            probed.append(target)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", tracking_scandir)
    assert tree.look() == set()
    assert probed == []


@needs_permissions
def test_a_departure_beside_an_unreadable_folder_costs_one_walk(tree: Tree, locked: Path) -> None:
    """The incomplete walk may not call it absent; the next look must not ask again."""
    tree.walk()
    tree.first.unlink()

    assert isinstance(tree.compare(), Unexplained)
    assert tree.walk() is not None
    assert tree.look() == set()
    assert str(tree.first) in tree.catalog.present_transcripts()["claude_code"]

    _write(tree.first, "[]\n")
    assert tree.look() == {tree.first}


@needs_permissions
def test_an_unreadable_folder_hides_nothing_from_a_live_sweep_but_what_is_in_it(
    tree: Tree, locked: Path
) -> None:
    tree.walk()
    found = tree.compare()
    assert isinstance(found, Explained)
    assert set(found.recent(0)) == {tree.first, tree.second}


@needs_permissions
def test_a_capture_under_an_unreadable_folder_does_not_walk_the_source(
    tree: Tree, locked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree.walk()
    monkeypatch.setattr(discovery.DiscoveryScope, "build", lambda *_a, **_k: pytest.fail("walked"))

    with pytest.raises(PermissionError):
        tree.observe(locked / "hidden.jsonl")


def _delete_folder(tree: Tree) -> None:
    tree.first.unlink()
    tree.second.unlink()
    tree.project.rmdir()


def _folder_becomes_a_file(tree: Tree) -> None:
    _delete_folder(tree)
    tree.project.write_text("", encoding="utf-8")


@pytest.mark.parametrize(
    "leave",
    [
        _delete,
        _delete_folder,
        _folder_becomes_a_file,
        pytest.param(lambda tree: tree.project.chmod(0), marks=needs_permissions, id="_lock"),
    ],
)
def test_a_capture_of_a_transcript_that_cannot_be_reached_does_not_walk_the_source(
    walked: Tree, monkeypatch: pytest.MonkeyPatch, leave: Callable[[Tree], None]
) -> None:
    """It is tried every second while its last write is recent, and no walk would find it."""
    with monkeypatch.context() as patch:
        patch.setattr(discovery.DiscoveryScope, "build", lambda *_a, **_k: pytest.fail("walked"))
        leave(walked)
        try:
            with pytest.raises(OSError):
                walked.observe(walked.first)
        finally:
            if walked.project.is_dir():
                walked.project.chmod(0o700)


def test_a_capture_in_a_folder_that_just_appeared_finds_it(walked: Tree) -> None:
    appeared = _write(walked.project.parent / "added" / "new.jsonl")

    walked.observe(appeared)

    assert str(appeared) in walked.catalog.present_transcripts()["claude_code"]


@needs_permissions
def test_another_scan_of_a_root_with_an_unreadable_folder_leaves_no_view(
    tree: Tree, locked: Path
) -> None:
    """Both scans are incomplete, so only when each began tells them apart."""
    root = str(tree.project.parent)

    assert (
        tree.walk(before_view=lambda: tree.catalog.start_scan("claude_code", root, time.time()))
        is None
    )


def test_a_scan_begun_before_the_process_supports_no_view(tree: Tree) -> None:
    """Readiness discounts such a scan, so its source must be walked again (REQ-DAEMON-079)."""
    assert tree.walk(process_started_at=time.time() + 60) is None


def test_a_walk_that_leaves_a_departed_transcript_supports_no_view(tree: Tree) -> None:
    """A walk can leave a departed source for a later one; until then only walks see it."""

    def catalog_departed() -> None:
        root, path, signature = capture_path(tree.parser, tree.first)
        departed = str(Path(path).with_name("departed.jsonl"))
        tree.catalog.observe(tree.parser.source.value, root, departed, signature)

    assert tree.walk(before_view=catalog_departed) is None


@pytest.mark.parametrize("name", ["new.jsonl", "nested/deep/new.jsonl"])
def test_a_session_created_during_a_walk_does_not_cost_the_view(tree: Tree, name: str) -> None:
    """Its event may catalog it before the walk ends; later writes must still be found."""
    created = tree.project / name

    assert tree.walk(before_view=lambda: tree.observe(_write(created))) is not None
    assert tree.look(files=False) == set()
    _write(created, "{}\n{}\n")
    assert tree.look() == {created}


@pytest.mark.parametrize("name", ["brief.jsonl", "nested/brief.jsonl"])
def test_a_session_that_leaves_before_the_first_look_after_a_walk_asks_for_a_walk(
    tree: Tree, name: str
) -> None:
    """The directory holds again what the walk listed, but the catalog holds more."""
    brief = tree.project / name
    assert tree.walk(before_view=lambda: tree.observe(_write(brief))) is not None

    brief.unlink()

    assert isinstance(tree.compare(files=False), Unexplained)
    assert isinstance(tree.compare(), Unexplained)


def test_a_view_is_not_changed_by_what_happens_after_it_was_read(walked: Tree) -> None:
    before = walked.view
    assert before is not None
    directories = dict(before.scope.directories)

    imported = _write(walked.project / "nested" / "import.jsonl")
    assert walked.look() == {imported}

    assert walked.view is not before
    assert before.scope.directories == directories


def test_cached_snapshot_catches_file_and_sidecar_changes_in_settled_dirs(
    tree: Tree,
) -> None:
    """Fast stat plan on CatalogSnapshot catches file edits and sidecar appearance/edits/removal."""
    agent = _write(tree.project / "session" / "subagents" / "agent-a.jsonl")
    # Settle directory timestamps (> 2 s in the past) so the absent sidecar is elided from stat.
    for d in (tree.project, tree.project / "session", tree.project / "session" / "subagents"):
        os.utime(d, OLD)
    assert tree.walk() is not None
    view = tree.view
    assert view is not None

    snap = CatalogSnapshot((0, 0), tree.catalog.present_transcripts(), tree.catalog.root_scans())
    held = snap.source_held(tree.parser.source.value)
    # Prime plan with files=False then files=True.
    assert isinstance(look_at(view, held, files=False), Explained)
    first = look_at(view, held, files=True)
    assert isinstance(first, Explained) and first.due == ()
    # Second steady-state look reuses plan and still finds nothing due.
    second = look_at(view, held, files=True)
    assert isinstance(second, Explained) and second.due == ()

    # 1. File content change is caught immediately by plain_checks.
    _write(agent, "{}\n{}\n")
    edited = look_at(view, held, files=True)
    assert isinstance(edited, Explained) and str(agent) in edited.due
    tree.observe(agent)

    # 2. Absent sidecar appearing in a settled scope directory moves parent mtime -> caught.
    sidecar = agent.with_name("agent-a.meta.json")
    sidecar.write_text('{"agentType": "a"}', encoding="utf-8")
    snap2 = CatalogSnapshot((0, 2), tree.catalog.present_transcripts(), tree.catalog.root_scans())
    appeared = look_at(view, snap2.source_held(tree.parser.source.value), files=True)
    assert isinstance(appeared, Explained) and str(agent) in appeared.due
    tree.observe(agent)

    # 3. Existing sidecar modified in place and then deleted -> both caught by sidecar_checks.
    assert tree.walk() is not None
    view2 = tree.view
    assert view2 is not None
    snap3 = CatalogSnapshot((0, 4), tree.catalog.present_transcripts(), tree.catalog.root_scans())
    held3 = snap3.source_held(tree.parser.source.value)
    quiet = look_at(view2, held3, files=True)
    assert isinstance(quiet, Explained) and quiet.due == ()

    sidecar.write_text('{"agentType": "b-longer"}', encoding="utf-8")
    modified = look_at(view2, held3, files=True)
    assert isinstance(modified, Explained) and str(agent) in modified.due

    sidecar.unlink()
    removed = look_at(view2, held3, files=True)
    assert isinstance(removed, Explained) and str(agent) in removed.due


def test_dangling_symlink_sidecar_is_never_elided_from_file_checks(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dangling symlink sidecar has a dir entry; its target can appear without moving mtime."""
    from recall.parsers import discovery
    from recall.services.source_view import _prepare_check, _sidecars_unchanged

    monkeypatch.setattr(discovery, "_TIMESTAMP_SETTLE_NS", -1)
    agent = _write(tree.project / "session" / "subagents" / "agent-b.jsonl")
    outside = tree.home / "outside-target.json"
    sidecar = agent.with_name("agent-b.meta.json")
    assert tree.walk() is not None
    view = tree.view
    assert view is not None
    assert view.scope.directories[agent.parent].settled

    # Create a dangling symlink sidecar; look_at itself rejects any symlink in scope.
    sidecar.symlink_to(outside)
    assert isinstance(tree.compare(files=True), Unexplained)

    # Even if `_prepare_check` runs directly against a settled scope, the dangling
    # symlink is kept in `sidecars` and its target appearing is caught.
    held = tree.catalog.present_transcripts()[tree.parser.source.value]
    prepared = _prepare_check(view.parser, view.scope.directories, held[str(agent)])
    assert prepared is not None
    assert len(prepared[1]) == 1
    assert prepared[2] == ()
    assert _sidecars_unchanged(prepared[1])

    outside.write_text('{"agentType": "linked"}', encoding="utf-8")
    assert not _sidecars_unchanged(prepared[1])


def test_prepared_checks_reuse_unchanged_rows_and_invalidate_changed_rows_and_folders(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepared checks belong to their transcript and survive snapshot and scope changes."""
    from recall.parsers import discovery

    monkeypatch.setattr(discovery, "_TIMESTAMP_SETTLE_NS", -1)
    agent_a = _write(tree.project / "sess-a" / "subagents" / "agent-a.jsonl")
    agent_b = _write(tree.project / "sess-b" / "subagents" / "agent-b.jsonl")
    assert tree.walk() is not None
    view = tree.view
    assert view is not None

    # Prime prepared checks for both subagents.
    snap1 = CatalogSnapshot((0, 0), tree.catalog.present_transcripts(), tree.catalog.root_scans())
    res1 = look_at(view, snap1.source_held(tree.parser.source.value), files=True)
    assert isinstance(res1, Explained) and res1.due == ()
    check_a_1 = view._checks.by_path[str(agent_a)]
    check_b_1 = view._checks.by_path[str(agent_b)]
    assert check_a_1[1] == () and len(check_a_1[2]) == 1
    assert check_b_1[1] == () and len(check_b_1[2]) == 1

    # 1. Changing agent_a's row under a new snapshot rebuilds only agent_a; agent_b is reused.
    _write(agent_a, "{}\n{}\n")
    tree.observe(agent_a)
    snap2 = CatalogSnapshot((0, 2), tree.catalog.present_transcripts(), tree.catalog.root_scans())
    res2 = look_at(view, snap2.source_held(tree.parser.source.value), files=True)
    assert isinstance(res2, Explained) and res2.due == ()
    assert view._checks.by_path[str(agent_a)] is not check_a_1
    assert view._checks.by_path[str(agent_b)] is check_b_1

    # 2. A new file in agent_a's folder invalidates agent_a under the new scope; agent_b stays.
    check_a_2 = view._checks.by_path[str(agent_a)]
    sidecar_a = agent_a.with_name("agent-a.meta.json")
    sidecar_a.write_text('{"agentType": "fresh"}', encoding="utf-8")
    res3 = look_at(view, snap2.source_held(tree.parser.source.value), files=True)
    assert isinstance(res3, Explained) and str(agent_a) in res3.due
    assert str(agent_a) not in view._checks.by_path
    assert view._checks.by_path[str(agent_b)] is check_b_1
    assert check_a_2 is not view._checks.by_path.get(str(agent_a))
