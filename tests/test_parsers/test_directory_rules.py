"""Per-source directory rules: equivalence with unbounded walks and folder mutations."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

import pytest
from recall.core.types import Source
from recall.parsers import all_parsers
from recall.parsers.antigravity_cli import AntigravityCliParser
from recall.parsers.claude_code import ClaudeCodeParser
from recall.parsers.discovery import (
    ALL_DIRECTORIES,
    DirectoryRule,
    DiscoveryScope,
    WalkRequired,
    directory_rule_for,
)
from recall.parsers.protocol import SessionParser


@dataclass
class _UnboundedAdapter:
    """Base walk reference: same source and file_pattern, entering every folder."""

    source: Source
    file_pattern: str
    roots: tuple[Path, ...] | None
    directory_rule: DirectoryRule = ALL_DIRECTORIES

    def default_roots(self) -> list[Path]:
        return []


_TRANSCRIPT_NAME = {
    Source.ANTIGRAVITY_CLI: "transcript_full.jsonl",
    Source.CLAUDE_CODE: "session.jsonl",
    Source.CODEX: "rollout-2026-12-25.jsonl",
    Source.GROK: "chat_history.jsonl",
    Source.KIMI_CODE: "wire.jsonl",
    Source.PI_AGENT: "2026-12-25_session.jsonl",
}

# Transcripts placed inside these paths are the ONLY allowed difference from an
# unbounded walk, matching each parser's named skipped folders.
_SKIPPED_RELATIVE_DIRS: dict[Source, tuple[tuple[str, ...], ...]] = {
    Source.ANTIGRAVITY_CLI: (
        ("conv-1", ".system_generated", "steps", "step-001"),
        ("conv-1", ".system_generated", "messages", "m1"),
        ("conv-1", ".system_generated", "unknown-sibling"),
        ("conv-1", ".system_generated", "logs", "chunks", "transcript_full"),
        ("conv-1", "scratch"),
        ("conv-1", ".user_uploaded"),
    ),
    Source.CLAUDE_CODE: (
        ("proj-1", "memory"),
        ("proj-1", "sess-1", "tool-results"),
        ("proj-1", "sess-1", "subagents", "model-calls"),
    ),
    Source.KIMI_CODE: (
        ("wd-1", "sess-1", "notify"),
        ("wd-1", "sess-1", "logs"),
        ("wd-1", "sess-1", "tasks", "t1"),
        ("wd-1", "sess-1", "agents", "main", "tool-results"),
        ("wd-1", "sess-1", "file-history"),
    ),
    Source.GROK: (
        ("ws-1", "sess-1", "terminal"),
        ("ws-1", "sess-1", "compaction_checkpoints"),
        ("ws-1", "sess-1", "compaction"),
        ("ws-1", "sess-1", "web_fetch"),
    ),
    Source.PI_AGENT: (),
    Source.CODEX: (),
}

# Canonical + relocated + deep + odd-name paths that every parser must still find.
_ENTERED_RELATIVE_DIRS: dict[Source, tuple[tuple[str, ...], ...]] = {
    Source.ANTIGRAVITY_CLI: (
        (),
        ("conv-1", ".system_generated", "logs"),
        ("conv-1", ".system_generated", "logs", "future-nested"),
        ("conv-with spaces", "unexpected-future-dir", "deeper"),
        ("relocated", "brain", "conv-2", ".system_generated", "logs"),
        ("unicode-αβγ", ".hidden.dir"),
    ),
    Source.CLAUDE_CODE: (
        (),
        ("proj-1",),
        ("proj-1", "sess-1", "subagents"),
        ("proj-1", "sess-1", "subagents", "nested-future-level"),
        ("relocated", "projects", "proj-2", "sess-2", "subagents"),
        ("odd name (1)", "deep", "a", "b", "c"),
    ),
    Source.KIMI_CODE: (
        (),
        ("wd-1", "sess-1"),
        ("wd-1", "sess-1", "agents", "main"),
        ("wd-1", "sess-1", "agents", "agent-1", "future-nested"),
        ("relocated", "sessions", "wd-2", "sess-2", "agents", "main"),
        ("odd.name", "extra", "depth", "level"),
    ),
    Source.GROK: (
        (),
        ("ws-1", "sess-1"),
        ("ws-1", "sess-1", "future-nested"),
        ("relocated", "sessions", "ws-2", "sess-2"),
        ("odd name", "a", "b", "c"),
    ),
    Source.PI_AGENT: (
        (),
        ("cwd-1",),
        ("cwd-1", "future-nested", "deeper"),
        ("odd name", ".dotdir"),
    ),
    Source.CODEX: (
        (),
        ("2026", "12", "25"),
        ("2026", "12", "25", "sub", "deeper"),
        ("odd name", "a", "b"),
    ),
}


def _write_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("parser", all_parsers(), ids=lambda p: p.source.value)
def test_directory_rule_matches_base_outside_named_skipped_folders(
    tmp_path: Path, parser: SessionParser
) -> None:
    """Every source finds the same transcripts and sidecars as an unbounded walk.

    Generated trees include canonical layouts, relocated roots, extra depth,
    unknown folder names, odd names, directory and file symlinks, and files
    placed inside each parser's named skipped folders (the only allowed
    difference from the unbounded base walk).
    """
    root = tmp_path / parser.source.value / "root"
    root.mkdir(parents=True)
    name = _TRANSCRIPT_NAME[parser.source]

    expected_entered: set[Path] = set()
    for rel in _ENTERED_RELATIVE_DIRS[parser.source]:
        expected_entered.add(_write_file(root.joinpath(*rel, name)).resolve())

    # Subagent transcript for Claude Code (exercises sidecar_paths too).
    if parser.source is Source.CLAUDE_CODE:
        sub = _write_file(root / "proj-1" / "sess-1" / "subagents" / "agent-42.jsonl").resolve()
        _write_file(sub.with_name("agent-42.meta.json"))
        expected_entered.add(sub)

    # Symlinked directory and symlinked file outside root.
    linked_dir = tmp_path / parser.source.value / "linked_dir"
    expected_entered.add(_write_file(linked_dir / "nested" / name).resolve())
    (root / "dir-link").symlink_to(linked_dir, target_is_directory=True)

    linked_file = _write_file(tmp_path / parser.source.value / "external" / "opaque.dat").resolve()
    (root / name).unlink(missing_ok=True)
    expected_entered.discard((root / name).resolve())
    (root / "via-file-link").mkdir()
    (root / "via-file-link" / name).symlink_to(linked_file)
    expected_entered.add(linked_file)

    expected_skipped: set[Path] = set()
    for rel in _SKIPPED_RELATIVE_DIRS[parser.source]:
        expected_skipped.add(_write_file(root.joinpath(*rel, name)).resolve())

    parser.roots = (root,)
    unbounded = _UnboundedAdapter(parser.source, parser.file_pattern, (root,))

    actual_scope = DiscoveryScope.build(parser)
    base_scope = DiscoveryScope.build(unbounded)

    actual_files = {item.path for item in actual_scope.iter_files()}
    base_files = {item.path for item in base_scope.iter_files()}

    assert actual_scope.complete
    assert base_scope.complete
    # Every non-skipped transcript is found identically to the base walk.
    assert actual_files == base_files - expected_skipped
    assert expected_entered <= actual_files
    # Sidecar sets match for every discovered transcript.
    assert {p: parser.sidecar_paths(p) for p in actual_files} == {
        p: parser.sidecar_paths(p) for p in base_files - expected_skipped
    }
    # No parser's own rule skips any entered directory.
    rule = directory_rule_for(parser)
    for rel in _ENTERED_RELATIVE_DIRS[parser.source]:
        assert rule.enters_path(root.name, rel), f"{parser.source.value} skipped {rel}"


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses chmod 000")
@pytest.mark.parametrize("parser", all_parsers(), ids=lambda p: p.source.value)
def test_unreadable_entered_folder_fails_scope_while_skipped_folder_is_not_entered(
    tmp_path: Path, parser: SessionParser
) -> None:
    root = tmp_path / parser.source.value
    entered_unreadable = root / "entered-unreadable"
    entered_unreadable.mkdir(parents=True)
    entered_unreadable.chmod(0)
    try:
        parser.roots = (root,)
        scope = DiscoveryScope.build(parser)
        assert not scope.complete
    finally:
        entered_unreadable.chmod(stat.S_IRWXU)

    skipped_rels = _SKIPPED_RELATIVE_DIRS[parser.source]
    if not skipped_rels:
        return
    skipped_unreadable = root.joinpath(*skipped_rels[0])
    skipped_unreadable.mkdir(parents=True)
    skipped_unreadable.chmod(0)
    try:
        scope = DiscoveryScope.build(parser)
        assert scope.complete
        assert skipped_unreadable.resolve() not in scope.directories
    finally:
        skipped_unreadable.chmod(stat.S_IRWXU)


def test_folder_mutations_inside_and_outside_entered_part_on_refresh(tmp_path: Path) -> None:
    """Appearing, renamed, and removed folders behave identically on refresh."""
    root = tmp_path / "brain"
    logs = root / "conv-1" / ".system_generated" / "logs"
    existing = _write_file(logs / "transcript_full.jsonl").resolve()
    steps = root / "conv-1" / ".system_generated" / "steps"
    steps.mkdir(parents=True)

    parser = AntigravityCliParser(roots=(root,))
    scope = DiscoveryScope.build(parser)
    assert scope.complete
    assert scope.irregular is None
    assert set(scope.listed()) == {str(existing)}
    assert steps.resolve() not in scope.directories

    # 1. Folder appears outside the entered part: noticed on parent, not entered, no walk.
    extra_skipped = root / "conv-1" / ".system_generated" / "messages"
    extra_skipped.mkdir()
    refreshed = scope.refreshed()
    assert extra_skipped.resolve() not in refreshed.directories
    assert set(refreshed.listed()) == {str(existing)}

    # 2. Folder removed outside the entered part: no walk required.
    extra_skipped.rmdir()
    refreshed = refreshed.refreshed()
    assert set(refreshed.listed()) == {str(existing)}

    # 3. Folder appears inside the entered part: entered and transcript discovered.
    conv2_transcript = _write_file(
        root / "conv-2" / ".system_generated" / "logs" / "transcript_full.jsonl"
    ).resolve()
    refreshed = refreshed.refreshed()
    assert set(refreshed.listed()) == {str(existing), str(conv2_transcript)}

    # 4. Folder renamed from outside to inside the entered part: entered and discovered.
    conv3_sysgen = root / "conv-3" / ".system_generated"
    staging = conv3_sysgen / "staging"
    _write_file(staging / "transcript_full.jsonl")
    refreshed = refreshed.refreshed()
    assert staging.resolve() not in refreshed.directories
    promoted = conv3_sysgen / "logs"
    staging.rename(promoted)
    refreshed = refreshed.refreshed()
    assert str((promoted / "transcript_full.jsonl").resolve()) in refreshed.listed()

    # 5. Folder renamed from inside to outside the entered part: forces a full walk.
    promoted.rename(conv3_sysgen / "archived")
    with pytest.raises((WalkRequired, FileNotFoundError)):
        refreshed.refreshed()

    # 6. Folder removed inside the entered part: forces a full walk.
    fresh = DiscoveryScope.build(parser)
    (root / "conv-2" / ".system_generated" / "logs" / "transcript_full.jsonl").unlink()
    (root / "conv-2" / ".system_generated" / "logs").rmdir()
    with pytest.raises((WalkRequired, FileNotFoundError)):
        fresh.refreshed()


def test_claude_skip_rule_refresh_rename_to_and_from_skipped_name(tmp_path: Path) -> None:
    """Renaming a folder into or out of a skip_names entry is noticed on refresh."""
    root = tmp_path / "projects"
    sess = root / "proj-1" / "sess-1"
    skipped = sess / "tool-results"
    _write_file(skipped / "agent-1.jsonl")

    parser = ClaudeCodeParser(roots=(root,))
    scope = DiscoveryScope.build(parser)
    assert skipped.resolve() not in scope.directories
    assert scope.listed() == {}

    # Rename skipped -> entered ("subagents"): discovered on refresh.
    entered = sess / "subagents"
    skipped.rename(entered)
    refreshed = scope.refreshed()
    assert str((entered / "agent-1.jsonl").resolve()) in refreshed.listed()

    # Rename entered -> skipped ("tool-results"): forces a full walk.
    entered.rename(skipped)
    with pytest.raises((WalkRequired, FileNotFoundError)):
        refreshed.refreshed()
