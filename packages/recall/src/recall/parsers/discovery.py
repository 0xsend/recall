"""Bounded canonical discovery and configured-root provenance shared by all adapters."""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Protocol

from recall.core.transcripts import (
    CODEX_PATTERN,
    DIRECTORY_ENTRY_LIMIT,
    physical_leaf_spelling,
    physical_transcript_path,
    plain_transcript_name,
    plain_transcript_path,
    transcript_file,
    transcript_identity,
    transcript_name_matches,
)


def _name_matcher(pattern: str) -> Callable[[str], bool]:
    """Fast equivalent of `transcript_name_matches(name, pattern)` for one scope."""
    if pattern == CODEX_PATTERN:
        return lambda name: (
            name.startswith("rollout") and (name.endswith(".jsonl") or name.endswith(".jsonl.zst"))
        )
    if "*" not in pattern and "?" not in pattern and "[" not in pattern:
        return lambda name: name == pattern
    if (
        pattern.startswith("*")
        and "*" not in pattern[1:]
        and "?" not in pattern
        and "[" not in pattern
    ):
        suffix = pattern[1:]
        return lambda name: name.endswith(suffix)
    return lambda name: transcript_name_matches(name, pattern)


logger = logging.getLogger(__name__)

ROOT_LIMIT = 1_024
DIRECTORY_LIMIT = 100_000
FILE_LINK_LIMIT = 100_000
DEPTH_LIMIT = 256
SCAN_ENTRY_LIMIT = 2_000_000
DIAGNOSTIC_LIMIT = 32
DETAIL_LIMIT = 256
DELEGATED_WATCH_LIMIT = 1_024
# Longer than the pause between two looks at the directories, each of which
# renews the scope, so a quiet tree is not rebuilt for a capture.
_SCOPE_MAX_AGE_SECONDS = 45.0
# A directory changed within this long of being listed can change again without
# moving its timestamps on filesystems with coarse clocks, so it is listed again.
_TIMESTAMP_SETTLE_NS = 2_000_000_000
_CANCELLED: ContextVar[Callable[[], bool]] = ContextVar(
    "discovery_cancelled", default=lambda: False
)


def _stat_directory(path: str) -> os.stat_result:
    """Return a directory's stat result via one seam for listing and revalidation."""
    return os.stat(path)


@contextmanager
def discovery_cancellation(cancelled: Callable[[], bool]) -> Generator[None, None, None]:
    token = _CANCELLED.set(cancelled)
    try:
        yield
    finally:
        _CANCELLED.reset(token)


@dataclass(frozen=True)
class DirectoryRule:
    """Which subdirectories below a root a discovery walk skips.

    Matches on folder names, never on depth from the root, so relocated roots
    and future deeper layouts keep working. `skip_names` names folders that
    never hold transcripts anywhere under the source. `only_in_parent` maps a
    parent folder name to the only child folder names to enter directly inside
    it (used only for Antigravity's `.system_generated`, where only `logs`
    holds transcripts).
    """

    skip_names: frozenset[str] = frozenset()
    only_in_parent: tuple[tuple[str, frozenset[str]], ...] = ()

    def enters(self, parent_name: str, child_name: str) -> bool:
        if child_name in self.skip_names:
            return False
        for parent, allowed in self.only_in_parent:
            if parent_name == parent:
                return child_name in allowed
        return True


ALL_DIRECTORIES = DirectoryRule()


def directory_rule_for(parser: DiscoveryFacts) -> DirectoryRule:
    rule = getattr(parser, "directory_rule", ALL_DIRECTORIES)
    assert isinstance(rule, DirectoryRule), f"invalid directory_rule: {rule!r}"
    return rule


_SCOPE_LOCK = threading.Lock()
# One entry per source: every capture walks all sources in turn, so a cache
# smaller than the source set evicts each entry before its next use.
_SCOPE_CACHE: dict[
    str, tuple[tuple[str, DirectoryRule, tuple[Path, ...]], float, DiscoveryScope]
] = {}


class DiscoveryFacts(Protocol):
    @property
    def source(self) -> object: ...

    @property
    def file_pattern(self) -> str: ...


class DiscoveryParser(DiscoveryFacts, Protocol):
    @property
    def roots(self) -> tuple[Path, ...] | None: ...

    def default_roots(self) -> list[Path]: ...


@dataclass(frozen=True)
class DiscoveredFile:
    path: Path
    root: Path


@dataclass(frozen=True)
class FileObservation:
    path: Path
    root: Path
    physical: Path
    status: os.stat_result
    # True when the file came from a scope directory's listing, so
    # `revalidate` covers a sibling that appears after selection. A file link
    # target's parent may lie outside the scope, so nothing covers it.
    listed: bool


@dataclass(frozen=True)
class Directory:
    path: Path
    root: Path
    identity: tuple[int, int, int, int]
    parent: Path | None
    entrance: Path
    # What the listing held: names like a transcript's, and directories.
    transcripts: frozenset[str]
    subdirectories: frozenset[str]
    # Whether any later change must move the timestamps in `identity`.
    settled: bool


@dataclass(frozen=True)
class Link:
    path: Path
    target: Path
    root: Path
    identity: tuple[int, int, int, int]


def _identity(status: os.stat_result) -> tuple[int, int, int, int]:
    return status.st_dev, status.st_ino, status.st_ctime_ns, status.st_mtime_ns


def _settled(identity: tuple[int, int, int, int], listed_at_ns: int) -> bool:
    return listed_at_ns - max(identity[2:]) > _TIMESTAMP_SETTLE_NS


def _can_be_read(directory: Path, *, cancelled: Callable[[], bool] | None = None) -> bool:
    """Whether a walk would now get past a folder that stopped it before.

    Checks search permission before opening the directory and reads at most one
    entry; full bounded enumeration stays in the walk that this asks for.
    """

    def is_cancelled() -> bool:
        return (cancelled is not None and cancelled()) or _CANCELLED.get()()

    if is_cancelled():
        return False
    try:
        status = _stat_directory(str(directory))
        if not S_ISDIR(status.st_mode):
            return False
        _require_search(directory)
        if is_cancelled():
            return False
        with os.scandir(directory) as iterator:
            if is_cancelled():
                return False
            next(iterator, None)
    except FileNotFoundError:
        # Only a walk can say what its absence means.
        return True
    except OSError:
        return False
    return True


def _require_search(directory: Path) -> None:
    """Raise unless what the directory lists can also be reached."""
    os.stat(os.path.join(directory, "."))


class WalkRequired(Exception):
    """Only a complete walk can say what a change means."""


class DiscoveryScope:
    """One source scan owns directory membership, limits, and traversal failures.

    Directory ownership and bounded file-link exceptions establish canonical
    membership before captures are streamed. A failed scope can admit observed
    content but cannot prove absence. Once its walk ends a scope never changes:
    `refreshed` returns another one.

    A folder that is there but cannot be read is a failure too, kept by name in
    `unreadable`: what is under it is unknown, and everything else is not.
    """

    def __init__(
        self,
        source: str,
        pattern: str,
        roots: tuple[Path, ...],
        *,
        directory_rule: DirectoryRule = ALL_DIRECTORIES,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        assert "/" not in pattern, "discovery patterns match encountered filenames"
        self.source = source
        self.pattern = pattern
        self._matches_name = _name_matcher(pattern)
        self.directory_rule = directory_rule
        self.roots = roots
        self.directories: dict[Path, Directory] = {}
        self.discovered_counts: dict[str, int] = {}
        self.file_links: dict[Path, Path] = {}
        self.links: list[Link] = []
        self.root_spellings: list[tuple[Path, Path]] = []
        # Coverage needs a durable key and its own diagnostic even when no
        # canonical traversal root exists. Bounded by ROOT_LIMIT.
        self.unresolved_roots: dict[Path, str] = {}
        # Every folder the walk could not enter, never one of `directories`.
        self.unreadable: dict[Path, Path] = {}
        self.failures: list[str] = []
        self.failure_count = 0
        self.examined_entries = 0
        # Transcript entries from each directory's build listing. The first
        # iteration of a directory consumes them, so a stat a DirEntry caches
        # never serves a later iteration; later ones list the directory again.
        self._unread: dict[Path, list[os.DirEntry[str]]] = {}
        # A plain sibling can appear without advancing the directory timestamps.
        # Keep names absent from a compressed entry's listing until revalidation.
        self._absent_plain: dict[Path, dict[str, None]] = {}
        self._cancelled = cancelled or _CANCELLED.get()
        self._exhausted = False
        self.source_wide = False
        # The first entry that a tree of plain directories and transcripts would
        # not hold. What such an entry leads to can change without a trace in
        # any directory here, so a scope that met one cannot be refreshed.
        self.irregular: str | None = None
        self._configured: tuple[Path, ...] = ()
        self._listed: dict[str, str] | None = None
        self._dir_checks: (
            tuple[bool, tuple[tuple[str, int, int, int, int, bool, Directory], ...]] | None
        ) = None

    @property
    def complete(self) -> bool:
        return self.failure_count == 0

    @property
    def accounted(self) -> bool:
        """Whether folders that cannot be read are all that keeps the scope from complete."""
        return self.failure_count == len(self.unreadable)

    def unreadable_above(self, path: Path) -> Path | None:
        """The unreadable folder that hides `path`, if one does."""
        if not self.unreadable:
            return None
        return next((parent for parent in path.parents if parent in self.unreadable), None)

    def _fail_folder(self, folder: Path, root: Path, detail: str | OSError) -> None:
        self.fail(root, detail)
        self.unreadable[folder] = root

    def fail(self, root: Path, detail: str | OSError | RuntimeError) -> str:
        self.failure_count += 1
        reason = str(detail)
        if isinstance(detail, OSError) and detail.strerror is not None:
            reason = f"{type(detail).__name__}: {detail.strerror}; path={detail.filename}"
        prefix = f"source={self.source} "
        reason_budget = DETAIL_LIMIT - len(prefix) - len(" root=") - 24
        diagnostic = f"{prefix}{reason[:reason_budget]} root={root}"[:DETAIL_LIMIT]
        if len(self.failures) < DIAGNOSTIC_LIMIT:
            self.failures.append(diagnostic)
            logger.warning("incomplete discovery: %s", diagnostic)
        return diagnostic

    def _limit(self, root: Path, name: str) -> None:
        self.fail(root, f"limit={name}")
        self._exhausted = True

    def _stopped(self, root: Path) -> bool:
        if self._cancelled() and not self._exhausted:
            self._limit(root, "cancelled")
        return self._exhausted

    @classmethod
    def build(
        cls,
        parser: DiscoveryFacts,
        *,
        roots: tuple[Path, ...] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> DiscoveryScope:
        if roots is not None:
            raw_roots = roots
        else:
            from typing import cast

            configured_parser = cast(DiscoveryParser, parser)
            configured = configured_parser.roots
            raw_roots = configured_parser.default_roots() if configured is None else configured
        source = str(getattr(parser.source, "value", parser.source))
        rule = directory_rule_for(parser)
        # Bound before canonicalization, including duplicate spellings.
        scope = cls(source, parser.file_pattern, (), directory_rule=rule, cancelled=cancelled)
        scope.source_wide = roots is None
        scope._configured = tuple(raw_roots)
        if len(raw_roots) > ROOT_LIMIT:
            scope._limit(raw_roots[0], "configured_roots")
            raw_roots = raw_roots[:ROOT_LIMIT]
        resolved: set[Path] = set()
        for root in raw_roots:
            try:
                canonical = root.expanduser().resolve()
                resolved.add(canonical)
                scope.root_spellings.append((root, canonical))
            except (OSError, RuntimeError) as error:
                scope.unresolved_roots[root.absolute()] = scope.fail(root, error)
        scope.roots = tuple(sorted(resolved))
        for root in scope.roots:
            spelling = next(raw for raw, canonical in scope.root_spellings if canonical == root)
            scope._visit(root, root, 0, top=True, entrance=spelling)
        if scope.source_wide:
            with _SCOPE_LOCK:
                _SCOPE_CACHE[source] = (
                    (parser.file_pattern, rule, tuple(raw_roots)),
                    time.monotonic(),
                    scope,
                )
        return scope

    def _entries(self, path: Path | str, root: Path) -> list[os.DirEntry[str]]:
        entries: list[os.DirEntry[str]] = []
        with os.scandir(path) as iterator:
            for entry in iterator:
                if self._stopped(root):
                    break
                self.examined_entries += 1
                if self.examined_entries > SCAN_ENTRY_LIMIT:
                    self._limit(root, "examined_entries")
                    break
                if len(entries) == DIRECTORY_ENTRY_LIMIT:
                    self._limit(root, "directory_entries")
                    break
                entries.append(entry)
        entries.sort(key=lambda entry: entry.name)
        return entries

    def _visit(
        self,
        path: Path,
        root: Path,
        depth: int,
        *,
        top: bool = False,
        parent: Path | None = None,
        entrance: Path | None = None,
        path_str: str | None = None,
        parent_name: str | None = None,
    ) -> None:
        if self._stopped(root) or path in self.directories or path in self.unreadable:
            return
        if depth > DEPTH_LIMIT:
            self._limit(root, "traversal_depth")
            return
        if len(self.directories) == DIRECTORY_LIMIT:
            self._limit(root, "canonical_directories")
            return
        dir_str = str(path) if path_str is None else path_str
        try:
            status = _stat_directory(dir_str)
        except FileNotFoundError as error:
            if not top:
                self.fail(root, error)
            return
        except OSError as error:
            self._fail_folder(path, root, error)
            return
        if not S_ISDIR(status.st_mode):
            self._fail_folder(path, root, f"not a directory: {path}")
            return
        listed_at_ns = time.time_ns()
        try:
            entries = self._entries(path, root)
        except FileNotFoundError as error:
            self.fail(root, error)
            return
        except OSError as error:
            self._fail_folder(path, root, error)
            return
        name_of_dir = path.name if parent_name is None else parent_name
        matches_name = self._matches_name
        enters = self.directory_rule.enters
        transcripts: set[str] = set()
        subdirectories: set[str] = set()
        unread: list[os.DirEntry[str]] = []
        to_visit: list[tuple[os.DirEntry[str], bool, bool]] = []
        for entry in entries:
            entry_name = entry.name
            named_like_transcript = matches_name(entry_name)
            if named_like_transcript:
                unread.append(entry)
            may_enter = enters(name_of_dir, entry_name)
            if not may_enter and not named_like_transcript:
                continue
            irregular: str | None = None
            try:
                if entry.is_symlink():
                    irregular = "symbolic link"
                    to_visit.append((entry, named_like_transcript, may_enter))
                elif entry.is_dir(follow_symlinks=False):
                    if may_enter:
                        subdirectories.add(entry_name)
                        to_visit.append((entry, named_like_transcript, may_enter))
                    if named_like_transcript:
                        irregular = "directory named like a transcript"
                elif named_like_transcript:
                    transcripts.add(entry_name)
            except OSError as error:
                irregular = f"unreadable entry ({type(error).__name__})"
                to_visit.append((entry, named_like_transcript, may_enter))
            if irregular is not None and self.irregular is None:
                self.irregular = f"{irregular}: {path / entry_name}"
        if transcripts or to_visit:
            try:
                _require_search(path)
            except FileNotFoundError as error:
                self.fail(root, error)
                return
            except OSError as error:
                self._fail_folder(path, root, error)
                return
        identity = _identity(status)
        self._listed = None
        self._dir_checks = None
        self.directories[path] = Directory(
            path,
            root,
            identity,
            parent,
            entrance or path,
            frozenset(transcripts),
            frozenset(subdirectories),
            settled=_settled(identity, listed_at_ns),
        )
        self._unread[path] = unread
        for entry, named_like_transcript, may_enter in to_visit:
            if self._stopped(root):
                return
            try:
                if entry.is_symlink():
                    child = Path(entry.path)
                    link_status = entry.stat(follow_symlinks=False)
                    selected = transcript_file(child) if named_like_transcript else child
                    target = Path(os.path.realpath(selected, strict=True))
                    target_status = target.stat()
                    if S_ISDIR(target_status.st_mode):
                        if may_enter:
                            if target not in self.directories:
                                self.links.append(Link(child, target, root, _identity(link_status)))
                            self._visit(target, root, depth + 1, parent=path, entrance=child)
                    elif named_like_transcript:
                        target = physical_leaf_spelling(target)
                        canonical = transcript_identity(child)
                        if canonical in self.file_links:
                            continue
                        if len(self.file_links) == FILE_LINK_LIMIT:
                            self._limit(root, "file_link_targets")
                            return
                        self.links.append(Link(child, target, root, _identity(link_status)))
                        self.file_links.setdefault(canonical, root)
                elif may_enter and entry.is_dir(follow_symlinks=False):
                    child_str = entry.path
                    self._visit(
                        Path(child_str),
                        root,
                        depth + 1,
                        parent=path,
                        path_str=child_str,
                        parent_name=entry.name,
                    )
            except (OSError, RuntimeError) as error:
                self.fail(root, error)

    def _names(
        self, path: Path, entries: list[os.DirEntry[str]]
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Transcripts and entered directories in one listing; note the first irregular entry."""
        transcripts: set[str] = set()
        subdirectories: set[str] = set()
        parent_name = path.name
        for entry in entries:
            named_like_transcript = transcript_name_matches(entry.name, self.pattern)
            may_enter = self.directory_rule.enters(parent_name, entry.name)
            if not may_enter and not named_like_transcript:
                continue
            irregular: str | None = None
            try:
                if entry.is_symlink():
                    irregular = "symbolic link"
                elif entry.is_dir(follow_symlinks=False):
                    if may_enter:
                        subdirectories.add(entry.name)
                    if named_like_transcript:
                        irregular = "directory named like a transcript"
                elif named_like_transcript:
                    transcripts.add(entry.name)
            except OSError as error:
                irregular = f"unreadable entry ({type(error).__name__})"
            if irregular is not None and self.irregular is None:
                self.irregular = f"{irregular}: {path / entry.name}"
        return frozenset(transcripts), frozenset(subdirectories)

    def covers(self, parser: DiscoveryParser) -> bool:
        """Whether this scope was built for the parser's present configuration."""
        roots = parser.default_roots() if parser.roots is None else parser.roots
        return (
            self.pattern == parser.file_pattern
            and self.directory_rule == directory_rule_for(parser)
            and self._configured == tuple(roots)
        )

    def listed(self) -> dict[str, str]:
        """The owning root of every transcript in the listings held here, by its path."""
        if self._listed is None:
            self._listed = {
                os.path.join(str(directory.path), plain_transcript_name(name)): str(directory.root)
                for directory in self.directories.values()
                for name in directory.transcripts
            }
        return self._listed

    def refreshed(self) -> DiscoveryScope:
        """The scope as the filesystem now stands.

        Costs one stat for each directory, and a listing for each that changed.
        Raises `WalkRequired`, or the `OSError` met, for anything but plain
        directories and plain transcripts appearing: only a walk may conclude
        that something is gone or belongs elsewhere (REQ-RECON-001), or what is
        in a folder that can be read again.
        """
        assert self.accounted and self.source_wide and self.irregular is None
        for spelling, canonical in self.root_spellings:
            if spelling.expanduser().resolve() != canonical:
                raise WalkRequired(f"configured root leads elsewhere: {spelling}")
        for root in self.roots:
            if root not in self.directories and root not in self.unreadable:
                try:
                    root.stat()
                except FileNotFoundError:
                    continue
                raise WalkRequired(f"configured root appeared: {root}")
        for folder in self.unreadable:
            if _can_be_read(folder, cancelled=self._cancelled):
                raise WalkRequired(f"folder can be read again: {folder}")
        cached_checks = self._dir_checks
        if cached_checks is None:
            entries_checks = tuple(
                (
                    str(directory.path),
                    directory.identity[0],
                    directory.identity[1],
                    directory.identity[2],
                    directory.identity[3],
                    directory.settled,
                    directory,
                )
                for directory in self.directories.values()
            )
            cached_checks = (all(item[5] for item in entries_checks), entries_checks)
            self._dir_checks = cached_checks
        all_settled, checks = cached_checks
        stat = _stat_directory
        changed: list[tuple[Directory, tuple[int, int, int, int]]] = []
        if all_settled:
            for path_str, dev, ino, ctime_ns, mtime_ns, _settled, directory in checks:
                status = stat(path_str)
                if (
                    status.st_mtime_ns == mtime_ns
                    and status.st_ctime_ns == ctime_ns
                    and status.st_ino == ino
                    and status.st_dev == dev
                ):
                    continue
                if not S_ISDIR(status.st_mode) or status.st_dev != dev or status.st_ino != ino:
                    raise WalkRequired(f"directory replaced: {directory.path}")
                changed.append(
                    (
                        directory,
                        (status.st_dev, status.st_ino, status.st_ctime_ns, status.st_mtime_ns),
                    )
                )
        else:
            for path_str, dev, ino, ctime_ns, mtime_ns, settled, directory in checks:
                status = stat(path_str)
                if (
                    settled
                    and status.st_mtime_ns == mtime_ns
                    and status.st_ctime_ns == ctime_ns
                    and status.st_ino == ino
                    and status.st_dev == dev
                ):
                    continue
                if not S_ISDIR(status.st_mode) or status.st_dev != dev or status.st_ino != ino:
                    raise WalkRequired(f"directory replaced: {directory.path}")
                changed.append(
                    (
                        directory,
                        (status.st_dev, status.st_ino, status.st_ctime_ns, status.st_mtime_ns),
                    )
                )
        if not changed:
            return self
        scope = DiscoveryScope(
            self.source,
            self.pattern,
            self.roots,
            directory_rule=self.directory_rule,
            cancelled=self._cancelled,
        )
        scope.directories = dict(self.directories)
        scope.discovered_counts = self.discovered_counts
        scope.root_spellings = self.root_spellings
        scope.source_wide = True
        scope._configured = self._configured
        scope.unreadable = dict(self.unreadable)
        scope.failures = list(self.failures)
        scope.failure_count = self.failure_count
        for directory, identity in changed:
            scope._read_again(directory, identity)
        if scope.failure_count != self.failure_count:
            raise WalkRequired(next(iter(scope.failures[len(self.failures) :]), "incomplete look"))
        if scope.irregular is not None:
            raise WalkRequired(scope.irregular)
        return scope

    def _read_again(self, directory: Directory, identity: tuple[int, int, int, int]) -> None:
        """Replace one directory's listing and admit what is new."""
        listed_at_ns = time.time_ns()
        entries = self._entries(directory.path, directory.root)
        transcripts, subdirectories = self._names(directory.path, entries)
        if transcripts or subdirectories:
            _require_search(directory.path)
        gone = (directory.transcripts - transcripts) | (directory.subdirectories - subdirectories)
        if gone:
            raise WalkRequired(f"entry removed: {directory.path / min(gone)}")
        self._listed = None
        self._dir_checks = None
        self.directories[directory.path] = replace(
            directory,
            identity=identity,
            transcripts=transcripts,
            subdirectories=subdirectories,
            settled=_settled(identity, listed_at_ns),
        )
        held = len(self.directories)
        depth = self._depth(directory) + 1
        for name in sorted(subdirectories - directory.subdirectories):
            self._visit(directory.path / name, directory.root, depth, parent=directory.path)
        self._unread.clear()
        appeared = [(directory.path, transcripts - directory.transcripts)]
        # Insertion order puts what was just visited after what was held.
        appeared += [
            (item.path, item.transcripts) for item in islice(self.directories.values(), held, None)
        ]
        for path, names in appeared:
            for name in names:
                if plain_transcript_name(name) != name:
                    # Its plain sibling decides which of the two is current.
                    raise WalkRequired(f"compressed transcript appeared: {path / name}")

    def _depth(self, directory: Directory) -> int:
        depth = 0
        while directory.parent is not None:
            directory = self.directories[directory.parent]
            depth += 1
        return depth

    def owner(self, path: Path) -> Path | None:
        """Owner of a canonical file, without treating a file link as a subtree."""
        directory = self.directories.get(path.parent)
        direct = (
            directory.root
            if directory is not None and transcript_name_matches(path.name, self.pattern)
            else None
        )
        linked = self.file_links.get(path)
        owners = [root for root in (direct, linked) if root is not None]
        return min(owners) if owners else None

    def locate(self, path: Path) -> DiscoveredFile:
        canonical = transcript_identity(path)
        owner = self.owner(canonical)
        if owner is None:
            hidden_by = self.unreadable_above(canonical)
            if hidden_by is not None:
                # Unknown, not absent.
                raise PermissionError(errno.EACCES, "folder cannot be read", str(hidden_by))
            raise FileNotFoundError(f"outside configured discovery scope: {path}")
        self._validate_route(canonical, owner)
        return DiscoveredFile(canonical, owner)

    def _validate_route(self, path: Path, owner: Path) -> None:
        directory = self.directories.get(path.parent)
        if (
            directory is None
            or directory.root != owner
            or not transcript_name_matches(path.name, self.pattern)
        ):
            link = next(
                (
                    link
                    for link in self.links
                    if plain_transcript_path(link.target) == path and link.root == owner
                ),
                None,
            )
            if link is None or transcript_identity(link.path) != path:
                raise FileNotFoundError(f"discovery route changed: {path}")
            directory = self.directories.get(link.path.parent)
        for _ in range(DEPTH_LIMIT + 1):
            if directory is None:
                return
            status = directory.path.stat()
            if (status.st_dev, status.st_ino) != directory.identity[
                :2
            ] or directory.entrance.resolve(strict=True) != directory.path:
                raise FileNotFoundError(f"discovery route changed: {directory.path}")
            directory = (
                self.directories.get(directory.parent) if directory.parent is not None else None
            )
        raise OSError("discovery route exceeds traversal_depth")

    def iter_files(self, root: Path | None = None) -> Iterator[DiscoveredFile]:
        for item in self.iter_observations(root):
            if S_ISREG(item.status.st_mode):
                yield DiscoveredFile(item.path, item.root)

    def iter_observations(self, root: Path | None = None) -> Iterator[FileObservation]:
        """Stream selected physical files with their directory-entry metadata.

        A directory's first iteration reuses the listing taken when the scope
        was built. Metadata is local to this iteration, never cached between
        scans: an append need not change its parent directory's timestamps.
        """
        for directory in self.directories.values():
            if root is not None and directory.root != root:
                continue
            entries = self._unread.pop(directory.path, None)
            if entries is None:
                try:
                    listing = self._entries(directory.path, directory.root)
                except OSError as error:
                    self.fail(directory.root, error)
                    continue
                entries = [
                    entry for entry in listing if transcript_name_matches(entry.name, self.pattern)
                ]
            listed: set[str] | None = None
            absent_plain = self._absent_plain.get(directory.path)
            for entry in entries:
                if self._stopped(directory.root):
                    return
                try:
                    status = entry.stat(follow_symlinks=False)
                except OSError as error:
                    self.fail(directory.root, error)
                    continue
                if entry.is_symlink():
                    continue
                physical = Path(entry.path)
                plain_name = plain_transcript_name(entry.name)
                path = physical
                try:
                    if plain_name != entry.name:
                        path = directory.path / plain_name
                        if listed is None:
                            listed = {entry.name for entry in entries}
                        if plain_name in listed:
                            selected = transcript_file(path)
                            if selected != physical:
                                selected.stat()
                                continue
                        else:
                            if absent_plain is None:
                                absent_plain = {}
                                self._absent_plain[directory.path] = absent_plain
                            absent_plain[plain_name] = None
                except OSError as error:
                    reason = error.strerror or str(error)
                    self.fail(
                        directory.root,
                        f"stat failed for: {type(error).__name__}: {reason}; path={physical}",
                    )
                    continue
                linked_root = self.file_links.get(path) if self.file_links else None
                if linked_root is None or directory.root <= linked_root:
                    yield FileObservation(path, directory.root, physical, status, listed=True)
        for path, linked_root in sorted(self.file_links.items()):
            owner = self.owner(path)
            assert owner is not None
            # A matching ordinary file is emitted by its parent directory.
            directory = self.directories.get(path.parent)
            if (
                directory is not None
                and directory.root == owner
                and transcript_name_matches(path.name, self.pattern)
            ):
                continue
            if (root is None or owner == root) and not self._stopped(linked_root):
                try:
                    physical = transcript_file(path)
                    status = physical.stat()
                except OSError as error:
                    self.fail(linked_root, error)
                    continue
                yield FileObservation(path, owner, physical, status, listed=False)

    def revalidate(self) -> bool:
        """Finish checking the scope and the plain siblings absent from its observations."""
        absent_plain = self._absent_plain
        self._absent_plain = {}
        for spelling, canonical in self.root_spellings:
            try:
                if spelling.resolve() != canonical:
                    self.fail(canonical, f"configured root changed during scan: {spelling}")
            except (OSError, RuntimeError) as error:
                self.fail(canonical, error)
        stat = _stat_directory
        for directory in self.directories.values():
            if self._stopped(directory.root):
                return False
            try:
                status = stat(str(directory.path))
                dev, ino, ctime_ns, mtime_ns = directory.identity
                changed = (
                    status.st_mtime_ns != mtime_ns
                    or status.st_ctime_ns != ctime_ns
                    or status.st_ino != ino
                    or status.st_dev != dev
                )
            except OSError as error:
                self.fail(directory.root, error)
                continue
            if not changed:
                for name in absent_plain.get(directory.path, ()):
                    if self._stopped(directory.root):
                        return False
                    try:
                        os.lstat(os.path.join(directory.path, name))
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        self.fail(directory.root, error)
                    else:
                        changed = True
                    break
            if changed:
                self.fail(directory.root, f"directory changed during scan: {directory.path}")
        for link in self.links:
            if self._stopped(link.root):
                return False
            try:
                if _identity(link.path.lstat()) != link.identity:
                    self.fail(link.root, f"link changed during scan: {link.path}")
                    continue
                selected = transcript_file(link.path)
                target = (
                    Path(os.path.realpath(selected, strict=True))
                    if link.target in self.directories
                    else physical_transcript_path(selected)
                )
                if target != link.target:
                    self.fail(link.root, f"link changed during scan: {link.path}")
            except (OSError, RuntimeError) as error:
                self.fail(link.root, error)
        return self.complete

    def structural_roots(self) -> tuple[Path, ...]:
        """Minimal canonical directory coverage, bounded independently by the watcher."""
        candidates = set(self.roots) | {
            link.target for link in self.links if link.target in self.directories
        }
        return minimal_roots(candidates)


def minimal_roots(paths: set[Path]) -> tuple[Path, ...]:
    return tuple(
        sorted(path for path in paths if not any(parent in paths for parent in path.parents))
    )


def _leads_to_a_file(path: Path) -> bool:
    """Whether `path` can be resolved at all, whichever scope is asked for it."""
    try:
        transcript_identity(path)
    except (OSError, RuntimeError):
        return False
    return True


def renew_scope(scope: DiscoveryScope) -> None:
    """Serve a source-wide scope whose every directory was just checked."""
    assert scope.source_wide and scope.accounted
    with _SCOPE_LOCK:
        _SCOPE_CACHE[scope.source] = (
            (scope.pattern, scope.directory_rule, scope._configured),
            time.monotonic(),
            scope,
        )


def current_scope(parser: DiscoveryParser, *, path: Path | None = None) -> DiscoveryScope:
    """Reuse bounded topology between inventories; revalidate the selected route on capture.

    A new directory or changed route triggers a fresh scope, unless `path` leads to
    no file: no scope could locate it. Notifications remain hints; every periodic
    inventory independently rebuilds complete membership.
    """
    roots = parser.default_roots() if parser.roots is None else parser.roots
    source = str(getattr(parser.source, "value", parser.source))
    rule = directory_rule_for(parser)
    with _SCOPE_LOCK:
        cached = _SCOPE_CACHE.get(source)
    if (
        cached is not None
        and cached[0] == (parser.file_pattern, rule, tuple(roots))
        and time.monotonic() - cached[1] < _SCOPE_MAX_AGE_SECONDS
    ):
        scope = cached[2]
        if path is None:
            return scope
        try:
            scope.locate(path)
        except (OSError, RuntimeError):
            if not _leads_to_a_file(path):
                return scope
            hidden_by = scope.unreadable_above(path)
            if hidden_by is not None and not _can_be_read(hidden_by):
                # Another walk would stop at the same folder.
                return scope
        else:
            return scope
    return DiscoveryScope.build(parser)
