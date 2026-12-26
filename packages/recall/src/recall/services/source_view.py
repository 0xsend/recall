"""What a complete walk found, kept so the next look costs stat calls, not a walk.

A view holds one source's directory listings and nothing the catalog knows. A look
reads the catalog's present transcripts, compares them with the listings and the
filesystem, and either explains every difference or reports that only a complete
walk can: the walk stays the only authority on absence (REQ-RECON-001).

Views, looks and everything they hold are values: nothing changes one after it is
built, so any thread may read one while another replaces it in `SourceViews`.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from stat import S_ISREG

from recall.core.transcripts import transcript_file
from recall.db.source_files import HeldTranscript, RootScan, SourceCatalog
from recall.parsers.discovery import DiscoveryParser, DiscoveryScope, WalkRequired
from recall.services.reconciler import (
    InventoryParser,
    capture_sidecars,
    sidecar_digest,
    sidecar_identities,
)

# What a parser that declares no sidecars for a path records for it.
_NO_SIDECARS = sidecar_digest(())


def is_unchanged(parser: InventoryParser, held: HeldTranscript) -> bool:
    """Whether the transcript and its sidecars are still what the catalog recorded."""
    try:
        try:
            status = os.stat(held.path)
        except FileNotFoundError:
            # Compressed since, or absent.
            status = transcript_file(Path(held.path)).stat()
        return (
            status.st_dev == held.dev
            and status.st_ino == held.inode
            and status.st_ctime_ns == held.ctime_ns
            and status.st_mtime_ns == held.mtime_ns
            and status.st_size == held.size
            # A path alone decides which sidecars a parser declares for it.
            and (
                held.sidecar_signature == _NO_SIDECARS
                or capture_sidecars(parser, Path(held.path))[1] == held.sidecar_signature
            )
        )
    except OSError:
        # The capture that follows owns the diagnosis.
        return False


@dataclass(frozen=True)
class SourceView:
    """One source's directories, as a complete walk or a later look listed them."""

    parser: InventoryParser
    scope: DiscoveryScope
    # The durable scan of each root that this view rests on. Another scan of the
    # same root, finished or not, leaves the view without support.
    scans: Mapping[str, RootScan]
    database_epoch: int
    walked_at: float

    @classmethod
    def after_walk(
        cls,
        parser: InventoryParser,
        scope: DiscoveryScope,
        catalog: SourceCatalog,
        *,
        database_epoch: int,
        walked_at: float,
        process_started_at: float,
        confirmed_count: int | None = None,
    ) -> SourceView | None:
        """The view that a finished walk of a plain tree supports, if any.

        None when a root's durable scan is not a complete one begun by this
        process: the same condition readiness reports (REQ-DAEMON-079).
        None also when the walk left a departed transcript present, because
        every look would then ask for another walk.
        """
        assert scope.complete and scope.source_wide and scope.irregular is None
        recorded = catalog.root_scans()
        scans: dict[str, RootScan] = {}
        for root in map(str, scope.roots):
            scan = recorded.get((scope.source, root))
            if scan is None or not scan.complete or scan.started_at < process_started_at:
                return None
            scans[root] = scan
        if confirmed_count is None or confirmed_count != catalog.present_count(scope.source, None):
            listed = scope.listed()
            for path, root in catalog.present_paths(scope.source):
                if root in scans and path not in listed and not _exists(path):
                    return None
        return cls(parser, scope, scans, database_epoch, walked_at)

    @property
    def source(self) -> str:
        return self.scope.source


def _exists(path: str) -> bool:
    try:
        transcript_file(Path(path)).lstat()
    except OSError:
        return False
    return True


def _no_directory_entry(path: str) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


@dataclass(frozen=True)
class Explained:
    """A look that accounts for everything it saw, once `due` has been observed."""

    view: SourceView
    scope: DiscoveryScope
    # The source's present transcripts, read from the catalog when the look began.
    held: Mapping[str, HeldTranscript]
    due: tuple[str, ...]

    def recent(self, since: float) -> Iterator[Path]:
        """Transcripts that may have been written at or after `since` (epoch seconds)."""
        since_ns = int(since * 1e9)
        due = frozenset(self.due)
        for path, held in self.held.items():
            if held.mtime_ns >= since_ns and held.root in self.view.scans and path not in due:
                yield Path(path)
        yield from map(Path, self.due)


@dataclass(frozen=True)
class Unexplained:
    """Only a complete walk can say what is there now."""

    reason: str
    view: SourceView | None


SourceLook = Explained | Unexplained


@dataclass(frozen=True)
class InventoryLook:
    """One look at every source."""

    sources: Mapping[str, SourceLook]
    database_epoch: int
    # What the watcher had reported of directories before the look began.
    topology_generation: int
    finished_at: float

    def explained(self, parser: DiscoveryParser) -> Explained | None:
        """The parser's source, when this look accounts for its present configuration."""
        found = self.sources.get(str(getattr(parser.source, "value", parser.source)))
        return found if isinstance(found, Explained) and found.scope.covers(parser) else None


# Precomputed sidecar check: (path_str, dev_or_None, ino, ctime_ns, mtime_ns, size).
_SidecarCheck = tuple[str, int | None, int, int, int, int]
# Precomputed plain file check: (path_str, dev, ino, ctime_ns, mtime_ns, size).
_PlainFileCheck = tuple[str, int | None, int | None, int, int, int]
# Precomputed file check with active/external sidecars.
_SidecarFileCheck = tuple[str, int | None, int | None, int, int, int, tuple[_SidecarCheck, ...]]


@dataclass(frozen=True)
class _LookPlan:
    """Membership and file-check plan bound to one immutable scope and catalog snapshot."""

    scope: DiscoveryScope
    scans: Mapping[str, RootScan]
    missing_from_catalog: tuple[str, ...]
    plain_checks: tuple[_PlainFileCheck, ...] | None = None
    sidecar_checks: tuple[_SidecarFileCheck, ...] = ()
    sidecar_mismatches: tuple[HeldTranscript, ...] = ()


class SourceHeld(Mapping[str, HeldTranscript]):
    """One source's present transcripts from one database snapshot, with a scope-bound plan."""

    def __init__(self, items: Mapping[str, HeldTranscript]) -> None:
        self._items = items
        self._lock = threading.Lock()
        self._plan: _LookPlan | None = None

    def __getitem__(self, key: str) -> HeldTranscript:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def plan_for(self, scope: DiscoveryScope, scans: Mapping[str, RootScan]) -> _LookPlan | None:
        with self._lock:
            plan = self._plan
        if plan is not None and plan.scope is scope and plan.scans == scans:
            return plan
        return None

    def set_plan(self, plan: _LookPlan) -> None:
        with self._lock:
            self._plan = plan


class CatalogSnapshot:
    """Catalog state read at a settled database write generation."""

    def __init__(
        self,
        key: tuple[int, int] | None,
        held: Mapping[str, Mapping[str, HeldTranscript]],
        root_scans: Mapping[tuple[str, str], RootScan],
    ) -> None:
        self.key = key
        self._held = {source: SourceHeld(items) for source, items in held.items()}
        self._empty = SourceHeld({})
        self.root_scans = root_scans

    def source_held(self, source: str) -> SourceHeld:
        return self._held.get(source, self._empty)


def _build_file_checks(
    parser: InventoryParser,
    scope: DiscoveryScope,
    held: Mapping[str, HeldTranscript],
    listed: Mapping[str, str],
) -> tuple[tuple[_PlainFileCheck, ...], tuple[_SidecarFileCheck, ...], tuple[HeldTranscript, ...]]:
    """Precompute fast stat checks for every transcript present in both scope and catalog."""
    plain: list[_PlainFileCheck] = []
    with_sidecars: list[_SidecarFileCheck] = []
    mismatches: list[HeldTranscript] = []
    directories = scope.directories
    for path in listed:
        item = held.get(path)
        if item is None:
            continue
        if item.sidecar_signature == _NO_SIDECARS:
            plain.append((item.path, item.dev, item.inode, item.ctime_ns, item.mtime_ns, item.size))
            continue
        try:
            declared = parser.sidecar_paths(Path(item.path))
            identities = sidecar_identities(sorted(declared))
            digest = sidecar_digest(identities)
        except OSError:
            mismatches.append(item)
            continue
        if digest != item.sidecar_signature:
            mismatches.append(item)
            continue
        sidecar_checks: list[_SidecarCheck] = []
        for identity in identities:
            if len(identity) == 2:
                sp_str = identity[0]
                # Creating a file in a settled, unlinked, same-mount scope directory
                # moves that directory's timestamps, so `scope.refreshed()` catches
                # appearance without re-stating. A dangling symlink already has a
                # directory entry and its target can appear without moving parent mtime.
                parent_dir = directories.get(Path(sp_str).parent)
                if (
                    parent_dir is not None
                    and parent_dir.settled
                    and parent_dir.entrance == parent_dir.path
                    and parent_dir.identity[0] == item.dev
                    and _no_directory_entry(sp_str)
                ):
                    continue
                sidecar_checks.append((sp_str, None, 0, 0, 0, 0))
            else:
                sp_str, sdev, sino, sctime, smtime, ssize = identity
                sidecar_checks.append((sp_str, sdev, sino, sctime, smtime, ssize))
        if not sidecar_checks:
            plain.append((item.path, item.dev, item.inode, item.ctime_ns, item.mtime_ns, item.size))
        else:
            with_sidecars.append(
                (
                    item.path,
                    item.dev,
                    item.inode,
                    item.ctime_ns,
                    item.mtime_ns,
                    item.size,
                    tuple(sidecar_checks),
                )
            )
    return tuple(plain), tuple(with_sidecars), tuple(mismatches)


def _run_file_checks(
    parser: InventoryParser,
    held: Mapping[str, HeldTranscript],
    plain_checks: tuple[_PlainFileCheck, ...],
    sidecar_checks: tuple[_SidecarFileCheck, ...],
    mismatches: tuple[HeldTranscript, ...],
    due: list[str],
) -> None:
    stat = os.stat
    for path_str, dev, inode, ctime_ns, mtime_ns, size in plain_checks:
        try:
            st = stat(path_str)
        except FileNotFoundError:
            if not is_unchanged(parser, held[path_str]):
                due.append(path_str)
            continue
        except OSError:
            due.append(path_str)
            continue
        if (
            st.st_mtime_ns != mtime_ns
            or st.st_size != size
            or st.st_ctime_ns != ctime_ns
            or st.st_ino != inode
            or st.st_dev != dev
        ):
            due.append(path_str)
    for path_str, dev, inode, ctime_ns, mtime_ns, size, sidecars in sidecar_checks:
        try:
            st = stat(path_str)
        except FileNotFoundError:
            if not is_unchanged(parser, held[path_str]):
                due.append(path_str)
            continue
        except OSError:
            due.append(path_str)
            continue
        if (
            st.st_mtime_ns != mtime_ns
            or st.st_size != size
            or st.st_ctime_ns != ctime_ns
            or st.st_ino != inode
            or st.st_dev != dev
        ):
            due.append(path_str)
            continue
        changed = False
        for sp_str, sdev, sino, sctime, smtime, ssize in sidecars:
            try:
                sst = stat(sp_str)
            except FileNotFoundError:
                if sdev is not None:
                    changed = True
                    break
            except OSError:
                changed = True
                break
            else:
                if (
                    sdev is None
                    or not S_ISREG(sst.st_mode)
                    or sst.st_size != ssize
                    or sst.st_mtime_ns != smtime
                    or sst.st_ctime_ns != sctime
                    or sst.st_ino != sino
                    or sst.st_dev != sdev
                ):
                    changed = True
                    break
        if changed:
            due.append(path_str)
    for item in mismatches:
        if not is_unchanged(parser, item):
            due.append(item.path)


def look_at(
    view: SourceView | None, held: Mapping[str, HeldTranscript], *, files: bool = True
) -> SourceLook:
    """Compare one source's directories and present transcripts with the filesystem.

    `held` is read before this begins, so whatever it names had a directory entry
    by the time the directories are examined. Without `files`, only what a
    directory reveals: paths that came or went.
    """
    if view is None:
        return Unexplained("no view", None)
    try:
        scope = view.scope.refreshed()
    except (WalkRequired, OSError, RuntimeError) as error:
        return Unexplained(str(error), view)
    if isinstance(held, SourceHeld):
        plan = held.plan_for(scope, view.scans)
        if plan is not None:
            if not files:
                return Explained(view, scope, held, plan.missing_from_catalog)
            plain_checks = plan.plain_checks
            sidecar_checks = plan.sidecar_checks
            mismatches = plan.sidecar_mismatches
            if plain_checks is None:
                plain_checks, sidecar_checks, mismatches = _build_file_checks(
                    view.parser, scope, held, scope.listed()
                )
                plan = replace(
                    plan,
                    plain_checks=plain_checks,
                    sidecar_checks=sidecar_checks,
                    sidecar_mismatches=mismatches,
                )
                held.set_plan(plan)
            due = list(plan.missing_from_catalog)
            _run_file_checks(view.parser, held, plain_checks, sidecar_checks, mismatches, due)
            return Explained(view, scope, held, tuple(due))
    listed = scope.listed()
    for path, item in held.items():
        if item.root in view.scans and path not in listed:
            return Unexplained(f"transcript gone: {path}", view)
    missing_from_catalog: list[str] = []
    for path, root in listed.items():
        item = held.get(path)
        if item is None:
            missing_from_catalog.append(path)
        elif item.root != root:
            # Only a walk may give a transcript to another root.
            return Unexplained(f"transcript cataloged under another root: {path}", view)
    if isinstance(held, SourceHeld):
        if not files:
            plan = _LookPlan(scope, view.scans, tuple(missing_from_catalog))
            held.set_plan(plan)
            return Explained(view, scope, held, plan.missing_from_catalog)
        plain_checks, sidecar_checks, mismatches = _build_file_checks(
            view.parser, scope, held, listed
        )
        plan = _LookPlan(
            scope,
            view.scans,
            tuple(missing_from_catalog),
            plain_checks,
            sidecar_checks,
            mismatches,
        )
        held.set_plan(plan)
        due = list(plan.missing_from_catalog)
        _run_file_checks(view.parser, held, plain_checks, sidecar_checks, mismatches, due)
        return Explained(view, scope, held, tuple(due))
    due = list(missing_from_catalog)
    if files:
        for path in listed:
            item = held.get(path)
            if item is not None and not is_unchanged(view.parser, item):
                due.append(path)
    return Explained(view, scope, held, tuple(due))


class SourceViews:
    """The current view of each source; the one place where a view is replaced."""

    def __init__(self) -> None:
        self._views: dict[str, SourceView] = {}
        self._lock = threading.Lock()

    def get(self, parser: DiscoveryParser, *, database_epoch: int) -> SourceView | None:
        """The view of the parser's present configuration in this database, if any."""
        with self._lock:
            view = self._views.get(str(getattr(parser.source, "value", parser.source)))
        if view is None or view.database_epoch != database_epoch or not view.scope.covers(parser):
            return None
        return view

    def install(self, view: SourceView) -> None:
        with self._lock:
            self._views[view.source] = view

    def discard(self, source: str) -> None:
        with self._lock:
            self._views.pop(source, None)

    def clear(self) -> None:
        with self._lock:
            self._views.clear()

    def advance(self, look: Explained) -> None:
        """Adopt the directories of a look whose due transcripts are all observed.

        Only the view the look began from may take them: since then another look
        or a walk may have replaced its directories with later ones.
        """
        with self._lock:
            current = self._views.get(look.view.source)
            if current is not None and current.scope is look.view.scope:
                self._views[current.source] = replace(current, scope=look.scope)
