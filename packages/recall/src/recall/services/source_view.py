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
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from stat import S_ISREG

from recall.core.transcripts import transcript_file
from recall.db.source_files import HeldTranscript, RootScan, SourceCatalog
from recall.parsers.discovery import Directory, DiscoveryParser, DiscoveryScope, WalkRequired
from recall.services.reconciler import (
    CapturedSource,
    InventoryParser,
    InventoryRefusal,
    UnreadableSidecars,
    capture_sidecars,
    sidecar_digest,
    sidecar_identities,
)

# What a parser that declares no sidecars for a path records for it.
_NO_SIDECARS = sidecar_digest(())
_EMPTY_HELD: Mapping[str, HeldTranscript] = {}

# Precomputed sidecar check: (path_str, dev_or_None, ino, ctime_ns, mtime_ns, size).
_SidecarCheck = tuple[str, int | None, int, int, int, int]
# Per-transcript prepared sidecar check: (catalog_row, sidecars_to_stat, relied_settled_dirs).
# Valid while the catalog row equals `catalog_row` and every folder in `relied_settled_dirs`
# is still the same unchanged, settled `Directory` in the active scope.
_PreparedCheck = tuple[
    HeldTranscript,
    tuple[_SidecarCheck, ...],
    tuple[tuple[Path, Directory], ...],
]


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


_Membership = tuple[Mapping[str, HeldTranscript], Mapping[str, RootScan], tuple[str, ...], bool]


@dataclass(slots=True)
class _CheckCache:
    """Per-transcript prepared sidecar checks carried across scope advances."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    by_path: dict[str, _PreparedCheck] = field(default_factory=dict)
    active_sidecars: dict[str, tuple[_SidecarCheck, ...]] = field(default_factory=dict)
    scope: DiscoveryScope | None = None
    membership: _Membership | None = None
    all_prepared: bool = False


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
    # Present transcripts that an incomplete walk neither found nor may call
    # absent: under a folder that cannot be read, or gone from one that can.
    unproven: frozenset[str] = frozenset()
    # What a capture refused, as last recorded. A look tries each again.
    refused: Mapping[str, InventoryRefusal] = field(default_factory=dict)
    _checks: _CheckCache = field(default_factory=_CheckCache, compare=False, repr=False)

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
        scans_started: Mapping[str, float],
        refused: Mapping[str, InventoryRefusal],
        confirmed_count: int | None = None,
    ) -> SourceView | None:
        """The view that a finished walk of a plain tree supports, if any.

        `scans_started` says when this walk began each root's scan. None when a
        root's durable scan is another's, or began before this process: the same
        condition readiness reports (REQ-DAEMON-079). None also when a complete
        walk left a departed transcript present, because every look would then
        ask for another walk.

        A walk stopped only by folders it could not read supports a view of the
        rest. Its scan stays incomplete, and nothing it missed counts as gone.
        """
        assert scope.accounted and scope.source_wide and scope.irregular is None
        recorded = catalog.root_scans()
        scans: dict[str, RootScan] = {}
        for root in map(str, scope.roots):
            scan = recorded.get((scope.source, root))
            if (
                scan is None
                or scan.complete != scope.complete
                or scan.started_at != scans_started[root]
                or scan.started_at < process_started_at
            ):
                return None
            scans[root] = scan
        unproven: set[str] = set()
        if confirmed_count is None or confirmed_count != catalog.present_count(scope.source, None):
            listed = scope.listed()
            for path, root in catalog.present_paths(scope.source):
                if root not in scans or path in listed:
                    continue
                if not scope.complete:
                    unproven.add(path)
                elif not _exists(path):
                    return None
        return cls(
            parser, scope, scans, database_epoch, walked_at, frozenset(unproven), dict(refused)
        )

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
        listed = self.scope.listed()
        for path, held in self.held.items():
            if held.mtime_ns >= since_ns and path in listed and path not in due:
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


@dataclass(frozen=True)
class CatalogSnapshot:
    """Catalog state read at a settled database write generation."""

    key: tuple[int, int] | None
    held: Mapping[str, Mapping[str, HeldTranscript]]
    root_scans: Mapping[tuple[str, str], RootScan]

    def source_held(self, source: str) -> Mapping[str, HeldTranscript]:
        return self.held.get(source, _EMPTY_HELD)


def _prepare_check(
    parser: InventoryParser,
    directories: Mapping[Path, Directory],
    item: HeldTranscript,
) -> _PreparedCheck | None:
    """Build a reusable sidecar check for `item`, or None if its sidecars already differ."""
    try:
        identities = sidecar_identities(sorted(parser.sidecar_paths(Path(item.path))))
        digest = sidecar_digest(identities)
    except OSError:
        return None
    if digest != item.sidecar_signature:
        return None
    sidecars: list[_SidecarCheck] = []
    relied: dict[Path, Directory] = {}
    for identity in identities:
        if len(identity) == 2:
            sp_str = identity[0]
            # Creating a file in a settled, unlinked, same-mount scope directory
            # moves that directory's timestamps, so `scope.refreshed()` catches
            # appearance without re-stating. A dangling symlink already has a
            # directory entry and its target can appear without moving parent mtime.
            parent_path = Path(sp_str).parent
            parent_dir = directories.get(parent_path)
            if (
                parent_dir is not None
                and parent_dir.settled
                and parent_dir.entrance == parent_dir.path
                and parent_dir.identity[0] == item.dev
                and _no_directory_entry(sp_str)
            ):
                relied[parent_path] = parent_dir
                continue
            sidecars.append((sp_str, None, 0, 0, 0, 0))
        else:
            sidecars.append(identity)
    return (item, tuple(sidecars), tuple(relied.items()))


def _sidecars_unchanged(sidecars: tuple[_SidecarCheck, ...]) -> bool:
    stat = os.stat
    for sp_str, sdev, sino, sctime, smtime, ssize in sidecars:
        try:
            sst = stat(sp_str)
        except FileNotFoundError:
            if sdev is not None:
                return False
        except OSError:
            return False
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
                return False
    return True


def _run_prepared(
    parser: InventoryParser,
    held: Mapping[str, HeldTranscript],
    active_sidecars: Mapping[str, tuple[_SidecarCheck, ...]],
    due: list[str],
) -> None:
    stat = os.stat
    for item in held.values():
        _, path, _, dev, inode, ctime_ns, mtime_ns, size, _ = item
        try:
            st = stat(path)
        except FileNotFoundError:
            if not is_unchanged(parser, item):
                due.append(path)
            continue
        except OSError:
            due.append(path)
            continue
        if (
            st.st_mtime_ns != mtime_ns
            or st.st_size != size
            or st.st_ctime_ns != ctime_ns
            or st.st_ino != inode
            or st.st_dev != dev
        ):
            due.append(path)
    due_set = set(due) if due else None
    for path, sidecars in active_sidecars.items():
        if (due_set is None or path not in due_set) and not _sidecars_unchanged(sidecars):
            due.append(path)


def _scan_and_check(
    parser: InventoryParser,
    directories: Mapping[Path, Directory],
    listed: Mapping[str, str],
    held: Mapping[str, HeldTranscript],
    checks: _CheckCache,
    missing: list[str],
    due: list[str],
) -> str | None:
    """Verify roots against `listed`, stat every file, and update per-transcript sidecar checks."""
    stat, no_sidecars = os.stat, _NO_SIDECARS
    held_get, by_path, active_sidecars = held.get, checks.by_path, checks.active_sidecars
    by_path_get = by_path.get
    for path, root in listed.items():
        item = held_get(path)
        if item is None:
            missing.append(path)
            due.append(path)
            continue
        _, _, item_root, dev, inode, ctime_ns, mtime_ns, size, sig = item
        if item_root != root:
            return f"transcript cataloged under another root: {path}"
        try:
            st = stat(path)
        except FileNotFoundError:
            if not is_unchanged(parser, item):
                due.append(path)
            continue
        except OSError:
            due.append(path)
            continue
        if (
            st.st_mtime_ns != mtime_ns
            or st.st_size != size
            or st.st_ctime_ns != ctime_ns
            or st.st_ino != inode
            or st.st_dev != dev
        ):
            due.append(path)
            continue
        if sig == no_sidecars:
            continue
        prepared = by_path_get(path)
        if prepared is None or prepared[0] != item:
            prepared = _prepare_check(parser, directories, item)
            if prepared is None:
                by_path.pop(path, None)
                active_sidecars.pop(path, None)
                due.append(path)
            else:
                by_path[path] = prepared
                if prepared[1]:
                    active_sidecars[path] = prepared[1]
                else:
                    active_sidecars.pop(path, None)
        elif prepared[1] and not _sidecars_unchanged(prepared[1]):
            due.append(path)
    return None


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

    checks = view._checks
    with checks.lock:
        if scope is not checks.scope:
            if checks.by_path:
                listed_now, dirs = scope.listed(), scope.directories
                for stale in [
                    p
                    for p, c in checks.by_path.items()
                    if p not in listed_now or any(dirs.get(f) is not d for f, d in c[2])
                ]:
                    del checks.by_path[stale]
                    checks.active_sidecars.pop(stale, None)
            checks.scope, checks.membership, checks.all_prepared = scope, None, False

        membership = checks.membership
        if membership is not None and membership[0] is held and membership[1] == view.scans:
            missing_tuple, all_in_scope = membership[2], membership[3]
            if not files:
                return Explained(view, scope, held, missing_tuple)
            if all_in_scope and checks.all_prepared:
                due = list(missing_tuple)
                _run_prepared(view.parser, held, checks.active_sidecars, due)
                return Explained(view, scope, held, tuple(due))

        listed = scope.listed()
        missing: list[str] = []
        due = []
        if files:
            error_reason = _scan_and_check(
                view.parser, scope.directories, listed, held, checks, missing, due
            )
            if error_reason is not None:
                return Unexplained(error_reason, view)
            seen_due = set(due)
            due += [path for path in view.refused if path in listed and path not in seen_due]
        else:
            held_get = held.get
            for path, root in listed.items():
                item = held_get(path)
                if item is None:
                    missing.append(path)
                elif item[2] != root:
                    # Only a walk may give a transcript to another root.
                    return Unexplained(f"transcript cataloged under another root: {path}", view)
            due = missing
        all_in_scope = len(held) == len(listed) - len(missing)
        if not all_in_scope:
            for path in held.keys() - listed.keys():
                if held[path].root in view.scans and path not in view.unproven:
                    return Unexplained(f"transcript gone: {path}", view)
        checks.membership = (held, view.scans, tuple(missing), all_in_scope)
        checks.all_prepared = files and all_in_scope and not due
    return Explained(view, scope, held, tuple(due))


def _same_refusal(left: InventoryRefusal | None, right: InventoryRefusal) -> bool:
    """Whether two refusals would leave the same record in the catalog."""
    if left is None or type(left) is not type(right) or str(left.error) != str(right.error):
        return False
    if isinstance(left, UnreadableSidecars) and isinstance(right, UnreadableSidecars):
        return left.transcript == right.transcript
    return True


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

    def unrecorded(self, refusals: Iterable[InventoryRefusal]) -> tuple[InventoryRefusal, ...]:
        """The refusals that differ from what a view holds as recorded."""
        with self._lock:
            return tuple(
                item
                for item in refusals
                if (view := self._views.get(item.source)) is None
                or not _same_refusal(view.refused.get(item.source_path), item)
            )

    def record(
        self, captured: Iterable[CapturedSource], refusals: Iterable[InventoryRefusal]
    ) -> tuple[InventoryRefusal, ...]:
        """Take over what the catalog now records; return the refusals no view accounts for.

        A view accounts for a refusal that its walk met too. Another one ends
        the view, because only a walk may say what took a transcript's place.
        """
        unaccounted: list[InventoryRefusal] = []
        with self._lock:
            for item in captured:
                view = self._views.get(item.source)
                if view is not None and item.source_path in view.refused:
                    left = {k: v for k, v in view.refused.items() if k != item.source_path}
                    self._views[item.source] = replace(view, refused=left)
            for item in refusals:
                view = self._views.get(item.source)
                if view is not None and item.source_path in view.refused:
                    held = {**view.refused, item.source_path: item}
                    self._views[item.source] = replace(view, refused=held)
                else:
                    self._views.pop(item.source, None)
                    unaccounted.append(item)
        return tuple(unaccounted)

    def advance(self, look: Explained) -> None:
        """Adopt the directories of a look whose due transcripts are all observed.

        Only the view the look began from may take them: since then another look
        or a walk may have replaced its directories with later ones.
        """
        with self._lock:
            current = self._views.get(look.view.source)
            if current is not None and current.scope is look.view.scope:
                self._views[current.source] = replace(current, scope=look.scope)
