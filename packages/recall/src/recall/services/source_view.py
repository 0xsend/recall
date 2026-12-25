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

from recall.core.transcripts import transcript_file
from recall.db.source_files import HeldTranscript, RootScan, SourceCatalog
from recall.parsers.discovery import DiscoveryParser, DiscoveryScope, WalkRequired
from recall.services.reconciler import InventoryParser, capture_sidecars, sidecar_digest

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
        listed = scope.listed()
        for held in catalog.present_transcripts().get(scope.source, {}).values():
            if held.root in scans and held.path not in listed and not _exists(held.path):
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
    listed = scope.listed()
    for path, item in held.items():
        if item.root in view.scans and path not in listed:
            return Unexplained(f"transcript gone: {path}", view)
    due: list[str] = []
    for path, root in listed.items():
        item = held.get(path)
        if item is None:
            due.append(path)
        elif item.root != root:
            # Only a walk may give a transcript to another root.
            return Unexplained(f"transcript cataloged under another root: {path}", view)
        elif files and not is_unchanged(view.parser, item):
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
