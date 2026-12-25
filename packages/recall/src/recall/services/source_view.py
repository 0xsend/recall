"""What a complete walk found, kept so the next look costs stat calls, not a walk.

A view holds one source's directories and every transcript the catalog holds as
present: the catalog announces each one it admits, whoever admits it. A look
compares both with the filesystem. It either explains every difference or reports
that only a complete walk can, and the walk stays the only authority on absence
(REQ-RECON-001).

Views, looks and everything they hold are values: nothing changes one after it is
built, so any thread may read one while another replaces it in `SourceViews`.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from recall.core.transcripts import transcript_file
from recall.db.source_files import (
    RootScan,
    SourceCatalog,
    SourceSignature,
    observe_presence,
)
from recall.parsers.discovery import DiscoveryParser, DiscoveryScope, WalkRequired
from recall.services.reconciler import (
    CapturedSource,
    InventoryParser,
    SidecarIdentity,
    sidecar_digest,
    sidecar_identities,
)

FileIdentity = tuple[int | None, int | None, int, int, int]


def _file_identity(path: str) -> FileIdentity:
    status = os.stat(path)
    return (
        status.st_dev,
        status.st_ino,
        status.st_ctime_ns,
        status.st_mtime_ns,
        status.st_size,
    )


@dataclass(frozen=True, slots=True)
class FileFacts:
    """One transcript and its sidecars as the catalog holds them."""

    physical: str
    identity: FileIdentity
    sidecar_paths: tuple[Path, ...]
    sidecars: tuple[SidecarIdentity, ...]

    @property
    def mtime_ns(self) -> int:
        return self.identity[3]

    def unchanged(self) -> bool:
        try:
            return _file_identity(self.physical) == self.identity and (
                not self.sidecar_paths or sidecar_identities(self.sidecar_paths) == self.sidecars
            )
        except OSError:
            # The capture that follows owns the diagnosis.
            return False


def file_facts(parser: InventoryParser, item: CapturedSource) -> FileFacts | None:
    """The facts behind an observation, or None when its sidecars have moved on since."""
    path = Path(item.source_path)
    signature = item.signature
    sidecar_paths = tuple(sorted(parser.sidecar_paths(path)))
    sidecars: tuple[SidecarIdentity, ...] = ()
    try:
        physical = transcript_file(path)
        if sidecar_paths:
            sidecars = sidecar_identities(sidecar_paths)
            if sidecar_digest(sidecars) != signature.sidecar_signature:
                return None
    except OSError:
        return None
    return FileFacts(
        str(physical),
        (
            signature.dev,
            signature.inode,
            signature.ctime_ns,
            signature.mtime_ns,
            signature.size,
        ),
        sidecar_paths,
        sidecars,
    )


@dataclass(frozen=True)
class SourceView:
    """One source's walked membership and the file facts the catalog holds for it."""

    parser: InventoryParser
    scope: DiscoveryScope
    # Every transcript the catalog holds as present. One without facts counts as
    # changed until it is observed again.
    files: Mapping[str, FileFacts | None]
    # The durable scan of each root that this view rests on. Another scan of the
    # same root, finished or not, leaves the view without support.
    scans: Mapping[str, RootScan]
    database_epoch: int
    walked_at: float

    @property
    def source(self) -> str:
        return self.scope.source

    def changed_since(self, since: float) -> list[str]:
        """Transcripts written at or after `since` (epoch seconds) that may have changed again."""
        since_ns = int(since * 1e9)
        return [
            path
            for path, facts in self.files.items()
            if facts is None or (facts.mtime_ns >= since_ns and not facts.unchanged())
        ]


@dataclass(frozen=True)
class Explained:
    """A look that accounts for everything it saw, once `due` has been observed."""

    view: SourceView
    scope: DiscoveryScope
    due: tuple[str, ...]

    def recent(self, since: float) -> Iterator[Path]:
        """Transcripts that may have been written at or after `since` (epoch seconds)."""
        since_ns = int(since * 1e9)
        due = frozenset(self.due)
        for path, facts in self.view.files.items():
            if path not in due and facts is not None and facts.mtime_ns >= since_ns:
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


def look_at(view: SourceView | None, *, files: bool = True) -> SourceLook:
    """Compare one source with the filesystem.

    Without `files`, only what a directory reveals: paths that came or went.
    """
    if view is None:
        return Unexplained("no view", None)
    try:
        scope, appeared = view.scope.refreshed()
    except (WalkRequired, OSError, RuntimeError) as error:
        return Unexplained(str(error), view)
    if scope is not view.scope and (gone := scope.unlisted(view.files)) is not None:
        return Unexplained(f"transcript gone: {gone}", view)
    due: list[str] = []
    for path in map(str, appeared):
        facts = view.files.get(path)
        # A plain transcript takes over from the compressed one its facts describe.
        if facts is None or facts.physical != path or not facts.unchanged():
            due.append(path)
    if files:
        due.extend(
            path for path, facts in view.files.items() if facts is None or not facts.unchanged()
        )
    return Explained(view, scope, tuple(dict.fromkeys(due)))


@dataclass(frozen=True)
class CompleteWalk:
    """A finished walk of a plain tree, not yet compared with the catalog."""

    parser: InventoryParser
    scope: DiscoveryScope
    signatures: Mapping[str, SourceSignature]
    files: Mapping[str, FileFacts | None]
    database_epoch: int
    walked_at: float

    @classmethod
    def of(
        cls,
        parser: InventoryParser,
        scope: DiscoveryScope,
        captured: Iterable[CapturedSource],
        *,
        database_epoch: int,
        walked_at: float,
    ) -> CompleteWalk:
        assert scope.complete and scope.source_wide and scope.irregular is None
        items = {item.source_path: item for item in captured}
        return cls(
            parser,
            scope,
            {path: item.signature for path, item in items.items()},
            {path: file_facts(parser, item) for path, item in items.items()},
            database_epoch,
            walked_at,
        )

    def view(self, catalog: SourceCatalog, *, process_started_at: float) -> SourceView | None:
        """The view this walk supports, read in the writer turn that installs it.

        None when the catalog holds other transcripts than the walk saw, except
        those an event cataloged while the walk ran, which the view then holds
        without facts.
        None also when a root's durable scan is not a complete one begun by this
        process: the same condition readiness reports (REQ-DAEMON-079).
        """
        held = catalog.present_signatures(self.scope.source)
        if self.signatures.keys() - held.keys():
            return None
        unseen = held.keys() - self.signatures.keys()
        if not all(self.scope.arrived_later(Path(path)) for path in unseen):
            return None
        recorded = catalog.root_scans()
        scans: dict[str, RootScan] = {}
        for root in map(str, self.scope.roots):
            scan = recorded.get((self.scope.source, root))
            if scan is None or not scan.complete or scan.started_at < process_started_at:
                return None
            scans[root] = scan
        files = {
            path: self.files[path] if self.signatures.get(path) == signature else None
            for path, signature in held.items()
        }
        return SourceView(
            self.parser, self.scope, files, scans, self.database_epoch, self.walked_at
        )


class SourceViews:
    """The current view of each source; the one place where a view is replaced."""

    def __init__(self) -> None:
        self._views: dict[str, SourceView] = {}
        self._lock = threading.Lock()
        observe_presence(self)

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

    def admitted(self, source: str, paths: Sequence[str]) -> None:
        """Hold what the catalog is about to hold, to be looked at until it is recorded."""
        with self._lock:
            view = self._views.get(source)
            if view is not None:
                self._views[source] = replace(
                    view, files={**view.files, **dict.fromkeys(paths, None)}
                )

    def record(self, captured: Iterable[CapturedSource]) -> None:
        """Remember observations in the writer turn that committed them.

        A capture the view does not hold is one the catalog refused.
        """
        by_source: dict[str, list[CapturedSource]] = {}
        for item in captured:
            by_source.setdefault(item.source, []).append(item)
        for source, items in by_source.items():
            with self._lock:
                view = self._views.get(source)
            if view is None:
                continue
            facts = {
                item.source_path: file_facts(view.parser, item)
                for item in items
                if item.source_path in view.files
            }
            with self._lock:
                current = self._views.get(source)
                if current is not None:
                    self._views[source] = replace(current, files={**current.files, **facts})

    def advance(self, look: Explained) -> None:
        """Adopt the directories of a look whose due transcripts are all observed.

        Only the view the look began from may take them: since then another look
        or a walk may have replaced its directories with later ones.
        """
        with self._lock:
            current = self._views.get(look.view.source)
            if current is not None and current.scope is look.view.scope:
                self._views[current.source] = replace(current, scope=look.scope)
