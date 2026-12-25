"""What a complete walk found, kept so the next look costs stat calls, not a walk.

A view holds one source's directories and transcripts as the catalog last
observed them. `refresh` stats them, reads only the directories that changed,
and names the transcripts whose observation differs. Anything it cannot explain
from those facts (a removed name, a changed link, an unreadable entry) is left
to a complete walk, the only authority on absence (REQ-RECON-001).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISDIR

from recall.core.transcripts import plain_transcript_name, transcript_file, transcript_name_matches
from recall.parsers.discovery import (
    Directory,
    DiscoveryParser,
    DiscoveryScope,
    directory_identity,
    renew_scope,
)
from recall.services.reconciler import (
    CapturedSource,
    InventoryParser,
    SidecarIdentity,
    sidecar_digest,
    sidecar_identities,
)

# A directory changed within this long of being listed can change again without
# moving its timestamps on filesystems with coarse clocks, so it is listed again.
TIMESTAMP_SETTLE_NS = 2_000_000_000

FileIdentity = tuple[int, int, int, int, int]


def _file_identity(path: str) -> FileIdentity:
    status = os.stat(path)
    return (
        status.st_dev,
        status.st_ino,
        status.st_ctime_ns,
        status.st_mtime_ns,
        status.st_size,
    )


@dataclass
class _KnownFile:
    physical: str
    identity: FileIdentity
    sidecar_paths: tuple[Path, ...]
    sidecars: tuple[SidecarIdentity, ...] | None

    def unchanged(self) -> bool:
        """Whether the bytes and sidecars are still those the catalog observed."""
        try:
            if _file_identity(self.physical) != self.identity:
                return False
            return not self.sidecar_paths or (
                self.sidecars is not None
                and sidecar_identities(self.sidecar_paths) == self.sidecars
            )
        except OSError:
            # The capture that follows owns the diagnosis.
            return False


class WalkRequired(Exception):
    """The view cannot explain what it found; only a complete walk can."""


@dataclass
class _Listing:
    transcripts: set[str] = field(default_factory=set)
    directories: set[str] = field(default_factory=set)
    links: set[str] = field(default_factory=set)
    settled: bool = False


class SourceView:
    """One source's walked membership and last observed file facts."""

    def __init__(
        self,
        parser: InventoryParser,
        scope: DiscoveryScope,
        captured: Iterable[CapturedSource],
    ) -> None:
        assert scope.complete and scope.source_wide
        self._parser = parser
        self.source = scope.source
        self.scope = scope
        # Refresh runs on worker threads while other threads record captures.
        self._lock = threading.Lock()
        self._files: dict[str, _KnownFile] = {}
        self._listings: dict[Path, _Listing] = {path: _Listing() for path in scope.directories}
        # Found by a listing and not yet observed by the catalog.
        self._appeared: set[str] = set()
        for directory in scope.directories.values():
            self._add_directory(directory, listed_at_ns=scope.started_ns)
        for link in scope.links:
            listing = self._listings.get(link.path.parent)
            if listing is not None:
                listing.links.add(link.path.name)
        self.record(captured)

    def _add_directory(self, directory: Directory, *, listed_at_ns: int) -> None:
        changed_ns = max(directory.identity[2:])
        listing = self._listings.setdefault(directory.path, _Listing())
        listing.settled = listed_at_ns - changed_ns > TIMESTAMP_SETTLE_NS
        if directory.entrance == directory.path and directory.parent is not None:
            self._listings[directory.parent].directories.add(directory.path.name)

    def record(self, captured: Iterable[CapturedSource]) -> None:
        """Remember observations the catalog now holds."""
        for item in captured:
            signature = item.signature
            path = Path(item.source_path)
            assert signature.dev is not None and signature.inode is not None
            sidecar_paths = tuple(sorted(self._parser.sidecar_paths(path)))
            sidecars: tuple[SidecarIdentity, ...] | None = None
            try:
                physical = transcript_file(path)
                if sidecar_paths:
                    current = sidecar_identities(sidecar_paths)
                    if sidecar_digest(current) == signature.sidecar_signature:
                        sidecars = current
            except OSError:
                physical = path
            known = _KnownFile(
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
            with self._lock:
                self._files[item.source_path] = known
                self._appeared.discard(item.source_path)
                listing = self._listings.get(path.parent)
                if listing is not None:
                    listing.transcripts.add(physical.name)

    def recent(self, since: float) -> list[tuple[str, float]]:
        """Transcripts modified at or after `since` (epoch seconds), with their times."""
        since_ns = int(since * 1e9)
        with self._lock:
            return [
                (path, known.identity[3] / 1e9)
                for path, known in self._files.items()
                if known.identity[3] >= since_ns
            ]

    def changed_since(self, since: float) -> list[str]:
        """Transcripts modified at or after `since` that have changed again."""
        since_ns = int(since * 1e9)
        with self._lock:
            known = [item for item in self._files.items() if item[1].identity[3] >= since_ns]
        return [path for path, item in known if not item.unchanged()]

    def refresh_directories(self) -> list[str]:
        """Read the directories that changed; return the transcripts that appeared."""
        scope = self.scope
        scope.begin_refresh()
        if not scope.routes_current():
            raise WalkRequired("a configured root or link changed")
        if any(root not in scope.directories and root.exists() for root in scope.roots):
            raise WalkRequired("a configured root appeared")
        for directory in tuple(scope.directories.values()):
            try:
                status = os.stat(directory.path)
            except OSError as error:
                raise WalkRequired(f"directory unavailable: {directory.path}") from error
            identity = directory_identity(status)
            if identity == directory.identity and self._listings[directory.path].settled:
                continue
            if not S_ISDIR(status.st_mode) or identity[:2] != directory.identity[:2]:
                raise WalkRequired(f"directory replaced: {directory.path}")
            self._read_directory(directory, identity)
        with self._lock:
            self._appeared = {path for path in self._appeared if os.path.lexists(path)}
            return sorted(self._appeared)

    def _read_directory(self, directory: Directory, identity: tuple[int, int, int, int]) -> None:
        scope = self.scope
        listed_at_ns = time.time_ns()
        entries = scope.list_directory(directory)
        if entries is None:
            raise WalkRequired(f"directory unreadable: {directory.path}")
        known = self._listings[directory.path]
        missing = known.transcripts | known.directories | known.links
        appeared: list[str] = []
        for entry in entries:
            missing.discard(entry.name)
            if entry.name in known.links:
                continue
            if entry.is_symlink():
                raise WalkRequired(f"link appeared: {entry.path}")
            if entry.is_dir(follow_symlinks=False):
                if entry.name not in known.directories:
                    for added in scope.add_directory(directory, entry.name):
                        self._add_directory(added, listed_at_ns=listed_at_ns)
                        appeared.extend(self._new_transcripts(added))
            elif transcript_name_matches(entry.name, scope.pattern) and (
                entry.name not in known.transcripts
            ):
                appeared.append(self._plain_transcript(directory.path, entry.name))
        if missing:
            raise WalkRequired(f"entry removed: {directory.path / min(missing)}")
        updated = Directory(
            directory.path, directory.root, identity, directory.parent, directory.entrance
        )
        scope.directories[directory.path] = updated
        self._listings[directory.path].settled = (
            listed_at_ns - max(identity[2:]) > TIMESTAMP_SETTLE_NS
        )
        with self._lock:
            self._appeared.update(appeared)

    def _new_transcripts(self, directory: Directory) -> list[str]:
        found: list[str] = []
        for entry in self.scope.take_listed_transcripts(directory.path):
            if entry.is_symlink():
                # The catalog knows a linked transcript by its target, which
                # the walk resolves.
                raise WalkRequired(f"link appeared: {entry.path}")
            if not entry.is_dir(follow_symlinks=False):
                found.append(self._plain_transcript(directory.path, entry.name))
        return found

    @staticmethod
    def _plain_transcript(directory: Path, name: str) -> str:
        # Which representation of a compressed transcript is current depends on
        # its sibling, which the walk decides.
        if plain_transcript_name(name) != name:
            raise WalkRequired(f"compressed transcript appeared: {directory / name}")
        return str(directory / name)

    def files_changed(self) -> list[str]:
        """Every known transcript whose bytes or sidecars differ from the catalog."""
        with self._lock:
            known = list(self._files.items())
        return [path for path, item in known if not item.unchanged()]


class SourceViews:
    """The views of every source a complete walk has covered."""

    def __init__(self) -> None:
        self._views: dict[str, SourceView] = {}

    def install(self, source: str, view: SourceView) -> None:
        self._views[source] = view

    def discard(self, source: str) -> None:
        self._views.pop(source, None)

    def clear(self) -> None:
        self._views.clear()

    def get(self, parser: DiscoveryParser) -> SourceView | None:
        """The view of the parser's present configuration, if a walk left one."""
        view = self._views.get(str(getattr(parser.source, "value", parser.source)))
        if view is None or not view.scope.covers(parser):
            return None
        return view

    def record(self, captured: Iterable[CapturedSource]) -> None:
        by_source: dict[str, list[CapturedSource]] = {}
        for item in captured:
            by_source.setdefault(item.source, []).append(item)
        for source, items in by_source.items():
            view = self._views.get(source)
            if view is not None:
                view.record(items)


@dataclass(frozen=True)
class SourceRefresh:
    """What one look at a source found: transcripts to observe, or a walk to run."""

    changed: tuple[str, ...] = ()
    walk_reason: str | None = None


def refresh_source(
    view: SourceView | None, parser: DiscoveryParser, *, files: bool = True
) -> SourceRefresh:
    """Find what changed under one source since the catalog observed it.

    Without `files`, only what a directory reveals: paths that came or went.
    """
    if view is None:
        return SourceRefresh(walk_reason="no complete walk")
    try:
        appeared = view.refresh_directories()
    except WalkRequired as reason:
        return SourceRefresh(walk_reason=str(reason))
    if not view.scope.complete:
        return SourceRefresh(walk_reason="directory limits or errors")
    renew_scope(parser, view.scope)
    written = view.files_changed() if files else []
    return SourceRefresh(changed=tuple(dict.fromkeys([*appeared, *written])))
