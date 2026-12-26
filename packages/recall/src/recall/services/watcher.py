from __future__ import annotations

import errno
import logging
import os
import platform
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Protocol, cast

import duckdb
import watchdog.observers
from watchdog.events import (
    DirCreatedEvent,
    DirDeletedEvent,
    DirMovedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
    FileSystemEvent,
    FileSystemEventHandler,
)
from watchdog.utils import platform as watchdog_platform

from recall.core.config import AppConfig, ContextConfig
from recall.core.failure_observation import FailureObserver
from recall.core.models import ParseResult, Session
from recall.core.source_path import SourcePath
from recall.core.transcripts import (
    require_transcript_path,
    transcript_file,
    transcript_identity,
    transcript_name_matches,
)
from recall.core.types import DaemonMode, Source
from recall.db.fts_sidecar_stage import KeywordTurn, OwnedKeywordTurn
from recall.db.lease import DbLease, StandaloneLifetime
from recall.parsers import SessionParser, all_parsers, get_parser
from recall.parsers.discovery import (
    DELEGATED_WATCH_LIMIT,
    FILE_LINK_LIMIT,
    DiscoveryScope,
    current_scope,
    discovery_cancellation,
    minimal_roots,
)
from recall.services.indexer import (
    ContextRun,
    SessionContextStats,
    SessionWriteSnapshot,
    _ExistingSessionState,
    _load_session_write_snapshot,
    _normalize_session_identity,
    _path_is_indexed,
    _prepare_context_run,
    _require_committable_capture,
    _write_parsed_session,
)
from recall.services.live_events import live_path_key
from recall.services.live_session_set import LiveSessionSet
from recall.services.source_view import InventoryLook

logger = logging.getLogger("recall.watcher")

WATCH_CAPTURE_ATTEMPTS = 3
WATCH_CAPTURE_RETRY_SECONDS = 0.25
_WATCH_CAPTURE_ERROR_LIMIT = 32


@dataclass
class _ContextCounters:
    messages: int = 0
    reused: int = 0
    mode: str = "off"
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None

    def add(self, stats: SessionContextStats, *, mode: str) -> None:
        self.mode = mode
        self.messages += stats.messages
        self.reused += stats.reused
        self.input_tokens += stats.input_tokens
        self.output_tokens += stats.output_tokens
        if stats.model is not None:
            self.model = stats.model


class ObserverLike(Protocol):
    def schedule(
        self,
        handler: object,
        path: str,
        recursive: bool = False,
        event_filter: list[type[FileSystemEvent]] | None = None,
    ) -> object: ...

    def unschedule(self, watch: object) -> None: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def join(self, timeout: float) -> None: ...


class WatcherClock(Protocol):
    def monotonic(self) -> float: ...

    def wall(self) -> float: ...


class IndexQueueLike(Protocol):
    def mark(self, path: str, now: float | None = None) -> None: ...


@dataclass(frozen=True)
class _SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()


@dataclass(frozen=True)
class WatcherLiveSnapshot:
    live_session_count: int
    live_session_paths: list[str]
    discovery_interval_seconds: float
    discovery_last_run_at: datetime | None
    discovery_last_promoted: int
    discovery_last_demoted: int
    watcher_subscription_count: int
    # Keys of currently-scheduled observer watches. On Linux, this is the set
    # of file paths; on macOS, the set of parent directories. REQ-DAEMON-050
    # requires status to reflect actual scheduled state, not desired state.
    scheduled_watch_keys: tuple[str, ...] = ()
    # REQ-DAEMON-060: set when `start_live_watch_runtime` publishes the initial
    # snapshot and cleared on `reset_live_snapshot`. Lets a cross-process status
    # query distinguish "watch runtime is live" from "no watch runtime" before
    # the first discovery tick runs, independent of whether any sessions are
    # active. Without it `_detect_runtime_mode` would report poll during the
    # startup window on an idle host.
    runtime_started_at: datetime | None = None
    catchup_in_progress: bool = False
    catchup_total: int = 0
    catchup_done: int = 0


_SYSTEM_CLOCK = _SystemClock()
_live_snapshot_lock = threading.Lock()


def _zero_live_snapshot() -> WatcherLiveSnapshot:
    return WatcherLiveSnapshot(
        live_session_count=0,
        live_session_paths=[],
        discovery_interval_seconds=0.0,
        discovery_last_run_at=None,
        discovery_last_promoted=0,
        discovery_last_demoted=0,
        watcher_subscription_count=0,
        scheduled_watch_keys=(),
        catchup_in_progress=False,
        catchup_total=0,
        catchup_done=0,
    )


_live_snapshot = _zero_live_snapshot()
_snapshot_live_set: LiveSessionSet | None = None


def _unannounced() -> None:
    """The mark waits to be read; nothing asked to be told of it."""


class TopologyChanges:
    """A level-triggered structural notice, settled only by a covering inventory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._settled = 0
        self.on_mark: Callable[[], object] = _unannounced

    def mark(self) -> None:
        with self._lock:
            assert self._generation < (1 << 63) - 1
            self._generation += 1
        self.on_mark()

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def pending(self) -> bool:
        with self._lock:
            return self._settled < self._generation

    def settle(self, generation: int) -> None:
        with self._lock:
            assert self._settled <= generation <= self._generation
            self._settled = generation


@dataclass
class LiveWatchRuntime:
    """Shared runtime state for the active-session watcher."""

    live_set: LiveSessionSet
    handler: SessionFileHandler
    queue: DebouncedIndexQueue
    # Paths that appeared under a source root. They are only catalogued, so a
    # burst of them reaches the fair scheduler as one backlog instead of being
    # served one at a time ahead of every later event.
    discovered: DebouncedIndexQueue
    fts_debouncer: FtsRebuildDebouncer
    observer: ObserverLike
    scheduled_watches: dict[str, object]
    poll_fallback: set[str]
    # Source roots under a structural watch, and those whose watch failed.
    # Only the discovery thread touches either.
    watched_roots: dict[str, _RootWatch]
    unwatchable_roots: set[str]
    reconcile_lock: threading.Lock
    parsers: list[SessionParser]
    clock: WatcherClock
    config: AppConfig
    _observation_failures: dict[str, str] = field(default_factory=dict)
    _observation_failures_truncated: bool = False
    structural_watch_error: str | None = None
    topology: TopologyChanges = field(default_factory=TopologyChanges)
    cancelled: Callable[[], bool] = lambda: False

    def announce(self, *, marked: Callable[[], object], topology: Callable[[], object]) -> None:
        """Say when a path is queued and when directories changed, from any thread."""
        self.queue.on_mark = marked
        self.discovered.on_mark = marked
        self.topology.on_mark = topology

    def next_ready_in(self) -> float | None:
        """Seconds until a queued path is ready to observe; None with nothing queued."""
        ready_at = [
            at
            for at in (self.queue.next_ready_at(), self.discovered.next_ready_at())
            if at is not None
        ]
        return max(0.0, min(ready_at) - self.clock.monotonic()) if ready_at else None

    def noticed_pending(self) -> int:
        """Transcripts with a reported write that no observation has reached (REQ-DAEMON-079)."""
        return len(self.queue.paths() | self.discovered.paths()) + int(self.topology.pending())

    def has_noticed_paths(self, *, include_discovered: bool = True) -> bool:
        """O(1) check for any path waiting in the watch (and optionally discovery) queues."""
        return self.queue.has_pending() or (include_discovered and self.discovered.has_pending())

    def noticed_at(self, key: str, *, include_discovered: bool = True) -> float | None:
        """O(1) lookup of the latest notice monotonic timestamp for one canonical path."""
        q = self.queue.latest_at(key)
        d = self.discovered.latest_at(key) if include_discovered else None
        if q is None:
            return d
        if d is None:
            return q
        return max(q, d)

    def noticed_snapshot(
        self, *, limit: int | None = None, include_discovered: bool = True
    ) -> dict[str, float]:
        """Return canonical path -> latest notice monotonic timestamp across watch queues."""
        merged: dict[str, float] = {}
        sources = (
            (*self.discovered.snapshot(limit=limit), *self.queue.snapshot(limit=limit))
            if include_discovered
            else self.queue.snapshot(limit=limit)
        )
        for path, latest in sources:
            prev = merged.get(path)
            if prev is None or latest > prev:
                merged[path] = latest
        if limit is not None and len(merged) > limit:
            top = sorted(merged.items(), key=lambda pair: pair[1], reverse=True)[:limit]
            return dict(top)
        return merged

    def observation_generation(self) -> tuple[int, int, int]:
        """Identify watcher mutations across a catalog snapshot read."""
        return self.queue.generation(), self.discovered.generation(), self.topology.generation()

    def settle(self, key: str, observed_from: float, *, failure: str | None = None) -> bool:
        """Clear only the marks covered by this catalog observation.

        Returns True when a noticed mark was settled.
        Durable pending work owns successful captures. Exhausted capture retries
        become visible limitations instead of pinning readiness indefinitely.
        """
        discovered_settled = self.discovered.settle(key, observed_from)
        queued_settled = self.queue.settle(key, observed_from)
        settled = discovered_settled or queued_settled
        if failure is None:
            self._observation_failures.pop(key, None)
        elif not settled:
            return False
        elif key in self._observation_failures or (
            len(self._observation_failures) < _WATCH_CAPTURE_ERROR_LIMIT
        ):
            self._observation_failures[key] = failure[:256]
        else:
            # Unsampled paths cannot be proved recovered from later successes.
            self._observation_failures_truncated = True
        return settled

    def observation_error(self) -> str | None:
        failures = [f"{path}: {detail}" for path, detail in self._observation_failures.items()]
        if self.structural_watch_error:
            failures.append(self.structural_watch_error)
        if self._observation_failures_truncated:
            failures.append("additional watch capture failures omitted; restart to refresh")
        return "; ".join(failures) or None


def get_live_snapshot() -> WatcherLiveSnapshot:
    with _live_snapshot_lock:
        snapshot = replace(
            _live_snapshot,
            live_session_paths=list(_live_snapshot.live_session_paths),
            scheduled_watch_keys=tuple(_live_snapshot.scheduled_watch_keys),
        )
        if _snapshot_live_set is not None:
            stats = _snapshot_live_set.stats()
            snapshot = replace(
                snapshot,
                live_session_count=stats.count,
                live_session_paths=[str(path) for path in stats.top_paths],
            )
        return snapshot


def reset_live_snapshot() -> None:
    with _live_snapshot_lock:
        global _live_snapshot, _snapshot_live_set
        _live_snapshot = _zero_live_snapshot()
        _snapshot_live_set = None


def _update_live_snapshot(
    *,
    live_set: LiveSessionSet,
    scheduled_watches: dict[str, object],
    discovery_interval: float,
    discovery_last_run_at: datetime | None,
    discovery_last_promoted: int,
    discovery_last_demoted: int,
) -> None:
    scheduled_keys = tuple(sorted(scheduled_watches.keys()))
    with _live_snapshot_lock:
        global _live_snapshot, _snapshot_live_set
        _snapshot_live_set = live_set
        # REQ-DAEMON-060: preserve runtime_started_at across discovery-tick
        # updates. Only `start_live_watch_runtime` / `reset_live_snapshot`
        # mutate that field.
        _live_snapshot = replace(
            _live_snapshot,
            discovery_interval_seconds=discovery_interval,
            discovery_last_run_at=discovery_last_run_at,
            discovery_last_promoted=discovery_last_promoted,
            discovery_last_demoted=discovery_last_demoted,
            # REQ-DAEMON-050: report actual scheduled watches, not desired ones,
            # so poll-fallback paths (REQ-DAEMON-055) don't inflate the count.
            watcher_subscription_count=len(scheduled_keys),
            scheduled_watch_keys=scheduled_keys,
        )


def _mark_runtime_started(value: datetime) -> None:
    with _live_snapshot_lock:
        global _live_snapshot
        _live_snapshot = replace(_live_snapshot, runtime_started_at=value)


def update_catch_up_progress(*, in_progress: bool, total: int, done: int) -> None:
    """Publish catch-up progress in the live snapshot without disturbing watch state."""

    safe_total = max(0, total)
    safe_done = min(max(0, done), safe_total)
    with _live_snapshot_lock:
        global _live_snapshot
        _live_snapshot = replace(
            _live_snapshot,
            catchup_in_progress=in_progress,
            catchup_total=safe_total,
            catchup_done=safe_done,
        )


def resolve_daemon_mode(mode: DaemonMode) -> DaemonMode:
    if mode == DaemonMode.AUTO:
        # REQ-DAEMON-040/041: watchdog is a required dependency, so AUTO always resolves
        # to watch mode and explicit WATCH never performs optional-dependency checks.
        return DaemonMode.WATCH
    return mode


@dataclass(frozen=True, slots=True)
class _Notice:
    latest: float
    resumed: bool


class DebouncedIndexQueue:
    """Paths with writes the daemon was told about and has not observed since.

    A mark leaves only through `settle`, by an observation that started after
    it or an exhausted capture retry recorded as a runtime limitation. Readiness
    counts on that: nothing noticed is silently lost (REQ-DAEMON-079).
    """

    def __init__(self, debounce: float = 5.0) -> None:
        self._debounce = debounce
        self._events: dict[str, _Notice] = {}
        self._lock = threading.Lock()
        self._generation = 0
        self.on_mark: Callable[[], object] = _unannounced

    def mark(self, path: str, now: float | None = None) -> None:
        # One spelling per file: the watcher reports the path the harness wrote,
        # while `index_session_now` settles the resolved one, and a mark that
        # settle cannot find would hold readiness false for good.
        self.mark_canonical(live_path_key(path), now=now)

    def mark_canonical(self, key: str, now: float | None = None, *, resumed: bool = False) -> None:
        """Queue a path that has already been resolved to its canonical key."""
        now = now if now is not None else time.monotonic()
        with self._lock:
            wake = not self._events or resumed
            previous = self._events.pop(key, None)
            # The active poll uses catalog mtime. A stream of writes must not
            # postpone the observation that brings a quiet path into that poll.
            self._events[key] = _Notice(now, resumed or (previous is not None and previous.resumed))
            self._generation += 1
        if wake:
            self.on_mark()

    def resumed_paths(self, paths: tuple[str, ...]) -> set[str]:
        with self._lock:
            return {p for p in paths if (notice := self._events.get(p)) and notice.resumed}

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._events)

    def latest_at(self, key: str) -> float | None:
        with self._lock:
            notice = self._events.get(key)
            return None if notice is None else notice.latest

    def snapshot(self, *, limit: int | None = None) -> tuple[tuple[str, float], ...]:
        with self._lock:
            if limit is None:
                return tuple((path, notice.latest) for path, notice in self._events.items())
            if limit <= 0:
                return ()
            items: list[tuple[str, float]] = []
            for path, notice in reversed(self._events.items()):
                items.append((path, notice.latest))
                if len(items) >= limit:
                    break
            return tuple(items)

    def _due(self, notice: _Notice) -> float:
        return notice.latest if notice.resumed else notice.latest + self._debounce

    def next_ready_at(self) -> float | None:
        """Earliest observation deadline among queued paths."""
        with self._lock:
            return min(map(self._due, self._events.values()), default=None)

    def ready(self, now: float | None = None) -> list[str]:
        """Paths due for observation stay queued until settled."""
        now = now if now is not None else time.monotonic()
        with self._lock:
            return sorted(path for path, notice in self._events.items() if now >= self._due(notice))

    def settle(self, key: str, observed_from: float) -> bool:
        """Settle the admitted key when an observation starting at `observed_from` covers it.

        A write marked after that observation started may have missed it, so its
        mark stays for the next one. `index_session_now` settles the paths it
        observes (REQ-LIVE-011), which also keeps the drain loop from indexing
        them a second time a moment later.
        """
        with self._lock:
            last_event = self._events.get(key)
            if last_event is None or last_event.latest > observed_from:
                return False
            del self._events[key]
            self._generation += 1
            return True

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def pending_count(self) -> int:
        with self._lock:
            return len(self._events)

    def paths(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._events)


class FtsRebuildDebouncer:
    _BACKOFF_INITIAL_SECONDS = 60.0
    _BACKOFF_CAP_SECONDS = 3600.0

    def __init__(self, fts_debounce: float = 10.0) -> None:
        self._fts_debounce = fts_debounce
        self._last_dirty: float | None = None
        self._last_rebuild: float | None = None
        self._oom_count = 0
        self._last_oom_at_mono: float | None = None
        self._last_oom_at_wall: float | None = None
        self._last_oom_reason: str | None = None
        self._next_retry_at_mono: float | None = None

    def mark_dirty(self, now: float | None = None) -> None:
        self._last_dirty = now if now is not None else time.monotonic()

    def ready(self, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        if self._next_retry_at_mono is not None and now < self._next_retry_at_mono:
            return False
        if self._last_dirty is None:
            return False
        if self._last_rebuild is not None and self._last_rebuild >= self._last_dirty:
            return False
        return now - self._last_dirty >= self._fts_debounce

    def mark_oom(
        self,
        reason: str,
        *,
        now_mono: float | None = None,
        now_wall: float | None = None,
    ) -> float:
        """Record an FTS rebuild OOM and return the retry backoff window."""
        now_mono = now_mono if now_mono is not None else time.monotonic()
        now_wall = now_wall if now_wall is not None else time.time()
        self._oom_count += 1
        backoff = min(
            self._BACKOFF_INITIAL_SECONDS * (2 ** (self._oom_count - 1)),
            self._BACKOFF_CAP_SECONDS,
        )
        self._last_oom_at_mono = now_mono
        self._last_oom_at_wall = now_wall
        self._last_oom_reason = reason
        self._next_retry_at_mono = now_mono + backoff
        return backoff

    def mark_rebuilt(self, now: float | None = None) -> None:
        self._last_rebuild = now if now is not None else time.monotonic()
        self._oom_count = 0
        self._next_retry_at_mono = None

    @property
    def oom_count(self) -> int:
        return self._oom_count

    @property
    def last_oom_at_wall(self) -> float | None:
        return self._last_oom_at_wall

    @property
    def last_oom_reason(self) -> str | None:
        return self._last_oom_reason

    @property
    def next_retry_at_mono(self) -> float | None:
        return self._next_retry_at_mono

    @property
    def next_retry_at_wall(self) -> float | None:
        if (
            self._last_oom_at_wall is None
            or self._last_oom_at_mono is None
            or self._next_retry_at_mono is None
        ):
            return None
        return self._last_oom_at_wall + (self._next_retry_at_mono - self._last_oom_at_mono)


_KNOWN_TRANSCRIPT_LIMIT = 4096


@dataclass(frozen=True)
class _KnownTranscript:
    canonical: Path
    canonical_str: str
    dev: int
    ino: int
    ancestors: tuple[tuple[str, int, int], ...]
    scope_gen: int
    topology_gen: int


def _ancestor_identities(path: Path, root: Path) -> tuple[tuple[str, int, int], ...] | None:
    """Snapshot (path_str, dev, ino) for every real directory from path.parent up to root."""
    if not path.is_relative_to(root):
        return None
    chain: list[tuple[str, int, int]] = []
    current = path.parent
    while True:
        current_str = str(current)
        try:
            st = os.lstat(current_str)
        except OSError:
            return None
        if not S_ISDIR(st.st_mode):
            return None
        chain.append((current_str, st.st_dev, st.st_ino))
        if current == root:
            return tuple(chain)
        parent = current.parent
        if parent == current:
            return None
        current = parent


class SessionFileHandler(FileSystemEventHandler):
    """Filters filesystem events for session JSONL files and feeds a debounce queue."""

    def __init__(
        self,
        queue: IndexQueueLike,
        parsers: list[SessionParser],
        *,
        live_set: LiveSessionSet | None = None,
        clock: WatcherClock | None = None,
        reconcile_lock: threading.Lock | None = None,
    ) -> None:
        super().__init__()
        self._queue = queue
        self._live_set = live_set
        self._clock = clock or _SYSTEM_CLOCK
        self._reconcile_lock = reconcile_lock
        self._parsers = parsers
        self._session_paths = _SessionPathMatcher(parsers)
        self._known: dict[str, _KnownTranscript] = {}
        self._known_lock = threading.Lock()
        self._topology_gen = 0

    def refresh_scopes(self, scopes: tuple[DiscoveryScope, ...]) -> None:
        self._session_paths.refresh_scopes(scopes)
        with self._known_lock:
            self._known.clear()

    def invalidate_known(self) -> None:
        with self._known_lock:
            self._topology_gen += 1
            self._known.clear()

    def remember_link(self, path: str) -> None:
        self._session_paths.remember_link(Path(path).absolute())
        self.invalidate_known()

    def accepts(self, path: str) -> bool:
        return self._session_paths.matches(path)

    def affects_membership(self, path: str) -> bool:
        return self._session_paths.affects_membership(path)

    def on_modified(self, event: object) -> None:
        self._handle(event)

    def on_created(self, event: object) -> None:
        self._handle(event)

    def _lookup_known(self, path: str) -> tuple[_KnownTranscript, float] | None:
        with self._known_lock:
            entry = self._known.get(path)
            if entry is None:
                return None
            scope_gen = self._session_paths.generation
            topology_gen = self._topology_gen
        if entry.scope_gen != scope_gen or entry.topology_gen != topology_gen:
            with self._known_lock:
                self._known.pop(path, None)
            return None
        try:
            st = os.lstat(path)
            if not S_ISREG(st.st_mode) or st.st_dev != entry.dev or st.st_ino != entry.ino:
                raise OSError(errno.ESTALE, "transcript identity changed", path)
            for anc_str, anc_dev, anc_ino in entry.ancestors:
                anc_st = os.lstat(anc_str)
                if (
                    not S_ISDIR(anc_st.st_mode)
                    or anc_st.st_dev != anc_dev
                    or anc_st.st_ino != anc_ino
                ):
                    raise OSError(errno.ESTALE, "ancestor directory changed", anc_str)
        except OSError:
            with self._known_lock:
                self._known.pop(path, None)
            return None
        return entry, st.st_mtime

    def _remember_known(
        self,
        raw_path: str,
        canonical: Path,
        canonical_str: str,
        owner_root: Path,
        scope_gen: int,
        topology_gen: int,
    ) -> None:
        if raw_path != canonical_str or raw_path.endswith(".zst"):
            return
        try:
            st = os.lstat(raw_path)
        except OSError:
            return
        if not S_ISREG(st.st_mode):
            return
        ancestors = _ancestor_identities(canonical, owner_root)
        if ancestors is None:
            return
        entry = _KnownTranscript(
            canonical=canonical,
            canonical_str=canonical_str,
            dev=st.st_dev,
            ino=st.st_ino,
            ancestors=ancestors,
            scope_gen=scope_gen,
            topology_gen=topology_gen,
        )
        with self._known_lock:
            if self._topology_gen != topology_gen or self._session_paths.generation != scope_gen:
                return
            if raw_path not in self._known and len(self._known) >= _KNOWN_TRANSCRIPT_LIMIT:
                self._known.pop(next(iter(self._known)))
            self._known[raw_path] = entry

    def _record_write(self, path: Path, key: str, mtime: float, now: float) -> None:
        with self._reconcile_lock or nullcontext():
            resumed = self._live_set is not None and self._live_set.record_write(path, mtime, now)
            if isinstance(self._queue, DebouncedIndexQueue):
                self._queue.mark_canonical(key, now=now, resumed=resumed)
            else:
                self._queue.mark(key, now=now)

    def _handle(self, event: object) -> None:
        if getattr(event, "is_directory", False):
            return
        path: str = getattr(event, "src_path", "")
        if not path:
            return
        known = self._lookup_known(path)
        if known is not None:
            entry, mtime = known
            monotonic_now = self._clock.monotonic()
            self._record_write(entry.canonical, entry.canonical_str, mtime, monotonic_now)
            return
        with self._known_lock:
            topology_gen = self._topology_gen
        resolved = self._session_paths.resolve(path)
        if resolved is None:
            return
        path_obj, owner_root, scope_gen = resolved
        monotonic_now = self._clock.monotonic()
        # REQ-DAEMON-045: a fsevent that fires against a .jsonl under an
        # already-watched parent (macOS FSEvents) or a watched file (Linux
        # inotify) counts as live activity. Stat the path so promote()
        # refreshes the wall-clock mtime, and bump_event=True so last_event_at
        # moves forward on the monotonic clock per REQ-DAEMON-046. promote() is
        # idempotent for existing members.
        try:
            if path_obj != Path(path):
                path_obj = transcript_identity(Path(path))
            else:
                # Re-verify physical existence (handles renamed inode on Linux
                # and Codex .jsonl.zst fallback).
                path_obj = transcript_identity(path_obj)
            mtime = transcript_file(path_obj).stat().st_mtime
        except OSError as err:
            # Nothing at this path to index. A Linux file watch follows its
            # inode, so writes to a renamed transcript still arrive under the
            # old name; the source-root watch reports the new one.
            logger.debug("fsevent stat failed path=%s reason=%s", path, err)
            return
        canonical_str = str(path_obj)
        self._remember_known(path, path_obj, canonical_str, owner_root, scope_gen, topology_gen)
        self._record_write(path_obj, canonical_str, mtime, monotonic_now)


# watchdog turns this filter into the inotify mask IN_CREATE | IN_MOVE |
# IN_MODIFY | IN_ATTRIB | IN_DELETE | IN_DELETE_SELF. Modifications are
# included so a write to a transcript outside the live set is noticed when it
# happens rather than at the next sweep (REQ-DAEMON-079); a quiet root still
# raises nothing. DirDeletedEvent reports the root's own removal, which ends
# its watch.
SOURCE_ROOT_EVENTS: list[type[FileSystemEvent]] = [
    FileCreatedEvent,
    FileDeletedEvent,
    FileMovedEvent,
    FileModifiedEvent,
    DirCreatedEvent,
    DirDeletedEvent,
    DirMovedEvent,
]


class SourceRootHandler(FileSystemEventHandler):
    """Queues transcripts that appear or are written under one source root.

    Without it a new path waits for the next discovery sweep or inventory walk
    (REQ-DAEMON-078), and so does a write to a transcript outside the live set
    (REQ-DAEMON-079). A path that appears is not promoted: one moved in may be
    old history, and live membership stays the discovery sweep's decision. A
    write is live activity, so it goes to `content`, the handler of subscribed
    files; a live file's write then reaches the same queue entry twice, which
    costs nothing more. One handler serves one root's watch, so it needs only
    that parser's file pattern.
    """

    def __init__(
        self,
        queue: IndexQueueLike,
        root: str,
        file_pattern: str,
        *,
        content: SessionFileHandler,
        clock: WatcherClock,
        topology: TopologyChanges | None = None,
    ) -> None:
        super().__init__()
        self._topology = topology or TopologyChanges()
        self._queue = queue
        self._content = content
        self._root = root
        self._file_pattern = file_pattern
        self._clock = clock
        # Set from the dispatch thread when the root itself is deleted; watchdog
        # stops the watch then, and the discovery thread places a new one.
        self.root_deleted = threading.Event()

    def on_deleted(self, event: FileSystemEvent) -> None:
        self._content.invalidate_known()
        path = str(event.src_path)
        if path == self._root:
            self.root_deleted.set()
        # Removed links can no longer be classified by stat; the captured
        # topology retains their lexical entrances, including opaque names.
        if event.is_directory or self._content.affects_membership(path):
            self._topology.mark()
        if not event.is_directory:
            self._mark(path)

    def on_created(self, event: FileSystemEvent) -> None:
        path = str(event.src_path)
        try:
            link = not event.is_directory and Path(path).is_symlink()
        except OSError:
            # Inventory reports inaccessible routes; the notice must still settle.
            self._content.invalidate_known()
            self._topology.mark()
            self._mark(path)
        else:
            if link:
                self._content.remember_link(path)
            if event.is_directory or link:
                self._content.invalidate_known()
                self._topology.mark()
            else:
                self._mark(path)

    def on_moved(self, event: FileSystemEvent) -> None:
        self._content.invalidate_known()
        removed = DirDeletedEvent if event.is_directory else FileDeletedEvent
        created = DirCreatedEvent if event.is_directory else FileCreatedEvent
        self.on_deleted(removed(event.src_path))
        if self._content.affects_membership(str(event.dest_path)):
            self._topology.mark()
        self.on_created(created(event.dest_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        self._content.on_modified(event)

    def _mark(self, path: str) -> None:
        if self._content.accepts(path):
            self._queue.mark(path, now=self._clock.monotonic())


class _SessionPathMatcher:
    """Canonical membership, including delegated directories and file-link exceptions."""

    def __init__(
        self,
        parsers: list[SessionParser] | None = None,
        *,
        scopes: tuple[DiscoveryScope, ...] | None = None,
    ) -> None:
        self._parsers = parsers or []
        # A scope describes the filesystem now; queued removals describe its
        # past. Retain entrances for the runtime lifetime, including those
        # captured before the observer started or by an on-demand scope build.
        self._links: set[Path] | None = set()
        self._links_lock = threading.Lock()
        self._generation = 0
        self.refresh_scopes(
            scopes
            if scopes is not None
            else tuple(DiscoveryScope.build(parser) for parser in parsers or ())
        )

    @property
    def generation(self) -> int:
        return self._generation

    def remember_link(self, path: Path) -> None:
        with self._links_lock:
            if self._links is None or path in self._links:
                return
            if len(self._links) < FILE_LINK_LIMIT:
                self._links.add(path)
            else:
                # Lost history must cause extra inventory, never a missed
                # removal. Overflow stays conservative until runtime restart.
                self._links = None
                logger.warning("link notice limit reached; scanning on removals")

    def refresh_scopes(self, scopes: tuple[DiscoveryScope, ...]) -> None:
        for scope in scopes:
            for link in scope.links:
                self.remember_link(link.path)
        self._scopes = scopes
        self._generation += 1

    def affects_membership(self, path: str) -> bool:
        lexical = Path(path).absolute()
        with self._links_lock:
            if self._links is None or lexical in self._links:
                return True
        return any(
            self._may_discover(scope, lexical)
            or lexical in scope.roots
            or lexical in scope.file_links
            or any(link.path == lexical for link in scope.links)
            for scope in self._scopes
        )

    @staticmethod
    def _may_discover(scope: DiscoveryScope, path: Path) -> bool:
        return transcript_name_matches(path.name, scope.pattern) and any(
            path.is_relative_to(root) for root in scope.structural_roots()
        )

    def matches(self, path: str) -> bool:
        return self.resolve(path) is not None

    def resolve(self, path: str) -> tuple[Path, Path, int] | None:
        canonical = Path(live_path_key(path))
        scopes = self._scopes
        generation = self._generation
        for scope in scopes:
            owner = scope.owner(canonical)
            if owner is not None:
                try:
                    scope.locate(canonical)
                except (OSError, RuntimeError):
                    break
                return canonical, owner, generation
        lexical = Path(path).absolute()
        candidates = {
            scope.source
            for scope in scopes
            if self._may_discover(scope, lexical) or self._may_discover(scope, canonical)
        }
        if candidates:
            self.refresh_scopes(
                tuple(
                    current_scope(parser, path=canonical) if scope.source in candidates else scope
                    for parser, scope in zip(self._parsers, scopes, strict=True)
                )
            )
            generation = self._generation
            for scope in self._scopes:
                owner = scope.owner(canonical)
                if owner is not None:
                    return canonical, owner, generation
        return None


def _datetime_from_wall(wall_now: float) -> datetime:
    from datetime import UTC

    return datetime.fromtimestamp(wall_now, tz=UTC)


def _live_member_paths_by_subscription(live_set: LiveSessionSet) -> dict[str, set[str]]:
    # Phase 3 intentionally kept the public API narrow. The watcher still needs the file-level
    # membership behind each subscription key for REQ-DAEMON-055 poll fallback bookkeeping.
    live_lock = getattr(live_set, "_lock", None)
    members = getattr(live_set, "_members", None)
    if live_lock is None or members is None:
        return {}

    with live_lock:
        by_subscription: dict[str, set[str]] = {}
        for member in members.values():
            by_subscription.setdefault(member.subscription_key, set()).add(str(member.path))
        return by_subscription


def _seed_live_session_set(
    *,
    parsers: list[SessionParser],
    live_set: LiveSessionSet,
    wall_now: float,
    monotonic_now: float,
    idle_threshold: float,
) -> None:
    now = _datetime_from_wall(wall_now)
    candidates: list[tuple[Path, float]] = []
    for parser in parsers:
        for path in parser.live_candidates(now=now, idle_threshold=idle_threshold):
            try:
                candidates.append((path, transcript_file(path).stat().st_mtime))
            except OSError as err:
                logger.debug("live seed stat failed path=%s reason=%s", path, err)
    candidates.sort(key=lambda item: (item[1], str(item[0])))
    live_set.seed(candidates, monotonic_now=monotonic_now)


@dataclass(frozen=True)
class _SubscriptionPlan:
    """The watchdog calls one reconcile pass owes, computed under `reconcile_lock`."""

    member_paths_by_key: dict[str, set[str]]
    removals: list[tuple[str, object]]
    additions: list[str]


def _plan_observer_subscriptions_unlocked(
    *,
    live_set: LiveSessionSet,
    scheduled_watches: dict[str, object],
    poll_fallback: set[str],
) -> _SubscriptionPlan:
    """Diff the live set against the scheduled watches. Caller holds `reconcile_lock`."""

    desired = live_set.iter_subscriptions()
    desired_keys = {key for key, _ in desired}
    member_paths_by_key = _live_member_paths_by_subscription(live_set)
    current_live_paths = {path for paths in member_paths_by_key.values() for path in paths}
    poll_fallback.intersection_update(current_live_paths)

    removals = [
        (key, scheduled_watches[key]) for key in sorted(set(scheduled_watches) - desired_keys)
    ]

    for key in sorted(desired_keys & set(scheduled_watches)):
        for path in member_paths_by_key.get(key, set()):
            poll_fallback.discard(path)

    additions = [key for key, _kind in desired if key not in scheduled_watches]

    return _SubscriptionPlan(
        member_paths_by_key=member_paths_by_key,
        removals=removals,
        additions=additions,
    )


def _reconcile_observer_subscriptions(
    *,
    observer: ObserverLike,
    handler: SessionFileHandler,
    live_set: LiveSessionSet,
    scheduled_watches: dict[str, object],
    poll_fallback: set[str],
    reconcile_lock: threading.Lock,
) -> None:
    """Bring watchdog subscriptions in line with the live set.

    `reconcile_lock` must never be held across a watchdog call. watchdog runs
    handler callbacks from `dispatch_events` while holding `BaseObserver._lock`,
    and `schedule()`/`unschedule()` take that same lock; since
    `SessionFileHandler._handle` acquires `reconcile_lock`, holding it across a
    subscription call inverts the order and deadlocks the discovery thread
    against the dispatch thread — permanently, with no timeout and no exception,
    so the daemon keeps running with discovery and fsevents both dead. Plan and
    publish hold the lock; the watchdog calls between them do not.
    """

    with reconcile_lock:
        plan = _plan_observer_subscriptions_unlocked(
            live_set=live_set,
            scheduled_watches=scheduled_watches,
            poll_fallback=poll_fallback,
        )

    removed: list[str] = []
    added: dict[str, object] = {}
    schedule_failed: list[str] = []

    for key, watch in plan.removals:
        try:
            observer.unschedule(watch)
        except KeyError as err:
            # Watchdog may already have dropped an emitter after a delete-self
            # before reconciliation saw it. The desired live set no longer
            # includes this key, so drop only this known-stale local handle.
            logger.warning(
                "failed to unschedule stale live watch path=%s reason=%s",
                key,
                err,
            )
        removed.append(key)

    for key in plan.additions:
        try:
            added[key] = observer.schedule(
                handler, str(transcript_file(Path(key))), recursive=False
            )
        except OSError as err:
            # REQ-DAEMON-055: inotify ENOSPC, EACCES, ENOENT and other backend
            # scheduling failures route the path into the poll-fallback set so
            # indexing continues via the debounce queue. Narrow to OSError so
            # logic errors in our own reconcile code still surface loudly.
            logger.warning("failed to schedule live watch path=%s reason=%s", key, err)
            schedule_failed.append(key)

    with reconcile_lock:
        for key in removed:
            scheduled_watches.pop(key, None)
        for key, watch in added.items():
            scheduled_watches[key] = watch
            for path in plan.member_paths_by_key.get(key, set()):
                poll_fallback.discard(path)
        for key in schedule_failed:
            for path in plan.member_paths_by_key.get(key, {key}):
                poll_fallback.add(path)


def _recently_written(
    parser: SessionParser, look: InventoryLook | None, *, now: datetime, idle_threshold: float
) -> Iterable[Path]:
    """One source's transcripts that may have been written within the threshold.

    A source the look does not explain is swept here, whatever the inventory is
    doing, so promotion never waits for a walk to finish.
    """
    found = look.explained(parser) if look is not None else None
    if found is None:
        return parser.live_candidates(now=now, idle_threshold=idle_threshold)
    return found.recent(now.timestamp() - idle_threshold)


def _run_discovery_tick(
    *,
    parsers: list[SessionParser],
    live_set: LiveSessionSet,
    observer: ObserverLike,
    handler: SessionFileHandler,
    queue: IndexQueueLike,
    scheduled_watches: dict[str, object],
    poll_fallback: set[str],
    idle_threshold: float,
    discovery_interval: float,
    clock: WatcherClock,
    reconcile_lock: threading.Lock,
    look: InventoryLook | None = None,
) -> None:
    wall_now = clock.wall()
    monotonic_now = clock.monotonic()
    now = _datetime_from_wall(wall_now)
    promoted = 0
    known = {str(member.path) for member in live_set.members()}
    unannounced: list[str] = []
    # The sweep has to reach back at least as far as the previous tick: a file
    # written entirely between two ticks carries no observer subscription while
    # it is being written, so this sweep is the only thing that will ever see
    # its bytes. `live_idle_threshold` alone is the wrong reach — `config`
    # accepts a value below `live_discovery_interval`, and every transcript that
    # quiesced inside that gap was then dropped permanently and silently.
    # Doubled to absorb the tick's own duration and clock jitter; at the shipped
    # defaults (300 s over 30 s) this collapses to the threshold and changes
    # nothing.
    scan_threshold = max(idle_threshold, discovery_interval * 2.0)
    for parser in parsers:
        for path in _recently_written(parser, look, now=now, idle_threshold=scan_threshold):
            try:
                mtime = transcript_file(path).stat().st_mtime
            except OSError as err:
                logger.debug("live discovery stat failed path=%s reason=%s", path, err)
                continue
            if wall_now - mtime > scan_threshold:
                continue
            if wall_now - mtime > idle_threshold:
                # Swept but too quiet to be live: index the bytes without
                # claiming the session is running.
                if str(path) not in known:
                    unannounced.append(str(path))
                continue
            # Discovery re-sweeps refresh mtime but must NOT bump last_event_at
            # for existing members — otherwise a quiet file never ages out and
            # REQ-DAEMON-046 is violated.
            if live_set.promote(path, mtime, monotonic_now, bump_event=False) is not None:
                promoted += 1
                if str(path) not in known:
                    unannounced.append(str(path))

    demoted = live_set.demote_idle(wall_now=wall_now, monotonic_now=monotonic_now)

    # Takes and releases `reconcile_lock` internally — it must not be held here,
    # or the watchdog calls inside deadlock against the dispatch thread.
    _reconcile_observer_subscriptions(
        observer=observer,
        handler=handler,
        live_set=live_set,
        scheduled_watches=scheduled_watches,
        poll_fallback=poll_fallback,
        reconcile_lock=reconcile_lock,
    )

    notices = set(unannounced)
    for path in poll_fallback:
        try:
            transcript_file(Path(path)).stat()
        except FileNotFoundError:
            # Leave any prior notice to age into an absent capture. Renewing
            # it every tick would hold debounce open for a file with no bytes.
            continue
        except OSError:
            # Capture owns reporting persistent IO failures on existing paths.
            pass
        notices.add(path)

    with reconcile_lock:
        # These paths have bytes on disk that no event announced: they were
        # written before any observer was subscribed to them, and a file that
        # has since quiesced has no future write to ride on. The sweep is the
        # moment that observation is made, so it is the moment to enqueue.
        # Only paths the sweep saw for the *first* time mark — discovery
        # re-sweeps every member every tick, and marking those would re-index
        # the whole live set on a timer.
        for path in sorted(notices):
            queue.mark(path, now=monotonic_now)

        _update_live_snapshot(
            live_set=live_set,
            scheduled_watches=scheduled_watches,
            discovery_interval=discovery_interval,
            discovery_last_run_at=now,
            discovery_last_promoted=promoted,
            discovery_last_demoted=len(demoted),
        )


def _default_observer_factory() -> ObserverLike:
    if watchdog_platform.is_linux():
        from watchdog.observers.inotify import InotifyObserver

        if watchdog.observers.Observer is InotifyObserver:
            from recall.services.inotify_observer import SubtreeInotifyObserver

            return cast(ObserverLike, SubtreeInotifyObserver())
    # `watchdog.observers.Observer` is the concrete factory at runtime, but ty
    # does not infer it through the optional fallback expression.
    observer_factory = cast(Callable[[], ObserverLike], watchdog.observers.Observer)
    return observer_factory()


def build_live_watch_runtime(
    *,
    config: AppConfig,
    source: Source | None = None,
    clock: WatcherClock | None = None,
    observer_factory: Callable[[], ObserverLike] | None = None,
) -> LiveWatchRuntime:
    """Build observation independently of optional context/embedding models."""

    parsers = [get_parser(source, config.sources)] if source else all_parsers(config.sources)
    runtime_clock = clock or _SYSTEM_CLOCK
    queue = DebouncedIndexQueue(debounce=config.daemon.debounce)
    fts_debouncer = FtsRebuildDebouncer(fts_debounce=config.daemon.fts_debounce)
    live_set = LiveSessionSet(
        max_subscriptions=config.daemon.live_max_subscriptions,
        idle_threshold=float(config.daemon.live_idle_threshold),
        is_macos=platform.system() == "Darwin",
    )
    reconcile_lock = threading.Lock()
    scheduled_watches: dict[str, object] = {}
    poll_fallback: set[str] = set()
    handler = SessionFileHandler(
        queue,
        parsers,
        live_set=live_set,
        clock=runtime_clock,
        reconcile_lock=reconcile_lock,
    )
    observer = observer_factory() if observer_factory is not None else _default_observer_factory()
    return LiveWatchRuntime(
        live_set=live_set,
        handler=handler,
        queue=queue,
        discovered=DebouncedIndexQueue(debounce=config.daemon.debounce),
        fts_debouncer=fts_debouncer,
        observer=observer,
        scheduled_watches=scheduled_watches,
        poll_fallback=poll_fallback,
        watched_roots={},
        unwatchable_roots=set(),
        reconcile_lock=reconcile_lock,
        parsers=parsers,
        clock=runtime_clock,
        config=config,
    )


def start_live_watch_runtime(runtime: LiveWatchRuntime) -> None:
    """Seed the runtime, reconcile subscriptions, start the observer, and publish status."""

    with discovery_cancellation(runtime.cancelled):
        _seed_live_session_set(
            parsers=runtime.parsers,
            live_set=runtime.live_set,
            wall_now=runtime.clock.wall(),
            monotonic_now=runtime.clock.monotonic(),
            idle_threshold=float(runtime.config.daemon.live_idle_threshold),
        )
        _reconcile_observer_subscriptions(
            observer=runtime.observer,
            handler=runtime.handler,
            live_set=runtime.live_set,
            scheduled_watches=runtime.scheduled_watches,
            poll_fallback=runtime.poll_fallback,
            reconcile_lock=runtime.reconcile_lock,
        )
        # Status observes the seeded set before the observer can dispatch events,
        # including while source-root watch installation is still in progress.
        _update_live_snapshot(
            live_set=runtime.live_set,
            scheduled_watches=runtime.scheduled_watches,
            discovery_interval=float(runtime.config.daemon.live_discovery_interval),
            discovery_last_run_at=None,
            discovery_last_promoted=0,
            discovery_last_demoted=0,
        )
        try:
            runtime.observer.start()
        except OSError as err:
            if err.errno == errno.ENOSPC:
                raise OSError(
                    errno.ENOSPC,
                    "inotify watch limit exceeded. Increase the limit with:\n"
                    "  sudo sysctl fs.inotify.max_user_watches=524288\n"
                    "To make it permanent, add to /etc/sysctl.conf:\n"
                    "  fs.inotify.max_user_watches=524288",
                ) from err
            raise
        # After start: a running observer starts each emitter inside `schedule()`,
        # so a root's watch failure surfaces there, where it is handled, instead
        # of failing `observer.start()` for every watch.
        _watch_source_roots(runtime)
        # REQ-DAEMON-060: publish runtime_started_at AFTER the initial snapshot so
        # `_detect_runtime_mode` returns WATCH immediately, even on an idle host
        # where the first discovery tick is still up to `live_discovery_interval`
        # seconds away.
        _mark_runtime_started(_datetime_from_wall(runtime.clock.wall()))


@dataclass(frozen=True)
class _RootWatch:
    watch: object
    handler: SourceRootHandler
    # (st_dev, st_ino) of the directory the watch was placed on. A root moved
    # away keeps its watch on the moved directory, so a directory now at the
    # path is a different one and needs a new watch. A deleted root may hand
    # its inode number to its replacement, so deletion is reported separately.
    identity: tuple[int, int]


def _watch_source_roots(runtime: LiveWatchRuntime, look: InventoryLook | None = None) -> None:
    """Keep each existing parser watch root under one recursive structural watch.

    A root that does not exist yet, or was replaced since it was watched, is
    (re)watched on the next tick. A root whose watch fails (inotify ENOSPC,
    EACCES) is not retried: a recursive attempt walks the whole tree, and that
    root's new paths still reach the index through the discovery sweep and the
    inventory walk (REQ-DAEMON-055).
    """

    explained = [look.explained(parser) if look is not None else None for parser in runtime.parsers]
    scopes = tuple(
        found.scope if found is not None else DiscoveryScope.build(parser)
        for parser, found in zip(runtime.parsers, explained, strict=True)
    )
    runtime.handler.refresh_scopes(scopes)
    configured = {root for scope in scopes for root in scope.roots}
    candidates = {root for scope in scopes for root in scope.structural_roots()}
    minimal = set(minimal_roots(candidates | configured))
    delegated = minimal - configured
    configured.intersection_update(minimal)
    selected = sorted(delegated)[:DELEGATED_WATCH_LIMIT]
    limitations: list[str] = []
    if len(delegated) > DELEGATED_WATCH_LIMIT:
        limitations.append(
            f"delegated structural watch limit={DELEGATED_WATCH_LIMIT}; periodic inventory fallback"
        )
    runtime.structural_watch_error = "; ".join(limitations) or None
    desired = {str(root) for root in configured | set(selected)}
    for key in sorted(set(runtime.watched_roots) - desired):
        if runtime.cancelled():
            return
        stale = runtime.watched_roots.pop(key)
        with suppress(KeyError):
            runtime.observer.unschedule(stale.watch)
    runtime.unwatchable_roots.intersection_update(desired)
    for root in sorted(configured | set(selected)):
        if runtime.cancelled():
            return
        key = str(root)
        if key in runtime.unwatchable_roots:
            continue
        try:
            status = root.stat()
        except OSError:
            continue
        if not S_ISDIR(status.st_mode):
            continue
        identity = (status.st_dev, status.st_ino)
        current = runtime.watched_roots.get(key)
        if (
            current is not None
            and current.identity == identity
            and not current.handler.root_deleted.is_set()
        ):
            continue
        if current is not None:
            del runtime.watched_roots[key]
            # watchdog may already have dropped the emitter it stopped
            # when the old directory went away.
            with suppress(KeyError):
                runtime.observer.unschedule(current.watch)
        handler = SourceRootHandler(
            runtime.discovered,
            key,
            "*.jsonl",
            content=runtime.handler,
            clock=runtime.clock,
            topology=runtime.topology,
        )
        try:
            watch = runtime.observer.schedule(
                handler,
                key,
                recursive=True,
                event_filter=SOURCE_ROOT_EVENTS,
            )
            runtime.watched_roots[key] = _RootWatch(watch, handler, identity)
        except OSError as err:
            # WAIVER(a failed watch holds no kernel resources): watchdog's
            # Inotify drops its descriptor without closing it when a
            # recursive add fails part-way, keeping the watches added so
            # far. Not retrying bounds that to one descriptor per root.
            # Debt: removed when watchdog closes it on a failed init.
            logger.warning(
                "failed to watch source root path=%s reason=%s; "
                "new transcripts there wait for the discovery sweep",
                key,
                err,
            )
            runtime.unwatchable_roots.add(key)
    if runtime.unwatchable_roots:
        limitations.append(
            f"{len(runtime.unwatchable_roots)} structural watches failed; "
            "periodic inventory fallback"
        )
    runtime.structural_watch_error = "; ".join(limitations) or None
    if limitations:
        logger.warning("%s", runtime.structural_watch_error)


def run_live_discovery_tick(runtime: LiveWatchRuntime, look: InventoryLook | None = None) -> None:
    """Run one blocking discovery tick; `look` spares it a sweep of what it explains."""

    with discovery_cancellation(runtime.cancelled):
        _watch_source_roots(runtime, look)
        _run_discovery_tick(
            parsers=runtime.parsers,
            live_set=runtime.live_set,
            observer=runtime.observer,
            handler=runtime.handler,
            queue=runtime.queue,
            scheduled_watches=runtime.scheduled_watches,
            poll_fallback=runtime.poll_fallback,
            idle_threshold=float(runtime.config.daemon.live_idle_threshold),
            discovery_interval=float(runtime.config.daemon.live_discovery_interval),
            clock=runtime.clock,
            reconcile_lock=runtime.reconcile_lock,
            look=look,
        )


def stop_live_watch_runtime(runtime: LiveWatchRuntime) -> None:
    """Stop the observer and clear the published live snapshot."""

    try:
        runtime.observer.stop()
        runtime.observer.join(timeout=5.0)
    finally:
        reset_live_snapshot()


def _resolve_parsers_for_path(path_str: str, parsers: list[SessionParser]) -> list[SessionParser]:
    canonical = Path(live_path_key(path_str))
    return [
        parser
        for parser in parsers
        if current_scope(parser, path=canonical).owner(canonical) is not None
    ]


def _resolve_parser_for_path(path_str: str, parsers: list[SessionParser]) -> SessionParser | None:
    matches = _resolve_parsers_for_path(path_str, parsers)
    return matches[0] if len(matches) == 1 else None


def _resolve_watch_session_write_contexts(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    context_run: ContextRun,
    *,
    is_full_parse: bool,
    observer: FailureObserver,
    snapshot: SessionWriteSnapshot | None = None,
) -> SessionContextStats:
    """Resolve write contexts for watch indexing with llm-codex batch support."""

    from recall.services.indexer import _resolve_session_write_contexts

    return _resolve_session_write_contexts(
        conn,
        session,
        context_run,
        is_full_parse=is_full_parse,
        snapshot=snapshot,
        observer=observer,
    )


def _lightweight_watch_context(context: ContextConfig) -> ContextConfig:
    if context.mode not in {"llm-local", "llm-remote", "llm-codex"}:
        return context
    fallback_mode = "off" if context.fallback == "error" else context.fallback
    return replace(context, mode=fallback_mode)


def _session_state_exists(conn: duckdb.DuckDBPyConnection, session_id: str) -> bool:
    """Whether the row a resumed append would merge into is still there."""
    return (
        conn.execute("SELECT 1 FROM session_state WHERE session_id = ?", [session_id]).fetchone()
        is not None
    )


@dataclass(frozen=True)
class SessionIndexResult:
    searchable_changed: bool = False
    path_changed: bool = False

    @property
    def changed(self) -> bool:
        return self.searchable_changed or self.path_changed


def index_single_session(
    path: Path,
    parser: SessionParser,
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    turn: KeywordTurn,
    context_counts: _ContextCounters | None = None,
    lightweight_context: bool = False,
    on_commit: Callable[[Session, ParseResult, bool], None] | None = None,
    prepared_result: ParseResult | None = None,
    host: str | None = None,
) -> SessionIndexResult:
    with StandaloneLifetime().lease(conn) as lease:
        return index_single_session_on(
            lease,
            path=path,
            parser=parser,
            config=config,
            turn=OwnedKeywordTurn(lease, turn),
            context_counts=context_counts,
            lightweight_context=lightweight_context,
            on_commit=on_commit,
            prepared_result=prepared_result,
            host=host,
        )


def index_single_session_on(
    lease: DbLease,
    path: Path,
    parser: SessionParser,
    config: AppConfig,
    *,
    turn: OwnedKeywordTurn,
    context_counts: _ContextCounters | None = None,
    lightweight_context: bool = False,
    on_commit: Callable[[Session, ParseResult, bool], None] | None = None,
    prepared_result: ParseResult | None = None,
    host: str | None = None,
    known_session_id: str | None = None,
) -> SessionIndexResult:
    return lease.call(
        "index_single_session",
        lambda conn: _index_single_session(
            lease,
            conn=conn,
            path=path,
            parser=parser,
            config=config,
            turn=turn,
            context_counts=context_counts,
            lightweight_context=lightweight_context,
            on_commit=on_commit,
            prepared_result=prepared_result,
            host=host,
            known_session_id=known_session_id,
        ),
    )


def _index_single_session(
    lease: DbLease,
    path: Path,
    parser: SessionParser,
    config: AppConfig,
    *,
    conn: duckdb.DuckDBPyConnection,
    turn: OwnedKeywordTurn,
    context_counts: _ContextCounters | None = None,
    lightweight_context: bool = False,
    on_commit: Callable[[Session, ParseResult, bool], None] | None = None,
    prepared_result: ParseResult | None = None,
    host: str | None = None,
    known_session_id: str | None = None,
) -> SessionIndexResult:
    """Write one session on the caller's writer connection and run `on_commit` in its transaction.

    The caller owns the connection, its lock and the keyword turn: keyword rows
    are staged in `turn` and published by the caller after this returns.

    `on_commit` receives the committed session, the parse result and whether
    that result is a semantic rewrite. Clearing the capture for commit and
    publishing it happen here, in one operation on one connection, so the
    verdict the acknowledgement records is the one this write was checked
    against. A `prepared_result` that fails that check raises for its caller
    to account; a result this function parsed itself is deferred without changes.
    Path publication and searchable changes are reported separately: changing
    a path preserves keyword document identities and needs no keyword rebuild.
    """

    bound_identity = None
    existing_state: _ExistingSessionState | None = None
    if prepared_result is None:
        path = transcript_identity(path)
        # Only a checkpoint proven against the catalog may resume a suffix, and
        # this caller holds none.
        parse_result = parser.parse(path, offset=0)
        bound_identity = _normalize_session_identity(
            conn, parse_result.session, known_session_id=known_session_id
        )
    else:
        require_transcript_path(path)
        if prepared_result.session.source_path != str(path):
            raise RuntimeError("prepared capture belongs to a different transcript path")
        # The coordinator captured complete raw input before taking the writer,
        # and already decided between the whole source and a suffix of it. A
        # suffix names the stored prefix it extends, which is proven below.
        # Publication owns the mutable model graph. A rejected capture can be
        # retried without inheriting an identity adopted by a prior attempt.
        parse_result = replace(
            prepared_result, session=prepared_result.session.model_copy(deep=True)
        )
        bound_identity = _normalize_session_identity(
            conn, parse_result.session, known_session_id=known_session_id
        )
        if not parse_result.is_full_parse:
            state_row = conn.execute(
                "SELECT started_at, cwd, git_repo, input_tokens, output_tokens, host "
                "FROM session_state WHERE session_id = ?",
                [parse_result.session.id],
            ).fetchone()
            if state_row is None:
                # The proof describes rows this database no longer holds -- a
                # restored backup, a partial repair, a manual purge. Appending onto
                # nothing would strand the prefix behind an acknowledged offset, so
                # take the reference path, which rebuilds the whole session exactly
                # as the raw path did before it could resume (REQ-INDEX-025).
                logger.warning(
                    "resume discarded, session rows missing path=%s session_id=%s",
                    path,
                    parse_result.session.id,
                )
                require_transcript_path(path)
                parse_result = parser.parse(path, offset=0)
                bound_identity = _normalize_session_identity(
                    conn, parse_result.session, known_session_id=known_session_id
                )
            else:
                existing_state = _ExistingSessionState(
                    started_at=state_row[0],
                    cwd=state_row[1],
                    git_repo=state_row[2],
                    input_tokens=state_row[3],
                    output_tokens=state_row[4],
                    host=state_row[5],
                )
    session = parse_result.session

    # A watch write is the same destructive full-normalization boundary
    # as a batch index. Do not let a torn/malformed/unsupported captured
    # result replace valid history; the next event or reconciliation
    # pass retries it. A suffix extends proven history, so only a full parse asks.
    has_history = parse_result.is_full_parse and (
        _path_is_indexed(conn, SourcePath(parser.source.value, str(path)))
        or conn.execute("SELECT 1 FROM sessions WHERE id = ?", [session.id]).fetchone() is not None
    )
    snapshot = (
        _load_session_write_snapshot(conn, session, host=host, capture=parse_result)
        if parse_result.is_full_parse
        else None
    )
    has_history = has_history or (snapshot is not None and snapshot.rows is not None)
    try:
        capture = _require_committable_capture(
            path,
            parse_result,
            has_indexed_history=has_history,
            conn=conn,
            snapshot=snapshot,
        )
    except RuntimeError as err:
        if lease.observe(err, "watch:committable_capture"):
            raise
        if prepared_result is not None:
            raise
        logger.warning("watch index deferred path=%s error=%s", path, err)
        return SessionIndexResult()
    parse_result = capture.result
    if host is None:
        if existing_state is not None:
            host = existing_state.host
        else:
            existing_host = conn.execute(
                "SELECT host FROM session_state WHERE session_id = ?", [session.id]
            ).fetchone()
            if existing_host is not None:
                host = existing_host[0]
    context_config = (
        _lightweight_watch_context(config.embedding.context)
        if lightweight_context
        else config.embedding.context
    )
    context_run = _prepare_context_run(context_config)
    session_context = _resolve_watch_session_write_contexts(
        conn,
        session,
        context_run,
        is_full_parse=parse_result.is_full_parse,
        snapshot=snapshot,
        observer=lease.observer,
    )
    result = _write_parsed_session(
        conn,
        replace(parse_result, session=session),
        turn=turn,
        host=host,
        snapshot=snapshot,
        existing_state=existing_state,
        bound_identity=bound_identity,
        on_commit=(
            (lambda: on_commit(session, parse_result, capture.rewrites_history))
            if on_commit is not None
            else None
        ),
    )
    if context_counts is not None:
        context_counts.add(session_context, mode=context_run.mode)
    path_changed = (
        snapshot is not None
        and snapshot.rows is not None
        and snapshot.rows.identity_row[2] != session.source_path
    )
    return SessionIndexResult(searchable_changed=result, path_changed=path_changed)
