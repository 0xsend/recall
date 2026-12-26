"""Bounded capture and fair selection for durable source reconciliation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISLNK
from typing import Literal, Protocol

from recall.core.source_io import NonRegularSourceError, require_regular_source
from recall.core.source_path import SourcePath
from recall.core.transcripts import physical_leaf_spelling, transcript_file, transcript_identity
from recall.db.source_files import (
    PresentSource,
    SourceCatalog,
    SourceFile,
    SourceSignature,
    observation_identity,
)
from recall.parsers.discovery import DiscoveryScope

logger = logging.getLogger(__name__)


class InventoryParser(Protocol):
    """The parser facts needed by inventory, intentionally smaller than parsing."""

    @property
    def source(self) -> object: ...

    @property
    def file_pattern(self) -> str: ...

    def sidecar_paths(self, path: Path) -> list[Path]: ...


class InventoryRootParser(Protocol):
    @property
    def source(self) -> object: ...

    @property
    def roots(self) -> tuple[Path, ...] | None: ...

    def default_roots(self) -> list[Path]: ...


READY_LIMIT = 256
PREPARATION_LIMIT = 2
NOTIFICATION_LIMIT = 4096
SCAN_FAILURE_LIMIT = 32
COALESCE_SECONDS = 10.0
# A copy-then-delete move inside one root never loses more than half of it: each
# vanished original left a copy behind.
_LOST_FRACTION_MAX_DENOMINATOR = 2
QUIET_SECONDS = 5.0


@dataclass(frozen=True)
class CapturedSource:
    source: str
    root_path: str
    source_path: str
    signature: SourceSignature


@dataclass(frozen=True)
class SpecialEntry:
    """A non-regular transcript entry cannot establish a new source."""

    source: str
    source_path: str
    error: OSError


@dataclass(frozen=True)
class UnreadableSidecars:
    """A regular transcript remains a source when its sibling observation fails."""

    transcript: CapturedSource
    error: OSError

    @property
    def source(self) -> str:
        return self.transcript.source

    @property
    def source_path(self) -> str:
        return self.transcript.source_path


InventoryRefusal = SpecialEntry | UnreadableSidecars
SourceObservation = CapturedSource | InventoryRefusal


@dataclass(frozen=True)
class InventoryBatch:
    """A bounded, captured unit that can cross into the catalog writer."""

    files: tuple[CapturedSource, ...]
    scope: DiscoveryScope | None = None
    refused: tuple[InventoryRefusal, ...] = ()

    @property
    def has_updates(self) -> bool:
        return bool(self.files or self.refused)


@dataclass(frozen=True)
class InventoryResult:
    source: str
    root_path: str
    started_at: float
    finished_at: float
    discovered_count: int
    failures: tuple[str, ...]
    failure_count: int
    # Discovered paths reached through a symlink. Their resolved identity can
    # repeat another discovered path, so they make the discovered count an
    # unreliable measure of distinct catalog membership.
    aliased_count: int = 0
    scope: DiscoveryScope | None = None
    finalize_scope: bool = False

    @property
    def complete(self) -> bool:
        return self.failure_count == 0


@dataclass(frozen=True)
class InventoryRootScope:
    """Configured root state for coordinator status before any walk is attempted."""

    source: str
    root_path: Path | None
    configuration: str  # default, configured, or disabled
    available: bool


def inventory_root_scopes(parser: InventoryRootParser) -> tuple[InventoryRootScope, ...]:
    """Preserve default, disabled, and configured-missing root distinctions."""
    source = str(getattr(parser.source, "value", parser.source))
    if parser.roots == ():
        return (InventoryRootScope(source, None, "disabled", False),)
    configuration = "default" if parser.roots is None else "configured"
    roots = parser.default_roots() if parser.roots is None else list(parser.roots)
    scopes: list[InventoryRootScope] = []
    for root in roots:
        try:
            available = root.is_dir()
        except OSError:
            # Status remains usable; the subsequent scan records the actual IO
            # failure without erasing prior root membership.
            available = False
        try:
            canonical = root.resolve(strict=False)
        except (OSError, RuntimeError):
            canonical = root.absolute()
            available = False
        scopes.append(InventoryRootScope(source, canonical, configuration, available))
    unique = {scope.root_path: scope for scope in scopes}
    return tuple(unique[path] for path in sorted(unique, key=str))


def begin_inventory_scan(
    catalog: SourceCatalog, source: str, root_path: str, started_at: float
) -> int:
    """Persist scan intent before capture; callers may commit this independently."""
    return catalog.start_scan(source, root_path, started_at)


def unobserved(
    batch: InventoryBatch, present: Mapping[str, PresentSource | tuple[object, ...]]
) -> InventoryBatch:
    """Keep the captured sources whose observation would change the catalog.

    `present` contains the root census entries (or raw observation identities)
    for the batch's root. A source it lacks is new, missing, or catalogued
    under another root, and is kept; the writer's own comparison stays
    authoritative for everything kept.
    """
    return InventoryBatch(
        tuple(item for item in batch.files if not is_observed(item, present)),
        batch.scope,
        batch.refused,
    )


def is_observed(
    item: CapturedSource, present: Mapping[str, PresentSource | tuple[object, ...]]
) -> bool:
    """Whether the root's catalog already holds exactly this observation."""
    known = present.get(item.source_path)
    if known is None:
        return False
    identity = known.identity if isinstance(known, PresentSource) else known
    return identity == observation_identity(item.signature)


def persist_inventory_batch(
    catalog: SourceCatalog,
    batch: InventoryBatch,
    *,
    notification: bool = False,
) -> tuple[str, ...]:
    """Persist one bounded capture batch; return existing paths whose content changed."""
    known = {
        (refusal.source, refusal.source_path)
        for refusal in batch.refused
        if isinstance(refusal, SpecialEntry)
        and catalog.get(refusal.source, refusal.source_path) is not None
    }
    # Only a witnessed regular transcript may establish a source. An unknown
    # special entry stays outside the catalog; an unreadable sibling cannot
    # make a regular transcript disappear from coverage.
    captures = [*batch.files]
    captures.extend(
        refusal.transcript for refusal in batch.refused if isinstance(refusal, UnreadableSidecars)
    )
    observations = [
        (item.source, item.root_path, item.source_path, item.signature) for item in captures
    ]
    if notification:
        observations = catalog.notification_sources(observations)
    changed = catalog.observe_batch(observations) if observations else ()
    admitted = {(source, path) for source, _root, path, _signature in observations}
    present = known | admitted
    for refusal in batch.refused:
        if (refusal.source, refusal.source_path) in present:
            catalog.fail(refusal.source, refusal.source_path, str(refusal.error), present=True)
    return changed


VanishedHandler = Callable[[str, list[str]], Collection[str]]
"""Receives a source and a page of its catalogued paths a complete walk no longer
found; returns the paths to leave present so the next complete walk offers them
again."""


def finish_inventory_scan(
    catalog: SourceCatalog,
    result: InventoryResult,
    *,
    on_vanished: VanishedHandler | None = None,
    confirmed_count: int | None = None,
) -> None:
    """Finalize coverage, marking absence only after a successful complete scan."""
    if result.complete and (result.scope is None or result.finalize_scope):
        mark_vanished_sources(
            catalog, result, on_vanished=on_vanished, confirmed_count=confirmed_count
        )
    if not result.root_path:
        return
    catalog.record_scan(
        result.source,
        result.root_path,
        started_at=result.started_at,
        finished_at=result.finished_at,
        discovered_count=result.discovered_count,
        failures=list(result.failures),
        failure_count=result.failure_count,
        complete=result.complete,
    )


def mark_vanished_sources(
    catalog: SourceCatalog,
    result: InventoryResult,
    *,
    on_vanished: VanishedHandler | None = None,
    confirmed_count: int | None = None,
) -> None:
    """Mark the root's catalogued sources that a complete walk no longer found.

    Every path a complete walk discovers is present in the catalog when the walk
    finishes, so equal counts prove nothing vanished; that is the common case,
    and it costs one read. Otherwise the root's present sources are checked page
    by page, so no walk retains a whole root.

    `on_vanished` sees each page before it is marked and keeps the paths it
    returns present.  A walk that found nothing, or lost more than half of what
    the root held, looks like an unmounted or emptied volume rather than files
    that moved, so its pages are marked without it.
    """
    assert result.complete
    scope = result.scope
    source_wide = scope is not None and scope.source_wide
    root_filter = None if source_wide else result.root_path
    # Each canonical path is emitted once. Matching every present catalog row
    # by path, owner and signature therefore proves membership, unlike comparing
    # discovered cardinality alone. Former roots count too for a source-wide scan.
    if confirmed_count is not None and confirmed_count == catalog.present_count(
        result.source, root_filter
    ):
        return
    present_count = catalog.present_count(result.source, result.root_path)
    if scope is None and result.aliased_count == 0 and present_count == result.discovered_count:
        return
    after_key: str | None = None
    allowed_moves: dict[str, bool] = {}
    while page := catalog.present_scope_page(result.source, root_filter, after_key=after_key):
        vanished_by_root: dict[str, dict[str, str]] = {}
        detached: list[str] = []
        reassigned: list[tuple[str, str]] = []
        for previous_root in {row[2] for row in page}:
            if scope is not None and previous_root not in scope.discovered_counts:
                continue
            if previous_root not in allowed_moves:
                count = (
                    scope.discovered_counts.get(previous_root, 0)
                    if scope is not None
                    else result.discovered_count
                )
                root_result = InventoryResult(
                    result.source,
                    previous_root,
                    result.started_at,
                    result.finished_at,
                    count,
                    (),
                    0,
                )
                allowed_moves[previous_root] = not _looks_unmounted(
                    root_result, catalog.present_count(result.source, previous_root)
                )
        for key, path, previous_root in page:
            owner = scope.owner(Path(path)) if scope is not None else None
            try:
                vanished = _vanished(path, check_resolution=scope is not None and owner is None)
            except NonRegularSourceError as error:
                catalog.fail(result.source, path, str(error), present=True)
                continue
            except OSError:
                # An unreadable path is not proven detached or absent.
                continue
            if vanished:
                vanished_by_root.setdefault(previous_root, {})[path] = key
            elif scope is not None and owner is None:
                detached.append(key)
            elif owner is not None and str(owner) != previous_root:
                reassigned.append((key, str(owner)))
        if reassigned:
            catalog.reassign_roots(reassigned)
        if detached:
            catalog.mark_missing(detached)
        for previous_root, vanished in vanished_by_root.items():
            if on_vanished is not None and allowed_moves.get(previous_root, False):
                for path in on_vanished(result.source, list(vanished)):
                    del vanished[path]
            if vanished:
                catalog.mark_missing(list(vanished.values()))
        after_key = page[-1][0]


def _looks_unmounted(result: InventoryResult, present_count: int) -> bool:
    lost = present_count - result.discovered_count
    return result.discovered_count == 0 or lost * _LOST_FRACTION_MAX_DENOMINATOR > present_count


def _vanished(path: str, *, check_resolution: bool = False) -> bool:
    logical = Path(path)
    try:
        physical = transcript_file(logical)
        if physical_leaf_spelling(physical) != physical:
            return True
        status = physical.lstat()
        linked = S_ISLNK(status.st_mode)
        require_regular_source(physical, physical.stat() if linked else status)
        return (linked or check_resolution) and transcript_identity(logical) != logical
    except FileNotFoundError:
        return True


def iter_inventory_batches(
    parser: InventoryParser,
    root: Path,
    *,
    clock: Callable[[], float],
    chunk_size: int = 128,
    scope: DiscoveryScope | None = None,
    validate: bool = True,
) -> Iterable[InventoryBatch | InventoryResult]:
    """Capture a root without catalog access; retained paths and errors are bounded."""
    if not 1 <= chunk_size <= READY_LIMIT:
        raise ValueError("chunk_size must be between 1 and 256")
    scope = scope or DiscoveryScope.build(parser, roots=(root,))
    source = scope.source
    root = root.resolve()
    started = clock()
    chunk: list[SourceObservation] = []
    discovered_count = 0
    for item in scope.iter_observations(root):
        try:
            observation = capture_source_observation(
                parser, item.path, item.root, item.physical, item.status
            )
            if not isinstance(observation, SpecialEntry):
                # A plain sibling can supersede compressed bytes even when its
                # parent is outside the directory scope behind a file link.
                # Within a listed directory, revalidation reports that sibling.
                physical = item.physical
                if not item.listed and str(physical).endswith(".jsonl.zst"):
                    physical = transcript_file(item.path)
                after = os.stat(str(physical))
                status = item.status
                if (status.st_dev, status.st_ino, status.st_ctime_ns, status.st_size) != (
                    after.st_dev,
                    after.st_ino,
                    after.st_ctime_ns,
                    after.st_size,
                ):
                    raise OSError(f"source changed during capture: {item.path}")
                discovered_count += 1
        except OSError as error:
            scope.fail(root, error)
            continue
        chunk.append(observation)
        if len(chunk) == chunk_size:
            yield _inventory_batch(chunk, scope)
            chunk.clear()
    if chunk:
        yield _inventory_batch(chunk, scope)
    scope.discovered_counts[str(root)] = discovered_count
    if validate:
        scope.revalidate()
    yield InventoryResult(
        source,
        str(root),
        started,
        clock(),
        discovered_count,
        tuple(scope.failures),
        scope.failure_count,
        len(scope.links),
        scope,
        validate,
    )


def inventory_root(
    catalog: SourceCatalog,
    parser: InventoryParser,
    root: Path,
    *,
    clock: Callable[[], float],
    chunk_size: int = 128,
) -> int:
    """Stream one root into the catalog; only a complete walk may mark files missing."""
    raw_source = parser.source
    source = str(getattr(raw_source, "value", raw_source))
    root_path = str(root.resolve(strict=False))
    begin_inventory_scan(catalog, source, root_path, clock())
    present = catalog.root_identities(source, root_path)
    count = 0
    confirmed_count = 0
    for event in iter_inventory_batches(parser, root, clock=clock, chunk_size=chunk_size):
        if isinstance(event, InventoryBatch):
            count += len(event.files)
            filtered = unobserved(event, present)
            confirmed_count += len(event.files) - len(filtered.files)
            if filtered.has_updates:
                persist_inventory_batch(catalog, filtered)
            continue
        finish_inventory_scan(catalog, event, confirmed_count=confirmed_count)
    return count


@dataclass(frozen=True)
class ScheduledSource:
    source: SourceFile
    lane: str
    is_active: bool


AdmissionRefusal = Literal["wal_pressure", "checkpoint", "preparation"]


@dataclass(frozen=True)
class Admission:
    refusal: AdmissionRefusal | None = None

    @property
    def admitted(self) -> bool:
        return self.refusal is None


@dataclass(frozen=True)
class RefusedSource:
    scheduled: ScheduledSource
    reason: AdmissionRefusal


class FairScheduler:
    """Deterministic 4 active : 2 recent : 1 oldest selection."""

    _LANES = ("active", "active", "active", "active", "recent", "recent", "oldest")

    def __init__(self, *, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._sequence = 0
        self.last_next_retry_at: float | None = None
        self.last_has_more_due: bool = False

    def select(
        self,
        catalog: SourceCatalog,
        active_paths: set[str],
        *,
        limit: int = READY_LIMIT,
        max_bytes: int | None = None,
        inactive_alone: bool = False,
        eligible_roots: tuple[tuple[str, str], ...] | None = None,
        requested_paths: tuple[SourcePath, ...] = (),
        active_since_ns: int | None = None,
        excluded_keys: tuple[str, ...] = (),
        can_admit: Callable[[ScheduledSource, RefusedSource | None], Admission] | None = None,
    ) -> list[ScheduledSource]:
        if not 1 <= limit <= READY_LIMIT:
            raise ValueError(f"limit must be between 1 and {READY_LIMIT}")
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if type(catalog).priority_pending is not SourceCatalog.priority_pending:
            active, recent, oldest = catalog.priority_pending(
                active_paths,
                limit=READY_LIMIT,
                eligible_roots=eligible_roots,
                requested_paths=requested_paths,
                active_since_ns=active_since_ns,
                excluded_keys=excluded_keys,
            )
            claimed_by_key: dict[str, SourceFile] = {}
            self.last_next_retry_at = None
        else:
            lanes = catalog.schedule_lanes(
                active_paths,
                limit=READY_LIMIT,
                eligible_roots=eligible_roots,
                requested_paths=requested_paths,
                active_since_ns=active_since_ns,
                excluded_keys=excluded_keys,
            )
            self.last_next_retry_at = lanes.next_retry_at
            active, recent, oldest = lanes.active, lanes.recent, lanes.oldest
            claimed_by_key = lanes.claimed_by_key
        all_due_keys = {item.key for item in (*active, *recent, *oldest)}
        reserved_oldest = oldest[0].key if oldest and not oldest[0].is_active else None
        selected: list[ScheduledSource] = []
        selected_bytes = 0
        used: set[str] = set()
        refused: dict[str, RefusedSource] = {}
        claims: dict[str, SourceFile | None] = {}
        sequence = self._sequence
        budget_reached = False
        for _ in range(limit):
            lane = self._LANES[sequence % len(self._LANES)]
            candidates = active if lane == "active" else recent if lane == "recent" else oldest
            preferred = [
                item for item in candidates if lane == "oldest" or item.key != reserved_oldest
            ]
            fallback = active + recent if lane == "oldest" else active + recent + oldest
            slot_refused = False
            priority: RefusedSource | None = None
            for candidate in preferred + fallback:
                key = candidate.key
                if key in used:
                    continue
                if key not in claims:
                    if key in claimed_by_key:
                        claims[key] = claimed_by_key[key]
                    else:
                        claims[key] = catalog.claimable(candidate)
                claimed = claims[key]
                if claimed is None:
                    used.add(key)
                    continue
                candidate_bytes = claimed.signature.size if claimed.signature is not None else 0
                # A turn that ends here leaves the slot, and so the 4:2:1 order,
                # to the next one.
                if selected and (
                    (max_bytes is not None and selected_bytes + candidate_bytes > max_bytes)
                    or (inactive_alone and not (candidate.is_active and selected[-1].is_active))
                ):
                    budget_reached = True
                    break
                scheduled = ScheduledSource(claimed, lane, is_active=candidate.is_active)
                refusal = refused.get(key)
                if refusal is None and can_admit is not None:
                    decision = can_admit(scheduled, priority)
                    if decision.refusal is not None:
                        refusal = RefusedSource(scheduled, decision.refusal)
                        refused[key] = refusal
                if refusal is not None:
                    slot_refused = True
                    if priority is None:
                        priority = refusal
                    continue
                used.add(key)
                selected.append(scheduled)
                selected_bytes += candidate_bytes
                # Other lanes may borrow a refused slot, but cannot consume its
                # service obligation. Retry it first once capacity returns.
                if not slot_refused:
                    sequence += 1
                break
            else:
                break
            if budget_reached:
                break
        self._sequence = sequence
        self.last_has_more_due = bool(all_due_keys - used) or bool(refused)
        return selected


def _inventory_batch(
    observations: list[SourceObservation], scope: DiscoveryScope
) -> InventoryBatch:
    return InventoryBatch(
        tuple(item for item in observations if isinstance(item, CapturedSource)),
        scope,
        tuple(item for item in observations if not isinstance(item, CapturedSource)),
    )


def capture_source_observation(
    parser: InventoryParser,
    path: Path,
    root: Path,
    physical: Path,
    status: os.stat_result,
) -> SourceObservation:
    """Admit regular transcripts before observing their optional sibling identities."""
    source = str(getattr(parser.source, "value", parser.source))
    try:
        require_regular_source(physical, status)
    except NonRegularSourceError as error:
        return SpecialEntry(source, str(path), error)
    root_str = str(root)
    path_str = str(path)
    try:
        newest, signature = capture_sidecars(parser, path)
    except OSError as error:
        transcript = CapturedSource(source, root_str, path_str, _stat_signature(status))
        return UnreadableSidecars(transcript, error)
    return CapturedSource(
        source,
        root_str,
        path_str,
        SourceSignature(
            dev=status.st_dev,
            inode=status.st_ino,
            ctime_ns=status.st_ctime_ns,
            mtime_ns=status.st_mtime_ns,
            size=status.st_size,
            sidecar_mtime_ns=newest,
            sidecar_signature=signature,
        ),
    )


@dataclass(frozen=True, slots=True)
class _CommitWindow:
    first: float
    latest: float
    fingerprint: object
    immediate: bool


class Coalescer:
    """Injected-clock quiet/max debounce without resetting a source's durable age."""

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        quiet_seconds: float = QUIET_SECONDS,
        max_seconds: float = COALESCE_SECONDS,
    ) -> None:
        if quiet_seconds < 0 or max_seconds < 0:
            raise ValueError("coalescer windows must be non-negative")
        self._clock = clock
        self._quiet_seconds = min(quiet_seconds, QUIET_SECONDS)
        self._max_seconds = min(max_seconds, COALESCE_SECONDS)
        self._marks: dict[str, _CommitWindow] = {}

    @property
    def enabled(self) -> bool:
        return self._quiet_seconds > 0 and self._max_seconds > 0

    @property
    def max_seconds(self) -> float:
        return self._max_seconds

    def configure(self, *, quiet_seconds: float, max_seconds: float) -> None:
        if quiet_seconds < 0 or max_seconds < 0:
            raise ValueError("coalescer windows must be non-negative")
        self._quiet_seconds = min(quiet_seconds, QUIET_SECONDS)
        self._max_seconds = min(max_seconds, COALESCE_SECONDS)
        if not self.enabled:
            self._marks.clear()

    def mark(
        self, source_path: str, *, fingerprint: object = None, immediate: bool = False
    ) -> bool:
        if not self.enabled:
            return True
        if len(self._marks) >= NOTIFICATION_LIMIT and source_path not in self._marks:
            return False
        now = self._clock()
        existing = self._marks.get(source_path)
        if existing is None:
            self._marks[source_path] = _CommitWindow(now, now, fingerprint, immediate)
        elif immediate or fingerprint is None or fingerprint != existing.fingerprint:
            # An active poll can see a second write before the first raw turn.
            # It must not take eligibility away from a resumed session.
            self._marks[source_path] = _CommitWindow(
                existing.first, now, fingerprint, immediate or existing.immediate
            )
        return True

    def _deadline(self, mark: _CommitWindow) -> float:
        if mark.immediate:
            return mark.first
        return min(mark.first + self._max_seconds, mark.latest + self._quiet_seconds)

    def is_held(self, source_path: str) -> bool:
        return source_path in self._marks

    def latest_at(self, source_path: str) -> float | None:
        mark = self._marks.get(source_path)
        return mark.latest if mark is not None else None

    def ready_at(self, source_path: str) -> float | None:
        mark = self._marks.get(source_path)
        if mark is None:
            return None
        return self._deadline(mark)

    def ready(self, source_path: str) -> bool:
        due = self.ready_at(source_path)
        return due is None or self._clock() >= due

    def waiting(self, *, bypass: Collection[str] = ()) -> tuple[str, ...]:
        """Keys currently held back by their quiet/max window.

        Once any non-immediate held key reaches its `max_seconds` deadline, all
        other non-immediate held keys align downwards to become due in the same
        turn (no key waits longer than quiet_seconds or max_seconds). Immediate
        marks and individual `quiet_seconds` expirations do not pull other
        actively writing sessions ahead of their max window.
        """
        now = self._clock()
        has_max_due = any(
            not mark.immediate and now >= mark.first + self._max_seconds
            for key, mark in self._marks.items()
            if key not in bypass
        )
        return tuple(
            key
            for key, mark in self._marks.items()
            if key not in bypass
            and now < self._deadline(mark)
            and not (has_max_due and not mark.immediate)
        )

    def next_ready_at(self, *, bypass: Collection[str] = ()) -> float | None:
        """Earliest monotonic time at which a held key becomes ready, or None."""
        deadlines = [self._deadline(mark) for key, mark in self._marks.items() if key not in bypass]
        return min(deadlines) if deadlines else None

    def flush(self, keys: Iterable[str] | None = None) -> tuple[str, ...]:
        """Release held keys most-recently-written first; return the keys that were held."""
        if keys is None:
            ordered = sorted(self._marks, key=lambda key: self._marks[key].latest, reverse=True)
            self._marks.clear()
            return tuple(ordered)
        present = [key for key in dict.fromkeys(keys) if key in self._marks]
        present.sort(key=lambda key: self._marks[key].latest, reverse=True)
        for key in present:
            self._marks.pop(key)
        return tuple(present)

    def ordered_keys(self, keys: Iterable[str] | None = None) -> tuple[str, ...]:
        """Return held keys ordered most-recently-written first without releasing them."""
        if keys is None:
            return tuple(sorted(self._marks, key=lambda key: self._marks[key].latest, reverse=True))
        present = [key for key in dict.fromkeys(keys) if key in self._marks]
        present.sort(key=lambda key: self._marks[key].latest, reverse=True)
        return tuple(present)

    def consume(self, source_path: str) -> None:
        self._marks.pop(source_path, None)

    def clear(self) -> None:
        self._marks.clear()


def stat_signature(path: Path) -> SourceSignature:
    """Small adapter for notification paths; capture callers handle IO errors."""
    physical = transcript_file(path)
    stat = physical.stat()
    require_regular_source(physical, stat)
    return _stat_signature(stat)


def _stat_signature(stat: os.stat_result) -> SourceSignature:
    return SourceSignature(
        dev=stat.st_dev,
        inode=stat.st_ino,
        ctime_ns=stat.st_ctime_ns,
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
    )


# A present sidecar's path, device, inode, ctime, mtime and size; an absent one's path.
SidecarIdentity = tuple[str, int, int, int, int, int] | tuple[str, None]


def sidecar_identities(paths: Iterable[Path]) -> tuple[SidecarIdentity, ...]:
    """Stat sidecars in the given order, recording the absent ones as absent."""
    identities: list[SidecarIdentity] = []
    stat_fn = os.stat
    for sidecar in paths:
        sidecar_str = str(sidecar)
        try:
            stat = stat_fn(sidecar_str)
        except FileNotFoundError:
            identities.append((sidecar_str, None))
        else:
            require_regular_source(sidecar, stat)
            identities.append(
                (
                    sidecar_str,
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_ctime_ns,
                    stat.st_mtime_ns,
                    stat.st_size,
                )
            )
    return tuple(identities)


def sidecar_digest(identities: Iterable[SidecarIdentity]) -> str:
    digest = hashlib.sha256()
    for identity in identities:
        digest.update(json.dumps(identity).encode())
        digest.update(b"\n")
    return digest.hexdigest()


_EMPTY_SIDECAR_DIGEST = sidecar_digest(())


def capture_sidecars(parser: InventoryParser, path: Path) -> tuple[int, str]:
    """Fingerprint every declared sidecar, including disappearance and replacement."""
    declared = parser.sidecar_paths(path)
    if not declared:
        return 0, _EMPTY_SIDECAR_DIGEST
    identities = sidecar_identities(sorted(declared))
    newest = max((identity[4] for identity in identities if len(identity) == 6), default=0)
    return newest, sidecar_digest(identities)
