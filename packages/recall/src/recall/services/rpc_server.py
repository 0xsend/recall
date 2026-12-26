from __future__ import annotations

import asyncio
import importlib.metadata
import json
import logging
import os
import signal
import socket
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from functools import partial as bind
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb
from pydantic import ValidationError

from recall.core.config import AppConfig, create_private_dir
from recall.core.daemon_status import (
    KeywordSearchState,
    StorageMaintenanceStatus,
    WriteAdmissionStatus,
)
from recall.core.entrypoint import take_startup_outcome
from recall.core.host_text import HostMessage
from recall.core.read_cancellation import ReadCancelled
from recall.core.repair_state import PublicationRole
from recall.core.rpc_params import (
    BashStatsParams,
    CheckIndexesParams,
    DaemonRunParams,
    FollowParams,
    IndexParams,
    ListBySessionParams,
    ListParams,
    LiveBySessionParams,
    LiveMarkParams,
    LiveParams,
    Params,
    ResponsiveReadParams,
    SchedulerParams,
    SearchFilteredParams,
    SearchParams,
    ShowParams,
    SkillStatsParams,
    StatsBashFilteredParams,
    StatsFilteredParams,
    StatsUsageFilteredParams,
    StatusParams,
    StorageParams,
    UsageStatsParams,
)
from recall.core.rpc_types import (
    APP_LOCKED,
    APP_NOT_FOUND,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    KeywordIndexLockedDetails,
    RpcError,
    SearchPhase,
    SearchReleased,
    SearchWaiting,
    config_fingerprint,
    serialize_rpc_value,
)
from recall.core.search_budget import SEARCH_ENRICHMENT_WAIT_SECONDS, SEARCH_IDLE_TIMEOUT_SECONDS
from recall.core.search_filters import normalize_search_filters
from recall.core.socket_path import validate_socket_path
from recall.core.source_path import SourcePath
from recall.core.stats_filters import StatsFilters, normalize_stats_filters
from recall.core.telemetry import (
    Counter,
    Span,
    Stage,
    count,
    measured_async,
)
from recall.core.transcripts import transcript_file
from recall.core.types import (
    SearchMode,
    Source,
    default_session_host,
    parse_search_mode,
    parse_source,
)
from recall.db import FtsRebuildOutOfMemoryError, FtsSettingsRestoreError, RecallLockError
from recall.db.fatal import is_disk_full_error
from recall.db.fts_sidecar import KeywordIndexFailure
from recall.db.lease import DbLease
from recall.db.maintenance import IndexDivergenceReport
from recall.db.read_snapshot import read_snapshot_on
from recall.db.source_files import CatalogCursor, SourceCatalog, SourceProgress, source_key
from recall.db.source_keywords import KeywordMembership, PendingKeywords, SourceSelection
from recall.read_budget import (
    RESPONSIVE_READ_METHODS,
    SERVER_READ_BUDGET,
    ReadBudget,
)
from recall.services.connection_owner import ConnectionOwner, ReadToken
from recall.services.connection_owner import ReadAbandoned as _ReadAbandoned
from recall.services.live import FreshReadResult
from recall.services.live_events import SessionIndexedNotifier
from recall.services.migration_backup import UnqualifiedMigrationBackupError
from recall.services.owned_jobs import DaemonJobs, JobLane, ObservedFailure, WorkNotAdmitted
from recall.services.reconciler import Admission, RefusedSource
from recall.services.repair_progress import NO_PROGRESS, ProgressPublisher, RepairProgress
from recall.services.run_completion import (
    Cancelled,
    CompletionRequest,
    Failed,
    RunAttempt,
    RunScope,
)
from recall.services.search_request import SearchRequest, search_request
from recall.services.session_ids import UnknownSessionError
from recall.services.snapshot_cohorts import SnapshotCapacityError, SnapshotCohorts
from recall.services.source_view import CatalogSnapshot, InventoryLook, SourceViews

logger = logging.getLogger("recall.rpc_server")

_serialize = serialize_rpc_value
_READ_WORKERS = 8
_QUERY_MODEL_WORKERS = 1
_WRITER_WORKERS = 4
_READ_REQUEST_TIMEOUT = 30.0
# Leave time to send a busy reply before the client's socket deadline.
_PAUSE_WRITER_WAIT_SECONDS = SEARCH_IDLE_TIMEOUT_SECONDS - 1.0
_SEARCH_ENRICHMENT_WAIT_SECONDS = SEARCH_ENRICHMENT_WAIT_SECONDS
# Delay from embed-loop start to its first background cycle.
_SEMANTIC_AUDIT_INTERVAL_SECONDS = 12.0
_EMBED_FIRST_WAIT_SECONDS = 10.0
_MAX_CONNECTIONS = 64
# Contended populated snapshot workers measured up to 0.73 s. Reserve their
# completion and caller-local copying; raw work continues after this wait.
_FINAL_SNAPSHOT_RESERVE_SECONDS = 0.85
_ROSTER_CATCH_UP_SECONDS = 0.25
_ACTIVITY_HINT_LIMIT = 4096
# The complete walk is how old-mtime imports are discovered, so its rescan period
# stays inside the 45 s discovery floor (BRIEF) whatever `daemon.interval` says.
_INVENTORY_RESCAN_SECONDS_MAX = 30
# Directory events ask for a look at once; a burst of them shares one.
_INVENTORY_WAKE_SPACING_SECONDS = 1.0
# A source whose every change is explained by its view is still walked in full
# this often, so a fact the view got wrong cannot outlive the hour.
_INVENTORY_WALK_SECONDS = 3600.0
# How often active transcripts are looked at. An event is observed only after its
# debounce, so this look decides how soon an append to a live session is found.
_ACTIVE_OBSERVATION_SECONDS = 1.0
_ACTIVE_PAGE_CACHE_MAX_AGE_SECONDS = 60.0
# Bounded flush budgets when a reader or graceful shutdown commits coalesced updates.
_COALESCE_READER_FLUSH_SECONDS = 1.0
_COALESCE_SHUTDOWN_FLUSH_SECONDS = 5.0
# With nothing due, only an edge or a retry deadline needs a scheduling turn.
_RAW_IDLE_RESCAN_SECONDS = 300.0
# How soon a turn that left due work unserved, or could not look, is tried again.
_RAW_RETRY_SECONDS = 5.0
# How often a retry deadline is compared with the wall clock. Timers stop while
# the host sleeps and do not follow a clock step; the deadline does both.
_RAW_CLOCK_CHECK_SECONDS = 5.0
# How soon a pause file removed by hand, without `daemon resume`, is noticed.
_PAUSED_RECHECK_SECONDS = 5.0
# Every writer turn that can grow the WAL asks for a size check; this one covers
# growth no turn announced.
_CHECKPOINT_RECHECK_SECONDS = 30.0
_WAL_BLOCK_ALL_BYTES = 192 * 1024 * 1024
_RAW_PREPARATION_BYTES = 512 * 1024 * 1024
_RAW_ACTIVE_PROTECTED_BYTES = 128 * 1024 * 1024
_RAW_MIN_RESERVATION_BYTES = 8 * 1024 * 1024
_RAW_CAPTURE_MULTIPLIER = 4
# Bounded batch for one raw scheduling turn: one catalog scan selects up to this
# many due sources and source bytes; each source still prepares and commits in
# its own transaction while releasing the writer and waking readers between them.
_RAW_TURN_MAX_SOURCES = 32
_RAW_TURN_MAX_BYTES = 256 * 1024 * 1024
# How long a requested path waits on a scheduler that serves nobody at all
# before the request gives up and says so. Reset by every served turn, so a
# large backlog is patience rather than a stall.
_REQUESTED_SERVICE_STALL_SECONDS = 120.0
# The window the reported reconciliation drain rate covers, and the ring that
# holds its samples: a drain faster than this many sources a minute reports the
# ring's size rather than its true rate.
_DRAIN_RATE_WINDOW_SECONDS = 60.0
_DRAIN_RATE_SAMPLES = 1024
# How long one source may be served without the request saying so. A client's
# idle timeout bounds silence between frames, and one 300 MiB transcript takes
# longer to serve than a pass's per-file frames admit.
_PROGRESS_KEEPALIVE_SECONDS = 20.0
_BOUNDED_READ_METHODS = frozenset(
    {
        "recall.search",
        "recall.search_filtered",
        "recall.list",
        "recall.list_by_session",
        "recall.show",
        "recall.stats",
        "recall.stats_filtered",
        "recall.stats_tools",
        "recall.stats_tools_filtered",
        "recall.stats_bash",
        "recall.stats_bash_filtered",
        "recall.stats_tokens",
        "recall.stats_tokens_filtered",
        "recall.stats_usage",
        "recall.stats_usage_filtered",
        "recall.stats_skills",
        "recall.daemon_status",
        "recall.check_indexes",
        "recall.live_sessions",
        "recall.live",
        "recall.live_by_session",
    }
)
# Long writes: no deadline of their own, but a departed client still ends them.
_WATCHED_WRITE_METHODS = frozenset({"recall.index", "recall.daemon_run"})
_STREAMING_METHODS = _WATCHED_WRITE_METHODS | {"recall.show_follow"}
_CONTEXT_ENV_VARS = (
    "RECALL_CONTEXT_MODE",
    "RECALL_CONTEXT_FALLBACK",
    "RECALL_CONTEXT_MODEL",
    "RECALL_CONTEXT_CONCURRENCY",
)
_RECOVERABLE_SEARCH_MARKERS = (
    "FTS indexes",
    "Current transaction is aborted",
    "please ROLLBACK",
)

MethodHandler = Callable[[dict[str, Any], "ClientConnection | None"], Awaitable[Any]]

if TYPE_CHECKING:
    from recall.core.daemon_status import ReconciliationStatus
    from recall.db.fts_sidecar_stage import Publication
    from recall.db.source_files import HeldTranscript, RootScan, SourceFile
    from recall.parsers import SessionParser
    from recall.parsers.discovery import DiscoveryScope
    from recall.services.coordinator import (
        GenerationReceipt,
        IndexRequestScope,
        PreparedRawCycle,
        PreparedRawSource,
        RawCommitResult,
        RawIndexRequest,
        SettledGeneration,
        UnsettledGeneration,
    )
    from recall.services.daemon import FtsSidecarSyncOutcome
    from recall.services.embed_phase import EmbedPhaseState, PendingEmbeds, PreparedEmbedCycle
    from recall.services.index_migration import IndexMigrationStatus
    from recall.services.indexer import IndexSummary, SessionContextStats
    from recall.services.live import LiveCoverage, LivePage
    from recall.services.reconciler import ScheduledSource
    from recall.services.source_view import Explained
    from recall.services.usage_harvest import HarvestResult
    from recall.services.watcher import LiveWatchRuntime


def _departure_ends_write(method: str, params: dict[str, Any]) -> bool:
    """Whether a departed client's write may be cancelled (`REQ-RPC-018`).

    An incremental pass loses nothing: it commits per session and
    reconciliation owns whatever it had not reached. Work nothing else will
    redo is a different matter -- `--recreate` cancelled after its reset leaves
    an emptied database with no run recorded, a cancelled `--full` leaves the
    batches it never captured un-observed, and a cancelled context recompute
    abandons its snapshot -- so those finish even when nobody is listening.
    """
    if method != "recall.index":
        return True
    return not any(bool(params.get(name)) for name in ("recreate", "full", "recompute_context"))


def _is_recoverable_search_error(err: BaseException) -> bool:
    if isinstance(err, FtsSettingsRestoreError):
        return True
    err_msg = str(err)
    return any(marker in err_msg for marker in _RECOVERABLE_SEARCH_MARKERS)


def _is_search_fts_missing(err: BaseException) -> bool:
    return "FTS indexes" in str(err)


def _search_needs_shared_conn_recovery(err: BaseException) -> bool:
    if isinstance(err, FtsSettingsRestoreError):
        return True
    err_msg = str(err)
    return "Current transaction is aborted" in err_msg or "please ROLLBACK" in err_msg


def _optional_text(failure: KeywordIndexFailure | None) -> str | None:
    return None if failure is None else str(failure)


def _is_oom_error(err: BaseException) -> bool:
    if isinstance(err, FtsRebuildOutOfMemoryError):
        return True
    if isinstance(err, duckdb.OutOfMemoryException):
        return True
    return str(err).startswith("Out of Memory Error")


def _startup_verification_reason(probe: IndexDivergenceReport | None) -> str | None:
    """Summarize why an inconclusive non-diverged startup probe could not clear verification."""
    if probe is None or probe.diverged or probe.coverage_verified:
        return None
    if not probe.complete:
        return "startup probe did not complete within budget"
    if probe.samples_unverifiable > 0:
        return f"startup probe left {probe.samples_unverifiable} sampled key(s) unverifiable"
    return "startup probe could not certify all indexes"


def _resolve_probe_sample(value: object) -> int:
    from recall.db.maintenance import PROBE_SAMPLE_DEFAULT, PROBE_SAMPLE_MAX

    if value is None:
        return PROBE_SAMPLE_DEFAULT
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("sample must be an integer")
    if not 1 <= value <= PROBE_SAMPLE_MAX:
        raise ValueError(f"sample must be between 1 and {PROBE_SAMPLE_MAX}")
    return value


def _is_shared_conn_failure(err: BaseException) -> bool:
    """Return True only when recovery should reset the shared DuckDB handle.

    Watch indexing handles many path-local parser failures. Those failures must
    be recorded and skipped without requeueing the rest of the ready batch.
    """
    if _is_oom_error(err):
        return True
    if isinstance(err, FtsRebuildOutOfMemoryError):
        return True
    if isinstance(err, duckdb.TransactionException):
        return True
    if isinstance(err, duckdb.ConnectionException):
        return True
    msg = str(err)
    if "Current transaction is aborted" in msg:
        return True
    return "please ROLLBACK" in msg


@dataclass
class KeywordRetryGate:
    """When the daemon next tries the keyword index after a failed attempt.

    Daemon state only: a due time, the backoff step and the last failure, never
    keyword rows. One gate paces publication: while a deferral's retry is not
    due, turns write intents without trying the lock and keyword repair does
    not run, so a held lock costs one bounded attempt per backoff step
    (REQ-FTS-SIDECAR-018). Another paces the read probe after a keyword read
    met a lock.
    """

    clock: Callable[[], float] = time.monotonic
    due_at: float = 0.0
    step_seconds: float = 0.0
    error: KeywordIndexFailure | None = None

    @property
    def is_due(self) -> bool:
        return self.error is None or self.clock() >= self.due_at

    def record(
        self,
        outcome: Literal["published", "deferred", "skipped", "nothing"],
        error: KeywordIndexFailure | None,
        *,
        ceiling_seconds: float,
    ) -> None:
        match outcome:
            case "deferred":
                assert error is not None
                self.fail(error, ceiling_seconds=ceiling_seconds)
            case "published":
                self.clear()
            case "skipped" | "nothing":
                pass

    def fail(self, error: KeywordIndexFailure, *, ceiling_seconds: float) -> None:
        first_step = self.error is None
        self.step_seconds = 1.0 if first_step else min(self.step_seconds * 2, ceiling_seconds)
        self.error = error
        self.due_at = self.clock() + self.step_seconds

    def clear(self) -> None:
        self.error = None
        self.step_seconds = 0.0
        self.due_at = 0.0


@dataclass(frozen=True)
class _RawReservation:
    bytes: int
    historical: bool

    @classmethod
    def for_source(cls, source: SourceFile, *, historical: bool) -> _RawReservation:
        assert source.signature is not None
        # A compressed file's physical size cannot bound its normalized rows.
        # Reserve the decoded ceiling before it enters either preparation slot.
        from recall.core.transcripts import MAX_COMPRESSED_CAPTURE_BYTES

        size = source.signature.size
        if source.source == "codex":
            try:
                compressed = transcript_file(Path(source.source_path)).suffix == ".zst"
            except OSError:
                # Preparation owns reporting an unreadable source; admission
                # conservatively reserves its largest supported capture.
                compressed = True
            if compressed:
                size = MAX_COMPRESSED_CAPTURE_BYTES
        return cls(
            max(_RAW_MIN_RESERVATION_BYTES, size * _RAW_CAPTURE_MULTIPLIER),
            historical,
        )

    @property
    def oversized(self) -> bool:
        limit = _RAW_PREPARATION_BYTES - (_RAW_ACTIVE_PROTECTED_BYTES if self.historical else 0)
        return self.bytes > limit


@dataclass(frozen=True)
class _LiveProbe:
    page: LivePage

    def __deepcopy__(self, _memo: dict[int, Any]) -> _LiveProbe:
        return self


@dataclass(frozen=True)
class _LiveResponse(Mapping[str, Any]):
    page: LivePage
    coverage: LiveCoverage
    watching: bool
    encoded: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "encoded", json.dumps(_serialize(self), separators=(",", ":")).encode("utf-8")
        )

    def __getitem__(self, key: str) -> Any:
        match key:
            case "schema_version":
                return 2
            case "watching":
                return self.watching
            case "sessions":
                return self.page.sessions
            case "next_cursor":
                return self.page.next_cursor
            case "coverage":
                return self.coverage
            case _:
                raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(("schema_version", "watching", "sessions", "next_cursor", "coverage"))

    def __len__(self) -> int:
        return 5

    def __deepcopy__(self, _memo: dict[int, Any]) -> _LiveResponse:
        # The page, coverage and every nested value are frozen dataclasses,
        # tuples or scalars. Both the view and its wire bytes are immutable.
        return self


@dataclass
class _RawTurnContext:
    """Turn-scoped state shared across per-session commits of one raw turn."""

    attempt: RunAttempt
    migrating: bool
    migration_gen: int
    sidecar_session: Any | None
    retire_immediately: bool = False


def _is_gone(path: str) -> bool:
    """Whether a transcript no longer exists; one that cannot be reached may still."""
    try:
        transcript_file(Path(path)).stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


@dataclass(frozen=True, slots=True)
class _SaveSelection:
    """What a read does with the sessions that have a recent write."""

    to_save: list[SourcePath]
    # Sessions the catalog has stored before.
    stored: frozenset[SourcePath]
    # Sessions the read must not count as waiting.
    uncounted: frozenset[SourcePath] = frozenset()


@dataclass(frozen=True, slots=True)
class _ClaimedWrite:
    """A recent write that a raw turn has taken over from the pending ones."""

    path: SourcePath
    captured: bool
    observed_at: float | None


class _DatabaseReplaced(RpcError):
    """A captured snapshot belongs to a database epoch that is no longer current."""


@dataclass(frozen=True)
class _DatabaseClaim:
    writer: bool
    scan: bool
    ready: asyncio.Future[None]


class _DatabaseAdmission:
    """Grant writer and scan capacity together, without partial reservations.

    FIFO among runnable claims lets a scan pass a writer waiting on a
    checkpoint, and a raw writer pass enrichment waiting on a scan. All state
    changes happen on the event loop, so granting both resources is atomic.
    """

    def __init__(self) -> None:
        self._waiting: deque[_DatabaseClaim] = deque()
        self._writer = False
        self._scan = False

    async def acquire(self, *, writer: bool, scan: bool) -> _DatabaseClaim:
        assert writer or scan
        claim = _DatabaseClaim(writer, scan, asyncio.get_running_loop().create_future())
        self._waiting.append(claim)
        self._wake()
        try:
            await claim.ready
        except BaseException:
            if claim.ready.cancelled():
                self._waiting.remove(claim)
                self._wake()
            else:
                self.release(claim)
            raise
        return claim

    def release(self, claim: _DatabaseClaim) -> None:
        assert claim.ready.done() and not claim.ready.cancelled()
        if claim.writer:
            assert self._writer
            self._writer = False
        if claim.scan:
            assert self._scan
            self._scan = False
        self._wake()

    def _wake(self) -> None:
        for claim in tuple(self._waiting):
            if claim.ready.cancelled():
                continue
            if (claim.writer and self._writer) or (claim.scan and self._scan):
                continue
            self._waiting.remove(claim)
            self._writer |= claim.writer
            self._scan |= claim.scan
            claim.ready.set_result(None)


class _WriterLock:
    """Serialize writers and invalidate empty enrichment observations by default.

    Inventory, source/active observation, raw scheduling, keyword repair,
    usage harvest, and embed snapshots may opt out: they preserve embedding
    inputs. Inventory move supersession invalidates explicitly before changing
    embedding companions.
    Direct lock users and unclassified operations always invalidate, including
    failed turns that may have committed some statements before raising.
    """

    def __init__(self, admission: _DatabaseAdmission) -> None:
        self._admission = admission
        self._claim: _DatabaseClaim | None = None
        self.enrichment_generation = object()

    async def acquire(
        self, *, affects_enrichment: bool = True, scan: bool = False
    ) -> Literal[True]:
        claim = await self._admission.acquire(writer=True, scan=scan)
        assert self._claim is None
        self._claim = claim
        if affects_enrichment:
            self.invalidate_enrichment()
        return True

    def locked(self) -> bool:
        return self._claim is not None

    def release(self) -> None:
        assert self._claim is not None
        claim, self._claim = self._claim, None
        self._admission.release(claim)

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, *exc: object) -> None:
        self.release()

    def invalidate_enrichment(self) -> None:
        assert self.locked(), "enrichment changes belong to the writer turn"
        self.enrichment_generation = object()


@dataclass(frozen=True)
class EmbedBatchResult:
    """Rows one enrichment batch committed, or -1 when it failed or deferred.

    `remaining` is the eligible backlog read in the commit's writer turn, with
    the same frozen eligibility as `drained`; None when no commit ran.
    """

    drained: int
    remaining: PendingEmbeds | None = None
    repaired: int = 0

    def __post_init__(self) -> None:
        assert self.drained >= -1
        assert self.drained <= 0 or self.remaining is not None, "drained rows come from a commit"


@dataclass(frozen=True)
class EmbedStep:
    """What the embed loop does after a batch.

    `draining` holds exactly when the batch committed rows and left an eligible
    session outside cooldown. Only then does the loop re-arm at once, and only
    then is background enrichment not idle (REQ-RPC-020).
    """

    interval: float
    draining: bool


def next_embed_step(drained: int, remaining: PendingEmbeds | None, config: AppConfig) -> EmbedStep:
    """The embed loop's wait after a cycle that drained `drained` rows.

    It re-arms at once only while the commit left eligible work: after a full
    drain the next cycle can find nothing, and its outcome would replace
    `drained` as the last one within milliseconds of the batch.
    """
    draining = drained > 0 and remaining is not None and bool(remaining.session_ids)
    if drained < 0:
        return EmbedStep(interval=config.daemon.embed_backoff, draining=False)
    if draining:
        return EmbedStep(interval=0.01, draining=True)
    return EmbedStep(interval=config.daemon.embed_interval, draining=False)


def _issued_catalog_cursor(conn: Any, value: object) -> CatalogCursor | None:
    """Only an absent cursor starts the source page from the beginning."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise RpcError(code=INVALID_PARAMS, message="source page cursor must be a string")
    try:
        return SourceCatalog(conn, clock=time.time).issued_cursor(value)
    except ValueError as err:
        raise RpcError(code=INVALID_PARAMS, message=str(err)) from err


def _bind_owner_only_socket(path: Path) -> socket.socket:
    """Bind a Unix socket at *path* that only the owning user can connect to.

    The mode is set between bind() and listen(): a peer cannot connect to a
    socket that is not listening yet, so no connection lands before the mode
    is owner-only, whatever the umask or the directory's mode.
    """
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(str(path))
        os.chmod(path, 0o600)
    except BaseException:
        sock.close()
        raise
    return sock


def _package_version() -> str | None:
    try:
        return importlib.metadata.version("recall")
    except importlib.metadata.PackageNotFoundError:
        return None


_CONFIG_STAT_SETTLE_NS = 2_000_000_000


def _read_config_bytes(path_str: str) -> bytes | None:
    try:
        with open(path_str, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _runtime_config_facts(path_str: str) -> tuple[tuple[object, ...], bool]:
    """Return (facts, settled) for the runtime config file and env overrides.

    When ``settled`` is True, the file's timestamps are older than the
    coarse-clock settle window, so equal ``facts`` proves the file content has
    not changed. When ``settled`` is False (written within the settle window or
    stamped in the future), the caller compares raw bytes so an in-place
    same-size edit within the same clock tick is still seen immediately.
    """
    try:
        status = os.stat(path_str)
    except FileNotFoundError:
        file_facts: tuple[int, int, int, int, int] | None = None
        settled = True
    else:
        file_facts = (
            status.st_dev,
            status.st_ino,
            status.st_mtime_ns,
            status.st_ctime_ns,
            status.st_size,
        )
        latest_ns = (
            status.st_mtime_ns if status.st_mtime_ns >= status.st_ctime_ns else status.st_ctime_ns
        )
        settled = (time.time_ns() - latest_ns) >= _CONFIG_STAT_SETTLE_NS
    env = os.environ
    facts: tuple[object, ...] = (
        path_str,
        file_facts,
        env.get("RECALL_CONFIG_PATH"),
        env.get("RECALL_CONTEXT_MODE"),
        env.get("RECALL_CONTEXT_FALLBACK"),
        env.get("RECALL_CONTEXT_MODEL"),
        env.get("RECALL_CONTEXT_CONCURRENCY"),
    )
    return facts, settled


def _config_with_context_mode(config: AppConfig, mode_value: object | None) -> AppConfig:
    if mode_value is None:
        return config
    context = config.embedding.context
    # Carry every ContextConfig field forward and override only `mode`. Using asdict
    # keeps this future-proof: any new field on ContextConfig (e.g. base_url, timeout)
    # flows through an RPC override without needing to touch this site.
    values = asdict(context)
    values["mode"] = str(mode_value)
    override = type(context).from_values(values)
    return replace(config, embedding=replace(config.embedding, context=override))


class ClientDisconnected(Exception):
    """The peer is gone; a producer writing for it should stop."""


class CycleInterrupted(Exception):
    """A shutdown signal stopped an owned one-cycle run before it finished."""


class StartupInterrupted(Exception):
    """A shutdown request interrupted context prerequisite checking."""

    def __init__(self, term_signal: signal.Signals | None) -> None:
        super().__init__("startup interrupted during context prerequisite checking")
        self.term_signal = term_signal


class CyclePhase(StrEnum):
    """How far an owned one-cycle run got."""

    OWNERSHIP = "ownership"
    STARTUP = "startup"
    CYCLE = "cycle"


class CycleFailed(Exception):
    """An owned one-cycle run failed; `error` is what a served request would answer.

    `phase` is where it failed: before `CyclePhase.CYCLE` no cycle work began.
    Recovery refusal remains a separate control outcome rather than becoming
    an ordinary failed cycle.
    """

    def __init__(self, error: RpcError, phase: CyclePhase) -> None:
        super().__init__(error.message)
        self.error = error
        self.phase = phase


def _request_error(err: Exception) -> tuple[RpcError, bool]:
    """The error a failed request answers with, and whether the failure was unexpected.

    Refusals (`RpcError`, invalid input, a held lock) are answers. Anything else
    may be a fatal database failure, which the caller hands to the fatal funnel.
    """
    from recall.services.context_backends import ContextBackendUnavailableError

    if isinstance(err, RpcError):
        return err, False
    if isinstance(err, (ContextBackendUnavailableError, UnqualifiedMigrationBackupError)):
        return RpcError(code=INTERNAL_ERROR, message=str(err)), False
    if isinstance(err, ValueError):
        from recall.core.host_text import HostMessageError

        return RpcError(
            code=INVALID_PARAMS,
            message=str(err),
            host_message=err.host_message if isinstance(err, HostMessageError) else None,
        ), False
    if isinstance(err, RecallLockError):
        return RpcError(code=APP_LOCKED, message=str(err)), False
    return RpcError(code=INTERNAL_ERROR, message=str(err)), True


class _PeerStreamReader(asyncio.StreamReader):
    """Expose transport departure without consuming pipelined request bytes."""

    def __init__(self) -> None:
        super().__init__()
        self.input_closed = asyncio.Event()
        self.disconnected = asyncio.Event()

    def feed_eof(self) -> None:
        super().feed_eof()
        # Half-close ends producers, but the peer can still receive replies
        # to ordinary requests already sent, including buffered frames.
        self.input_closed.set()

    def set_exception(self, exc: Exception) -> None:
        super().set_exception(exc)
        self.input_closed.set()
        self.disconnected.set()


class _PeerStreamProtocol(asyncio.StreamReaderProtocol):
    def __init__(self, reader: _PeerStreamReader, connected: Callable[..., Any]) -> None:
        super().__init__(reader, connected)
        self._peer_reader = reader

    def connection_lost(self, exc: Exception | None) -> None:
        self._peer_reader.disconnected.set()
        super().connection_lost(exc)


class ClientConnection:
    def __init__(self, writer: asyncio.StreamWriter) -> None:
        self._writer = writer

    async def send_notification(self, method: str, params: dict[str, Any]) -> None:
        """Emit one notification frame, or raise `ClientDisconnected`.

        Checked before the write as well as after, because a transport already
        closing accepts `write` silently and only fails at `drain` — or not at
        all, which would let a stream run its whole deadline for nobody.
        """
        if self._writer.is_closing():
            raise ClientDisconnected(method)
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params, "id": None}
        line = json.dumps(msg, separators=(",", ":")) + "\n"
        try:
            self._writer.write(line.encode("utf-8"))
            await self._writer.drain()
        except (ConnectionError, BrokenPipeError) as err:
            raise ClientDisconnected(method) from err

    async def send_progress(self, processed: int, total: int, status: str, **extra: Any) -> None:
        """Report progress, tolerating a client that stopped watching.

        Unlike a stream, progress is advisory: a departed client ends only the
        writes watch mode can resume, and the rest run on with nobody to report
        to (`REQ-RPC-018`).
        """
        params: dict[str, Any] = {
            "processed": processed,
            "total": total,
            "status": status,
        }
        params.update(extra)
        with suppress(ClientDisconnected):
            await self.send_notification("progress", params)


# How long `show --follow` streams before closing itself, when the caller
# names no deadline of its own.
DEFAULT_FOLLOW_TIMEOUT = 60.0


@dataclass(frozen=True)
class _FreshTarget:
    source: str
    source_path: str
    database_epoch: int
    generation: int
    serviced_seq: int


@dataclass(frozen=True)
class _ObservedSource:
    progress: SourceProgress
    keywords: KeywordMembership
    needs_raw_service: bool


@dataclass
class _ReceiptWindow:
    database_epoch: int
    settled: SettledGeneration | None = None
    unsettled: UnsettledGeneration | None = None

    def record(self, receipt: GenerationReceipt) -> None:
        from recall.services.coordinator import SettledGeneration

        if isinstance(receipt, SettledGeneration):
            if self.settled is None or receipt.generation >= self.settled.generation:
                self.settled = receipt
        elif receipt.generation is not None and (
            self.unsettled is None
            or self.unsettled.generation is None
            or receipt.generation >= self.unsettled.generation
        ):
            self.unsettled = receipt

    def covering(self, generation: int) -> GenerationReceipt | None:
        if self.settled is not None and self.settled.generation >= generation:
            return self.settled
        if (
            self.unsettled is not None
            and self.unsettled.generation is not None
            and self.unsettled.generation >= generation
        ):
            return self.unsettled
        return None


class NoParserForPath(ValueError):
    """No registered parser claims this transcript.

    A `ValueError` subclass so the RPC layer keeps mapping it to a validation
    error, but a distinct type so `--fresh` can skip exactly this and nothing
    else. A bare `except ValueError` there also swallowed a bad
    `[embedding.context]` (`AppConfig.load`), a `pydantic.ValidationError` from
    a torn last line, and the FTS sidecar's own `ValueError`s — every one of
    which then read as "that path has no parser".
    """


# The two conditions that refuse reconciliation work. They are distinct
# situations for the operator -- one is a state they chose and must undo, the
# other is transient and clears itself -- so they never share a message.
SHUTTING_DOWN_MESSAGE = "the daemon is shutting down; retry once it has restarted"


class IndexTurns:
    """In-flight operator index requests, so background enrichment can yield.

    The embed loop re-arms 0.01s after a draining cycle (`REQ-ADAPT-008`), and
    an index request takes the enrichment lock once per session it enriches.
    Without this counter the drain wins the lock back between every one of
    them and the request pays a whole embed cycle per changed session
    (`REQ-ADAPT-017`). A request counts from the moment it starts
    waiting for its turn, not from the moment it gets one, so a queued request
    is not made to wait out cycles the drain started meanwhile.
    """

    def __init__(self) -> None:
        self._in_flight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def enter(self) -> None:
        self._in_flight += 1
        self._idle.clear()

    def leave(self) -> None:
        assert self._in_flight > 0, "index turn left without being entered"
        self._in_flight -= 1
        if self._in_flight == 0:
            self._idle.set()

    async def wait_idle(self, timeout: float) -> bool:
        """Wait out the in-flight requests, returning whether they all finished."""
        assert timeout > 0, "index turn wait needs a positive bound"
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout)
        except TimeoutError:
            return False
        return True

    def turn(self, lock: asyncio.Lock) -> IndexTurn:
        return IndexTurn(self, lock)


class IndexTurn:
    """One operator index request: counted while queued, serialised while served.

    Written as a context-manager object rather than an `@asynccontextmanager`
    generator because the generator form reassigns `__traceback__` on an
    exception passing through it, and `RpcError` is a frozen dataclass that
    refuses the assignment -- every paused-reconciliation refusal raised inside
    the turn would surface as `FrozenInstanceError`.
    """

    def __init__(self, turns: IndexTurns, lock: asyncio.Lock) -> None:
        self._turns = turns
        self._lock = lock

    async def __aenter__(self) -> None:
        self._turns.enter()
        try:
            await self._lock.acquire()
        except BaseException:
            self._turns.leave()
            raise

    async def __aexit__(self, *_exc_info: object) -> None:
        self._lock.release()
        self._turns.leave()


class RpcServer:
    """JSON-RPC 2.0 server over Unix domain socket.

    Threading model
    ===============
    The daemon process is the single owner of all DuckDB and embedding
    model access.  No CLI process opens DB connections.

    The private connection owner opens one parent DuckDB connection at startup.
    The owner gives read jobs independent cursors from this parent.
    Cursors share the parent connection's configuration, eliminating
    DuckDB's "different configuration" error between read-only and
    read-write connections.  Multiple concurrent read cursors are
    served in parallel (REQ-RPC-012).

    *Write* RPCs (index, embed) run in the executor under
    ``_write_lock``, which serialises writes.  Because writes run in
    the executor, they do not block the event loop — reads and
    progress streaming continue during long writes.

    The embedding backend is lazy-loaded on the first vector/hybrid
    search (REQ-RPC-009) with double-checked locking.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self._config = config or AppConfig.load()
        self._daemon_version = _package_version()
        self._methods: dict[str, MethodHandler] = {}
        self._database_admission = _DatabaseAdmission()
        self._write_lock = _WriterLock(self._database_admission)
        self._raw_slots = asyncio.Semaphore(2)
        self._raw_turn_lock = asyncio.Lock()
        self._raw_claims: dict[str, _RawReservation] = {}
        self._raw_batch_claims: dict[str, SourcePath] = {}
        self._raw_turn_contexts: dict[RunScope, _RawTurnContext] = {}
        self._migration_generation = 0
        self._raw_reserved_bytes = 0
        self._raw_historical_reserved_bytes = 0
        self._raw_oversized_reserved_bytes = 0
        self._raw_turns_served = 0
        self._raw_served_at: deque[float] = deque(maxlen=_DRAIN_RATE_SAMPLES)
        self._raw_wakeup = asyncio.Event()
        self._schedule_wakeup = asyncio.Event()
        self._empty_raw_schedule: (
            tuple[
                int,
                int,
                tuple[tuple[str, str], ...],
                tuple[SourcePath, ...],
                frozenset[str],
                float,
                float | None,
            ]
            | None
        ) = None
        self._active_page_cache: (
            tuple[int, int, tuple[tuple[str, str], ...], float, float, tuple[HeldTranscript, ...]]
            | None
        ) = None
        self._migration_check_needed = False
        self._pause_generation = object()
        self._inventory_wakeup = asyncio.Event()
        self._watch_wakeup = asyncio.Event()
        # When the raw scheduler rescans without being woken (monotonic), and when
        # the earliest source it could serve comes due (wall clock).
        self._raw_rescan_at = 0.0
        self._raw_retry_at: float | None = None
        self._enrichment_lock = asyncio.Lock()
        self._status_count_lock = asyncio.Lock()
        self._shutdown_event = asyncio.Event()
        self._jobs = DaemonJobs(
            self._remember_fatal_failure,
            self._shutdown_event.set,
            self._hold_recovery_diagnostics,
            verification=self._publish_verification,
            completion_guard=self._require_run_completion,
        )
        self._snapshot_cohorts = SnapshotCohorts(
            jobs=self._jobs,
            max_waiters=_MAX_CONNECTIONS,
            max_draining=_READ_WORKERS,
            on_error=lambda err: self._stop_on_fatal_db(err, "snapshot cohort"),
        )
        self._background_enrichment_idle = asyncio.Event()
        self._background_enrichment_idle.set()
        self._index_request_lock = asyncio.Lock()
        self._index_turns = IndexTurns()
        self._announced_index_yield = False
        from recall.services.reconciler import Coalescer, FairScheduler

        self._raw_scheduler = FairScheduler(clock=time.time)
        self._commit_coalescer = Coalescer(clock=time.monotonic)
        self._commit_coalesced_paths: dict[str, SourcePath] = {}
        self._observed_captured_pending: dict[str, tuple[SourcePath, float]] = {}
        self._observed_unindexed_pending: dict[str, tuple[SourcePath, float]] = {}
        self._saving_captured_paths: dict[str, SourcePath] = {}
        self._saving_unindexed_paths: dict[str, SourcePath] = {}
        self._flushing_coalesced: set[SourcePath] = set()
        self._flushing_unindexed: set[SourcePath] = set()
        self._flushing_shutdown_coalesced = False
        self._coalesce_scheduled_at: float | None = None
        self._sync_coalescer_config(self._config)
        self._fresh_jobs: dict[SourcePath, asyncio.Future[GenerationReceipt]] = {}
        self._fresh_receipts: dict[SourcePath, _ReceiptWindow] = {}
        self._fresh_batches: set[asyncio.Task[None]] = set()
        self._storage_maintenance_task: asyncio.Task[None] | None = None
        self._storage_maintenance_plan_id: str | None = None
        self._storage_maintenance_error: str | None = None
        self._storage_plan_snapshot: dict[str, Any] | None = None
        self._storage_status_snapshot: dict[str, Any] | None = None
        self._raw_requests: dict[SourcePath, RawIndexRequest] = {}
        self._activity_hints: dict[str, float] = {}
        self._activity_hints_saturated = False
        self._active_observation_error: str | None = None
        self._inventory_error: str | None = None
        self._inventory_complete = False
        self._source_views = SourceViews()
        self._catalog_snapshot: CatalogSnapshot | None = None
        # Why each source that is walked every period supports no view, as logged.
        self._viewless: dict[str, str] = {}
        self._latest_look: InventoryLook | None = None
        self._look_lock = asyncio.Lock()
        # Set, and replaced, whenever `_latest_look` is.
        self._look_arrival = asyncio.Event()
        # Wall clock, like the scan records it is compared with (REQ-DAEMON-079).
        self._process_started_at = time.time()
        self._database_epoch = 0
        self._recreate_backup: str | None = None
        self._fts_repair_cursor: tuple[datetime, int] | None = None
        self._fts_repair_error: str | None = None
        self._next_fts_repair_at = 0.0
        self._keyword_gate = KeywordRetryGate()
        # A keyword read met a lock on the index; readiness stays false until
        # a later read gets through (`_probe_keyword_read`, or a search).
        self._keyword_read_gate = KeywordRetryGate()
        self._keyword_read_failed_at = 0.0
        self._next_keyword_read_probe_at = 0.0
        self._keyword_dirty = self._config.fts.backend == "duckdb" and bool(self._config.fts.fields)
        self._runtime_watch = False
        self._server: asyncio.Server | None = None
        # Resolved now so shutdown never imports. The documented upgrade flow
        # (`uv tool install --force …` then `recall daemon restart`) replaces
        # site-packages under the still-running daemon, so an import issued from
        # the signal handler raises ModuleNotFoundError and the codex
        # subprocesses this was meant to reap are orphaned instead.
        from recall.services.context_backends.codex_cli import terminate_active_codex_processes

        self._terminate_codex_processes = terminate_active_codex_processes
        self._checkpoint_wakeup = asyncio.Event()
        self._checkpoint_retry_seconds = 30.0
        self._checkpoint_retry_at = 0.0
        self._checkpoint_contention_retries = 0
        self._wal_pressure_blocked = False
        self._checkpoint_status: dict[str, Any] = {
            "attempts": 0,
            "successes": 0,
            "running": False,
            "last_started_at": None,
            "last_completed_at": None,
            "last_duration_seconds": None,
            "last_wal_bytes_before": None,
            "last_wal_bytes_after": None,
            "last_error": None,
        }
        self._socket_path = self._config.data_dir / "recall.sock"
        self._pid_path = self._config.data_dir / "recall.pid"
        self._idle_timeout: float | None = None
        self._last_request_time: float = 0.0
        self._active_connections: int = 0
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._owns_runtime_artifacts = False
        self._embed_backend: Any = None
        self._embed_lock = threading.Lock()
        self._config_fp = config_fingerprint(self._config)
        self._runtime_config_path: Path | None = None
        self._runtime_config_path_str: str = ""
        self._runtime_config_facts: tuple[object, ...] | None = None
        self._runtime_config_bytes: bytes | None = None
        self._embed_state: Any = None
        # A deferred outcome means the keyword index sync is still owed:
        # keyword repair retries it, and keyword search is not ready until then.
        self._fts_sidecar_startup: FtsSidecarSyncOutcome | None = None
        from recall.services.daemon import ServiceProbeCache

        self._service_probes = ServiceProbeCache(self._config)
        # REQ-LIVE-011: one event channel for --fresh and --follow, owned by the
        # server rather than the watch runtime so it survives a watch restart
        # and exists in poll mode too.
        self._session_indexed = SessionIndexedNotifier()
        # REQ-LIVE-010 counters, surfaced by `recall daemon status`. An operator
        # tuning `live.fresh_timeout` needs to see how often the budget is
        # actually being spent before raising it.
        self.live_fresh_requests = 0
        self.live_fresh_timeouts = 0
        self._watch_metrics: Any = None  # WatchIndexMetrics, set in watch mode
        self._watch_runtime: LiveWatchRuntime | None = None
        self._watch_drain_task: asyncio.Task[None] | None = None
        self._watch_discovery_task: asyncio.Task[None] | None = None
        from recall.services.recovery_admission import RecoveryAdmission

        self._progress: RepairProgress = NO_PROGRESS
        self._recovery_admission = RecoveryAdmission(self._config, self._jobs)
        self._database = ConnectionOwner(
            self._jobs, self._recovery_admission.open, self._recovery_admission.resolve_completion
        )
        self.last_compact_check_at: float | None = None
        # Most recent bloat ratio, cached for `recall daemon status` / CLI health
        # notices. Populated at startup and refreshed on each auto-compact check.
        self._last_bloat_ratio: float | None = None
        # Most recent index/table divergence probe (startup, then any
        # `recall.check_indexes` call), exposed by `daemon status` (REQ-RESIL-018).
        self._last_index_probe: IndexDivergenceReport | None = None
        # Immutable summary of this daemon's startup probe when it ran without
        # divergence yet could not certify all indexes; cleared on mid-run
        # disk-full and never overwritten by live `recall.check_indexes`.
        self._index_verification_probe_reason: str | None = None
        self._disk_full_epoch: int = 0
        self._read_slots = asyncio.BoundedSemaphore(_READ_WORKERS)
        self._read_executions: set[ReadToken] = set()
        self._reader_drained = asyncio.Event()
        self._reader_drained.set()
        self._recovery_waiters: set[float] = set()
        self._query_model_slots = asyncio.BoundedSemaphore(_QUERY_MODEL_WORKERS)
        self._register_methods()

    def _fail_on_watch_task_exit(self, label: str, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        if self._shutdown_event.is_set():
            return
        try:
            err = task.exception()
        except asyncio.CancelledError:
            return
        if err is None:
            logger.error("watch %s task exited unexpectedly; stopping daemon", label)
        elif self._stop_on_fatal_db(err, f"watch_{label}"):
            return
        else:
            logger.error(
                "watch %s task crashed; stopping daemon so scheduler can restart it",
                label,
                exc_info=(type(err), err, err.__traceback__),
            )
        self._shutdown_event.set()

    async def _await_shared_conn_work(self, future: asyncio.Future[Any], label: str) -> Any:
        """Await executor work on the shared connection, even when cancelled.

        The write lock is what keeps the shared DuckDB connection single-user.
        A cancelled ``await`` would release that lock while the executor thread
        is still mid-statement, so the next lock holder -- or ``stop()`` closing
        the handle -- interleaves with it: the observed ``tuple index out of
        range`` / ``No open result set`` / ``Connection already closed`` trio
        (REQ-RESIL-021). Cancellation is honoured only once the work has
        finished.
        """
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            logger.info("%s cancellation requested; waiting for active work", label)
            try:
                await asyncio.shield(future)
            except Exception:
                logger.exception("%s failed during shutdown", label)
            raise

    async def _recover_shared_conn_locked(self, err: BaseException, label: str) -> None:
        """Run `_recover_shared_conn` as shared-connection work.

        An event-loop handler sees its job's failure only after that job
        released the write lock; recovering inline would roll back or close the
        handle while another job may be mid-statement on it. So recovery takes
        the lock, runs in the executor, and is awaited to completion like every
        other statement on the shared connection (REQ-RESIL-021).
        """
        waiting_since = time.monotonic()
        self._recovery_waiters.add(waiting_since)
        try:
            async with self._write_lock:
                await self._await_shared_conn_work(
                    self._jobs.start(
                        JobLane.WRITER,
                        "rpc:self._recover_shared_conn",
                        bind(self._recover_shared_conn, err, label),
                    ),
                    f"{label} recovery",
                )
        finally:
            self._recovery_waiters.discard(waiting_since)

    def _stop_on_fatal_db(self, err: BaseException, label: str) -> bool:
        """Signal shutdown when `err` means the DuckDB instance is dead.

        Returns True when the caller should abandon its work: a fatally
        invalidated instance is process-terminal, so the only correct response
        is to let the scheduler restart us. Callers that would otherwise
        log-and-continue must consult this first, or they spin forever
        (REQ-RESIL-011).

        Before signalling, spool the failure for the next start (REQ-RESIL-014):
        the invalidated instance cannot record it, which is how 1,679 restarts
        went by with `last_failure_message: null`. Neither the spool nor the log
        line may preempt the signal (REQ-RESIL-020) -- both fail on a full disk,
        the very condition that caused the divergence.
        """
        return self._jobs.observe(err, label)

    def _hold_recovery_diagnostics(self, operation: str) -> None:
        from recall.services.self_repair import write_refusal_marker

        write_refusal_marker(
            self._config.data_dir,
            f"refusing to start: recovery diagnostic admission failed in {operation}; "
            "manual diagnosis and matched restore are required",
        )

    def _remember_fatal_failure(
        self, err: BaseException, label: str, role: PublicationRole
    ) -> None:
        self._recovery_admission.publish_fatal(err, label, role)

    def _publish_verification(self, err: BaseException, label: str) -> None:
        self._recovery_admission.publish_verification(err, label)

    def _note_disk_full(self, err: BaseException, label: str) -> bool:
        """Flag index verification for the next open after ENOSPC (REQ-RESIL-019).

        A checkpoint or WAL write that ran out of space can leave rows outside
        their ART indexes without invalidating the instance; the next start's
        probe decides whether a rebuild is due.
        """
        if not is_disk_full_error(err):
            return False

        self._disk_full_epoch += 1
        self._last_index_probe = None
        self._index_verification_probe_reason = None
        self._jobs.observe(err, label)
        logger.warning(
            "disk full in %s; index verification scheduled for the next daemon start", label
        )
        return True

    def _persist_disk_full_verification(self) -> None:
        """Fold the recorded event into runtime history under a writer turn."""
        from recall.services import self_repair

        # The separate recovery event is already observed. Failure to fold it
        # into the database cannot replace the operation's original exception.
        try:
            self._database.call(
                "disk_full_verification",
                lambda conn: self_repair.set_needs_index_verification(conn, True),
            )
        except Exception:
            logger.debug("could not persist verification display flag", exc_info=True)

    def _note_oom(self, err: BaseException, label: str) -> None:
        """Surface a recoverable DuckDB memory-limit OOM as an actionable hint.

        A recoverable OOM closes and reopens the shared connection; without
        this the only visible signal is a later 'database has been invalidated'
        fatal, which hides the real fix.
        """
        if not _is_oom_error(err):
            return
        from recall.db.connection import resolve_memory_limit

        config = getattr(self, "_config", None)
        limit = resolve_memory_limit(config) if config is not None else "unknown"
        logger.error(
            "out of memory in %s: DuckDB memory_limit (%s) exceeded; "
            "raise [duckdb] memory_limit or set RECALL_DUCKDB_MEMORY_LIMIT; "
            "limits above the default allowance also require "
            "[duckdb] memory_limit_exceeds_floor = true (may exceed the 4 GiB RSS floor)",
            label,
            limit,
        )

    def _recover_shared_conn(self, err: BaseException, label: str) -> None:
        """Restore the shared write connection after an exception.

        Recovery proves the postcondition with a health check: after this method
        returns, the owner has a connection that answers `SELECT 1` or it has
        closed the failed handle so the next caller opens a fresh one.

        A fatally invalidated instance is the one case this cannot deliver:
        DuckDB caches the instance per path per process, so the fresh handle
        reattaches to the same dead database. Escalate instead of reporting a
        recovery that did not happen.
        """
        if self._stop_on_fatal_db(err, label):
            return
        disk_full = self._note_disk_full(err, label)
        if self._shutdown_event.is_set():
            return
        self._note_oom(err, label)
        path = self._database.recover(discard=_is_oom_error(err))
        if disk_full:
            self._persist_disk_full_verification()
        logger.warning(
            'shared connection recovery label="%s" origin="%s: %s" path="%s"',
            label,
            type(err).__name__,
            err,
            path,
        )

    @contextmanager
    def database_maintenance(self) -> Generator[None, None, None]:
        """Own close/reopen for a file-maintenance operation as one scope."""
        with self._database.maintenance():
            yield

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def pid_path(self) -> Path:
        return self._pid_path

    def _get_embed_backend(self) -> Any:
        if self._embed_backend is not None:
            return self._embed_backend
        with self._embed_lock:
            if self._embed_backend is None:
                from recall.services.embeddings import get_backend

                self._embed_backend = get_backend(self._config.embedding)
            return self._embed_backend

    def _note_source_activity(self, source_path: str, *, wake: bool = True) -> None:
        if (
            source_path not in self._activity_hints
            and len(self._activity_hints) >= _ACTIVITY_HINT_LIMIT
        ):
            self._activity_hints_saturated = True
            self._inventory_wakeup.set()
            return
        self._activity_hints[source_path] = time.monotonic()
        if wake:
            self._raw_wakeup.set()

    def _active_source_paths(self, config: AppConfig) -> set[str]:
        cutoff = time.monotonic() - config.daemon.live_idle_threshold
        expired = [
            path for path, observed_at in self._activity_hints.items() if observed_at < cutoff
        ]
        for path in expired:
            del self._activity_hints[path]
        if len(self._activity_hints) < _ACTIVITY_HINT_LIMIT:
            self._activity_hints_saturated = False
        active = set(self._activity_hints)
        if self._watch_runtime is not None:
            active.update(
                str(member.path)
                for member in self._watch_runtime.live_set.members()
                if member.last_event_at is not None
            )
        return active

    def _raw_candidate_admitted(
        self,
        source: SourceFile,
        *,
        is_active: bool,
        priority: RefusedSource | None = None,
    ) -> Admission:
        """Admit within WAL and preparation capacity, reserving active headroom.

        Checkpoint contention defers non-active work so maintenance can drain;
        the scheduler retains a refused slot while trying admissible lanes.
        Total shared occupancy after a borrow must leave room for a memory-owed
        candidate. Incompatible active work can pause until pre-existing claims
        drain; new claims cannot prolong that pause. Checkpoint deferral reserves
        no preparation bytes.
        One oversized claim may coexist with ordinary claims (REQ-RECON-024).
        """
        if self._wal_pressure_blocked:
            return Admission("wal_pressure")
        if self._checkpoint_contention_retries > 0 and not is_active:
            return Admission("checkpoint")
        history_busy = self._raw_historical_reserved_bytes > 0
        reservation = _RawReservation.for_source(source, historical=not is_active)
        shared_reserved = self._raw_reserved_bytes - self._raw_oversized_reserved_bytes
        if priority is not None and priority.reason == "preparation":
            owed = _RawReservation.for_source(
                priority.scheduled.source, historical=not priority.scheduled.is_active
            )
            if owed.oversized:
                if reservation.oversized:
                    return Admission("preparation")
            elif shared_reserved + reservation.bytes > _RAW_PREPARATION_BYTES - owed.bytes:
                return Admission("preparation")
        if reservation.oversized:
            # The reverse order already permits ordinary work beside an
            # oversized claim. Requiring an idle budget in this order would let
            # a stream of ordinary claims keep the owed source out forever.
            if self._raw_oversized_reserved_bytes > 0 or (not is_active and history_busy):
                return Admission("preparation")
            return Admission()
        # Oversized preparation owns separate capacity. Ordinary claims still
        # fit the shared budget, including while an oversized source prepares.
        if shared_reserved + reservation.bytes > _RAW_PREPARATION_BYTES:
            return Admission("preparation")
        if not is_active and history_busy:
            return Admission("preparation")
        return Admission()

    def _reserve_raw_preparation(self, source: SourceFile, *, historical: bool) -> _RawReservation:
        reservation = _RawReservation.for_source(source, historical=historical)
        if reservation.historical:
            assert self._raw_historical_reserved_bytes == 0
        if reservation.oversized:
            assert self._raw_oversized_reserved_bytes == 0
        shared_reserved = self._raw_reserved_bytes - self._raw_oversized_reserved_bytes
        assert (
            reservation.oversized or shared_reserved + reservation.bytes <= _RAW_PREPARATION_BYTES
        )
        self._raw_reserved_bytes += reservation.bytes
        if historical:
            self._raw_historical_reserved_bytes += reservation.bytes
        if reservation.oversized:
            self._raw_oversized_reserved_bytes = reservation.bytes
        # A source too large for the budget is the only claim that may exceed
        # it; every other claim together still fits inside it.
        assert (
            self._raw_reserved_bytes - self._raw_oversized_reserved_bytes <= _RAW_PREPARATION_BYTES
        )
        return reservation

    def _release_raw_preparation(self, reservation: _RawReservation) -> None:
        assert self._raw_reserved_bytes >= reservation.bytes
        if reservation.historical:
            assert self._raw_historical_reserved_bytes == reservation.bytes
        if reservation.oversized:
            assert self._raw_oversized_reserved_bytes == reservation.bytes
        self._raw_reserved_bytes -= reservation.bytes
        if reservation.historical:
            self._raw_historical_reserved_bytes -= reservation.bytes
        if reservation.oversized:
            self._raw_oversized_reserved_bytes = 0
        assert self._raw_reserved_bytes >= 0
        assert self._raw_historical_reserved_bytes >= 0
        assert self._raw_oversized_reserved_bytes >= 0

    def _note_raw_turn_served(self) -> None:
        """Record one served turn: the scheduler's own progress signal.

        A requested path's patience and the backlog drain rate an index summary
        reports both read this, so both describe the scheduler rather than the
        caller that happened to be looking.
        """
        self._raw_turns_served += 1
        self._raw_served_at.append(time.monotonic())

    def _recent_drain_per_minute(self) -> float | None:
        """Sources served in the last minute, or None when none has been served."""
        if not self._raw_served_at:
            return None
        cutoff = time.monotonic() - _DRAIN_RATE_WINDOW_SECONDS
        return float(sum(1 for served_at in self._raw_served_at if served_at >= cutoff))

    def _load_runtime_config(self) -> AppConfig:
        """Refresh config fields that affect daemon-cycle indexing output.

        The daemon's socket, pid file, and database paths are startup-time
        concerns. Contextual retrieval is a write-time concern, so long-lived
        watch/embed loops must pick up `[embedding.context]` edits without
        moving the running daemon to a different database or socket.
        """
        config_path = self._config.config_path
        if config_path is not self._runtime_config_path:
            self._runtime_config_path = config_path
            self._runtime_config_path_str = str(config_path)
        path_str = self._runtime_config_path_str
        facts, settled = _runtime_config_facts(path_str)
        if facts == self._runtime_config_facts:
            if settled:
                return self._config
            raw_bytes = _read_config_bytes(path_str)
            if raw_bytes == self._runtime_config_bytes:
                return self._config
        else:
            raw_bytes = _read_config_bytes(path_str) if facts[1] is not None else None
        with Span(Stage.RUNTIME_CHECK, label="RpcServer._load_runtime_config"):
            loaded = AppConfig.load()
            context_env_present = any(name in os.environ for name in _CONTEXT_ENV_VARS)
            if not context_env_present and (facts[1] is None or loaded.config_path != config_path):
                cfg = self._config
            else:
                cfg = replace(
                    self._config,
                    embedding=replace(self._config.embedding, context=loaded.embedding.context),
                )
            fp = config_fingerprint(cfg)
            if fp != self._config_fp:
                logger.info("daemon runtime config changed; reloaded embedding context")
                self._config = cfg
                self._config_fp = fp
                self._runtime_config_path = cfg.config_path
                self._runtime_config_path_str = str(cfg.config_path)
                self._empty_raw_schedule = None
            self._runtime_config_facts = facts
            self._runtime_config_bytes = raw_bytes
            return self._config

    @measured_async(Stage.USAGE_HARVEST, process_cpu=True)
    async def _harvest_usage_once(
        self,
        path: Path | None,
        host: str | None,
        label: str,
        *,
        completion_scope: RunScope | None = None,
    ) -> HarvestResult | None:
        """Harvest one Grok usage batch (REQ-USAGE-010, REQ-USAGE-017).

        The log is read and parsed on a read cursor; only the parsed batch is
        committed in a writer turn. A harvest failure must not abort the watch
        tick or the index run that asked for it, so ordinary failures are
        logged and return None. A dead database stops the daemon.
        """
        from recall.services.usage_harvest import (
            commit_grok_usage_batch_on,
            read_grok_usage_batch_on,
        )

        try:
            batch = await self._run_readonly_on(lambda lease: read_grok_usage_batch_on(lease, path))
        except asyncio.CancelledError:
            raise
        except Exception as err:
            if completion_scope is not None:
                completion_scope.incomplete(f"usage capture failed: {err}")
            await self._fail_soft_usage_harvest(err)
            return None
        if batch is None:
            return None
        try:
            return await self._writer_call(
                lambda: self._database.run(
                    "usage:commit",
                    lambda lease: commit_grok_usage_batch_on(lease, batch, host=host),
                ),
                label,
            )
        except asyncio.CancelledError:
            raise
        except duckdb.Error as err:
            if completion_scope is not None:
                completion_scope.incomplete(f"usage commit failed: {err}")
            # The writer turn already recovered the connection, or stopped the
            # daemon when the database is dead.
            if not self._shutdown_event.is_set():
                logger.warning("usage harvest failed: %s", err, exc_info=True)
            return None
        except Exception as err:
            if completion_scope is not None:
                completion_scope.incomplete(f"usage capture failed: {err}")
            await self._fail_soft_usage_harvest(err)
            return None

    async def _fail_soft_usage_harvest(self, err: Exception) -> None:
        if self._stop_on_fatal_db(err, "usage_harvest"):
            return
        if self._note_disk_full(err, "usage_harvest") and not self._storage_maintenance_running():
            await self._write_lock.acquire(affects_enrichment=False)
            try:
                if not self._shutdown_event.is_set() and not self._storage_maintenance_running():
                    await self._await_shared_conn_work(
                        self._jobs.start(
                            JobLane.WRITER,
                            "disk-full verification",
                            self._persist_disk_full_verification,
                        ),
                        "disk-full verification",
                    )
            except WorkNotAdmitted:
                logger.debug("verification display flag writer was not admitted", exc_info=True)
            finally:
                self._write_lock.release()
        # Traceback included: `str(err)` alone hid which statement produced
        # `tuple index out of range` on two fleet hosts (REQ-RESIL-023).
        logger.warning("usage harvest failed: %s", err, exc_info=True)

    async def _harvest_usage_until_caught_up(
        self,
        path: Path | None,
        host: str | None,
        label: str,
        *,
        completion_scope: RunScope | None = None,
    ) -> None:
        """Harvest all log present at the start, one writer turn per batch.

        Other writers take turns between batches. Appends made during the
        drain may remain for the next watch tick or index run.
        """
        from recall.services.usage_harvest import harvest_calls_to_cover

        result = await self._harvest_usage_once(
            path, host, label, completion_scope=completion_scope
        )
        if result is None:
            return
        target_size = result.log_size_bytes
        for _ in range(harvest_calls_to_cover(target_size) - 1):
            if result is None or result.caught_up or result.byte_offset >= target_size:
                break
            result = await self._harvest_usage_once(
                path, host, label, completion_scope=completion_scope
            )
            if result is not None and result.rotated and completion_scope is not None:
                completion_scope.incomplete("usage log rotated before the captured extent settled")
        if completion_scope is not None and (result is None or result.byte_offset < target_size):
            completion_scope.incomplete("usage capture did not cover its initial extent")

    def _register_method(self, name: str, schema: type[Params], handler: MethodHandler) -> None:
        async def validated(params: dict[str, Any], client: ClientConnection | None) -> Any:
            admitted_at = time.monotonic()
            try:
                parsed = schema.model_validate(params)
            except ValidationError as err:
                messages = []
                for error in err.errors(include_input=False, include_url=False):
                    parameter = ".".join(str(part) for part in error["loc"])
                    if error["type"] == "missing":
                        messages.append(f"{parameter} is required")
                    else:
                        messages.append(f"{parameter}: {error['msg']}")
                raise RpcError(code=INVALID_PARAMS, message="; ".join(messages)) from err
            token = None
            if name in RESPONSIVE_READ_METHODS:
                assert isinstance(parsed, ResponsiveReadParams)
                budget = ReadBudget(admitted_at + parsed.remaining_read_ms / 1000)
                token = SERVER_READ_BUDGET.set(budget)
            try:
                return await handler(parsed.model_dump(exclude_unset=True), client)
            except UnknownSessionError as err:
                raise RpcError(code=APP_NOT_FOUND, message=str(err)) from err
            finally:
                if token is not None:
                    SERVER_READ_BUDGET.reset(token)

        self._methods[name] = validated

    def _register_methods(self) -> None:
        self._register_method("recall.index", IndexParams, self._handle_index)
        self._register_method("recall.search", SearchParams, self._handle_search)
        self._register_method("recall.search_filtered", SearchFilteredParams, self._handle_search)
        self._register_method("recall.list", ListParams, self._handle_list)
        self._register_method("recall.list_by_session", ListBySessionParams, self._handle_list)
        self._register_method("recall.show", ShowParams, self._handle_show)
        self._register_method("recall.stats", Params, self._handle_stats)
        self._register_method("recall.stats_filtered", StatsFilteredParams, self._handle_stats)
        self._register_method("recall.stats_tools", Params, self._handle_stats_tools)
        self._register_method(
            "recall.stats_tools_filtered", StatsFilteredParams, self._handle_stats_tools
        )
        self._register_method("recall.stats_bash", BashStatsParams, self._handle_stats_bash)
        self._register_method(
            "recall.stats_bash_filtered", StatsBashFilteredParams, self._handle_stats_bash
        )
        self._register_method("recall.stats_tokens", Params, self._handle_stats_tokens)
        self._register_method(
            "recall.stats_tokens_filtered", StatsFilteredParams, self._handle_stats_tokens
        )
        self._register_method("recall.stats_usage", UsageStatsParams, self._handle_stats_usage)
        self._register_method(
            "recall.stats_usage_filtered", StatsUsageFilteredParams, self._handle_stats_usage
        )
        self._register_method("recall.stats_skills", SkillStatsParams, self._handle_stats_skills)
        self._register_method("recall.daemon_status", StatusParams, self._handle_daemon_status)
        self._register_method("recall.daemon_pause", Params, self._handle_daemon_pause)
        self._register_method("recall.daemon_resume", Params, self._handle_daemon_resume)
        self._register_method("recall.migrate_storage", StorageParams, self._handle_migrate_storage)
        self._register_method(
            "recall._set_installed_scheduler", SchedulerParams, self._handle_set_installed_scheduler
        )
        self._register_method("recall.daemon_run", DaemonRunParams, self._handle_daemon_run)
        self._register_method(
            "recall.check_indexes", CheckIndexesParams, self._handle_check_indexes
        )
        self._register_method("recall.live_sessions", Params, self._handle_live_sessions)
        self._register_method("recall.live", LiveParams, self._handle_live)
        self._register_method("recall.live_by_session", LiveBySessionParams, self._handle_live)
        self._register_method("recall.show_follow", FollowParams, self._handle_show_follow)
        self._register_method("recall.live_mark", LiveMarkParams, self._handle_live_mark)

    # ---- Write handlers ----

    async def _handle_index(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        from recall.core.embeddings import embedding_backend_available
        from recall.core.index_request import resolve_index_request
        from recall.services.coordinator import IndexRequestScope, config_with_home_root

        runtime_config = self._load_runtime_config()
        options = IndexParams.model_validate(params)

        request = resolve_index_request(options)
        if options.embed is None:
            embed = embedding_backend_available(runtime_config.embedding.backend)
        else:
            embed = options.embed

        cfg = _config_with_context_mode(runtime_config, request.context)
        if options.recompute_context:
            return await self._recompute_context_request(
                config=cfg,
                since=request.since,
                only_mode=options.only_mode,
                embed=embed,
                client=client,
            )
        return await self._manual_index_request(
            config=config_with_home_root(cfg, request.home_root),
            source=request.source,
            client=client,
            scope=IndexRequestScope(
                full=options.full or options.recreate,
                recreate=options.recreate,
                since=request.since,
                project=options.project,
                home_root=request.home_root,
                host=request.host,
                embed=embed,
                context=options.context,
            ),
        )

    def _reset_database(self, config: AppConfig) -> str:
        from recall.services.recreation import prepare_recreation_on, replace_schema_on

        with self._database.exclusive() as database:

            def reset(lease: DbLease):
                self._require_reconciliation(config)
                self._recreate_backup = None
                capability = prepare_recreation_on(lease, config)
                backup = capability.backup
                self._recreate_backup = str(backup)
                logger.warning("consistent pre-recreate backup retained at %s", backup)
                self._require_reconciliation(config)
                self._database_epoch += 1
                self._inventory_complete = False
                self._fts_repair_cursor = None
                try:
                    replace_schema_on(lease, config, capability)
                except Exception as err:
                    logger.error("recreate failed; backup retained at %s: %s", backup, err)
                    raise
                self._fts_repair_error = None
                self._keyword_gate = KeywordRetryGate()
                self._keyword_read_gate = KeywordRetryGate()
                self._next_keyword_read_probe_at = 0.0
                self._keyword_dirty = False
                return str(backup)

            return database.run("recreate", reset)

    async def _generate_requested_enrichment(
        self,
        config: AppConfig,
        prepare: Callable[[], PreparedEmbedCycle],
    ) -> PreparedEmbedCycle:
        """Own models across snapshot, detached generation and generation-checked publication."""
        from recall.services.embed_phase import (
            EmbedPhaseState,
            generate_prepared_embed_cycle_on,
            publish_prepared_embed_cycle_on,
        )
        from recall.services.enrichment_inputs import EnrichmentCapacityError

        async with self._enrichment_lock:
            self._require_reconciliation(config)
            if self._embed_state is None:
                self._embed_state = EmbedPhaseState(_config=config)
            state: EmbedPhaseState = self._embed_state
            # A requested cycle commits through the same phase state as the
            # timer loop, so it records the same trigger, outcome and batch.
            # Without this, the batch fields advance on every indexed session
            # while the loop fields keep reporting the timer's last verdict.
            # Its cycle count and stage stay its own: the timer is asleep in a
            # stage of its own, which this must neither age nor overwrite, and
            # one enriched session is not one timer iteration (REQ-ADAPT-012).
            state.begin_requested_cycle()
            try:
                state.enter_requested_stage("snapshot")
                prepared = await self._enrichment_writer_call(
                    prepare, "requested enrichment snapshot"
                )
                state.enter_requested_stage("configure")
                await self._await_shared_conn_work(
                    self._jobs.start(
                        JobLane.ENRICHMENT, "rpc:state.configure", bind(state.configure, config)
                    ),
                    "requested model configuration",
                )
                started = time.monotonic()
                state.enter_requested_stage("generate")
                prepared = await self._await_shared_conn_work(
                    self._jobs.start(
                        JobLane.ENRICHMENT,
                        "generate_prepared_embed_cycle",
                        lambda: generate_prepared_embed_cycle_on(
                            config,
                            state,
                            prepared,
                            should_stop=self._shutdown_event.is_set,
                            observer=self._jobs,
                        ),
                    ),
                    "requested enrichment generation",
                )
                state.last_error = prepared.error
                if prepared.error is not None:
                    state.record_requested_outcome("generation-error")
                    raise RuntimeError(prepared.error)
                try:
                    self._require_reconciliation(config)
                except RpcError:
                    state.record_requested_outcome("paused")
                    raise
                state.enter_requested_stage("commit")

                @self._database.leased_unit("commit_requested")
                def commit_requested(lease: DbLease, prepared=prepared, config=config) -> int:
                    committed = self._track_duckdb_keyword_write(
                        config,
                        lambda: publish_prepared_embed_cycle_on(
                            lease,
                            prepared,
                            config,
                            attempt_publication=self._keyword_gate.is_due,
                        ),
                        searchable_changed=lambda _: prepared.searchable_changed,
                    )
                    self._record_keyword_publication(prepared.keyword_publication, config)
                    return committed

                committed = await self._enrichment_writer_call(
                    commit_requested, "requested enrichment commit"
                )
                if prepared.committed_session_ids != prepared.generated_session_ids:
                    state.record_requested_outcome("stale-inputs")
                    raise RpcError(
                        code=APP_LOCKED,
                        message=(
                            "session inputs changed during context generation; retry the request"
                        ),
                    )
                state.record_batch(committed if prepared.embed else 0, time.monotonic() - started)
                state.record_requested_outcome("drained" if committed else "no-progress")
                return prepared
            except EnrichmentCapacityError as err:
                state.last_error = f"{type(err).__name__}: {err}"
                state.record_requested_outcome("capacity-error")
                raise
            finally:
                state.close_requested_cycle()

    async def _drop_roster(self, table: str) -> None:
        async with self._write_lock:
            await self._await_shared_conn_work(
                self._jobs.finish(
                    "requested roster release",
                    lambda: self._database.cleanup_if_open(
                        "requested:roster_release",
                        lambda conn: conn.execute(f"DROP TABLE IF EXISTS {table}").fetchone(),
                    ),
                ),
                "requested roster release",
            )

    @asynccontextmanager
    async def _temporary_roster(self, table: str) -> AsyncGenerator[None, None]:
        try:
            yield
        except BaseException as primary:
            try:
                await self._drop_roster(table)
            except BaseException as cleanup:
                self._jobs.observe(cleanup, "requested roster release")
                raise BaseExceptionGroup(
                    "requested work and roster release failed", [primary, cleanup]
                ) from None
            raise
        else:
            await self._drop_roster(table)

    async def _enrich_indexed_session(
        self,
        config: AppConfig,
        session_id: str,
        *,
        embed: bool,
        completion_scope: RunScope,
    ) -> SessionContextStats:
        """Drain a frozen requested roster through admitted publication units."""
        from uuid import uuid4

        from recall.services.embed_phase import (
            PendingEmbeds,
            PreparedEmbedCycle,
            prepare_target_enrichment_on,
        )
        from recall.services.enrichment_inputs import (
            ITEM_BYTES_MAX,
            TARGET_ROWS_MAX,
            EnrichmentCapacityError,
            EnrichmentTargets,
            admit_targets,
            oversized_targets,
            selected_predicate,
        )
        from recall.services.indexer import SessionContextStats

        table = "_recall_enrich_" + uuid4().hex
        context_messages = input_tokens = output_tokens = 0
        model = None
        async with self._temporary_roster(table):

            @self._database.unit("capture")
            def capture(conn: duckdb.DuckDBPyConnection):
                conn.execute(
                    f"""CREATE TEMP TABLE {table} AS
                    SELECT 'message' AS kind, m.id, m.idx, false AS blocked FROM messages m
                    WHERE m.session_id = ? AND NOT EXISTS (
                        SELECT 1 FROM message_embeddings e WHERE e.message_id = m.id
                    ) AND (
                        ? OR ?
                    )
                    UNION ALL
                    SELECT 'tool', t.id, t.idx, false FROM tool_calls t
                    WHERE t.session_id = ? AND ? AND NOT EXISTS (
                        SELECT 1 FROM tool_call_embeddings e WHERE e.tool_call_id = t.id
                    )""",
                    [
                        session_id,
                        embed,
                        config.embedding.context.mode.startswith("llm-"),
                        session_id,
                        embed,
                    ],
                )
                row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                assert row is not None
                return int(row[0])

            total = await self._writer_call(capture, "requested enrichment roster")
            completed = 0
            while completed < total:

                @self._database.leased_unit("prepare")
                def prepare(lease: DbLease):
                    def work(conn: duckdb.DuckDBPyConnection):
                        rows = conn.execute(
                            f"SELECT kind, id FROM {table} WHERE NOT blocked "
                            "ORDER BY kind, idx, id LIMIT ?",
                            [TARGET_ROWS_MAX],
                        ).fetchall()
                        if not rows:
                            raise EnrichmentCapacityError(
                                f"session {session_id} contains inputs above the "
                                f"{ITEM_BYTES_MAX} byte "
                                "capacity; admissible work was processed "
                                "and oversized inputs remain pending"
                            )
                        candidates = EnrichmentTargets(
                            tuple(str(row[1]) for row in rows if row[0] == "message"),
                            tuple(str(row[1]) for row in rows if row[0] == "tool"),
                        )
                        blocked = oversized_targets(conn, candidates)
                        for kind, ids in (
                            ("message", blocked.message_ids),
                            ("tool", blocked.tool_ids),
                        ):
                            predicate, params = selected_predicate("id", ids)
                            conn.execute(
                                f"UPDATE {table} SET blocked=true WHERE kind=? AND {predicate}",
                                [kind, *params],
                            )
                        admitted = EnrichmentTargets(
                            tuple(
                                identifier
                                for identifier in candidates.message_ids
                                if identifier not in blocked.message_ids
                            ),
                            tuple(
                                identifier
                                for identifier in candidates.tool_ids
                                if identifier not in blocked.tool_ids
                            ),
                        )
                        if admitted.count == 0:
                            return PreparedEmbedCycle(
                                pending=PendingEmbeds(0, 0, []),
                                sessions=[],
                                embed=embed,
                                selection_scanning=True,
                            )
                        selected = admit_targets(conn, admitted)
                        assert selected.count > 0
                        item = prepare_target_enrichment_on(lease, config, session_id, selected)
                        return PreparedEmbedCycle(
                            pending=PendingEmbeds(
                                len(selected.message_ids), len(selected.tool_ids), [session_id]
                            ),
                            sessions=[item],
                            embed=embed,
                        )

                    return lease.call("prepare", work)

                prepared = await self._generate_requested_enrichment(config, prepare)
                if not prepared.sessions:
                    continue
                completion_scope.publication(prepared.keyword_publication)
                targets = prepared.sessions[0].targets

                @self._database.unit("acknowledge")
                def acknowledge(conn: duckdb.DuckDBPyConnection, targets=targets):
                    for kind, ids in (("message", targets.message_ids), ("tool", targets.tool_ids)):
                        predicate, params = selected_predicate("id", ids)
                        conn.execute(
                            f"DELETE FROM {table} WHERE kind = ? AND {predicate}", [kind, *params]
                        )

                await self._writer_call(acknowledge, "requested enrichment completion")
                completed += targets.count
                context_messages += prepared.context_messages
                input_tokens += prepared.context_input_tokens
                output_tokens += prepared.context_output_tokens
                model = prepared.context_model or model
            return SessionContextStats(context_messages, input_tokens, output_tokens, model)

    async def _recompute_context_request(
        self,
        *,
        config: AppConfig,
        since: datetime | None,
        only_mode: str | None,
        embed: bool,
        client: ClientConnection | None,
    ) -> IndexSummary:
        """Freeze target ids in DuckDB and publish admitted recomputation units."""
        from uuid import uuid4

        from recall.core.types import RunKind
        from recall.db.fts_sidecar_stage import Publication
        from recall.services.embed_phase import (
            PendingEmbeds,
            PreparedEmbedCycle,
            prepare_context_recompute_on,
        )
        from recall.services.enrichment_inputs import (
            EnrichmentCapacityError,
            EnrichmentTargets,
            oversized_targets,
            selected_predicate,
        )
        from recall.services.indexer import IndexSummary
        from recall.services.run_completion import (
            Cancelled,
            Failed,
            MessageRoster,
            begin_run_on,
            index_record,
        )

        roster = MessageRoster("_recall_recompute_" + uuid4().hex)
        table = roster.table
        completion_scope = RunScope()
        completion_scope.declare_messages(roster)
        async with self._index_turn(), AsyncExitStack() as roster_scope:
            await self._require_index_context(config)
            await roster_scope.enter_async_context(self._temporary_roster(table))
            attempt = await self._runtime_write(
                lambda: self._database.run(
                    "recompute:attempt", lambda lease: begin_run_on(lease, RunKind.INDEX)
                ),
                "recompute_record_attempt",
            )
            started = time.monotonic()
            try:

                @self._database.unit("capture_targets")
                def capture_targets(conn: duckdb.DuckDBPyConnection):
                    # The database owns the frozen roster. Only one session's ids
                    # and document enter Python at once, even for a full corpus.
                    conn.execute(
                        f"""CREATE TEMP TABLE {table} AS
                        SELECT m.session_id, m.id, m.idx, false AS blocked, false AS completed
                        FROM messages m JOIN message_state ms ON ms.message_id = m.id
                        JOIN session_state ss ON ss.session_id = m.session_id
                        WHERE (ms.content IS NOT NULL OR ms.thinking IS NOT NULL)
                          AND (? IS NULL OR
                               COALESCE(ss.ended_at, ss.started_at, ss.indexed_at) >= ?)
                          AND (? IS NULL OR COALESCE(ms.context_mode, 'off') = ?)
                    """,
                        [since, since, only_mode, only_mode],
                    )
                    row = conn.execute(
                        f"SELECT COUNT(DISTINCT session_id), COUNT(*) FROM {table}"
                    ).fetchone()
                    assert row is not None
                    return int(row[0]), int(row[1])

                _, total = await self._enrichment_writer_call(
                    capture_targets, "recompute target selection"
                )
                completed = context_messages = input_tokens = output_tokens = 0
                model = None
                while completed < total:

                    @self._database.leased_unit("prepare")
                    def prepare(lease: DbLease):
                        def work(conn: duckdb.DuckDBPyConnection):
                            rows = conn.execute(
                                f"SELECT session_id, id FROM {table} "
                                "WHERE NOT blocked AND NOT completed "
                                "AND session_id = "
                                f"(SELECT session_id FROM {table} "
                                "WHERE NOT blocked AND NOT completed "
                                "ORDER BY session_id LIMIT 1) "
                                "ORDER BY idx, id LIMIT 128",
                            ).fetchall()
                            if not rows:
                                raise EnrichmentCapacityError(
                                    "recompute targets exceed item capacity; "
                                    "admissible targets were processed "
                                    "and oversized inputs remain pending"
                                )
                            session_id, targets = (
                                str(rows[0][0]),
                                tuple(str(row[1]) for row in rows),
                            )
                            blocked = oversized_targets(conn, EnrichmentTargets(targets, ()))
                            predicate, params = selected_predicate("id", blocked.message_ids)
                            conn.execute(
                                f"UPDATE {table} SET blocked=true WHERE {predicate}", params
                            )
                            admitted = tuple(
                                identifier
                                for identifier in targets
                                if identifier not in blocked.message_ids
                            )
                            if not admitted:
                                return PreparedEmbedCycle(
                                    pending=PendingEmbeds(0, 0, []),
                                    sessions=[],
                                    embed=embed,
                                    selection_scanning=True,
                                )
                            return prepare_context_recompute_on(
                                lease,
                                session_id,
                                admitted,
                                embed=embed,
                                only_mode=only_mode,
                                config=config,
                            )

                        return lease.call("prepare", work)

                    prepared = await self._generate_requested_enrichment(config, prepare)
                    if not prepared.sessions:
                        continue
                    completion_scope.publication(prepared.keyword_publication)
                    selected_ids = prepared.sessions[0].targets.message_ids
                    completed += len(selected_ids)
                    context_messages += prepared.context_messages
                    input_tokens += prepared.context_input_tokens
                    output_tokens += prepared.context_output_tokens
                    model = prepared.context_model or model
                    await self._writer_call(
                        lambda selected_ids=selected_ids: self._database.call(
                            "database_work",
                            lambda conn: conn.execute(
                                f"UPDATE {table} SET completed=true "
                                "WHERE id IN (SELECT UNNEST(?::TEXT[]))",
                                [list(selected_ids)],
                            ).fetchone(),
                        ),
                        "recompute target completion",
                    )
                    if client is not None:
                        await client.send_progress(
                            processed=completed, total=total, status="indexed"
                        )
                await self._init_fts(reason="context recompute")
                summary = IndexSummary(
                    total=total,
                    indexed=0,
                    skipped=0,
                    failed=0,
                    changed=completed,
                    fts_rebuilt=bool(config.fts.fields) and completed > 0,
                    total_seconds=time.monotonic() - started,
                    context_messages=context_messages,
                    context_mode=config.embedding.context.mode,
                    context_input_tokens=input_tokens,
                    context_output_tokens=output_tokens,
                    context_model=model,
                )
                completion_scope.inventory_completed()
                self._acknowledge_run_keywords(completion_scope)
            except asyncio.CancelledError as error:
                completion_scope.cancel(self._cancelled_run_message())
                await self._report_run_outcome(
                    config,
                    attempt,
                    Cancelled(attempt.record(), self._cancelled_run_message()),
                    error,
                )
                raise
            except Exception as error:
                await self._report_run_outcome(
                    config, attempt, Failed(attempt.record(), str(error)), error
                )
                raise
            else:
                await self._complete_requested_run(
                    config,
                    attempt,
                    completion_scope.prepare(
                        index_record(RunKind.INDEX, attempt.attempted_at, summary),
                        Publication("nothing"),
                    ),
                    "recompute_record_completion",
                )
                return summary

    def _require_reconciliation(self, config: AppConfig) -> None:
        """Refuse with the condition that actually holds, never with both.

        "paused or shutting down" named a state the operator could not act on:
        a shutdown-induced refusal read as a pause they had to undo, and
        `reconciliation.paused` said false the whole time.
        """
        from recall.services.coordinator import (
            ReconciliationPausedError,
            require_reconciliation,
        )

        try:
            require_reconciliation(config)
        except ReconciliationPausedError as err:
            raise RpcError(code=APP_LOCKED, message=str(err)) from err
        if self._shutdown_event.is_set():
            raise RpcError(code=APP_LOCKED, message=SHUTTING_DOWN_MESSAGE)

    def _index_turn(self) -> IndexTurn:
        """Serialise operator index requests and make the drain yield to them."""
        return self._index_turns.turn(self._index_request_lock)

    async def _require_index_context(self, config: AppConfig) -> None:
        """Check the requested mode under the index turn, before request state is written."""
        from recall.services.context_backends import LLM_CONTEXT_MODES, ensure_context_backend
        from recall.services.context_backends.startup import require_mlx_package

        self._require_reconciliation(config)
        context = config.embedding.context
        if context.mode not in LLM_CONTEXT_MODES:
            return
        if context.mode != "llm-local":
            await self._jobs.start(
                JobLane.PREPARATION, "check_index_context", bind(ensure_context_backend, context)
            )
            self._require_reconciliation(config)
            return
        require_mlx_package()
        async with self._enrichment_lock:
            self._require_reconciliation(config)
            await self._await_shared_conn_work(
                self._jobs.start(
                    JobLane.ENRICHMENT, "check_index_context", bind(ensure_context_backend, context)
                ),
                "index context availability",
            )
            self._require_reconciliation(config)

    def _require_run_completion(self) -> None:
        if self._shutdown_event.is_set() and not self._flushing_shutdown_coalesced:
            raise RpcError(code=APP_LOCKED, message=SHUTTING_DOWN_MESSAGE)

    def _cancelled_run_message(self) -> str:
        return (
            "cancelled: the daemon is shutting down"
            if self._shutdown_event.is_set()
            else "cancelled: the client that asked for it departed"
        )

    async def _complete_requested_run(
        self,
        config: AppConfig,
        attempt: RunAttempt,
        completion: CompletionRequest,
        label: str,
    ) -> None:
        from recall.services.run_completion import PreparedCompletion, record_completion_on

        async def finish() -> None:
            await self._writer_call(
                lambda: self._database.run(
                    label,
                    lambda lease: record_completion_on(
                        lease,
                        attempt.permit,
                        completion,
                        data_dir=config.data_dir,
                    ),
                ),
                label,
            )

        worker = self._jobs.spawn(label, finish)
        scope = completion.scope if isinstance(completion, PreparedCompletion) else None
        await self._await_run_completion(worker, scope, label)

    async def _await_run_completion(
        self, worker: asyncio.Task[Any], scope: RunScope | None, label: str
    ) -> Any:
        from recall.services.run_completion import report_completion_failure

        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError as origin:
            if scope is not None:
                scope.cancel(self._cancelled_run_message())
            try:
                await self._await_shared_conn_work(worker, label)
            except Exception as reporting:
                report_completion_failure(self._jobs, origin, reporting, label)
            raise

    async def _report_run_outcome(
        self,
        config: AppConfig,
        attempt: RunAttempt,
        completion: Failed | Cancelled,
        origin: BaseException,
    ) -> None:
        from recall.services.run_completion import report_completion_failure

        if self._stop_on_fatal_db(origin, "requested run failure"):
            return
        try:
            await self._complete_requested_run(config, attempt, completion, "requested_run_outcome")
        except Exception as reporting:
            report_completion_failure(self._jobs, origin, reporting, "requested_run")

    async def _runtime_write(self, operation: Callable[[], Any], label: str) -> Any:
        """Retry one idempotent runtime-metadata write after writer recovery."""
        try:
            return await self._writer_call(operation, label)
        except duckdb.Error:
            return await self._writer_call(operation, label)

    async def _manual_index_request(
        self,
        *,
        config: AppConfig,
        source: Source | None,
        client: ClientConnection | None,
        scope: IndexRequestScope,
    ) -> IndexSummary:
        from recall.core.types import RunKind
        from recall.db.fts_sidecar_stage import Publication
        from recall.services.run_completion import begin_run_on, index_record

        async with self._index_turn():
            await self._require_index_context(config)
            backup = None
            if scope.recreate:
                async with self._raw_turn_lock, self._enrichment_lock:
                    try:
                        backup = await self._writer_call(
                            lambda: self._reset_database(config), "index recreate"
                        )
                        self._coalesce_clear()
                    except Exception as err:
                        if self._recreate_backup is None:
                            raise
                        raise RpcError(
                            code=err.code if isinstance(err, RpcError) else INTERNAL_ERROR,
                            message=f"recreate failed; backup: {self._recreate_backup}; {err}",
                            data={"backup_path": self._recreate_backup},
                        ) from err
            completion_scope = RunScope()
            attempt = await self._runtime_write(
                lambda: self._database.run(
                    "manual:attempt", lambda lease: begin_run_on(lease, RunKind.INDEX)
                ),
                "manual index attempt",
            )
            try:
                summary = await self._reconcile_index_request(
                    config=config,
                    source=source,
                    client=client,
                    scope=scope,
                    completion_scope=completion_scope,
                )
            except asyncio.CancelledError as error:
                completion_scope.cancel(self._cancelled_run_message())
                await self._report_run_outcome(
                    config,
                    attempt,
                    Cancelled(attempt.record(), self._cancelled_run_message()),
                    error,
                )
                raise
            except Exception as err:
                failure = f"{err}; pre-recreate backup: {backup}" if backup else str(err)
                await self._report_run_outcome(
                    config, attempt, Failed(attempt.record(), failure), err
                )
                if backup:
                    raise RpcError(
                        code=err.code if isinstance(err, RpcError) else INTERNAL_ERROR,
                        message=failure,
                        data={"backup_path": backup},
                    ) from err
                raise
            summary = replace(summary, backup_path=backup)
            await self._complete_requested_run(
                config,
                attempt,
                completion_scope.prepare(
                    index_record(RunKind.INDEX, attempt.attempted_at, summary),
                    Publication("nothing"),
                ),
                "manual_index_completion",
            )
            return summary

    async def _serve_with_keepalive(
        self,
        work: Coroutine[Any, Any, None],
        keepalive: Callable[[], Coroutine[Any, Any, None]],
    ) -> None:
        """Serve one source, telling an attached client it is still being served.

        A client's timeout bounds *silence* between frames, and progress is
        coalesced per captured batch: a single 143-301 MiB codex rollout takes
        longer to serve than that bound, so the operator's `recall index`
        failed on a daemon that was working (`REQ-RPC-018`).
        """
        served = self._jobs.spawn("requested:source_service", lambda: work)
        try:
            while True:
                done, _pending = await asyncio.wait({served}, timeout=_PROGRESS_KEEPALIVE_SECONDS)
                if done:
                    break
                await keepalive()
        except asyncio.CancelledError:
            served.cancel()
            raise
        await served

    async def _reconcile_index_request(
        self,
        *,
        config: AppConfig,
        source: Source | None,
        client: ClientConnection | None,
        completion_scope: RunScope,
        scope: IndexRequestScope | None = None,
    ) -> IndexSummary:
        """Inventory bounded batches and serve each path through the shared queue."""
        from recall.db.source_files import PresentSource, SourceCatalog
        from recall.services.coordinator import (
            RawIndexRequest,
            prepare_raw_cycle,
            reconciliation_status,
        )
        from recall.services.indexer import IndexSummary, relabel_sessions
        from recall.services.reconciler import (
            InventoryBatch,
            InventoryResult,
            is_observed,
            unobserved,
        )
        from recall.services.watcher import _lightweight_watch_context

        started = time.monotonic()
        total = indexed = skipped = failed = 0
        context_messages = context_input_tokens = context_output_tokens = 0
        context_reused = 0
        context_model = None
        events = prepare_raw_cycle(config, source=source)
        generation = None
        partial = scope is not None and (scope.since is not None or scope.project is not None)
        # A plain incremental pass waits for what its own observation made
        # pending and hands the pre-existing backlog to the shared drain: on a
        # 6,515-source backlog it otherwise blocked for the whole drain to
        # report work the daemon was already doing (REQ-RECON-025).
        hands_off_backlog = scope is not None and not scope.owns_every_observed_source()
        # `--full`/`--recreate` reconcile a source whether or not anything about
        # it changed, so those are the only requests that must still reach the
        # writer for an unchanged path (`REQ-INDEX-023`).
        forces_work = scope is not None and scope.full
        # A request carrying per-path options must observe each path together
        # with them, or background work races ahead with a different host.
        # Every other request commits one bounded batch at a time instead.
        batched = scope is None or not scope.owns_every_observed_source()
        # The walked root's catalog, read once per root. Comparing each captured
        # batch against it in memory is what keeps an unchanged corpus off the
        # writer entirely, and it is also the source's state *before* this
        # request touched it, which is what decides the backlog handoff
        # (`REQ-RECON-025`).
        present: Mapping[str, PresentSource] = {}
        last_frame = time.monotonic()

        async def send_frame(
            status: str, *, path: str | None = None, coalesce: bool = False
        ) -> None:
            """Report progress, never once per unchanged file (`REQ-INDEX-024`).

            Phase transitions, one update per captured inventory batch and the
            terminal update are sent as they happen. Everything a served file
            would say is coalesced to the same bound that times a client out,
            so a long run of served files still refreshes the socket without
            turning progress back into a per-file stream.
            """
            nonlocal last_frame
            if client is None:
                return
            now = time.monotonic()
            if coalesce and now - last_frame < _PROGRESS_KEEPALIVE_SECONDS:
                return
            last_frame = now
            extra = {"path": path} if path is not None else {}
            await client.send_progress(
                processed=total,
                total=total,
                status=status,
                indexed=indexed,
                skipped=skipped,
                failed=failed,
                inventory_complete=status == "done",
                **extra,
            )

        while True:
            self._require_reconciliation(config)
            event = await self._await_shared_conn_work(
                self._jobs.start(JobLane.WRITER, "rpc:next", bind(next, events, None)),
                "requested inventory capture",
            )
            if event is None:
                break
            # A scoped request can filter out every file in every batch: a
            # `--since` run over a large corpus otherwise stayed silent past the
            # client's idle timeout while the daemon was working.
            await send_frame("scanning")
            # A partial request cannot establish absence elsewhere in the root,
            # so it persists neither its scan nor its batches.
            if not partial and (batched or not isinstance(event.event, InventoryBatch)):
                commit = event
                if isinstance(event.event, InventoryBatch):
                    # Only what the root's catalog does not already hold reaches
                    # the writer, so an unchanged batch costs no writer turn.
                    commit = replace(event, event=unobserved(event.event, present))
                if not isinstance(commit.event, InventoryBatch) or commit.event.has_updates:
                    generation, migration_pending = await self._writer_call(
                        lambda commit=commit, generation=generation: self._database.call(
                            "database_work",
                            lambda conn: self._persist_inventory_event(
                                conn, config, commit, generation
                            ),
                        ),
                        "requested inventory commit",
                        affects_enrichment=False,
                    )
                    if migration_pending:
                        self._raw_wakeup.set()
            if event.event is None:
                # One read per root, taken before any batch of it is compared.
                census = await self._run_readonly(
                    lambda conn, source=event.parser.source.value, root=str(event.root): (
                        SourceCatalog(conn, clock=time.time).root_census(
                            source, root, respect_capture_limit_parks=scope is None
                        )
                    )
                )
                present = census.entries
                if census.unattributed_keywords:
                    completion_scope.incomplete(
                        "unattributed keyword intents prevent proving the inventory scope"
                    )
            if isinstance(event.event, InventoryResult) and not event.event.complete:
                completion_scope.incomplete("the selected root inventory was incomplete")
            if not isinstance(event.event, InventoryBatch):
                continue
            files = event.event.files
            if scope is not None and scope.since is not None:
                since_ns = int(scope.since.timestamp() * 1_000_000_000)
                files = tuple(item for item in files if item.signature.mtime_ns >= since_ns)
            if scope is not None and scope.project is not None and files:
                paths = [item.source_path for item in files]
                project = scope.project
                matches = await self._run_readonly(
                    lambda conn, paths=paths, project=project, source=event.parser.source.value: (
                        conn.execute(
                            "SELECT s.source_path FROM sessions s JOIN session_state ss "
                            "ON ss.session_id = s.id WHERE s.source_path IN (SELECT UNNEST(?)) "
                            "AND s.source = ? AND ss.git_repo ILIKE ?",
                            [paths, source, f"%{project}%"],
                        ).fetchall()
                    )
                )
                matching_paths = {str(row[0]) for row in matches}
                files = tuple(item for item in files if item.source_path in matching_paths)
            if scope is not None and scope.host is not None and files:
                host = scope.host
                selected_paths = tuple(SourcePath(item.source, item.source_path) for item in files)
                await self._writer_call(
                    lambda paths=selected_paths, host=host: self._database.run(
                        "database_work", lambda lease: relabel_sessions(lease, paths, host)
                    ),
                    "requested host labels",
                    affects_enrichment=False,
                )
            for captured in files:
                total += 1
                known = present.get(captured.source_path)
                if (
                    not forces_work
                    and known is not None
                    and (known.current or (scope is None and known.capture_limit_parked))
                    and is_observed(captured, present)
                ):
                    # The whole corpus, on a pass where nothing changed. One
                    # in-memory comparison against the root's single catalog
                    # read replaces a writer turn and two lookups per file
                    # (`REQ-INDEX-023`).
                    if isinstance(known.keywords, PendingKeywords):
                        completion_scope.incomplete(known.keywords.reason)
                    skipped += 1
                    continue
                raw_request = None
                # Pending before this request observed it, so its service is
                # reconciliation's rather than this pass's (`REQ-RECON-025`).
                backlogged = hands_off_backlog and known is not None and not known.current
                if scope is not None:
                    raw_request = RawIndexRequest(
                        config=config,
                        parser=event.parser,
                        full=scope.full,
                        host=scope.host,
                    )
                    await self._serve_with_keepalive(
                        self.index_session_now(
                            Path(captured.source_path),
                            request=raw_request,
                            await_service=not backlogged,
                            completion_scope=None if backlogged else completion_scope,
                        ),
                        lambda path=captured.source_path: send_frame("serving", path=path),
                    )
                    changed = raw_request.changed
                else:
                    changed = True
                    await self._serve_with_keepalive(
                        self.index_session_now(
                            Path(captured.source_path),
                            request=RawIndexRequest(
                                config=None,
                                parser=event.parser,
                                respect_capture_limit_parks=True,
                            ),
                            completion_scope=completion_scope,
                        ),
                        lambda path=captured.source_path: send_frame("serving", path=path),
                    )
                self._require_reconciliation(config)
                current = await self._run_readonly(
                    lambda conn, captured=captured: SourceCatalog(conn, clock=time.time).get(
                        captured.source, captured.source_path
                    )
                )
                if (
                    current is None
                    or current.missing
                    or (not backlogged and current.last_error not in (None, "unsupported"))
                ):
                    failed += 1
                    status = "failed"
                elif not current.current:
                    # Settling the captured generation does not settle later
                    # bytes. The shared drain owns those and pre-existing
                    # backlog; neither is this pass's failure (REQ-RECON-025).
                    status = "pending"
                elif not changed:
                    skipped += 1
                    status = "skipped"
                else:
                    indexed += 1
                    status = "indexed"
                    if raw_request is not None:
                        context_reused += raw_request.context.reused
                        context_messages += (
                            raw_request.context.reused
                            if config.embedding.context.mode.startswith("llm-")
                            else raw_request.context.messages
                        )
                    if scope is not None and (
                        scope.embed or config.embedding.context.mode.startswith("llm-")
                    ):
                        row = await self._run_readonly(
                            lambda conn, captured=captured: conn.execute(
                                "SELECT session_id FROM source_files "
                                "WHERE source = ? AND source_path = ?",
                                [captured.source, captured.source_path],
                            ).fetchone()
                        )
                        assert row is not None and row[0] is not None
                        session_id = str(row[0])
                        counts = await self._enrich_indexed_session(
                            config, session_id, embed=scope.embed, completion_scope=completion_scope
                        )
                        context_messages += counts.messages
                        context_input_tokens += counts.input_tokens
                        context_output_tokens += counts.output_tokens
                        context_model = counts.model or context_model
                await send_frame(status, path=captured.source_path, coalesce=True)
        if scope is not None and (scope.home_root is not None or scope.host is not None):
            from recall.services.usage_harvest import default_grok_unified_log

            await self._harvest_usage_until_caught_up(
                default_grok_unified_log(home=scope.home_root),
                scope.host,
                "requested scoped usage harvest",
                completion_scope=completion_scope,
            )
        else:
            await self._harvest_usage_until_caught_up(
                None, None, "requested usage harvest", completion_scope=completion_scope
            )
        fts_rebuilt = self._keyword_dirty and bool(config.fts.fields)
        if self._keyword_dirty:
            await self._init_fts(reason="index request")
        completion_scope.inventory_completed()
        self._acknowledge_run_keywords(completion_scope)
        await send_frame("done")
        backlog_pending = await self._run_readonly(
            lambda conn: reconciliation_status(config, conn=conn, limit=1)["pending"]
        )
        return IndexSummary(
            total=total,
            indexed=indexed,
            skipped=skipped,
            failed=failed,
            changed=indexed + failed,
            fts_rebuilt=fts_rebuilt,
            total_seconds=time.monotonic() - started,
            backlog_pending=backlog_pending,
            backlog_drain_per_minute=self._recent_drain_per_minute(),
            context_mode=(
                config.embedding.context.mode
                if scope
                else _lightweight_watch_context(config.embedding.context).mode
            ),
            context_messages=context_messages,
            context_reused=context_reused,
            context_input_tokens=context_input_tokens,
            context_output_tokens=context_output_tokens,
            context_model=context_model,
        )

    async def _handle_daemon_run(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        """Run an operator-requested cycle through fair raw turns and detached models."""
        from recall.core.types import RunKind
        from recall.db.fts_sidecar_stage import Publication
        from recall.services.daemon import DaemonCycleSummary, _maybe_run_auto_compact
        from recall.services.embed_phase import EmbedPhaseState
        from recall.services.run_completion import begin_run_on, index_record

        if not params.get("once", False):
            raise RpcError(code=INVALID_PARAMS, message="daemon_run via RPC requires once=true")
        config = self._load_runtime_config()
        self._require_reconciliation(config)
        await self._maybe_begin_index_migration(config)
        source = parse_source(params["source"]) if params.get("source") else config.daemon.source
        embed = config.daemon.embed if params.get("embed") is None else bool(params["embed"])
        batch_size = params.get("batch_size")
        if batch_size is not None:
            batch_size = int(batch_size)
            if batch_size <= 0:
                raise RpcError(code=INVALID_PARAMS, message="batch_size must be positive")
        # `verbose` is accepted and ignored: a client's flag must not re-level a
        # daemon shared by every other session. The daemon's own `[daemon]
        # log_level` decides what it writes to its log.

        async with self._index_turn():
            self._require_reconciliation(config)
            completion_scope = RunScope()
            attempt = await self._runtime_write(
                lambda: self._database.run(
                    "daemon:attempt", lambda lease: begin_run_on(lease, RunKind.DAEMON_ONCE)
                ),
                "daemon_run_record_attempt",
            )
            try:
                summary = await self._reconcile_index_request(
                    config=config, source=source, client=client, completion_scope=completion_scope
                )
            except asyncio.CancelledError as error:
                completion_scope.cancel(self._cancelled_run_message())
                await self._report_run_outcome(
                    config,
                    attempt,
                    Cancelled(attempt.record(), self._cancelled_run_message()),
                    error,
                )
                raise
            except Exception as err:
                await self._report_run_outcome(
                    config, attempt, Failed(attempt.record(), str(err)), err
                )
                raise

            persisted = True
            try:
                await self._complete_requested_run(
                    config,
                    attempt,
                    completion_scope.prepare(
                        index_record(RunKind.DAEMON_ONCE, attempt.attempted_at, summary),
                        Publication("nothing"),
                    ),
                    "daemon_run_completion",
                )
            except Exception:
                persisted = False
                logger.exception("daemon_run could not persist success metadata after recovery")

            embed_summary = None
            if embed:
                embed_config = (
                    config
                    if batch_size is None
                    else replace(config, embedding=replace(config.embedding, batch_size=batch_size))
                )
                if self._embed_state is None:
                    self._embed_state = EmbedPhaseState(_config=embed_config)
                try:
                    work = await self._run_embed_batch(embed_config, self._embed_state)
                    embedded = max(0, work.drained) + work.repaired
                    if embedded:
                        embed_summary = {"embedded": embedded}
                except Exception as err:
                    self._embed_state.last_error = f"{type(err).__name__}: {err}"
                    logger.exception("daemon_run enrichment failed")
                    if self._shutdown_event.is_set():
                        raise
            await self._writer_call(
                lambda: _maybe_run_auto_compact(self, config), "daemon_run_auto_compact"
            )
            return DaemonCycleSummary(
                index_summary=summary,
                embed_summary=embed_summary,
                swapped=False,
                record_status_persisted=persisted,
            )

    # ---- Read handlers ----

    async def _run_duckdb_scan(self, operation: Callable[[], Awaitable[Any]]) -> Any:
        """Serialize memory-heavy reads before they own a cursor.

        FIFO admission lets enrichment progress under continuous searches.
        The operation retains the permit through executor cancellation cleanup;
        a waiting RPC still owns its ordinary 30-second request deadline.
        """
        claim = await self._database_admission.acquire(writer=False, scan=True)
        try:
            return await operation()
        finally:
            self._database_admission.release(claim)

    async def _prepare_query_embedding(self, operation: Callable[[], list[float]]) -> list[float]:
        """Model work owns bounded capacity, never a database cursor."""
        await self._query_model_slots.acquire()
        try:
            future = self._jobs.start(JobLane.QUERY_MODEL, "rpc:operation", operation)
        except BaseException:
            self._query_model_slots.release()
            raise

        def finished(completed: asyncio.Future[Any]) -> None:
            self._query_model_slots.release()
            if not completed.cancelled():
                completed.exception()

        future.add_done_callback(finished)
        return await asyncio.shield(future)

    async def _run_readonly(self, fn: Callable[..., Any]) -> Any:
        """Materialize a reviewed raw leaf inside the read owner's lease."""
        return await self._run_readonly_on(lambda lease: lease.call("rpc:execution.run", fn))

    @measured_async(Stage.READ)
    async def _run_readonly_on(self, fn: Callable[[DbLease], Any]) -> Any:
        """Run bounded, independently cancellable reads outside the writer pool."""
        await self._read_slots.acquire()
        execution = self._database.prepare_read()
        try:
            future = self._jobs.start(
                JobLane.READ,
                "rpc:execution.run",
                lambda: self._database.read(
                    execution,
                    "rpc:execution.run",
                    fn,
                ),
            )
        except BaseException:
            self._database.discard_read(execution)
            self._read_slots.release()
            raise
        self._reader_drained.clear()
        self._read_executions.add(execution)

        def finished(_completed: asyncio.Future[Any]) -> None:
            self._read_executions.discard(execution)
            if not self._read_executions:
                self._reader_drained.set()
            self._read_slots.release()

        future.add_done_callback(finished)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            execution.cancel()
            try:
                await asyncio.shield(future)
            except (_ReadAbandoned, ReadCancelled, duckdb.InterruptException):
                pass
            except Exception:
                logger.exception("read cursor failed while handling cancellation")
            raise

    def _run_with_read_cursor_sync(self, fn: Callable[..., Any]) -> Any:
        """Materialize a read inside the private cursor owner."""
        return self._database.read_sync("read_sync", lambda lease: lease.call("read_sync", fn))

    async def _run_readonly_snapshot(self, fn: Callable[..., Any]) -> Any:
        """Keep a multi-query read on one generation of an owned read cursor."""

        return await self._run_readonly_on(
            lambda lease: read_snapshot_on(lease, lambda active: active.call("snapshot:read", fn))
        )

    async def _run_readonly_snapshot_on(self, fn: Callable[[DbLease], Any]) -> Any:
        return await self._run_readonly_on(lambda lease: read_snapshot_on(lease, fn))

    async def _responsive_read(
        self, params: dict[str, Any], operation: Callable[[], Awaitable[Any]]
    ) -> Any:
        budget = SERVER_READ_BUDGET.get() or ReadBudget.start(
            params.get("remaining_read_ms", 2000) / 1000
        )
        token = SERVER_READ_BUDGET.set(budget)
        try:
            async with asyncio.timeout_at(budget.deadline):
                # Restart the whole observation, including live catch-up targets,
                # rather than combining phases from different databases. Every
                # attempt spends the original caller's remaining read budget.
                while budget.remaining() > 0:
                    try:
                        return await operation()
                    except _DatabaseReplaced:
                        continue
                raise TimeoutError
        except TimeoutError as err:
            raise RpcError(code=INTERNAL_ERROR, message="responsive read timed out") from err
        finally:
            SERVER_READ_BUDGET.reset(token)

    async def _cohort_snapshot(
        self,
        key: tuple[object, ...],
        epoch: int,
        fn: Callable[[Any], Any],
        *,
        status: bool = False,
    ) -> Any:
        def check_epoch() -> None:
            if epoch != self._database_epoch:
                raise _DatabaseReplaced(
                    code=INTERNAL_ERROR, message="database replaced during responsive read"
                )

        async def execute(start: Callable[[], None]) -> Any:
            def read(lease: DbLease) -> Any:
                start()
                check_epoch()
                return read_snapshot_on(lease, lambda active: active.call("cohort:read", fn))

            if status:
                async with self._status_count_lock:
                    return await self._run_readonly_on(read)
            return await self._run_readonly_on(read)

        try:
            result = await self._snapshot_cohorts.read((epoch, *key), execute)
        except SnapshotCapacityError as err:
            raise RpcError(code=INTERNAL_ERROR, message=str(err)) from err
        check_epoch()
        return result

    async def _recover_search_shared_conn(self, err: BaseException) -> None:
        await self._recover_shared_conn_locked(err, "search_aborted_txn")

    def _defer_search_fts_repair(self, err: BaseException) -> None:
        """Make missing keyword coverage visible and leave repair to the writer loop."""
        self._keyword_dirty = True
        logger.warning("search found unavailable FTS coverage; background repair queued: %s", err)

    @measured_async(Stage.SEARCH)
    async def _handle_search(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        from recall.services.search import (
            DAEMON_KEYWORD_ACCESS,
            KeywordIndexLockedError,
            resolve_search_mode_on,
            search_on,
        )

        query = params.get("query")
        if not query:
            raise RpcError(code=INVALID_PARAMS, message="query is required")
        source_value = params.get("source")
        source = parse_source(source_value) if source_value else None
        tool = params.get("tool")
        session = params.get("session")
        limit = int(params.get("limit", 20))
        mode_value = params.get("mode")
        mode = parse_search_mode(mode_value) if mode_value else SearchMode.AUTO
        try:
            filters = normalize_search_filters(
                tool=tool,
                role=params.get("role"),
                project=params.get("project"),
                since=params.get("since"),
                host=params.get("host"),
                per_session=params.get("per_session"),
            )
        except ValueError as err:
            raise RpcError(code=INVALID_PARAMS, message=str(err)) from err
        effective_mode = (
            SearchMode.KEYWORD
            if tool
            else await self._run_readonly_on(lambda lease: resolve_search_mode_on(lease, mode))
        )
        timing = search_request.get() or SearchRequest(None, _READ_REQUEST_TIMEOUT)
        query_embedding = None
        if effective_mode in (SearchMode.VECTOR, SearchMode.HYBRID):

            def embed_query() -> list[float]:
                backend = self._get_embed_backend()
                return backend.embed([backend.query_prefix + query])[0]

            timing.enter(SearchPhase.QUERY_EMBEDDING)
            try:
                query_embedding = await self._prepare_query_embedding(embed_query)
            except (ValueError, ImportError, OSError, RuntimeError) as err:
                if mode is not SearchMode.AUTO:
                    raise RuntimeError(f"embedding backend unavailable: {err}") from err
                logger.warning("automatic search using keyword: %s", err)
                effective_mode = SearchMode.KEYWORD

        def _do_search(lease: DbLease) -> Any:
            return search_on(
                lease,
                query=query,
                source=source,
                tool=tool,
                session=session,
                roles=filters.roles,
                project=filters.project,
                since=filters.since,
                host=filters.host,
                per_session=filters.per_session,
                limit=limit,
                mode=effective_mode,
                config=self._config,
                query_embedding=query_embedding,
                keyword_access=DAEMON_KEYWORD_ACCESS,
            )

        async def notify(payload: SearchWaiting | SearchReleased, until: float) -> None:
            if client is None:
                return
            # Advisory I/O spends the existing window, never a new query budget.
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            with suppress(TimeoutError):
                async with asyncio.timeout(min(0.05, remaining)):
                    await client.send_notification("search_progress", dict(payload))

        async def read_search(attempt: int) -> Any:
            if effective_mode in (SearchMode.VECTOR, SearchMode.HYBRID):
                if not self._background_enrichment_idle.is_set():
                    timing.enter(SearchPhase.ENRICHMENT_WAIT)
                    began = time.monotonic()
                    preference_end = began + _SEARCH_ENRICHMENT_WAIT_SECONDS
                    request_end = (
                        timing.started_at + timing.deadline
                        if timing.deadline is not None
                        else float("inf")
                    )
                    await notify(
                        SearchWaiting(
                            request_id=timing.request_id,
                            attempt=attempt,
                            state="waiting",
                            waiting_for="embedding_drain",
                            elapsed_ms=timing.elapsed_ms(),
                            preference_limit_ms=int(_SEARCH_ENRICHMENT_WAIT_SECONDS * 1000),
                        ),
                        min(preference_end, request_end),
                    )
                    reason: Literal["drain_idle", "preference_elapsed"] = "drain_idle"
                    try:
                        async with asyncio.timeout_at(
                            asyncio.get_running_loop().time()
                            + max(0, preference_end - time.monotonic())
                        ):
                            await self._background_enrichment_idle.wait()
                    except TimeoutError:
                        reason = "preference_elapsed"
                    wait_ms = int((time.monotonic() - began) * 1000)
                    timing.enter(SearchPhase.SCAN_ADMISSION)
                    await notify(
                        SearchReleased(
                            request_id=timing.request_id,
                            attempt=attempt,
                            state="released",
                            waiting_for=None,
                            elapsed_ms=timing.elapsed_ms(),
                            wait_ms=wait_ms,
                            reason=reason,
                        ),
                        request_end,
                    )
                timing.enter(SearchPhase.SCAN_ADMISSION)

                async def admitted() -> Any:
                    timing.enter(SearchPhase.READ_QUEUE)
                    return await self._run_readonly_on(_do_search)

                return await self._run_duckdb_scan(admitted)
            timing.enter(SearchPhase.READ_QUEUE)
            return await self._run_readonly_on(_do_search)

        async def read_with_recovery() -> Any:
            try:
                return await read_search(1)
            except KeywordIndexLockedError:
                raise
            except (RuntimeError, duckdb.Error) as err:
                if not _is_recoverable_search_error(err):
                    raise
                if _is_search_fts_missing(err):
                    self._defer_search_fts_repair(err)
                    raise
                if not _search_needs_shared_conn_recovery(err):
                    raise
                timing.enter(SearchPhase.RECOVERY)
                await self._recover_search_shared_conn(err)
                try:
                    return await read_search(2)
                except KeywordIndexLockedError:
                    raise
                except (RuntimeError, duckdb.Error) as retry_err:
                    if _is_search_fts_missing(retry_err):
                        self._defer_search_fts_repair(retry_err)
                    raise

        if self._has_pending_writes():
            waiting_after_flush = await self._save_before_read(
                session=session,
                project=filters.project,
                source=source.value if source is not None else None,
                timeout=_COALESCE_READER_FLUSH_SECONDS,
            )
            await self._notify_flush_incomplete(client, waiting_after_flush)

        read_started_at = time.monotonic()
        try:
            result = await read_with_recovery()
        except KeywordIndexLockedError as err:
            self._record_keyword_read_failure(err.failure)
            details: KeywordIndexLockedDetails = {"kind": "keyword_index_locked", "retryable": True}
            raise RpcError(code=APP_LOCKED, message=str(err), data=details) from err
        if effective_mode is not SearchMode.VECTOR:
            self._record_keyword_read_success(read_started_at)
        return result

    def _record_keyword_read_failure(self, failure: KeywordIndexFailure) -> None:
        """Make a keyword search that met a lock visible in readiness.

        Status reads only this state, never the index, so it stays inside its
        latency floor; the read probe on the raw loop or a later keyword search
        clears it once the index is readable again.
        """
        logger.warning("%s", failure)
        self._keyword_read_gate.fail(
            failure, ceiling_seconds=max(1.0, float(self._config.daemon.fts_debounce))
        )
        self._keyword_read_failed_at = time.monotonic()
        self._schedule_wakeup.set()

    def _record_keyword_read_success(self, started_at: float) -> None:
        # A read that began before the last failure proves nothing about the lock.
        if started_at > self._keyword_read_failed_at:
            self._keyword_read_gate.clear()

    async def _probe_keyword_read(self, *, idle: bool = False) -> bool:
        """Probe idle readability every debounce, or retry on the read gate's backoff.

        SQLite never waits for a lock. Writer admission keeps this daemon's own
        publication from looking like an external reader-excluding lock. Status
        reads only the resulting gate and never runs a probe.
        """
        config = self._config
        if config.fts.backend != "sqlite_sidecar":
            return False
        started_at = time.monotonic()
        if self._keyword_read_gate.error is None:
            if not idle or started_at < self._next_keyword_read_probe_at:
                return False
            self._next_keyword_read_probe_at = started_at + max(1.0, config.daemon.fts_debounce)
            if self._write_lock.locked():
                return False
        elif not self._keyword_read_gate.is_due:
            return False
        from recall.db import sidecar_path
        from recall.db.fts_sidecar import probe_sidecar_read

        try:
            await self._writer_call(
                lambda: probe_sidecar_read(sidecar_path(config.data_dir)),
                "keyword read probe",
                affects_enrichment=False,
                checkpoint_wakeup=False,
            )
        except sqlite3.Error as err:
            self._record_keyword_read_failure(KeywordIndexFailure.of("read failed", err))
            return False
        self._record_keyword_read_success(started_at)
        return self._keyword_read_gate.error is None

    async def _handle_list(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        from recall.core.rpc_params import ListParams
        from recall.services.read_handlers import read_list_on

        selection = ListParams.model_validate(params)
        return await self._run_readonly_on(
            lambda lease: read_list_on(self._config, lease, selection)
        )

    async def _handle_show(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        from recall.core.rpc_params import ShowParams
        from recall.services.read_handlers import ShowSelection

        selection = ShowSelection.prepare(ShowParams.model_validate({"session_id": "", **params}))
        refresh = FreshReadResult(completed=True)
        if selection.params.fresh:
            header = await self._run_readonly_on(selection.header_on)
            refresh = await self._refresh_now(
                [SourcePath(header.source, header.source_path)],
                timeout=self._config.live.fresh_timeout,
            )
        elif self._has_pending_writes():
            waiting_after_flush = await self._save_before_read(
                session=selection.params.session_id,
                session_required=True,
                timeout=_COALESCE_READER_FLUSH_SECONDS,
            )
            await self._notify_flush_incomplete(client, waiting_after_flush)
        return await self._run_readonly_snapshot_on(
            lambda lease: selection.read_on(
                self._config, lease, departed_paths=refresh.departed_paths
            )
        )

    def _parse_stats_filters(self, params: dict[str, Any]) -> StatsFilters:
        try:
            return normalize_stats_filters(
                source=params.get("source"),
                since=params.get("since"),
            )
        except ValueError as err:
            raise RpcError(code=INVALID_PARAMS, message=str(err)) from err

    async def _handle_stats(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        from recall.services.read_handlers import read_overview_on

        filters = self._parse_stats_filters(params)
        return await self._run_readonly_on(
            lambda lease: read_overview_on(
                self._config, lease, source=filters.source, since=filters.since
            )
        )

    async def _handle_stats_tools(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        from recall.services.analytics import tool_usage_on

        filters = self._parse_stats_filters(params)
        return await self._run_readonly_on(
            lambda lease: tool_usage_on(
                lease, source=filters.source, since=filters.since, config=self._config
            )
        )

    async def _handle_stats_bash(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        from recall.services.analytics import bash_breakdown_on, bash_suggestions_on

        filters = self._parse_stats_filters(params)
        suggest = bool(params.get("suggest", False))

        def _do(lease: DbLease) -> Any:
            if suggest:
                sug, skip = bash_suggestions_on(
                    lease, source=filters.source, since=filters.since, config=self._config
                )
                return {"suggestions": sug, "skipped": skip}
            return bash_breakdown_on(
                lease, source=filters.source, since=filters.since, config=self._config
            )

        return await self._run_readonly_on(_do)

    async def _handle_stats_tokens(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        from recall.services.analytics import token_usage_on

        filters = self._parse_stats_filters(params)
        return await self._run_readonly_on(
            lambda lease: token_usage_on(
                lease, source=filters.source, since=filters.since, config=self._config
            )
        )

    async def _handle_stats_usage(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        from dataclasses import asdict

        from recall.services.analytics import usage_by_source_on

        filters = self._parse_stats_filters(params)

        def _do(lease: DbLease) -> Any:
            rows = usage_by_source_on(
                lease, source=filters.source, since=filters.since, config=self._config
            )
            return [asdict(row) for row in rows]

        return await self._run_readonly_on(_do)

    async def _handle_stats_skills(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        from dataclasses import asdict

        from recall.core.time import parse_since
        from recall.services.analytics import skill_usage_on

        since_value = params.get("since")
        since = parse_since(str(since_value)) if since_value else None
        source_values = params.get("source")
        if source_values is None:
            sources = None
        elif isinstance(source_values, list) and all(
            isinstance(value, str) for value in source_values
        ):
            try:
                sources = tuple(dict.fromkeys(parse_source(value) for value in source_values))
            except ValueError as err:
                raise RpcError(code=INVALID_PARAMS, message=str(err)) from err
        else:
            raise RpcError(code=INVALID_PARAMS, message="source must be an array of strings")

        return await self._run_readonly_on(
            lambda lease: asdict(
                skill_usage_on(
                    sources=sources,
                    since=since,
                    config=self._config,
                    lease=lease,
                )
            )
        )

    async def _handle_set_installed_scheduler(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> None:
        from recall.core.types import SchedulerKind
        from recall.services.runtime_state import set_installed_scheduler

        if "scheduler" not in params:
            raise ValueError("scheduler is required")
        value = params["scheduler"]
        scheduler = SchedulerKind(value) if value is not None else None
        if scheduler == SchedulerKind.AUTO:
            raise ValueError("installed scheduler must be launchd, systemd, cron, or null")

        @self._database.unit("write")
        def write(conn: duckdb.DuckDBPyConnection) -> None:
            set_installed_scheduler(conn, scheduler)

        await self._writer_call(write, "installed scheduler")

    async def _handle_daemon_status(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        return await self._responsive_read(params, lambda: self._read_daemon_status(params))

    def _storage_maintenance_running(self) -> bool:
        task = self._storage_maintenance_task
        return task is not None and not task.done()

    def _write_admission(self) -> WriteAdmissionStatus:
        running = self._storage_maintenance_running()
        return {
            "allowed": not running,
            "reason": "storage_maintenance" if running else None,
            "action": "recall.migrate_storage" if running else None,
        }

    def _require_write_admission(self) -> None:
        if self._storage_maintenance_running():
            raise RpcError(
                code=APP_LOCKED,
                message=(
                    "storage maintenance is running; inspect recall.daemon_status before retrying"
                ),
                data={"reason": "storage_maintenance", "action": "recall.migrate_storage"},
            )

    def _storage_progress(self, *, snapshot: bool) -> StorageMaintenanceStatus | None:
        if self._storage_maintenance_task is None:
            return None
        if self._storage_maintenance_running():
            phase: Literal["running", "failed", "succeeded"] = "running"
        elif self._storage_maintenance_error is not None:
            phase = "failed"
        else:
            phase = "succeeded"
        return {
            "phase": phase,
            "snapshot": snapshot,
            "operation_id": (self._storage_plan_snapshot or {}).get("operation_id"),
            "error": self._storage_maintenance_error,
        }

    async def _read_daemon_status(self, params: dict[str, Any]) -> Any:
        from recall.core.semantic_repair import RepairKey
        from recall.db.semantic_repair import read_semantic_repair_status
        from recall.services.coordinator import is_paused, reconciliation_status

        token = params.get("excluded_after")
        if token is not None and not isinstance(token, str):
            raise RpcError(code=INVALID_PARAMS, message="excluded_after must be a string")
        try:
            excluded_after = RepairKey.parse(token) if token is not None else None
        except ValueError as err:
            raise RpcError(code=INVALID_PARAMS, message=str(err)) from err
        storage_snapshot = self._storage_status_snapshot
        if self._storage_maintenance_running() and storage_snapshot is not None:
            if excluded_after is not None:
                raise RpcError(
                    code=APP_LOCKED, message="retry exclusion paging after storage maintenance"
                )
            return {
                **storage_snapshot,
                "reconciliation": {
                    **storage_snapshot["reconciliation"],
                    "paused": is_paused(self._config),
                },
                "storage_maintenance": self._storage_progress(snapshot=True),
                "write_admission": self._write_admission(),
            }

        from recall.services.daemon import daemon_status, fts_rebuild_backoff_status

        limit = int(params.get("limit", 100))
        if not 1 <= limit <= 256:
            raise RpcError(code=INVALID_PARAMS, message="coverage limit must be 1..256")
        runtime = self._watch_runtime
        generation = runtime.observation_generation() if runtime is not None else None

        def read_status(conn: Any) -> Any:
            result = daemon_status(
                config=self._config,
                conn=conn,
                fts_sidecar_startup=self._fts_sidecar_startup,
                service_probes=self._service_probes,
            )
            coverage = reconciliation_status(
                self._config,
                conn=conn,
                limit=limit,
                cursor=_issued_catalog_cursor(conn, params.get("cursor")),
            )
            semantic_repair = read_semantic_repair_status(
                conn, enabled=self._config.daemon.embed, after=excluded_after
            )
            return result, coverage, semantic_repair

        # Embedding counts and raw/keyword coverage must describe the same
        # committed state. A raw publication between independent reads could
        # otherwise make old zero embedding counts appear drained.
        result, coverage, semantic_repair = await self._cohort_snapshot(
            ("status", "final", limit, params.get("cursor"), excluded_after),
            self._database_epoch,
            read_status,
            status=True,
        )
        # Overlay live embed state if available
        from dataclasses import asdict as dc_asdict
        from dataclasses import replace as dc_replace

        binary_version = _package_version()
        # binary_version is None when importlib.metadata can no longer resolve
        # the recall distribution from the daemon's running process. That happens
        # after `uv tool install --reinstall` rewrites the venv out from under
        # the live daemon: package metadata is gone, but the daemon keeps
        # serving until restarted. Treat that missing metadata as drift so the
        # CLI surfaces a restart prompt instead of silently reporting healthy.
        overrides: dict[str, Any] = {
            # Offline status leaves daemon_pid null because a pid file proves
            # no ownership; RPC identifies the process serving this response.
            "daemon_pid": os.getpid(),
            "daemon_version": self._daemon_version,
            "binary_version": binary_version,
            "version_drift": self._daemon_version is not None
            and (binary_version is None or self._daemon_version != binary_version),
            "bloat_ratio": self._last_bloat_ratio,
            "bloat_ratio_threshold": self._config.compaction.bloat_ratio_threshold,
            "bloat_auto_trigger": self._config.compaction.auto_trigger,
            "index_divergence": (
                self._last_index_probe.to_payload() if self._last_index_probe is not None else None
            ),
            "index_verification_probe_reason": self._index_verification_probe_reason,
            "live_fresh_requests": self.live_fresh_requests,
            "live_fresh_timeouts": self.live_fresh_timeouts,
            "follow_subscriptions": self._session_indexed.total_subscriptions,
        }
        from recall.db.connection import resolve_memory_limit_settings

        memory_limit = resolve_memory_limit_settings(self._config)
        overrides.update(
            duckdb_memory_limit_requested=memory_limit.requested,
            duckdb_memory_limit_applied=memory_limit.applied,
            duckdb_memory_limit_clamped=memory_limit.clamped,
        )
        if self._embed_state is not None:
            es: EmbedPhaseState = self._embed_state
            cooldown_count, cooldown_until = es.cooldown_status()
            overrides.update(
                {
                    "embed_model_loaded": es.backend is not None,
                    "embed_last_batch_at": es.last_batch_at if es.last_batch_at > 0 else None,
                    "embed_last_batch_size": es.last_batch_size,
                    "embed_last_batch_duration": es.last_batch_duration,
                    "embed_loop_iterations": es.loop_iterations,
                    "embed_loop_last_iteration_at": es.last_iteration_at or None,
                    "embed_loop_last_trigger": es.last_trigger or None,
                    "embed_loop_stage": es.stage or None,
                    "embed_loop_stage_at": es.stage_at or None,
                    "embed_loop_last_outcome": es.last_outcome or None,
                    "embed_loop_next_interval": es.next_interval,
                    "embed_requested_cycles": es.requested_cycles,
                    "embed_requested_at": es.last_requested_at or None,
                    "embed_requested_stage": es.requested_stage or None,
                    "embed_requested_stage_at": es.requested_stage_at or None,
                    "embed_deferred_reason": es.deferred_reason,
                    "embed_deferred_at": es.deferred_at or None,
                    "embed_last_error": es.reported_error,
                    "embed_cooldown_sessions": cooldown_count,
                    "embed_cooldown_until": cooldown_until,
                }
            )
            # `embed_pending` stays the loop's cached eligible snapshot; the
            # fresh split read above is what readiness is decided on.
            if es.last_pending is not None:
                overrides["embed_pending"] = es.last_pending.total
                overrides["embed_pending_at"] = es.last_pending_at or None
        # Overlay live watch index metrics if available
        if self._watch_metrics is not None:
            from recall.services.watch_metrics import WatchIndexMetrics

            wm: WatchIndexMetrics = self._watch_metrics
            overrides.update(wm.snapshot())
            overrides["watch_recent_events"] = tuple(dc_asdict(e) for e in wm.recent_events())
        if self._watch_runtime is not None:
            overrides.update(fts_rebuild_backoff_status(self._watch_runtime.fts_debouncer))
        overrides["write_admission"] = self._write_admission()
        overrides["storage_maintenance"] = self._storage_progress(snapshot=False)
        result = dc_replace(result, **overrides)
        now = time.monotonic()
        read_starts = [execution.started_at for execution in self._read_executions]
        # Writes the watcher reported that no observation has reached yet. The
        # catalog cannot show them, so every readiness flag waits on them too
        # (REQ-DAEMON-079).
        noticed_pending = runtime.noticed_pending() if runtime is not None else 0
        # Settlement may remove a mark after this snapshot read its old catalog
        # state. Validate both queues, including marks created and settled
        # entirely during collection; an empty final queue alone proves nothing.
        observation_stable = self._watch_runtime is runtime and (
            runtime is None or runtime.observation_generation() == generation
        )
        # The catalog's scan records outlive the process that wrote them, so a
        # restarted daemon has seen nothing written while it was down until it
        # has walked every root itself (REQ-DAEMON-079).
        for row in coverage["coverage"]:
            row["scan_current_process"] = row["configuration"] == "disabled" or (
                row["scan_started_at"] is not None
                and row["scan_started_at"] >= self._process_started_at
            )
        walked_since_start = all(row["scan_current_process"] for row in coverage["coverage"])
        writes_observed = observation_stable and noticed_pending == 0
        raw_indexing_ready = (
            coverage["raw_indexing_ready"] and walked_since_start and writes_observed
        )
        keyword_catalog_ready = coverage["keyword_search_ready"]
        keyword_read_error = self._keyword_read_gate.error
        keyword_publish_error = self._keyword_gate.error
        keyword_publication_blocked = (
            not keyword_catalog_ready and keyword_publish_error is not None
        )
        keyword_coverage_sound = (
            coverage["catalog_scan_complete"]
            and walked_since_start
            and not self._keyword_dirty
            and self._fts_repair_error is None
            and keyword_read_error is None
            and not self._keyword_sync_owed
            and not self._keyword_startup_failed
            and not keyword_publication_blocked
        )
        if not keyword_coverage_sound:
            keyword_search_state = KeywordSearchState.UNREADY
        elif writes_observed and keyword_catalog_ready:
            keyword_search_state = KeywordSearchState.READY
        else:
            keyword_search_state = KeywordSearchState.RECENT_WRITES
        reconciliation: ReconciliationStatus = {
            **coverage,
            "noticed_pending": noticed_pending,
            "coalesced_pending": self._coalesced_waiting_count(),
            "raw_indexing_ready": raw_indexing_ready,
            "keyword_search_ready": keyword_search_state is KeywordSearchState.READY,
            "keyword_search_state": keyword_search_state,
            "keyword_repair_error": self._fts_repair_error or _optional_text(keyword_read_error),
            "keyword_publish_error": _optional_text(keyword_publish_error),
            "paused": is_paused(self._config),
            "runtime_mode": "watch" if self._runtime_watch else "poll",
            "rpc_ready": self._server is not None,
            "live_observation_ready": self._inventory_complete
            and self._active_observation_error is None,
            "active_observation_error": self._active_observation_error,
            # Drained means nothing eligible and nothing held, read at this call:
            # the loop's snapshot is eligible-only and can be minutes old, so it
            # reads 0 while a fresh session waits out its idle hold (REQ-ADAPT-022).
            # Rows not indexed yet are not counted as pending embeddings at all,
            # so enrichment is only drained once raw indexing is (REQ-DAEMON-079).
            "enrichment_ready": not self._config.daemon.embed
            or (
                raw_indexing_ready
                and self._embed_state is not None
                and result.embed_pending_eligible == 0
                and result.embed_pending_held == 0
                and semantic_repair is not None
                and semantic_repair["state"] == "complete"
                and self._embed_state.reported_error is None
            ),
            "semantic_repair": semantic_repair,
            "enrichment_error": self._embed_state.reported_error if self._embed_state else None,
            "enrichment_deferred": self._embed_state.deferred_reason if self._embed_state else None,
            "error": "; ".join(
                error
                for error in (
                    self._inventory_error,
                    runtime.observation_error() if runtime is not None else None,
                )
                if error
            )
            or None,
            "checkpoint_maintenance": dict(self._checkpoint_status),
            "checkpoint_contention_retries": self._checkpoint_contention_retries,
            "wal_pressure_blocked": self._wal_pressure_blocked,
            "activity_hints_saturated": self._activity_hints_saturated,
            "raw_preparation_reserved_bytes": self._raw_reserved_bytes,
            "raw_preparation_historical_reserved_bytes": (self._raw_historical_reserved_bytes),
            "ordinary_read_active": len(read_starts),
            "ordinary_read_oldest_age_seconds": (now - min(read_starts) if read_starts else None),
            "recovery_waiting": len(self._recovery_waiters),
            "recovery_waiting_oldest_age_seconds": (
                now - min(self._recovery_waiters) if self._recovery_waiters else None
            ),
        }
        return {**dc_asdict(result), "reconciliation": reconciliation}

    async def _handle_daemon_pause(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> dict[str, bool]:
        from recall.services.coordinator import set_paused

        generation = self._pause_generation
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _PAUSE_WRITER_WAIT_SECONDS
        try:
            async with asyncio.timeout_at(deadline):
                await self._write_lock.acquire(affects_enrichment=False)
                if loop.time() >= deadline:
                    self._write_lock.release()
                    raise TimeoutError
        except TimeoutError:
            raise RpcError(
                code=APP_LOCKED,
                message="daemon busy: database writer did not drain in time. Retry daemon pause.",
                data={"kind": "daemon_busy", "phase": "pause_writer", "retryable": True},
            ) from None

        try:
            if generation is not self._pause_generation:
                raise RpcError(
                    code=APP_LOCKED,
                    message="Reconciliation pause was superseded by resume.",
                    data={"kind": "reconciliation_pause_superseded", "retryable": False},
                )
            return {"paused": set_paused(self._config, True)}
        finally:
            self._write_lock.release()

    async def _handle_daemon_resume(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> dict[str, bool]:
        from recall.services.coordinator import set_paused

        paused = set_paused(self._config, False)
        self._pause_generation = object()
        self._migration_check_needed = True
        self._empty_raw_schedule = None
        self._raw_wakeup.set()
        self._watch_wakeup.set()
        return {"paused": paused}

    async def _handle_migrate_storage(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> dict[str, Any]:
        from recall.services.index_migration import plan_storage_migration

        if set(params) - {"dry_run", "plan_id"}:
            raise RpcError(code=INVALID_PARAMS, message="unknown storage maintenance parameter")
        dry_run = params.get("dry_run", False)
        expected = params.get("plan_id")
        if not isinstance(dry_run, bool) or (
            expected is not None and not isinstance(expected, str)
        ):
            raise RpcError(code=INVALID_PARAMS, message="dry_run must be boolean; plan_id a string")
        if self._storage_maintenance_running() and self._storage_plan_snapshot is not None:
            if expected is not None and expected != self._storage_maintenance_plan_id:
                raise RpcError(
                    code=INVALID_PARAMS, message="storage maintenance plan changed; inspect again"
                )
            return {
                "schema_version": 1,
                **self._storage_plan_snapshot,
                "status": "running",
                "accepted": False,
                "dry_run": dry_run,
                "error": None,
            }
        plan = await self._run_readonly(lambda conn: plan_storage_migration(conn, self._config))
        task = self._storage_maintenance_task
        running = task is not None and not task.done()
        duplicate = running and expected == self._storage_maintenance_plan_id
        if expected is not None and expected != plan.plan_id and not duplicate:
            raise RpcError(
                code=INVALID_PARAMS, message="storage maintenance plan changed; inspect again"
            )
        migration = plan.migration
        pending = migration.phase != "idle" and migration.storage_target is not None
        accepted = False
        if not dry_run and (migration.storage_eligible or pending or running):
            if self._shutdown_event.is_set():
                raise RpcError(code=APP_LOCKED, message="daemon is shutting down")
            if not running:
                self._storage_status_snapshot = None
                self._storage_plan_snapshot = asdict(plan)
                self._storage_maintenance_error = None
                self._storage_maintenance_plan_id = plan.plan_id

                async def execute() -> None:
                    try:
                        self._storage_status_snapshot = await self._read_daemon_status({})
                        await self._run_storage_maintenance(expected_plan_id=plan.plan_id)
                    except asyncio.CancelledError:
                        raise
                    except Exception as err:
                        self._storage_maintenance_error = f"{type(err).__name__}: {err}"
                        logger.exception(
                            "storage maintenance failed operation=%s", plan.operation_id
                        )
                    finally:
                        self._inventory_wakeup.set()
                        self._raw_wakeup.set()

                # Reserve ownership before snapshot I/O yields to another apply
                # or shutdown; both must observe the same task.
                self._storage_maintenance_task = self._jobs.spawn(
                    "async:handle_migrate_storage", lambda: execute()
                )
                accepted = True
                running = True
        error = self._storage_maintenance_error or (migration.error if pending else None)
        if running:
            state = "running" if pending else "accepted"
        elif error:
            state = "failed"
        elif pending:
            state = "running"
        elif migration.storage_eligible:
            state = "planned"
        else:
            state = "succeeded" if migration.storage_attempt else "unchanged"
        return {
            "schema_version": 1,
            **asdict(plan),
            "status": state,
            "accepted": accepted,
            "dry_run": dry_run,
            "error": error,
        }

    async def _enrichment_writer_call(
        self,
        operation: Callable[[], Any],
        label: str,
        *,
        affects_enrichment: bool = True,
    ) -> Any:
        return await self._writer_call(
            operation, label, affects_enrichment=affects_enrichment, scan=True
        )

    async def _writer_call(
        self,
        operation: Callable[[], Any],
        label: str,
        *,
        checkpoint_wakeup: bool = True,
        affects_enrichment: bool = True,
        scan: bool = False,
        storage_maintenance: bool = False,
    ) -> Any:
        if not storage_maintenance:
            self._require_write_admission()

        def run() -> Any:
            if not storage_maintenance:
                self._require_write_admission()
            try:
                with Span(Stage.WRITER_RUN, label=label):
                    outcome = self._jobs.inline(label, operation)
                    if isinstance(outcome, ObservedFailure):
                        outcome.raise_error()
                        raise AssertionError("failure did not propagate")
                    return outcome.value
            except duckdb.Error as err:
                # Recovery belongs to the failed writer's turn: the next job
                # must never inherit an aborted transaction or invalid handle.
                self._recover_shared_conn(err, label)
                raise

        started = time.monotonic()
        with Span(Stage.WRITER_WAIT, thread_cpu=False):
            await self._write_lock.acquire(affects_enrichment=affects_enrichment, scan=scan)
        try:
            lock_held = time.monotonic()
            result = await self._await_shared_conn_work(
                self._jobs.start(JobLane.WRITER, label, run), label
            )
        finally:
            self._write_lock.release()
        logger.info(
            "writer %s: wait=%.3fs op=%.3fs",
            label,
            lock_held - started,
            time.monotonic() - lock_held,
        )
        if checkpoint_wakeup:
            self._checkpoint_wakeup.set()
        return result

    async def _checkpoint_monitor(self) -> None:
        """Run durability maintenance even while source indexing is paused."""
        from recall.db import checkpoint_wal_if_due
        from recall.db.connection import WAL_CHECKPOINT_HIGH_WATER_BYTES, wal_size_bytes

        while not self._shutdown_event.is_set():
            if self._checkpoint_contention_retries >= 3:
                if self._read_executions:
                    shutdown = self._jobs.spawn(
                        "async:checkpoint_monitor", lambda: self._shutdown_event.wait()
                    )
                    drained = self._jobs.spawn(
                        "async:checkpoint_monitor", lambda: self._reader_drained.wait()
                    )
                    try:
                        await asyncio.wait({shutdown, drained}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        shutdown.cancel()
                        drained.cancel()
                        await asyncio.gather(shutdown, drained, return_exceptions=True)
                    if self._shutdown_event.is_set():
                        break
                self._checkpoint_contention_retries = 0
                self._checkpoint_retry_at = 0.0
                # Historical sources were held back for the checkpoint.
                self._raw_wakeup.set()
            retry_delay = self._checkpoint_retry_at - time.monotonic()
            if retry_delay > 0:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=retry_delay)
                continue
            await self._wait_for_edge(self._checkpoint_wakeup, timeout=_CHECKPOINT_RECHECK_SECONDS)
            self._checkpoint_wakeup.clear()
            if self._shutdown_event.is_set():
                break
            await asyncio.sleep(0)
            try:
                wal_before = wal_size_bytes(self._config.db_path)
            except OSError as err:
                now = time.time()
                self._checkpoint_retry_at = time.monotonic() + self._checkpoint_retry_seconds
                self._checkpoint_status.update(
                    attempts=self._checkpoint_status["attempts"] + 1,
                    running=False,
                    last_started_at=now,
                    last_completed_at=now,
                    last_duration_seconds=0.0,
                    last_wal_bytes_before=None,
                    last_wal_bytes_after=None,
                    last_error=f"{type(err).__name__}: {err}",
                )
                logger.warning("WAL checkpoint inspection failed: %s", err)
                continue
            if wal_before < WAL_CHECKPOINT_HIGH_WATER_BYTES:
                continue
            started = time.monotonic()
            previous_status = dict(self._checkpoint_status)
            self._checkpoint_status.update(
                running=True,
                last_started_at=time.time(),
                last_completed_at=None,
                last_duration_seconds=None,
                last_wal_bytes_before=wal_before,
                last_wal_bytes_after=None,
                last_error=None,
            )
            try:
                result = await self._writer_call(
                    lambda: self._database.call(
                        "database_work",
                        lambda conn: checkpoint_wal_if_due(conn, self._config.db_path),
                    ),
                    "WAL checkpoint maintenance",
                    checkpoint_wakeup=False,
                )
            except asyncio.CancelledError:
                try:
                    cancelled_wal_after: int | None = wal_size_bytes(self._config.db_path)
                except OSError:
                    cancelled_wal_after = None
                self._checkpoint_status.update(
                    running=False,
                    last_completed_at=time.time(),
                    last_duration_seconds=time.monotonic() - started,
                    last_wal_bytes_after=cancelled_wal_after,
                    last_error="checkpoint monitor cancelled after in-flight work completed",
                )
                raise
            except Exception as err:
                try:
                    wal_after: int | None = wal_size_bytes(self._config.db_path)
                except OSError:
                    wal_after = None
                self._checkpoint_retry_at = time.monotonic() + self._checkpoint_retry_seconds
                self._checkpoint_status.update(
                    attempts=self._checkpoint_status["attempts"] + 1,
                    running=False,
                    last_completed_at=time.time(),
                    last_duration_seconds=time.monotonic() - started,
                    last_wal_bytes_after=wal_after,
                    last_error=f"{type(err).__name__}: {err}",
                )
                logger.warning("WAL checkpoint maintenance failed: %s", err)
                continue
            if result.contended:
                self._checkpoint_contention_retries += 1
                self._checkpoint_retry_at = time.monotonic() + self._checkpoint_retry_seconds
                self._wal_pressure_blocked = result.wal_bytes_after >= _WAL_BLOCK_ALL_BYTES
                self._checkpoint_status.update(
                    attempts=self._checkpoint_status["attempts"] + 1,
                    running=False,
                    last_completed_at=time.time(),
                    last_duration_seconds=result.duration_seconds,
                    last_wal_bytes_before=result.wal_bytes_before,
                    last_wal_bytes_after=result.wal_bytes_after,
                    last_error="checkpoint deferred by active read transaction",
                )
                continue
            if result.attempted:
                self._checkpoint_retry_at = 0.0
                self._checkpoint_contention_retries = 0
                self._wal_pressure_blocked = False
                self._raw_wakeup.set()
                self._checkpoint_status.update(
                    attempts=self._checkpoint_status["attempts"] + 1,
                    successes=self._checkpoint_status["successes"] + 1,
                    running=False,
                    last_completed_at=time.time(),
                    last_duration_seconds=result.duration_seconds,
                    last_wal_bytes_before=result.wal_bytes_before,
                    last_wal_bytes_after=result.wal_bytes_after,
                    last_error=None,
                )
            else:
                self._checkpoint_status.clear()
                self._checkpoint_status.update(previous_status)

    def _commit_raw_sources(
        self,
        prepared: tuple[PreparedRawSource, ...],
        config: AppConfig,
        request: RawIndexRequest | None = None,
        *,
        scope: RunScope | None = None,
    ) -> RawCommitResult:
        turn_ctx = self._raw_turn_contexts.get(scope) if scope is not None else None
        if turn_ctx is not None:

            def commit_in_turn(lease: DbLease):
                from recall.services.coordinator import (
                    RawCommitResult,
                    commit_prepared_raw_sources_on,
                    is_paused,
                )

                if is_paused(config):
                    return RawCommitResult()
                migrating_hint = (
                    turn_ctx.migrating
                    if self._migration_generation == turn_ctx.migration_gen
                    else None
                )
                started = time.monotonic()
                result = self._track_duckdb_keyword_write(
                    config,
                    lambda: commit_prepared_raw_sources_on(
                        lease,
                        prepared,
                        config,
                        request=request,
                        run_record=None,
                        attempt_publication=self._keyword_gate.is_due,
                        migrating=migrating_hint,
                        sidecar_session=turn_ctx.sidecar_session,
                        retire_publication=turn_ctx.retire_immediately,
                    ),
                    searchable_changed=lambda result: result.searchable_changed,
                )
                turn_ctx.migrating = result.migration_running
                turn_ctx.migration_gen = self._migration_generation
                self._record_keyword_publication(result.publication, config)
                duration = time.monotonic() - started
                if self._watch_metrics is not None:
                    for source in result.sources:
                        self._watch_metrics.record_index(
                            source.item.source_path,
                            source.item.source,
                            success=source.error is None,
                            duration=duration,
                            error=source.error,
                        )
                return result

            return self._database.run("raw_sources_commit", commit_in_turn)

        scope = scope if scope is not None else RunScope()

        def commit(lease: DbLease):
            from recall.core.types import RunKind
            from recall.services.coordinator import (
                RawCommitResult,
                RawRunRecord,
                commit_prepared_raw_sources_on,
                is_paused,
            )
            from recall.services.run_completion import begin_run_on

            if is_paused(config):
                return RawCommitResult()
            run_kind = RunKind.DAEMON_WATCH if self._runtime_watch else RunKind.DAEMON_SCHEDULED
            attempt = begin_run_on(lease, run_kind)
            started = time.monotonic()
            self._acknowledge_run_keywords(scope)
            result = self._track_duckdb_keyword_write(
                config,
                lambda: commit_prepared_raw_sources_on(
                    lease,
                    prepared,
                    config,
                    request=request,
                    run_record=RawRunRecord(attempt, scope),
                    attempt_publication=self._keyword_gate.is_due,
                ),
                searchable_changed=lambda result: result.searchable_changed,
            )
            self._record_keyword_publication(result.publication, config)
            if result.migration_running:
                lease.call(
                    "index_migration_complete",
                    lambda conn: self._finish_index_migration(conn, config),
                )
            duration = time.monotonic() - started
            if self._watch_metrics is not None:
                for source in result.sources:
                    self._watch_metrics.record_index(
                        source.item.source_path,
                        source.item.source,
                        success=source.error is None,
                        duration=duration,
                        error=source.error,
                    )
            return result

        return self._database.run("raw_sources_commit", commit)

    def _track_duckdb_keyword_write[T](
        self,
        config: AppConfig,
        write: Callable[[], T],
        *,
        searchable_changed: Callable[[T], bool],
    ) -> T:
        if config.fts.backend != "duckdb" or not config.fts.fields:
            return write()
        # Raw and enrichment writes can commit before a later acknowledgement
        # fails. Only a complete result can prove that a clean index stayed current.
        was_dirty = self._keyword_dirty
        self._keyword_dirty = True
        result = write()
        self._keyword_dirty = was_dirty or searchable_changed(result)
        return result

    def _finish_index_migration(
        self,
        conn: duckdb.DuckDBPyConnection,
        config: AppConfig,
        *,
        inventory: tuple[SessionParser, DiscoveryScope] | None = None,
    ) -> IndexMigrationStatus:
        self._migration_generation += 1
        from recall.services.daemon import FtsSidecarStartupResult
        from recall.services.index_migration import maybe_complete_migration

        if config.fts.backend == "duckdb":
            ready = not config.fts.fields or not self._keyword_dirty
        else:
            startup = self._fts_sidecar_startup
            ready = (
                isinstance(startup, FtsSidecarStartupResult)
                and startup.enabled
                and startup.error is None
                and startup.bootstrap_messages_done
                and startup.bootstrap_tool_calls_done
            )
        return maybe_complete_migration(
            conn, config, keyword_index_ready=ready, observer=self._jobs, inventory=inventory
        )

    def _persist_inventory_event(
        self,
        conn: duckdb.DuckDBPyConnection,
        config: AppConfig,
        prepared: PreparedRawCycle,
        generation: int | None,
        *,
        confirmed_count: int | None = None,
    ) -> tuple[int, bool]:
        from recall.services.coordinator import persist_prepared_inventory
        from recall.services.reconciler import InventoryResult

        generation, _ = persist_prepared_inventory(
            prepared,
            generation,
            conn=conn,
            on_enrichment_change=self._invalidate_moved_history,
            confirmed_count=confirmed_count,
        )
        event = prepared.event
        if (
            sys.platform == "darwin"
            and isinstance(event, InventoryResult)
            and event.complete
            and event.finalize_scope
            and event.scope is not None
            and event.scope.source_wide
        ):
            status = self._finish_index_migration(
                conn, config, inventory=(prepared.parser, event.scope)
            )
            return generation, status.phase == "running"
        return generation, False

    @property
    def _keyword_sync_owed(self) -> bool:
        from recall.services.daemon import FtsSidecarSyncDeferred

        return isinstance(self._fts_sidecar_startup, FtsSidecarSyncDeferred)

    @property
    def _keyword_startup_failed(self) -> bool:
        from recall.services.daemon import FtsSidecarStartupResult

        outcome = self._fts_sidecar_startup
        return isinstance(outcome, FtsSidecarStartupResult) and (
            outcome.error is not None
            or (
                outcome.enabled
                and not (outcome.bootstrap_messages_done and outcome.bootstrap_tool_calls_done)
            )
        )

    def _acknowledge_run_keywords(self, scope: RunScope) -> None:
        from recall.services.daemon import FtsSidecarStartupResult

        outcome = self._fts_sidecar_startup
        if (
            isinstance(outcome, FtsSidecarStartupResult)
            and outcome.error is None
            and (
                not outcome.enabled
                or (outcome.bootstrap_messages_done and outcome.bootstrap_tool_calls_done)
            )
            and not any(outcome.reconcile_pending_remaining.values())
            and not self._keyword_dirty
        ):
            scope.keyword_acknowledged()

    def _record_keyword_sync(self, outcome: FtsSidecarSyncOutcome, config: AppConfig) -> None:
        """Keep a keyword index sync's outcome and feed it into the retry gate.

        Runs where the sync ran: at startup before the resident loops, or inside
        keyword repair's writer operation. A deferral owes the sync to keyword
        repair, on the same backoff as a deferred publication (REQ-FTS-SIDECAR-018).
        """
        from recall.services.daemon import FtsSidecarSyncDeferred

        self._fts_sidecar_startup = outcome
        ceiling = max(1.0, float(config.daemon.fts_debounce))
        if isinstance(outcome, FtsSidecarSyncDeferred):
            self._keyword_gate.fail(outcome.error, ceiling_seconds=ceiling)
            self._next_fts_repair_at = self._keyword_gate.due_at
        else:
            self._keyword_gate.record("published", None, ceiling_seconds=ceiling)

    def _record_keyword_publication(self, publication: Publication, config: AppConfig) -> None:
        """Feed a turn's keyword publication into the retry gate and repair schedule.

        Runs inside the writer operation that published, so the next admitted
        writer sees its deferral.
        """
        self._keyword_gate.record(
            publication.outcome,
            publication.error,
            ceiling_seconds=max(1.0, float(config.daemon.fts_debounce)),
        )
        if publication.outcome == "deferred":
            self._next_fts_repair_at = self._keyword_gate.due_at

    async def index_session_now(
        self,
        path: Path,
        *,
        request: RawIndexRequest | None = None,
        await_service: bool = True,
        source: str | None = None,
        completion_scope: RunScope | None = None,
    ) -> None:
        """Serve a known source, or offer a generic path to every eligible parser."""
        from recall.parsers import all_parsers
        from recall.services.watcher import _resolve_parsers_for_path

        if request is not None:
            keys = [SourcePath.resolve(request.parser.source.value, path)]
        elif source is not None:
            keys = [SourcePath.resolve(source, path)]
        else:
            config = self._load_runtime_config()
            async with self._raw_slots:
                parsers = await self._await_shared_conn_work(
                    self._jobs.start(
                        JobLane.WRITER,
                        "resolve_source_parsers",
                        lambda: _resolve_parsers_for_path(str(path), all_parsers(config.sources)),
                    ),
                    "source routing",
                )
            keys = [SourcePath.resolve(parser.source.value, path) for parser in parsers]
            if not keys:
                raise NoParserForPath(f"no parser for {path}")
        await self._index_sessions_now(
            keys, request=request, await_service=await_service, completion_scope=completion_scope
        )

    async def _index_sessions_now(
        self,
        paths: Sequence[SourcePath],
        *,
        request: RawIndexRequest | None = None,
        await_service: bool = True,
        allow_stored_read: bool = False,
        completion_scope: RunScope | None = None,
    ) -> frozenset[SourcePath]:
        from recall.services.coordinator import UnsettledGeneration
        from recall.services.live import refresh_allows_stored_read
        from recall.services.reconciler import READY_LIMIT

        if not 1 <= len(paths) <= READY_LIMIT:
            raise ValueError("fresh batch must contain 1..256 paths")
        keys = tuple(dict.fromkeys(paths))
        assert request is None or len(keys) == 1
        if request is not None:
            # Options cannot join an earlier request, nor overwrite another
            # option-bearing waiter admitted while this one was suspended.
            while (preceding := self._fresh_jobs.get(keys[0])) is not None:
                await self._await_shared_conn_work(preceding, "preceding fresh request")
        else:
            # A live refresh must still be able to retry a park that a daemon
            # cycle treated as already serviced.
            while respecting_parks := tuple(
                self._fresh_jobs[key]
                for key in keys
                if (active := self._raw_requests.get(key)) is not None
                and active.respect_capture_limit_parks
            ):
                await self._await_shared_conn_work(
                    asyncio.gather(*respecting_parks, return_exceptions=True),
                    "preceding daemon cycle source request",
                )
        owned = tuple(key for key in keys if key not in self._fresh_jobs)
        if len(self._fresh_jobs) + len(owned) > READY_LIMIT:
            raise RpcError(code=APP_LOCKED, message="fresh request capacity reached; retry later")
        for key in owned:
            future = asyncio.get_running_loop().create_future()
            self._fresh_jobs[key] = future
            self._fresh_receipts[key] = _ReceiptWindow(self._database_epoch)
            assert len(self._fresh_receipts) == len(self._fresh_jobs) <= READY_LIMIT
            if request is not None:
                self._raw_requests[key] = request

            future.add_done_callback(
                lambda completed, key=key: self._report_source_result(completed, path=key.path)
            )
        # Reserve every path before yielding: overlapping requests share the
        # same target, and capacity is admitted for the entire batch or none.
        futures = tuple(self._fresh_jobs[key] for key in keys)
        if owned:
            jobs = {key: self._fresh_jobs[key] for key in owned}
            task = self._jobs.spawn(
                "async:index_sessions_now",
                lambda: self._index_requested_sources(
                    jobs, request=request, await_service=await_service
                ),
            )
            self._fresh_batches.add(task)
            task.add_done_callback(self._fresh_batches.discard)
        results = await self._await_shared_conn_work(
            asyncio.gather(*futures, return_exceptions=True), "fresh request"
        )
        departed: set[SourcePath] = set()
        for path, result in zip(keys, results, strict=True):
            if allow_stored_read and refresh_allows_stored_read(path.path, result):
                departed.add(path)
                continue
            if isinstance(result, NoParserForPath) and allow_stored_read:
                continue
            if isinstance(result, BaseException):
                raise result
            if completion_scope is not None and isinstance(result, UnsettledGeneration):
                completion_scope.incomplete(result.reason)
        return frozenset(departed)

    def _finish_fresh_job(
        self,
        path: SourcePath,
        future: asyncio.Future[GenerationReceipt],
        result: GenerationReceipt | BaseException,
    ) -> None:
        if future.done():
            assert self._fresh_jobs.get(path) is not future
            return
        assert self._fresh_jobs.get(path) is future
        # Remove ownership before waking anyone. A caller may run before a
        # completion callback and must never join a finished target or spin
        # waiting for that callback to release an option-bearing predecessor.
        self._fresh_jobs.pop(path)
        self._fresh_receipts.pop(path)
        self._raw_requests.pop(path, None)
        if isinstance(result, asyncio.CancelledError):
            future.cancel()
        elif isinstance(result, BaseException):
            future.set_exception(result)
        else:
            future.set_result(result)

    async def _observe_requested_sources(
        self, paths: tuple[SourcePath, ...], cfg: AppConfig, request: RawIndexRequest | None
    ) -> dict[SourcePath, _ObservedSource | OSError | NoParserForPath]:
        """Capture metadata in one preparation slot; publish one catalog transaction."""
        from recall.parsers import all_parsers
        from recall.services.coordinator import capture_path
        from recall.services.reconciler import CapturedSource

        def capture() -> dict[SourcePath, CapturedSource | OSError | NoParserForPath]:
            parsers = {parser.source.value: parser for parser in all_parsers(cfg.sources)}
            captured: dict[SourcePath, CapturedSource | OSError | NoParserForPath] = {}
            for path in paths:
                parser = request.parser if request else parsers.get(path.source)
                assert parser is None or parser.source.value == path.source
                if parser is None:
                    captured[path] = NoParserForPath(f"no parser for {path}")
                    continue
                try:
                    root, resolved, signature = capture_path(parser, path)
                except OSError as err:
                    captured[path] = err
                else:
                    captured[path] = CapturedSource(parser.source.value, root, resolved, signature)
            return captured

        async with self._raw_slots:
            captures = await self._await_shared_conn_work(
                self._jobs.start(JobLane.WRITER, "rpc:capture", capture),
                "source observation",
            )

        @self._database.leased_unit("observe")
        def observe(
            lease: DbLease,
        ) -> dict[SourcePath, _ObservedSource | OSError | NoParserForPath]:
            return lease.call("source:observation", lambda conn: apply_observation(lease, conn))

        def apply_observation(
            lease: DbLease, conn: duckdb.DuckDBPyConnection
        ) -> dict[SourcePath, _ObservedSource | OSError | NoParserForPath]:
            valid = {
                key: item for key, item in captures.items() if isinstance(item, CapturedSource)
            }
            results: dict[SourcePath, _ObservedSource | OSError | NoParserForPath] = {
                key: item for key, item in captures.items() if not isinstance(item, CapturedSource)
            }
            if not valid:
                return results
            catalog = SourceCatalog(conn, clock=time.time)
            keys = tuple((item.source, item.source_path) for item in valid.values())
            with lease.transaction("source:observation") as transaction:
                catalog.observe_batch(
                    [
                        (item.source, item.root_path, item.source_path, item.signature)
                        for item in valid.values()
                    ]
                )
                if request is not None and request.full:
                    catalog.force_reconcile_batch(keys)
                progress = catalog.progress(keys)
                # Another writer turn may have parked the file after inventory
                # read its census. Use the park after merging this observation.
                accepted_parks = frozenset(
                    SourcePath(item.source, item.source_path)
                    for item in progress.values()
                    if request is not None
                    and request.respect_capture_limit_parks
                    and item.capture_limit_parked
                )
                memberships = {
                    member.path: member
                    for member in SourceSelection(
                        tuple(valid), binding_optional=accepted_parks
                    ).inspect_on(transaction)
                }
                pending = []
                for path in valid:
                    key = path.source, path.path
                    item = progress[key]
                    needs_raw_service = not item.current and path not in accepted_parks
                    results[path] = _ObservedSource(item, memberships[path], needs_raw_service)
                    if needs_raw_service:
                        pending.append(key)
                if pending:
                    catalog.retry_now_batch(pending)
            if request is not None:
                request.changed = bool(pending)
            return results

        async with self._raw_turn_lock:
            return await self._writer_call(
                observe, "source observation commit", affects_enrichment=False
            )

    async def _index_requested_sources(
        self,
        jobs: dict[SourcePath, asyncio.Future[GenerationReceipt]],
        *,
        request: RawIndexRequest | None,
        await_service: bool,
    ) -> None:
        from recall.services.coordinator import SettledGeneration, UnsettledGeneration, is_paused

        try:
            cfg = request.config if request is not None else None
            if cfg is None:
                cfg = self._load_runtime_config()
            if is_paused(cfg) or self._shutdown_event.is_set():
                return
            epoch = self._database_epoch
            runtime = self._watch_runtime
            observed_from = runtime.clock.monotonic() if runtime is not None else 0.0
            observations = await self._observe_requested_sources(tuple(jobs), cfg, request)
            pending: dict[SourcePath, _FreshTarget] = {}
            for path, observation in observations.items():
                if isinstance(observation, Exception):
                    self._finish_fresh_job(path, jobs[path], observation)
                    continue
                item = observation.progress
                if epoch != self._database_epoch:
                    return
                if runtime is not None:
                    runtime.settle(path.path, observed_from)
                if not observation.needs_raw_service or not await_service:
                    if observation.needs_raw_service:
                        receipt = UnsettledGeneration(
                            path,
                            item.desired_generation,
                            "source backlog was handed to reconciliation",
                        )
                    elif isinstance(observation.keywords, PendingKeywords):
                        receipt = UnsettledGeneration(
                            path, item.desired_generation, observation.keywords.reason
                        )
                    else:
                        receipt = SettledGeneration(path, item.desired_generation)
                    self._finish_fresh_job(path, jobs[path], receipt)
                else:
                    pending[path] = _FreshTarget(
                        item.source,
                        item.source_path,
                        epoch,
                        item.desired_generation,
                        item.last_serviced_seq,
                    )
            self._raw_wakeup.set()
            loop = asyncio.get_running_loop()
            stall_deadline = loop.time() + _REQUESTED_SERVICE_STALL_SECONDS
            served = self._raw_turns_served
            while pending and not self._shutdown_event.is_set():
                if epoch != self._database_epoch or is_paused(self._load_runtime_config()):
                    return
                self._raw_wakeup.clear()
                worked = await self._serve_raw_turn(limit=min(len(pending), _RAW_TURN_MAX_SOURCES))
                keys = tuple((item.source, item.source_path) for item in pending.values())

                def target_status(lease: DbLease, keys=keys, selected=tuple(pending)):
                    progress = lease.call(
                        "source:target_progress",
                        lambda conn: SourceCatalog(conn, clock=time.time).progress(keys),
                    )
                    membership = SourceSelection(selected).inspect_on(lease)
                    return progress, {entry.path: entry for entry in membership}

                progress, memberships = await self._run_readonly_snapshot_on(target_status)
                for path, target in tuple(pending.items()):
                    item = progress.get((target.source, target.source_path))
                    fulfilled = (
                        target.database_epoch != self._database_epoch
                        or item is None
                        or item.committed_generation >= target.generation
                        or (
                            item.last_error is not None
                            and item.last_serviced_seq > target.serviced_seq
                        )
                    )
                    if fulfilled:
                        window = self._fresh_receipts[path]
                        receipt = (
                            window.covering(target.generation)
                            if window.database_epoch == epoch
                            else None
                        )
                        if epoch != self._database_epoch:
                            receipt = UnsettledGeneration(
                                path,
                                target.generation,
                                "database incarnation changed before settlement",
                            )
                        elif receipt is None:
                            if item is None:
                                reason = "source disappeared before settlement"
                            elif item.committed_generation < target.generation:
                                reason = (
                                    item.last_error or "captured source generation remains pending"
                                )
                            elif item.last_error not in (None, "unsupported"):
                                reason = item.last_error
                            elif isinstance(memberships[path], PendingKeywords):
                                reason = memberships[path].reason
                            else:
                                reason = None
                            receipt = (
                                SettledGeneration(path, target.generation)
                                if reason is None
                                else UnsettledGeneration(path, target.generation, reason)
                            )
                        self._finish_fresh_job(path, jobs[path], receipt)
                        pending.pop(path)
                progressed = (
                    self._raw_turns_served != served
                    or bool(self._raw_claims)
                    or bool(self._raw_batch_claims)
                )
                served = self._raw_turns_served
                if progressed:
                    stall_deadline = loop.time() + _REQUESTED_SERVICE_STALL_SECONDS
                elif pending and loop.time() >= stall_deadline:
                    raise RpcError(
                        code=APP_LOCKED,
                        message=(
                            "the reconciliation scheduler served no source and prepared none for "
                            f"{_REQUESTED_SERVICE_STALL_SECONDS:g}s while {next(iter(pending))} "
                            "is still pending; inspect "
                            "`recall daemon status --json --fields reconciliation`"
                        ),
                    )
                if pending and not worked:
                    # Level-triggered claim release wakes the batch. The bounded
                    # poll also covers retry eligibility without notifications.
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._raw_wakeup.wait(), timeout=0.5)
        except asyncio.CancelledError as err:
            for path, future in jobs.items():
                self._finish_fresh_job(path, future, err)
            raise
        except Exception as err:
            for path, future in jobs.items():
                self._finish_fresh_job(path, future, err)
        finally:
            for path, future in jobs.items():
                self._finish_fresh_job(
                    path,
                    future,
                    UnsettledGeneration(
                        path, None, "selected source was not serviced before departure"
                    ),
                )

    def _sync_coalescer_config(self, config: AppConfig) -> None:
        from recall.services.reconciler import COALESCE_SECONDS, QUIET_SECONDS

        debounce = max(0.0, float(config.daemon.debounce))
        self._commit_coalescer.configure(
            quiet_seconds=min(QUIET_SECONDS, debounce),
            max_seconds=min(COALESCE_SECONDS, 2.0 * debounce),
        )
        if not self._commit_coalescer.enabled:
            self._commit_coalesced_paths.clear()

    def _coalesce_bypass_keys(self) -> set[str]:
        if self._shutdown_event.is_set():
            return set(self._commit_coalesced_paths)
        bypass = {
            source_key(path.source, path.path) for path in (*self._raw_requests, *self._fresh_jobs)
        }
        for key, path in self._commit_coalesced_paths.items():
            if self._session_indexed.has_subscribers(path.path):
                bypass.add(key)
        return bypass

    def _coalesce_mark(
        self,
        path: SourcePath,
        *,
        config: AppConfig,
        fingerprint: object = None,
        immediate: bool = False,
    ) -> bool:
        """Hold an already-captured source until its quiet/max window elapses."""
        self._sync_coalescer_config(config)
        if not self._commit_coalescer.enabled:
            return False
        key = source_key(path.source, path.path)
        if key in self._coalesce_bypass_keys() or self._session_indexed.has_subscribers(path.path):
            return False
        if not self._commit_coalescer.mark(key, fingerprint=fingerprint, immediate=immediate):
            return False
        if self._commit_coalescer.is_held(key):
            self._commit_coalesced_paths[key] = path
            self._observed_captured_pending.pop(key, None)
            self._observed_unindexed_pending.pop(key, None)
            if immediate:
                return False
            due = self._commit_coalescer.ready_at(key)
            if due is not None and (
                self._coalesce_scheduled_at is None or due < self._coalesce_scheduled_at
            ):
                self._coalesce_scheduled_at = due
                self._schedule_wakeup.set()
            return True
        return False

    def _record_observed_pending(
        self, path: SourcePath, *, captured: bool, observed_at: float | None = None
    ) -> tuple[SourcePath, float]:
        """Track a recent pending write that is not held in the coalescer.

        `observed_at` puts one back that could not be saved, without making it newer.
        """
        from recall.services.reconciler import NOTIFICATION_LIMIT

        key = source_key(path.source, path.path)
        target = self._observed_captured_pending if captured else self._observed_unindexed_pending
        other = self._observed_unindexed_pending if captured else self._observed_captured_pending
        other.pop(key, None)
        if key not in target and len(target) >= NOTIFICATION_LIMIT:
            target.pop(next(iter(target)))
        target.pop(key, None)
        newest_at = next(reversed(target.values()))[1] if target else 0.0
        entry = (path, time.monotonic() if observed_at is None else observed_at)
        target[key] = entry
        if entry[1] < newest_at:
            by_age = sorted(target.items(), key=lambda item: item[1][1])
            target.clear()
            target.update(by_age)
        return entry

    def _observed_pending(self, key: str) -> tuple[SourcePath, float] | None:
        return self._observed_captured_pending.get(key) or self._observed_unindexed_pending.get(key)

    def _forget_observed(self, key: str, entry: tuple[SourcePath, float]) -> None:
        """Drop one observed write, unless a newer one has replaced it."""
        for pending in (self._observed_captured_pending, self._observed_unindexed_pending):
            if pending.get(key) is entry:
                del pending[key]

    def _forget_aged_writes(self) -> None:
        """Leave writes that are no longer recent to the catalog's own backlog."""
        recent_since = time.monotonic() - self._config.daemon.live_idle_threshold
        for pending in (self._observed_captured_pending, self._observed_unindexed_pending):
            while pending:
                key, (_, observed_at) = next(iter(pending.items()))
                if observed_at >= recent_since:
                    break
                del pending[key]

    def _release_unclaimed_holds(self) -> None:
        """Stop holding due sessions that the scheduler does not offer, such as deleted ones.

        A due hold wakes the raw loop until a turn claims it.
        """
        for key, path in tuple(self._commit_coalesced_paths.items()):
            if self._commit_coalescer.ready(key):
                self._coalesce_consume(key)
                self._record_observed_pending(path, captured=True)

    def _coalesce_consume(self, key: str) -> None:
        self._commit_coalescer.consume(key)
        self._commit_coalesced_paths.pop(key, None)
        self._observed_captured_pending.pop(key, None)
        self._observed_unindexed_pending.pop(key, None)

    def _claim_recent_write(self, key: str, path: SourcePath) -> _ClaimedWrite | None:
        """Move a session's recent write, if it has one, from pending to being saved."""
        captured = key in self._commit_coalesced_paths or key in self._observed_captured_pending
        recent = captured or key in self._observed_unindexed_pending
        observed = self._observed_pending(key)
        self._coalesce_consume(key)
        if not recent:
            return None
        saving = self._saving_captured_paths if captured else self._saving_unindexed_paths
        saving[key] = path
        return _ClaimedWrite(path, captured, observed[1] if observed is not None else None)

    def _release_recent_write(
        self, key: str, write: _ClaimedWrite | None, *, still_waiting: bool
    ) -> None:
        """End a claim; put the write back, no newer than it was, if it was not saved.

        Readers count it while it is recent; the catalog says when it is tried again.
        """
        self._saving_captured_paths.pop(key, None)
        self._saving_unindexed_paths.pop(key, None)
        if (
            still_waiting
            and write is not None
            and key not in self._commit_coalesced_paths
            and self._observed_pending(key) is None
        ):
            self._record_observed_pending(
                write.path, captured=write.captured, observed_at=write.observed_at
            )

    def _coalesce_clear(self) -> None:
        self._commit_coalescer.clear()
        self._commit_coalesced_paths.clear()
        self._observed_captured_pending.clear()
        self._observed_unindexed_pending.clear()
        self._coalesce_scheduled_at = None

    def _has_pending_writes(self, *, include_unindexed: bool = True) -> bool:
        """Cheap check for any recent write across noticed, observed, held, or saving stages."""
        self._forget_aged_writes()
        if (
            self._commit_coalesced_paths
            or self._flushing_coalesced
            or self._observed_captured_pending
            or self._saving_captured_paths
        ):
            return True
        if include_unindexed and (
            self._flushing_unindexed
            or self._observed_unindexed_pending
            or self._saving_unindexed_paths
        ):
            return True
        runtime = self._watch_runtime
        has_noticed = getattr(runtime, "has_noticed_paths", None)
        return callable(has_noticed) and bool(has_noticed(include_discovered=include_unindexed))

    def _resolve_noticed_source_paths(
        self,
        *,
        paths: Sequence[SourcePath] | None = None,
        limit: int | None = None,
        include_discovered: bool = True,
    ) -> dict[SourcePath, float]:
        runtime = self._watch_runtime
        has_noticed = getattr(runtime, "has_noticed_paths", None)
        if runtime is None or not (
            callable(has_noticed) and has_noticed(include_discovered=include_discovered)
        ):
            return {}
        if paths is not None:
            resolved: dict[SourcePath, float] = {}
            for sp in paths:
                latest = runtime.noticed_at(sp.path, include_discovered=include_discovered)
                if latest is not None:
                    prev = resolved.get(sp)
                    if prev is None or latest > prev:
                        resolved[sp] = latest
            return resolved
        noticed = runtime.noticed_snapshot(limit=limit, include_discovered=include_discovered)
        if not noticed:
            return {}
        from recall.parsers.discovery import current_scope

        scopes = [(parser.source.value, current_scope(parser)) for parser in runtime.parsers]
        resolved = {}
        for path, latest in noticed.items():
            target = Path(path)
            for source_name, scope in scopes:
                if scope.owner(target) is not None:
                    sp = SourcePath(source_name, path)
                    prev = resolved.get(sp)
                    if prev is None or latest > prev:
                        resolved[sp] = latest
                    break
        return resolved

    def _collect_pending_write_stages(
        self,
        *,
        paths: Sequence[SourcePath] | None = None,
        source: str | None = None,
        include_unindexed: bool = True,
    ) -> tuple[list[SourcePath], list[SourcePath]]:
        """Return (being_saved, to_flush) across recent write stages for the requested scope."""
        from recall.services.reconciler import READY_LIMIT

        requested_set = set(paths) if paths is not None else None

        def matches(sp: SourcePath) -> bool:
            if requested_set is not None:
                return sp in requested_set
            if source is not None:
                return sp.source == source
            return True

        being_saved_set: set[SourcePath] = set()
        for sp in self._flushing_coalesced:
            if matches(sp):
                being_saved_set.add(sp)
        for sp in self._saving_captured_paths.values():
            if matches(sp):
                being_saved_set.add(sp)
        if include_unindexed:
            for sp in self._flushing_unindexed:
                if matches(sp):
                    being_saved_set.add(sp)
            for sp in self._saving_unindexed_paths.values():
                if matches(sp):
                    being_saved_set.add(sp)

        pending_latest: dict[SourcePath, float] = {}

        def add_pending(sp: SourcePath, latest: float) -> None:
            if sp in being_saved_set or not matches(sp):
                return
            prev = pending_latest.get(sp)
            if prev is None or latest > prev:
                pending_latest[sp] = latest

        for key, sp in self._commit_coalesced_paths.items():
            latest = self._commit_coalescer.latest_at(key)
            add_pending(sp, latest if latest is not None else 0.0)
        for sp, latest in reversed(self._observed_captured_pending.values()):
            add_pending(sp, latest)
            if paths is None and len(pending_latest) >= READY_LIMIT:
                break
        if include_unindexed:
            for idx, (sp, latest) in enumerate(
                reversed(self._observed_unindexed_pending.values()), start=1
            ):
                add_pending(sp, latest)
                if paths is None and idx >= READY_LIMIT:
                    break
        for sp, latest in self._resolve_noticed_source_paths(
            paths=paths,
            limit=None if paths is not None else READY_LIMIT,
            include_discovered=include_unindexed,
        ).items():
            add_pending(sp, latest)

        if paths is not None:
            order = {sp: idx for idx, sp in enumerate(dict.fromkeys(paths))}
            being_saved = sorted(being_saved_set, key=lambda sp: order[sp])
            to_flush = sorted(
                pending_latest,
                key=lambda sp: (order[sp], -pending_latest[sp]),
            )
        else:
            being_saved = list(being_saved_set)
            to_flush = sorted(pending_latest, key=lambda sp: pending_latest[sp], reverse=True)
        return being_saved, to_flush

    def _pending_writes_waiting_count(
        self,
        *,
        paths: Sequence[SourcePath] | None = None,
        source: str | None = None,
        include_unindexed: bool = True,
        exclude: frozenset[SourcePath] = frozenset(),
    ) -> int:
        being_saved, to_flush = self._collect_pending_write_stages(
            paths=paths, source=source, include_unindexed=include_unindexed
        )
        if not exclude:
            return len(being_saved) + len(to_flush)
        return sum(1 for sp in being_saved if sp not in exclude) + sum(
            1 for sp in to_flush if sp not in exclude
        )

    def _coalesced_waiting_count(
        self,
        *,
        paths: Sequence[SourcePath] | None = None,
        source: str | None = None,
    ) -> int:
        waiting = set(self._commit_coalesced_paths.values()) | self._flushing_coalesced
        if not waiting:
            return 0
        if paths is not None:
            requested = set(paths)
            return sum(1 for sp in waiting if sp in requested)
        if source is not None:
            return sum(1 for sp in waiting if sp.source == source)
        return len(waiting)

    async def _resolve_project_coalesced_paths(
        self,
        project: str,
        *,
        source: str | None = None,
        include_unindexed: bool = True,
    ) -> list[SourcePath]:
        from recall.services.reconciler import READY_LIMIT

        being_saved, to_flush = self._collect_pending_write_stages(
            source=source, include_unindexed=include_unindexed
        )
        candidates = list(dict.fromkeys((*being_saved, *to_flush)))[:READY_LIMIT]
        if not candidates:
            return []
        candidate_paths = tuple(dict.fromkeys(sp.path for sp in candidates))

        def _query(lease: DbLease) -> list[SourcePath]:
            from recall.db.queries import path_set_relation
            from recall.services.search import _project_match_sql

            relation, binding = path_set_relation(candidate_paths)
            sql = (
                "SELECT DISTINCT s.source, s.source_path, "
                f"CASE WHEN {_project_match_sql('ss')} THEN 1 ELSE 0 END AS matched "
                "FROM sessions s "
                "JOIN session_state ss ON ss.session_id = s.id "
                f"WHERE s.source_path IN ({relation})"
            )
            params: list[object] = [project, binding]
            if source is not None:
                sql += " AND s.source = ?"
                params.append(source)
            rows = lease.call(
                "coalesce:project_scope", lambda conn: conn.execute(sql, params).fetchall()
            )
            matched: set[SourcePath] = set()
            known: set[SourcePath] = set()
            for row in rows:
                sp = SourcePath(str(row[0]), str(row[1]))
                known.add(sp)
                if row[2]:
                    matched.add(sp)
            # Project's own sessions first; brand-new unindexed sessions whose project is not yet
            # in the catalog follow when allowed; sessions known to belong to other projects stay
            # untouched.
            if not include_unindexed:
                return [sp for sp in candidates if sp in matched]
            return [sp for sp in candidates if sp in matched] + [
                sp for sp in candidates if sp not in known
            ]

        return await self._run_readonly_on(_query)

    async def _filter_captured_paths(
        self, candidates: Sequence[SourcePath], *, include_unindexed: bool
    ) -> _SaveSelection:
        """Decide with one catalog lookup which candidates a read saves now.

        A session whose last save failed is not saved before its retry time comes,
        so frequent reads cannot repeat a failing parse; it stays pending. One whose
        file is gone by then has no line left to wait for.
        """
        unheld = [
            sp
            for sp in candidates
            if source_key(sp.source, sp.path) not in self._commit_coalesced_paths
        ]
        if not unheld:
            return _SaveSelection(list(candidates), stored=frozenset(candidates))
        keys = tuple((sp.source, sp.path) for sp in unheld)

        def _query(lease: DbLease) -> tuple[set[SourcePath], set[SourcePath], set[SourcePath]]:
            progress = lease.call(
                "coalesce:captured_check",
                lambda conn: SourceCatalog(conn, clock=time.time).progress(keys),
            )
            now = time.time()
            never_stored: set[SourcePath] = set()
            backing_off: set[SourcePath] = set()
            gone: set[SourcePath] = set()
            for sp in unheld:
                item = progress.get((sp.source, sp.path))
                if item is None or item.committed_generation == 0:
                    never_stored.add(sp)
                if item is not None and item.next_retry_at > now:
                    (gone if _is_gone(sp.path) else backing_off).add(sp)
            return never_stored, backing_off, gone

        never_stored, backing_off, gone = await self._run_readonly_on(_query)
        for sp in gone:
            self._coalesce_consume(source_key(sp.source, sp.path))
        uncounted = gone if include_unindexed else gone | never_stored
        return _SaveSelection(
            [sp for sp in candidates if sp not in uncounted and sp not in backing_off],
            stored=frozenset(sp for sp in candidates if sp not in never_stored),
            uncounted=frozenset(uncounted),
        )

    async def _notify_flush_incomplete(
        self, client: ClientConnection | None, waiting_sessions: int
    ) -> None:
        if client is None or waiting_sessions <= 0:
            return
        window_seconds = max(1, round(self._commit_coalescer.max_seconds))
        with suppress(TimeoutError):
            async with asyncio.timeout(0.05):
                await client.send_notification(
                    "flush_incomplete",
                    {
                        "waiting_sessions": waiting_sessions,
                        "window_seconds": window_seconds,
                    },
                )

    async def _save_before_read(
        self,
        *,
        session: str | None = None,
        session_required: bool = False,
        project: str | None = None,
        source: str | None = None,
        timeout: float,
        include_unindexed: bool = True,
    ) -> int:
        """Save recent writes in a read's scope; return how many of its sessions still wait.

        Finding the scope and saving share `timeout`. Neither decides whether the
        read is answered: only a fatal database error is raised (REQ-RESIL-011).
        A session no lookup knows widens the scope to every recent write, one of
        which may be its first, unless `session_required`.
        """
        deadline = time.monotonic() + timeout
        paths: list[SourcePath] | None = None
        try:
            async with asyncio.timeout(timeout):
                if session:
                    from recall.services.sessions import resolve_session_header_on

                    try:
                        header = await self._run_readonly_on(
                            lambda lease: resolve_session_header_on(lease, session)
                        )
                    except ValueError:
                        if session_required:
                            return 0
                    else:
                        paths = [SourcePath(header.source, header.source_path)]
                elif project:
                    paths = await self._resolve_project_coalesced_paths(
                        project, source=source, include_unindexed=include_unindexed
                    )
        except Exception as err:
            self._report_unsaved(err, "looking up which sessions to save")
            waiting = self._pending_writes_waiting_count(
                source=source, include_unindexed=include_unindexed
            )
            return min(waiting, 1) if session else waiting
        return await self._flush_coalesced(
            paths=paths,
            source=source if paths is None else None,
            timeout=deadline - time.monotonic(),
            include_unindexed=include_unindexed,
        )

    def _report_unsaved(self, err: Exception, operation: str) -> None:
        """Log why a read goes on without some lines; raise `err` if the database is dead."""
        if self._stop_on_fatal_db(err, "save before read"):
            raise err
        logger.warning("read continues without the newest lines: %s failed: %r", operation, err)

    async def _flush_coalesced(
        self,
        *,
        paths: Sequence[SourcePath] | None = None,
        source: str | None = None,
        timeout: float,
        allow_during_shutdown: bool = False,
        include_unindexed: bool = True,
    ) -> int:
        """Save recent pending writes for matching sessions within `timeout`.

        Covers noticed, observed, held, and in-flight writes under one shared
        budget and returns the number of matching sessions still waiting. A session
        that cannot be saved stays pending and does not keep the others from being tried.
        When `include_unindexed` is False (e.g. `live`), transcripts the catalog
        has never stored are never indexed or counted.
        """
        from recall.services.coordinator import is_paused
        from recall.services.reconciler import READY_LIMIT

        if timeout <= 0 or (not allow_during_shutdown and self._shutdown_event.is_set()):
            return self._pending_writes_waiting_count(
                paths=paths, source=source, include_unindexed=include_unindexed
            )
        if is_paused(self._load_runtime_config()):
            return self._pending_writes_waiting_count(
                paths=paths, source=source, include_unindexed=include_unindexed
            )

        deadline = time.monotonic() + timeout
        being_saved, to_flush = self._collect_pending_write_stages(
            paths=paths, source=source, include_unindexed=include_unindexed
        )
        selection = _SaveSelection([], stored=frozenset())
        if to_flush:
            try:
                async with asyncio.timeout(timeout):
                    selection = await self._filter_captured_paths(
                        to_flush[:READY_LIMIT], include_unindexed=include_unindexed
                    )
            except Exception as err:
                self._report_unsaved(err, "looking up which sessions are stored")

        # First await any matching paths already being saved (in-flight flush or raw turn).
        if being_saved:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._pending_writes_waiting_count(
                    paths=paths,
                    source=source,
                    include_unindexed=include_unindexed,
                    exclude=selection.uncounted,
                )
            wait_batch = tuple(dict.fromkeys(being_saved))[:READY_LIMIT]
            task = self._jobs.spawn(
                "async:flush_coalesced_wait",
                lambda: self._index_sessions_now(wait_batch, allow_stored_read=True),
            )
            try:
                await asyncio.wait_for(asyncio.shield(task), remaining)
            except TimeoutError:
                logger.debug(
                    "reader flush timed out waiting on %d in-flight paths", len(wait_batch)
                )
                task.add_done_callback(self._consume_refresh_result)
                return self._pending_writes_waiting_count(
                    paths=paths,
                    source=source,
                    include_unindexed=include_unindexed,
                    exclude=selection.uncounted,
                )
            except asyncio.CancelledError:
                task.add_done_callback(self._consume_refresh_result)
                raise
            except Exception as err:
                self._report_unsaved(err, "waiting for sessions being saved")

        # Save remaining noticed, observed, and held paths one at a time, most recently
        # written first (or in requested project/session order), so budget expiry commits
        # the highest-priority sessions and leaves the rest untouched.
        for path in selection.to_save:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.debug("reader flush budget exhausted with paths still waiting")
                break
            key = source_key(path.source, path.path)
            is_captured = path in selection.stored
            # Off hold but still pending: a claimed turn, or this save, ends that.
            self._commit_coalescer.flush((key,))
            self._commit_coalesced_paths.pop(key, None)
            entry = self._observed_pending(key) or self._record_observed_pending(
                path, captured=is_captured
            )
            flushing_set = self._flushing_coalesced if is_captured else self._flushing_unindexed
            flushing_set.add(path)

            async def run_one(
                target: SourcePath = path,
                bucket: set[SourcePath] = flushing_set,
                key: str = key,
                entry: tuple[SourcePath, float] = entry,
            ) -> frozenset[SourcePath]:
                try:
                    departed = await self._index_sessions_now((target,), allow_stored_read=True)
                finally:
                    bucket.discard(target)
                # No turn claimed it: it was already stored, or there is nothing to store.
                self._forget_observed(key, entry)
                return departed

            task = self._jobs.spawn("async:flush_coalesced", run_one)
            try:
                await asyncio.wait_for(asyncio.shield(task), remaining)
            except TimeoutError:
                logger.debug("reader flush timed out on %s", path.path)
                task.add_done_callback(self._consume_refresh_result)
                break
            except asyncio.CancelledError:
                task.add_done_callback(self._consume_refresh_result)
                raise
            except Exception as err:
                self._report_unsaved(err, f"saving {path.path}")

        return self._pending_writes_waiting_count(
            paths=paths,
            source=source,
            include_unindexed=include_unindexed,
            exclude=selection.uncounted,
        )

    async def _flush_coalesced_on_shutdown(self) -> None:
        """Commit coalesced updates on graceful shutdown within a bounded window."""
        from recall.services.coordinator import is_paused

        if not self._commit_coalesced_paths:
            return
        if is_paused(self._load_runtime_config()):
            return
        released = self._commit_coalescer.flush()
        self._commit_coalesced_paths.clear()
        if not released:
            return
        deadline = time.monotonic() + _COALESCE_SHUTDOWN_FLUSH_SECONDS
        self._flushing_shutdown_coalesced = True
        try:
            for flushed in range(len(released)):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "shutdown coalesced flush budget exhausted with %d/%d sources remaining; "
                        "continuing shutdown because pending observations are already durable in "
                        "source_files and will commit on next start",
                        len(released) - flushed,
                        len(released),
                    )
                    break
                try:
                    worked = await asyncio.wait_for(
                        self._serve_raw_turn(allow_during_shutdown=True),
                        timeout=remaining,
                    )
                except TimeoutError:
                    # Safe to continue shutdown: every coalesced source's observation was
                    # persisted to source_files before it entered the coalescer, so the next
                    # daemon start will pick up and commit any remaining pending rows.
                    logger.warning(
                        "shutdown coalesced flush timed out with %d/%d sources remaining; "
                        "continuing shutdown because pending observations are durable in "
                        "source_files",
                        len(released) - flushed,
                        len(released),
                    )
                    break
                except Exception as err:
                    # Safe to continue shutdown: observations are already durable in
                    # source_files and transcripts remain on disk, so skipping the remaining
                    # best-effort flush cannot lose data and allows clean DB close.
                    logger.warning(
                        "shutdown coalesced flush failed after %d/%d sources (%s); "
                        "continuing shutdown because pending observations are durable in "
                        "source_files",
                        flushed,
                        len(released),
                        err,
                    )
                    break
                if not worked:
                    break
        finally:
            self._flushing_shutdown_coalesced = False

    @measured_async(Stage.RAW_TURN, process_cpu=True)
    async def _serve_raw_turn(
        self, *, allow_during_shutdown: bool = False, limit: int = _RAW_TURN_MAX_SOURCES
    ) -> bool:
        """Claim briefly, prepare independently, and publish through the sole writer.

        `limit` bounds the sources one turn serves. A caller that waits for its own
        sources passes their number, so it never waits out a batch of others
        (REQ-RECON-025).
        """
        from functools import partial as bind

        from recall.db.source_files import source_key
        from recall.parsers import all_parsers
        from recall.services.coordinator import (
            RawCommitResult,
            UnsettledSource,
            is_paused,
            prepare_raw_sources_on,
            raw_eligible_roots,
            select_raw_sources,
        )

        self._raw_rescan_at = time.monotonic() + _RAW_RETRY_SECONDS
        self._raw_retry_at = None
        async with self._raw_slots:
            async with self._raw_turn_lock:
                config = self._load_runtime_config()
                if is_paused(config):
                    self._empty_raw_schedule = None
                    return False
                if not allow_during_shutdown and self._shutdown_event.is_set():
                    return False
                self._sync_coalescer_config(config)
                parsers = {parser.source.value: parser for parser in all_parsers(config.sources)}
                active = self._active_source_paths(config)
                epoch = self._database_epoch
                eligible_roots = raw_eligible_roots(parsers)
                requested = tuple(self._raw_requests) + tuple(self._fresh_jobs)
                waiting = self._commit_coalescer.waiting(bypass=self._coalesce_bypass_keys())
                claimed = tuple(self._raw_claims) + tuple(self._raw_batch_claims) + waiting
                claimed_set = frozenset(claimed)

                token_before = self._database.snapshot_token()
                live_idle_threshold = float(config.daemon.live_idle_threshold)
                cached_empty = self._empty_raw_schedule
                if (
                    token_before is not None
                    and cached_empty is not None
                    and cached_empty[0] == epoch
                    and cached_empty[1] == token_before
                    and cached_empty[2] == eligible_roots
                    and cached_empty[3] == requested
                    and cached_empty[4] == claimed_set
                    and cached_empty[5] == live_idle_threshold
                    and (cached_empty[6] is None or time.time() < cached_empty[6])
                ):
                    self._raw_retry_at = cached_empty[6]
                    self._raw_rescan_at = time.monotonic() + _RAW_IDLE_RESCAN_SECONDS
                    return False

                def select_and_begin(
                    lease: DbLease,
                ) -> tuple[tuple[ScheduledSource, ...], RunAttempt | None, bool]:
                    from recall.core.types import RunKind
                    from recall.services.index_migration import migration_running
                    from recall.services.run_completion import begin_run_on

                    def _select(conn: duckdb.DuckDBPyConnection) -> tuple[ScheduledSource, ...]:
                        self._raw_scheduler.last_next_retry_at = None
                        self._raw_scheduler.last_has_more_due = False
                        found = select_raw_sources(
                            parsers,
                            conn=conn,
                            scheduler=self._raw_scheduler,
                            active_paths=active,
                            limit=limit,
                            max_bytes=_RAW_TURN_MAX_BYTES,
                            active_since_ns=int(
                                (time.time() - config.daemon.live_idle_threshold) * 1e9
                            ),
                            requested_paths=requested,
                            excluded_keys=claimed,
                            can_admit=lambda item, priority: self._raw_candidate_admitted(
                                item.source,
                                is_active=item.is_active,
                                priority=priority,
                            ),
                        )
                        self._raw_retry_at = self._raw_scheduler.last_next_retry_at
                        if not found and not self._raw_scheduler.last_has_more_due:
                            self._raw_rescan_at = time.monotonic() + _RAW_IDLE_RESCAN_SECONDS
                        return found

                    found = lease.call("database_work", _select)
                    if not found:
                        return found, None, False
                    run_kind = (
                        RunKind.DAEMON_WATCH if self._runtime_watch else RunKind.DAEMON_SCHEDULED
                    )
                    attempt = begin_run_on(lease, run_kind)
                    migrating = lease.call("index_migration:running", migration_running)
                    return found, attempt, migrating

                selected, turn_attempt, turn_migrating = await self._writer_call(
                    lambda: self._database.run("raw_scheduling", select_and_begin),
                    "raw scheduling",
                    affects_enrichment=False,
                    checkpoint_wakeup=False,
                )
                if not selected:
                    if not self._raw_scheduler.last_has_more_due:
                        self._release_unclaimed_holds()
                        token_after = self._database.snapshot_token()
                        if token_after is not None and epoch == self._database_epoch:
                            self._empty_raw_schedule = (
                                epoch,
                                token_after,
                                eligible_roots,
                                requested,
                                claimed_set,
                                live_idle_threshold,
                                self._raw_retry_at,
                            )
                    return False
                assert turn_attempt is not None
                self._empty_raw_schedule = None
                queue: deque[ScheduledSource] = deque(selected)
                wake_after_turn = self._raw_scheduler.last_has_more_due or bool(self._raw_claims)
                current_scheduled = queue.popleft()
                current_item = current_scheduled.source
                current_key: str | None = source_key(current_item.source, current_item.source_path)
                assert len(self._raw_claims) < 2
                claimed_writes: dict[str, _ClaimedWrite] = {}
                for scheduled in selected:
                    path = SourcePath(scheduled.source.source, scheduled.source.source_path)
                    key = source_key(path.source, path.path)
                    assert key not in self._raw_claims and key not in self._raw_batch_claims
                    write = self._claim_recent_write(key, path)
                    if write is not None:
                        claimed_writes[key] = write
                    if key != current_key:
                        self._raw_batch_claims[key] = path
                self._raw_claims[current_key] = self._reserve_raw_preparation(
                    current_item, historical=not current_scheduled.is_active
                )

            from collections import Counter as _Counter

            from recall.db.fts_sidecar import sidecar_path
            from recall.db.fts_sidecar_stage import (
                KeywordKey,
                Publication,
                SidecarPublicationSession,
            )
            from recall.services.coordinator import (
                RawRunRecord,
                RawSourceOutcome,
                SettledGeneration,
                UnsettledGeneration,
                _report_raw_failure,
                complete_raw_turn_on,
            )

            turn_scope = RunScope()
            turn_sidecar = (
                SidecarPublicationSession(sidecar_path(config.data_dir))
                if config.fts.backend == "sqlite_sidecar"
                else None
            )
            turn_ctx = _RawTurnContext(
                attempt=turn_attempt,
                migrating=turn_migrating,
                migration_gen=self._migration_generation,
                sidecar_session=turn_sidecar,
            )
            self._raw_turn_contexts[turn_scope] = turn_ctx
            turn_started = time.monotonic()
            turn_prepared: list[PreparedRawSource] = []
            turn_sources: list[RawSourceOutcome] = []
            turn_changed = 0
            turn_searchable_changed = False
            turn_applied: _Counter[KeywordKey] = _Counter()
            turn_pub_commits = 0
            turn_pub_outcome: Literal["published", "deferred", "skipped", "nothing"] = "nothing"
            turn_pub_error: KeywordIndexFailure | None = None
            turn_completed = False
            try:
                while True:
                    assert current_key is not None
                    item = current_scheduled.source
                    item_path = SourcePath(item.source, item.source_path)
                    request = self._raw_requests.get(item_path)
                    item_config = (
                        request.config
                        if request is not None and request.config is not None
                        else config
                    )
                    item_parsers = (
                        {**parsers, item.source: request.parser} if request is not None else parsers
                    )
                    prepared = await self._await_shared_conn_work(
                        self._jobs.start(
                            JobLane.WRITER,
                            "prepare_raw_sources",
                            bind(
                                prepare_raw_sources_on,
                                (item,),
                                item_parsers,
                                full=request is not None and request.full,
                                observer=self._jobs,
                            ),
                        ),
                        "raw preparation",
                    )
                    retire_now = item_path in self._fresh_jobs
                    turn_ctx.retire_immediately = retire_now

                    def _commit_one(
                        prepared=prepared,
                        item_config=item_config,
                        request=request,
                    ):
                        return self._writer_call(
                            lambda: (
                                self._commit_raw_sources(
                                    prepared, item_config, request, scope=turn_scope
                                )
                                if epoch == self._database_epoch
                                else RawCommitResult()
                            ),
                            "raw commit",
                        )

                    result = await _commit_one()
                    still_waiting = any(
                        isinstance(outcome, UnsettledSource) and outcome.error != "unsupported"
                        for outcome in result.sources
                    )
                    if epoch == self._database_epoch and result.sources:
                        turn_prepared.extend(prepared)
                        turn_sources.extend(result.sources)
                        turn_changed += result.changed
                        turn_searchable_changed = (
                            turn_searchable_changed or result.searchable_changed
                        )
                        pub = result.publication
                        turn_pub_commits += pub.commits
                        if not retire_now and pub.applied:
                            turn_applied.update(pub.applied)
                        if pub.outcome == "deferred":
                            turn_pub_outcome = "deferred"
                            if turn_pub_error is None:
                                turn_pub_error = pub.error
                        elif pub.outcome == "skipped" and turn_pub_outcome != "deferred":
                            turn_pub_outcome = "skipped"
                        elif pub.outcome == "published" and turn_pub_outcome == "nothing":
                            turn_pub_outcome = "published"
                        if retire_now:
                            window = self._fresh_receipts.get(item_path)
                            if window is not None and window.database_epoch == epoch:
                                cap = prepared[0]
                                src = result.sources[0]
                                reason = None
                                if cap.error is not None or cap.result is None:
                                    reason = cap.error or "source capture is missing"
                                elif not cap.result.reached_end or any(
                                    d.kind != "unsupported_record" for d in cap.result.diagnostics
                                ):
                                    reason = "a selected parser capture is incomplete"
                                elif isinstance(src, UnsettledSource):
                                    reason = src.reason
                                elif pub.outcome in {"deferred", "skipped"}:
                                    reason = (
                                        "keyword publication for the selected scope is unresolved"
                                    )
                                window.record(
                                    SettledGeneration(item_path, cap.item.desired_generation)
                                    if reason is None
                                    else UnsettledGeneration(
                                        item_path, cap.item.desired_generation, reason
                                    )
                                )
                        await self._publish_session_indexed(item.source_path, source=item.source)
                    self._note_raw_turn_served()

                    async with self._raw_turn_lock:
                        reservation = self._raw_claims.pop(current_key)
                        self._release_raw_preparation(reservation)
                        self._release_recent_write(
                            current_key,
                            claimed_writes.get(current_key),
                            still_waiting=still_waiting,
                        )
                        current_key = None
                        if not queue:
                            break
                        config = self._load_runtime_config()
                        if (
                            is_paused(config)
                            or (not allow_during_shutdown and self._shutdown_event.is_set())
                            or epoch != self._database_epoch
                        ):
                            wake_after_turn = True
                            break
                        queued_paths = {
                            SourcePath(entry.source.source, entry.source.source_path)
                            for entry in queue
                        }
                        if (
                            self._fresh_jobs
                            and self._raw_slots.locked()
                            and any(path not in queued_paths for path in self._fresh_jobs)
                        ):
                            wake_after_turn = True
                            break
                        # Promote any session a waiting reader asked for to run next.
                        urgent = set(self._fresh_jobs) | set(self._raw_requests)
                        if urgent:
                            for idx, entry in enumerate(queue):
                                entry_path = SourcePath(
                                    entry.source.source, entry.source.source_path
                                )
                                if entry_path in urgent:
                                    if idx > 0:
                                        del queue[idx]
                                        queue.appendleft(entry)
                                    break
                        next_scheduled = queue[0]
                        if not self._raw_candidate_admitted(
                            next_scheduled.source,
                            is_active=next_scheduled.is_active,
                        ).admitted:
                            wake_after_turn = True
                            break
                        current_scheduled = queue.popleft()
                        current_key = source_key(
                            current_scheduled.source.source,
                            current_scheduled.source.source_path,
                        )
                        self._raw_batch_claims.pop(current_key, None)
                        assert current_key not in self._raw_claims and len(self._raw_claims) < 2
                        self._raw_claims[current_key] = self._reserve_raw_preparation(
                            current_scheduled.source,
                            historical=not current_scheduled.is_active,
                        )

                if epoch == self._database_epoch:
                    combined_pub = Publication(
                        turn_pub_outcome,
                        dict(turn_applied),
                        turn_pub_commits,
                        turn_pub_error,
                    )
                    turn_duration = time.monotonic() - turn_started
                    run_record = RawRunRecord(turn_attempt, turn_scope)

                    def _complete_turn() -> tuple[GenerationReceipt, ...]:
                        def _finish(lease: DbLease) -> tuple[GenerationReceipt, ...]:
                            if epoch != self._database_epoch:
                                return ()
                            self._acknowledge_run_keywords(turn_scope)
                            receipts = complete_raw_turn_on(
                                lease,
                                config=config,
                                prepared=tuple(turn_prepared),
                                sources=tuple(turn_sources),
                                changed=turn_changed,
                                searchable_changed=turn_searchable_changed,
                                duration=turn_duration,
                                publication=combined_pub,
                                run_record=run_record,
                            )
                            if turn_ctx.migrating:
                                lease.call(
                                    "index_migration_complete",
                                    lambda conn: self._finish_index_migration(conn, config),
                                )
                            return receipts

                        return self._database.run("raw_turn_complete", _finish)

                    worker = self._jobs.spawn(
                        "raw turn complete",
                        lambda: self._writer_call(
                            _complete_turn,
                            "raw turn complete",
                            affects_enrichment=False,
                            checkpoint_wakeup=False,
                        ),
                    )
                    receipts = await self._await_run_completion(
                        worker, turn_scope, "raw turn complete"
                    )
                    turn_completed = True
                    if epoch == self._database_epoch:
                        for receipt in receipts:
                            window = self._fresh_receipts.get(receipt.path)
                            if window is not None and window.database_epoch == epoch:
                                window.record(receipt)
                return True
            except BaseException as origin:
                wake_after_turn = True
                if not turn_completed and epoch == self._database_epoch:
                    if isinstance(origin, asyncio.CancelledError):
                        turn_scope.cancel("cancelled: raw producer was interrupted")
                    run_record = RawRunRecord(turn_attempt, turn_scope)
                    failure = origin
                    with suppress(BaseException):
                        await self._writer_call(
                            lambda failure=failure, run_record=run_record: self._database.run(
                                "raw_turn_failure",
                                lambda lease: _report_raw_failure(
                                    lease, config, run_record, failure
                                ),
                            ),
                            "raw turn failure",
                            affects_enrichment=False,
                            checkpoint_wakeup=False,
                        )
                raise
            finally:
                self._raw_turn_contexts.pop(turn_scope, None)
                if turn_sidecar is not None:
                    turn_sidecar.close()
                # Executor cancellation is drained before this point, so the
                # reservation includes prepared-but-uncommitted payloads too.
                if current_key is not None:
                    reservation = self._raw_claims.pop(current_key)
                    self._release_raw_preparation(reservation)
                    self._release_recent_write(
                        current_key, claimed_writes.get(current_key), still_waiting=True
                    )
                if queue:
                    for queued in queue:
                        q_key = source_key(queued.source.source, queued.source.source_path)
                        self._raw_batch_claims.pop(q_key, None)
                        self._release_recent_write(
                            q_key, claimed_writes.get(q_key), still_waiting=True
                        )
                    wake_after_turn = True
                if (
                    wake_after_turn
                    or self._raw_claims
                    or self._raw_batch_claims
                    or self._fresh_jobs
                ):
                    self._raw_wakeup.set()

    async def _refresh_now(self, paths: Sequence[SourcePath], *, timeout: float) -> FreshReadResult:
        """Await one bounded batch of captured generations within one shared budget.

        Returns completion and the source departures observed by this request.
        The budget spans the whole request, not each path: a fleet listing of
        twenty sessions must answer in `live.fresh_timeout`, not twenty times it.

        A path that runs out of budget is left running rather than cancelled.
        `index_session_now` holds the write lock across its executor work and
        `_await_shared_conn_work` only honours cancellation once that work
        finishes (REQ-RESIL-021), so cancelling would extend the wait instead of
        bounding it -- and abandoning the lock mid-statement is the very
        interleaving REQ-RESIL-021 rules out. Shielding lets the answer return on time while
        the index completes on its own.

        Unclaimed or departed sources retain their stored rows and departure
        observation: one unavailable transcript must not deny the rest of the
        listing its refresh. Other failures still propagate.
        """
        if timeout <= 0:
            raise ValueError("fresh timeout must be positive")
        if not paths:
            return FreshReadResult(completed=True)
        self.live_fresh_requests += 1
        task = self._jobs.spawn(
            "async:refresh_now", lambda: self._index_sessions_now(paths, allow_stored_read=True)
        )
        try:
            departed = await asyncio.wait_for(asyncio.shield(task), timeout)
        except TimeoutError:
            logger.info("fresh read timed out with %s paths still indexing", len(paths))
            self.live_fresh_timeouts += 1
            task.add_done_callback(self._consume_refresh_result)
            return FreshReadResult(completed=False)
        except asyncio.CancelledError:
            task.add_done_callback(self._consume_refresh_result)
            raise
        return FreshReadResult(completed=True, departed_paths=departed)

    @staticmethod
    def _consume_refresh_result(task: asyncio.Task[frozenset[SourcePath]]) -> None:
        if not task.cancelled():
            task.exception()

    def _report_source_result(self, task: asyncio.Future[GenerationReceipt], *, path: str) -> None:
        """Report once per coalesced source job, even after every waiter leaves.

        Missing source paths are normal while projects move. Other failures
        retain their traceback; fatal database invalidation stops the daemon
        (REQ-RESIL-011). Reporting never changes what awaiting callers receive.
        """
        if task.cancelled():
            return
        err = task.exception()
        if err is None:
            return
        if isinstance(err, NoParserForPath):
            logger.debug("fresh read skipped unparseable path %s", path)
            return
        if self._stop_on_fatal_db(err, "fresh_index"):
            return
        if (
            isinstance(err, FileNotFoundError)
            and err.filename is not None
            and Path(err.filename) == Path(path)
        ):
            logger.info("fresh index source disappeared: %s", path)
            return
        logger.warning(
            "fresh index failed: %s",
            path,
            exc_info=(type(err), err, err.__traceback__),
        )

    async def _publish_session_indexed(self, path: str, *, source: str | None = None) -> None:
        """Announce that a transcript's new rows are committed and readable.

        The high-water read is skipped when nothing is listening for this path:
        the drain loop calls this for every path it indexes, and an idle daemon
        must not pay for a query no one reads.
        """
        if not self._session_indexed.has_subscribers(path):
            return
        from recall.services.live import session_indexed_event

        event = await self._run_readonly(
            lambda conn: session_indexed_event(path, source=source, conn=conn)
        )
        self._session_indexed.publish(event)

    async def _handle_live_sessions(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        """Serve the live set joined to the index (REQ-LIVE-001).

        The live set exists only in watch mode, so a daemon without one reports
        `watching: false` rather than an empty list: it cannot tell a caller
        that nothing is active, only that it is not in a position to know.
        """
        from recall.services.live import LiveSessionsView, live_session_rows

        runtime = self._watch_runtime
        if runtime is None:
            return LiveSessionsView(
                watching=False,
                idle_threshold_seconds=float(self._config.daemon.live_idle_threshold),
            )
        members = runtime.live_set.members()
        rows = await self._run_readonly(lambda conn: live_session_rows(members, conn=conn))
        return LiveSessionsView(
            watching=True,
            idle_threshold_seconds=float(runtime.config.daemon.live_idle_threshold),
            sessions=rows,
        )

    async def _handle_live(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        return await self._responsive_read(params, lambda: self._read_live(params, client))

    async def _read_live(self, params: dict[str, Any], client: ClientConnection | None) -> Any:
        """Serve `recall live` rows (REQ-LIVE-002).

        `watching` identifies the notification accelerator. Poll observations
        still establish activity; coverage and continuation make incomplete or
        filtered pages explicit.
        """
        from recall.services.coordinator import catalog_scan_complete
        from recall.services.live import (
            live_fresh_catch_up_paths,
            live_metadata_coverage,
            live_roster_query,
            live_view_page,
        )
        from recall.services.live_session_set import LiveRoster
        from recall.services.session_ids import resolve_session_identifier

        runtime = self._watch_runtime
        # Capture raw membership once, as the watch set can change while a
        # fresh request catches up. Each database snapshot resolves its paths.
        member_paths = runtime.live_set.paths() if runtime is not None else ()
        include_idle = bool(params.get("all", False))
        source_value = params.get("source")
        source = parse_source(source_value).value if source_value else None
        project = params.get("project")
        host_value = params.get("host")
        host = str(host_value) if host_value is not None else None
        limit = int(params.get("limit", 50))
        if not 1 <= limit <= 256:
            raise RpcError(code=INVALID_PARAMS, message="limit must be 1..256")
        cursor = params.get("cursor")
        if cursor is not None and not isinstance(cursor, str):
            raise RpcError(code=INVALID_PARAMS, message="live page cursor must be a string")
        epoch = self._database_epoch
        key = (
            "live",
            limit,
            cursor,
            include_idle,
            source,
            project,
            host,
            params.get("session"),
            tuple(sorted(member_paths)),
            len(member_paths),
            runtime is not None,
        )

        refresh = FreshReadResult(completed=True)

        def read(conn: Any, *, probe: bool = False) -> Any:
            from datetime import UTC

            now = datetime.now(UTC)
            session_id = (
                resolve_session_identifier(conn, params["session"], source=source, host=host).id
                if params.get("session") is not None
                else None
            )
            # Probe and final are distinct snapshots; a link can retarget
            # between them. Page and coverage share this resolved roster.
            watched_paths = LiveRoster.from_paths(member_paths)
            options = {
                "watched_paths": watched_paths,
                "include_idle": include_idle,
                "now": now,
                "idle_window_seconds": float(self._config.live.idle_window),
                "active_window_seconds": float(self._config.daemon.live_idle_threshold),
                "source": source,
                "project": project,
                "host": host,
            }
            page = live_view_page(
                conn=conn,
                limit=limit,
                cursor=cursor,
                local_host=default_session_host(),
                session_id=session_id,
                _hydrate_turn=not probe,
                departed_paths=refresh.departed_paths,
                **options,
            )
            if probe:
                return _LiveProbe(page)
            coverage = live_metadata_coverage(
                conn,
                query=live_roster_query(session_id=session_id, **options),
                watched_count=watched_paths.member_count,
                catalog_scan_complete=catalog_scan_complete(self._config, conn=conn),
            )
            return _LiveResponse(page, coverage, runtime is not None)

        # `--fresh` catches up already-indexed behind rows on this page, then
        # re-reads. Never-indexed rows stay on the coordinator. Reading first
        # keeps the catch-up set exact. The probe needs membership and freshness,
        # so leave turn payloads and coverage for the final response snapshot.
        if bool(params.get("fresh", False)):
            probe = await self._cohort_snapshot(
                (*key, "probe"), epoch, lambda conn: read(conn, probe=True)
            )
            behind = live_fresh_catch_up_paths(probe.page.sessions)
            if behind:
                budget = SERVER_READ_BUDGET.get()
                assert budget is not None
                timeout = min(
                    self._config.live.fresh_timeout,
                    _ROSTER_CATCH_UP_SECONDS,
                    budget.remaining(reserve=_FINAL_SNAPSHOT_RESERVE_SECONDS),
                )
                if timeout > 0:
                    refresh = await self._refresh_now(behind, timeout=timeout)
        elif self._has_pending_writes(include_unindexed=False):
            budget = SERVER_READ_BUDGET.get()
            flush_timeout = (
                min(
                    _COALESCE_READER_FLUSH_SECONDS,
                    budget.remaining(reserve=_FINAL_SNAPSHOT_RESERVE_SECONDS),
                )
                if budget is not None
                else _COALESCE_READER_FLUSH_SECONDS
            )
            waiting_after_flush = await self._save_before_read(
                session=params.get("session"),
                project=project if isinstance(project, str) else None,
                source=source,
                timeout=flush_timeout,
                include_unindexed=False,
            )
            await self._notify_flush_incomplete(client, waiting_after_flush)

        return await self._cohort_snapshot((*key, "final", refresh.departed_paths), epoch, read)

    async def _handle_live_mark(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        """Record the writer pid a harness hook stamped on a session (REQ-LIVE-008).

        The write goes through the daemon like every other one, so the hook
        never takes the database lock itself and never blocks the harness it
        runs inside. Nothing here requires the session to be indexed: a
        `SessionStart` hook fires before the first byte is written, and a mark
        that had to wait for an index pass would be absent exactly when the
        session is most interesting.
        """
        from recall.services.live_marks import pid_alive, upsert_live_mark
        from recall.services.session_ids import resolve_session_identifier

        session_id = params.get("session")
        if not session_id:
            raise RpcError(code=INVALID_PARAMS, message="session is required")
        source_value = params.get("source")
        try:
            source = parse_source(source_value).value if source_value else None
        except ValueError as err:
            raise RpcError(code=INVALID_PARAMS, message=str(err)) from err
        try:
            pid = int(params["pid"])
        except (KeyError, TypeError, ValueError) as err:
            raise RpcError(code=INVALID_PARAMS, message="pid must be an integer") from err
        if pid <= 0:
            raise RpcError(code=INVALID_PARAMS, message="pid must be positive")
        from recall.core.time import utcnow_naive

        host = default_session_host()
        marked_at = utcnow_naive()

        @self._database.unit("_write")
        def _write(conn: duckdb.DuckDBPyConnection) -> tuple[str, str, str | None]:
            try:
                identity = resolve_session_identifier(
                    conn, str(session_id), source=source, host=host
                )
            except UnknownSessionError:
                # SessionStart can run before the transcript exists.
                mark_source = source or "claude_code"
                source_id = str(session_id)
                source_path = None
            else:
                if not identity.source_session_id:
                    raise ValueError(f"session has no source session id: {identity.id}")
                mark_source = identity.source
                source_id = identity.source_session_id
                source_path = identity.source_path
            upsert_live_mark(
                conn,
                source=mark_source,
                source_session_id=source_id,
                host=host,
                pid=pid,
                marked_at=marked_at,
            )
            return mark_source, source_id, source_path

        mark_source, source_id, source_path = await self._writer_call(_write, "live mark")
        if source_path is not None and pid_alive(pid):
            self._note_source_activity(source_path)
        return {
            "marked": True,
            "source": mark_source,
            "source_session_id": source_id,
            "host": host,
            "pid": pid,
            "marked_at": marked_at,
        }

    async def _handle_show_follow(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        """Stream a session's new messages until a deadline (REQ-LIVE-004/011).

        The stream reads from its **own** cursor and lets the rows decide what
        is new; the event only says when to look. The channel's slot is depth
        one, so two writes landing back to back collapse into a single wake, and
        a follower that trusted the event's `high_water_idx` would drop the
        message in between.

        The frame is bounded by the caller's own cursor, the same way
        `show --after` is: what landed since the last wake is small, and a
        deliberate replay from far back is the caller's choice to make.

        Closing is evented on both conditions that can end a stream -- the next
        indexed event and the daemon shutting down -- so a follower on a 60s
        deadline does not hold shutdown open for the rest of it.
        """
        from recall.services.live import decode_cursor, encode_cursor
        from recall.services.live_events import live_path_key
        from recall.services.sessions import resolve_session_header_on

        if client is None:
            raise RpcError(
                code=INVALID_PARAMS,
                message="follow requires a streaming connection",
            )
        session_id = params.get("session_id")
        if not session_id:
            raise RpcError(code=INVALID_PARAMS, message="session_id is required")
        timeout = float(params.get("timeout", DEFAULT_FOLLOW_TIMEOUT))
        if timeout <= 0:
            raise RpcError(code=INVALID_PARAMS, message="timeout must be positive")
        include_tools = bool(params.get("tools", False))
        after = params.get("after")

        try:
            header = await self._run_readonly_on(
                lambda lease: resolve_session_header_on(lease, session_id)
            )
        except ValueError as err:
            err_msg = str(err)
            if err_msg.startswith(("session not found", "session not indexed")):
                raise RpcError(code=APP_NOT_FOUND, message=err_msg) from err
            raise
        resolved_id = header.id
        path = header.source_path

        epoch = await self._follow_epoch(resolved_id, path)
        if after is not None:
            try:
                supplied_cursor = decode_cursor(str(after))
                cursor_session, last_idx = supplied_cursor
            except ValueError as err:
                raise RpcError(code=INVALID_PARAMS, message=str(err)) from err
            if cursor_session != resolved_id:
                raise RpcError(
                    code=INVALID_PARAMS,
                    message=f"cursor belongs to another session: {cursor_session}",
                )
            if (supplied_cursor.content_epoch or 0) != epoch:
                return {
                    "event": "closed",
                    "reason": "content_rewritten",
                    "cursor_reset": True,
                    "cursor": encode_cursor(resolved_id, -1, epoch),
                }
        else:
            # Follow from here. A caller that wanted the history behind it would
            # have passed the cursor naming where to start.
            last_idx = await self._follow_high_water(resolved_id)

        runtime = self._watch_runtime
        watched_key = live_path_key(path)
        watching = runtime is not None and any(
            live_path_key(str(member.path)) == watched_key for member in runtime.live_set.members()
        )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        reason = "timeout"
        with self._session_indexed.subscribe(path) as subscription:
            if self._has_pending_writes():
                await self._flush_coalesced(
                    paths=[SourcePath(header.source, path)],
                    timeout=_COALESCE_READER_FLUSH_SECONDS,
                )
            while True:
                messages, observed_epoch = await self._follow_snapshot(
                    resolved_id, path, after_idx=last_idx, tools=include_tools
                )
                if observed_epoch != epoch:
                    epoch = observed_epoch
                    last_idx = -1
                    reason = "content_rewritten"
                    break
                if messages:
                    last_idx = messages[-1].idx
                    await client.send_notification(
                        "live.delta",
                        {
                            "event": "delta",
                            "cursor": encode_cursor(resolved_id, last_idx, epoch),
                            "messages": _serialize(messages),
                        },
                    )
                if self._shutdown_event.is_set():
                    reason = "daemon_stopped"
                    break
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                if await self._wait_for_delta_or_stop(subscription, timeout=remaining):
                    reason = "daemon_stopped"
                    break

        return {
            "event": "closed",
            "reason": reason,
            "cursor_reset": reason == "content_rewritten",
            "cursor": encode_cursor(resolved_id, last_idx, epoch),
            "watching": watching,
        }

    async def _follow_epoch(self, session_id: str, path: str) -> int:
        from recall.services.live import catalog_progress_for_session

        def read(conn: Any) -> int:
            progress = catalog_progress_for_session(conn, session_id=session_id, source_path=path)
            return progress.content_epoch if progress else 0

        return await self._run_readonly(read)

    async def _follow_snapshot(
        self, session_id: str, path: str, *, after_idx: int, tools: bool
    ) -> Any:
        from recall.services.live import catalog_progress_for_session
        from recall.services.sessions import load_session_tail_on

        def read(lease: DbLease) -> Any:
            progress = lease.call(
                "follow:catalog",
                lambda conn: catalog_progress_for_session(
                    conn, session_id=session_id, source_path=path
                ),
            )
            messages = load_session_tail_on(
                lease, session_id, after_idx=after_idx, tools=tools, config=self._config
            ).messages
            return messages, progress.content_epoch if progress else 0

        return await self._run_readonly_snapshot_on(read)

    async def _follow_delta(self, session_id: str, *, after_idx: int, tools: bool) -> list[Any]:
        """Messages indexed after `after_idx`, read fresh at each wake.

        A method rather than a closure over the stream's loop variable: the
        cursor is what decides the window, so it is passed, not captured.
        """
        from recall.services.sessions import load_session_tail_on

        return await self._run_readonly_snapshot_on(
            lambda lease: (
                load_session_tail_on(
                    lease,
                    session_id,
                    after_idx=after_idx,
                    tools=tools,
                    config=self._config,
                ).messages
            )
        )

    async def _follow_high_water(self, session_id: str) -> int:
        """Highest message idx currently indexed, or -1 for a session with none.

        -1 rather than 0 so `after_idx > -1` selects the whole session, matching
        what `encode_cursor` writes for an empty one.
        """
        from recall.services.sessions import load_session_tail_on

        messages = await self._run_readonly_snapshot_on(
            lambda lease: (
                load_session_tail_on(lease, session_id, tail=1, config=self._config).messages
            )
        )
        return messages[-1].idx if messages else -1

    async def _wait_for_delta_or_stop(self, subscription: Any, *, timeout: float) -> bool:
        """Wait for the next indexed event or for shutdown. True means shutdown.

        Both are events, so both are awaited as events. Polling `_shutdown_event`
        between indexed events would make a quiet follower's exit depend on how
        often the session it watches happens to be written to.
        """
        waiters = {
            asyncio.ensure_future(subscription.wait(timeout=timeout)),
            asyncio.ensure_future(self._shutdown_event.wait()),
        }
        try:
            done, _pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()
        for waiter in done:
            with suppress(asyncio.CancelledError, Exception):
                waiter.result()
        return self._shutdown_event.is_set()

    async def _handle_check_indexes(
        self, params: dict[str, Any], client: ClientConnection | None
    ) -> Any:
        """Run the index/table divergence probe live on a read cursor (REQ-RESIL-018)."""
        from recall.db.maintenance import probe_index_divergence

        sample = _resolve_probe_sample(params.get("sample"))
        epoch = self._disk_full_epoch
        report = await self._run_readonly(lambda conn: probe_index_divergence(conn, sample=sample))
        if self._disk_full_epoch == epoch:
            self._last_index_probe = report
        return report.to_payload()

    # ---- Connection handling ----

    def _connection_protocol(self) -> asyncio.StreamReaderProtocol:
        reader = _PeerStreamReader()
        return _PeerStreamProtocol(
            reader, lambda _reader, writer: self._handle_connection(reader, writer)
        )

    async def _handle_connection(
        self, reader: _PeerStreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self._active_connections >= _MAX_CONNECTIONS:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            return
        task = asyncio.current_task()
        assert task is not None
        self._client_tasks.add(task)
        self._active_connections += 1
        client = ClientConnection(writer)
        try:
            while not self._shutdown_event.is_set():
                try:
                    line = await asyncio.wait_for(reader.readline(), timeout=1.0)
                except TimeoutError:
                    if reader.at_eof():
                        break
                    continue
                if not line:
                    break
                self._last_request_time = asyncio.get_running_loop().time()
                await self._process_request(line, writer, client, reader=reader)
        except ConnectionResetError:
            pass
        except Exception as err:
            logger.error("connection handler error: %s", err)
        finally:
            self._client_tasks.discard(task)
            self._active_connections -= 1
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    async def _wait_for_request_end(
        self,
        departure: asyncio.Event | None,
        *,
        timeout: float | None,
        cancel_on_shutdown: bool,
        timing: SearchRequest | None = None,
    ) -> str:
        """Await peer departure or the read deadline without reading input.

        Streams own shutdown: a connected stream must finish its terminal
        response before the connection loop closes its writer. Reads and
        resumable writes retain their shutdown cancellation boundary.
        """
        waiters: dict[asyncio.Task[bool], str] = {}
        if departure is not None:
            waiters[self._jobs.spawn("async:wait_for_request_end", lambda: departure.wait())] = (
                "disconnect"
            )
        if cancel_on_shutdown:
            waiters[
                self._jobs.spawn("async:wait_for_request_end", lambda: self._shutdown_event.wait())
            ] = "shutdown"
        try:
            async with asyncio.timeout(timeout):
                if not waiters:
                    await asyncio.Future()
                done, _pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                return waiters[done.pop()]
        except TimeoutError:
            if timing is not None:
                timing.freeze()
            return "timeout"
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    async def _run_request_handler(
        self,
        method: str,
        handler: MethodHandler,
        params: dict[str, Any],
        client: ClientConnection,
        reader: _PeerStreamReader | None,
        *,
        timeout: float | None,
        request_id: object = None,
    ) -> Any:
        """Cancel a handler on deadline or peer departure and drain its cleanup."""
        timing = (
            SearchRequest(request_id, timeout)
            if method in {"recall.search", "recall.search_filtered"}
            else None
        )

        async def invoke() -> Any:
            token = search_request.set(timing)
            try:
                return await handler(params, client)
            finally:
                search_request.reset(token)

        request = self._jobs.spawn(method, lambda: invoke())
        departure = None
        if reader is not None:
            departure = reader.input_closed if method in _STREAMING_METHODS else reader.disconnected
        request_end = self._jobs.spawn(
            "async:run_request_handler",
            lambda: self._wait_for_request_end(
                departure,
                timeout=timeout,
                cancel_on_shutdown=method in _BOUNDED_READ_METHODS
                or method in _WATCHED_WRITE_METHODS,
                timing=timing,
            ),
        )
        try:
            done, _pending = await asyncio.wait(
                {request, request_end}, return_when=asyncio.FIRST_COMPLETED
            )
            if request in done:
                return request.result()
            reason = request_end.result()
            snapshot = timing.freeze() if timing is not None and reason == "timeout" else None
            cleanup_started = time.monotonic()
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            cleanup_ms = int((time.monotonic() - cleanup_started) * 1000)
            if reason in {"disconnect", "shutdown"}:
                raise ClientDisconnected(method)
            assert timeout is not None, "a handler with no deadline cannot time out"
            message = f"{method} timed out after {timeout:g} seconds"
            if snapshot is not None:
                message += (
                    f" (phase: {snapshot.phase.value}; "
                    f"largest phase: {snapshot.largest_phase.value})"
                )
            raise RpcError(
                code=INTERNAL_ERROR,
                message=message,
                data=snapshot.details(timeout, cleanup_ms) if snapshot is not None else None,
            )
        finally:
            request.cancel()
            request_end.cancel()
            await asyncio.gather(request, request_end, return_exceptions=True)

    async def _process_request(
        self,
        line: bytes,
        writer: asyncio.StreamWriter,
        client: ClientConnection,
        *,
        reader: _PeerStreamReader | None = None,
    ) -> None:
        request_id: Any = None
        try:
            data = json.loads(line)
        except json.JSONDecodeError as err:
            await self._send_error(writer, None, PARSE_ERROR, f"parse error: {err}")
            return

        if not isinstance(data, dict) or data.get("jsonrpc") != "2.0":
            await self._send_error(writer, None, INVALID_REQUEST, "invalid JSON-RPC 2.0 request")
            return

        request_id = data.get("id")
        method = data.get("method")
        params = data.get("params", {})

        if not isinstance(method, str):
            await self._send_error(writer, request_id, INVALID_REQUEST, "method must be a string")
            return

        if not isinstance(params, dict):
            await self._send_error(writer, request_id, INVALID_PARAMS, "params must be an object")
            return

        handler = self._methods.get(method)
        if handler is None:
            await self._send_error(
                writer,
                request_id,
                METHOD_NOT_FOUND,
                f"method not found: {method}",
            )
            return

        try:
            if method in _WATCHED_WRITE_METHODS and not _departure_ends_write(method, params):
                logger.info(
                    "%s runs to completion whether or not its client stays: "
                    "watch mode cannot resume this work (REQ-RPC-018)",
                    method,
                )
                result = await self._jobs.observe_async(method, lambda: handler(params, client))
            else:
                # Every request, including a silent stream, shares the peer's
                # lifetime. Only ordinary reads own the fixed read deadline;
                # streams and writes keep their own completion conditions.
                timeout = _READ_REQUEST_TIMEOUT if method in _BOUNDED_READ_METHODS else None
                result = await self._run_request_handler(
                    method, handler, params, client, reader, timeout=timeout, request_id=request_id
                )
            try:
                await self._send_result(writer, request_id, result)
            except (BrokenPipeError, ConnectionError) as err:
                # A write that ran on for a departed client has nobody to
                # answer. Only the send is guarded: a connection failure raised
                # by the handler itself is the caller's error to hear.
                logger.info("client for %s departed before its result: %s", method, err)
        except ClientDisconnected:
            # A streaming handler noticed its peer is gone. There is nobody to
            # answer, and the handler's own cleanup already ran on the way out,
            # so this is a clean end to the request rather than an error.
            logger.info("client disconnected during %s", method)
        except Exception as err:
            error, unexpected = _request_error(err)
            if unexpected:
                # Mirror _fail_on_watch_task_exit: answer the client (best
                # effort), then stop so the scheduler restarts us with a fresh
                # DB instance. The shutdown decision lives in a finally because
                # the client that exposes a wedged DB is exactly the one likely
                # to have timed out and disconnected — a failed error-send must
                # not leave the daemon wedged (REQ-RESIL-011).
                self._note_oom(err, method)
                try:
                    await self._send_error(writer, request_id, error.code, error.message)
                finally:
                    self._stop_on_fatal_db(err, method)
            else:
                await self._send_error(
                    writer,
                    request_id,
                    error.code,
                    error.message,
                    error.data,
                    host_message=error.host_message,
                )

    async def _send_result(
        self, writer: asyncio.StreamWriter, request_id: Any, result: Any
    ) -> None:
        if isinstance(result, _LiveResponse):
            # Only the per-request metadata differs among this frozen cohort's
            # replies. Encode the bounded roster once on its read worker.
            metadata = json.dumps(
                {"jsonrpc": "2.0", "id": request_id, "_config_fp": self._config_fp},
                separators=(",", ":"),
            ).encode("utf-8")
            writer.write(metadata[:-1] + b',"result":' + result.encoded + b"}\n")
            await writer.drain()
            return
        response: dict[str, Any] = {
            "jsonrpc": "2.0",
            "result": _serialize(result),
            "id": request_id,
            "_config_fp": self._config_fp,
        }
        line = json.dumps(response, separators=(",", ":")) + "\n"
        writer.write(line.encode("utf-8"))
        await writer.drain()

    async def _send_error(
        self,
        writer: asyncio.StreamWriter,
        request_id: Any,
        code: int,
        message: str,
        data: Any = None,
        *,
        host_message: HostMessage | None = None,
    ) -> None:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = _serialize(data)
        response: dict[str, Any] = {
            "jsonrpc": "2.0",
            "error": error,
            "id": request_id,
        }
        if host_message is not None:
            response["_host_message"] = host_message.model_dump(mode="json")
        line = json.dumps(response, separators=(",", ":")) + "\n"
        writer.write(line.encode("utf-8"))
        await writer.drain()

    # ---- PID / socket management ----

    def _write_pid_file(self) -> None:
        create_private_dir(self._pid_path.parent)
        self._pid_path.write_text(str(os.getpid()), encoding="utf-8")

    def _remove_pid_file(self) -> None:
        self._pid_path.unlink(missing_ok=True)

    def _remove_socket(self) -> None:
        self._socket_path.unlink(missing_ok=True)

    def _cleanup_stale_socket(self) -> None:
        if not self._socket_path.exists():
            return
        if self._pid_path.exists():
            try:
                pid = int(self._pid_path.read_text(encoding="utf-8").strip())
                os.kill(pid, 0)
                raise RuntimeError(
                    f"daemon already running (pid {pid}). Use `recall daemon stop` first."
                )
            except (ValueError, ProcessLookupError, PermissionError):
                pass
        self._remove_socket()
        self._remove_pid_file()

    # ---- Idle monitor ----

    async def _idle_monitor(self) -> None:
        if self._idle_timeout is None:
            return
        # Poll at most every second, or half the timeout for short values
        poll_interval = min(1.0, self._idle_timeout / 2)
        while not self._shutdown_event.is_set():
            await asyncio.sleep(poll_interval)
            if self._active_connections > 0:
                continue
            elapsed = asyncio.get_running_loop().time() - self._last_request_time
            if elapsed >= self._idle_timeout:
                logger.info("idle timeout reached (%.0fs), shutting down", elapsed)
                self._shutdown_event.set()
                break

    async def _service_probe_monitor(self) -> None:
        """Measure status's service view off the request path (REQ-DAEMON-081)."""
        from recall.services.runtime_state import load_runtime_status_on

        while not self._shutdown_event.is_set():
            try:
                record = await self._run_readonly_on(
                    lambda lease: load_runtime_status_on(lease).installed_scheduler
                )
                await self._jobs.start(
                    JobLane.TRANSPORT,
                    "service_probe_refresh",
                    bind(self._service_probes.refresh, record),
                )
            except (OSError, RuntimeError, duckdb.Error):
                # Readers report unknown until a matching, timely probe succeeds.
                logger.warning("service probe refresh failed", exc_info=True)
            if self._shutdown_event.is_set():
                break
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=self._service_probes.refresh_delay()
                )
                break
            except TimeoutError:
                pass

    async def _compact_monitor(self) -> None:
        """Run scheduled auto-compaction checks away from the asyncio thread."""
        from recall.services.daemon import _maybe_run_auto_compact

        interval = self._config.compaction.check_interval_hours * 3600
        logger.info("auto-compact monitor started, interval=%ds", interval)
        try:
            while not self._shutdown_event.is_set():
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
                    break
                except TimeoutError:
                    pass
                if self._shutdown_event.is_set():
                    break
                try:
                    async with self._index_request_lock, self._write_lock:
                        if self._shutdown_event.is_set():
                            break
                        tick = self._jobs.start(
                            JobLane.WRITER,
                            "rpc:_maybe_run_auto_compact",
                            bind(_maybe_run_auto_compact, self, self._config),
                        )
                        try:
                            await asyncio.shield(tick)
                        except asyncio.CancelledError:
                            # The executor work cannot be interrupted once it
                            # starts. Keep the write lock held until DuckDB has
                            # been reopened so shutdown cannot close the shared
                            # connection while file-level compaction still owns it.
                            logger.info(
                                "auto-compact monitor cancellation requested; "
                                "waiting for active tick"
                            )
                            try:
                                await asyncio.shield(tick)
                            except Exception:
                                logger.exception("auto-compact monitor tick failed during shutdown")
                            raise
                except Exception:
                    logger.exception("auto-compact monitor tick failed; daemon continuing")
        finally:
            logger.info("auto-compact monitor stopping")

    # ---- Server lifecycle ----

    def _invalidate_moved_history(self) -> None:
        self._write_lock.invalidate_enrichment()
        if self._config.fts.backend == "duckdb":
            # Copy cleanup retires keyword identities and can carry stored context.
            self._keyword_dirty = True

    async def _init_fts(self, *, reason: str) -> None:
        """Refresh DuckDB keyword coverage; sidecar repair has its own writer path."""
        fts = self._config.fts
        if fts.backend == "sqlite_sidecar" or not fts.fields:
            logger.debug(
                "FTS refresh skipped: reason=%s backend=%s skip=%s",
                reason,
                fts.backend,
                "sidecar maintained incrementally"
                if fts.backend == "sqlite_sidecar"
                else "no fields",
            )
            self._keyword_dirty = False
            return

        from recall.db import create_fts_indexes

        def _do() -> None:
            self._keyword_dirty = True
            try:
                self._database.call(
                    "init_fts", lambda conn: create_fts_indexes(conn, fts, observer=self._jobs)
                )
                self._keyword_dirty = False
                # Startup completion belongs to admission so a refused backup is recorded.
                if reason != "startup":
                    self._database.call(
                        "index_migration_complete",
                        lambda conn: self._finish_index_migration(conn, self._config),
                    )
                logger.debug("FTS indexes refreshed: reason=%s backend=%s", reason, fts.backend)
            except Exception as err:
                self._recover_shared_conn(err, "init_fts")
                raise

        async with self._write_lock:
            await self._await_shared_conn_work(
                self._jobs.start(JobLane.WRITER, "rpc:_do", _do),
                "FTS init",
            )

    async def start(
        self,
        *,
        idle_timeout: float | None = None,
        watch: bool = False,
    ) -> None:
        from recall.services.context_backends import ContextBackendUnavailableError

        outcome = take_startup_outcome()

        async def serve() -> None:
            await self._require_startup_context()
            if outcome is not None:
                outcome.close()
            watch_runtime = await self._construct_watch_runtime() if watch else None
            await self._prepare_owned(idle_timeout=idle_timeout, watch=watch)
            await self._serve_owned(watch_runtime=watch_runtime)

        try:
            await self._owned(serve)
        except ContextBackendUnavailableError as err:
            if outcome is not None and not outcome.stream.closed:
                outcome.refuse(str(err))
            raise
        except StartupInterrupted as err:
            if err.term_signal is not None:
                raise
        finally:
            if outcome is not None:
                outcome.close()

    async def run_cycle(self, params: dict[str, Any]) -> Any:
        """Own the database for one operator cycle, then release it (`daemon --once`).

        The cycle is the `recall.daemon_run` handler a resident daemon serves,
        after the same ownership and startup steps. The socket answers clients
        while the cycle runs; the resident loops never start, so nothing else
        consumes raw turns.

        Raises `DatabaseOwnershipError` when another process owns the database,
        and `CycleInterrupted` when a shutdown signal cancels the cycle, which
        records its departure. Every other failure, from taking ownership through
        teardown, raises `CycleFailed` with the error a served request would
        have answered and the phase it reached.
        """
        from recall.db.ownership import DatabaseOwnershipError
        from recall.services.index_migration import migration_status
        from recall.services.self_repair import DaemonStartupRefused

        phase = CyclePhase.OWNERSHIP

        async def cycle() -> Any:
            nonlocal phase
            phase = CyclePhase.STARTUP
            await self._require_startup_context()
            await self._prepare_owned(idle_timeout=None, watch=False)
            phase = CyclePhase.CYCLE
            result = await self._daemon_run_until_shutdown(params)
            if (
                self._config.fts.backend == "sqlite_sidecar"
                and self._keyword_gate.error is not None
                and self._keyword_gate.is_due
            ):
                status = await self._run_readonly(migration_status)
                if status.phase == "running" and status.remaining == 0:
                    await self._repair_keyword_batch()
            return result

        try:
            return await self._owned(cycle)
        except (CycleFailed, CycleInterrupted, DaemonStartupRefused, StartupInterrupted):
            raise
        except Exception as err:
            if phase is CyclePhase.OWNERSHIP and isinstance(err, DatabaseOwnershipError):
                raise
            raise self._cycle_failure(err, phase) from err

    async def _daemon_run_until_shutdown(self, params: dict[str, Any]) -> Any:
        run = self._jobs.spawn(
            "async:daemon_run_until_shutdown", lambda: self._handle_daemon_run(params, None)
        )
        shutdown = self._jobs.spawn(
            "async:daemon_run_until_shutdown", lambda: self._shutdown_event.wait()
        )
        try:
            await asyncio.wait({run, shutdown}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            shutdown.cancel()
            if not run.done():
                run.cancel()
            await asyncio.gather(run, shutdown, return_exceptions=True)
        if run.cancelled():
            raise CycleInterrupted("shutdown requested before the daemon cycle finished")
        return run.result()

    def _cycle_failure(self, err: Exception, phase: CyclePhase) -> CycleFailed:
        """Classify a one-cycle failure as a served request's would be."""
        error, unexpected = _request_error(err)
        if isinstance(err, UnqualifiedMigrationBackupError):
            logger.error("daemon --once refused during %s: %s", phase, err)
        elif unexpected:
            logger.error("daemon --once failed during %s", phase, exc_info=err)
            # Startup steps already hand fatal failures to the funnel as a
            # daemon's startup does; the cycle gets the served request's handling.
            if phase is CyclePhase.CYCLE:
                self._stop_on_fatal_db(err, "recall.daemon_run")
        return CycleFailed(error, phase)

    async def _owned[T](self, work: Callable[[], Awaitable[T]]) -> T:
        from recall.core.keyword_maintenance import require_keyword_writes_enabled
        from recall.db.ownership import daemon_ownership

        require_keyword_writes_enabled(self._config.data_dir)
        validate_socket_path(self._socket_path)
        async with daemon_ownership(self._config.db_path):
            from recall.services.self_repair import preflight_recovery_files

            # The gate is held, so any progress file left behind belongs to a dead owner.
            self._progress = ProgressPublisher(self._config.data_dir)
            self._recovery_admission.progress = self._progress
            try:
                preflight_recovery_files(self._config)
                return await work()
            finally:
                # No replace of the progress file can follow its removal.
                self._progress.end()
                # Cancellation must drain executor work and close every handle
                # before the OS ownership descriptor is released.
                cleanup = self._jobs.spawn("async:owned", lambda: self.stop())
                cancelled = False
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        cancelled = True
                cleanup.result()
                if cancelled:
                    raise asyncio.CancelledError

    async def _require_startup_context(self) -> None:
        from recall.services.context_backends import LLM_CONTEXT_MODES
        from recall.services.context_backends.startup import require_context_prerequisites

        context = self._config.embedding.context
        if context.mode not in LLM_CONTEXT_MODES:
            return
        loop = asyncio.get_running_loop()
        handles_signals = threading.current_thread() is threading.main_thread()
        term_signal: signal.Signals | None = None

        def terminate_startup() -> None:
            nonlocal term_signal
            term_signal = signal.SIGTERM
            self._shutdown_event.set()

        if handles_signals:
            loop.add_signal_handler(signal.SIGTERM, terminate_startup)
        probe = asyncio.create_task(require_context_prerequisites(context))
        shutdown = asyncio.create_task(self._shutdown_event.wait())
        try:
            await asyncio.wait({probe, shutdown}, return_when=asyncio.FIRST_COMPLETED)
            if self._shutdown_event.is_set():
                raise StartupInterrupted(term_signal)
            await probe
        finally:
            probe.cancel()
            shutdown.cancel()
            await asyncio.gather(probe, shutdown, return_exceptions=True)
            if handles_signals:
                loop.remove_signal_handler(signal.SIGTERM)

    async def _prepare_owned(self, *, idle_timeout: float | None, watch: bool) -> None:
        """Listen and run the startup steps every owner of the database runs first."""
        self._idle_timeout = idle_timeout
        self._runtime_watch = watch
        from recall.db.connection import resolve_memory_limit_settings

        memory_limit = resolve_memory_limit_settings(self._config)
        if memory_limit.clamped:
            logger.warning(
                "DuckDB memory_limit clamped: requested=%s applied=%s; "
                "set [duckdb] memory_limit_exceeds_floor = true to honor the override "
                "(whole-process RSS may exceed the 4 GiB floor)",
                memory_limit.requested,
                memory_limit.applied,
            )
        from recall.services.compaction import estimate_bloat_ratio_on
        from recall.services.daemon import run_startup_fts_sidecar_sync_on, run_startup_snapshot_gc

        # Durable recovery admission and any armed rebuild finish before optional
        # scans or public requests can reach a canonical database writer.
        await self._run_startup_self_repair()

        def estimate_bloat() -> float:
            with self._database.exclusive() as database:
                return database.run(
                    "startup_bloat",
                    lambda lease: estimate_bloat_ratio_on(lease, self._config.db_path),
                ).ratio

        try:
            async with self._write_lock:
                self._last_bloat_ratio = await self._await_shared_conn_work(
                    self._jobs.start(JobLane.WRITER, "rpc:_estimate_bloat", estimate_bloat),
                    "startup bloat estimate",
                )
        except Exception as error:
            if self._stop_on_fatal_db(error, "startup_bloat"):
                raise
            logger.debug("startup bloat estimate failed", exc_info=True)

        self._cleanup_stale_socket()
        create_private_dir(self._socket_path.parent)
        # Sidecar synchronization can be long. Once recovery admits service,
        # bind before sidecar work so bounded reads retain their startup path.
        bound_socket = _bind_owner_only_socket(self._socket_path)
        self._owns_runtime_artifacts = True
        try:
            self._server = await asyncio.get_running_loop().create_unix_server(
                self._connection_protocol, sock=bound_socket
            )
        except BaseException:
            bound_socket.close()
            raise
        self._write_pid_file()
        self._last_request_time = asyncio.get_running_loop().time()
        logger.info(
            "RPC server listening on %s (pid %d)",
            self._socket_path,
            os.getpid(),
        )

        await self._await_shared_conn_work(
            self._jobs.start(
                JobLane.WRITER,
                "rpc:run_startup_snapshot_gc",
                bind(run_startup_snapshot_gc, self._config),
            ),
            "startup snapshot GC",
        )

        async def sync_sidecar() -> Any:
            async with self._write_lock:
                return await self._await_shared_conn_work(
                    self._jobs.start(
                        JobLane.WRITER,
                        "rpc:run_startup_fts_sidecar_sync",
                        lambda: self._database.run(
                            "startup_sidecar_sync",
                            lambda lease: run_startup_fts_sidecar_sync_on(lease, self._config),
                        ),
                    ),
                    "startup sidecar sync",
                )

        keyword_sync = await self._run_duckdb_scan(sync_sidecar)
        self._record_keyword_sync(keyword_sync, self._load_runtime_config())

        try:
            await self._reopen_outdated_parks()
        except Exception as err:
            if self._stop_on_fatal_db(err, "startup_reopen_outdated_parks"):
                raise
            logger.warning("startup reopen of outdated parks failed", exc_info=True)

        # Missing search coverage queues a background keyword repair.
        # Fatal storage failures retain the recovery hold and stop serving.
        try:
            await self._init_fts(reason="startup")
            if keyword_sync.error is None:
                logger.info(
                    "FTS indexes initialized on startup (backend=%s)", self._config.fts.backend
                )
        except Exception:
            logger.warning(
                "FTS init failed on startup; inspect keyword readiness and errors "
                "with `recall daemon status --json` before offline maintenance",
                exc_info=True,
            )

        loop = asyncio.get_running_loop()
        if threading.current_thread() is threading.main_thread():
            loop.add_signal_handler(signal.SIGTERM, self._signal_shutdown)
            loop.add_signal_handler(signal.SIGINT, self._signal_shutdown)

    async def _serve_owned(self, *, watch_runtime: LiveWatchRuntime | None) -> None:
        """Run the resident loops until shutdown."""
        tasks: list[asyncio.Task[Any]] = []
        try:
            tasks.extend(
                [
                    self._jobs.spawn("async:serve_owned", lambda: self._idle_monitor()),
                    self._jobs.spawn("async:serve_owned", lambda: self._checkpoint_monitor()),
                    self._jobs.spawn("async:serve_owned", lambda: self._service_probe_monitor()),
                ]
            )
            if self._config.compaction.auto_trigger:
                tasks.append(self._jobs.spawn("async:serve_owned", lambda: self._compact_monitor()))
            if watch_runtime is not None:
                watch_task = self._start_watch_mode(watch_runtime)
                tasks.append(watch_task)
            tasks.append(
                self._jobs.spawn("async:serve_owned", lambda: self._run_reconciliation_poll_loop())
            )
            embed_task = await self._start_embed_phase()
            if embed_task is not None:
                tasks.append(embed_task)
            await self._shutdown_event.wait()
        finally:
            self._shutdown_event.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if watch_runtime is not None:
                await self._stop_watch_mode(watch_runtime)

    async def _wait_for_edge(self, *edges: asyncio.Event, timeout: float | None) -> None:
        """Return when an edge is set, the daemon is stopping, or `timeout` passes."""
        waits = {asyncio.create_task(edge.wait()) for edge in (self._shutdown_event, *edges)}
        try:
            await asyncio.wait(waits, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()
            await asyncio.gather(*waits, return_exceptions=True)

    async def _catalog_snapshot_for_look(self, epoch: int) -> CatalogSnapshot:
        """Read present transcripts and scan records, reusing them while no DB write ran."""
        from recall.db.source_files import SourceCatalog

        before = self._database.snapshot_token()
        cached = self._catalog_snapshot
        if before is not None and cached is not None and cached.key == (epoch, before):
            return cached

        def read_catalog(
            conn: duckdb.DuckDBPyConnection,
        ) -> tuple[dict[str, dict[str, HeldTranscript]], dict[tuple[str, str], RootScan]]:
            catalog = SourceCatalog(conn, clock=time.time)
            return catalog.present_transcripts(), catalog.root_scans()

        held, root_scans = await self._run_readonly(read_catalog)
        after = self._database.snapshot_token()
        key = (
            (epoch, before)
            if before is not None and before == after and epoch == self._database_epoch
            else None
        )
        snapshot = CatalogSnapshot(key, held, root_scans)
        if key is not None:
            self._catalog_snapshot = snapshot
        return snapshot

    async def _look(self, cfg: AppConfig, *, files: bool) -> InventoryLook:
        """Compare every source that has a view with the catalog and the filesystem."""
        from recall.parsers import all_parsers
        from recall.services.source_view import look_at

        epoch = self._database_epoch
        runtime = self._watch_runtime
        topology_generation = runtime.topology.generation() if runtime else 0
        views = {
            parser.source.value: self._source_views.get(parser, database_epoch=epoch)
            for parser in all_parsers(cfg.sources)
        }
        snapshot = await self._catalog_snapshot_for_look(epoch)
        sources = await self._await_shared_conn_work(
            self._jobs.start(
                JobLane.WRITER,
                "inventory look",
                lambda: {
                    source: look_at(view, snapshot.source_held(source), files=files)
                    for source, view in views.items()
                },
            ),
            "inventory look",
        )
        return InventoryLook(sources, epoch, topology_generation, time.monotonic())

    async def _look_after(self, seen: InventoryLook | None, *, files: bool = True) -> InventoryLook:
        """A look later than `seen`; one at every file serves every loop that waits for it.

        The inventory and the discovery sweep need the same comparison on the
        same period, so whichever is due first makes it for both. Without `files`,
        a look at directories alone will do, and only the caller gets it.

        Looks are made one at a time, and the inventory takes each before it asks
        for another, so it meets them in the order they were made.
        """
        async with self._look_lock:
            if self._latest_look is not None and self._latest_look is not seen:
                return self._latest_look
            look = await self._look(self._load_runtime_config(), files=files)
            if files:
                self._latest_look = look
                self._look_arrival.set()
                self._look_arrival = asyncio.Event()
            return look

    async def _run_inventory_loop(self) -> None:
        """Find every change under the configured roots, announced or not (REQ-RECON-001)."""
        # A look made before this loop began cannot vouch for what came after it.
        seen = self._latest_look
        look_due_at = 0.0
        # When each source without a view is next walked.
        walk_due_at: dict[str, float] = {}
        while not self._shutdown_event.is_set():
            reported = self._inventory_wakeup.is_set()
            self._inventory_wakeup.clear()
            cfg = self._load_runtime_config()
            interval = min(cfg.daemon.interval, _INVENTORY_RESCAN_SECONDS_MAX)
            try:
                with Span(Stage.INVENTORY_CYCLE, thread_cpu=False, process_cpu=True):
                    due = time.monotonic() >= look_due_at
                    if due:
                        # Set first, so a look that fails is not tried back to back.
                        look_due_at = time.monotonic() + interval
                    look = await self._look_after(seen, files=due)
                    if look is self._latest_look:
                        seen = look
                        look_due_at = look.finished_at + interval
                    if not await self._reconcile_look(
                        cfg, look, walk_due_at, interval=interval, reported=reported
                    ):
                        # The database was replaced meanwhile: nothing read counts.
                        look_due_at = 0.0
                        walk_due_at.clear()
                        continue
                    self._inventory_complete = True
                    self._inventory_error = None
            except asyncio.CancelledError:
                raise
            except Exception as err:
                self._source_views.clear()
                self._inventory_complete = False
                self._inventory_error = f"{type(err).__name__}: {err}"
                logger.warning("reconciliation inventory failed: %s", err)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=min(interval, _INVENTORY_WAKE_SPACING_SECONDS),
                )
            if self._latest_look is seen:
                due_at = min([look_due_at, *walk_due_at.values()])
                await self._wait_for_edge(
                    self._inventory_wakeup,
                    self._look_arrival,
                    timeout=max(0.0, due_at - time.monotonic()),
                )

    async def _reconcile_look(
        self,
        cfg: AppConfig,
        look: InventoryLook,
        walk_due_at: dict[str, float],
        *,
        interval: float,
        reported: bool,
    ) -> bool:
        """Catalog what a look found in each source; False when the database was replaced.

        A source is walked in full when its look leaves anything unexplained, when
        its view no longer rests on the root's latest scan, and once an hour. One
        that supports no view is walked `interval` after its last walk ended, or
        when the watcher reported a directory change.
        """
        from recall.parsers import all_parsers
        from recall.parsers.discovery import renew_scope
        from recall.services.source_view import Explained

        epoch = look.database_epoch
        scans = (await self._catalog_snapshot_for_look(epoch)).root_scans
        parsers = all_parsers(cfg.sources)
        for source in walk_due_at.keys() - {parser.source.value for parser in parsers}:
            del walk_due_at[source]
        deferred = False
        for parser in parsers:
            if self._shutdown_event.is_set():
                return True
            source = parser.source.value
            found = look.sources.get(source)
            if found is None or epoch != self._database_epoch:
                return False
            view = self._source_views.get(parser, database_epoch=epoch)
            if view is not None and (found.view is None or view.scope is not found.view.scope):
                # The look began before the view had its present directories.
                async with self._look_lock:
                    found = (await self._look(cfg, files=True)).sources[source]
            reason: str | None = None
            if not isinstance(found, Explained):
                reason = found.reason
                if (
                    found.view is None
                    and not reported
                    and time.monotonic() < walk_due_at.get(source, 0.0)
                ):
                    deferred = True
                    continue
            elif any(scans.get((source, root)) != scan for root, scan in found.view.scans.items()):
                reason = "another scan of its roots ran"
            elif time.monotonic() - found.view.walked_at >= _INVENTORY_WALK_SECONDS:
                reason = "hourly"
            else:
                # Captures of what just appeared need the directories it is in.
                renew_scope(found.scope)
                reason = await self._observe_look(cfg, source, found, epoch=epoch)
            if reason is None:
                walk_due_at.pop(source, None)
                continue
            if source not in self._viewless:
                logger.info("walking source=%s reason=%s", source, reason)
            self._source_views.discard(source)
            # Set first, so a walk that fails is not tried back to back.
            walk_due_at[source] = time.monotonic() + interval
            unsupported = await self._walk_source(cfg, parser, epoch=epoch)
            if epoch != self._database_epoch:
                return False
            if unsupported is None:
                walk_due_at.pop(source, None)
                self._viewless.pop(source, None)
            else:
                if self._viewless.get(source) != unsupported:
                    logger.info("walking source=%s every period reason=%s", source, unsupported)
                self._viewless[source] = unsupported
                walk_due_at[source] = time.monotonic() + interval
        runtime = self._watch_runtime
        if runtime is not None:
            if not deferred:
                runtime.topology.settle(look.topology_generation)
            if runtime.topology.generation() != look.topology_generation:
                # Reported after this look began, perhaps before this turn did.
                self._inventory_wakeup.set()
        return epoch == self._database_epoch

    async def _observe_look(
        self, cfg: AppConfig, source: str, found: Explained, *, epoch: int
    ) -> str | None:
        """Catalog a look's due transcripts and adopt it; else why the source needs a walk."""
        from recall.services.coordinator import OBSERVATION_BATCH_LIMIT

        for start in range(0, len(found.due), OBSERVATION_BATCH_LIMIT):
            targets = tuple(
                SourcePath(source, path)
                for path in found.due[start : start + OBSERVATION_BATCH_LIMIT]
            )
            _paths, failures, refusals = await self._observe_known_sources(
                cfg, targets, epoch=epoch
            )
            if failures or refusals:
                return (failures + refusals)[0]
        self._source_views.advance(found)
        return None

    async def _walk_source(
        self, cfg: AppConfig, parser: SessionParser, *, epoch: int
    ) -> str | None:
        """Walk one source completely; return why it supports no view, None when it does."""
        from recall.db.source_files import SourceCatalog
        from recall.services.coordinator import prepare_raw_cycle
        from recall.services.reconciler import InventoryBatch, unobserved
        from recall.services.source_view import SourceView

        events = prepare_raw_cycle(cfg, source=parser.source, cancelled=self._shutdown_event.is_set)
        generation = None
        confirmed_count = 0
        unsupported: str | None = None
        scope: DiscoveryScope | None = None
        # The walked root's catalog, read once per walk: filtering batches
        # against it keeps an unchanged root away from the writer, and one
        # read costs less than a per-batch lookup across the table.
        present: dict[str, tuple[object, ...]] = {}
        while not self._shutdown_event.is_set():
            event = await self._await_shared_conn_work(
                self._jobs.start(JobLane.WRITER, "rpc:next", bind(next, events, None)),
                "inventory capture",
            )
            if event is None:
                break
            if isinstance(event.event, InventoryBatch):
                captured = event.event
                if captured.refused:
                    refusal = captured.refused[0]
                    unsupported = f"{refusal.error}: {refusal.source_path}"
                event = replace(event, event=unobserved(captured, present))
                confirmed_count += len(captured.files) - len(event.event.files)
                if not event.event.has_updates:
                    continue
            elif event.event is not None:
                if not event.event.complete:
                    unsupported = "incomplete walk"
                scope = event.event.scope

            @self._database.unit("persist_event")
            def persist_event(
                conn: duckdb.DuckDBPyConnection,
                event=event,
                generation=generation,
                confirmed_count: int = confirmed_count,
            ) -> tuple[int | None, bool]:
                if epoch != self._database_epoch:
                    return None, False
                return self._persist_inventory_event(
                    conn,
                    cfg,
                    event,
                    generation,
                    confirmed_count=confirmed_count,
                )

            generation, migration_pending = await self._writer_call(
                persist_event, "inventory batch", affects_enrichment=False
            )
            if migration_pending:
                unsupported = "index migration"
            # The catalog's modification time supplies inventory activity
            # evidence. Observing old metadata changes is catch-up, not
            # a live event, even when the source was captured before.
            if isinstance(event.event, InventoryBatch) or migration_pending:
                # Only sources the catalog did not already hold reach
                # this point, and a newly catalogued one is pending.
                self._raw_wakeup.set()
            if epoch != self._database_epoch:
                return "database replaced"
            if event.event is None:
                source = event.parser.source.value
                root_path = str(event.root)
                present = await self._run_readonly(
                    lambda conn, source=source, root=root_path: SourceCatalog(
                        conn, clock=time.time
                    ).root_identities(source, root)
                )
        if unsupported is not None:
            return unsupported
        if scope is None:
            return "interrupted walk"
        if scope.irregular is not None:
            return scope.irregular
        walked_scope, walked_at = scope, time.monotonic()
        after_finish_token = self._database.snapshot_token()
        confirmed_for_view = confirmed_count if len(walked_scope.links) == 0 else None

        @self._database.unit("retain_view")
        def retain_view(conn: duckdb.DuckDBPyConnection) -> str | None:
            if epoch != self._database_epoch:
                return "database replaced"
            uncontested = (
                after_finish_token is not None
                and self._database.write_generation == after_finish_token + 1
            )
            view = SourceView.after_walk(
                parser,
                walked_scope,
                SourceCatalog(conn, clock=time.time),
                database_epoch=epoch,
                walked_at=walked_at,
                process_started_at=self._process_started_at,
                confirmed_count=confirmed_for_view if uncontested else None,
            )
            if view is None:
                return "the catalog holds a departed transcript, or an older scan"
            self._source_views.install(view)
            return None

        return await self._writer_call(
            retain_view, "retain view", affects_enrichment=False, checkpoint_wakeup=False
        )

    async def _observe_known_sources(
        self,
        config: AppConfig,
        targets: tuple[SourcePath, ...],
        *,
        epoch: int,
        coalesce: bool = False,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Capture and catalog one batch; return changed existing paths, failures and refusals.

        The catalog owns a refused entry's diagnosis, and no view accounts for one.
        """
        from recall.db.source_files import SourceCatalog
        from recall.services.coordinator import capture_known_sources
        from recall.services.reconciler import persist_inventory_batch

        observed_from = time.monotonic()
        batch, failures = await self._await_shared_conn_work(
            self._jobs.start(
                JobLane.WRITER,
                "capture known sources",
                bind(capture_known_sources, config, targets),
            ),
            "known source capture",
        )
        refusals = tuple(
            f"{item.source}:{item.source_path}: {item.error}" for item in batch.refused
        )
        for item in batch.refused:
            self._source_views.discard(item.source)
        if not batch.has_updates:
            return (), failures, refusals

        @self._database.unit("persist_observations")
        def persist_observations(
            conn: duckdb.DuckDBPyConnection,
        ) -> tuple[tuple[str, ...], tuple[SourcePath, ...], tuple[SourcePath, ...]] | None:
            if epoch != self._database_epoch:
                return None
            catalog = SourceCatalog(conn, clock=time.time)
            changed_paths = persist_inventory_batch(catalog, batch)
            captured: tuple[SourcePath, ...] = ()
            pending_paths: tuple[SourcePath, ...] = ()
            if batch.files:
                keys = tuple((item.source, item.source_path) for item in batch.files)
                progress = catalog.progress(keys)
                captured = tuple(
                    SourcePath(src, path)
                    for (src, path), item in progress.items()
                    if item.committed_generation > 0
                    and item.desired_generation > item.committed_generation
                )
                pending_paths = tuple(
                    SourcePath(src, path)
                    for (src, path), item in progress.items()
                    if item.desired_generation > item.committed_generation
                )
            return changed_paths, captured, pending_paths

        persisted = await self._writer_call(
            persist_observations, "known source batch", affects_enrichment=False
        )
        if persisted is None:
            return (), failures, refusals
        changed, captured, pending_paths = persisted
        settled_noticed: set[str] = set()
        runtime = self._watch_runtime
        if runtime is not None:
            for item in batch.files:
                if runtime.settle(item.source_path, observed_from):
                    settled_noticed.add(item.source_path)
        wake_needed = not coalesce
        captured_set = set(captured)
        if coalesce:
            sig_by_path = {
                SourcePath(item.source, item.source_path): (
                    item.signature.mtime_ns,
                    item.signature.size,
                )
                for item in batch.files
            }
            for sp in pending_paths:
                if sp in captured_set and self._coalesce_mark(
                    sp, config=config, fingerprint=sig_by_path.get(sp)
                ):
                    continue
                self._record_observed_pending(sp, captured=sp in captured_set)
                wake_needed = True
        elif settled_noticed:
            for sp in pending_paths:
                if sp.path in settled_noticed:
                    self._record_observed_pending(sp, captured=sp in captured_set)
        if wake_needed:
            self._raw_wakeup.set()
        return changed, failures, refusals

    async def _run_active_observation_loop(self) -> None:
        """Look at recently written transcripts whether or not an event named them.

        The catalog names them, so whatever last observed a transcript, and
        however, this compares the disk with that observation.
        """
        from recall.parsers import all_parsers
        from recall.services.coordinator import active_observation_page, raw_eligible_roots
        from recall.services.source_view import is_unchanged

        cursor = None
        failures: list[str] = []
        while not self._shutdown_event.is_set():
            config = self._load_runtime_config()
            epoch = self._database_epoch
            try:
                parsers = {item.source.value: item for item in all_parsers(config.sources)}
                roots_key = raw_eligible_roots(parsers)
                live_idle_threshold = float(config.daemon.live_idle_threshold)
                token_before = self._database.snapshot_token() if cursor is None else None
                cached_page = self._active_page_cache
                now_mono = time.monotonic()
                if (
                    cursor is None
                    and token_before is not None
                    and cached_page is not None
                    and cached_page[0] == epoch
                    and cached_page[1] == token_before
                    and cached_page[2] == roots_key
                    and cached_page[3] == live_idle_threshold
                    and (now_mono - cached_page[4]) < _ACTIVE_PAGE_CACHE_MAX_AGE_SECONDS
                ):
                    page_targets = cached_page[5]
                    cursor = None
                else:
                    page = await self._run_readonly(
                        lambda conn, config=config, cursor=cursor, roots=roots_key: (
                            active_observation_page(
                                config, conn=conn, cursor=cursor, now=time.time(), roots=roots
                            )
                        )
                    )
                    page_targets = page.targets
                    next_cursor = page.next_cursor if epoch == self._database_epoch else None
                    if cursor is None and next_cursor is None and token_before is not None:
                        token_after = self._database.snapshot_token()
                        if token_after == token_before and epoch == self._database_epoch:
                            self._active_page_cache = (
                                epoch,
                                token_before,
                                roots_key,
                                live_idle_threshold,
                                time.monotonic(),
                                page_targets,
                            )
                    cursor = next_cursor

                self._sync_coalescer_config(config)
                if self._commit_coalescer.enabled:
                    bypass = self._coalesce_bypass_keys()
                    held_active_keys = frozenset(
                        key
                        for key in self._commit_coalescer.waiting(bypass=bypass)
                        if (sp := self._commit_coalesced_paths.get(key)) is not None
                        and not self._session_indexed.has_subscribers(sp.path)
                    )
                else:
                    held_active_keys = frozenset()

                def written(
                    active: tuple[HeldTranscript, ...] = page_targets,
                    parser_map=parsers,
                    skip_keys: frozenset[str] = held_active_keys,
                ) -> tuple[tuple[SourcePath, ...], tuple[tuple[SourcePath, int, int], ...]]:
                    import stat as stat_mod

                    from recall.services.reconciler import capture_sidecars
                    from recall.services.source_view import _NO_SIDECARS

                    to_observe: list[SourcePath] = []
                    held_updates: list[tuple[SourcePath, int, int]] = []
                    for item in active:
                        if is_unchanged(parser_map[item.source], item):
                            continue
                        sp = SourcePath(item.source, item.path)
                        key = source_key(item.source, item.path)
                        if key in skip_keys:
                            try:
                                st = os.lstat(item.path)
                                if (
                                    stat_mod.S_ISREG(st.st_mode)
                                    and st.st_dev == item.dev
                                    and st.st_ino == item.inode
                                    and (
                                        item.sidecar_signature == _NO_SIDECARS
                                        or capture_sidecars(
                                            parser_map[item.source], Path(item.path)
                                        )[1]
                                        == item.sidecar_signature
                                    )
                                ):
                                    held_updates.append((sp, st.st_mtime_ns, st.st_size))
                                    continue
                            except OSError:
                                pass
                        to_observe.append(sp)
                    return tuple(to_observe), tuple(held_updates)

                targets: tuple[SourcePath, ...] = ()
                held_updates: tuple[tuple[SourcePath, int, int], ...] = ()
                observed_from = time.monotonic()
                if page_targets:
                    targets, held_updates = await self._await_shared_conn_work(
                        self._jobs.start(JobLane.WRITER, "active observation", written),
                        "active observation",
                    )
                if held_updates:
                    runtime = self._watch_runtime
                    for sp, mtime_ns, size in held_updates:
                        self._coalesce_mark(sp, config=config, fingerprint=(mtime_ns, size))
                        if runtime is not None:
                            runtime.settle(sp.path, observed_from)
                        self._note_source_activity(sp.path, wake=False)
                if targets:
                    changed, errors, _refusals = await self._observe_known_sources(
                        config, targets, epoch=epoch, coalesce=True
                    )
                    for path in changed:
                        self._note_source_activity(path, wake=False)
                    failures.extend(errors[: max(0, 32 - len(failures))])
                self._active_observation_error = "; ".join(failures) or None
                if cursor is not None:
                    continue
                failures.clear()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                cursor = None
                failures.clear()
                self._active_observation_error = f"{type(error).__name__}: {error}"
                logger.warning("active observation failed: %s", error)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=_ACTIVE_OBSERVATION_SECONDS
                )

    @measured_async(Stage.KEYWORD_CHECK, process_cpu=True)
    async def _repair_keyword_batch(self) -> int:
        from contextlib import closing

        from recall.db import sidecar_path
        from recall.db.fts_sidecar import (
            FtsSidecarUnavailableError,
            PublicationDeadline,
            open_sidecar_for_publication,
        )
        from recall.services.coordinator import is_paused
        from recall.services.daemon import (
            FtsSidecarStartupResult,
            FtsSidecarSyncDeferred,
            sync_fts_sidecar_on,
        )
        from recall.services.fts_sidecar_reconcile import (
            PendingRepair,
            has_pending,
            pending_count,
            repair_pending_batch_on,
        )

        if self._shutdown_event.is_set() or time.monotonic() < self._next_fts_repair_at:
            return 0
        config = self._load_runtime_config()
        # Set before the refusals below, so the loop that waits for this time
        # does not spin while the operator or the gate holds repair back.
        self._next_fts_repair_at = time.monotonic() + max(1, config.daemon.fts_debounce)
        if is_paused(config) or not self._keyword_gate.is_due:
            return 0
        try:
            if config.fts.backend == "duckdb":
                if self._keyword_dirty:
                    debouncer = (
                        self._watch_runtime.fts_debouncer
                        if self._watch_runtime is not None
                        else None
                    )
                    try:
                        await self._init_fts(reason="keyword dirty")
                    except FtsRebuildOutOfMemoryError as err:
                        if debouncer is not None:
                            backoff = debouncer.mark_oom(str(err))
                            self._next_fts_repair_at = time.monotonic() + backoff
                        raise
                    if debouncer is not None:
                        debouncer.mark_rebuilt()
                    self._fts_repair_error = None
                    return 1
                return 0

            cursor = self._fts_repair_cursor
            ceiling = max(1.0, float(config.daemon.fts_debounce))

            @self._database.leased_unit("repair")
            def publish_pending(lease: DbLease) -> PendingRepair | FtsSidecarSyncOutcome:
                def work(conn: duckdb.DuckDBPyConnection):
                    if self._keyword_sync_owed:
                        # The sync drains every pending intent itself.
                        outcome = sync_fts_sidecar_on(lease, config)
                        self._record_keyword_sync(outcome, config)
                        return outcome
                    try:
                        sidecar = open_sidecar_for_publication(sidecar_path(config.data_dir))
                    except (sqlite3.Error, FtsSidecarUnavailableError) as err:
                        if lease.observe(err, "sidecar:repair_open"):
                            raise
                        deferral = KeywordIndexFailure.of("open for repair deferred", err)
                        logger.warning("pending keyword repair deferred: %s", deferral)
                        result = PendingRepair(cursor, 0, 0, pending_count(conn), None, deferral)
                    else:
                        with closing(sidecar):
                            result = repair_pending_batch_on(
                                lease,
                                sidecar,
                                cursor=cursor,
                                fts_fields=config.fts.fields,
                                deadline=PublicationDeadline(),
                            )
                    if result.deferral is not None:
                        self._keyword_gate.fail(result.deferral, ceiling_seconds=ceiling)
                    else:
                        self._keyword_gate.record("published", None, ceiling_seconds=ceiling)
                    return result

                result = lease.call("keyword_repair", work)
                if isinstance(result, FtsSidecarStartupResult) or (
                    isinstance(result, PendingRepair) and result.applied
                ):
                    lease.call(
                        "index_migration_complete",
                        lambda conn: self._finish_index_migration(conn, config),
                    )
                return result

            def repair() -> (
                PendingRepair | FtsSidecarSyncOutcome | Literal["gate closed", "nothing pending"]
            ):
                # Stay in the same writer turn as publication so a deferral
                # ahead of us wins (REQ-FTS-SIDECAR-018). An empty queue only
                # needs a read cursor, preserving the catalog write generation.
                if not self._keyword_gate.is_due:
                    return "gate closed"
                if not self._keyword_sync_owed and not self._run_with_read_cursor_sync(has_pending):
                    self._keyword_gate.record("published", None, ceiling_seconds=ceiling)
                    return "nothing pending"
                return publish_pending()

            result = await self._writer_call(repair, "keyword repair", affects_enrichment=False)
            match result:
                case "gate closed":
                    # The deferral that closed it owns the schedule and cursor.
                    self._next_fts_repair_at = self._keyword_gate.due_at
                    return 0
                case "nothing pending":
                    self._fts_repair_error = None
                    return 0
                case FtsSidecarSyncDeferred():
                    count(Counter.KEYWORD_PUBLISH_DEFERRALS, 1)
                    self._next_fts_repair_at = self._keyword_gate.due_at
                    return 0
                case FtsSidecarStartupResult(reconcile_pending_remaining=remaining):
                    self._fts_repair_error = None
                    if sum(remaining.values()) > 0:
                        self._next_fts_repair_at = 0
                    return 1
            if result.deferral is not None:
                count(Counter.KEYWORD_PUBLISH_DEFERRALS, 1)
                self._next_fts_repair_at = self._keyword_gate.due_at
                return 0
            self._fts_repair_cursor = result.cursor
            if result.error:
                self._fts_repair_error = result.error
            elif result.remaining == 0:
                self._fts_repair_error = None
            if result.remaining > 0 and result.cursor is not None:
                # Finish this scan before retrying failed rows from its start.
                self._next_fts_repair_at = 0
            return result.applied
        except Exception as err:
            self._fts_repair_error = f"{type(err).__name__}: {err}"
            raise

    async def _reopen_outdated_parks(self) -> int:
        """Give parks an older build left behind one reparse.

        Each park stores its parser identity; only a different or absent
        identity reopens. Supported sources stay untouched, and raw
        scheduling stays free of reopen writes (REQ-RECON-026, -033).
        """
        from recall.services.unsupported_diagnostics import reopen_outdated_parks

        reopened = await self._writer_call(
            lambda: self._database.call(
                "database_work", lambda conn: reopen_outdated_parks(conn, time.time())
            ),
            "reopen outdated parks",
            checkpoint_wakeup=False,
        )
        if reopened:
            logger.info("reopened %d outdated parks for one reparse", reopened)
            self._raw_wakeup.set()
        return reopened

    async def _maybe_begin_index_migration(self, config: AppConfig | None = None) -> None:
        from recall.services.coordinator import is_paused
        from recall.services.index_migration import (
            begin_migration,
            begin_storage_migration,
            is_eligible,
            migration_status,
        )
        from recall.services.unsupported_diagnostics import reopen_outdated_parks

        cfg = config or self._load_runtime_config()
        if self._shutdown_event.is_set():
            return
        status = await self._run_readonly(migration_status)
        storage_pending = status.phase != "idle" and status.storage_target is not None
        if not storage_pending and (is_paused(cfg) or not status.eligible):
            return

        def _begin() -> int:
            reopened = 0
            try:

                def resume_storage(conn):
                    current = migration_status(conn)
                    if current.phase != "idle" and current.storage_target is not None:
                        begin_storage_migration(conn, cfg, observer=self._jobs)
                        self._migration_generation += 1
                        return True
                    return False

                if self._database.call("storage_resume", resume_storage):
                    self._finish_storage_maintenance(cfg)

                def begin_index(conn):
                    nonlocal reopened
                    if not is_paused(cfg) and is_eligible(conn):
                        begin_migration(conn, cfg, observer=self._jobs)
                        self._migration_generation += 1
                        reopened = reopen_outdated_parks(conn, time.time())
                        return True
                    return False

                if self._database.call("index_migration_begin", begin_index):
                    self._finish_storage_maintenance(cfg)
                    self._database.call(
                        "index_migration_complete",
                        lambda conn: self._finish_index_migration(conn, cfg),
                    )
            except Exception as err:
                self._record_maintenance_failure(err)
                raise
            return reopened

        reopened = await self._writer_call(_begin, "index migration begin")
        if reopened:
            logger.info("reopened %d outdated parks for one reparse", reopened)
            self._raw_wakeup.set()

    async def _run_storage_maintenance(self, *, expected_plan_id: str | None = None) -> None:
        """Run explicit storage maintenance through the existing writer/handle owner."""
        from recall.services.index_migration import begin_storage_migration, plan_storage_migration

        cfg = self._load_runtime_config()

        def begin(conn):
            if expected_plan_id is not None:
                plan = plan_storage_migration(conn, cfg)
                if plan.plan_id != expected_plan_id:
                    raise ValueError(
                        "storage maintenance plan changed before execution; inspect again"
                    )
            begin_storage_migration(conn, cfg, observer=self._jobs)
            self._migration_generation += 1

        def operation() -> None:
            try:
                self._database.call("storage_begin", begin)
                self._finish_storage_maintenance(cfg)
            except Exception as err:
                self._record_maintenance_failure(err)
                raise

        await self._writer_call(operation, "storage maintenance", storage_maintenance=True)

    def _finish_storage_maintenance(self, config: AppConfig) -> None:
        from recall.services.index_migration import (
            complete_storage_migration,
            migration_status,
            perform_storage_transition_owned,
            require_original_backup,
        )

        def inspect(conn):
            status = migration_status(conn)
            if status.storage_target is None or status.phase == "idle":
                return None
            require_original_backup(conn, config)
            if status.storage_eligible:
                conn.execute("FORCE CHECKPOINT").fetchone()
            return status

        status = self._database.call("storage_inspect", inspect)
        if status is None:
            return
        if status.storage_eligible:
            with self.database_maintenance():
                outcome = self._jobs.inline(
                    "storage_transition",
                    lambda: perform_storage_transition_owned(config, lifetime=self._jobs),
                )
                if isinstance(outcome, ObservedFailure):
                    outcome.raise_error()

        def finish(conn):
            status = migration_status(conn)
            if status.storage_version is None or status.storage_eligible:
                raise RuntimeError("persisted storage format has not been verified after reopen")
            if status.captured == 0:
                complete_storage_migration(conn)

        self._database.call("storage_finish", finish)

    def _record_maintenance_failure(self, error: Exception) -> None:
        self._jobs.observe(error, "maintenance")
        self._database.if_open(
            "maintenance_failure_metadata",
            lambda conn: conn.execute(
                "UPDATE index_migration_jobs SET "
                "phase='failed', error=? WHERE singleton AND phase != 'idle'",
                [f"{type(error).__name__}: {error}"],
            ).fetchone(),
        )

    async def _run_reconciliation_poll_loop(self) -> None:
        """Inventory and shared raw service progress independently of model latency."""
        inventory_task = self._jobs.spawn(
            "async:run_reconciliation_poll_loop", lambda: self._run_inventory_loop()
        )
        active_task = self._jobs.spawn(
            "async:run_reconciliation_poll_loop", lambda: self._run_active_observation_loop()
        )
        try:
            # Admission finishes before any captured work can settle. RPC reads
            # run independently; a refused resume leaves normal reads available.
            try:
                await self._maybe_begin_index_migration()
            except RpcError as err:
                if err.code == APP_LOCKED:
                    self._migration_check_needed = True
                logger.warning("index migration admission failed: %s", err)
            except Exception as err:
                logger.warning("index migration admission failed: %s", err)
            raw_woken = True
            while not self._shutdown_event.is_set():
                self._raw_wakeup.clear()
                self._schedule_wakeup.clear()
                worked = False
                repaired = 0
                try:
                    if self._migration_check_needed and not self._storage_maintenance_running():
                        self._migration_check_needed = False
                        try:
                            await self._maybe_begin_index_migration()
                        except RpcError as err:
                            if err.code == APP_LOCKED:
                                self._migration_check_needed = True
                            logger.warning("index migration admission failed: %s", err)
                        except Exception as err:
                            logger.warning("index migration admission failed: %s", err)
                    coalesce_due_at = self._commit_coalescer.next_ready_at(
                        bypass=self._coalesce_bypass_keys()
                    )
                    if (
                        raw_woken
                        or time.monotonic() >= self._raw_rescan_at
                        or (self._raw_retry_at is not None and time.time() >= self._raw_retry_at)
                        or (coalesce_due_at is not None and time.monotonic() >= coalesce_due_at)
                    ):
                        worked = await self._serve_raw_turn()
                    repaired = await self._repair_keyword_batch()
                    worked = worked or repaired > 0
                    await self._probe_keyword_read(idle=not worked)
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    logger.warning("raw reconciliation failed: %s", err)
                if worked and (self._raw_wakeup.is_set() or repaired > 0):
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._shutdown_event.wait(), timeout=0.01)
                    raw_woken = self._raw_wakeup.is_set()
                    continue
                # An idle scheduler waits for an edge: source activity, a
                # catalogued source, a released claim, a request left to the
                # drain, or lifted write pressure. `_schedule_wakeup` wakes the
                # wait only to recompute deadlines without running raw selection.
                due_at = min(self._raw_rescan_at, self._next_fts_repair_at)
                coalesce_due_at = self._commit_coalescer.next_ready_at(
                    bypass=self._coalesce_bypass_keys()
                )
                self._coalesce_scheduled_at = coalesce_due_at
                if coalesce_due_at is not None:
                    due_at = min(due_at, coalesce_due_at)
                if self._raw_retry_at is not None:
                    until_retry = min(self._raw_retry_at - time.time(), _RAW_CLOCK_CHECK_SECONDS)
                    due_at = min(due_at, time.monotonic() + until_retry)
                if self._keyword_read_gate.error is not None:
                    due_at = min(due_at, self._keyword_read_gate.due_at)
                elif self._config.fts.backend == "sqlite_sidecar":
                    due_at = min(due_at, self._next_keyword_read_probe_at)
                await self._wait_for_edge(
                    self._raw_wakeup,
                    self._schedule_wakeup,
                    timeout=max(0.01, due_at - time.monotonic()),
                )
                raw_woken = self._raw_wakeup.is_set()
        finally:
            inventory_task.cancel()
            active_task.cancel()
            for task in (inventory_task, active_task):
                with suppress(asyncio.CancelledError):
                    await task

    async def _run_startup_self_repair(self) -> None:
        from recall.services import self_repair

        def _repair() -> self_repair.StartupRepairOutcome:
            with self._database.exclusive() as database:
                return self_repair.run_startup_self_repair_on(
                    self._config,
                    database,
                    admission=self._recovery_admission,
                    progress=self._progress,
                )

        async with self._write_lock:
            outcome = await self._await_shared_conn_work(
                self._jobs.start(JobLane.WRITER, "startup_self_repair", _repair),
                "startup self-repair",
            )
        # The repair is verified and retired; a status reader must not see it in progress.
        self._progress.end()
        self._last_index_probe = outcome.probe
        self._index_verification_probe_reason = _startup_verification_reason(outcome.probe)
        if outcome.rebuild is not None:
            logger.warning(
                "startup index rebuild dropped=%d created=%d healed=%s elapsed=%.3fs",
                outcome.rebuild.dropped,
                outcome.rebuild.created,
                ",".join(outcome.rebuild.healed) or "-",
                outcome.rebuild.elapsed_seconds,
            )

    async def stop(self) -> None:
        try:
            await self._flush_coalesced_on_shutdown()
        except Exception as err:
            # Safe to continue shutdown: coalesced observations were already persisted
            # to source_files before entering the coalescer and will commit on next start.
            logger.warning(
                "shutdown coalesced flush aborted (%s); continuing shutdown because pending "
                "observations are durable in source_files",
                err,
            )
        self._shutdown_event.set()
        errors: list[BaseException] = []

        @contextmanager
        def cleanup(operation: str) -> Generator[None, None, None]:
            try:
                yield
            except BaseException as error:
                self._jobs.observe(error, operation)
                errors.append(error)

        with cleanup("stop:enrichment_idle"):
            self._set_enrichment_idle()
        with cleanup("stop:snapshot_cohorts"):
            await self._snapshot_cohorts.close()
        jobs = tuple(self._fresh_batches) + (
            (self._storage_maintenance_task,) if self._storage_maintenance_task is not None else ()
        )
        for job in jobs:
            job.cancel()
        if jobs:
            with cleanup("stop:resident_jobs"):
                await asyncio.gather(*jobs, return_exceptions=True)
        if self._server is not None:
            with cleanup("stop:server"):
                self._server.close()
                await self._server.wait_closed()
                self._server = None
        # Handlers send their terminal frame before sockets close.
        clients = tuple(self._client_tasks)
        if clients:
            with cleanup("stop:clients"):
                await asyncio.gather(*clients, return_exceptions=True)
        for execution in tuple(self._read_executions):
            with cleanup("stop:interrupt_read"):
                execution.cancel()
        # Drain precedes parent close. Each owner completes its cleanup before
        # propagating an error, so another cleanup failure cannot leak handles.
        async with self._write_lock:
            with cleanup("stop:owned_work"):
                await self._jobs.close()
            with cleanup("stop:database"):
                self._database.close()
        if self._owns_runtime_artifacts:
            with cleanup("stop:socket"):
                self._remove_socket()
            with cleanup("stop:pid_file"):
                self._remove_pid_file()
            self._owns_runtime_artifacts = False
        logger.info("RPC server stopped")
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("RPC shutdown failed", errors)

    def _signal_shutdown(self) -> None:
        logger.info("received shutdown signal")
        self._shutdown_event.set()
        try:
            terminated = self._terminate_codex_processes()
            if terminated:
                logger.info("terminated %d active codex subprocess(es)", terminated)
        except Exception:  # pragma: no cover - shutdown must never raise
            logger.exception("failed to terminate codex subprocesses during shutdown")

    def request_shutdown(self) -> None:
        self._shutdown_event.set()

    # ---- Watch mode integration ----

    async def _observe_watch_paths(self, runtime: LiveWatchRuntime, paths: tuple[str, ...]) -> bool:
        """Publish metadata before allowing notifications to leave readiness accounting."""
        from recall.db.source_files import SourceCatalog
        from recall.services.coordinator import capture_watch_observations
        from recall.services.reconciler import persist_inventory_batch
        from recall.services.watcher import WATCH_CAPTURE_ATTEMPTS, WATCH_CAPTURE_RETRY_SECONDS

        config = self._load_runtime_config()
        epoch = self._database_epoch
        observed_any = False
        for attempt in range(WATCH_CAPTURE_ATTEMPTS):
            if self._shutdown_event.is_set():
                return observed_any
            observed_from = runtime.clock.monotonic()
            resumed = runtime.queue.resumed_paths(paths)
            observations = await self._await_shared_conn_work(
                self._jobs.start(
                    JobLane.WRITER,
                    "rpc:capture_watch_observations",
                    bind(capture_watch_observations, config, paths),
                ),
                "watch observation capture",
            )
            batch, failures = observations.inventory, observations.failures
            self._sync_coalescer_config(config)
            bypass = self._coalesce_bypass_keys() if self._commit_coalescer.enabled else set()
            held_items = []
            persist_items = []
            for item in batch.files:
                key = source_key(item.source, item.source_path)
                if (
                    self._commit_coalescer.enabled
                    and item.source_path not in resumed
                    and self._commit_coalescer.is_held(key)
                    and not self._commit_coalescer.ready(key)
                    and key not in bypass
                    and not self._session_indexed.has_subscribers(item.source_path)
                ):
                    held_items.append(item)
                else:
                    persist_items.append(item)

            if persist_items or batch.refused:
                from recall.services.reconciler import InventoryBatch

                persist_batch = InventoryBatch(tuple(persist_items), batch.scope, batch.refused)

                @self._database.unit("persist")
                def persist(
                    conn: duckdb.DuckDBPyConnection, persist_batch=persist_batch
                ) -> tuple[tuple[str, ...], tuple[SourcePath, ...], tuple[SourcePath, ...]] | None:
                    if epoch != self._database_epoch:
                        return None
                    catalog = SourceCatalog(conn, clock=time.time)
                    changed_paths = persist_inventory_batch(
                        catalog, persist_batch, notification=True
                    )
                    captured: tuple[SourcePath, ...] = ()
                    pending_paths: tuple[SourcePath, ...] = ()
                    if persist_batch.files:
                        keys = tuple(
                            (item.source, item.source_path) for item in persist_batch.files
                        )
                        progress = catalog.progress(keys)
                        captured = tuple(
                            SourcePath(src, path)
                            for (src, path), item in progress.items()
                            if item.committed_generation > 0
                            and item.desired_generation > item.committed_generation
                        )
                        pending_paths = tuple(
                            SourcePath(src, path)
                            for (src, path), item in progress.items()
                            if item.desired_generation > item.committed_generation
                        )
                    return changed_paths, captured, pending_paths

                persisted = await self._writer_call(persist, "watch observation batch")
                if persisted is None:
                    return observed_any
                changed, captured, pending_paths = persisted
                for item in batch.refused:
                    self._source_views.discard(item.source)
                for item in (*persist_items, *batch.refused):
                    runtime.settle(item.source_path, observed_from)
                for path in changed:
                    self._note_source_activity(path, wake=False)
                if persist_items:
                    observed_any = True
                    sig_by_path = {
                        SourcePath(item.source, item.source_path): (
                            item.signature.mtime_ns,
                            item.signature.size,
                        )
                        for item in persist_items
                    }
                    captured_set = set(captured)
                    wake_needed = False
                    for sp in pending_paths:
                        if sp in captured_set and self._coalesce_mark(
                            sp,
                            config=config,
                            fingerprint=sig_by_path.get(sp),
                            immediate=sp.path in resumed,
                        ):
                            continue
                        self._record_observed_pending(sp, captured=sp in captured_set)
                        wake_needed = True
                    if wake_needed:
                        self._empty_raw_schedule = None
                        self._raw_wakeup.set()
            elif epoch != self._database_epoch:
                return observed_any

            # Already-held coalesced sessions have a durable pending observation in
            # source_files from their first write; update the quiet/max window in
            # memory without rewriting source_files on every intermediate write.
            for item in held_items:
                observed_any = True
                sp = SourcePath(item.source, item.source_path)
                self._coalesce_mark(
                    sp,
                    config=config,
                    fingerprint=(item.signature.mtime_ns, item.signature.size),
                )
                runtime.settle(item.source_path, observed_from)
                self._note_source_activity(item.source_path, wake=False)

            # Complete inventory owns missing membership and move proofs. A
            # vanished notification has no metadata left to capture or retry.
            for path in observations.absent_paths:
                runtime.settle(path, observed_from)
            if not failures:
                return observed_any
            for failure in failures:
                logger.warning(
                    "watch observation failed path=%s attempt=%d/%d reason=%s",
                    failure.path,
                    attempt + 1,
                    WATCH_CAPTURE_ATTEMPTS,
                    failure.detail,
                )
            if attempt + 1 == WATCH_CAPTURE_ATTEMPTS:
                for failure in failures:
                    runtime.settle(
                        failure.path,
                        observed_from,
                        failure=f"watch capture gave up after {WATCH_CAPTURE_ATTEMPTS} attempts: "
                        f"{failure.detail}",
                    )
            else:
                paths = tuple(failure.path for failure in failures)
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=WATCH_CAPTURE_RETRY_SECONDS * (attempt + 1),
                    )
        return observed_any

    async def _construct_watch_runtime(self) -> LiveWatchRuntime:
        from recall.services.watcher import build_live_watch_runtime

        cfg = self._config
        return await self._jobs.start(
            JobLane.WRITER,
            "build_live_watch_runtime",
            lambda: build_live_watch_runtime(config=cfg, source=cfg.daemon.source),
        )

    def _start_watch_mode(self, runtime: LiveWatchRuntime) -> asyncio.Task[None]:
        from recall.services.watch_metrics import WatchIndexMetrics
        from recall.services.watcher import (
            run_live_discovery_tick,
            start_live_watch_runtime,
        )

        cfg = runtime.config
        runtime.cancelled = self._shutdown_event.is_set
        self._watch_runtime = runtime
        self._watch_metrics = WatchIndexMetrics()
        loop = asyncio.get_running_loop()
        runtime.announce(
            marked=lambda: loop.call_soon_threadsafe(self._watch_wakeup.set),
            topology=lambda: loop.call_soon_threadsafe(self._inventory_wakeup.set),
        )

        async def _discovery_loop() -> None:
            await self._await_shared_conn_work(
                self._jobs.start(
                    JobLane.WRITER,
                    "rpc:start_live_watch_runtime",
                    bind(start_live_watch_runtime, runtime),
                ),
                "watch start",
            )
            interval = max(0.1, cfg.daemon.live_discovery_interval)
            seen = self._latest_look
            due_at = time.monotonic() + interval
            while not self._shutdown_event.is_set():
                if self._latest_look is seen:
                    await self._wait_for_edge(
                        self._look_arrival, timeout=max(0.0, due_at - time.monotonic())
                    )
                if self._shutdown_event.is_set():
                    break
                # Set first, so a sweep that fails is not tried back to back.
                due_at = time.monotonic() + interval
                try:
                    seen = await self._look_after(seen)
                    due_at = seen.finished_at + interval
                    await self._await_shared_conn_work(
                        self._jobs.start(
                            JobLane.WRITER,
                            "rpc:run_live_discovery_tick",
                            bind(run_live_discovery_tick, runtime, seen),
                        ),
                        "live observation",
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    logger.warning("watch discovery failed: %s", err)
                await self._harvest_usage_once(None, None, "usage harvest")

        async def _drain_loop() -> None:
            from recall.services.coordinator import WATCH_OBSERVATION_LIMIT, is_paused

            while not self._shutdown_event.is_set():
                self._watch_wakeup.clear()
                if is_paused(self._load_runtime_config()):
                    await self._wait_for_edge(self._watch_wakeup, timeout=_PAUSED_RECHECK_SECONDS)
                    continue
                ready_in = runtime.next_ready_in()
                if ready_in is None:
                    await self._wait_for_edge(self._watch_wakeup, timeout=None)
                    continue
                if ready_in > 0:
                    # A resumed transcript is due ahead of debounced writes.
                    await self._wait_for_edge(self._watch_wakeup, timeout=ready_in)
                    continue
                # Observation never waits for service: otherwise a burst's first
                # pending source prevents later notices from reaching the scheduler.
                ready = sorted(set(runtime.discovered.ready()) | set(runtime.queue.ready()))
                for start in range(0, len(ready), WATCH_OBSERVATION_LIMIT):
                    if self._shutdown_event.is_set():
                        break
                    try:
                        await self._observe_watch_paths(
                            runtime, tuple(ready[start : start + WATCH_OBSERVATION_LIMIT])
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as err:
                        logger.warning("watch observation batch failed: %s", err)
                # What is still ready was marked again or failed; do not spin on it.
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=0.25)

        drain_task = self._jobs.spawn("async:start_watch_mode", lambda: _drain_loop())
        discovery_task = self._jobs.spawn("async:start_watch_mode", lambda: _discovery_loop())
        drain_task.add_done_callback(lambda task: self._fail_on_watch_task_exit("drain", task))
        discovery_task.add_done_callback(
            lambda task: self._fail_on_watch_task_exit("discovery", task)
        )
        self._watch_drain_task = drain_task
        self._watch_discovery_task = discovery_task
        return drain_task

    async def _stop_watch_mode(self, runtime: LiveWatchRuntime) -> None:
        from recall.services.watcher import stop_live_watch_runtime

        task = self._watch_discovery_task
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            self._watch_discovery_task = None
        await self._jobs.finish("stop_live_watch_runtime", bind(stop_live_watch_runtime, runtime))
        self._watch_runtime = None
        self._watch_drain_task = None
        logger.info("watch mode stopped")

    # ---- Embed phase integration ----

    @measured_async(Stage.EMBED_CYCLE)
    async def _run_embed_batch(self, config: AppConfig, state: EmbedPhaseState) -> EmbedBatchResult:
        if self._wal_pressure_blocked:
            state.deferred_reason = "WAL pressure is waiting for checkpoint maintenance"
            state.record_outcome("wal-pressure")
            return EmbedBatchResult(0)
        # A manual cycle and the background timer must not snapshot/generate the
        # same pending inputs or operate a shared model concurrently.
        state.enter_stage("enrichment-lock")
        async with self._enrichment_lock:
            return await self._run_owned_embed_batch(config, state)

    async def _run_semantic_repair(self, config: AppConfig, state: EmbedPhaseState) -> int:
        from recall.db.semantic_repair import (
            GeneratedRepairs,
            RepairBatch,
            advance_semantic_audit,
            publish_semantic_repairs,
            select_semantic_repairs,
        )
        from recall.services.coordinator import is_paused
        from recall.services.embeddings import generate_semantic_repairs

        def snapshot(lease: DbLease) -> RepairBatch | None:
            if is_paused(config) or self._shutdown_event.is_set():
                return None
            batch = lease.call("semantic_repair:select", select_semantic_repairs)
            now = time.monotonic()
            if config.daemon.embed and now >= state.semantic_audit_next_at:
                state.semantic_audit_pending = advance_semantic_audit(lease)
                state.semantic_audit_next_at = now + _SEMANTIC_AUDIT_INTERVAL_SECONDS
            return batch

        state.enter_stage("snapshot")
        batch = await self._enrichment_writer_call(
            lambda: self._database.run("semantic_repair:select", snapshot),
            "semantic repair snapshot",
            affects_enrichment=False,
        )
        if batch is None:
            return 0
        state.semantic_repair_pending = bool(batch.messages or batch.tools or batch.reclassify)
        if not state.semantic_repair_pending:
            state.semantic_repair_error = None
            return 0

        if batch.messages or batch.tools:
            state.enter_stage("semantic-repair-generate")

            def generate():
                backend = state.load_backend()
                try:
                    return generate_semantic_repairs(batch, backend, config.embedding.batch_size)
                finally:
                    state.last_used_at = time.monotonic()

            generated = await self._await_shared_conn_work(
                self._jobs.start(JobLane.ENRICHMENT, "generate_semantic_repairs", generate),
                "semantic repair generation",
            )
        else:
            generated = GeneratedRepairs((), (), batch.reclassify)

        if is_paused(config) or self._shutdown_event.is_set():
            return 0

        def commit(lease: DbLease) -> int | None:
            # Pause takes the same writer turn. It may have won while this
            # generated batch was waiting for admission.
            if is_paused(config) or self._shutdown_event.is_set():
                return None
            return publish_semantic_repairs(lease, generated)

        state.enter_stage("semantic-repair-commit")
        committed = await self._enrichment_writer_call(
            lambda: self._database.run("semantic_repair:commit", commit),
            "semantic repair commit",
        )
        if committed is None:
            return 0
        state.semantic_repair_error = None
        return committed

    async def _run_owned_embed_batch(
        self, config: AppConfig, state: EmbedPhaseState
    ) -> EmbedBatchResult:
        """Snapshot and commit under the writer; models own no database handle."""
        from recall.services.coordinator import is_paused
        from recall.services.embed_phase import (
            find_eligible_pending_embeds,
            generate_prepared_embed_cycle_on,
            prepare_embed_cycle_on,
            publish_prepared_embed_cycle_on,
        )
        from recall.services.system_state import check_load, resolve_load_threshold

        if is_paused(config) or self._shutdown_event.is_set():
            state.record_outcome("paused")
            return EmbedBatchResult(0)
        state.enter_stage("configure")
        await self._await_shared_conn_work(
            self._jobs.start(
                JobLane.ENRICHMENT, "rpc:state.configure", bind(state.configure, config)
            ),
            "model configuration",
        )
        state.deferred_reason = None

        def preconditions():
            # The reason names which of the two ceilings applied and the power
            # state that selected it; the phase dates it (REQ-ADAPT-006).
            return check_load(
                resolve_load_threshold(
                    config.daemon.load_threshold, config.daemon.battery_threshold
                )
            )

        state.enter_stage("preconditions")
        allowed = await self._jobs.start(JobLane.WRITER, "rpc:preconditions", preconditions)
        if not allowed.ok:
            state.deferred_reason = allowed.reason
            state.record_outcome("deferred")
            return EmbedBatchResult(-1)

        repaired = 0
        if time.monotonic() >= state.semantic_repair_retry_at:
            state.semantic_repair_retry_at = 0.0
            try:
                repaired = await self._run_semantic_repair(config, state)
            except Exception as error:
                if self._stop_on_fatal_db(error, "semantic repair"):
                    raise
                state.semantic_repair_error = f"{type(error).__name__}: {error}"
                state.semantic_repair_retry_at = time.monotonic() + config.daemon.embed_backoff
                logger.error("semantic repair failed: %s", error)
        state.enter_stage("snapshot")
        started = time.monotonic()

        async def snapshot():
            return await self._enrichment_writer_call(
                lambda: self._database.run(
                    "embed_snapshot",
                    lambda lease: prepare_embed_cycle_on(
                        lease,
                        config,
                        state,
                        max_sessions=1,
                        should_stop=self._shutdown_event.is_set,
                        work_generation=self._write_lock.enrichment_generation,
                    ),
                ),
                "embed snapshot",
                affects_enrichment=False,
            )

        async def unload_and_return(outcome: str) -> EmbedBatchResult:
            state.record_outcome(outcome)
            state.enter_stage("unload")
            await self._jobs.finish("release_enrichment_model", state.maybe_unload)
            if repaired:
                state.record_batch(repaired, time.monotonic() - started)
            return EmbedBatchResult(0, repaired=repaired)

        prepared = await snapshot()
        if prepared.error is not None:
            state.last_error = prepared.error
            state.record_outcome("capacity-error")
            return EmbedBatchResult(-1)
        if not prepared.pending.session_ids:
            # An empty roster has no stall to pace on and no offender to
            # remember, whichever guard below ends the cycle.
            state.note_nothing_pending()
        if is_paused(config) or self._shutdown_event.is_set():
            return await unload_and_return("paused")
        if not prepared.sessions:
            outcome = (
                "capacity-scan"
                if prepared.selection_scanning
                else "cooldown-wait"
                if state.cooldown_status()[0]
                else "no-eligible-sessions"
            )
            return await unload_and_return(outcome)
        paced_for = state.stalled_for(prepared.pending)
        if paced_for > 0:
            # Pure pacing. This cycle attempts no commit, so it is not evidence
            # against the head session and must not extend the backoff either
            # (`REQ-ADAPT-016`).
            state.deferred_reason = (
                f"pending enrichment made no progress; retrying in {paced_for:.0f}s"
            )
            return await unload_and_return("stalled")

        state.enter_stage("generate")
        prepared = await self._await_shared_conn_work(
            self._jobs.start(
                JobLane.ENRICHMENT,
                "generate_prepared_embed_cycle",
                lambda: generate_prepared_embed_cycle_on(
                    config,
                    state,
                    prepared,
                    should_stop=self._shutdown_event.is_set,
                    observer=self._jobs,
                ),
            ),
            "embed generation",
        )
        state.last_error = prepared.error
        if prepared.error:
            state.record_outcome("generation-error")
            return EmbedBatchResult(-1)
        if is_paused(config) or self._shutdown_event.is_set():
            state.record_outcome("paused")
            return EmbedBatchResult(0)

        state.enter_stage("commit")

        @self._database.leased_unit("commit")
        def commit(lease: DbLease):
            # Freeze eligibility across both counts. Neither new raw writes nor
            # sessions crossing the idle threshold can manufacture drained work.
            # The roster is filtered exactly as the next cycle's snapshot will
            # filter it, so the stall signature taken from it can match.
            def work(conn: duckdb.DuckDBPyConnection):
                now = time.time()
                cooled_now = state.cooled_session_ids()
                before = find_eligible_pending_embeds(
                    conn,
                    config.daemon.embed_idle_session,
                    max_sessions=1,
                    cooled=cooled_now,
                    now=now,
                )
                self._track_duckdb_keyword_write(
                    config,
                    lambda: publish_prepared_embed_cycle_on(
                        lease,
                        prepared,
                        config,
                        should_stop=self._shutdown_event.is_set,
                        attempt_publication=self._keyword_gate.is_due,
                    ),
                    searchable_changed=lambda _: prepared.searchable_changed,
                )
                self._record_keyword_publication(prepared.keyword_publication, config)
                remaining = find_eligible_pending_embeds(
                    conn,
                    config.daemon.embed_idle_session,
                    max_sessions=1,
                    cooled=cooled_now,
                    now=now,
                )
                return max(0, before.total - remaining.total), remaining

            return lease.call("commit", work)

        drained, remaining = await self._enrichment_writer_call(commit, "embed commit")
        count(Counter.DRAINED, drained)
        state.record_pending(remaining)
        state.record_batch(drained + repaired, time.monotonic() - started)
        backoff = float(config.daemon.embed_backoff)
        cooled = state.note_commit_rejections(
            committed=prepared.committed_session_ids,
            rejected=[
                item.session.id
                for item in prepared.sessions
                if item.session.id in prepared.generated_session_ids
                and item.session.id not in prepared.committed_session_ids
            ],
            cooldown=backoff,
        )
        if cooled:
            logger.warning(
                "deprioritized %d session(s) for %.0fs after repeatedly discarding stale "
                "embed results: %s",
                len(cooled),
                backoff,
                ", ".join(cooled),
            )
        if not remaining.session_ids:
            state.note_nothing_pending()
        elif drained:
            state.clear_stalled()
        else:
            state.mark_stalled(remaining, backoff)
            state.deferred_reason = (
                f"deprioritized {len(cooled)} uncommittable session(s); cooling down"
                if cooled
                else "pending enrichment made no progress; cooling down"
            )
        state.record_outcome("drained" if drained else "no-progress")
        return EmbedBatchResult(drained, remaining, repaired=repaired)

    async def _yield_to_index_requests(self, state: EmbedPhaseState, *, timeout: float) -> None:
        """Stand down while an operator index request is in flight (`REQ-ADAPT-017`).

        An index request enriches each session it indexes under the same
        enrichment lock the drain holds, and the drain re-arms 0.01s after a
        draining cycle. Yielding here is what keeps the request's wait at one
        in-flight cycle instead of one cycle per changed session. The wait is
        bounded so a request that never finishes cannot disable enrichment.

        The yield is expected behaviour, so it is announced once per run of
        requests and escalates only when the scheduler served nothing while the
        drain stood down: a `--full` run otherwise wrote 15-30 WARNINGs
        describing a healthy daemon.
        """
        if not self._index_turns.in_flight:
            self._announced_index_yield = False
            return
        self._set_enrichment_idle()
        state.enter_stage("index-request-yield")
        state.deferred_reason = "yielding to an in-flight index request"
        if not self._announced_index_yield:
            self._announced_index_yield = True
            logger.info("embed loop yielding to %d index request(s)", self._index_turns.in_flight)
        served = self._raw_turns_served
        if await self._index_turns.wait_idle(timeout):
            self._announced_index_yield = False
        else:
            drained = self._raw_turns_served - served
            if drained:
                logger.info(
                    "embed loop resumed after %.0fs; %d index request(s) still working "
                    "(%d source(s) served meanwhile)",
                    timeout,
                    self._index_turns.in_flight,
                    drained,
                )
            else:
                logger.warning(
                    "embed loop resumed after %.0fs with %d index request(s) still in flight "
                    "and no source served in that window",
                    timeout,
                    self._index_turns.in_flight,
                )
        state.deferred_reason = None

    async def _start_embed_phase(self) -> asyncio.Task[None] | None:
        from recall.services.embed_phase import EmbedPhaseState

        state: EmbedPhaseState = self._embed_state or EmbedPhaseState(
            _config=self._load_runtime_config()
        )
        self._embed_state = state

        async def _embed_loop() -> None:
            interval = _EMBED_FIRST_WAIT_SECONDS
            while not self._shutdown_event.is_set():
                state.next_interval = interval
                state.enter_stage("wait")
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
                if self._shutdown_event.is_set():
                    break
                state.begin_timer_cycle()
                state.enter_stage("config-load")
                config = self._load_runtime_config()
                if not config.daemon.embed:
                    self._set_enrichment_idle()
                    async with self._enrichment_lock:
                        state.deferred_reason = "background enrichment disabled"
                        state.record_outcome("disabled")
                        await self._await_shared_conn_work(
                            self._jobs.finish("release_enrichment_model", state.maybe_unload),
                            "disabled model unload",
                        )
                    interval = min(config.daemon.embed_interval, 10)
                    continue
                await self._yield_to_index_requests(
                    state, timeout=float(config.daemon.embed_backoff)
                )
                if self._shutdown_event.is_set():
                    break
                try:
                    result = await self._run_embed_batch(config, state)
                    step = next_embed_step(result.drained, result.remaining, config)
                    # The same commit-time roster controls re-arming and search
                    # preference; no await separates those decisions.
                    if step.draining:
                        self._publish_drain()
                    else:
                        self._set_enrichment_idle()
                    interval = step.interval
                    if state.semantic_repair_retry_at:
                        retry_wait = max(0.0, state.semantic_repair_retry_at - time.monotonic())
                        interval = min(interval, retry_wait)
                    elif state.semantic_audit_pending or state.semantic_repair_pending:
                        interval = min(interval, _SEMANTIC_AUDIT_INTERVAL_SECONDS)
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    self._set_enrichment_idle()
                    state.last_error = f"{type(err).__name__}: {err}"
                    state.record_outcome("error")
                    logger.error("embed phase error: %s", err)
                    if self._stop_on_fatal_db(err, "embed_loop"):
                        return
                    interval = config.daemon.embed_backoff
                state.next_interval = interval
                if state.last_outcome != "drained":
                    logger.info(
                        "embed loop iteration=%d outcome=%s interval=%.2fs pending=%s",
                        state.loop_iterations,
                        state.last_outcome,
                        interval,
                        state.last_pending.total if state.last_pending else None,
                    )

        task = self._jobs.spawn("async:start_embed_phase", lambda: _embed_loop())
        task.add_done_callback(lambda _: self._set_enrichment_idle())
        return task

    def _publish_drain(self) -> None:
        """Background enrichment committed rows and re-armed for eligible work."""
        self._background_enrichment_idle.clear()

    def _set_enrichment_idle(self) -> None:
        self._background_enrichment_idle.set()


async def run_rpc_server(
    *,
    config: AppConfig | None = None,
    idle_timeout: float | None = None,
    watch: bool = False,
    shutdown_event: threading.Event | None = None,
) -> None:
    server = RpcServer(config=config)
    shutdown_task: asyncio.Task[None] | None = None
    if shutdown_event is not None:

        async def _bridge_shutdown() -> None:
            while not server._shutdown_event.is_set():
                requested = await server._jobs.start(
                    JobLane.TRANSPORT, "external_shutdown_wait", bind(shutdown_event.wait, 0.1)
                )
                if requested:
                    server.request_shutdown()
                    return

        shutdown_task = server._jobs.spawn("async:run_rpc_server", lambda: _bridge_shutdown())

    try:
        await server.start(idle_timeout=idle_timeout, watch=watch)
    finally:
        if shutdown_task is not None:
            shutdown_task.cancel()
            with suppress(asyncio.CancelledError):
                await shutdown_task


def start_server_blocking(
    *,
    config: AppConfig | None = None,
    idle_timeout: float | None = None,
    watch: bool = False,
    shutdown_event: threading.Event | None = None,
) -> None:
    """Start the RPC server, blocking until shutdown."""
    asyncio.run(
        run_rpc_server(
            config=config,
            idle_timeout=idle_timeout,
            watch=watch,
            shutdown_event=shutdown_event,
        )
    )
