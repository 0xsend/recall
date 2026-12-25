"""The `replay` profile: a recorded workload at its own speed, against one daemon.

Appends are made on the trace's schedule, with the trace's ordinary read
traffic. The headline is the daemon's CPU from the window's first instant until
everything appended is settled, so work a build defers past the window still
counts.

What the bench itself asks for costs the daemon CPU too: one status a minute
and, for a sample of appends, a keyword search a second until the append is
found. Afterwards the same calls are repeated on the settled daemon to price
them, and the estimate is reported beside the headline, never subtracted.

Product floors are reported, not judged: a slow build is a result here. Losing,
duplicating or failing to find a row, work left undone, or an unanswered call, fails
the run, after its numbers are recorded.
"""

from __future__ import annotations

import argparse
import os
import queue
import statistics
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from .cli import Command
from .evidence import JobEnded, JobFailed, JobIncomplete
from .idle import Observer
from .isolation import Template
from .load import percentile
from .replay_prepare import Provenance, library
from .samplers import Sample, Yardstick, host_load, sample, summarize, yardsticks
from .trace import Read
from .transcripts import Library, Witness, location

if TYPE_CHECKING:
    from .daemon import Profile
    from .supervisor import Child

LOOP_SECONDS = 0.01
SAMPLE_SECONDS = 1.0
STATUS_SECONDS = 60.0
CALL_SECONDS_MAX = 60.0
PROBES = 40
PROBE_WORKERS = 4
PROBE_INTERVAL_SECONDS = 1.0
PROBE_SECONDS_MAX = 120.0
CHECK_WORKERS = 4
CHECK_LIMIT = 200
# Work still undone this long after the window is never going to be done. With embedding,
# a session first waits ten idle minutes, and then its turn.
DRAIN_SECONDS_MAX = 300.0
DRAIN_EMBEDDING_SECONDS_MAX = 2400.0
PRICE_CALLS = 20
PRICE_IDLE_SECONDS = 20.0


def add_arguments(parser: argparse._ActionsContainer) -> None:
    parser.add_argument("--quiet", action="store_true", help="make no appends: the idle cost")
    add_shared_arguments(parser)


def add_shared_arguments(parser: argparse._ActionsContainer) -> None:
    """Options the suite passes on to every run."""
    parser.add_argument(
        "--unobserved",
        action="store_true",
        help="make only the trace's own reads: no freshness or status, for small CPU totals",
    )
    parser.add_argument(
        "--warmup", type=float, default=60.0, help="settled seconds before the window opens"
    )
    parser.add_argument(
        "--tail", type=float, default=30.0, help="least seconds measured after the window"
    )


@dataclass(frozen=True)
class Due:
    """One append, its bytes already made."""

    at: float
    path: Path
    source: str
    data: bytes
    witnesses: tuple[Witness, ...]


@dataclass
class Plan:
    content: Library
    provenance: Provenance
    window_seconds: float
    quiet: bool
    observed: bool
    warmup_seconds: float
    tail_seconds: float


def plan_from(args: argparse.Namespace, template: Template, run_dir: str) -> Plan:
    """Refuse a trace, seed or run path other than the one the index was built for."""
    provenance = Provenance.of(template)
    content = library(args.trace, args.private_map, provenance.seed)
    window = args.window or float(content.trace.window_seconds)
    mismatched = [
        name
        for name, given, needed in (
            ("--trace", content.trace.sha256(), provenance.trace_sha256),
            ("--private-map", content.mode, provenance.mode),
            ("--run-dir", run_dir, provenance.run_dir),
            ("--model-cache", bool(args.model_cache), provenance.embedded),
        )
        if given != needed
    ]
    if mismatched:
        raise JobFailed(
            "usage",
            "the template was prepared for other inputs",
            mismatched=mismatched,
            prepared=provenance.model_dump(),
        )
    if window > content.trace.window_seconds or min(args.warmup, args.tail) < 0:
        raise JobFailed("usage", "--window exceeds the trace, or a wait is negative")
    return Plan(
        content, provenance, window, args.quiet, not args.unobserved, args.warmup, args.tail
    )


def schedule(content: Library, root: Path, window_seconds: float) -> list[Due]:
    """Every append of the window in time order, with its bytes and witnesses."""
    due: list[Due] = []
    for file in content.trace.active:
        source = content.content(file)
        # Later records refer to earlier ones, so the starting bytes are made first.
        for _chunk in source.start():
            pass
        path = root / location(file, content.seed)
        for item in file.appends:
            written = source.append(item)
            if item.at_ms / 1000 < window_seconds:
                due.append(
                    Due(item.at_ms / 1000, path, file.source, written.data, written.witnesses)
                )
    return sorted(due, key=lambda item: item.at)


@dataclass
class Call:
    kind: Read
    seconds: float
    error: str | None


@dataclass
class Found:
    append: int
    seconds: float
    searches: int
    found: bool


def _not_found(error: BaseException | None) -> bool:
    from recall.core.rpc_types import APP_NOT_FOUND, RpcCallError

    return isinstance(error, RpcCallError) and error.code == APP_NOT_FOUND


@dataclass
class Client:
    """One connection's calls. Each thread owns one."""

    observer: Observer
    calls: list[Call] = field(default_factory=list)

    def call(self, kind: Read, params: dict[str, object]) -> object:
        method = {
            "status": "recall.daemon_status",
            "live": "recall.live",
            "search": "recall.search",
            "list": "recall.list",
            "show": "recall.show",
        }[kind]
        started = time.monotonic()
        try:
            reply = self.observer.call(method, params, until=started + CALL_SECONDS_MAX)
        except JobEnded as error:
            # A search within a session the daemon has not indexed yet has no rows to
            # return. One that never appears still fails the search for every append.
            unindexed = kind == "search" and _not_found(error.__cause__)
            failure = None if unindexed else str(error)
            self.calls.append(Call(kind, time.monotonic() - started, failure))
            return None
        self.calls.append(Call(kind, time.monotonic() - started, None))
        return reply

    def search(self, item: Witness, source: str, path: Path, limit: int) -> int:
        """How many rows answer the witness's query with its text at its path."""
        from recall.core.ids import session_id

        params: dict[str, object] = {"query": item.query, "mode": "keyword", "limit": limit}
        if not item.unique:
            params["session"] = session_id(source, str(path))
        reply = self.call("search", params)
        rows = reply.get("results") if isinstance(reply, dict) else reply
        return sum(item.matches(row, str(path)) for row in rows) if isinstance(rows, list) else 0


class Clients:
    """Hands every thread its own connection and collects what they saw."""

    def __init__(self, profile: Profile, daemon: Child) -> None:
        self.profile, self.daemon = profile, daemon
        self.made: list[Client] = []

    def new(self) -> Client:
        run_dir = self.profile.run_dir
        client = Client(Observer(run_dir.path, self.daemon.pid, run_dir.config_text()))
        self.made.append(client)
        return client

    def calls(self, kind: Read | None = None) -> list[Call]:
        return [c for client in self.made for c in client.calls if kind is None or c.kind == kind]

    def close(self) -> None:
        for client in self.made:
            client.observer.close()


def reads(
    per_hour: dict[Read, float], window_seconds: float, observed: bool
) -> list[tuple[float, Read]]:
    """The trace's reads, evenly spaced, and when observed the bench's own status calls."""
    statuses = int(window_seconds / STATUS_SECONDS) if observed else 0
    planned: list[tuple[float, Read]] = [(at * STATUS_SECONDS, "status") for at in range(statuses)]
    for kind, rate in per_hour.items():
        if rate > 0:
            step = 3600 / rate
            # A read the host makes less than every other window does not occur in one.
            count = round(window_seconds / step)
            planned += [((index + 0.5) * window_seconds / count, kind) for index in range(count)]
    return sorted(planned)


def _read(client: Client, kind: Read) -> None:
    params: dict[Read, dict[str, object]] = {
        "status": {},
        "live": {"limit": 50},
        "search": {"query": "pudervi nera", "mode": "keyword", "limit": 20},
        "list": {"limit": 50},
    }
    if kind != "show":
        client.call(kind, params[kind])
        return
    rows = client.call("list", {"limit": 1})
    if isinstance(rows, dict):
        rows = rows.get("sessions")
    if isinstance(rows, list) and rows and isinstance(rows[0], dict):
        client.call("show", {"session_id": rows[0]["id"], "tail": 20})


@dataclass
class Window:
    """Runs the schedule; the caller's thread makes the appends and the samples."""

    profile: Profile
    daemon: Child
    clients: Clients
    due: list[Due]
    plan: Plan
    samples: list[Sample] = field(default_factory=list)
    yardstick: Yardstick = field(default_factory=Yardstick)
    yardstick_seconds: list[float] = field(default_factory=list)
    loads: list[float] = field(default_factory=list)
    probes: list[Found] = field(default_factory=list)
    late_seconds_max: float = 0.0
    done: threading.Event = field(default_factory=threading.Event)

    def take(self) -> None:
        self.samples.append(sample(self.daemon.process))
        self.yardstick_seconds.append(self.yardstick.cpu_seconds())
        self.loads.append(os.getloadavg()[0])

    def run(self) -> float:
        """Return the monotonic time the window opened."""
        observed = enumerate(self.due if self.plan.observed else [])
        candidates = [index for index, item in observed if item.witnesses]
        stride = max(1, len(candidates) // PROBES)
        chosen = set(candidates[::stride][:PROBES])
        pending: queue.Queue[tuple[int, float] | None] = queue.Queue()
        started = time.monotonic()
        with ThreadPoolExecutor(PROBE_WORKERS + 1) as pool:
            workers = [pool.submit(self._probe, pending) for _ in range(PROBE_WORKERS)]
            workers.append(pool.submit(self._reads, started))
            try:
                self._append(started, chosen, pending)
                for _ in range(PROBE_WORKERS):
                    pending.put(None)
                while not all(worker.done() for worker in workers):
                    self.tick()
            except BaseException:
                self.done.set()
                for _ in range(PROBE_WORKERS):
                    pending.put(None)
                raise
            for worker in workers:
                worker.result()
        return started

    def _append(
        self, started: float, chosen: set[int], pending: queue.Queue[tuple[int, float] | None]
    ) -> None:
        for index, item in enumerate(self.due):
            while (wait := started + item.at - time.monotonic()) > 0:
                self.tick(min(wait, LOOP_SECONDS))
            self.late_seconds_max = max(self.late_seconds_max, -wait)
            item.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(item.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                if os.write(descriptor, item.data) != len(item.data):
                    raise OSError("short append")
            finally:
                os.close(descriptor)
            if index in chosen:
                pending.put((index, time.monotonic()))
        while time.monotonic() < started + self.plan.window_seconds:
            self.tick()

    def tick(self, seconds: float = LOOP_SECONDS) -> None:
        now = time.monotonic()
        if not self.samples or now - self.samples[-1].at >= SAMPLE_SECONDS:
            if self.daemon.exited():
                raise JobFailed("daemon_exited", "the daemon exited during the window")
            self.profile.supervisor.check()
            self.take()
        self.profile.supervisor.wait_quietly(seconds, self.profile.deadline)

    def _reads(self, started: float) -> None:
        client = self.clients.new()
        for at, kind in reads(
            self.plan.content.trace.reads_per_hour, self.plan.window_seconds, self.plan.observed
        ):
            if self.done.wait(max(0.0, started + at - time.monotonic())):
                return
            _read(client, kind)

    def _probe(self, pending: queue.Queue[tuple[int, float] | None]) -> None:
        client = self.clients.new()
        while (item := pending.get()) is not None:
            index, appended = item
            due = self.due[index]
            searches = 0
            while not self.done.is_set():
                began = time.monotonic()
                searches += 1
                found = client.search(due.witnesses[-1], due.source, due.path, 10) > 0
                if found or time.monotonic() - appended > PROBE_SECONDS_MAX:
                    seconds = time.monotonic() - appended
                    self.probes.append(Found(index, seconds, searches, found))
                    break
                self.done.wait(max(0.0, began + PROBE_INTERVAL_SECONDS - time.monotonic()))


def latency(calls: list[Call]) -> dict[str, object]:
    return spread([call.seconds for call in calls if call.error is None])


def spread(values: list[float]) -> dict[str, object]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def price(profile: Profile, daemon: Child, client: Client, due: list[Due]) -> dict[str, float]:
    """The CPU one bench search and one status cost the settled daemon."""

    def burn(calls: Iterator[Callable[[], object]]) -> tuple[float, float]:
        before, started = sample(daemon.process).cpu_seconds, time.monotonic()
        for call in calls:
            call()
        return sample(daemon.process).cpu_seconds - before, time.monotonic() - started

    def wait() -> None:
        profile.supervisor.wait_quietly(PRICE_IDLE_SECONDS, profile.deadline)

    idle_cpu, idle_seconds = burn(iter([wait]))
    rate = idle_cpu / idle_seconds
    costs = {"idle_cpu_per_second": rate}
    item = next((item for item in due if item.witnesses), None)
    searches = (
        (lambda: client.search(item.witnesses[-1], item.source, item.path, 10))
        if item is not None
        else None
    )
    for name, call in (("search", searches), ("status", lambda: client.call("status", {}))):
        if call is not None:
            cpu, seconds = burn(iter([call] * PRICE_CALLS))
            costs[f"{name}_cpu_seconds"] = max(0.0, cpu - rate * seconds) / PRICE_CALLS
    return costs


def find_all(clients: Clients, due: list[Due], check: Callable[[], None]) -> dict[str, object]:
    """Search for every witness: a unique one must be found exactly once."""
    items = [(item, witness) for item in due for witness in item.witnesses]
    local = threading.local()

    def rows(pair: tuple[Due, Witness]) -> int:
        if not hasattr(local, "client"):
            local.client = clients.new()
        item, witness = pair
        return local.client.search(witness, item.source, item.path, CHECK_LIMIT)

    missing = duplicated = 0
    with ThreadPoolExecutor(CHECK_WORKERS) as pool:
        for (_item, witness), count in zip(items, pool.map(rows, items), strict=True):
            check()
            missing += count == 0
            duplicated += witness.unique and count > 1
    return {"searched": len(items), "missing": missing, "duplicated": duplicated}


def run(profile: Profile, plan: Plan) -> None:
    from . import daemon as floors

    result = profile.result
    due = [] if plan.quiet else schedule(plan.content, profile.run_dir.path, plan.window_seconds)
    result.step("schedule", appends=len(due), append_bytes=sum(len(item.data) for item in due))
    # A run's files are copies, so the daemon first verifies every one of them again.
    profile.catalog_seconds_max = profile.args.settle_timeout
    daemon, settled_stats = profile.boot()
    with ExitStack() as held:
        clients = Clients(profile, daemon)
        held.callback(clients.close)
        profile.phase("warmup")
        booted = sample(daemon.process)
        profile.supervisor.wait_quietly(plan.warmup_seconds, profile.deadline)
        profile.phase("window")
        load_before = host_load()
        window = Window(profile, daemon, clients, due, plan)
        window.take()
        warmup = summarize([booted, *window.samples])
        started = window.run()
        window.take()
        in_window = list(window.samples)
        window_calls = {kind: clients.calls(kind) for kind in ("status", "search", "live", "list")}
        profile.phase("drain")
        while time.monotonic() < started + plan.window_seconds + plan.tail_seconds:
            window.tick()
        profile.settle_seconds_max = (
            DRAIN_EMBEDDING_SECONDS_MAX if plan.provenance.embedded else DRAIN_SECONDS_MAX
        )
        settled = True
        try:
            profile.settle(profile.cli_json(Command.daemon_status()), daemon.exited)
        except JobIncomplete as error:
            if error.kind != "settle_timeout":
                raise
            settled = False
        window.take()
        whole = summarize(window.samples)
        profile.phase("price")
        costs = price(profile, daemon, clients.new(), due)
        searches = sum(item.searches for item in window.probes)
        statuses = len(window_calls["status"])
        result.step(
            "replay",
            quiet=plan.quiet,
            settled=settled,
            observed=plan.observed,
            mode=plan.provenance.mode,
            history_files=plan.provenance.history_files,
            embedding=plan.provenance.embedded,
            # The daemon had caught up before this; a high rate here says it had not.
            warmup=warmup,
            window=summarize(in_window),
            whole=whole,
            work_yardsticks=yardsticks(window.samples, window.yardstick_seconds),
            yardstick_seconds=spread(window.yardstick_seconds),
            load1_mean=statistics.fmean(window.loads),
            observer={
                **costs,
                "probe_searches": searches,
                "status_calls": statuses,
                "cpu_seconds_estimate": searches * costs.get("search_cpu_seconds", 0.0)
                + statuses * costs["status_cpu_seconds"],
            },
            freshness_seconds=spread([item.seconds for item in window.probes]),
            probes_not_found=sum(not item.found for item in window.probes),
            latency_seconds={kind: latency(calls) for kind, calls in window_calls.items()},
            append_late_seconds_max=window.late_seconds_max,
            host_load=[load_before, host_load()],
        )
        profile.phase("search")
        found = find_all(clients, due, profile.supervisor.check)
        result.step("search", **found)
        turns = profile.turns(daemon, started)
        profile.tree.write_new(profile.tree.root, PurePosixPath("turns.json"), floors._dump(turns))
        profile.tree.write_new(
            profile.tree.root,
            PurePosixPath("probes.json"),
            floors._dump([asdict(item) for item in window.probes]),
        )
        profile.tree.write_new(
            profile.tree.root,
            PurePosixPath("samples.jsonl"),
            b"".join(floors._line(item.to_json()) for item in window.samples),
        )
        failed = [call.error for call in clients.calls() if call.error is not None]
        result.step(
            "final",
            stats=profile.cli_json(Command.stats()),
            settled_stats=settled_stats,
            generation_errors=turns["generation_errors"],
            failed_calls=failed[:20],
        )
        result.scope["replay"] = plan.provenance.model_dump()
        if found["missing"] or found["duplicated"] or not settled:
            raise JobFailed(
                "loss",
                "an appended row is missing or duplicated, or work was left undone",
                settled=settled,
                **found,
            )
        if failed or turns["generation_errors"]:
            raise JobFailed("calls", "a call failed or the daemon counted errors", failed=failed)
