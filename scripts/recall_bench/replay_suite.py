"""`replay`: measure builds on a recorded workload, repeatedly, and check every run.

Each build first indexes the same starting transcripts itself, once, so no run
includes one build catching up on another's index. Then each run replays the trace,
verifies the resulting index and frees the run directory. Builds take turns, so a
change in the host's other work falls on all of them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any

from .evidence import (
    BUILD_PATHS,
    TOOL_ROOT,
    JobFailed,
    JobIncomplete,
    Result,
    checkout_identity,
    tool_identity,
)
from .fs import Cancellation, NewTree
from .isolation import Build, Policy
from .replay import add_shared_arguments
from .replay_prepare import DEADLINE_SECONDS, SEED, add_trace_arguments

Progress = Callable[[dict[str, object]], None]

POLL_SECONDS = 0.5
STOP_SECONDS = 120.0
RUNS_MAX = 100
SETTLE_SECONDS = 3600.0
LOAD_POLL_SECONDS = 15.0
LOAD_WAIT_SECONDS_MAX = 6 * 3600.0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_trace_arguments(parser)
    parser.add_argument(
        "--build",
        action="append",
        required=True,
        help="checkout whose .venv runs recall; repeat to compare builds",
    )
    parser.add_argument(
        "--work", required=True, help="existing short directory holding the index and the runs"
    )
    parser.add_argument("--output", required=True, help="new evidence directory")
    parser.add_argument("--history-files", type=int, default=500, help="quiet files to index")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--runs", type=int, default=3, help="busy windows")
    parser.add_argument("--quiet-runs", type=int, default=1, help="windows without appends")
    parser.add_argument("--window", type=float, help="seconds (default: the whole trace)")
    parser.add_argument("--quiet-window", type=float, help="seconds for windows without appends")
    parser.add_argument(
        "--model-cache", help="scratch HF_HOME holding the model: measure with embedding on"
    )
    parser.add_argument(
        "--load5-max", type=float, help="start each step only below this 5-minute host load"
    )
    add_shared_arguments(parser)


@dataclass
class Arm:
    """One build, its starting index and its runs."""

    build: Path
    identity: dict[str, Any]
    work: Path
    measured: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"busy": [], "quiet": []}
    )
    lossy: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, build: Build, work: Path) -> Arm:
        identity = checkout_identity(build.path, BUILD_PATHS)
        name = str(identity["head"])[:8]
        if identity["dirty"]:
            name += f"-{str(identity['dirty_hash'])[:4]}"
        return cls(build.path, identity, work / name)

    @property
    def template(self) -> Path:
        return self.work / "template"

    @property
    def run_dir(self) -> Path:
        return self.work / "r"


def wait_for_load(limit: float | None, cancellation: Cancellation, progress: Progress) -> None:
    if limit is None or os.getloadavg()[1] < limit:
        return
    progress({"event": "phase", "phase": "load", "load5": os.getloadavg()[1]})
    until = time.monotonic() + LOAD_WAIT_SECONDS_MAX
    while os.getloadavg()[1] >= limit:
        cancellation.check()
        if time.monotonic() > until:
            raise JobIncomplete("load", f"the 5-minute load stayed at or above {limit}")
        time.sleep(LOAD_POLL_SECONDS)


def child(
    job: str,
    arguments: list[str],
    tree: NewTree,
    label: str,
    cancellation: Cancellation,
    *,
    loss_allowed: bool = False,
) -> dict[str, Any]:
    """Run another bench job to its outcome line; stop it if this one is cancelled.

    With `loss_allowed`, a job that failed only because rows were lost is returned:
    its numbers are complete.
    """
    command = [sys.executable, str(TOOL_ROOT / "scripts/bench.py"), job, *arguments]
    with ExitStack() as files:
        stdout: IO[bytes] = files.enter_context(open(tree.path / f"{label}.stdout", "xb"))
        stderr: IO[bytes] = files.enter_context(open(tree.path / f"{label}.stderr", "xb"))
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True
        )
        try:
            while process.poll() is None:
                cancellation.check()
                try:
                    process.wait(POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            # The child owns its daemon and stops it on TERM.
            process.terminate()
            process.wait(STOP_SECONDS)
            raise
    lines = (tree.path / f"{label}.stdout").read_bytes().splitlines()
    if not lines:
        raise JobFailed("child", f"{label} printed no outcome", status=process.returncode)
    outcome = json.loads(lines[-1])
    lost = outcome["outcome"] == "failed" and outcome["error"]["kind"] == "loss"
    if outcome["outcome"] != "passed" and not (lost and loss_allowed):
        failure = JobIncomplete if outcome["outcome"] == "incomplete" else JobFailed
        raise failure("child", f"{label} did not pass", child_error=outcome.get("error"))
    return outcome


def step(outcome: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in outcome["steps"] if item["step"] == name)


def headline(outcome: dict[str, Any]) -> dict[str, Any]:
    """One run's numbers, as the summary prints them."""
    replay = step(outcome, "replay")
    whole = replay["whole"]
    io = whole["io"]
    latencies = replay["latency_seconds"]
    return {
        "cpu_seconds": whole["cpu_seconds"],
        "work_yardsticks": replay["work_yardsticks"],
        "load1_mean": replay["load1_mean"],
        "warmup_cpu_percent": replay["warmup"]["cpu_percent"],
        "window_cpu_seconds": replay["window"]["cpu_seconds"],
        "measured_seconds": whole["seconds"],
        "observer_cpu_seconds_estimate": replay["observer"]["cpu_seconds_estimate"],
        "rss_bytes_peak": whole["rss_bytes_max"],
        "rss_bytes_mean": whole["rss_bytes_mean"],
        "written_bytes": io["write_bytes"] if isinstance(io, dict) else None,
        "freshness_seconds": replay["freshness_seconds"],
        "status_seconds": latencies["status"],
        "search_seconds": latencies["search"],
        "load1": [load["load1"] for load in replay["host_load"]],
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, object]:
    found: dict[str, object] = {"runs": len(runs)}
    for name in ("cpu_seconds", "work_yardsticks"):
        values = [run[name] for run in runs]
        middle = statistics.median(values)
        found[name] = {
            "median": middle,
            "worst": max(values),
            "range": max(values) - min(values),
            # Two builds closer than the range of one build's own runs are not told apart.
            "smallest_visible_difference_percent": 100 * (max(values) - min(values)) / middle
            if len(values) >= 3
            else None,
        }
    found["load1_mean"] = [run["load1_mean"] for run in runs]
    return found


def run(
    args: argparse.Namespace, result: Result, cancellation: Cancellation, progress: Progress
) -> None:
    if not 0 <= args.runs <= RUNS_MAX or not 0 <= args.quiet_runs <= RUNS_MAX:
        raise JobFailed("usage", f"--runs and --quiet-runs must be within 0..{RUNS_MAX}")
    if args.trace is None:
        raise JobFailed("usage", "--trace is required")
    policy = Policy.for_host()
    with ExitStack() as held:
        roots = held.enter_context(policy.open_write_roots())
        result.leftovers = roots.leftovers
        builds = [Build.resolve(policy, "--build", path) for path in args.build]
        work = held.enter_context(policy.open_tree("--work", args.work)).path
        arms = [Arm.of(build, work) for build in builds]
        if len({arm.work for arm in arms}) != len(arms):
            raise JobFailed("usage", "two --build checkouts hold the same code")
        target = held.enter_context(roots.new_directory("--output", args.output))
        tree = held.enter_context(target.create())
        tree.commit(cancellation)
        result.scope = {
            "builds": [{"path": str(arm.build), **arm.identity} for arm in arms],
            "tool": tool_identity(),
            "history_files": args.history_files,
            "embedding": bool(args.model_cache),
        }
        inputs = ["--trace", args.trace]
        if args.private_map:
            inputs += ["--private-map", args.private_map]
        model = ["--model-cache", args.model_cache] if args.model_cache else []
        try:
            turns = ["busy"] * args.runs + ["quiet"] * args.quiet_runs
            # A different build opens each round, so none always meets the same hour.
            planned = [
                (kind, arms[(place + turn) % len(arms)])
                for turn, kind in enumerate(turns)
                for place in range(len(arms))
            ]
            for number, (kind, arm) in enumerate(planned, 1):
                if not arm.template.exists():
                    wait_for_load(args.load5_max, cancellation, progress)
                    prepare(args, arm, [*inputs, *model], tree, result, cancellation, progress)
                wait_for_load(args.load5_max, cancellation, progress)
                label = f"{number}-{arm.work.name}-{kind}"
                measure(args, arm, kind, label, inputs, model, tree, result, cancellation, progress)
            result.step(
                "summary",
                builds=[
                    {
                        "head": arm.identity["head"],
                        "lossy_runs": arm.lossy,
                        **{kind: summarize(runs) for kind, runs in arm.measured.items() if runs},
                    }
                    for arm in arms
                ],
            )
            lossy = [label for arm in arms for label in arm.lossy]
            if lossy:
                raise JobFailed("loss", "a build lost or duplicated rows", runs=lossy)
        finally:
            result.end(sys.exc_info()[1])
            tree.publish(PurePosixPath("result.json"), result.to_json())


def prepare(
    args: argparse.Namespace,
    arm: Arm,
    inputs: list[str],
    tree: NewTree,
    result: Result,
    cancellation: Cancellation,
    progress: Progress,
) -> None:
    label = f"{arm.work.name}-prepare"
    progress({"event": "phase", "phase": label})
    arm.work.mkdir(exist_ok=True)
    prepared = child(
        "replay-prepare",
        [
            *inputs,
            *("--history-files", str(args.history_files), "--seed", str(args.seed)),
            *("--build", str(arm.build), "--run-dir", str(arm.run_dir)),
            *("--template", str(arm.template), "--output", str(tree.path / label)),
        ],
        tree,
        f"{label}-job",
        cancellation,
    )
    result.step("prepare", scope=prepared["scope"], index=step(prepared, "index"))


def measure(
    args: argparse.Namespace,
    arm: Arm,
    kind: str,
    label: str,
    inputs: list[str],
    model: list[str],
    tree: NewTree,
    result: Result,
    cancellation: Cancellation,
    progress: Progress,
) -> None:
    progress({"event": "phase", "phase": label})
    window = args.window if kind == "busy" else args.quiet_window or args.window
    replayed = child(
        "daemon-run",
        [
            *("--profile", "replay", *inputs, *model, "--template", str(arm.template)),
            *("--build", str(arm.build), "--run-dir", str(arm.run_dir)),
            *("--output", str(tree.path / label)),
            *("--warmup", str(args.warmup), "--tail", str(args.tail)),
            *("--settle-timeout", str(SETTLE_SECONDS), "--deadline", str(DEADLINE_SECONDS)),
            *(("--unobserved",) if args.unobserved else ()),
            *(("--quiet",) if kind == "quiet" else ()),
            *(("--window", str(window)) if window else ()),
        ],
        tree,
        f"{label}-replay",
        cancellation,
        loss_allowed=True,
    )
    scratch = arm.work / "s"
    verified = child(
        "replay-verify",
        [
            *inputs,
            *("--template", str(arm.template), "--build", str(arm.build)),
            *("--run-dir", str(arm.run_dir), "--scratch", str(scratch)),
            *("--output", str(tree.path / f"{label}-verify")),
        ],
        tree,
        f"{label}-verify-job",
        cancellation,
        loss_allowed=True,
    )
    lost = [item["error"] for item in (replayed, verified) if item["outcome"] != "passed"]
    if lost:
        arm.lossy.append(label)
    # Kept on any other failure, for diagnosis; the next run needs the same path.
    shutil.rmtree(arm.run_dir)
    shutil.rmtree(scratch)
    numbers = headline(replayed)
    arm.measured[kind].append(numbers)
    result.step(
        "run",
        label=label,
        build=arm.identity["head"],
        **numbers,
        search=step(replayed, "search"),
        sources={
            name: value for name, value in step(verified, "sources").items() if name != "step"
        },
        lost=lost,
        rows={name: step(verified, name)["tables"] for name in ("scratch", "parser", "history")},
    )
    progress(
        {
            "event": "run",
            "label": label,
            "cpu_seconds": numbers["cpu_seconds"],
            "lost": bool(lost),
        }
    )
