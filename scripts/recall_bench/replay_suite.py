"""`replay`: measure one build on a recorded workload, repeatedly, and check every run.

Prepares the starting index if the work directory has none, then for each run
replays the trace, verifies the resulting index and frees the run directory.
The index is prepared once and shared, so builds measured in the same work
directory start from the same bytes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import PurePosixPath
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
from .replay_prepare import SEED, add_trace_arguments

Progress = Callable[[dict[str, object]], None]

POLL_SECONDS = 0.5
STOP_SECONDS = 120.0
RUNS_MAX = 100
SETTLE_SECONDS = 3600.0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_trace_arguments(parser)
    parser.add_argument("--build", required=True, help="checkout whose .venv runs recall")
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
    add_shared_arguments(parser)


def child(
    job: str, arguments: list[str], tree: NewTree, label: str, cancellation: Cancellation
) -> dict[str, Any]:
    """Run another bench job to its outcome line; stop it if this one is cancelled."""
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
    if outcome["outcome"] != "passed":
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
    cpu = [run["cpu_seconds"] for run in runs]
    middle = statistics.median(cpu)
    return {
        "runs": len(runs),
        "cpu_seconds_median": middle,
        "cpu_seconds_worst": max(cpu),
        "cpu_seconds_range": max(cpu) - min(cpu),
        # Two builds closer than the range of one build's own runs are not told apart.
        "smallest_visible_difference_percent": 100 * (max(cpu) - min(cpu)) / middle
        if len(cpu) >= 3
        else None,
    }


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
        build = Build.resolve(policy, "--build", args.build)
        work = held.enter_context(policy.open_tree("--work", args.work)).path
        target = held.enter_context(roots.new_directory("--output", args.output))
        tree = held.enter_context(target.create())
        tree.commit(cancellation)
        result.scope = {
            "build": {"path": str(build.path), **checkout_identity(build.path, BUILD_PATHS)},
            "tool": tool_identity(),
            "history_files": args.history_files,
        }
        inputs = ["--trace", args.trace]
        if args.private_map:
            inputs += ["--private-map", args.private_map]
        template, run_dir = work / "template", work / "r"
        try:
            if not template.exists():
                progress({"event": "phase", "phase": "prepare"})
                prepared = child(
                    "replay-prepare",
                    [
                        *inputs,
                        *("--history-files", str(args.history_files), "--seed", str(args.seed)),
                        *("--build", args.build, "--run-dir", str(run_dir)),
                        *("--template", str(template), "--output", str(tree.path / "prepare")),
                    ],
                    tree,
                    "prepare-job",
                    cancellation,
                )
                result.step("prepare", scope=prepared["scope"], index=step(prepared, "index"))
            measured: dict[str, list[dict[str, Any]]] = {"busy": [], "quiet": []}
            planned = ["busy"] * args.runs + ["quiet"] * args.quiet_runs
            for index, kind in enumerate(planned):
                label = f"{index + 1}-{kind}"
                progress({"event": "phase", "phase": label})
                window = args.window if kind == "busy" else args.quiet_window or args.window
                replayed = child(
                    "daemon-run",
                    [
                        *("--profile", "replay", *inputs, "--template", str(template)),
                        *("--build", args.build, "--run-dir", str(run_dir)),
                        *("--output", str(tree.path / label)),
                        *("--warmup", str(args.warmup), "--tail", str(args.tail)),
                        *("--settle-timeout", str(SETTLE_SECONDS)),
                        *(("--unobserved",) if args.unobserved else ()),
                        *(("--quiet",) if kind == "quiet" else ()),
                        *(("--window", str(window)) if window else ()),
                    ],
                    tree,
                    f"{label}-replay",
                    cancellation,
                )
                scratch = work / "s"
                verified = child(
                    "replay-verify",
                    [
                        *inputs,
                        *("--template", str(template), "--build", args.build),
                        *("--run-dir", str(run_dir), "--scratch", str(scratch)),
                        *("--output", str(tree.path / f"{label}-verify")),
                    ],
                    tree,
                    f"{label}-verify-job",
                    cancellation,
                )
                # Kept on failure, for diagnosis; the next run needs the same path.
                shutil.rmtree(run_dir)
                shutil.rmtree(scratch)
                numbers = headline(replayed)
                measured[kind].append(numbers)
                checked = {
                    name: step(verified, name)["tables"]
                    for name in ("scratch", "parser", "history")
                }
                result.step(
                    "run", label=label, **numbers, search=step(replayed, "search"), rows=checked
                )
                progress({"event": "run", "label": label, "cpu_seconds": numbers["cpu_seconds"]})
            result.step(
                "summary", **{kind: summarize(runs) for kind, runs in measured.items() if runs}
            )
        finally:
            result.end(sys.exc_info()[1])
            tree.publish(PurePosixPath("result.json"), result.to_json())
