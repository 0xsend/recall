"""Drive `bench.py daemon-run --profile append|cohort` with real processes.

The build under test is this checkout, against a template prepared from an
empty synthetic backup and a pool of generated Claude Code transcripts. A
stand-in build runs this checkout's recall with one writer turn held past
five seconds, to show that a breached floor fails the run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import uuid
from argparse import Namespace
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import duckdb as duckdb
import psutil
import pytest
from recall import _native

from scripts.recall_bench import load
from scripts.recall_bench.catalog import RECOVERY_SECONDS
from scripts.recall_bench.daemon import Profile
from scripts.recall_bench.evidence import JobFailed, Result
from scripts.recall_bench.isolation import SOURCES
from scripts.recall_bench.load import (
    Appended,
    Call,
    Driver,
    ExitWatch,
    Freshness,
    LiveDrainObserver,
)
from scripts.recall_bench.turns import TURN_STAGES
from scripts.recall_bench.visibility import Searchable, Visibility, Witness
from scripts.recall_bench.workload import Appender, Workload, Write
from tests.test_scripts.test_bench_daemon import (
    BENCH,
    FLOOR_BENCH,
    FUNCTIONAL_BENCH,
    NATIVE,
    SERVICE_TOOLS,
    Lane,
    Locked,
    assert_every_group_gone,
    assert_home_untouched,
    assert_lock_released,
    assert_no_service_reach,
    bench,
    compiled_recall,
    recorded_history,
    synthetic_backup,
)

ROOT = Path(__file__).resolve().parents[2]
POOL_FILES = 3
POOL_LINES = 400
# Two appenders, ten writes each (BRIEF judges freshness over at least 20), two pool copies.
WORKLOAD = ("--appenders", "2", "--writes", "10", "--interval-ms", "100", "--copies", "2")
STEP_FIELDS = ("seed", "workload", "drain", "verify", "final")


@dataclass
class ReplayClock:
    at: float = 100.0

    def advance(self, seconds: float) -> None:
        assert seconds >= 0
        self.at += seconds

    def monotonic(self) -> float:
        return self.at


@pytest.fixture(scope="module")
def lane(tmp_path_factory: pytest.TempPathFactory) -> Lane:
    """A short write root, and canaries first on the tool's own PATH."""
    root = tmp_path_factory.mktemp("bp")
    canary_bin = root / "canary-bin"
    canary_bin.mkdir()
    log = root / "canary-invocations"
    for name in SERVICE_TOOLS:
        script = canary_bin / name
        script.write_text(f"#!/bin/sh\necho \"$0 $*\" >> '{log}'\nexit 97\n")
        script.chmod(0o755)
    environment = dict(os.environ)
    environment["PATH"] = f"{canary_bin}:{environment['PATH']}"
    environment["BENCH_WRITE_ROOTS"] = str(root)
    return Lane(root, log, environment)


def transcript(lines: int) -> str:
    """A Claude Code session of alternating user and assistant text messages."""
    rows = []
    for index in range(lines):
        role = "user" if index % 2 == 0 else "assistant"
        minute, second = divmod(index, 60)
        rows.append(
            json.dumps(
                {
                    "type": "message",
                    "timestamp": f"2026-10-30T10:{minute:02d}:{second:02d}Z",
                    "message": {
                        "role": role,
                        "content": [{"type": "text", "text": f"{role} line {index} of the pool"}],
                    },
                }
            )
        )
    return "\n".join(rows) + "\n"


@pytest.fixture(scope="module")
def template(lane: Lane) -> Path:
    directory = lane.new("pool-src")
    backup = synthetic_backup(directory, NATIVE)
    pool = directory / "pool"
    (pool / "claude_code").mkdir(parents=True)
    for number in range(POOL_FILES):
        name = str(uuid.UUID(int=number + 1, version=4))
        (pool / "claude_code" / f"{name}.jsonl").write_text(transcript(POOL_LINES))
    recorded_history(pool)
    template = lane.new("tp")
    status, line = bench(
        lane, "prepare", "--backup", backup, "--template", template, "--source-pool", pool
    )
    assert (status, line["outcome"]) == (0, "passed"), line
    return template


def run_args(
    template: Path, output: Path, run: Path, profile: str, build: Path = ROOT
) -> list[str | Path]:
    return [
        "--template", template, "--build", build, "--output", output, "--run-dir", run,
        "--profile", profile, *WORKLOAD,
    ]  # fmt: skip


def independent_counts(run: Path, scratch: Path) -> dict[str, int]:
    """Index the run's final transcripts from scratch with the build, without a daemon."""
    roots = scratch / "roots"
    shutil.copytree(run / "pool", roots)
    data = scratch / "data"
    data.mkdir()
    config = scratch / "config.toml"
    config.write_text(
        "".join(f'[sources.{source}]\nroots = ["{roots / source}"]\n' for source in SOURCES)
    )
    script = textwrap.dedent(
        """
        from recall.services.indexer import index_sessions
        index_sessions(source=None, full=False, recreate=True, verbose=False)
        """
    )
    environment = {key: value for key, value in os.environ.items() if not key.startswith("RECALL_")}
    environment.update(
        RECALL_DATA_DIR=str(data),
        RECALL_CONFIG_PATH=str(config),
        RECALL_DB_PATH=str(data / "recall.duckdb"),
        RECALL_LOCK_PATH=str(data / "recall.lock"),
    )
    subprocess.run([sys.executable, "-c", script], env=environment, check=True, timeout=300)
    counts: dict[str, int] = {}
    with _native.duckdb_connect(str(data / "recall.duckdb"), read_only=True) as database:
        for table in ("sessions", "messages"):
            row = database.execute(f"SELECT count(*) FROM {table}").fetchone()
            assert row is not None
            counts[table] = row[0]
    return counts


@dataclass(frozen=True)
class Finished:
    output: Path
    run: Path
    status: int
    result: dict


@pytest.fixture(scope="module")
def append_run(lane: Lane, template: Path) -> Finished:
    """One append run on the `with_bench_lock.py -- bench.py` shape."""
    output, run, queue = lane.new("o-append"), lane.new("r-append"), lane.new("queue")
    locked = Locked(lane, queue, *run_args(template, output, run, "append"))
    status, result = locked.finish()
    assert_lock_released(lane, queue)
    return Finished(output, run, status, result)


@pytest.fixture(scope="module")
def slow_run(lane: Lane, template: Path, tmp_path_factory: pytest.TempPathFactory) -> Finished:
    """One append run of a build whose first writer turn takes 5.5 s."""
    build = slow_writer_build(tmp_path_factory.mktemp("slow"))
    output, run = lane.new("o-slow"), lane.new("r-slow")
    status, result = bench(
        lane, "daemon-run", *run_args(template, output, run, "append", build), entry=BENCH
    )
    return Finished(output, run, status, result)


def test_an_append_run_passes_with_exact_counts(
    lane: Lane, append_run: Finished, tmp_path: Path
) -> None:
    output, run, status, result = (
        append_run.output, append_run.run, append_run.status, append_run.result
    )  # fmt: skip
    assert (status, result["outcome"]) == (0, "passed"), result
    steps = {step["step"]: step for step in result["steps"]}
    assert set(STEP_FIELDS) <= steps.keys()
    # Two copies of three transcripts, each seeded with 70% of its lines.
    assert steps["seed"]["sessions"] == 2 * POOL_FILES
    appended = [json.loads(line) for line in (output / "appends.jsonl").read_text().splitlines()]
    assert len(appended) == steps["workload"]["appends"] == 20
    assert sum(item["lines"] for item in appended) == steps["final"]["appended_lines"]
    assert sum(item["bytes"] for item in appended) == steps["final"]["appended_bytes"]
    # Every transcript in the run holds exactly its seed plus its appends.
    seeded = int(POOL_LINES * 0.7)
    files = sorted((run / "pool/claude_code").rglob("*.jsonl"))
    assert len(files) == 2 * POOL_FILES
    lines = sum(len(path.read_bytes().splitlines()) for path in files)
    assert lines == 2 * POOL_FILES * seeded + steps["final"]["appended_lines"]
    # The daemon's final counts equal an independent index of the same transcripts.
    final = steps["final"]["stats"]
    expected = independent_counts(run, tmp_path / "independent")
    assert (final["sessions"], final["messages"]) == (expected["sessions"], expected["messages"])
    assert steps["verify"] == {"step": "verify", "sessions": 2 * POOL_FILES, "mismatched": 0}
    floors = steps["final"]["floors"]
    observations = [
        json.loads(line) for line in (output / "freshness.jsonl").read_text().splitlines()
    ]
    assert {item["index"] for item in observations} == set(range(20))
    assert all(item["show_at"] >= item["search_at"] >= item["appended_at"] for item in observations)
    assert floors["freshness_seconds"]["count"] == 20
    assert steps["committed"]["freshness_seconds"] == floors["freshness_seconds"]
    assert (
        "per-append freshness at the append schedule (profile append)"
        not in result["scope"]["missing"]
    )
    assert_no_service_reach(lane, result, run)
    assert_every_group_gone(output)
    assert_home_untouched(lane)


def schedule(finished: Finished) -> list[tuple[Path, int, int, int]]:
    appended = (finished.output / "appends.jsonl").read_text().splitlines()
    return [
        (
            Path(item["path"]).relative_to(finished.run),
            item["lines"],
            item["bytes"],
            item["end_size"],
        )
        for item in map(json.loads, appended)
    ]


@pytest.mark.parametrize("lines_total", [20, 21, 200, 1000])
def test_every_line_total_of_at_least_one_line_per_write_is_scheduled_exactly(
    lines_total: int,
) -> None:
    workload = Workload(
        copies=2, seed_fraction=0.7, copy_seed=93, seed=59, appenders=2, writes=10,
        interval_seconds=0.1, lines_total=lines_total,
    )  # fmt: skip

    chunks = workload.chunks()

    assert (len(chunks), sum(chunks), min(chunks) >= 1) == (20, lines_total, True)


def test_the_same_seeds_append_the_same_bytes(
    lane: Lane, template: Path, append_run: Finished
) -> None:
    """A second run of one workload writes the identical schedule into its own run."""
    output, run = lane.new("o-repeat"), lane.new("r-repeat")
    status, result = bench(lane, "daemon-run", *run_args(template, output, run, "append"))

    assert (status, result["outcome"]) == (0, "passed"), result
    repeated = schedule(Finished(output, run, status, result))
    assert len(repeated) == 20
    assert repeated == schedule(append_run)
    files = {path.relative_to(run): path.read_bytes() for path in (run / "pool").rglob("*.jsonl")}
    assert files == {
        path.relative_to(append_run.run): path.read_bytes()
        for path in (append_run.run / "pool").rglob("*.jsonl")
    }


def test_scope_missing_names_every_class_the_profile_does_not_cover(
    lane: Lane, template: Path
) -> None:
    output, run = lane.new("o-cohort"), lane.new("r-cohort")
    status, result = bench(
        lane,
        "daemon-run",
        *run_args(template, output, run, "cohort"),
        "--writes", "3", "--status-callers", "2", "--live-callers", "2",
    )  # fmt: skip

    assert (status, result["outcome"]) == (0, "passed"), result
    phases = [step["phase"] for step in result["steps"] if step["step"] == "phase"]
    assert phases == [
        f"{kind}-{page}" for page in ("default", "252", "256") for kind in ("loaded", "quiet")
    ]
    missing = result["scope"]["missing"]
    assert "status/live under concurrent load (profile cohort)" not in missing
    for uncovered in (
        "per-append freshness at the append schedule (profile append)",
        "embed backlog drain and capacity (profile backlog)",
        "Path B acceptance (manual)",
        "installed-host qualification (rollout)",
        "populated scale, MLX and CUDA (manual)",
    ):
        assert uncovered in missing
    calls = [json.loads(line) for line in (output / "calls.jsonl").read_text().splitlines()]
    pages = {tuple(call["argv"]) for call in calls if call["argv"][0] == "live"}
    assert ("live", "--json", "--fresh") in pages
    assert ("live", "--json", "--fresh", "--limit", "256") in pages
    assert calls and all(call["status"] == 0 and call["error"] is None for call in calls)
    assert_every_group_gone(output)


SLOW_WRITER = """
import time

from recall.core.telemetry import Span, Stage
from recall.services import rpc_server


class SlowWriterSpan(Span):
    held = False

    def __exit__(self, kind, error, trace):
        if self.stage == Stage.WRITER_RUN and not SlowWriterSpan.held:
            SlowWriterSpan.held = True
            time.sleep(5.5)
        super().__exit__(kind, error, trace)


rpc_server.Span = SlowWriterSpan
"""


def slow_writer_build(directory: Path, injection: str = SLOW_WRITER) -> Path:
    """A private package whose CLI import injects a fault after launcher guards."""
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(directory / ".venv")],
        check=True,
        timeout=120,
    )
    version_dir = next((directory / ".venv/lib").iterdir()).name
    links = {"python": os.path.realpath(sys.executable), "python3": "python", version_dir: "python"}
    for alias, target in links.items():
        link = directory / ".venv/bin" / alias
        link.unlink(missing_ok=True)
        link.symlink_to(target)
    site = directory / ".venv/lib" / version_dir / "site-packages"
    real_site = next(path for path in sys.path if path.endswith("site-packages"))
    # Startup exposes dependencies only. Fault injection must not import recall
    # until the launcher's audit hook and seam interception are installed.
    (site / "dependencies.pth").write_text(str(real_site) + "\n")
    shutil.copytree(compiled_recall(), site / "recall")
    with (site / "recall/cli/__init__.py").open("a") as entrypoint:
        entrypoint.write("\n" + injection)
    recall = directory / ".venv/bin/recall"
    recall.write_text(f"#!{directory / '.venv/bin/python'}\nfrom recall.cli import main\nmain()\n")
    recall.chmod(0o755)
    return directory


def test_a_writer_turn_over_five_seconds_fails_the_run(slow_run: Finished) -> None:
    status, result = slow_run.status, slow_run.result

    assert (status, result["outcome"]) == (1, "failed"), result
    assert result["error"]["kind"] == "floor"
    assert "a writer or checkpoint turn took longer than 5 s" in result["error"]["message"]
    floors = result["error"]["floors"]
    assert 5.5 <= floors["writer_seconds_max"] < 30
    # Everything else about the run completed: only the floor failed it.
    steps = {step["step"] for step in result["steps"]}
    assert {"workload", "drain", "verify", "final"} <= steps
    assert_every_group_gone(slow_run.output)


@pytest.mark.parametrize(
    ("initial_failure", "observed_failure", "new_failure"),
    [
        ("2026-11-24T02:38:58Z", None, False),
        ("2026-11-24T02:38:58Z", "2026-11-24T02:38:58Z", False),
        ("2026-11-24T02:38:58Z", "2026-11-24T02:38:57Z", False),
        ("2026-11-24T02:38:58Z", "2026-11-24T02:38:58.001Z", True),
        (None, "2026-11-24T02:38:58Z", True),
    ],
)
def test_settle_distinguishes_new_failures_from_historical_status(
    initial_failure: str | None, observed_failure: str | None, new_failure: bool
) -> None:
    profile = Mock(
        spec=Profile,
        supervisor=Mock(),
        deadline=Mock(),
        catalog_seconds_max=RECOVERY_SECONDS,
    )
    ready: dict[str, object] = {
        "runtime_status": {"last_failure_at": initial_failure},
        "reconciliation": {
            "catalog_scan_complete": False,
            "coverage": [
                {"source": "claude_code", "root_path": "/scratch", "scan_complete": False}
            ],
        },
    }
    settled = {
        "runtime_status": {"last_failure_at": observed_failure},
        "catchup_in_progress": False,
        "reconciliation": {
            "catalog_scan_complete": True,
            "pending": 0,
            "noticed_pending": 0,
            "enrichment_ready": True,
            "coverage": [
                {
                    "source": "claude_code",
                    "root_path": "/scratch",
                    "scan_complete": True,
                    "scan_finished_at": 1.0,
                }
            ],
        },
    }
    profile.cli_json.return_value = settled
    if new_failure:
        with pytest.raises(JobFailed) as caught:
            Profile.settle(profile, ready, lambda: False)
        assert caught.value.kind == "generation_error"
    else:
        result, _ = Profile.settle(profile, ready, lambda: False)
        assert result == settled


def judge_floors(freshness: Freshness, writer_seconds: float = 0.0) -> tuple[int, Result]:
    """Judge recorded observations; elapsed host time is not a test input."""
    result = Result(job="daemon-run")
    profile = Mock(spec=Profile, args=Namespace(profile="append"), result=result, status_seconds=[])
    driver = Mock(spec=Driver, calls=[], samples=[], loop_seconds_max=0.0)
    turns: dict[str, object] = {
        "stages": {stage: {"seconds_max_lifetime": writer_seconds} for stage in TURN_STAGES},
        "log": {"op_seconds_max": writer_seconds, "turns": 1, "checkpoints": 0,
                "checkpoint_seconds_max": 0.0},
        "generation_errors": 0,
    }  # fmt: skip
    try:
        Profile.judge(profile, driver, freshness, Appender([], []), turns, {}, {}, {})
    except JobFailed as error:
        status = result.end(error)
    else:
        status = result.end(None)
    return status, result


@pytest.mark.parametrize("seconds", [5.0, 5.001])
def test_writer_floor_judges_recorded_turns_without_host_timing(seconds: float) -> None:
    """The inclusive five-second ceiling is a decision over measured data."""
    freshness = Mock(spec=Freshness)
    freshness.seconds.return_value = [1.0] * 20
    status, result = judge_floors(freshness, seconds)
    floors = result.steps[-1]["floors"]
    assert isinstance(floors, dict)
    assert floors["writer_seconds_max"] == seconds
    assert floors["writer_seconds_limit"] == 5
    if seconds == 5.0:
        assert (status, result.outcome) == (0, "passed")
        assert floors["writer_seconds_max"] <= 5
    else:
        assert (status, result.outcome) == (1, "failed")
        assert result.error is not None
        assert result.error["kind"] == "floor"
        assert result.error["message"] == "a writer or checkpoint turn took longer than 5 s"


@pytest.mark.parametrize("profile", ["idle", "append"])
@pytest.mark.parametrize("qualification", [False, True])
def test_slow_status_is_functionally_complete_but_fails_product_floor(
    lane: Lane, template: Path, tmp_path: Path, profile: str, qualification: bool
) -> None:
    injection = """
import sys
import time
from recall import cli

original = cli.main
def delayed():
    if sys.argv[1:3] == ["daemon", "status"]:
        time.sleep(2.1)
    return original()
cli.main = delayed
"""
    build = slow_writer_build(tmp_path / "build", injection)
    label = f"status-{profile}-{qualification}"
    output, run = lane.new(f"o-{label}"), lane.new(f"r-{label}")
    options = (
        run_args(template, output, run, profile, build)
        if profile == "append"
        else ["--template", template, "--build", build, "--output", output,
              "--run-dir", run, "--profile", profile, "--window", "0.1"]
    )  # fmt: skip
    status, result = bench(
        lane, "daemon-run", *options, entry=FLOOR_BENCH if qualification else FUNCTIONAL_BENCH
    )
    steps = {step["step"]: step for step in result["steps"]}
    floors = steps["final"]["floors"]
    maximum = floors["status_seconds_max"] if profile == "idle" else floors["call_seconds"]["max"]
    assert maximum >= 2.1
    if qualification:
        assert (status, result["outcome"], result["error"]["kind"]) == (1, "failed", "floor")
        assert "call took longer than 2 s" in result["error"]["message"]
    else:
        assert (status, result["outcome"]) == (0, "passed"), result
    assert_no_service_reach(lane, result, run)
    assert_every_group_gone(output)


def test_summarize_lists_every_run_and_keeps_failures_out_of_the_statistics(
    lane: Lane, append_run: Finished, slow_run: Finished
) -> None:
    output = lane.new("summary")
    status, result = bench(
        lane, "summarize", "--output", output, append_run.output, slow_run.output
    )

    assert (status, result["outcome"]) == (0, "passed"), result
    summary = json.loads((output / "summary.json").read_text())
    runs = {run["label"]: run for run in summary["runs"]}
    assert {name: run["outcome"] for name, run in runs.items()} == {
        "o-append": "passed",
        "o-slow": "failed",
    }
    assert runs["o-slow"]["writer_max_seconds"] >= 5.5
    assert runs["o-slow"]["error"].startswith("floor: ")
    final = next(step for step in append_run.result["steps"] if step["step"] == "final")
    assert (runs["o-append"]["appended_bytes"], runs["o-append"]["appended_lines"]) == (
        final["appended_bytes"],
        final["appended_lines"],
    )
    # Different builds group apart; each group's statistics cover only its passed runs.
    groups = {(group["build"], group["passed"], group["runs"]) for group in summary["groups"]}
    assert len(groups) == 2 and {(passed, runs) for _build, passed, runs in groups} == {
        (1, 1),
        (0, 1),
    }
    slow_group = next(group for group in summary["groups"] if group["passed"] == 0)
    assert slow_group["writer_max_seconds"] is None
    table = (output / "summary.md").read_text()
    assert "| o-append | append | passed |" in table and "| o-slow | append | failed |" in table


@pytest.mark.parametrize(
    ("profile", "extra", "kind", "named"),
    [
        ("idle", ("--appenders", "2"), "usage", "--appenders"),
        ("append", ("--writes", "10", "--append-lines", "5"), "usage", "--append-lines"),
        # More lines than the pool's transcripts hold.
        ("append", ("--writes", "10", "--append-lines", "1000000"), "refused", "pool"),
    ],
)
def test_a_workload_the_arguments_cannot_make_is_refused_before_anything_is_created(
    lane: Lane, template: Path, profile: str, extra: tuple[str, ...], kind: str, named: str
) -> None:
    label = f"{profile}-{kind}"
    output, run = lane.new(f"o-usage-{label}"), lane.new(f"r-usage-{label}")
    status, result = bench(
        lane, "daemon-run", "--template", template, "--build", ROOT, "--output", output,
        "--run-dir", run, "--profile", profile, *extra,
    )  # fmt: skip

    assert (status, result["outcome"], result["error"]["kind"]) == (1, "failed", kind), result
    assert named in json.dumps(result["error"])
    assert not output.exists() and not run.exists()


def test_summarize_lists_a_refusal_from_its_outcome_line_beside_completed_runs(
    lane: Lane, template: Path, append_run: Finished
) -> None:
    output, run = lane.new("o-pool"), lane.new("r-pool")
    status, refused = bench(
        lane, "daemon-run", *run_args(template, output, run, "append"),
        "--append-lines", "1000000",
    )  # fmt: skip
    assert (status, refused["error"]["kind"]) == (1, "refused"), refused
    # A refusal before the run publishes only its outcome line, saved here as a user would.
    line = lane.new("pool-refused.json")
    line.write_text(json.dumps(refused) + "\n")

    summary = lane.new("summary-refused")
    status, result = bench(lane, "summarize", "--output", summary, line, append_run.output)

    assert (status, result["outcome"]) == (0, "passed"), result
    rows = {row["label"]: row for row in json.loads((summary / "summary.json").read_text())["runs"]}
    assert {label: row["outcome"] for label, row in rows.items()} == {
        "pool-refused": "failed",
        "o-append": "passed",
    }
    error = rows["pool-refused"]["error"]
    assert error.startswith("refused: ") and refused["error"]["reason"] in error


@pytest.mark.parametrize("again", ["directory", "outcome line"])
def test_summarize_refuses_a_run_given_twice(lane: Lane, append_run: Finished, again: str) -> None:
    if again == "directory":
        second = append_run.output / "."
    else:
        second = lane.new("append-outcome.json")
        second.write_text(json.dumps(append_run.result) + "\n")
    output = lane.new(f"summary-twice-{again.replace(' ', '-')}")
    status, result = bench(lane, "summarize", "--output", output, append_run.output, second)

    assert (status, result["outcome"], result["error"]["kind"]) == (1, "failed", "refused")
    assert "is the same run as" in result["error"]["reason"]
    assert not output.exists()


@pytest.fixture(autouse=True)
def _no_leftover_children() -> Iterator[None]:
    """A test leaves none of the processes it started; other modules' helpers are theirs."""
    before = {child.pid for child in psutil.Process().children()}
    yield
    assert [child for child in psutil.Process().children() if child.pid not in before] == []


def test_a_call_ends_when_its_process_exits_not_when_the_loop_notices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A busy loop that sees an exit late must not lengthen the call it measures."""
    clock = ReplayClock()
    observed = threading.Event()

    class ObservedExitWatch(ExitWatch):
        def _seen(self, pid: int) -> None:
            super()._seen(pid)
            observed.set()

    monkeypatch.setattr(load, "time", clock)
    watch = ObservedExitWatch()
    try:
        child = subprocess.Popen(
            ["/bin/cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True
        )
        try:
            started = clock.monotonic()
            watch.watch(child.pid)
            clock.advance(0.3)
            assert child.stdin is not None
            child.stdin.close()
            # This only catches a hung exit observer; it is not a timing floor.
            assert observed.wait(45), "kernel exit observation did not arrive within 45 s"
            clock.advance(1.2)  # the driving loop notices the recorded exit later
            ended = watch.exited_at(child.pid)
            # The watcher only observed the exit: the child is still ours to reap.
            pid, status = os.waitpid(child.pid, os.WNOHANG)
            assert pid == child.pid
            child.returncode = os.waitstatus_to_exitcode(status)
            assert child.returncode == 0
        finally:
            assert child.stdin is not None
            child.stdin.close()
            if child.returncode is None:
                child.kill()
            child.wait(timeout=45)
    finally:
        watch.close()
    assert ended - started == pytest.approx(0.3)
    assert 0.25 <= ended - started < 1.0, ended - started


@pytest.mark.parametrize(
    "document",
    [
        {"job": "daemon-run", "outcome": "passed"},
        {
            "job": "daemon-run",
            "outcome": "victory",
            "scope": {},
            "steps": [],
            "exit_codes": {},
            "leftovers": [],
        },
        {
            "job": "daemon-run",
            "outcome": "failed",
            "scope": {"profile": "backlog"},
            "steps": [],
            "exit_codes": {},
            "leftovers": [],
            "error": {"kind": "floor"},
        },
        {
            "job": "daemon-run",
            "outcome": "failed",
            "scope": {},
            "steps": "wrong",
            "exit_codes": {},
            "leftovers": [],
            "error": {"kind": "refused"},
        },
    ],
)
def test_summarize_refuses_malformed_documents_without_creating_output(
    lane: Lane, tmp_path: Path, document: dict
) -> None:
    source = tmp_path / "result.json"
    source.write_text(json.dumps(document))
    output = lane.new(f"summary-{tmp_path.name}")
    status, result = bench(lane, "summarize", "--output", output, source)
    assert (status, result["outcome"], result["error"]["kind"]) == (1, "failed", "refused")
    assert not output.exists()


@pytest.mark.parametrize(("maximum", "outcome"), [(0.75, "passed"), (2.5, "failed")])
def test_summarize_retains_idle_status_maximum(
    lane: Lane, tmp_path: Path, maximum: float, outcome: str
) -> None:
    # A saved outcome from an idle run, including a floor failure's measured maximum.
    document = {
        "job": "daemon-run",
        "outcome": outcome,
        "exit_codes": {},
        "leftovers": [],
        "scope": {
            "profile": "idle",
            "build": {"head": "a" * 40, "dirty": False},
            "tool": {"head": "b" * 40, "dirty": False},
            "fixture": {"payload": {"payload/recall.duckdb": "c" * 64}},
        },
        "steps": [
            {"step": "readiness", "seconds": 1.0},
            {"step": "settle", "seconds": 2.0},
            {"step": "window", "cpu_percent": 0.1, "rss_bytes_max": 1024},
            {
                "step": "final",
                "floors": {
                    "status_seconds_max": maximum,
                    "status_seconds_limit": 2.0,
                    "rss_bytes_max": 1024,
                },
            },
        ],
    }
    if outcome == "failed":
        document["error"] = {"kind": "floor", "message": "a status call took longer than 2 s"}
    source = tmp_path / "idle.json"
    source.write_text(json.dumps(document))
    output = lane.new(f"summary-{tmp_path.name}")
    status, result = bench(lane, "summarize", "--output", output, source)
    assert (status, result["outcome"]) == (0, "passed"), result
    summary = json.loads((output / "summary.json").read_text())
    assert summary["runs"][0]["call_max_seconds"] == maximum
    group = summary["groups"][0]
    assert group["call_max_seconds"] == (
        {"median": maximum, "worst": maximum} if outcome == "passed" else None
    )


class VisibilityReplay:
    """Ordered RPC observations on an explicit timeline, with no expiring hide window.

    Live acknowledges every append first. Each worker then observes a hidden
    record before the test releases it at a declared timestamp. RPC/process
    wiring is covered by the real append and mixed-record runs in this module.
    """

    def __init__(self, *, selective: bool = False) -> None:
        self.observations: list[Mapping[str, object]] = []
        self.calls: list[Call] = []
        self.selective = selective
        self.clock = ReplayClock(101.0)
        appended = [
            Appended(Write(index, 0, index, index, 0, 1, 100), f"/pool/{index}", 100, 100.0)
            for index in range(20)
        ]
        witnesses = {
            index: Witness(
                Searchable(f"session-{index}", f"text-{index}", None, "content", "hidden text"),
                f"tool-{index}" if selective else f"text-{index}",
                None if selective else "hidden text",
                None,
                (f"read-{index}",) if selective else (),
                True,
            )
            for index in range(20)
        }
        self.freshness = Visibility(appended, witnesses, self.observations.append)
        self.freshness.observe(
            Call(
                "live", "workload", ("live", "--json"), 100.5, 0.5, 0, None,
                {"sessions": [
                    {"id": f"session-{index}", "path": f"/pool/{index}",
                     "freshness": {"indexed_size": 100}}
                    for index in range(20)
                ]},
            )
        )  # fmt: skip
        assert not self.freshness.offsets.unseen()
        assert len(self.freshness.unseen()) == 20

    def search(self, index: int) -> dict[str, object]:
        return {"results": [{
            "session_id": f"session-{index}", "message_id": f"text-{index}",
            "tool_call_id": None, "content": "hidden text", "lexical_match": True,
        }]}  # fmt: skip

    def show(self, index: int, *, hidden: bool = False) -> dict[str, object]:
        text = {"id": f"text-{index}", "content": "hidden text", "thinking": None}
        messages = [
            {**text, "content": None if hidden else "hidden text"},
            {"id": f"tool-{index}", "content": None, "thinking": None,
             "tool_calls": [{"id": f"read-{index}"}]},
        ] if self.selective else ([] if hidden else [text])  # fmt: skip
        return {
            "id": f"session-{index}", "messages": messages,
            "freshness": {"indexed_size": 100, "file_size": 100, "current": True},
        }  # fmt: skip

    def observe(self, worker: str, seconds: float, document: Mapping[str, object]) -> str:
        self.clock.advance(seconds)
        command = self.freshness.next_for(worker)()
        call = Call(worker, "drain", command.argv, self.clock.monotonic(), 0.0, 0, None, document)
        self.calls.append(call)
        self.freshness.observe(call)
        return command.argv[0]


@pytest.mark.parametrize("read", ["search", "show"])
def test_delayed_record_visibility_fails_freshness_even_when_live_offsets_are_current(
    read: str,
) -> None:
    replay = VisibilityReplay()
    for index in range(20):
        worker = f"visibility-{index % 8}"
        if read == "search":
            assert replay.observe(worker, 1.0, {"results": []}) == "search"
            assert index not in replay.freshness.searched
        else:
            assert replay.observe(worker, 1.0, replay.search(index)) == "search"
            assert replay.observe(worker, 1.0, replay.show(index, hidden=True)) == "show"
        # Current offsets never release an append with a missing search/show witness.
        assert index not in replay.freshness.seen
        assert len(replay.observations) == index
        if read == "search":
            assert replay.observe(worker, 29.0, replay.search(index)) == "search"
        assert replay.observe(worker, 29.0 if read == "show" else 1.0, replay.show(index)) == "show"
        assert index in replay.freshness.seen

    status, result = judge_floors(replay.freshness)
    assert (status, result.outcome) == (1, "failed"), result
    assert result.error is not None
    assert result.error["kind"] == "floor", result
    assert result.error["message"] == "append freshness exceeded p95 15 s or max 30 s"
    floors = result.steps[-1]["floors"]
    assert isinstance(floors, dict)
    assert floors["freshness_seconds"]["count"] == 20
    assert floors["freshness_seconds"]["max"] >= 30
    assert max(replay.freshness.offsets.seconds()) < 30
    assert len(replay.observations) == 20
    for item in replay.observations:
        appended_at = item["appended_at"]
        search_at = item["search_at"]
        show_at = item["show_at"]
        assert isinstance(appended_at, float)
        assert isinstance(search_at, float)
        assert isinstance(show_at, float)
        assert show_at >= search_at >= appended_at


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("scope", "fixture", "payload"), {"payload/recall.duckdb": ["bad"]}),
        (("scope", "fixture", "pool_files"), "one"),
        (("scope", "build", "dirty"), "false"),
        (("scope", "profile"), "backlog"),
        (("outcome",), "refused"),
        (("steps", 0, "seconds"), "slow"),
        (("exit_codes",), {"daemon": True}),
        (("leftovers",), ["file"]),
    ],
)
def test_summarize_rejects_wrong_nested_types(
    lane: Lane, append_run: Finished, tmp_path: Path, path: tuple[str | int, ...], value: object
) -> None:
    document = json.loads(json.dumps(append_run.result))
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    source = tmp_path / "malformed.json"
    source.write_text(json.dumps(document))
    output = lane.new(f"summary-{tmp_path.name}")
    status, result = bench(lane, "summarize", "--output", output, source)
    assert (status, result["outcome"], result["error"]["kind"]) == (1, "failed", "refused")
    assert not output.exists()


def test_freshness_covers_text_thinking_bash_and_writes_without_searchable_changes(
    lane: Lane,
) -> None:
    directory = lane.new("mixed-src")
    backup = synthetic_backup(directory, NATIVE)
    pool = directory / "pool" / "claude_code"
    pool.mkdir(parents=True)
    rows = []
    for index in range(400):
        if index % 4 == 3:
            rows.append({"type": "last-prompt"})
        else:
            block = (
                {"type": "text", "text": f"visible content record {index}"}
                if index % 4 == 0
                else {"type": "thinking", "thinking": f"visible thinking record {index}"}
                if index % 4 == 1
                else {
                    "type": "tool_use",
                    "id": f"tool-{index}",
                    "name": "Bash",
                    "input": {"command": f"echo visible bash record {index}"},
                }
            )
            rows.append(
                {
                    "type": "message",
                    "timestamp": "2026-10-30T10:00:00Z",
                    "message": {"role": "assistant", "content": [block]},
                }
            )
    for number in range(3):
        name = str(uuid.UUID(int=number + 1, version=4))
        (pool / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    template = lane.new("mixed-template")
    status, result = bench(
        lane, "prepare", "--backup", backup, "--template", template, "--source-pool", pool.parent
    )
    assert (status, result["outcome"]) == (0, "passed"), result
    output, run = lane.new("o-mixed"), lane.new("r-mixed")
    status, result = bench(
        lane, "daemon-run", *run_args(template, output, run, "append"), "--append-lines", "20"
    )
    assert (status, result["outcome"]) == (0, "passed"), result
    observed = [json.loads(line) for line in (output / "freshness.jsonl").read_text().splitlines()]
    assert len(observed) == 20
    assert {item["search_field"] for item in observed} == {"content", "thinking", "bash_command"}
    assert any(item["searchable_changed"] is False for item in observed)
    assert all(item["show_at"] >= item["search_at"] >= item["appended_at"] for item in observed)
    assert_every_group_gone(output)
    assert_no_service_reach(lane, result, run)


@pytest.mark.parametrize("stop_mode", ["race", "denied"])
def test_a_failed_visibility_read_fails_and_keeps_the_partial_workload(
    lane: Lane,
    template: Path,
    tmp_path: Path,
    stop_mode: str,
) -> None:
    injection = """
from recall.services.rpc_server import RpcServer, RpcError

async def unavailable(self, params, client):
    raise RpcError(code=-32603, message="visibility negative control")

RpcServer._handle_search = unavailable
"""
    build = slow_writer_build(tmp_path / "build", injection)
    output, run = lane.new(f"o-read-failed-{stop_mode}"), lane.new(f"r-read-failed-{stop_mode}")
    wrapper = tmp_path / "scheduled-bench.py"
    trace = tmp_path / "signals.jsonl"
    wrapper.write_text(
        "import errno, json, os, runpy, signal, subprocess, sys, time, psutil\n"
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
        "leaders = {}\n"
        "held = None\n"
        "spawn, group_signal = subprocess.Popen, os.killpg\n"
        "def started(argv, *args, **kwargs):\n"
        "    global held\n"
        "    child = spawn(argv, *args, **kwargs)\n"
        "    process = psutil.Process(child.pid)\n"
        "    leaders[child.pid] = (child, process, tuple(argv))\n"
        "    if held is None and 'live' in argv:\n"
        "        held = child.pid\n"
        "        assert process.is_running()\n"
        "        os.kill(child.pid, signal.SIGSTOP)\n"
        "        until = time.monotonic() + 10\n"
        "        while process.status() != psutil.STATUS_STOPPED:\n"
        "            assert time.monotonic() < until\n"
        "            time.sleep(.001)\n"
        "    return child\n"
        "subprocess.Popen = started\n"
        "def record(**fields):\n"
        f"    with open({str(trace)!r}, 'a') as target:\n"
        "        target.write(json.dumps(fields) + '\\n')\n"
        "def scheduled_signal(pgid, signum):\n"
        "    child, process, argv = leaders[pgid]\n"
        "    if signum == 0:\n"
        "        record(forbidden_probe=0, pid=pgid)\n"
        "        raise ProcessLookupError('post-reap probe rejected before the kernel')\n"
        "    assert child.returncode is None and process.is_running(), 'signal after reap'\n"
        "    assert psutil.Process(pgid).create_time() == process.create_time()\n"
        "    assert signum != 0, 'post-reap probing is forbidden'\n"
        "    if pgid == held and signum == signal.SIGTERM:\n"
        "        assert process.status() == psutil.STATUS_STOPPED\n"
        "        os.kill(pgid, signal.SIGCONT)\n"
        "        until = time.monotonic() + 10\n"
        "        while process.status() != psutil.STATUS_ZOMBIE:\n"
        "            assert time.monotonic() < until\n"
        "            time.sleep(.001)\n"
        "        record(window='live_to_zombie', pid=pgid, birth=process.create_time())\n"
        "        if sys.platform == 'linux':\n"
        "            record(portable_errno=errno.EPERM)\n"
        "            raise PermissionError(errno.EPERM, 'portable TERM denial')\n"
        f"    if {stop_mode!r} == 'denied' and argv[-1] == 'daemon' and signum == signal.SIGTERM:\n"
        "        record(live_denial=errno.EACCES, pid=pgid)\n"
        "        raise PermissionError(errno.EACCES, 'live daemon TERM denied')\n"
        "    try:\n"
        "        group_signal(pgid, signum)\n"
        "    except PermissionError as error:\n"
        "        record(native_errno=error.errno, pid=pgid, signal=int(signum))\n"
        "        raise\n"
        "os.killpg = scheduled_signal\n"
        f"runpy.run_path({str(ROOT / 'scripts/bench.py')!r}, run_name='__main__')\n"
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(wrapper),
            "daemon-run",
            *map(str, run_args(template, output, run, "append", build)),
        ],
        capture_output=True,
        text=True,
        env=lane.environment,
        timeout=300,
    )
    assert completed.stdout.strip(), completed.stderr
    result = json.loads(completed.stdout.splitlines()[-1])
    status = completed.returncode
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(event.get("window") == "live_to_zombie" for event in events), events
    if sys.platform == "darwin":
        assert any(event.get("native_errno") == 1 for event in events), events
    else:
        assert any(event.get("portable_errno") == 1 for event in events), events
    assert not any("forbidden_probe" in event for event in events), events
    clean = stop_mode == "race" and sys.platform == "darwin"
    assert (status, result["outcome"]) == (1, "failed"), result
    if clean:
        assert result["error"]["kind"] == "visibility_call", result
        original = result["error"]
    else:
        assert result["error"]["kind"] == "stop_failed", result
        original = result["error"]["original"]
        assert original["kind"] == "visibility_call", result
    assert "visibility negative control" in original["call"]["error"]
    workload = next(step for step in result["steps"] if step["step"] == "workload")
    appends = [json.loads(line) for line in (output / "appends.jsonl").read_text().splitlines()]
    assert workload["appends"] == len(appends) > 0
    assert workload["appended_bytes"] == sum(item["bytes"] for item in appends)
    assert_every_group_gone(output)
    assert_no_service_reach(lane, result, run)


@pytest.mark.parametrize(
    "payload",
    [
        *[
            pytest.param(
                b'{"job":"daemon-run","outcome":"failed","scope":{},"steps":[], '
                b'"exit_codes":{},"leftovers":[],"error":{"kind":"refused","reason":"unavailable"},'
                b'"extra":' + constant + b"}",
                id=f"nonstandard-{name}",
            )
            for name, constant in (
                ("nan", b"NaN"),
                ("infinity", b"Infinity"),
                ("negative-infinity", b"-Infinity"),
            )
        ],
        pytest.param(b"{", id="syntax"),
        pytest.param(b"\xff", id="encoding"),
        pytest.param(b"[" * 1000 + b"0" + b"]" * 1000, id="nesting"),
    ],
)
def test_summarize_refuses_invalid_json_without_an_exception(
    lane: Lane, tmp_path: Path, payload: bytes
) -> None:
    source = tmp_path / "invalid.json"
    source.write_bytes(payload)
    output = lane.new(f"summary-{tmp_path.name}")
    status, result = bench(lane, "summarize", "--output", output, source)
    assert (status, result["outcome"], result["error"]["kind"]) == (1, "failed", "refused")
    assert not output.exists()


def test_summarize_accepts_a_completed_cohort_with_phase_steps(lane: Lane) -> None:
    document = {
        "job": "daemon-run",
        "outcome": "passed",
        "exit_codes": {},
        "leftovers": [],
        "scope": {
            "profile": "cohort",
            "build": {"head": "a" * 40},
            "tool": {"head": "b" * 40},
            "fixture": {"payload": {"payload/test.duckdb": "c" * 64}},
        },
        "steps": [
            {"step": "readiness", "seconds": 1},
            {"step": "settle", "seconds": 2},
            *[
                {"step": "phase", "phase": phase, "seconds": 1}
                for phase in (
                    "loaded-default",
                    "quiet-default",
                    "loaded-252",
                    "quiet-252",
                    "loaded-256",
                    "quiet-256",
                )
            ],
            {
                "step": "committed",
                "committed_offset_seconds": {"count": 20, "median": 1, "p95": 1.5, "max": 2},
            },
            {"step": "drain", "seconds": 1},
            {"step": "verify", "mismatched": 0},
            {
                "step": "final",
                "appended_bytes": 100,
                "appended_lines": 20,
                "floors": {
                    "writer_seconds_max": 1,
                    "rss_bytes_max": 1024,
                    "call_seconds": {"count": 20, "median": 0.5, "p95": 0.8, "max": 1},
                },
            },
        ],
    }
    source = lane.new("cohort-outcome.json")
    source.write_text(json.dumps(document))
    output = lane.new("summary-cohort")
    status, result = bench(lane, "summarize", "--output", output, source)
    assert (status, result["outcome"]) == (0, "passed"), result
    row = json.loads((output / "summary.json").read_text())["runs"][0]
    assert (row["profile"], row["outcome"], row["call_max_seconds"]) == ("cohort", "passed", 1)
    assert row["freshness_max_seconds"] is None


def test_summarize_preserves_the_whole_actionable_refusal_reason(
    lane: Lane, template: Path, tmp_path: Path
) -> None:
    build = slow_writer_build(tmp_path / ("long-build-name-" * 5))
    (build / ".venv/bin/recall").write_text("#!/usr/bin/false\n")
    output, run = lane.new("o-long-refusal"), lane.new("r-long-refusal")
    status, refused = bench(lane, "daemon-run", *run_args(template, output, run, "append", build))
    assert (status, refused["error"]["kind"]) == (1, "refused"), refused
    reason = refused["error"]["reason"]
    assert len(reason) > 240 and "does not run" in reason
    source = lane.new("long-refusal.json")
    source.write_text(json.dumps(refused))
    summary = lane.new("summary-long-refusal")
    status, result = bench(lane, "summarize", "--output", summary, source)
    assert (status, result["outcome"]) == (0, "passed"), result
    row = json.loads((summary / "summary.json").read_text())["runs"][0]
    assert row["error"] == f"refused: {reason}"
    assert reason in (summary / "summary.md").read_text()


def test_selective_show_hiding_the_searched_record_cannot_finish_freshness() -> None:
    replay = VisibilityReplay(selective=True)
    for index in range(20):
        worker = f"visibility-{index % 8}"
        assert replay.observe(worker, 1.0, replay.search(index)) == "search"
        assert replay.observe(worker, 1.0, replay.show(index, hidden=True)) == "show"
        # The latest tool record is present; the searched text is still hidden.
        assert index not in replay.freshness.seen
        assert len(replay.observations) == index
        assert replay.observe(worker, 31.0, replay.show(index)) == "show"

    status, result = judge_floors(replay.freshness)
    assert result.error is not None
    assert (status, result.outcome, result.error["kind"]) == (1, "failed", "floor")
    assert result.error["message"] == "append freshness exceeded p95 15 s or max 30 s"
    first_show = min(call.started for call in replay.calls if call.argv[0] == "show")
    observed = replay.observations
    assert len(observed) == 20
    # A later visible tool record and current offsets cannot stand in for hidden text.
    for row in observed:
        show_at = row["show_at"]
        assert isinstance(show_at, float)
        assert show_at >= first_show + 31
        assert row["search_field"] == "content"


def test_live_drain_follows_empty_pages_and_restarts_exhausted_traversals() -> None:
    observer = LiveDrainObserver(256)

    def reply(cursor: str | None) -> None:
        observer.observe(
            Call(
                "observer-0",
                "drain",
                observer.next_command().argv,
                0.0,
                0.1,
                0,
                None,
                {"sessions": [], "next_cursor": cursor},
            )
        )

    assert observer.next_command().argv == ("live", "--json", "--limit", "256")
    reply("page-two")
    assert observer.next_command().argv[-2:] == ("--cursor", "page-two")
    reply(None)
    assert observer.next_command().argv == ("live", "--json", "--limit", "256")
    reply("page-two")
    with pytest.raises(JobFailed, match="continuation is invalid"):
        reply("page-two")
    for invalid_cursor in ("", "-bad", "has\x00nul", "\ud800", "x" * 4097):
        with pytest.raises(JobFailed, match="continuation is invalid"):
            reply(invalid_cursor)
        assert observer.next_command().argv[-2:] == ("--cursor", "page-two")
