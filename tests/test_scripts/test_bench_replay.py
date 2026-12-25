"""Recording a workload as counts, replaying it, and catching a row that went missing.

One small trace is recorded from a made-up transcript tree and replayed with
real processes against this checkout. The finished database is then damaged in
each way the loss check exists to catch.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from recall import _native
from recall.core.types import Source
from recall.parsers import get_parser

from scripts.recall_bench.trace import PrivateMap, Trace
from scripts.recall_bench.transcripts import Library, Private, location
from tests.test_scripts.test_bench_daemon import ROOT, Lane, bench, lane

__all__ = ["lane"]

START = 1_790_000_000
WINDOW = 6
SECRET = "zebracorn"
SEED = 3


def claude(at: float, text: str, role: str = "user") -> str:
    stamp = datetime.fromtimestamp(START + at, UTC).isoformat().replace("+00:00", "Z")
    return json.dumps(
        {
            "type": role,
            "uuid": f"{SECRET}-{at}-{role}",
            "sessionId": SECRET,
            "timestamp": stamp,
            "cwd": f"/home/{SECRET}",
            "message": {"role": role, "content": [{"type": "text", "text": text}]},
        }
    )


def recorded(lane: Lane, name: str) -> tuple[Path, Path]:
    """A trace of three transcripts: one appended to, one created, one quiet."""
    projects = lane.new(f"{name}-src") / f"-home-{SECRET}"
    projects.mkdir(parents=True)
    said = f"{SECRET} asks about the ledger retry budget"
    grown = [claude(at, f"{said} part {at}") for at in (-500, -400, 1.0, 1.02, 2.5)]
    # Written with the record before it: it has no time of its own.
    grown.insert(3, json.dumps({"type": "last-prompt", "lastPrompt": SECRET}))
    # Types a parser may not know: one is a plain name, the other could say something.
    grown.insert(1, json.dumps({"type": "novel-log", "data": SECRET}))
    grown.append(json.dumps({"type": "novel-log", "data": SECRET}))
    grown.append(json.dumps({"type": f"About {SECRET}"}))
    (projects / "grown.jsonl").write_text("\n".join(grown) + "\n")
    (projects / "made.jsonl").write_text(claude(3.0, f"{said} freshly", "assistant") + "\n")
    (projects / "quiet.jsonl").write_text(claude(-9000, f"{said} long ago") + "\n")
    output = lane.new(f"{name}-trace")
    status, line = bench(
        lane,
        "record",
        "--source-root", f"claude_code={projects.parent}",
        "--start", datetime.fromtimestamp(START, UTC).isoformat(),
        "--window", str(WINDOW),
        "--output", output,
    )  # fmt: skip
    assert (status, line["outcome"]) == (0, "passed"), line
    return output / "trace.json", output / "private.json"


def test_a_trace_holds_sizes_and_times_but_nothing_that_was_said_or_named(lane: Lane) -> None:
    path, private = recorded(lane, "rt")
    assert SECRET not in path.read_text()
    trace = Trace.load(path)
    appends = {
        Path(PrivateMap.load(private, trace).paths[file.id]).stem: [
            (item.at_ms, [kind for kind, _size in item.lines]) for item in file.appends
        ]
        for file in trace.files
    }
    assert appends == {
        "grown": [
            (1000, ["user", "note", "user"]),
            (2500, ["user", "type/novel-log", "note"]),
        ],
        "made": [(3000, ["text"])],
        "quiet": [],
    }
    assert [file.start_types for file in trace.files if file.start_types] == [{"type/novel-log": 1}]
    with pytest.raises(ValidationError):
        Trace.model_validate({**trace.model_dump(), "note": SECRET})


def test_a_private_replay_makes_the_recorded_bytes(lane: Lane) -> None:
    path, private = recorded(lane, "rp")
    trace = Trace.load(path)
    mapped = PrivateMap.load(private, trace)
    for file in trace.files:
        source = Path(mapped.paths[file.id])
        content = Private(file, source)
        made = b"".join(content.start())
        assert len(made) == file.start_bytes
        made += b"".join(content.append(item).data for item in file.appends)
        assert made == source.read_bytes()


def test_a_private_replay_waits_for_a_session_that_is_not_indexed_yet(lane: Lane) -> None:
    trace, private = recorded(lane, "rw")
    template, run = lane.new("rwt"), lane.new("rwr")
    inputs = ("--trace", trace, "--private-map", private, "--build", ROOT, "--run-dir", run)
    status, line = bench(
        lane,
        "replay-prepare",
        *inputs,
        "--history-files", "1", "--template", template, "--output", lane.new("rwp"),
    )  # fmt: skip
    assert (status, line["outcome"]) == (0, "passed"), line
    status, line = bench(
        lane,
        "daemon-run",
        "--profile", "replay", *inputs, "--template", template,
        "--output", lane.new("rwo"), "--warmup", "0", "--tail", "0",
    )  # fmt: skip
    assert (status, line["outcome"]) == (0, "passed"), line
    steps = {step["step"]: step for step in line["steps"]}
    assert steps["search"]["searched"] > 0
    assert (steps["search"]["missing"], steps["replay"]["probes_not_found"]) == (0, 0)


def synthetic_trace() -> Trace:
    mix = [("user", 900), ("text", 1200), ("thinking", 800), ("tool_use", 1500)]
    mix += [("tool_result", 5000), ("meta", 700), ("note", 300)]
    lines = [[*mix], [("text", 1000), ("tool_use", 900), ("tool_result", 4000)]]
    files = [
        {
            "id": index,
            "source": source,
            "directory": 0,
            "start_bytes": start,
            "age_seconds": 5000,
            "appends": [
                {"at_ms": 500 + 1000 * number + index, "lines": item}
                for number, item in enumerate(lines)
            ]
            if active
            else [],
        }
        for index, (source, start, active) in enumerate(
            (source, start, active)
            for source in ("claude_code", "codex", "pi_agent")
            for start, active in ((40_000, True), (0, True), (30_000, False))
        )
    ]
    return Trace.model_validate(
        {
            "window_seconds": WINDOW,
            "files": files,
            "line_mix": {source: mix for source in ("claude_code", "codex", "pi_agent")},
            "reads_per_hour": {"search": 1200, "list": 600, "show": 600},
            "reads_observed_hours": 24,
        }
    )


def test_synthetic_files_have_the_traced_sizes_and_parse_to_their_witnesses(tmp_path: Path) -> None:
    trace = synthetic_trace()
    library = Library(trace, SEED)
    for file in trace.active:
        content = library.content(file)
        path = tmp_path / location(file, SEED)
        path.parent.mkdir(parents=True, exist_ok=True)
        start = b"".join(content.start())
        assert len(start) == file.start_bytes
        written = [content.append(item) for item in file.appends]
        path.write_bytes(start + b"".join(item.data for item in written))
        parsed = get_parser(Source(file.source)).parse(path)
        assert not parsed.diagnostics
        messages = parsed.session.messages
        calls = [call for message in messages for call in message.tool_calls]
        stored = {
            "content": [message.content for message in messages],
            "thinking": [message.thinking for message in messages],
            "bash_command": [
                call.bash_command for call in (*calls, *parsed.session.orphan_tool_calls)
            ],
        }
        witnesses = [witness for item in written for witness in item.witnesses]
        assert len(witnesses) >= 5
        for witness in witnesses:
            found = [value for value in stored[witness.field] if value and witness.text in value]
            assert len(found) == 1, witness


@pytest.mark.parametrize("source", ["claude_code", "codex", "pi_agent"])
def test_a_synthetic_file_holds_a_type_only_where_the_traced_file_did(
    tmp_path: Path, source: str
) -> None:
    named = ("type/novel-log", 700)
    raw = synthetic_trace().model_dump()
    raw["line_mix"][source] = [*raw["line_mix"][source], named]
    held, free = [item for item in raw["files"] if item["source"] == source and item["start_bytes"]]
    held |= {"start_types": {named[0]: 3}, "appends": [{"at_ms": 5, "lines": [named]}]}
    free |= {"start_types": {}, "appends": []}
    trace = Trace.model_validate(raw)
    library = Library(trace, SEED)
    unknown = {}
    for file in trace.files:
        if file.id not in (held["id"], free["id"]):
            continue
        content = library.content(file)
        path = tmp_path / location(file, SEED)
        path.parent.mkdir(parents=True, exist_ok=True)
        start = b"".join(content.start())
        assert len(start) == file.start_bytes
        appended = [content.append(item) for item in file.appends]
        assert [(len(item.data), item.witnesses) for item in appended] == [
            (item.bytes, ()) for item in file.appends
        ]
        path.write_bytes(start + b"".join(item.data for item in appended))
        diagnostics = get_parser(Source(file.source)).parse(path).diagnostics
        unknown[file.id] = {item.detail for item in diagnostics}
    assert unknown == {held["id"]: {"record: 'novel-log'"}, free["id"]: set()}


@dataclass(frozen=True)
class Replayed:
    trace: Path
    template: Path
    run: Path
    outcome: dict


@pytest.fixture(scope="module")
def replayed(lane: Lane) -> Replayed:
    trace = lane.new("trace.json")
    trace.write_bytes(synthetic_trace().to_json())
    template, run = lane.new("rtpl"), lane.new("rr")
    status, line = bench(
        lane,
        "replay-prepare",
        "--trace", trace, "--history-files", "2", "--seed", str(SEED), "--build", ROOT,
        "--run-dir", run, "--template", template, "--output", lane.new("rprep"),
    )  # fmt: skip
    assert (status, line["outcome"]) == (0, "passed"), line
    assert not run.exists()
    status, line = bench(
        lane,
        "daemon-run",
        "--profile", "replay", "--trace", trace, "--template", template, "--build", ROOT,
        "--run-dir", run, "--output", lane.new("rout"), "--warmup", "0", "--tail", "0",
    )  # fmt: skip
    assert (status, line["outcome"]) == (0, "passed"), line
    return Replayed(trace, template, run, line)


def verify(lane: Lane, replayed: Replayed, name: str) -> tuple[int, dict]:
    return bench(
        lane,
        "replay-verify",
        "--trace", replayed.trace, "--template", replayed.template, "--run-dir", replayed.run,
        "--build", ROOT, "--scratch", lane.new(f"{name}-s"), "--output", lane.new(f"{name}-o"),
    )  # fmt: skip


def test_a_replay_reports_its_cost_and_finds_every_append(replayed: Replayed) -> None:
    steps = {step["step"]: step for step in replayed.outcome["steps"]}
    assert steps["schedule"]["appends"] == 12
    assert steps["search"]["searched"] > 0
    assert (steps["search"]["missing"], steps["search"]["duplicated"]) == (0, 0)
    measured = steps["replay"]
    assert measured["whole"]["cpu_seconds"] >= measured["window"]["cpu_seconds"] > 0
    assert measured["work_yardsticks"] > 0
    assert measured["freshness_seconds"]["count"] == 12
    assert {kind for kind, seen in measured["latency_seconds"].items() if seen["count"]} == {
        "search",
        "list",
    }


def test_an_intact_replay_equals_a_fresh_index_the_parser_and_its_history(
    lane: Lane, replayed: Replayed
) -> None:
    status, line = verify(lane, replayed, "ok")
    assert (status, line["outcome"]) == (0, "passed"), line
    rows = {step["step"]: step.get("tables") for step in line["steps"]}
    assert rows["scratch"]["messages"]["rows"] > 0
    assert rows["history"]["messages"]["rows"] > 0


TOUCHED = "(SELECT m.id FROM messages m JOIN sessions s ON s.id = m.session_id WHERE {} LIMIT 1)"


@pytest.mark.parametrize(
    ("name", "damage", "wrong"),
    [
        (
            "lost",
            lambda paths: f"DELETE FROM messages WHERE id = {TOUCHED.format(paths)}",
            ["scratch", "parser"],
        ),
        (
            "changed",
            lambda paths: (
                "UPDATE message_state SET content = 'other' "
                f"WHERE message_id = {TOUCHED.format(paths)}"
            ),
            ["scratch"],
        ),
        (
            "doubled",
            lambda paths: (
                "INSERT INTO messages SELECT 'again', session_id, 100000, agent_id "
                f"FROM messages WHERE id = {TOUCHED.format(paths)}"
            ),
            ["scratch", "parser"],
        ),
        (
            "history",
            lambda paths: (
                "UPDATE message_state SET content = 'other' "
                f"WHERE message_id = {TOUCHED.format('NOT (' + paths + ')')}"
            ),
            ["history"],
        ),
        (
            "unindexed",
            lambda paths: (
                "UPDATE source_files s SET size = size + 9 WHERE session_id = "
                f"(SELECT session_id FROM messages WHERE id = {TOUCHED.format(paths)})"
            ),
            ["sources"],
        ),
    ],
)
def test_a_damaged_index_fails_verification(
    lane: Lane, replayed: Replayed, name: str, damage: Callable[[str], str], wrong: list[str]
) -> None:
    trace = Trace.load(replayed.trace)
    paths = [str(replayed.run / location(file, SEED)) for file in trace.active]
    listed = ", ".join(f"'{path}'" for path in paths)
    database = replayed.run / "recall.duckdb"
    kept = lane.new(f"{name}-kept.duckdb")
    shutil.copy2(database, kept)
    try:
        with _native.duckdb_connect(str(database)) as connection:
            connection.execute(damage(f"s.source_path IN ({listed})"))
        status, line = verify(lane, replayed, name)
    finally:
        shutil.copy2(kept, database)
    assert (status, line["outcome"]) == (1, "failed")
    assert (line["error"]["kind"], line["error"]["wrong"]) == ("loss", wrong)


def test_a_replay_refuses_a_run_directory_the_index_was_not_made_for(
    lane: Lane, replayed: Replayed
) -> None:
    elsewhere = lane.new("elsewhere")
    status, line = bench(
        lane,
        "daemon-run",
        "--profile", "replay", "--trace", replayed.trace, "--template", replayed.template,
        "--build", ROOT, "--run-dir", elsewhere, "--output", lane.new("refused"),
    )  # fmt: skip
    assert (status, line["error"]["mismatched"]) == (1, ["--run-dir"])
    assert not elsewhere.exists()


def test_the_suite_prepares_once_then_measures_and_verifies_each_run(
    lane: Lane, replayed: Replayed
) -> None:
    work = lane.new("suite")
    work.mkdir()
    status, line = bench(
        lane,
        "replay",
        "--trace", replayed.trace, "--build", ROOT, "--work", work,
        "--output", lane.new("suite-out"), "--history-files", "1",
        "--runs", "1", "--quiet-runs", "0", "--window", "3",
        "--warmup", "0", "--tail", "0", "--unobserved",
    )  # fmt: skip
    assert (status, line["outcome"]) == (0, "passed"), line
    measured = next(step for step in line["steps"] if step["step"] == "run")
    assert measured["observer_cpu_seconds_estimate"] == 0
    assert measured["search"]["searched"] > 0
    assert [step["step"] for step in line["steps"]] == ["prepare", "run", "summary"]
    [arm] = work.iterdir()
    assert [path.name for path in arm.iterdir()] == ["template"]
    assert measured["sources"]["files"] == measured["sources"]["with_checkpoint"] > 0
    assert (measured["sources"]["unindexed_bytes"], measured["lost"]) == (0, [])
