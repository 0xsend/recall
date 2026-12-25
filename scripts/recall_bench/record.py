"""`record`: reduce a window of a host's transcripts to a trace of counts.

Append times are the records' own timestamps; a record without one is taken to
be written with the record before it. Appends of one file within 100 ms become
one. Transcripts are only read. `trace.json` holds no text, name or path;
`private.json` maps its file numbers back to paths for a private replay on this
host and must not be published.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import cast, get_args

from .evidence import JobFailed, Result, tool_identity
from .fs import Cancellation
from .isolation import SOURCES, Policy
from .trace import (
    TYPE_PREFIX,
    Append,
    Excluded,
    Kind,
    Line,
    PrivateMap,
    Read,
    ReplaySource,
    Trace,
    TracedFile,
)

Progress = Callable[[dict[str, object]], None]

COALESCE_MS = 100
READS_SECONDS = 24 * 3600
MIX_LINES_MAX = 4000
MIX_LINES_PER_FILE = 200
WORKERS = 8
DIAGNOSTICS_TAIL_BYTES = 8 * 1024**2
TRACED: tuple[ReplaySource, ...] = get_args(ReplaySource)
# Record types the synthetic `meta` and `note` records stand in for. Fixed here, not read
# from the parser: what a build knows is what a comparison measures. Any other type is
# traced by name and replayed under it, so each build meets the type it would meet live.
STOOD_IN: dict[ReplaySource, frozenset[str]] = {
    "claude_code": frozenset(
        (
            "user",
            "assistant",
            "message",
            "system",
            "progress",
            "summary",
            "queue-operation",
            "file-history-snapshot",
            "last-prompt",
            "custom-title",
            "attachment",
            "atis-latch",
            "ai-title",
            "mode",
            "permission-mode",
            "file-history-delta",
            "cost-state",
            "pr-link",
            "agent-name",
            "relocated",
            "worktree-state",
            "agent-color",
            "bridge-session",
            "fork-context-ref",
            "continued-in",
            "agent-setting",
            "dev-mods",
            "tools-used",
            "data-flow-records",
            "data-flow-incomplete",
            "derived-from",
            "repl-mode",
        )
    ),
    "codex": frozenset(
        (
            "session_meta",
            "token_usage_record",
            "turn_context",
            "event_msg",
            "response_item",
            "message",
            "retained_context",
            "compacted",
            "rollout_item",
            "world_state",
            "inter_agent_communication_metadata",
        )
    ),
    "pi_agent": frozenset(
        (
            "session",
            "model_change",
            "message",
            "custom_message",
            "compaction",
            "thinking_level_change",
            "label",
            "session_info",
            "context_edit",
        )
    ),
}
TYPE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,47}")
PATTERNS = {"claude_code": "*.jsonl", "codex": "rollout*.jsonl", "pi_agent": "*.jsonl"}
READ_COMMAND = re.compile(
    r"(?:^|[\s;&|(\"])recall\s+(?:--\S+\s+)*(live|search|show|list|daemon\s+status)\b"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-root",
        action="append",
        required=True,
        metavar="SOURCE=DIR",
        help="transcript root to read; repeat per source or root",
    )
    parser.add_argument("--start", required=True, help="window start, ISO 8601 with an offset")
    parser.add_argument("--window", type=int, default=1800, help="window seconds")
    parser.add_argument("--diagnostics", help="a daemon's diagnostics.jsonl, for its read counters")
    parser.add_argument("--output", required=True, help="new directory for the trace")


@dataclass(frozen=True)
class Found:
    source: ReplaySource
    path: Path
    size: int
    mtime: float


@dataclass
class Scanned:
    """What one transcript contributes; carries no text."""

    start_bytes: int
    last_before: float | None
    appends: list[tuple[int, list[Line]]] = field(default_factory=list)
    mix: list[Line] = field(default_factory=list)
    start_types: Counter[Kind] = field(default_factory=Counter)
    reads: Counter[str] = field(default_factory=Counter)


def _time(record: dict[str, object]) -> float | None:
    value = record.get("timestamp")
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.timestamp() if parsed.tzinfo is not None else None


def _blocks(content: object) -> set[object]:
    if not isinstance(content, list):
        return set()
    return {block.get("type") for block in content if isinstance(block, dict)}


def classify(source: ReplaySource, record: dict[str, object]) -> Kind:
    """The vocabulary's name for one record, or the record's own type."""
    own = record.get("type")
    if isinstance(own, str) and own not in STOOD_IN[source] and TYPE_NAME.fullmatch(own):
        return f"{TYPE_PREFIX}{own}"
    timed: Kind = "meta" if _time(record) is not None else "note"
    if source == "codex":
        payload = record.get("payload")
        if record.get("type") != "response_item" or not isinstance(payload, dict):
            return timed
        name = str(payload.get("type"))
        if name == "message":
            return "text" if payload.get("role") == "assistant" else "user"
        if name == "reasoning":
            return "thinking"
        if name.endswith("_call"):
            return "tool_use"
        return "tool_result" if name.endswith("_call_output") else timed
    message = record.get("message")
    if not isinstance(message, dict) or record.get("type") not in ("user", "assistant", "message"):
        return timed
    if message.get("role") == "toolResult":
        return "tool_result"
    blocks = _blocks(message.get("content"))
    if message.get("role") != "assistant":
        return "tool_result" if "tool_result" in blocks else "user"
    if blocks & {"tool_use", "toolCall"}:
        return "tool_use"
    return "thinking" if blocks == {"thinking"} else "text"


def _commands(record: dict[str, object]) -> Iterable[str]:
    message, payload = record.get("message"), record.get("payload")
    if isinstance(message, dict) and isinstance(message.get("content"), list):
        for block in message["content"]:
            if isinstance(block, dict) and block.get("type") in ("tool_use", "toolCall"):
                arguments = block.get("input") or block.get("arguments")
                if isinstance(arguments, dict):
                    yield str(arguments.get("command", ""))
    if isinstance(payload, dict) and str(payload.get("type")).endswith("_call"):
        yield str(payload.get("arguments") or payload.get("input") or "")


def scan_file(found: Found, start: float, end: float) -> Scanned:
    """Read one transcript once and keep only sizes, kinds and times."""
    lines: list[tuple[int, float | None, Kind]] = []
    reads: Counter[str] = Counter()
    with found.path.open("rb") as file:
        for raw in file:
            if not raw.endswith(b"\n"):
                break  # An unfinished record is not an append yet.
            try:
                record = json.loads(raw)
            except ValueError:
                record = {}
            if not isinstance(record, dict):
                record = {}
            at = _time(record)
            lines.append((len(raw), at, classify(found.source, record)))
            if b"recall" in raw and at is not None and end - READS_SECONDS <= at < end:
                for command in _commands(record):
                    reads.update(match[1].split()[-1] for match in READ_COMMAND.finditer(command))
    result = Scanned(0, None, reads=reads)
    # Records before the first timestamp were written with it.
    clock = next((at for _size, at, _kind in lines if at is not None), found.mtime)
    stride = max(1, len(lines) // MIX_LINES_PER_FILE)
    for index, (size, at, kind) in enumerate(lines):
        clock = max(clock, at) if at is not None else clock
        if index % stride == 0:
            result.mix.append((kind, size))
        if clock < start:
            result.start_bytes += size
            if kind.startswith(TYPE_PREFIX):
                result.start_types[kind] += 1
            result.last_before = clock
        elif clock < end:
            offset = int((clock - start) * 1000)
            if result.appends and offset - result.appends[-1][0] < COALESCE_MS:
                result.appends[-1][1].append((kind, size))
            else:
                result.appends.append((offset, [(kind, size)]))
    return result


def _roots(values: list[str]) -> list[tuple[str, Path]]:
    roots = []
    for value in values:
        source, separator, path = value.partition("=")
        if not separator or source not in SOURCES or not Path(path).is_dir():
            raise JobFailed("usage", "--source-root takes SOURCE=DIR", sources=list(SOURCES))
        roots.append((source, Path(path)))
    return roots


def _find(source: str, root: Path) -> list[Found]:
    found = []
    pattern = PATTERNS.get(source, "*.jsonl")
    for path in sorted(root.rglob(pattern)):
        try:
            status = path.lstat()
        except FileNotFoundError:
            continue  # A live host removes files while they are listed.
        if path.is_symlink() or not path.is_file():
            continue
        found.append(Found(cast(ReplaySource, source), path, status.st_size, status.st_mtime))
    return found


def _daemon_rates(path: str | None) -> dict[str, float]:
    if path is None:
        return {}
    with Path(path).open("rb") as file:
        file.seek(max(0, os.fstat(file.fileno()).st_size - DIAGNOSTICS_TAIL_BYTES))
        lines = file.read().split(b"\n")[:-1]
    if not lines:
        raise JobFailed("diagnostics", "the diagnostics file holds no complete sample")
    sample = json.loads(lines[-1])
    hours = (sample["timestamp"] - sample["started_at"]) / 3600
    stages = sample["telemetry"]["stages"]
    return {
        stage: stages[stage]["count"] / hours for stage in ("read", "search") if stage in stages
    }


def build(
    files: list[tuple[Found, Scanned | None]],
    start: float,
    window: int,
    excluded: dict[str, Excluded],
    rates: dict[str, float],
) -> tuple[Trace, dict[int, str]]:
    """Number the files and drop everything that names one."""
    numbers = {found.path: index for index, (found, _scan) in enumerate(files)}
    directories: dict[Path, int] = {}
    traced, paths = [], {}
    mix: dict[ReplaySource, list[Line]] = {}
    reads: Counter[str] = Counter()
    for found, scan in files:
        number = numbers[found.path]
        subagent = found.source == "claude_code" and found.path.parent.name == "subagents"
        directory = found.path.parents[2] if subagent else found.path.parent
        parent = (
            numbers.get(directory / f"{found.path.parents[1].name}.jsonl") if subagent else None
        )
        if scan is not None:
            reads.update(scan.reads)
            mix.setdefault(found.source, []).extend(scan.mix)
            if scan.start_bytes == 0 and not scan.appends:
                continue  # Created after the window.
        last = found.mtime if scan is None else scan.last_before
        traced.append(
            TracedFile(
                id=number,
                source=found.source,
                directory=directories.setdefault(directory, len(directories)),
                subagent=subagent,
                parent=parent,
                start_bytes=found.size if scan is None else scan.start_bytes,
                start_types=None if scan is None else dict(scan.start_types),
                age_seconds=0 if last is None else max(0, int(start - last)),
                appends=()
                if scan is None
                else tuple(Append(at_ms=at, lines=tuple(lines)) for at, lines in scan.appends),
            )
        )
        paths[number] = str(found.path)
    hours = READS_SECONDS / 3600
    trace = Trace(
        window_seconds=window,
        files=tuple(traced),
        line_mix={
            source: tuple(lines[:: max(1, len(lines) // MIX_LINES_MAX)][:MIX_LINES_MAX])
            for source, lines in mix.items()
        },
        reads_per_hour={cast(Read, name): reads[name] / hours for name in get_args(Read)},
        reads_observed_hours=hours,
        excluded={cast(ReplaySource, name): value for name, value in excluded.items()},
        daemon_reads_per_hour=rates.get("read"),
        daemon_searches_per_hour=rates.get("search"),
    )
    return trace, paths


def own_types(files: Iterable[TracedFile]) -> dict[str, dict[str, int]]:
    """Each type outside the vocabulary: how many files hold it, and records by when written."""
    holders: Counter[str] = Counter()
    before: Counter[str] = Counter()
    appended: Counter[str] = Counter()
    for file in files:
        kinds = [kind for item in file.appends for kind, _size in item.lines]
        added = Counter(kind for kind in kinds if kind.startswith(TYPE_PREFIX))
        started = Counter(file.start_types or {})
        holders.update((added | started).keys())
        before.update(started)
        appended.update(added)
    return {
        kind.removeprefix(TYPE_PREFIX): {
            "files": holders[kind],
            "records_before": before[kind],
            "records_appended": appended[kind],
        }
        for kind in sorted(holders)
    }


def describe(trace: Trace) -> dict[str, object]:
    active = trace.active
    return {
        "window_seconds": trace.window_seconds,
        "files": len(trace.files),
        "start_bytes": sum(file.start_bytes for file in trace.files),
        "active_files": dict(Counter(file.source for file in active)),
        "active_start_bytes": sum(file.start_bytes for file in active),
        "appends": sum(len(file.appends) for file in active),
        "append_lines": sum(len(a.lines) for file in active for a in file.appends),
        "append_bytes": sum(a.bytes for file in active for a in file.appends),
        "active_own_types": own_types(active),
        "reads_per_hour": trace.reads_per_hour,
        "excluded": {name: value.model_dump() for name, value in trace.excluded.items()},
    }


def run(
    args: argparse.Namespace, result: Result, cancellation: Cancellation, progress: Progress
) -> None:
    opened = datetime.fromisoformat(args.start.replace("Z", "+00:00"))
    if opened.tzinfo is None or args.window <= 0:
        raise JobFailed("usage", "--start needs an offset and --window must be positive")
    start, end = opened.timestamp(), opened.timestamp() + args.window
    if end > time.time():
        raise JobFailed("usage", "the window has not ended yet")
    roots = _roots(args.source_root)
    with ExitStack() as held:
        writable = held.enter_context(Policy.for_host().open_write_roots())
        result.leftovers = writable.leftovers
        target = held.enter_context(writable.new_directory("--output", args.output))
        found: list[Found] = []
        excluded: dict[str, Excluded] = {}
        for source, root in roots:
            listed = _find(source, root)
            if source in TRACED:
                found.extend(listed)
                continue
            before = excluded.get(source, Excluded(files=0, bytes=0, written_in_window=0))
            excluded[source] = Excluded(
                files=before.files + len(listed),
                bytes=before.bytes + sum(item.size for item in listed),
                written_in_window=before.written_in_window
                + sum(start <= item.mtime < end for item in listed),
            )
        result.step("list", files=len(found))
        # A file last written before the reads' day began cannot contribute to any count.
        recent = [item for item in found if item.mtime >= end - READS_SECONDS]
        with ProcessPoolExecutor(WORKERS) as pool:
            jobs = [(item, pool.submit(scan_file, item, start, end)) for item in recent]
            scans = {}
            for item, job in jobs:
                cancellation.check()
                scans[item.path] = job.result()
        result.step("scan", files=len(recent))
        trace, paths = build(
            [(item, scans.get(item.path)) for item in found],
            start,
            args.window,
            excluded,
            _daemon_rates(args.diagnostics),
        )
        with target.create() as tree:
            tree.publish(PurePosixPath("trace.json"), trace.to_json())
            private = PrivateMap(trace_sha256=trace.sha256(), paths=paths)
            tree.write_new(tree.root, PurePosixPath("private.json"), private.to_json(), 0o600)
            tree.commit(cancellation)
        result.step("trace", sha256=trace.sha256(), **describe(trace))
        result.scope = {"measurements": [], "tool": tool_identity(), "output": str(target.path)}
