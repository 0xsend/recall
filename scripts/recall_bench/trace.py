"""A recorded workload as counts only: sizes, times and closed vocabularies.

Every field is a number, a member of a fixed vocabulary, or the `type` of a record
the vocabulary does not cover, held to a short lower-case identifier. Unknown
fields are refused, so a trace cannot carry transcript text, a session name or a
path. Files are opaque numbers. Times are relative to the start of the recorded window.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

FORMAT = "recall-bench-trace/2"
TRACE_BYTES_MAX = 64 * 1024**2
FILES_MAX = 100_000
APPENDS_MAX = 200_000
LINE_BYTES_MAX = 256 * 1024**2

# `note` is a record the harness writes without a timestamp; `meta` has one.
Modelled = Literal["user", "text", "thinking", "tool_use", "tool_result", "meta", "note"]
# Any other record keeps its own type, because a parser may not know it, and one such
# record can change how a build indexes the whole file.
TYPE_PREFIX = "type/"
Kind = Modelled | Annotated[str, Field(pattern=r"^type/[a-z][a-z0-9_-]{0,47}$")]
ReplaySource = Literal["claude_code", "codex", "pi_agent"]
AnySource = Literal["claude_code", "codex", "pi_agent", "grok", "kimi_code", "antigravity_cli"]
Read = Literal["status", "live", "search", "list", "show"]
Line = tuple[Kind, Annotated[int, Field(gt=0, le=LINE_BYTES_MAX)]]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Append(Record):
    at_ms: int = Field(ge=0)
    lines: tuple[Line, ...] = Field(min_length=1)

    @property
    def bytes(self) -> int:
        return sum(size for _kind, size in self.lines)


class TracedFile(Record):
    id: int = Field(ge=0)
    source: ReplaySource
    # Files with the same number share a directory (a project, or a day).
    directory: int = Field(ge=0)
    subagent: bool = False
    parent: int | None = None
    start_bytes: int = Field(ge=0)
    # Records before the window whose kind is a type of its own; None when not read.
    start_types: dict[Kind, Annotated[int, Field(gt=0)]] | None = None
    # How long before the window the file was last written.
    age_seconds: int = Field(ge=0)
    appends: tuple[Append, ...] = ()


class Excluded(Record):
    """Files of a source the recorder does not trace."""

    files: int = Field(ge=0)
    bytes: int = Field(ge=0)
    written_in_window: int = Field(ge=0)


class Trace(Record):
    format: Literal["recall-bench-trace/2"] = FORMAT
    window_seconds: int = Field(gt=0, le=24 * 3600)
    files: tuple[TracedFile, ...] = Field(max_length=FILES_MAX)
    # Sampled record kinds and sizes, from which synthetic history is drawn.
    line_mix: dict[ReplaySource, tuple[Line, ...]]
    reads_per_hour: dict[Read, float]
    reads_observed_hours: float = Field(gt=0)
    # The daemon's own counters over its uptime. `read` includes its internal reads.
    daemon_reads_per_hour: float | None = None
    daemon_searches_per_hour: float | None = None
    excluded: dict[AnySource, Excluded] = {}

    @model_validator(mode="after")
    def consistent(self) -> Self:
        ids = [file.id for file in self.files]
        if len(set(ids)) != len(ids):
            raise ValueError("two files share an id")
        if sum(len(file.appends) for file in self.files) > APPENDS_MAX:
            raise ValueError(f"more than {APPENDS_MAX} appends")
        for file in self.files:
            times = [append.at_ms for append in file.appends]
            if times != sorted(times) or (times and times[-1] >= self.window_seconds * 1000):
                raise ValueError(f"file {file.id} appends are unordered or outside the window")
            if file.source not in self.line_mix or not self.line_mix[file.source]:
                raise ValueError(f"no line mix for {file.source}")
        return self

    @property
    def active(self) -> tuple[TracedFile, ...]:
        return tuple(file for file in self.files if file.appends)

    def select(self, history_files: int, seed: int) -> tuple[TracedFile, ...]:
        """Every active file, plus a seeded sample of the quiet ones."""
        quiet = [file for file in self.files if not file.appends and file.start_bytes > 0]
        if history_files < len(quiet):
            quiet = random.Random(f"{seed}/history").sample(quiet, history_files)
        return tuple(sorted((*self.active, *quiet), key=lambda file: file.id))

    def to_json(self) -> bytes:
        return (
            json.dumps(self.model_dump(), separators=(",", ":"), sort_keys=True) + "\n"
        ).encode()

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json()).hexdigest()

    @classmethod
    def load(cls, path: Path) -> Trace:
        if path.stat().st_size > TRACE_BYTES_MAX:
            raise ValueError(f"trace exceeds {TRACE_BYTES_MAX} bytes")
        return cls.model_validate_json(path.read_bytes())


class PrivateMap(Record):
    """Where each opaque file number came from. Never leaves the host that recorded it."""

    trace_sha256: str
    paths: dict[int, str]

    def to_json(self) -> bytes:
        return (self.model_dump_json() + "\n").encode()

    @classmethod
    def load(cls, path: Path, trace: Trace) -> PrivateMap:
        found = cls.model_validate_json(path.read_bytes())
        if found.trace_sha256 != trace.sha256():
            raise ValueError("the private map belongs to another trace")
        return found
