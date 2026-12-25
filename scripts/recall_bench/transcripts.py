"""Transcript bytes for a trace: generated lines, or this host's own.

Both give each file its starting bytes and each append its bytes, in the
trace's order. Synthetic lines have the trace's kinds and sizes; a line
smaller than its record's envelope is rounded up to that envelope. The same
trace and seed give the same bytes.

Each append also names what a reader should find once it is indexed: a
`Witness` per message or command it adds. A synthetic witness is a token that
occurs once in the whole corpus, so it also proves the row is not duplicated.
"""

from __future__ import annotations

import json
import random
import re
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol

from .isolation import POOL_DIR
from .trace import TYPE_PREFIX, Append, Kind, PrivateMap, Trace, TracedFile

EPOCH = "2026-01-01T00:00:00.000Z"
CORPUS_CHARACTERS = 4 * 1024**2
VOCABULARY = 20_000
# Starting content ends with one record that fills the exact remaining size.
FILLER_BYTES_MIN = 600
QUERY_WORDS = 12
COPY_BYTES = 4 * 1024**2

Field = Literal["content", "thinking", "bash_command"]


@dataclass(frozen=True)
class Witness:
    """One searchable value an append adds."""

    field: Field
    query: str
    text: str
    # True when no other record can match the query.
    unique: bool

    def matches(self, row: object, path: str) -> bool:
        if not isinstance(row, dict) or row.get("source_path") != path:
            return False
        value = row.get(self.field)
        return isinstance(value, str) and self.text in value


@dataclass(frozen=True)
class Written:
    data: bytes
    witnesses: tuple[Witness, ...]


class Content(Protocol):
    """One file's bytes: `start` once, then `append` for each append in order."""

    def start(self) -> Iterator[bytes]: ...

    def append(self, item: Append) -> Written: ...


def identifier(seed: int, number: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"recall-bench-replay/{seed}/{number}"))


def location(file: TracedFile, seed: int) -> PurePosixPath:
    """The file's place under the run directory, shaped as its harness lays files out."""
    root = PurePosixPath(POOL_DIR, file.source)
    own = identifier(seed, file.id)
    if file.source == "codex":
        month, day = divmod(file.directory, 28)
        folder = root / str(2025 + month // 12) / f"{month % 12 + 1:02d}" / f"{day + 1:02d}"
        return folder / f"rollout-2026-01-01T00-00-00-{own}.jsonl"
    folder = root / f"bench-{file.directory}"
    if file.source == "pi_agent":
        return folder / f"2026-01-01T00-00-00-000Z_{own}.jsonl"
    if not file.subagent:
        return folder / f"{own}.jsonl"
    # A parent the trace does not hold still has a directory of its own.
    parent = identifier(seed, file.parent if file.parent is not None else -1 - file.directory)
    return folder / parent / "subagents" / f"agent-{own[:8]}{own[9:13]}.jsonl"


@cache
def _corpus() -> str:
    """Pseudo-words with a natural frequency skew; ASCII, so sizes are exact in JSON."""
    rng = random.Random("recall-bench-corpus")
    syllables = [a + b for a in "bcdfghklmnprstvw" for b in ("a", "e", "i", "o", "u", "an", "er")]
    words = ["".join(rng.choices(syllables, k=rng.randint(1, 4))) for _ in range(VOCABULARY)]
    weights = [1 / (rank + 3) for rank in range(VOCABULARY)]
    chosen = rng.choices(words, weights, k=CORPUS_CHARACTERS // 4)
    return " ".join(chosen)[:CORPUS_CHARACTERS]


def words(rng: random.Random, length: int) -> str:
    corpus = _corpus()
    parts = []
    while length > 0:
        at = rng.randrange(len(corpus))
        parts.append(corpus[at : at + length])
        length -= len(parts[-1])
    # Parsers trim text, so it neither starts nor ends with a space.
    return re.sub(r"^ | $", "x", "".join(parts))


def _dump(record: dict[str, object]) -> bytes:
    return (json.dumps(record, separators=(",", ":")) + "\n").encode()


class Synthetic:
    """Generates one file; every line it returns has the size it was asked for."""

    def __init__(self, trace: Trace, file: TracedFile, seed: int) -> None:
        self.file = file
        self.mix = trace.line_mix[file.source]
        self.rng = random.Random(f"{seed}/{file.id}")
        self.session = identifier(seed, file.id)
        self.count = 0
        self.previous: str | None = None
        self.response = 0
        self.calls: deque[str] = deque(maxlen=64)
        self.opened = file.source == "claude_code"

    def start(self) -> Iterator[bytes]:
        remaining = self.file.start_bytes
        if remaining and not self.opened:
            header = self._header()
            remaining -= len(header)
            yield header
        held = self.file.start_types
        # One record of a type is enough to change how a parser treats the file, so each
        # file holds the types it held, whatever the draw below brings.
        for kind in held or {}:
            data, _witness = self._line(kind, 0)
            if remaining - len(data) >= FILLER_BYTES_MIN:
                remaining -= len(data)
                yield data
        while remaining > 0:
            kind, size = self.rng.choice(self.mix)
            if held is not None and kind.startswith(TYPE_PREFIX) and kind not in held:
                kind = "meta"
            if remaining - size < FILLER_BYTES_MIN:
                kind, size = "note", remaining
            data, _witness = self._line(kind, size)
            remaining -= len(data)
            yield data

    def append(self, item: Append) -> Written:
        parts, witnesses = [], []
        if not self.opened:
            parts.append(self._header())
        for kind, size in item.lines:
            data, witness = self._line(kind, size)
            parts.append(data)
            if witness is not None:
                witnesses.append(witness)
        return Written(b"".join(parts), tuple(witnesses))

    def _header(self) -> bytes:
        self.opened = True
        if self.file.source == "codex":
            payload = {"id": self.session, "timestamp": EPOCH, "cwd": "/bench/codex"}
            return _dump({"type": "session_meta", "timestamp": EPOCH, "payload": payload})
        return _dump(
            {
                "type": "session",
                "version": 3,
                "id": self.session,
                "timestamp": EPOCH,
                "cwd": "/bench/pi",
            }
        )

    def _line(self, kind: Kind, size: int) -> tuple[bytes, Witness | None]:
        if kind == "tool_result" and not self.calls:
            kind = "meta"
        self.count += 1
        token = f"zq{self.file.id}x{self.count}"
        call = f"call_{self.file.id}_{self.count}"
        if kind == "tool_use":
            self.calls.append(call)
        elif kind == "tool_result":
            call = self.calls.popleft()
        build: Callable[[str], dict[str, object]] = (
            self._own_type(kind.removeprefix(TYPE_PREFIX))
            if kind.startswith(TYPE_PREFIX)
            else {"claude_code": self._claude, "codex": self._codex, "pi_agent": self._pi}[
                self.file.source
            ](kind, call)
        )
        searchable: dict[Kind, Field] = {
            "user": "content",
            "text": "content",
            "thinking": "thinking",
            "tool_use": "bash_command",
        }
        field = searchable.get(kind)
        if self.file.source == "codex" and kind == "thinking":
            field = None  # Codex records its reasoning encrypted.
        room = size - len(_dump(build("")))
        lead = f"echo {token}" if kind == "tool_use" else token
        text = words(self.rng, max(0, room))
        if field is not None:
            text = (
                f"{lead} {words(self.rng, room - len(lead) - 1)}" if room > len(lead) + 1 else lead
            )
        data = _dump(build(text))
        return data, None if field is None else Witness(field, token, lead, unique=True)

    def _own_type(self, name: str) -> Callable[[str], dict[str, object]]:
        """A record of a type the generator does not model: its name, and bytes to its size."""
        if self.file.source == "codex":
            return lambda text: {"type": name, "timestamp": EPOCH, "payload": {"data": text}}
        return lambda text: {
            "type": name,
            "timestamp": EPOCH,
            "sessionId": self.session,
            "data": text,
        }

    def _claude(self, kind: Kind, call: str) -> Callable[[str], dict[str, object]]:
        own = str(uuid.UUID(int=self.rng.getrandbits(128), version=4))
        if kind == "note":
            return lambda text: {
                "type": "last-prompt",
                "sessionId": self.session,
                "lastPrompt": text,
            }
        base: dict[str, object] = {
            "parentUuid": self.previous,
            "isSidechain": self.file.subagent,
            "uuid": own,
            "timestamp": EPOCH,
            "sessionId": self.session,
            "cwd": f"/bench/p{self.file.directory}",
            "gitBranch": "main",
            "version": "2.1.80",
        }
        self.previous = own
        if kind == "meta":
            return lambda text: (
                base
                | {
                    "type": "attachment",
                    "attachment": {"type": "text", "content": text},
                }
            )
        if kind in ("user", "tool_result"):
            # The records of one response share its id until the user's side speaks.
            self.response += 1

            def said(text: str) -> dict[str, object]:
                block = (
                    {"type": "text", "text": text}
                    if kind == "user"
                    else {"type": "tool_result", "tool_use_id": call, "content": text}
                )
                return base | {"type": "user", "message": {"role": "user", "content": [block]}}

            return said
        response = f"msg_{self.file.id}_{self.response}"

        def answered(text: str) -> dict[str, object]:
            block: dict[str, object] = {"type": "text", "text": text}
            if kind == "thinking":
                block = {"type": "thinking", "thinking": text, "signature": "s"}
            elif kind == "tool_use":
                block = {"type": "tool_use", "id": call, "name": "Bash", "input": {"command": text}}
            return base | {
                "type": "assistant",
                "message": {
                    "model": "claude-opus-5",
                    "id": response,
                    "type": "message",
                    "role": "assistant",
                    "content": [block],
                    "stop_reason": "tool_use" if kind == "tool_use" else None,
                    "usage": {
                        "input_tokens": 9,
                        "cache_creation_input_tokens": 5,
                        "cache_read_input_tokens": 7,
                        "output_tokens": 20,
                    },
                },
            }

        return answered

    def _codex(self, kind: Kind, call: str) -> Callable[[str], dict[str, object]]:
        def payload(text: str) -> dict[str, object]:
            if kind in ("user", "text"):
                role, block = (
                    ("user", "input_text") if kind == "user" else ("assistant", "output_text")
                )
                return {"type": "message", "role": role, "content": [{"type": block, "text": text}]}
            if kind == "thinking":
                return {"type": "reasoning", "summary": [], "encrypted_content": text}
            if kind == "tool_use":
                arguments = json.dumps({"cmd": text})
                return {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": call,
                    "arguments": arguments,
                }
            return {"type": "function_call_output", "call_id": call, "output": text}

        if kind in ("meta", "note"):
            return lambda text: {
                "type": "turn_context",
                "timestamp": EPOCH,
                "payload": {"cwd": "/bench/codex", "model": "gpt-5.4", "note": text},
            }
        return lambda text: {
            "type": "response_item",
            "timestamp": EPOCH,
            "payload": payload(text),
        }

    def _pi(self, kind: Kind, call: str) -> Callable[[str], dict[str, object]]:
        own, parent = f"{self.rng.getrandbits(32):08x}", self.previous
        self.previous = own
        entry: dict[str, object] = {"id": own, "parentId": parent, "timestamp": EPOCH}
        if kind in ("meta", "note"):
            return lambda text: {"type": "label", **entry, "label": text}

        def message(text: str) -> dict[str, object]:
            if kind == "user":
                return {"role": "user", "content": [{"type": "text", "text": text}]}
            if kind == "tool_result":
                return {
                    "role": "toolResult",
                    "toolCallId": call,
                    "toolName": "bash",
                    "content": [{"type": "text", "text": text}],
                    "isError": False,
                }
            block: dict[str, object] = {"type": "text", "text": text}
            if kind == "thinking":
                block = {"type": "thinking", "thinking": text}
            elif kind == "tool_use":
                block = {
                    "type": "toolCall",
                    "id": call,
                    "name": "bash",
                    "arguments": {"command": text},
                }
            return {
                "role": "assistant",
                "content": [block],
                "model": "gpt-5.4",
                "usage": {"input": 10, "output": 5, "cacheRead": 0, "cacheWrite": 0},
                "stopReason": "toolUse" if kind == "tool_use" else "stop",
            }

        return lambda text: {"type": "message", **entry, "message": message(text)}


class Private:
    """This host's own bytes, read from the transcript the trace was made from."""

    def __init__(self, file: TracedFile, path: Path) -> None:
        self.file, self.path = file, path
        self.position = file.start_bytes
        needed = file.start_bytes + sum(item.bytes for item in file.appends)
        if path.stat().st_size < needed:
            raise ValueError(f"file {file.id} is shorter than when it was recorded")

    def start(self) -> Iterator[bytes]:
        with self.path.open("rb") as file:
            remaining = self.file.start_bytes
            while remaining > 0:
                chunk = file.read(min(COPY_BYTES, remaining))
                if not chunk:
                    raise ValueError(f"file {self.file.id} shrank while it was read")
                remaining -= len(chunk)
                yield chunk

    def append(self, item: Append) -> Written:
        with self.path.open("rb") as file:
            file.seek(self.position)
            data = file.read(item.bytes)
        if len(data) != item.bytes or not data.endswith(b"\n"):
            raise ValueError(f"file {self.file.id} no longer has the recorded records")
        self.position += item.bytes
        return Written(data, tuple(_said(data)))


def _said(data: bytes) -> Iterator[Witness]:
    """The plain message text of appended Claude, Codex and Pi records."""
    for raw in data.splitlines():
        record = json.loads(raw)
        if record.get("type") not in ("user", "assistant", "message", "response_item"):
            continue
        message = record.get("message") or record.get("payload")
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") not in (
                "text",
                "input_text",
                "output_text",
            ):
                continue
            # One line of plain words survives every parser's cleanup unchanged.
            line = next((x for x in str(block.get("text")).splitlines() if x.strip()), "")
            terms = re.findall(r"\w+", line)[:QUERY_WORDS]
            if len(terms) >= 3 and "<" not in line:
                yield Witness("content", '"' + " ".join(terms) + '"', line.strip(), unique=False)


@dataclass(frozen=True)
class Library:
    """Where a replay gets each file's bytes."""

    trace: Trace
    seed: int
    private: PrivateMap | None = None

    @property
    def mode(self) -> str:
        return "synthetic" if self.private is None else "private"

    def content(self, file: TracedFile) -> Content:
        if self.private is None:
            return Synthetic(self.trace, file, self.seed)
        return Private(file, Path(self.private.paths[file.id]))
