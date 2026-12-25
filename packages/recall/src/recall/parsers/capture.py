"""Finite JSONL reads whose digests describe the bytes actually parsed."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from recall.core.models import ParseDiagnostic
from recall.core.source_io import open_source

HASH_BUFFER_BYTES = 1024 * 1024
MAX_RECORD_BYTES = 64 * 1024 * 1024
# Bound JSON integer parsing well above 64-bit integers and well below Python's
# 4,300-digit int_max_str_digits ValueError guard. Returning None preserves
# type distinction from quoted strings, keeps strict JSON serialization valid,
# and presents oversized counters as unsupplied.
MAX_JSON_INT_DIGITS = 100


def _parse_bounded_json_int(raw: str) -> int | None:
    if len(raw) - raw.startswith("-") > MAX_JSON_INT_DIGITS:
        return None
    return int(raw)


@dataclass(frozen=True)
class CaptureStart:
    """Where a capture begins, and the unsupported records in the bytes before it.

    The two travel together so that a resumed capture cannot start past a
    record without still reporting it.
    """

    offset: int
    unsupported: tuple[ParseDiagnostic, ...]

    def __post_init__(self) -> None:
        if self.offset < 0:
            raise ValueError("capture offset must be non-negative")
        for diagnostic in self.unsupported:
            assert diagnostic.is_unsupported_record
            assert 0 <= diagnostic.byte_offset < self.offset


START_OF_SOURCE = CaptureStart(0, ())


class JsonlCapture:
    """Read only the prefix present when opened, retaining an exact checkpoint.

    The source path is never replaced with a temporary filename, so adapters
    retain their normal session identity and sidecar lookup. A caller verifies
    the captured digest against the source before publishing derived rows.
    """

    def __init__(
        self,
        path: Path,
        *,
        start: CaptureStart = START_OF_SOURCE,
        max_record_bytes: int = MAX_RECORD_BYTES,
    ) -> None:
        if not 0 < max_record_bytes <= MAX_RECORD_BYTES:
            raise ValueError("record limit must be within 1..64 MiB")
        self.path = path
        self.offset = start.offset
        self.max_record_bytes = max_record_bytes
        self.next_byte_offset = 0
        self.captured_size = 0
        self.record_start = 0
        self.diagnostics: list[ParseDiagnostic] = list(start.unsupported)
        self._digest = hashlib.sha256()
        self._committed_digest = hashlib.sha256()
        self._initial_prefix_sha256: str | None = None
        self.source_dev: int | None = None
        self.source_inode: int | None = None
        self._handle: BinaryIO | None = None
        self._end = 0
        self._iterated = False
        self.stopped = False
        self._resources = ExitStack()

    @property
    def captured_prefix_sha256(self) -> str:
        return self._digest.hexdigest()

    @property
    def committed_prefix_sha256(self) -> str:
        return self._committed_digest.hexdigest()

    @property
    def initial_prefix_sha256(self) -> str:
        """Digest of the bytes before the requested parse offset on this handle."""
        if self._initial_prefix_sha256 is None:
            raise RuntimeError("capture must be opened before reading its initial prefix digest")
        return self._initial_prefix_sha256

    def __enter__(self) -> Self:
        if self._handle is not None or self._iterated:
            raise RuntimeError("a capture can be opened only once")
        handle = self._resources.enter_context(self._open())
        try:
            source_stat = os.fstat(handle.fileno())
            self._end = source_stat.st_size
            self.source_dev = source_stat.st_dev
            self.source_inode = source_stat.st_ino
            if self.offset > self._end:
                raise ValueError("parse offset exceeds captured source size")
            while self.captured_size < self.offset:
                chunk = handle.read(min(HASH_BUFFER_BYTES, self.offset - self.captured_size))
                if not chunk:
                    raise OSError("source shrank while capturing checkpoint prefix")
                self._digest.update(chunk)
                self.captured_size += len(chunk)
            self._committed_digest = self._digest.copy()
            self._initial_prefix_sha256 = self._digest.hexdigest()
            self.next_byte_offset = self.offset
        except BaseException:
            self._resources.close()
            raise
        self._handle = handle
        return self

    def _open(self) -> AbstractContextManager[BinaryIO]:
        return open_source(self.path)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        assert self._handle is not None
        self._resources.close()
        self._handle = None

    @property
    def reached_end(self) -> bool:
        return self.captured_size == self._end

    def records(self, *, stop: Callable[[], bool] | None = None) -> Iterator[dict[str, Any]]:
        """Yield decoded objects; a partial, invalid or full-parse-only record stops the prefix."""
        if self._handle is None or self._iterated:
            raise RuntimeError("capture records require a single open reader")
        self._iterated = True
        while self.captured_size < self._end:
            if stop is not None and stop():
                self.stopped = True
                return
            self.record_start = self.captured_size
            remaining = self._end - self.captured_size
            raw = self._handle.readline(min(remaining, self.max_record_bytes + 1))
            if not raw:
                self.diagnostics.append(
                    ParseDiagnostic("source_changed", self.record_start, "source shortened")
                )
                break
            self._digest.update(raw)
            self.captured_size += len(raw)
            if len(raw) > self.max_record_bytes:
                self.diagnostics.append(
                    ParseDiagnostic(
                        "resource_limit", self.record_start, "record exceeds byte limit"
                    )
                )
                break
            if not raw.endswith(b"\n"):
                self.diagnostics.append(
                    ParseDiagnostic("unterminated_tail", self.record_start, "no complete newline")
                )
                break
            try:
                line = raw.decode("utf-8").strip()
                entry = json.loads(line, parse_int=_parse_bounded_json_int) if line else None
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.diagnostics.append(
                    ParseDiagnostic("malformed_record", self.record_start, "invalid UTF-8 or JSON")
                )
                break
            if line and not isinstance(entry, dict):
                self.diagnostics.append(
                    ParseDiagnostic("malformed_record", self.record_start, "expected JSON object")
                )
                break
            previous_offset = self.next_byte_offset
            previous_digest = self._committed_digest.copy()
            self.next_byte_offset = self.captured_size
            self._committed_digest = self._digest.copy()
            if entry is not None:
                diagnostic_count = len(self.diagnostics)
                yield entry
                kinds = {diagnostic.kind for diagnostic in self.diagnostics[diagnostic_count:]}
                assert kinds <= {"unsupported_record", "needs_full_parse"}, kinds
                # A record only a full parse can normalize ends a resumed
                # capture before it. An unsupported record is acknowledged:
                # every parse of these bytes skips it the same way, so the rows
                # after it are the reference rows, and its diagnostic keeps the
                # gap visible.
                if "needs_full_parse" in kinds:
                    self.next_byte_offset = previous_offset
                    self._committed_digest = previous_digest
                    return
