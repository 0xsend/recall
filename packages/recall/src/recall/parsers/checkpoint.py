"""Adapter declarations about resuming normalization (REQ-INDEX-026).

An adapter finishes a parse holding whatever normalization state its format
leaves open -- an unterminated turn, an assistant message a later record may
amend, an accumulating step. Only the adapter knows whether the next suffix
can be normalized to the same rows a full parse would produce, so only the
adapter may issue the checkpoint that permits a resume.

Declining is the correct answer at an open boundary, never a defect: the
caller re-reads that source from zero and loses time, not rows.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from recall.core.models import (
    DIAGNOSTIC_DETAIL_LIMIT,
    DIAGNOSTIC_RECORD_LIMIT,
    NormalizationBoundary,
    NormalizationCheckpoint,
    ParseDiagnostic,
    SessionMetadata,
)
from recall.parsers.capture import START_OF_SOURCE, CaptureStart, JsonlCapture

logger = logging.getLogger(__name__)

_METADATA = "metadata"
_UNSUPPORTED_RECORDS = "unsupported_records"


class UnsupportedResumeState(ValueError):
    """A stored resume state this build's adapter cannot honor.

    Distinct from every other parse failure on purpose. A caller that meets it
    knows the checkpoint -- not the transcript, and not the adapter -- is the
    unusable part, so it can fall back to a full parse deliberately instead of
    treating an arbitrary parser defect as a routine fallback.
    """


def read_resume_state(
    state: Mapping[str, Any] | None, *, offset: int, supported: frozenset[str]
) -> dict[str, Any]:
    """Return the carried state, refusing any shape this adapter cannot read.

    A state offered at offset zero is refused too: there is no prefix for it to
    describe, so honoring it would normalize the head of the file as if records
    the parse never saw had already been consumed.
    """
    if state is None:
        return {}
    if not isinstance(state, Mapping):
        raise UnsupportedResumeState(f"resume state must be a JSON object, got {type(state)!r}")
    if state and offset == 0:
        raise UnsupportedResumeState("resume state carries no meaning at offset zero")
    unsupported = sorted(
        key for key in state if key not in supported | {_METADATA, _UNSUPPORTED_RECORDS}
    )
    if unsupported:
        raise UnsupportedResumeState(f"unsupported resume state keys: {unsupported}")
    return dict(state)


def read_resume_metadata(state: Mapping[str, Any], *, offset: int) -> SessionMetadata:
    """Restore the native accumulator, refusing absent or unsupported fields.

    The envelope bounds carried state, including metadata. Its shared boundary
    verdict declines oversized accumulators rather than truncating elections.
    """
    if offset == 0:
        return SessionMetadata()
    raw = state.get(_METADATA)
    if not isinstance(raw, dict) or set(raw) != set(SessionMetadata.model_fields):
        raise UnsupportedResumeState("resume state lacks complete native metadata")
    try:
        # JSON mode accepts the serialized timestamps while retaining strict
        # string/null types and refusing unknown fields.
        return SessionMetadata.model_validate_json(json.dumps(raw), strict=True)
    except (ValidationError, TypeError) as err:
        raise UnsupportedResumeState("unsupported native metadata accumulator") from err


def read_resume_start(state: Mapping[str, Any], *, offset: int) -> CaptureStart:
    """Restore the boundary with the unsupported records its prefix already holds."""
    if offset == 0:
        return START_OF_SOURCE
    raw = state.get(_UNSUPPORTED_RECORDS)
    if not isinstance(raw, list) or len(raw) > DIAGNOSTIC_RECORD_LIMIT:
        raise UnsupportedResumeState("resume state lacks its bounded unsupported records")
    return CaptureStart(
        offset, tuple(_read_unsupported_record(record, before=offset) for record in raw)
    )


def _read_unsupported_record(raw: Any, *, before: int) -> ParseDiagnostic:
    match raw:
        case [int(byte_offset), str(detail)] if (
            not isinstance(byte_offset, bool)
            and 0 <= byte_offset < before
            and 0 < len(detail) <= DIAGNOSTIC_DETAIL_LIMIT
        ):
            return ParseDiagnostic("unsupported_record", byte_offset, detail)
        case _:
            raise UnsupportedResumeState("malformed unsupported record in resume state")


def _unsupported_state(diagnostics: Sequence[ParseDiagnostic]) -> list[list[int | str]]:
    """The first records only: status stores no more, and one is enough to stay incomplete."""
    unsupported = [item for item in diagnostics if item.is_unsupported_record]
    return [
        [item.byte_offset, item.bounded_detail] for item in unsupported[:DIAGNOSTIC_RECORD_LIMIT]
    ]


def read_resume_flag(state: Mapping[str, Any], key: str, *, required: bool = False) -> bool:
    """Read one carried boolean, refusing a value of any other type."""
    if required and key not in state:
        raise UnsupportedResumeState(f"resume state lacks required flag {key!r}")
    value = state.get(key, False)
    if not isinstance(value, bool):
        raise UnsupportedResumeState(f"resume state {key!r} must be a boolean, got {value!r}")
    return value


def resume_checkpoint(
    capture: JsonlCapture,
    *,
    parser_revision: str,
    resumable: bool,
    diagnostics: Sequence[ParseDiagnostic],
    message_idx_base: int,
    orphan_tool_call_idx_base: int,
    metadata: SessionMetadata,
    adapter_state: dict[str, Any] | None = None,
) -> NormalizationBoundary | None:
    """Declare the boundary the adapter just captured, or decline to.

    A malformed or oversized record stopped the capture before the boundary, so
    it declines. An unsupported record was acknowledged and skipped, as every
    parse of these bytes skips it; the checkpoint carries its diagnostic, so
    each later suffix still reports the gap and the session as incomplete. An
    unterminated tail was never yielded, so the boundary is the same one a
    clean parse ending at the last complete record would declare.

    Whether the envelope can hold the state is `is_storable`'s answer.
    """
    assert message_idx_base >= 0 and orphan_tool_call_idx_base >= 0
    assert capture.source_dev is not None and capture.source_inode is not None
    if not resumable or any(diagnostic.stops_capture for diagnostic in diagnostics):
        return None
    return NormalizationBoundary(
        parser_revision=parser_revision,
        offset=capture.next_byte_offset,
        message_idx_base=message_idx_base,
        orphan_tool_call_idx_base=orphan_tool_call_idx_base,
        source_dev=capture.source_dev,
        source_inode=capture.source_inode,
        adapter_state={
            **(adapter_state or {}),
            _METADATA: metadata.model_dump(mode="json"),
            _UNSUPPORTED_RECORDS: _unsupported_state(diagnostics),
        },
    )


def storable_checkpoint(checkpoint: NormalizationCheckpoint, *, path: Path) -> str | None:
    """Encode the state for the catalog, or decline a state the envelope cannot hold.

    The answer holds for exactly this state, so ask it of the state that is
    stored: after the commit has bound it.
    """
    try:
        return checkpoint.encode()
    except ValueError as err:
        logger.warning(
            "normalization checkpoint declined path=%s offset=%s error=%s",
            path,
            checkpoint.offset,
            err,
        )
        return None


def is_storable(boundary: NormalizationBoundary, *, path: Path) -> bool:
    """Whether the envelope can hold this state, asked where a chunk is cut.

    The digest is not known there. Every digest has the same length and is
    never compressed, so any one gives the answer for the real one.
    """
    return storable_checkpoint(boundary.proven("0" * 64), path=path) is not None


@dataclass(frozen=True)
class ChunkTarget:
    """Stop after either amount of accepted normalized work or source bytes."""

    identities: int
    bytes: int

    def __post_init__(self) -> None:
        if self.identities <= 0 or self.bytes <= 0:
            raise ValueError("chunk targets must be positive")


@dataclass
class ChunkBudget:
    """Where one resumed capture may be cut, and the boundary it was cut at."""

    target: ChunkTarget | None
    deferred_identities: int = 0
    _cut: NormalizationBoundary | None = None

    def accept_deferred(self, identities: int) -> None:
        assert identities >= 0
        self.deferred_identities += identities

    def reached(self, capture: JsonlCapture, identities: int) -> bool:
        if self.target is None:
            return False
        return (
            identities + self.deferred_identities >= self.target.identities
            or capture.next_byte_offset - capture.offset >= self.target.bytes
        )

    def stop(
        self,
        capture: JsonlCapture,
        *,
        identities: int,
        checkpoint: Callable[[], NormalizationBoundary | None],
    ) -> bool:
        """Cut here if the target is met and the state at this record can be stored."""
        assert self._cut is None
        if not self.reached(capture, identities):
            return False
        boundary = checkpoint()
        if boundary is None or not is_storable(boundary, path=capture.path):
            return False
        self._cut = boundary
        return True

    def boundary(
        self, checkpoint: Callable[[], NormalizationBoundary | None]
    ) -> NormalizationBoundary | None:
        """The boundary the capture was cut at, else the one where its records ran out.

        A cut returns the very state `stop` accepted. Building it again would
        let the parse store a state nobody had judged.
        """
        return self._cut if self._cut is not None else checkpoint()
