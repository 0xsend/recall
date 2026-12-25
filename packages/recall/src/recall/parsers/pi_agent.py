from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from recall.core.ids import message_id as make_message_id
from recall.core.ids import session_id as make_session_id
from recall.core.ids import tool_call_id as make_tool_call_id
from recall.core.models import (
    Message,
    NormalizationCheckpoint,
    ParseDiagnostic,
    ParseResult,
    Session,
    StopMarker,
    TailFacts,
    ToolCall,
    ToolResult,
)
from recall.core.transcripts import transcript_identity
from recall.core.types import Role, Source
from recall.parsers.capture import JsonlCapture
from recall.parsers.checkpoint import (
    ChunkBudget,
    ChunkTarget,
    read_resume_metadata,
    read_resume_start,
    read_resume_state,
    resume_checkpoint,
)
from recall.parsers.common import (
    accumulate_metric,
    build_tool_call,
    extract_content_blocks,
    parse_timestamp,
    resolve_home,
    summarize_tool_result,
)
from recall.parsers.protocol import (
    default_discover,
    default_live_candidates,
    default_watch_roots,
)
from recall.parsers.revision import parser_revision


@dataclass
class PiAgentParser:
    source: Source = Source.PI_AGENT
    # Discovery roots from `[sources.<name>] roots`; None = default_roots(),
    # an empty tuple = configured to scan nothing.
    roots: tuple[Path, ...] | None = None

    @property
    def file_pattern(self) -> str:
        return "*.jsonl"

    def default_roots(self) -> list[Path]:
        return [resolve_home() / ".pi" / "agent" / "sessions"]

    def watch_roots(self) -> list[Path]:
        return default_watch_roots(self)

    def discover(self) -> list[Path]:
        return default_discover(self)

    def sidecar_paths(self, path: Path) -> list[Path]:
        """No sidecars: all metadata comes from the session file itself."""
        return []

    def live_candidates(self, *, now: datetime, idle_threshold: float) -> list[Path]:
        return default_live_candidates(self, now=now, idle_threshold=idle_threshold)

    def parse(
        self,
        path: Path,
        *,
        offset: int = 0,
        message_idx_base: int = 0,
        orphan_tool_call_idx_base: int = 0,
        resume_state: Mapping[str, Any] | None = None,
        target: ChunkTarget | None = None,
    ) -> ParseResult:
        # Message records are independent; native session metadata still
        # accumulates across them (REQ-INDEX-026).
        carried = read_resume_state(resume_state, offset=offset, supported=frozenset())
        metadata = read_resume_metadata(carried, offset=offset)
        absolute_path = str(transcript_identity(path))
        session_id_value = make_session_id(self.source.value, absolute_path)
        stat = path.stat()
        file_mtime = stat.st_mtime
        file_size = stat.st_size
        is_full_parse = offset == 0
        budget = ChunkBudget(target if not is_full_parse else None)

        messages: list[Message] = []
        tool_calls: list[ToolCall] = []
        tool_results: list[ToolResult] = []
        stop_markers: list[StopMarker] = []
        is_complete = True
        input_tokens: int | None = None
        output_tokens: int | None = None
        cached_input_tokens: int | None = None

        with JsonlCapture(path, start=read_resume_start(carried, offset=offset)) as capture:
            diagnostics = capture.diagnostics

            def checkpoint() -> NormalizationCheckpoint | None:
                return resume_checkpoint(
                    capture,
                    diagnostics=diagnostics,
                    metadata=metadata,
                    parser_revision=parser_revision(type(self)),
                    resumable=_resumable(),
                    message_idx_base=message_idx_base + len(messages),
                    orphan_tool_call_idx_base=orphan_tool_call_idx_base,
                )

            for entry in capture.records(
                stop=lambda: budget.stop(
                    capture,
                    identities=len(messages)
                    + len(tool_calls)
                    + len(tool_results)
                    + len(stop_markers),
                    checkpoint=checkpoint,
                )
            ):
                timestamp = parse_timestamp(entry.get("timestamp"))
                if timestamp is not None:
                    metadata.started_at = (
                        timestamp
                        if metadata.started_at is None
                        else min(metadata.started_at, timestamp)
                    )
                    metadata.ended_at = (
                        timestamp
                        if metadata.ended_at is None
                        else max(metadata.ended_at, timestamp)
                    )

                entry_type = entry.get("type")
                if entry_type == "session":
                    metadata.source_session_id = (
                        _coerce_str(entry.get("id")) or metadata.source_session_id
                    )
                    metadata.cwd = _coerce_str(entry.get("cwd")) or metadata.cwd
                elif entry_type == "model_change":
                    metadata.model = _coerce_str(entry.get("modelId")) or metadata.model
                elif entry_type == "message":
                    message_payload = entry.get("message")
                    if (
                        isinstance(message_payload, dict)
                        and message_payload.get("role") == "bashExecution"
                    ):
                        message, message_tool_results = _parse_bash_execution(
                            message_payload,
                            entry_id=_coerce_str(entry.get("id")),
                            session_id=session_id_value,
                            idx=message_idx_base + len(messages),
                            timestamp=timestamp,
                        )
                    elif not isinstance(message_payload, dict) or message_payload.get(
                        "role"
                    ) not in {
                        "user",
                        "assistant",
                        "system",
                        "toolResult",
                    }:
                        diagnostics.append(
                            ParseDiagnostic(
                                "unsupported_record",
                                capture.record_start,
                                "unrecognized message payload or role",
                            )
                        )
                        continue
                    else:
                        message, message_tool_results = _parse_message(
                            message_payload=message_payload,
                            session_id=session_id_value,
                            idx=message_idx_base + len(messages),
                            timestamp=timestamp,
                        )
                    tool_results.extend(message_tool_results)
                    messages.append(message)
                    _record_pi_stop_marker(stop_markers, message_payload, message)
                    for tool_idx, tool_call in enumerate(message.tool_calls):
                        tool_call.idx = tool_idx
                        tool_call.id = make_tool_call_id(message.id, tool_idx)
                        tool_call.session_id = session_id_value
                        tool_call.message_id = message.id
                        tool_calls.append(tool_call)

                    usage = message_payload.get("usage")
                    if isinstance(usage, dict):
                        input_tokens, output_tokens, cached_input_tokens = _accumulate_usage(
                            input_tokens,
                            output_tokens,
                            cached_input_tokens,
                            usage,
                        )
                elif entry_type == "custom_message":
                    content = _coerce_str(entry.get("content"))
                    if content is not None:
                        messages.append(
                            _plain_message(
                                role=Role.SYSTEM,
                                content=content,
                                session_id=session_id_value,
                                idx=message_idx_base + len(messages),
                                timestamp=timestamp,
                            )
                        )
                elif entry_type == "compaction":
                    summary = _coerce_str(entry.get("summary"))
                    if summary is not None:
                        messages.append(
                            _plain_message(
                                role=Role.SYSTEM,
                                content=summary,
                                session_id=session_id_value,
                                idx=message_idx_base + len(messages),
                                timestamp=timestamp,
                            )
                        )
                # A context_edit omits or replaces a prior entry in the model's
                # future context only; the recorded history it targets stays
                # authoritative, so the edit itself is not conversation content.
                elif entry_type not in {
                    "thinking_level_change",
                    "label",
                    "session_info",
                    "context_edit",
                }:
                    diagnostics.append(
                        ParseDiagnostic(
                            "unsupported_record", capture.record_start, f"record: {entry_type!r}"
                        )
                    )

        published = metadata

        duration_seconds = None
        if metadata.started_at and metadata.ended_at:
            duration_seconds = int((metadata.ended_at - metadata.started_at).total_seconds())

        next_byte_offset = capture.next_byte_offset
        is_complete = is_complete and not diagnostics
        session = Session(
            **published.model_dump(),
            id=session_id_value,
            source=self.source,
            source_path=absolute_path,
            duration_seconds=duration_seconds,
            message_count=len(messages),
            tool_count=len(tool_calls),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            is_complete=is_complete,
            file_mtime=file_mtime,
            file_size=file_size,
            messages=messages,
        )
        return ParseResult(
            session=session,
            next_byte_offset=next_byte_offset,
            diagnostics=tuple(diagnostics),
            captured_prefix_sha256=capture.captured_prefix_sha256,
            initial_prefix_sha256=capture.initial_prefix_sha256,
            source_dev=capture.source_dev,
            source_inode=capture.source_inode,
            captured_size=capture.captured_size,
            reached_end=capture.reached_end,
            committed_prefix_sha256=capture.committed_prefix_sha256,
            is_full_parse=is_full_parse,
            normalization_checkpoint=resume_checkpoint(
                capture,
                metadata=metadata,
                parser_revision=parser_revision(type(self)),
                resumable=_resumable(),
                diagnostics=diagnostics,
                message_idx_base=message_idx_base + len(messages),
                orphan_tool_call_idx_base=orphan_tool_call_idx_base,
            ),
            tail_facts=TailFacts(
                tool_results=tuple(tool_results),
                stop_markers=tuple(stop_markers),
            ),
        )


def _plain_message(
    *,
    role: Role,
    content: str,
    session_id: str,
    idx: int,
    timestamp: datetime | None,
) -> Message:
    return Message(
        id=make_message_id(session_id, idx),
        session_id=session_id,
        idx=idx,
        role=role,
        content=content,
        timestamp=timestamp,
    )


_BASH_EXECUTION_ID_PREFIX = "pi-bash-execution:"


def _parse_bash_execution(
    payload: dict[str, Any],
    *,
    entry_id: str | None,
    session_id: str,
    idx: int,
    timestamp: datetime | None,
) -> tuple[Message, list[ToolResult]]:
    command = _coerce_str(payload.get("command")) or ""
    output = payload.get("output")
    output_text = output if isinstance(output, str) else ""
    exit_code = payload.get("exitCode")
    is_error = payload.get("cancelled") is True or (type(exit_code) is int and exit_code != 0)
    message_id = make_message_id(session_id, idx)
    if entry_id is None:
        tool_use_id = f"{_BASH_EXECUTION_ID_PREFIX}message:{message_id}"
    else:
        # Imported entries can repeat IDs or contain Unicode surrogates.
        entry_digest = hashlib.sha256(entry_id.encode("utf-8", errors="surrogatepass")).hexdigest()
        tool_use_id = f"{_BASH_EXECUTION_ID_PREFIX}entry:{idx}:{entry_digest}"
    tool_call = build_tool_call("bash", {"command": command}, tool_use_id=tool_use_id)
    prefix = f"$ {command}" if command else ""
    content = "\n".join(part for part in (prefix, output_text) if part) or None
    message = Message(
        id=message_id,
        session_id=session_id,
        idx=idx,
        role=Role.SYSTEM,
        content=content,
        timestamp=timestamp,
        tool_calls=[tool_call],
    )
    return message, [
        ToolResult(
            tool_use_id=tool_use_id,
            result_summary=summarize_tool_result(output_text),
            is_error=is_error,
            completed_at=timestamp,
        )
    ]


def _provider_tool_use_id(tool_use_id: str) -> str:
    # The writer resolves both kinds of Pi tool call in the same session.
    if tool_use_id.startswith(_BASH_EXECUTION_ID_PREFIX):
        return f"{_BASH_EXECUTION_ID_PREFIX}provider:{tool_use_id}"
    return tool_use_id


def _parse_message(
    message_payload: dict[str, Any],
    session_id: str,
    idx: int,
    timestamp: datetime | None,
) -> tuple[Message, list[ToolResult]]:
    """Build the message and hand back the tool results its content answered."""
    role = _parse_role(message_payload.get("role"))
    blocks = extract_content_blocks(message_payload.get("content"))
    # A Pi Agent result is a whole message with role "toolResult" naming the
    # call it answers, not a block inside another message.
    answered_id = _coerce_str(message_payload.get("toolCallId"))
    if answered_id:
        blocks.tool_results.append(
            ToolResult(
                tool_use_id=answered_id,
                result_summary=summarize_tool_result(message_payload.get("content")),
                is_error=bool(message_payload.get("isError", False)),
            )
        )
    for tool_call in blocks.tool_calls:
        if tool_call.tool_use_id is not None:
            tool_call.tool_use_id = _provider_tool_use_id(tool_call.tool_use_id)
    for tool_result in blocks.tool_results:
        tool_result.tool_use_id = _provider_tool_use_id(tool_result.tool_use_id)
        tool_result.completed_at = timestamp
    message = Message(
        id=make_message_id(session_id, idx),
        session_id=session_id,
        idx=idx,
        role=role,
        content="\n".join(blocks.text) if blocks.text else None,
        thinking="\n".join(blocks.thinking) if blocks.thinking else None,
        timestamp=timestamp,
        has_thinking=bool(blocks.thinking),
        tool_calls=blocks.tool_calls,
    )
    return message, blocks.tool_results


# Pi Agent's end-of-turn stop reasons. `toolUse` (raw `tool_use`) is mid-turn:
# the assistant stopped to run a tool and owes another message. Censused on
# live sessions: toolUse is the working loop; `stop` is a finished reply;
# `aborted` / `error` close the turn without a reply.
_TURN_ENDING_STOP_REASONS = frozenset({"stop", "aborted", "error"})


def _record_pi_stop_marker(
    stop_markers: list[StopMarker], message_payload: dict[str, Any], message: Message
) -> None:
    """Record Pi's stopReason, or the protocol fallback when the field is absent."""
    if message.role is not Role.ASSISTANT:
        return
    reason = message_payload.get("stopReason")
    if isinstance(reason, str) and reason:
        stop_markers.append(
            StopMarker(
                idx=message.idx,
                reason=reason,
                ends_turn=reason in _TURN_ENDING_STOP_REASONS,
            )
        )
        return
    if message.tool_calls:
        stop_markers.append(StopMarker(idx=message.idx, reason="toolUse", ends_turn=False))
    elif message.content:
        stop_markers.append(StopMarker(idx=message.idx, reason="stop", ends_turn=True))


def _parse_role(value: Any) -> Role:
    normalized = _coerce_str(value) or "user"
    match normalized:
        case "assistant":
            return Role.ASSISTANT
        case "toolResult" | "system":
            return Role.SYSTEM
        case _:
            return Role.USER


def _accumulate_usage(
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None,
    usage: dict[str, Any],
) -> tuple[int | None, int | None, int | None]:
    """Fold one Pi `message.usage` object into session token totals (REQ-PARSE-029).

    Pi reports uncached `input`, `cacheRead`, and `cacheWrite` as separate
    counters, so billable input is their sum (the Claude/Kimi shape) and
    `cacheRead` is the cached subset. `reasoning` is already inside `output`.
    """
    input_tokens = accumulate_metric(input_tokens, usage.get("input"))
    input_tokens = accumulate_metric(input_tokens, usage.get("cacheRead"))
    input_tokens = accumulate_metric(input_tokens, usage.get("cacheWrite"))
    output_tokens = accumulate_metric(output_tokens, usage.get("output"))
    cached_input_tokens = accumulate_metric(cached_input_tokens, usage.get("cacheRead"))
    return input_tokens, output_tokens, cached_input_tokens


def _coerce_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _resumable() -> bool:
    return True
