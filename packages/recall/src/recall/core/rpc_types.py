"""Shared JSON-RPC 2.0 types and error codes used by both client and server."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from enum import Enum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeGuard

if TYPE_CHECKING:
    from pydantic import BaseModel

    from recall.core.config import AppConfig
    from recall.core.host_text import HostMessage

# JSON-RPC 2.0 standard error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# Application error codes
APP_LOCKED = -32000
APP_CONFIRMATION_REQUIRED = -32001
APP_NOT_FOUND = -32002


# Python updates traceback, cause and context while exceptions cross owned scopes.
@dataclass
class RpcError(Exception):
    code: int
    message: str
    data: Any = None
    host_message: HostMessage | None = None

    # A dataclass exception never populates `BaseException.args`, so the
    # inherited `__str__` renders as "". A caller that logs or records `str(err)`
    # would report the failure with no reason at all (REQ-RESIL-026).
    def __str__(self) -> str:
        return self.message


@dataclass
class RpcConnectionError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass
class RpcAdmissionBusyError(Exception):
    """The endpoint refused admission before any request was sent."""

    message: str = "daemon busy: socket admission temporarily unavailable; retry this command"

    def __str__(self) -> str:
        return self.message


@dataclass
class RpcCallError(Exception):
    code: int
    message: str
    data: Any = None
    host_message: HostMessage | None = None

    def __str__(self) -> str:
        return self.message


class SearchPhase(StrEnum):
    RESOLVE_MODE = "resolve_mode"
    QUERY_EMBEDDING = "query_embedding"
    ENRICHMENT_WAIT = "enrichment_wait"
    SCAN_ADMISSION = "scan_admission"
    READ_QUEUE = "read_queue"
    SCAN = "scan"
    RECOVERY = "recovery"


class KeywordIndexLockedDetails(TypedDict):
    kind: Literal["keyword_index_locked"]
    retryable: Literal[True]


class SearchWaiting(TypedDict):
    request_id: object
    attempt: int
    state: Literal["waiting"]
    waiting_for: Literal["embedding_drain"]
    elapsed_ms: int
    preference_limit_ms: int


class SearchReleased(TypedDict):
    request_id: object
    attempt: int
    state: Literal["released"]
    waiting_for: None
    elapsed_ms: int
    wait_ms: int
    reason: Literal["drain_idle", "preference_elapsed"]


def config_fingerprint(config: AppConfig) -> str:
    """Hash of embedding config fields relevant to model staleness (REQ-RPC-010)."""
    context = config.embedding.context
    # base_url participates because routing through a different endpoint (e.g. LiteLLM
    # in front of a local Llama vs. Anthropic-direct Haiku) produces different prefixes;
    # api_key participates for the same reason: against the same base_url, a different
    # key can land on a different LiteLLM tenant/model_group, so prefixes diverge.
    # instruction_prefix changes the generation directly (e.g. '/no_think' suppresses
    # Qwen3's reasoning preamble), so it participates too.
    # reasoning_effort changes the llm-codex backend's invocation and the model's
    # output behavior (low vs. high produce different prefixes); executable
    # participates because pointing the backend at a different codex binary can mean
    # a different CLI version with a different bundled system prompt — same model
    # name, different generated text. Both are stored as plain strings.
    # timeout does not affect output content so it stays out of the fingerprint.
    # Note: api_key is hashed (sha256-truncated), never persisted as plaintext here.
    key = (
        f"{config.embedding.backend}:{config.embedding.model}:"
        f"{config.embedding.dimensions}:{context.mode}:"
        f"{context.fallback}:{context.model}:{context.max_tokens}:"
        f"{context.batch_size}:{context.min_chars}:{context.base_url or ''}:"
        f"{context.api_key or ''}:{context.instruction_prefix or ''}:"
        f"{context.reasoning_effort or ''}:{context.executable}"
    )
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def is_pydantic_model(value: object) -> TypeGuard[BaseModel]:
    """An actual model already has Pydantic loaded in this process."""
    base_model = getattr(sys.modules.get("pydantic"), "BaseModel", None)
    return isinstance(base_model, type) and isinstance(value, base_model)


def serialize_rpc_value(value: Any) -> Any:
    """Serialize a Python value for JSON-RPC transport."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        from recall.core.time import format_utc_iso

        return format_utc_iso(value)
    if isinstance(value, Enum):
        return value.value
    if is_pydantic_model(value):
        return serialize_rpc_value(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return {str(k): serialize_rpc_value(v) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return serialize_rpc_value(asdict(value))
    if isinstance(value, (list, tuple, set)):
        return [serialize_rpc_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)
