"""Types shared by semantic repair and the daemon status contract."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, NamedTuple, TypedDict


class RepairKind(StrEnum):
    MESSAGE = "message"
    TOOL_CALL = "tool_call"


class RepairKey(NamedTuple):
    kind: RepairKind
    id: str

    @classmethod
    def parse(cls, token: str) -> RepairKey:
        kind, _, identifier = token.partition(":")
        if not identifier or kind not in RepairKind:
            raise ValueError("expected a message:<id> or tool_call:<id> continuation")
        return cls(RepairKind(kind), identifier)

    def token(self) -> str:
        return f"{self.kind}:{self.id}"


class ExcludedItem(TypedDict):
    kind: RepairKind
    id: str
    session_id: str
    reason: str


class SemanticRepairStatus(TypedDict):
    state: Literal["complete", "auditing", "repairing", "disabled"]
    queued: int
    excluded: int
    excluded_items: list[ExcludedItem]
    excluded_next: str | None
    audited_sessions: int | None
    total_sessions: int
