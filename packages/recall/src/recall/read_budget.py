"""Process-local responsive read deadlines; only durations cross the RPC wire.

This module stays dependency-free so the CLI can start its clock before
importing the command tree.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

MIN_RESPONSIVE_READ_MS = 1
RESPONSIVE_READ_MS = 2000
RESPONSIVE_READ_SECONDS = RESPONSIVE_READ_MS / 1000
RESPONSIVE_READ_METHODS = frozenset(
    {"recall.live", "recall.live_by_session", "recall.daemon_status"}
)
# Leave room for receiving, decoding, projecting and writing the response.
READ_OUTPUT_RESERVE_SECONDS = 0.1
CLI_READ_BUDGET: ContextVar[ReadBudget | None] = ContextVar("cli_read_budget", default=None)
SERVER_READ_BUDGET: ContextVar[ReadBudget | None] = ContextVar("server_read_budget", default=None)


def validate_remaining_read_ms(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not MIN_RESPONSIVE_READ_MS <= value <= RESPONSIVE_READ_MS
    ):
        raise ValueError(
            "remaining_read_ms must be an integer in "
            f"{MIN_RESPONSIVE_READ_MS}..{RESPONSIVE_READ_MS}"
        )
    return int(value)


@dataclass(frozen=True)
class ReadBudget:
    deadline: float

    @classmethod
    def start(cls, seconds: float = RESPONSIVE_READ_SECONDS) -> ReadBudget:
        return cls(time.monotonic() + seconds)

    def remaining(self, *, reserve: float = 0.0) -> float:
        return max(0.0, self.deadline - time.monotonic() - reserve)


@contextmanager
def cli_read_budget() -> Generator[None, None, None]:
    token = CLI_READ_BUDGET.set(ReadBudget.start())
    try:
        yield
    finally:
        CLI_READ_BUDGET.reset(token)
