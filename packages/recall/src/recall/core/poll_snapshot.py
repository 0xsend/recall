"""Plain values carrying poll snapshot admission and provenance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recall.core.config import AppConfig
    from recall.core.poll_reads import PollRead


@dataclass
class PollSnapshotSelected(Exception):
    """Pre-submission admission bound to the discovered service and database scope."""

    config: AppConfig
    request: PollRead
    service_name: str


@dataclass(frozen=True)
class PollSnapshot:
    data: Any
    last_successful_at: datetime | None
    coverage: dict[str, Any] | None
