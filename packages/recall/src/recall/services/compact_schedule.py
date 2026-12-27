"""When the next automatic compaction check is due."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

# Whatever interrupted a check (a failed write, a client that left, storage
# maintenance) is usually over within minutes. Even at 45 GB, where one check
# is projected to cost 3 CPU-seconds, a retry this soon stays near 1% of a core.
_FIRST_RETRY_SECONDS = 300.0


@dataclass
class CompactCheck:
    """One claimed check. It counts as unfinished until `decided` is set."""

    decided: bool = False


class CompactCheckSchedule:
    """Only a check that reached a decision starts a new interval.

    Any other check stays due. It is retried after five minutes, then after
    twice as long for each further unfinished check in a row, up to the
    interval. All methods run on the event loop.
    """

    def __init__(
        self, interval_seconds: float, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._interval_seconds = interval_seconds
        self._clock = clock
        self._due_at: float | None = None
        self._unfinished = 0
        self._running: CompactCheck | None = None
        self.changed = asyncio.Event()

    def begin(self) -> CompactCheck | None:
        """Claim the check if it is due and no other caller is running it."""
        if self._running is not None:
            return None
        if self._due_at is not None and self._clock() < self._due_at:
            return None
        self._running = CompactCheck()
        return self._running

    def finish(self, check: CompactCheck) -> float:
        """Release the claim and return the seconds until the next check."""
        assert self._running is check, "only the running check can finish"
        self._running = None
        if check.decided:
            self._unfinished = 0
            delay = self._interval_seconds
        else:
            delay = min(_FIRST_RETRY_SECONDS * 2**self._unfinished, self._interval_seconds)
            if delay < self._interval_seconds:
                self._unfinished += 1
        self._due_at = self._clock() + delay
        self.changed.set()
        return delay

    def monitor_delay(self) -> float | None:
        """Seconds the monitor waits; None while a check runs and will set `changed`."""
        if self._running is not None:
            return None
        if self._due_at is None:
            # Startup has just measured the ratio.
            return self._interval_seconds
        return max(0.0, self._due_at - self._clock())
