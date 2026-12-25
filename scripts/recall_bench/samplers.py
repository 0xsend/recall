"""CPU, memory and I/O of one owned process, sampled with psutil on every platform.

A CPU-second does less work on a busy host: hardware threads share a core, and its
clock drops. `Yardstick` prices a fixed piece of work beside each sample, so CPU can
also be given as an amount of work that a neighbour's load changes far less.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass
from itertools import pairwise

import psutil


@dataclass(frozen=True)
class Sample:
    at: float
    cpu_seconds: float
    rss_bytes: int
    threads: int
    # Linux only: physical bytes and logical bytes (chars); None where psutil has none.
    io: dict[str, int] | None

    def to_json(self) -> dict[str, object]:
        return {
            "at": self.at,
            "cpu_seconds": self.cpu_seconds,
            "rss_bytes": self.rss_bytes,
            "threads": self.threads,
            "io": self.io if self.io is not None else "unavailable",
        }


def sample(process: psutil.Process) -> Sample:
    with process.oneshot():
        times = process.cpu_times()
        rss = process.memory_info().rss
        threads = process.num_threads()
        io = None
        if sys.platform == "linux":
            counters = process.io_counters()
            io = {
                "read_bytes": counters.read_bytes,
                "write_bytes": counters.write_bytes,
                "read_chars": counters.read_chars,
                "write_chars": counters.write_chars,
            }
    return Sample(time.monotonic(), times.user + times.system, rss, threads, io)


class Yardstick:
    """A fixed piece of parsing and sorting, about 5 ms of CPU on a current core."""

    def __init__(self) -> None:
        rng = random.Random("recall-bench-yardstick")
        rows = [{"id": rng.random(), "text": f"{rng.getrandbits(256):x}"} for _ in range(9000)]
        self._text = json.dumps(rows)

    def cpu_seconds(self) -> float:
        """What the work costs this thread now."""
        started = time.thread_time()
        sorted(row["text"] for row in json.loads(self._text))
        return time.thread_time() - started


def yardsticks(samples: list[Sample], costs: list[float]) -> float:
    """The process's CPU between samples, in units of the work priced beside each."""
    assert len(samples) == len(costs), "every sample has its own price"
    return sum(
        (after.cpu_seconds - before.cpu_seconds) / cost
        for (before, after), cost in zip(pairwise(samples), costs[1:], strict=True)
    )


def summarize(samples: list[Sample]) -> dict[str, object]:
    """Window totals; I/O deltas are reported as unavailable, never as zero, off Linux."""
    assert len(samples) >= 2, "a window needs a first and a last sample"
    first, last = samples[0], samples[-1]
    seconds = last.at - first.at
    cpu = last.cpu_seconds - first.cpu_seconds
    io: dict[str, int] | str = "unavailable"
    if first.io is not None and last.io is not None:
        io = {name: last.io[name] - first.io[name] for name in first.io}
    return {
        "samples": len(samples),
        "seconds": seconds,
        "cpu_seconds": cpu,
        "cpu_percent": 100 * cpu / seconds if seconds > 0 else None,
        "rss_bytes_max": max(item.rss_bytes for item in samples),
        "rss_bytes_mean": sum(item.rss_bytes for item in samples) / len(samples),
        "threads_max": max(item.threads for item in samples),
        "io": io,
    }


def host_load() -> dict[str, float]:
    one, five, fifteen = os.getloadavg()
    return {"load1": one, "load5": five, "load15": fifteen, "cpus": float(os.cpu_count() or 0)}
