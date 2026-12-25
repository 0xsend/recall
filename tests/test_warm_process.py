"""A dead warm server costs the call that was using it, and no other."""

from __future__ import annotations

import os
import signal
import sys
import time

import psutil
import pytest

from tests.warm_process import ServerDiedError, run_module

MODULE = "tests.test_warm_process"
TIMEOUT_SECONDS = 30


def main() -> None:
    """Run in a child, whose parent is the server."""
    if sys.argv[1:] == ["kill-server"]:
        os.kill(os.getppid(), signal.SIGKILL)
    print(os.getppid())


def _call(*arguments: str) -> int:
    result = run_module(MODULE, *arguments, env=dict(os.environ), timeout=TIMEOUT_SECONDS)
    assert result.returncode == 0, result.stderr
    return int(result.stdout)


def _kill_and_wait_until_dead(pid: int) -> None:
    os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
        assert time.monotonic() < deadline, f"process {pid} is still running"
        time.sleep(0.01)


def test_a_dead_server_fails_only_the_call_that_was_using_it() -> None:
    first = _call()
    assert _call() == first

    with pytest.raises(ServerDiedError, match=rf"{MODULE} .*SIGKILL"):
        _call("kill-server")
    second = _call()
    assert second != first

    _kill_and_wait_until_dead(second)
    assert _call() != second
