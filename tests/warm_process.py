"""Run a test child module many times without importing the product each time.

`run_module("tests.repair_process", ...)` stands for
`subprocess.run([sys.executable, "-m", "tests.repair_process", ...])`. The first call
starts one server that imports the module; every call then forks a new process from it.
A child has its own PID, memory and file descriptors, dies by real signals, and leaves
through normal interpreter shutdown. The server never calls the module, so no child sees
state from another.
"""

from __future__ import annotations

import gc
import importlib
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from functools import cache
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import NamedTuple

_START_TIMEOUT_SECONDS = 60


class _Request(NamedTuple):
    arguments: tuple[str, ...]
    environment: dict[str, str]
    directory: str
    stdout: str
    stderr: str


def run_module(
    module: str, *arguments: str, env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run `module.main()` in its own process and capture its output as text."""
    command = [sys.executable, "-m", module, *arguments]
    with tempfile.TemporaryDirectory(prefix="warm-") as directory:
        stdout, stderr = Path(directory, "stdout"), Path(directory, "stderr")
        server = _server(module)
        server.send(_Request(arguments, env, os.getcwd(), str(stdout), str(stderr)))
        child = server.recv()
        timed_out = not server.poll(timeout)
        if timed_out:
            os.kill(child, signal.SIGKILL)
        returncode = server.recv()
        output, errors = stdout.read_text(), stderr.read_text()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output, errors)
    return subprocess.CompletedProcess(command, returncode, output, errors)


@cache
def _server(module: str) -> Connection:
    """Start the module's server; it exits when this process closes the connection."""
    ours, theirs = Pipe()
    with theirs:
        subprocess.Popen(
            [sys.executable, "-m", "tests.warm_process", module, str(theirs.fileno())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            pass_fds=[theirs.fileno()],
        )
    if not ours.poll(_START_TIMEOUT_SECONDS):
        raise TimeoutError(f"{module} was not imported within {_START_TIMEOUT_SECONDS} seconds")
    ours.recv()
    return ours


def _wait_for_request(connection: Connection) -> _Request | None:
    """Serve until the client leaves; return a request only in the child forked for it."""
    # A fork copies only the calling thread, so another one could leave a lock held forever.
    assert threading.active_count() == 1, threading.enumerate()
    connection.send("ready")
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return None
        child = os.fork()
        if child == 0:
            connection.close()
            return request
        connection.send(child)
        _, status = os.waitpid(child, 0)
        connection.send(os.waitstatus_to_exitcode(status))


def _become(request: _Request, script: str) -> None:
    for path, descriptor in ((request.stdout, 1), (request.stderr, 2)):
        opened = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.dup2(opened, descriptor)
        os.close(opened)
    os.chdir(request.directory)
    os.environ.clear()
    os.environ.update(request.environment)
    time.tzset()
    sys.argv[:] = [script, *request.arguments]


def main() -> None:
    name, descriptor = sys.argv[1:]
    module = importlib.import_module(name)
    # Keep the imported modules out of each child's garbage collections, the exit ones included.
    gc.collect()
    gc.freeze()
    request = _wait_for_request(Connection(int(descriptor)))
    if request is not None:
        assert module.__file__ is not None
        _become(request, module.__file__)
        module.main()


if __name__ == "__main__":
    main()
