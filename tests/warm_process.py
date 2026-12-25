"""Run a test child module many times without importing the product each time.

`run_module("tests.repair_process", ...)` stands for
`subprocess.run([sys.executable, "-m", "tests.repair_process", ...])`. The first call
starts one server that imports the module; every call then forks a new process from it.
A child has its own PID, memory and file descriptors, dies by real signals, and leaves
through normal interpreter shutdown. The server never calls the module, so no child sees
state from another. A server that dies fails the call that was using it, which is never
repeated; the next call starts another server.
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
from contextlib import suppress
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import NamedTuple

_START_TIMEOUT_SECONDS = 60
_EXIT_TIMEOUT_SECONDS = 10


class _Request(NamedTuple):
    arguments: tuple[str, ...]
    environment: dict[str, str]
    directory: str
    stdout: str
    stderr: str


class ServerDiedError(RuntimeError):
    """The server died while a call was using it; the call's child may have done some work."""


def run_module(
    module: str, *arguments: str, env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run `module.main()` in its own process and capture its output as text."""
    command = [sys.executable, "-m", module, *arguments]
    # A server is shared again only after its last reply was read, so no call can read
    # what an interrupted one left behind.
    server = _idle_servers.pop(module, None)
    if server is None or not server.is_alive():
        server = _Server(module)
    with tempfile.TemporaryDirectory(prefix="warm-") as directory:
        stdout, stderr = Path(directory, "stdout"), Path(directory, "stderr")
        request = _Request(arguments, env, os.getcwd(), str(stdout), str(stderr))
        returncode, timed_out = server.run(request, timeout)
        _idle_servers[module] = server
        output, errors = stdout.read_text(), stderr.read_text()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output, errors)
    return subprocess.CompletedProcess(command, returncode, output, errors)


class _Server:
    """The parent's end of a module's server, which exits when the connection closes."""

    def __init__(self, module: str) -> None:
        self._module = module
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - lives as long as the server
        self._connection, theirs = Pipe()
        with theirs:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "tests.warm_process", module, str(theirs.fileno())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
                pass_fds=[theirs.fileno()],
            )
        if not self._connection.poll(_START_TIMEOUT_SECONDS):
            raise TimeoutError(f"{module} was not imported within {_START_TIMEOUT_SECONDS} seconds")
        try:
            self._connection.recv()
        except (EOFError, OSError) as error:
            raise self._death() from error

    def is_alive(self) -> bool:
        return self._process.poll() is None

    def run(self, request: _Request, timeout: float) -> tuple[int, bool]:
        """Return the child's exit code and whether it was killed for running too long."""
        child: int | None = None
        try:
            self._connection.send(request)
            child = self._connection.recv()
            timed_out = not self._connection.poll(timeout)
            if timed_out:
                _kill(child)
            return self._connection.recv(), timed_out
        except (EOFError, OSError) as error:
            if child is not None:
                _kill(child)
            raise self._death() from error

    def _death(self) -> ServerDiedError:
        returncode = self._process.wait(_EXIT_TIMEOUT_SECONDS)
        how = (
            f"was killed by {signal.Signals(-returncode).name}"
            if returncode < 0
            else f"exited with code {returncode}"
        )
        self._stderr.seek(0)
        errors = self._stderr.read().decode(errors="replace")
        return ServerDiedError(f"the warm server of {self._module} {how}\n{errors}".rstrip())


_idle_servers: dict[str, _Server] = {}


def _kill(child: int) -> None:
    # The child may have exited, and been reaped, just before this.
    with suppress(ProcessLookupError):
        os.kill(child, signal.SIGKILL)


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
