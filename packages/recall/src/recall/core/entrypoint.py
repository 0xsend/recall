"""Start recall again as a detached process, from the build that is running."""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO

from recall.core.config import create_private_dir
from recall.core.socket_path import validate_socket_path

logger = logging.getLogger("recall.entrypoint")

_STARTUP_OUTCOME_FD = "_RECALL_STARTUP_OUTCOME_FD"
_STARTUP_DIAGNOSTIC_BYTES = 8192


class EntrypointSource(StrEnum):
    ARGV0 = "sys.argv[0]"
    INTERPRETER = "beside sys.executable"
    PATH = "PATH"


class DetachedStartError(Exception):
    """The entrypoint could not be executed."""


@dataclass(frozen=True)
class RecallEntrypoint:
    path: Path
    source: EntrypointSource


@dataclass(frozen=True)
class DetachedProcess:
    process: subprocess.Popen[bytes]
    command: str
    log_dir: Path

    @property
    def stderr_log(self) -> Path:
        return self.log_dir / "daemon.err.log"


@dataclass(frozen=True)
class StartupOutcome:
    """A private startup receipt shared by the launcher and its own child."""

    stream: BinaryIO

    def refusal(self) -> str | None:
        record = os.pread(self.stream.fileno(), _STARTUP_DIAGNOSTIC_BYTES + 1, 0)
        if not record.endswith(b"\0"):
            return None
        message = record[:-1].decode(errors="replace")
        return message or None

    def refuse(self, message: str) -> None:
        record = message.replace("\0", "").encode()
        if len(record) > _STARTUP_DIAGNOSTIC_BYTES:
            half = _STARTUP_DIAGNOSTIC_BYTES // 2 - 3
            record = record[:half] + b" ... " + record[-half:]
        try:
            os.pwrite(self.stream.fileno(), record + b"\0", 0)
        except OSError:
            # Stderr remains the foreground diagnostic if the receipt cannot be written.
            logger.warning("could not report startup outcome to the launcher", exc_info=True)

    def close(self) -> None:
        self.stream.close()


def take_startup_outcome() -> StartupOutcome | None:
    inherited = os.environ.pop(_STARTUP_OUTCOME_FD, None)
    if inherited is None:
        return None
    try:
        fd = int(inherited)
        if fd <= 2:
            return None
        os.set_inheritable(fd, False)
        return StartupOutcome(os.fdopen(fd, "r+b"))
    except (OSError, ValueError):
        logger.warning("startup outcome descriptor is unavailable")
        return None


@contextmanager
def capture_startup_outcome(data_dir: Path, *, inherit: bool = False) -> Generator[StartupOutcome]:
    outcome = take_startup_outcome() if inherit else None
    if outcome is not None:
        with outcome.stream:
            yield outcome
        return
    validate_socket_path(data_dir / "recall.sock")
    create_private_dir(data_dir)
    with tempfile.TemporaryFile(dir=data_dir) as stream:
        yield StartupOutcome(stream)


def running_recall_entrypoint() -> RecallEntrypoint:
    """The `recall` executable of the running build.

    A process recall starts of itself must run the same build: the first
    `recall` on PATH may be another install, which would then open this
    process's data dir with a different version. PATH is consulted only when
    the running build has no `recall` entrypoint on disk.
    """
    argv0 = Path(sys.argv[0]).expanduser()
    if argv0.name == "recall" and _is_executable_file(argv0):
        # Absolute, not resolved: a symlink named `recall` is what was invoked.
        return RecallEntrypoint(path=argv0.absolute(), source=EntrypointSource.ARGV0)
    if sys.executable:
        sibling = Path(sys.executable).with_name("recall")
        if _is_executable_file(sibling):
            return RecallEntrypoint(path=sibling, source=EntrypointSource.INTERPRETER)
    on_path = shutil.which("recall")
    if on_path is not None:
        return RecallEntrypoint(path=Path(on_path), source=EntrypointSource.PATH)
    raise RuntimeError("could not resolve the running recall CLI entrypoint")


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def spawn_detached_recall(
    data_dir: Path, args: Sequence[str], *, outcome: StartupOutcome | None = None
) -> DetachedProcess:
    """Run `recall <args>` from the running build in its own session.

    Output goes to `<data_dir>/logs/daemon.log` and `daemon.err.log`
    (REQ-RPC-016). The command and where its executable came from are logged
    and written to `daemon.log` first, so a daemon that never appears can be
    traced to the binary that was started.
    """
    validate_socket_path(data_dir / "recall.sock")
    entrypoint = running_recall_entrypoint()
    command = [str(entrypoint.path), *args]
    create_private_dir(data_dir)
    log_dir = data_dir / "logs"
    create_private_dir(log_dir)
    started = f"starting {shlex.join(command)} (entrypoint from {entrypoint.source})"
    logger.info("%s", started)
    env = None
    pass_fds: tuple[int, ...] = ()
    if outcome is not None:
        fd = outcome.stream.fileno()
        env = {**os.environ, _STARTUP_OUTCOME_FD: str(fd)}
        pass_fds = (fd,)
    with (
        open(log_dir / "daemon.log", "a") as stdout_f,
        open(log_dir / "daemon.err.log", "a") as stderr_f,
    ):
        stdout_f.write(f"recall: {started}\n")
        stdout_f.flush()
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stdout_f,
                stderr=stderr_f,
                start_new_session=True,
                env=env,
                pass_fds=pass_fds,
            )
        except OSError as err:
            # A missing shebang interpreter surfaces as ENOENT naming the script.
            raise DetachedStartError(f"could not run `{shlex.join(command)}`: {err}") from err
    return DetachedProcess(process=process, command=shlex.join(command), log_dir=log_dir)
