"""The recall CLI in a child whose account and scheduler belong to the test."""

import functools
import os
import pathlib
import pwd
import shutil
import subprocess
import sys
from unittest.mock import patch

from recall.cli import compact as compact_cli
from recall.cli.app import app
from recall.services import daemon as daemon_svc
from recall.services import service_records


class _PatientSubprocess:
    """`subprocess` with every timeout replaced by the test's hang guard."""

    def __init__(self, hang_guard: float) -> None:
        self._hang_guard = hang_guard

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, *args, **kwargs):
        if "timeout" in kwargs:
            kwargs["timeout"] = self._hang_guard
        return subprocess.run(*args, **kwargs)


def _with_timeout(function, seconds: float):
    def wrapped(*args, **kwargs):
        return function(*args, **{**kwargs, "timeout": seconds})

    return wrapped


def _forbid_real_schedulers(event: str, args) -> None:
    if event != "subprocess.Popen":
        return
    executable = os.fsdecode(args[0])
    if pathlib.Path(executable).name in {"systemctl", "launchctl", "crontab"}:
        resolved = pathlib.Path(shutil.which(executable) or executable).resolve()
        expected = pathlib.Path(os.environ["FAKE_BIN"]).resolve()
        assert resolved.parent == expected, "real scheduler forbidden"


def isolate() -> None:
    """Point this process at the account, platform and schedulers in its environment."""
    hang_guard = float(os.environ["FAKE_HANG_GUARD"])
    service_records.query = functools.partial(service_records.query, timeout_seconds=hang_guard)
    if sys.argv[1:2] == ["compact"]:
        patch.object(daemon_svc, "subprocess", _PatientSubprocess(hang_guard)).start()
        compact_cli._stop_service = _with_timeout(compact_cli._stop_service, hang_guard)
        compact_cli._start_service = _with_timeout(compact_cli._start_service, hang_guard)
    sys.addaudithook(_forbid_real_schedulers)
    fields = list(pwd.getpwuid(os.getuid()))
    fields[5] = os.environ["FAKE_ACCOUNT"]
    account = pwd.struct_passwd(fields)
    patch.object(pwd, "getpwuid", lambda uid: account).start()
    # Set after the imports: native libraries still belong to the host.
    patch.object(sys, "platform", os.environ["FAKE_PLATFORM"]).start()


def main() -> None:
    isolate()
    app()


if __name__ == "__main__":
    main()
