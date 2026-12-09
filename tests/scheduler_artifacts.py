"""Query scheduler artifacts in the test account without a host manager."""

from __future__ import annotations

import plistlib
import shlex
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

LifecycleQuery = Callable[[list[str]], CompletedProcess[str] | None]


def query_artifacts(
    args: list[str], lifecycle: LifecycleQuery | None = None
) -> CompletedProcess[str]:
    home = Path.home()

    def result(stdout: str = "", returncode: int = 0, stderr: str = "") -> CompletedProcess[str]:
        return CompletedProcess(args, returncode, stdout, stderr)

    if args == ["systemctl", "--user", "show-environment"]:
        return result(f"HOME={shlex.quote(str(home))}\n")
    if args[:3] == ["systemctl", "--user", "show"]:
        if any(arg in {"--property=Result,ExecMainStatus", "--property=Result"} for arg in args):
            answer = lifecycle(args) if lifecycle is not None else None
            return answer if answer is not None else result("Result=success\nExecMainStatus=0\n")
        unit = args[3]
        path = home / ".config/systemd/user" / unit
        if not path.exists():
            return result("LoadState=not-found\n")
        if unit.endswith("timer"):
            return result(
                f"LoadState=loaded\nFragmentPath={path}\nTriggers=recall-daemon.service\nNeedDaemonReload=no\n"
            )
        environment: dict[str, str] = {}
        environment_files: list[str] = []
        kind = "oneshot"
        command = "/fixture/recall daemon --once"
        for file in [path, *sorted(path.with_name(path.name + ".d").glob("*.conf"))]:
            for line in file.read_text().splitlines():
                key, _, value = line.partition("=")
                if key == "Environment":
                    if not value:
                        environment.clear()
                    else:
                        for word in shlex.split(value):
                            key, setting = word.split("=", 1)
                            environment[key] = setting
                elif key == "EnvironmentFile":
                    optional = "yes" if value.startswith("-") else "no"
                    environment_files.append(f"{value.lstrip('-')} (ignore_errors={optional})")
                elif key == "Type":
                    kind = value
                elif key == "ExecStart":
                    command = value
        values = {
            "LoadState": "loaded",
            "FragmentPath": str(path),
            "Environment": shlex.join([f"{k}={v}" for k, v in environment.items()]),
            "UnsetEnvironment": "",
            "PassEnvironment": "",
            "User": "",
            "Type": kind,
            "WorkingDirectory": str(Path.cwd()),
            "ExecStart": f"{{ argv[]={command} ; }}",
            "MainPID": "0",
            "ExecMainStartTimestampMonotonic": "0",
            "PIDFile": "",
            "NotifyAccess": "none",
            "ActiveState": "inactive",
            "Job": "",
            "NeedDaemonReload": "no",
        }
        lines = [f"{k}={v}" for k, v in values.items()]
        lines += [f"EnvironmentFiles={entry}" for entry in environment_files]
        return result("\n".join(lines) + "\n")
    if args[:3] == ["systemctl", "--user", "is-active"]:
        answer = lifecycle(args) if lifecycle is not None else None
        return answer if answer is not None else result("inactive\n", 3)
    if args[:2] == ["launchctl", "print"]:
        if args[2].count("/") == 1:
            return result(f"{args[2]} = {{\n environment = {{\n HOME => {home}\n }}\n}}\n")
        label = args[2].rsplit("/", 1)[1]
        path = home / "Library/LaunchAgents" / f"{label}.plist"
        answer = lifecycle(args) if lifecycle is not None else None
        if answer is not None and answer.returncode not in {0, 113, 3, 1}:
            return answer
        if (answer is not None and answer.returncode != 0) or (
            not path.exists() and (answer is None or not answer.stdout.strip())
        ):
            return result("", 113, f'Could not find service "{label}" in domain for user gui')
        value: dict[str, Any] = {}
        if path.exists():
            try:
                value = plistlib.loads(path.read_bytes()) or {}
            except (ValueError, plistlib.InvalidFileException):
                # A loaded job may retain a valid record after its file was edited.
                value = {}
        argv = value.get(
            "ProgramArguments",
            ["/fixture/recall", "daemon"] + ([] if value.get("KeepAlive") else ["--once"]),
        )
        env = value.get("EnvironmentVariables", {})
        lines = [
            f"{args[2]} = {{",
            f" path = {path}",
            " arguments = {",
            *map(str, argv),
            " }",
            " environment = {",
        ]
        lines.extend(f" {key} => {value}" for key, value in env.items())
        lines.extend([" }", f" working directory = {Path.cwd()}"])
        if value.get("KeepAlive"):
            lines.append(" properties = keepalive")
        else:
            lines.append(f" run interval = {value.get('StartInterval', 300)} seconds")
        if answer is not None:
            lines.extend(
                line for line in answer.stdout.splitlines() if line.strip().startswith("pid = ")
            )
        lines.append("}")
        return result("\n".join(lines))
    if args[:2] == ["launchctl", "list"] or args[0] == "ps":
        answer = lifecycle(args) if lifecycle is not None else None
        return answer if answer is not None else result()
    if args == ["crontab", "-l"]:
        answer = lifecycle(args) if lifecycle is not None else None
        return answer if answer is not None else result("", 1, "no crontab for test-account")
    raise AssertionError(f"unexpected manager query: {args}")
