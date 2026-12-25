"""Scheduler-owned identity and mutation authority for per-user daemon services."""

from __future__ import annotations

import os
import plistlib
import pwd
import re
import selectors
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from xml.parsers.expat import ExpatError

from recall.core.config import StoragePaths, _resolve_storage_path, default_data_dir_for
from recall.core.types import DaemonMode, SchedulerKind
from recall.services.service_environment import (
    IdentityKey,
    parse_environment_file_entry,
    read_environment_file,
    read_process_identity,
)

LAUNCHD_LABEL = "it.send.recall.daemon"
LEGACY_LAUNCHD_LABEL = "xyz.metalrodeo.recall.daemon"
CRON_BEGIN_MARKER = "# BEGIN recall daemon"
CRON_END_MARKER = "# END recall daemon"
RECORD_BYTES_MAX = 1024 * 1024
QUERY_TIMEOUT_SECONDS = 5


class UnitSetting(StrEnum):
    """Where a systemd service's identity key got its value, other than a file."""

    MANAGER = "manager"
    ENVIRONMENT = "Environment="
    UNSET_ENVIRONMENT = "UnsetEnvironment="


# A key's final source: the EnvironmentFile that set it, or a unit setting.
IdentitySource = Path | UnitSetting


class ServiceLookupError(RuntimeError):
    """The manager did not establish either identity or absence."""

    def __init__(self, scheduler: SchedulerKind, reason: str) -> None:
        self.scheduler = scheduler
        super().__init__(reason)


class NextStartIdentityError(ServiceLookupError):
    """Systemd answered, but a unit setting leaves its next start unproved."""


@dataclass(frozen=True)
class SystemdActivity:
    active_state: str
    main_pid: int
    job: str

    @property
    def inactive(self) -> bool:
        return self.active_state == "inactive" and self.main_pid == 0 and not self.job


@dataclass(frozen=True)
class Service:
    scheduler: SchedulerKind
    storage: StoragePaths
    name: str
    path: Path | None
    command: str | None
    mode: DaemonMode | None
    loaded: bool = False
    pid: int | None = None
    # The effective next-start values of the identity keys (systemd only).
    identity_environment: tuple[tuple[IdentityKey, str], ...] = ()
    # The EnvironmentFile that supplied the data dir, when one did.
    data_dir_source: Path | None = None
    # The final source of each identity key systemd sets or unsets (systemd only).
    identity_sources: tuple[tuple[IdentityKey, IdentitySource], ...] = ()
    activity: SystemdActivity | None = None
    running_storage: StoragePaths | None = None

    @property
    def data_dir(self) -> Path:
        return self.storage.data_dir

    @property
    def storage_drift(self) -> str | None:
        if self.running_storage is None:
            return None
        return _running_drift(self.running_storage, self.storage)


@dataclass(frozen=True)
class SchedulerRecord:
    scheduler: SchedulerKind
    services: tuple[Service, ...]
    paths: tuple[Path, ...]
    timer: bool = False
    crontab: str | None = None
    environment: tuple[tuple[str, str], ...] = ()
    needs_reload: bool = False

    @property
    def service(self) -> Service | None:
        return next(
            (service for service in self.services if service.loaded),
            self.services[0] if self.services else None,
        )


@dataclass(frozen=True)
class RunningSystemdObservation:
    """A verified process without authority over the installed unit."""

    service: Service
    paths: tuple[Path, ...]
    timer: bool
    refusal: NextStartIdentityError
    drift: str | None

    @property
    def scheduler(self) -> SchedulerKind:
        return SchedulerKind.SYSTEMD

    @property
    def services(self) -> tuple[Service, ...]:
        return (self.service,)


@dataclass(frozen=True)
class ArtifactSnapshot:
    path: Path
    content: bytes | None


@dataclass(frozen=True)
class ServiceCapability:
    """A record checked against the selected storage paths, carried through recovery."""

    record: SchedulerRecord
    storage: StoragePaths

    def snapshot_artifacts(self) -> tuple[ArtifactSnapshot, ...]:
        if self.record.needs_reload:
            raise RuntimeError(
                "cannot replace service artifacts: the manager requires daemon-reload"
            )
        try:
            snapshots = tuple(ArtifactSnapshot(path, _read(path)) for path in self.record.paths)
            if self.record.scheduler == SchedulerKind.LAUNCHD:
                for label, snapshot in zip(
                    (LAUNCHD_LABEL, LEGACY_LAUNCHD_LABEL), snapshots, strict=True
                ):
                    if snapshot.content is None:
                        if any(
                            service.name == label and service.loaded
                            for service in self.record.services
                        ):
                            raise ValueError(
                                f"loaded job has no recoverable plist: {snapshot.path}"
                            )
                    else:
                        service = _parse_plist_service(
                            snapshot.content, snapshot.path, label, dict(self.record.environment)
                        )
                        differences = service.storage.differences(self.storage)
                        if differences:
                            paths = ", ".join(
                                f"{key}={actual} (selected {selected})"
                                for key, actual, selected in differences
                            )
                            if service.storage.data_dir != self.storage.data_dir:
                                raise ValueError(
                                    f"plist {snapshot.path} runs another data dir: {paths}"
                                )
                            raise ValueError(
                                f"plist {snapshot.path} uses different storage: {paths}"
                            )
            return snapshots
        except (
            OSError,
            ValueError,
            plistlib.InvalidFileException,
            ExpatError,
            RecursionError,
        ) as err:
            raise RuntimeError(f"cannot validate scheduler artifacts: {err}") from err


Query = Callable[[list[str]], subprocess.CompletedProcess[str]]


def query(
    args: list[str], *, timeout_seconds: float = QUERY_TIMEOUT_SECONDS
) -> subprocess.CompletedProcess[str]:
    """Capture bounded scheduler output, terminating and reaping on every failure."""
    # The daemon polls the scheduler, and on macOS `fork` costs CPU in proportion
    # to its resident memory. Python uses `posix_spawn`, which does not, only for
    # a resolved path and with `close_fds=False`. Python opens every descriptor
    # close-on-exec, and so do DuckDB and SQLite.
    with subprocess.Popen(
        args,
        executable=shutil.which(args[0]),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=False,
    ) as child:
        assert child.stdout is not None and child.stderr is not None
        output = {child.stdout.fileno(): bytearray(), child.stderr.fileno(): bytearray()}
        deadline = time.monotonic() + timeout_seconds
        try:
            with selectors.DefaultSelector() as selector:
                for pipe in output:
                    selector.register(pipe, selectors.EVENT_READ)
                size = 0
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("scheduler query timed out")
                    for key, _ in selector.select(remaining):
                        pipe = key.fd
                        assert pipe in output
                        block = os.read(pipe, min(65536, RECORD_BYTES_MAX + 1 - size))
                        if not block:
                            selector.unregister(pipe)
                        else:
                            size += len(block)
                            if size > RECORD_BYTES_MAX:
                                raise ValueError("scheduler output exceeds 1 MiB")
                            output[pipe].extend(block)
            child.wait(timeout=max(0.001, deadline - time.monotonic()))
            return subprocess.CompletedProcess(
                args,
                child.returncode,
                output[child.stdout.fileno()].decode("utf-8"),
                output[child.stderr.fileno()].decode("utf-8"),
            )
        except BaseException:
            # This child belongs to this query; no process-table selection is used.
            if child.poll() is None:
                child.kill()
            child.wait()
            raise


def _ask(scheduler: SchedulerKind, args: list[str], run: Query) -> subprocess.CompletedProcess[str]:
    try:
        result = run(args)
    except (OSError, ValueError, TimeoutError, subprocess.TimeoutExpired) as err:
        raise ServiceLookupError(scheduler, str(err)) from err
    if len(result.stdout.encode()) + len(result.stderr.encode()) > RECORD_BYTES_MAX:
        raise ServiceLookupError(scheduler, "scheduler output exceeds 1 MiB")
    return result


def _failed(
    scheduler: SchedulerKind, result: subprocess.CompletedProcess[str]
) -> ServiceLookupError:
    return ServiceLookupError(scheduler, result.stderr.strip() or "unreadable scheduler record")


def account_home() -> Path:
    path = Path(pwd.getpwuid(os.getuid()).pw_dir)
    if not path.is_absolute():
        raise ValueError("OS account home is not absolute")
    return path


def _scheduler_data_dir(environment: dict[str, str]) -> Path:
    if "RECALL_DATA_DIR" in environment:
        return Path(environment["RECALL_DATA_DIR"])
    home = environment.get("HOME")
    if not home or not Path(home).is_absolute():
        raise ValueError("effective scheduler HOME is unavailable")
    return default_data_dir_for(Path(home))


def _storage_paths(
    environment: dict[str, str], cwd: Path | None, *, for_read: bool = False
) -> StoragePaths:
    data_dir = _scheduler_data_dir(environment)
    # Tilde is an ordinary character in scheduler environment values.
    # Read admission only measures the socket's data directory.
    if not for_read:
        return StoragePaths.from_environment(data_dir, environment).resolved(cwd)
    if not data_dir.is_absolute():
        if cwd is None:
            raise ValueError("no usable working directory for the relative data dir")
        data_dir = cwd / data_dir
    return StoragePaths.from_environment(data_dir.resolve(), {})


def _scheduler_words(text: str) -> list[str]:
    """Read systemctl's shell quoting and C-escaped control bytes without expansion."""
    words: list[str] = []
    word = bytearray()
    quote: str | None = None
    started = False
    index = 0
    controls = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11}
    while index < len(text):
        character = text[index]
        index += 1
        if quote is None and character.isspace():
            if started:
                words.append(word.decode("utf-8"))
                word.clear()
                started = False
            continue
        started = True
        if character in {"'", '"'}:
            if quote is None:
                quote = character
                continue
            if quote == character:
                quote = None
                continue
        if character == "\\" and quote != "'":
            if index >= len(text):
                raise ValueError("truncated scheduler escape")
            escaped = text[index]
            index += 1
            if escaped in controls:
                word.append(controls[escaped])
            elif escaped == "x":
                digits = text[index : index + 2]
                if len(digits) != 2 or any(char not in "0123456789abcdefABCDEF" for char in digits):
                    raise ValueError("invalid scheduler hex escape")
                word.append(int(digits, 16))
                index += 2
            elif escaped in "01234567":
                digits = escaped + text[index : index + 2]
                if len(digits) != 3 or any(char not in "01234567" for char in digits):
                    raise ValueError("invalid scheduler octal escape")
                value = int(digits, 8)
                if value > 255:
                    raise ValueError("scheduler octal escape exceeds one byte")
                word.append(value)
                index += 2
            elif escaped in "\\\"'$` ":
                word.extend(escaped.encode("utf-8"))
            else:
                raise ValueError("unsupported scheduler escape")
        else:
            word.extend(character.encode("utf-8"))
    if quote is not None:
        raise ValueError("unclosed scheduler quote")
    if started:
        words.append(word.decode("utf-8"))
    return words


def _environment_assignments(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for word in _scheduler_words(text):
        key, sep, value = word.partition("=")
        if not sep or not key.isidentifier():
            raise ValueError("malformed scheduler environment")
        result[key] = value
    return result


def _validate_command(command: str) -> None:
    words = shlex.split(command)
    while words and "=" in words[0]:
        words.pop(0)
    if not words or Path(words[0]).name in {"env", "sh", "bash", "zsh", "dash", "fish"}:
        raise ValueError("scheduler command has unresolved environment indirection")


def parse_systemd_properties(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if not sep or key in result:
            raise ValueError("malformed or duplicate scheduler property")
        result[key] = value
    return result


def _absolute(value: str, name: str) -> Path:
    if not value or not Path(value).is_absolute():
        raise ValueError(f"scheduler {name} is not an absolute path")
    return Path(value)


def _read(path: Path) -> bytes | None:
    try:
        with path.open("rb") as stream:
            value = stream.read(RECORD_BYTES_MAX + 1)
    except FileNotFoundError:
        return None
    if len(value) > RECORD_BYTES_MAX:
        raise ValueError(f"scheduler artifact exceeds 1 MiB: {path}")
    return value


def discover(
    scheduler: SchedulerKind, *, run: Query = query, for_read: bool = False
) -> SchedulerRecord:
    record = observe(scheduler, run=run, for_read=for_read)
    if isinstance(record, RunningSystemdObservation):
        raise record.refusal
    return record


def observe(
    scheduler: SchedulerKind, *, run: Query = query, for_read: bool = False
) -> SchedulerRecord | RunningSystemdObservation:
    """Measure installed identity or the independently verified running process."""
    try:
        match scheduler:
            case SchedulerKind.SYSTEMD:
                return _systemd(run, for_read=for_read)
            case SchedulerKind.LAUNCHD:
                return _launchd(run, for_read=for_read)
            case SchedulerKind.CRON:
                return _cron(run, for_read=for_read)
            case _:
                raise ValueError(f"unsupported scheduler {scheduler}")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        plistlib.InvalidFileException,
        ExpatError,
        RecursionError,
    ) as err:
        raise ServiceLookupError(scheduler, str(err)) from err


def _systemd(run: Query, *, for_read: bool) -> SchedulerRecord | RunningSystemdObservation:
    kind = SchedulerKind.SYSTEMD
    fields = [
        "LoadState",
        "FragmentPath",
        "Environment",
        "EnvironmentFiles",
        "UnsetEnvironment",
        "PassEnvironment",
        "User",
        "SetLoginEnvironment",
        "Type",
        "WorkingDirectory",
        "ExecStart",
        "MainPID",
        "ExecMainStartTimestampMonotonic",
        "PIDFile",
        "NotifyAccess",
        "ActiveState",
        "Job",
        "NeedDaemonReload",
    ]
    # systemctl prints no line for an empty EnvironmentFiles array; PIDFile is
    # treated the same way in case a version omits the empty string. The login
    # environment property was added in systemd 255.
    optional = {"EnvironmentFiles", "PIDFile", "SetLoginEnvironment"}

    def show(unit: str, properties: list[str]) -> tuple[dict[str, str], list[str]]:
        result = _ask(
            kind,
            [
                "systemctl",
                "--user",
                "show",
                unit,
                *[f"--property={field}" for field in properties],
                "--no-pager",
                "--all",
            ],
            run,
        )
        # systemctl emits one EnvironmentFiles line per entry, in load order, and
        # none for an empty array, even with --all; an empty value is no entry.
        prefix = "EnvironmentFiles="
        lines = result.stdout.splitlines()
        entries = [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
        entries = [entry for entry in entries if entry]
        values = parse_systemd_properties(
            "\n".join(line for line in lines if not line.startswith(prefix))
        )
        if values.get("LoadState") == "not-found":
            return values, entries
        if result.returncode or values.get("LoadState") != "loaded":
            raise _failed(kind, result)
        for field in properties:
            if field not in optional and field not in values:
                raise ValueError(f"missing systemd property {field}")
        return values, entries

    service, environment_files = show("recall-daemon.service", fields)
    timer, _ = show(
        "recall-daemon.timer", ["LoadState", "FragmentPath", "Triggers", "NeedDaemonReload"]
    )
    has_timer = timer["LoadState"] == "loaded"
    if service["LoadState"] == "loaded" and service["NeedDaemonReload"] not in {"yes", "no"}:
        raise ValueError("malformed systemd NeedDaemonReload")
    if has_timer and timer["NeedDaemonReload"] not in {"yes", "no"}:
        raise ValueError("malformed systemd timer NeedDaemonReload")
    if has_timer and timer["Triggers"].split() != ["recall-daemon.service"]:
        raise ValueError("recall timer does not target exactly recall-daemon.service")
    result = _ask(kind, ["systemctl", "--user", "show-environment"], run)
    if result.returncode:
        raise _failed(kind, result)
    environment = _environment_assignments(result.stdout)
    home = environment.get("HOME")
    config_home = environment.get("XDG_CONFIG_HOME")
    directory = (
        _absolute(config_home, "XDG_CONFIG_HOME")
        if config_home
        else _absolute(home, "HOME") / ".config"
        if home
        else account_home() / ".config"
    )
    directory /= "systemd/user"
    service_path = (
        _absolute(service["FragmentPath"], "FragmentPath")
        if service["LoadState"] == "loaded"
        else directory / "recall-daemon.service"
    )
    timer_path = (
        _absolute(timer["FragmentPath"], "timer FragmentPath")
        if has_timer
        else directory / "recall-daemon.timer"
    )
    paths = (service_path, timer_path)
    if service["LoadState"] == "not-found":
        if has_timer:
            raise ValueError("recall timer has no identifiable service")
        if any(_read(path) is not None for path in paths):
            raise ValueError("unit artifact is not identified by the manager; reload it first")
        return SchedulerRecord(kind, (), paths)
    if not has_timer and _read(timer_path) is not None:
        raise ValueError("timer artifact is not identified by the manager; reload it first")
    # Generated login and passed values can replace the manager's exports.
    # Later assignments and unconditional unsets make those keys known again.
    unknown = _systemd_unknown_environment(service)
    for key in unknown:
        environment.pop(key, None)
    sources: dict[str, IdentitySource] = dict.fromkeys(environment, UnitSetting.MANAGER)
    unit_environment = _environment_assignments(service["Environment"])
    environment.update(unit_environment)
    sources.update(dict.fromkeys(unit_environment, UnitSetting.ENVIRONMENT))
    for key in unit_environment:
        unknown.pop(key, None)
    for entry in map(parse_environment_file_entry, environment_files):
        for key, value in read_environment_file(entry):
            environment[key.value] = value
            sources[key.value] = entry.path
            unknown.pop(key.value, None)
    for assignment in _scheduler_words(service["UnsetEnvironment"]):
        key, sep, value = assignment.partition("=")
        if not sep:
            unknown.pop(key, None)
        if key in environment and (not sep or environment[key] == value):
            environment.pop(key)
            sources[key] = UnitSetting.UNSET_ENVIRONMENT
    # The D-Bus getter prefixes optional working directories with "!", rather
    # than the "-" used in unit files (including the default user home).
    cwd = service["WorkingDirectory"].removeprefix("!")
    working = account_home() if cwd in {"", "~"} else _absolute(cwd, "working directory")
    if service["WorkingDirectory"].startswith("!") and not working.is_dir():
        working = None
    unproved = _systemd_unproved_paths(
        environment,
        unknown,
        login_working_directory=bool(service["User"] and cwd == "~"),
        for_read=for_read,
    )
    storage = None if unproved else _storage_paths(environment, working, for_read=for_read)
    mode = DaemonMode.POLL if service["Type"] == "oneshot" else DaemonMode.WATCH
    command_match = re.search(r"argv\[\]=(.*?)(?: ;|$)", service["ExecStart"])
    if command_match is None or service["ExecStart"].count("argv[]=") != 1:
        raise ValueError("systemd record does not identify one executable command")
    command = command_match[1].strip()
    _validate_command(command)
    if not service["MainPID"].isascii() or not service["MainPID"].isdecimal():
        raise ValueError("malformed systemd MainPID")
    pid = int(service["MainPID"])
    job = service["Job"]
    if job and re.fullmatch(r"[1-9][0-9]*", job) is None:
        raise ValueError("malformed systemd Job")
    activity = SystemdActivity(service["ActiveState"], pid, job)
    running = None
    if pid and service["ActiveState"] in _SYSTEMD_RUNNING_STATES:
        _require_spawned_main_process(service, pid)
        scope, _ = show("init.scope", ["LoadState", "ControlGroup"])
        running = _running_storage(pid, scope.get("ControlGroup", ""), for_read=for_read)
        # The process read above is the manager's child, so its number stays its
        # own until the manager reaps it; systemd clears MainPID before reaping and
        # restamps the main process whenever it changes. The same pair now means
        # the descriptor named the process the manager reported.
        instance = ["MainPID", "ExecMainStartTimestampMonotonic"]
        again, _ = show("recall-daemon.service", ["LoadState", *instance])
        if [again.get(field) for field in instance] != [service[field] for field in instance]:
            raise ValueError(
                "recall-daemon.service's main process changed during identification "
                f"(MainPID {pid} -> {again.get('MainPID') or 'none'}); retry"
            )
        if (
            for_read
            and storage is not None
            and (drift := _running_drift(running, storage, for_read=True)) is not None
        ):
            raise ValueError(drift)
    if mode is DaemonMode.POLL:
        again, again_files = show("recall-daemon.service", fields)
        if again != service or again_files != environment_files:
            raise ValueError("recall-daemon.service changed during identification; retry")
    if unproved:
        if running is None:
            raise _systemd_next_start_refusal(unproved)
        drift = None if for_read else _systemd_proved_drift(running, environment, working, unproved)
        service_view = Service(
            kind,
            running,
            "recall-daemon.service",
            service_path,
            command,
            mode,
            service["ActiveState"] in {"active", "activating"},
            pid,
            activity=activity,
        )
        return RunningSystemdObservation(
            service_view, paths, has_timer, _systemd_next_start_refusal(unproved, drift), drift
        )
    assert storage is not None
    record = Service(
        kind,
        storage,
        "recall-daemon.service",
        service_path,
        command,
        mode,
        service["ActiveState"] in {"active", "activating"},
        pid or None,
        tuple((key, environment[key.value]) for key in IdentityKey if key.value in environment),
        _file_source(
            sources.get("RECALL_DATA_DIR" if "RECALL_DATA_DIR" in environment else "HOME")
        ),
        tuple((key, sources[key.value]) for key in IdentityKey if key.value in sources),
        activity,
        running,
    )
    return SchedulerRecord(
        kind,
        (record,),
        paths,
        timer=has_timer,
        needs_reload=service["NeedDaemonReload"] != "no"
        or (has_timer and timer["NeedDaemonReload"] != "no"),
    )


def _systemd_unknown_environment(service: dict[str, str]) -> dict[str, list[str]]:
    passed = _scheduler_words(service["PassEnvironment"])
    unknown = {key.value: ["PassEnvironment="] for key in IdentityKey if key.value in passed}
    login = service.get("SetLoginEnvironment", "no")
    if login not in {"yes", "no"}:
        raise ValueError("malformed systemd SetLoginEnvironment")
    if service["User"]:
        unknown.setdefault("HOME", []).append("User=")
    if login == "yes":
        unknown.setdefault("HOME", []).append("SetLoginEnvironment=yes")
    return unknown


def _systemd_unproved_paths(
    environment: dict[str, str],
    unknown: dict[str, list[str]],
    *,
    login_working_directory: bool,
    for_read: bool,
) -> dict[IdentityKey, list[str]]:
    required = [IdentityKey.RECALL_DATA_DIR]
    if not for_read:
        required.extend(
            (
                IdentityKey.RECALL_DB_PATH,
                IdentityKey.RECALL_LOCK_PATH,
                IdentityKey.RECALL_CONFIG_PATH,
            )
        )
    effects = {
        key: [f"{', '.join(unknown[key])} can set {key}"] for key in required if key in unknown
    }
    if "RECALL_DATA_DIR" not in environment and "HOME" in unknown:
        effects.setdefault(IdentityKey.RECALL_DATA_DIR, []).append(
            f"{', '.join(unknown['HOME'])} can set HOME, which determines RECALL_DATA_DIR"
        )
    if login_working_directory:
        for key in required:
            if key in environment and not Path(environment[key]).is_absolute():
                effects.setdefault(key, []).append(
                    f"User= can change the base of relative {key} through WorkingDirectory=~"
                )
    return effects


def _systemd_next_start_refusal(
    unproved: dict[IdentityKey, list[str]], drift: str | None = None
) -> NextStartIdentityError:
    effects = ". ".join(reason for reasons in unproved.values() for reason in reasons)
    reason = (
        "cannot verify the next-start storage of recall-daemon.service because "
        f"{effects}. Remove the setting or give the affected keys absolute paths "
        "in the unit or a drop-in, then run systemctl --user daemon-reload"
    )
    return NextStartIdentityError(SchedulerKind.SYSTEMD, f"{drift}. {reason}" if drift else reason)


def _systemd_proved_drift(
    running: StoragePaths,
    environment: dict[str, str],
    cwd: Path | None,
    unproved: dict[IdentityKey, list[str]],
) -> str | None:
    if IdentityKey.RECALL_DATA_DIR in unproved:
        # Only an explicit DB or lock path is independent of the data dir.
        paths = {
            key.value: Path(environment[key])
            for key in (IdentityKey.RECALL_DB_PATH, IdentityKey.RECALL_LOCK_PATH)
            if key in environment and key not in unproved
        }
    else:
        paths = StoragePaths.from_environment(
            _scheduler_data_dir(environment), environment
        ).environment
    current = running.environment
    differences = []
    for key, path in paths.items():
        if key not in unproved:
            actual = current[key]
            expected = _resolve_storage_path(path, cwd)
            if actual != expected:
                differences.append((key, actual, expected))
    return _describe_running_drift(differences)


def _file_source(source: IdentitySource | None) -> Path | None:
    return source if isinstance(source, Path) else None


# States in which systemd reports a MainPID running the unit's last start.
_SYSTEMD_RUNNING_STATES = frozenset({"active", "activating", "reloading", "deactivating"})
# Service types whose main process is always the one the manager spawns. The
# others (forking, notify, notify-reload, dbus) can adopt a process it did not.
_SPAWNED_MAIN_TYPES = frozenset({"simple", "exec", "oneshot", "idle"})


def _require_spawned_main_process(service: dict[str, str], pid: int) -> None:
    """Refuse a running service whose main process the manager may not have spawned.

    A spawned main process is the manager's child, which is what binds the
    running identity to the instance the manager reports.
    """
    if service["ExecMainStartTimestampMonotonic"] in {"", "0"}:
        raise ValueError(
            f"recall-daemon.service reports no start time for its main process {pid}; retry"
        )
    adoptable = [
        f"{name}={value}"
        for name, value, spawned in (
            ("Type", service["Type"], service["Type"] in _SPAWNED_MAIN_TYPES),
            ("PIDFile", service.get("PIDFile", ""), not service.get("PIDFile")),
            ("NotifyAccess", service["NotifyAccess"], service["NotifyAccess"] == "none"),
        )
        if not spawned
    ]
    if adoptable:
        raise ValueError(
            f"recall-daemon.service lets a process systemd did not start become its main "
            f"process ({pid}): {', '.join(adoptable)}; recall cannot bind its running "
            "identity until the service is stopped or recall's unit is restored"
        )


def _running_storage(pid: int, manager_scope: str, *, for_read: bool) -> StoragePaths:
    """Read the exec-time paths of a daemon that keeps its environment and cwd."""
    process = read_process_identity(pid, manager_scope)
    try:
        return _storage_paths(process.environment, process.working_directory, for_read=for_read)
    except ValueError as err:
        raise ValueError(f"recall-daemon.service process {pid}: {err}") from None


def _running_drift(
    running: StoragePaths, next_start: StoragePaths, *, for_read: bool = False
) -> str | None:
    differences = running.differences(next_start)
    if for_read:
        differences = tuple(
            difference for difference in differences if difference[0] == "RECALL_DATA_DIR"
        )
    detail = _describe_running_drift(differences)
    if detail is None:
        return None
    return (
        f"{detail}; restart it with systemctl --user restart recall-daemon.service, "
        "or restore the previous setting"
    )


def _describe_running_drift(differences: Iterable[tuple[str, Path, Path]]) -> str | None:
    paths = []
    for key, actual, expected in differences:
        label = "data dir" if key == "RECALL_DATA_DIR" else key
        paths.append(f"running {label} {actual} but its next start would use {expected}")
    if not paths:
        return None
    return f"recall-daemon.service is {'. '.join(paths)} (changed since it started)"


@dataclass(frozen=True)
class LaunchdPrint:
    fields: dict[str, str]
    blocks: dict[str, LaunchdPrint]
    arguments: tuple[str, ...] = ()


def _launchd_print(text: str, target: str) -> LaunchdPrint:
    """Parse the named top-level fields without treating nested jobs as this job."""
    if not text.lstrip().startswith(target + " = {\n"):
        raise ValueError("launchctl record does not identify the requested target")
    lines = iter(text.lstrip().splitlines()[1:])

    def block(name: str, depth: int) -> LaunchdPrint:
        if depth > 32:
            raise ValueError("launchctl nesting exceeds 32")
        fields: dict[str, str] = {}
        blocks: dict[str, LaunchdPrint] = {}
        arguments: list[str] = []
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if line == "}":
                return LaunchdPrint(fields, blocks, tuple(arguments))
            if name == "arguments":
                arguments.append(line)
            elif line.endswith("{"):
                key = line[:-1].strip().removesuffix("=>").removesuffix("=").strip()
                if key in blocks or key in fields:
                    raise ValueError("duplicate launchctl block")
                blocks[key] = block(key, depth + 1)
            else:
                separator = " => " if " => " in line else " = "
                key, sep, value = line.partition(separator)
                if name in {"default environment", "inherited environment", "environment"} and (
                    separator != " => " or not sep or not key.isidentifier()
                ):
                    raise ValueError("malformed launchctl environment")
                if not sep:
                    arguments.append(line)
                elif key in fields or key in blocks:
                    raise ValueError("duplicate launchctl field")
                else:
                    fields[key] = value
        raise ValueError("unbalanced launchctl record")

    record = block(target, 1)
    if any(line.strip() for line in lines) or (not record.fields and not record.blocks):
        raise ValueError("unreadable launchctl print record")
    return record


def _launchd_environment(record: LaunchdPrint) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("default environment", "inherited environment", "environment"):
        block = record.blocks.get(name)
        if block is not None:
            if block.blocks or block.arguments or not all(k.isidentifier() for k in block.fields):
                raise ValueError("malformed launchctl environment")
            result.update(block.fields)
    return result


def _launchd_schedule(value: dict[str, object]) -> DaemonMode:
    """Accept only a keepalive watch or a positive interval poll schedule."""
    unsupported = {
        "StartCalendarInterval",
        "StartOnMount",
        "WatchPaths",
        "QueueDirectories",
        "Sockets",
        "MachServices",
        "LaunchEvents",
        "OnDemand",
    }
    if unsupported.intersection(value):
        raise ValueError("unsupported launchd schedule")
    if "RunAtLoad" in value and not isinstance(value["RunAtLoad"], bool):
        raise ValueError("invalid launchd schedule: RunAtLoad must be boolean")
    keepalive = value.get("KeepAlive", False)
    if isinstance(keepalive, dict):
        if not keepalive:
            raise ValueError("invalid launchd schedule: empty KeepAlive")
        if keepalive.keys() == {"AfterInitialDemand"}:
            raise ValueError(
                "missing launchd schedule: AfterInitialDemand is only a condition gate"
            )
        for key, condition in keepalive.items():
            if key in {"SuccessfulExit", "Crashed", "AfterInitialDemand"}:
                valid = isinstance(condition, bool)
            elif key in {"PathState", "OtherJobEnabled"}:
                valid = (
                    isinstance(condition, dict)
                    and bool(condition)
                    and all(
                        isinstance(k, str) and bool(k) and isinstance(v, bool)
                        for k, v in condition.items()
                    )
                )
            else:
                valid = False
            if not valid:
                raise ValueError("invalid launchd schedule: unsupported KeepAlive condition")
    elif not isinstance(keepalive, bool):
        raise ValueError("invalid launchd schedule: KeepAlive must be boolean or dictionary")
    if "StartInterval" in value:
        interval = value["StartInterval"]
        if type(interval) is not int or interval <= 0:
            raise ValueError("invalid launchd schedule: StartInterval must be a positive integer")
        if keepalive:
            raise ValueError("conflicting launchd schedule: KeepAlive and StartInterval")
        return DaemonMode.POLL
    if keepalive:
        return DaemonMode.WATCH
    raise ValueError("missing launchd schedule: require KeepAlive or StartInterval")


def _launchd_print_schedule(record: LaunchdPrint) -> DaemonMode:
    # launchd normalizes plist conditions into flags and event triggers. Identity
    # stays with that loaded record, even when its on-disk plist has changed.
    properties = {flag.strip() for flag in record.fields.get("properties", "").split("|")}
    conditions: dict[str, object] = {}
    semaphores = record.blocks.get("semaphores")
    if semaphores is not None:
        if semaphores.blocks or semaphores.arguments or not semaphores.fields:
            raise ValueError("unsupported launchd schedule: unreadable keepalive semaphores")
        names = {
            "successful exit": "SuccessfulExit",
            "after crash": "Crashed",
            "after initial demand": "AfterInitialDemand",
        }
        jobs: dict[str, bool] = {}
        for name, value in semaphores.fields.items():
            if value not in {"0", "1"}:
                raise ValueError("invalid launchd schedule: unreadable semaphore condition")
            if name in names:
                conditions[names[name]] = value == "1"
            elif name.startswith("other service enabled: "):
                jobs[name.removeprefix("other service enabled: ")] = value == "1"
            else:
                raise ValueError("unsupported launchd schedule: unknown semaphore condition")
        if jobs:
            conditions["OtherJobEnabled"] = jobs
    triggers = record.blocks.get("event triggers")
    if triggers is not None:
        if triggers.fields or triggers.arguments or not triggers.blocks:
            raise ValueError("invalid launchd schedule: unreadable event triggers")
        if triggers.blocks.keys() != {"com.apple.launchd.PathState"}:
            raise ValueError("unsupported launchd schedule: unknown event trigger")
        trigger = triggers.blocks["com.apple.launchd.PathState"]
        if (
            trigger.arguments
            or trigger.fields.get("keepalive") != "1"
            or trigger.blocks.keys() != {"descriptor"}
        ):
            raise ValueError("invalid launchd schedule: unreadable PathState trigger")
        descriptor = trigger.blocks["descriptor"]
        if descriptor.fields or descriptor.arguments or descriptor.blocks.keys() != {'"PathState"'}:
            raise ValueError("invalid launchd schedule: unreadable PathState descriptor")
        paths = descriptor.blocks['"PathState"']
        if paths.blocks or paths.arguments:
            raise ValueError("invalid launchd schedule: unreadable PathState conditions")
        path_states: dict[str, bool] = {}
        for path, state in paths.fields.items():
            if not (path.startswith('"') and path.endswith('"')) or state not in {"true", "false"}:
                raise ValueError("invalid launchd schedule: unreadable PathState condition")
            path_states[path[1:-1]] = state == "true"
        conditions["PathState"] = path_states
    keepalive = True if "keepalive" in properties else conditions or False
    schedule: dict[str, object] = {"KeepAlive": keepalive}
    if "run interval" in record.fields:
        interval = re.fullmatch(r"([0-9]+) seconds", record.fields["run interval"])
        if interval is None:
            raise ValueError("invalid launchd schedule: unreadable run interval")
        schedule["StartInterval"] = int(interval[1])
    return _launchd_schedule(schedule)


def _plist_service(
    path: Path, label: str, inherited: dict[str, str], *, for_read: bool
) -> Service | None:
    content = _read(path)
    if content is None:
        return None
    return _parse_plist_service(content, path, label, inherited, for_read=for_read)


class _PlistDictionary(dict[str, object]):
    def __init__(self, items: Iterable[tuple[str, object]] = ()) -> None:
        super().__init__()
        for key, value in items:
            self[key] = value

    def __setitem__(self, key: str, value: object) -> None:
        if key in self:
            raise ValueError(f"duplicate launchd plist key: {key}")
        super().__setitem__(key, value)


def _parse_plist_service(
    content: bytes, path: Path, label: str, inherited: dict[str, str], *, for_read: bool = False
) -> Service:
    value = plistlib.loads(content, dict_type=_PlistDictionary)
    if not isinstance(value, dict) or value.get("Label") != label:
        raise ValueError(f"invalid launchd plist identity: {path}")
    args = value.get("ProgramArguments", [value.get("Program")])
    environment = value.get("EnvironmentVariables", {})
    if (
        not isinstance(args, list)
        or not args
        or not all(isinstance(arg, str) for arg in args)
        or not isinstance(environment, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in environment.items())
    ):
        raise ValueError(f"invalid launchd plist program/environment: {path}")
    working = _absolute(value.get("WorkingDirectory", "/"), "WorkingDirectory")
    storage = _storage_paths(inherited | environment, working, for_read=for_read)
    _validate_command(shlex.join(args))
    mode = _launchd_schedule(value)
    return Service(SchedulerKind.LAUNCHD, storage, label, path, shlex.join(args), mode)


def _launchd(run: Query, *, for_read: bool) -> SchedulerRecord:
    kind = SchedulerKind.LAUNCHD
    domain = f"gui/{os.getuid()}"
    result = _ask(kind, ["launchctl", "print", domain], run)
    if result.returncode:
        raise _failed(kind, result)
    inherited = _launchd_environment(_launchd_print(result.stdout, domain))
    directory = account_home() / "Library/LaunchAgents"
    paths = tuple(directory / f"{label}.plist" for label in (LAUNCHD_LABEL, LEGACY_LAUNCHD_LABEL))
    services: list[Service] = []
    absent: list[str] = []
    for label in (LAUNCHD_LABEL, LEGACY_LAUNCHD_LABEL):
        result = _ask(kind, ["launchctl", "print", f"{domain}/{label}"], run)
        if result.returncode:
            if f'Could not find service "{label}"' not in result.stderr:
                raise _failed(kind, result)
            absent.append(label)
            continue
        record = _launchd_print(result.stdout, f"{domain}/{label}")
        path = _absolute(record.fields["path"], "launchd path")
        environment = inherited | _launchd_environment(record)
        working = _absolute(record.fields.get("working directory", "/"), "working directory")
        storage = _storage_paths(environment, working, for_read=for_read)
        arguments = record.blocks.get("arguments")
        args = arguments.arguments if arguments is not None else ()
        command = shlex.join(args) if args else record.fields.get("program")
        if not command:
            raise ValueError("launchctl record has no program")
        _validate_command(command)
        mode = _launchd_print_schedule(record)
        pid = int(record.fields.get("pid", "0"))
        services.append(Service(kind, storage, label, path, command, mode, True, pid or None))
    if len(absent) == 2:
        services = [
            service
            for path, label in zip(paths, absent, strict=True)
            if (service := _plist_service(path, label, inherited, for_read=for_read)) is not None
        ]
    else:
        for path in paths:
            if path.stem in absent:
                stopped = _plist_service(path, path.stem, inherited, for_read=for_read)
                if stopped is not None:
                    services.append(stopped)
        services.sort(key=lambda service: service.name != LAUNCHD_LABEL)
    verified_paths: list[Path] = []
    for path in paths:
        service = next((service for service in services if service.name == path.stem), None)
        if service is not None:
            assert service.path is not None
            path = service.path
        verified_paths.append(path)
    return SchedulerRecord(
        kind, tuple(services), tuple(verified_paths), environment=tuple(inherited.items())
    )


def _cron(run: Query, *, for_read: bool) -> SchedulerRecord:
    kind = SchedulerKind.CRON
    result = _ask(kind, ["crontab", "-l"], run)
    if result.returncode:
        if result.returncode == 1 and "no crontab for " in result.stderr.lower():
            return SchedulerRecord(kind, (), (), crontab="")
        raise _failed(kind, result)
    lines = result.stdout.splitlines()
    begin = [i for i, line in enumerate(lines) if line.strip() == CRON_BEGIN_MARKER]
    end = [i for i, line in enumerate(lines) if line.strip() == CRON_END_MARKER]
    if begin or end:
        if len(begin) != 1 or len(end) != 1 or begin[0] >= end[0]:
            raise ValueError("ambiguous recall crontab block")
        entries = [
            line.strip()
            for line in lines[begin[0] + 1 : end[0]]
            if line.strip()
            and not line.strip().startswith("#")
            and _CRON_ENVIRONMENT_LINE.fullmatch(line.strip()) is None
        ]
        if len(entries) > 1:
            raise ValueError("multiple jobs in recall crontab block")
        for entry in entries:
            shlex.split(entry)
    job = cron_job(result.stdout)
    if job is None:
        return SchedulerRecord(kind, (), (), crontab=result.stdout)
    if job.command is not None:
        _validate_command(job.command)
    cron_environment = {"HOME": str(account_home())} | job.environment
    environment = cron_environment | job.command_environment
    # cron changes directory before the shell applies inline assignments.
    home = environment["HOME"] if for_read else cron_environment["HOME"]
    cwd = _absolute(home, "cron HOME")
    storage = _storage_paths(
        environment, cwd if for_read or cwd.is_dir() else None, for_read=for_read
    )
    service = Service(kind, storage, "recall daemon", None, job.command, DaemonMode.POLL)
    return SchedulerRecord(kind, (service,), (), crontab=result.stdout)


_CRON_ENVIRONMENT_LINE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")


@dataclass(frozen=True)
class CronJob:
    """The recall block of a crontab, read as cron runs it."""

    environment: dict[str, str]
    """What cron gives the shell from earlier `NAME = value` lines."""
    command: str | None
    """The entry line after its schedule, prefix included; None when the block has no entry."""
    command_environment: dict[str, str]


def cron_job(crontab: str) -> CronJob | None:
    """The recall block's job; None when the crontab has no recall block.

    Cron applies each `NAME = value` line to the entries after it, so only
    assignments before the job count. The job is the block's first entry line;
    comments and blank lines are skipped. A block with no entry ends at its
    END marker, and later lines do not apply to it.
    """
    environment: dict[str, str] = {}
    inside_block = False
    for line in crontab.splitlines():
        stripped = line.strip()
        if stripped == CRON_BEGIN_MARKER:
            inside_block = True
            continue
        if stripped == CRON_END_MARKER and inside_block:
            return CronJob(environment, None, {})
        if not stripped or stripped.startswith("#"):
            continue
        assignment = _CRON_ENVIRONMENT_LINE.fullmatch(stripped)
        if assignment is not None:
            environment[assignment[1]] = _unquote_cron_value(assignment[2])
            continue
        if inside_block:
            return _cron_entry(environment, stripped)
    return CronJob(environment, None, {}) if inside_block else None


def _cron_entry(environment: dict[str, str], line: str) -> CronJob:
    # Five schedule fields, or one `@` nickname, then the prefix and the command.
    schedule_fields = 1 if line.startswith("@") else 5
    words = (_shell_words(line) or [])[schedule_fields:]
    command = " ".join(shlex.quote(word) for word in words) if words else None
    return CronJob(environment, command, _assignments(words))


def _unquote_cron_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _shell_words(text: str) -> list[str] | None:
    """`text` split as the shell would; None when its quoting is unbalanced."""
    try:
        return shlex.split(text)
    except ValueError:
        return None


def _assignments(words: list[str]) -> dict[str, str]:
    """The leading `KEY=value` words."""
    environment: dict[str, str] = {}
    for word in words:
        key, separator, value = word.partition("=")
        if separator != "=" or not key.isidentifier():
            break
        environment[key] = value
    return environment
