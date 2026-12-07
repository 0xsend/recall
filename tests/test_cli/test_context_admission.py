"""The daemon and explicit index runs refuse unavailable context at admission."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

RECALL = str(Path(sys.executable).with_name("recall"))


@pytest.fixture
def data(socket_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RECALL_DATA_DIR", str(socket_dir))
    monkeypatch.setenv("RECALL_CONFIG_PATH", str(socket_dir / "config.toml"))
    for name in (
        "ANTHROPIC_API_KEY",
        "RECALL_CONTEXT_API_KEY",
        "RECALL_CONTEXT_MODE",
        "RECALL_CONTEXT_EXECUTABLE",
        "RECALL_DAEMON_EMBED",
        "RECALL_DAEMON_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    return socket_dir


def configure(data: Path, mode: str, *, embed: bool = False) -> None:
    sources = ("claude_code", "codex", "pi_agent", "grok", "kimi_code", "antigravity_cli")
    (data / "config.toml").write_text(
        f'[daemon]\nmode = "watch"\nembed = {str(embed).lower()}\n'
        f'[embedding.context]\nmode = "{mode}"\nfallback = "template"\n'
        f'executable = "{data / "missing-codex"}"\n'
        + "".join(f"[sources.{source}]\nroots = []\n" for source in sources)
    )


def recall(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([RECALL, *args], capture_output=True, check=False, text=True, timeout=15)


def assert_context_error(message: str, mode: str, remedy: str) -> None:
    assert all(part in message for part in (mode, remedy, "template", "off")), message


def assert_offline(data: Path) -> None:
    for artifact in ("recall.sock", "recall.pid", "daemon-refused", "recall.duckdb"):
        assert not (data / artifact).exists()
    response = recall("daemon", "status", "--json")
    assert response.returncode == 0, response
    status = json.loads(response.stdout)
    assert status["daemon_pid"] is None
    assert status["startup_refusal"] is None
    assert status["reconciliation"]["rpc_ready"] is False


@contextmanager
def running(data: Path) -> Generator[subprocess.Popen[bytes]]:
    with (data / "foreground.log").open("w") as log:
        process = subprocess.Popen([RECALL, "daemon"], stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 10
            while not (data / "recall.sock").is_socket():
                assert process.poll() is None and time.monotonic() < deadline, (
                    data / "foreground.log"
                ).read_text()
                time.sleep(0.025)
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            process.wait(timeout=3)


@pytest.mark.parametrize("embed", [False, True])
def test_watch_refuses_unavailable_context_before_bind(data: Path, embed: bool) -> None:
    configure(data, "llm-codex", embed=embed)
    result = recall("daemon")
    assert result.returncode == 1 and not result.stdout, result
    assert_context_error(result.stderr, "llm-codex", "executable")
    assert "Traceback" not in result.stderr
    assert_offline(data)

    configure(data, "template", embed=embed)
    with running(data) as process:
        status = recall("daemon", "status", "--json")
        assert status.returncode == 0, status
        assert json.loads(status.stdout)["daemon_pid"] == process.pid


@pytest.mark.parametrize("embed", [False, True])
def test_watch_refuses_a_missing_mlx_extra_at_start(data: Path, embed: bool) -> None:
    configure(data, "llm-local", embed=embed)
    # The development environment installs MLX. Simulate absent metadata only
    # in this CLI process so its real startup path has to reject it.
    launch = (
        "import importlib.util, sys\n"
        "find_spec = importlib.util.find_spec\n"
        "def find(name, *args, **kwargs):\n"
        "    if name in {'mlx', 'mlx_lm'}: return None\n"
        "    return find_spec(name, *args, **kwargs)\n"
        "importlib.util.find_spec = find\n"
        "sys.argv = sys.argv[1:]\n"
        "from recall.cli import main\n"
        "main()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", launch, RECALL, "daemon"],
        capture_output=True,
        check=False,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1 and not result.stdout, result
    assert_context_error(result.stderr, "llm-local", "No module named 'mlx_lm'")
    assert "recall[mlx]" in result.stderr
    assert_offline(data)


@pytest.mark.parametrize("embed", [False, True])
def test_watch_refuses_an_installed_remote_sdk_without_a_credential(
    data: Path, monkeypatch: pytest.MonkeyPatch, embed: bool
) -> None:
    configure(data, "llm-remote", embed=embed)
    modules = module_path(data, monkeypatch)
    (modules / "anthropic.py").write_text(
        "def Anthropic(**kwargs):\n    raise AssertionError('unexpected SDK initialization')\n"
    )
    result = recall("daemon")
    assert result.returncode == 1 and not result.stdout, result
    assert_context_error(result.stderr, "llm-remote", "anthropic api_key is not set")
    assert "ANTHROPIC_API_KEY" in result.stderr
    assert_offline(data)


@pytest.mark.parametrize(
    "args",
    [
        ["index", "--json", "--no-embed"],
        ["daemon", "start", "--background", "--json"],
        ["daemon", "--once", "--json"],
    ],
)
def test_launchers_return_the_context_diagnostic(data: Path, args: list[str]) -> None:
    configure(data, "llm-codex")
    # A prior attempt's log cannot supply the error for the new launch.
    logs = data / "logs"
    logs.mkdir()
    (logs / "daemon.err.log").write_text("unrelated old attempt\n")
    result = recall(*args)
    assert result.returncode == 1, result
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "RUNTIME"
    assert_context_error(error["message"], "llm-codex", str(data / "missing-codex"))
    assert "unrelated old attempt" not in error["message"]
    if "--once" in args:
        assert "no daemon cycle ran" in error["message"]
    assert_offline(data)


def test_running_daemon_checks_empty_index_and_recreate_at_admission(data: Path) -> None:
    configure(data, "off")
    with running(data) as process:
        for opts in ((), ("--recompute-context",), ("--recreate", "--yes")):
            result = recall("index", "--json", "--no-embed", "--context", "llm-codex", *opts)
            assert result.returncode == 1, result
            error = json.loads(result.stdout)["error"]
            assert error["code"] == "RUNTIME"
            assert_context_error(error["message"], "llm-codex", "executable")
        assert not (data / "snapshots").exists()
        status = recall("daemon", "status", "--json")
        assert status.returncode == 0, status
        assert json.loads(status.stdout)["daemon_pid"] == process.pid
        successful = recall("index", "--json", "--no-embed", "--context", "template")
        assert successful.returncode == 0, successful
        assert json.loads(successful.stdout)["total"] == 0


def module_path(data: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    modules = data / "modules"
    modules.mkdir()
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join((str(modules), os.environ.get("PYTHONPATH", "")))
    )
    return modules


def fake_mlx(data: Path, monkeypatch: pytest.MonkeyPatch, module_body: str) -> None:
    modules = module_path(data, monkeypatch)
    (modules / "mlx.py").touch()
    (modules / "mlx_lm.py").write_text(module_body)


def test_mlx_startup_imports_dependencies_and_leaves_weights_cold(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure(data, "llm-local")
    fake_mlx(
        data,
        monkeypatch,
        "from pathlib import Path\n"
        f"Path({str(data / 'imported')!r}).touch()\n"
        "def load(model):\n"
        f"    Path({str(data / 'loaded')!r}).touch()\n"
        "    raise RuntimeError('test weights cannot load')\n"
        "def generate(*args, **kwargs):\n"
        "    raise AssertionError('unexpected generation')\n",
    )
    with running(data):
        assert (data / "imported").is_file()
        assert not (data / "loaded").exists()
        result = recall("index", "--json", "--no-embed")
        assert result.returncode == 1, result
        error = json.loads(result.stdout)["error"]
        assert error["code"] == "RUNTIME"
        assert "test weights cannot load" in error["message"]
        assert (data / "loaded").is_file()


def _stall_import(data: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    configure(data, "llm-local")
    pid_file = data / "probe.pid"
    fake_mlx(
        data,
        monkeypatch,
        "from os import getpid\nfrom pathlib import Path\nfrom time import sleep\n"
        f"Path({str(pid_file)!r}).write_text(str(getpid()))\n"
        "sleep(30)\n",
    )
    return pid_file


def test_native_probe_without_completion_proof_refuses_startup(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure(data, "llm-local")
    fake_mlx(data, monkeypatch, "raise SystemExit(0)\n")
    result = recall("daemon")
    assert result.returncode == 1, result
    assert_context_error(result.stderr, "llm-local", "without completing prerequisite checks")
    assert_offline(data)


def test_inconclusive_native_import_is_reaped_and_startup_continues(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = _stall_import(data, monkeypatch)
    with running(data):
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
        assert (
            "native prerequisites could not be confirmed" in (data / "foreground.log").read_text()
        )


@pytest.mark.parametrize(
    ("arguments", "interruption", "exit_status"),
    [
        (("--once", "--json"), signal.SIGINT, 130),
        (("--once", "--json"), signal.SIGTERM, -signal.SIGTERM),
        ((), signal.SIGTERM, -signal.SIGTERM),
    ],
)
def test_startup_interrupted_during_native_check_reaps_its_child(
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: tuple[str, ...],
    interruption: signal.Signals,
    exit_status: int,
) -> None:
    pid_file = _stall_import(data, monkeypatch)
    with subprocess.Popen(
        [RECALL, "daemon", *arguments], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        try:
            deadline = time.monotonic() + 5
            while not (pid_file.exists() and pid_file.stat().st_size):
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.025)
            process.send_signal(interruption)
            stdout, _ = process.communicate(timeout=5)
            assert process.returncode == exit_status and not stdout
        finally:
            if process.poll() is None:
                process.kill()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    assert_offline(data)
