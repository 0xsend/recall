"""Reconciliation contracts exercised through an isolated daemon's Unix socket."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from recall.core.config import AppConfig
from recall.services.rpc_server import RpcServer


@dataclass(frozen=True)
class DaemonLane:
    root: Path
    config: Path
    socket: Path

    def transcript(self, name: str, text: str) -> Path:
        path = self.root / f"rollout-{name}.jsonl"
        records = [
            {"type": "session_meta", "payload": {"id": name, "cwd": "/owned/project"}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": text}},
        ]
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return path

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(2.0)
            client.connect(str(self.socket))
            client.sendall(
                (
                    json.dumps(
                        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
                    )
                    + "\n"
                ).encode()
            )
            with client.makefile("rb") as stream:
                for _ in range(1024):
                    line = stream.readline(4 * 1024 * 1024)
                    assert line, "daemon closed the response stream"
                    response = json.loads(line)
                    if response.get("id") == 1:
                        assert "error" not in response, response.get("error")
                        return response["result"]
            raise AssertionError("daemon exceeded the bounded response notification count")

    def wait_for(self, predicate: Callable[[], bool], *, description: str) -> None:
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError(f"daemon did not converge: {description}")

    def session_id(self, name: str) -> str | None:
        rows = self.rpc("recall.list", {"limit": 100})
        return next((row["id"] for row in rows if row["source_session_id"] == name), None)

    @contextmanager
    def running(
        self, *, mode: str = "poll", setup: str = ""
    ) -> Generator[subprocess.Popen, None, None]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key in {"PATH", "SYSTEMROOT", "TMPDIR", "LANG", "LC_ALL", "PYTHONUTF8"}
        }
        env.update(
            HOME=str(self.config.parent),
            RECALL_CONFIG_PATH=str(self.config),
            RECALL_DATA_DIR=str(self.socket.parent),
        )
        home = self.config.parent / "home"
        for key, relative in {
            "HOME": ".",
            "XDG_CONFIG_HOME": ".config",
            "XDG_DATA_HOME": ".local/share",
            "XDG_CACHE_HOME": ".cache",
            "XDG_STATE_HOME": ".local/state",
            "CLAUDE_CONFIG_DIR": ".claude",
            "CODEX_HOME": ".codex",
            "GROK_HOME": ".grok",
            "KIMI_CODE_HOME": ".kimi-code",
        }.items():
            env[key] = str(home / relative)
        usage = home / ".grok/logs/unified.jsonl"
        usage.parent.mkdir(parents=True, exist_ok=True)
        usage.touch()
        with (self.config.parent / "daemon.log").open("ab") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import faulthandler, signal; "
                    "signal.signal(signal.SIGUSR1, "
                    "lambda *_: faulthandler.cancel_dump_traceback_later()); "
                    "faulthandler.dump_traceback_later(10, repeat=True)\n"
                    f"{setup}\n"
                    "from recall.cli.app import app; app()",
                    "daemon",
                    "--mode",
                    mode,
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
            )
            try:

                def ready() -> bool:
                    assert process.poll() is None, "owned daemon exited during startup"
                    try:
                        status = self.rpc("recall.daemon_status")
                        assert status["daemon_pid"] == process.pid
                    except (OSError, AssertionError):
                        return False
                    return True

                self.wait_for(ready, description="RPC/status readiness")
                # Capture blocked startup stacks before the unchanged 12s deadline.
                process.send_signal(signal.SIGUSR1)
                yield process
            except BaseException as error:
                error.add_note((self.config.parent / "daemon.log").read_text()[-12000:])
                raise
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)


@pytest.fixture
def daemon_lane(tmp_path: Path, socket_dir: Path) -> Iterator[DaemonLane]:
    root = tmp_path / "transcripts"
    root.mkdir()
    config = tmp_path / "config.toml"
    config.write_text(
        "[daemon]\nmode = 'poll'\nembed = false\ninterval = 1\n"
        "live_discovery_interval = 1\ndebounce = 1\n"
        "[embedding.context]\nmode = 'off'\n"
        "[compaction]\nauto_trigger = false\n"
        "[fts]\nbackend = 'sqlite_sidecar'\n"
        f"[sources.codex]\nroots = [{json.dumps(str(root))}]\n"
        "[sources.claude_code]\nroots = []\n"
        "[sources.pi_agent]\nroots = []\n"
        "[sources.grok]\nroots = []\n"
        "[sources.kimi_code]\nroots = []\n"
        "[sources.antigravity_cli]\nroots = []\n"
    )
    yield DaemonLane(root, config, socket_dir / "recall.sock")


@pytest.mark.skipif(sys.platform != "linux", reason="kernel admission EAGAIN requires Linux")
def test_busy_reads_recover_on_the_same_daemon(daemon_lane: DaemonLane):
    daemon_lane.transcript("one", "preserved first question")
    daemon_lane.transcript("two", "preserved second question")
    with daemon_lane.running() as process:
        daemon_lane.wait_for(
            lambda: daemon_lane.rpc("recall.stats")["messages"] == 2,
            description="both transcripts committed",
        )
        before = daemon_lane.rpc("recall.daemon_status")
        held = []
        stopped = False
        try:
            process.send_signal(signal.SIGSTOP)
            stopped = True
            for _ in range(1024):
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client.settimeout(0.2)
                try:
                    client.connect(str(daemon_lane.socket))
                except BlockingIOError:
                    client.close()
                    break
                held.append(client)
            else:
                raise AssertionError("kernel backlog did not refuse admission")
            env = {
                **os.environ,
                "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
                "RECALL_DATA_DIR": str(daemon_lane.socket.parent),
                "RECALL_CONFIG_PATH": str(daemon_lane.config),
            }
            for command in (
                ["daemon", "status"],
                ["daemon", "status", "--limit", "1"],
                ["live"],
                ["stats"],
            ):
                result = subprocess.run(
                    [str(Path(sys.executable).with_name("recall")), *command, "--json"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                assert result.returncode == 1, result.stdout + result.stderr
                assert json.loads(result.stdout) == {
                    "error": {
                        "code": "RUNTIME",
                        "message": (
                            "daemon busy: socket admission temporarily unavailable;"
                            " retry this command"
                        ),
                        "details": {"kind": "daemon_busy", "phase": "connect", "retryable": True},
                    }
                }
                assert result.stderr == ""
        finally:
            for client in held:
                client.close()
            if stopped:
                process.send_signal(signal.SIGCONT)

        def recovered():
            try:
                return daemon_lane.rpc("recall.stats")["messages"] == 2
            except OSError:
                return False

        daemon_lane.wait_for(recovered, description="admission recovers on the same owner")
        after = daemon_lane.rpc("recall.daemon_status")
        assert after["daemon_pid"] == before["daemon_pid"] == process.pid
        assert daemon_lane.rpc("recall.stats")["sessions"] == 2
        assert daemon_lane.rpc("recall.stats")["messages"] == 2


def test_poll_reconciles_startup_and_later_old_imports_without_manual_index(
    daemon_lane: DaemonLane,
) -> None:
    """REQ-RECON-001/002: root membership, not recency, determines coverage."""
    first = daemon_lane.transcript("before-start", "historical one")
    os.utime(first, (1, 1))
    with daemon_lane.running():
        daemon_lane.wait_for(
            lambda: daemon_lane.session_id("before-start") is not None,
            description="startup historical import",
        )
        second = daemon_lane.transcript("after-start", "historical two")
        os.utime(second, (1, 1))
        daemon_lane.wait_for(
            lambda: daemon_lane.session_id("after-start") is not None,
            description="periodic historical import",
        )
        result = daemon_lane.rpc("recall.stats")
        assert result["sessions"] == 2
        assert result["messages"] == 2


def test_maintenance_pause_survives_restart_and_read_clients(
    daemon_lane: DaemonLane,
) -> None:
    """REQ-RECON-009: restart and read-client activity preserve maintenance intent."""
    with daemon_lane.running():
        paused = daemon_lane.rpc("recall.daemon_pause")
        assert paused["paused"] is True
        daemon_lane.transcript("paused-import", "held until resumed")
    with daemon_lane.running():
        status = daemon_lane.rpc("recall.daemon_status")
        assert status["reconciliation"]["paused"] is True
        assert daemon_lane.session_id("paused-import") is None
        resumed = daemon_lane.rpc("recall.daemon_resume")
        assert resumed["paused"] is False
        daemon_lane.wait_for(
            lambda: daemon_lane.session_id("paused-import") is not None,
            description="resume drains held work",
        )


def test_pause_confirms_only_after_the_raw_transaction_commits(daemon_lane: DaemonLane) -> None:
    signals = daemon_lane.config.parent
    setup = f"""
from pathlib import Path
import time
from recall.db.source_files import SourceCatalog
from recall.services.rpc_server import RpcServer

signals = Path({str(signals)!r})
acknowledge = SourceCatalog.acknowledge
pause = RpcServer._handle_daemon_pause

def hold_acknowledgement(self, *args, **kwargs):
    (signals / 'acknowledging').touch()
    deadline = time.monotonic() + 10
    while not (signals / 'release').exists():
        if time.monotonic() >= deadline:
            raise AssertionError('test did not release acknowledgement')
        time.sleep(0.01)
    return acknowledge(self, *args, **kwargs)

async def observe_pause(self, *args, **kwargs):
    (signals / 'pausing').touch()
    return await pause(self, *args, **kwargs)

SourceCatalog.acknowledge = hold_acknowledgement
RpcServer._handle_daemon_pause = observe_pause
"""
    daemon_lane.transcript("writer-barrier", "committed before pause")
    with daemon_lane.running(setup=setup), ThreadPoolExecutor(max_workers=1) as client:
        try:
            daemon_lane.wait_for(
                (signals / "acknowledging").exists, description="held raw acknowledgement"
            )
            pause = client.submit(daemon_lane.rpc, "recall.daemon_pause")
            daemon_lane.wait_for((signals / "pausing").exists, description="pause request started")
            assert daemon_lane.rpc("recall.daemon_status")["reconciliation"]["paused"] is False
            assert daemon_lane.rpc("recall.stats")["messages"] == 0
            assert not pause.done()
        finally:
            (signals / "release").touch()
        assert pause.result(timeout=3) == {"paused": True}
        assert daemon_lane.rpc("recall.daemon_status")["reconciliation"]["paused"] is True
        assert daemon_lane.rpc("recall.stats")["messages"] == 1


def test_same_size_rewrite_is_stale_before_reconciliation_and_resets_cursor(
    daemon_lane: DaemonLane,
) -> None:
    """REQ-RECON-006/007: equal sizes cannot prove freshness or a compatible tail."""
    path = daemon_lane.transcript("rewrite", "old question")
    with daemon_lane.running():
        daemon_lane.wait_for(
            lambda: daemon_lane.session_id("rewrite") is not None,
            description="initial session",
        )
        session_id = daemon_lane.session_id("rewrite")
        original = daemon_lane.rpc("recall.show", {"session_id": session_id, "tail": 5})
        daemon_lane.rpc("recall.daemon_pause")
        stat = path.stat()
        path.write_bytes(path.read_bytes().replace(b"old question", b"new question"))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        stale = daemon_lane.rpc("recall.show", {"session_id": session_id, "tail": 5})
        assert stale["freshness"]["current"] is False
        daemon_lane.rpc("recall.daemon_resume")
        daemon_lane.wait_for(
            lambda: (
                daemon_lane.rpc("recall.show", {"session_id": session_id})["messages"][0]["content"]
                == "new question"
            ),
            description="same-size source rewrite",
        )
        delta = daemon_lane.rpc(
            "recall.show", {"session_id": session_id, "after": original["cursor"]}
        )
        assert delta["cursor_reset"] is True
        recovered = daemon_lane.rpc("recall.show", {"session_id": session_id, "tail": 5})
        assert recovered["messages"][0]["content"] == "new question"


def test_poll_refreshes_known_active_paths_between_full_inventory_scans(
    daemon_lane: DaemonLane,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A roster beyond the watch budget stays fresh without notifications or --fresh."""
    daemon_lane.config.write_text(
        daemon_lane.config.read_text().replace("interval = 1\n", "interval = 30\n")
    )
    paths = [daemon_lane.transcript(f"poll-{index:03}", "initial") for index in range(80)]
    monkeypatch.setenv("RECALL_CONFIG_PATH", str(daemon_lane.config))
    monkeypatch.setenv("RECALL_DATA_DIR", str(daemon_lane.socket.parent))
    server = RpcServer(config=AppConfig.load())

    async def populate_roster() -> None:
        try:
            result = await server._handle_daemon_run({"once": True, "embed": False}, None)
            assert result.index_summary.indexed == len(paths)
            assert result.index_summary.failed == 0
        finally:
            await server.stop()

    # Complete fixture indexing before measuring active refresh between scans.
    asyncio.run(populate_roster())
    with daemon_lane.running():
        daemon_lane.wait_for(
            lambda: (
                daemon_lane.rpc("recall.stats")["sessions"] == len(paths)
                and daemon_lane.rpc("recall.daemon_status")["reconciliation"][
                    "live_observation_ready"
                ]
            ),
            description="initial active roster",
        )
        assert daemon_lane.rpc("recall.daemon_status")["reconciliation"]["catalog_scan_complete"]
        for index in (0, 31, 64, 79):
            with paths[index].open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "type": "event_msg",
                            "payload": {
                                "type": "user_message",
                                "message": f"between-scans-{index}",
                            },
                        }
                    )
                    + "\n"
                )
        daemon_lane.wait_for(
            lambda: all(
                any(
                    row["content"] == f"between-scans-{index}"
                    for row in daemon_lane.rpc("recall.show", {"session_id": f"poll-{index:03}"})[
                        "messages"
                    ]
                )
                for index in (0, 31, 64, 79)
            ),
            description="all writes before the next full inventory scan",
        )
        assert daemon_lane.rpc("recall.stats")["messages"] == 84


@pytest.mark.parametrize("mode", ["poll", "watch"])
def test_compressed_rollouts_survive_transitions_failures_and_restart(
    daemon_lane: DaemonLane, mode: str
) -> None:
    from recall.parsers.compressed import zstd

    plain = daemon_lane.transcript("compressed", "archiveword")
    original_bytes = plain.read_bytes()
    compressed = plain.with_suffix(".jsonl.zst")
    compressed.write_bytes(zstd.compress(original_bytes))
    plain.unlink()
    unrelated = daemon_lane.transcript("neighbor", "untouched history")

    def show(session_id: str) -> dict[str, Any]:
        return daemon_lane.rpc("recall.show", {"session_id": session_id})

    def caught_up(session_id: str, count: int) -> bool:
        result = show(session_id)
        return result["freshness"]["current"] and len(result["messages"]) == count

    with daemon_lane.running(mode=mode):
        daemon_lane.wait_for(
            lambda: daemon_lane.session_id("compressed") is not None,
            description="compressed-only initial import",
        )
        session_id = daemon_lane.session_id("compressed")
        assert session_id is not None
        daemon_lane.wait_for(lambda: caught_up(session_id, 1), description="compressed currentness")
        before = show(session_id)
        first_message_id = before["messages"][0]["id"]
        assert before["source_path"] == str(plain)
        cursor = before["cursor"]

        # Materialize before append, as the Codex writer does. Plain wins even
        # while the compressed sibling still contains an older snapshot.
        plain.write_bytes(
            original_bytes
            + b'{"type":"event_msg","payload":{"type":"agent_message","message":"appendword"}}\n'
        )
        daemon_lane.wait_for(lambda: caught_up(session_id, 2), description="materialized append")
        appended = show(session_id)
        assert appended["messages"][0]["id"] == first_message_id
        assert daemon_lane.rpc("recall.stats")["sessions"] == 2
        delta = daemon_lane.rpc("recall.show", {"session_id": session_id, "after": cursor})
        assert delta["cursor_reset"] is False

        complete_bytes = plain.read_bytes()
        compressed.write_bytes(zstd.compress(complete_bytes))
        plain.unlink()
        daemon_lane.wait_for(lambda: caught_up(session_id, 2), description="cold recompression")
        assert show(session_id)["messages"] == appended["messages"]

        compressed.write_bytes(zstd.compress(complete_bytes)[:-1])
        daemon_lane.wait_for(
            lambda: not show(session_id)["freshness"]["current"],
            description="broken compressed capture is visibly stale",
        )
        failed = daemon_lane.rpc("recall.daemon_run", {"once": True, "embed": False})
        assert failed["index_summary"]["failed"] >= 1
        assert show(session_id)["messages"] == appended["messages"]

        compressed.write_bytes(
            zstd.compress(complete_bytes.replace(b"archiveword", b"rewriteword"))
        )
        daemon_lane.wait_for(lambda: caught_up(session_id, 2), description="repaired rewrite")
        rewritten = show(session_id)
        assert rewritten["messages"][0]["content"] == "rewriteword"
        reset = daemon_lane.rpc("recall.show", {"session_id": session_id, "after": cursor})
        assert reset["cursor_reset"] is True
        assert daemon_lane.rpc("recall.stats")["sessions"] == 2
        assert unrelated.read_bytes()

    with daemon_lane.running(mode=mode):
        daemon_lane.wait_for(lambda: caught_up(session_id, 2), description="restart persistence")
        assert daemon_lane.session_id("compressed") == session_id
        assert show(session_id)["messages"] == rewritten["messages"]
        assert daemon_lane.rpc("recall.stats")["messages"] == 3


@pytest.mark.parametrize("mode", ["watch", "poll"])
@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "never-seen"])
@pytest.mark.parametrize("kind", ["pipe", "directory"])
def test_non_regular_transcripts_preserve_history_and_do_not_block_the_daemon(
    daemon_lane: DaemonLane, mode: str, indexed: bool, kind: str
) -> None:
    path = daemon_lane.transcript("one", "preserved question")
    other = daemon_lane.transcript("two", "independent question")
    alias = daemon_lane.root.parent / "retained.pipe"
    with daemon_lane.running(mode=mode) as process:
        daemon_lane.wait_for(
            lambda: daemon_lane.rpc("recall.stats")["messages"] == 2,
            description="initial history committed",
        )
        identity = daemon_lane.session_id("one")
        before = daemon_lane.rpc("recall.show", {"session_id": identity})
        saved = path.read_bytes()
        if indexed:
            path.unlink()
        else:
            path = daemon_lane.root / "rollout-never-seen.jsonl"
        if kind == "pipe":
            os.mkfifo(path)
            os.link(path, alias)
        else:
            path.mkdir()

        def observed():
            status = daemon_lane.rpc("recall.daemon_status")["reconciliation"]
            if indexed:
                return "regular file" in json.dumps(status)
            return (
                status["catalog_scan_complete"]
                and status["raw_indexing_ready"]
                and not any(json.loads(row["errors"] or "[]") for row in status["coverage"])
            )

        try:
            daemon_lane.wait_for(observed, description="per-path refusal or complete inventory")
            stored = daemon_lane.rpc("recall.show", {"session_id": identity})
            assert {key: value for key, value in stored.items() if key != "freshness"} == {
                key: value for key, value in before.items() if key != "freshness"
            }
            with other.open("a") as stream:
                stream.write(
                    '{"type":"event_msg","payload":{"type":"user_message",'
                    '"message":"later independent append"}}\n'
                )
            daemon_lane.wait_for(
                lambda: daemon_lane.rpc("recall.stats")["messages"] == 3,
                description="another source continues indexing",
            )
            assert daemon_lane.rpc("recall.daemon_status")["daemon_pid"] == process.pid
            if kind == "pipe":
                path.unlink()
            else:
                path.rmdir()
            path.write_bytes(saved)
            daemon_lane.wait_for(
                lambda: daemon_lane.rpc("recall.daemon_status")["reconciliation"]["pending"] == 0,
                description="restored regular source reconciled",
            )
            if indexed:
                daemon_lane.wait_for(
                    lambda: daemon_lane.rpc("recall.show", {"session_id": identity})["freshness"][
                        "current"
                    ],
                    description="restored transcript current",
                )
            else:
                daemon_lane.wait_for(
                    lambda: daemon_lane.rpc("recall.stats")["sessions"] == 3,
                    description="restored never-seen transcript indexed",
                )
            path.unlink()
            indexed = True
            if kind == "pipe":
                os.mkfifo(path)
            else:
                path.mkdir()
            daemon_lane.wait_for(observed, description="special source present at shutdown")
            process.terminate()
            assert process.wait(timeout=10) == 0
        finally:
            # Release the original inode even if a red assertion precedes restore.
            if kind == "pipe":
                descriptor = os.open(alias, os.O_RDWR | os.O_NONBLOCK)
                os.close(descriptor)


@pytest.mark.parametrize("mode", ["watch", "poll"])
def test_matching_directory_does_not_block_unrelated_absence(
    daemon_lane: DaemonLane, mode: str
) -> None:
    old = daemon_lane.transcript("old", "deleted history")
    daemon_lane.transcript("kept", "retained history")
    with daemon_lane.running(mode=mode):
        daemon_lane.wait_for(
            lambda: daemon_lane.rpc("recall.stats")["sessions"] == 2, description="initial history"
        )
        identity = daemon_lane.session_id("old")
        (daemon_lane.root / "rollout-cache.jsonl").mkdir()
        old.unlink()

        def reconciled():
            status = daemon_lane.rpc("recall.daemon_status")["reconciliation"]
            return (
                status["catalog_scan_complete"]
                and status["raw_indexing_ready"]
                and status["keyword_search_ready"]
                and any(row["missing"] == 1 for row in status["coverage"])
            )

        daemon_lane.wait_for(reconciled, description="unrelated deletion reconciled with readiness")
        assert daemon_lane.rpc("recall.show", {"session_id": identity})["messages"]
