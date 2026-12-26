"""The daemon's looks find what a walk would, as soon as a walk every period did."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import pytest
from lane_harness import build_lane
from recall.core.config import AppConfig, SourceConfig
from recall.core.source_path import SourcePath
from recall.db.source_files import HeldTranscript, SourceCatalog, SourceFile, source_key
from recall.parsers import SessionParser, all_parsers
from recall.services import coordinator, rpc_server, source_view
from recall.services.live_session_set import LiveSessionSet
from recall.services.rpc_server import RpcServer
from recall.services.source_view import SourceLook, SourceView
from watchdog.observers.api import BaseObserver

LOOK_SECONDS = 0.3


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RpcServer]:
    server = build_lane(tmp_path, monkeypatch).server
    monkeypatch.setattr(rpc_server, "_INVENTORY_RESCAN_SECONDS_MAX", LOOK_SECONDS)
    # Every file event is lost, so only a look or a walk can find a change.
    monkeypatch.setattr(BaseObserver, "dispatch_events", lambda _self, events: events.get())
    yield server
    asyncio.run(server.stop())


def configure(server: RpcServer, monkeypatch: pytest.MonkeyPatch, config: AppConfig) -> None:
    server._config = config
    monkeypatch.setattr(server, "_load_runtime_config", lambda: config)


def projects() -> Path:
    return Path.home() / ".claude" / "projects"


def write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n", encoding="utf-8")
    os.utime(path, (1, 1))
    return path


async def eventually(condition: Callable[[], Awaitable[bool]], *, seconds: float = 10) -> None:
    async with asyncio.timeout(seconds):
        while not await condition():
            await asyncio.sleep(0.02)


def with_inventory(server: RpcServer, scenario: Callable[[], Awaitable[None]]) -> None:
    async def run() -> None:
        inventory = asyncio.create_task(server._run_inventory_loop())
        try:
            await eventually(lambda: asyncio.sleep(0, result=server._inventory_complete))
            await scenario()
        finally:
            server._shutdown_event.set()
            inventory.cancel()
            with suppress(asyncio.CancelledError):
                await inventory

    asyncio.run(run())


async def catalogued(server: RpcServer, path: Path) -> SourceFile | None:
    source_path = str(path.resolve())
    return await server._run_readonly(
        lambda conn: SourceCatalog(conn, clock=time.time).get("claude_code", source_path)
    )


async def scan_is_ready(server: RpcServer) -> bool:
    status = (await server._handle_daemon_status({}, None))["reconciliation"]
    return status["catalog_scan_complete"] and all(
        root["scan_current_process"] for root in status["coverage"]
    )


@pytest.mark.parametrize("cause", ["another scan was cut short", "the clock stepped back"])
def test_a_root_whose_scan_does_not_count_is_scanned_again(server: RpcServer, cause: str) -> None:
    """Readiness must not wait for the hourly walk (REQ-DAEMON-079)."""
    write(projects() / "a" / "a.jsonl")
    if cause == "the clock stepped back":
        server._process_started_at = time.time() + 1.5

    async def scenario() -> None:
        if cause == "another scan was cut short":
            await eventually(lambda: scan_is_ready(server))
            await server._writer_call(
                lambda: server._database.call(
                    "fixture",
                    lambda conn: SourceCatalog(conn, clock=time.time).start_scan(
                        "claude_code", str(projects().resolve()), time.time()
                    ),
                ),
                "scan that never finishes",
            )
        assert not await scan_is_ready(server)
        await eventually(lambda: scan_is_ready(server))

    with_inventory(server, scenario)


def test_what_appears_behind_a_link_is_found(server: RpcServer) -> None:
    """No directory of the tree changes when a link's target does (REQ-RECON-031)."""
    outside = Path.home() / "outside"
    outside.mkdir()
    (outside / "target").write_text("", encoding="utf-8")
    write(projects() / "a" / "a.jsonl")
    (projects() / "a" / "pointer").symlink_to(outside / "target")

    async def scenario() -> None:
        (outside / "target").unlink()
        behind = write(outside / "target" / "behind.jsonl")

        async def found() -> bool:
            return await catalogued(server, behind) is not None

        await eventually(found)

    with_inventory(server, scenario)


def test_a_source_that_cannot_be_read_does_not_stop_the_others(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    volume = Path.home() / "volume"
    volume.mkdir()
    configure(
        server,
        monkeypatch,
        replace(server._config, sources={"codex": SourceConfig(roots=(volume / "sessions",))}),
    )

    async def scenario() -> None:
        assert await scan_is_ready(server)
        volume.chmod(0)
        try:

            async def reported() -> bool:
                assert server._inventory_error is None
                return not await scan_is_ready(server)

            await eventually(reported)
            imported = write(projects() / "b" / "b.jsonl")

            async def found() -> bool:
                assert server._inventory_error is None
                return await catalogued(server, imported) is not None

            await eventually(found)
        finally:
            volume.chmod(0o700)

    with_inventory(server, scenario)


class Counted:
    """How many walks and looks the daemon made."""

    def __init__(self, server: RpcServer, monkeypatch: pytest.MonkeyPatch) -> None:
        self.walks = self.looks = 0
        prepare, look = coordinator.prepare_raw_cycle, server._look

        def walk(*args, **kwargs):
            self.walks += kwargs["source"].value == "claude_code"
            return prepare(*args, **kwargs)

        async def counted_look(cfg: AppConfig, *, files: bool):
            self.looks += files
            return await look(cfg, files=files)

        monkeypatch.setattr(coordinator, "prepare_raw_cycle", walk)
        monkeypatch.setattr(server, "_look", counted_look)

    async def rests(self) -> None:
        """Wait for three looks in a row that ask for no walk."""

        async def resting() -> bool:
            walks, looks = self.walks, self.looks
            await eventually(lambda: asyncio.sleep(0, result=self.looks >= looks + 3))
            return self.walks == walks

        await eventually(resting, seconds=15)


async def unreadable_folders(server: RpcServer) -> dict[str, object]:
    return (await server._handle_daemon_status({}, None))["reconciliation"]["unreadable_folders"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_an_unreadable_folder_is_named_and_does_not_keep_the_daemon_walking(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    hidden = write(projects() / "locked" / "hidden.jsonl")
    departed = write(projects() / "open" / "departed.jsonl")
    counted = Counted(server, monkeypatch)
    locked = hidden.parent

    async def is_missing(path: Path) -> bool:
        row = await catalogued(server, path)
        assert row is not None
        return row.missing

    async def scenario() -> None:
        await eventually(lambda: scan_is_ready(server))
        assert await unreadable_folders(server) == {"count": 0, "first_path": None}
        behind = write(locked / "behind.jsonl")
        locked.chmod(0)
        try:

            async def named() -> bool:
                return await unreadable_folders(server) == {
                    "count": 1,
                    "first_path": str(locked.resolve()),
                }

            await eventually(named)
            departed.unlink()
            await counted.rests()
            assert not await scan_is_ready(server)
            imported = write(projects() / "open" / "imported.jsonl")

            async def found() -> bool:
                return await catalogued(server, imported) is not None

            await eventually(found)
            assert not await is_missing(hidden)
            assert not await is_missing(departed)
        finally:
            locked.chmod(0o700)
        await eventually(lambda: scan_is_ready(server))
        assert await catalogued(server, behind) is not None
        assert not await is_missing(hidden)
        assert await is_missing(departed)
        assert await unreadable_folders(server) == {"count": 0, "first_path": None}
        await counted.rests()

    with_inventory(server, scenario)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_shared_unreadable_folder_is_counted_once_across_sources(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sources hitting the same locked folder count it once and keep separate ownership."""
    shared = Path.home() / "shared"
    locked = shared / "locked"
    write(locked / "hidden.jsonl")
    other_root = Path.home() / "other-codex"
    other_root.mkdir()
    configure(
        server,
        monkeypatch,
        replace(
            server._config,
            sources={
                "claude_code": SourceConfig(roots=(shared,)),
                "codex": SourceConfig(roots=(shared,)),
            },
        ),
    )

    async def scenario() -> None:
        await eventually(lambda: scan_is_ready(server))
        locked.chmod(0)
        try:
            await eventually(
                lambda: asyncio.sleep(
                    0,
                    result=(
                        len(server._unreadable_folders.get("claude_code", ())) == 1
                        and len(server._unreadable_folders.get("codex", ())) == 1
                    ),
                )
            )
            assert await unreadable_folders(server) == {
                "count": 1,
                "first_path": str(locked.resolve()),
            }
            # Moving one source away clears only that source's record; the other still reports it.
            configure(
                server,
                monkeypatch,
                replace(
                    server._config,
                    sources={
                        "claude_code": SourceConfig(roots=(shared,)),
                        "codex": SourceConfig(roots=(other_root,)),
                    },
                ),
            )
            await eventually(
                lambda: asyncio.sleep(
                    0, result=len(server._unreadable_folders.get("codex", ())) == 0
                )
            )
            assert await unreadable_folders(server) == {
                "count": 1,
                "first_path": str(locked.resolve()),
            }
        finally:
            locked.chmod(0o700)

    with_inventory(server, scenario)


def test_a_refused_entry_is_tried_again_without_walks(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = write(projects() / "a" / "a.jsonl")
    unknown = projects() / "a" / "pipe.jsonl"
    counted = Counted(server, monkeypatch)

    async def error_of(path: Path) -> str | None:
        row = await catalogued(server, path)
        return None if row is None else row.last_error

    async def scenario() -> None:
        os.mkfifo(unknown)
        refused.unlink()
        os.mkfifo(refused)

        async def recorded() -> bool:
            return "regular file" in (await error_of(refused) or "")

        await eventually(recorded)
        await counted.rests()
        assert await catalogued(server, unknown) is None
        walks = counted.walks
        unknown.unlink()
        write(unknown)

        async def found() -> bool:
            return await catalogued(server, unknown) is not None

        await eventually(found)
        assert counted.walks <= walks + 1

    with_inventory(server, scenario)


def test_a_transcript_whose_sidecar_cannot_be_used_grows_without_walks(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = write(projects() / "a" / "session" / "subagents" / "agent-1.jsonl")
    agent.with_name("agent-1.meta.json").mkdir()
    counted = Counted(server, monkeypatch)

    async def scenario() -> None:
        await counted.rests()
        row = await catalogued(server, agent)
        assert row is not None and row.last_error is not None
        walks = counted.walks
        agent.write_text("{}\n{}\n", encoding="utf-8")

        async def grown() -> bool:
            row = await catalogued(server, agent)
            assert row is not None and row.signature is not None
            return row.signature.size == agent.stat().st_size

        await eventually(grown)
        await counted.rests()
        assert counted.walks == walks

    with_inventory(server, scenario)


@pytest.mark.parametrize("root", ["absent", "under a file", "a file"])
def test_a_root_that_is_not_a_folder_does_not_keep_the_daemon_walking(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    place = Path.home() / "place"
    if root != "absent":
        place.write_text("", encoding="utf-8")
    configured = place if root == "a file" else place / "sessions"
    configure(
        server,
        monkeypatch,
        replace(
            server._config,
            sources={"claude_code": SourceConfig(roots=(projects(), configured))},
        ),
    )
    counted = Counted(server, monkeypatch)

    async def scenario() -> None:
        await counted.rests()
        if root != "absent":
            place.unlink()
        appeared = write(configured / "p" / "p.jsonl")

        async def found() -> bool:
            return await catalogued(server, appeared) is not None

        await eventually(found)
        await eventually(lambda: scan_is_ready(server))

    with_inventory(server, scenario)


def test_a_transcript_replaced_by_a_directory_is_left_to_walks(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced = write(projects() / "a" / "a.jsonl")
    walked: list[object] = []
    prepare = coordinator.prepare_raw_cycle

    def counted(*args, **kwargs):
        walked.append(kwargs["source"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(coordinator, "prepare_raw_cycle", counted)

    async def scenario() -> None:
        first = len(walked)
        replaced.unlink()
        replaced.mkdir()

        async def refused() -> bool:
            row = await catalogued(server, replaced)
            return row is not None and row.last_error is not None and len(walked) > first

        await eventually(refused)

    with_inventory(server, scenario)


def watching(
    server: RpcServer,
    monkeypatch: pytest.MonkeyPatch,
    scenario: Callable[[LiveSessionSet], Awaitable[None]],
) -> None:
    """Run inventory and discovery together, events lost and observation debounced away."""
    configure(
        server,
        monkeypatch,
        replace(
            server._config,
            daemon=replace(server._config.daemon, live_discovery_interval=1, debounce=600),
        ),
    )

    async def run() -> None:
        runtime = await server._construct_watch_runtime()
        drain = server._start_watch_mode(runtime)
        try:
            await scenario(runtime.live_set)
        finally:
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain
            await server._stop_watch_mode(runtime)

    with_inventory(server, run)


def test_a_session_no_event_named_is_promoted_within_the_discovery_interval(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-DAEMON-045: the sweep sees the disk, not what the inventory last recorded."""
    monkeypatch.setattr(rpc_server, "_INVENTORY_RESCAN_SECONDS_MAX", 30)

    async def scenario(live: LiveSessionSet) -> None:
        await asyncio.sleep(1.5)
        session = write(projects() / "a" / "session.jsonl")
        os.utime(session)

        async def promoted() -> bool:
            return str(session.resolve()) in live.paths()

        # One interval, plus the sweep itself on a busy machine.
        await eventually(promoted, seconds=3)

    watching(server, monkeypatch, scenario)


def test_the_inventory_and_the_discovery_sweep_share_their_looks(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each reads every directory and transcript, so two sets would double the idle cost."""
    monkeypatch.setattr(rpc_server, "_INVENTORY_RESCAN_SECONDS_MAX", 1)
    looks: list[float] = []
    look = server._look

    async def counted(cfg: AppConfig, *, files: bool):
        if files:
            looks.append(time.monotonic())
        return await look(cfg, files=files)

    monkeypatch.setattr(server, "_look", counted)

    async def scenario(_live: LiveSessionSet) -> None:
        await asyncio.sleep(2)
        looks.clear()
        await asyncio.sleep(4.5)
        assert 2 <= len(looks) <= 5

    watching(server, monkeypatch, scenario)


def test_a_look_beside_a_walk_does_not_cost_another_walk(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a large tree a walk takes seconds, long enough for the sweep's look to start in it."""
    write(projects() / "a" / "a.jsonl")
    walks: list[str] = []
    walk = server._walk_source

    async def walk_beside_a_look(cfg: AppConfig, parser: SessionParser, *, epoch: int):
        walks.append(parser.source.value)
        await server._look_after(server._latest_look)
        return await walk(cfg, parser, epoch=epoch)

    monkeypatch.setattr(server, "_walk_source", walk_beside_a_look)

    async def scenario() -> None:
        await asyncio.sleep(5 * LOOK_SECONDS)
        assert sorted(walks) == sorted(set(walks))

    with_inventory(server, scenario)


@pytest.mark.parametrize("departure", ["deleted", "renamed"])
@pytest.mark.parametrize("cataloged_by", ["an event", "an index request"])
def test_a_transcript_cataloged_between_looks_can_leave_before_the_next(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, cataloged_by: str, departure: str
) -> None:
    """The look must miss what the catalog holds, not only what the last look listed."""
    monkeypatch.setattr(rpc_server, "_INVENTORY_RESCAN_SECONDS_MAX", 2)
    write(projects() / "a" / "a.jsonl")

    async def scenario() -> None:
        brief = write(projects() / "a" / "brief.jsonl")
        if cataloged_by == "an event":
            runtime = await server._construct_watch_runtime()
            await server._observe_watch_paths(runtime, (str(brief.resolve()),))
        else:
            requested = SourcePath("claude_code", str(brief.resolve()))
            await server._observe_requested_sources((requested,), server._config, None)
        row = await catalogued(server, brief)
        assert row is not None and not row.missing
        if departure == "deleted":
            brief.unlink()
        else:
            brief.rename(brief.with_name("renamed.jsonl"))

        async def retired() -> bool:
            row = await catalogued(server, brief)
            return row is not None and row.missing

        await eventually(retired, seconds=8)

    with_inventory(server, scenario)


def test_a_directory_reported_during_a_look_is_kept_when_that_look_ends(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The sweep's look can be older than the report the inventory wakes for."""
    monkeypatch.setattr(rpc_server, "_INVENTORY_RESCAN_SECONDS_MAX", 30)
    write(projects() / "a" / "a.jsonl")
    began, release = threading.Event(), threading.Event()
    look_at = source_view.look_at

    def held_open(
        view: SourceView | None, held: Mapping[str, HeldTranscript], *, files: bool = True
    ) -> SourceLook:
        found = look_at(view, held, files=files)
        if files and view is not None and view.source == "claude_code":
            began.set()
            assert release.wait(10)
        return found

    async def scenario() -> None:
        runtime = await server._construct_watch_runtime()
        server._watch_runtime = runtime
        monkeypatch.setattr(source_view, "look_at", held_open)
        sweep = asyncio.create_task(server._look_after(server._latest_look))
        await asyncio.to_thread(began.wait, 10)
        reported = write(projects() / "b" / "reported.jsonl")
        runtime.topology.mark()
        server._inventory_wakeup.set()
        # Long enough for a look at directories alone, were it not to wait its turn.
        await asyncio.sleep(1.5)
        release.set()
        await sweep

        async def settled() -> bool:
            return await catalogued(server, reported) is not None and not runtime.topology.pending()

        await eventually(settled)
        await asyncio.sleep(1.5)
        parser = next(p for p in all_parsers({}) if p.source.value == "claude_code")
        view = server._source_views.get(parser, database_epoch=server._database_epoch)
        assert view is not None and reported.parent.resolve() in view.scope.directories
        assert server._inventory_error is None
        assert "reconciliation inventory failed" not in caplog.text

    with_inventory(server, scenario)


@pytest.mark.parametrize("hidden_by", ["checkpoint contention", "a root out of scope", "a claim"])
def test_work_that_cannot_be_served_does_not_postpone_a_retry(
    server: RpcServer, hidden_by: str
) -> None:
    """An active session's retry is due in 2 s; older work is due and refused (REQ-RECON-003)."""
    root = projects()
    blocked, active = write(root / "h" / "blocked.jsonl"), write(root / "h" / "active.jsonl")
    retry_at = time.time() + 2

    def pending(path: Path, *, at: float, mtime_ns: int, under: str) -> None:
        def seed(conn) -> None:
            conn.execute(
                "UPDATE source_files SET last_error = 'x', next_retry_at = ?, mtime_ns = ?,"
                " root_path = ? WHERE source_path = ?",
                [at, mtime_ns, under, str(path.resolve())],
            )

        server._database.call("fixture", seed)

    def settle_all(conn) -> None:
        conn.execute(
            "UPDATE source_files SET committed_generation = desired_generation,"
            " committed_offset = size, last_error = NULL"
        )

    async def scenario() -> None:
        catalogue = asyncio.create_task(server._run_inventory_loop())
        await eventually(lambda: asyncio.sleep(0, result=server._inventory_complete))
        catalogue.cancel()
        with suppress(asyncio.CancelledError):
            await catalogue
        server._database.call("fixture", settle_all)
        here = str(root.resolve())
        out_of_scope = hidden_by == "a root out of scope"
        pending(blocked, at=0, mtime_ns=1, under="/elsewhere" if out_of_scope else here)
        pending(active, at=retry_at, mtime_ns=time.time_ns(), under=here)
        if hidden_by == "checkpoint contention":
            server._checkpoint_contention_retries = 1
        elif hidden_by == "a claim":
            key = source_key("claude_code", str(blocked.resolve()))
            row = await catalogued(server, blocked)
            assert row is not None
            server._raw_claims[key] = server._reserve_raw_preparation(row, historical=True)

        assert not await server._serve_raw_turn()

        assert server._raw_retry_at == pytest.approx(retry_at)

    asyncio.run(scenario())


def test_a_retry_that_fell_due_while_the_host_slept_is_served(
    server: RpcServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timers stop in a sleep and the wall clock does not."""
    monkeypatch.setattr(rpc_server, "_RAW_CLOCK_CHECK_SECONDS", 0.2)
    path = projects() / "proj" / "live.jsonl"
    wall = time.time

    def fail_for_long(conn) -> None:
        SourceCatalog(conn, clock=lambda: wall() + 200).fail(
            "claude_code", str(path.resolve()), "transient"
        )

    async def retried() -> bool:
        row = await catalogued(server, path)
        return row is not None and row.last_error is None

    async def scenario() -> None:
        poll = asyncio.create_task(server._run_reconciliation_poll_loop())
        try:
            await eventually(lambda: asyncio.sleep(0, result=server._inventory_complete))
            await eventually(retried)
            server._database.call("fixture", fail_for_long)
            server._raw_wakeup.set()
            await eventually(lambda: asyncio.sleep(0, result=server._raw_retry_at is not None))
            assert not await retried()
            monkeypatch.setattr(time, "time", lambda: wall() + 3600)
            await eventually(retried)
        finally:
            server._shutdown_event.set()
            await poll

    asyncio.run(scenario())


def test_every_catalog_writer_advances_database_version_and_invalidates_look_cache(
    server: RpcServer,
) -> None:
    """Every writer to `source_files` or `reconciliation_roots` invalidates the look snapshot."""
    import duckdb
    from recall.services.coordinator import capture_path
    from recall.services.source_view import Explained, Unexplained

    transcript = write(projects() / "p" / "a.jsonl")
    source = "claude_code"
    resolved_path = str(transcript.resolve())
    key = source_key(source, resolved_path)
    root_path = str(projects().resolve())

    async def scenario() -> None:
        # Quiet look #1 populates snapshot; quiet look #2 reuses the exact same snapshot object.
        await server._look(server._config, files=True)
        snap1 = server._catalog_snapshot
        assert snap1 is not None
        await server._look(server._config, files=True)
        assert server._catalog_snapshot is snap1

        parser = next(p for p in all_parsers(server._config.sources) if p.source.value == source)
        root, path, signature = capture_path(parser, transcript)

        writers: list[tuple[str, Callable[[duckdb.DuckDBPyConnection], object]]] = [
            (
                "observe",
                lambda conn: SourceCatalog(conn, clock=time.time).observe(
                    source, root, path, signature
                ),
            ),
            (
                "observe_batch",
                lambda conn: SourceCatalog(conn, clock=time.time).observe_batch(
                    [(source, root, path, signature)]
                ),
            ),
            (
                "bind_session",
                lambda conn: SourceCatalog(conn, clock=time.time).bind_session(
                    source, path, "sess-1"
                ),
            ),
            (
                "acknowledge",
                lambda conn: SourceCatalog(conn, clock=time.time).acknowledge(
                    source, path, 1, 0, "0" * 64
                ),
            ),
            ("fail", lambda conn: SourceCatalog(conn, clock=time.time).fail(source, path, "err")),
            (
                "defer_unsupported",
                lambda conn: SourceCatalog(conn, clock=time.time).defer_unsupported(
                    source, path, {}, parser_revision="rev1", expected_generation=1
                ),
            ),
            (
                "force_reconcile",
                lambda conn: SourceCatalog(conn, clock=time.time).force_reconcile(source, path),
            ),
            (
                "retry_now",
                lambda conn: SourceCatalog(conn, clock=time.time).retry_now(source, path),
            ),
            (
                "raw_sql_update",
                lambda conn: (
                    conn.execute(
                        "UPDATE source_files SET normalization_checkpoint = NULL "
                        "WHERE source_key = ?",
                        [key],
                    ),
                    None,
                )[1],
            ),
            (
                "start_scan",
                lambda conn: SourceCatalog(conn, clock=time.time).start_scan(
                    source, root_path, time.time()
                ),
            ),
            (
                "record_scan",
                lambda conn: SourceCatalog(conn, clock=time.time).record_scan(
                    source,
                    root_path,
                    started_at=time.time(),
                    finished_at=time.time(),
                    discovered_count=1,
                    failures=[],
                    complete=True,
                ),
            ),
            (
                "reassign_roots",
                lambda conn: SourceCatalog(conn, clock=time.time).reassign_roots(
                    [(key, "/elsewhere")]
                ),
            ),
            (
                "mark_missing",
                lambda conn: SourceCatalog(conn, clock=time.time).mark_missing([key]),
            ),
        ]

        for name, writer in writers:
            before_token = server._database.snapshot_token()
            before_snap = server._catalog_snapshot
            assert before_token is not None and before_snap is not None
            server._database.call(f"test_writer:{name}", writer)
            after_token = server._database.snapshot_token()
            assert after_token is not None and after_token > before_token, name
            look = await server._look(server._config, files=True)
            assert server._catalog_snapshot is not before_snap, name
            if name == "reassign_roots":
                assert isinstance(look.sources[source], Unexplained), name
                # Restore original root so mark_missing runs against an owned row.
                server._database.call(
                    "restore_root",
                    lambda conn: SourceCatalog(conn, clock=time.time).reassign_roots(
                        [(key, root_path)]
                    ),
                )
            elif name == "mark_missing":
                found = look.sources[source]
                assert isinstance(found, Explained) and resolved_path in found.due, name

        # A write that raises or rolls back still leaves the generation even and advanced.
        before_err = server._database.snapshot_token()
        assert before_err is not None and before_err % 2 == 0
        with pytest.raises(RuntimeError, match="boom"):
            server._database.call(
                "test_writer:raises", lambda _conn: (_ for _ in ()).throw(RuntimeError("boom"))
            )
        after_err = server._database.snapshot_token()
        assert after_err is not None and after_err % 2 == 0 and after_err > before_err

    with_inventory(server, scenario)


def test_previously_indexed_transcript_in_skipped_folder_stays_searchable_and_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transcript indexed before a skip rule stays searchable and does not trigger walks."""
    import json

    from recall.core.types import Source
    from recall.parsers.claude_code import ClaudeCodeParser
    from recall.parsers.discovery import ALL_DIRECTORIES
    from recall.services.source_view import Explained

    server = build_lane(tmp_path, monkeypatch).server
    root = projects()
    skipped_transcript = root / "proj-1" / "sess-1" / "tool-results" / "legacy.jsonl"
    skipped_transcript.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "type": "user",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": "xylophone_legacy_skipped_token"}],
        },
        "uuid": "legacy-msg-1",
        "timestamp": "2026-09-07T18:05:00Z",
        "sessionId": "legacy-skipped-session",
        "cwd": "/home/dev/project",
    }
    skipped_transcript.write_text(json.dumps(record) + "\n", encoding="utf-8")
    normal_record = {
        **record,
        "message": {"role": "user", "content": [{"type": "text", "text": "ordinary session"}]},
        "uuid": "normal-msg-1",
        "sessionId": "normal-session",
    }
    normal = root / "proj-1" / "normal.jsonl"
    normal.write_text(json.dumps(normal_record) + "\n", encoding="utf-8")

    async def scenario() -> None:
        try:
            # 1. Simulate an older release without the skip rule: index everything.
            original_rule = ClaudeCodeParser.directory_rule
            monkeypatch.setattr(ClaudeCodeParser, "directory_rule", ALL_DIRECTORIES)
            await server._handle_index({"embed": False, "source": "claude_code"}, None)
            legacy_row = await catalogued(server, skipped_transcript)
            assert legacy_row is not None and legacy_row.session_id is not None

            # 2. Restore the current skip rule (skipping `tool-results`) and walk.
            monkeypatch.setattr(ClaudeCodeParser, "directory_rule", original_rule)
            parser = next(
                p for p in all_parsers(server._config.sources) if p.source is Source.CLAUDE_CODE
            )
            unsupported = await server._walk_source(
                server._config, parser, epoch=server._database_epoch
            )
            assert unsupported is None

            # 3. Stored content of the legacy skipped transcript stays searchable.
            results = await server._handle_search(
                {"query": "xylophone_legacy_skipped_token", "mode": "keyword"}, None
            )
            assert [item.session_id for item in results] == [legacy_row.session_id]

            # 4. Subsequent looks stay Explained with nothing due (no repeated full walk).
            for _ in range(2):
                look = await server._look(server._config, files=True)
                found = look.sources[Source.CLAUDE_CODE.value]
                assert isinstance(found, Explained)
                assert found.due == ()
        finally:
            await server.stop()

    asyncio.run(scenario())
