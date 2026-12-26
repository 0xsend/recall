"""Commit coalescing and bounded reader flush contracts."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from lane_harness import UNWATCHED_SESSION, WATCHED_SESSION, Lane, build_lane
from recall.core.source_path import SourcePath
from recall.db.source_files import SourceCatalog, source_key
from recall.services.reconciler import Coalescer
from recall.services.rpc_server import ClientConnection


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Lane]:
    lane = build_lane(tmp_path, monkeypatch)
    yield lane
    asyncio.run(lane.server.stop())


def _inject_clock(lane: Lane) -> list[float]:
    now = [100.0]
    lane.server._commit_coalescer = Coalescer(clock=lambda: now[0])
    return now


async def _observe_coalesced(lane: Lane, path: Path) -> None:
    await lane.server._observe_known_sources(
        lane.server._config,
        (SourcePath("claude_code", str(path)),),
        epoch=lane.server._database_epoch,
        coalesce=True,
    )


def test_coalesced_appends_wait_for_window_then_commit_once(lane: Lane) -> None:
    now = _inject_clock(lane)
    lane.append(lane.watched, "coalesced-first-line", uuid="coalesced-first-line")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        # Held in coalescer: raw turn serves nothing yet.
        assert not await lane.server._serve_raw_turn()
        lane.append(lane.watched, "coalesced-second-line", uuid="coalesced-second-line")
        now[0] = 104.0
        await _observe_coalesced(lane, lane.watched)
        assert not await lane.server._serve_raw_turn()

        # Quiet window (5 s from 104 -> 109) elapses; both lines commit in one turn.
        now[0] = 109.0
        assert await lane.server._serve_raw_turn()
        assert not await lane.server._serve_raw_turn()

        contents = await lane.server._run_readonly(
            lambda conn: [
                row[0]
                for row in conn.execute(
                    "SELECT content FROM message_state "
                    "WHERE content IN ('coalesced-first-line', 'coalesced-second-line') "
                    "ORDER BY content"
                ).fetchall()
            ]
        )
        assert contents == ["coalesced-first-line", "coalesced-second-line"]

    asyncio.run(scenario())


def test_show_flushes_only_the_requested_coalesced_session(lane: Lane) -> None:
    _inject_clock(lane)
    lane.append(lane.watched, "show-flush-watched", uuid="show-flush-watched")
    lane.append(lane.unwatched, "show-flush-unwatched", uuid="show-flush-unwatched")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        await _observe_coalesced(lane, lane.unwatched)

        result = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        texts = [m["content"] for m in result["messages"]]
        assert "show-flush-watched" in texts

        # Unwatched session stays held in coalescer until its own tick or reader.
        unwatched_key = source_key("claude_code", str(lane.unwatched))
        assert lane.server._commit_coalescer.is_held(unwatched_key)

    asyncio.run(scenario())


def test_search_flushes_coalesced_writes_before_reading(lane: Lane) -> None:
    _inject_clock(lane)
    lane.append(lane.watched, "unique_coalesce_search_needle", uuid="search-needle-1")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        result = await lane.server._handle_search(
            {"query": "unique_coalesce_search_needle", "mode": "keyword"}, None
        )
        hits = result["results"] if isinstance(result, dict) else result
        assert any("unique_coalesce_search_needle" in str(hit) for hit in hits)

    asyncio.run(scenario())


def test_live_flushes_coalesced_writes_before_reading(lane: Lane) -> None:
    _inject_clock(lane)
    lane.append(lane.watched, "unique_coalesce_live_line", uuid="live-line-1")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        result = await lane.server._handle_live({"all": True}, None)
        sessions = result["sessions"]
        watched_rows = [
            s for s in sessions if s.source_session_id == WATCHED_SESSION or s.id == WATCHED_SESSION
        ]
        assert watched_rows
        assert watched_rows[0].freshness.current
        assert "unique_coalesce_live_line" in str(watched_rows[0].turn)

    asyncio.run(scenario())


def test_pause_blocks_reader_flush_and_resume_commits_waiting_writes(lane: Lane) -> None:
    now = _inject_clock(lane)
    lane.append(lane.watched, "paused-waiting-line", uuid="paused-waiting-line")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        await lane.server._handle_daemon_pause({}, None)

        # While paused, show must not commit the waiting line.
        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        assert "paused-waiting-line" not in [m["content"] for m in shown["messages"]]

        # Resume and advance past the coalescing window -> commits cleanly.
        await lane.server._handle_daemon_resume({}, None)
        now[0] = 115.0
        assert await lane.server._serve_raw_turn()
        shown_after = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        assert "paused-waiting-line" in [m["content"] for m in shown_after["messages"]]

    asyncio.run(scenario())


def test_graceful_shutdown_flushes_coalesced_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane = build_lane(tmp_path, monkeypatch)
    _inject_clock(lane)
    lane.append(lane.watched, "shutdown-waiting-line", uuid="shutdown-waiting-line")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        assert lane.server._commit_coalesced_paths
        await lane.server.stop()

    asyncio.run(scenario())

    # Fresh read directly from DuckDB after shutdown confirms nothing was lost.
    import duckdb

    conn = duckdb.connect(str(lane.server._config.db_path), read_only=True)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM message_state WHERE content = 'shutdown-waiting-line'"
        ).fetchone()
        assert row is not None and row[0] == 1
    finally:
        conn.close()


def test_crash_with_coalesced_writes_retains_durable_pending_row(lane: Lane) -> None:
    """Clearing in-memory coalescer (simulating SIGKILL) leaves durable pending state in catalog."""
    _inject_clock(lane)
    lane.append(lane.watched, "crash-waiting-line", uuid="crash-waiting-line")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        # Simulate crash: in-memory coalescer state is lost.
        lane.server._coalesce_clear()

        # Durable source_files still records desired_generation > committed_generation.
        row = await lane.server._run_readonly(
            lambda conn: SourceCatalog(conn, clock=lambda: 200.0).get(
                "claude_code", str(lane.watched)
            )
        )
        assert row is not None
        assert row.desired_generation > row.committed_generation

        # Next turn after restart commits the waiting line immediately.
        assert await lane.server._serve_raw_turn()
        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        assert "crash-waiting-line" in [m["content"] for m in shown["messages"]]

    asyncio.run(scenario())


def test_show_follow_bypasses_coalescer_and_flushes_on_subscribe(lane: Lane) -> None:
    _inject_clock(lane)
    lane.append(lane.watched, "follow-waiting-line", uuid="follow-waiting-line")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        key = source_key("claude_code", str(lane.watched))
        assert lane.server._commit_coalescer.is_held(key)

        with lane.server._session_indexed.subscribe(str(lane.watched)):
            # Active follower bypasses coalescing immediately.
            assert key in lane.server._coalesce_bypass_keys()
            assert (
                lane.server._commit_coalescer.waiting(bypass=lane.server._coalesce_bypass_keys())
                == ()
            )
            assert await lane.server._serve_raw_turn()

        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        assert "follow-waiting-line" in [m["content"] for m in shown["messages"]]
        assert UNWATCHED_SESSION != WATCHED_SESSION

    asyncio.run(scenario())


def test_write_between_capture_and_commit_is_never_stranded(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes appended after prepare_raw_sources_on captures still commit with no further write."""
    from recall.services import coordinator

    now = _inject_clock(lane)
    lane.append(lane.watched, "mid-commit-first", uuid="mid-commit-first")
    original_prepare = coordinator.prepare_raw_sources_on
    injected = False

    def prepare_then_append(selected, parsers, **kwargs):
        nonlocal injected
        result = original_prepare(selected, parsers, **kwargs)
        if not injected and selected[0].source_path == str(lane.watched):
            injected = True
            # Append new bytes AFTER capture finished, BEFORE commit runs.
            lane.append(lane.watched, "mid-commit-second", uuid="mid-commit-second")
        return result

    monkeypatch.setattr(coordinator, "prepare_raw_sources_on", prepare_then_append)

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        now[0] = 110.0
        assert await lane.server._serve_raw_turn()
        assert injected

        # Active observation sees the file grew past committed_offset and re-marks coalescer.
        now[0] = 111.0
        await _observe_coalesced(lane, lane.watched)
        now[0] = 116.0
        assert await lane.server._serve_raw_turn()

        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        texts = [m["content"] for m in shown["messages"]]
        assert "mid-commit-first" in texts
        assert "mid-commit-second" in texts

    asyncio.run(scenario())


def test_write_observed_while_commit_in_flight_keeps_newer_mark(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mark recorded while a prior commit is running is not erased by that commit."""
    from recall.services import coordinator

    now = _inject_clock(lane)
    lane.append(lane.watched, "inflight-first", uuid="inflight-first")
    original_commit = lane.server._commit_raw_sources
    injected = False

    def commit_with_concurrent_append(prepared, config, request, *, scope):
        nonlocal injected
        result = original_commit(prepared, config, request, scope=scope)
        if not injected:
            injected = True
            lane.append(lane.watched, "inflight-second", uuid="inflight-second")
        return result

    monkeypatch.setattr(lane.server, "_commit_raw_sources", commit_with_concurrent_append)

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        now[0] = 110.0
        assert await lane.server._serve_raw_turn()
        assert injected

        # Second write is observed, held, and committed on its own tick with no further write.
        now[0] = 111.0
        await _observe_coalesced(lane, lane.watched)
        key = source_key("claude_code", str(lane.watched))
        assert lane.server._commit_coalescer.is_held(key)
        now[0] = 116.0
        assert await lane.server._serve_raw_turn()

        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        texts = [m["content"] for m in shown["messages"]]
        assert "inflight-first" in texts
        assert "inflight-second" in texts
        assert coordinator is not None

    asyncio.run(scenario())


def test_failed_commit_retries_without_stranding(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient preparation failure falls back to durable retry backoff without stranding."""
    from recall.services import coordinator

    now = _inject_clock(lane)
    lane.append(lane.watched, "retry-after-fail", uuid="retry-after-fail")
    original_prepare = coordinator.prepare_raw_sources_on
    fail_once = True

    def flaky_prepare(selected, parsers, **kwargs):
        nonlocal fail_once
        if fail_once and selected[0].source_path == str(lane.watched):
            fail_once = False
            raise RuntimeError("transient parse failure")
        return original_prepare(selected, parsers, **kwargs)

    monkeypatch.setattr(coordinator, "prepare_raw_sources_on", flaky_prepare)

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        now[0] = 110.0
        # First turn fails during preparation; coalescer key was consumed on claim.
        with pytest.raises(RuntimeError, match="transient parse failure"):
            await lane.server._serve_raw_turn()
        key = source_key("claude_code", str(lane.watched))
        assert not lane.server._commit_coalescer.is_held(key)

        # Next turn succeeds immediately because durable desired_generation > committed_generation.
        assert await lane.server._serve_raw_turn()
        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        assert "retry-after-fail" in [m["content"] for m in shown["messages"]]

    asyncio.run(scenario())


def test_replaced_source_while_coalesced_commits_new_content(lane: Lane) -> None:
    """Replacing the transcript file (new inode) while held commits the replacement cleanly."""
    now = _inject_clock(lane)
    lane.append(lane.watched, "before-replace", uuid="before-replace")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        # Replace the file atomically via a new inode with updated content.
        original_text = lane.watched.read_text(encoding="utf-8")
        replaced_tmp = lane.watched.with_suffix(".jsonl.tmp")
        replaced_tmp.write_text(
            original_text.replace("before-replace", "after-atomic-replace"),
            encoding="utf-8",
        )
        replaced_tmp.replace(lane.watched)

        now[0] = 110.0
        assert await lane.server._serve_raw_turn()
        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        texts = [m["content"] for m in shown["messages"]]
        assert "after-atomic-replace" in texts
        assert "before-replace" not in texts

    asyncio.run(scenario())


def test_flush_orders_most_recently_written_first() -> None:
    now = [10.0]
    coalescer = Coalescer(clock=lambda: now[0])
    coalescer.mark("older", fingerprint=(1, 10))
    now[0] = 12.0
    coalescer.mark("middle", fingerprint=(2, 20))
    now[0] = 14.0
    coalescer.mark("newest", fingerprint=(3, 30))
    assert coalescer.ordered_keys() == ("newest", "middle", "older")
    assert coalescer.flush() == ("newest", "middle", "older")


class _RecordingClient:
    def __init__(self) -> None:
        self.notifications: list[tuple[str, dict[str, object]]] = []

    async def send_notification(self, method: str, params: dict[str, object]) -> None:
        self.notifications.append((method, params))

    def as_connection(self) -> ClientConnection:
        return cast(ClientConnection, self)


def test_search_notifies_when_flush_budget_expires_with_sessions_waiting(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the bounded reader flush ends with sessions still waiting, search says so."""
    from recall.services import rpc_server

    now = _inject_clock(lane)
    lane.append(lane.unwatched, "missed_unflushed_needle_xyz", uuid="unflushed-needle-1")
    lane.append(lane.watched, "flushed_newer_line_xyz", uuid="flushed-newer-1")

    original_index = lane.server._index_sessions_now
    gate = asyncio.Event()
    started = asyncio.Event()

    async def gated_index(paths, **kwargs):
        started.set()
        await gate.wait()
        return await original_index(paths, **kwargs)

    monkeypatch.setattr(lane.server, "_index_sessions_now", gated_index)
    monkeypatch.setattr(rpc_server, "_COALESCE_READER_FLUSH_SECONDS", 0.05)

    client = _RecordingClient()

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.unwatched)
        now[0] = 101.0
        await _observe_coalesced(lane, lane.watched)

        # Both sessions are still waiting when the 0.05 s budget expires (1 in-flight + 1 held).
        hits = await lane.server._handle_search(
            {"query": "missed_unflushed_needle_xyz", "mode": "keyword"},
            client.as_connection(),
        )
        assert hits == []
        assert started.is_set()
        flush_notices = [p for m, p in client.notifications if m == "flush_incomplete"]
        assert flush_notices == [{"waiting_sessions": 2, "window_seconds": 10}]

        status_during = await lane.server._handle_daemon_status({}, None)
        assert status_during["reconciliation"]["coalesced_pending"] == 2

        # Release the first in-flight commit and wait for it to finish; 1 session remains held.
        gate.set()
        for _ in range(50):
            if not lane.server._flushing_coalesced:
                break
            await asyncio.sleep(0.01)
        assert not lane.server._flushing_coalesced

        # Pause so the second search leaves the remaining 1 session waiting.
        await lane.server._handle_daemon_pause({}, None)
        client2 = _RecordingClient()
        hits2 = await lane.server._handle_search(
            {"query": "missed_unflushed_needle_xyz", "mode": "keyword"},
            client2.as_connection(),
        )
        assert hits2 == []
        assert [p for m, p in client2.notifications if m == "flush_incomplete"] == [
            {"waiting_sessions": 1, "window_seconds": 10}
        ]
        status_one = await lane.server._handle_daemon_status({}, None)
        assert status_one["reconciliation"]["coalesced_pending"] == 1

        # Resume and restore normal budget: search flushes the remaining session, finds the line,
        # and emits no flush_incomplete notice.
        await lane.server._handle_daemon_resume({}, None)
        monkeypatch.setattr(rpc_server, "_COALESCE_READER_FLUSH_SECONDS", 1.0)
        client3 = _RecordingClient()
        hits3 = await lane.server._handle_search(
            {"query": "missed_unflushed_needle_xyz", "mode": "keyword"},
            client3.as_connection(),
        )
        assert any("missed_unflushed_needle_xyz" in str(hit) for hit in hits3)
        assert [p for m, p in client3.notifications if m == "flush_incomplete"] == []
        status_clear = await lane.server._handle_daemon_status({}, None)
        assert status_clear["reconciliation"]["coalesced_pending"] == 0

    asyncio.run(scenario())


def test_show_and_live_notify_on_incomplete_flush_while_list_and_stats_stay_silent(
    lane: Lane,
) -> None:
    """show and live emit flush_incomplete with true counts; list and stats do not flush."""
    _inject_clock(lane)
    lane.append(lane.watched, "paused-show-live-line", uuid="paused-show-live-1")
    lane.append(lane.unwatched, "paused-other-live-line", uuid="paused-show-live-2")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        await _observe_coalesced(lane, lane.unwatched)
        await lane.server._handle_daemon_pause({}, None)

        show_client = _RecordingClient()
        shown = await lane.server._handle_show(
            {"session_id": WATCHED_SESSION},
            show_client.as_connection(),
        )
        assert shown["freshness"].current is False
        assert shown["freshness"].lag_bytes and shown["freshness"].lag_bytes > 0
        assert [p for m, p in show_client.notifications if m == "flush_incomplete"] == [
            {"waiting_sessions": 1, "window_seconds": 10}
        ]

        live_client = _RecordingClient()
        live_resp = await lane.server._handle_live(
            {"all": True},
            live_client.as_connection(),
        )
        assert [p for m, p in live_client.notifications if m == "flush_incomplete"] == [
            {"waiting_sessions": 2, "window_seconds": 10}
        ]
        watched_row = next(
            s
            for s in live_resp["sessions"]
            if s.source_session_id == WATCHED_SESSION or s.id == WATCHED_SESSION
        )
        assert watched_row.freshness.current is False
        assert watched_row.freshness.lag_bytes and watched_row.freshness.lag_bytes > 0

        # list and stats do not flush and emit no flush_incomplete notice.
        list_client = _RecordingClient()
        await lane.server._handle_list({}, list_client.as_connection())
        assert list_client.notifications == []

        stats_client = _RecordingClient()
        await lane.server._handle_stats({}, stats_client.as_connection())
        assert stats_client.notifications == []

        # Resume and flush cleanly: show and live are quiet when nothing remains waiting.
        await lane.server._handle_daemon_resume({}, None)
        quiet_show_client = _RecordingClient()
        shown_after = await lane.server._handle_show(
            {"session_id": WATCHED_SESSION},
            quiet_show_client.as_connection(),
        )
        assert shown_after["freshness"].current is True
        assert quiet_show_client.notifications == []

    asyncio.run(scenario())


def test_search_project_scope_flushes_matching_project_without_flushing_others(
    lane: Lane, tmp_path: Path
) -> None:
    """A --project search flushes matching coalesced sessions first and leaves others held."""
    now = _inject_clock(lane)
    alpha_repo = tmp_path / "repo-alpha"
    beta_repo = tmp_path / "repo-beta"
    (alpha_repo / ".git").mkdir(parents=True)
    (beta_repo / ".git").mkdir(parents=True)

    # Point each transcript's cwd at its own real git repo so parsed git_repo is distinct.
    lane.unwatched.write_text(
        lane.unwatched.read_text(encoding="utf-8").replace("/home/dev/project", str(alpha_repo)),
        encoding="utf-8",
    )
    lane.watched.write_text(
        lane.watched.read_text(encoding="utf-8").replace("/home/dev/project", str(beta_repo)),
        encoding="utf-8",
    )

    async def scenario() -> None:
        # Commit the repo paths first so both sessions are already indexed with distinct git_repo.
        await lane.server._index_sessions_now(
            (
                SourcePath("claude_code", str(lane.unwatched)),
                SourcePath("claude_code", str(lane.watched)),
            ),
            allow_stored_read=True,
        )

        # Now append new lines to both; mark alpha older and beta newer.
        # Without project scoping, beta would flush first.
        lane.append(lane.unwatched, "alpha_project_needle_99", uuid="alpha-proj-1")
        lane.append(lane.watched, "beta_project_newer_99", uuid="beta-proj-1")
        await _observe_coalesced(lane, lane.unwatched)
        now[0] = 101.0
        await _observe_coalesced(lane, lane.watched)

        client = _RecordingClient()
        hits = await lane.server._handle_search(
            {"query": "alpha_project_needle_99", "project": "repo-alpha", "mode": "keyword"},
            client.as_connection(),
        )
        assert any("alpha_project_needle_99" in str(hit) for hit in hits)
        # No waiting sessions remain in alpha's scope -> no notice.
        assert client.notifications == []
        # Beta's newer write was untouched and remains held in the coalescer.
        beta_key = source_key("claude_code", str(lane.watched))
        assert lane.server._commit_coalescer.is_held(beta_key)

    asyncio.run(scenario())


def test_reader_flush_during_raw_selection_never_touches_coalescer_off_loop(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader flush concurrent with raw selection must not race on coalescer state."""
    import threading

    from recall.services import coordinator

    _inject_clock(lane)
    lane.append(lane.watched, "concurrent-flush-watched", uuid="concurrent-flush-1")
    lane.append(lane.unwatched, "concurrent-flush-unwatched", uuid="concurrent-flush-2")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        await _observe_coalesced(lane, lane.unwatched)

        loop_thread = threading.current_thread()
        waiting_threads: list[threading.Thread] = []
        orig_waiting = lane.server._commit_coalescer.waiting

        def checked_waiting(*args, **kwargs):
            waiting_threads.append(threading.current_thread())
            return orig_waiting(*args, **kwargs)

        monkeypatch.setattr(lane.server._commit_coalescer, "waiting", checked_waiting)

        entered_select = asyncio.Event()
        release_select = threading.Event()
        loop = asyncio.get_running_loop()
        orig_due = SourceCatalog.due_work
        orig_select = coordinator.select_raw_sources

        def paused_due(self, *args, **kwargs):
            loop.call_soon_threadsafe(entered_select.set)
            assert release_select.wait(5.0)
            return orig_due(self, *args, **kwargs)

        def paused_select(*args, **kwargs):
            loop.call_soon_threadsafe(entered_select.set)
            assert release_select.wait(5.0)
            return orig_select(*args, **kwargs)

        monkeypatch.setattr(SourceCatalog, "due_work", paused_due)
        monkeypatch.setattr(coordinator, "select_raw_sources", paused_select)

        turn_task = asyncio.create_task(lane.server._serve_raw_turn())
        await asyncio.wait_for(entered_select.wait(), timeout=5.0)
        # While selection is running on the writer thread, flush one session on the event loop.
        flush_task = asyncio.create_task(
            lane.server._flush_coalesced(
                paths=(SourcePath("claude_code", str(lane.watched)),),
                timeout=2.0,
            )
        )
        # Let _flush_coalesced mutate _commit_coalescer/_commit_coalesced_paths before releasing.
        await asyncio.sleep(0.05)
        release_select.set()
        await asyncio.gather(turn_task, flush_task)

        assert waiting_threads, "expected _serve_raw_turn to snapshot coalescer waiting set"
        assert all(t is loop_thread for t in waiting_threads), (
            "coalescer state was read off the event loop thread"
        )
        # The flushed session committed cleanly; the other stays held.
        assert not lane.server._commit_coalescer.is_held(
            source_key("claude_code", str(lane.watched))
        )
        assert lane.server._commit_coalescer.is_held(source_key("claude_code", str(lane.unwatched)))

    asyncio.run(scenario())
