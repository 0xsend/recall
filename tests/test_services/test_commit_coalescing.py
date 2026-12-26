"""Commit coalescing and bounded reader flush contracts."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from lane_harness import (
    HANG_TIMEOUT_SECONDS,
    UNWATCHED_SESSION,
    WATCHED_SESSION,
    Lane,
    build_lane,
)
from recall.core.source_path import SourcePath
from recall.db.source_files import SourceCatalog, source_key
from recall.services.reconciler import Coalescer
from recall.services.rpc_server import ClientConnection
from recall.services.watcher import build_live_watch_runtime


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
    lane.append(lane.unwatched, "shutdown-waiting-line-2", uuid="shutdown-waiting-line-2")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        await _observe_coalesced(lane, lane.unwatched)
        assert len(lane.server._commit_coalesced_paths) == 2
        await lane.server.stop()
        assert lane.server._coalesced_waiting_count() == 0

    asyncio.run(scenario())

    # Fresh read directly from DuckDB after shutdown confirms nothing was lost.
    import duckdb

    conn = duckdb.connect(str(lane.server._config.db_path), read_only=True)
    try:
        rows = [
            row[0]
            for row in conn.execute(
                "SELECT content FROM message_state "
                "WHERE content IN ('shutdown-waiting-line', 'shutdown-waiting-line-2') "
                "ORDER BY content"
            ).fetchall()
        ]
        assert rows == ["shutdown-waiting-line", "shutdown-waiting-line-2"]
    finally:
        conn.close()


def test_shutdown_after_signal_flushes_coalesced_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signal/RPC shutdown sets _shutdown_event before stop(); waiting lines still flush."""
    lane = build_lane(tmp_path, monkeypatch)
    _inject_clock(lane)
    lane.append(lane.watched, "signal-waiting-line-1", uuid="signal-waiting-line-1")
    lane.append(lane.unwatched, "signal-waiting-line-2", uuid="signal-waiting-line-2")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        await _observe_coalesced(lane, lane.unwatched)
        assert len(lane.server._commit_coalesced_paths) == 2
        lane.server.request_shutdown()
        await lane.server.stop()

    asyncio.run(scenario())

    import duckdb

    conn = duckdb.connect(str(lane.server._config.db_path), read_only=True)
    try:
        rows = [
            row[0]
            for row in conn.execute(
                "SELECT content FROM message_state "
                "WHERE content IN ('signal-waiting-line-1', 'signal-waiting-line-2') "
                "ORDER BY content"
            ).fetchall()
        ]
        assert rows == ["signal-waiting-line-1", "signal-waiting-line-2"]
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


@pytest.mark.parametrize("cached_idle", [False, True])
def test_resumed_writer_commits_before_the_next_look(lane: Lane, cached_idle: bool) -> None:
    """A write each second leaves no debounce gap. No discovery or inventory runs."""
    now = _inject_clock(lane)

    class Clock:
        def monotonic(self) -> float:
            return now[0]

        def wall(self) -> float:
            return lane.now.timestamp() + now[0] - 100

    runtime = build_live_watch_runtime(config=lane.server._config, clock=Clock())
    path = str(lane.watched)

    async def scenario() -> None:
        if cached_idle:
            assert not await lane.server._serve_raw_turn()
            assert lane.server._empty_raw_schedule is not None
        lane.server._raw_wakeup.clear()
        for second in range(3):
            now[0] = 100.0 + second
            text = f"resumed-{second}"
            lane.append(lane.watched, text, uuid=text)
            runtime.handler.on_modified(SimpleNamespace(src_path=path))
        due = tuple(runtime.queue.ready(now[0]))
        assert due == (path,)
        await lane.server._observe_watch_paths(runtime, due)
        assert lane.server._raw_wakeup.is_set()
        # The active poll can arrive before selection, especially in a burst.
        now[0] += 1
        lane.append(lane.watched, "resumed-3", uuid="resumed-3")
        await _observe_coalesced(lane, lane.watched)
        assert await lane.server._serve_raw_turn()
        assert await lane.server._run_readonly(
            lambda conn: conn.execute(
                "SELECT count(*) FROM message_state WHERE content LIKE 'resumed-%'"
            ).fetchone()
        ) == (4,)

        now[0] += 1
        lane.append(lane.watched, "later", uuid="later")
        runtime.handler.on_modified(SimpleNamespace(src_path=path))
        assert runtime.next_ready_in() == lane.server._config.daemon.debounce

    asyncio.run(scenario())


def test_watch_skips_redundant_db_writes_while_coalesced_and_commits_all_lines(
    lane: Lane,
) -> None:
    """Subsequent watch events for a held session skip DB writes; commit takes latest disk state."""
    now = _inject_clock(lane)

    async def scenario() -> None:
        runtime = await lane.server._construct_watch_runtime()
        # First write persists to source_files and enters coalescer.
        lane.append(lane.watched, "watch-skip-1", uuid="watch-skip-1")
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))
        key = source_key("claude_code", str(lane.watched))
        assert lane.server._commit_coalescer.is_held(key)
        token_after_first = lane.server._database.snapshot_token()
        assert token_after_first is not None

        # Second and third writes while held skip DB writes (snapshot_token unchanged).
        lane.append(lane.watched, "watch-skip-2", uuid="watch-skip-2")
        now[0] = 102.0
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))
        assert lane.server._database.snapshot_token() == token_after_first

        lane.append(lane.watched, "watch-skip-3", uuid="watch-skip-3")
        now[0] = 104.0
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))
        assert lane.server._database.snapshot_token() == token_after_first

        # Once the quiet window expires, one commit ingests all three lines from disk.
        now[0] = 109.5
        assert await lane.server._serve_raw_turn()
        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        texts = [m["content"] for m in shown["messages"]]
        assert "watch-skip-1" in texts
        assert "watch-skip-2" in texts
        assert "watch-skip-3" in texts

    asyncio.run(scenario())


def test_unreported_append_between_capture_and_commit_found_without_walk(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An append after capture with no watch event is found by active observation, not the walk."""
    from contextlib import suppress

    from recall.services import coordinator, rpc_server

    now = _inject_clock(lane)
    monkeypatch.setattr(rpc_server, "_ACTIVE_OBSERVATION_SECONDS", 0.01)
    original_prepare = coordinator.prepare_raw_sources_on
    injected = False

    def prepare_then_silent_append(selected, parsers, **kwargs):
        nonlocal injected
        result = original_prepare(selected, parsers, **kwargs)
        if not injected and selected[0].source_path == str(lane.watched):
            injected = True
            # Append after capture finishes with NO watch event and NO manual observation.
            lane.append(lane.watched, "silent-after-capture", uuid="silent-after-capture")
        return result

    monkeypatch.setattr(coordinator, "prepare_raw_sources_on", prepare_then_silent_append)

    async def scenario() -> None:
        runtime = await lane.server._construct_watch_runtime()
        lane.append(lane.watched, "held-first", uuid="held-first")
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))
        # Second write skipped in DB while held.
        lane.append(lane.watched, "held-second", uuid="held-second")
        now[0] = 102.0
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))

        # Commit takes held-first + held-second; silent-after-capture lands after capture.
        now[0] = 110.0
        assert await lane.server._serve_raw_turn()
        assert injected

        # Active observation loop (not the hourly walk) notices the unreported bytes.
        active_task = asyncio.create_task(lane.server._run_active_observation_loop())
        try:
            key = source_key("claude_code", str(lane.watched))
            async with asyncio.timeout(3.0):
                while not lane.server._commit_coalescer.is_held(key):
                    await asyncio.sleep(0.01)
        finally:
            active_task.cancel()
            with suppress(asyncio.CancelledError):
                await active_task

        # Advance coalescer and commit the silently appended line.
        now[0] = 120.0
        assert await lane.server._serve_raw_turn()
        shown = await lane.server._handle_show({"session_id": WATCHED_SESSION}, None)
        texts = [m["content"] for m in shown["messages"]]
        assert "held-first" in texts
        assert "held-second" in texts
        assert "silent-after-capture" in texts

    asyncio.run(scenario())


def test_coalesced_watch_and_single_commit_do_not_spoil_raw_wakeup(lane: Lane) -> None:
    """Coalesced watch events set _schedule_wakeup, not _raw_wakeup; last commit stays quiet."""
    now = _inject_clock(lane)

    async def scenario() -> None:
        runtime = await lane.server._construct_watch_runtime()
        lane.server._raw_wakeup.clear()
        lane.server._schedule_wakeup.clear()

        lane.append(lane.watched, "quiet-wake-1", uuid="quiet-wake-1")
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))
        assert not lane.server._raw_wakeup.is_set()
        assert lane.server._schedule_wakeup.is_set()

        # Re-observing an unchanged file sets neither wakeup.
        lane.server._raw_wakeup.clear()
        lane.server._schedule_wakeup.clear()
        await lane.server._observe_watch_paths(runtime, (str(lane.watched),))
        assert not lane.server._raw_wakeup.is_set()

        # Committing the sole due source leaves _raw_wakeup clear (no empty rescan).
        now[0] = 110.0
        lane.server._raw_wakeup.clear()
        assert await lane.server._serve_raw_turn()
        assert not lane.server._raw_wakeup.is_set()

    asyncio.run(scenario())


def test_empty_schedule_cache_invalidates_on_every_state_change(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty-schedule cache misses on coalescer, retry, claim, pause, and config changes."""
    import time as time_mod
    from dataclasses import replace

    now = _inject_clock(lane)

    async def scenario() -> None:
        # 1. Populate cache when nothing is due.
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        cached_token = lane.server._empty_raw_schedule[1]
        # Second call reuses the cache without advancing write_generation.
        assert not await lane.server._serve_raw_turn()
        assert lane.server._database.snapshot_token() == cached_token

        # 2. Coalescer expiry invalidates cache (claimed_set shrinks) and commits.
        lane.append(lane.watched, "cache-coalesce", uuid="cache-coalesce")
        await _observe_coalesced(lane, lane.watched)
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        now[0] = 110.0
        assert await lane.server._serve_raw_turn()

        # 3. Retry deadline expiry invalidates cache.
        lane.append(lane.watched, "cache-retry", uuid="cache-retry")
        await _observe_coalesced(lane, lane.watched)
        key = source_key("claude_code", str(lane.watched))
        lane.server._coalesce_consume(key)
        future_retry = time_mod.time() + 60.0
        await lane.server._writer_call(
            lambda: lane.server._database.call(
                "fixture",
                lambda conn: conn.execute(
                    "UPDATE source_files SET next_retry_at = ? WHERE source_key = ?",
                    [future_retry, key],
                ).fetchall(),
            ),
            "set retry",
        )
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        assert lane.server._empty_raw_schedule[6] == future_retry
        with monkeypatch.context() as mp:
            mp.setattr(time_mod, "time", lambda: future_retry + 1.0)
            assert await lane.server._serve_raw_turn()

        # 4. Claim ending invalidates cache (claimed_set shrinks) and commits.
        lane.append(lane.watched, "cache-claim", uuid="cache-claim")
        await _observe_coalesced(lane, lane.watched)
        lane.server._coalesce_consume(key)
        lane.server._raw_claims[key] = lane.server._reserve_raw_preparation(
            await lane.server._run_readonly(
                lambda conn: SourceCatalog(conn, clock=time_mod.time).get(
                    "claude_code", str(lane.watched)
                )
            ),
            historical=False,
        )
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        reservation = lane.server._raw_claims.pop(key)
        lane.server._release_raw_preparation(reservation)
        assert await lane.server._serve_raw_turn()

        # 5. Pause lift clears cache; config change invalidates cache key.
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        await lane.server._handle_daemon_pause({}, None)
        await lane.server._handle_daemon_resume({}, None)
        assert lane.server._empty_raw_schedule is None

        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        old_threshold = lane.server._config.daemon.live_idle_threshold
        lane.server._config = replace(
            lane.server._config,
            daemon=replace(lane.server._config.daemon, live_idle_threshold=old_threshold + 10),
        )
        token_before_cfg = lane.server._database.snapshot_token()
        assert not await lane.server._serve_raw_turn()
        assert lane.server._database.snapshot_token() != token_before_cfg

    asyncio.run(scenario())


def test_active_page_cache_invalidates_on_write_config_and_age(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active observation page cache hits while unchanged and misses on write, config, or age."""
    from contextlib import suppress
    from dataclasses import replace

    from recall.services import coordinator, rpc_server

    monkeypatch.setattr(rpc_server, "_ACTIVE_OBSERVATION_SECONDS", 0.005)
    page_calls = 0
    orig_page = coordinator.active_observation_page

    def counted_page(*args, **kwargs):
        nonlocal page_calls
        page_calls += 1
        return orig_page(*args, **kwargs)

    monkeypatch.setattr(coordinator, "active_observation_page", counted_page)

    async def run_ticks(count: int) -> None:
        ticks = 0
        orig_load = lane.server._load_runtime_config

        def counted_load():
            nonlocal ticks
            ticks += 1
            return orig_load()

        monkeypatch.setattr(lane.server, "_load_runtime_config", counted_load)
        task = asyncio.create_task(lane.server._run_active_observation_loop())
        try:
            async with asyncio.timeout(3.0):
                while ticks < count:
                    await asyncio.sleep(0.005)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            monkeypatch.setattr(lane.server, "_load_runtime_config", orig_load)

    async def scenario() -> None:
        # First tick populates cache; subsequent ticks with no writes reuse it.
        await run_ticks(4)
        assert page_calls == 1

        # Changing live_idle_threshold invalidates the cache.
        old_threshold = lane.server._config.daemon.live_idle_threshold
        lane.server._config = replace(
            lane.server._config,
            daemon=replace(lane.server._config.daemon, live_idle_threshold=old_threshold + 10),
        )
        await run_ticks(2)
        assert page_calls == 2

        # Advancing write generation invalidates the cache.
        await lane.server._writer_call(
            lambda: lane.server._database.call(
                "fixture", lambda conn: conn.execute("SELECT 1").fetchone()
            ),
            "bump generation",
        )
        await run_ticks(2)
        assert page_calls == 3

        # Expiring the active-window age invalidates the cache.
        cached = lane.server._active_page_cache
        assert cached is not None
        lane.server._active_page_cache = (
            cached[0],
            cached[1],
            cached[2],
            cached[3],
            cached[4] - rpc_server._ACTIVE_PAGE_CACHE_MAX_AGE_SECONDS - 1.0,
            cached[5],
        )
        await run_ticks(2)
        assert page_calls == 4

    asyncio.run(scenario())


def test_empty_schedule_cache_drops_on_disk_config_reload_and_pause_file_lift(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk config reload and pause-file lift drop the empty-schedule cache."""
    import os

    from recall.services.coordinator import set_paused

    _inject_clock(lane)
    config_path = lane.server._config.config_path
    config_path.parent.mkdir(parents=True, exist_ok=True)
    text_a = '[embedding.context]\nmode = "off"     \n'
    text_b = '[embedding.context]\nmode = "template"\n'
    assert len(text_a) == len(text_b)
    config_path.write_text(text_a, encoding="utf-8")
    monkeypatch.setenv("RECALL_CONFIG_PATH", str(config_path))

    async def scenario() -> None:
        # 1. Populate the empty-schedule cache under text_a.
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is not None
        assert lane.server._config.embedding.context.mode == "off"

        # 2. Overwrite config.toml in-place with the same size and simulated same stat tick.
        orig_stat = config_path.stat()
        config_path.write_text(text_b, encoding="utf-8")
        orig_stat_fn = os.stat
        target_str = str(config_path)

        def fake_stat(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            if str(p) == target_str:
                return orig_stat
            return orig_stat_fn(p, *args, **kwargs)

        token_before = lane.server._database.snapshot_token()
        with monkeypatch.context() as mp:
            mp.setattr(os, "stat", fake_stat)
            assert not await lane.server._serve_raw_turn()
        assert lane.server._config.embedding.context.mode == "template"
        # Cache was dropped by the reload, so _serve_raw_turn re-ran selection.
        assert lane.server._database.snapshot_token() != token_before

        # 3. Populate cache again, then pause and lift directly via the pause marker file.
        assert lane.server._empty_raw_schedule is not None
        set_paused(lane.server._config, True)
        assert not await lane.server._serve_raw_turn()
        assert lane.server._empty_raw_schedule is None

        set_paused(lane.server._config, False)
        token_before_lift = lane.server._database.snapshot_token()
        assert not await lane.server._serve_raw_turn()
        assert lane.server._database.snapshot_token() != token_before_lift

    asyncio.run(scenario())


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


def test_coalesced_waiting_count_deduplicates_session_in_waiting_and_in_flight(
    lane: Lane,
) -> None:
    """A session both re-marked in the coalescer and currently flushing counts once."""
    _inject_clock(lane)
    sp = SourcePath("claude_code", str(lane.watched))

    async def scenario() -> None:
        lane.append(lane.watched, "dedup-waiting-line", uuid="dedup-waiting-1")
        await _observe_coalesced(lane, lane.watched)
        lane.server._flushing_coalesced.add(sp)
        try:
            assert lane.server._coalesced_waiting_count() == 1
            assert lane.server._coalesced_waiting_count(paths=(sp,)) == 1
            assert lane.server._coalesced_waiting_count(source="claude_code") == 1
        finally:
            lane.server._flushing_coalesced.discard(sp)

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


def test_search_flushes_noticed_write_before_reading(lane: Lane) -> None:
    """A write noticed by the watcher but not yet observed is saved before search reads."""
    _inject_clock(lane)
    runtime = build_live_watch_runtime(config=lane.server._config, source=None)
    lane.server._watch_runtime = runtime
    lane.append(lane.watched, "noticed_stage_needle_771", uuid="noticed-stage-1")
    runtime.queue.mark_canonical(str(lane.watched.resolve()), resumed=True)

    async def scenario() -> None:
        hits = await lane.server._handle_search(
            {"query": "noticed_stage_needle_771", "mode": "keyword"},
            None,
        )
        assert any("noticed_stage_needle_771" in str(hit) for hit in hits)
        assert runtime.noticed_pending() == 0

    asyncio.run(scenario())


def test_search_flushes_observed_unheld_write_before_reading(lane: Lane) -> None:
    """A recent write observed into source_files (not held in coalescer) is saved before search."""
    _inject_clock(lane)
    lane.append(lane.watched, "observed_stage_needle_772", uuid="observed-stage-1")

    async def scenario() -> None:
        runtime = build_live_watch_runtime(config=lane.server._config, source=None)
        lane.server._watch_runtime = runtime
        runtime.queue.mark_canonical(str(lane.watched.resolve()), resumed=True)
        await lane.server._observe_known_sources(
            lane.server._config,
            (SourcePath("claude_code", str(lane.watched)),),
            epoch=lane.server._database_epoch,
            coalesce=False,
        )
        assert not lane.server._commit_coalesced_paths
        hits = await lane.server._handle_search(
            {"query": "observed_stage_needle_772", "mode": "keyword"},
            None,
        )
        assert any("observed_stage_needle_772" in str(hit) for hit in hits)

    asyncio.run(scenario())


def test_search_waits_for_in_flight_raw_turn_before_reading(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recent write already claimed by _serve_raw_turn is awaited before search reads."""
    import threading

    from recall.services import coordinator

    now = _inject_clock(lane)
    lane.append(lane.watched, "being_saved_stage_needle_773", uuid="being-saved-stage-1")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        now[0] = 109.0
        entered_prepare = asyncio.Event()
        release_prepare = threading.Event()
        loop = asyncio.get_running_loop()
        orig_prepare = coordinator.prepare_raw_sources_on

        def paused_prepare(*args, **kwargs):
            loop.call_soon_threadsafe(entered_prepare.set)
            assert release_prepare.wait(5.0)
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(coordinator, "prepare_raw_sources_on", paused_prepare)

        turn_task = asyncio.create_task(lane.server._serve_raw_turn())
        await asyncio.wait_for(entered_prepare.wait(), timeout=5.0)
        assert lane.server._saving_captured_paths

        search_task = asyncio.create_task(
            lane.server._handle_search(
                {"query": "being_saved_stage_needle_773", "mode": "keyword"},
                None,
            )
        )
        await asyncio.sleep(0.05)
        release_prepare.set()
        worked, hits = await asyncio.gather(turn_task, search_task)
        assert worked
        assert any("being_saved_stage_needle_773" in str(hit) for hit in hits)

    asyncio.run(scenario())


def test_search_project_scope_flushes_noticed_matching_project_first(
    lane: Lane, tmp_path: Path
) -> None:
    """A --project search flushes a noticed write in that project and leaves other projects held."""
    now = _inject_clock(lane)
    alpha_repo = tmp_path / "repo-alpha"
    beta_repo = tmp_path / "repo-beta"
    (alpha_repo / ".git").mkdir(parents=True)
    (beta_repo / ".git").mkdir(parents=True)
    lane.unwatched.write_text(
        lane.unwatched.read_text(encoding="utf-8").replace("/home/dev/project", str(alpha_repo)),
        encoding="utf-8",
    )
    lane.watched.write_text(
        lane.watched.read_text(encoding="utf-8").replace("/home/dev/project", str(beta_repo)),
        encoding="utf-8",
    )

    async def scenario() -> None:
        await lane.server._index_sessions_now(
            (
                SourcePath("claude_code", str(lane.unwatched)),
                SourcePath("claude_code", str(lane.watched)),
            ),
            allow_stored_read=True,
        )
        runtime = build_live_watch_runtime(config=lane.server._config, source=None)
        lane.server._watch_runtime = runtime

        # Alpha has a noticed-only write; beta has a newer coalesced write.
        lane.append(lane.unwatched, "alpha_noticed_project_needle_88", uuid="alpha-noticed-1")
        runtime.queue.mark_canonical(str(lane.unwatched.resolve()), now=100.0, resumed=True)
        lane.append(lane.watched, "beta_held_project_newer_88", uuid="beta-held-1")
        now[0] = 105.0
        await _observe_coalesced(lane, lane.watched)

        client = _RecordingClient()
        hits = await lane.server._handle_search(
            {
                "query": "alpha_noticed_project_needle_88",
                "project": "repo-alpha",
                "mode": "keyword",
            },
            client.as_connection(),
        )
        assert any("alpha_noticed_project_needle_88" in str(hit) for hit in hits)
        assert client.notifications == []
        assert lane.server._commit_coalescer.is_held(source_key("claude_code", str(lane.watched)))

    asyncio.run(scenario())


def _seed_old_transcripts(
    directory: Path, count: int, *, age_seconds: float = 172_800.0
) -> list[Path]:
    """Create `count` valid Claude Code transcripts with mtime `age_seconds` in the past."""
    import json
    import os
    import time

    old_mtime = time.time() - age_seconds
    paths: list[Path] = []
    for idx in range(count):
        sid = f"hist-session-{idx:04d}"
        path = directory / f"{sid}.jsonl"
        line = json.dumps(
            {
                "type": "user",
                "uuid": f"hist-u-{idx}",
                "sessionId": sid,
                "cwd": "/home/dev/project",
                "timestamp": "2026-01-01T00:00:00Z",
                "message": {"role": "user", "content": f"historical transcript payload {idx}"},
            }
        )
        path.write_text(line + "\n", encoding="utf-8")
        os.utime(path, (old_mtime, old_mtime))
        paths.append(path)
    return paths


def test_search_does_not_wait_or_warn_for_historical_backlog(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Historical catch-up pending or being saved must not stall search or emit flush_incomplete."""
    import threading
    import time

    from recall.services import coordinator

    _inject_clock(lane)
    old_paths = _seed_old_transcripts(lane.watched.parent, 250)
    targets = tuple(SourcePath("claude_code", str(p)) for p in old_paths)

    async def scenario() -> None:
        await lane.server._observe_known_sources(
            lane.server._config,
            targets,
            epoch=lane.server._database_epoch,
            coalesce=False,
        )

        entered_prepare = asyncio.Event()
        release_prepare = threading.Event()
        loop = asyncio.get_running_loop()
        orig_prepare = coordinator.prepare_raw_sources_on

        def paused_prepare(*args, **kwargs):
            loop.call_soon_threadsafe(entered_prepare.set)
            assert release_prepare.wait(10.0)
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(coordinator, "prepare_raw_sources_on", paused_prepare)

        turn_task = asyncio.create_task(lane.server._serve_raw_turn())
        await asyncio.wait_for(entered_prepare.wait(), timeout=5.0)
        assert lane.server._raw_claims
        try:
            assert not lane.server._has_pending_writes()

            client = _RecordingClient()
            t0 = time.monotonic()
            await lane.server._handle_search(
                {"query": "no_such_historical_needle_900", "mode": "keyword"},
                client.as_connection(),
            )
            elapsed = time.monotonic() - t0
            assert elapsed < 0.8, f"search waited {elapsed:.3f}s on historical backlog"
            assert client.notifications == []

            project_client = _RecordingClient()
            t1 = time.monotonic()
            await lane.server._handle_search(
                {"query": "no_such_historical_needle_900", "project": "project", "mode": "keyword"},
                project_client.as_connection(),
            )
            elapsed_project = time.monotonic() - t1
            assert elapsed_project < 0.8, (
                f"--project search waited {elapsed_project:.3f}s on historical backlog"
            )
            assert project_client.notifications == []
        finally:
            release_prepare.set()
            await turn_task

    asyncio.run(scenario())


def test_search_finds_one_fresh_line_amid_historical_backlog(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One fresh noticed line amid hundreds of old pending transcripts is found on first search."""
    import threading

    from recall.services import coordinator

    _inject_clock(lane)
    old_paths = _seed_old_transcripts(lane.watched.parent, 250)
    targets = tuple(SourcePath("claude_code", str(p)) for p in old_paths)

    async def scenario() -> None:
        await lane.server._observe_known_sources(
            lane.server._config,
            targets,
            epoch=lane.server._database_epoch,
            coalesce=False,
        )

        entered_prepare = asyncio.Event()
        release_prepare = threading.Event()
        loop = asyncio.get_running_loop()
        orig_prepare = coordinator.prepare_raw_sources_on
        first_old_paused = False

        def paused_prepare(sources, *args, **kwargs):
            nonlocal first_old_paused
            if not first_old_paused and any("hist-session-" in s.source_path for s in sources):
                first_old_paused = True
                loop.call_soon_threadsafe(entered_prepare.set)
                assert release_prepare.wait(10.0)
            return orig_prepare(sources, *args, **kwargs)

        monkeypatch.setattr(coordinator, "prepare_raw_sources_on", paused_prepare)

        turn_task = asyncio.create_task(lane.server._serve_raw_turn())
        await asyncio.wait_for(entered_prepare.wait(), timeout=5.0)
        assert lane.server._raw_claims
        try:
            runtime = build_live_watch_runtime(config=lane.server._config, source=None)
            lane.server._watch_runtime = runtime
            lane.append(lane.watched, "fresh_amid_history_needle_901", uuid="fresh-hist-1")
            runtime.queue.mark_canonical(str(lane.watched.resolve()), resumed=True)

            client = _RecordingClient()
            hits = await lane.server._handle_search(
                {"query": "fresh_amid_history_needle_901", "mode": "keyword"},
                client.as_connection(),
            )
            assert any("fresh_amid_history_needle_901" in str(hit) for hit in hits)
            assert client.notifications == []
        finally:
            release_prepare.set()
            await turn_task

    asyncio.run(scenario())


def test_session_with_history_and_recent_write_counts_as_recent(lane: Lane) -> None:
    """A session observed via inventory while also having a noticed write counts as recent."""
    _inject_clock(lane)
    old_paths = _seed_old_transcripts(lane.watched.parent, 2)
    target_path = old_paths[0]
    other_old = old_paths[1]

    async def scenario() -> None:
        runtime = build_live_watch_runtime(config=lane.server._config, source=None)
        lane.server._watch_runtime = runtime
        lane.append(target_path, "both_history_and_recent_needle_902", uuid="both-902")
        runtime.queue.mark_canonical(str(target_path.resolve()), resumed=True)

        # Inventory look observes both files and settles the noticed mark on target_path.
        await lane.server._observe_known_sources(
            lane.server._config,
            (
                SourcePath("claude_code", str(target_path)),
                SourcePath("claude_code", str(other_old)),
            ),
            epoch=lane.server._database_epoch,
            coalesce=False,
        )

        client = _RecordingClient()
        hits = await lane.server._handle_search(
            {"query": "both_history_and_recent_needle_902", "mode": "keyword"},
            client.as_connection(),
        )
        assert any("both_history_and_recent_needle_902" in str(hit) for hit in hits)
        assert client.notifications == []

    asyncio.run(scenario())


def test_noticed_resolution_is_bounded_on_large_arrival(lane: Lane) -> None:
    """Even with 25,000 noticed arrivals, event-loop resolution stays bounded to READY_LIMIT."""
    import time

    from recall.services.reconciler import READY_LIMIT

    _inject_clock(lane)
    runtime = build_live_watch_runtime(config=lane.server._config, source=None)
    lane.server._watch_runtime = runtime
    base = str(lane.watched.parent.resolve())
    for idx in range(25_000):
        runtime.discovered.mark_canonical(f"{base}/arrival-{idx:05d}.jsonl", now=float(idx))

    t0 = time.monotonic()
    resolved = lane.server._resolve_noticed_source_paths(limit=READY_LIMIT)
    elapsed = time.monotonic() - t0
    assert len(resolved) <= READY_LIMIT
    assert elapsed < 0.5, f"bounded noticed resolution took {elapsed:.3f}s"
    newest = SourcePath("claude_code", f"{base}/arrival-24999.jsonl")
    assert newest in resolved


def test_live_never_first_indexes_unindexed_transcript(lane: Lane) -> None:
    """Neither plain `live` nor `live --fresh` indexes a transcript never stored; `search` may."""
    import json

    _inject_clock(lane)
    runtime = build_live_watch_runtime(config=lane.server._config, source=None)
    lane.server._watch_runtime = runtime

    discovered_path = lane.watched.parent / "brand-new-discovered.jsonl"
    queued_path = lane.watched.parent / "brand-new-queued.jsonl"
    for path, sid, needle in (
        (discovered_path, "brand-new-discovered", "unindexed_discovered_needle_903"),
        (queued_path, "brand-new-queued", "unindexed_queued_needle_904"),
    ):
        line = json.dumps(
            {
                "type": "user",
                "uuid": f"u-{sid}",
                "sessionId": sid,
                "cwd": "/home/dev/project",
                "timestamp": "2026-12-26T00:00:00Z",
                "message": {"role": "user", "content": f"fresh content {needle}"},
            }
        )
        path.write_text(line + "\n", encoding="utf-8")

    runtime.discovered.mark_canonical(str(discovered_path.resolve()), now=200.0)
    runtime.queue.mark_canonical(str(queued_path.resolve()), now=201.0, resumed=True)

    async def scenario() -> None:
        client = _RecordingClient()
        await lane.server._handle_live({"all": True}, client.as_connection())
        assert client.notifications == []

        # Neither unindexed transcript was first-indexed by plain `live`.
        stored = await lane.server._run_readonly(
            lambda conn: {
                row[0]
                for row in conn.execute(
                    "SELECT source_path FROM sessions WHERE source_path IN (?, ?)",
                    [str(discovered_path.resolve()), str(queued_path.resolve())],
                ).fetchall()
            }
        )
        assert stored == set()

        # `live --fresh` also does not first-index them.
        await lane.server._handle_live({"all": True, "fresh": True}, None)
        stored_after_fresh = await lane.server._run_readonly(
            lambda conn: {
                row[0]
                for row in conn.execute(
                    "SELECT source_path FROM sessions WHERE source_path IN (?, ?)",
                    [str(discovered_path.resolve()), str(queued_path.resolve())],
                ).fetchall()
            }
        )
        assert stored_after_fresh == set()

        # `search` may index a freshly written transcript and find it on the first try.
        hits = await lane.server._handle_search(
            {"query": "unindexed_queued_needle_904", "mode": "keyword"},
            None,
        )
        assert any("unindexed_queued_needle_904" in str(hit) for hit in hits)

    asyncio.run(scenario())


def test_search_project_scope_finds_older_session_behind_100_other_projects(
    lane: Lane, tmp_path: Path
) -> None:
    """100 newer other-project sessions do not hide an older waiting session of project P."""
    now = _inject_clock(lane)
    alpha_repo = tmp_path / "repo-alpha"
    (alpha_repo / ".git").mkdir(parents=True)
    lane.unwatched.write_text(
        lane.unwatched.read_text(encoding="utf-8").replace("/home/dev/project", str(alpha_repo)),
        encoding="utf-8",
    )

    async def scenario() -> None:
        await lane.server._index_sessions_now(
            (SourcePath("claude_code", str(lane.unwatched)),),
            allow_stored_read=True,
        )
        # Write and hold P's session first at t=100.
        lane.append(lane.unwatched, "alpha_behind_100_needle_901", uuid="alpha-behind-100")
        now[0] = 100.0
        await _observe_coalesced(lane, lane.unwatched)

        # Register 100 other-project sessions written AFTER P (t=101..200).
        other_paths: list[SourcePath] = []
        for idx in range(100):
            sp = SourcePath("claude_code", str(tmp_path / f"other-{idx}.jsonl"))
            other_paths.append(sp)
            now[0] = 101.0 + idx
            key = source_key(sp.source, sp.path)
            assert lane.server._commit_coalescer.mark(key, fingerprint=(idx, 1))
            lane.server._commit_coalesced_paths[key] = sp

        def insert_other_catalog(conn) -> None:
            conn.executemany(
                "INSERT INTO sessions (id, source, source_path, source_session_id) "
                "VALUES (?, 'claude_code', ?, ?)",
                [
                    (f"other-sess-{idx}", sp.path, f"other-sess-{idx}")
                    for idx, sp in enumerate(other_paths)
                ],
            )
            conn.executemany(
                "INSERT INTO session_state (session_id, git_repo, file_mtime, file_size) "
                "VALUES (?, ?, 0.0, 0)",
                [(f"other-sess-{idx}", f"repo-other-{idx}") for idx in range(len(other_paths))],
            )

        await lane.server._writer_call(
            lambda: lane.server._database.call("test:insert_others", insert_other_catalog),
            "insert other projects",
            affects_enrichment=False,
        )

        client = _RecordingClient()
        hits = await lane.server._handle_search(
            {
                "query": "alpha_behind_100_needle_901",
                "project": "repo-alpha",
                "mode": "keyword",
            },
            client.as_connection(),
        )
        assert any("alpha_behind_100_needle_901" in str(hit) for hit in hits)
        assert client.notifications == []
        # All 100 other-project sessions stay held in the coalescer.
        assert len(lane.server._commit_coalesced_paths) == 100

    asyncio.run(scenario())


def test_search_source_scope_finds_older_session_behind_100_other_source(
    lane: Lane, tmp_path: Path
) -> None:
    """100 newer sessions of another source do not hide an older waiting session of --source."""
    now = _inject_clock(lane)

    async def scenario() -> None:
        # Write and hold a claude_code session first at t=100.
        lane.append(lane.unwatched, "claude_behind_100_codex_902", uuid="claude-behind-100")
        now[0] = 100.0
        await _observe_coalesced(lane, lane.unwatched)

        # Hold 100 newer codex sessions written AFTER claude_code (t=101..200).
        for idx in range(100):
            sp = SourcePath("codex", str(tmp_path / f"codex-{idx}.jsonl"))
            now[0] = 101.0 + idx
            key = source_key(sp.source, sp.path)
            assert lane.server._commit_coalescer.mark(key, fingerprint=(idx, 1))
            lane.server._commit_coalesced_paths[key] = sp

        client = _RecordingClient()
        hits = await lane.server._handle_search(
            {
                "query": "claude_behind_100_codex_902",
                "source": "claude_code",
                "mode": "keyword",
            },
            client.as_connection(),
        )
        assert any("claude_behind_100_codex_902" in str(hit) for hit in hits)
        assert client.notifications == []
        assert len(lane.server._commit_coalesced_paths) == 100

    asyncio.run(scenario())


def _store_other_sessions(lane: Lane, outside: list[SourcePath]) -> None:
    """Catalog `outside` as already-indexed sessions of another project."""
    rows = "(SELECT unnest(?::VARCHAR[]) AS source, unnest(?::VARCHAR[]) AS path)"
    values = [[sp.source for sp in outside], [sp.path for sp in outside]]

    def insert(conn) -> None:
        conn.execute(
            "INSERT INTO sessions (id, source, source_path, source_session_id) "
            f"SELECT path, source, path, path FROM {rows}",
            values,
        )
        conn.execute(
            "INSERT INTO session_state (session_id, git_repo, file_mtime, file_size) "
            f"SELECT path, 'repo-other', 0.0, 0 FROM {rows}",
            values,
        )

    lane.server._database.call("test:insert_others", insert)


def _use_project(lane: Lane, directory: Path) -> None:
    """Make the unwatched session belong to the repository at `directory`."""
    (directory / ".git").mkdir(parents=True)
    lane.unwatched.write_text(
        lane.unwatched.read_text(encoding="utf-8").replace("/home/dev/project", str(directory)),
        encoding="utf-8",
    )


SCOPES = pytest.mark.parametrize(
    ("scope", "other_source"),
    [({"project": "repo-alpha"}, "claude_code"), ({"source": "claude_code"}, "codex")],
    ids=["project", "source"],
)
WAITING_OTHERS = pytest.mark.parametrize("others", [100, 300, 4095])


async def _search_scope(
    lane: Lane, query: str, scope: dict[str, str]
) -> tuple[bool, list[tuple[str, dict]]]:
    client = _RecordingClient()
    hits = await lane.server._handle_search(
        {"query": query, "mode": "keyword", **scope}, client.as_connection()
    )
    return any(query in str(hit) for hit in hits), client.notifications


@SCOPES
@WAITING_OTHERS
@pytest.mark.parametrize("captured", [True, False], ids=["stored", "never-stored"])
def test_scoped_search_finds_its_observed_session_behind_newer_ones(
    lane: Lane,
    tmp_path: Path,
    scope: dict[str, str],
    other_source: str,
    others: int,
    captured: bool,
) -> None:
    """Newer observed sessions outside the scope neither hide nor replace the one inside it."""
    _use_project(lane, tmp_path / "repo-alpha")
    target = SourcePath("claude_code", str(lane.unwatched.resolve()))
    outside = [SourcePath(other_source, str(tmp_path / f"o-{idx}.jsonl")) for idx in range(others)]

    async def scenario() -> None:
        await lane.server._index_sessions_now((target,), allow_stored_read=True)
        _store_other_sessions(lane, outside)
        lane.append(lane.unwatched, "observed_behind_needle", uuid="observed-behind")
        now_ns = time.time_ns()
        for sp in (target, *outside):
            lane.server._record_observed_pending(sp, captured=captured, file_mtime_ns=now_ns)

        assert await _search_scope(lane, "observed_behind_needle", scope) == (True, [])
        # Sessions outside the scope keep waiting for their own turn.
        waiting = (
            lane.server._observed_captured_pending
            if captured
            else lane.server._observed_unindexed_pending
        )
        assert len(waiting) == others

    asyncio.run(scenario())


@SCOPES
@WAITING_OTHERS
def test_scoped_search_finds_its_noticed_session_behind_newer_ones(
    lane: Lane, tmp_path: Path, scope: dict[str, str], other_source: str, others: int
) -> None:
    """Newer noticed writes outside the scope neither hide nor replace the one inside it."""
    _use_project(lane, tmp_path / "repo-alpha")
    target = SourcePath("claude_code", str(lane.unwatched.resolve()))
    directory = (
        lane.unwatched.parent if other_source == "claude_code" else tmp_path / ".codex/sessions"
    )
    outside = [
        SourcePath(other_source, str(directory.resolve() / f"o-{idx}.jsonl"))
        for idx in range(others)
    ]

    async def scenario() -> None:
        await lane.server._index_sessions_now((target,), allow_stored_read=True)
        _store_other_sessions(lane, outside)
        runtime = build_live_watch_runtime(config=lane.server._config, source=None)
        lane.server._watch_runtime = runtime
        lane.append(lane.unwatched, "noticed_behind_needle", uuid="noticed-behind")
        for idx, sp in enumerate((target, *outside)):
            runtime.queue.mark_canonical(sp.path, now=float(idx))

        assert await _search_scope(lane, "noticed_behind_needle", scope) == (True, [])

    asyncio.run(scenario())


@SCOPES
@pytest.mark.parametrize(
    ("age_seconds", "expected"), [(0, True), (172_800, False)], ids=["recent", "old"]
)
def test_scoped_search_reports_only_recent_writes_it_could_not_place(
    lane: Lane,
    tmp_path: Path,
    scope: dict[str, str],
    other_source: str,
    age_seconds: int,
    expected: bool,
) -> None:
    """A never-stored noticed file behind the cut is reported when it was just written."""
    unplaced = _seed_old_transcripts(lane.unwatched.parent, 1, age_seconds=age_seconds)[0]
    stored = [
        SourcePath(other_source, str(lane.unwatched.parent.resolve() / f"o-{idx}.jsonl"))
        for idx in range(300)
    ]

    async def scenario() -> None:
        _store_other_sessions(lane, stored)
        runtime = build_live_watch_runtime(config=lane.server._config, source=None)
        lane.server._watch_runtime = runtime
        runtime.queue.mark_canonical(str(unplaced.resolve()), now=0.0)
        for idx, sp in enumerate(stored, start=1):
            runtime.queue.mark_canonical(sp.path, now=float(idx))

        _found, notes = await _search_scope(lane, "no_such_needle", scope)
        reported = any(payload.get("uninspected_waiting") is True for _method, payload in notes)
        assert reported is expected

    asyncio.run(scenario())


@SCOPES
@pytest.mark.parametrize(
    ("age_seconds", "expected"), [(0, True), (172_800, False)], ids=["recent", "old"]
)
def test_scoped_search_reports_recent_writes_dropped_from_the_full_waiting_set(
    lane: Lane,
    tmp_path: Path,
    scope: dict[str, str],
    other_source: str,
    age_seconds: int,
    expected: bool,
) -> None:
    from recall.services.reconciler import NOTIFICATION_LIMIT

    outside = [
        SourcePath(other_source, str(tmp_path / f"o-{idx}.jsonl"))
        for idx in range(NOTIFICATION_LIMIT)
    ]
    dropped = SourcePath("claude_code", str(lane.unwatched.resolve()))

    async def scenario() -> None:
        _store_other_sessions(lane, outside)
        mtime_ns = time.time_ns() - age_seconds * 10**9
        for sp in (dropped, *outside):
            lane.server._record_observed_pending(sp, captured=True, file_mtime_ns=mtime_ns)

        _found, notes = await _search_scope(lane, "no_such_needle", scope)
        reported = any(payload.get("uninspected_waiting") is True for _method, payload in notes)
        assert reported is expected

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", [{}, {"project": "repo-alpha"}, {"source": "claude_code"}])
def test_search_during_catch_up_of_old_files_prints_no_note(
    lane: Lane, scope: dict[str, str]
) -> None:
    """Old files waiting their turn, and folders not yet walked, are not recent writes."""
    old_paths = _seed_old_transcripts(lane.watched.parent, 300)

    async def scenario() -> None:
        runtime = build_live_watch_runtime(config=lane.server._config, source=None)
        lane.server._watch_runtime = runtime
        runtime.topology.mark()
        # One recent write makes every search look at what is waiting.
        await lane.server._index_sessions_now(
            (SourcePath("claude_code", str(lane.watched)),), allow_stored_read=True
        )
        lane.append(lane.watched, "recent_beside_backlog", uuid="recent-beside-backlog")
        runtime.queue.mark_canonical(str(lane.watched.resolve()), resumed=True)
        for start in range(0, len(old_paths), 100):
            await lane.server._observe_known_sources(
                lane.server._config,
                tuple(SourcePath("claude_code", str(p)) for p in old_paths[start : start + 100]),
                epoch=lane.server._database_epoch,
            )
        _found, notes = await _search_scope(lane, "no_such_needle", scope)
        assert [method for method, _payload in notes if method == "flush_incomplete"] == []

    asyncio.run(scenario())


_FAILING_SESSION = "cannot-be-saved"


class _FailingSave:
    """A lane whose newest session has a new line that no save can store.

    `other` also has a new line, written just before, that a save can store unless
    the daemon has no capacity left for either.
    """

    def __init__(self, lane: Lane, monkeypatch: pytest.MonkeyPatch, cause: str) -> None:
        self.lane = lane
        self.other = lane.unwatched
        self.path = lane.watched.parent.parent / "locked" / "failing.jsonl"
        self.path.parent.mkdir()
        self._write("stored line of the failing session")
        self._monkeypatch = monkeypatch
        self._cause = cause
        self._mended = False
        self.attempts = 0

    @property
    def saves_other(self) -> bool:
        return self._cause != "capacity"

    @property
    def waiting(self) -> int:
        return 1 if self.saves_other else 2

    def _write(self, text: str) -> None:
        import json

        record = {
            "type": "user",
            "uuid": text,
            "sessionId": _FAILING_SESSION,
            "cwd": "/home/dev/locked",
            "timestamp": "2026-12-26T00:00:00Z",
            "message": {"role": "user", "content": text},
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    async def arrange(self, now: list[float]) -> None:
        await self.lane.server.index_session_now(self.path)
        self.lane.append(self.other, "savable_other_line", uuid="savable-other-line")
        await _observe_coalesced(self.lane, self.other)
        now[0] += 1.0
        self._write("unsavable line of the failing session")
        await _observe_coalesced(self.lane, self.path)
        self._break()

    def _break(self) -> None:
        from recall.services import coordinator

        server = self.lane.server
        if self._cause == "unreachable directory":
            self.path.parent.chmod(0)
        elif self._cause == "deleted":
            self.path.unlink()
        elif self._cause == "moved away":
            self.path.rename(self.lane.watched.parents[3] / "elsewhere.jsonl")
        elif self._cause == "unreadable file":
            self.path.chmod(0)
        elif self._cause == "capacity":
            loop = asyncio.get_running_loop()
            for index in range(256):
                server._fresh_jobs[SourcePath("claude_code", f"/busy/{index}")] = (
                    loop.create_future()
                )
        elif self._cause == "parser":
            parse = coordinator._parse_verified_source

            def failing_parse(parser: Any, path: Path, *args: Any, **kwargs: Any) -> Any:
                if path == self.path and not self._mended:
                    self.attempts += 1
                    raise ValueError("parser failure")
                return parse(parser, path, *args, **kwargs)

            self._monkeypatch.setattr(coordinator, "_parse_verified_source", failing_parse)
        else:
            assert self._cause == "turn"
            prepare = coordinator.prepare_raw_sources_on

            def failing_prepare(selected: Any, parsers: Any, **kwargs: Any) -> Any:
                if selected[0].source_path == str(self.path) and not self._mended:
                    raise RuntimeError("turn failure")
                return prepare(selected, parsers, **kwargs)

            self._monkeypatch.setattr(coordinator, "prepare_raw_sources_on", failing_prepare)

    def mend(self) -> None:
        self._mended = True
        self.path.parent.chmod(0o755)
        if self.path.exists():
            self.path.chmod(0o644)
        self.lane.server._fresh_jobs.clear()


@pytest.fixture(params=["unreachable directory", "unreadable file", "parser", "turn", "capacity"])
def failing_save(
    request: pytest.FixtureRequest, lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_FailingSave]:
    failing = _FailingSave(lane, monkeypatch, request.param)
    yield failing
    failing.mend()


def _waiting(client: _RecordingClient) -> list[object]:
    return [p["waiting_sessions"] for m, p in client.notifications if m == "flush_incomplete"]


def test_search_answers_when_one_session_cannot_be_saved(failing_save: _FailingSave) -> None:
    now = _inject_clock(failing_save.lane)

    async def scenario() -> None:
        await failing_save.arrange(now)
        client = _RecordingClient()
        hits = await failing_save.lane.server._handle_search(
            {"query": "savable_other_line", "mode": "keyword"}, client.as_connection()
        )
        assert bool(hits) is failing_save.saves_other
        assert _waiting(client) == [failing_save.waiting]

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


def test_project_search_answers_when_a_session_elsewhere_cannot_be_saved(
    failing_save: _FailingSave,
) -> None:
    now = _inject_clock(failing_save.lane)

    async def scenario() -> None:
        await failing_save.arrange(now)
        client = _RecordingClient()
        hits = await failing_save.lane.server._handle_search(
            {"query": "savable_other_line", "mode": "keyword", "project": "project"},
            client.as_connection(),
        )
        assert bool(hits) is failing_save.saves_other
        assert _waiting(client) == ([] if failing_save.saves_other else [1])

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


def test_live_answers_when_one_session_cannot_be_saved(failing_save: _FailingSave) -> None:
    now = _inject_clock(failing_save.lane)

    async def scenario() -> None:
        await failing_save.arrange(now)
        client = _RecordingClient()
        answer = await failing_save.lane.server._handle_live({"all": True}, client.as_connection())
        current = {row.source_session_id: row.freshness.current for row in answer["sessions"]}
        assert current[UNWATCHED_SESSION] is failing_save.saves_other
        assert _waiting(client) == [failing_save.waiting]

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


@pytest.mark.parametrize("session", [UNWATCHED_SESSION, _FAILING_SESSION])
def test_show_and_follow_answer_when_a_session_cannot_be_saved(
    failing_save: _FailingSave, session: str
) -> None:
    now = _inject_clock(failing_save.lane)
    saved = session == UNWATCHED_SESSION and failing_save.saves_other

    async def scenario() -> None:
        await failing_save.arrange(now)
        server = failing_save.lane.server
        client = _RecordingClient()
        closed = await server._handle_show_follow(
            {"session_id": session, "timeout": 0.2}, client.as_connection()
        )
        assert closed["reason"] == "timeout"
        assert bool(client.notifications) is saved

        client = _RecordingClient()
        shown = await server._handle_show({"session_id": session}, client.as_connection())
        texts = [message["content"] for message in shown["messages"]]
        assert ("savable_other_line" in texts) is saved
        assert "unsavable line of the failing session" not in texts
        assert _waiting(client) == ([] if saved else [1])

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


def test_every_later_read_counts_the_unsaved_session_until_it_is_saved(
    failing_save: _FailingSave,
) -> None:
    now = _inject_clock(failing_save.lane)

    async def ask() -> list[object]:
        client = _RecordingClient()
        await failing_save.lane.server._handle_search(
            {"query": "savable_other_line", "mode": "keyword"}, client.as_connection()
        )
        return _waiting(client)

    async def scenario() -> None:
        await failing_save.arrange(now)
        assert [await ask() for _ in range(3)] == [[failing_save.waiting]] * 3
        # A recorded failure waits for its retry time, however many reads arrive.
        assert failing_save.attempts <= 1

        failing_save.mend()
        server = failing_save.lane.server
        await server.index_session_now(failing_save.path)
        assert await ask() == []

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


@pytest.mark.parametrize("trouble", ["stalls", "fails"])
@pytest.mark.parametrize(
    ("reader", "lookup"),
    [
        ("search project", "_resolve_reader_scope"),
        ("live project", "_resolve_reader_scope"),
        ("live", "_filter_captured_paths"),
    ],
)
def test_readers_answer_when_the_lookup_before_the_save_gives_nothing(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, reader: str, lookup: str, trouble: str
) -> None:
    from recall.services import rpc_server

    _inject_clock(lane)
    lane.append(lane.watched, "line-behind-a-lookup", uuid="line-behind-a-lookup")

    async def troubled(*_args: Any, **_kwargs: Any) -> Any:
        if trouble == "fails":
            raise RuntimeError("lookup failure")
        await asyncio.Event().wait()

    monkeypatch.setattr(lane.server, lookup, troubled)
    monkeypatch.setattr(rpc_server, "_COALESCE_READER_FLUSH_SECONDS", 0.05)

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        client = _RecordingClient()
        if reader == "search project":
            await lane.server._handle_search(
                {"query": "anything", "mode": "keyword", "project": "project"},
                client.as_connection(),
            )
        else:
            scope = {"project": "project"} if reader == "live project" else {}
            answer = await lane.server._handle_live({"all": True, **scope}, client.as_connection())
            assert answer["sessions"]
        # `search` cannot tell which sessions the project owns; `live` counts its own rows.
        assert _waiting(client) == [0 if reader == "search project" else 1]

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


def test_a_fatal_database_error_in_the_save_still_fails_the_read_and_stops_the_daemon(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    _inject_clock(lane)
    lane.append(lane.watched, "line-behind-a-dead-database", uuid="dead-database")

    async def fatal(*_args: Any, **_kwargs: Any) -> Any:
        raise duckdb.FatalException("FATAL Error: database has been invalidated")

    async def scenario() -> None:
        await _observe_coalesced(lane, lane.watched)
        monkeypatch.setattr(lane.server, "_index_sessions_now", fatal)
        with pytest.raises(duckdb.FatalException):
            await lane.server._handle_search({"query": "anything", "mode": "keyword"}, None)
        assert lane.server._shutdown_event.is_set()

    asyncio.run(asyncio.wait_for(scenario(), HANG_TIMEOUT_SECONDS))


@pytest.fixture
def pass_time(lane: Lane, monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Move every clock of the process forward without waiting."""
    passed = 0.0
    wall, monotonic = time.time, time.monotonic
    monkeypatch.setattr(time, "time", lambda: wall() + passed)
    monkeypatch.setattr(time, "monotonic", lambda: monotonic() + passed)
    lane.server._commit_coalescer = Coalescer(clock=lambda: time.monotonic())

    def advance(seconds: float) -> None:
        nonlocal passed
        passed += seconds

    return advance


@pytest.mark.parametrize("held", [True, False], ids=["held", "tried"])
@pytest.mark.parametrize(
    "cause", ["parser", "unreadable file", "unreachable directory", "deleted", "moved away"]
)
def test_an_unsaved_session_is_a_recent_write_only_while_it_is_recent(
    lane: Lane,
    monkeypatch: pytest.MonkeyPatch,
    pass_time: Callable[[float], None],
    cause: str,
    held: bool,
) -> None:
    server = lane.server
    failing = _FailingSave(lane, monkeypatch, cause)
    # A departed file is recent only until the daemon meets its absence.
    departed = cause in ("deleted", "moved away")

    async def readers() -> dict[str, list[object]]:
        counts: dict[str, list[object]] = {}
        for name, params in (
            ("elsewhere", {"query": "stored", "mode": "keyword", "project": "project"}),
            ("search", {"query": "stored", "mode": "keyword"}),
        ):
            client = _RecordingClient()
            await server._handle_search(params, client.as_connection())
            counts[name] = _waiting(client)
        client = _RecordingClient()
        await server._handle_live({"all": True}, client.as_connection())
        counts["live"] = _waiting(client)
        return counts

    async def scenario() -> None:
        await failing.arrange([0.0])
        if not held:
            pass_time(11.0)
            while await server._serve_raw_turn():
                pass
        waiting: list[object] = [] if departed else [1]
        assert await readers() == {"elsewhere": [], "search": waiting, "live": waiting}
        for _ in range(4):
            pass_time(15.0)
            await server._serve_raw_turn()
        assert await readers() == {"elsewhere": [], "search": waiting, "live": waiting}
        for _ in range(9):
            pass_time(60.0)
            await server._serve_raw_turn()
        assert not server._has_pending_writes()
        assert await readers() == {"elsewhere": [], "search": [], "live": []}
        status = await server._handle_daemon_status({}, None)
        assert status["reconciliation"]["pending"] == 1

    try:
        asyncio.run(scenario())
    finally:
        failing.mend()


def test_a_deleted_session_no_read_asks_for_leaves_the_waiting_writes(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, pass_time: Callable[[float], None]
) -> None:
    server = lane.server
    failing = _FailingSave(lane, monkeypatch, "deleted")

    async def scenario() -> None:
        await failing.arrange([0.0])
        inventory = asyncio.create_task(server._run_inventory_loop())
        while not server._inventory_complete:
            await asyncio.sleep(0.01)
        inventory.cancel()
        await asyncio.gather(inventory, return_exceptions=True)
        pass_time(11.0)
        while await server._serve_raw_turn():
            pass
        # A due session that no turn will serve must not keep the raw loop awake.
        assert server._commit_coalescer.next_ready_at() is None
        pass_time(600.0)
        assert not server._has_pending_writes()

    asyncio.run(scenario())


@pytest.mark.parametrize("failing_save", ["unreachable directory", "parser"], indirect=True)
def test_live_counts_an_unsaved_session_that_only_the_watcher_has_noticed(
    failing_save: _FailingSave,
) -> None:
    server = failing_save.lane.server
    runtime = build_live_watch_runtime(config=server._config, source=None)
    server._watch_runtime = runtime

    async def scenario() -> None:
        await failing_save.arrange([0.0])
        await server.index_session_now(failing_save.other)
        server._coalesce_clear()
        runtime.queue.mark_canonical(str(failing_save.path), now=time.monotonic())
        await server._handle_search({"query": "stored", "mode": "keyword"}, None)
        runtime.settle(str(failing_save.path), time.monotonic())
        client = _RecordingClient()
        await server._handle_live({"all": True}, client.as_connection())
        assert _waiting(client) == [1]

    asyncio.run(scenario())


def test_live_counts_only_the_waiting_sessions_on_the_page_it_returns(lane: Lane) -> None:
    """A page speaks of its own rows: a fresh page says nothing while others wait."""
    third = lane.watched.parent / "third.jsonl"
    third.write_text(lane.watched.read_text().replace(WATCHED_SESSION, "third-session"))

    async def scenario() -> None:
        await lane.server.index_session_now(third)
        for path in (lane.watched, lane.unwatched):
            lane.append(path, "waiting", uuid=f"waiting-{path.stem}")
            await _observe_coalesced(lane, path)
        await lane.server._handle_daemon_pause({}, None)
        params: dict[str, Any] = {"all": True, "limit": 1}
        pages: list[tuple[bool, list[object]]] = []
        cursor: str | None = None
        while True:
            client = _RecordingClient()
            page = await lane.server._handle_live(
                {**params, "cursor": cursor} if cursor else params, client.as_connection()
            )
            [row] = page["sessions"]
            pages.append((row.freshness.current, _waiting(client)))
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert sorted(pages, key=lambda page: page[0]) == [
            (False, [1]),
            (False, [1]),
            (True, []),
        ]
        client = _RecordingClient()
        await lane.server._handle_live({"all": True, "limit": 3}, client.as_connection())
        assert _waiting(client) == [2]

    asyncio.run(scenario())


def test_live_does_not_count_a_session_saved_while_it_reads(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count belongs to the returned rows, not to the moment before them."""

    async def scenario() -> None:
        for path in (lane.watched, lane.unwatched):
            lane.append(path, "waiting", uuid=f"waiting-{path.stem}")
            await _observe_coalesced(lane, path)
        await lane.server._handle_daemon_pause({}, None)
        read = lane.server._cohort_snapshot

        async def save_one_then_read(*args: Any, **kwargs: Any) -> Any:
            await lane.server._handle_daemon_resume({}, None)
            await lane.server.index_session_now(lane.unwatched)
            return await read(*args, **kwargs)

        monkeypatch.setattr(lane.server, "_cohort_snapshot", save_one_then_read)
        client = _RecordingClient()
        answer = await lane.server._handle_live({"all": True}, client.as_connection())
        behind = [row for row in answer["sessions"] if not row.freshness.current]
        assert _waiting(client) == [len(behind)] == [1]

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["missing", "unreadable", "locked", "unlocked"])
def test_scoped_search_checks_the_file_even_without_a_watch_event(lane: Lane, change: str) -> None:
    path = lane.watched
    scope = {"session": WATCHED_SESSION}

    async def scenario() -> None:
        assert await _search_scope(lane, "suite", scope) == (True, [])
        if change == "missing":
            path.unlink()
        elif change == "unreadable":
            path.chmod(0)
        else:
            lane.append(path, "unseen", uuid="unseen")
            if change == "locked":
                path.parent.chmod(0)
        try:
            if change in ("unreadable", "locked") and os.access(path, os.R_OK):
                pytest.skip("process can read mode 000")
            expected = [("_search_session", {"unreadable": change != "unlocked"})]
            assert await _search_scope(lane, "unseen", scope) == (False, expected)
            assert await _search_scope(lane, "suite", scope) == (True, expected)
            assert await _search_scope(lane, "unseen", {}) == (False, [])
        finally:
            path.parent.chmod(0o755)
            if path.exists():
                path.chmod(0o644)

    asyncio.run(scenario())
