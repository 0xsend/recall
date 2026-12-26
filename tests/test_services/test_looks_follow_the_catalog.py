"""What the daemon looks at follows from its catalog, whoever wrote to it last.

The rule, after any writer turn: a look finds every transcript under the daemon's
own roots that differs from its catalog row, and nothing outside those roots; and
the look at active transcripts brings each recently written row level with the disk.
Random sequences of the daemon's entry points try it, because a rule that some
writer has to remember is broken by the one that does not.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import MethodType
from typing import Any

import pytest
from lane_harness import build_lane
from recall._native import duckdb_connect
from recall.core.source_path import SourcePath
from recall.core.types import Source
from recall.db.schema import ensure_schema
from recall.db.source_files import SourceCatalog, source_key
from recall.parsers import all_parsers
from recall.parsers.claude_code import ClaudeCodeParser
from recall.services import rpc_server
from recall.services.coordinator import capture_path
from recall.services.rpc_server import RpcServer
from recall.services.source_view import Explained

SEEDS = int(os.environ.get("RECALL_LOOK_SEEDS", "12"))
STEPS = 25
SOURCE = Source.CLAUDE_CODE.value
NAMES = (
    "p/a.jsonl",
    "p/b.jsonl",
    "q/c.jsonl",
    "p/a/subagents/agent-1.jsonl",
    "q/c/subagents/agent-2.jsonl",
)
SUBAGENTS = ("p/a/subagents/agent-1.jsonl", "q/c/subagents/agent-2.jsonl")
Facts = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class Row:
    root: str
    missing: bool
    facts: Facts
    pending: bool = False

    @property
    def mtime_ns(self) -> int:
        return self.facts[3]


def facts_on_disk(path: Path) -> Facts:
    status = path.stat()
    sidecar = path.with_name(f"{path.stem}.meta.json")
    declared = path.parent.name == "subagents" and sidecar.exists()
    return (
        status.st_dev,
        status.st_ino,
        status.st_ctime_ns,
        status.st_mtime_ns,
        status.st_size,
        sidecar.stat().st_mtime_ns if declared else 0,
    )


@dataclass
class Host:
    """A daemon, the agents that write transcripts, and the people who ask it things."""

    server: RpcServer
    home: Path
    choose: random.Random
    turns: Callable[[], int]
    history: list[str] = field(default_factory=list)
    written: Path | None = None

    @property
    def root(self) -> Path:
        return (self.home / ".claude" / "projects").resolve()

    def on_disk(self) -> dict[str, Facts]:
        return {str(path): facts_on_disk(path) for path in self.root.rglob("*.jsonl")}

    async def rows(self) -> dict[str, Row]:
        found = await self.server._run_readonly(
            lambda conn: conn.execute(
                """SELECT source_path, root_path, missing, dev, inode, ctime_ns, mtime_ns, size,
                          sidecar_mtime_ns, desired_generation > committed_generation
                   FROM source_files WHERE source = ?""",
                [SOURCE],
            ).fetchall()
        )
        return {row[0]: Row(row[1], row[2], tuple(row[3:9]), bool(row[9])) for row in found}

    def one(self) -> Path | None:
        """Any transcript, but mostly the one last written: that is where work overlaps."""
        if self.written is not None and self.written.exists() and self.choose.random() < 0.7:
            return self.written
        return self.choose.choice([None, *map(Path, sorted(self.on_disk()))])

    def name(self) -> Path:
        if self.written is not None and self.choose.random() < 0.5:
            return self.written
        return self.root / self.choose.choice(NAMES)

    # What agents do.

    def write(self, path: Path, *, age: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        message = {"role": "user", "content": [{"type": "text", "text": f"turn {time.time_ns()}"}]}
        record = {
            "type": "user",
            "message": message,
            "uuid": str(time.time_ns()),
            "timestamp": "2026-09-07T18:05:00Z",
            "sessionId": path.stem,
            "cwd": "/home/dev/project",
        }
        with path.open("a", encoding="utf-8") as transcript:
            transcript.write(json.dumps(record) + "\n")
        written_at = time.time() - age
        os.utime(path, (written_at, written_at))
        if path.is_relative_to(self.root):
            self.written = path

    async def an_agent_writes(self) -> None:
        self.write(self.name(), age=0)

    async def an_old_transcript_arrives_or_grows(self) -> None:
        self.write(self.name(), age=3600)

    def _subagent(self) -> Path | None:
        present = [self.root / name for name in SUBAGENTS if (self.root / name).exists()]
        return self.choose.choice(present) if present else None

    async def a_sidecar_changes(self) -> None:
        if (agent := self._subagent()) is not None:
            sidecar = agent.with_name(f"{agent.stem}.meta.json")
            sidecar.write_text(json.dumps({"agentType": str(time.time_ns())}), encoding="utf-8")

    async def a_sidecar_vanishes(self) -> None:
        if (agent := self._subagent()) is not None:
            sidecar = agent.with_name(f"{agent.stem}.meta.json")
            if sidecar.exists() or sidecar.is_symlink():
                sidecar.unlink()

    async def a_sidecar_is_a_link(self) -> None:
        if (agent := self._subagent()) is not None:
            sidecar = agent.with_name(f"{agent.stem}.meta.json")
            target = self.home / f"linked-{agent.stem}.meta.json"
            if sidecar.exists() or sidecar.is_symlink():
                sidecar.unlink()
            if self.choose.random() < 0.5:
                target.unlink(missing_ok=True)
            else:
                target.write_text(json.dumps({"agentType": str(time.time_ns())}), encoding="utf-8")
            sidecar.symlink_to(target)

    async def a_sidecar_moves(self) -> None:
        if (agent := self._subagent()) is not None:
            sidecar = agent.with_name(f"{agent.stem}.meta.json")
            aside = agent.with_name(f"aside-{agent.stem}.meta.json")
            if sidecar.exists() or sidecar.is_symlink():
                sidecar.rename(aside)
            elif aside.exists() or aside.is_symlink():
                aside.rename(sidecar)

    async def a_quiet_look_runs(self) -> None:
        await self.server._look(self.server._config, files=self.choose.choice([False, True]))

    async def a_catalog_write_between_looks(self) -> None:
        if (path := self.one()) is None:
            return
        await self.server._look(self.server._config, files=True)
        key = source_key(SOURCE, str(path.resolve()))
        await self.server._writer_call(
            lambda: self.server._database.call(
                "fixture",
                lambda conn: SourceCatalog(conn, clock=time.time).mark_missing([key]),
            ),
            "catalog write between looks",
        )

    async def a_transcript_leaves(self) -> None:
        if (path := self.one()) is not None:
            path.unlink()

    async def a_transcript_moves(self) -> None:
        if (path := self.one()) is not None:
            path.rename(path.with_name(f"moved-{path.name}"))

    # What reaches the daemon.

    async def an_event_arrives(self) -> None:
        if (path := self.one()) is not None:
            runtime = await self.server._construct_watch_runtime()
            await self.server._observe_watch_paths(runtime, (str(path),))

    async def a_fresh_read(self) -> None:
        if (path := self.one()) is not None:
            await self.server._refresh_now([SourcePath(SOURCE, str(path))], timeout=30)

    async def a_reader_waits_for_a_transcript(self) -> None:
        if (path := self.one()) is not None:
            await self.server.index_session_now(path)

    async def an_index_request(self) -> None:
        scope: dict[str, Any] = self.choose.choice(
            [{}, {"since": "2001-01-01"}, {"project": "p"}, {"source": SOURCE}]
        )
        await self.server._handle_index({"embed": False, **scope}, None)

    async def another_hosts_transcripts_are_imported(self) -> None:
        other = self.home / "other"
        self.write(other / ".claude" / "projects" / "f" / "foreign.jsonl", age=0)
        await self.server._handle_index({"embed": False, "root": str(other), "host": "far"}, None)

    async def a_raw_turn(self) -> None:
        await self.server._serve_raw_turn()

    async def an_observation_rolls_back(self) -> None:
        if (path := self.one()) is None:
            return
        captured = capture_path(ClaudeCodeParser(), path)

        def observe(conn) -> None:
            conn.execute("BEGIN")
            SourceCatalog(conn, clock=time.time).observe(SOURCE, *captured)
            conn.execute("ROLLBACK")

        await self.server._writer_call(
            lambda: self.server._database.call("fixture", observe), "observation that fails"
        )

    async def another_database_observes(self) -> None:
        if (path := self.one()) is None:
            return
        with duckdb_connect(":memory:") as conn:
            ensure_schema(conn, embed_dim=8)
            catalog = SourceCatalog(conn, clock=time.time)
            catalog.observe(SOURCE, *capture_path(ClaudeCodeParser(), path))

    async def a_walk(self) -> None:
        parser = next(p for p in all_parsers(self.server._config.sources) if p.source == SOURCE)
        await self.server._walk_source(
            self.server._config, parser, epoch=self.server._database_epoch
        )

    async def the_inventory(self) -> None:
        """Catch up; then the disk, the catalog and the next look must all agree."""
        for _ in range(3):
            look = await self.server._look_after(self.server._latest_look)
            assert await self.server._reconcile_look(
                self.server._config, look, {}, interval=30, reported=True
            )
        present = {path: row.facts for path, row in (await self.rows()).items() if self.owns(row)}
        on_disk = self.on_disk()
        if any(p.is_symlink() and not p.exists() for p in self.root.rglob("*")):
            # REQ-RECON-031: a dangling link makes discovery incomplete, so absence
            # cannot be finalized; every file still on disk must still be admitted.
            for path, facts in on_disk.items():
                assert present.get(path) == facts, (path, self.history)
        else:
            assert present == on_disk, self.history
        found = (await self.server._look(self.server._config, files=True)).sources[SOURCE]
        if not any(p.is_symlink() for p in self.root.rglob("*")):
            assert isinstance(found, Explained), (found, self.history)
            assert not found.due, self.history

    def owns(self, row: Row) -> bool:
        return not row.missing and row.root == str(self.root)

    # The rule.

    async def check_look(self) -> None:
        found = (await self.server._look(self.server._config, files=True)).sources[SOURCE]
        if not isinstance(found, Explained):
            return  # The walk it asks for decides; `the_inventory` checks what comes of it.
        disk, rows = self.on_disk(), await self.rows()
        departed = {path for path, row in rows.items() if self.owns(row)} - disk.keys()
        assert not departed, (departed, self.history)
        behind = {
            path
            for path, facts in disk.items()
            if (row := rows.get(path)) is None or row.missing or row.facts != facts
        }
        due = set(found.due)
        assert behind <= due, (behind - due, self.history)
        assert due <= disk.keys(), (due - disk.keys(), self.history)

    async def check_active(self) -> None:
        """The look at active transcripts levels every recent row that has a file."""
        since_ns = time.time_ns() - int(self.server._config.daemon.live_idle_threshold * 1e9)

        async def behind() -> set[str]:
            disk = self.on_disk()
            coalescer = self.server._commit_coalescer
            result: set[str] = set()
            for path, row in (await self.rows()).items():
                if not (self.owns(row) and row.mtime_ns >= since_ns):
                    continue
                disk_facts = disk.get(path, row.facts)
                if disk_facts == row.facts:
                    continue
                # A session already held in the coalescer keeps its first durable
                # pending observation until commit; only its size/mtime/ctime may
                # trail disk while dev, inode, and sidecar stay level.
                key = source_key(SOURCE, path)
                if (
                    coalescer.is_held(key)
                    and not coalescer.ready(key)
                    and row.pending
                    and disk_facts[:2] == row.facts[:2]
                    and disk_facts[5] == row.facts[5]
                ):
                    continue
                result.add(path)
            return result

        recent = [
            Path(path)
            for path, row in (await self.rows()).items()
            if self.owns(row) and row.mtime_ns >= since_ns and Path(path).exists()
        ]
        if recent and self.choose.random() < 0.5:
            # However the catalog learned of the last write, the next one counts.
            self.history.append("another write")
            self.write(self.choose.choice(recent), age=0)
        first = self.turns()
        active = asyncio.create_task(self.server._run_active_observation_loop())
        try:
            async with asyncio.timeout(3):
                while self.turns() < first + 2 or await behind():
                    await asyncio.sleep(0.005)
        except TimeoutError:
            pytest.fail(f"never observed: {await behind()} after {self.history}")
        finally:
            active.cancel()
            with suppress(asyncio.CancelledError):
                await active
        error = self.server._active_observation_error or ""
        assert "outside configured discovery scope" not in error, self.history


@pytest.mark.parametrize("seed", range(SEEDS))
def test_what_is_looked_at_follows_from_the_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    from recall.parsers import discovery

    if seed % 2 == 1:
        # Exercise settled-folder sidecar elision and relied_dirs invalidation immediately.
        monkeypatch.setattr(discovery, "_TIMESTAMP_SETTLE_NS", -1)
    server = build_lane(tmp_path, monkeypatch).server
    monkeypatch.setattr(rpc_server, "_ACTIVE_OBSERVATION_SECONDS", 0.005)
    loaded = 0
    config = server._config

    def load_runtime_config():
        # The active loop loads it once at the start of each turn.
        nonlocal loaded
        loaded += 1
        return config

    monkeypatch.setattr(server, "_load_runtime_config", load_runtime_config)
    host = Host(server, Path.home(), random.Random(seed), lambda: loaded)
    steps: list[MethodType] = [
        host.an_agent_writes,
        host.an_agent_writes,
        host.an_old_transcript_arrives_or_grows,
        host.a_sidecar_changes,
        host.a_sidecar_vanishes,
        host.a_sidecar_is_a_link,
        host.a_sidecar_moves,
        host.a_quiet_look_runs,
        host.a_catalog_write_between_looks,
        host.a_transcript_leaves,
        host.a_transcript_moves,
        host.an_event_arrives,
        host.a_fresh_read,
        host.a_reader_waits_for_a_transcript,
        host.an_index_request,
        host.another_hosts_transcripts_are_imported,
        host.a_raw_turn,
        host.an_observation_rolls_back,
        host.another_database_observes,
        host.a_walk,
        host.the_inventory,
    ]

    async def life() -> None:
        try:
            await host.the_inventory()
            for _ in range(STEPS):
                step = host.choose.choice(steps)
                host.history.append(step.__name__)
                await step()
                await host.check_look()
                await host.check_active()
            await host.the_inventory()
        finally:
            await server.stop()

    asyncio.run(life())
