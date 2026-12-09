"""Claude token rollups over the session trees selected by each caller."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest
from recall.core.config import AppConfig
from recall.core.models import ClaudeCounters
from recall.core.types import Source
from recall.db import connect
from recall.db.claude_usage import response_key
from recall.services.analytics import TokenStat, UsageStat, token_usage, usage_by_source

PARENT_START = datetime(2026, 12, 1)
FORK_START = datetime(2026, 12, 8)
SINCE = datetime(2026, 12, 5, tzinfo=UTC)
RESPONSE_ID = 'message-"\\core-\ud800'
RESPONSE_COUNTERS = ClaudeCounters(100, None, None, 10)


@dataclass
class Index:
    config: AppConfig
    conn: duckdb.DuckDBPyConnection

    def add(
        self,
        session_id: str,
        *,
        tree: str = "tree",
        is_child: bool = False,
        group: str = "parent",
        host: str = "onyx",
        started_at: datetime | None = PARENT_START,
        counters: ClaudeCounters | None = RESPONSE_COUNTERS,
        extra: tuple[int, int] = (0, 0),
        source: Source = Source.CLAUDE_CODE,
        scope: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO sessions
                (id, source, source_path, source_session_id, root_source_session_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                session_id,
                source.value,
                f"/{session_id}.jsonl",
                session_id if is_child else tree,
                tree if is_child else None,
            ],
        )
        input_tokens, output_tokens = extra
        if counters is not None:
            raw_input, created, read, output = counters.cells()
            input_tokens += (raw_input or 0) + (created or 0) + (read or 0)
            output_tokens += output or 0
            stored_scope = scope or f"scope:{session_id}"
            self.conn.execute(
                "INSERT INTO claude_usage_scopes VALUES (?, ?, 1, 1, 'hash')",
                [session_id, stored_scope],
            )
            self.conn.execute(
                "INSERT INTO claude_response_usage VALUES (?, ?, ?, ?, ?, ?)",
                [response_key(stored_scope, RESPONSE_ID), stored_scope, *counters.cells()],
            )

        self.conn.execute(
            """
            INSERT INTO session_state (session_id, started_at, ended_at, host, git_repo, model,
                                       input_tokens, output_tokens, file_mtime, file_size)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1)
            """,
            [session_id, started_at, started_at, host, group, group, input_tokens, output_tokens],
        )

    def usage(
        self, *, source: Source | None = None, since: datetime | None = None, limit: int = 200
    ) -> list[UsageStat]:
        return usage_by_source(
            source=source, since=since, limit=limit, config=self.config, conn=self.conn
        )

    def tokens(
        self, *, source: Source | None = None, since: datetime | None = None, limit: int = 50
    ) -> list[TokenStat]:
        return token_usage(
            source=source, since=since, limit=limit, config=self.config, conn=self.conn
        )


@pytest.fixture
def index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Index]:
    monkeypatch.setenv("RECALL_DATA_DIR", str(tmp_path))
    config = AppConfig.load()
    with connect(config) as conn:
        yield Index(config, conn)


def usage(
    group: str,
    input_tokens: int,
    output_tokens: int,
    *,
    count: int = 1,
    host: str = "onyx",
    source: Source = Source.CLAUDE_CODE,
) -> UsageStat:
    return UsageStat(source.value, group, host, input_tokens, 0, output_tokens, None, count)


def test_rollup_counts_a_repeated_response_once_per_spawn_tree(index: Index) -> None:
    index.add("root", extra=(30, 3))
    index.add("first-fork", is_child=True, extra=(20, 2))
    index.add("nested-fork", is_child=True, extra=(10, 1))

    assert index.tokens() == [TokenStat("parent", 160, 16)]
    assert index.usage() == [usage("parent", 160, 16)]


def test_rollup_counts_a_fork_copy_when_its_parent_is_unselected(index: Index) -> None:
    index.add("root")
    index.add("fork", is_child=True, started_at=FORK_START, group="fork", extra=(1, 2))

    assert index.tokens(since=SINCE) == [TokenStat("fork", 101, 12)]
    assert index.usage(since=SINCE) == [usage("fork", 101, 12)]


def test_rollup_merges_counters_by_maximum(index: Index) -> None:
    index.add("root", counters=ClaudeCounters(100, None, 5, None))
    index.add("fork", is_child=True, counters=ClaudeCounters(0, None, 8, 10))
    index.add("other-fork", is_child=True, counters=ClaudeCounters(None, None, None, 0))

    assert index.tokens() == [TokenStat("parent", 108, 10)]
    assert index.usage() == [usage("parent", 108, 10)]


@pytest.mark.parametrize(
    ("root_start", "fork_start", "winner"),
    [
        (PARENT_START, FORK_START, "parent"),
        (PARENT_START, PARENT_START, "fork"),
        (None, PARENT_START, "fork"),
        (PARENT_START, None, "parent"),
        (None, None, "fork"),
    ],
)
def test_rollup_attributes_a_shared_response_to_the_earliest_holder(
    index: Index, root_start: datetime | None, fork_start: datetime | None, winner: str
) -> None:
    index.add("z-root", started_at=root_start, counters=ClaudeCounters(25, None, None, 1))
    index.add("a-fork", is_child=True, group="fork", started_at=fork_start)
    loser = "parent" if winner == "fork" else "fork"

    assert index.tokens() == [TokenStat(winner, 100, 10), TokenStat(loser, 0, 0)]
    assert index.usage() == [usage(winner, 100, 10), usage(loser, 0, 0)]


def test_rollup_ranks_and_limits_on_corrected_totals(index: Index) -> None:
    index.add("z-root", counters=ClaudeCounters(10, None, None, 1))
    index.add("a-fork", is_child=True, group="fork", started_at=FORK_START, extra=(50, 5))

    assert index.tokens(limit=1) == [TokenStat("parent", 100, 10)]
    assert index.usage(limit=1) == [usage("parent", 100, 10)]
    assert index.tokens() == [TokenStat("parent", 100, 10), TokenStat("fork", 50, 5)]
    assert index.usage() == [usage("parent", 100, 10), usage("fork", 50, 5)]


def test_rollup_keeps_equal_ids_in_different_trees_apart(index: Index) -> None:
    index.add("root", scope="é:scope")
    index.add("fork", is_child=True, scope="e\u0301:scope")
    index.add("other-tree", tree="other")
    index.add("other-host", host="peer")

    assert index.tokens() == [TokenStat("parent", 300, 30)]
    assert index.usage() == [
        usage("parent", 200, 20, count=2),
        usage("parent", 100, 10, host="peer"),
    ]


def test_rollup_ignores_codex_rows_sharing_a_tree_key(index: Index) -> None:
    index.add("root")
    index.add("fork", is_child=True)
    index.add("codex", is_child=True, group="codex", source=Source.CODEX)

    assert index.tokens() == [TokenStat("codex", 100, 10), TokenStat("parent", 100, 10)]
    assert index.usage() == [usage("parent", 100, 10), usage("codex", 100, 10, source=Source.CODEX)]
    assert index.tokens(source=Source.CODEX) == [TokenStat("codex", 100, 10)]
    assert index.usage(source=Source.CODEX) == [usage("codex", 100, 10, source=Source.CODEX)]


def test_rollup_keeps_unscoped_and_anonymous_totals(index: Index) -> None:
    index.add("root", counters=None, extra=(500, 50))
    index.add("fork", is_child=True, extra=(30, 3))
    index.add("nested-fork", is_child=True, extra=(20, 2))

    assert index.tokens() == [TokenStat("parent", 650, 65)]
    assert index.usage() == [usage("parent", 650, 65)]


def test_rollup_follows_the_scope_of_a_moved_transcript(index: Index) -> None:
    index.add("adopted", scope="scope:old-path")
    index.add("duplicate-path")

    assert index.tokens() == [TokenStat("parent", 100, 10)]
    assert index.usage() == [usage("parent", 100, 10)]


@pytest.mark.parametrize("with_ledger", [False, True])
def test_rollup_reads_schemas_without_ledger_or_lineage(index: Index, with_ledger: bool) -> None:
    index.add("root")
    index.add("fork", is_child=True)
    index.conn.execute("DROP INDEX idx_sessions_source")
    index.conn.execute("ALTER TABLE sessions DROP COLUMN root_source_session_id")
    if not with_ledger:
        index.conn.execute("DROP TABLE claude_response_usage")
        index.conn.execute("DROP TABLE claude_usage_scopes")
    index.conn.close()

    with duckdb.connect(index.config.db_path, read_only=True) as conn:
        old_index = Index(index.config, conn)
        assert old_index.tokens() == [TokenStat("parent", 200, 20)]
        assert old_index.usage() == [usage("parent", 200, 20, count=2)]
