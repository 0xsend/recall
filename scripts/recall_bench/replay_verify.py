"""`replay-verify`: prove a finished replay lost, duplicated and changed nothing.

Three comparisons, on the stopped run's database:

- the files the window touched, against a from-scratch index of the same bytes
  by the same build;
- the same files, against the messages and tool calls the parser reads from them;
- every other file, against the template the run started from.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import Any

from .evidence import JobFailed, Result, tool_identity
from .fs import Cancellation
from .isolation import PAYLOAD_DIR, POOL_DIR, Build, Policy, RunDir, Template
from .replay_prepare import (
    AGE_SECONDS_MIN,
    DEADLINE_SECONDS,
    Provenance,
    index_and_stop,
    library,
)
from .supervisor import Deadline
from .trace import TracedFile
from .transcripts import location

Progress = Callable[[dict[str, object]], None]

DATABASE = "recall.duckdb"
# `path` is relative to the pool, so an index made elsewhere compares equal.
QUERIES = {
    "messages": """
        SELECT path, m.idx, m.agent_id, x.role, x.content, x.thinking, x.has_thinking, x.timestamp
        FROM {db}.messages m
        LEFT JOIN {db}.message_state x ON x.message_id = m.id
        JOIN {files} f ON f.id = m.session_id""",
    "tool_calls": """
        SELECT path, m.idx AS message_idx, t.idx, t.tool_name, t.tool_input::VARCHAR AS tool_input,
            t.bash_command, t.agent_id, t.subagent_type, t.skill_name,
            r.result_summary, r.is_error, r.completed_at, u.tool_use_id
        FROM {db}.tool_calls t
        LEFT JOIN {db}.messages m ON m.id = t.message_id
        LEFT JOIN {db}.tool_results r ON r.tool_call_id = t.id
        LEFT JOIN {db}.tool_use_ids u ON u.tool_call_id = t.id
        JOIN {files} f ON f.id = t.session_id""",
    "sessions": """
        SELECT path, s.source, s.source_session_id, x.message_count, x.tool_count, x.input_tokens,
            x.output_tokens, x.cached_input_tokens, x.model, x.cwd, x.started_at, x.ended_at
        FROM {db}.sessions s
        LEFT JOIN {db}.session_state x ON x.session_id = s.id
        JOIN {files} f ON f.id = s.id""",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trace", required=True, help="trace.json the run replayed")
    parser.add_argument("--private-map", help="the private map, for a private replay")
    parser.add_argument("--template", required=True, help="template the run started from")
    parser.add_argument("--run-dir", required=True, help="the stopped replay's run directory")
    parser.add_argument("--build", required=True, help="checkout the replay ran")
    parser.add_argument("--scratch", required=True, help="new directory for the from-scratch index")
    parser.add_argument("--output", required=True, help="new evidence directory")


def copy_touched(source: Path, target: Path, files: list[PurePosixPath]) -> None:
    for relative in files:
        data = (source / relative).read_bytes()
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
        written = os.stat(source / relative).st_mtime - AGE_SECONDS_MIN
        os.utime(path, (written, written))


class Databases:
    """The run, its template and the scratch index, attached read-only to one engine."""

    def __init__(self, run: Path, template: Path, scratch: Path, spill: Path) -> None:
        from recall import _native

        self.connection = _native.duckdb_connect(
            ":memory:",
            config={"threads": 4, "memory_limit": "8GB", "temp_directory": str(spill)},
        )
        for name, path in (("run", run), ("template", template), ("scratch", scratch)):
            self.connection.execute(f"ATTACH '{path}' AS {name}_db (READ_ONLY)")

    def files(self, name: str, root: Path, touched: list[str]) -> None:
        """`<name>_touched` and `<name>_rest`: each session's id and pool-relative path."""
        self.connection.execute(
            f"CREATE TEMP TABLE {name}_files AS "
            f"SELECT id, substr(source_path, {len(str(root)) + 2}) AS path FROM {name}_db.sessions"
        )
        for part, negate in (("touched", ""), ("rest", "NOT")):
            self.connection.execute(
                f"CREATE TEMP TABLE {name}_{part} AS SELECT * FROM {name}_files "
                f"WHERE path {negate} IN (SELECT unnest(?))",
                [touched],
            )

    def rows(self, sql: str, parameters: list[Any] | None = None) -> list[tuple[Any, ...]]:
        return self.connection.execute(sql, parameters or []).fetchall()

    def differences(self, left: tuple[str, str], right: tuple[str, str]) -> dict[str, object]:
        """Rows only on either side, duplicates included, for each logical table."""
        found: dict[str, object] = {}
        for table, query in QUERIES.items():
            a, b = (query.format(db=f"{db}_db", files=files) for db, files in (left, right))
            only_left, only_right, total = (
                self.rows(f"SELECT count(*) FROM ({sql})")[0][0]
                for sql in (f"({a}) EXCEPT ALL ({b})", f"({b}) EXCEPT ALL ({a})", a)
            )
            found[table] = {"rows": total, "only_run": only_left, "only_expected": only_right}
        return found


def parsed_ids(run_pool: Path, files: list[TracedFile], seed: int) -> dict[str, set[str]]:
    """The message and tool-call ids the parser reads from the touched files."""
    from recall.core.types import Source
    from recall.parsers import get_parser

    expected: dict[str, set[str]] = {"messages": set(), "tool_calls": set()}
    for file in files:
        path = run_pool.parent / location(file, seed)
        session = get_parser(Source(file.source)).parse(path).session
        expected["messages"].update(message.id for message in session.messages)
        calls = [call for message in session.messages for call in message.tool_calls]
        expected["tool_calls"].update(call.id for call in (*calls, *session.orphan_tool_calls))
    return expected


def sources(databases: Databases) -> dict[str, int]:
    """What the build holds of the touched files.

    Without a checkpoint, an append makes the build read the whole file again.
    Unindexed bytes were on disk and observed, and the build stopped without them.
    """
    [(files, resumed, unknown, short, unindexed)] = databases.rows(
        """
        SELECT count(*), count(s.normalization_checkpoint),
            count(*) FILTER (WHERE s.last_error = 'unsupported'),
            count(*) FILTER (WHERE s.committed_offset < s.size),
            sum(greatest(s.size - s.committed_offset, 0))::BIGINT
        FROM run_db.source_files s JOIN run_touched f ON f.id = s.session_id"""
    )
    return {
        "files": files,
        "with_checkpoint": resumed,
        "with_unknown_records": unknown,
        "with_unindexed_bytes": short,
        "unindexed_bytes": unindexed or 0,
    }


def differs(comparison: dict[str, Any]) -> bool:
    return any(item["only_run"] or item["only_expected"] for item in comparison.values())


def run(
    args: argparse.Namespace, result: Result, cancellation: Cancellation, progress: Progress
) -> None:
    deadline = Deadline(DEADLINE_SECONDS)
    cancellation.expire_at(deadline.at)
    policy = Policy.for_host()
    with ExitStack() as held:
        roots = held.enter_context(policy.open_write_roots())
        result.leftovers = roots.leftovers
        template = held.enter_context(policy.open_tree("--template", args.template))
        finished = held.enter_context(policy.open_tree("--run-dir", args.run_dir))
        with template.open_file("--template", "manifest.json") as file:
            from .isolation import Manifest

            manifest = Manifest.parse(file.head(file.status.st_size))
        provenance = Provenance.of(Template(template, manifest))
        if provenance.run_dir != str(finished.path):
            raise JobFailed("usage", "--run-dir is not the directory this template replays in")
        content = library(args.trace, args.private_map, provenance.seed)
        build = Build.resolve(policy, "--build", args.build)
        output = held.enter_context(roots.new_directory("--output", args.output))
        scratch = RunDir.empty(roots, "--scratch", args.scratch, build, cancellation)
        tree = held.enter_context(output.create())
        tree.commit(cancellation)
        try:
            result.scope = {"tool": tool_identity(), "replay": provenance.model_dump()}
            pool = finished.path / POOL_DIR
            present = [
                file
                for file in content.trace.active
                if (finished.path / location(file, content.seed)).exists()
            ]
            touched = [location(file, content.seed).relative_to(POOL_DIR) for file in present]
            copy_touched(pool, scratch.path / POOL_DIR, touched)
            index_and_stop(result, cancellation, progress, deadline, build, scratch, tree)
            tree.make_directory(tree.root, PurePosixPath("spill")).close()
            databases = Databases(
                finished.path / DATABASE,
                template.path / PAYLOAD_DIR / DATABASE,
                scratch.path / DATABASE,
                tree.path / "spill",
            )
            names = [str(path) for path in touched]
            databases.files("run", pool, names)
            databases.files("template", pool, names)
            databases.files("scratch", scratch.path / POOL_DIR, names)
            scratch_rows = databases.differences(
                ("run", "run_touched"), ("scratch", "scratch_touched")
            )
            history = databases.differences(("run", "run_rest"), ("template", "template_rest"))
            expected = parsed_ids(pool, present, content.seed)
            parsed = {}
            for table, ids in expected.items():
                stored = [
                    row[0]
                    for row in databases.rows(
                        f"SELECT x.id FROM run_db.{table} x JOIN run_touched f "
                        "ON f.id = x.session_id"
                    )
                ]
                parsed[table] = {
                    "rows": len(stored),
                    "only_run": len(stored) - len(ids & set(stored)),
                    "only_expected": len(ids - set(stored)),
                }
            held_sources = sources(databases)
            result.step("sources", **held_sources)
            databases.connection.close()
            result.step("scratch", touched_files=len(touched), tables=scratch_rows)
            result.step("parser", tables=parsed)
            result.step("history", tables=history)
            wrong = [
                name
                for name, found in (
                    ("scratch", scratch_rows),
                    ("parser", parsed),
                    ("history", history),
                )
                if differs(found)
            ]
            if held_sources["unindexed_bytes"]:
                wrong.append("sources")
            if wrong:
                raise JobFailed("loss", "the replayed index is not the expected one", wrong=wrong)
        finally:
            result.end(sys.exc_info()[1])
            tree.publish(PurePosixPath("result.json"), result.to_json())
