"""`replay-prepare`: index a trace's starting files once and keep them as a template.

Session ids hash a transcript's absolute path, so the index is only valid for
files at the path they were indexed at. The template records that run directory
and every replay of it uses the same one, one run at a time.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, ValidationError

from .daemon import Profile
from .evidence import BUILD_PATHS, JobFailed, Result, checkout_identity, tool_identity
from .fs import Cancellation, NewTree
from .isolation import (
    POOL_DIR,
    Build,
    Policy,
    ReplayEmbedding,
    RunDir,
    Template,
    WriteRoots,
)
from .prepare import build_template
from .safety import safety
from .samplers import sample
from .supervisor import Deadline, Supervisor
from .trace import PrivateMap, Trace, TracedFile
from .transcripts import Library, location

Progress = Callable[[dict[str, object]], None]

SEED = 7
DEADLINE_SECONDS = 4 * 3600.0
# Older than the product's activity window, so no starting file looks live.
AGE_SECONDS_MIN = 900
DATABASE_FILES = ("recall.duckdb", "recall.duckdb.wal", "recall.fts.sqlite")
DATABASE_DIR = "database"


class Provenance(BaseModel):
    """What a replay must know about the template it starts from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_sha256: str
    mode: str
    seed: int
    history_files: int
    files: int
    start_bytes: int
    run_dir: str
    embedded: bool

    @classmethod
    def of(cls, template: Template) -> Provenance:
        try:
            return cls.model_validate(template.manifest.provenance.get("replay"))
        except ValidationError as error:
            raise JobFailed(
                "usage", "the template was not made by replay-prepare", template=str(template.path)
            ) from error


def add_trace_arguments(parser: argparse._ActionsContainer) -> None:
    parser.add_argument("--trace", help="trace.json made by `record`")
    parser.add_argument(
        "--private-map", help="replay this host's own transcripts through record's private.json"
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_trace_arguments(parser)
    parser.add_argument("--history-files", type=int, required=True, help="quiet files to index")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--build", required=True, help="checkout whose recall builds the index")
    parser.add_argument(
        "--model-cache", help="scratch HF_HOME holding the model: also embed the starting index"
    )
    parser.add_argument("--run-dir", required=True, help="new directory; every replay reuses it")
    parser.add_argument("--template", required=True, help="new template directory")
    parser.add_argument("--output", required=True, help="new evidence directory")


def library(trace_path: str | None, private_map: str | None, seed: int) -> Library:
    if trace_path is None:
        raise JobFailed("usage", "--trace is required")
    try:
        trace = Trace.load(Path(trace_path))
        private = PrivateMap.load(Path(private_map), trace) if private_map else None
    except ValueError as error:
        raise JobFailed("usage", f"invalid trace or private map: {error}") from error
    return Library(trace, seed, private)


def materialize(
    root: Path, content: Library, files: Iterable[TracedFile], check: Callable[[], None]
) -> int:
    """Write every file's starting bytes, dated as the trace saw them."""
    total = 0
    now = time.time()
    for file in files:
        check()
        if file.start_bytes == 0:
            continue
        path = root / location(file, content.seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            for chunk in content.content(file).start():
                total += handle.write(chunk)
        written = now - max(file.age_seconds, AGE_SECONDS_MIN)
        os.utime(path, (written, written))
    return total


def index_and_stop(
    result: Result,
    cancellation: Cancellation,
    progress: Progress,
    deadline: Deadline,
    build: Build,
    run_dir: RunDir,
    tree: NewTree,
) -> dict[str, object]:
    """Let the build index `run_dir` to completion, then stop it; return its final stats."""
    settings = argparse.Namespace(
        profile="replay", settle_timeout=deadline.remaining(), scheduling_trace=False
    )
    with Supervisor(tree, run_dir, build, cancellation, progress) as supervisor:
        try:
            profile = Profile(
                settings, result, progress, deadline, build, run_dir, tree, supervisor
            )
            profile.catalog_seconds_max = deadline.remaining()
            started = time.monotonic()
            daemon, stats = profile.boot()
            result.step(
                "index",
                seconds=time.monotonic() - started,
                cpu_seconds=sample(daemon.process).cpu_seconds,
            )
        finally:
            stopped = supervisor.stop_all()
            unsafe = safety(result, run_dir, stopped, supervisor.cleanup_errors)
            if unsafe is not None:
                raise unsafe from sys.exc_info()[1]
    return stats


def take_database(run_dir: RunDir, tree: NewTree) -> Path:
    """Move a stopped run's database files into an evidence-owned flat directory."""
    tree.make_directory(tree.root, PurePosixPath(DATABASE_DIR)).close()
    for name in DATABASE_FILES:
        if (run_dir.path / name).exists():
            os.rename(run_dir.path / name, tree.path / DATABASE_DIR / name)
    return tree.path / DATABASE_DIR


def run(
    args: argparse.Namespace, result: Result, cancellation: Cancellation, progress: Progress
) -> None:
    deadline = Deadline(DEADLINE_SECONDS)
    cancellation.expire_at(deadline.at)
    content = library(args.trace, args.private_map, args.seed)
    files = content.trace.select(args.history_files, args.seed)
    policy = Policy.for_host()
    with ExitStack() as held:
        roots: WriteRoots = held.enter_context(policy.open_write_roots())
        result.leftovers = roots.leftovers
        build = Build.resolve(policy, "--build", args.build)
        output = held.enter_context(roots.new_directory("--output", args.output))
        target = held.enter_context(roots.new_directory("--template", args.template))
        cache = (
            held.enter_context(policy.open_tree("--model-cache", args.model_cache)).path
            if args.model_cache
            else None
        )
        run_dir = RunDir.empty(
            roots,
            "--run-dir",
            args.run_dir,
            build,
            cancellation,
            model_cache=cache,
            replay_embedding=ReplayEmbedding.DRAIN if cache else ReplayEmbedding.OFF,
        )
        tree = held.enter_context(output.create())
        tree.commit(cancellation)
        try:
            written = materialize(run_dir.path, content, files, cancellation.check)
            result.step("materialize", files=len(files), bytes=written)
            stats = index_and_stop(result, cancellation, progress, deadline, build, run_dir, tree)
            database = take_database(run_dir, tree)
            replay = Provenance(
                trace_sha256=content.trace.sha256(),
                mode=content.mode,
                seed=args.seed,
                history_files=args.history_files,
                files=len(files),
                start_bytes=written,
                run_dir=str(run_dir.path),
                embedded=cache is not None,
            )
            result.scope = {
                "measurements": [],
                "replay": replay.model_dump(),
                "build": {"path": str(build.path), **checkout_identity(build.path, BUILD_PATHS)},
                "tool": tool_identity(),
                "database_bytes": {
                    path.name: path.stat().st_size for path in sorted(database.iterdir())
                },
            }
            with (
                policy.open_tree("database", database) as backup,
                policy.open_tree("pool", run_dir.path / POOL_DIR) as pool,
            ):
                build_template(
                    target,
                    backup,
                    pool,
                    None,
                    cancellation,
                    lambda _event: None,
                    provenance={**result.scope, "stats": stats},
                )
            result.step("template", path=str(target.path))
            # The template now holds both; the run path must be free for the replays.
            shutil.rmtree(database)
            shutil.rmtree(run_dir.path)
        finally:
            result.end(sys.exc_info()[1])
            tree.publish(PurePosixPath("result.json"), result.to_json())
