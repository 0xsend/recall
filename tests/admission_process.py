"""Two daemon startups over one data directory, reported as JSON.

A module, not `python -c`: DuckDB takes a process whose main module has no file for an
interactive one and prints a progress bar into its output when a query is slow.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import duckdb
from recall.core.config import AppConfig
from recall.services.self_repair import run_startup_self_repair


def main() -> None:
    root = Path(sys.argv[1])
    config = replace(
        AppConfig.load(),
        data_dir=root,
        db_path=root / "recall.duckdb",
        lock_path=root / "recall.lock",
    )
    first = run_startup_self_repair(config)
    second = run_startup_self_repair(config)
    with duckdb.connect(str(config.db_path), read_only=True) as fresh:
        row = fresh.execute(
            "SELECT phase,attempt_no,success_since_attempt,success_since_failure "
            "FROM daemon_index_repair"
        ).fetchone()
        repeats = fresh.execute("SELECT fatal_repeat_count FROM runtime_state").fetchone()
    assert repeats is not None
    print(
        json.dumps(
            {"first": first.action, "second": second.action, "row": row, "repeats": repeats[0]}
        )
    )


if __name__ == "__main__":
    main()
