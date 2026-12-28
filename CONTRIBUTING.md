# Contributing

## Setup

recall is a [uv](https://docs.astral.sh/uv/) workspace and requires Python 3.12+.

```bash
git clone https://github.com/0xsend/recall.git
cd recall
uv sync                    # install dependencies, including dev tools
uv run recall --help       # run the CLI from the workspace
```

For MLX development from the workspace root, use
`uv sync --all-packages --extra mlx` (Apple Silicon runtime). The extra
belongs to the workspace member `recall`; `--all-packages` selects it while
retaining workspace development tools. Bare root `uv sync --extra mlx` is invalid. To validate
resolution without installing the backend, add `--dry-run`.


## Checks

```bash
uv run pytest -q -n auto   # tests
uv run ruff check .        # lint
uv run ruff format --check .
uv run ty check            # type check
```

For one test or a `-k` filter, omit `-n auto` so pytest does not start workers.

Git hooks come from `lefthook.yml`: pre-commit runs format, lint, and the release
metadata guard; pre-push runs the type check. With
[direnv](https://direnv.net/) the hooks install automatically; otherwise run
`uv run lefthook install`.

No hook runs the whole suite. Before you push, run the tests for what you changed,
for example `uv run pytest -q tests/test_services/test_indexer.py`. The whole suite
runs on GitHub, in the required `check`, when the pull request is marked ready. It
takes about 20 minutes, and runs again on each later push to a ready pull request.

Tests use fixtures in `tests/fixtures/` (also reachable as `fixtures/` at the repo
root).

The root `conftest.py` isolates both `tests/` and `packages/recall/tests/`, including
when either tree is selected alone. It replaces host path settings before
collection and gives each test a separate fake home. Before replacing `HOME` or
XDG settings it captures `bash`, `uv`, and `git` (using `mise which` for shims)
and the effective Git author/committer identity. These binaries remain on the
shared subprocess PATH; the `test_tools` fixture also exposes their absolute paths.
Install those three tools before running tests; a missing tool fails at startup.
Recall config paths must stay inside the session root and are stored as absolute paths. The session root
is allocated under the account's `Work` directory, independently of `HOME` and
`TMPDIR`. Use `tmp_path` for explicit fixtures and `socket_dir` for short absolute
Unix socket addresses. The latter also scopes cwd for tests of relative paths.

## Storage dependencies

Dependencies flow `cli/ → services/ → parsers/, db/ → core/`.
`recall._native` is the private native-adapter leaf of the db storage layer.
It sits outside the eager `recall.db` package solely for import isolation;
it is not part of core or a public top-level API. It imports no Recall layer
and lazily resolves only the requested engine constructor, preserving native
callable and result identity. Existing engine imports retain their initialization
points; constructor resolution stays at each existing construction boundary.
This leaf provides no storage authority or recreation protection.

## Development and stable installs

- Inside the checkout, use `uv run recall ...`.
- The stable user binary (commonly `~/.local/bin/recall`) is what the daemon,
  other terminals, and agents use.

To exercise a change against the real daemon, promote the checkout to the stable
tool install:

```bash
uv tool install --force --python 3.12 --editable "packages/recall"
```

Keep the extras the host needs: `packages/recall[mlx]` when the host uses MLX
embeddings or `llm-local` context, and `[anthropic]` for `llm-remote` context.
Without them the configured backend is unavailable and the daemon refuses to
start. `--python 3.12` keeps uv from picking an older interpreter.

Then verify and restart:

```bash
which recall
recall --version
recall daemon install      # rewrites the service to point at the resolved binary
recall daemon restart
```

`recall daemon install` records whichever `recall` is first on `$PATH`. Never run
it from a development environment (for example `uv run recall daemon install`),
or the service will point at the checkout's virtualenv. `uv tool install` honors
`UV_TOOL_BIN_DIR` if you have customized it.

## Pull requests

Use [Conventional Commits](https://www.conventionalcommits.org/); release-please
derives versions and `CHANGELOG.md` from them (see [RELEASE.md](RELEASE.md)).
CI does not run on draft pull requests. Run lint, format, the type check and the
tests for what you changed locally, then mark the PR ready for review when it is
complete; that starts the whole suite.

## Where things are documented

| Document | Covers |
|----------|--------|
| [SPEC.md](SPEC.md) | Requirements (`REQ-*`), schema, CLI contract, architecture |
| [packages/recall/src/recall/parsers/SPEC.md](packages/recall/src/recall/parsers/SPEC.md) | Parser field extraction requirements |
| [BRIEF.md](BRIEF.md) | Daemon reconciliation quality floors |
| [RECONCILIATION_QA.md](RECONCILIATION_QA.md) | Reconciliation verification procedures and benchmarks |
| [QA.md](QA.md) | Manual host health checks |
| [RELEASE.md](RELEASE.md) | Release process |
| [docs/daemon-cpu.md](docs/daemon-cpu.md) | Daemon CPU measurements, and ideas not finished |
| [docs/](docs/) | User guides: reconciliation operations, contextual retrieval, multiple hosts, storage |

## Reconciliation performance benchmark

```bash
uv run python scripts/benchmark_reconciliation.py --output <new-directory>
uv run python scripts/benchmark_reconciliation.py --output <new-directory> \
  --population <checkpointed-owned-data-directory> --source <Codex-transcript>
```

Use `--baseline <result.json>` for a matched regression comparison. See
[RECONCILIATION_QA.md](RECONCILIATION_QA.md#storage-modernization-benchmarks) for
tolerances and the [DuckDB upgrade procedure](RECONCILIATION_QA.md#evaluating-a-duckdb-upgrade).

## Maintained daemon bench profiles

`scripts/bench.py` keeps isolated fixture preparation and owned daemon execution
in one maintained tool. The `idle` profile enforces BRIEF's quiet entry, full
600-second CPU window and per-occurrence attribution, with an optional separately
reported pending-enrichment transition. Read the [bench instructions](scripts/recall_bench/README.md#conditioned-idle-cpu)
for paths, evidence, failure outcomes and explicit read-only installed observation.
Scratch daemon execution is the default; installed observation requires `--installed`.
