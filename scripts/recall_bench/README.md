# Bench profiles, admission, comparisons and pairs

These development jobs use the same outcome line and path policy as `prepare`
and `daemon-run`. Run `uv sync` in the tool checkout and in each `--build`
checkout first, then invoke `scripts/bench.py` with the tool checkout's
interpreter and `BENCH_WRITE_ROOTS` set to the absolute scratch directory (or
colon-separated directories) the job may write under:

```sh
BENCH_WRITE_ROOTS=/abs/path/to/scratch /abs/path/to/tool/.venv/bin/python \
  /abs/path/to/tool/scripts/bench.py <job> ...
```

Examples below write `bench <job>` for that command. Every path argument is
absolute. Inputs are disposable copies, never production recall directories or
an original rollback backup.

## Run files and cleanup

`daemon-run` stops and waits for its owned process groups, then retains the
entire `--run-dir` for the caller. The caller owns filesystem cleanup after
collecting evidence and any database snapshot needed for `prepare`/`compare`.
Runs always require fresh destinations; a retained directory cannot be reused.

`--output` holds the declared results and evidence: `result.json`, profile
verdicts/observations, CLI replies, process records and child stdout/stderr.
The retained run directory holds the disposable environment: database/WAL/FTS
sidecar, generated config, transcript pool, usage logs, diagnostics, spill/tmp,
model cache and canary/wrapper executables. Keeping it allows diagnosis of
failed or interrupted runs and comparison of completed databases. Embedding
also copies its run-directory trace into the output after shutdown.

The final outcome line and saved `result.json` include `scope.filesystem`:
`cleanup_owner: "caller"`, the absolute `run_dir`, and sorted `retained_paths`
relative to that directory, including both files and directories recursively.
This inventory is taken after process shutdown, on passed, failed and
incomplete runs that reach output creation. If the run tree cannot be safely
inventoried, `retained_paths` is `null` with an `inventory_error`; it is never
reported as an empty complete inventory. Such an error fails an otherwise
passed run and preserves an existing failed/incomplete outcome.

`leftovers` lists entries a failed job could not remove; it is not an inventory
of intentionally retained files. Owned-process cleanup is recorded in the
`stop` step and `processes.jsonl`. An empty `leftovers` list does not mean the
run directory is empty. Inspect both process and filesystem records before
removing disposable run and output directories when they are no longer needed.

## Arrival and historical backlog

```text
bench daemon-run --template <prepared-template> --build <checkout> \
  --output <new-evidence-directory> --run-dir <new-short-directory> \
  --profile arrival --arrival-count 150 --arrival-rounds 2 \
  --probe-delay 3 --arrival-interval 30

bench daemon-run --template <prepared-template> --build <checkout> \
  --output <new-evidence-directory> --run-dir <new-short-directory> \
  --profile backlog --backlog-files 25000 --window 60 \
  --with-arrivals --with-appends --scheduling-trace
```

Arrival starts and settles the daemon before creating fresh-mtime Claude
transcripts in ten project directories. Each burst has at least 150 files.
A Claude and a Codex probe follow at least `--probe-delay` seconds after the
burst finishes writing. Rounds begin at `--arrival-interval` intervals; the
interval must exceed the probe delay. Defaults are shown above.

Backlog creates historical Claude/Codex transcripts before daemon startup and
begins sampling once RPC is ready and historical pending work is observed,
without settling first. `--backlog-files` defaults to 1000 and `--backlog-age`
to 86400 seconds. At every sampled status, pending work minus all possible
nonhistorical files must remain positive. At least one successful historical
commit must appear in the daemon's own watch events during sampling. If history
drains too early or progress cannot be proved, the run is incomplete; use a
larger fixture or shorter sampling window at fresh destinations.

`--with-arrivals` adds the arrival schedule to backlog. `--with-appends` adds
the existing deterministic append schedule to either profile (default: one
appender, twenty writes, 250 ms intervals). Appends require a prepared source
pool, and accept the existing append workload options. The sampling window
extends to finish both scheduled writes and arrivals. Backlog must remain
active throughout this extended window. It includes initial discovery, so
append seeds are not guaranteed indexed before their first append; use the
dedicated append profile for its settled-seed contract.

Generated content and identifiers are deterministic (`--seed`, default 101).
`--generated-lines` defaults to four messages per file, at most 10000; total
generated files are bounded to 100000. Historical mtimes are aged; arrival
mtimes are fresh. No agent home is read. Every successful write retains its
relative path, byte count, content hash, token and monotonic write time in
`arrivals.jsonl`. Keyword searches record first exact lexical visibility for
every burst file and late probe, including source, exact written path and round.
A token at another transcript cannot satisfy a witness. `committed` and
`final` retain individual samples plus nearest-rank p95 and maximum. Burst
searches share a batch token to bound observer work without skipping files.
History and burst batches have separate namespaces, each sized to the query row limit.

Both profiles use the existing guarded launcher, PID readiness, supervisor,
final status/stats and cleanup. Complete raw/catalog drain, configured enrichment
readiness, zero generation errors, exact discovered file counts and every keyword
witness are required. The generated config disables background embeddings;
embedding queues may remain pending and their drain is outside these profiles'
completion claim. Missing observations and timeouts retain partial evidence and never
pass. Existing 2 s status, 5 s writer/checkpoint, 15 s p95 / 30 s maximum probe
and append freshness, and 4 GiB RSS floors remain enforced. Window process CPU,
RSS and I/O are separate from inclusive lifetime raw-selection/preparation
diagnostics in `scheduling` and `turns.json`.

After the sampling window, visibility callers finish every witness and stop.
Remaining historical work drains under one status caller, starting at most once
per second, while process CPU/RSS supervision continues. The drain deadline
covers both phases; it is not reset when witness polling ends.

`--scheduling-trace` adds bounded launcher-only Python 3.12 monitoring (64 MiB,
200000 records). It observes actual daemon scheduler rosters/choices and
selection, preparation, query/binding and fetch materialization costs, split
by active/recent/oldest query lane. Detailed monitoring stops after the sampling
window and retains an explicit cutoff, so trace size does not grow with the
remaining historical drain. `fairness` reports 4:2:1 slot labels,
oldest reservation, observed 7*N roster-rank obligations, active-path count and
sampling-window attribution. Disappeared/refused eligibility is censored and
reported; obligations still open at cutoff remain unqualified. Finite-work raw
drain checks starvation separately through the daemon's status and lifetime
diagnostics. Native worker CPU,
unobserved eligibility and full populated fairness remain unqualified. Parent
and child clocks overlap and must not be added. Missing trace seams, exhausted
bounds or fairness breaches fail. Instrumentation changes timing: use a
separate uninstrumented run for performance acceptance.

The same options follow `pairs -- ...`. Three pairs use six fresh supervised
daemon processes; every arm is retained and the first non-passed arm stops the
batch. `summarize` accepts both profiles and reports each run plus median/worst
probe freshness, drain, writer, calls and RSS. Detailed CPU/fairness evidence
remains in each arm. Small functional runs do not qualify populated #101/#56
performance, model residency, enrichment or installed hosts.

## Admission

```text
bench admission --template <prepared-template> --build <checkout> \
  --output <new-evidence-directory> --run-dir <new-short-parent> \
  [--negative-schema <canonical-decimal>]
```

The new run parent holds fixed `inspect`, `positive` and `negative` children;
it is not itself a data directory. All derived socket paths must fit the platform limit
before either copy is created. Output, run parent, template and checkouts must
be disjoint. A retry uses new output and run paths. Originals are never opened
by DuckDB. Every child uses the selected build's interpreter, registration gate,
config/path checks, scheduler/usage replacements, audit guard and owned-group
cleanup. `--ungated admission` is refused. No daemon or RPC server starts.

The job verifies the complete template, checks the build's seams and supported
schema in an empty guarded `inspect` environment. An incompatible negative
schema or missing build seams refuses before any template copy; the small
inspection environment and its evidence remain. The positive copy opens
read-only (with the build's bounded index probe) and through strict write admission, then makes
a separate negative copy from the original template. A supported older control
is normalized through strict write admission first. The control's newer logical
schema is written by the selected build's version writer and retained in a
nonempty WAL, with shutdown checkpointing disabled. The default negative version
is the selected supported schema plus one; an explicit value must be greater
than supported and at most 2147483647. No operation accepts paths, SQL, Python
or arbitrary callables.

Both negative attempts must raise the selected build's `SchemaTooNewError`
with the exact database and supported versions. The parent hashes DB, WAL and
optional SQLite sidecar before and after **each** refusal, after the child group
has stopped, without opening an engine connection. Missing and zero-byte files
are distinct. A wrong error, unexpected open, changed/deleted bytes or absent WAL
fails. Cancellation, child timeout or missing build seams is incomplete. No later
attempt runs after any non-passed step. Partial evidence remains inspectable.

`admission.json` retains requests, actual observations, per-refusal hashes and
safety evidence. `result.json` records the terminal outcome, step exit codes,
selected build and tool HEAD/dirty digests, template manifest, exact config,
environment class, limits and uncovered classes. Per-case `inspect/`, `positive/` and
`negative/` evidence subdirectories contain raw child output and the process
registry. A leaf emits one `recall-bench-admission/1` JSON document; diagnostics
are separate. Completed observations are `inspected`, `opened`, `prepared`,
`refused` or `error`; an observation alone does not establish job success.
Inspect these retained files after disconnection; do not infer completion from
an absent process or rerun an existing destination.

The job has a 7200-second work deadline, including copying and hashing, and a
900-second bound per admission child. At most seven admission children run.
Terminal documents are limited to 1 MiB and migration metadata to 4096 rows.
Returned connections retain the product's memory/thread settings (recorded in
each observation) with a 64 GiB spill bound applied before probe/control work.
Compatibility rejection happens inside product connection code before these
settings can be applied. These bounds do not certify whole-process RSS.

Success covers admission and per-refusal byte preservation. Same-schema opens
also retain schema/migration audit; an actual migration records before/after
without claiming unchanged audit. Probe incompleteness, divergence and
unverifiable samples remain observations, not a healthy-index verdict. Row
preservation needs the separate compare job on freshly prepared owned snapshots.
Migration completeness/runtime/resume, installed-host tasks, model/network paths
and daemon performance floors remain unqualified. This is the existing guarded
Python boundary, not an OS sandbox: live run/build names must never be repurposed.
The inherited name-stability and non-atomic Linux procfs inventory limits remain.

## Compare

```text
bench compare --before <prepared-template> --after <prepared-template> \
  --output <new-directory> [--memory-limit <bytes>]
```

A backup holds regular single-link files. Compare and pairs require
`recall.duckdb`; its adjacent WAL is included when present. `prepare` copies
other top-level files and preserves `repair-oracles/<reference>/<file>` records
without interpreting them. Both comparison inputs must
verify against a manifest written by `prepare`. Missing database payloads are
refused before output creation. For a completed
run, first prepare a template from an owned flat snapshot of its database, WAL
and sidecar. Current daemon run directories contain no tool comparison manifest;
unmanifested directories are refused. Tampered payloads, aliases and existing
outputs are also refused before creating output. Output cannot be inside either
input.

The job makes verified database/WAL clones under output, then attaches those
clones read-only. It compares every DuckDB base table's ordered column names and
types, then uses `EXCEPT ALL` in both directions to compare complete row
multisets, including duplicate multiplicity and NULLs. Row ordering and physical
storage do not affect equality. Views, constraints, indexes and the SQLite FTS
sidecar are outside this equality claim.

The default engine memory limit is 1 GiB; `--memory-limit` takes bytes between
1 MiB and 4 GiB. Two engine threads and a 64 GiB spill limit bound the comparison.
Spill stays under `output/spill`. The job has a four-hour deadline. TERM/INT
interrupt active queries and preserve partial output. Remove disposable
completed or partial outputs after their evidence is no longer needed.

`comparison.json` contains `equal` and one row per table. Equal inputs exit 0
with `passed`; differences exit 1 with `failed` and error kind `different`.
A table's `before_only`/`after_only` counts include duplicate copies. A schema
mismatch has column descriptions and null row counts because rows with different
shapes were not compared. `result.json` records the outcome, input manifests,
tool identity, settings and scope; stderr carries progress. Database-open or
resource failures retain a failed result, never an equality observation.

## Pairs

```text
bench pairs --lock <shared-queue-directory> \
  --baseline <checkout> --candidate <checkout> --template <prepared-template> \
  --run-parent <existing-short-directory> --output <new-directory> --count 3 \
  -- --profile idle --window 600
```

Each numbered pair runs baseline then candidate, using a new run directory and
output per arm. Each daemon-run is a child process inheriting its locked ticket;
killing the batch owner cannot release admission while that child still runs. The maintained FIFO bench lock is held per arm and released
before the next, so other lanes can interleave. A new queue must be inside a
write root; an existing shared queue passes the path policy and alias checks.
Never repurpose the queue or remove its mutex while any runner might use it.
Admission waits at most three hours and is cancellable.

The arguments after `--` are daemon workload options. They cannot override the
build, template, run directory or output. `--hold` is refused: use a separate
`daemon-run --hold` for a guest environment. The pair count is bounded to 1000.
Runs, evidence and queue must occupy disjoint directory trees. A completed
ticket may remain on disk until the next registration reclaims it; presence
alone does not mean admission is held. Use a dedicated short run parent; actual daemon runs still enforce the Unix
socket path limit.

`pairs.json`/`result.json` record every attempted arm, its outcome and exit code.
Each arm also has a saved outcome document, even if it refused before creating
its own directory. The first non-passed arm stops the batch: failed exits 1,
incomplete exits 2, and cancellation exits 128 plus the signal. No later arm is
started. A successful batch says all arms passed their own profiles; it does
not independently certify timing parity or any missing measurement class.

## Real embedding

`daemon-run --profile embed` enables the selected build's real BGE-small
backend: CPU ONNX on Linux and MLX on macOS. Other profiles keep embedding
disabled. The profile adds three deterministic Claude Code transcripts to the
fresh run's source pool: 36 mixed-length inputs, 36 maximum-length inputs, and
`--embed-rows` maximum-length inputs in a long batch (default 256, range 36–512).
Prefixes distinguish every input before truncation. Maximum and long-batch
inputs must actually tokenize to 512 tokens. The profile uses `--embed-rows`
as the product embedding batch size. Existing template contents also drain;
use an empty initialized database for a small functional run and an owned
populated template for scale qualification. Original templates are unchanged.

Pre-populate an **existing scratch** HuggingFace home under `BENCH_WRITE_ROOTS`
and pass it with `--model-cache`. Children remain offline. No host model cache
or live configuration is used. For example, from the tool checkout, with an
absolute scratch path substituted:

```python
from huggingface_hub import snapshot_download
snapshot_download(
    "BAAI/bge-small-en-v1.5",
    cache_dir="/absolute/scratch/model-cache/hub",
    allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                    "special_tokens_map.json", "vocab.txt", "onnx/model.onnx"],
)
```

On macOS include `model.safetensors` for MLX. Install that build's MLX extra
with `uv sync --all-packages --extra mlx`. The profile checks the cache's main
revision and hashes the tokenizer, config and selected weight artifact before
starting a daemon. Missing artifacts fail before a measurement. Runtime,
actual provider/device and model are recorded in the trace. ONNX must report
`CPUExecutionProvider`; the harness never switches providers as a fallback.

```text
bench daemon-run --template <prepared-template> --build <checkout> \
  --run-dir <new-short-directory> --output <new-evidence-directory> \
  --profile embed --model-cache <scratch-HF_HOME> --embed-record-reference

bench daemon-run --template <same-template> --build <candidate-checkout> \
  --run-dir <another-new-short-directory> --output <another-new-evidence-directory> \
  --profile embed --model-cache <same-scratch-HF_HOME> \
  --embed-reference <baseline-output>/reference.json

bench pairs --lock <shared-queue-directory> --baseline <baseline-checkout> \
  --candidate <candidate-checkout> --template <prepared-template> \
  --run-parent <existing-short-directory> --output <new-evidence-directory> \
  --count 3 -- --profile embed --model-cache <scratch-HF_HOME> \
  --embed-record-reference --duckdb-memory-limit 2GB
```

With reference recording, each pair's baseline writes `reference.json` and its
candidate compares with that **stored** baseline. An explicit
`--embed-reference` instead compares every arm with the supplied reference.
Recording a reference checks dimensions, finiteness and normalization; it does
not claim equivalence with an earlier build. Comparison requires identical
input order, backend and artifact hashes, 384 finite normalized coordinates,
maximum absolute coordinate error **≤0.002**, and identical ordered logical final
vector/hybrid records (source, relative source path, kind, role, text, timestamp
and tool fields) for the fixed `database performance` query. The tolerance
is declared before any candidate run and cannot be relaxed by a run option.
Recall IDs depend on absolute paths, so fresh run roots are normalized lexically
before comparing records; duplicate multiplicity and order remain significant.
Stored paths are never resolved or probed for this normalization.
ONNX and MLX references are separate. This single query is a functional
retrieval control, not the complete retrieval-quality qualification in
RECONCILIATION_QA.md.

`--duckdb-memory-limit 2GB|4GB` writes only the new run's config. The 4GB
control explicitly enables the product override; the whole-process 4 GiB RSS
floor still applies. Run separate three-pair batches for each allowance.
`--embed-model-timeout` (default 10, range 1–600 seconds) selects the actual
product idle-unload setting for this run. The observer never forces unload.
`--context-mode off|template|llm-local|llm-remote|llm-codex` (default `off`)
writes the run config's `[embedding.context] mode`, so the embed loop also
generates context and republishes changed keyword rows. Other profiles refuse
it. `llm-*` modes need their model or network backend on the host; the bench
supplies neither.

During enrichment, vector and hybrid searches, status, fresh live, and raw
search/show witnesses run concurrently. Twenty single-line appends begin when
512-token enrichment inference is observed, at 250 ms intervals. Each required
reader and at least one raw append must overlap an **enrichment** inference
interval; a query's own inference cannot satisfy that requirement. All raw
witnesses must become searchable and visible through show. Fresh eligible and
held embedding counts must both reach zero, and catalog/enrichment settlement
must complete. Missing observations, errors (including recovered DuckDB OOM),
unobserved unload, failed calls, exceeded floors or deadlines cannot pass.
Status/live ≤2 s, raw freshness p95 ≤15 s/max ≤30 s, writer/checkpoint ≤5 s and
RSS ≤4 GiB remain binding. A very fast or blocked workload that cannot show
concurrency is a failed/incomplete run, never evidence of overlap.

The selected build's guarded daemon loads observer-only instrumentation around
real load, inference and unload methods. It retains no model reference and
changes no numerical output or scheduling policy. A 100 ms sampler and boundary
observations record process CPU, elapsed time, sampled RSS peaks, retained RSS,
lifetime RSS high-water mark, and Darwin physical footprint via the build's
libproc SDK layout. The observer retokenizes captured synthetic texts to record
actual truncated lengths; this instrumentation and JSON output have overhead.
`embedding-trace.jsonl` stays in the owned run directory and is copied to evidence after shutdown; `embedding.json`,
`reference.json`, writer diagnostics, CLI replies and the usual result/process
records stay in the output directory. The trace is bounded to 128 MiB and
8192 captured vectors; exceeding a bound fails the run. Ordinary populated
texts are measured but their vectors are not copied into the trace.

`embedding.json` retains observations even when later equivalence verification fails,
with an explicit verification state and error. It retains every load/inference/unload window, whole-process
measurements, a post-inference idle window before unload, and overlap counts.
CPU is **whole-process**, including concurrent query inference and database work.
Intervals are inclusive and may overlap: do not sum nested or concurrent
windows. Sampled peaks can miss sub-100 ms transients; lifetime RSS high-water
marks include earlier phases. Retained memory after enrichment unload includes
the query model, which the product retains until daemon shutdown. Physical
footprint is unavailable on Linux, never reported as zero or substituted with
USS. `summarize` reports each run plus median/worst CPU, elapsed, memory,
footprint and idle observations; embedding settings/artifacts distinguish its
groups. A short idle window is not the ten-minute installed idle-CPU gate.

A small fixture demonstrates the tooling only. #57 still needs matched populated
ONNX and MLX qualifications and the full fixed-query retrieval controls; #139
needs the affected populated MLX database at 2GB plus a matched 4GB control.
CUDA and native GPU-kernel utilization remain outside this profile's claims.

## Recorded workload replay

`replay` answers one question: how much daemon CPU does a build spend on a real
day's work? It records a host's transcript appends as counts, makes the same
appends at the same speed against an isolated daemon, and checks that nothing
was lost. It is the before-and-after instrument for performance work.

```text
bench record --source-root claude_code=<dir> --source-root codex=<dir> \
  --start 2026-01-01T07:00:00Z --window 1800 \
  [--diagnostics <data-dir>/diagnostics.jsonl] --output <new-directory>

mkdir -p <existing-short-work-dir>
bench replay --trace <trace.json> --build <checkout> \
  [--build <another-checkout>] [--model-cache <scratch HF_HOME>] \
  --work <existing-short-work-dir> --output <new-evidence-directory> \
  --history-files 400 --runs 3 --quiet-runs 1 [--quiet-window 900] \
  [--load5-max 50]
```

Every `--build` checkout must already have its own `.venv` (`uv sync`). `--work`
must already exist under `BENCH_WRITE_ROOTS` and have a short path (Unix domain
sockets live under it); `--output` must not exist yet and must also be under
`BENCH_WRITE_ROOTS`. The final JSON outcome goes to stdout; progress events go
to stderr.

`record` only reads. `trace.json` holds, per file, an opaque number, its source,
starting size, age, and the time and record sizes of each append, plus the host's
read rates. Its schema admits only numbers, fixed vocabularies and the `type` of
records outside them, held to a short lower-case identifier, so it cannot hold text,
a session name or a path. `private.json` maps the numbers back to paths; it
never leaves the host. Append times are the records' own timestamps. Grok, Kimi
and Antigravity files are counted under `excluded` and are not replayed.

Record types matter because a parser that does not know one can stop resuming the
file and read all of it on every append. So `record` names each type its vocabulary
does not cover, whatever the current parser knows, and a synthetic file holds the
types its original held. An unknown payload inside a known Codex record is not
traced. After each run, `sources` counts the touched files the build could continue
(`with_checkpoint`), those it met unknown records in, and those it left partly
unindexed.

`replay` makes synthetic transcripts of the traced sizes and kinds, which anyone
can run. With `--private-map <private.json>` it copies this host's own bytes
instead; its work directory then holds private text.

Before its first run, each build indexes the starting files itself (`--history-files`
quiet ones, plus every file the window appends to) and keeps the result as
`<work>/<commit>/template`. Its later runs start from that index, so no run includes
one build catching up on another's. With several `--build` options the builds take
turns, and a different one opens each round, so a change in the host's other work
falls on all of them. Session ids depend
on absolute paths, so a build reuses `<work>/<commit>/r`, and runs go one at a time.
Use a new work directory to change the trace, mode, history size or embedding.

A window opens only once the daemon has caught up: its catalog scan is complete, no
source is pending or noticed, catch-up is over and nothing waits for embedding. The
`--warmup` seconds after that are not measured; `warmup_cpu_percent` shows whether
the daemon was really idle in them.

Reads are spaced evenly at the traced rate; a kind the host makes less than once in
two windows is left out. Appends run at real speed because coalescing depends on real time; there is no
time compression. The `summary` step gives each kind of window its median, worst
and range. `cpu_seconds` runs from the window's first instant until everything is
settled, at least `--tail` seconds after it, so deferred work still counts. Two
builds closer than `smallest_visible_difference_percent` are not told apart.
Compare CPU, not elapsed time.

CPU-seconds still rise with other work on the host: runs of one build have differed by
more than two releases did. `work_yardsticks` is the same CPU counted in units of a
small fixed job that the bench times every second, so a slower core raises both and
mostly cancels. Compare it as well as `cpu_seconds`, between runs on one host only, and
prefer pairs with a similar `load1_mean`.

The bench's own calls cost the daemon CPU: one status a minute, and for up to 40
appends one keyword search a second until the append is found. The run prices
those calls afterwards and reports `observer_cpu_seconds_estimate` beside the
headline without subtracting it. Freshness is therefore accurate to about a
second. Product floors are reported, not judged.

Those calls cost about 2 CPU-seconds in a 30-minute window. When a build's total is
of that order, take its CPU from runs with `--unobserved`, which makes only the
trace's own reads, and its freshness and latency from separate observed runs. Compare
builds only in the same mode.

`--load5-max` holds each preparation and run back until the host's 5-minute load is
below the limit.

A run fails if any appended message or command is not found by keyword search,
or a synthetic one is found twice. `replay-verify` then compares the stopped
database with a from-scratch index of the touched files by the same build, with
the ids this checkout's parser reads from them, and, for every other file, with
the starting index. Any row missing, extra or different fails it, and so does work
still undone five minutes after the window (forty with embedding). A lossy run still
reports its numbers, with what was `lost`; the comparison goes on and fails at the
end. Any other failure ends it and keeps the build's `r` and `s` directories for
diagnosis; remove them before the next run.

Embedding is off unless `--model-cache` names a scratch `HF_HOME` holding
`BAAI/bge-small-en-v1.5`. Measured runs then embed at the product's own pace, with
template context, batches of 64 and the host-load limit out of the way, so every run
does the same work. A session is embedded once it has been idle for ten minutes, and
the measurement ends only when nothing is pending, so these windows last longer:
compare them only with each other. Preparation embeds the whole starting index without
pauses, which takes about 0.1 CPU-seconds a row with ONNX. Verification does not
compare vectors. The jobs
`replay-prepare`, `daemon-run --profile replay` and `replay-verify` can also be
run one by one.

## Conditioned idle CPU

```text
bench daemon-run --template <prepared-template> --build <checkout> \
  --output <new-evidence-directory> --run-dir <new-short-directory> \
  --profile idle --window 600 [--hold]
```

The default idle window is 600 seconds. Entry requires a continuously observed
120 seconds without raw commits, active raw work or an active agent session,
with complete daemon live coverage and a drained/ready index. The latest daemon
diagnostic must cover the whole entry interval. A condition break invalidates
the window permanently. `--settle-timeout` bounds quiet entry as well as startup.
`--deadline` bounds the whole job, including entry and trailing diagnostics.

`idle-verdict.json` reports `passed`, `failed` or `invalid`. Passing requires
at least 600 measured seconds, mean process CPU <=5% of one core, every
periodic occurrence <=1 CPU-second, complete attribution, responsive reads
and RSS <=4 GiB. A short window or incomplete observation/attribution exits 2;
a breached measured floor exits 1. The normal final outcome line and
`result.json` remain authoritative, including cleanup failures. A window verdict
alone cannot prove the job passed.

`samples.jsonl` retains one-second cumulative process CPU, RSS, thread counts
and Linux I/O. `idle-observations.jsonl` also records every phase's raw-commit
count, active-session evidence, readiness and pending counts.
`idle-retries.jsonl` retains incomplete catalog-refresh snapshots. Each observation
may retry only a catalog census with no reported activity or pending raw work,
for at most two seconds and twenty attempts. The accepted snapshot must have
complete coverage; unresolved readiness remains invalid. Generation errors fail
the job. Readiness component fields accompany both accepted and retried snapshots.
`periodic-operations.jsonl` retains each diagnostic occurrence with its stage,
label, start/end and inclusive process CPU upper bound, including native
workers and concurrent work. Overlapping parent/child costs are **not additive**.
The bounded CPU diagnostics ring, rotating files, missing records, output failures
and unfinished operations are checked before attribution can pass. Older builds
without inclusive process CPU instrumentation cannot qualify. Active-session
absence is sampled once per second; raw commits use persistent cumulative counts.

For a separate pending-to-idle phase, add:

```text
--idle-transition --idle-model-cache <owned-flattened-HF_HOME-copy>
```

The cache must be a nonempty, single-link regular-file tree of at most 4 GiB,
with symlinks flattened beforehand. It is cloned into the run; the original is
never used by the daemon. Downloads remain disabled. This scratch workload uses
offline ONNX BGE-small, template context, `embed_idle_session=10` and
`embed_interval=1`. The fixture must have pending enrichment: the phase observes
held/eligible pending work finish before starting quiet entry. Missing models,
no observed pending work, or failure to drain is incomplete. Transition samples
and CPU/RSS totals are separate; they are not folded into idle CPU. This phase
qualifies only the declared backend and fixture. Record the model snapshot's
identity with the fixture evidence.

An installed service is observed only with explicit opt-in:

```text
bench idle-observe --installed --data-dir <explicit-existing-data-directory> \
  --config <selected-daemon-config-path> \
  --pid <expected-serving-pid> --output <new-evidence-directory> --window 600 \
  [--idle-transition]
```

This mode is read-only: it never starts, stops, signals, installs, restarts or
queries a service manager. It uses the explicitly selected configuration for the RPC client's embedding-policy comparison (an absent config path means defaults). The file must match the daemon's effective embedding settings, including environment overrides. It checks the serving PID, reads the existing daemon's
status/live RPC and diagnostic files, samples that process, and writes only
under `BENCH_WRITE_ROOTS`. Cancellation leaves the daemon running. Its configured
enrichment must already be enabled for transition observation. No sessions are
interrupted to obtain quiet. An installed trace still needs the issue's separate
memory, correctness, freshness, writer and retrieval qualification; a scratch
trace demonstrates the tool only. `idle-observe` results are separate from the
scratch `daemon-run` inputs accepted by `summarize` and `pairs`.
