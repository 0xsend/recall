# recall Specification

Session recall and analytics for AI agents (Claude Code, Codex, Pi Agent, Grok, Kimi Code).

## Overview

`recall` indexes AI agent session files into a unified DuckDB database, so that operators and agents can follow running sessions, continue earlier work, and search past sessions. The same index provides analytics and permission suggestions based on actual usage patterns.

**Primary use case:** Follow what agents are doing now, and continue a session where its work left off.

**Also supported:** Analyze tool usage across Claude Code, Codex, and Pi Agent sessions to identify safe auto-approve permissions and understand development patterns.

## Design Decisions

### Systemd poll activation

- 2026-11-02 — **provisional; high risk: service configuration.** A poll timer uses the configured interval for its first activation and its existing service-relative recurrence (REQ-DAEMON-090). Plan revision 2 was approved by Kimi; specialist review and human merge remain required. No new scheduling knob, accuracy override, or launchd change is introduced.

### Systemd poll snapshot reads

- 2026-11-02 — **provisional; high risk: public CLI/RPC contract and database ownership.** The approved revision-2 poll-read mechanism incorporates the binding CLI design review: timestamped essential stderr provenance, same-snapshot internal coverage, pinned refusals and narrow explicit supersessions. See [Owned systemd poll snapshots](#owned-systemd-poll-snapshots). No new flag, wire method or success field is added.

### Error Handling

| Scenario | Behavior |
|----------|----------|
| Malformed JSONL line | Acknowledge only the records before it; keep prior indexed history; leave the source retryable with a `malformed_record` diagnostic until the bytes change (REQ-PARSE-020, REQ-INDEX-025) |
| Unsupported record (valid JSON, unknown to the adapter) | Acknowledge it and keep parsing; publish the supported records when no indexed message or tool call is dropped; keep the source parked `unsupported` with its diagnostic while it holds the record. A parse rejected for another cause (a malformed record, dropped history) fails with that cause and is retried (REQ-PARSE-020, REQ-INDEX-025, REQ-RECON-029) |
| Corrupted session file | Skip file, log error, continue indexing |
| Mid-write session | Parse available lines, mark as incomplete |
| Database corruption | Error on run; recovery is offline `recall db rebuild-indexes`, a confirmed manual `recall compact`, or a matched restore of the database, write-ahead log, keyword sidecar and recovery files together. The released 0.46.1 `recall index --recreate --yes` is named only as prohibited for an upgraded database (REQ-SCHEMA-002, REQ-MIG-004) |
| Schema mismatch | Newer database: refuse with supported/database versions and upgrade or pre-upgrade-backup restoration guidance; never recommend `--recreate`. Older database: attempt supported automatic upgrades (see Migration Policy); an unsupported or very old version is refused with the same recovery options and prohibition (REQ-SCHEMA-002). |

### Session Identity

**Session ID generation:** `SHA256(source:absolute_path)[:16]`
- Deterministic - same file always gets same ID
- Collision-resistant across sources
- Reproducible for debugging

**Message ID generation:** `SHA256(session_id:idx)[:16]`
- Unique within session via message index
- Stable across reindexing (same session + idx = same ID)

**ToolCall ID generation:**
- With message: `SHA256(message_id:idx)[:16]` where idx is position within message
- Orphan calls (message_id is null): `SHA256(session_id:orphan:global_idx)[:16]` where global_idx is the tool call's sequential position within the session's orphan calls
- Stable across reindexing (deterministic from source data)

**Orphan tool calls:** Codex `function_call` events that appear outside message blocks are stored with `message_id=NULL`. Their `idx` field represents position among orphan calls in the session (0-indexed).

### Parser Protocol

**SessionParser protocol:**
- `source: Source` — which agent source this parser handles
- `parse(path, offset=0) -> ParseResult` — parse a session file from a byte offset
- `watch_root() -> Path | None` — root directory to watch for file events
- `file_pattern: str` — glob pattern for matching session files (e.g., `*.jsonl`, `rollout*.jsonl`)

**ParseResult:**
- `session: Session` — full session object when `offset=0`; partial session (new messages + merged metadata) when `offset > 0`
- `next_byte_offset: int` — byte position after the last successfully parsed line; stored in `session_state.last_byte_offset` for resume
- `is_full_parse: bool` — whether this was a full parse (offset=0) or incremental

When `offset > 0`, the `Session` object contains only newly parsed messages and tool calls. Session-level metadata (`ended_at`, token counts) reflects values from the new lines only — the caller merges these into the existing DB row. Token merge semantics are source-aware: delta-token sources are added, while cumulative-token sources are merged as absolute totals.

### Incremental Indexing

**Staleness detection:** `file_mtime + file_size`
- Reindex if either changes
- Stored in `session_state.file_mtime` and `session_state.file_size`
- Skip unchanged files for fast incremental runs

**Byte-offset resume:** Session JSONL files are append-only. The indexer tracks `last_byte_offset` per session in `session_state`. On re-index of a changed file:
- If `last_byte_offset > 0` and `file_size >= last_byte_offset`: seek to offset, parse only new lines
- If `file_size < last_byte_offset` (file truncated/rewritten): fall back to full parse from offset 0
- New sessions (no stored offset): full parse from offset 0

**Incremental reindex workflow (when file changed, offset > 0):**
1. Seek to `last_byte_offset`
2. Parse new JSONL lines only
3. Merge session metadata incrementally (update `ended_at`, merge token counts according to source semantics, preserve `started_at`)
4. Insert new `messages` / `tool_calls` and their embeddings
5. Update `session_state` with new `file_mtime`, `file_size`, and `last_byte_offset`
6. Commit transaction

**Full reindex workflow (new session or offset 0):**
1. Begin transaction
2. Parse file from byte 0
3. Upsert mutable `session_state` and `message_state` rows in place
4. Delete removed `tool_calls` / `messages` rows and their embedding table rows
5. Insert newly discovered `messages` / `tool_calls`
6. Commit transaction

Deletion detection is only performed during full parse (offset 0). Append-only JSONL files do not remove lines, so incremental parsing does not need to detect deletions.

The `is_complete` flag reflects the latest parse state — TRUE if all parsed lines decoded successfully.

**Discovery ordering:** File discovery is sorted by `file_mtime` descending (newest first). This ensures recent sessions are indexed and searchable before older history during full reindexes and catch-up scans.

**Note:** No foreign key constraints are used (see `REQ-SCHEMA-003`). Deletions can be performed in any order but embedding tables should be cleaned up alongside their content tables.

### Concurrency

**Advisory file lock** at `~/.local/share/recall/recall.lock`
- Fail fast if another `recall index` is running
- Lock released on process exit (normal or crash)
- Database writes remain serialized under this lock even when any future parse/preparation concurrency is enabled.

**Read/write isolation:**
- `REQ-CONC-001`: Read-only CLI commands (`search`, `list`, `show`, `stats`) must use read-only database connections that do not block or conflict with concurrent write operations from the daemon or other index processes.
- `REQ-CONC-002`: Write operations must checkpoint and release the database file lock between discrete units of work (per-session index, FTS rebuild, runtime state update). Long-lived daemon processes must not hold the database lock during idle periods.
- `REQ-CONC-003`: If a read-only connection fails because the database does not yet exist, the command must fall back to creating the database via a read-write connection.

- `REQ-CONC-004`: Cooperating daemons and offline status snapshots for one canonical database pathname MUST acquire the same exclusive OS advisory gate at `<resolved-db-path>.ownership`, separate from the discrete-writer `recall.lock`. Daemon ownership begins before stale socket/PID cleanup, bind or database probes and ends after RPC admission, background work, executors, database handles and owned runtime artifacts have drained. Failed or cancelled acquisition MUST NOT change another owner's socket/PID. Startup failure and cancellation unwind the same scope. Checks: `tests/test_services/test_database_ownership.py` (startup status, startup failure, cancellation and artifact preservation).
- `REQ-CONC-005`: Offline status MUST try ownership without waiting, open only an existing database read-only, and detach runtime state, pending counts and catalog coverage inside one ownership scope before closing its handle. Missing files, occupied gates and unusable gates return unread/unavailable state without creating or migrating a database or attempting an unguarded fallback. This status-specific rule supersedes the creation fallback in `REQ-CONC-003`; daemon-supplied connections read under existing daemon ownership. Advisory CLI notices remain RPC-only with auto-fork disabled. Checks: `test_missing_offline_status_never_creates_database`, `test_daemon_waits_for_the_complete_offline_snapshot`, `test_gate_permission_error_is_explicit_and_does_not_open_database`, and the offline status paging suite.
- `REQ-CONC-006`: A starting daemon behind an offline snapshot MUST wait asynchronously for at most five seconds for ownership. Failure MUST identify the database/gate and a retry remedy, leaving existing runtime artifacts untouched. Acquisition errors MUST identify the unusable gate/path without changing its permissions. Checks: `test_daemon_timeout_preserves_another_owners_artifacts`, `test_daemon_waits_for_the_complete_offline_snapshot`, and the gate permission regression.
- `REQ-CONC-007`: The advisory gate MUST NOT be unlinked; OS owner exit releases it without manual cleanup. Symlink/relative database aliases and `RECALL_DB_PATH` selecting the same canonical pathname share ownership, while distinct databases have independent gates. A stale live PID alone MUST NOT suppress offline reads after gate acquisition; this supersedes the PID-only suppression/reuse limit in `REQ-DAEMON-074`, retaining its fields and external DuckDB lock-conflict attribution. Hard-linked aliases, mixed old/new binaries and external noncooperating tools are outside this pathname protocol. Checks: `test_owner_death_and_symlink_alias_recover_without_cleanup` and the author rehearsal's independent-database/override/restart scenarios. Actual macOS kernel behavior requires a macOS rehearsal before cross-platform qualification.

- `REQ-CONC-008`: Unavailable local status MUST preserve the snapshot failure reason, including the gate path and retry remedy for contention, in `runtime_unavailable_reason` and the text `Database:` line. A pid file alone proves neither daemon identity nor database ownership: local unavailable status leaves `daemon_pid` null, while served RPC status identifies its own daemon. External DuckDB conflicts still name the holder PID from DuckDB’s error as another process. While a live owner repairs indexes (`REQ-RESIL-016`) the reason keeps this text as its prefix and appends `; automatic index repair in progress (…)` with the phase, table progress and elapsed time (or the stalled form). This supersedes `REQ-DAEMON-074`’s local PID attribution and generic RPC-wait text without changing its fields or unread-count/notice rules. Checks: `test_unavailable_snapshot_does_not_attribute_a_stale_live_pid`, `test_status_preserves_the_snapshot_reason_when_rpc_is_down`, and `test_daemon_status_reports_the_database_holder_without_inferring_daemon_identity`.

### Agent-First CLI Contract

#### Requirements

- `REQ-CLI-001`: `recall` must expose a machine-readable command manifest via `recall --llms` and a targeted schema view via `recall schema <command...>`. The manifest is the source of truth for command arguments, options, environment variables, output shape, examples, and safety metadata. Each option's `flags` array derives its exact accepted spellings from the registered command definition, including short aliases and negative boolean switches; `name` remains the request parameter name. `fleet status` describes the existing read-only inventory probe and its host-status rows. Introspection does not contact inventory hosts or open a database.
- `REQ-CLI-002`: Every command must support structured output formats. Human-readable text is allowed for TTY use, but non-TTY stdout must default to structured output without requiring `--json`.
- `REQ-CLI-003`: `--json` is shorthand for `--format json`. Supported structured formats must include `json`, `jsonl`, and `toon`. `--json` with `--format auto` or `--format json` produces JSON. `--json` with a non-JSON format (`text`, `jsonl`/`ndjson`, or `toon`), or an unsupported `--format` with or without `--json`, is a validation error (exit 2) rather than a silent choice or a traceback. These rules also apply through `--params` (amended for #92).
- `REQ-CLI-004`: Structured output must be deterministic and compact. Output emitted for agent use must not include surrounding prose, ANSI escape sequences, or progress text on stdout.
- `REQ-CLI-005` **[high-risk public CLI/RPC contract]**: Errors must have stable machine-readable codes and details in structured modes. Commands must not leak raw Typer tracebacks for expected operational failures such as validation errors, schema mismatch, or database lock contention. A daemon-served search whose SQLite keyword read meets another connection's lock exits 1 with CLI `LOCKED` and RPC `APP_LOCKED` (-32000). CLI `error.details` and RPC `error.data` carry exactly `{kind: "keyword_index_locked", retryable: true}`. The message identifies the absolute sidecar path, names another SQLite connection as the holder, and advises retrying after release. The failure marks keyword readiness false until a read succeeds. Existing SQLite timeout and search deadline behavior apply. Pure vector searches without a tool have no keyword-index dependency. Poll snapshots and older daemons continue to report this failure as `RUNTIME`. During a staggered upgrade callers accept both codes and use `details.kind` to identify the retryable keyword lock. Checks include `test_req_cli_005_keyword_index_lock_is_retryable` and `test_req_fts_sidecar_018_locked_keyword_read_reports_search_unready`.
- `REQ-CLI-006`: Mutating commands must support `--dry-run`, returning the resolved request and declared operation metadata without executing side effects. For `index`, preview and execution share index-argument validation, including workers, time/context filters, nonexistent nonempty roots and incompatible combinations, with the same validation error and exit code (`tests/test_cli/test_index_validation.py`); preview does not contact the daemon or check its runtime state. A nonexistent nonempty root fails before indexing or daemon contact with `VALIDATION`, exit 2, and `root does not exist: <expanded path>`; direct index RPC rejects it as `INVALID_PARAMS` before database work. The CLI resolves a nonempty root to an absolute canonical path against the caller's working directory and uses that path for both preview and RPC transport (`test_index_relative_root_across_working_directories`). Root filesystem errors, including inaccessible parents, symlink loops and overlong names, return structured `VALIDATION` / exit 2 in both CLI modes and `INVALID_PARAMS` in RPC (`test_index_root_filesystem_errors_are_structured`). Failed home expansion (unknown `~user` or unavailable current-user home) returns `cannot expand root: <supplied root>: <reason>` through the same structured `VALIDATION` / exit 2 and RPC `INVALID_PARAMS` paths before indexing (`test_index_rejects_unexpandable_root_before_rpc`, `test_index_rejects_unavailable_current_user_home`, `test_index_rpc_rejects_unexpandable_root_before_database_work`). An omitted or empty root retains configured-source indexing. Confirmation follows `REQ-CLI-007`, and `--fields` projects the selected response shape (preview or execution summary).
- `REQ-CLI-007`: Destructive commands must require explicit confirmation in non-interactive mode. `recall index --recreate` must fail fast unless `--yes` is provided or `--dry-run` is used.
- `REQ-CLI-008`: Command manifests must classify operations with `mutates`, `destructive`, and `idempotent` metadata so agents can reason about safety without scraping prose help.
- `REQ-CLI-009`: Commands must accept a raw JSON request payload via `--params <json>`. Payload fields map onto the same validated request schema as flags and arguments; explicit CLI arguments override `--params`.
- `REQ-CLI-010`: High-volume commands must expose context-window controls. At minimum, `recall list` and `recall search` must support `--limit`; `recall show` must support output filtering and message limiting.
- `REQ-CLI-011`: Structured commands that return objects or arrays must support `--fields` to project top-level fields in structured output. Unknown fields must fail validation. For `recall compact`, unknown fields return `VALIDATION` and exit 2 before any database or daemon work in both dry-run and apply modes (`test_compact_rejects_unknown_fields_before_work`).
- `REQ-CLI-012`: Human-only notices and progress updates belong on stderr. Structured stdout must remain reserved for command data.
- `REQ-CLI-013`: Non-TTY stdout must default to TOON format for token-efficient agent communication. `--json` forces JSON. `--format` overrides the default. Supported formats: `auto`, `text`, `json`, `jsonl`, `toon`. Introspection commands (`--llms`, `schema`) always emit JSON regardless of format since their output serves schema discovery where JSON is the standard interchange format.
- `REQ-CLI-014`: When `toon-format` is unavailable at runtime, the CLI must fall back to JSON with a one-time stderr warning per process. This enables graceful degradation in minimal installations.
- `REQ-CLI-015`: Commands may emit call-to-action suggestions (CTAs). In TEXT mode, CTAs render on stderr as `Next:` hints. In structured modes, CTAs appear only when `--cta` is passed, wrapping the response in `{"data": <original>, "cta": [...]}`. The `data` value is the selected command payload, including the opt-in fleet page from REQ-FLEET-MERGE-007.
- `REQ-CLI-016`: CTA suggestions must be contextual — using real IDs and values from the command's output data to pre-fill suggested commands. Generic placeholders are acceptable only when no concrete values are available.
- `REQ-CLI-017`: Every `recall search` result must carry a boolean `lexical_match` field indicating whether the result matched the lexical (BM25/FTS) leg of the query. Keyword-mode results are always `true`; pure vector results are always `false`; hybrid results are `true` only when the row also matched the keyword leg. This lets callers distinguish a keyword hit from a semantic-only neighbor in a single field that survives `2>/dev/null`.
- `REQ-CLI-018`: When `recall search` returns results but none have `lexical_match=true` and the requested mode is not `vector`, the CLI must emit a stderr advisory that the results are semantic-only and may be unrelated. The advisory is human guidance and must not appear on structured stdout (per `REQ-CLI-012`).
- `REQ-CLI-019`: When `recall search` returns zero results, the CLI must emit actionable stderr guidance (widen the query, confirm indexing via `recall show`/`recall list`, that parked `coverage.unsupported` sources are a recall parser gap to file or fix, and that recall does not index commands run directly in a terminal). The guidance must never name the mode the query already ran in, and must name another mode only where that mode can return more: `--mode keyword` is told to drop the flag so `auto` adds the semantic leg when the host has embeddings, `--mode vector` is told to try `--mode keyword` for exact matches, and `hybrid` or `auto` get no mode hint at all because both legs already ran. Ordinary local-only zero-result `--tool` search retains its unfiltered re-probe and reports total and lexical counts when available, including ordinary owned-poll behavior and the CLI-023 keyword-unready override. Fleet never makes a local-only re-probe and emits `note: 0 results with --tool <name>. The filter restricts to <name> tool calls and excludes message text — retry without --tool.` It claims no fleet-wide unfiltered count. Acquisition is separate from the pure renderer and follows the invocation read policy. Pending guidance consumes an enabled, permitted, available detached status/coverage observation with CLI-023's age floor. Ordinary local-only reads may reuse owned-poll coverage; otherwise one allowed non-starting daemon_status(limit=1) attempt is shared with the health notice. Fleet permits live local status only after selected local success, never poll coverage. Failed or unselected local means no attempt or local backlog assertion; remote success alone does not authorize one. These are local observations, not fleet-wide completeness.
- `REQ-CLI-020`: `recall show` must resolve a bare lowercase-hex session id of 6–31 characters as a prefix of the internal 32-hex session id via an indexed table lookup. A unique match resolves to that session; multiple matches fail fast with an error listing the candidate ids; zero matches fail fast with `session not found`. A prefix-shaped miss must never trigger the unindexed-session filesystem scan — that scan reads every Codex rollout file and exceeds the 30s RPC read timeout, which previously turned every prefix lookup into a `RUNTIME` timeout error.
- `REQ-CLI-021`: The CLI status notice (`render_status_notice`, emitted on `recall search`, `recall list`, `recall stats` and each of its subcommands — `tools`, `bash`, `tokens`, `usage`, `skills` — and `recall daemon status`) must warn when the daemon reports `version_drift` — i.e. the running daemon's package version differs from the resolved binary version (including when binary metadata is missing after a reinstall). The warning must name both versions and direct the operator to `recall daemon restart`. This surfaces the recurring failure where an upgraded `recall` keeps serving stale daemon code (old parsers, un-applied fixes) until restarted. The notice is stderr-only per `REQ-CLI-012`. When a command renders structured (non-text) output, the notice must still reach stderr but drop the human-oriented informational line (index freshness) via `include_informational=False`, so agents using `--json`/`--toon` receive actionable health warnings without a status line on every call.
- `REQ-CLI-022`: The daemon must cache its most recent `estimate_bloat_ratio` (computed once at startup when the database file meets `compaction.min_bytes`, and refreshed on every auto-compact check that meets `compaction.min_bytes` — including updating the cache to the post-compaction ratio after a successful compact, so the notice stops warning about bloat already reclaimed; databases below `compaction.min_bytes` skip the storage scan and set `bloat_ratio` to null because block-granularity noise at small sizes is not actionable and auto-compaction skips them) and expose it via `daemon_status` as `bloat_ratio`, alongside `bloat_ratio_threshold` and `bloat_auto_trigger`. All three fields must be listed in the `daemon status` manifest so they are projectable via `--fields`. When `bloat_ratio >= bloat_ratio_threshold`, `recall daemon status` warns on stderr naming the ratio and either that the daemon will auto-compact (when `auto_trigger`) or that the operator should run `recall compact --yes`; ordinary read commands (`search`, `list`, `stats`) emit the bloat warning only when `auto_trigger` is false so manual compaction is required, avoiding repeated non-actionable warnings while auto-compaction is enabled. Database bloat is otherwise invisible until it degrades queries or trips an out-of-memory failure; the estimate must never be recomputed synchronously on the status path (it scans storage metadata and is too slow per call). The notice is stderr-only per `REQ-CLI-012`.
- `REQ-CLI-023`: The CLI status notice (same surface as REQ-CLI-021, subcommands included) must warn when reconciliation coverage reports any `unsupported` sources. The warning names the count, that those transcripts are parked on parser diagnostics rather than missing, and that the caller must file a recall issue or fix the parser. When `reconciliation.unsupported_summary` is present it names up to three groups (source, record detail or that an older payload omitted the detail, and file count) and points at that field rather than at a source page. When the field is absent, the notice points at `reconciliation.source_page` diagnostics, which an older daemon still returns. It is stderr-only per `REQ-CLI-012` and still emits in structured modes (`include_informational=False`). A zero or absent unsupported count is silent.

  The same notice must also warn when `reconciliation.pending` is nonzero **and** the backlog has aged past a noise floor — transcripts recall discovered and has not committed. `recall live` already refuses to let a caller infer absence from an incomplete page; `search`, `list` and `stats` are where that inference is most costly and were silent about it, so they name the pending count, add that the catalog scan has not finished when `catalog_scan_complete` is false, and point at `recall daemon status --json --fields reconciliation`. `catalog_scan_complete` is only detail: a host that indexes without ever reconciling reports an unfinished scan permanently, and an always-on warning is one nobody reads. A zero or absent pending count is silent.

  The noise floor is the largest `reconciliation.coverage[].oldest_pending_age` among roots whose `configuration` is not `disabled` — the seconds the longest-waiting discovered transcript has gone uncommitted. It must exceed 300s for the notice to fire. Without it, a watch host warns permanently: every append puts its own live session back in `pending` for the seconds before the daemon commits it, so `pending > 0` is the steady state rather than a backlog, and `--json` callers receive the warning on every call. When the payload reports no age for any eligible root the notice fires on the count alone, because under-warning about coverage is the costlier error. The zero-result `search` guidance of `REQ-CLI-019` applies the same floor: a seconds-old append never explains why a query matched nothing.

  A command must read `daemon_status` at most once per invocation and render each coverage fact at most once on stderr. When invocation policy permits a status read, `recall search` requests `limit=1` — the notice consumes one count, not the 100-row default source page — and reuses that reading for both the health notice and the `REQ-CLI-019` zero-result clause; when the clause states the backlog, the notice omits its pending-coverage part so the fact does not reach stderr twice.

  For a local `recall search` that uses the keyword leg (keyword, hybrid, auto/omitted mode, or any `--tool` request), `reconciliation.keyword_search_state=unready` emits the existing incomplete-results warning on stderr in every output format. The warning replaces zero-result widening and tool re-probe guidance, and semantic-only lexical-miss guidance, while preserving stdout and exit status. `recent_writes` adds a stderr note that active sessions may be missing their latest messages and retains ordinary guidance. `ready` adds no readiness notice. When the state is absent or unrecognized, an explicit `keyword_search_ready=false` emits the existing warning. A true or absent legacy flag leaves ordinary guidance in place. Pure vector requests without `--tool` and fleet searches keep their existing behavior. A failed daemon keyword read caused by a sidecar lock follows REQ-CLI-005. Checks: `test_search_warns_when_its_keyword_leg_is_unready`, `test_search_notes_recent_writes_and_keeps_its_guidance`, `test_search_unready_notice_obeys_status_opt_out`, `test_search_unready_notice_keeps_pending_coverage_once`.

  Status/coverage acquisition is gated on `[cli] status_notices` and uses non-starting reads. Ordinary local-only tool query acquisition retains CLI-019's ordinary primary lifecycle; fleet tool reprobes are forbidden. Fleet/default-census advisory acquisition uses the same invocation owner: only selected successful local permits one live status attempt, never poll coverage. Unavailable status is omitted without retrying local or changing exit. Renderers perform no RPCs. CLI-021/022/023 notices require an enabled, permitted, available observation; aggregate failure/unselection fetches none.
- `REQ-CLI-024`: `recall show` must project each message onto what the caller asked to see, identically in text, structured, and `--follow` output. `--thinking` gates the `thinking` and `thinking_embedding` fields: without it they are absent, not null, while `has_thinking` remains so a caller still learns that thinking exists. `--tools` continues to gate tool calls. A message left with no `content`, no visible `thinking`, and no tool calls must collapse to a summary row — `id`, `idx`, `role`, `timestamp`, `has_thinking`, and a `summary` naming what was withheld and the flag that reveals it — instead of a record whose every payload field is null; text mode renders it as one line with no trailing blank. The summary carries `tool_call_count` only when `--tools` was passed, because a read that never requested tool calls cannot honestly report zero. Before this, `--thinking` changed only the text renderer, so the structured output agents actually read was byte-identical with and without it, and a 185-message session returned 169 blank records whose payload appeared only under `--tools`.
- `REQ-CLI-025` **[high-risk public CLI contract]**: Local search renders `search_progress` waiting/released notifications as flushed plain stderr lines in every format, including JSON, JSONL and TOON; structured stdout keeps the existing final success/error shape. Waiting says `search: waiting for embedding drain (preference up to 5s; request deadline 30s)`; release says `search: embedding preference ended after 5.00s (limit reached); joining scan admission` or `(drain idle)`, using actual wait duration. Retry lines start `search (attempt 2):`. The ordinary non-fleet local-only unfiltered guidance reprobe for an empty `--tool` search renders no progress, including when that probe times out. No cursor control, polling, new flags, or fleet progress transport. Unknown notifications and older daemons remain compatible. Checks: `test_search_progress_stays_on_stderr_in_every_format`, `test_search_timeout_details_reach_structured_cli_error`, `test_unknown_notifications_are_ignored`, `test_empty_tool_search_guidance_does_not_render_probe_progress`.

- `REQ-RECALL-0145-H1`: `recall snapshots gc [--days N] [--dry-run] [--yes]` must prune top-level entries in `<data_dir>/snapshots/` whose top-level mtime is older than `--days` (default 7). Output reports `removed_paths`, `kept_paths`, `failed_paths`, `total_bytes_freed`, and `dry_run`. `removed_paths` contains only paths verified absent after deletion, while `failed_paths` contains stale entries that could not be statted, removed, or verified absent. It operates only inside `<data_dir>/snapshots/`, refuses paths that resolve outside that directory, and treats a missing snapshots directory as a no-op.
- `REQ-RECALL-0145-H4`: `recall snapshots list` must report the entries in `<data_dir>/snapshots/` read-only, as `snapshots_dir`, `snapshots_dir_missing`, `entries`, `entry_count`, `total_bytes` and `unreadable_paths`. Each entry carries its `paths`, `total_bytes`, `age_seconds`, and the two reasons gc leaves an entry alone: `retained` for a recovery backup and `paths` outside the directory, `partial` for a snapshot missing one half of the DuckDB/FTS-sidecar pair. Entries are ordered oldest first. It must mutate nothing, must be registered in the manifest as non-mutating, and must derive its grouping from the same scan `gc` uses, so a listing never describes a grouping the pruner does not apply. Without it, the only way to see what is on disk was to ask a destructive command what it would destroy — and `gc --dry-run` never shows the retained recovery backups a rollback depends on.

- `REQ-CLI-026`: Every indexed session selector (`show`, including fresh/delta/follow; `search --session`; `list --session`; `live --session`; `live mark --session`) uses one resolver. Exact recall IDs take precedence over exact source session IDs, then unique 6-31 lowercase hex recall ID prefixes. Source/host filters, where available, scope source-ID and prefix lookup; an exact recall ID or exact source ID found only outside the requested scope is an error and never falls through to a prefix. Ambiguous identifiers fail with a bounded, deterministically ordered list of candidate recall IDs, sources, and hosts, directing the caller to an exact recall ID. Host fragments in ambiguity and out-of-scope text diagnostics use REQ-FLEET-MERGE-001; structured messages retain the raw values, existing shape, code and exit. Service refusals carry typed host fragments to the CLI text boundary instead of interpolating them into human messages. The private socket response extension `_host_message` carries these fragments separately from the unchanged error object; it never becomes a field in CLI structured output. The optional extension follows the compatibility and trust contract under Daemon RPC; absent or invalid metadata retains legacy diagnostic rendering. Unknown read identifiers fail explicitly with “unindexed sources were not searched”; they never return a misleading empty search result. Resolution reads only indexed identity metadata and never discovers files or loads message bodies. List/live filters apply before pagination and preserve their existing time/project/liveness rules and output envelopes. The CLI sends session-filtered roster requests through `recall.list_by_session` / `recall.live_by_session`, whose typed parameters require a session string, so an older daemon rejects the method instead of ignoring the selector; unfiltered callers retain `recall.list` / `recall.live`. Session filters on search/list/live are local-only and cannot be combined with fleet. Live marks resolve on the local host, infer the indexed source when omitted, and store the resolved source ID; ambiguous identifiers or conflicting canonical source/host scope never write a mark. An unknown live-mark identifier retains the SessionStart contract: it is a source ID for the supplied source, defaulting to Claude Code, even before the transcript exists. An indexed session without a source ID cannot be marked.
- `REQ-CLI-027` **[RISK-HIGH — public CLI/JSON contract]**: Primary CLI commands, including default and explicitly paged daemon status and live reads, map temporary socket-admission pressure to RUNTIME, exit 1, the message `daemon busy: socket admission temporarily unavailable; retry this command`, and structured error details `{kind:daemon_busy, phase:connect, retryable:true}`. Text errors use stderr and empty stdout; structured modes use the existing error envelope and no stdout notices. Successful payloads are unchanged. Best-effort status notices remain omitted on busy. Best-effort live mark retains marked=false/exit 0 with the busy reason and its existing stderr skip note, without auto-fork or mutation. Checks: `test_socket_admission_busy_is_an_explicit_error`, `test_busy_error_survives_projection`, `test_busy_live_mark_is_a_nonfatal_skip`, `test_busy_advisory_does_not_replace_a_successful_command`.

- `REQ-CLI-032` **[high-risk public CLI contract]**. `daemon pause` and `daemon resume` report the confirmed reconciliation state in text mode, and `daemon migrate-storage` reports the operation ID and status. A storage result of `failed` or `timed_out` exits 1 in every format and prints an available error message to stderr in text mode. These three commands validate the resolved format and field projection before dispatching any RPC. Checks include `test_daemon_maintenance_reports_confirmed_text`, `test_daemon_maintenance_rejects_invalid_fields_before_rpc`, `test_storage_cli_reports_failed_operation` and `test_storage_cli_deadline_is_not_completion`.
- `REQ-CLI-033` Local `search --json --with-missing` (also `--format json`, boolean `with_missing` in `--params`) wraps the usual hits in `sessions` and reports possible gaps in `missing`, even with zero hits. Reject fleet and other formats with exit 2. Preserve all defaults, stderr, hit projection under `--fields` and outer `--cta` wrapping. An empty object means no reported gap. Use the same scoped flush, session observation, keyword state and reconciliation backlog as stderr, including poll snapshots. Report `waiting_sessions`, `unknown_scope_sessions` and `uninspected_waiting` for a flush. A session observation takes precedence (`unreadable` or `stored_copy_behind`). Report applicable `keyword_search_state` (`recent_writes` only without a more specific notice, or `unready`) and backlog `pending` with `catalog_scan_complete`. Include `retry_after_seconds` for recent writes or a potentially stale stored copy. Checks include `test_missing_project_writes_survive_empty_projection`, `test_missing_session_observation_overrides_flush` and `test_empty_search_unready_has_one_notice_and_owned_coverage`.

#### Invariants

- Non-TTY `recall list`, `recall search`, `recall show`, `recall stats`, `recall index`, and `recall daemon status` emit TOON by default for token-efficient agent communication, with JSON fallback when `toon-format` is unavailable.
- `--dry-run` never mutates the database, scheduler artifacts, or config files.
- `recall --llms` and `recall schema <command...>` return valid JSON without requiring hidden environment flags.
- Structured output follows the command schema. For fleet list and search, the default payload is an array and `--with-coverage` selects the v2 fleet page (REQ-FLEET-MERGE-007). `--cta` wraps the selected payload.
- `recall snapshots gc` never follows a symlink that resolves outside `<data_dir>/snapshots/`.

#### Non-goals

- YAML/CSV/Markdown output formats.
- MCP server (`--mcp`) — deferred to a follow-up; the RPC server architecture provides the foundation.
- Replacing Typer's built-in human `--help` renderer.
- Arbitrary nested field selection beyond top-level `--fields` projection in the first implementation.

#### Acceptance Criteria

- [ ] `recall --llms` returns a manifest describing all commands and safety metadata.
- [ ] `recall schema search` returns the targeted command schema without dumping the full manifest.
- [ ] Non-TTY `recall list` returns structured output by default without `--json`.
- [ ] Validation failures in structured mode return a JSON error object with `code`, `message`, and optional `details`.
- [ ] `recall index --recreate` refuses to run in non-interactive mode without `--yes`, but `--dry-run` succeeds.
- [ ] `recall search --params '{"query":"git","limit":1}'` resolves the request through the same validation path as flags.
- [ ] `recall list --fields id,source --limit 2` returns only those fields for at most two items in structured output.
- [ ] Non-TTY `recall list` returns TOON by default (REQ-CLI-013).
- [ ] `recall list --json` returns JSON despite TOON being the default (REQ-CLI-013).
- [ ] `recall list --format json` returns JSON (REQ-CLI-013).
- [ ] When `toon-format` is unavailable, non-TTY output falls back to JSON with a stderr warning (REQ-CLI-014).
- [ ] `recall list --cta` wraps output in `{"data": ..., "cta": [...]}` (REQ-CLI-015).
- [ ] `recall search "git" --cta` includes a contextual `recall show <session-id>` in CTAs (REQ-CLI-016).
- [ ] TEXT mode `recall list` shows CTA `Next:` hints on stderr (REQ-CLI-015).
- [ ] `recall --llms` and `recall schema <command>` always return JSON regardless of TTY state (REQ-CLI-013).
- [ ] `recall search` structured output includes a `lexical_match` boolean on every result (REQ-CLI-017).
- [ ] A query with no lexical matches (e.g. gibberish) emits a "semantic-only" advisory on stderr while stdout stays pure data; `--mode vector` suppresses the advisory (REQ-CLI-018).
- [ ] Ordinary non-fleet local-only zero-result `search --tool Bash` retains its unfiltered re-probe and, when available and not replaced by keyword-unready guidance, reports total and lexical counts; stdout stays an empty array (CLI-019/023).
- [ ] Fleet empty-tool search never re-probes local: healthy remote empty output survives with exit 0, retry-without-tool guidance and no startup/snapshot/provenance or unfiltered-count effects (CLI-019/SSH-004).
- [ ] Failed or unselected local permits no fleet/census notice status read or poll coverage reuse. Selected successful local with notices enabled permits at most one live reading; advisory failure cannot change data/exit. Census failure emits no data (CLI-023/SKILL-005).
- [ ] Zero-result `recall search` guidance names parked `coverage.unsupported` as a recall parser gap to file or fix (REQ-CLI-019).
- [ ] Zero-result `recall search --mode keyword` guidance never suggests `--mode keyword`; `--mode hybrid` and `--mode auto` guidance names no mode at all (REQ-CLI-019).
- [ ] With an enabled, permitted, available observation, status notice on search/list/stats/daemon status warns when coverage.unsupported is nonzero, including in structured modes on stderr, and names `reconciliation.unsupported_summary` groups when that field is present (REQ-CLI-023, REQ-RECON-029).
- [ ] With an enabled, permitted, available observation, `recall stats tools|bash|tokens|usage|skills` render the same stderr notices as bare `recall stats`, in text and structured modes, and never on stdout (REQ-CLI-021/023).
- [ ] With an enabled, permitted, available observation, status notice on search/list/stats warns when `reconciliation.pending` is nonzero and the oldest pending transcript is older than the 300s noise floor, on stderr in both text and structured modes, and is silent once the backlog clears (REQ-CLI-023).
- [ ] A watch host whose only pending rows are live sessions appended seconds ago emits no coverage warning (REQ-CLI-023).
- [ ] Ordinary local-only empty search with notices enabled and no owned-poll coverage attempts one non-starting daemon_status(limit=1) shared with notices; eligible backlog is named once. Disabled notices make no status read; owned-poll coverage is reused; unavailable status omits the clause (CLI-019/023/RPC-028).
- [ ] `recall show <id> --json` omits `thinking` on every message; `--thinking` restores it, and `has_thinking` is present either way (REQ-CLI-024).
- [ ] A tool-only turn in `recall show <id> --json` is a summary row with `summary`, not a record of nulls; `--tools` returns the full record and adds `tool_call_count` to any turn that still has nothing (REQ-CLI-024).
- [ ] `recall snapshots gc --dry-run --json` reports stale snapshot entries without deleting them (REQ-RECALL-0145-H1).
- [ ] `recall snapshots gc --days 7 --yes --json` removes only stale entries inside `<data_dir>/snapshots/` (REQ-RECALL-0145-H1).
- [ ] `recall snapshots list --json` reports every entry with size and age, marks recovery backups `retained` and half-pairs `partial`, and leaves every path on disk (REQ-RECALL-0145-H4).

#### snapshots list

`recall snapshots list` answers what is in `<data_dir>/snapshots/` without
running the pruner: each entry's paths, size, age, and whether `gc` would leave
it alone because it is a retained recovery backup or a partial pair. Entries
come back oldest first. It removes nothing.

#### snapshots gc

`recall snapshots gc [--days N] [--dry-run] [--yes]` prunes entries in
`<data_dir>/snapshots/` whose top-level mtime is older than `--days`
(default 7). Output reports `removed_paths`, `kept_paths`, `failed_paths`, and
`total_bytes_freed`; `failed_paths` lists stale entries that could not be
statted, removed, or verified absent. It operates only inside
`<data_dir>/snapshots/` and refuses symlinks or other paths that resolve outside
that directory. A missing snapshots directory is a no-op.

`recall compact` invokes the same GC with the default threshold after a
successful rebuild; the recall daemon invokes it once on startup. Both in-band
invocations are silent when nothing is removed.

### Indexing UX and Performance

#### Requirements

- `REQ-INDEX-001`: Human-readable `recall index` runs may emit compact progress updates to `stderr` showing processed, indexed, skipped, and failed counts. Progress output must not contaminate `--json`.
- `REQ-INDEX-002`: Incremental indexing must preload persisted session staleness metadata in bulk and compare candidate files in memory. The unchanged-file skip path must not execute one database lookup per candidate file.
- `REQ-INDEX-003`: Candidate file discovery for incremental indexing must capture `resolved_path`, `file_mtime`, and `file_size` once per file and reuse that metadata for staleness checks instead of restatting the same file in the hot path.
- `REQ-INDEX-004`: `recall index` may support worker concurrency for changed-file preparation. Concurrent workers operate only on parse and pre-write preparation; DuckDB writes, delete/replace semantics, and FTS rebuild remain serialized.
- `REQ-INDEX-005`: When worker concurrency is enabled, result ordering and persisted IDs must remain deterministic. Parallel preparation must not change session/message/tool-call identity or final row contents.
- `REQ-INDEX-006`: Worker concurrency is a power-user optimization, not a new runtime mode. The default CLI behavior is `workers=auto`, which resolves to a bounded worker count based on changed-file count and host CPU availability.
- `REQ-INDEX-007`: Progress reporting must remain low overhead. Non-interactive runs may disable live rendering. Structured runs keep stdout reserved for the final payload and may emit bounded progress only on stderr.
- `REQ-INDEX-008`: Reindexing an existing session must update mutable state in place and delete only removed rows. Existing-session rewrites must not depend on a foreign-key-sensitive full-session delete/reinsert retry path.
- `REQ-INDEX-009`: Rebuilding FTS indexes must be conditional on actual searchable-content changes. Metadata-only session rewrites must not trigger an FTS rebuild.
- `REQ-INDEX-010`: The parser protocol must support byte-offset incremental parsing via a single `parse(path, offset=0)` method that returns a `ParseResult` containing new messages, updated session metadata, and the next byte offset. Full parse is the `offset=0` case.
- `REQ-INDEX-011`: Session JSONL files are treated as append-only. Incremental parsing (offset > 0) must only append new messages and merge metadata — it must not detect or remove previously indexed messages.
- `REQ-INDEX-012`: If a session file's size is smaller than the stored `last_byte_offset`, the indexer must fall back to a full parse from offset 0 (file was truncated or rewritten).
- `REQ-INDEX-013`: File discovery for all indexing paths (batch `recall index`, daemon poll, watch catch-up) must sort candidates by `file_mtime` descending so that recently active sessions are indexed first.
- `REQ-INDEX-014`: Incremental indexing of a changed session must embed only newly parsed messages inline during the index write. Already-embedded messages from previous offsets must not be re-embedded. During the same incremental merge, token counts must be source-aware: cumulative/absolute-token sources (`ABSOLUTE_TOKEN_SOURCES`, currently Codex) merge via `GREATEST`/last-wins so re-seeing duplicate cumulative totals is idempotent; delta-token sources (Claude Code, Pi Agent) merge additively.
- `REQ-INDEX-015`: The `session_state` table must store `last_byte_offset` (BIGINT) to track parse resume position per session. A NULL or 0 value means the next index must perform a full parse.
- `REQ-INDEX-016`: Session metadata fields (`ended_at`, `duration_seconds`, `input_tokens`, `output_tokens`, `message_count`, `tool_count`) must be merged incrementally during offset-based parsing — accumulating delta counts, applying source-aware cumulative token semantics from `REQ-INDEX-014`, and extending time ranges without re-scanning earlier lines.
- `REQ-INDEX-017`: `insert_tool_call_embeddings` must be idempotent for unchanged rows: re-inserting a tool call whose stored `bash_embedding` is byte-identical must be a no-op (no row rewrite), while an absent or changed vector must still be written. A plain `INSERT OR REPLACE` rewrites every row on every call (REPLACE is DELETE+INSERT in DuckDB), so a session's carried-forward embeddings churned on each re-index and left a dead row-version whenever they were re-presented; because DuckDB reclaims a row group's blocks only once all its rows are dead, `tool_call_embeddings` accumulated ~115 physical versions per live row (mostly-dead 140 GiB) while `message_embeddings` stayed dense via `INSERT OR IGNORE`. Both the pyarrow and the executemany-fallback paths must apply the same guard, writing only rows where the target is absent or `bash_embedding IS DISTINCT FROM` the incoming vector.

- `REQ-INDEX-018`: The index change signal must include every sidecar file a parser enriches session metadata from. `SessionParser.sidecar_paths(path)` declares them (empty for sources with none), discovery records the newest sidecar mtime as `session_state.sidecar_mtime`, and `_is_unchanged` compares it alongside `file_mtime`/`file_size`. A NULL `sidecar_mtime` marks a row written before this column and must be treated as changed whenever the parser declares sidecars, so the row re-indexes exactly once and backfills; sources declaring none fingerprint to 0.0 and never churn. Because a sidecar can move `started_at` while the append-only stream cannot, the incremental merge writes `started_at = COALESCE(?, started_at)` as the one exception to REQ-INDEX-016. Without this, metadata sourced from a sidecar could never refresh: the session file stops changing when the session ends, so the row is skipped forever -- which left every Grok session indexed before sidecar support with NULL `started_at`/`ended_at` and no error anywhere.
- `REQ-INDEX-019`: An index run must count sessions that parsed without a `started_at` while the parser declared at least one sidecar, expose the per-source counts on `IndexSummary.metadata_drift`, and log them at WARNING. The warning is aggregated (one line per source per run, carrying the count and the total) and rate-limited per source, because a long-lived daemon re-indexes continuously and a per-session warning would bury the log. A present, parseable sidecar that yields no timestamp is the signature of an upstream format change; it is invisible at the row level and only detectable in aggregate.
- `REQ-INDEX-023`: A plain no-op `recall index` over the populated corpus on a reference host completes in under one minute. Catalog comparison is performed in bounded batches or bulk reads, and writer work scales with changed observations or bounded batches rather than the total candidate-file count. Scoped requests do not make one writer call for each unchanged file.
- `REQ-INDEX-024`: `recall index --json` reserves stdout for one valid final JSON payload while bounded progress remains observable on stderr. Progress is coalesced to at most one update per captured inventory batch plus phase transitions and the terminal update; it is never emitted once per unchanged file.
- `REQ-INDEX-025`: Raw reconciliation may resume normalization only from a checkpoint committed atomically with the catalog acknowledgement. The checkpoint envelope records its version, parser revision, captured file device/inode identity, next message and orphan-call indices, and adapter-owned normalization state. Partial-chunk acknowledgements advance offset/digest/checkpoint together without advancing the committed generation (REQ-INDEX-028). Its durable JSON representation is bounded to 64 KiB; adapter state that needs it is compressed from at most 4 MiB before that bound is applied, while an adapter state that still does not fit declines with an operator-visible warning. The bound is applied to the state that is stored: the commit applies it after binding the Claude Code usage scope, and a declined state publishes its rows without a checkpoint instead of failing the source. A legacy or malformed checkpoint, malformed compressed state, decompression overflow, adapter state beyond the 64-level nesting bound, use of the reserved compression key by an adapter, a negative captured file identity, parser-revision mismatch, missing committed prefix digest, captured file-identity mismatch, shrink below the committed offset, unsupported adapter state, or failed prefix verification falls back to a full parse without publishing speculative suffix rows. Full and resumed parses acknowledge only complete records, and a failed or stale generation leaves the prior checkpoint and indexed history intact. A suffix whose only diagnostic is an unterminated tail is published: the capture never yielded that record, so the suffix ends at the complete boundary a full parse of the same bytes reaches, commits exactly the rows that parse would add after the proven prefix, and leaves the source non-current until the line is finished. An unsupported record is a complete record its adapter does not know: the capture acknowledges it, every parse of those bytes skips it the same way, and parsing continues past it. A parse that acknowledged one still declares a checkpoint, and the checkpoint carries the diagnostics of the first 32 unsupported records before its offset (byte offset and detail, bounded as REQ-RECON-029 stores them). A suffix starts with those diagnostics and adds its own, so it publishes, parks the source `unsupported` with the payload a full parse of the same bytes stores, and reports the session incomplete; a record type unknown to the adapter therefore costs a diagnostic, not a full parse per append. Carried state that is missing, longer than the bound, or names a record at or past the offset is unsupported adapter state. The diagnostics belong to the parser revision that wrote them: a later build reparses the parked source once (REQ-RECON-033) and carries only what it still does not know. A full parse past an unsupported record replaces a session with indexed history only when it drops no indexed message or tool call; an amendment the complete records make to an indexed fact (a later record closing an open message) publishes as a semantic rewrite, and a parse that would drop an indexed fact leaves the prior history, committed offset and checkpoint intact. A rejected parse is never parked `unsupported`: the source fails with the cause that rejected it (the stopping record's kind, a torn tail that would change history, or dropped history) and stays retryable — with one narrow exception for deterministic `REQ-PARSE-035` compressed-capture resource limits (`CompressedCaptureLimitError`: >96 MiB input/decoded or >4096 frames), which park via conditional generation-checked `defer_unsupported` (`kind='unsupported_limit'`) without advancing committed bytes or dropping prior history, leaving truncated/corrupt compressed rollouts transiently retryable. A record that only a full parse can normalize (`needs_full_parse`: a Codex compaction snapshot or an uncorrelatable completion item met in a suffix) ends the suffix's capture before it. A suffix that any other record stopped is discarded for the full reference path rather than published, and a resumed append whose session rows are missing is discarded the same way. The publishing write clears its capture once, immediately before it writes: one reread of the captured bytes and, for a full parse of a session with indexed history, one comparison against that history, which both decides whether a torn tail or an unsupported record may advance and names a semantic rewrite; a torn tail may advance only when every indexed fact is unchanged, because the record it cut can still amend them. A full parse whose only diagnostic is an unterminated tail still declares a checkpoint: the capture never yielded that record, so its committed offset, digest and adapter state all describe the last complete boundary. A resumed append reports `is_complete` from the bytes it re-read and the diagnostics its checkpoint carried instead of latching the previous turn's verdict, so finishing a torn line clears that gap and an unsupported record never clears. The envelope is stored in a nullable `source_files.normalization_checkpoint` column added additively at schema version 31; NULL is the only value meaning "no resume proof", every pre-existing row reads NULL, and the acknowledgement statement is the only one that may write or advance it -- including clearing it when the adapter declined to resume, so a stale proof can never sit beside a newer committed offset. The explicit-reparse statement may also clear it, and only clear it: an explicit reparse raises the same desired generation an ordinary append raises, so the intent has to be durable or a turn that no longer holds the request answers the rebuild with a suffix. That statement leaves the committed offset and prefix digest untouched, so no proof is ever created or advanced outside an acknowledgement. A suffix acknowledgement may replace a proof only while the catalog still carries one; a full parse may always stamp the complete boundary it established. An acknowledgement claims a generation only when its capture read every byte that generation describes: bytes appended after the capture took its end of file raise a newer generation, which stays owed whether the watcher or the commit itself records it. A park (`unsupported` or `incomplete capture`) names the newest generation its capture read, and the catalog refuses it once the source has moved past that generation, because a parked source is not offered again until its bytes change. Checks: `test_an_append_during_preparation_is_offered_again`, `test_an_append_the_parse_already_read_needs_no_second_turn`.
- `REQ-INDEX-026`: Every supported source adapter declares whether its captured boundary is resumable and returns the state needed to normalize the next suffix equivalently to a full parse. All five adapters accumulate native session metadata through the same typed projection in full and resumed parses, and checkpoint that accumulator separately from external overrides. A suffix restores first/last-wins values, source-native identity and timestamp extrema as at the committed offset; derived repository fallbacks and Grok sidecars never replace hidden native values. Missing, incomplete, unknown or ill-typed metadata state takes the full reference fallback; the existing envelope bound applies without truncating metadata. Incremental writes replace the complete projection, including NULL after override removal. Checks: `test_checkpoint_metadata_equals_full_reference_after_restart` (all five adapters, before/after first occurrence, repeated values and restart between chunks), `test_grok_checkpoint_keeps_native_metadata_separate_from_sidecar` (add/change/remove with and without a native model), `test_unsupported_metadata_checkpoint_falls_back_to_full_reference`, `test_first_wins_metadata_matches_full_parse_after_restart` and `test_late_claude_cwd_does_not_replace_explicit_repository`. Claude Code stores per-response usage snapshots in the durable response ledger and carries only a constant format/scope reference in its normalization checkpoint; resumed appends resolve touched response IDs against that ledger to emit additive usage corrections across record boundaries; Codex carries turn-in-progress state; Grok falls back when reasoning or backend-tool state remains open, and also when the captured boundary's last message is an assistant message, because a following `backend_tool_call` amends that message's tool calls in place and a suffix result has no way to express that amendment; Kimi Code falls back while an assistant step remains open. Verified appends preserve deterministic identities, source-aware token merging, tool-result/stop-marker pairing, sidecar metadata refresh, content epoch, and idempotent retry. Rewrite, truncation, replacement, parser revision, malformed-tail, and unsupported-checkpoint tests exercise the full-parse fallback for every adapter. A fallback commits exactly the rows a from-scratch reconciliation of the same bytes commits -- including removing stop markers whose message indices the shortened transcript no longer has.
- `REQ-INDEX-027`: A uniquely proven transcript move retains its existing recall session id and positional message/tool ids across all five adapters, including Grok without metadata sidecars. The path hash allocates the initial identity; the durable session/catalog binding owns it thereafter. `source_path` records the resolved absolute path, including under configured or symlinked roots. A full parse, resumed append, fresh read, explicit reparse and restart reuse the binding; equivalent enrichment and usage ownership survive. A reused original path allocates a separate identity when its path hash belongs to the moved session. Candidate keys are the catalog's device/inode, the source-native identity when no timestamp is available, or the transcript's first timestamp; none authorizes a merge by itself. A local predecessor qualifies only when its recorded path has departed (absent or resolving elsewhere), its committed offset is positive and no larger than the successor's indexed boundary, and the successor begins with exactly its committed SHA-256 prefix (at most 512 MiB). A surviving committed copy holding that prefix, multiple qualifying departed identities, missing proof, divergent/shorter history or another host prevents adoption. Content, path and catalog ownership publish atomically; the original id continues resolving to the moved path, and no path-derived alias is allocated. Moving a file during preparation retains prior history until re-observation. More than 16 departed or 16 surviving candidates (including a pending successor) declines ordinary proof. On first indexing an unbound successor only, an overflowing group may be narrowed using a verified SHA-256 prefix at the successor's indexed boundary, within the same 512 MiB limit: exclude only catalog rows with that exact committed offset and a non-null differing committed digest. All unequal-length and unknown-proof rows remain candidates. The complete narrowed set must fit the same 16-per-side limits; incomplete enumeration declines proof. Only a uniquely qualifying departed predecessor at that exact boundary may be adopted; shorter qualifying departed prefixes still veto uniqueness, and surviving committed holders still prevent adoption. **Overflow-contract amendment ratified by the human, 2026-10-27, option A plan revision 1; no migration.** Already-indexed duplicate planning, vanished-path cleanup, census classification and maintenance apply use the same exact-boundary exclusion rule, indexed once over each complete candidate group. They may narrow at a departed row's positive, bounded committed offset and non-null digest, retaining all unequal-length and unknown-proof rows. The narrowed set must still fit 16 candidates per side and have a unique content-proven survivor at that exact boundary; ordinary bounded-group behavior remains unchanged. Live cleanup charges the complete narrowed survivor set against its existing proof and byte budgets before reading it. Copy-then-delete moves already indexed at both paths, including duplicates from older builds, use the same proof against the survivor's committed catalog prefix. Reconciliation and `db supersede-moved` deterministically retain the departed identity, transfer the surviving rows and their positional message/tool identities, preserve stored context, vectors, tool results and usage links, and retire the independently allocated copy id (NOT_FOUND, no alias). Several departures with different committed lengths or identical committed prefixes are ambiguous for duplicate cleanup and remain separate. Reconciliation checks a vanished page before marking missing, with at most 64 proofs and a 16 MiB prefix budget per walk (the crossing row still runs); deferred paths wait for a later walk. A walk finding no files or fewer than half its root's present rows attempts no supersession. Each duplicate transfer has its own transaction; a failed transfer leaves both rows, is logged and is not retried automatically after the disappearance is marked. `db supersede-moved` reports by default, applies only with `--apply` and exclusive database ownership, and recovers guard-skipped, failed or lagging transfers. Keyword deletes/upserts for a running daemon commit with the transfer; offline cleanup queues the retained identities for refresh at startup. Unknown `--fields` reject before mutation. Checks: `tests/test_services/test_moves.py`, `tests/test_services/test_fatal_db_invalidation.py`. **Identity-contract amendment ratified by the human, 2026-10-23, plan revision 1; no schema or alias migration.** Reporting opens only an existing database read-only, without schema migration; explicit apply also leaves schema migration to its own maintenance operation. Apply requires a nonempty explicit `RECALL_DATA_DIR`, including through `--params`. Its response labels `census.phase` as `pre_apply`; a subsequent report (`phase: report`) observes the post-image. Its version-1 `census` exposes total and excluded session counts and the included-host/null predicate, and reports local repeated-key counts and classified candidate groups, including unproven remainders; `pairs` records exact ids, paths, committed proofs, affected predecessor row counts and eligible successor context message ids and additional missing message/tool vector rows whose stored inputs match at the same positions. Existing successor vector rows, including processed NULL markers, retain ownership. Candidate groups and differing-timestamp declared-id groups are inventory only, never identity proof. A report is not a scope-bound production repair grant. See `docs/reconciliation-operations.md` for the field and class definitions.
- `REQ-INDEX-028`: A verified resumed append commits at the first checkpoint-eligible record boundary after either 512 accepted normalized identities (messages, tools including orphans, tool results and stop markers, including work deferred to EOF) or 8 MiB of suffix bytes. Full parses remain outside this requirement. Rows, offset, prefix digest, checkpoint and catalog acknowledgement commit atomically. Partial chunks retain the committed generation and original pending age (the time since the oldest uncommitted change; a source with nothing left to commit has none, parked or not), advance fair service order, and expose `is_complete = FALSE` and `file_size = committed offset`; generation waits finish only with the final chunk. At resumable record ends the bound is the target plus one record. A non-resumable span runs to the next resumable boundary or EOF; a suffix that a record stopped takes the full reference path. A partial chunk past an unsupported record is not parked, because a parked source is not offered again and the rest of the suffix is still owed; its checkpoint carries the diagnostics, and the final chunk parks the source. Artificial EOF uses the same eligibility decision and adapter finalization as physical EOF. A chunk stores the checkpoint its cut was judged on, which already counts the completions the adapter holds back until the capture ends; a state that does not fit there extends the chunk to the next boundary. Single records and spans exceeding five seconds are measured residuals. Checks: `test_req_index_028_chunks_equal_reference`, `test_req_index_028_codex_charges_deferred_completions_at_acceptance`, `test_req_index_028_one_record_keeps_all_4096_tools`, `test_req_index_028_codex_envelope_decline_extends_to_eof`, `test_req_index_028_a_chunk_ends_only_where_its_deferred_completions_still_fit`, `test_req_index_028_codex_abort_after_chunk_marks_the_prior_message`, `test_req_index_028_partial_acknowledgement_stays_pending_until_final_chunk`, `test_req_index_028_chunks_past_an_unsupported_record_stay_owed_until_the_last`, `test_req_index_028_pending_chunks_do_not_starve_other_sources`, `test_req_index_028_generation_wait_finishes_only_after_final_chunk`; populated ordinary-append rehearsal in RECONCILIATION_QA.md.

**2026-11-09 ratified human decision (D1, 02:5xZ, coordinator question widget):** "Run to next boundary (Recommended)": "The chunk runs past its target to the next resumable boundary, so a chunk can exceed its target by up to one record span." Non-resumable spans continue through the first resumable boundary or EOF; target plus one record applies where record ends are resumable. The measured full-parse residual issue remains a landing gate. Metadata accumulators restore native normalization state for full-reference equivalence (#323), without a schema change.

#### Invariants

- The incremental skip path is `O(n)` in discovered files with one bulk session-state load and in-memory comparisons.
- Parallel preparation never writes directly to the live database from worker threads/processes.
- `recall index --json` emits only the JSON payload on `stdout`.

#### Non-goals

- Parallel DuckDB writes from multiple workers.
- Real-time per-message or per-tool-call progress bars.
- Automatic concurrency tuning based on host CPU, GPU, or memory heuristics in the first implementation.

#### CLI Integration

```bash
recall index                             # Incremental index with human-readable progress
recall index --json                      # JSON summary on stdout, bounded progress on stderr
recall index --no-progress               # Suppress live progress updates
recall index --workers auto              # Default bounded worker selection
recall index --workers 8                 # Explicit concurrent changed-file preparation
recall index --embed --workers 4         # Concurrent parse/prep, serialized writes
```

#### Acceptance Criteria

- [ ] Incremental indexing of unchanged files uses one bulk session-state read rather than one DB lookup per candidate file.
- [ ] Human-readable `recall index` can display processed/indexed/skipped/failed progress without affecting the final summary line.
- [ ] `recall index --json` emits one valid JSON payload on stdout and bounded inventory progress on stderr (`REQ-INDEX-024`).
- [ ] Raw reconciliation resumes from an atomically committed, parser-compatible normalization checkpoint for every supported adapter; every invalidation condition falls back to the full reference path without changing observable rows (`REQ-INDEX-025`, `REQ-INDEX-026`).
- [ ] A moved-and-extended transcript collapses to one row with its usage re-linked; a move among many same-named transcripts is found; a successor indexed short of the old history, and a survivor whose rows lag its file, keep the old row; stored summaries carry over; superseded rows are queued for sidecar deletion; a copy indexed before its original is deleted is superseded when a complete walk observes the delete, with its summaries and usage carried and its sidecar deletes queued; a failed supersession is given up while the walk finishes; a walk supersedes a bounded number (by proofs and by bytes) and the next continues; a walk that finds nothing or loses most of its root supersedes nothing; a lagging copy or two surviving copies keep every row; a delete observed before the copy is indexed supersedes on insert; a remaining original, a divergent file, and a failed successor insert keep the old row; a move or copy under a configured root, a renamed transcript, and a root replaced by a symlink to its moved content keep one row, while an unrelated transcript with the same name and a transcript started together with a copied one keep theirs; `db supersede-moved` reports, applies, and is then a no-op (`REQ-INDEX-027`, `tests/test_services/test_moves.py`).
- [ ] Three fresh-process equal-append samples compare small and at least 33 MiB histories: the large-history candidate median is at most 1.0 CPU-second, at least 5x below the retained 5.9 CPU-second baseline, and no more than `3 * small_median + 0.25` CPU-second; all raw-commit turns remain below the standing five-second ceiling.
- [ ] `recall index --workers auto` resolves to a bounded positive worker count and preserves deterministic IDs and row contents relative to a single-worker run.
- [ ] Worker concurrency does not bypass the advisory lock or introduce concurrent DuckDB writes.
- [ ] Existing-session rewrites do not rely on the foreign-key-sensitive transactional delete/reinsert retry path.
- [ ] Metadata-only session rewrites do not rebuild FTS indexes.
- [ ] Byte-offset incremental parse of a changed session reads only new bytes, not the entire file.
- [ ] A session with 500 existing messages and 1 new append embeds only 1 message, not 501.
- [ ] File discovery sorts by mtime descending; the most recently modified session is indexed first.
- [ ] Read-only CLI commands (`search`, `list`, `show`, `stats`) succeed while the daemon is idle between writes.
- [ ] Daemon write operations release the database file lock between per-session index operations.
- [ ] `session_state.last_byte_offset` is persisted and used on subsequent incremental index of the same session.
- [ ] A truncated session file (size < stored offset) triggers a full re-parse from byte 0.

### Bash Command Parsing

**Strategy:** First command with subcommand extraction

```
Input: "git commit -m 'msg' && git push"
→ bash_base: "git"
→ bash_sub: "commit"
→ is_compound: true

Input: "kubectl get pods -n default"
→ bash_base: "kubectl"
→ bash_sub: "get"
→ is_compound: false

Input: "cat file.txt | grep error"
→ bash_base: "cat"
→ bash_sub: null
→ is_compound: true
```

**Recognized subcommand tools:** git, kubectl, docker, npm, yarn, pnpm, cargo, go, uv, pip, brew, apt, systemctl

### Thinking Content

**Storage:** Separate `thinking` column in messages table
- Full thinking content preserved for search
- `has_thinking` boolean for quick filtering
- Enables search across reasoning when needed

### Full-Text Search

DuckDB's FTS extension provides keyword-based search using inverted indexes and Okapi BM25 scoring.

**Indexed fields (configurable, all enabled by default):**
- Message content (`message_state.content`)
- Thinking content (`message_state.thinking`)
- Bash commands (`tool_calls.bash_command`)

**Configuration:**

Environment variable: `RECALL_FTS_FIELDS`
- Comma-separated list of fields to index
- Values: `content`, `thinking`, `bash`
- Default: `content,thinking,bash` (all enabled)
- Example: `RECALL_FTS_FIELDS=content,bash` (skip thinking)

Config file (`~/.config/recall/config.toml`):
```toml
[fts]
fields = ["content", "thinking", "bash"]
```

**Known limitation (sqlite_sidecar backend):** changing `fts.fields` re-scopes the
existing SQLite sidecar index on the next **daemon restart** (the daemon detects
a field-signature change at startup and re-scopes already-indexed rows). It does
NOT auto-re-scope on an ad-hoc `recall search` / `recall index` against a still-
running daemon's data. Disabling a field takes effect immediately for search
*results* (query-time field scoping restricts matches), but the excluded content
remains stored in the sidecar until a re-scope runs; enabling a previously
excluded field returns no hits for pre-existing rows until re-scope. To force a
re-scope without a daemon restart, run `recall index --full`.

**Known limitation (sidecar consistency after an indexing failure):** per
`REQ-FTS-SIDECAR-006`/`-007`/`-018` the sidecar is eventually consistent, not
transactionally atomic with DuckDB, but it never runs ahead of DuckDB: a
rolled-back write never reaches it, and a raw turn's committed change is
published before the turn ends. A crash, a failed or deferred publication
(including a sidecar lock held by another process), and moves leave durable
intents. A sidecar lock held across daemon startup defers the startup sync to keyword repair. Offline supersession leaves ghost rows. Startup reconciliation or the
daemon's keyword repair re-derives them from DuckDB. `keyword_search_ready`
reports false while intents remain, and `keyword_publish_error` names a
publication failure. A publication failure with queued intents reports
`keyword_search_state=unready` (REQ-DAEMON-079). A keyword read that meets a lock on the sidecar also
turns `keyword_search_ready` false, with the cause in `keyword_repair_error`,
until a later read gets through: a background read probe on the repair
backoff, or a successful keyword search. While idle, the raw loop also probes
readability every `fts_debounce` (10 s by default), without waiting for SQLite
locks, so a quiet external lock turns readiness false within that interval.
The probe is serialized with this daemon's writers and stays quiet while they
hold the writer lock. Status reads only that daemon state.
Every keyword failure the daemon reports starts with `keyword index`. DuckDB stays authoritative, and the drift is always healed.

### DuckDB Runtime

Recall-managed DuckDB connections, including compaction estimate and rebuild
handles, apply a `memory_limit` on open for both read-write and read-only handles.
By default, recall uses a `2GB` buffer allowance, leaving process memory for
source captures, result vectors and native allocations. The buffer allowance
is not a total-RSS limit; the reconciliation resource gate measures total RSS.
Explicit environment/config values follow REQ-RECALL-DUCKDB-MEMORY-002 below.

Environment variable: `RECALL_DUCKDB_MEMORY_LIMIT`
- Positive DuckDB-style memory size such as `32GB`, `500MB`, or `1TB`
- Overrides the config file for one-shot commands and daemon launches
- Invalid values fail connection startup instead of falling back silently

Config file (`~/.config/recall/config.toml`):
```toml
[duckdb]
memory_limit = "32GB"
memory_limit_exceeds_floor = true # opt out of the default allowance clamp
temp_directory = "/path/to/big/disk/duckdb_spill"
```

- `REQ-RECALL-DUCKDB-TEMP-DIR-001`: All recall-managed DuckDB connections MUST
  apply a `temp_directory` pragma immediately after `memory_limit`, so
  out-of-memory operations can spill to disk instead of failing the query.
- `REQ-RECALL-DUCKDB-TEMP-DIR-002`: The default spill path MUST be
  `<data_dir>/duckdb_spill`, and recall MUST create it with
  `mkdir(parents=True, exist_ok=True)` before applying the pragma.
- `REQ-RECALL-DUCKDB-TEMP-DIR-003`: Spill path override precedence MUST be
  `RECALL_DUCKDB_TEMP_DIR` environment variable, then `[duckdb] temp_directory`
  config, then the default path. Empty or whitespace-only override values MUST
  fail resolution with a visible error instead of falling back silently.
- `REQ-RECALL-DUCKDB-TEMP-DIR-004`: `db/connection.py` MUST provide a shared
  `_apply_runtime_pragmas` helper that applies both `memory_limit` and
  `temp_directory`, and all four DuckDB connect callsites (`connect`,
  `connect_readonly`, compaction bloat estimation, and compaction rebuild) MUST
  route through it.

- `REQ-RECALL-DUCKDB-MEMORY-001`: Recall-managed opens, including compaction estimates and rebuild handles, apply an engine-wide worker ceiling of four (preserving a smaller pool) and `1MiB` task and bulk-deallocation allocator flush thresholds before database work. These bound parallel working sets and native allocation retention independently of the unchanged buffer-limit and spill-path precedence; temporary legacy FTS rebuild settings still follow REQ-RESIL-005. Check: `test_runtime_pragmas_bound_native_workers_and_allocator_retention`, plus populated whole-process qualification.

- `REQ-RECALL-DUCKDB-MEMORY-002`: Explicit limits use existing validation and environment-before-config precedence, then clamp to the unchanged default allowance unless `[duckdb] memory_limit_exceeds_floor = true` (boolean, default false). Limits at or below the allowance and unset limits retain their behavior. Compare actual bytes after existing binary-unit normalization of explicit sizes; the decimal default is unchanged. A clamped daemon logs one startup warning naming requested/applied values and the opt-out key. Daemon status JSON adds `duckdb_memory_limit_requested` (normalized explicit size or null), `duckdb_memory_limit_applied` (applied size) and `duckdb_memory_limit_clamped` (boolean); text shows the same values, rendering an unset requested limit as `default` where JSON has null. Offline status leaves all three null because it cannot observe a running connection. Opting out can exceed the 4 GiB whole-process floor. Checks: `tests/test_db/test_memory_limit.py`, plus populated concurrent qualification and scratch daemon startup/status rehearsal. **Risk: approved configuration contract change (human, 2026-10-17).**

**FTS rebuild OOM backoff:**

The DuckDB `memory_limit` knob is the primary mitigation for FTS rebuild memory
pressure. If a rebuild still raises an out-of-memory error in watch mode, recall
uses backoff as a last-resort guardrail so the daemon remains usable and the
failure is visible in status output.

- Initial backoff is `60s`.
- Each consecutive FTS rebuild OOM doubles the retry window.
- Backoff is capped at `3600s`.
- A successful FTS rebuild resets the active backoff counter to `0`.

`recall daemon status` reports the latest watch-mode FTS rebuild OOM state:

- `last_fts_rebuild_failure_at: datetime | null` — wall-clock timestamp of the
  latest FTS rebuild OOM, or `null` when none has occurred.
- `last_fts_rebuild_failure_reason: string | null` — latest OOM reason, or
  `null` when none has occurred.
- `fts_rebuild_consecutive_failures: int` — consecutive FTS rebuild OOM count.
- `fts_rebuild_next_retry_at: datetime | null` — wall-clock retry time while
  backoff is active, or `null` outside an active backoff window.

**Index creation:**

The FTS extension is autoloaded when the PRAGMA is called. Indexes are created per-table:

```sql
-- Messages index (content + thinking in one index)
PRAGMA create_fts_index(
    message_state,      -- table
    message_id,         -- document identifier column
    content, thinking,  -- columns to index
    stemmer = 'porter',
    stopwords = 'english',
    overwrite = 1
);

-- Tool calls index (bash commands only)
PRAGMA create_fts_index(
    tool_calls,
    id,
    bash_command,
    stemmer = 'porter',
    stopwords = 'english',
    overwrite = 1
);
```

**FTS parameters:**
- `stemmer`: Word stemming algorithm (`porter` default, `none` to disable)
- `stopwords`: Common words to ignore (`english` default)
- `ignore`: Regex for characters to skip (default: `(\\.|[^a-z])+`)
- `strip_accents`: Convert accented chars (default: 1)
- `lower`: Convert to lowercase (default: 1)
- `overwrite`: Replace existing index (default: 0)

**Search queries:**

Creating an index generates a `match_bm25` macro in schema `fts_main_<table>`:

```sql
-- Search messages
SELECT m.*, ms.*, fts_main_message_state.match_bm25(
    ms.message_id,
    'search query here',
    fields := 'content'  -- or 'content,thinking', or NULL for all
) AS score
FROM messages m
JOIN message_state ms ON ms.message_id = m.id
WHERE score IS NOT NULL
ORDER BY score DESC
LIMIT 10;

-- Search bash commands
SELECT tc.*, fts_main_tool_calls.match_bm25(
    tc.id,
    'git commit',
    fields := 'bash_command'
) AS score
FROM tool_calls tc
WHERE score IS NOT NULL
ORDER BY score DESC;
```

**BM25 parameters:**
- `k` (default 1.2): Term frequency saturation
- `b` (default 0.75): Document length normalization
- `conjunctive` (default 0): Set to 1 to require all keywords match

**Tool input extraction:**
- Bash commands are extracted to `tool_calls.bash_command` for FTS
- Other tool inputs remain in JSON (`tool_input`) and are not FTS-indexed
- Query tool inputs via JSON functions: `tool_input->>'file_path'`

#### Incremental FTS column refresh

`refresh_message_fts_columns()` in `db/queries.py` currently runs an
unconditional full-table UPDATE that rewrites every row's `fts_content`
and `fts_thinking` columns from `content`, `thinking`, and
`context_text` on every FTS rebuild trigger. With 1M+ messages the
UPDATE is internally a DELETE+INSERT inside DuckDB, doubles the row
footprint mid-operation, and dominates the memory pressure that pushes
`PRAGMA create_fts_index` over the `memory_limit` ceiling on large DBs.
The derived FTS columns are pure functions of source columns that only
change on insert / sync, so a row-incremental refresh is sound.

- `REQ-FTS-INC-001`: `message_state.fts_content` and
  `message_state.fts_thinking` MUST be populated at row write time
  (`_insert_messages`, `_upsert_messages`) as
  `COALESCE(context_text, '') || COALESCE(content, '')` and
  `COALESCE(context_text, '') || COALESCE(thinking, '')` respectively,
  so the derived columns are always in sync with their source columns
  without a separate refresh pass.
- `REQ-FTS-INC-002`: `refresh_message_fts_columns()` MUST become an
  idempotent backfill that only updates rows where `fts_content IS NULL`
  OR `fts_thinking IS NULL` OR `fts_content` does not match the
  derivation rule above (the existing unconditional UPDATE form
  pre-`REQ-FTS-INC-001` is disallowed). On a fully-populated DB the
  backfill MUST touch zero rows and report a count so callers can
  observe convergence.
- `REQ-FTS-INC-003`: First daemon run after upgrading from a pre-`REQ-FTS-INC-001`
  DB MUST schedule one backfill pass via
  `refresh_message_fts_columns()` so any pre-existing rows missing the
  derived columns are populated. The backfill MUST run inside the
  existing FTS rebuild backoff (`fts_rebuild_consecutive_failures`) so
  an OOM during backfill does not poison the daemon.
- `REQ-FTS-INC-004`: PRAGMA `create_fts_index(... overwrite=1)` over
  `message_state` and `tool_calls` is still monolithic per DuckDB
  extension limitations and MUST NOT be claimed as incremental. The
  scope of `REQ-FTS-INC-*` is the per-row column refresh only; reducing
  the inverted-index rebuild cost itself is tracked separately as a
  recency-partitioned FTS design (out of scope for this requirement
  family).

Non-goals for this requirement family:
- Changing the DuckDB FTS extension's drop-and-rebuild behaviour.
- Adding a hash column or content fingerprint — write-site population
  is sufficient because `_insert_messages` and `_upsert_messages` are
  the only paths that mutate the source columns.
- Partitioning the index by recency or source. Tracked as future work
  once `REQ-FTS-INC-*` lands and the next OOM root cause surfaces.

#### SQLite FTS5 Sidecar (target architecture)

The DuckDB FTS extension is structurally rebuild-only: `PRAGMA create_fts_index(... overwrite=1)` drops and rebuilds the entire inverted index on every refresh, and the extension's term-position materialize+sort pipeline does not reliably spill to `temp_directory`. On the 30+ GB recall DB at 1M+ messages this consistently exhausts the DuckDB `memory_limit` ceiling; the rebuild-OOM backoff above is a last-resort guardrail, not a fix. As of DuckDB 1.5.3 (May 2026) the FTS extension is out-of-tree at `duckdb/duckdb-fts` with no tagged releases and no public roadmap for incremental indexing.

SQLite FTS5 supports proper incremental insert/update/delete and offers contentless-delete tables (`content=''` plus `contentless_delete=1`) that avoid duplicating row text. recall keeps DuckDB as the source-of-truth columnar store and moves only the inverted index into a sidecar SQLite database (`recall.fts.sqlite`) alongside `recall.duckdb`. Search queries hit the sidecar for FTS scores and join back to DuckDB by `message_id` / `tool_call_id`.

**Risk tags**: schema migration (new sidecar file + `schema_version` bump); search-behavior change (FTS5 BM25 ranking differs from DuckDB FTS); transitional dual-write path; coupling to `sqlite_scanner` for the in-DuckDB join path. Requires PLAN-gate approval before implementation.

- `REQ-FTS-SIDECAR-001`: The inverted index for `message_state` (over `fts_content` and `fts_thinking`) and `tool_calls` (over `bash_command`) MUST be served by a SQLite FTS5 sidecar database at `<data_dir>/recall.fts.sqlite` when `[fts] backend = "sqlite_sidecar"` is active. During the transition release defined by `REQ-FTS-SIDECAR-015`, the legacy DuckDB FTS callsites, rebuild path, and `fts_main_*` schemas MUST remain available so `backend = "duckdb"` can preserve current behavior. Only in the later sidecar-only release that removes the fallback flag may the DuckDB-side `PRAGMA create_fts_index(...)` callsites and `fts_main_*` schemas be removed; after that removal no code path may rebuild a DuckDB FTS schema.

- `REQ-FTS-SIDECAR-002`: The sidecar MUST use FTS5 contentless-delete mode (`content=''`, `contentless_delete=1`). Source text is not duplicated into the sidecar; only the inverted index is stored. Before creating or opening the sidecar schema, recall MUST run a runtime capability probe against the active stdlib `sqlite3` module that verifies SQLite is at least 3.43.0 and can create an FTS5 table with `contentless_delete=1`. If the probe fails while the transition fallback still exists, `backend = "sqlite_sidecar"` MUST fail loudly with a clear message that names the missing SQLite capability and points users to `backend = "duckdb"` or a supported Python/SQLite runtime; after the fallback is retired, unsupported runtimes are outside recall's supported platform matrix. Tokenization MUST use the `porter unicode61` tokenizer chain so stemming and accent-stripping match the DuckDB FTS configuration. SQLite FTS5 has no built-in stopword filtering equivalent to DuckDB FTS's `stopwords='english'`; BM25 normalization is relied upon to deprioritize common terms, and the resulting match-set and ranking drift is the documented compatibility exception in `REQ-FTS-SIDECAR-010`.

- `REQ-FTS-SIDECAR-003`: The sidecar MUST maintain a stable `rowid → id` mapping table for each indexed entity:
  - `message_fts_rowid(rowid INTEGER PRIMARY KEY, message_id TEXT NOT NULL UNIQUE)`
  - `tool_calls_fts_rowid(rowid INTEGER PRIMARY KEY, tool_call_id TEXT NOT NULL UNIQUE)`

  The rowid is the FTS5 docid. It MUST be stable across the row's lifetime so updates rewrite the same FTS5 row instead of creating duplicates. Rowids are assigned monotonically on first insert and never reused.

- `REQ-FTS-SIDECAR-004`: Every write of a daemon raw writer turn or of the library callers `index_sessions` and `recompute_context_for_rows` that populates or changes `message_state.fts_content` / `message_state.fts_thinking` (`REQ-FTS-INC-001`: `_insert_messages`, `_upsert_messages`), and every tool-call insert, update or removal they make, MUST reach the sidecar through that operation's keyword publication after its DuckDB COMMIT (`REQ-FTS-SIDECAR-018`), never inside the DuckDB transaction. Three writers are excepted: embedding and context-refresh turns publish each changed message after their COMMIT; moved-session supersession and context carry-over write `upsert`/`delete` intents in their transaction and reach the sidecar through reconciliation (`REQ-FTS-SIDECAR-007`); and offline `recall db supersede-moved --apply` writes no delete intents and relies on ghost removal (`REQ-FTS-SIDECAR-007`(c)) at the next daemon start. Because SQLite UPSERT is not implemented for virtual tables, updates MUST use SQLite-supported FTS5 contentless-delete operations: either `UPDATE message_fts SET fts_content = ?, fts_thinking = ? WHERE rowid = ?` with all indexed columns supplied, followed by `INSERT INTO message_fts(rowid, fts_content, fts_thinking) VALUES (...)` when no row exists, or `INSERT OR REPLACE INTO message_fts(rowid, fts_content, fts_thinking) VALUES (...)`. The same rule applies to `_insert_tool_calls` and `tool_calls_fts`.

- `REQ-FTS-SIDECAR-005`: Deletes of `message_state` / `tool_calls` rows MUST remove the corresponding sidecar rows (`DELETE FROM message_fts WHERE rowid = ?`, or `tool_calls_fts`). A raw turn's removals do so in its keyword publication. Session deletes from `delete_session()` do so through `delete` intents and reconciliation (`REQ-FTS-SIDECAR-007`(a)) when their caller queues them (moves). Offline supersession queues none and relies on `REQ-FTS-SIDECAR-007`(c). A failed sidecar delete MUST NOT block the DuckDB delete. Checked by `test_req_fts_sidecar_005_session_delete_reaches_sidecar_through_reconciliation`.

- `REQ-FTS-SIDECAR-006`: The DuckDB transaction is authoritative, and no sidecar write MUST precede its COMMIT. Every DuckDB transaction that changes keyword text or membership MUST append, in that same transaction, a row per affected id to `fts_sidecar_pending(kind TEXT, id TEXT, op TEXT, queued_at TIMESTAMP)` as its durable intent: `upsert` ("make the sidecar row equal DuckDB's current row for this id", including removal when DuckDB has none), or `delete` for moves' session deletes. Offline supersession is the one exception (`REQ-FTS-SIDECAR-004`). A rolled-back transaction leaves neither intents nor sidecar changes. A failed publication MUST roll back its SQLite transaction, log at WARN, report the cause in `reconciliation.keyword_publish_error`, and leave its intents for reconciliation (`REQ-FTS-SIDECAR-007`). This includes one that cannot obtain the sidecar's lock within its deadline and one whose sidecar is unavailable. The DuckDB write, the writer turn and indexing MUST NOT fail because of it. Intents MUST be retired only after the publication that applied them commits. Raw turns and library callers retire an id only when every pending row of it is one they wrote; embedding turns retire each published message's rows. Cross-store two-phase commit is explicitly out of scope. Checked by `test_sidecar_write_failure_keeps_intents_and_succeeds`, `test_req_fts_sidecar_018_locked_sidecar_commits_raw_turn_and_defers_keyword_work` and `test_req_fts_sidecar_006_embed_publication_failure_keeps_intents_and_commits`.

- `REQ-FTS-SIDECAR-007`: On daemon start and on the FTS refresh trigger, recall MUST run a bounded reconciliation pass that:

  (a) drains the `fts_sidecar_pending` queue, retrying the corresponding sidecar inserts / updates / deletes;
  (b) detects orphans by anti-join between `message_state.message_id` and `message_fts_rowid.message_id` (and `tool_calls.id` ↔ `tool_calls_fts_rowid.tool_call_id`), backfilling any missing entries in bounded-memory batches;
  (c) detects ghosts (sidecar rows without a matching DuckDB row) and deletes them.

  Reconciliation MUST be incremental — it MUST NOT rebuild the entire FTS5 index unless the sidecar file is missing or corrupt. Per-pass row counts MUST be reported through `recall daemon status`.

- `REQ-FTS-SIDECAR-008`: First daemon run after upgrade from a pre-sidecar DB MUST bootstrap the sidecar by streaming `(message_id, fts_content, fts_thinking)` and `(tool_call_id, bash_command)` rows from DuckDB into FTS5 in bounded-memory batches (≤10k rows per transaction). Bootstrap MUST be idempotent — interrupting and re-running picks up from the last successfully committed batch, tracked in `runtime_state`. Bootstrap progress MUST be exposed through `recall daemon status` so users can observe completion on large DBs.

- `REQ-FTS-SIDECAR-009`: `services/search.py` MUST query the sidecar for FTS hits and JOIN back to DuckDB by `message_id` / `tool_call_id`. Two integration paths are sanctioned:

  (a) Default: `search.py` MUST perform a two-step query — read hits + scores from the sidecar via a direct `sqlite3` connection, then `WHERE id IN (...)` against DuckDB. This path is the compatibility baseline because the locked DuckDB/sqlite_scanner stack does not currently prove support for FTS5 `contentless_delete=1` introspection or `MATCH` predicates over attached SQLite FTS5 virtual tables.
  (b) Optional optimization: `ATTACH '<data_dir>/recall.fts.sqlite' AS fts (TYPE sqlite)` via the `sqlite_scanner` extension MAY be used only after a concrete DuckDB/sqlite_scanner version and SQL query shape have been checked into implementation tests and verified to support the configured FTS5 schema and ranking query.

  If the optional DuckDB/sqlite_scanner path is enabled, it MUST yield identical result sets and ordering to the direct-`sqlite3` path for the same query.

- `REQ-FTS-SIDECAR-010`: Hybrid search (`REQ-SEM-001`, `REQ-SEM-011`) MUST consume FTS scores from the sidecar through the same RRF fusion and tie-breaking semantics used for DuckDB `match_bm25` scores. The CLI shape, flags, filters, JSON schema, vector-only behavior, and deterministic RRF ordering contract from `REQ-SEM-011` MUST be preserved. Keyword and hybrid result sets MAY differ from the legacy DuckDB FTS path when the difference is caused by FTS5 tokenizer, stopword, or BM25 behavior described in `REQ-FTS-SIDECAR-002`; compatibility is judged by the top-K overlap acceptance criterion, not by exact match-set, ordering, or score parity.

- `REQ-FTS-SIDECAR-011`: `recall snapshots` MUST snapshot `recall.duckdb` and `recall.fts.sqlite` together as a consistent pair. Restoring a snapshot MUST restore both files atomically; a snapshot containing only one of the two files is invalid and MUST be refused with a clear error.

- `REQ-FTS-SIDECAR-012`: `recall compact` MUST issue SQLite FTS5 `INSERT INTO message_fts(message_fts) VALUES('optimize')` (and the equivalent for `tool_calls_fts`) as part of its sweep so the sidecar's internal b-trees stay merged. Optimization opens only an existing sidecar; if it is absent, compaction skips optimization without creating a replacement, leaving startup to rebuild it (`REQ-FTS-SIDECAR-018`). Checked by `test_compact_succeeds_when_sidecar_file_missing` and `test_req_fts_sidecar_018_compaction_preserves_a_missing_sidecar`. The DuckDB `CHECKPOINT` step is unchanged.

- `REQ-FTS-SIDECAR-013`: During the transition release defined by `REQ-FTS-SIDECAR-015`, successful sidecar bootstrap (`REQ-FTS-SIDECAR-008`) MUST NOT drop the legacy `fts_main_*` schemas because the `backend = "duckdb"` fallback still depends on them. In the later sidecar-only release that removes the fallback flag, the daemon MUST drop the legacy `fts_main_*` schemas from `recall.duckdb` after sidecar bootstrap is complete to reclaim the storage occupied by the old inverted index. The drop MUST be reported in `recall daemon status` as a one-time event with the bytes reclaimed.

- `REQ-FTS-SIDECAR-014`: The FTS rebuild OOM backoff fields (`last_fts_rebuild_failure_at`, `last_fts_rebuild_failure_reason`, `fts_rebuild_consecutive_failures`, `fts_rebuild_next_retry_at`) become inert under the sidecar architecture because SQLite FTS5 writes are bounded-memory by construction. recall MUST continue to expose these fields with `null` / `0` defaults for status-output backward compatibility for at least one minor release, then MAY remove them.

- `REQ-FTS-SIDECAR-015`: A `[fts] backend = "duckdb" | "sqlite_sidecar"` config knob and corresponding `RECALL_FTS_BACKEND` env var MUST be honored for one transition release so the sidecar can be A/B tested against the DuckDB FTS path on production data. Default is `sqlite_sidecar`. Both paths share the same write-site population rules from `REQ-FTS-INC-001`. While the flag exists, selecting `backend = "duckdb"` MUST use the existing DuckDB FTS rebuild/query path and MUST NOT require the sidecar file or its bootstrap state. The flag MUST be removed in the same later sidecar-only release that retires the DuckDB FTS path and performs the `REQ-FTS-SIDECAR-013` schema drop.
- `REQ-FTS-SIDECAR-016`: Every sidecar query path MUST escape the user query into FTS5 terms/phrases before it reaches `MATCH`, never passing the raw string through. This applies to the default (no `--field`) and `content`+`thinking` message paths and the tool-call path (`search_tool_calls_fts`), not only single-field message queries. An ordinary identifier containing FTS5 operator characters (`-`, `:`, `(`, `)`) — e.g. `REQ-BRIDGE`, `foo:bar`, `foo(bar)` — MUST be searched as terms (`"REQ" "BRIDGE"`) and MUST NOT leak a raw SQLite `no such column` / `fts5: syntax error`. Escaping MUST preserve the prefix (`foo*`) and quoted-phrase (`"..."`) operators. A query that escapes to the empty string returns no results (no error). The DuckDB FTS path tokenizes its bound query argument and is unaffected.
- `REQ-FTS-SIDECAR-018`: Keyword publication MUST follow DuckDB COMMIT, at most once per writer turn, and adds no freshness delay beyond the turn. A daemon raw writer turn publishes the keyword changes of the transactions it committed in one SQLite transaction (one per `FTS_SIDECAR_BATCH_SIZE` rows beyond that), after its last COMMIT and before it releases the writer, and retires the intents of the committed batches in the same turn. Publication uses zero-wait SQLite calls. It admits retries of `BEGIN IMMEDIATE` and `COMMIT` within one shared monotonic `KEYWORD_PUBLISH_DEADLINE_S` allowance across all batches, charging elapsed time after the first refusal on each lock. A locked body statement rolls back its batch immediately. Scheduler delays and completion of a synchronous SQLite call already admitted may extend observed time. A successful COMMIT still retires its batch's intents. A publication that cannot obtain a lock within the remaining budget, or that cannot open the sidecar, is deferred; publication never creates the sidecar file, and neither does a daemon keyword search: a running daemon's index is created only by its startup initialization, so a removed index stays missing, and keyword search reports it, until the next start rebuilds it. That startup sync (open, bootstrap, field re-scope and the `REQ-FTS-SIDECAR-007` reconciliation) uses zero-wait SQLite calls and admits retries for up to `KEYWORD_SYNC_LOCK_WAIT_S` at each retryable lock encounter. It can retry a standalone read before returning its cursor, a refused BEGIN, or a busy COMMIT whose transaction is still active. A lock refusal that would require replaying transaction work or continuing an exposed cursor defers sync immediately, rolling back an active transaction. A lock held beyond the admission allowance also defers the sync: the daemon keeps serving with `keyword_search_ready` false and the cause in `fts_sidecar_error` and, until a publication succeeds, `reconciliation.keyword_publish_error`, and keyword repair runs the whole sync again, on the retry backoff below and inside its own writer operation, until one completes. Every sidecar publication whose intents are then retired (a turn's, keyword repair's and the startup drain's) MUST be durable before the retirement: `publish_sidecar` commits with `PRAGMA synchronous = EXTRA`, which in the sidecar's DELETE journal mode also syncs the directory after unlinking the journal, so power loss cannot roll back a publication whose intents are gone. This holds on Linux. On macOS neither SQLite's directory syncs nor DuckDB 1.5.5's WAL sync use `F_FULLFSYNC`, so neither store's commit, nor their order, is guaranteed across power loss there; process crashes are unaffected. After a deferred publication, turns leave their intents to keyword repair, which retries after 1 s, doubling up to `fts_debounce`, until a publication succeeds. Each publication reads and records the retry gate inside its own writer operation, so a writer admitted after a deferral, keyword repair included, does not try the lock before the retry is due. No keyword row is buffered across turns or held for an age window. Library callers (`index_sessions`, `recompute_context_for_rows`) publish only after COMMIT, in bounded batches, before they return normally. A caller that raises leaves its intents to reconciliation. Embedding and context-refresh turns are outside the once-per-turn rule (`REQ-FTS-SIDECAR-004`). Checked by `test_req_fts_sidecar_018_*` and `test_recompute_context_for_rows_crash_after_commit_heals` (`tests/test_services/test_keyword_publication.py`). Crash ordering is shown by the author rehearsal, and the journal unlink and directory sync preceding retirement by an strace of publication, both recorded in the PR (one-off evidence).

**Invariants:**

- `message_fts_rowid.message_id` is a subset of `message_state.message_id` after reconciliation.
- `tool_calls_fts_rowid.tool_call_id` is a subset of `tool_calls.id` after reconciliation.
- The sidecar contains no source row text; FTS5 always runs in `content=''` mode.
- Hybrid search results are deterministic for a fixed sidecar index and query. Exact top-K equivalence with DuckDB FTS is not invariant because FTS5 tokenizer, stopword, and BM25 differences may change both candidate sets and ordering.
- The `fts_sidecar_pending` queue is empty after a successful reconciliation pass.

**Non-goals:**

- Cross-store two-phase commit. Intents written with the DuckDB change, publication after COMMIT, and reconciliation are sufficient given DuckDB owns the truth.
- Exact match-set, ordering, or BM25 score parity with DuckDB FTS. Top-K overlap is the compatibility bar; identical results are not achievable across implementations, tokenizer chains, and stopword behavior.
- Exposing the sidecar as a public CLI surface. The sidecar file is an implementation detail.
- Recency- or source-partitioned FTS5 indexes. SQLite FTS5's incremental insert/update makes partitioning unnecessary at recall's projected scale; if a future ceiling appears, partitioning would be a separate REQ family.
- Supporting runtimes whose stdlib `sqlite3` module lacks FTS5 or SQLite 3.43.0+ contentless-delete support. Python version alone is not the compatibility check; the runtime probe in `REQ-FTS-SIDECAR-002` is authoritative.

**Acceptance criteria:**

- [ ] `recall.fts.sqlite` is created at first daemon start under the sidecar backend, containing `message_fts`, `tool_calls_fts`, `message_fts_rowid`, and `tool_calls_fts_rowid`.
- [ ] Sidecar startup probes the active `sqlite3` runtime and refuses `backend = "sqlite_sidecar"` with a clear error before schema creation when FTS5 or `contentless_delete=1` support is unavailable.
- [ ] Inserting a new message via `_insert_messages` in a raw turn writes one row to `message_state` and, in that turn's keyword publication after the DuckDB COMMIT, one to `message_fts` + `message_fts_rowid`.
- [ ] Upserting an existing message via `_upsert_messages` updates the FTS5 row in place — no rowid churn, no duplicate FTS docs.
- [ ] `delete_session()` with queued `delete` intents leaves no sidecar row for the session after the next reconciliation pass; without intents (offline supersession), none after the next daemon start's ghost removal.
- [ ] A simulated sidecar-write failure retains the affected ids' intents in `fts_sidecar_pending`, and the next reconciliation pass drains the queue.
- [ ] A raw writer turn that commits message inserts, a rewrite, tool calls and removals changes the sidecar in exactly one SQLite commit; a rolled-back turn changes it in none.
- [ ] While another process holds the sidecar's write lock, a raw turn commits its DuckDB rows within its deadline, its keyword changes stay pending with `keyword_publish_error` set, and they are published once the lock clears.
- [ ] While another process holds the sidecar's write lock across daemon startup, the daemon keeps serving with `keyword_search_ready` false and the lock named in `keyword_publish_error`; once the lock clears, keyword repair completes the startup sync and keyword search becomes ready.
- [ ] Bootstrap from a 30+ GB DuckDB DB completes within a single daemon process without OOM; peak memory per batch stays under 1 GB.
- [ ] `recall search --mode keyword` and `recall search --mode hybrid` each return top-10 overlap ≥ 8/10 with the legacy DuckDB FTS path for 95% of queries on a representative 100-query suite; exact match-set, ordering, and score parity are not required.
- [ ] `recall search --mode hybrid` produces deterministic results per `REQ-SEM-011`.
- [ ] `recall snapshots gc` and `recall compact` operate on `recall.duckdb` and `recall.fts.sqlite` together; partial snapshots are refused.
- [ ] `recall daemon status` exposes bootstrap progress, reconciliation counts, and the inert FTS rebuild OOM fields per `REQ-FTS-SIDECAR-014`.
- [ ] Setting `RECALL_FTS_BACKEND=duckdb` for the transitional release falls back to the legacy DuckDB FTS path with current behavior preserved, including after the default sidecar backend has bootstrapped.
- [ ] During the transitional release, sidecar bootstrap does not drop `fts_main_*`; after the later `REQ-FTS-SIDECAR-013` sidecar-only drop, `SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name LIKE 'fts_main_%'` returns 0.

### Semantic Search

Embedding-based vector search enables semantic similarity matching beyond keyword overlap. Combined with FTS via Reciprocal Rank Fusion (RRF), this provides hybrid search that handles both exact keyword matches and semantic intent.

#### Requirements

- `REQ-SEM-001`: `recall search --mode auto` must select `hybrid` when any searchable embeddings exist (`message_embeddings.content_embedding`, `message_embeddings.thinking_embedding`, or `tool_call_embeddings.bash_embedding`); otherwise it must fall back to `keyword`.
- `REQ-SEM-002`: Message vector search must consider both `content_embedding` and `thinking_embedding`. When both are present for the same message, the message score is the maximum cosine similarity of the two fields for the query.
- `REQ-SEM-003`: The configured embedding model must be validated against storage and runtime constraints before embeddings are written. Embedding dimensions are configurable and stored in `runtime_state.embedding_dimensions`. Dimension changes require `recreate_embedding_tables()` (see `REQ-SCHEMA-005`). The MLX backend supports only BERT-family encoder models that expose HuggingFace safetensors weights. The ONNX backend supports only BERT-family encoder models that expose an ONNX model file (`onnx/model.onnx` or `model.onnx`) on HuggingFace Hub.
- `REQ-SEM-004`: `embed_session()` must behave atomically with respect to the in-memory `Session` object. If embedding generation fails for any field type, the session must not be left partially mutated with a subset of embedding fields populated.
- `REQ-SEM-005`: Embedding writes use dedicated tables (`message_embeddings`, `tool_call_embeddings`) via `INSERT ... ON CONFLICT DO UPDATE`. Since embedding tables are separate from content tables and have no FK constraints, embedding failures do not risk corrupting content data.
- `REQ-SEM-006`: Embedding generation must reuse persisted vectors for repeated text instead of recomputing them on every index pass. Reuse keys are field-specific: message `content` and `thinking` reuse exact text; bash command reuse is based on normalized command text. The `embedding_cache` table provides cross-session dedup; incremental index writes only embed messages parsed from new byte offsets.
- `REQ-SEM-007`: Bash command normalization must remove high-cardinality ephemeral tokens that do not materially change command intent, including pod/container IDs, Git SHAs, timestamps, temp paths, and numeric identifiers. Normalization must be deterministic and versionable.
- `REQ-SEM-008`: Bash embedding must operate on distinct normalized command texts and fan each resulting vector out to all matching `tool_calls` within a session.
- `REQ-SEM-009`: _Removed — embedding is inline during indexing; no separate backfill command._
- `REQ-SEM-010`: The MLX backend must prefer an already-cached local HuggingFace snapshot and avoid network metadata checks on steady-state vector or hybrid search when the model is already present locally.
- `REQ-SEM-011`: Hybrid search ranking must be deterministic when fused RRF scores tie. Tie-breaking must prefer higher raw component scores before falling back to a stable document key.
- `REQ-SEM-012`: Search ranking must downweight boilerplate command-wrapper and system-prompt messages relative to direct conversational content or concrete tool calls for the same query.
- `REQ-SEM-013`: On hosts that support the configured embedding backend, `recall index` must default to embedding inline during indexing. Embeddings are generated per-session as part of the parse → embed → write pipeline. No separate backfill pass exists; `recall index --full` re-embeds all sessions.
- `REQ-SEM-014`: Default embedding enablement must be based on a cheap local support probe for the configured backend. The probe must validate platform/runtime prerequisites and required local Python dependencies without loading model weights or performing network I/O.
- `REQ-SEM-015`: MLX inference for `BAAI/bge-small-en-v1.5` admits at most 16,384 padded token cells per microbatch, within the caller's batch bound. Tokenization retains the caller batch's padding/truncation; vectors retain input order, dimensions, CLS pooling and normalization. Empty input returns an empty result; a single row exceeding capacity fails before inference. Other models and backends retain their existing batching policy. Held by `MLXBackend.embed` cell admission and ordered concatenation; real-backend verification follows [the memory procedure](RECONCILIATION_QA.md#bounded-read-and-inference-memory).
- `REQ-SEM-016`: ONNX inference takes a bounded share of the host. Each ONNX session uses `max(1, min(4, available_cpus // 8))` intra-op threads (the daemon can run two sessions at once, embed phase and query model, so on hosts with 8 or more CPUs their intra-op pools together use at most a quarter of the CPUs; this bounds ONNX's pools, not whole-daemon CPU, and the one-thread floor exceeds a quarter below 8 CPUs), one inter-op thread, and no spin-waiting. Within the caller's batch, inputs are tokenized without padding, grouped in ascending token length, and run so that each run pads only to its own longest input and holds at most 512 padded token cells. Vectors retain input order, dimensions, CLS pooling and normalization; empty input returns an empty result; an input wider than the capacity fails before inference. Held by `ONNXBackend` session options and `inference_runs`; measured on a populated corpus per [the ONNX procedure](RECONCILIATION_QA.md#bounded-onnx-inference).
- `REQ-SEM-017`: Every ranked search cutoff (vector, DuckDB FTS and SQLite FTS sidecar candidates, for messages and tool calls) orders equal scores by document id ascending before its LIMIT or OFFSET, the order the final ranking's stable key uses. Rows whose scores are exactly equal at a cutoff therefore keep the lowest ids, so a ranker whose scores repeat returns the same results in the same order on an unchanged corpus. Scores and the order of untied rows are unchanged. The legacy DuckDB `match_bm25` scorer sums in parallel and can differ in the last bits between runs; rows it scores that closely are not ties and may still swap. Held by the ORDER BY of each cutoff query; `tests/test_services/test_search_ties.py` covers every cutoff in keyword, vector and hybrid modes.

#### Invariants

- All persisted embedding vectors match the configured `embedding_dimensions` stored in `runtime_state`.
- Message vector search returns at most one result row per message ID.
- Embedding writes are idempotent via `INSERT ... ON CONFLICT DO UPDATE` on dedicated embedding tables.
- Cached embedding keys are stable for a given normalization version.
- Inline bash embedding never embeds the same normalized command text more than once per session.
- On unsupported hosts, default indexing behavior remains keyword-only unless the user explicitly requests embeddings.

#### Non-goals

- Supporting embedding dimension changes without `recreate_embedding_tables()` (a lightweight rebuild of embedding tables only).
- Supporting non-BERT model families in the MLX backend.
- Weighting `content` and `thinking` differently during message vector scoring.
- Cross-model embedding reuse across incompatible embedding backends or dimensions.

#### Embedding Backend Protocol

Embedding generation is pluggable via a backend Protocol. Backends handle model loading, tokenization, and inference for a specific runtime.

```python
class EmbeddingBackend(Protocol):
    @property
    def dimensions(self) -> int: ...

    @property
    def model_id(self) -> str: ...

    @property
    def query_prefix(self) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...
```

#### Backends

| Backend | Platform | Acceleration | Dependencies |
|---------|----------|-------------|--------------|
| `mlx` (default on macOS, priority 10) | macOS (Apple Silicon) | Metal GPU | `mlx`, `tokenizers`, `huggingface-hub` |
| `onnx` (cross-platform fallback, priority 20) | Any | CPU | `onnxruntime`, `tokenizers`, `huggingface-hub` |
| `openai` (planned) | Any (requires API key) | Remote API | `httpx` |

Default backend: `auto` selects the highest-priority available backend. MLX is preferred on Apple Silicon (priority 10); ONNX serves as a cross-platform CPU fallback (priority 20). On hosts with no available backend, default indexing remains keyword-only.

#### Default Model

`BAAI/bge-small-en-v1.5` (384 dimensions, BERT-family):
- Default embedding dimension; configurable via model selection (see `REQ-SCHEMA-005`)
- CLS token pooling + L2 normalization
- Query prefix: `"Represent this sentence for searching relevant passages: "`
- Document embedding: no prefix
- Weights loaded from HuggingFace Hub in safetensors format

#### Configuration

Environment variables:
- `RECALL_EMBED_BACKEND` — backend selection (`mlx`, `onnx`, `openai`)
- `RECALL_EMBED_MODEL` — model identifier (default: `BAAI/bge-small-en-v1.5`). The model must be a public HuggingFace BERT-family encoder. Embedding dimensions are determined by the model's `hidden_size` and stored in `runtime_state`; dimension changes trigger `recreate_embedding_tables()` automatically. MLX requires `model.safetensors` weights; ONNX requires an `onnx/model.onnx` or `model.onnx` file.
- `RECALL_EMBED_BATCH_SIZE` — batch size for embedding generation (default: `64`)

Config file (`~/.config/recall/config.toml`):
```toml
[embedding]
backend = "mlx"
model = "BAAI/bge-small-en-v1.5"
batch_size = 64
```

Environment variables override config file values.

#### Embedding Pipeline

Embedding is always inline during indexing — there is no separate backfill command. The unified pipeline is: discover → parse (byte-offset) → embed new messages → write → FTS.

**During indexing (`recall index`, with embeddings enabled by default on supported hosts or via `--embed`):**
1. Parse session (full or incremental via byte offset)
2. For each message with content: generate `content_embedding`
3. For each message with thinking: generate `thinking_embedding`
4. For each tool_call with bash_command: generate `bash_embedding`
5. Insert session with embeddings populated

For incremental parsing (offset > 0), only newly parsed messages are embedded — previously embedded content is untouched.

**Re-embedding all (`recall index --full`):**
Re-parses and re-embeds all sessions. Use after changing the embedding model. `--no-embed` opts out of embedding for keyword-only indexing.

#### Hybrid Search (RRF)

Reciprocal Rank Fusion merges rankings from multiple retrieval methods without requiring score normalization:

```
RRF_score(d) = Σ_{r∈R} 1/(k + rank_r(d))
```

- `k = 60` (standard constant)
- `R = {bm25, vector}` — the set of rankers
- `rank_r(d)` is 1-indexed position of document `d` in ranker `r`'s output
- Documents appearing in only one ranker still receive a score from that ranker
- No parameter tuning required (unlike weighted linear combination)

**Search modes (`recall search --mode`):**

| Mode | Behavior |
|------|----------|
| `auto` (default) | Use `hybrid` when embeddings exist, fall back to `keyword` |
| `keyword` | BM25 full-text search only |
| `vector` | Cosine similarity only (requires embeddings) |
| `hybrid` | RRF fusion of BM25 + vector rankings |

**Ranking rules:**
- RRF remains the primary fusion score.
- When two results have the same fused score, ranking falls back to the highest available raw BM25/vector score and then a stable result key.
- Boilerplate command-wrapper content is downweighted before final ordering.

**Vector similarity query** (N = configured embedding dimensions):
```sql
SELECT
    m.id, ms.role, ms.content, ms.thinking, ms.timestamp,
    CASE
        WHEN me.content_embedding IS NOT NULL AND me.thinking_embedding IS NOT NULL THEN GREATEST(
            array_cosine_similarity(me.content_embedding, ?::FLOAT[N]),
            array_cosine_similarity(me.thinking_embedding, ?::FLOAT[N])
        )
        WHEN me.content_embedding IS NOT NULL THEN array_cosine_similarity(me.content_embedding, ?::FLOAT[N])
        ELSE array_cosine_similarity(me.thinking_embedding, ?::FLOAT[N])
    END AS score
FROM messages m
JOIN message_state ms ON ms.message_id = m.id
LEFT JOIN message_embeddings me ON me.message_id = m.id
WHERE me.content_embedding IS NOT NULL OR me.thinking_embedding IS NOT NULL
ORDER BY score DESC
LIMIT ?;
```

**Auto-mode detection:** Search auto-mode checks whether any searchable embeddings exist in `message_embeddings` or `tool_call_embeddings` before selecting `hybrid`.

#### MLX Backend Implementation

The MLX backend implements a BERT-family encoder in Apple's MLX framework for Metal GPU acceleration:

- Model architecture: BertEmbeddings → BertEncoder (N × BertLayer) → CLS pooling → L2 normalize
- Weight loading: HuggingFace safetensors → name mapping → `model.load_weights()`
- Weight name mapping: `bert.` prefix removed, `encoder.layer.` → `encoder.layers.`, `attention.self.` → `attention.self_attn.`, `LayerNorm` → `layer_norm`
- Tokenization: HuggingFace `tokenizers` library (Rust-based, fast)
- Lazy loading: model loaded on first `embed()` call, cached for subsequent calls
- Local-first snapshot resolution: use cached model files when available and only fall back to network download when the snapshot is missing locally
- Optional dependency: `recall[mlx]` extra
- Unsupported models fail fast with a descriptive error before indexing or search writes embeddings

#### ONNX Backend Implementation

The ONNX backend uses ONNX Runtime for cross-platform CPU inference, enabling semantic search on any host without GPU acceleration:

- Model format: Pre-exported ONNX model from HuggingFace Hub (`onnx/model.onnx` or `model.onnx`)
- Inference: `onnxruntime.InferenceSession` with `CPUExecutionProvider` only, a bounded intra-op thread pool and no spin-waiting (`REQ-SEM-016`)
- Batching: length-sorted runs capped by padded token cells inside the caller's batch (`REQ-SEM-016`)
- No custom model code: ONNX Runtime handles the entire forward pass (no weight mapping needed)
- Tokenization: HuggingFace `tokenizers` library (same as MLX backend)
- Pooling: CLS token (`[:, 0, :]`) + L2 normalization (same as MLX backend)
- Model validation: `config.json` must have `model_type == "bert"` and `hidden_size == 384`
- Lazy loading: model loaded on first `embed()` call, cached for subsequent calls
- Local-first snapshot resolution: use cached model files when available and only fall back to network download when the snapshot is missing locally
- Platform probe: checks `onnxruntime`, `tokenizers`, and `huggingface_hub` via `importlib.util.find_spec` (no platform restriction, no actual imports)
- Optional dependency: `recall[onnx]` extra
- Priority 20: MLX preferred on Apple Silicon (priority 10), ONNX as cross-platform fallback
- numpy for array construction: transitive dependency of onnxruntime, no extra install

#### CLI Integration

```bash
# Index with embeddings (default on supported hosts)
recall index                            # Parse + embed inline, default on supported hosts
recall index --no-embed                 # Force keyword-only indexing for this run
recall index --full                     # Full reindex with embeddings (re-embeds all)

# Search modes
recall search "query"                   # Auto-select mode
recall search "query" --mode hybrid     # Explicit hybrid
recall search "query" --mode vector     # Vector only
recall search "query" --mode keyword    # Keyword only

# Background daemon (embeds inline during each cycle)
recall daemon --interval 300            # Periodically index with inline embedding
recall daemon --once                    # Run one daemon cycle and exit
recall daemon install                   # Install platform scheduler integration
recall daemon uninstall                 # Remove platform scheduler integration
recall daemon status                    # Show platform scheduler status
```

#### Acceptance Criteria

- [ ] Invalid embedding backend names and non-positive batch sizes fail during config/backend setup with descriptive errors.
- [ ] Unsupported MLX model families fail before embeddings are written. Dimension changes are handled by `recreate_embedding_tables()` (see `REQ-SCHEMA-005`).
- [ ] Message vector search can return a hit based on `thinking_embedding` when `content_embedding` is absent or less relevant.
- [ ] A failure during `embed_session()` does not leave a `Session` object with partially populated embeddings.
- [ ] Inline embedding writes to dedicated embedding tables via `INSERT ... ON CONFLICT DO UPDATE` without affecting content tables.
- [ ] Repeated message text and repeated normalized bash commands reuse cached embeddings instead of calling the backend again.
- [ ] Cached local MLX models do not trigger HuggingFace metadata lookups on steady-state vector search.
- [ ] Hybrid ranking is deterministic on ties and downweights wrapper/system boilerplate relative to direct matches.
- [ ] On a host that supports the configured backend, `recall index` and default daemon cycles enable embeddings without requiring explicit `--embed`.
- [ ] On a host that does not support the configured backend, default indexing does not attempt to load the embedding backend unless the user explicitly opts in.
- [ ] ONNX backend is registered with priority 20 and auto-selects when MLX is unavailable.
- [ ] ONNX backend validates model config (`model_type == "bert"`, `hidden_size == 384`) before inference.

### Contextual Retrieval

Status: implemented for index-time context generation and storage; reranking remains deferred.

Background: Anthropic's [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) technique prepends per-chunk context to each chunk before embedding and BM25 indexing, reducing top-20 retrieval failures by 35% with contextual embeddings alone, 49% with contextual embeddings + contextual BM25, or 67% with a reranking step on top. recall implements index-time context generation with static template prefixes and per-message LLM prefixes. Reranking is an orthogonal future pass over hybrid search candidates.

Anthropic explicitly noted that "adding generic document summaries to chunks" yielded "very limited gains" relative to per-chunk LLM-generated context. The static template prefix is closer to a generic summary than to true contextual retrieval; its retrieval-accuracy gain is expected to be modest. Per-message LLM context provides the material retrieval-accuracy path while using the same storage, embedding, and BM25 pipeline.

#### Requirements

- `REQ-CTX-001`: For each newly indexed message eligible for contextualization (CONTENT and THINKING kinds), the rendered context prefix must be persisted in `message_state.context_text` at index time. Context must not be deferred to query time, recomputed on read, or stored only in memory.
- `REQ-CTX-002`: Bash command embeddings (`tool_call_embeddings.bash_embedding`) and bash FTS indexing must not be contextualized. Bash command normalization, cross-session bash cache reuse (REQ-SEM-006), and `tool_call_embeddings` shape must remain unchanged across all context modes.
- `REQ-CTX-003`: Each row's write-time context mode must be recorded in `message_state.context_mode` and constrained to the set `{off, template, llm-local, llm-remote, llm-codex}`. A mode of `off` denotes that an empty `context_text` was stored and no enrichment was applied.
- `REQ-CTX-004`: The configured context mode is the write-time mode. Existing rows retain the mode under which they were originally written; changing the configured mode does not retroactively re-render existing rows. Re-rendering requires an explicit `recall index --recompute-context` invocation.
- `REQ-CTX-005`: For `mode = template`, if at least one of `git_repo`, `cwd`, or `git_branch` is present on the session, the rendered prefix must equal `f"[{repo_label} {git_branch_or_head}] "` where `repo_label = git_repo OR basename(cwd) OR "local"` and `git_branch_or_head = git_branch OR "HEAD"`. If `git_repo`, `cwd`, and `git_branch` are all NULL, the prefix must be the empty string and `context_mode = off` for that row's writes.
- `REQ-CTX-006`: When `context_mode != off` for a row, both the vector embedding input and the BM25 indexed text for CONTENT and THINKING must include the same prefix. The embedded text must be `context_text || content` for content embeddings (analogously for thinking). The FTS index field must be the same concatenation. Vector and BM25 contextualization must move together; partial contextualization is not permitted.
- `REQ-CTX-007`: The embedding cache key must change when the embedded text changes due to context enrichment. CONTENT and THINKING cache lookups must use the effective embedded text (`context_text || raw_text`) plus a content/thinking-specific cache-version component. This must not be implemented as a global `NORMALIZATION_VERSION` bump while the bash cache key still includes `NORMALIZATION_VERSION`, because that would invalidate unchanged BASH entries. Existing BASH cache keys must remain byte-identical for the same backend namespace and normalized bash command across contextual retrieval rollout. `embedding_cache.context_version` defaults to `0`; LLM modes populate non-zero `context_version` values for CONTENT and THINKING keys so swapping prefix generators does not invalidate prior LLM-generated cache entries unnecessarily. Existing rows in `embedding_cache` are not deleted on version changes; they simply become unreachable for new lookups.
- `REQ-CTX-008`: Search queries must not be modified at query time. The query string is embedded and BM25-scored verbatim regardless of `context_mode`. The asymmetry between document-side enrichment and query-side rawness is intentional and load-bearing for the technique.
- `REQ-CTX-009`: A configured LLM context backend that fails *per-message at runtime* (timeout, rate limit, network error, model-specific incompatibility, or a successful `llm-remote` response without message content, such as a gateway's web page, or a `codex exec` run that exits 0 without an agent message) while the backend was otherwise available must fall back according to `[embedding.context] fallback`. Per-message fallback must be local: the run must not abort. A run abort on a per-message failure is permitted only when `fallback = "error"`. For the remote backends (`llm-remote`, `llm-codex`), the log and every reported error name the kind of failure, its HTTP status when known, and the setting to check. They must not contain the provider's answer or the Codex CLI's own error text, because either can repeat session content. Backend *unavailability* detected by the local-support probe (`is_available()` returns False — e.g. `llm-local` without the MLX extra, `llm-remote` without the Anthropic extra or credential, `llm-codex` without the CLI on PATH) is NOT a fallback-governed condition: it is always fatal per REQ-CTX-020, independent of `fallback`. (Superseded for the unavailability case by REQ-CTX-020; the original "local-support probe failure falls back per `fallback`" behavior is intentionally removed.)
- `REQ-CTX-010`: `recall index --recompute-context` must rebuild `context_text` for the selected rows using the currently configured context mode (or an explicit `--context` override), re-embed the corresponding CONTENT and THINKING fields, and rebuild the FTS index. Bash embeddings, bash FTS, and tool_call rows must not be touched.
- `REQ-CTX-011`: `mode = llm-local`, `mode = llm-remote`, and `mode = llm-codex` must be accepted in config and CLI without parse errors and must generate per-message context at index time when their backend is available. Watch-mode catch-up and live indexing must use the same per-message context resolution path as `recall index`.
- `REQ-CTX-012`: The background daemon must read the configured context mode each cycle, not only at daemon start. Editing `[embedding.context] mode` in `~/.config/recall/config.toml` and waiting for one daemon cycle must be sufficient for newly indexed sessions to be written under the new mode without restarting the daemon.
- `REQ-CTX-013`: Per-message context generation in `mode = llm-*` must skip generation when message content length is below `[embedding.context] min_chars`. A length-based skip is not an LLM backend failure and must not consult `[embedding.context] fallback`; it writes `context_text = ''` and `context_mode = 'off'` for that row, continues the index run, and does not increment LLM token counters. The skip threshold applies to the raw content character length only; it does not apply to template mode.
- `REQ-CTX-019`: Incremental-delta writes in `mode = llm-local` and `mode = llm-remote` must contextualize only the newly parsed messages, but the LLM backend must receive the full persisted session history plus the new delta. Full-parse writes and non-LLM context modes continue to contextualize exactly the parsed session messages for the write.
- `REQ-CTX-021`: The `llm-local` (MLX) backend MUST load each model at most once per process, caching the loaded `(model, tokenizer)` by model name and reusing it across `MlxLocalBackend` instances. Watch-mode indexing builds a fresh backend per session (`_prepare_context_run`); without caching each session re-ran `mlx_lm.load()`, re-reading weights and issuing a huggingface.co revision request per session (~0.73s + one network round-trip each). The cache is process-lifetime and keyed by the configured model name; switching the configured model loads the new model and retains the prior entry. Startup leaves the cache cold. An explicit index run checks model loadability at admission, and background generation can load the model when work needs it.
- `REQ-CTX-020`: A configured `llm-*` mode with unavailable local prerequisites (missing extra or native support, absent credential, or unresolvable executable) MUST fail at daemon startup before binding, including when embeddings are disabled. The owning daemon checks prerequisites before constructing the watch runtime or opening the database and listener. Resident poll and an owning standalone cycle use the same pre-bind check. Startup checks prerequisites without loading weights. An inconclusive native probe timeout is logged as such. A definite configuration failure exits 1, emits an actionable diagnostic, and leaves ordinary stopped status and the database recovery hold protocol intact. `recall index` MUST check availability for the effective mode at run admission, including model loadability, and abort before changing request state or indexing any data. This applies to empty runs and recomputation. A cold index launch relays the actionable startup diagnostic through the existing runtime error. The diagnostic names the mode, cause, remedy, and the `mode = template|off` option. Modes `off` and `template` require no backend. `fallback` governs the transient per-message failures in REQ-CTX-009. Checks: `tests/test_cli/test_context_admission.py`.
- `REQ-CTX-014`: `runtime_state` must track contextualization activity over the most recent successful index run via new columns: `last_context_messages` (count of rows whose `context_text` was written or rewritten), `last_context_mode` (resolved context mode for the run after CLI/config selection and run-level fallback), `last_context_input_tokens`, `last_context_output_tokens`, and `last_context_model`. Template/off runs populate token counters with zero and model with NULL. LLM runs populate all five fields, including daemon once/watch runtime paths. `recall stats` must read the persisted `last_context_mode`; it must not infer the previous run's backend from current config.
- `REQ-CTX-015`: `mode = llm-remote` must accept optional `base_url` and `timeout` settings (and matching env overrides `RECALL_CONTEXT_BASE_URL`, `RECALL_CONTEXT_TIMEOUT`) and forward them to the Anthropic SDK constructor so the backend can target any Anthropic-protocol-compatible endpoint (e.g., LiteLLM proxy in front of a local model). Unset values must leave the SDK at its built-in defaults — they must not be passed as `None`. `base_url`, when set, participates in `config_fingerprint` so changing the endpoint forces re-contextualization; `timeout` does not.
- `REQ-CTX-016`: `mode = llm-codex` must drive context generation by shelling out to the local OpenAI Codex CLI in non-interactive mode (`codex exec`). The backend must invoke the CLI with `--json --ephemeral --skip-git-repo-check --sandbox read-only --ignore-user-config --ignore-rules -c web_search="disabled"`, pipe the per-chunk prompt via stdin, capture the final agent text via `--output-last-message`, and parse `turn.completed.usage` from stdout JSONL for token accounting. The CLI binary path is configurable via `[embedding.context] executable` (default `"codex"`) and `RECALL_CONTEXT_EXECUTABLE`. When `is_available()` cannot resolve the binary on PATH, the backend is unavailable and the daemon must fail fast per REQ-CTX-020 (this is not a fallback-governed condition); the integration must never attempt to install or update the Codex CLI itself. The Codex CLI exposes no `max_tokens` equivalent for output capping, so `[embedding.context] max_tokens` is unused by this backend; the prompt's `"short succinct context"` instruction is the only output-length hint and may be exceeded by the model.
- `REQ-CTX-018`: When `mode = llm-codex` is selected and `[embedding.context] model` is left at the shared `DEFAULT_CONTEXT_MODEL` (the MLX model name used as the global default), the backend must substitute `gpt-5.4-mini` at initialization so users opting into Codex CLI without setting an explicit model do not hand the MLX model name to `codex exec --model`. This mirrors the substitution the `llm-remote` backend performs for `claude-haiku-4-5-20251001`. The substituted value is what is reported in `ContextResult.model` and `runtime_state.last_context_model`. The default was chosen empirically over `gpt-5.3-codex-spark`: mini produces ~3× more concise prefixes with ~42% fewer input tokens at the same latency, and is available to API-key users in addition to ChatGPT Pro.
- `REQ-CTX-017`: `mode = llm-codex` must accept an optional `reasoning_effort` setting (and matching env override `RECALL_CONTEXT_REASONING_EFFORT`) drawn from `{minimal, low, medium, high, xhigh, max, ultra}`. When set, it is forwarded to Codex CLI as `-c model_reasoning_effort="<value>"`. When unset, recall must not pass the flag so the CLI uses its built-in default. An `ultra` request must retain Codex's `multi_agent` feature because automatic task delegation is part of that effort's contract; all other efforts keep Recall's normal disabled-feature set. Model-specific incompatibility (for example, Spark rejects `minimal` and models without multi-agent support reject `ultra`) is surfaced as a per-message failure that obeys `[embedding.context] fallback`; recall must not pre-validate effort against the configured model name. Both `reasoning_effort` and `executable` participate in `config_fingerprint` so changing either invalidates cached llm-codex prefixes.

#### Invariants

- For any persisted message with `context_mode != 'off'`, the value of `context_text` is the exact string that was prepended to its CONTENT and THINKING embeddings and to the FTS-indexed text for that row. No transformation, normalization, or whitespace change occurs between persisting `context_text` and the embedding/FTS inputs.
- For BASH-kind rows, `tool_calls.bash_command` and `tool_call_embeddings.bash_embedding` are produced from normalized bash command text with no session-context prefix. Bash cache reuse semantics (REQ-SEM-006, REQ-SEM-008) are unchanged.
- `context_mode` for a given row is mutated only by an indexing pass that selects that row (initial write or `recall index --recompute-context`). Other commands must not modify it.
- Search code (vector, BM25, hybrid) does not branch on `context_mode`. The contextualization is invisible to retrieval beyond the choice of FTS field name and the embedded text already stored in `message_embeddings`.
- `context_text` is the empty string (`''`) when `context_mode = 'off'`. A NULL `context_text` indicates a pre-migration row or an in-flight write that has not yet completed; queries must tolerate NULL by treating it as the empty string.
- The `embedding_cache` table is append-only with respect to version changes. Old CONTENT/THINKING cache entries with prior normalization or context-version values remain on disk; they are excluded by key mismatch, not deleted. BASH entries are reused when their normalized command text and backend namespace are unchanged.

#### Non-goals

- Computing context at query time. All context is index-time.
- Contextualizing bash commands.
- Cross-session context. A message's context never references content outside its own session.
- Generating LLM context using the full session as the prompt for each message. LLM modes must use prompt caching (Anthropic remote) or a windowed prompt (MLX local) to keep per-message cost bounded; the SPEC does not prescribe the exact windowing.
- Backward-compatible automatic re-rendering when `mode` changes. Explicit `recall index --recompute-context` is required to migrate existing rows.
- Query-side prefix synthesis. A `recall search --repo foo` flag that prepends a synthesized prefix to the query string is tracked as a possible follow-up, not part of this feature.
- Selecting a default context mode of `template`. Contextual retrieval ships with `mode = off` as the default and opts users in via config edit.
- Replacing or modifying `tool_call_embeddings` behavior in any phase.

#### Risk Tags

- **[RISK-HIGH] Schema change**: Contextual retrieval adds `message_state.context_text`, `message_state.context_mode`, `embedding_cache.context_version`, and `runtime_state` context counters. The PLAN gate must explicitly approve the schema expansion and its `--recreate` impact before implementation.
- **[RISK-HIGH] Public config and CLI surface**: `[embedding.context]`, `RECALL_CONTEXT_*`, `recall index --context`, and `recall index --recompute-context` create user-facing contracts that future phases must preserve.
- **[RISK-MEDIUM] Retrieval ranking change**: Context-enriched CONTENT and THINKING text changes BM25 and vector inputs for opted-in rows, so acceptance tests must compare `mode = off` against the v0.12 baseline and isolate ranking deltas to contextualized modes.
- **[RISK-MEDIUM] External LLM dependency**: LLM modes introduce local and remote LLM calls during indexing. Bounded fallback, timeout, and token-accounting behavior must be approved before those backends are enabled.

#### Phase Staging

Contextual retrieval has three independently shippable surfaces. Each surface preserves the schema additions and search code from prior work.

| Phase | Prefix source | Approx tokens | Per-message generation cost | New schema | Search code changes |
|---|---|---|---|---|---|
| 1 | Static template `[{repo} {branch}]` | ~6 | None | `message_state.context_text`, `message_state.context_mode`; `embedding_cache.context_version` defaulting to `0`; new `runtime_state` context counters/mode; FTS rebuilt over `context_text || content` and `context_text || thinking` | FTS field selector only |
| 2 | LLM-generated (Anthropic-style 50–100 token contextualizer) | 50–100 | 1 LLM call per eligible message; remote uses prompt caching | None; populates non-zero `embedding_cache.context_version` values for LLM prefix-generator revisions | None |
| 3 | Reranker over top-N hybrid candidates | N/A (rerank is post-retrieval) | 1 rerank call per query | None | New rerank stage between hybrid retrieval and final ordering |

Template and LLM context generation share the same storage, embedding, FTS, and runtime-state pipeline. Phase 3 reranking is architecturally independent and tracked separately.

#### Prefix Template

For `mode = template`, the prefix is resolved at index time using session-level metadata:

```
if session_state.git_repo IS NULL
   AND session_state.cwd IS NULL
   AND session_state.git_branch IS NULL:
    context_text = ""
    context_mode = "off"
else:
    repo_label       = session_state.git_repo
                    OR basename(session_state.cwd)
                    OR "local"
    git_branch_or_head = session_state.git_branch OR "HEAD"

    context_text     = f"[{repo_label} {git_branch_or_head}] "
```

Coverage of constituent fields across the reference local corpus (15,983 indexed sessions):

| Field | Coverage | Role |
|---|---|---|
| `git_repo` | ~38% | Primary `repo_label` when set |
| `git_branch` | ~97% | Used verbatim; defaults to literal `HEAD` if NULL |
| `cwd` (basename) | ~99.6% | Fallback for `repo_label` |

Combined coverage of the resolved prefix is ≥99% of new sessions; the remainder are sessions with no `git_repo`, no `git_branch`, and no `cwd`, for which `context_mode = off` and `context_text = ""`.

Square brackets are chosen as delimiters because they do not appear in the vast majority of message content and give BM25 a stable, indexable boundary.

#### Configuration

Configuration lives under `[embedding.context]` in `~/.config/recall/config.toml`:

```toml
[embedding.context]
# off:        no prefix; existing v0.x behavior. Default mode.
# template:   render prefix from session metadata.
# llm-local:  MLX-based local LLM.
# llm-remote: Anthropic API.
# llm-codex:  OpenAI Codex CLI in non-interactive mode (`codex exec`).
mode = "off"

# Policy ONLY for transient per-message generation errors of an otherwise-available
# LLM backend (timeout, rate limit, network). A configured llm-* backend that is
# unsupported on this host (missing extra/credential/CLI) is ALWAYS fatal at daemon
# startup regardless of this setting — see REQ-CTX-020.
#   template: render the template prefix in place and continue (default).
#   off:      store empty context_text and continue (row is not contextualized).
#   error:    abort the index run with a descriptive failure.
fallback = "template"

# Only used when mode is llm-local or llm-remote.
model        = "mlx-community/Llama-3.2-3B-Instruct-4bit"
max_tokens   = 120        # cap on generated prefix length in tokens
batch_size   = 8          # LLM calls batched per index pass
min_chars    = 50         # skip LLM context generation for messages shorter than this

# Only used when mode is llm-remote. Overrides the Anthropic SDK's default endpoint
# so the same code path can target Anthropic-compatible proxies (LiteLLM,
# llama.cpp Anthropic mode, MLX-LM behind a shim) without touching code. Unset by
# default; the SDK then resolves ANTHROPIC_BASE_URL or falls back to api.anthropic.com.
# base_url = "http://litellm.local:4000"

# Request timeout (seconds) forwarded to the Anthropic SDK. Unset by default
# (SDK's built-in 600s applies). Useful to shorten when talking to a local endpoint.
# timeout  = 30

# Only used when mode is llm-codex.
# When `model` is left at the shared default it is substituted with
# `gpt-5.4-mini` at backend init (parallels the llm-remote backend swap).
# model           = "gpt-5.4-mini"          # any model the local codex CLI accepts; substituted from the shared default
#                                            # GPT-5.6 alternatives: Luna for repeatable/high-volume work,
#                                            # Terra for balanced work, or Sol for maximum capability.
# executable      = "codex"                  # binary name/path; resolved via PATH if relative
# reasoning_effort = "low"                   # minimal|low|medium|high|xhigh|max|ultra
#                                            # model support varies; Codex reports incompatibilities
```

Environment overrides:
- `RECALL_CONTEXT_MODE`
- `RECALL_CONTEXT_FALLBACK`
- `RECALL_CONTEXT_MODEL`
- `RECALL_CONTEXT_BASE_URL`
- `RECALL_CONTEXT_TIMEOUT`
- `RECALL_CONTEXT_REASONING_EFFORT`
- `RECALL_CONTEXT_EXECUTABLE`

Environment variables take precedence over config file values.

#### CLI Integration

```bash
# Per-run overrides
recall index --context off              # disable contextualization for this run
recall index --context template         # explicit template mode
recall index --context llm-local        # local MLX per-message context
recall index --context llm-remote       # Anthropic per-message context
recall index --context llm-codex        # OpenAI Codex CLI per-message context (non-interactive)

# Re-render context_text for existing rows without re-parsing source JSONL.
# Re-embeds CONTENT and THINKING for the affected rows and rebuilds FTS.
# Does not touch bash embeddings or bash FTS.
recall index --recompute-context                          # full rebuild using current mode
recall index --recompute-context --since 30d              # rebuild rows from sessions started in the last 30 days
recall index --recompute-context --only-mode off          # rebuild rows currently marked off (e.g., after switching mode = template)
recall index --recompute-context --context template       # rebuild and force template mode for the run

# Daemon picks up configuration changes on each cycle (REQ-CTX-012); no restart required.
```

#### Cost and State Visibility

`recall stats` surfaces context-generation activity from `runtime_state` after the most recent successful index run. `Context backend` is `runtime_state.last_context_mode`, not the current `[embedding.context] mode`, so stats remain accurate after config changes:

```
Last index run:
  Messages indexed:                 12,847
  Messages contextualized:           4,182
  Context backend:                   template
  Context tokens (input):            0
  Context tokens (output):           0
  Context model:                     (none)
```

For LLM modes, context token counts reflect the backend-reported usage for that run. For the remote backend, the majority of input tokens are expected to be served from Anthropic prompt-caching reads; the SPEC does not separate cached vs uncached input tokens.

#### Acceptance Criteria

- [ ] `recall index` writes `message_state.context_text` and `message_state.context_mode` for every newly indexed CONTENT/THINKING-bearing message under the configured mode.
- [ ] When `mode = template`, `context_text` equals `[{repo_label} {branch_or_head}] ` for every session in the test fixture set with at least one of `git_repo`, `cwd`, or `git_branch`; fixture sessions with all three fields NULL are written with `context_mode = 'off'` and empty `context_text`.
- [ ] When `mode = off`, `context_text` is the empty string and `context_mode = 'off'`. FTS hits and vector cosine scores for fixture sessions match the v0.12 baseline byte-for-byte.
- [ ] BASH embeddings and bash FTS results across all context modes are byte-equivalent to v0.12 on a synthetic re-index of fixtures (no prefix applied, no cache key change).
- [ ] CONTENT and THINKING cache-versioning invalidates entries whose embedded text changed due to context enrichment (cache miss on lookup) without deleting rows from `embedding_cache`; the BASH cache key for an unchanged normalized command remains byte-identical before and after contextual retrieval rollout.
- [ ] `mode = llm-local`, `mode = llm-remote`, and `mode = llm-codex` parse from config and CLI without error and write backend-generated per-message prefixes when the selected backend is available.
- [ ] `mode = llm-codex` shells out to `codex exec` with the locking flag set (`--ephemeral --skip-git-repo-check --sandbox read-only --ignore-user-config --ignore-rules -c web_search="disabled"`) and never with `--sandbox workspace-write` or `danger-full-access`. When the configured `executable` cannot be resolved on PATH, the run falls back per `[embedding.context] fallback` and never raises an unhandled exception.
- [ ] With `fallback = "template"`, a simulated per-message LLM error in `mode = llm-*` writes the template prefix for that row and continues; the index run completes successfully.
- [ ] With `fallback = "error"`, a simulated per-message LLM error in `mode = llm-*` aborts the index run with a descriptive error.
- [ ] With `fallback = "error"`, a message shorter than `[embedding.context] min_chars` does not call the LLM backend, writes `context_text = ''` and `context_mode = 'off'`, and the index run completes successfully.
- [ ] `recall index --recompute-context` updates `context_text`, `context_mode`, and re-embeds CONTENT and THINKING for selected rows; rebuilds the FTS index; leaves bash embeddings, bash FTS, and tool_calls rows unchanged (verified via row hashes).
- [ ] Editing `[embedding.context] mode` from `off` to `template` and waiting for one daemon cycle is sufficient for newly discovered sessions to be written with `context_mode = template` without restarting the daemon.
- [ ] `recall stats` surfaces the new `runtime_state` context counters and persisted `last_context_mode` after an index run; changing `[embedding.context] mode` after the run does not change the reported last-run backend until another successful index run updates `runtime_state`.
- [ ] Daemon once/watch runs persist `last_context_input_tokens`, `last_context_output_tokens`, and `last_context_model` from their `IndexSummary` when LLM context generation is used.
- [ ] For two synthetic sessions with identical message content but different `git_repo` values, a BM25 search whose query contains one repo name ranks the matching-repo session strictly higher than the other under `mode = template`; ranking is identical under `mode = off`.
- [ ] `recall search "foo bar"` issues an embedding and BM25 query for the string `"foo bar"` verbatim regardless of `context_mode` (verified via a backend mock that captures inputs).
- [ ] Search code paths (`services/search.py`) contain no conditional branching on `context_mode`.

### Batched & Concurrent llm-codex Context Generation

Status: planned for v0.18.4. Extends `REQ-CTX-016`; supersedes the *blocking ordering* clause of `REQ-DAEMON-049`.

**Problem.** With `mode = llm-codex`, context generation is fully serial and re-pays the document on every chunk. `index_single_session` resolves context **per chunk** (`resolve_message_context`), and `CodexCliBackend._build_prompt` embeds the entire (windowed) session document into *each* per-chunk prompt; `_run_codex` then spawns one blocking `codex exec` subprocess at a time. A session with N contextualized chunks therefore costs N subprocess invocations and re-sends the document N times. On startup the watch-mode catch-up scan (`_catch_up_scan`, `REQ-DAEMON-049`) drives this serial path over the **entire stale-session backlog before the discovery loop starts**, and `RpcServer._start_watch_mode` holds `self._write_lock` for catch-up's **full duration**. On a host with a large backlog the daemon reports its version but never reaches the live state (no `discovery_last_run_at`, no fsevent subscriptions, no live indexing) until catch-up fully drains — tens of minutes to hours on a multi-thousand-session corpus.

**Solution.** (1) Batch multiple same-session chunks into one `codex exec` call using the CLI's `--output-schema` structured-output flag, so the document is sent once and N contexts return in one call; (2) generate context for distinct sessions/batches concurrently under a bounded pool while keeping DuckDB writes serialized; (3) launch discovery concurrently with catch-up so the daemon goes live immediately and back-fills context behind the scenes.

#### Requirements

- `REQ-CTX-022`: With `mode = llm-codex`, the backend MAY situate multiple chunks of the **same session** in a single `codex exec` invocation. The windowed, `max_document_chars`-bounded session document is included once; the prompt carries an ordered list of chunks; and the call passes `--output-schema <FILE>` whose schema constrains the model's final message to a JSON **object** carrying a `contexts` array of objects, each element carrying the chunk's request index and its situating context string. (codex `--output-schema` relays the schema as the model's `response_format`, which requires an object root; a top-level array is rejected server-side with 400 `invalid_json_schema` — see Drift Notes.) The per-row contract is unchanged: each contextualized chunk's `context_text` is the model's returned context for that chunk, persisted exactly as in the single-chunk path (`REQ-CTX-001`, `REQ-CTX-006`). Batching is an internal generation optimization, not a change to what is stored. Extends `REQ-CTX-016`; the structured-output path is the machine-checkable response shape that `REQ-CTX-016` lacked (it remains *not* a token cap — see Drift Notes).
- `REQ-CTX-023`: Batch size MUST be bounded so the document plus all chunk payloads in one call fit within `[embedding.context] max_document_chars`, and additionally by a maximum chunk count `[embedding.context] batch_size` (env `RECALL_CONTEXT_BATCH_SIZE`, default proposed `8`, finalized in PLAN). Only chunks that resolve to the **same** sliding document window (the existing `_smart_truncate` window, consistent with `REQ-CTX-019`) are eligible to batch together; a chunk requiring a different window is generated in a separate call. A batch of size 1 MUST be byte-identical in behavior to the pre-batching single-chunk path.
- `REQ-CTX-024`: Batched results MUST be mapped back to their source chunks by the schema's request-index field. A response whose item count or indices do not match the requested chunks, a non-zero `codex exec` exit, a timeout (`REQ-CTX-016` timeout policy), or a schema-invalid/empty body is a **batch failure**. On batch failure the backend MUST resolve every chunk in that batch through the per-message fallback policy of `REQ-CTX-009` (`template`/`off`, or abort only when `fallback = "error"`); a batch failure MUST NOT abort an otherwise-healthy run except under `fallback = "error"`, and MUST NOT silently drop chunks. `turn.completed.usage` for the batched call is attributed to the batch and summed into the `runtime_state` context counters of `REQ-CTX-014` with no double counting — the shared-document input tokens are counted once, not once per chunk.
- `REQ-CTX-025`: Context generation for distinct sessions and batches MAY run concurrently up to `[embedding.context] concurrency` (env `RECALL_CONTEXT_CONCURRENCY`, default proposed `4`, minimum `1`, finalized in PLAN). Concurrency governs only LLM/subprocess context generation; all DuckDB writes remain serialized through the daemon `_write_lock` (or the single owned connection in `recall index`), so the single-writer rule (`REQ-CONC-*`, DuckDB Runtime) is preserved. `concurrency = 1` reproduces fully serial behavior. In-flight subprocesses MUST remain registered in `CodexCliBackend._active_processes` so watch-mode shutdown can terminate them (`REQ-CTX-016`, watch-shutdown shielding). `concurrency` does NOT participate in `config_fingerprint` (it does not change generated text). Initial scope is the `llm-codex` backend; `llm-remote`/`llm-local` MAY adopt the same seam later without a spec change.
- `REQ-DAEMON-068`: Watch-mode startup MUST launch the discovery loop (`REQ-DAEMON-045`) and live-session machinery WITHOUT waiting for the catch-up scan (`REQ-DAEMON-049`) to finish. The daemon MUST reach the live state — non-null `WatcherLiveSnapshot.discovery_last_run_at`, active observer subscriptions, responsive live indexing — within one `live_discovery_interval` of process start, regardless of catch-up backlog size. Catch-up runs as a background task that back-fills stale sessions concurrently. This supersedes the ordering clause of `REQ-DAEMON-049` ("run … once before the discovery loop starts"); catch-up's staleness algorithm (`REQ-DAEMON-021`), byte-offset incremental parsing (`REQ-DAEMON-030`), and newest-first ordering (`REQ-INDEX-013`) are retained.
- `REQ-DAEMON-069`: The catch-up scan MUST NOT hold `self._write_lock` for its entire duration. It MUST acquire the write lock per session (or per bounded batch) and release it between units, so live indexing, idle FTS rebuilds, the embed phase, and RPC reads are not starved while a large backlog drains. A message indexed by catch-up and one indexed by live indexing MUST converge to identical persisted state (idempotent staleness check per `REQ-DAEMON-021`); concurrent catch-up and live indexing of the same session MUST NOT corrupt `last_byte_offset` or double-write rows.
- `REQ-DAEMON-070`: `recall daemon status` MUST expose catch-up progress as additive `DaemonSchedulerStatus` fields so operators can distinguish "live and back-filling" from "idle": `catchup_in_progress: bool`, `catchup_total: int` (stale sessions enqueued at scan start), and `catchup_done: int` (units completed). Fields default to a terminal/zero state when no catch-up is running.
- `REQ-DAEMON-071`: `recall daemon install` MUST treat `launchctl bootout` as asynchronous. Because a service still tearing down continues to answer `launchctl print`, a probe cannot distinguish a dying service from a live one, and `launchctl bootstrap` refuses (observed: `Bootstrap failed: 5: Input/output error`) for the duration of the teardown. The install MUST wait, under an explicit bound, for the unit to leave the loaded state before bootstrapping, and MUST retry the bootstrap a bounded number of times, evicting the unit between attempts so a `KeepAlive` reload of the old job cannot deadlock the install.
- `REQ-DAEMON-072`: `recall daemon install` MUST verify that the unit is actually loaded after `launchctl bootstrap` returns, and MUST fail closed when it is not. A zero exit from `bootstrap` is not evidence the job took. A failed verification MUST roll back the artifacts the install wrote, matching `REQ-DAEMON-034`, so the host is never left reporting a successful install with no daemon running.
- `REQ-DAEMON-074`: DuckDB's file lock is exclusive to a read-write holder across processes, so while a live daemon holds the database even a read-only open from the CLI fails (`is_lock_conflict` in `recall.db` names that error; `db rebuild-indexes` and `compact` use the same predicate). The local `daemon_status()` path must therefore never open the database under a live daemon: when the pid file names a live process (written before the daemon opens the database) — or, for a lost race, when the open raises a lock conflict — it returns `daemon_pid` and `runtime_unavailable_reason` with default runtime fields, `embed_pending = 0` and null fresh counts (`REQ-ADAPT-022`) instead of raising; a dead pid in the file does not suppress the read. A live PID is deliberately treated as the daemon because portable PID ownership proof is unavailable; after a crash and PID reuse, status can therefore remain in the unread state until an operator verifies that the PID is not recall and removes the stale `recall.pid`. A lock conflict with no live pid file names *another process* (carrying the holder pid from DuckDB's message — a foreground `recall index`, or a daemon that has not written its pid file yet) and leaves `daemon_pid` null; it never claims a daemon. While `runtime_unavailable_reason` is set the runtime fields are defaults, not readings, so the status notices derived from them (the freshness/"has not completed a successful run" warning and the informational freshness line) are suppressed; artifact-, scheduler- and marker-derived notices still show. A caller that passes its own connection is the daemon and reads directly. The pid-file attribution governs the local fallback only: when the daemon's RPC answers (the CLI's first choice), the served status carries `daemon_pid` from the serving process itself, so a healthy status names the daemon the CLI is talking to and text status prints `Daemon: pid N`. `recall daemon status` then exits 0 and prints `Daemon: pid N alive, RPC not answering (starting or busy); runtime fields unavailable …` when the holder is the daemon (the RPC is the source of those fields; the CLI tries it first) or `Database: …` with the other-process reason, and both fields are `daemon status` manifest entries. `install_scheduler` tolerates the same state: loading the unit relaunches the daemon, which takes the database before the installed-scheduler record and the closing status read run, so the record is skipped with an info log (status derives the kind from the installed unit files) and the install reports success for the unit it wrote. `uninstall_scheduler` waits up to 30 seconds for asynchronous teardown to release the database before clearing the persisted scheduler kind; if another holder outlives that bound, scheduler artifacts remain authoritative and rerunning uninstall after the holder exits clears the record. Only recognized lock conflicts are retried; any other DuckDB I/O error propagates immediately. Not covered: the stale record case where the scheduler *kind* changed on a host with a running daemon — re-run `recall daemon install` with the daemon stopped. Socket admission pressure returns the explicit error in `REQ-CLI-027` and MUST NOT invoke offline status. This exception supersedes the historical exit-0 unavailable-status behavior only for socket admission pressure. Every remaining offline path retains the ownership-before-open rule and unread-count/notice policy.

  **Superseding clarification (`REQ-CONC-005`, `REQ-CONC-007`, `REQ-CONC-008`):** The historical PID-only local-read and attribution clauses above are superseded. Offline status acquires the advisory gate before opening only an existing database; a stale live PID does not suppress a permitted snapshot. Missing, busy or unusable snapshots retain their own reason and leave `daemon_pid` null; text prints that reason as `Database: …`, without claiming that the pid-file process holds the gate. DuckDB’s external-holder PID remains in its lock-conflict reason, and RPC status still reports the serving daemon’s PID. A running automatic index repair (`REQ-RESIL-016`) may be named in that reason and in `recovery`; it never sets `daemon_pid`. Scheduler behavior, unread fields and notice suppression above remain in force.
- `REQ-DAEMON-073`: When `recall daemon stop` cannot stop a launchd daemon because the unit is not loaded but a live daemon process remains (an orphan, typically hand-started outside launchd), the result message MUST name that condition and the offending pid rather than returning launchd's own `Boot-out failed: 3: No such process`, which describes the unit and points nowhere. The remediation MUST name stopping the process directly and re-running `recall daemon install`.
- `REQ-DAEMON-075`: A default `recall daemon status` MUST be readable without paging tools. The source-coverage page defaults to 10 rows (a 100-row default rendered 2,501 of 2,719 output lines and 99 KB of a 110 KB JSON payload); `--limit` (1..256) and `--cursor` still page the catalog and every response still carries `next_cursor`. The default page is not an operator page request, so an unreachable daemon still falls back to the local read of `REQ-DAEMON-074`, while an explicit `--limit`/`--cursor` still fails rather than answering a different page (`REQ-LIVE-009`). A `--cursor` that is empty, neither a canonical `v2:<b64url>` cursor nor a legacy `<known source>\x1f<non-empty path>`, or names no catalogued file MUST be a validation error (exit 2), never a page from another position: a mangled cursor previously skipped, repeated or ended the listing silently. `reconciliation.next_cursor` emits printable ASCII `v2:<b64url>` (no control characters in JSON); legacy `<known source>\x1f<non-empty path>` cursors remain accepted on input. A page's cursor names its last row and catalog rows are never deleted (a vanished file is marked missing), so every issued cursor names a catalogued file; only resetting the index invalidates a walk. A cursor naming a catalogued file continues after that file whoever built it, and a file catalogued behind the cursor mid-walk appears in the next walk. With no daemon reachable and no process holding the database, `--limit`/`--cursor` page the local catalog with the same keyset and cursors as the daemon; while a daemon holds the database without answering, a named page still fails. `--fields reconciliation.<key>` projects one key of the reconciliation block, and the command manifest derives the top-level and `reconciliation.*` field lists from the status types, so every emitted field is projectable. Text output MUST open with a summary block — `Daemon: version=… mode=… scheduler=…` plus `pid=` when known; a `ready:` line naming `raw_indexing`, `keyword_search` and `enrichment` readiness (reporting `catching_up` when healthy indexing or keyword search is only behind active writes, and `paused` for paused raw indexing), or that readiness is unknown and why when no daemon answered; an `embed:` line naming pending, last loop outcome, last batch, any `enrichment_deferred` reason and any last error; a `reconciliation:` line naming `pending` (with coalesced count in parentheses when nonzero), `unobserved_writes` when online, `catalog_scan_complete`, and `keyword_search` state (`ready`, `catching_up`, or `unready`), or naming that coverage is unavailable and why, never a fabricated zero; and a `health:` line naming version drift, the bloat ratio against its threshold when known, and any startup refusal — followed by a blank line and the existing detail. The detail's continuation line prints `next_cursor` as a shell word that bash and zsh read back byte for byte. The summary states facts only; the human advisory itself stays on stderr per `REQ-CLI-012`. Every epoch-seconds field the text renderer prints MUST read as local ISO-8601 with a relative age (`2026-09-17T22:08:04 (3m ago)`) rather than a bare float, matching its ISO-8601 sibling fields; `embed_loop_stage_at` remains reported as `stage_age` in seconds because stall detection reads that span directly. Structured output field names and values are unchanged. Default and explicit-page requests both propagate busy and responsive-deadline errors. Offline source paging remains available only for the established unavailable-daemon path under `REQ-CONC-005`; errors received from a daemon remain authoritative.
- `REQ-DAEMON-076`: On macOS the launch agent label is `it.send.recall.daemon`; releases before it used `xyz.metalrodeo.recall.daemon`. `recall daemon install` is the only command that retires the legacy label, and it never runs `launchctl disable` on it (the override persists and would block a rollback). Until install runs, every lifecycle command uses the scheduler-owned snapshot under `REQ-DAEMON-083`: loaded labels are identified from launchctl, and stopped installs from validated account-home plists only after positive domain/two-label absence. The snapshot prefers an identified new label, otherwise the legacy label, and carries every additional affected label through stop/start/restart, compaction stop/restart, install restore, pid discovery, health and status; no action rediscovers a label from invoking HOME. Status reports a legacy install as installed, sets `launchd_legacy_label`, and warns that `recall daemon install` migrates it. When the new plist exists but a legacy plist or loaded legacy job remains (an interrupted migration), status sets `launchd_legacy_leftover` and warns that `recall daemon install` retires it. Status only reads launchd (`print`/`list`) and never changes it. In that interrupted state `recall daemon stop` also boots out the loaded legacy job and waits for both labels to unload, so stop stays durable. Install snapshots both plists and runs every step under one restore path: boot out the legacy job and wait for it to unload, failing before any bootstrap if it is still loaded at the deadline; unlink the legacy plist (a failure fails the install); `launchctl enable` the new label; bootstrap with bounded retries; verify the job loaded; run the smoke test. On any failure, including exhausted bootstrap retries, it boots out the new label and waits for it to unload. If it unloads, both plists are restored and the job that was loaded before install is re-bootstrapped: the new label's restored plist when it was loaded (so a failed re-install on an already-migrated host leaves the previous daemon running, not stopped), else the legacy plist when the legacy job was loaded; a legacy install that was stopped stays stopped. If the new label does not unload, only the legacy plist is restored, the new plist is kept so every command resolves to the job still loaded, and nothing is bootstrapped, so both labels are never loaded at once. Uninstall boots out and removes both labels. Downgrade: an older recall does not know the new label, and its `daemon install` would load a second daemon beside it; before downgrading, boot out `it.send.recall.daemon`, wait until `launchctl print gui/<uid>/it.send.recall.daemon` fails, and remove its plist.
- `REQ-DAEMON-080` [high risk: service identity]: A user has one installed service (launchd, a systemd user service with optional timer, or a crontab block). Under `REQ-DAEMON-083`, install writes and each service action identifies its effective data directory, database path and lock path. The database defaults to `<data dir>/recall.duckdb` and the lock to `<data dir>/recall.lock`. Relative paths resolve against the owning process's working directory, symlink aliases compare equal, and a literal `~` in the scheduler's environment stays literal. Durable start/stop/restart/install/uninstall refuse with exit 1 and no mutating scheduler call if any path differs, keeping their action-result or error envelopes. A matching start can return the selected daemon's already-running PID. The refusal lists the differing paths and the three environment assignments to select the service. Compact leaves a foreign service untouched and refuses if it shares any selected path. Soft stop signals only the selected data directory's PID and performs no scheduler discovery, including when rendering suggestions. A zombie counts as stopped for soft or durable stop. Checks: `tests/test_services/test_daemon_service_scope.py`, `tests/test_services/test_scheduler_record_cli.py` and `tests/test_services/test_scheduler_record_boundary.py`.
- `REQ-DAEMON-081`: The service fields of `recall daemon status` (`scheduler`, `installed`, `artifact_paths`, installed command/mode/binary, `launchd_legacy_label`, `launchd_legacy_leftover`, `scheduler_last_exit_status`, `scheduler_health_state`, `service_data_dir`, `service_db_path`, `service_lock_path`, `service_identity_mismatch`) carry the time they were measured in `service_measured_at` (epoch seconds). A status served by the daemon's RPC consumes only a cached measurement: status and live requests never issue or wait for a scheduler query, including at startup, after expiry, or when the persisted installed-scheduler record changes. Only the background refresher reads the current installed-scheduler record and probes the manager, starting at daemon startup and retrying after failure. It reserves probe time within the 30-second age bound. Until a matching measurement exists, and whenever its age exceeds 30 seconds, service fields report unknown (`scheduler_health_state="unknown"`, `service_measured_at=null`, `scheduler=null`, `installed=false`, with empty service artifacts/command/data-dir/health details); these defaults do not establish service absence. Text status labels the installation and scheduler as `unknown` in this state rather than claiming `no`/`none`. In-progress probes never block requests. Failed refreshes retain the prior measurement only while it is matching and within the bound. Install/uninstall record changes remain unknown in responsive status/live until the next background measurement. Management commands return service fields from the successful operation on the authorized scheduler record and destinations, independently of that cache: installation reports the installed scheduler, command, artifacts, mode, binary and storage paths; removal reports absence with empty service details. The operation completion supplies the service measurement time; unmeasured scheduler exit/health details remain unset. Runtime fields still come from the database owner. Management result construction never performs another identity lookup. The local offline status path measures on each call. Text status prints the measurement time on the `Scheduler health:` line.
- `REQ-DAEMON-078`: Watch mode MUST place each existing parser watch root under one recursive structural watch whose events are limited to file creation, moves and (per `REQ-DAEMON-079`) content modification (on Linux the inotify mask `IN_CREATE | IN_MOVE | IN_MODIFY | IN_ATTRIB | IN_DELETE | IN_DELETE_SELF`; a quiet root raises no event). A transcript created under a root, moved into one, or renamed within one MUST be catalogued from that event, after the same debounce as other events (`REQ-DAEMON-053`), rather than waiting for the discovery sweep (`REQ-DAEMON-045`) or the inventory walk. Cataloguing does not wait for service: the fair scheduler (`REQ-RECON-003`) serves these paths with the rest of the pending work, so a burst of them cannot delay later events. A created or moved-in path is not promoted: live membership stays with the discovery sweep and with write events. A root missing at startup is watched once it exists, and a root removed, moved away or replaced while the daemon runs is watched again from the next discovery tick after a directory is back at its path; a root whose watch fails (inotify `ENOSPC`, `EACCES`) is logged at `WARNING`, is not retried, and its new paths keep reaching the index through the periodic sweeps (`REQ-DAEMON-055`). A directory that arrives under a watched root, whether created or moved in from outside it, is watched with its subdirectories before their files are listed, so a transcript created there later is catalogued from its own event; a directory whose watch fails after start is logged at `WARNING` the same way, and its new paths are left to the sweeps. This supersedes `REQ-DAEMON-047`'s zero-subscription clause: an empty live set still holds no file subscriptions, but keeps the root structural watches, which cost no CPU at rest. A subscribed-file event whose path no longer exists (a Linux file watch follows a renamed inode) MUST NOT be queued.
- `REQ-DAEMON-079`: In watch mode a write to any transcript under a watched source root is reported when it happens: the root watch of `REQ-DAEMON-078` carries content modifications, which are handled like a subscribed file's write (the path is promoted and marked for indexing), so an append to an idle transcript does not wait for the next sweep. A write the watcher reports stays outstanding until an observation that started after it has been committed to the catalog. The debounce queue keeps each mark until the index attempt that observes the path settles it, and an attempt settles only marks older than its own start, so a write landing during an attempt stays queued for the next one; a failed metadata capture retains its mark for at most three capture attempts, with 0.25 s and 0.5 s backoff between attempts. Successful paths settle as soon as their observation commits; only failed paths retry. After the third failure, the covered mark becomes a visible limitation in the existing `reconciliation.error` string instead of holding readiness false indefinitely. At most 32 path/reason samples are retained, with each reason limited to 256 characters and an explicit truncation notice if more paths failed; the truncation notice remains until restart because unsampled recoveries cannot be proved. A later successful watch or requested observation clears that path's sample. A requested observation that fails leaves the notice to the same watch retry path. Newer marks survive failed captures as well as successful ones. `reconciliation.noticed_pending` reports the outstanding count, and `raw_indexing_ready`, `keyword_search_ready` and `enrichment_ready` (when embedding is enabled) are false while it is nonzero; with embedding enabled `enrichment_ready` also requires `raw_indexing_ready`, since content not yet indexed has no rows to count as pending embeddings: the catalog cannot show a write nothing has observed, so a status call between the write and its observation would otherwise read ready. `keyword_search_ready` tracks keyword-sidecar readiness independently of raw-file `pending == 0` (which `raw_indexing_ready` owns), so active live sessions or retrying raw transcripts do not mark an up-to-date sidecar unready. A restarted daemon has been told about nothing written while it was down, and the catalog's scan records outlive the process that wrote them, so `raw_indexing_ready` and `keyword_search_ready` are also false until every root's recorded scan started after this process did (an inventory walk or `daemon run`). Served `daemon_status` replies include `reconciliation.keyword_search_state`. `ready` requires complete scans in this process, a stable observation with no outstanding notices, an empty keyword publication queue, and a healthy keyword index. `unready` reports incomplete scans, a dirty DuckDB keyword index, an owed startup sync, a keyword startup, repair or read failure, or a publication failure with intents still queued. `recent_writes` reports sound keyword coverage with outstanding or changing watcher observations or queued keyword publication without a known failure. `keyword_search_ready` is true exactly when the state is `ready`. Offline `recall daemon status` JSON omits the state. Checks for the states include `test_req_fts_sidecar_018_locked_sidecar_commits_raw_turn_and_defers_keyword_work` and `test_watch_capture_retries_keep_readiness_false_until_observed`. Readiness covers writes the daemon is told about: in poll mode, and for a root whose watch could not be placed (`REQ-DAEMON-055`), a write is seen only by the next inventory walk. Checks: `test_a_mark_outlives_an_observation_that_started_before_it`, `test_readiness_waits_for_a_noticed_write_to_be_observed`, `test_an_append_to_a_transcript_outside_the_live_set_is_queued_from_its_event`, `test_a_restarted_daemon_is_not_ready_before_its_own_inventory_walk`, `test_watch_capture_retries_keep_readiness_false_until_observed`, `test_watch_capture_gives_up_with_visible_limitation_and_can_recover`, `test_requested_capture_failure_keeps_watch_notice_for_bounded_retry`, `test_watch_capture_failure_overflow_settles_all_paths_with_truncation_visible`, `test_exhausted_watch_capture_cannot_discard_a_newer_notice_or_observation` (capture lifecycle checks in `tests/test_services/test_reconciliation_lifecycle.py`).
- `REQ-DAEMON-077`: The macOS launch agent MUST set `ProcessType` to `Interactive`. Without it launchd applies its default job limits: every daemon thread is clamped to utility QoS (scheduling priority ceiling 20), so writer and RPC turns queue behind foreground work on a loaded host. The daemon's enrichment model work (model load, inference and unload) MUST run on a dedicated thread that lowers itself to utility QoS when it starts; on other platforms that step does nothing, and a failure to lower is logged and the thread continues at default QoS. Work that holds the writer lock (raw commits, usage harvest, keyword-index repair, compaction) and RPC, read and watch work MUST NOT run on a demoted thread: a demoted lock holder would make every writer turn wait behind it. A plist installed by an earlier release keeps the clamp until `recall daemon install` rewrites it; daemon diagnostics' `scheduling.priority_ceiling` shows which applies (20 clamped, 63 not).

- `REQ-DAEMON-082`: During macOS install/replacement, legacy retirement, and failure restore, capture the managed job's PID before bootout and wait up to 30 seconds for that PID to exit before any replacement or restored job is bootstrapped. Label removal alone does not prove process exit. If the PID remains alive, fail with its label and PID and do not bootstrap; a job with no running PID adds no process wait. Checks: `test_install_waits_for_unregistered_process_to_exit`, `test_install_does_not_bootstrap_or_restore_over_a_process_that_will_not_exit`, and `test_failed_install_waits_for_replacement_process_before_restoring_previous_job` in `tests/test_services/test_daemon_launchd_migration.py`.

- `REQ-DAEMON-083` [high risk: public lifecycle contract and service control]: Durable stop/start/restart/install/uninstall, compaction, legacy migration and rollback use one scheduler-owned snapshot per operation for both authorization and effects. Loaded systemd identity comes from the user manager (including timer target and merged environment); loaded launchd identity comes from `launchctl print` for both recall labels; cron identity comes from the OS account's crontab. A failed, unreadable, oversized or ambiguous query refuses before mutation with a clear identification reason in the existing envelope. Positive absence is distinct from failure. Only after a reachable GUI domain and recognizable absence of both labels may stopped launchd installs be identified from complete validated plists under `pwd.getpwuid(os.getuid()).pw_dir/Library/LaunchAgents`. Existing artifact paths come from the verified snapshot; new destinations are anchored in manager/account configuration and pre-existing destinations are validated before replacement. Systemd unit directories and cron ownership obey the same independence from invoking HOME. Default data dirs use effective scheduler job/manager HOME, with OS-account defaults only where the scheduler establishes them and overrides are absent; unresolved effective home/data dir refuses. Invoking HOME/XDG never supplies service identity/defaults/destinations. Literal relative storage paths use the identified scheduler working directory, not caller cwd. Every affected timer/legacy artifact/job must match before effects. The snapshot survives stop/start and rollback; recovery gains no ambient authority. Linux AUTO durable lifecycle continues to target systemd and never falls back on query failure; explicit cron retains PID-only durable stop and its existing unsupported durable-start result. Soft stop remains independent of scheduler queries; auto-fork refuses unreadable scope through its existing runtime error. Cached RPC status remains governed by 081. Scheduler queries and artifact reads are bounded to 1 MiB, query commands to 5 seconds and mutation commands to 30 seconds. This amends 080's artifact-only and unscoped-install clauses, 076's HOME-plist-first selection and J2's unverified plist source. Checks: `tests/test_services/test_scheduler_record_cli.py`, `test_scheduler_record_boundary.py`, `test_daemon_launchd_migration.py` and `tests/test_cli/test_compact.py` exercise the fake-manager boundary; native macOS grammar and real-manager behavior remain unverified. Replacement/restore validates the captured launchd plist's three storage paths and refuses systemd files whose manager reports `NeedDaemonReload=yes`, so recovery never bootstraps unverified artifact contents.
- `REQ-DAEMON-084` [high risk: service identity]: Systemd identity includes the unit's `EnvironmentFiles`, applied in systemd's order: manager environment, `Environment=`, each listed file in the manager's order (a later file and a later line winning), then `UnsetEnvironment=`. recall reads each listed file as systemd v255 `load_env_file` does and holds only `HOME`, `RECALL_DATA_DIR`, `RECALL_CONFIG_PATH`, `RECALL_DB_PATH` and `RECALL_LOCK_PATH`. Before any effect it refuses: a missing file without `ignore_errors`; regardless of `ignore_errors`, a file that is unreadable, not a regular file, over 1 MiB, or contains a NUL byte, a byte-order mark or invalid UTF-8, and a glob path; an identity value that is empty, over 4096 bytes, has a control character, or is not one unquoted or singly quoted single-line value without backslashes; and a comment line ending in a backslash (systemd versions read the next line differently). A missing file with `ignore_errors=yes` contributes nothing. File and process-environment content is read into one bounded buffer that is zeroed before the reader returns; non-identity values never appear in output, errors or logs, and refusals name only the path, line, identity key and cause. When the file supplies another data dir, the existing 080 refusal also names that file. For a unit in `active`, `activating`, `reloading` or `deactivating` with a `MainPID`, the running process's exec-time environment (`/proc/<pid>/environ`, identity keys only) must give the same three storage paths as the next-start environment, or every action refuses and status reports the running paths and drift. A relative running path resolves against `/proc/<pid>/cwd`. A vanished, unreadable, empty, unterminated or malformed environment refuses, as does an identity name without `=`, a repeated identity name, or invalid UTF-8 in an identity value. This rests on two assumptions: the daemon never rewrites its environment block in place and never changes its working directory. After `daemon-reload`, install verifies the reloaded record's final effective environment (data dir and the three written paths) before enabling or starting, and rolls back through its existing restore path otherwise. This amends `REQ-DAEMON-083`'s refusal of every EnvironmentFile. Checks: `tests/test_services/test_service_environment.py`, the `test_req_daemon_084_*` cases in `tests/test_services/test_scheduler_record_cli.py`, and the native systemd 255 rehearsal; other systemd versions are unverified, and `PassEnvironment=` and the HOME set by `User=`/`SetLoginEnvironment=` are not modelled.
- `REQ-DAEMON-085`: `recall daemon status` reports `service_identity_error`: the reason the manager's record did not identify the installed service, as a string, or null when it was identified or nothing was measured. It is measured, cached and expired with the 081 service fields, so unknown-because-unmeasured stays distinct from unknown-because-unidentifiable. A completed install, uninstall or lifecycle action reports it null. Text status prints `Service: cannot identify: <reason>`. Status names the identified service's resolved paths in `service_data_dir`, `service_db_path` and `service_lock_path`. When the service differs from the selection, `service_identity_mismatch` describes the differences, `installed` is false, and the scheduler, artifacts, installed binary and health fields are empty. Checks: the `test_req_daemon_085_*` cases in `tests/test_services/test_scheduler_record_cli.py` and `test_service_actions_require_the_database_and_lock_paths` in `tests/test_services/test_daemon_service_scope.py`.
- `REQ-DAEMON-086` [high risk: service identity]: This tightens `REQ-DAEMON-084` so that recall never accepts a state that systemd or the process table reads differently. An environment file containing any byte at or above 0x80 refuses identification, whatever `ignore_errors` says: systemd drops a whole file over invalid UTF-8 or a Unicode noncharacter (U+FDD0–U+FDEF, each plane's U+xFFFE/U+xFFFF) in any assignment, and ASCII is the subset every version accepts. The running process is read through one `/proc/<MainPID>` directory descriptor: its `cgroup`, `environ` and `cwd` all come through that descriptor, so a process that exits during identification fails the reads rather than letting a process that reuses its number answer. Before reading the environment, the process's systemd control group (the unified `0::` entry, or cgroup v1's `name=systemd`; every one present must agree) must equal the unit's `ControlGroup` from the same `systemctl show` that reported `MainPID`. An empty `ControlGroup`, a process outside it, or any failed read refuses with a retry cause. Install changes no unit's activation until the reloaded candidate is verified: it writes the candidate units, reloads and verifies while the previous service keeps running and enabled. An active timer is stopped for that phase, so it cannot start the unverified candidate, and is started again if the phase fails. A failure in that phase otherwise restores the artifacts and reloads, with no stop, disable, enable or start. Only then does it disable a unit being replaced by a mode switch and enable and start the candidate; a failure from there on keeps the existing rollback (disable both, restore, reload). Checks: the `test_req_daemon_086_*` cases in `tests/test_services/test_scheduler_record_cli.py`, the non-ASCII and process-instance cases in `tests/test_services/test_service_environment.py`, and the native systemd 255 rehearsal; staged PID reuse is one-off evidence.
- `REQ-DAEMON-087` [high risk: service identity and lifecycle]: This supersedes `REQ-DAEMON-086`'s control-group clause and its sentence that an active timer is started again whenever the install's first phase fails. A running service's identity is accepted only for the main process instance the manager itself reports. Discovery reads `MainPID` and `ExecMainStartTimestampMonotonic` (systemd stamps it whenever the main process changes and keeps it across `daemon-reload`), and requires a configuration under which only the manager's own spawn can become the main process: `Type=` `simple`, `exec`, `oneshot` or `idle`, no `PIDFile=`, and `NotifyAccess=none`. Through the `/proc/<MainPID>` descriptor, the process's parent (`status` `PPid`) must be in the manager's own scope (`systemctl --user show init.scope` `ControlGroup`, compared with the parent's systemd control group), and its `PPid` must read the same again after the parent's directory is opened. That makes it the manager's child, so its number cannot be reused until the manager reaps it, and systemd 255 clears `MainPID` in the same event-loop step before reaping. After reading `environ` and `cwd` through the `/proc/<MainPID>` descriptor, discovery reads `MainPID` and the stamp again and refuses unless both are unchanged. A zero stamp, an adoptable configuration (`Type=forking`/`notify`/`dbus`, a `PIDFile=`, any other `NotifyAccess=`) while running, a parent outside the manager's scope, a changed parent, or a changed pair refuses with its cause; an inactive service is unaffected. When the timer is loaded, install stops the timer and then the service before writing the candidate, which cancels a start job the timer already queued. After a failure before activation, the timer is started again only once the previous artifacts are restored and `daemon-reload` succeeds. Otherwise install leaves the timer and service stopped, and fails with a message that keeps the original cause, names the recovery failure, and says how to restore the units. Residuals: a watch service that crashes during the install's prepare phase restarts into the candidate; failures after activation keep the existing rollback. Checks: the `test_req_daemon_087_*` cases in `tests/test_services/test_scheduler_record_cli.py`, the parent cases in `tests/test_services/test_service_environment.py`, and the native systemd 255 rehearsal (queued start behind a held dependency, failed rollback reload, failed restore).
- `REQ-DAEMON-088` [high risk: service identity and lifecycle]: This tightens `REQ-DAEMON-087`'s parent read and its install prepare. `/proc/<pid>/status` is split into records at LF only: the kernel escapes LF and backslash in the `Name` value but leaves CR literal, so a process name can contain text that looks like a `PPid:` record to a parser that also splits at CR. Exactly one record may start with `PPid:`, and its value after `PPid:` and a tab must be decimal digits only; zero records refuses with "names no parent", and any other count or value refuses with "does not name exactly one parent". Install refuses before any change when `recall-daemon.timer` is loaded and `recall-daemon.service` is running in watch mode (any `Type=` other than `oneshot`), whether or not the timer is active: pausing the timer stops that service, and a refused install resumes only the timer. The message names the state and says to run `recall daemon stop` and install again. Checks: the `test_req_daemon_088_*` cases in `tests/test_services/test_scheduler_record_cli.py`, the forged-name, parent-count and real `prctl(PR_SET_NAME)` child cases in `tests/test_services/test_service_environment.py`, and the native systemd 255 rehearsal.
- `REQ-DAEMON-089`: `recall daemon --once` runs its cycle as the data dir's daemon, decided by database ownership rather than by socket state. It first refuses a newer database schema as its own RUNTIME error, before it configures daemon logging or binds anything. It then takes the same ownership a daemon takes at startup, binds the socket and pid file, and runs the daemon's startup steps (self-repair, snapshot GC, sidecar sync, FTS init) and the `recall.daemon_run` cycle in-process. The resident loops (reconciliation poll, embed phase, checkpoint, compaction and service-probe monitors) never start. On return it drains and closes every handle, removes the socket and pid file, and only then releases ownership, so no process outlives the command. When another process owns the database past the startup ownership wait, `--once` sends `recall.daemon_run` to it with auto-fork disabled, and that daemon serves the cycle. When the owner serves no requests, or exits while serving it (another `--once` finishing its own cycle), `--once` tries ownership again, for at most three attempts in all. After the last one it exits 1 with RUNTIME. When no attempt's owner accepted the connection, the message names the ownership holder and states that no cycle ran. When any attempt's owner accepted the connection and its answer was lost, the final message states that the cycle's outcome is unconfirmed and that it may have run in part, whatever the later attempts did: the owner may have committed part of the work, and the next cycle indexes the rest. Every failure from taking ownership through startup (the bind, a startup step, a refused start under `REQ-RESIL-016`) answers with the structured error (`REQ-CLI-005`), classified as a failed cycle below, after the socket and pid file are removed and ownership is released; its message states that no cycle ran, or that the outcome is unconfirmed after an earlier lost answer. A shutdown signal during the cycle exits 1 with RUNTIME and a message that the cycle was interrupted, with the work it committed kept. The cancelled cycle records its departure, and a cancellation while the daemon shuts down, for any cause, is recorded as a shutdown rather than as a departed client. The success payload, exit codes and structured output are those of the served `recall.daemon_run`: a cycle that fails answers as that request would (a refusal keeps its code, invalid input is VALIDATION/2, a held lock is LOCKED/1, and any other failure is RUNTIME/1 after the same fatal-database handling). The shutdown-signal handling begins once startup finishes: an interrupt (SIGINT) before then, including during the ownership wait, ends the command with exit 130 and nothing on stdout, with no cycle started and ownership released. `-v` sets this process's log level when it runs the cycle; a daemon that serves it keeps its own level. This supersedes `REQ-RPC-005` and the CLI auto-fork lifecycle steps for `recall daemon --once` only. `--once` never auto-forks. Every other ordinary eligible command keeps the auto-fork rule and its installed-service refusal. Rationale: a poll-mode service runs `--once` with no resident daemon, so the service refusal made every scheduled cycle exit 1 (#225). Checks: `tests/test_cli/test_daemon_once.py`; native systemd poll install, start, timer and resident-daemon cases are recorded in the change.
- `REQ-DAEMON-090` [high risk: service configuration]: A fresh enabled systemd poll timer independently schedules its first cycle with `OnActiveSec=<daemon.interval>` and recurring cycles with `OnUnitActiveSec=<daemon.interval>`, without a manual service activation. Reinstall and restart likewise require no manual seed; systemd's default accuracy window still applies. Package upgrade alone leaves installed unit bytes unchanged; `recall daemon install` refreshes and activates the template. Checks: `test_install_scheduler_systemd_poll_mode_generates_oneshot_with_timer` checks generated configuration at 15/300/3600 seconds; native systemd 255 rehearsal T1–T4 checks actual fresh/recurring cycles, upgrade/reinstall, restart and refusal rollback.
- `REQ-DAEMON-091` [high risk: systemd service identity]: A systemd user unit's next-start identity refuses with a named cause when `PassEnvironment=` can supply a required identity key, or `User=` or `SetLoginEnvironment=yes` can supply the HOME needed to default its data dir, unless a later assignment or unconditional unset establishes the relevant paths. A value-matching `UnsetEnvironment=` cannot establish the absence of an unknown value. `User=` with `WorkingDirectory=~` also leaves a dependent relative path unproved. The existing socket-only inspection requires only the data directory. This supersedes REQ-DAEMON-084's unmodelled-layer clause and allows a running process independently bound and identified under REQ-DAEMON-084 and 087 to supply status and a matching already-running start result when the next start alone is unproved. The no-op start requires the same live pidfile PID and all three selected storage paths. Durable stop, activation, restart, install, uninstall, compaction and recovery continue to require installed identity before effects. An established running/next-start drift keeps the existing refusal. Status, action results and error envelopes keep their existing fields and exit codes. Checks: the `test_req_daemon_091_*` cases in `tests/test_services/test_scheduler_record_cli.py` and `tests/test_cli/test_poll_reads.py`, and the native systemd 255 rehearsal.

#### Invariants

- Batching and concurrency are generation-time optimizations only: for every contextualized row the persisted `context_text` remains the exact string prepended to its CONTENT/THINKING embeddings and FTS text (the `REQ-CTX-006` invariant is unaffected).
- At most one DuckDB write transaction is in flight at any instant; `concurrency > 1` parallelizes context generation but never DB writes.
- The daemon's live-indexing correctness is independent of catch-up state: a given message is contextualized and persisted at most once for a given source byte range, whether the writer is catch-up or live indexing.

#### Non-goals

- Cross-session batching. A single `codex exec` call situates chunks from one session against one document; mixing chunks from different sessions into one prompt is out of scope and would violate the "situate within its own document" semantics.
- Unbounded concurrency or removal of the per-call timeout (`REQ-CTX-016`). The pool is bounded and each subprocess keeps its timeout.
- Changing the stored contextual-retrieval contract, the embedding/FTS pipeline, or search code (`REQ-CTX-006`, `REQ-CTX-008`).
- Automatically re-contextualizing a backlog with codex after a `template` fast-drain. Operators restore quality via explicit `recall index --recompute-context` (`REQ-CTX-010`).
- Batching/concurrency for `llm-local`/`llm-remote` in this work (codex-first; the seam is reusable).

#### Acceptance criteria

- [ ] A session with M contextualized chunks sharing one document window is contextualized in ⌈M / `batch_size`⌉ `codex exec` invocations (verified via a backend spy), each passing `--output-schema`, versus M invocations before.
- [ ] Each batched call sends the session document payload exactly once; total input tokens for a batched session are strictly less than the serial per-chunk path on the same fixture (token counters compared).
- [ ] `context_text` written per row under batched generation is non-empty and situates the chunk on a fixture session; a batch of size 1 is byte-identical to the pre-batching path.
- [ ] A simulated batch failure (non-zero exit / timeout / schema-invalid body / index mismatch) with `fallback = "template"` writes the template prefix for every chunk in the batch and the run completes; with `fallback = "error"` the run aborts with a descriptive error.
- [ ] Token accounting for a batched call attributes `turn.completed.usage` once into `runtime_state` counters (no per-chunk multiplication of the shared-document input tokens).
- [ ] With `RECALL_CONTEXT_CONCURRENCY = K > 1`, up to K `codex exec` subprocesses are live simultaneously during catch-up (observed via `_active_processes` / process sampling) while DuckDB shows a single writer; `K = 1` reproduces serial behavior.
- [ ] A watch-mode daemon started against a fixture with a non-empty stale backlog reports non-null `discovery_last_run_at` and ≥1 observer subscription within one (test-shortened) `live_discovery_interval`, BEFORE catch-up finishes (`catchup_in_progress = true`, `catchup_done < catchup_total`).
- [ ] During a long catch-up drain, an RPC read (`recall search` / `daemon status`) and a live-session index both complete without blocking for the full catch-up duration (write lock released between units).
- [ ] `recall daemon status` reports `catchup_in_progress`, `catchup_total`, `catchup_done`, transitioning to `catchup_in_progress = false` when the backlog drains.
- [ ] In-flight catch-up `codex exec` subprocesses are terminated on watch-mode shutdown (no orphaned `codex` processes after `recall daemon stop`).

#### Phase Staging

Three independently shippable surfaces; PLAN may land them separately. Recommended order:

| Phase | Requirements | Win |
|---|---|---|
| A | `REQ-DAEMON-068`, `REQ-DAEMON-069`, `REQ-DAEMON-070` | Daemon goes live immediately on restart; biggest UX fix, no LLM-contract change |
| B | `REQ-CTX-022`, `REQ-CTX-023`, `REQ-CTX-024` | Batched `--output-schema` generation: fewer calls, document tokens paid once |
| C | `REQ-CTX-025` | Bounded concurrency across sessions/batches; composes with A and B |

#### Risk Tags

- **[RISK-MEDIUM] Public config surface**: `[embedding.context] concurrency` / `RECALL_CONTEXT_CONCURRENCY` and `[embedding.context] batch_size` / `RECALL_CONTEXT_BATCH_SIZE` are new runtime knobs future versions must preserve. Defaults must be conservative (small concurrency) to avoid LLM-provider rate-limit storms.
- **[RISK-MEDIUM] Structured-output reliance**: batched generation depends on the model honoring `--output-schema`. Malformed / partial / over-length responses must degrade per `REQ-CTX-024` and never corrupt or drop rows.
- **[RISK-MEDIUM] Retrieval quality**: situating several chunks in one prompt may yield less-focused per-chunk context than the single-chunk prompt. Acceptance must compare batched vs single-chunk context quality on a fixture before defaulting `batch_size > 1`.
- **[RISK-MEDIUM] Concurrency correctness**: parallel context generation with serialized writes must not corrupt `last_byte_offset` or double-write when catch-up and live indexing touch the same session (`REQ-DAEMON-069`).
- **[RISK-LOW] Daemon lifecycle change**: non-blocking catch-up changes the observable startup sequence; status fields are additive and the staleness/ordering guarantees of `REQ-DAEMON-021/030/049` (minus the blocking clause) are retained.

#### Drift Notes (surfaced per spec mutation policy)

- `REQ-CTX-016` states the codex backend "pipes the per-chunk prompt via stdin" and that the CLI "exposes no `max_tokens` equivalent … so `[embedding.context] max_tokens` is unused." Batching (`REQ-CTX-022`) keeps stdin piping but sends multiple chunks; `--output-schema` is a response-*shape* mechanism, still **not** a token cap, so the `max_tokens`-unused statement stands. `REQ-CTX-016`'s flag set and the availability/fail-fast rules (`REQ-CTX-020`) are otherwise retained.
- `REQ-CTX-022`'s `--output-schema` body wraps the per-chunk array under a `contexts` object property (`_batch_output_schema`), because codex forwards the schema as the model's `response_format`, which requires an object root; a top-level array is rejected. The parser (`_parse_batch_contexts`) also tolerates a bare array. The stored per-row `context_text` contract (`REQ-CTX-006`) is unchanged.

### Background Indexing Daemon

#### Requirements

- `REQ-DAEMON-001`: `recall daemon` must support a single-run mode (`--once`) and a periodic mode driven by a validated interval in seconds.
- `REQ-DAEMON-002`: Each daemon cycle must discover new or changed session files using the same staleness algorithm as `recall index` (`source_path`, `file_mtime`, `file_size`) and skip unchanged files.
- `REQ-DAEMON-003`: _Superseded by `REQ-ADAPT-001` and `REQ-ADAPT-014`._ When the RPC daemon server owns all DB connections (the normal production path), `daemon_run` writes directly to the live database on the shared connection; the daemon is the single DB owner and DuckDB MVCC ensures read consistency during writes. The work-copy swap pattern is retained only for standalone `run_cycle` execution (tests, no server running).
- `REQ-DAEMON-004`: Failed daemon cycles must not corrupt the live database. When writing via the RPC shared connection, per-session transactions ensure atomicity — committed sessions persist and failed sessions roll back. Partial progress is valid and retried on the next cycle. In standalone mode (work-copy swap), a failed cycle leaves the previous live database untouched.
- `REQ-DAEMON-005`: Daemon configuration must be available via env vars and config file, including interval, whether inline embedding is enabled during indexing, and optional source filtering.
- `REQ-DAEMON-006`: Daemon lock contention must fail the current cycle cleanly and retry on the next scheduled interval instead of corrupting state.
- `REQ-DAEMON-007`: `recall daemon install` must install a user-level scheduler integration appropriate to the host platform.
- `REQ-DAEMON-008`: On macOS, the installed scheduler integration must be a `launchd` LaunchAgent that runs under the current user.
- `REQ-DAEMON-009`: On Linux, the preferred installed scheduler integration must be a `systemd --user` service plus timer when `systemctl --user` is available.
- `REQ-DAEMON-010`: On Linux hosts without usable `systemd --user`, `recall daemon install --scheduler cron` may install a user crontab entry that runs `recall daemon --once`.
- `REQ-DAEMON-011`: Installed scheduler definitions must be generated from the active recall configuration and must invoke the same installed `recall` CLI entrypoint the user would run manually.
- `REQ-DAEMON-012`: `recall daemon uninstall` must remove only scheduler artifacts created by recall and must be idempotent.
- `REQ-DAEMON-013`: `recall daemon status` must report the configured scheduler type, whether it appears installed, and the effective command/config path being used.
- `REQ-DAEMON-014`: Each index or daemon cycle must persist enough status metadata to report the last attempted run, last successful run, summary counts, and the last failure message if any.
- `REQ-DAEMON-015`: Human-readable CLI commands may surface a one-line freshness/status notice derived from persisted daemon/index metadata, including the age of the live index and the last successful daemon run when available.
- `REQ-DAEMON-016`: `recall daemon status` must include last-attempted and last-successful run metadata, including indexed/skipped/failed counts.
- `REQ-DAEMON-017`: Status notices must be informational only and must never prevent the primary command from succeeding.
- `REQ-DAEMON-018`: _Auto-resolution clause superseded by `REQ-DAEMON-041`._ `recall daemon` must accept a `--mode watch|poll|auto` option. An explicit foreground `--mode` overrides the configured daemon mode for that process; without it the configured mode applies (default `auto`). `auto` resolves to watch mode unconditionally; `--mode poll` remains available for CI and debug. The effective mode must reach both the running daemon and its status (REQ-DAEMON-027); the override must not change the config file. Check: `test_foreground_mode_precedence` in `tests/test_cli/test_daemon_startup.py`.
- `REQ-DAEMON-019`: Watch mode must use platform-native filesystem events (FSEvents on macOS, inotify on Linux) via the `watchdog` library.
- `REQ-RECALL-0145-H2`: Daemon startup must invoke snapshots GC once with the default 7-day threshold before watch-mode loops begin. It must be silent when nothing is removed and log a concise summary when entries are removed.
- `REQ-DAEMON-020`: Watch mode must debounce per-file events (default 5 seconds, configurable via `daemon.debounce` config key or `RECALL_DAEMON_DEBOUNCE` env var).
- `REQ-DAEMON-021`: Watch mode must perform a catch-up scan on startup using the same staleness algorithm as poll mode (`source_path`, `file_mtime`, `file_size`), sorted newest-first per `REQ-INDEX-013`.
- `REQ-DAEMON-022`: Watch mode must write single-session updates directly to the live database (no work-copy-swap). An advisory lock must be acquired briefly per write.
- `REQ-DAEMON-023`: FTS index rebuilds in watch mode must be debounced separately (default 10 seconds, configurable via `daemon.fts_debounce` config key or `RECALL_DAEMON_FTS_DEBOUNCE` env var).
- `REQ-DAEMON-024`: _Superseded by `REQ-ADAPT-009`._
- `REQ-DAEMON-025`: _Superseded by `REQ-DAEMON-040`._ `watchdog` is now a required runtime dependency; `recall[watch]` is retained as an empty alias for backward compatibility.
- `REQ-DAEMON-026`: `recall daemon install` on macOS must use `KeepAlive` and `RunAtLoad` for watch mode instead of `StartInterval`, and must omit `--once`.
- `REQ-DAEMON-027`: `recall daemon status` must report the active daemon mode, watched directories, and debounce intervals.
- `REQ-DAEMON-028`: Watch mode must shut down gracefully on SIGTERM/SIGINT — flushing pending files, stopping the watcher, and closing the database connection.
- `REQ-DAEMON-029`: Watch mode indexing of changed sessions must use byte-offset incremental parsing per `REQ-INDEX-010`. Only new JSONL lines since the last indexed offset are parsed and embedded. This avoids re-parsing and re-embedding entire sessions when a single message is appended.
- `REQ-DAEMON-030`: Watch mode catch-up scan must use byte-offset incremental parsing. Sessions with a stored `last_byte_offset` must seek past already-indexed content. Embeddings for new messages are generated inline per `REQ-INDEX-014`.
- `REQ-DAEMON-031`: `recall daemon status` must detect the installed daemon mode on all supported platforms. On macOS, the launchd plist must be parsed for `KeepAlive` (watch mode) vs `StartInterval` (poll mode). On Linux, the existing systemd service file parsing applies. The detected mode must populate `resolved_mode` and `watched_dirs` in the status output.
- `REQ-DAEMON-032`: `recall daemon status` must emit a status notice when the installed scheduler mode differs from the mode that `auto` would resolve to given current dependencies (e.g., `watchdog` is installed but the scheduler runs in poll mode). The notice must suggest `recall daemon install` to upgrade.
- `REQ-DAEMON-033`: `recall daemon install` must verify that the resolved `recall` binary exists on disk before writing any scheduler artifact. When `resolve_recall_binary()` raises or returns a path that does not exist, installation must fail with a descriptive error and must not leave a stale plist, systemd unit, or crontab entry on disk. This applies to all supported schedulers (`launchd`, `systemd`, `cron`).
- `REQ-DAEMON-034`: After writing scheduler artifacts and activating them, `recall daemon install` must perform a post-install smoke test by executing the freshly installed program path with a cheap flag that is guaranteed to exit zero on a healthy CLI (e.g., `--help`, which Typer short-circuits before RPC/DB init). The install must fail when the probe exits non-zero. Failed installs must roll back the artifacts they just wrote so the user is never left in a broken-but-looks-installed state.
- `REQ-DAEMON-035`: `recall daemon status` must detect binary-path drift between the installed scheduler artifact and the currently resolved `recall` binary. The status response must expose `installed_binary_path` (the program path parsed from the launchd `ProgramArguments`, systemd `ExecStart`, or the recall block's job line, the same line `REQ-DAEMON-080` reads, after its five schedule fields or one `@` nickname) and `installed_binary_stale` (true when that baked-in path does not exist on disk or differs from the currently resolved `recall` binary). Drift detection is mandatory on launchd and systemd; on cron it applies when the crontab line embeds an absolute path.
- `REQ-DAEMON-036`: `recall daemon status` must query scheduler-level health and surface the most recent exit status of the installed job when the platform exposes one. On macOS, parse `launchctl list <label>` for `LastExitStatus` (or `launchctl print gui/$UID/<label>` as a fallback). Asked about one label, launchctl answers with a plist-style dictionary (`"LastExitStatus" = 0;`), not the tabular PID/Status/Label listing the bare `launchctl list` prints, so the dictionary entry is what the parse must read; the `print` fallback cannot stand in for it, because a job that is still running reports `last exit code = (never exited)` and would leave a healthy daemon reading `"unknown"` forever, which also silences the `REQ-DAEMON-039` warning. On Linux systemd, read `systemctl --user show recall-daemon.service --property=Result,ExecMainStatus` (and the timer's `Result` where applicable). On cron, the field is unavailable and must be reported as null. The dataclass must expose `scheduler_last_exit_status: int | None` and `scheduler_health_state: str | None` (e.g., `"ok"`, `"failed"`, `"unknown"`).
- `REQ-DAEMON-037`: Status notices must emit a loud freshness warning when the daemon appears installed but has not successfully run recently. The warning must fire when (a) `installed=True` and `last_successful_at is None`, or (b) `installed=True` and `now - last_successful_at > max(2 * daemon.interval, 600s)` in poll mode, or (c) `installed=True` in watch mode and `now - last_successful_at > 3600s`. The warning must suggest `recall daemon install` as remediation. This supersedes the current behavior where `render_status_notice` returns `None` when `last_successful_at is None`. The warning applies only when no daemon answered the status: a daemon that served it over RPC is running, and a watch daemon records a run only when it commits a source, so an idle one ages past these thresholds with nothing an install would fix (amended for #92).
- `REQ-DAEMON-038`: When `installed_binary_stale` is true and the baked-in program path no longer exists, status notices must emit a high-priority warning naming that path and recommending re-running `recall daemon install`; this drift notice takes precedence over the freshness notice in `REQ-DAEMON-037` and the mode-mismatch notice in `REQ-DAEMON-032` when both apply. When the baked-in binary still exists but differs from the currently resolved `recall`, the human-readable notice states both paths without recommending an install: reinstalling pins the scheduler to the resolved binary, which from a development checkout would move a working service onto the checkout (amended for #92).
- `REQ-DAEMON-039`: When `scheduler_last_exit_status` is non-zero and non-null, status notices must emit a warning containing the exit status and a platform-appropriate remediation hint. On macOS, the notice must map exit code `78` (EX_CONFIG) to a human-readable "launchd could not execute the configured program" message and must recommend re-running `recall daemon install`. On Linux systemd, the notice must include the `Result` string when available.

##### Active-Session Watcher

The existing watch mode recursively subscribes to each parser `watch_root` (e.g., `~/.claude/projects/`), which forces the OS to stream fsevents for thousands of idle session files. Active-session targeting narrows the subscription surface to only the sessions currently being appended to, detaching automatically once they go idle. This cuts steady-state fsevent traffic to zero when no session is live and removes the recursive root subscription as a bottleneck on large history directories.

- `REQ-DAEMON-040`: `watchdog>=4.0` must be a required runtime dependency of `recall`, not an optional extras group. Supersedes `REQ-DAEMON-025`. The `[project.optional-dependencies].watch` group is retained as an empty alias so existing `recall[watch]` install commands continue to resolve without error.
- `REQ-DAEMON-041`: `resolve_daemon_mode(AUTO)` must return `WATCH` unconditionally now that `watchdog` is always present. Supersedes the fallback-to-poll clause of `REQ-DAEMON-018`. `--mode poll` remains supported as an explicit opt-in for CI and debug; it must not be selected implicitly by `auto`.
- `REQ-DAEMON-042`: The `SessionParser` protocol in `packages/recall/src/recall/parsers/protocol.py` must expose `live_candidates(*, now: datetime, idle_threshold: float) -> list[Path]` returning the set of jsonl paths under the parser's `watch_root` whose filesystem `mtime >= now - idle_threshold`. Concrete parsers may share a default implementation that `rglob`s the `watch_root` and filters by `stat().st_mtime`.
- `REQ-DAEMON-043`: Watch mode must maintain an in-memory **live session set** — the set of jsonl paths currently considered active. On startup the live set must be seeded by calling `live_candidates` across every registered parser.
- `REQ-DAEMON-044`: The watchdog `Observer` must subscribe narrowly based on the live set. On Linux (inotify backend), the observer schedules exactly one watch per live file. On macOS (FSEvents backend), the observer schedules one watch per parent directory of each live file, because FSEvents only coalesces at directory granularity. When the live set is non-empty, the watcher must not schedule a recursive watch against any parser `watch_root`.
- `REQ-DAEMON-045`: A periodic discovery loop (default interval `30s`) must re-run `live_candidates` per parser and promote any newly-active files into the live set. Where the inventory holds a view of the source (`REQ-RECON-001/002/019`), a look at every transcript names the candidates in place of a walk. The inventory and the discovery loop share these looks: whichever is due first makes one, so a sweep never works from a look older than its own interval, and the two loops do not each read the tree. Every candidate's `mtime` is read again before promotion. Promotion adds the corresponding schedule (file on Linux, dir on macOS) to the observer. Discovery is the sole source of promotion other than fsevents fired against an already-subscribed ancestor.
- `REQ-DAEMON-046`: The watcher must demote a live-set member when its `mtime` has been unchanged for `live_idle_threshold` seconds (default `300`) **and** no fsevent has fired against that path within the same window. On demotion the observer schedule is released; on macOS the parent-directory schedule is released only when no other live-set member still shares that parent directory.
- `REQ-DAEMON-047`: When the live set is empty, the watcher must hold zero fsevent subscriptions. Only the discovery loop runs at its configured interval. This is the steady-state resting cost of the daemon.
- `REQ-DAEMON-048`: Watch mode must continue to run as a single long-lived process managed by launchd with `KeepAlive` (conditioned on the refusal marker being absent, per `REQ-RESIL-024`) and `RunAtLoad=true` (per `REQ-DAEMON-026`). Active-session targeting must not change scheduler integration semantics on either macOS or Linux systemd.
- `REQ-DAEMON-049`: On startup, the watcher must run the existing `_catch_up_scan` (`services/watcher.py:497`) once before the discovery loop starts, so sessions updated while the daemon was down are indexed. The catch-up path must continue to use byte-offset incremental parsing per `REQ-DAEMON-030` and honor newest-first ordering per `REQ-INDEX-013`.
- `REQ-DAEMON-050`: `recall daemon status` must report the following additive fields on `DaemonSchedulerStatus`: `live_session_count: int`, `live_session_paths: list[str]` (capped to the top `N=10` entries by `mtime` descending), `discovery_interval_seconds: float`, `discovery_last_run_at: datetime | None`, `discovery_last_promoted: int`, `discovery_last_demoted: int`, `watcher_subscription_count: int`. The existing `watched_dirs` field is retained but its semantics change in watch mode to reflect the dynamically-scheduled directories rather than the parser roots.
- `REQ-DAEMON-051`: The `[daemon]` config section must accept three new fields with matching env-var equivalents:
    - `live_idle_threshold` (seconds, default `300`, env `RECALL_DAEMON_LIVE_IDLE_THRESHOLD`)
    - `live_discovery_interval` (seconds, default `30`, env `RECALL_DAEMON_LIVE_DISCOVERY_INTERVAL`)
    - `live_max_subscriptions` (count, default `64`, env `RECALL_DAEMON_LIVE_MAX_SUBSCRIPTIONS`)
- `REQ-DAEMON-052`: Overflow handling. When a promotion would push the live set beyond `live_max_subscriptions`, the watcher must evict the live-set member with the oldest `mtime` in favor of the new candidate. If every current member is strictly newer than the candidate, the promotion must be rejected and the event logged at `WARNING` level. This bounds memory and subscription count on abnormal workloads.
- `REQ-DAEMON-053`: Per-file event debouncing (`REQ-DAEMON-020`) and FTS rebuild debouncing (`REQ-DAEMON-023`) are unchanged. Active-session targeting changes **what** is subscribed, not **how** events propagate through the debounce queue or the adaptive index/embed split in `REQ-ADAPT-001..015`.
- `REQ-DAEMON-054`: `live_candidates` must rely on `mtime` only. Implementations must not call `lsof`, read `/proc/*/fd`, or perform any process-fd introspection. Claude Code and Codex both append-on-write to their session files, so `mtime` is a sufficient activity signal, and the non-portable alternatives are explicitly out of scope.
- `REQ-DAEMON-055`: Graceful degradation. If scheduling a new observer subscription fails (e.g., `PermissionError`, inotify `ENOSPC`, or a `watchdog` backend exception), the watcher must log a warning, exclude the affected path from the observer, and fall back to polling that path at `live_discovery_interval` granularity via the discovery loop. The failure must not crash the daemon or prevent other subscriptions from being scheduled.
- `REQ-DAEMON-056`: Test hooks. `live_idle_threshold`, `live_discovery_interval`, and `live_max_subscriptions` must be overridable at runtime via the existing config plumbing. `run_watch_daemon` must expose a seam that allows unit tests to inject a synthetic clock and synthetic fsevents without instantiating a real `watchdog.Observer`. Tests must be able to drive promotion, demotion, eviction, and graceful-degradation code paths deterministically.
- `REQ-DAEMON-057`: Single watch-mode entry point. The async RPC daemon (`recall.services.rpc_server.RpcServer._start_watch_mode`) is the sole production entry point for watch mode — it is invoked by both `recall daemon start` (foreground and background) and by `recall daemon --mode watch` via `_start_foreground_server`. The shared watch-runtime construction instantiates `LiveSessionSet` before bind. That entry point must seed it per `REQ-DAEMON-043`, schedule observer subscriptions per `REQ-DAEMON-044`, run the discovery loop per `REQ-DAEMON-045`, and emit snapshot updates per `REQ-DAEMON-050`. The synchronous `run_watch_daemon` helper in `services/watcher.py` must either be removed or reduced to a thin wrapper that delegates to the same shared core used by the RPC path; it must not hold an independent copy of the seeding, reconciliation, or discovery logic. Supersedes the implicit dual-path assumption in the original active-session watcher phases.
- `REQ-DAEMON-058`: Shared core helpers. The seeding, reconciliation, discovery-tick, and snapshot-update routines (`_seed_live_session_set`, `_reconcile_observer_subscriptions`, `_run_discovery_tick`, `_update_live_snapshot`, and `_catch_up_scan` as it applies to watch mode) must live in `services/watcher.py` as reusable building blocks. The async RPC watch path must call them via `loop.run_in_executor` for any blocking filesystem/DB work and must not duplicate their logic inline. Any future change to seeding, promotion, demotion, reconciliation, or snapshot semantics must apply automatically to both entry points.
- `REQ-DAEMON-059`: Live snapshot lifecycle. Snapshot reads MUST derive the live count and ten-path preview from the current complete live set, so each fsevent-driven promotion or refresh is visible before the next discovery tick. An accepted notification updates only its member and pending mark; it MUST NOT recompute whole-roster statistics or subscriptions. Discovery and observer reconciliation publish their own metadata, including actual scheduled watches, without rewinding runtime or catch-up progress. On watch-mode shutdown the snapshot must be reset to zero so stale data does not leak into subsequent daemon_status calls. Shared synchronization must keep each snapshot read internally consistent.
- `REQ-DAEMON-060`: Runtime mode detection in `daemon_status`. When a watch-mode daemon is actively running on the host, `daemon_status` must report `resolved_mode = WATCH` and populate the live_session_* block, even when the installed scheduler unit (launchd plist, systemd service, or cron entry) runs `recall daemon --once` in poll mode. The existing `installed_mode` signal (derived from the scheduler unit file) must remain available on the status payload as a separate field so status notices can still raise mismatch warnings. Runtime detection must rely on a live signal from the running daemon (e.g., liveness of the `recall.sock` + `recall.pid` contract, or a non-null `WatcherLiveSnapshot.discovery_last_run_at`), never on static config inspection alone. When both signals disagree (installed=poll, running=watch, or vice versa), the running daemon's actual mode wins for `resolved_mode` and the mismatch is surfaced via `mode_mismatch_reason` so CLI notices can explain the state.
- `REQ-DAEMON-061`: End-to-end integration test. An integration test in `tests/test_services/` must start the RPC server in watch mode against a temp directory with seeded fake parser roots, append bytes to a jsonl file under a parser `watch_root`, and assert that within one `live_discovery_interval` (test-overridden to <=1s) `get_live_snapshot()` reports `live_session_count >= 1`, `watcher_subscription_count >= 1`, and a non-null `discovery_last_run_at`. The test must exercise the same `_start_watch_mode` code path the production daemon uses — it must not call `run_watch_daemon` or hand-roll a parallel `LiveSessionSet` wiring. This test guards against the regression class where the active-session machinery exists and has passing unit tests but is never invoked by the production entry point.
- `REQ-DAEMON-062`: CLI status parity. `recall daemon status` text output must render the live-session block (`Live sessions: N (subs=K, discovery=...)`) whenever the status payload reports `live_session_count > 0` or `discovery_last_run_at is not None`, independent of whether `resolved_mode` is `watch` or `poll`. This ensures a running watch daemon behind a poll-mode launchd plist still surfaces its live-watch state in human output.
- `REQ-DAEMON-063`: Orphan-wiring lint. A repository test (can live under `tests/test_services/test_watcher_wiring.py`) must statically assert that `LiveSessionSet(` is constructed inside a shared helper reachable from `rpc_server._start_watch_mode`, and that no production module other than that shared helper constructs a `LiveSessionSet` instance. Tests may freely construct their own instances. This lint catches accidental re-introduction of a parallel dead-code path during future refactors.
- `REQ-DAEMON-064`: Watch-mode FTS rebuilds that fail with `FtsRebuildOutOfMemoryError` must enter an exponential retry backoff: `60s` initial, doubling per consecutive OOM, capped at `3600s`. During the active backoff window the FTS rebuild debouncer must report not-ready.
- `REQ-DAEMON-065`: A successful watch-mode FTS rebuild must reset the active OOM backoff counter and next-retry timestamp while preserving the latest failure timestamp and reason for status visibility.
- `REQ-DAEMON-066`: `recall daemon status` must expose `last_fts_rebuild_failure_at: datetime | null`, `last_fts_rebuild_failure_reason: string | null`, `fts_rebuild_consecutive_failures: int`, and `fts_rebuild_next_retry_at: datetime | null`.
- `REQ-DAEMON-067`: Watch-mode FTS OOM backoff warnings must be logged only when a rebuild attempt fails and changes the backoff state, not on later loop ticks that merely observe the debouncer as not-ready.

#### Invariants

- The live database remains readable by search commands during writes. When the RPC daemon owns the connection, DuckDB MVCC provides read consistency. In standalone mode, file-level isolation via the work-copy swap serves this role.
- Database replacement is atomic at the file level (standalone mode only; the RPC path writes in-place).
- A daemon `--once` cycle is behaviorally equivalent to one scheduled cycle.
- Installed scheduler integrations are user-scoped and do not require root privileges.
- Timer-driven integrations invoke `recall daemon --once`; they do not spawn nested long-lived daemons.
- Status metadata is updated only after successful indexing. In standalone mode, this occurs after the work-copy swap; via the RPC daemon, it occurs after writes commit on the shared connection.
- Watch mode writes are serialized on the main thread; the observer thread only updates a debounce queue.
- Watch mode advisory locks are held briefly per-session write, not for the watcher's lifetime.
- The watch-mode live session set is always a subset of the parser-known session set; promotion cannot invent paths that no parser would index.
- On macOS, at most one observer schedule exists per parent directory of any live-set member. On Linux, at most one observer schedule exists per live-set member path.
- The discovery loop and the fsevent handler must not race on the live set; access is serialized by a single lock so promotion, demotion, and eviction appear atomic to both producers.
- Idle demotion for a file must complete — schedule released and the path removed from the live set — before the next discovery cycle examines that same file, so a stale entry cannot shadow a new one.
- When the live set is empty, the observer holds zero subscriptions and the daemon's only periodic work is the discovery loop.

#### Non-goals

- Multi-process distributed scheduling.
- Live progress/state APIs beyond CLI logs.
- Installing or managing system-wide root services.
- Supporting every init system on Linux.
- Rich desktop/mobile push notifications.
- Process-level introspection of which sessions are "open" in an editor or agent — no `lsof`, no `/proc/*/fd` scanning, no platform-specific fd enumeration. `mtime` is the sole liveness signal.
- Cross-host session tracking. The live set is always local to the machine running the daemon.
- Ranking or prioritization within the live set. All live sessions are equal; there is no "hot" vs "warm" distinction among active members.
- Removal of `--mode poll`. Poll mode must remain available for CI and debugging; only the `auto` resolver changes.

#### Algorithm

**Periodic daemon cycle:**
1. Acquire daemon/index advisory lock
2. Copy the current live database to a work database path
3. Run incremental indexing (without embedding — see `REQ-ADAPT-001`) against the work database
4. Rebuild FTS indexes on the work database when indexing changed rows
5. Close the work database
6. Atomically replace the live database with the work database
7. Sleep until the next interval and repeat

If any step fails after the work copy is created but before swap, discard the work copy and keep the live database unchanged.

**Watch mode daemon cycle (`recall daemon --mode watch`):**

The sole entry point is `recall.services.rpc_server.RpcServer._start_watch_mode` (see `REQ-DAEMON-057`). Both `recall daemon start` (via `_start_foreground_server`) and any future scheduler unit configured for watch mode reach the active-session machinery through that async routine.

1. Perform a catch-up scan using the staleness algorithm (same as poll mode, per `REQ-DAEMON-049`)
2. Seed the live session set by calling `live_candidates(now, live_idle_threshold)` across every registered parser (`REQ-DAEMON-043`)
3. Start a `watchdog` Observer with narrow subscriptions per `REQ-DAEMON-044` — one schedule per live file on Linux, one schedule per parent directory on macOS. Do not schedule a recursive watch on any parser `watch_root` when the live set is non-empty.
4. Start the discovery loop on its own interval (default `30s`, `REQ-DAEMON-045`)
5. On file events, update a per-file debounce queue (thread-safe) and refresh the live-set member's "last-event" stamp
6. Main loop polls the debounce queue every 1 second:
   a. Acquire advisory lock briefly
   b. Parse the session file (incremental per `REQ-DAEMON-029`)
   c. Upsert the session directly to the live database
   d. Release advisory lock
   e. Mark FTS rebuild as dirty
7. Every `live_discovery_interval` tick (`REQ-DAEMON-045`/`REQ-DAEMON-046`):
   a. Call `live_candidates` per parser and promote new entries into the live set (subject to `live_max_subscriptions` and eviction rules in `REQ-DAEMON-052`)
   b. Demote any live-set member whose `mtime` has been unchanged and for which no fsevent has fired in the last `live_idle_threshold` seconds
   c. Reconcile observer subscriptions — schedule new entries, release demoted entries (file on Linux, parent dir on macOS only when no other live member still shares it)
   d. Update the discovery counters exposed on `DaemonSchedulerStatus` (`REQ-DAEMON-050`)
8. When the FTS debounce window elapses with no new dirty marks, rebuild FTS indexes
9. On SIGTERM/SIGINT: flush all pending files, stop the observer, stop the discovery loop, close the database

#### Scheduler Integration

**macOS (`launchd`):**
- Install path: the OS-account home's `Library/LaunchAgents/it.send.recall.daemon.plist` (never invoking HOME; REQ-DAEMON-083) (label `it.send.recall.daemon`; earlier releases used `xyz.metalrodeo.recall.daemon`, which install retires per `REQ-DAEMON-076`)
- Command: invoke the installed `recall daemon --once` entrypoint
- Schedule: `StartInterval = <daemon.interval>`
- Standard output/error: written to recall-managed log files under the user data or log directory
- Activation: `launchctl enable gui/$UID/<label>`, then `launchctl bootstrap gui/$UID <plist>`
- Process type: `ProcessType = Interactive`, which lifts launchd's default utility QoS clamp (`REQ-DAEMON-077`)
- Watch mode: uses `KeepAlive` and `RunAtLoad` instead of `StartInterval`; command omits `--once` and adds `--mode watch`

**Linux preferred (`systemd --user`):**
- Unit paths:
  - the manager/account user-unit directory's `recall-daemon.service` (REQ-DAEMON-083)
  - the manager/account user-unit directory's `recall-daemon.timer` (REQ-DAEMON-083)
- Service command: invoke the installed `recall daemon --once` entrypoint
- Timer schedule: `OnActiveSec=<daemon.interval>` for the first cycle, plus `OnUnitActiveSec=<daemon.interval>` for recurrence; systemd's default accuracy window applies (REQ-DAEMON-090)
- Activation: `systemctl --user daemon-reload`, `enable --now recall-daemon.timer`
- Logs: standard `journald` user-unit logs

**Linux fallback (`cron`):**
- Installed only when explicitly requested or when `systemd --user` is unavailable and the user accepts the fallback
- Crontab entry invokes `recall daemon --once`
- Interval mapping:
  - supported directly for minute-aligned intervals (`>= 60s`)
  - sub-minute intervals are not supported by cron and must fail with a descriptive error
- Cron fallback is best-effort and provides weaker status/logging than `systemd --user`

**Scheduler selection:**
- `auto`:
  - macOS → `launchd`
  - Linux with working `systemd --user` → `systemd`
  - Linux without working `systemd --user` → error with suggestion to use `--scheduler cron`
- explicit:
  - `--scheduler launchd|systemd|cron`
  - invalid platform/scheduler combinations fail fast

#### Status Metadata

The daemon and direct indexing flows persist operational metadata for CLI visibility.

**Persisted fields:**
- last attempted cycle timestamp
- last successful cycle timestamp
- last cycle kind (`index`, `daemon-once`, `daemon-scheduled`, `daemon-watch`)
- last indexed session counts (`indexed`, `skipped`, `failed`, `total`)
- last failure message and timestamp
- installed scheduler kind, when known

**Freshness semantics:**
- “Last indexed” means the last successful update to the live database.
- Work-copy progress is not reported as live freshness until the swap completes.
- Failed cycles update failure metadata but do not advance “last indexed”.

#### CLI Integration

```bash
# Runtime (embedding is inline during indexing, enabled by default on supported hosts)
recall daemon --interval 300
recall daemon --once
recall daemon --mode watch
recall daemon --mode poll

# Scheduler management
recall daemon install
recall daemon install --scheduler launchd
recall daemon install --scheduler systemd
recall daemon install --scheduler cron
recall daemon uninstall
recall daemon status

# Optional status visibility
recall search "query"                  # may print one-line index/daemon freshness notice
recall list                            # may print one-line index/daemon freshness notice
```

`recall daemon install` writes scheduler artifacts. The daemon indexes without embedding; embedding is handled by a separate adaptive phase (see [Adaptive Daemon](#adaptive-daemon-two-phase-indexembed-pipeline)). In poll mode, installed schedulers execute `recall daemon --once` on each tick. In watch mode, the installed scheduler runs `recall daemon --mode watch` as a long-lived process with `KeepAlive`.

**Status notice rules:**
- Human-readable commands may print a compact notice before normal output, for example:
  - `Index: last updated 12m ago via daemon (indexed 3, skipped 7842)`
  - `Daemon: installed via launchd, last success 5m ago`
- JSON output must not include human-readable notices outside the JSON payload.
- A future `--no-status` flag may suppress notices for scripting-oriented human-readable usage.

#### Configuration

Environment variables:
- `RECALL_DAEMON_INTERVAL` — periodic interval in seconds
- `RECALL_DAEMON_EMBED` — whether daemon cycles embed inline during indexing (`true` / `false` / `auto`, default `auto`)
- `RECALL_DAEMON_SOURCE` — optional single-source filter (`claude-code`, `codex`, `pi-agent`, `grok`, `kimi-code`, `antigravity-cli`)
- `RECALL_DAEMON_SCHEDULER` — optional scheduler preference (`auto`, `launchd`, `systemd`, `cron`)
- `RECALL_DAEMON_MODE` — daemon mode (`auto`, `watch`, `poll`)
- `RECALL_DAEMON_DEBOUNCE` — per-file debounce interval in seconds for watch mode (default `5`)
- `RECALL_DAEMON_FTS_DEBOUNCE` — FTS rebuild debounce interval in seconds for watch mode (default `10`)
- `RECALL_DAEMON_LIVE_IDLE_THRESHOLD` — seconds a session must be unmodified before it is demoted from the active-session live set (default `300`)
- `RECALL_DAEMON_LIVE_DISCOVERY_INTERVAL` — seconds between `live_candidates` discovery sweeps (default `30`)
- `RECALL_DAEMON_LIVE_MAX_SUBSCRIPTIONS` — hard upper bound on the live session set size (default `64`)
- `RECALL_CLI_STATUS_NOTICES` — whether human-readable commands print daemon/index freshness notices (`true` / `false`)

Config file (`~/.config/recall/config.toml`):
```toml
[daemon]
interval = 300
embed = "auto"
source = "codex"
scheduler = "auto"
mode = "auto"
debounce = 5
fts_debounce = 10
live_idle_threshold = 300
live_discovery_interval = 30
live_max_subscriptions = 64

[cli]
status_notices = true
```

#### Acceptance Criteria

- [ ] `recall daemon --once` indexes new content and exits without sleeping.
- [ ] Two daemon cycles against unchanged input skip reprocessing on the second cycle.
- [ ] A changed file is reindexed on the next cycle.
- [ ] A failed work-copy cycle leaves the previous live database intact.
- [ ] Search remains usable against the live database while the daemon cycle writes the work copy.
- [ ] `recall daemon install` chooses `launchd` on macOS and `systemd --user` on Linux by default when supported.
- [ ] A fresh systemd poll install, reinstall, or restart automatically runs a first cycle and continues recurring cycles without a manual service start; package upgrade alone preserves installed units until `recall daemon install` refreshes them (REQ-DAEMON-090).
- [ ] `recall daemon install --scheduler cron` installs a user crontab entry that runs `recall daemon --once`.
- [ ] Unsupported scheduler/platform combinations fail with descriptive errors.
- [ ] `recall daemon uninstall` removes recall-managed scheduler artifacts and can be run repeatedly without error.
- [ ] `recall daemon status` reports the installed scheduler type and effective command path.
- [ ] Successful index and daemon runs persist last-run metadata that can be queried later.
- [ ] Human-readable commands can show last indexed / daemon freshness without affecting JSON output.
- [ ] Failed daemon cycles preserve the last successful live-index timestamp while updating failure metadata.
- [ ] `recall daemon install` refuses to write scheduler artifacts when the resolved `recall` binary does not exist, and leaves no partial artifacts behind on failure (REQ-DAEMON-033).
- [ ] `recall daemon install` runs a `--version` smoke test against the installed program path before returning success, and rolls the install back on non-zero exit (REQ-DAEMON-034).
- [ ] `recall daemon install` waits out an asynchronous `launchctl bootout` under an explicit bound and retries the bootstrap a bounded number of times instead of treating a mid-teardown `launchctl print` as proof the service is live (REQ-DAEMON-071).
- [ ] `recall daemon install` verifies the unit is loaded after `bootstrap` returns and rolls back rather than reporting a successful install with no daemon running (REQ-DAEMON-072).
- [ ] `recall daemon stop` names the orphaned pid when a live daemon is running that launchd does not manage, instead of returning `Boot-out failed: 3: No such process` (REQ-DAEMON-073).
- [ ] A default `recall daemon status` requests a 10-row source page, still falls back to the local read when the daemon is down, opens its text output with the `Daemon:`/`embed:`/`reconciliation:`/`health:` summary block, and prints no bare epoch float (REQ-DAEMON-075).
- [ ] With only the legacy launchd plist installed, `recall daemon start`/`restart`, `recall compact` and `recall daemon status` act on the legacy label and status warns it needs migrating without calling a mutating `launchctl` verb; `recall daemon install` then leaves only `it.send.recall.daemon` loaded and the legacy plist gone, aborts before any bootstrap when the legacy job does not unload, restores and re-bootstraps the legacy job when bootstrap retries run out, and `recall daemon uninstall` removes both labels; with both labels loaded, status warns of the leftover legacy job and `recall daemon stop` unloads both; a rollback whose new job will not unload never bootstraps the legacy job and keeps the new plist, and a failed re-install on a migrated host re-bootstraps the previous plist (REQ-DAEMON-076).
- [ ] After a write to a watched transcript, every `recall daemon status` before the write is observed or its three capture attempts give up reports `noticed_pending > 0` and all enabled readiness flags false; giving up exposes a limitation in `reconciliation.error` (REQ-DAEMON-079).
- [ ] The generated launch agent plist sets `ProcessType` to `Interactive`; under it the daemon reports `scheduling.priority_ceiling` 63, enrichment inference runs on a thread demoted to utility QoS, and writer-lock work never does (REQ-DAEMON-077).
- [ ] With another process holding the database read-write and the pid file naming it, `daemon_status(config)` returns `daemon_pid` and `runtime_unavailable_reason` with default runtime fields instead of raising; with a dead pid in the file the runtime fields are read; if the pid appears between the initial check and the lock conflict the holder is attributed to that daemon; `install_scheduler` under the same holder writes the unit and returns that status; `uninstall_scheduler` retries a transient teardown lock and clears the persisted scheduler kind, stops at the 30-second deadline when the conflict persists, and propagates a non-lock DuckDB I/O error immediately; `recall daemon status` with the RPC down exits 0 and prints the `Daemon: pid N alive, RPC not answering` line in text and both fields in JSON, with no "has not completed a successful run" notice on stderr even when installed; the real CLI-to-daemon integration path treats that lock error as a failure rather than a skip; a holder with no pid file yields `daemon_pid = null` and a reason naming another process and its pid, on the status and install paths alike; a status served over RPC carries the serving daemon's own pid in `daemon_pid`; the manifest lists them (REQ-DAEMON-074).
- [ ] Superseding the local PID-only/read-attribution assertions in the preceding REQ-DAEMON-074 checklist item: stale live PIDs do not prevent an owned offline snapshot; busy, missing and unusable snapshots preserve their actual reason in JSON and text, leave `daemon_pid` null and suppress unread-field notices/actions. A DuckDB lock conflict names the holder from the error as another process, irrespective of the pid file. A startup released after 1 or 4 unavailable status clients serves RPC status with the launched daemon’s PID (REQ-CONC-004/005/007/008; `test_startup_status_cannot_create_or_displace_owner`, `test_unavailable_snapshot_does_not_attribute_a_stale_live_pid`, and `test_daemon_status_reports_the_database_holder_without_inferring_daemon_identity`).
- [ ] Real connect EAGAIN returns RUNTIME/exit 1 with daemon_busy details for default, explicit limit, valid cursor and projected status in text/JSON/JSONL/TOON. No offline gate or database open occurs. Recovery preserves the same live owner and unrelated history (REQ-CLI-027/REQ-RPC-027).
- [ ] `recall daemon status` surfaces `installed_binary_path` and `installed_binary_stale` when the baked-in path is missing or diverges from the currently resolved `recall` binary on both launchd and systemd hosts (REQ-DAEMON-035).
- [ ] With any installed service storage path different from the selection, `recall daemon stop`/`start`/`restart`/`install`/`uninstall` refuse without a mutating scheduler call, and status reports the service paths and their differences. Compaction leaves the service alone. Matching paths retain lifecycle behavior, and soft and durable stop count an unreaped exited daemon as stopped (REQ-DAEMON-080).
- [ ] A systemd unit with `EnvironmentFile=` entries whose identity recall can prove (no identity keys, the selected dir, a missing optional file, a later file winning, a later `UnsetEnvironment=`) behaves as one without them for status/stop/start/restart/install/uninstall and compaction; a file selecting another dir refuses as 080 and names the file; a missing required, unreadable, non-regular, NUL, non-UTF-8, glob or escaped-identity file refuses before effects with its cause in `service_identity_error`; a running process whose data dir differs from the next start refuses every action; install rolls back when the reloaded environment differs from what it wrote, leaving the previous service running and enabled; a non-ASCII environment file, or a main process the manager reports differently after identification, refuses; a poll install cancels a queued start before writing, and an incomplete rollback leaves the timer stopped; a sentinel secret in any file or process environment never appears in output, errors, logs or the manager call log (REQ-DAEMON-084/085/086/087).
- [ ] Across systemd/launchd/cron, correct and redirected HOME, and stop/start/restart/install/uninstall: another-dir and unreachable/unreadable/ambiguous records refuse without mutation, matching records retain behavior, default dirs use scheduler HOME, and soft stop makes no scheduler query. Launchd stopped installs require reachable-domain/two-label absence and validated account-home plists; foreign legacy artifacts/timers refuse; start/restart/compact/install rollback retain the verified target and destination (REQ-DAEMON-083).
- [ ] A daemon serves status's service fields from a measurement refreshed off the request path with `service_measured_at`, and serves unknown without manager queries before its first measurement, after 30 seconds or when the installed-scheduler record changes; the background refresher recovers after initial failure and picks up changed records (REQ-DAEMON-081).
- [ ] `recall daemon status` surfaces `scheduler_last_exit_status` and `scheduler_health_state` from `launchctl list`/`systemctl --user show` on the respective platforms, and returns `null` on cron; the launchd parse reads `"LastExitStatus" = N;` out of the plist-style dictionary, so a loaded job reads `0`/`"ok"` rather than `"unknown"` (REQ-DAEMON-036).
- [ ] Human-readable status notices emit a freshness warning when the daemon is installed but has never succeeded, or when the last success is older than `max(2 * interval, 600s)` in poll mode / `3600s` in watch mode (REQ-DAEMON-037).
- [ ] Human-readable status notices emit a drift warning naming the baked-in binary and the currently resolved binary when `installed_binary_stale` is true, taking precedence over freshness and mode-mismatch notices (REQ-DAEMON-038).
- [ ] Human-readable status notices emit a non-zero-exit warning when the scheduler reports a recent failure, and map launchd exit `78` to a "launchd could not execute the configured program" message (REQ-DAEMON-039).
- [ ] `watchdog>=4.0` resolves as a base dependency of a fresh `uv sync` without selecting any optional extras (REQ-DAEMON-040).
- [ ] `resolve_daemon_mode(DaemonMode.AUTO)` returns `DaemonMode.WATCH` on every supported platform regardless of prior extras-group history (REQ-DAEMON-041).
- [ ] `SessionParser.live_candidates(now=…, idle_threshold=…)` returns only session paths whose `mtime >= now - idle_threshold`, for every concrete parser (REQ-DAEMON-042).
- [ ] Starting `recall daemon --mode watch` seeds the live set from `live_candidates` across all parsers before the observer begins processing events (REQ-DAEMON-043).
- [ ] On Linux, the observer holds exactly one schedule per live-set member; on macOS, exactly one schedule per distinct parent directory of live-set members. No recursive `watch_root` schedule is created when the live set is non-empty (REQ-DAEMON-044).
- [ ] The discovery loop promotes a jsonl file into the live set within `live_discovery_interval` seconds of its `mtime` entering the idle window (REQ-DAEMON-045).
- [ ] A live-set member whose `mtime` has been unchanged for `live_idle_threshold` seconds and has received no fsevents in that window is demoted and its observer schedule released (REQ-DAEMON-046).
- [ ] With no active sessions on the host, `watcher_subscription_count` in `recall daemon status` is `0` and only the discovery loop is running (REQ-DAEMON-047).
- [ ] The installed macOS launchd plist for watch mode still uses `KeepAlive` (the `PathState` dict of REQ-RESIL-024, kept alive while the refusal marker is absent) + `RunAtLoad=true` and the daemon runs as a single long-lived process (REQ-DAEMON-048).
- [ ] A session file updated while the daemon was down is indexed on the next startup via the catch-up scan before the discovery loop begins (REQ-DAEMON-049).
- [ ] `recall daemon status` (JSON) exposes `live_session_count`, `live_session_paths` (top 10 by mtime), `discovery_interval_seconds`, `discovery_last_run_at`, `discovery_last_promoted`, `discovery_last_demoted`, and `watcher_subscription_count` (REQ-DAEMON-050).
- [ ] `RECALL_DAEMON_LIVE_IDLE_THRESHOLD`, `RECALL_DAEMON_LIVE_DISCOVERY_INTERVAL`, and `RECALL_DAEMON_LIVE_MAX_SUBSCRIPTIONS` override the config defaults and are visible in `recall daemon status` (REQ-DAEMON-051).
- [ ] When a promotion would exceed `live_max_subscriptions`, the oldest-mtime live-set member is evicted; when all current members are strictly newer than the candidate, the promotion is rejected and a warning is logged (REQ-DAEMON-052).
- [ ] Per-file debouncing and FTS rebuild debouncing still apply to events that flow through the active-session watcher unchanged (REQ-DAEMON-053).
- [ ] `live_candidates` implementations rely solely on `mtime`; no call into `lsof`, `/proc`, or platform-specific fd enumeration exists in the codebase (REQ-DAEMON-054).
- [ ] When observer scheduling fails (simulated `PermissionError` / `OSError`), the daemon logs a warning, excludes the path from the observer, and still re-indexes the path via the discovery loop (REQ-DAEMON-055).
- [ ] Unit tests drive promotion, demotion, eviction, and graceful-degradation paths deterministically using a synthetic clock and synthetic fsevents without instantiating a real `watchdog.Observer` (REQ-DAEMON-056).
- [ ] `recall daemon start` / `recall daemon --mode watch` routes through `RpcServer._start_watch_mode`, which instantiates `LiveSessionSet`, seeds it, schedules observer subscriptions, runs the discovery loop, and updates the live snapshot — with no parallel Observer setup elsewhere in the production codebase (REQ-DAEMON-057).
- [ ] Seeding, reconciliation, discovery-tick, and snapshot-update routines are shared helpers in `services/watcher.py`; both synchronous and async callers invoke the same functions and any change propagates to both (REQ-DAEMON-058).
- [ ] `WatcherLiveSnapshot` is updated after seed, after every reconcile, after every discovery tick, and after every fsevent-driven promote; and it is reset on watch-mode shutdown (REQ-DAEMON-059).
- [ ] With an installed launchd plist running `recall daemon --once` (poll mode) and a watch-mode RPC daemon running in the background, `recall daemon status` reports `resolved_mode: watch`, populates live_session_* fields, and still exposes `installed_mode: poll` separately so mode-mismatch notices can fire (REQ-DAEMON-060).
- [ ] An integration test starts `RpcServer._start_watch_mode`, writes bytes to a jsonl file under a parser `watch_root`, and asserts `get_live_snapshot()` reports non-zero `live_session_count`, non-zero `watcher_subscription_count`, and a non-null `discovery_last_run_at` within a test-overridden discovery interval (REQ-DAEMON-061).
- [ ] `recall daemon status` text output renders the live-session block whenever `live_session_count > 0` or `discovery_last_run_at is not None`, regardless of `resolved_mode` (REQ-DAEMON-062).
- [ ] A wiring-lint test statically verifies that `LiveSessionSet(` is constructed from a single shared helper reachable from `RpcServer._start_watch_mode`, with no other production construction sites (REQ-DAEMON-063).
- [ ] FTS rebuild OOMs in watch mode back off for `60s`, double on consecutive failures, cap at `3600s`, and suppress retry readiness until the backoff window expires (REQ-DAEMON-064).
- [ ] A successful FTS rebuild clears the active OOM backoff counter and next-retry timestamp while preserving the latest failure metadata (REQ-DAEMON-065).
- [ ] `recall daemon status` exposes `last_fts_rebuild_failure_at`, `last_fts_rebuild_failure_reason`, `fts_rebuild_consecutive_failures`, and `fts_rebuild_next_retry_at` with `null` values when no OOM/backoff state exists (REQ-DAEMON-066).
- [ ] Repeated watch-mode loop ticks during an active FTS OOM backoff do not emit additional backoff warning logs (REQ-DAEMON-067).

### Adaptive Daemon: Two-Phase Index/Embed Pipeline

#### Problem

The daemon currently embeds inline during indexing — every file-change event triggers MLX model inference (300-400% CPU for several seconds) plus 3GB resident memory for the warm model. With multiple concurrent Claude Code sessions, the daemon is almost continuously embedding, consuming significant CPU and memory on the user's laptop. Real-time embedding is wasteful because users rarely vector-search active sessions; keyword/FTS search is sufficient until sessions settle.

#### Solution

Split the daemon into two independent phases:

1. **Index phase** — real-time, event-driven. Parse + DB write + FTS rebuild only. No embedding. Fast (~0.3s per batch).
2. **Embed phase** — batched, adaptive. Periodically checks preconditions (session idle, system load, power state), then batch-embeds all un-embedded content. Loads MLX model on demand, unloads after idle timeout.

The DB serves as the work queue: un-embedded content is discovered via `LEFT JOIN ... WHERE embedding IS NULL`. No separate queue data structure or state management needed. Keyword search works immediately; vector search catches up when conditions allow.

#### Requirements

- `REQ-ADAPT-001`: The daemon index phase must not invoke embedding. Parsing, DB writes, and FTS rebuilds are the only work performed on file-change events.
- `REQ-ADAPT-002`: The daemon index phase in watch mode must batch all debounce-ready files into a single DB transaction per main-loop tick, with one FTS rebuild check at the end of the batch. Advisory lock held once per batch, not per file.
- `REQ-ADAPT-003`: The daemon must run a separate embed phase on a configurable timer interval (default 120 seconds). The embed phase discovers un-embedded content by querying for messages and tool calls that lack corresponding rows in `message_embeddings` and `tool_call_embeddings`.
- `REQ-ADAPT-004`: The embed phase must skip content belonging to sessions whose `file_mtime` is newer than a configurable idle threshold (default 600 seconds). Only idle sessions are eligible for embedding.
- `REQ-ADAPT-005`: The embed phase must check system load before starting a batch. On all platforms, `os.getloadavg()[0]` must be below a configurable fraction of `os.cpu_count()` (default 0.7). When the threshold is exceeded, the batch is skipped.
- `REQ-ADAPT-006`: On macOS, the embed phase must check power state via `IOPSCopyPowerSourcesInfo`. When on battery, the load threshold is reduced to a separate configurable fraction (default 0.3). On non-macOS platforms, power state is not checked. A load deferral names which ceiling applied and the power state that selected it — `load 41.0 > battery threshold 5.4 (on battery: Battery Power)` against `load 41.0 > load threshold 72.0 (AC power)` — because the two fractions differ by an order of magnitude and a reason naming a bare "threshold" leaves an operator whose `pmset` says AC unable to tell a misread power state from a stale reason. The reason carries the time it was evaluated per `REQ-ADAPT-012`.
- `REQ-ADAPT-007`: When embed phase preconditions fail, the next check must be delayed by a configurable backoff interval (default 300 seconds) instead of the normal embed interval.
- `REQ-ADAPT-008`: After completing an embed batch, the embed phase must recheck for work after a short interval (30 seconds) to pick up sessions that became idle during the previous batch.
- `REQ-ADAPT-009`: The MLX embedding model must be loaded on demand when the embed phase has work to do. If no embed batch runs for a configurable timeout period (default 600 seconds), the model must be unloaded — backend reference deleted, `gc.collect()` called — to reclaim memory (~3GB).
- `REQ-ADAPT-010`: The existing `daemon.embed` config field must change semantics from "embed inline during indexing" to "enable the embed phase." Default remains `auto` (enabled when MLX backend is available). Setting `false` disables the embed phase entirely (keyword-only mode).
- `REQ-ADAPT-011`: The `recall index` CLI must retain `--embed` / `--no-embed` flags for manual one-shot embedding, independent of the daemon's embed phase.
- `REQ-ADAPT-012`: `recall daemon status` must report embed phase state: whether enabled, whether the MLX model is currently loaded, count of pending un-embedded items with the time that count was measured, timestamp and size of the last embed batch, loop liveness — iteration count, last iteration time, the trigger that drove the last cycle, the stage the loop last entered with the time it entered it, the last iteration outcome, the reason the phase last deferred a cycle with the time that reason was evaluated (both cleared once a timer cycle proceeds past its preconditions), the interval the timer will wait next, the number of sessions currently deprioritized for cooldown with the wall-clock deadline the last cooldown expires, and the last embed error when one is set. Every embed cycle records its trigger, outcome and batch through the shared phase state, whichever path drives it: the phase timer (`trigger=timer`) and requested enrichment from indexing or context recomputation (`trigger=requested`). The pacing fields — iteration count, stage, stage time and next interval — belong to the timer alone. A requested cycle runs while the timer sleeps in a stage of its own, so it reports its count, its stage and that stage's time in separate `embed_requested_*` fields and leaves the timer's untouched: an index request must not age a stage the daemon already left, and enriching a thousand sessions is not a thousand timer iterations. A requested cycle always closes with a terminal outcome, including one that fails before it commits (`outcome=failed`), so no status ever describes requested work that already stopped. The deferral reason is reported in the embed block; `reconciliation.enrichment_deferred` keeps carrying the same value for existing readers. A stalled loop must be distinguishable from an idle one without process introspection, skipped work must be distinguishable from slow work, and a pending count frozen because the backlog is idle must be distinguishable from one frozen because no cycle has measured it since. In text output the last-batch and last-iteration timestamps read as local ISO-8601 with a relative age per `REQ-DAEMON-075`; the structured fields stay epoch seconds.
- `REQ-ADAPT-013`: Existing `REQ-DAEMON-024` (keep MLX model warm in watch mode) is superseded by `REQ-ADAPT-009` (load on demand, unload after idle timeout).
- `REQ-ADAPT-014`: Existing `REQ-DAEMON-003` inline embedding during poll cycles is superseded by `REQ-ADAPT-001`. Poll mode cycles index without embedding; the embed phase handles embedding separately.
- `REQ-ADAPT-015`: `REQ-SEM-013` (default inline embedding on supported hosts) applies only to `recall index` CLI, not to daemon operation. The daemon delegates embedding to the embed phase.
- `REQ-ADAPT-016`: A session that cannot be committed must not stop the embed drain. The commit-time staleness check must compare the snapshot against the database keyed by message/tool-call identity, never by row order (`tool_calls.idx` is not unique within a session, so `ORDER BY idx` is not a total order). Rejections are counted per session, and only where a commit was attempted: a session whose generated result that check discards counts one rejection, and a session that commits forgets its count. A cycle short-circuited by the no-progress backoff is pure pacing — it attempts no commit, so it must neither count a rejection nor extend the backoff, or a threshold of N would fire on one real rejection plus N-1 idle timer ticks (`embed_interval` is shorter than `embed_backoff`, so those ticks always arrive). Once a session reaches a bounded number of rejections the embed phase must deprioritize it for a bounded cooldown derived from `daemon.embed_backoff`, drop its count with it, keep embedding the other pending sessions, and log the skip at WARNING once per cooldown. Every roster the phase compares — the cycle's snapshot and the roster whose signature paces the backoff — must exclude the deprioritized sessions: a cooled session keeps its place in the raw oldest-first order, so an unfiltered signature could never match the next cycle's snapshot and the pacing would be bypassed. A cycle that finds no eligible session drops the stall pacing and every rejection count, whether or not a pause ends that cycle; a backend or model change drops the cooldowns with it. Both the cooldown map and the rejection counts must be bounded (a fixed maximum number of entries) and must stay readable from the status thread while a cycle mutates them on the writer executor. Cooldown state is reported through `daemon status` per `REQ-ADAPT-012`.
- `REQ-ADAPT-017`: The background embed phase is opportunistic and must yield to an operator index request. While one or more `recall.index`, `recall.daemon_run`, or context recompute requests are in flight, the embed loop must not start a new cycle; it must wait for them, report the wait through `daemon status` per `REQ-ADAPT-012` (a distinct stage and deferral reason), and resume after a bounded wait derived from `daemon.embed_backoff` so a request that never completes cannot disable enrichment. An index request therefore waits at most one already-running embed cycle in total, never one cycle per session it enriches. Mutual exclusion between the drain and requested enrichment is unchanged — this governs which of the two goes next, not whether they may overlap.
- `REQ-ADAPT-018`: A refusal caused by a paused reconciliation and a refusal caused by daemon shutdown are distinct conditions and must carry distinct messages. The pause message names how to resume; the shutdown message tells the operator to retry after the restart. No refusal may name both conditions at once.

- `REQ-ADAPT-019`: Ordinary detached enrichment selects message and tool-call rows that have no embedding companion and preserves rows that have one. A companion field may be NULL beside nonempty input only while `REQ-SEM-020` queues it for repair; otherwise a NULL field is the processed marker for an empty input, written once and never reselected. Context dependencies are separate from explicit inference/publication targets; the checks are `test_pending_enrichment_preserves_processed_messages_and_tools` and `test_llm_dependencies_do_not_become_embedding_targets`.
- `REQ-ADAPT-020`: Background and requested enrichment publish at most 128 targets per unit, using an 8 MiB conservative UTF-8 payload budget, with one exclusive item admitted up to 64 MiB. Full-history LLM dependencies admit at most 65,536 message/tool rows and 128 MiB. Payload estimates use four bytes per character. Capacity failures preserve raw history and pending work and expose an actionable error; independent admissible targets continue despite oversized predecessors; they never truncate context or publish processed markers. Checks: `test_pending_enrichment_drains_multiple_bounded_batches`, `test_pending_enrichment_admits_bytes_and_preserves_oversized_history`, `test_context_capacity_preserves_history_and_pending_work`, `test_oversized_inputs_do_not_starve_admissible_targets`.
- `REQ-ADAPT-021`: Explicit context recomputation replaces the selected CONTENT/THINKING vectors when embedding is enabled, even when the generated prefix and mode are unchanged; tool vectors and unselected message vectors survive. Check: `test_explicit_recompute_replaces_vectors_when_context_is_identical`, plus the existing context/FTS publication and stale-input tests.
- `REQ-ADAPT-022`: Every `recall daemon status` call, through the daemon's RPC or the local read, must read the pending embedding work fresh and split it in two: `embed_pending_eligible` counts unembedded message and tool-call rows in sessions whose `file_mtime` is earlier than `embed_idle_session` seconds before the read, which the embed loop may select now; `embed_pending_held` counts those in sessions still inside that hold (a session exactly at the cutoff is held); `embed_pending_measured_at` is when both were read. One statement reads both counts over one definition of pending work shared with the embed loop's selection: a row is pending exactly when its embedding companion row is absent (a NULL companion field is a processed marker for an empty input, or queued for repair under REQ-SEM-020), and only rows whose session has a `session_state` row are counted. Cooled-down sessions (`REQ-ADAPT-016`) stay in the eligible count. `embed_pending`/`embed_pending_at` keep reporting the eligible count the embed loop last measured with its time (`REQ-ADAPT-012`); when no loop has measured one, they carry the fresh eligible count, so both paths give `embed_pending` the eligible meaning. `reconciliation.enrichment_ready` is true when embedding is disabled, or when an embed phase runs, raw indexing is ready (`REQ-DAEMON-079`: rows not indexed yet are not counted as pending embeddings), both fresh counts are 0, no admissible semantic_repair_queue row remains, the semantic audit version is applied (REQ-ADAPT-024) and no embed error is set; rows excluded under REQ-ADAPT-023 do not hold readiness false and are reported. When embedding is disabled, enrichment_ready makes no semantic-coverage claim; a cached snapshot is eligible-only and can be minutes old, so it read 0 and declared a drain while a fresh session waited out its hold. When the database cannot be read (a live daemon holds it under `REQ-DAEMON-074`, or the count query cannot bind against an older schema) the three fresh fields are null, never 0. A count query that fails while executing (for example DuckDB out of memory) fails the whole status read with that error under `REQ-RESIL-027`: the counts share one snapshot with raw and keyword coverage, so a null count beside coverage read after the failure would describe no single state. Text output names the fresh counts beside the snapshot (`embed: pending=N eligible=E held=H`). Checks: `test_enrichment_is_not_ready_while_a_session_waits_out_the_idle_hold`, `test_split_counts_agree_with_the_selection_query_as_work_changes`, `test_counts_missing_markers_before_limiting_eligible_roster`, `test_daemon_status_without_a_daemon_reads_eligible_and_held_counts`. Status reports reconciliation.semantic_repair {state: "complete" | "auditing" | "repairing" | "disabled", queued, excluded, excluded_items (at most 8 {kind, id, session_id, reason} ordered by (kind, id)), excluded_next (the last listed item's <kind>:<id> when more remain, else null), audited_sessions, total_sessions}, read in the same snapshot as the fresh counts (REQ-RPC-025); recall daemon status --excluded-after <kind>:<id> returns the excluded items after that key. The offline read reports the table and version when the schema is at least 46 and the database is readable, with audited_sessions null; otherwise semantic_repair is null. Text output adds semantic-repair=<state> queued=Q excluded=X to the embed line whenever the state is not complete or X > 0. Checks: test_req_adapt_022_enrichment_waits_for_semantic_repair, test_req_adapt_022_excluded_items_page_by_kind_and_id.
- `REQ-ADAPT-023`: Each embed-phase cycle, before selecting its ordinary roster, repairs a bounded batch of admissible `semantic_repair_queue` rows: it embeds only the missing fields from the stored text and stored context for messages, and from the normalized command for tool calls (it never generates context or changes `message_state` or keyword text), then in one transaction re-checks that the inputs are unchanged and the field is still NULL, writes the field with any sibling vector unchanged, and deletes the queue row. A changed input discards the result and keeps the row queued; a vanished companion drops the queue row. The repair obeys `REQ-ADAPT-017` and the `REQ-ADAPT-020` bounds and never selects an excluded row; a queued row that fails admission anyway is reclassified as excluded in its commit transaction. Checks: `test_req_adapt_023_repair_fills_missing_field_preserving_sibling_and_context`, `test_req_adapt_023_stale_repair_is_discarded`, `test_req_adapt_023_oversized_repair_is_excluded_with_reason`.
- `REQ-ADAPT-024` **[RISK-HIGH — data repair]**: A database whose `runtime_state.semantic_audit_version` is below the package's `SEMANTIC_AUDIT_VERSION` audits every session in id order while embedding is enabled, resuming from `runtime_state.semantic_audit_cursor`, in bounded transactions within the normal-operation write bound and yielding as `REQ-ADAPT-017` does. Each page enqueues every message and tool call whose companion holds NULL beside nonempty input, deleting no row, and advances the cursor in that transaction; every queue row is a NULL-beside-text companion, queued or excluded, and for every session at or before the cursor the NULL-beside-text companions in those sessions equal those sessions' queued plus excluded rows. The version advances after the last page; fresh databases record the current version. Each page logs its counts at INFO. Checks: `test_req_adapt_024_audit_enqueues_historical_gaps`, `test_req_adapt_024_audit_preserves_empty_markers_and_complete_pairs`, `test_req_adapt_024_audit_resumes_from_cursor_after_restart`.

#### Configuration

New config fields under `[daemon]`:

| Field | Env Var | Default | Description |
|-------|---------|---------|-------------|
| `embed_interval` | `RECALL_DAEMON_EMBED_INTERVAL` | `120` | Seconds between embed phase checks |
| `embed_backoff` | `RECALL_DAEMON_EMBED_BACKOFF` | `300` | Seconds to wait after preconditions fail |
| `embed_idle_session` | `RECALL_DAEMON_EMBED_IDLE_SESSION` | `600` | Seconds a session file must be unmodified before embedding |
| `embed_model_timeout` | `RECALL_DAEMON_EMBED_MODEL_TIMEOUT` | `600` | Seconds of no embed work before unloading MLX model |
| `load_threshold` | `RECALL_DAEMON_LOAD_THRESHOLD` | `0.7` | Max system load as a multiple of CPU count; values above 1.0 opt into embedding under oversubscription |
| `battery_threshold` | `RECALL_DAEMON_BATTERY_THRESHOLD` | `0.3` | Max load fraction allowed when on battery |

Existing fields with changed semantics:

| Field | Change |
|-------|--------|
| `daemon.embed` | "embed inline during indexing" → "enable embed phase" (values/default unchanged) |
| `daemon.debounce` | Now applies to index phase batching only |
| `daemon.fts_debounce` | Now applies to index phase FTS rebuild only |

#### Algorithm

**Index phase (watch mode):**
1. File event → update debounce queue (existing)
2. Main loop tick (1 second):
   a. Drain all debounce-ready files from queue
   b. If any ready: acquire advisory lock once
   c. Parse all ready files (incremental byte-offset)
   d. Write all sessions in a single DB transaction
   e. Release advisory lock
   f. Check FTS rebuild (existing 10s debounce)

**Embed phase (runs in watch mode; in poll mode, runs between cycles against the live DB):**

In poll mode, the embed phase writes directly to the live database (not the work copy). Poll cycle swaps do not affect embedding tables because the work copy is created from the live DB (which already contains prior embeddings) and the embed phase only writes to `message_embeddings` / `tool_call_embeddings` via idempotent upserts.

1. Timer fires (every `embed_interval` seconds)
2. Query for un-embedded content:
   ```sql
   SELECT m.id FROM messages m
   JOIN session_state ss ON ss.session_id = m.session_id
   LEFT JOIN message_embeddings me ON me.message_id = m.id
   WHERE me.message_id IS NULL
     AND ss.file_mtime < epoch(now()) - :idle_threshold
   ```
   (Same pattern for tool_calls/tool_call_embeddings)
3. If no work: check model idle timeout, unload if exceeded, sleep `embed_interval`
4. Check preconditions:
   - System load: `os.getloadavg()[0] < load_threshold * os.cpu_count()`
   - Power state (macOS): if on battery, use `battery_threshold` instead
5. If preconditions fail: log reason, sleep `embed_backoff`
6. If preconditions pass:
   a. Load MLX model if not loaded
   b. Batch-embed all eligible content (existing `_batch_embed` logic)
   c. Write embeddings to DB
   d. Update `last_used_at` timestamp
   e. Sleep 30 seconds, then recheck for more work

**Model lifecycle:**
1. Model loaded on first embed batch (existing lazy-load path)
2. `last_used_at` updated after each batch
3. On each embed timer tick with no work: if `now - last_used_at > embed_model_timeout`, set backend to `None`, call `gc.collect()`
4. Next batch with work triggers reload (~2-3s)

#### Invariants

- The index phase never loads the embedding model or generates embeddings.
- Keyword and FTS search work immediately after indexing, regardless of embed phase state.
- The embed phase never modifies content tables (`messages`, `message_state`, `tool_calls`). It only writes to `message_embeddings` and `tool_call_embeddings`.
- Un-embedded content is always discoverable via DB query. No separate queue state can become inconsistent.
- The embed phase is idempotent: running it multiple times on the same content produces the same result.
- Model unload reclaims memory; model reload is transparent to the embed pipeline.
- Power state and load checks are advisory — they skip the batch, they do not error.
- In poll mode, work-copy-swap preserves embeddings because the work copy is created from the live DB (which contains prior embed-phase writes) and embed-phase upserts are idempotent.

#### Non-goals

- Cloud embedding backend (future work; the embed phase architecture supports swapping backends, but this spec covers local MLX only).
- Per-session or per-message embedding priority.
- GPU memory pressure sensing (load average is a sufficient proxy).
- Real-time embedding for any use case (users needing immediate vector search use `recall index --embed`).

#### Observability

Index phase logging (INFO level):
- `index batch: {n} sessions ({x.xs})` — one line per batch

Embed phase logging (INFO level):
- `embed check: {n} pending across {m} sessions ({k} idle)` — on each timer tick
- `embed skipped: {reason}` — when preconditions fail (e.g., `load 8.2 > threshold 7.0`, `on battery`, `no idle sessions`)
- `embed batch: {n} items across {m} sessions ({x.xs})` — on completion
- `embed model loaded ({x.xs})` / `embed model unloaded (idle {x}m)` — lifecycle events

Structured JSON (daemon.log):
- Existing `index_summary` unchanged
- New `embed_summary`: `{pending, embedded, skipped_reason, model_loaded}`

`recall daemon status` JSON additions:
- `embed_phase_enabled`: bool
- `embed_model_loaded`: bool
- `embed_pending`: int, the eligible count the embed loop last measured
- `embed_pending_at`: timestamp the pending count was measured
- `embed_pending_eligible`, `embed_pending_held`: int or null, eligible and held pending rows read fresh for this call (REQ-ADAPT-022)
- `reconciliation.semantic_repair`: object or null (REQ-ADAPT-022, REQ-ADAPT-023, REQ-ADAPT-024)
- `embed_pending_measured_at`: timestamp the fresh counts were read, or null
- `embed_last_batch_at`: timestamp
- `embed_last_batch_size`: int
- `embed_loop_iterations`, `embed_loop_last_iteration_at`, `embed_loop_last_trigger`,
  `embed_loop_stage`, `embed_loop_stage_at`, `embed_loop_last_outcome`,
  `embed_loop_next_interval`: timer-loop liveness (REQ-ADAPT-012)
- `embed_requested_cycles`, `embed_requested_at`, `embed_requested_stage`,
  `embed_requested_stage_at`: requested-enrichment liveness (REQ-ADAPT-012)
- `embed_deferred_reason`: why the last cycle deferred, or null
- `embed_deferred_at`: when that reason was evaluated, or null

#### Migration

- No schema changes. The DB-as-queue pattern uses existing tables.
- Embed phase operational state (`embed_last_batch_at`, `embed_last_batch_size`, `embed_pending`, `embed_pending_at`, `embed_model_loaded`, the `embed_loop_*` and `embed_requested_*` liveness fields, `embed_deferred_reason` and `embed_deferred_at`) is volatile (daemon memory only). These fields reset on daemon restart. `embed_pending_eligible`, `embed_pending_held` and `embed_pending_measured_at` are not state: every status call reads them from the database. This is acceptable because the embed phase rediscovers work from the DB on every tick.
- Existing `daemon.embed = true` users get the new behavior automatically — embedding still happens, just deferred.
- Existing `daemon.embed = false` users are unaffected — embed phase stays disabled.
- First run after upgrade may see a larger initial embed batch (accumulated un-embedded content). Load/battery preconditions throttle this naturally.
- `REQ-DAEMON-024` is superseded but not deleted from the spec; marked as superseded by `REQ-ADAPT-009`.

#### Acceptance Criteria

- [ ] Watch mode file events trigger parse + DB write only, no embedding model loaded.
- [ ] Watch mode batches multiple debounce-ready files into a single DB transaction.
- [ ] Idle daemon with no active sessions and MLX model unloaded shows near-zero CPU usage.
- [ ] `recall daemon status` reports embed phase state including pending count.
- [ ] A session appended inside `embed_idle_session` shows `embed_pending_held > 0` and `enrichment_ready: false` for the whole hold, then `embed_pending_eligible > 0`, then both 0 and `enrichment_ready: true` once embedded (REQ-ADAPT-022).
- [ ] Sessions actively being written to are not embedded until idle for `embed_idle_session` seconds.
- [ ] Embed phase skips batches when system load exceeds `load_threshold * cpu_count`.
- [ ] Embed phase uses stricter threshold on battery (macOS).
- [ ] MLX model unloads after `embed_model_timeout` seconds of no embed work.
- [ ] MLX model reloads transparently when next embed batch is needed.
- [ ] `recall index --embed` still works for manual one-shot embedding.
- [ ] Keyword/FTS search returns results immediately after indexing, before embedding runs.
- [ ] Vector/hybrid search returns results for sessions that have been embedded by the embed phase.
- [ ] Embed phase is idempotent — repeated runs on the same content produce no errors or duplicate rows.

### Daemon RPC

#### Problem

The CLI accesses DuckDB directly for reads (search, list, show, stats) and writes (index). The watch-mode daemon also holds the database for indexing. When both run concurrently, DuckDB file-level locking causes `IO Error: Could not set lock` failures — particularly during vector/hybrid search, which takes longer due to model loading. The current architecture has two independent DB access paths that cannot be safely multiplexed.

#### Solution

Move all database and embedding model access behind a single daemon process that serves CLI commands over a Unix domain socket using JSON-RPC 2.0. The CLI becomes a thin RPC client. The daemon process is the single owner of all DuckDB connections, the MLX embedding model, filesystem watchers, and FTS indexes. No CLI process opens database connections. This eliminates cross-process lock contention, keeps the model warm across queries, and provides a clean foundation for a future remote MCP server (HTTP transport added later).

**Threading model:** The daemon uses asyncio for connection management and request dispatch. Ordinary reads use a dedicated bounded executor with one per-task cursor and admission token; cancellation interrupts and drains only that cursor before its token is released. Query-model work uses a separate single-worker executor and owns no database cursor. Write operations and bounded source/enrichment preparation use the four-worker writer executor; statements on the shared write connection remain serialized by an asyncio lock. Connection lifecycle and cancellation ownership follow REQ-RESIL-021 through REQ-RESIL-023. The event loop thread handles only dispatch, progress streaming, and socket I/O — it never blocks on DuckDB queries, model calls, or long-running index operations. The embedding model is lazy-loaded and stays warm across requests (MLX/numpy operations are thread-safe).

#### Requirements

- `REQ-RPC-001`: The daemon must listen on a Unix domain socket at `{data_dir}/recall.sock` (default `~/.local/share/recall/recall.sock`). The socket file must be created on daemon startup and removed on clean shutdown. The socket is owner-only (mode 0600, set before it listens). recall creates a missing data directory, and its `logs/` subdirectory, owner-only (0700); an existing directory keeps its mode.
- `REQ-RPC-002`: The wire protocol must be JSON-RPC 2.0 over newline-delimited messages on the Unix socket. Each request and response is a single JSON object terminated by `\n`.

  Error responses may carry the optional top-level `_host_message` object,
  separate from the unchanged `error` object. It contains `parts`, an ordered
  array of literal strings or host objects `{value: string, quoted?: boolean}`.
  Unknown keys at either object level and non-boolean `quoted` values make the
  extension invalid. `quoted` defaults to false; true preserves the historical
  Python-repr raw view and quotes around plain names in inventory diagnostics. Raw concatenation must
  equal `error.message`. Text concatenation encodes each host with
  REQ-FLEET-MERGE-001. No extension field reaches CLI structured output.
  Invalid metadata (including invalid part types), or metadata whose raw view
  differs from the error message, is ignored. The client reports the original
  daemon error, code, data and exit exactly as if the extension were absent;
  it does not close the socket or introduce a RUNTIME failure. A malformed
  legacy error object still follows the existing transport validation policy.

  | Client | Daemon | Local socket error rendering |
  | --- | --- | --- |
  | Typed client | Typed daemon | Valid matching fragments encode host text; raw structured error unchanged |
  | Typed client | Legacy daemon without metadata | Legacy raw message and existing code/exit |
  | Legacy client | Typed daemon | Ignores the extra top-level member; legacy raw message and existing code/exit |
  | Legacy client | Legacy daemon | Legacy raw message and existing code/exit |

  Metadata is presentation guidance from the peer, not authenticated host
  classification. Equality proves only the raw concatenation: a peer can tag
  arbitrary substrings as hosts, altering their text quoting while leaving
  structured output raw. Literal fragments and fallback legacy errors remain
  opaque text; this extension does not sanitize arbitrary peer strings. Fleet
  SSH invokes the remote CLI with `--json`; the caller does not parse the remote
  daemon's socket metadata. Remote failures therefore remain opaque transport
  errors, with no strengthened legacy-host diagnostic guarantee across SSH.
  Checks: `test_optional_host_error_metadata`, `test_host_refusal_over_socket`.

- `REQ-RPC-003`: RPC method names must use a flat `recall.` prefix namespace: `recall.index`, `recall.search`, `recall.list`, `recall.show`, `recall.stats`, `recall.stats_tools`, `recall.stats_bash`, `recall.stats_tokens`, `recall.stats_usage`, `recall.stats_skills`, `recall.daemon_status`. Method parameters must match the existing CLI parameter schemas defined in `manifest.py`.
- `REQ-RPC-004`: All CLI commands (`index`, `search`, `list`, `show`, `stats`, `daemon status`) must be implemented as RPC calls to the daemon. The CLI layer must not import or call DB modules directly; fleet client-orchestration service modules are the explicit exception to the service-import rule, with all local data still acquired via RPC.
- `REQ-RPC-005`: For ordinary eligible invocations (aggregate local reads excluded by SSH-004), if no daemon is reachable through a missing/stale endpoint, the CLI must auto-fork a daemon process in the background before sending the RPC request, except when an installed service targets the selected data dir (`REQ-DAEMON-080`). In that case the CLI must refuse to fork, exit 1 with a runtime error naming the data dir and `recall daemon start`, and leave the service stopped. A service installed for another data dir does not block auto-fork. The same rule applies to a stale socket. The forked daemon stays alive after the originating command completes. Temporary admission pressure follows `REQ-RPC-027` and MUST NOT trigger auto-fork.
- `REQ-RPC-006`: Daemon management commands (`daemon install`, `daemon uninstall`, `daemon start`, `daemon stop`, `daemon restart`) must work without an active RPC connection — they operate on scheduler artifacts and process signals directly.
- `REQ-RPC-007`: In watch mode, the daemon must stay alive indefinitely (until `recall daemon stop`, SIGTERM, or system reboot). In poll or on-demand mode, the daemon must exit after an idle timeout (default 30 minutes, configurable via `daemon.idle_timeout`).
- `REQ-RPC-008`: Long-running operations (`recall.index` with `--full` or `--recreate`) must stream progress to the client via JSON-RPC notifications (messages with `id: null`) on the same socket connection. The client renders progress notifications to stderr. The client's read timeout is an idle timeout refreshed by each frame, so the daemon must emit a frame for every inventory batch it captures, not only for files that survive a `--since` or `--project` filter: a scoped request that matches nothing must still keep the connection alive to its summary.
- `REQ-RPC-009`: The embedding model must be lazy-loaded on the first `recall.search` request that requires vector or hybrid mode. The model is subject to the adaptive unload policy in `REQ-ADAPT-009` — it may be unloaded after the configured idle timeout and reloaded on the next request.
- `REQ-RPC-010`: Embedding model configuration changes (model swap, dimension change) must require a daemon restart. The daemon does not hot-reload models. The CLI should detect config staleness and suggest `recall daemon restart`.
- `REQ-RPC-011`: Destructive operations (`recall.index` with `recreate: true`) must include a `confirmed: true` parameter. The CLI handles interactive `--yes` confirmation locally before sending the RPC request.
- `REQ-RPC-012`: The daemon must handle multiple concurrent RPC connections. Ordinary reads (search, list, show, stats) must be admitted before submission to a dedicated bounded executor and served through per-call cursors from the daemon-owned connection. A cancelled read must interrupt only its cursor and retain admission and lifecycle ownership until the executor task closes it. Query embedding must run without a database cursor in a separate bounded executor. Shared-connection writes remain serialized by an asyncio lock and retain that lock until executor completion. Concurrent reads during writes must remain available; saturated reads or model work must not consume the writer executor's last worker.
- `REQ-RPC-013`: RPC errors must use JSON-RPC 2.0 error objects with `code`, `message`, and optional `data` fields. Error codes must map to the existing CLI error codes (`VALIDATION`, `RUNTIME`, `LOCKED`, `CONFIRMATION_REQUIRED`).
- `REQ-RPC-014`: A soft daemon stop must send SIGTERM to the daemon process, which triggers graceful shutdown: flush pending index writes, close the database, remove the socket file, and exit. The CLI exposes this legacy PID-file path as `recall daemon stop --soft`.
- `REQ-RPC-015`: The daemon must write its PID to `{data_dir}/recall.pid` on startup. The CLI uses this to detect a running daemon and send signals for `daemon stop`/`daemon restart`.
- `REQ-RPC-016`: The daemon must log to `{data_dir}/logs/daemon.log` (stdout) and `{data_dir}/logs/daemon.err.log` (stderr) when running as a background process.
- `REQ-RPC-017`: RPC request ids must be unique per request (never derived from a clock alone), and the client must close its socket on any exchange that leaves the byte stream unusable — read timeout, connection closed mid-response, undecodable response frame, or send failure — surfacing each as `RpcConnectionError`. Rationale: cancellation is the daemon's own decision: ordinary reads retain their deadlines and can answer already-received requests after input EOF; only declared streaming methods (`recall.show_follow` and resumable `recall.index`/`recall.daemon_run` writes) end on input EOF; other buffered methods retain their reply channel, while non-resumable writes in `REQ-RPC-018` run to completion. An abandoned request's late reply can therefore stay queued on the connection; a reused client reading it with a colliding timestamp id once returned a different request's session payload as the answer. Check: `test_buffered_live_mark_answers_after_half_close`.
- `REQ-RPC-018`: A long-running write request (`recall.index`, `recall.daemon_run`) owns no deadline of its own, but a write whose remainder reconciliation owns must end when the client that asked for it is gone. The connection loop is parked inside the handler while it runs, so nothing else on that connection observes EOF; the daemon must therefore watch for peer departure and shutdown alongside the handler and cancel it on either. The departure answers nobody — there is no frame to send and no error to report — so the cancelled run records its own outcome in runtime state rather than leaving an attempt that never ended. No work is lost by the cancellation, because indexing commits per session and reconciliation owns whatever the cancelled run had not reached, and no executor thread is abandoned, because a cancelled shared-connection await still drains under `REQ-RESIL-021`. Work watch mode cannot resume is exempt and runs to completion for nobody, logged at INFO when it starts and recorded on completion: `--recreate` (a cancellation after its reset leaves an emptied database with no run recorded), `--full` (a cancellation mid-inventory leaves batches it never captured un-observed) and `--recompute-context`. A request that keeps its client must not lose it to silence either: one source may be served for longer than the client's idle timeout, so the pass emits a keepalive frame for the source in flight. Rationale: an abandoned `recall index` held its index turn indefinitely, and every later index request queued behind it while the operator saw only a client-side idle timeout.
- `REQ-RPC-019`: A process recall starts of itself (the auto-fork of `REQ-RPC-005` and `recall daemon start --background`) must run the build that is running: `sys.argv[0]` when it is a `recall` executable, otherwise the `recall` beside `sys.executable`, and the first `recall` on `PATH` only when neither exists. The command and which of the three it came from are logged and written to `{data_dir}/logs/daemon.log` before the process starts. `recall daemon install` and drift detection (`REQ-DAEMON-035`) keep resolving `recall` on `PATH`; they describe the install an operator reaches, not the running build. Rationale: a development build run by absolute path started the stable install's daemon on its data dir, so another version opened that database, and a stray started this way once held the production daemon's lock while systemd's restarts failed.
- `REQ-RPC-020`: The daemon serializes vector/hybrid database scans (including source/session-filtered scans), background/requested enrichment snapshots and commits, full-corpus context-recompute target capture, and startup sidecar reconciliation through one memory permit. Writer and scan capacity are granted together for enrichment and recompute capture, with no partial reservation while waiting; runnable claims retain FIFO order, so a checkpoint or unrelated writer cannot reserve scan capacity through a queued enrichment turn, and a queued scan cannot reserve the writer. Fresh status pending-count scans have one dedicated slot independent of enrichment: one fresh coherent eligible/held/measured-at statement may overlap the admitted heavy operation, including a busy enrichment writer. Read-worker/cursor ownership follows scan admission; status never waits on the writer or primary scan permit. Detached model generation holds neither permit. After a background cycle that commits rows and leaves an eligible session outside cooldown, vector/hybrid searches yield until background enrichment becomes idle or 5 seconds elapse (one normal writer turn), then join scan admission, leaving useful budget for the scan. A background cycle that commits rows and leaves none sets the enrichment-idle signal in the same step, releasing searches already waiting; deferral, no progress, errors, disabled enrichment, index-request yield and loop exit also release that preference. Waiting searches retain the existing 30-second ordinary-read deadline, including model preparation, preference wait and scanning: expiry cancels the waiter and returns the existing JSON-RPC `INTERNAL_ERROR` (`recall.search timed out after 30 seconds`, with the phase attribution in REQ-RPC-023); a cancelled active scan retains admission until its cursor closes. Keyword searches, scalar statistics and raw writes do not wait for either scan admission or background preference. Legacy DuckDB FTS rebuilds (`_init_fts`, including `_repair_keyword_batch`) remain outside this permit under the writer lock and retain REQ-RESIL-005 temporary settings and OOM backoff; concurrent rebuild/vector memory use is unqualified. `_enrich_indexed_session.capture` is excluded because it selects targets for one session rather than the full corpus. Status keeps the responsive-read floor in BRIEF. Reader collisions must not trigger enrichment OOM backoff; genuine capacity/model errors retain their retry policy. Checks: `test_recompute_capture_waits_for_vector_scan`, `test_memory_admission_search_waits_for_enrichment_and_returns`, `test_memory_admission_serializes_scans_and_prevents_collision_backoff`, `test_memory_admission_retains_permit_until_cancelled_scan_closes`, `test_memory_admission_wait_uses_read_deadline_and_removes_cancelled_waiter`, `test_memory_admission_search_waits_for_startup_sidecar_scan`, `test_memory_admission_search_resumes_when_background_drain_becomes_idle`, `test_memory_admission_search_yield_expires_without_failing`, `test_status_reads_while_enrichment_waits_on_unrelated_writer`, `test_status_reads_fresh_counts_during_long_enrichment_writer`, `test_vector_and_hybrid_finish_during_checkpoint_with_enrichment_waiting`, `test_drain_ending_batch_releases_preference`, `test_search_waiting_when_the_drain_ends_is_released_at_once`, `test_still_draining_backlog_keeps_bounded_preference`.
- `REQ-RPC-021`: Source/session/tool-filtered SQLite keyword search applies current DuckDB membership before top-k, preserving corpus-wide BM25 scores and score/id tie ordering, including matches beyond any global-hit prefix. Each filtered message/tool leg chooses its ranking strategy from estimated eligible membership: filters at or below 10% of corpus rows stream candidate identities in batches of at most 500 into a connection-local temporary table for one membership-filtered ranking pass; broader filters page corpus-ranked hits until top-k or exhaustion, without transferring all eligible identities or imposing a global-hit cap. Stored session message/tool counts estimate source/session selectivity; tool-name filters count narrow current metadata. Estimates affect strategy only, never result membership or scores. The ordinary-read 30-second deadline remains in force: cancellation reaches SQLite VM work and candidate transfer as well as the owned DuckDB cursor, retaining read admission/lifecycle ownership until cleanup. Lock waits that cannot run SQLite VM callbacks retain the existing five-second busy-timeout bound. Checks: `test_filtered_git_top_k_includes_current_hits_beyond_global_prefix`, `test_filtered_bm25_uses_global_statistics`, `test_filtered_paging_and_candidate_ranking_agree`, `test_cancelled_sqlite_read_releases_ownership_without_interrupting_other_reads`.
- `REQ-RPC-022` **[high-risk public RPC contract]**: A vector/hybrid attempt that observes background enrichment non-idle emits `search_progress` notifications with JSON-RPC `id: null`. Waiting params are `{request_id, attempt, state: "waiting", waiting_for: "embedding_drain", elapsed_ms, preference_limit_ms: 5000}`; normal release params are `{request_id, attempt, state: "released", waiting_for: null, elapsed_ms, wait_ms, reason: "drain_idle"|"preference_elapsed"}`. The request ID is echoed unchanged; attempt is 1 or 2; elapsed/wait times are monotonic, floored milliseconds. At most four frames per request, no heartbeats or frames after terminal response, no release for a cancelled wait, no notice for idle/keyword/tool-forced keyword/automatic keyword fallback. Each send spends at most 50ms within existing preference/request deadlines, before any scan or writer permit; slow/disconnected consumers cannot renew deadlines or strand ownership. The five-second preference bounds the wait, not total drain or admission. Checks: `test_wait_frames_arrive_before_result_and_release_on_idle`, `test_preference_cap_includes_advisory_backpressure`, `test_idle_keyword_tool_and_auto_fallback_have_no_wait_frames`, `test_retry_frames_are_bounded_and_correlated`, `test_disconnect_during_preference_leaves_no_notifier_or_claim`.
- `REQ-RPC-023` **[high-risk public RPC contract]**: Search deadline expiry retains INTERNAL_ERROR (-32603), CLI runtime error/exit 1, and the message prefix, appending `(phase: <phase>; largest phase: <phase>)`. Error data is `{kind: "search_timeout", phase, largest_phase, deadline_ms: 30000, elapsed_ms, cleanup_ms, phase_ms}`. The closed phase order is `resolve_mode`, `query_embedding`, `enrichment_wait`, `scan_admission`, `read_queue`, `scan`, `recovery`; largest duration ties use this order. Exclusive durations accumulate over both attempts and freeze with phase/elapsed time at expiry before cancellation. Flooring loses at most seven milliseconds. Resolution owns its whole initial read; preparation includes model-slot wait; read_queue includes read-slot/executor/cursor/lifecycle acquisition; scan starts on actual worker cursor receipt and includes teardown; recovery includes shared-connection recovery. Awaited cancellation cleanup is reported separately without query-budget extension. Data contains no query, embedding, transcript or source path. Connection silence errors invent no server phase; advisory frames refresh client silence only. Checks: `test_timeout_names_active_and_largest_phase_and_cleans_up`, `test_timeout_snapshot_survives_cleanup_and_concurrent_request`, `test_timeout_largest_phase_can_differ_from_active_phase`.
- `REQ-RPC-027` **[RISK-HIGH — public admission/failure contract]**: A Unix-domain socket connection attempt that returns EAGAIN or EWOULDBLOCK MUST be classified as temporary admission pressure, distinct from daemon absence and deadline expiry. The client MUST close the failed socket and report busy immediately, before sending a request. It MUST NOT unlink the endpoint, auto-fork, retry admission automatically or enter local status fallback because of that result. This applies to the initial connection and the connection after an otherwise-authorized auto-fork. Busy classification applies only to connect, never send/receive or ownership locks. It asserts no process identity. Expiry before a connect attempt retains the responsive-deadline outcome; an observed admission refusal retains busy. Checks: `test_admission_busy_preserves_endpoint_and_client_can_recover`, `test_expired_budget_precedes_observed_admission_busy`, `test_other_connect_errors_are_not_admission_busy`, `test_eagain_after_connect_is_not_admission_busy`, `test_busy_scheduler_cannot_take_the_offline_branch`, and the author syscall rehearsal. Native macOS saturation remains unqualified until rehearsed there.

- `REQ-RPC-029`: Search callers, including qualification probes, must use a silence budget strictly greater than the five-second enrichment preference plus a one-second scheduling/transport margin (greater than six seconds). Local CLI search and `RpcClient.call` share a 30-second default. Explicit overrides own this rule; the client does not clamp them. A compliant silence budget avoids the deliberate-preference race, but does not guarantee model, admission or scan latency, or delivery from an unscheduled daemon. It never extends the existing absolute server deadline, changes the preference, or adds frames to REQ-RPC-022. Checks: `test_search_default_silence_budget_exceeds_preference_and_margin`, existing `tests/test_services/test_search_progress.py` deadline/frame tests.

- [ ] Real connect EAGAIN with auto-fork enabled/disabled and after an authorized fork closes the attempt, preserves the endpoint and sends nothing; draining admission permits recovery. Missing/stale offline behavior and expired-budget/timeout outcomes stay unchanged (REQ-RPC-027/REQ-CLI-027).


#### Domain Model

```
┌─────────────┐       Unix socket        ┌──────────────────────┐
│   CLI        │  ─── JSON-RPC 2.0 ───▶  │     Daemon           │
│  (client)    │  ◀── responses/notifs ── │                      │
└─────────────┘                           │  ┌────────────────┐  │
                                          │  │ RPC Server     │  │
                                          │  │  (asyncio)     │  │
                                          │  └───────┬────────┘  │
                                          │          │           │
                                          │  ┌───────▼────────┐  │
                                          │  │ Services       │  │
                                          │  │  index, search │  │
                                          │  │  list, show    │  │
                                          │  │  stats, embed  │  │
                                          │  └───────┬────────┘  │
                                          │          │           │
                                          │  ┌───────▼────────┐  │
                                          │  │ DuckDB + MLX   │  │
                                          │  │ (daemon-owned) │  │
                                          │  └────────────────┘  │
                                          │                      │
                                          │  ┌────────────────┐  │
                                          │  │ File Watcher   │  │
                                          │  │ (watchdog)     │  │
                                          │  └────────────────┘  │
                                          └──────────────────────┘
```

**RPC Request lifecycle:**
1. CLI resolves output format, validates flags, confirms destructive ops locally
2. Ordinary eligible CLI checks for `recall.sock` — aggregate reads use SSH-004 with no startup/snapshot; otherwise if missing, applies the service-scope refusal of `REQ-RPC-005`, otherwise auto-forks daemon and waits for socket
3. CLI connects to Unix socket, sends JSON-RPC request
4. Daemon dispatches to service layer, streams progress notifications if applicable
5. Daemon sends final JSON-RPC response (result or error)
6. CLI renders response to stdout (JSON or text) and exits

**Auto-fork sequence:**
1. For ordinary eligible invocations only, CLI detects no socket at `{data_dir}/recall.sock`, or a stale socket that refuses connections. Aggregate reads instead use SSH-004 without auto-start/snapshot. If the installed service targets this data dir, CLI exits 1 with a runtime error naming the data dir and `recall daemon start`, without spawning or changing scheduler state (`REQ-RPC-005`). A reachable daemon is used without this refusal.
2. CLI forks `recall daemon start --background` from the running build's entrypoint (`REQ-RPC-019`; detached, stdio redirected to log files)
3. CLI polls for socket existence with backoff (max ~5 seconds)
4. If socket appears, CLI proceeds with RPC
5. If the started command exits non-zero, or on timeout, CLI exits with an error naming that command and `{data_dir}/logs/daemon.err.log`. A context prerequisite failure reported by that launch uses the same error and carries its actionable diagnostic.

**Daemon lifecycle:**

- `REQ-RECALL-0145-J1`: `recall daemon stop` is durable by default and acts only when the selected data dir is the installed service's (`REQ-DAEMON-080`). On macOS it runs `launchctl bootout gui/<uid>/<label>`, where `<label>` is `it.send.recall.daemon`, or the legacy `xyz.metalrodeo.recall.daemon` while an install made under it has not been migrated (`REQ-DAEMON-076`); on Linux it runs `systemctl --user stop` against the installed recall daemon unit(s). The command then polls boundedly (default 10 seconds) until the scheduler is unloaded/inactive and the PID file no longer points at a live daemon. If the daemon is still alive or the scheduler is still loaded after the timeout, the command reports `stopped=false` with a clear message.
- `REQ-RECALL-0145-J2`: `recall daemon start` starts the installed durable scheduler. On macOS it runs `launchctl bootstrap gui/<uid> <plist>` for the validated path carried by `REQ-DAEMON-083`'s snapshot (including a stopped account-home install after positive GUI-domain reachability and both-label absence); on Linux it runs `systemctl --user start <unit>`. The command polls boundedly (default 10 seconds) until the daemon is responsive or a live PID file is present. If the daemon is already running, the command succeeds and reports the existing PID.
- `REQ-RECALL-0145-J3`: `recall daemon stop --soft` is the data-dir-scoped stop (`REQ-DAEMON-080`). It signals the selected data dir's daemon directly through its PID file and does not unload launchd/systemd, so a keep-alive scheduler may immediately respawn it.
- `REQ-RECALL-0145-J4`: `recall daemon restart` is durable stop followed by durable start. If durable stop fails, restart reports the stop failure and does not attempt start.
- `REQ-RECALL-0145-X2`: Lifecycle command structured output includes `scheduler`, a success boolean (`stopped`, `started`, or both for restart), `pid`, `duration_seconds`, and `message`.

#### Invariants

- The daemon is the single process that opens DuckDB connections (read or write). No CLI process opens any database connection. Read handlers use per-call cursors within their executor threads and close those cursors before returning; the daemon retains ownership of the shared write connection.
- Ordinary eligible commands produce identical output with a prestarted or autostarted daemon. Aggregate local reads never start a daemon (SSH-004).
- JSON-RPC request parameters are a strict superset of CLI `--params` payloads — the same validation applies.
- The socket file exists if and only if the daemon is running and accepting connections.
- Progress notifications are only sent for operations that emit progress to stderr in the current CLI (i.e., `recall.index` with progress enabled).
- The PID file is advisory for RPC readiness, but lifecycle commands also use it to wait for bounded process exit/startup when operating outside RPC.

#### Non-goals

- HTTP/SSE transport (future work for remote MCP).
- Authentication or authorization on the Unix socket (file permissions suffice for single-user).
- Multiplexed batch requests (JSON-RPC batch is not required in the first implementation).
- Hot-reloading embedding models or configuration without restart.
- Daemon clustering or multi-writer multi-host coordination. Multi-host **ingest**
  (`recall index --root` + rsync) is REQ-MULTIHOST-*. Read-only **fleet query
  fan-out** over local RPC and SSH to selected per-host daemons is REQ-FLEET-* — it does not
  cluster writers or share one DuckDB across hosts.
- Backward compatibility with the direct-DB CLI access pattern — this is a hard cutover.

#### Risk Tags

- **[RISK-HIGH] Public API change**: CLI no longer works without a daemon process (mitigated by auto-fork).
- **[RISK-HIGH] Architecture change**: All service calls move behind RPC boundary — serialization bugs, latency regressions.
- **[RISK-MEDIUM] Process lifecycle**: Auto-fork, PID file management, orphan daemon cleanup.

#### Acceptance Criteria

- [ ] `recall search "query"` works identically whether the daemon was pre-started or auto-forked.
- [ ] `recall index --full --yes` streams progress notifications to stderr via JSON-RPC and returns the same summary as before.
- [ ] `recall search "query" --json` with daemon running returns results with no lock contention errors.
- [ ] `recall daemon stop` unloads the launchd/systemd scheduler by default and waits for the daemon to exit.
- [ ] `recall daemon stop --soft` sends SIGTERM and the daemon exits cleanly, removing the socket and PID files.
- [ ] `recall daemon start` loads/starts the installed launchd/systemd scheduler and waits for daemon readiness.
- [ ] `recall daemon restart` performs durable stop followed by durable start and short-circuits if stop fails.
- [ ] `recall daemon status` works without an active RPC connection (reads PID file and scheduler artifacts directly).
- [ ] Two concurrent `recall search` commands return correct results without errors.
- [ ] A concurrent `recall search` during `recall index` does not block or fail.
- [ ] `recall index --recreate` without `--yes` fails at the CLI layer before any RPC is sent.
- [ ] CLI imports follow the RPC-004 boundary: client fleet orchestration may import fleet services, while CLI database access remains prohibited (existing import lint).
- [ ] The daemon exits after 30 minutes idle in on-demand/poll mode.
- [ ] The daemon stays alive indefinitely in watch mode.
- [ ] Auto-forked daemon logs to `{data_dir}/logs/daemon.log`.
- [ ] With another `recall` first on `PATH`, auto-fork and `recall daemon start --background` run the invoked build's entrypoint and `daemon.log` names it (`REQ-RPC-019`).
- [ ] `recall --llms` manifest reflects the RPC methods and their parameter schemas.

### Project Tracking

**Both git root and cwd tracked:**
- `session_state.cwd` - working directory from session
- `session_state.git_repo` - detected git root (if in repo)
- `session_state.git_branch` - branch at session start (if available)

### Schema Management

- `REQ-SCHEMA-001`: `schema.sql` is the single source of truth for table structure. No incremental migrations exist.
- `REQ-SCHEMA-002`: Normal opens of a database newer than this build supports are refused before a canonical read-write open can recover/checkpoint its WAL, or schema migration, index maintenance (including offline probes), storage conversion, compaction, or keyword reconstruction can write it. The `recall` CLI exits 1 without a traceback, names both versions, and recommends upgrading recall or restoring the matched pre-upgrade backup; it names the released 0.46.1 `recall index --recreate --yes` only as prohibited and never recommends `--recreate` for that state. Supported older schemas follow REQ-MIG-*; an unsupported older schema is refused with the same recovery options and prohibition. Checks: `tests/test_cli/test_newer_schema.py` (strict/lenient and existing-only connections, launch/maintenance refusal, database/WAL/sidecar preservation, storage conversion, offline index probes, confirmed recreation and unavailable preflight snapshots).
- `REQ-SCHEMA-003`: No foreign key constraints. Referential integrity is guaranteed by construction (deterministic SHA256 IDs, atomic session writes). JOINs use natural key relationships without enforcement.
- `REQ-SCHEMA-004`: Embedding vectors are stored in dedicated tables (`message_embeddings`, `tool_call_embeddings`) separate from content tables (`message_state`, `tool_calls`).
- `REQ-SCHEMA-005`: Embedding tables can be dropped and recreated independently via `recreate_embedding_tables()` without rebuilding content. Dimension changes use this path.
- `REQ-SCHEMA-006`: `--recreate` backs up the existing database before rebuilding, including when explicitly confirmed against a newer schema. Offline recreation honors persistent pause, retains one consistent snapshot including committed WAL and the sidecar, performs one reset, and returns that original snapshot as `backup_path`; backup failure prevents reset. Checks: `tests/test_cli/test_newer_schema.py`, `tests/test_services/test_reconciliation_requests.py`.

- `REQ-SCHEMA-007` **[high risk: schema migration]**: `sessions` carries the subagent lineage (parser SPEC `REQ-PARSE-046`) in four nullable columns: `root_source_session_id`, `agent_id`, `agent_type` and `agent_description`, all NULL for a root session. The columns live on the identity row so that session deletion and move adoption (`REQ-INDEX-027`) carry them without a second table. The root's recall id is never stored: readers resolve it as the root session (no `root_source_session_id`) with the same `source`, host and `source_session_id = root_source_session_id`, the smallest recall id when several qualify, so the link holds when the root is indexed later, moves, or is absent. Each content transaction publishes the parsed lineage with the catalog binding, writing only columns whose values differ. Migration `0044_session_lineage` adds the columns and, in the same observed transaction as its schema version and audit, backfills Claude Code rows whose `source_path` ends in `/<sid>/subagents/agent-<id>.jsonl` with that `sid` and `id`; type and description arrive when each subagent re-indexes for its newly declared meta sidecar. No transcript is reparsed by the migration. A schema-43 binary refuses the upgraded database as too new, so a downgrade restores a schema-43 copy made before the upgrade with the matching old install. A read-only open of a database not yet upgraded reads every session as a root (lineage null, `subagent_count` 0) rather than failing. Codex lineage is set by the next full parse of each rollout: the upgrade links Claude Code history only (maintainer decision, 2026-11-26), because unchanged sources are never re-queued for a parser change (`REQ-INDEX-002`) and no stored field tells a Codex fork from a root; an operator links Codex history with `recall index --full --source codex`, pinning `--context template` on an LLM context host. Checks: `tests/test_db/test_migration_0044.py`, `tests/test_services/test_session_lineage.py`.

### Migration Policy

The original policy (REQ-SCHEMA-001/002) required `--recreate` for any schema version mismatch because `schema.sql` was the sole source of truth and no incremental path existed. The addition of new agent sources (Grok) exposed that tight `CHECK` constraints on open enums (`sessions.source`, `message_state.role`) forced costly rebuilds on large histories just to add support for one more agent. DuckDB 1.x does not support `ALTER TABLE ... DROP CONSTRAINT` for CHECKs, making table-recreate the only reliable relaxation mechanism.

A limited automatic migration framework was introduced for cheap, safe, idempotent upgrades on small tables (and bounded read-only backfill scans into additive summary tables such as `session_pending_embeds`, `REQ-MIG-013`). `schema.sql` remains the source of truth for base structure; migrations handle deltas (constraint relaxation, additive tables/columns) and are recorded in a new `schema_migrations` table. `schema_version` (MAX) continues as the logical gate. Migrations run automatically inside `ensure_schema` / `ensure_schema_lenient` (and thus on every `index`, `list`, `search`, `show`, `stats`, `daemon` start, `compact`, etc.). Very old versions (<13) are refused with the recovery options of `REQ-SCHEMA-002` because structural changes between schema.sql revisions may not be replayable; they are never sent to the released 0.46.1 `--recreate`.

- `REQ-MIG-001`: Migrations are automatic (no separate `recall db migrate` command), idempotent, and safe on production-sized databases. Only `sessions` and `message_state` (small even on large histories) may use the "CREATE new table + INSERT SELECT + DROP + RENAME" pattern to relax CHECK constraints or scope pathname uniqueness to its source. Other tables must use additive or metadata-only changes, except that lossless in-place widening of token-counter columns to `BIGINT` is permitted on `session_state`, `usage_events`, and `runtime_state` when dependent indexes are captured and dropped in a compensatable committed phase, the type changes, index recreation, and version advancement occur in one transaction, and any failure restores the original indexes and leaves the schema version unchanged. A migration MAY additionally mutate row *data* (as opposed to schema shape) only when it records a pre-image first per REQ-MIG-008 and performs the record and the mutation in one transaction. Migration 0041 is additive metadata with one seeded recovery row; it does not reparse, delete canonical data, change uniqueness, bump INDEX_MIGRATION_VERSION or change engine/storage compatibility.
- `REQ-MIG-002`: Python migrations in db/migrations are discovered through the ordered registry and carry their allocated IDs/targets; gaps do not renumber another migration. The runner skips applied migrations, records successful audit and logs through recall.schema. Migration 0041 adds the recovery singleton and logical schema 41 atomically: CREATE, seed, audit and version advancement commit together under an owned transaction capability. Fresh schema creation and confirmed recreation use the same initializer rather than a second DDL definition. DuckDB stays 1.5.5, storage v1.2.0 and INDEX_MIGRATION_VERSION unchanged.
- `REQ-MIG-003`: `schema_migrations (migration_id TEXT PRIMARY KEY, applied_at TIMESTAMP)` is created in `schema.sql` (fresh DBs) and via `CREATE TABLE IF NOT EXISTS` during the first migration run (v13 DBs). The 0014 migration (and future ones) use `INSERT OR IGNORE` for idempotency. Recovery-fence migration audit, singleton seed and logical version commit in the same owned transaction on upgrade, fresh and recreation paths; a missing/broken required check is not a successful migration.
- `REQ-MIG-004`: Strict and lenient opens reject newer schema before pending migration or ordinary mutation. The ordered older-schema runner observes each body before tolerant policy, including nested failures, rollback and close. A failed/incomplete recovery-fence migration cannot arm repair or serve through a missing-column/unarmed fallback. Resolve uncertain commit by a fresh read; logical schema 41 alone cannot stand without its valid singleton. Newer-schema, incomplete-schema and failed-fence diagnostics, and the refusal of a confirmed recreation, name offline `db rebuild-indexes`, confirmed manual compaction or matched restore, and name the released 0.46.1 `recall index --recreate --yes` as prohibited; none recommends it as repair or downgrade. One schema admission (`ensure_schema_on`, shared by every writer, compaction and manual repair) refuses schema 41 whose `daemon_index_repair` singleton is missing or fails validation, without re-seeding it. A migration body that reports failure after a recognized native fatal does not return normally: the runner re-raises the latched fatal.
- `REQ-MIG-005`: The supported automatic span remains schema 13 through current SCHEMA_VERSION through the ordered migration chain, including historical enum, counter and attribution migrations and the allocated additive recovery fence 0041. Unsupported old schemas remain explicit maintenance cases; recreation is a separately confirmed, backed-up destructive reset only when ordinary recovery admission permits it, never a hold bypass or downgrade. Ordinary released-old opens refuse upgraded schema. The old 0.46.1 confirmed reset is an operator-prohibited destructive exception; rollback needs its exact installation plus a qualified matched pre-upgrade set and settled post-backup write ledger.
- `REQ-MIG-006`: Future agent support ("add NewAgentX") requires: (1) parser + `Source` enum value + registry entry, (2) optional migration (only if new CHECK or small-table change needed), (3) bump `SCHEMA_VERSION` if a new target is introduced. No user ever runs `--recreate` for this class of additive/relaxing change.
- `REQ-MIG-007`: Fresh, supported historical upgrades including v13, compaction COPY and confirmed recreation exercise the migration framework. Recovery-fence create/seed/audit/version are atomic on all three creation paths under real process death and observed I/O/fatal/rollback errors before and after effects. Compare acknowledged historical canonical/companion/intent values and audit/version after fresh reopen. Missing fence state cannot authorize legacy unarmed repair, write or service. Preserve existing historical migration assertions and their exact data/pre-image checks.
- `REQ-MIG-008`: A migration that mutates row **data** MUST record the prior value of every row it changes into `schema_migration_undo (migration_id, table_name, row_key, column_name, old_value, recorded_at)` before mutating, in the same transaction as the mutation. The pre-image makes the change reversible by a single `UPDATE ... FROM` without copying the database aside; the reverse statement is documented in the migration's module docstring. Rationale: migrations are already transaction-wrapped, so a *crashed* migration rolls back on its own — the failure mode a pre-image protects against is the migration that **succeeds and writes semantically wrong data**, which is exactly how 0019 backfilled every pre-existing row to the unattributed-host sentinel. A whole-database copy is deliberately **not** the mechanism: recall databases reach 100+ GiB, so a full copy would need that much free space and minutes under the advisory lock to protect a single-column update, and any "copy only if space allows" rule would withhold protection precisely from the largest and most at-risk databases. Whole-database backup stays reserved for migrations that rewrite tables wholesale. Automated *application* of the undo data is out of scope — downgrades remain a non-goal (the recorded pre-image plus the documented statement is the recovery path).
- `REQ-MIG-009`: `schema_migration_undo` is additive audit/recovery state. It is created in `schema.sql` for fresh DBs and via `CREATE TABLE IF NOT EXISTS` by the first data-mutating migration, is part of the schema shape at its introducing version regardless of whether that host recorded any rows, and is never read by query paths. Its size is bounded by the rows each migration actually touches.
- `REQ-MIG-010`: Schema version 30 removes `idx_source_files_pending` and `source_files.inventory_generation` in one separately reviewable migration. Fresh databases omit both objects. Migration from version 29 preserves every logical row and reconciliation invariant, advances the version only after successful DDL, and is idempotent when replayed. The migration changes schema shape only; it never authorizes deletion of `source_files` rows or companion state.
- `REQ-MIG-011` **[RISK-HIGH — schema]**: Migration 0032 adds nullable `usage_log_cursors.consumed_tail_sha256 TEXT` without changing existing cursor values or event rows; fresh databases carry the same column. The DDL and advancement to version 32 commit atomically and replay idempotently. Checks: `tests/test_db/test_usage_cursor_migration.py` (legacy preservation, replay, failure rollback and fresh/upgraded NULL behavior).

- `REQ-MIG-012` **[RISK-HIGH — schema]**: Migration 0035 scopes session pathname uniqueness to `(source, source_path)` at schema version 35. It copies only session identity rows, preserving all existing IDs and values; catalog bindings, child rows, context, vectors, usage and keyword membership remain unchanged. DDL, version and audit record commit atomically; replay is a no-op. Rollback restores the paired pre-upgrade database and sidecar backup; shared-source paths cannot be represented by the old schema. Checks: `test_source_path_migration.py` (preservation, uniqueness, restart, replay and rollback). Human approved the #151 schema amendment on 2026-10-23.
- `REQ-MIG-013` **[RISK-HIGH — schema]**: Migration `0045_session_pending_embeds` adds the sparse summary table `session_pending_embeds (session_id TEXT PRIMARY KEY, pending_messages BIGINT NOT NULL CHECK (pending_messages >= 0), pending_tool_calls BIGINT NOT NULL CHECK (pending_tool_calls >= 0), CHECK (pending_messages > 0 OR pending_tool_calls > 0))` at schema version 45 and backfills exact per-session pending counts via a bounded hash-partitioned read-only scan of `messages`, `message_embeddings`, `tool_calls`, and `tool_call_embeddings` (amending the invariant below strictly for additive read-only backfill scans; zero existing rows are modified). DDL, backfill, version 45, and audit commit atomically inside one observed lease transaction after verifying schema 44 and the schema-41 recovery fence; replay preserves live rows and is a no-op. `count_pending_split` and `find_pending_embeds` share `_PENDING_TARGETS` over `session_pending_embeds JOIN session_state` (`REQ-ADAPT-022` and `REQ-RPC-025` stand unchanged). Every write path mutating messages, tool calls, or embedding companions maintains `session_pending_embeds` inside its active `TransactionCapability`, reinforced by immediate snapshot-path stale-overcount repair, bounded round-robin bidirectional verification on embed ticks, and offline rebuild in `recall db rebuild-indexes`. A schema-44 (or older) binary refuses the upgraded database as too new (`REQ-SCHEMA-002`); automatic downgrade is unsupported (`index_migration`'s backup runs after schema upgrade and is schema 45), so rollback restores a separately qualified pre-upgrade schema-44 matched backup set with the matching old binary and settles a per-item recovery ledger (`docs/storage.md`, `REQ-MIG-005`). A read-only open of an unupgraded schema <= 44 database degrades fresh pending counts to `null` (`REQ-ADAPT-022`). Checks: `tests/test_db/test_migration_0045.py`, `tests/test_services/test_pending_embeds_durable.py`. Human approved the #450 REQ-MIG-013 schema amendment, one-way schema 45 with matched-backup rollback, and 33 s one-time first-start timing on 2026-12-08 (addendum-5).
- `REQ-MIG-014` **[RISK-HIGH — schema]**: Migration `0046_semantic_repair` adds the sparse table `semantic_repair_queue (kind TEXT NOT NULL CHECK (kind IN ('message', 'tool_call')), target_id TEXT NOT NULL, session_id TEXT NOT NULL, queued_at TIMESTAMP NOT NULL, excluded_reason TEXT, PRIMARY KEY (kind, target_id))` and nullable `runtime_state.semantic_audit_version INTEGER DEFAULT 0` and `runtime_state.semantic_audit_cursor TEXT` at schema version 46; fresh databases carry the version set to `SEMANTIC_AUDIT_VERSION`. DDL, version 46 and the audit record commit atomically after verifying schema 45 and the schema-41 recovery fence; replay is a no-op. No existing row value changes and no embedding table is touched. A schema-45 binary refuses the upgraded database (`REQ-SCHEMA-002`); rollback restores a matched pre-upgrade backup set with the matching binary and settles the per-item recovery ledger (`REQ-MIG-005`, `docs/storage.md`). Checks: `tests/test_db/test_migration_0046.py`.
- `REQ-FTS-SIDECAR-024`: Message keyword text MUST be derived via `recall.core.fts_text` (`derive_fts_text` / `sql_derive_fts`) so empty or Unicode whitespace-only `content` or `thinking` bodies never inherit `context_text` tokens. All write paths (`insert_messages`, `_upsert_messages`, `embed_phase`, `moves`, `refresh_message_fts_columns`) and all SQLite FTS5 sidecar read/bootstrap/reconcile/rebuild paths apply this rule directly; `fts_fields_signature` incorporates `FTS_DERIVATION_VERSION = 2` so existing v41 hosts automatically clean polluted rows in `recall.fts.sqlite` via the batched 10,000-row startup rescope without mutating `recall.duckdb` or bumping DuckDB schema version. Search results also include an additive bounded, two-column Porter-aligned `snippet` field populated by `recall.core.snippets.build_search_snippet` and sanitized/backfilled by the CLI for mixed-version fleet peers.
- `REQ-FTS-SIDECAR-025`: Tool-call keyword text in the SQLite FTS5 sidecar (`tool_calls_fts`, remaining at `SIDECAR_SCHEMA_VERSION = 2` with `FTS_DERIVATION_VERSION = 3`) MUST be derived deterministically via `recall.core.tool_format.derive_tool_call_fts_text`: non-`NULL` `bash_command` values are preserved verbatim (keeping historical fingerprints unchanged), while non-bash tool calls (`bash_command IS NULL`) canonicalize live mappings through the same JSON decode path as persisted DuckDB JSON and index a bounded (`TOOL_FTS_MAX_CHARS = 512`), key-order-independent summary of `tool_input` (subject to `TOOL_INPUT_MAX_PARSE_BYTES = 4 MiB` and decode/recursion resilience, without prepending `tool_name`). When `"bash"` is in `config.fts.fields`, `tool_calls_fts_rowid` maintains 1:1 membership with DuckDB `tool_calls` across bootstrap, live staging, searchable signatures, pending repair, reconciliation, rescoping, and offline canonical rebuild (`verify_candidate`), streaming and consuming wide payloads one byte-bounded (`16 MiB`) chunk at a time without sorting wide JSON in DuckDB (isolating any single pre-existing `> 16 MiB` `bash_command` row in a 1-row batch to preserve historical fingerprints). Startup rescoping records durable `rescope_in_progress` state before mutating pages, unions interrupted kinds with field/version deltas, clears the marker atomically with the new signature, remains recognized as valid metadata by manual keyword repair, and owned poll snapshots refuse incomplete rescopes (`REQ-CONC-009`). Final search results stream `tool_input` only for returned (`<= limit`) non-bash tool calls chunk-by-chunk, retaining only the bounded match-centered `[tool_name] <detail>` snippets (sharing field selection with indexing and applying the display tool-name cap only to the rendered prefix) without widening `SearchResult`'s JSON schema. The legacy DuckDB FTS backend remains bash-only.
- `REQ-RECON-032`: Different sources may independently publish the same canonical pathname. Preparation state, parse futures, request ownership, scheduling exceptions and fresh waits carry source plus canonical path. A known session retains its source through refresh and project filtering; generic events may route to all eligible sources. Live rosters retain both identities, including a not-yet-indexed source beside an indexed source at that path. Checks: `test_shared_source_path.py`, `test_fresh_batch.py`, `test_fresh_reads.py`.

**Invariants (in addition to REQ-SCHEMA-003..006):**
- `schema_version` table and `MAX(version)` gate remain; `schema_migrations` is additive audit trail only, as is `schema_migration_undo` (REQ-MIG-009).
- Migrations never mutate FTS shadow schemas, embedding tables, or large content tables (`messages`, `tool_calls`); the explicitly permitted token-counter widening may touch only the named columns in `session_state`, `usage_events`, and `runtime_state`, and additive summary backfills (`REQ-MIG-013`) may perform bounded read-only scans of `messages`, `tool_calls`, `message_embeddings`, and `tool_call_embeddings` without mutating them.
- Every migration is wrapped such that partial failure leaves the original DB consistent (transaction + ROLLBACK + non-fatal logging); migration 0021 uses one transaction for all three tables after its required compensatable index-drop phase, so a failed type change cannot be recorded as complete and captured indexes are restored.
- `advisory_lock` + daemon connection release discipline (from compaction) continues to protect long-running writers.

**Non-goals:**
- Downgrades or bidirectional migrations.
- Online / zero-downtime migrations while daemon serves traffic.
- SQL-only migration files in 0.12.0 (Python required for introspection + conditional DDL).
- New `[migrations]` config section or CLI surface (`recall db` subcommand); automatic trigger via existing `ensure_*` is sufficient and user-friendly.
- Full replay of all historical schema.sql revisions for very old DBs (recreate remains the policy).

**Risk tags:**
- **[RISK-HIGH] Data mutation on user DBs**: table recreate + DDL under advisory lock; mitigated by backup in `--recreate`, tx/rollback in migs, non-fatal error handling, and exhaustive :memory: + simulated v13 tests.
- **[RISK-HIGH] Token-counter DDL on existing DBs**: migration 0021 drops and recreates dependent indexes around lossless type widening; mitigated by compensatable index handling, one transaction for schema advancement, metadata-derived index recreation, value/type/index assertions, and copied-live-DB verification.
- **[RISK-HIGH] Catalog column removal**: migration 0030 removes an index and column from a production-sized table. Clone rehearsal and specialist review must cover data loss, migration idempotency, compatibility, rollback, and insufficient-disk failure before live application.
- **[RISK-MEDIUM] Daemon stability**: `ensure_schema_lenient` must tolerate migration errors (warnings only) so the RPC socket can still accept recovery commands.
- **[RISK-LOW] Future contributor burden**: migration authoring must be simple (drop `00NN_*.py`, implement `upgrade(conn)` with lazy helpers, keep idempotent); documented in this section.

**Test traceability (added post-TDD):**
- `tests/test_core/test_schema_cutover.py:183` (v13 relax), new framework tests for fresh/v13/v11/idempotency paths, `schema_migrations` table presence, and Grok source acceptance post-mig.

**Migration authoring guide (for future agents):**
1. Add parser + `Source` value + registry (if new agent).
2. If CHECK relaxation or small-table change needed: create `db/migrations/00NN_descriptive.py`.
3. In the module: `from dataclasses import dataclass; ... register(Migration(id="00NN_...", target_version=NN, upgrade=upgrade))`.
4. `def upgrade(conn):` must be idempotent, use `CREATE TABLE IF NOT EXISTS schema_migrations` (or rely on runner), lazy-import `get_schema_version`/`set_schema_version` from `..schema`, perform minimal work, log, and call `set_schema_version` only when the DB structure actually advanced.
5. Bump `SCHEMA_VERSION` in `schema.py`.
6. Add/update tests in `tests/test_core/test_schema_cutover.py` and `tests/test_db/test_migrations.py` (simulate old CHECK table, assert ensure succeeds, data preserved, new values accepted, version bumped, `schema_migrations` row present; for 0021 also assert BIGINT types, values beyond INT32, idempotency, rollback, and index preservation).
7. Update this SPEC (append REQ-MIG-NNN); release notes come from the Conventional Commit message.
8. Verify with isolated `RECALL_DB_PATH` fresh + v13 sim; never drop real user DB.

### Database Maintenance

DuckDB stores updated rows by writing new row groups while preserving prior versions for MVCC, and `CHECKPOINT` does not aggressively repack historical row groups. In a long-running daemon workload that updates `session_state` (and equivalent rows) on every incremental ingest, the file accumulates orphaned blocks — observed in production at ~270× the live working set after several months. Reclamation requires a full rewrite, not a `CHECKPOINT`.

#### Requirements

- `REQ-COMPACT-001`: `recall compact` must rebuild the database into a fresh sibling file containing only live rows, then replace the original with one same-directory atomic `rename`/`os.replace` operation. The live database path must never be absent during replacement. No row data may be lost.
- `REQ-COMPACT-002`: Shared compaction verifies copied table counts and the exact source/destination recovery singleton after fresh reopen. Confirmed manual recovery additionally verifies the independent saved exact canonical/companion/intent streams and actual complete target catalog before installation/release. Failure preserves the held source or its unique retained original set; count equality alone grants no repair release.
- `REQ-COMPACT-003`: With the DuckDB keyword backend, compaction rebuilds only the two known managed keyword namespaces on the candidate, using the configured stemmer, stopwords and fields. Custom objects inside those namespaces hold before replacement; other FTS-named schemas remain canonical and survive. With the SQLite backend, copied native keyword tables remain unchanged. Manual SQLite reconstruction holds before arm if companion schema or metadata contains unsupported data it cannot preserve.
- `REQ-COMPACT-004`: `recall compact` must coordinate with any running daemon before opening or replacing the database. It must use the socket/PID contract from `REQ-RPC-014`, `REQ-RPC-015`, and the RPC daemon invariants to detect and stop scheduler-managed daemons and auto-forked daemons, wait for the socket to disappear and database handles to close, perform the rebuild, and restart the daemon afterward using the original lifecycle unless `--no-restart` is set. If no daemon is running, no daemon coordination is performed. If the restart fails after a successful rebuild, the rebuilt database stays installed and the command reports the CLI restart error with its exit code (`test_compact_reports_restart_failure_after_rebuild`).
- `REQ-COMPACT-004a`: For the purposes of `REQ-COMPACT-004`, "running daemon" means a process whose PID appears in `<data_dir>/recall.pid` AND is alive (verified via `os.kill(pid, 0)` returning success). The presence of `<data_dir>/recall.sock` is a strong corroborating signal but is NOT required — a daemon mid-startup or mid-shutdown may have a live PID with no socket, and compaction must still stop that process before opening the database. PID-reuse risk is bounded because the recall daemon rewrites its own pidfile on start (`REQ-RPC-014`); a stale pidfile pointing at an unrelated process is detectable when subsequent stop/restart calls fail to reach a recall daemon. When in doubt, compaction prefers the safety of stopping a possibly-recall PID over leaving an active writer in the lifecycle window.
- `REQ-COMPACT-005`: `recall compact` must report a bloat ratio (`file_size / live_data_bytes`) before and after the operation, and must support a `--dry-run` mode that reports the current ratio without rebuilding.
- `REQ-COMPACT-006`: Each copy attempt uses unique recorded candidate/backup paths on the database filesystem. The original pathname remains present until one atomic replacement, and no write-ahead log is moved aside before it: every commit DuckDB can replay is folded into each database file by a checkpoint immediately before the rename, so a kill at any rename boundary keeps all acknowledged writes. Preserve a failed attempt's original set, WAL and pinned oracle; another attempt cannot reuse or unlink that backup. Manual recovery checks the bounded working-set capacity before arming, and records its workspace with the instruction. A killed renamed-file window remains running/refused or contains a verifiable installed certificate; neither COPY alone nor a plain shared compact return releases events/refusal.
- `REQ-COMPACT-007`: A `recall.services.compaction.estimate_bloat_ratio(db_path, config)` helper must compute live-data bytes as the compacted footprint the database would collapse to, discounting dead row-versions. For each `main` schema table (excluding FTS shadow schemas, which rebuild fresh) it must scale the bytes of the distinct block IDs referenced by that table's active segments by the table's live/physical row ratio: live rows are `count(*)` (which excludes dead versions); physical row-versions are the minimum across columns of each column's summed data-segment row counts (`VALIDITY` segments excluded so a pristine table does not read as 2x; the minimum discards fixed-size ARRAY columns whose per-element counts inflate the row count). Dead row-versions left by `INSERT OR REPLACE` / `UPDATE` churn stay *referenced* until their entire row group dies, so counting referenced blocks alone reported a ~95%-dead database as ~1.0x (no bloat, so auto-compaction never fired); the live/physical scaling makes the ratio track the true compacted size. A dense table (live == physical) scales by 1.0 and still reads ~1.0x. The helper must apply the resolved DuckDB `memory_limit` to its connection, honoring the `[duckdb] memory_limit` config knob and `RECALL_DUCKDB_MEMORY_LIMIT` env var.
- `REQ-COMPACT-008`: The compaction service uses DuckDB's `COPY FROM DATABASE old TO new` primitive, rather than per-table insert/select loops. The source passes preserving admission and the normal owned logical upgrade before its recovery state is captured. Bootstrap singleton rows and tables are removed from the fresh candidate before full COPY, so source singleton values, catalog objects and non-main canonical schemas are retained. Copied row counts are checked against the attached source before detach, then checked again after checkpoint/close/fresh reopen before replacement. Known native keyword reconstruction follows `REQ-COMPACT-003`; COPY alone grants no repair release.
- `REQ-COMPACT-009`: The recall daemon must support automatic compaction triggered by a bloat-ratio threshold. On a configurable interval (default every 6 hours of daemon uptime, minimum 1 hour), the daemon must first check `compaction.min_bytes` via file `stat` without taking writer or maintenance locks; if the file meets `min_bytes`, it must estimate bloat on a cancellable read cursor without closing the shared DuckDB connection or holding the writer or scan-permit locks. Only if the read-cursor estimate meets `min_bytes` and `bloat_ratio_threshold` may the daemon enter maintenance: release its DuckDB connection, re-verify the bloat ratio on the quiescent post-close file, and if still at or above threshold run `compact()` against itself (acquiring the advisory lock and compact sentinel), then reopen its connection. Only a check that reached a decision (file below `min_bytes`, ratio below threshold, compacted, or found below threshold after closing) starts a new interval. If a check is interrupted, fails or is refused by storage maintenance, it logs one warning that the check did not finish and will be tried again, without predicting a time or mode; the resident daemon keeps it due and retries after 5 minutes, doubling the delay for each further unfinished check in a row up to the interval. A standalone `recall daemon --once` (including each poll service invocation) makes one attempt per run and emits the same warning if the check did not finish (`test_run_cycle_warns_when_compact_check_does_not_finish`, `test_resident_startup_failed_daemon_run_warns_and_retries`). At most one check runs at a time. The sentinel and lock guarantee no other writer / auto-fork can race the rebuild during the window.
- `REQ-COMPACT-010`: A new `[compaction]` config section in `~/.config/recall/config.toml` (and matching env vars `RECALL_COMPACTION_AUTO`, `RECALL_COMPACTION_THRESHOLD`, `RECALL_COMPACTION_INTERVAL_HOURS`) must control the auto-trigger: `auto_trigger` (bool, default `true`), `bloat_ratio_threshold` (float, default `2.0`), `check_interval_hours` (int, default `6`, minimum `1`). When `auto_trigger=false`, the daemon never invokes compaction; users must run `recall compact` manually.
- `REQ-RECALL-0145-H2`: `recall compact` must invoke snapshots GC with the default 7-day threshold after successful database replacement and before reporting completion. It must be silent when nothing is removed and log a concise summary when entries are removed.
- `REQ-RECALL-0145-H3`: Snapshots GC must refuse to touch any path outside `<data_dir>/snapshots/`. A missing snapshots directory is a no-op, not an error.
- `REQ-COMPACT-011` [high risk: maintenance trigger and public ratio value]: The bloat ratio is the bytes in the database's **used** blocks (`used_blocks * block_size` from `pragma_database_size`) divided by `estimate_bloat_ratio`'s live bytes. Free blocks never count toward the auto-compaction trigger or the status notice. This amends the numerator of `REQ-COMPACT-005` and `REQ-COMPACT-007`, the value `REQ-COMPACT-009` compares to its threshold, and the value `REQ-CLI-022` caches. A checkpoint writes every row group a commit touched into fresh blocks and only then frees the old ones, which the next checkpoint reuses. On a freshly compacted file whose busy tables fit in one row group, one ordinary commit followed by a checkpoint therefore took a 315 MB database to 488 MB with no dead rows. The file-size ratio went from 1.12 to 1.73, so every check after a write compacted again (#223). Dead row versions stay in used blocks while any row of their row group survives, so churn bloat is still detected. A row group whose rows have all died becomes free space that later writes reuse; returning it to the filesystem takes an explicit `recall compact --yes`. `BloatStats` carries `file_size`, `used_bytes`, `live_bytes`, `ratio` and `block_size`. `recall compact`'s `before_ratio`/`after_ratio` and `daemon status`'s `bloat_ratio` report this ratio. `before_bytes`/`after_bytes` stay the file size; `before_used_bytes`/`after_used_bytes` (JSON) and the `Before used:`/`After used:` and `Before live:`/`After live:` text lines report the ratio's numerator and denominator, so `ratio == used_bytes / live_bytes` can be read from the output while the file size exceeds it by the free space after a checkpoint. The `min_bytes` floor still gates on file size. Compaction's start and ready log lines print `used_bytes` next to `file_size` and the ratio. The auto-compaction size-floor fast path logs `file_size` and `min_bytes` without scanning storage metadata. Checks: `test_auto_compact_check_does_not_compact_its_own_checkpoint_headroom` and `test_auto_compact_fires_on_dead_row_churn` (`tests/test_services/test_daemon_compaction.py`), and `test_estimate_bloat_ratio_excludes_checkpoint_free_blocks` and `test_estimate_bloat_ratio_detects_insert_or_replace_churn` (`tests/test_services/test_compaction.py`).

#### Non-goals

- Online compaction (rebuild while daemon serves traffic).
- Per-table compaction. The rebuild is whole-database.

#### Risk Tags

- **[RISK-HIGH] Database rewrite**: `recall compact` rewrites and replaces the live DuckDB file, so row-count verification and backup retention are required before any replacement.
- **[RISK-HIGH] Process lifecycle**: Compaction stops and restarts daemon processes, including auto-forked daemons and launchd/systemd-managed daemons, before touching the database file.
- **[RISK-MEDIUM] Operational availability**: CLI requests cannot be served while compaction owns the daemon lifecycle and database replacement window.
- **[RISK-MEDIUM] Auto-trigger surprise**: Auto-trigger (`REQ-COMPACT-009`) means the daemon may take itself down briefly (typically 20-30 seconds per compact) without explicit user invocation. With the default 6-hour check interval and 2.0 ratio threshold, active workstations should see auto-compact fire roughly once per workday; mostly-idle hosts will see it weekly or less. Users who want zero unannounced downtime can set `auto_trigger=false` in `[compaction]` config and run `recall compact --yes` manually.

#### CLI Surface

- `recall compact` is a top-level command (not nested under `daemon`) because it stops the daemon as a precondition.
- Options:
  - `--dry-run`: report current `file_size`, estimated `live_bytes`, and ratio; exit without modifying anything.
  - `--no-restart`: skip restarting the daemon after a successful rebuild. Use when the caller will manage the daemon lifecycle (e.g. shutdown for backup).
  - `--threshold <float>`: skip the rebuild when the bloat ratio is below this value. Default `1.0` (always compact). Useful when wired into a scheduled job: `recall compact --threshold 5`.
  - `--json` / `--format`: standard recall output controls per `REQ-CLI-002`/`REQ-CLI-003`.
- Human output reports (in order): before-size, before-ratio, per-table copy progress on stderr, after-size, after-ratio, elapsed seconds, daemon-restart status.
- JSON payload fields: `before_bytes`, `before_used_bytes`, `before_live_bytes`, `before_ratio`, `after_bytes`, `after_used_bytes`, `after_live_bytes`, `after_ratio`, `elapsed_seconds`, `tables_copied: {<name>: <rows>}`, `daemon_was_running: bool`, `daemon_restarted: bool`, `skipped_reason: string | null`.
- Exit codes: `0` success or no-op below threshold, `1` row-count mismatch (rebuild aborted, original intact), `2` daemon coordination failed (could not stop or restart), `3` atomic replacement failed (original remains live and `.pre-compact` is retained).

#### Algorithm

1. The CLI resolves the existing daemon lifecycle and obtains exclusive pathname/advisory ownership. A repair-context confirmation constructs the separate manual owner; ordinary compaction cannot construct release authority.
2. Ordinary compaction completes the source's owned logical schema admission, captures the exact recovery singleton and storage header, then closes it. The read-only estimator performs no upgrade.
3. The owner creates unique sibling candidate and backup names. The candidate uses the source storage format and configured resource policy.
4. Bootstrap singleton rows and tables are removed before `COPY FROM DATABASE old TO new`. The source is attached read-only and copied table counts are compared before detach.
5. The DuckDB backend rebuilds only its known managed keyword namespaces. The SQLite backend preserves copied native keyword tables. Unsupported custom objects in a namespace that would be replaced hold intact.
6. Checkpoint, close and fresh reopen precede copied-count, non-Roaring encoding and exact recovery-singleton checks. Ordinary compaction never releases events, refusal, repair budget or success flags.
7. The source remains at its live pathname while its unique backup and any WAL are copied and synchronized. Both database files are checkpointed, then one atomic replacement installs the candidate; failed replacement retains that attempt's backup.
8. Successful ordinary replacement runs snapshot GC and removes only its own successful backup. Another attempt cannot reuse or delete a failed predecessor's backup.
9. Manual compaction keeps the source and candidate running through installation. It preserves a matched original set and pinned reference, verifies the freshly installed file against the independent original canonical/companion/intent streams and complete target catalog, then verifies keyword publication and retires that incarnation's acknowledged intents in the final certificate transaction. Matching events retire before refusal last. A failed or uncertain step remains held.
10. The CLI restores only the lifecycle it was authorized to stop, unless `--no-restart` was selected. A failed manual release reports the hold and never restarts ordinary writers as a successful recovery.

#### Acceptance Criteria

- [ ] `recall compact --dry-run` reports the bloat ratio and exits without modifying the database.
- [ ] `recall compact` against a database with `>2×` bloat reduces file size and preserves all per-table row counts.
- [ ] `recall compact --threshold 100` against a fresh database reports `skipped_reason="below_threshold"` and does not write a `.compact` file.
- [ ] Failure to copy any table aborts the operation with the original DB intact, the `.compact` temp file removed, and exit code `1`.
- [ ] FTS-backed `recall search` returns equivalent results before and after compaction on a synthetic bloated fixture.
- [ ] If a scheduler-managed or auto-forked daemon is running before compact, it is stopped, the rebuild succeeds, and the daemon is running again afterward through the same lifecycle (unless `--no-restart`).
- [ ] Successful `recall compact` removes stale entries from `<data_dir>/snapshots/` using the default threshold.

### Daemon Resilience

The watch-mode daemon owns a private long-lived DuckDB connection for write paths and scoped per-request read cursors. Required leases hold its writer/lifecycle realm through materialization and cleanup. When a query on the shared write connection raises mid-transaction, DuckDB marks the transaction aborted; every subsequent statement on that connection returns `TransactionContext Error: Current transaction is aborted (please ROLLBACK)` until either `ROLLBACK` is issued or the connection is closed. A May 2026 incident exposed this: an OOM in `create_fts_indexes` left the connection wedged, after which `recall search` returned the abort error indefinitely and the embed-phase loop spammed the same error on every cycle. The connection was only recovered by `recall daemon restart`.

The same incident exposed two adjacent fragilities: the FTS rebuild path can exhaust the configured DuckDB `memory_limit` (16 GiB ceiling on a 128 GiB host) and crash the connection, and the daemon's `daemon.err.log` had grown to 450 MiB — ~99% of which was `Fetching 11 files: 100%|…` progress bars from `huggingface_hub.snapshot_download` printed on every embed cycle — which both buried the actual failure and would have eventually filled the disk.

This section covers three resilience requirements derived from that incident: (1) the daemon must recover from a wedged shared connection automatically rather than requiring a manual restart, (2) the FTS rebuild path must not be able to OOM the connection in the common case, and (3) daemon log output must not flood from third-party progress bars and must be bounded in size.

An August 2026 disk-full incident exposed the next gap. A DuckDB checkpoint failed on `fsync` with `No space left on device`; the file stayed consistent at the table level but not at the index level (rows present in `session_state` were absent from its ART indexes). Every later `UPDATE session_state … COMMIT` on such a row died with `Failed to delete all rows from index. Only deleted 0 out of 1 rows`, `is_fatal_db_invalidation` fired, the daemon exited cleanly, and launchd `KeepAlive` restarted it — 1,679 identical runs over ~8 hours, `last_failure_message: null` throughout because the invalidated instance rejects every statement, including the one that would have recorded the failure. The repair that worked was a one-second `DROP INDEX` / `CREATE INDEX` of every entry in `duckdb_indexes()` plus `CHECKPOINT`. A second host lost one index outright (`idx_sessions_source` absent from the live file) after its own ENOSPC on a WAL write. `REQ-RESIL-014` through `REQ-RESIL-020` make the daemon remember the failure, attempt that repair itself, refuse to hand the scheduler an identical failure twice, and make the condition visible from `recall daemon status` instead of a 300k-line log.

The same sweep found a second, quieter class: `tuple index out of range` from the usage harvest on one host and 63 times from the embed phase on another, interleaved with `No open result set` and `Connection already closed!` around a restart. All three are the signature of two threads on one `DuckDBPyConnection`: `execute()` stores the result on the connection object, so a `fetchone()` after another thread's `execute()` returns that thread's row (shorter, hence the index error) or nothing (`No open result set`), and a `close()` from a third thread yields the last message. The write lock was supposed to make the shared connection single-user, but a cancelled `await` released it while the executor thread was still mid-statement, and `stop()` closed the handle without taking it at all. `REQ-RESIL-021` through `REQ-RESIL-023` close that gap and make any residual occurrence attributable.

#### Requirements

- `REQ-RESIL-001`: Any code path in `RpcServer` that calls a DuckDB statement on the shared write connection (`self._conn` returned by `_get_conn()`/`_open_conn_unlocked()`) must, on exception, run a recovery step before the connection is reused for the next operation. The recovery step is: (a) attempt `conn.execute("ROLLBACK")` swallowing only `duckdb.TransactionException` arising from "no transaction is active"; if that itself raises any other exception, (b) close the connection (`conn.close()`) and clear `self._conn` so the next `_get_conn()` opens a fresh handle. Recovery must run for failures in `_init_fts`, the watch-mode drain loop's FTS rebuild blocks (`_do_fts_idle`, `_do_fts`), the embed-phase loop (`_embed_loop`), the catch-up scan (`_run_catch_up`), and the indexer write paths invoked by `_handle_index`/`daemon_run`. The recovery must hold `self._conn_lifecycle_gate` write-side when it closes the connection so concurrent readers cannot observe a half-closed handle.
- `REQ-RESIL-002`: The FTS-missing retry in `_handle_search` (`rpc_server.py:709-717`) must treat `TransactionContext Error: Current transaction is aborted` raised by the shared connection as recoverable: it must trigger the same connection-recovery step as `REQ-RESIL-001` before retrying `_init_fts`, so a single past OOM cannot wedge search across all subsequent requests.
- `REQ-RESIL-003`: The embed-phase loop's existing top-level `except Exception` (`rpc_server.py:1374-1376`) must call the connection-recovery step from `REQ-RESIL-001` before the next sleep/retry cycle, so a transient OOM in one cycle does not turn into a permanent embed stall.
- `REQ-RESIL-004`: The connection-recovery step must be unit-testable in isolation: it lives in `RpcServer` as a private method (recommended name `_recover_shared_conn(err)`) callable from any executor thread, takes the originating exception for logging, and emits one `logger.warning` line that includes the originating error class and message plus whether recovery rolled back the txn or reopened the connection.
- `REQ-RESIL-005`: `create_fts_indexes` in `db/queries.py` must, on entry, save the current values of `threads` and `preserve_insertion_order`, then apply DuckDB session settings that bound memory and thread pressure for the rebuild: `SET preserve_insertion_order=false`, and `SET threads = max(2, host_threads/2)` (clamped to `[2, 8]`). After the rebuild completes (successfully or via raised exception), the function must restore the saved values in a `finally` block. Per cycle-13 challenger review, DuckDB's `SET threads` and `SET preserve_insertion_order` are database-wide (not connection-scoped), so leaving them changed would affect the embed phase and concurrent reads on the same database — the save/restore is mandatory, not optional. The daemon's startup `connect()` already sets `memory_limit`, which is sufficient as the upper bound. The settings must be applied before the `UPDATE message_state SET fts_content/fts_thinking = …` and before the `PRAGMA create_fts_index` calls. The function must log at INFO level the values it applied (with the prior values for context) so OOM regressions are diagnosable from the log.
- `REQ-RESIL-006`: `create_fts_indexes` must catch `duckdb.OutOfMemoryException` from the `UPDATE message_state` step or the `PRAGMA create_fts_index` step and re-raise it as `recall.db.queries.FtsRebuildOutOfMemoryError` (new exception type, subclass of `RuntimeError`) wrapping the original; the caller in `RpcServer` is responsible for invoking the `REQ-RESIL-001` recovery step. This requirement does not promise that the rebuild itself completes under arbitrary RAM pressure — it promises only that the failure surfaces with a distinguishable type so recovery is unambiguous and so subsequent rebuilds can be retried after recovery clears the wedged connection.
- `REQ-RESIL-007`: The daemon process must disable `huggingface_hub` and `tqdm` progress bars before the first import of `huggingface_hub`, `transformers`, `sentence_transformers`, `tokenizers`, or any embedding-backend module that may transitively import them. The mechanism is: `_start_foreground_server` in `cli/daemon.py` must set `os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")` and `os.environ.setdefault("TQDM_DISABLE", "1")` before any other recall import that loads embedding code. Programmatic disabling (`huggingface_hub.utils.logging.disable_progress_bars()`) is acceptable as a belt-and-suspenders addition but must not replace the env-var path, since some HF code paths read the env var directly at import time.
- `REQ-RESIL-008`: When the daemon writes to `{data_dir}/logs/daemon.log` and `{data_dir}/logs/daemon.err.log` (`REQ-RPC-016`), it must rotate those files so neither grows unbounded. Rotation is implemented in the daemon process — not as a launchd/systemd-side concern — because the existing launchd plist and systemd unit redirect stdout/stderr with simple file paths that don't support rotation. The daemon must, on every startup, check the size of `daemon.log` and `daemon.err.log` and if either exceeds `daemon.log_max_bytes` (config, default 50 MiB), perform an atomic rotate-and-reopen: (1) `os.replace(path, path + ".1")` — overwrites any prior `.1` — (2) open a fresh file at the original path, (3) flush `sys.stdout` / `sys.stderr` and use `os.dup2(new_fd, 1)` for `daemon.log` and `os.dup2(new_fd, 2)` for `daemon.err.log` so subsequent writes from the running daemon process land in the new file (not the renamed `.1` inode that the inherited launchd/systemd fd still points at). Retention is one rotated generation per stream (current + `.1`). Any failure of the `os.dup2` step must fall back to leaving the inherited fd as-is and emit a `logger.warning` so a partial rotation does not silently swallow subsequent log output. Rotation runs exactly once per `_start_foreground_server` invocation (`INV-RESIL-002`); mid-process rotation is out of scope.
- `REQ-RESIL-009`: A new `[daemon]` config field `log_max_bytes` (int, default `52428800` == 50 MiB) and matching env var `RECALL_DAEMON_LOG_MAX_BYTES` must be added. The field must be loaded via the existing `AppConfig.load()` path in `core/config.py`. Setting `log_max_bytes = 0` disables rotation.
- `REQ-RESIL-025`: The daemon process must configure logging once, at startup, before it can emit a record. `_start_foreground_server` in `cli/daemon.py` installs a stderr handler on the root logger whose format carries a timestamp, level, and logger name (`%(asctime)s %(levelname)s %(name)s: %(message)s`, `datefmt` `%Y-%m-%dT%H:%M:%S%z` — local wall-clock time with an explicit UTC offset), and sets the `recall` logger to the daemon's own level. That level is a new `[daemon]` config field `log_level` (string, default `info`, one of `debug|info|warning|error|critical`) with matching env var `RECALL_DAEMON_LOG_LEVEL`, loaded through `AppConfig.load()` and rejected at load time when it names no known level; `recall daemon -v` overrides it with `debug`. Only `recall` loggers are re-levelled, so third-party loggers keep their default effective level while still emitting through the timestamped handler. No RPC parameter may change the daemon's handlers or level: the `verbose` parameter of `recall.daemon_run` and `recall.index` is accepted and ignored by the server, and the library entry points in `services/indexer.py` bootstrap logging only when the root logger has no handlers (a bare script or test), never inside the daemon. Without this the daemon ran on Python's lastResort handler — bare `WARNING`+ text, no timestamp — until whichever client request first reached `logging.basicConfig` fixed the level for the rest of the process lifetime, so the `REQ-ADAPT-016` skip warning and the `embed check` / `embed skipped` / `embed batch` INFO lines were unobservable on a production host.
- `REQ-RESIL-010`: After `duckdb.OutOfMemoryException`, `FtsRebuildOutOfMemoryError`, or any DuckDB error whose message starts with `Out of Memory Error`, `RpcServer._recover_shared_conn` must close and clear the shared connection instead of reusing it, because DuckDB can retain pinned buffer-manager memory after OOM and reusing the handle propagates OOM failures to subsequent RPC queries.
- `REQ-RESIL-011`: A fatal DuckDB invalidation on any owned database surface terminates that application realm and rejects new work. Observe the originating exception graph before error-response translation, rollback or cleanup; keep its original operation/type/message. Send the client outcome where possible and set shutdown even if publication or logging fails. An ordinary exception remains nonterminal unless its graph contains a fatal. Reconnecting within the invalidated native process is not recovery.

- `REQ-RESIL-012`: The fatal rule covers every owned shared, read, private and preparation unit: usage harvest, discovery/catch-up, watch, raw commit, embed/model/parser fallback, sidecar publication, migrations, copy/compaction and cleanup. Inner fail-soft handlers must observe first; synchronous callers preserve the original terminal cause, resident work stops and cancellation cannot replace the first selected fatal. Required leases/observers and owned queues establish the supported submission boundary. Arbitrary trusted Python callbacks and raw borrowed handles are not a universal non-escape proof.
- `REQ-RESIL-013`: An invalidated owner cannot roll back/reopen and claim in-process recovery. Reject ordinary admissions, drain owned jobs/cursors and close through cleanup authority. A failed completion separately requires one fresh read of the uncertain durable outcome after the poisoned parent closes; it never retries the completion or invents a transaction identity from a timestamp. Durable recovery needs the explicit fenced protocol and a live capability.
- `REQ-RESIL-014`: Owned database work observes exception objects and their cause/context/group children before wrapping, fail-soft policy, cancellation translation, rollback or close. The first actionable fatal and its operation remain immutable. Best-effort external publication uses a stable version-2 event UUID, typed site/class/signature, bounded 500-character message and UTC timestamp. The primary `daemon-failure.json` never overwrites an unresolved primary; later fatal or disk-verification instructions use `fatal-events/`. File, link/replace and directory synchronization precede acknowledgement. The spool is bounded at 64 queued files or 1 MiB, with equality full; a malformed, unreadable, conflicting or full namespace holds before database mutation. Committed schema 41 authorizes this protocol; legacy records import with stable identity only after that fence. Folding records diagnostic history and a bounded identity/content/disposition ledger atomically, without retiring an unfinished instruction. Repeated identity/content folds once; timestamps alone identify neither events nor transactions. Fatal history remains dated after repair. Publication, import and refusal writes under EIO/ENOSPC are best effort: a later event may be absent, and logs or exits do not prove persistence.
- `REQ-RESIL-015`: Startup admits the complete retained state before ordinary schema, raw, sidecar or metadata writes. An actionable index instruction selects repair before an optional probe. Under exclusive writer/lifecycle ownership, capture an independent forced-sequential exact oracle and complete secondary-target DDL, publish it durably, commit required, then commit running with an incremented counter and spent budget before DROP/CREATE. Rebuild all saved nonconstraint targets, including catalog-only targets hidden by an interruption and absent schema indexes. Drain and close native parents/cursors, fresh-reopen with the same process capability, and verify actual catalog targets, byte-exact canonical/companion/intent multisets and truthful probe outcomes before verified diagnostics. Matching events retire only after that commit. Startup never clears refusal. Probe precedes sidecar reconciliation; RPC/keyword readiness requires actual acknowledged keyword publication and exact pending retirement. A socket binding alone, failed repair or incomplete postcheck cannot permit service. Keep the originating failure, full manifest and oracle through every failure.
- `REQ-RESIL-016`: The fenced `daemon_index_repair` singleton carries idle|required|running|verified|refused, the bounded attempt counter, immutable trigger/instruction, complete target manifest, oracle reference/hash, success flags, event ledger and optional manual publication certificate. There is one automatic attempt before a qualified successful run. Only the live owner that committed an arm may execute it; another process seeing running refuses with exit 3 without repair or service. Required can arm only with its complete matching reference and usable budget. Verified/spent plus a new repairable index or positive-probe instruction spools/folds all instructions and commits refused/spent with both flags false, retaining old trigger/oracle/history/events; R is best effort and the exit is 3. Uncertain commits resolve by fresh read, never guessed replay. Missing/unreadable/inconsistent/exhausted state holds; no missing-column unarmed fallback or recreation advice exists. A failure diagnostic names offline `db rebuild-indexes`, separately confirmed manual compaction or matched restore. Full-spool recovery requires capacity correction then qualified matched restore. A release never follows from phase or timestamp alone. While the owner repairs it has bound no socket and written no pid file, so it publishes `<data_dir>/repair-progress.json` (non-authoritative, mode 0600, at most 16 KiB, strict schema 1: owner pid, attempt, trigger, phase, timestamps, table progress; no text). One publisher thread writes it every 2 seconds and on a phase change, through a temporary name and an atomic replace, from the first moment an automatic repair is admitted until the repair verifies; repair code only updates memory and a write failure never fails the repair. Ending the repair stops and joins the thread before unlinking the file and its temporary name; a refusal writes its marker first, with the last progress as a second line, and the file second; the next daemon removes whatever a dead owner left, and an offline writer (`db rebuild-indexes`, compaction, a write lease, a keyword rebuild, `supersede-moved`, a migration rollback) renames it aside while it holds the gate, so status shows only the busy gate, then deletes it when its work completes and renames it back when it raises, so a refused, locked-out or failed offline command leaves the record and its next-start remedy; a writer killed meanwhile leaves `repair-progress.json.parked`, which a free-gate status still reads as the record, a busy-gate status never reads, and the next owner removes. A reader decides liveness from the database ownership gate, never from the recorded pid: while the gate is held and a fresh (10 s) record is readable, local `daemon status` carries `recovery.state = running` (`stalled` when the record is older), leaves `daemon_pid` null and appends the repair to `runtime_unavailable_reason`; a missing, unreadable or invalid record changes nothing. While the gate is free and no refusal marker exists, a record names what the durable phase says the next start does: `idle` recaptures, `required` resumes from the saved reference, `running` refuses and names offline `recall db rebuild-indexes`; a `verified` or `refused` phase marks the record `stale`. A refusal marker always wins over the record. While a live owner repairs, data commands, `live mark`, auto-fork, `daemon start` and the restart helper that `compact` shares refuse with the repair's phase and progress instead of starting a second daemon, with exit codes unchanged. `daemon stop` (also `--soft`) and `daemon restart` likewise refuse with that text and exit 1, report `stopped` false, never say the daemon is already stopped and signal no process: the repair owner is not theirs to end, and they leave the decision to the operator. Checks: `test_repair_progress.py`, `test_repair_progress_daemon.py`, `test_repair_status.py`.
- `REQ-RESIL-017`: Offline `recall db rebuild-indexes` owns the complete file realm and advisory lock; an active daemon still produces the stop-daemon diagnostic and the command never stops/restarts it. Explicit MANUAL selection precedes manual_arm; required/running reuses the unfinished saved oracle and full target manifest. Missing or damaged saved material needs an externally supplied hash/identity-matching pre-attempt oracle through `--oracle`, or matched restore; current damaged content cannot be recaptured as that reference. Arm commits running/spent before DDL/copy. Fresh exact content/target checks precede complete keyword reconstruction and membership verification. A final transaction retires only the actual incarnation's captured pending rowids, records a matching post-publication certificate and verified history, and sets both success flags true atomically. Duplicate intents retain exact multiplicity until that acknowledgement. Native FTS runs only inside a verified database candidate; installation preserves the running source/original until atomic replacement. Retain fatal/attempt/oracle history. Remove only matching acknowledged events, then refusal last with directory sync; any unresolved post-arm event prevents release. A verified retry validates its matching certificate, backend/field scope and current keyword generation instead of comparing correctly retired old intents. Confirmed CLI compaction shares this authority; automatic/shared compaction never does. Existing IndexRebuildResult fields and structured command shape remain.
- `REQ-RESIL-018`: `probe_index_divergence(conn, sample=2, budget_seconds=10.0)` stays read-only and derives VARCHAR targets from the native catalog. Recent distinct keys compare eligible equality counts with forced-sequential counts; every mismatch remains positive evidence. Compound samples always count as unverifiable. A remaining sample counts as checked only within the index-scan bound, with recognized actual analyzed JSON index access for that exact key and unambiguous attribution to its intended target. Because engine JSON omits index names, attribution requires a unique eligible catalog path after competing explicit and constraint indexes; expression, unsupported, missing, sequential, unrecognized or ambiguous access remains unverifiable. No query starts after the existing budget. Preserve IndexDivergenceReport and DivergedKey fields, RPC/status/local CLI surfaces and exit 1 on positive divergence. `complete` describes traversal within the budget, not index coverage; `samples_unverifiable` reports that coverage. Zero divergence and exit 0 are not whole-file health certificates. Unsampled, compound, expression, non-VARCHAR, constraint and file corruption remain outside this probe's integrity guarantee.
- `REQ-RESIL-019`: Every observed ENOSPC graph, fatal or ordinary, produces a separate best-effort disk-verification instruction before local recovery/fail-soft policy, without fabricating a fatal for a nonfatal disk error or positive probe. While admitted, fold needs_index_verification into runtime history. Startup probes before sidecar work; a positive mismatch can select the single durable repair. Retain the verification flag for incomplete traversal or unverifiable coverage. Clearing bookkeeping after completed negative supported coverage never certifies unsampled or whole-file health. EIO/ENOSPC can prevent any event or refusal write; retained bytes alone guide the next start.
- `REQ-RESIL-020`: The owner fatal funnel publishes the first selected fatal before downstream wrapping/cleanup and makes shutdown/admission terminal even if publication or logging raises. Independent later close/rollback/cursor failures remain secondary instructions; they never replace the first fatal. Required leases/observers cover shared writes, read cursors, private opens, migrations, storage/compaction, sidecar work, preparation/model/parser fallbacks and owning standalone flows before their policies. Canonical completion is one-execution only: no retry after a failed or uncertain commit. A poisoned parent drains/closes before one fresh diagnosis; no new write/completion is admitted until its outcome is resolved. Publication remains best effort, not a promise that every fatal leaves a durable file.
- `REQ-RESIL-021`: The connection owner keeps native handles private. Every write job holds its required lease, writer lock and lifecycle access through statement execution, materialization and cleanup. Cancellation marks the run cancelled but drains its shielded executor work before releasing the writer lock. Stop rejects new work, drains owned queues/readers/writers/executors and closes only under exclusive lifecycle ownership; independent cleanup failures are retained. Read cursors own their lifecycle access through close and observe errors before fallback/translation. Fresh recovery reopens require the same owner generation and ephemeral arm/rebuilt capability; a durable phase alone is insufficient. Neither a raw getter nor a guessed file path can create application write authority.
- `REQ-RESIL-022`: `run_embed_cycle` accepts `should_stop: Callable[[], bool]` and polls it before each session; when it returns true the cycle stops at that session boundary, writes the embeddings it has already produced, and returns as usual. The RPC embed loop passes `self._shutdown_event.is_set`. With `REQ-RESIL-021` a shutdown must wait for in-flight work, so this bounds that wait to one session (one model call) instead of one 50-session batch — the interpreter joins executor threads at exit regardless, so an unbounded cycle would have stalled the process, not just `stop()`.
- `REQ-RESIL-023`: A swallowed failure on a daemon-resident loop is logged with its traceback (`exc_info=True`): the per-session `embed failed for session` error in `run_embed_cycle`, the daemon's `usage harvest failed` warnings, from `RpcServer._harvest_usage_once` (its `duckdb.Error` arm) and `RpcServer._fail_soft_usage_harvest` (every other failure of a watch-tick or `recall index` harvest), and the index run's `usage harvest failed after index run` in `index_sessions` (worded to name its site, since the three loops otherwise log the same text). `str(err)` alone (`tuple index out of range`) left the failing statement unknowable on two fleet hosts; a loop that keeps going after an error owes the reader the line it failed on.
- `REQ-RESIL-024`: A refused startup exits 3 and writes daemon-refused best effort. Systemd watch uses RestartPreventExitStatus=3 with Restart=always, independently of that file. Current launchd watch uses KeepAlive.PathState for refusal absence and RunAtLoad=true; if R cannot persist, it can repeatedly relaunch refused starts, as can an older unconditional KeepAlive. Each durable running/refused start still refuses without repair or service; CPU/log growth and storage/policy correction remain operator concerns. Poll/cron may invoke refused once-mode starts on schedule. Normal startup and shared/automatic compaction never clear R. Only verified explicit manual release or a qualified matched restore ends the hold. Status exposes startup_refusal with no daemon PID and false RPC/keyword readiness; text prints Startup refused and structured status warns on stderr. The released 0.46.1 confirmed reset bypasses its ordinary schema fence and must never run against an upgraded original. Rollback requires the old installation plus the matched pre-upgrade complete set, retained failed upgraded set and settled per-item post-backup write ledger; binary-only downgrade, deleting events and lowering schema are unsupported.
- `REQ-RESIL-026`: A `runtime_state` failure stamp always carries a reason. `record_run_failure` normalizes a blank or whitespace-only message to `unknown failure during the <run kind> run`, so `last_failure_at` is never set beside an empty `last_failure_message`. The RPC error types (`RpcError`, `RpcCallError`, `RpcConnectionError`) each define `__str__` as their `message`, so every caller that logs or records `str(err)` reports the reason. Their `BaseException` traceback, cause and context remain mutable through owned context managers; frozen exception dataclasses previously obscured the originating error.
- `REQ-RESIL-027`: A daemon read never continues past a DuckDB execution failure. DuckDB aborts an open transaction when a statement fails while executing (out of memory, conversion, `error()`), every later statement then fails with `Current transaction is aborted`, and `COMMIT` silently discards it; binding failures (`CatalogException`, `BinderException`) leave it usable. Read helpers that degrade on an older schema catch exactly those binding failures (`SCHEMA_MISMATCH_ERRORS` in `recall.db.read_snapshot`); any other DuckDB error propagates, so the failed read reports its own error once (an out-of-memory failure also logs the actionable memory hint naming the RPC method) and the next read, on its own cursor, is unaffected. Multi-statement reads run through `read_snapshot`, which rolls back on any exception and raises `AbortedReadSnapshotError` instead of committing when a read returned from inside an aborted transaction. No read retries or raises the memory limit on failure. Checks: `tests/test_services/test_read_snapshot_failure.py`.
- `REQ-RESIL-028`: Each JSONL record written to `<data_dir>/diagnostics.jsonl` (including its trailing newline) must not exceed **64 KiB (65,536 bytes)**, held by construction through fixed collection and escape-free printable-ASCII string bounds in `core/telemetry.py` and `services/diagnostics.py` (`SPANS_MAX = 32`, `ACTIVE_SPANS_MAX = 128`, `SLOWEST_SPANS_PER_STAGE = 2`, `LABEL_CHARS_MAX = 64`, `BACKEND_NAME_CHARS_MAX = 64`, `BACKEND_MODEL_CHARS_MAX = 128`) and by storing per-occurrence `cpu_spans` outside `diagnostics.jsonl` in its own bounded rotating sidecar `<data_dir>/diagnostics-cpu.jsonl` (5 MiB x 3 backups, keyed by `(pid, started_at, monotonic)`, written before the main line so sidecar write failures fail closed). When an interval records more than `CPU_SPANS_MAX = 1024` spans with `process_cpu_seconds`, the recorder suppresses `cpu_spans` for that interval, accounts for every unemitted span in `dropped_cpu_spans`, and writes nothing to `diagnostics-cpu.jsonl`; the next interval resets overflow so quiet windows retain every occurrence with zero drops or double-counting. Checks: `tests/test_services/test_diagnostics.py` (`test_worst_case_diagnostics_record_stays_within_byte_ceiling`, `test_cpu_spans_suppresses_overflow_interval_and_recovers_next_interval`, `test_cpu_spans_sidecar_round_trips_through_bench_reader`), `tests/test_scripts/test_bench_idle.py`.
- `REQ-INDEX-020`: A session rewrite triggered by an identity change runs inside a single transaction and is undone by `ROLLBACK`. It must not hand-roll compensation by deleting the session and re-inserting saved rows: that re-insert enumerates `session_state` columns explicitly and so silently drops any column added later (`sidecar_mtime` was being lost), and the compensating delete issues a second delete against an index the failed attempt already disturbed -- a fault DuckDB answers by invalidating the whole instance for the life of the process.
- `REQ-INDEX-021`: A full re-parse (`index --full`) must carry stored `llm-*` context forward onto the messages it re-parses, and summarize only the messages that have none. Message ids are deterministic (`make_message_id(session_id, idx)`) and transcripts are append-only, so a stored summary is still valid for an unchanged message. Without this, `--full` is not a re-parse but a re-summarization: on an `llm-local` host that measured ~0.76 messages/s against ~3.1M messages, roughly 47 days. Worse, the obvious way to avoid that cost destroyed data — parsed messages arrive with empty `context_text`, so resolving them under `off` wrote `''` over every stored summary and reported success. Re-summarization stays reachable through `--recompute-context` (with `--only-mode` / `--since`), which is the surface built for it; re-reading a file and re-running a model are separate acts. Template context is excluded from reuse deliberately: it is derived from session metadata, free to rebuild, and must refresh when that metadata changes. An index run must report `context_reused` alongside `context_messages`, so a run about to spend days summarizing says so.
- `REQ-INDEX-022`: `index` must accept `--since` and `--project` to scope which transcripts a run considers, so a `--full` backfill can be taken in chunks instead of one all-or-nothing pass. A parser change only reaches already-indexed sessions through `--full`, and on a large corpus that is a single 73-157 minute run; a user who cannot bound it will not run it. `--since` compares the transcript's mtime rather than the session's recorded time, because it is the file being considered for re-parse and using it needs no database, so a never-indexed transcript is scoped the same way as an indexed one. `--project` matches `session_state.git_repo ILIKE '%value%'`, identical to `list --project`, so the flag means one thing across the CLI; because it must resolve through the database, a project scope with no connection is an error rather than a silent no-op — ignoring it would re-parse the whole corpus when the caller asked for one repo. The scopes compose, and both apply to incremental runs as well as `--full`.

#### Invariants

- `INV-RESIL-001`: After `_recover_shared_conn` returns, the private connection owner retains either a parent on which `SELECT 1` succeeds or no parent, so its next admitted access opens fresh. It never retains an aborted transaction for ordinary use.
- `INV-RESIL-002`: The `daemon.log` / `daemon.err.log` rotation step from `REQ-RESIL-008` runs exactly once per `_start_foreground_server` invocation, before the executor or RPC server starts. It does not run periodically during the daemon's lifetime; restart-triggered rotation is sufficient because the daemon is the only writer and the size bound is generous.
- `INV-RESIL-003`: The settings applied by `create_fts_indexes` (`REQ-RESIL-005`) are restored to their prior values before the function returns. (Rationale: DuckDB `SET threads` and `SET preserve_insertion_order` are database-wide, not per-connection, so they would propagate to read cursors and the embed phase. The implementation must save the pre-call values, apply FTS-friendly values, run the rebuild in a `try`, and restore the prior values in a `finally`. Tests assert that on both successful and exception-raising paths, the post-call settings match the pre-call settings.)
- `INV-RESIL-004`: Every reached native error is observed before local policy or cleanup. A fatal graph makes its owning application realm terminal; no fresh write/retry or service admission follows from catching/wrapping it. Failed or uncertain recovery holds rather than listening past it.
- `INV-RESIL-005`: Repair preserves acknowledged canonical/companion rows and duplicate intent multisets byte-exactly under the typed sequential oracle. All complete saved nonconstraint targets exist in the actual fresh catalog, including catalog-only and schema-only targets; synthesized planning targets are not existence proof. Keyword publication changes only its explicitly verified generation; retirement uses current-incarnation acknowledged rowids and cannot replay an old rowid across COPY.
- `INV-RESIL-006`: After a fatal is selected, shutdown and ordinary-admission rejection remain set regardless of marker, refusal, rollback, close or logger failures. Retain the original object/site and independent secondary errors; persisted event absence under storage faults does not reverse terminal admission.
- `INV-RESIL-007`: An event reader observes complete typed records; unresolved primary identity/content is immutable and distinct later instructions remain retained. Before verified event retirement, that identity/content has a matching durable final disposition. Full or uncertain storage holds; it does not authorize deleting events to gain capacity.
- `INV-RESIL-008`: One writer lease owns every shared statement through materialization and cleanup. Cancellation drains its executor before unlocking. Stop drains all owned work and closes native handles only under exclusive lifecycle access. Recovery owns that realm across oracle capture, arm, DDL/copy, close and fresh verification; retired physical rowids never cross a replacement incarnation. A completion capability is bound to owner/generation/scope and consumed once. Qualified retirement, history/counts, event folds and success flags commit in one outer transaction; Partial, Failed and Cancelled cannot release them.

The following ratified transition rules refine REQ-RESIL-014/016/024 and
INV-RESIL-004/005/006/007/008. Their exact wording is part of the approved
recovery contract. Checks: `tests/test_services/test_repair_state.py`,
`test_repair_protocol.py`, `test_repair_full_spool.py`,
`test_manual_repair.py`, `test_manual_repair_process.py` and
`test_repair_event_process.py` in the same directory.

> `HOLD` leaves the durable phase unchanged. `REFUSE` applies only to `verified/spent`, R absent, with a new repairable index or positive-probe instruction. Spool/fold that instruction without arming, then atomically commit `phase=refused`, spent budget and false success flags, retaining the prior trigger/manifest/oracle and every event record. Write R best effort and exit 3. Resolve uncertain commit by fresh read; before that commit, `verified/spent` still admits neither repair nor service. Never fabricate a fatal for a positive probe.

> `manual_arm` is admitted only from `required` or `running` against the current unfinished attempt’s saved or externally supplied matching oracle. Direct `manual_arm` from `verified` or `refused` is `HOLD`; use `MANUAL` first to select the unfinished instruction or capture a fresh settled oracle. Every `manual_rebuild`, `manual_compact`, `manual_arm`, `manual_step`, and `manual_release` outcome in `running/available` is `HOLD`. `manual_release` from `running` requires spent budget and the current manual capability. From `verified`, it is permitted only with marker `none` or `replay` and a valid matching release certificate; `verified/{index,disk,other,probe}` cells are `HOLD`. Any unresolved post-arm event outside the attempt’s acknowledged batch prevents release, keeps or re-establishes R, and prevents either success flag becoming true.

> A spool at either its 64-record or 1 MiB bound derives `marker=invalid` before every other marker classification, even when every individual record is valid. The existing invalid-marker rows therefore apply: no `DIAGNOSE`, `REQUIRE_*`, arm, ordinary compaction, or release is admitted. After correcting storage capacity, the remedy is the matched-restore runbook, including recovery of acknowledged post-backup writes; old confirmed recreation remains forbidden. Do not silently evict records or reinterpret fullness as `disk`, `other`, `index`, `probe`, or `replay`.

> Primary and secondary publication is best-effort under EIO/ENOSPC. Shutdown still occurs and an existing M remains immutable, but a later event for which no full/invalid/R state is durable may be absent from the next process. No claim is made that every later failure was durably spooled or that its loss necessarily produces a refusal. Inject failure before and after temporary-file fsync, exclusive link/rename, and directory sync; fresh-process admission must use only durable evidence, and logs or an exit code must not be treated as persistence.

Qualified completion under REQ-RESIL-016 and INV-RESIL-008 is shared by RPC
context recompute, manual index, daemon runs, standalone index/recompute and raw
commit. Its finite declared inventory must complete without parser/source/DB
errors, departure, incomplete capture or shutdown, and every selected item must
settle with acknowledged keyword publication. Skipped/equivalent and explicitly
stable unsupported items may settle under their existing preservation contract;
unobserved retryable work cannot. A zero-item run qualifies only after its real
inventory/check and required startup sidecar reconciliation complete. Socket
binding, a probe, idle metadata, failed discovery, partial payloads and positive
counts alone do not qualify. Partial, Failed and Cancelled retain spent flags
and do not advance successful history. One owner/generation/scope capability
serializes fatal admission against the one outer completion transaction; uncertain
acknowledgement gets fresh diagnosis after close, never a second execution.

Recovery oracles are pinned independent pre-attempt references. Their forced
sequential typed row streams retain NULLs, lossless blob/float-array values and
duplicate multiplicities, collected in memory into sorted runs (32 MiB by default, never above 64 MiB)
that merge in balanced levels of at most 64 files, so each byte is copied once per level and
`bytes_merged(table) <= merge_levels(table) x stream_bytes(table)`; a record over 16 MiB is
never held in memory but spilled to its own run and compared in bounded chunks. Every sorter
temporary lives in one `sort` directory of its working container (capture, comparison or
publication-working), which the oracle store accepts only there, validates before any
deletion and reclaims on the next reconcile, so a process killed while sorting never leaves a
name the store refuses. The streams equal the previous sorter's byte for byte
(`test_capture_streams_equal_head_comparator`). Default catalog inclusion preserves
non-main tables and companions. Only named repair-row/runtime diagnostics and
verified keyword publication/intent retirement are projected. Complete targets
and stream hashes/bytes bind the reference; fresh comparison checks exact bytes.
The referenced complete oracle plus its in-progress replacement is the retention
bound; commit the replacement reference before old settled-oracle reclamation.
An unfinished reference is never replaced by a digest of its current damaged file.
Disk/manifest/catalog/counter exhaustion holds before arming. Failed manual
original sets remain in unique recorded archives outside automatic snapshot GC.

#### Non-goals

- Health monitoring or automatic daemon process restart (launchd/systemd already restart on crash; `REQ-RESIL-001` covers in-process recovery).
- Eliminating OOM in `create_fts_indexes` for every possible input. Hosts with extreme `message_state` row counts can still hit `memory_limit`; the requirement is that the failure does not wedge the daemon, not that it never fails.
- Hot-swapping log files mid-process. Rotation runs only at startup (`INV-RESIL-002`).
- Configurable retention beyond one rotated generation (`.1`). If users want more, they can wire an external `logrotate` rule; recall's built-in rotation is a floor, not a feature.
- Streaming embed-cycle progress to a structured log target separate from stderr.
- Rebuilding PRIMARY KEY / UNIQUE constraint indexes; DuckDB neither lists them in `duckdb_indexes()` nor allows `DROP INDEX` on them. A suspected constraint-index failure requires separately confirmed manual compaction with exact verification, or a qualified matched restore; destructive reset is not index recovery.
- Recovering the sibling corruption a partial checkpoint can leave — reopen aborting the process with `INTERNAL Error: Failed to append to PRIMARY_…: duplicate key` when WAL replay re-appends rows the failed checkpoint already persisted (reproduced on an 8 MiB APFS image). That state requires copied-pair manual diagnosis and a qualified matched restore when exact repair cannot be proven; an unopenable original never grants destructive reset authority.
- Automatically stopping the daemon from `recall db rebuild-indexes`. The command refuses while the daemon holds the database; `recall compact` remains the command that owns daemon lifecycle.

#### Risk tags

- **[RISK-MEDIUM] Connection lifecycle race**: `_recover_shared_conn` mutates `self._conn` from an executor thread. The existing `_conn_lifecycle_gate` (acquire_read for reads, acquire_write for close/reopen) is the right primitive but is currently only used by `close_db_connection`/`reopen_db_connection`. Misuse (taking the read gate while closing) will deadlock under concurrent search load. The implementation must take the write gate around any path that may set `self._conn = None`.
- **[RISK-LOW] FTS settings persistence**: `REQ-RESIL-005`'s `SET threads`/`SET preserve_insertion_order` persist on the shared connection across subsequent unrelated writes. Embed-phase batch writes and indexer commits will run under the reduced thread count. Measured impact is acceptable on the daemon hot path (writes are small and serialized), but worth flagging.
- **[RISK-LOW] Env-var ordering**: `REQ-RESIL-007` requires setting `HF_HUB_DISABLE_PROGRESS_BARS` before HF imports. The contract is enforced in `_start_foreground_server`; `recall daemon --once` running its own cycle shares the same process setup (`REQ-DAEMON-089`). Any future code path that constructs an embedding backend before that setup runs bypasses the env-var path. A wiring-lint test should fail on any new import of `huggingface_hub` or `sentence_transformers` outside of `services/onnx_embeddings.py` / `services/mlx_embeddings.py`.

#### Acceptance criteria

- [ ] A unit test injects a `duckdb.TransactionException` into a fake `_init_fts` call, asserts `_recover_shared_conn` runs, then asserts a subsequent `recall.search` RPC returns search results rather than the abort error (`REQ-RESIL-001`, `REQ-RESIL-002`).
- [ ] A unit test injects an exception into one embed-phase cycle and asserts the next cycle does not raise the abort error and does make forward progress (`REQ-RESIL-003`).
- [ ] A unit test verifies `_recover_shared_conn` emits the warning log line described in `REQ-RESIL-004` and that it covers both the rollback path and the close-and-reopen path.
- [ ] A unit test on `create_fts_indexes` against an in-memory DuckDB connection inspects `conn.execute("SELECT current_setting('threads')").fetchone()` and `… 'preserve_insertion_order'` after the call and asserts the values set by `REQ-RESIL-005`.
- [ ] A unit test patches `conn.execute` to raise `duckdb.OutOfMemoryException` on the `PRAGMA create_fts_index` call and asserts `create_fts_indexes` raises `FtsRebuildOutOfMemoryError` with the original exception chained as `__cause__` (`REQ-RESIL-006`).
- [ ] A test on `_start_foreground_server` asserts that after invocation, `os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"` and `os.environ["TQDM_DISABLE"] == "1"` and that `recall.services.onnx_embeddings` / `recall.services.mlx_embeddings` are not present in `sys.modules` until first embed-backend construction (`REQ-RESIL-007`).
- [ ] A test creates `<data_dir>/logs/daemon.log` and `<data_dir>/logs/daemon.err.log` each at 100 MiB, runs the rotation step from `REQ-RESIL-008` with default `log_max_bytes = 50 MiB`, and asserts both originals are truncated and `daemon.log.1`/`daemon.err.log.1` exist with the prior contents.
- [ ] A test with `log_max_bytes = 0` confirms no rotation occurs even when logs exceed the default threshold (`REQ-RESIL-009`).
- [ ] A test asserts `_start_foreground_server` leaves a root handler whose formatter emits a timestamp and logger name, that the `recall` logger sits at the configured `[daemon] log_level` (`debug` under `-v`), and that servicing a `recall.daemon_run` request with `verbose=True` changes neither the root handlers nor the `recall` logger level (`REQ-RESIL-025`).
- [ ] The unit test `tests/test_services/test_rpc_server.py::TestSharedConnRecovery::test_search_recovers_after_fts_abort` constructs a real `RpcServer` against an in-memory DuckDB, forces `_init_fts` to fail once (by patching `create_fts_indexes` to raise a synthetic `TransactionContext` error), then calls `_handle_search` and asserts results are returned and `_recover_shared_conn` was invoked — no daemon restart between steps. This unit-level acceptance replaces the previously-proposed in-production fault-injection RPC, which was rejected on risk grounds (a daemon must not expose a method that deliberately corrupts its own connection, even gated by env var, because the gate is a runtime check rather than a build-time exclusion).
- [ ] A fatal raised through `_stop_on_fatal_db` writes `<data_dir>/daemon-failure.json` with a normalized signature that is identical for two messages differing only in session id and row counts, and the shutdown event is set even when the marker write and the log handler both raise (`REQ-RESIL-014`, `REQ-RESIL-020`, `INV-RESIL-006`).
- [ ] Startup against a marker of class `index-divergence` rebuilds the indexes, records `last_index_repair_at`, populates `last_failure_message`, and consumes the marker; a second start with the same signature and no success since exits 3 with a `last_failure_message` that names `recall db rebuild-indexes` (`REQ-RESIL-015`, `REQ-RESIL-016`).
- [ ] `rebuild_indexes` on a database missing `idx_sessions_source` recreates every listed index, reports the missing one in `healed`, preserves row counts, and a second run reports `healed == ()` (`REQ-RESIL-017`, `INV-RESIL-005`).
- [ ] `recall db rebuild-indexes` exits non-zero with a message naming `recall daemon stop` while another process holds the advisory lock (`REQ-RESIL-017`).
- [ ] `probe_index_divergence` derives its targets from the catalog (a new VARCHAR index is probed without code changes, a TIMESTAMP index is skipped), reports a key whose index-arm and full-arm counts disagree, and classifies a key above the index-scan bound as unverifiable (`REQ-RESIL-018`). Retained native index-delete/WAL reductions qualify the actual damaged class. Wrapper mismatches qualify comparison logic only; neither those wrappers nor the earlier consistent/unopenable reductions prove whole-file integrity. Require real analyzed attribution, compound/ambiguous/sequential/unrecognized coverage, and budget/read-only vectors.
- [ ] An ENOSPC error on the harvest path sets `needs_index_verification`; the next startup runs the probe and retains the flag for incomplete or unverifiable coverage (`REQ-RESIL-019`).
- [ ] `recall daemon status --json` carries `index_divergence` and the manifest lists it (`REQ-RESIL-018`).
- [ ] Cancelling the embed task while `run_embed_cycle` blocks in the executor leaves the task pending and `_write_lock` held until the cycle returns; `stop()` called while another task holds `_write_lock` does not close the shared connection until that task releases it (`REQ-RESIL-021`, `INV-RESIL-008`).
- [ ] `run_embed_cycle` with two pending sessions and a `should_stop` that turns true after the first embeds exactly one session, writes it, and leaves the other pending (`REQ-RESIL-022`).
- [ ] An `IndexError` raised inside `load_session` during the embed cycle, inside a daemon usage-harvest batch (`RpcServer._harvest_usage_once` / `_fail_soft_usage_harvest`), and inside the index run's harvest each produce a log record whose `exc_info` names `IndexError` (`REQ-RESIL-023`).
- [ ] A shared-connection failure caught by the catch-up handler, by the discovery handler, and the startup self-repair step each run their shared-connection work with `_write_lock` held and off the event-loop thread (`REQ-RESIL-021`).
- [ ] A rebuild that raises leaves `last_index_repair_signature` set; a second marker with the same signature then refuses without calling the rebuild again, and the refusal leaves `<data_dir>/daemon-refused`; only matching verified explicit manual release retires acknowledged events and refusal last (`REQ-RESIL-016`, `REQ-RESIL-024`).
- [ ] A first automatic repair on a populated database captures the reference in bounded level merges: per-stream SHA-256 equals the previous sorter's on the boundary fixture in three run shapes, merged bytes stay within one stream per level, no capture, comparison or publication workspace left by SIGKILL at a run write, a level merge, between tables, the capture sync, the pre-arm comparison, the post-rebuild comparison or the publication capture is refused by the next reconcile, and the next start or manual repair finishes (`REQ-RESIL-015`; `test_capture_streams_equal_head_comparator`, `test_oracle_sort.py`, `test_oracle_kill_recovery.py`, `test_oracle_workspace.py`).
- [ ] While a daemon repairs before binding, local `recall daemon status` answers within 2 seconds with `recovery.state` `running`, `stalled` or, after a killed owner, `interrupted` naming the durable phase's consequence, `stale` when the repair finished; data commands, `live mark`, `daemon start --background`, durable `daemon start` and offline `db rebuild-indexes` name the repair and start no second daemon; the progress file is removed on success, on refusal after the marker, and on exit, and a killed owner's file is removed by the next owner (`REQ-RESIL-016`, `REQ-CONC-008`, `REQ-DAEMON-074`).
- [ ] Migration 0041 commits singleton creation/seed, migration audit and logical schema 41 atomically on upgrade, fresh and recreation paths. Inject real process death and observed failures before/after each effect; no schema-41 fence exists without a valid row, and no missing-column unarmed fallback serves (`REQ-RESIL-016`, `INV-RESIL-004`).
- [ ] A start with an orphaned refusal marker exits 3 and retains it until verified explicit manual release; `daemon_status(config).startup_refusal` carries the marker's message and `recall daemon status` prints `Startup refused:` in text, `startup_refusal` in JSON, and a stderr warning in structured mode (`REQ-RESIL-024`).
- [ ] A fatal invalidation raised inside the startup self-repair step sets the shutdown event, writes a marker with site `startup_self_repair`, releases the socket and pid file, and propagates out of `start()` (`REQ-RESIL-015`).
- [ ] The installed systemd watch service contains `RestartPreventExitStatus=3`; the installed launchd watch plist parses to `KeepAlive == {"PathState": {<refusal marker path>: False}}` and is still detected as watch mode (`REQ-RESIL-024`).
- [ ] Folding a marker sets `last_fatal_at` to the record's timestamp, verified manual release retains it, a database migrated from a pre-0029 schema reads it as null while keeping the other fatal columns, and `recall daemon status` text dates the `Last fatal:` line (`REQ-RESIL-014`).
- [ ] `record_run_failure` with an empty message stores `unknown failure during the <run kind> run`; an index request that fails with an `RpcError` records that error's message, not `""` (`REQ-RESIL-025`).

## Data Model

### Schema

```sql
-- Schema version tracking
CREATE TABLE schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Singleton runtime metadata row.
CREATE TABLE runtime_state (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    last_attempted_at TIMESTAMP,
    last_successful_at TIMESTAMP,
    last_run_kind TEXT CHECK (
        last_run_kind IS NULL
        OR last_run_kind IN ('index', 'embed', 'daemon-once', 'daemon-scheduled', 'daemon-watch')
    ),
    last_index_total INTEGER,
    last_index_indexed INTEGER,
    last_index_skipped INTEGER,
    last_index_failed INTEGER,
    last_index_changed INTEGER,
    last_index_total_seconds DOUBLE,
    last_embed_messages INTEGER,
    last_embed_thinking INTEGER,
    last_embed_bash INTEGER,
    last_failure_message TEXT,
    last_failure_at TIMESTAMP,
    installed_scheduler TEXT CHECK (
        installed_scheduler IS NULL
        OR installed_scheduler IN ('launchd', 'systemd', 'cron')
    ),
    embedding_dimensions INTEGER,
    last_context_messages INTEGER NOT NULL DEFAULT 0,
    last_context_mode TEXT CHECK (
        last_context_mode IN ('off', 'template', 'llm-local', 'llm-remote', 'llm-codex')
    ),
    last_context_input_tokens INTEGER NOT NULL DEFAULT 0,
    last_context_output_tokens INTEGER NOT NULL DEFAULT 0,
    last_context_model TEXT,
    -- Failure-signature memory and index self-repair (REQ-RESIL-014..019).
    -- Nullable with defaults: DuckDB's ADD COLUMN cannot carry NOT NULL, so
    -- migrations 0023/0029 and a fresh schema.sql yield the same shape.
    last_fatal_signature TEXT,
    fatal_repeat_count INTEGER DEFAULT 0,
    last_fatal_at TIMESTAMP,
    last_index_repair_at TIMESTAMP,
    last_index_repair_signature TEXT,
    needs_index_verification BOOLEAN DEFAULT FALSE
);

INSERT OR IGNORE INTO runtime_state (singleton) VALUES (TRUE);

-- Session identity table (no FK constraints; see REQ-SCHEMA-003)
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,              -- SHA256(source:path)[:16]
    source TEXT NOT NULL CHECK (source IN ('claude_code', 'codex', 'pi_agent')),
    source_path TEXT UNIQUE NOT NULL,
    source_session_id TEXT,           -- Original session ID from source
    root_source_session_id TEXT,    -- Subagent lineage (REQ-SCHEMA-007)
    agent_id TEXT,
    agent_type TEXT,
    agent_description TEXT
);

-- Mutable session metadata and file state
CREATE TABLE session_state (
    session_id TEXT PRIMARY KEY,
    started_at TIMESTAMP,
    ended_at TIMESTAMP,
    duration_seconds INTEGER,

    model TEXT,
    cwd TEXT,
    git_repo TEXT,                    -- Detected git root
    git_branch TEXT,

    message_count INTEGER DEFAULT 0,
    tool_count INTEGER DEFAULT 0,
    input_tokens INTEGER,             -- NULL if not available
    output_tokens INTEGER,            -- NULL if not available

    is_complete BOOLEAN DEFAULT TRUE, -- FALSE if parsing was partial
    file_mtime DOUBLE NOT NULL,
    file_size BIGINT NOT NULL,
    last_byte_offset BIGINT DEFAULT 0, -- Resume position for incremental parse
    indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    agent_id TEXT,                   -- Subagent identity; NULL for the main thread
    UNIQUE(session_id, idx)
);

-- Mutable message content state (no embedding columns; see REQ-SCHEMA-004)
CREATE TABLE message_state (
    message_id TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT,
    thinking TEXT,                    -- Separate thinking content
    timestamp TIMESTAMP,
    has_thinking BOOLEAN DEFAULT FALSE,

    -- Contextual Retrieval (see Contextual Retrieval section).
    -- Rendered prefix prepended to content/thinking before embedding and FTS.
    -- Empty string when context_mode = 'off'; NULL only for pre-migration rows.
    context_text TEXT DEFAULT '',
    context_mode TEXT DEFAULT 'off' CHECK (
        context_mode IN ('off', 'template', 'llm-local', 'llm-remote', 'llm-codex')
    )
);

CREATE TABLE tool_calls (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    message_id TEXT,
    idx INTEGER NOT NULL,

    tool_name TEXT NOT NULL,
    tool_input JSON,                  -- Full tool input preserved
    agent_id TEXT,
    subagent_type TEXT,
    subagent_description TEXT,
    subagent_model TEXT,
    skill_name TEXT,

    -- Denormalized Bash fields for fast queries
    bash_command TEXT,                -- Full command string
    bash_base TEXT,                   -- First command (git, kubectl, etc.)
    bash_sub TEXT,                    -- Subcommand (commit, get, etc.)
    is_compound BOOLEAN DEFAULT FALSE -- Has pipes, &&, ||, etc.
);

-- Embedding tables (independently droppable/recreatable; see REQ-SCHEMA-005)
-- N = configured embedding dimensions (default 384, stored in runtime_state)
CREATE TABLE message_embeddings (
    message_id TEXT PRIMARY KEY,
    content_embedding FLOAT[N],       -- For semantic search of message content
    thinking_embedding FLOAT[N]       -- For semantic search of thinking blocks
);

CREATE TABLE tool_call_embeddings (
    tool_call_id TEXT PRIMARY KEY,
    bash_embedding FLOAT[N]           -- For semantic search of bash commands
);

CREATE TABLE embedding_cache (
    cache_key TEXT PRIMARY KEY,       -- Stable field-specific reuse key
    kind TEXT NOT NULL CHECK (kind IN ('content', 'thinking', 'bash')),
    raw_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    embedding FLOAT[N] NOT NULL,
    normalization_version INTEGER NOT NULL DEFAULT 1,
    -- Identifies the prefix-generator version (template vs LLM model+revision).
    -- Template/off entries leave this at 0; LLM modes use monotonically increasing values.
    context_version INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX idx_sessions_source ON sessions(source);
CREATE INDEX idx_session_state_cwd ON session_state(cwd);
CREATE INDEX idx_session_state_git_repo ON session_state(git_repo);
CREATE INDEX idx_session_state_started ON session_state(started_at DESC);
CREATE INDEX idx_messages_session ON messages(session_id);
CREATE INDEX idx_messages_agent ON messages(agent_id);
CREATE INDEX idx_tool_calls_agent ON tool_calls(agent_id);
CREATE INDEX idx_tool_calls_subagent_type ON tool_calls(subagent_type);
CREATE INDEX idx_message_state_has_thinking ON message_state(has_thinking);
CREATE INDEX idx_tool_calls_session ON tool_calls(session_id);
CREATE INDEX idx_tool_calls_name ON tool_calls(tool_name);
CREATE INDEX idx_tool_calls_bash_base ON tool_calls(bash_base);
CREATE INDEX idx_tool_calls_bash_sub ON tool_calls(bash_sub);
CREATE INDEX idx_embedding_cache_kind ON embedding_cache(kind);

-- FTS indexes (created after data load, see Full-Text Search section).
-- Under Contextual Retrieval (REQ-CTX-006), CONTENT/THINKING FTS is built over the
-- concatenation (context_text || content) and (context_text || thinking) so BM25
-- scoring sees the prefix tokens. Implementations may store the concatenation in
-- derived columns or use DuckDB FTS over computed strings; the SPEC does not
-- prescribe a single mechanism, only the resulting indexed text.
-- PRAGMA create_fts_index(message_state, message_id, content, thinking, overwrite=1);
-- PRAGMA create_fts_index(tool_calls, id, bash_command, overwrite=1);
```

### Pydantic Models

These models are **domain objects** that map directly to database rows. They include all DB fields for insert/query operations. Nested relationships (Session.messages, Message.tool_calls) are populated when loading full session data.

```python
from datetime import datetime
from enum import StrEnum
from typing import Any
from pydantic import BaseModel, Field

class Source(StrEnum):
    CLAUDE_CODE = "claude_code"
    CODEX = "codex"
    PI_AGENT = "pi_agent"
    GROK = "grok"
    KIMI_CODE = "kimi_code"
    ANTIGRAVITY_CLI = "antigravity_cli"

class ContextMode(StrEnum):
    OFF = "off"
    TEMPLATE = "template"
    LLM_LOCAL = "llm-local"
    LLM_REMOTE = "llm-remote"

class ToolCall(BaseModel):
    id: str
    session_id: str              # FK to sessions.id
    message_id: str | None       # FK to messages.id (nullable for orphan calls)
    idx: int                     # Position within message
    tool_name: str
    tool_input: dict[str, Any] | None = None

    # Bash-specific (denormalized)
    bash_command: str | None = None
    bash_base: str | None = None
    bash_sub: str | None = None
    is_compound: bool = False

    # v2: Embedding (NULL in v1)
    bash_embedding: list[float] | None = None

class Message(BaseModel):
    id: str
    session_id: str              # FK to sessions.id
    idx: int                     # Position within session
    role: str                    # user, assistant, system
    content: str | None = None
    thinking: str | None = None
    timestamp: datetime | None = None
    has_thinking: bool = False
    context_text: str | None = ""   # NULL only for pre-migration rows
    context_mode: ContextMode | None = ContextMode.OFF
    tool_calls: list[ToolCall] = Field(default_factory=list)  # Populated on load

    # v2: Embeddings (NULL in v1)
    content_embedding: list[float] | None = None
    thinking_embedding: list[float] | None = None

class Session(BaseModel):
    id: str
    source: Source
    source_path: str
    source_session_id: str | None = None  # Original ID from source file

    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_seconds: int | None = None

    model: str | None = None
    cwd: str | None = None
    git_repo: str | None = None
    git_branch: str | None = None

    message_count: int = 0
    tool_count: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None

    is_complete: bool = True
    file_mtime: float              # File modification time (for staleness)
    file_size: int                 # File size in bytes (for staleness)
    indexed_at: datetime | None = None  # When this session was indexed

    messages: list[Message] = Field(default_factory=list)  # Populated on load
    orphan_tool_calls: list[ToolCall] = Field(default_factory=list)  # Codex orphan calls
```

## CLI Interface

### Commands

```bash
# Indexing
recall index                        # Incremental index all sources
recall index --full                 # Force full reindex
recall index --source claude-code   # Index specific source
recall index --recreate             # Backup old DB and rebuild a disposable database (never an upgraded one; REQ-SCHEMA-002)

# Search
recall search "auth"                # FTS across all content
recall search "kubectl" --tool Bash # Filter by tool
recall search --source codex "err"  # Filter by source
recall search --json                # JSON output

# List sessions
recall list                         # Recent sessions
recall list --source claude-code    # Filter by source
recall list --since 7d              # Time filter
recall list --project /path/to/repo # Filter by git repo
recall list --json                  # JSON output

# Analytics
recall stats                        # Overview dashboard
recall stats tools                  # Tool usage frequency
recall stats bash                   # Bash command breakdown
recall stats bash --suggest         # Generate permission rules
recall stats tokens                 # Token usage by project (git_repo)
recall stats usage [--since 30d]    # Token usage by source × model × host (REQ-USAGE-020)
recall stats --json                 # JSON output

# Indexing multi-host (REQ-MULTIHOST-001)
recall index --root ~/fleet/buildbox --host buildbox

# Session details
recall show <id>                    # Conversation transcript; tool-only turns collapse
recall show <id> --tools            # Include tool calls
recall show <id> --thinking         # Include thinking blocks (absent without it)
recall show <id> --json             # JSON output

# Database maintenance
recall compact                      # Rebuild the database file to reclaim space
recall db check-indexes             # Probe ART index/table divergence (REQ-RESIL-018)
recall db rebuild-indexes           # Drop and recreate every index; daemon must be stopped
```

### Output Formats

**TTY default:** Human-readable, conversation-style
```
[2024-01-15 10:30] Session abc123 (claude_code)
Project: /Users/dev/myproject
Duration: 45m | Messages: 23 | Tools: 47

user: Help me fix the auth bug
assistant: I'll investigate the authentication...
  [Bash] git status
  [Read] src/auth/handler.ts
```

**Non-TTY default (TOON):** Token-efficient structured output (~60% fewer tokens than JSON)
```
id, abc123
source, claude_code
started_at, 2024-01-15T10:30:00Z
messages, [...]
```

**JSON (--json or --format json):** Machine-readable for scripting and backward compatibility
```json
{
  "id": "abc123",
  "source": "claude_code",
  "started_at": "2024-01-15T10:30:00Z",
  "messages": [...]
}
```

**Format resolution order:**
1. `--json` flag → JSON
2. `--format <name>` → specified format
3. TTY → text, non-TTY → toon (with JSON fallback if `toon-format` unavailable)

**Call-to-Actions (--cta flag):**
```json
{
  "data": [{"id": "abc123", "source": "claude_code"}],
  "cta": [
    {"command": "recall show abc123", "description": "View session details"}
  ]
}
```
In TEXT mode, CTAs always render on stderr:
```
  Next: recall show abc123 -- View session details
```

### Verbosity

- Default: Progress bars, summary stats
- `-v/--verbose`: Detailed file-by-file logging

### Flag Normalization

**`--source` flag:**
- CLI accepts: `claude-code`, `codex`, `pi-agent`, `grok`, `kimi-code`, `antigravity-cli` (kebab-case for CLI ergonomics)
- Internally normalized to: `claude_code`, `codex`, `pi_agent`, `grok`, `kimi_code`, `antigravity_cli` (schema values)
- Mapping: `claude-code` → `claude_code`, `pi-agent` / `pi` / `pi_agent` → `pi_agent`, `kimi` / `kimi-code` / `kimi_code` → `kimi_code`, `antigravity-cli` / `antigravity_cli` / `antigravity` / `agy` → `antigravity_cli`

**`--since` flag:**
- Accepts relative durations: `7d`, `24h`, `30m`, `1w`
- Accepts absolute timestamps: `2024-01-15`, `2024-01-15T10:30:00`
- Parsed to UTC datetime for query
- Filters on "last active" time: `COALESCE(ss.ended_at, ss.started_at, ss.indexed_at)`. A session that started 3 hours ago but ended 5 minutes ago appears with `--since 1h`.

**`--project` flag:**
- Filters by `session_state.git_repo` (git root path)
- Accepts partial paths: `--project myrepo` matches `/Users/dev/myrepo`

**Tool name normalization:**
- Tool names stored as-is from source (case-sensitive)
- `--tool` filter is case-insensitive match

### Permission Suggestions

`recall stats bash --suggest` generates permission rules for Claude Code auto-approve:

**Output format (human-readable):**
```
Suggested Bash Permissions
==========================

High confidence (>=50 uses, no dangerous patterns):
  - git *           (523 uses)
  - npm test        (89 uses)
  - ruff check *    (67 uses)

Medium confidence (>=10 uses):
  - pytest *        (45 uses)
  - uv sync         (32 uses)

Review carefully (contains arguments/pipes):
  - docker build *  (12 uses)

Not suggested (contains rm, sudo, or writes):
  - rm -rf *        (3 uses) [SKIPPED]
```

**Confidence thresholds:**
- High: >=50 uses AND no dangerous patterns (rm, sudo, chmod, etc.)
- Medium: >=10 uses AND no dangerous patterns
- Low/Review: <10 uses OR contains pipes/complex arguments

**Output format (JSON with --json):**
```json
{
  "suggestions": [
    {
      "pattern": "git *",
      "count": 523,
      "confidence": "high",
      "reason": "No dangerous patterns detected"
    },
    {
      "pattern": "npm test",
      "count": 89,
      "confidence": "high",
      "reason": "Read-only test command"
    }
  ],
  "skipped": [
    {
      "pattern": "rm -rf *",
      "count": 3,
      "reason": "Destructive command"
    }
  ]
}
```

**Permission rule generation:**
- Groups by `bash_base` + `bash_sub`
- Applies safety heuristics (skip rm, sudo, chmod, etc.)
- Wildcards added for common argument patterns

## Session Sources

### Claude Code

**Location:** `~/.claude/projects/<encoded-path>/<session-id>.jsonl`

**Format:** JSONL with message objects containing:
- `type`: message type
- `message`: content object with role, content blocks
- `costUSD`, `inputTokens`, `outputTokens`: usage data (when present)

Subagent `progress` entries with `data.type = agent_progress` contribute nested
`data.message.message` content to the parent session, interleaved in file order
with sequential message indices. Messages and their tool calls carry
`data.agentId`; main-thread rows have NULL `agent_id`. The enclosing entry supplies
the timestamp, and nested usage contributes to session totals.
Current Claude Code instead writes each subagent to its own
`<session-id>/subagents/agent-<agent-id>.jsonl` beside an
`agent-<agent-id>.meta.json`. Each such file is its own recall session, linked
to the root session of its spawn tree through its lineage (parser SPEC `REQ-PARSE-046`), and readers
resolve the parent as `REQ-CLI-031` describes.
`Agent` dispatch calls retain `subagent_type`, description and model from their
input. `Skill` calls retain `input.skill`; other tool calls may derive `skill_name`
under the [Cross-Harness Skill Census](#cross-harness-skill-census) rules.
The Claude Code subagent fixture and parser tests cover this representation.

### Codex

**Location:**
- `~/.codex/sessions/<session_id>/rollout.jsonl` - Full session data
- `~/.codex/history.jsonl` - Session index (not parsed, use rollout files)

**Session ID source:** `payload.id` from `session_meta` entry in rollout.jsonl

**Format:** JSONL with entry types:

```jsonl
{"type": "session_meta", "payload": {"id": "abc123", "timestamp": "...", "cwd": "/path", "cli_version": "1.0", "git": {"branch": "main", "commit_hash": "..."}}}
{"type": "event_msg", "timestamp": "...", "payload": {"type": "user_message", "message": "Help me..."}}
{"type": "event_msg", "timestamp": "...", "payload": {"type": "agent_message", "message": "I'll help..."}}
{"type": "event_msg", "timestamp": "...", "payload": {"type": "function_call", "name": "shell", "parameters": {...}}}
{"type": "message", "timestamp": "...", "payload": {"role": "assistant", "content": [{"type": "text", "text": "..."}, {"type": "tool_use", "name": "shell", ...}]}}
```

**Entry type mapping:**
| Entry Type | Payload Type | Maps To |
|------------|--------------|---------|
| `session_meta` | - | Session metadata (id, cwd, git) |
| `event_msg` | `user_message` | Message(role="user") |
| `event_msg` | `agent_message` | Message(role="assistant") |
| `event_msg` | `function_call` | ToolCall |
| `message` | - | Legacy format: Message + embedded ToolCalls |

**Notes:**
- Both `event_msg` and `message` formats may appear in same file (legacy support)
- Tool calls in `message` format are embedded in `content` array as `tool_use` blocks
- `history.jsonl` contains session summaries but lacks full message data

### Pi Agent

**Location:** `~/.pi/agent/sessions/**/*.jsonl`

**Schema version:** Added in schema v2.

**Format:** JSONL with entry types:

```jsonl
{"type": "session", "id": "pi-session-123", "timestamp": "...", "cwd": "/path"}
{"type": "model_change", "timestamp": "...", "modelId": "gpt-5.4"}
{"type": "message", "timestamp": "...", "message": {"role": "user", "content": [{"type": "text", "text": "..."}]}}
{"type": "message", "timestamp": "...", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}, {"type": "toolCall", "name": "bash", "arguments": {"command": "ls"}}], "usage": {"input": 100, "output": 20}}}
{"type": "message", "timestamp": "...", "message": {"role": "toolResult", "content": [{"type": "text", "text": "output"}]}}
```

**Entry type mapping:**
| Entry Type | Maps To |
|------------|---------|
| `session` | Session metadata (id, cwd) |
| `model_change` | `session.model` (from `modelId` field) |
| `message` (role=user) | Message(role="user") |
| `message` (role=assistant) | Message(role="assistant") + embedded ToolCalls |
| `message` (role=toolResult) | Message(role="system") |

**Content block types:**
| Block Type | Maps To |
|------------|---------|
| `text`, `input_text`, `output_text` | Message content |
| `thinking` | Message thinking |
| `toolCall` | ToolCall (name, arguments) |

**Bash tool detection:** Tool names `bash`, `shell`, `exec_command`, `shell_command` trigger bash command extraction from `command` or `cmd` fields in the tool arguments.

### Kimi Code

**Location:** `$KIMI_CODE_HOME/sessions/<workDirKey>/<sessionId>/agents/<agent>/wire.jsonl` (default `$KIMI_CODE_HOME` = `~/.kimi-code`). Sub-agents get their own `agents/agent-N/wire.jsonl`; every wire file is indexed as its own session.

**Session ID source:** the `<sessionId>` directory name; cwd comes from the sibling `state.json` `workDir` field (the `workDirKey` path component is a non-reversible slug+hash).

**Format:** JSONL wire events, each with a millisecond epoch `time`:

```jsonl
{"type": "metadata", "protocol_version": "1.4", "created_at": 1784300000000}
{"type": "context.append_message", "message": {"role": "user", "content": [{"type": "text", "text": "..."}]}, "time": ...}
{"type": "context.append_loop_event", "event": {"type": "content.part", "part": {"type": "think", "think": "..."}}, "time": ...}
{"type": "context.append_loop_event", "event": {"type": "tool.call", "name": "Bash", "args": {"command": "ls"}, "toolCallId": "..."}, "time": ...}
{"type": "context.append_loop_event", "event": {"type": "tool.result", "toolCallId": "...", "result": {"output": "..."}}, "time": ...}
{"type": "usage.record", "model": "kimi-code/k3", "usage": {"inputOther": 100, "output": 20, "inputCacheRead": 50, "inputCacheCreation": 10}, "time": ...}
```

**Entry type mapping:**
| Entry Type | Maps To |
|------------|---------|
| `metadata` | `started_at` (via `created_at`) |
| `context.append_message` | Message (role from payload; carries user inputs) |
| loop event `step.begin` / `step.end` | assistant Message boundaries (one Message per LLM step) |
| loop event `content.part` (`think` / `text`) | Message thinking / content |
| loop event `tool.call` | ToolCall (name, args) |
| loop event `tool.result` | Message(role="system"), `[tool_call_id: ...]` prefix |
| `llm.request` | `session.model` (first `modelAlias`) |
| `usage.record` | additive token deltas (input includes cache counters) |
| `context.apply_compaction` | Message(role="system") with the compaction summary |

**Notes:**
- `turn.prompt` / `turn.steer` duplicate `context.append_message` and are skipped.
- Wire files under `agents/agent-N/` mark all their Messages/ToolCalls with `agent_id`.
- Per-session token totals are populated from `usage.record` (REQ-PARSE-013); the Fleet Token/Usage Ledger consumes them as-is and does not re-implement the Kimi parser.

### Antigravity CLI

**Location:**
- Session transcript: `~/.gemini/antigravity-cli/brain/<conversation-id>/.system_generated/logs/transcript_full.jsonl`
- Sidecar (per-session): `~/.gemini/antigravity-cli/conversations/<conversation-id>.db` (`trajectory_metadata_blob` carrying workspace URI, git root URI, and git branch)

**Session ID source:** `<conversation-id>` directory name (= `source_session_id`).

**Format:** JSONL trajectory steps with `step_index`, `source`, `type`, `status`, and `created_at`:
- `USER_INPUT` → `Message(role="user")` (extracts inner `<USER_REQUEST>` when present)
- `PLANNER_RESPONSE` → `Message(role="assistant")` with `thinking`, `content`, `tool_calls` (`name`, `args`), first-wins `model`, additive per-call token deltas (`input_tokens + cache_read_tokens` for billable input, `cache_read_tokens` for `cached_input_tokens`, `output_tokens`), and stop markers
- `GENERIC` / `SYSTEM_MESSAGE` / `ERROR_MESSAGE` / `CHECKPOINT` → `Message(role="system")` (`CHECKPOINT` also contributes per-call token usage)

**Notes:**
- `transcript.jsonl` (compact truncated view) and `chunks/` are ignored; only `transcript_full.jsonl` is indexed.
- `run_command` (`CommandLine`) triggers bash extraction; `invoke_subagent` (`TypeName`, `Role`, `Model`) populates subagent fields; `read_file` (`Path`) participates in skill attribution.

### Grok (xAI Grok Build)

**Location:**
- Session transcript: `~/.grok/sessions/<encoded-cwd>/<sid>/chat_history.jsonl`
- Sidecars (same session dir): `summary.json`, `signals.json`
- Usage log (rotating): `~/.grok/logs/unified.jsonl`

**Session ID source:** directory name `<sid>` (= `source_session_id`); joins to usage events via `ctx`/top-level `sid` on `shell.turn.inference_done` log lines.

**Transcript notes:** `chat_history.jsonl` has **no** token usage fields. The session parser must leave `input_tokens` / `output_tokens` as `None` when only the transcript is available (REQ-PARSE-012). Exact tokens come only from the usage harvester (REQ-USAGE-010+).

**Sidecars (REQ-PARSE-014):** see parsers SPEC and the Fleet Token/Usage Ledger section below.

### Pi Package Manifest

recall installs as a pi package so pi agents get the `recall` and
`recall-setup` skills.

- **Skills-only:** recall ships no hooks (`hooks.json`), so the pi package
exposes `pi.skills: ["./plugins/recall/skills"]` with no hooks extension. **ratified (human 2026-08-12)**
- **Manifest:** root `package.json` with the `pi-package` keyword and a `pi`
key; the conventional top-level `skills/` layout is not used so the
claude/codex plugin tree stays put. **ratified (human 2026-08-12)**
- **Additive and non-invasive:** no change to the claude/codex plugin layout,
the Python packaging, or the release-please flow; the manifest must not
disturb the release-metadata guard (`tests/test_release_metadata.py`).
**ratified (human 2026-08-12)**
- **Validation floor:** `tests/test_pi_manifest.py` fails closed if the
manifest loses `pi-package`, its skills dir, or the `recall` + `recall-setup`
skills. **ratified (human 2026-08-12)**

Install from the repo: `pi install git:git@github.com:0xsend/recall.git`.

## Fleet Token / Usage Ledger

**Problem.** Fleet-wide token reporting is a load-bearing operator signal: when plans or routing shift work across providers, per-provider token consumption decides where capacity goes. As of v0.24.0:

| Source | Per-session tokens | Notes |
|--------|-------------------|--------|
| Claude Code | Yes | Cache counters folded into `input_tokens` |
| Codex | Yes | Absolute cumulative totals (`ABSOLUTE_TOKEN_SOURCES`) |
| Pi Agent | Yes | `usage.input` / `usage.output` |
| Kimi Code | Yes | `usage.record` deltas; cache folded into `input_tokens` (REQ-PARSE-013) |
| Grok | **No** | Transcript has no usage; exact usage lives in rotating `unified.jsonl` (~1 day retention under heavy use) |

Sessions on other hosts are invisible: discovery is home-dir only. `recall stats tokens` groups by `git_repo` only — not source × model × host × day, and has no cache split.

**Solution.** (1) Harvest Grok `unified.jsonl` into `usage_events` and roll up onto Grok sessions. (2) Enrich Grok session metadata from sidecars. (3) Multi-host ingest via alternate home root + `host` dimension. (4) `recall stats usage` rollup. Cost/pricing is explicitly deferred.

### Domain model additions

```sql
-- Per-inference (or per-harvest) usage events. Grok is the first writer;
-- other sources may remain session-level only.
CREATE TABLE usage_events (
    id TEXT PRIMARY KEY,                 -- stable hash (see REQ-USAGE-012)
    source TEXT NOT NULL,                -- e.g. 'grok'
    source_session_id TEXT NOT NULL,     -- joins sessions.source_session_id
    session_id TEXT,                     -- recall sessions.id when known; NULL if orphan
    ts TIMESTAMP,
    prompt_tokens INTEGER,
    cached_prompt_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    host TEXT,
    harvested_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_usage_events_source_sid ON usage_events(source, source_session_id);
CREATE INDEX idx_usage_events_session ON usage_events(session_id);
CREATE INDEX idx_usage_events_ts ON usage_events(ts);

-- Cursor for rotating usage logs (byte-offset incremental harvest).
CREATE TABLE usage_log_cursors (
    path TEXT PRIMARY KEY,
    byte_offset BIGINT NOT NULL DEFAULT 0,
    file_size BIGINT NOT NULL DEFAULT 0,
    consumed_tail_sha256 TEXT,  -- last <=4096 consumed bytes; NULL replays once
    file_device UBIGINT,        -- optional physical identity pair
    file_inode UBIGINT,
    updated_at TIMESTAMP NOT NULL
);

-- session_state additions (migration):
--   cached_input_tokens INTEGER  -- NULL if unknown; not a subset re-add for Codex
--   host TEXT NOT NULL DEFAULT 'local'
```

**Rollup semantics (Grok):** after harvest (and on re-harvest), for the Grok session that owns `sid` (REQ-USAGE-014: the smallest session id with `source_session_id = sid`; the sid's other sessions carry null token totals):

- `input_tokens` = `SUM(prompt_tokens)` over that sid's events
- `cached_input_tokens` = `SUM(cached_prompt_tokens)`
- `output_tokens` = `SUM(completion_tokens)`
- `reasoning_tokens` stay on events only for v1 of this feature (no session column required); stats may expose them later

`prompt_tokens` and `cached_prompt_tokens` are stored as reported by the log. Fresh input for display = `input_tokens - cached_input_tokens` when both are non-null and cached ≤ input; otherwise fresh is null/omitted rather than inventing a number.

**Host:** every session row carries `session_state.host`. Default for ordinary local index is the short hostname of the machine (fallback `"local"` if unobtainable). `recall index --host NAME` overrides. Multi-host roots always set host (see REQ-MULTIHOST-002).

### Requirements

#### Grok sidecars — REQ-GROK-TS family

- `REQ-GROK-TS-001`: On full or incremental parse of a Grok `chat_history.jsonl`, when sibling `summary.json` exists and is valid JSON, the parser MUST set `started_at` from `created_at` and `ended_at` from `last_active_at` (ISO-8601 / parseable timestamps). Missing fields stay `None`.
- `REQ-GROK-TS-002`: From `summary.json` when present: `cwd` from `info.cwd` (prefer over path-decoded workspace), `git_repo` from `git_root_dir`, `git_branch` from `head_branch`, `model` from `current_model_id` when the transcript has not already set a model (or prefer summary when both exist — prefer summary when non-empty).
- `REQ-GROK-TS-003`: From sibling `signals.json` when present: `duration_seconds` from `sessionDurationSeconds` when that field is a non-negative number. Do **not** write `contextTokensUsed` into `input_tokens` or `output_tokens`.
- `REQ-GROK-TS-004`: Sidecar read failures (missing file, JSON error, unexpected shape) MUST NOT fail the session parse; fall back to pre-sidecar behavior for the affected fields.

#### Grok usage harvest — REQ-USAGE / REQ-GROK-USAGE

- `REQ-USAGE-010`: recall MUST harvest `~/.grok/logs/unified.jsonl` (or `$GROK_HOME/logs/unified.jsonl` if a home override is configured) using a byte-offset cursor in `usage_log_cursors`. Harvest runs during daemon scheduled/watch ticks and during `recall index` (same process topology as indexing — no separate long-lived harvester process).
- `REQ-USAGE-011`: Harvest MUST only persist events where `msg == "shell.turn.inference_done"`. Events missing `sid` or with non-object `ctx` are skipped (fail soft). Missing numeric fields in `ctx` default to null/0 per field without aborting the run.
- `REQ-USAGE-012`: Each persisted event has a stable primary key `id` derived from content that makes re-harvest idempotent (e.g. hash of `source|sid|ts|loop_index|prompt_tokens|completion_tokens` or log path + byte offset of the line). Re-inserting the same event is a no-op or upsert of identical values — never double-count in rollups.
- `REQ-USAGE-013`: When the descriptor device/inode pair differs from the stored `file_device`/`file_inode`, the log file size is **smaller** than the stored cursor `file_size` (or size < `byte_offset`), or the SHA256 of the last ≤4096 consumed bytes differs from `consumed_tail_sha256`, the harvester MUST treat the file as rotated/truncated, reset the cursor to 0, and re-read from the start **without** deleting already-stored `usage_events` (idempotent keys prevent double-count). A nonzero legacy cursor with NULL physical identity or consumed-tail hash replays once. The physical identity is one optional device/inode pair; inconsistent persisted pairs are rejected at load. The fingerprint covers complete consumed bytes, including non-inference lines, and excludes the unfinished final line. Identity and size are sampled from the descriptor being consumed. Every observed device/inode change triggers replay, including byte-identical and same-size/larger replacements with unchanged consumed tails. Same-inode replacements that change the window are covered; in-place edits strictly before an unchanged window remain undetected. Inode reuse and filesystems with unstable identities limit physical identity detection. Checks: `test_usage_rotation_replays_without_loss_or_duplicates`, `test_legacy_usage_cursor_replays_once`, `test_usage_identity_includes_skipped_lines_and_excludes_unfinished_tail`.
- `REQ-USAGE-014`: After ingesting new events (and periodically on index), roll up per `(source='grok', source_session_id)` onto matching `session_state` token columns per Domain model. Sessions not yet indexed remain events-only (`session_id` null) until a later index joins them. Every harvest rolls up every sid, so a session row rewritten without tokens heals on the next tick even when the log has nothing new; the rollup writes only rows whose totals or link differ, so a harvest with nothing new writes nothing. A sid can map to several sessions (a moved workspace leaves the old path indexed beside the new one): one owner, the smallest session id, carries the sid's totals and the sid's other sessions carry none, so totals summed over sessions count each event once; the sid's events link to that owner, so the indexed link column never alternates between them. When the owner is removed, the next harvest moves the totals and links to the new smallest session id. The harvest cursor is written only when its offset, size, consumed-tail hash, or physical device/inode identity changes.
- `REQ-USAGE-015`: Grok `input_tokens` / `output_tokens` / `cached_input_tokens` MUST be filled only from harvest rollup, never from transcript proxies, message lengths, or `signals.json.contextTokensUsed`.
- `REQ-USAGE-016` **[RISK-HIGH — schema]**: Schema migration adds `usage_events`, `usage_log_cursors`, `session_state.cached_input_tokens`, and `session_state.host` (and bumps `SCHEMA_VERSION`). Migration is automatic, idempotent, and follows REQ-MIG-* authoring rules. Fresh `schema.sql` matches post-migration shape. Migration 0036 adds nullable `usage_log_cursors.file_device UBIGINT` and `file_inode UBIGINT`, preserving existing cursor/event/session rows. DDL, version 36 and migration bookkeeping commit atomically; legacy pairs initialize to NULL. Rollback restores the paired pre-upgrade DuckDB and keyword-sidecar backup; automatic downgrade is unsupported. Checks: `tests/test_db/test_usage_file_identity_migration.py`.
- `REQ-USAGE-017`: Harvest has two phases. Reading parses the log past the stored cursor into a batch of at most a fixed number of events (and stops after a fixed byte budget, finishing the line in progress); it writes nothing and runs outside the writer. Lines are parsed whole at any length; no valid inference event is dropped for its size. A final line without its newline is still being written and is left for a later batch. Committing writes the batch's new events with one set-based statement, the cursor, and the REQ-USAGE-014 rollup in one transaction, so a failed commit leaves events and cursor unchanged; the consumed-tail fingerprint and descriptor device/inode pair are committed with that cursor. It applies only while the stored cursor still equals the one the batch was read from, and otherwise writes nothing. A daemon watch tick harvests one batch; `recall index` harvests batches, each its own writer turn, until it has read all of the log that existed when it started.

#### Multi-host ingest — REQ-MULTIHOST

- `REQ-MULTIHOST-001` **[RISK-HIGH — public CLI]**: `recall index` accepts `--root PATH` where `PATH` is treated as an alternate home directory containing source trees (`.grok/`, `.claude/`, `.codex/`, `.pi/`, `.kimi-code/`, …) in the same layout as `$HOME`. Discovery for that run uses `PATH` instead of the real home for all registered parsers.
- `REQ-MULTIHOST-002`: When `--root` is set, `--host NAME` is required (or SPEC-equivalent: if omitted, host defaults to the final path component of `--root`). All sessions indexed in that run get `session_state.host = NAME`. Re-index of the same `source_path` is idempotent (same session id from source+path hash); host and tokens update in place.
- `REQ-MULTIHOST-003`: Multi-host **ingest** (rsync/copy of session dirs + local index with `--root`) remains in scope as an offline / air-gapped path. For a live Tailscale/SSH fleet, preferred product path is read-only **fleet query fan-out** (REQ-FLEET-*) so each edge daemon remains authoritative and Grok harvest is not re-derived on a hub. Daemon clustering, remote multi-writer RPC, and cross-host locks remain out of scope (see daemon non-goals). Documentation MUST still include an rsync recipe and a Grok rotation cadence note for the ingest path: busy Grok hosts can rotate `unified.jsonl` within ~22h — harvest host-side or sync logs faster than rotation.
- `REQ-MULTIHOST-004`: Default local indexing (no `--root`) continues to work unchanged aside from populating `host` with the local default.

#### Stats usage rollup — REQ-USAGE-ROLLUP

- `REQ-USAGE-020` **[RISK-HIGH — public CLI / RPC]**: Add `recall stats usage` and RPC `recall.stats_usage` reporting token totals grouped by **source × model × host** (and by **day** when `--group day` or default day breakdown is specified — minimum bar: source × model × host with optional `--since`).
- `REQ-USAGE-021`: Text labels use `host=NAME` with the host encoding of
  REQ-FLEET-MERGE-001, in ordinary and fleet usage; structured host values remain
  unchanged. Each group reports `input_tokens`, `cached_input_tokens` (0 or null when unknown), `output_tokens`, and derived `fresh_input_tokens` when computable. No currency / cost fields.
- `REQ-USAGE-022`: `recall stats usage` and other stats subcommands that accept time bounds support `--since` with the same duration grammar as `recall list --since` (e.g. `30d`, `12h`). Existing `recall stats tokens` (by git_repo) remains and is not removed.
- `REQ-USAGE-023`: Rollup includes all sources that have session token data (Claude, Codex, Pi, Kimi, Grok after harvest). Sources with null tokens do not contribute invented zeros to group totals (SUM of non-null / COALESCE policy: use `SUM(COALESCE(x,0))` only when documenting that unknown sessions count as zero — prefer excluding sessions where both input and output are null so Grok-before-harvest does not pollute totals). **Decision:** exclude sessions where `input_tokens IS NULL AND output_tokens IS NULL` from usage totals.
- `REQ-USAGE-024` **[high risk: public CLI/RPC contract]**: Claude Code token rollups count each identified response once per spawn tree among the selected sessions whose usage scope represents it. `recall stats usage`, `recall stats tokens`, their RPC methods (`recall.stats_usage`, `recall.stats_usage_filtered`, `recall.stats_tokens`, `recall.stats_tokens_filtered`) and each endpoint's reply to their `--fleet` merges first select sessions by their existing filters, unchanged. Among the selected Claude Code sessions that have a usage scope, a spawn tree is those sharing a stored host and a tree key: the lineage root (`REQ-SCHEMA-007`) when set, else `source_session_id`, else the recall id. A response is a row of a session's response ledger (`REQ-PARSE-045`), identified by its `message.id`. A response that two or more sessions of one tree hold counts once. Each of its four counters takes the largest non-NULL value any holder stores, and a counter no holder supplies stays unknown. Its tokens belong to the holder with the earliest `started_at` (NULL last, then the smallest recall id), and the other holders count none of it. Rows are grouped, ranked and limited on these corrected totals. A holder left with no tokens still counts toward its row and `session_count`. Anonymous usage, sessions without a usage scope, databases without the ledger tables or lineage columns, and other sources contribute their session totals as before. Session totals (`list`, `show`) stay per transcript. Fleet merges sum endpoint replies and do not de-duplicate across endpoints. Checks: `test_rollup_counts_a_repeated_response_once_per_spawn_tree`, `test_rollup_counts_a_fork_copy_when_its_parent_is_unselected`, `test_rollup_merges_counters_by_maximum`, `test_rollup_attributes_a_shared_response_to_the_earliest_holder`, `test_rollup_ranks_and_limits_on_corrected_totals`, `test_rollup_keeps_equal_ids_in_different_trees_apart`, `test_rollup_ignores_codex_rows_sharing_a_tree_key`, `test_rollup_keeps_unscoped_and_anonymous_totals` and `test_rollup_reads_schemas_without_ledger_or_lineage` in `tests/test_services/test_tree_usage.py`.

### Invariants

- Never invent token usage for a provider/event stream that did not record it.
- Grok transcript parse and Grok usage harvest are separate paths; harvest may update sessions the parser left token-null.
- Re-harvest and re-index are idempotent with respect to token totals (no double-count under rotation).
- `host` is a dimension for analytics, not part of `sessions.id` identity (identity remains source+path hash).
- Cost/pricing is not computed in core.

### Non-goals

- Cost calculation, list prices, billing-dollar authority, or user pricing config (follow-up).
- Wire interception / MITM to observe tokens.
- Re-implementing Kimi Code, Claude, Codex, or Pi parsers.
- Changing Kimi sub-agent = separate session design.
- Daemon multi-host clustering or cross-host locks.
- Promoting Claude/Kimi cache counters into separate `cached_input_tokens` columns (optional follow-up). Grok **must** populate `cached_input_tokens` from harvest, and Pi Agent populates it from transcript `cacheRead` (parser `REQ-PARSE-029`). Other sources may leave it NULL.

### Decisions

- 2026-09-09 — Current supported transcript files are authoritative during recovery. Preserve the prior index snapshot and the recorded discrepancy certificate; only those documented historical differences may be accepted by the recovery verifier. The certificate binds source hashes and missing semantic keys. Omissions of current supported content, incomplete captures, and missing sources remain failures or unresolved states, and equivalent derived inputs remain preserved. Older content absent from current files remains recoverable from the saved snapshot rather than ordinary search. **ratified (human)**

1. Cost/pricing is deferred (human-ratified).
2. Kimi Code is already shipped; the ledger consumes its session tokens in rollups only.
3. Usage harvest reuses the daemon/index process; no new long-lived binary.
4. `stats usage` excludes sessions with both token fields NULL.
5. Fresh input is displayed as `input - cached` when both are known and `cached ≤ input`.

### Risk tags

- **[RISK-HIGH]** Schema migration (`usage_events`, cursors, columns) — REQ-USAGE-016.
- **[RISK-HIGH]** Public CLI/RPC (`index --root/--host`, `stats usage`, `--since`) — REQ-MULTIHOST-001, REQ-USAGE-020–022.
- **[RISK-MEDIUM]** Rotation-sensitive log harvest — wrong cursor logic loses or double-counts fleet signal.

### Acceptance criteria

- [ ] Grok fixture with `summary.json` / `signals.json` gets real `started_at` / `ended_at` / git / model / cwd (REQ-GROK-TS-*).
- [ ] Grok fixture harvest: session tokens match hand-sum of `inference_done` events; mid-fixture rotation neither drops nor double-counts (REQ-USAGE-010–015).
- [ ] Re-harvest is idempotent (event counts and session totals stable).
- [ ] `recall index --root <alt> --host <name>` indexes under that host; second run does not duplicate sessions.
- [ ] `recall stats usage --since 30d` returns per-source (× model × host) totals including Grok after harvest and Kimi/Claude/Codex/Pi when present; no cost fields.
- [ ] Kimi / Claude / Codex / Pi existing parser tests remain green.
- [ ] Migration applies on open; `SCHEMA_VERSION` and `schema.sql` agree.
- [ ] Full `uv run pytest -q -n auto`, `uv run ruff check .`, typecheck green.

### Test traceability

Filled during TDD (paths provisional):

| REQ | Tests (planned) |
|-----|-----------------|
| REQ-GROK-TS-* | `tests/test_parsers/test_grok.py` |
| REQ-USAGE-010–015, REQ-USAGE-017 | `tests/test_services/test_usage_harvest.py` |
| REQ-MULTIHOST-* | `tests/test_cli/test_index_root.py` or indexer tests |
| REQ-USAGE-020–023 | `tests/test_cli/test_stats_usage.py` / analytics tests |
| REQ-USAGE-024 | `tests/test_services/test_tree_usage.py` |

## Fleet Query Fan-out (daemon-centric)

**Problem.** Operators and agents need one view of sessions, search hits, and token
usage across a small personal fleet (laptop, build box, phone-adjacent hosts). Each
machine already runs a recall daemon that watches sessions, indexes into a local
DuckDB, and harvests Grok usage. Re-syncing home trees to a hub and re-indexing
duplicates that work and re-introduces Grok log-rotation risk on the hub. Without
a stable `host` field on agent-facing list/search/show rows, merged fleet results
are ambiguous (same git remote / similar cwd on multiple machines).

**Solution.** (1) Expose `session_state.host` on local list, show, and search
outputs so every session-bearing row is host-labeled. (2) Fleet config names
reachable hosts. (3) Resolve selected endpoints per REQ-FLEET-CFG-004; the caller
uses local RPC and each selected remote uses the existing one-shot structured
SSH CLI. The client merges results. Edge daemons remain the write authority; the fleet
client is read-only aggregation. No fleet worker inside the daemon for v1.

**Relationship to multi-host ingest.** REQ-MULTIHOST-* file ingest stays available
for offline / bulk import. Live fleet UX is REQ-FLEET-* fan-out. Grok token
correctness on a host is that host’s harvest path (REQ-USAGE-010+); fleet does not
re-harvest remote `unified.jsonl` for normal queries.

### Domain model

```toml
# ~/.config/recall/fleet.toml  (path may also be set in config.toml)
[[host]]
name = "devbox"                      # display/selection name; fallback stamp
hostname = "devbox"                  # optional canonical short identity
ssh = "devbox.example.ts.net"         # OpenSSH target (user@host or Host alias)

[[host]]
name = "buildbox"
ssh = "buildbox"
```

```text
FleetHost { name: str, ssh: str, hostname: str | None = None }
FleetScope { local endpoint first if selected, then distinct inventory endpoints }
FleetTransport.exec(host, argv|rpc, params, timeout) -> JSON
  v1: ssh -o BatchMode=yes -o RemoteCommand=none -o ConnectTimeout=…
      -- <target> -- recall <cmd> … --json
  later: ControlMaster with recall-private ControlPath + short ControlPersist;
         or multi-method one-shot remote; or native RPC over Tailscale
FleetMerge: list | search | stats_usage | show-locate
```

**Host field (storage already present):** `session_state.host` and
`usage_events.host` (Fleet Token / Usage Ledger). Local index stamps short
hostname by default; multi-host ingest uses `--host` / root basename.

**Host field (API — gap today, required by this section):** list, show, and search
structured outputs MUST include `host` so agents and fleet merge never invent
machine identity from path heuristics alone.

### Requirements

#### Host on agent-facing surfaces — REQ-HOST-API

- `REQ-HOST-API-001` **[RISK-HIGH — public CLI/RPC]**: `recall list` and RPC
  `recall.list` MUST include `host` on each session summary (from
  `session_state.host`). CLI manifests / `--fields` allowlists MUST allow `host`.
- `REQ-HOST-API-002` **[RISK-HIGH — public CLI/RPC]**: `recall show` and RPC
  `recall.show` MUST include `host` on the session object.
- `REQ-HOST-API-003` **[RISK-HIGH — public CLI/RPC]**: `recall search` and RPC
  `recall.search` MUST include `host` on each hit (join/lookup from
  `session_state` for the hit’s `session_id`).
- `REQ-HOST-API-004`: When `session_state.host` is missing (pre-migration row edge
  case), surfaces MUST emit a non-empty fallback consistent with local default
  labeling (short hostname or `"local"`) rather than omitting the key in
  structured output. `"local"` is a sentinel meaning "unattributed", not a machine
  identity; it is correct on a local surface and MUST NOT be treated as an
  authoritative label by any cross-machine merge (REQ-FLEET-MERGE-002).
- `REQ-HOST-API-005` (optional filter, same ship train preferred): Ordinary
  `list` and `live` accept `--host NAME` to restrict to that `session_state.host` (exact
  match). This stored-origin filter is useful for multi-host ingest
  DBs and local debugging. It differs from fleet list/live/show endpoint selection
  per CFG-004; search and usage have no fleet endpoint selector.
#### Fleet inventory — REQ-FLEET-CFG

- `REQ-FLEET-CFG-001`: Fleet inventory is a dedicated address book (default
  `~/.config/recall/fleet.toml`). Each entry has a trimmed nonempty display/selection
  `name` and `ssh` target; targets beginning with `-` fail load. Optional `hostname`
  declares canonical endpoint identity and defaults to `name`. An explicit value
  is trimmed, nonempty, short (no dot or whitespace), and not `local`. Equality is
  exact and case-sensitive. Duplicate names or effective identities fail validation
  before any primary/advisory RPC or SSH. DNS, SSH target expansion and stored row
  labels never determine identity. Undeclared aliases, FQDNs and case variants
  remain separate SSH endpoints and may count one physical machine twice. Set
  `hostname` to the caller's exact short hostname or rename actual self to that
  name. Foreign machines sharing a short hostname require distinct display and
  effective identities; they must not declare caller identity. Check:
  `tests/test_cli/test_fleet_scope.py::test_fleet_invalid_inventory_prevents_reads`.
- `REQ-FLEET-CFG-002`: Missing or empty inventory selects the calling daemon
  alone for the five default `--fleet` queries, without a no-hosts warning. Invalid
  inventory fails validation/exit 2 before primary/advisory reads. Inventory-only
  mode fails validation/exit 2 on missing/empty inventory with add-hosts guidance.
  Default census always requires nonempty inventory before any read; `--local`
  bypasses inventory. `fleet status` succeeds with zero hosts and an empty table.
  Checks: `test_fleet_empty_inventory_scope`, `test_fleet_inventory_only_empty_refuses`,
  `test_stats_skills_missing_inventory_fails_without_rows`.
- `REQ-FLEET-CFG-003`: Inventory is the operator address book only. It does not
  grant write access to remote DBs and does not replace SSH auth (keys / agent).

- `REQ-FLEET-CFG-004` **[RISK-HIGH — public CLI/config contract]**: `list`,
  `search`, `show`, `live` and `stats usage` with `--fleet`, and default census,
  use one client-owned endpoint resolver. Caller is the effective local daemon
  addressed by the invoking CLI's AppConfig/data directory, identified by
  `default_session_host()` (trimmed hostname before the first dot, preserving case).
  Default membership is local once, then inventory entries of different effective
  identity in inventory order. Recognized self folds before reads into local RPC;
  canonical caller name and its declared self alias both select that endpoint.
  Remaining display names colliding with local fail validation. Applicable `--host`
  selects endpoints before reads, never stored-origin rows; unknown selection
  retains exit 1. Census uses this membership and its stricter complete-coverage
  rule. `fleet status` remains an inventory SSH probe, including inventoried self.
  Boolean `--fleet-inventory-only` / `fleet_inventory_only` defaults false and
  requires `--fleet` (exit 2 otherwise). True preserves only inventory membership;
  explicitly listed self is still read locally. Selectors cannot add endpoints.
  Missing usable caller identity (`local`) fails validation/exit 2, except that
  inventory-only mode may query pure inventory SSH without self-recognition claims.
  No config/environment opt-out or exclude-local switch is added. Checks:
  `test_fleet_includes_caller_absent_from_inventory`,
  `test_fleet_self_inventory_contributes_once`, `test_fleet_host_selects_endpoint`,
  `test_fleet_params_and_missing_identity`, `test_fleet_inventory_only_membership`.

#### Transport — REQ-FLEET-SSH

- `REQ-FLEET-SSH-001`: v1 transport is on-demand: one SSH session per selected
  remote endpoint per fleet CLI invocation; a selected calling endpoint uses local
  RPC. No long-lived fleet worker is added to the daemon.
- `REQ-FLEET-SSH-002`: SSH MUST pass at least: `BatchMode=yes`,
  `RemoteCommand=none`, `RequestTTY=no`, `ConnectTimeout` (bounded, configurable
  with a default such as 10s), and MUST NOT inherit a user ControlMaster path
  that may carry an interactive `RemoteCommand` (deploy-hosts class of failure).
  Prefer `ControlPath=none` in v1 unless an explicit recall-private mux is
  enabled later. ssh has no remote argv: it joins its trailing arguments with
  spaces and hands one string to the remote login shell, which re-splits it.
  Every remote argv element MUST therefore be shell-quoted so that a single
  round of shell word-splitting reproduces the argv exactly and each element
  reaches the remote `recall` CLI as one argument — multi-word search queries
  and paths containing spaces included.
- `REQ-FLEET-SSH-003`: Per-host work has a hard timeout budget; a hung host MUST
  not block the fleet command forever. Concurrent fan-out is allowed with a
  bounded concurrency cap (default small, e.g. 4–8).
  One bounded pool includes local and remote endpoint work
  (default six). Ordinary remote/local work has a 45-second hard per-endpoint
  deadline; remote connect defaults to 10 seconds. Local live retains a two-second
  RPC budget; census retains local 600s / remote 660s. Budgets start on worker
  admission; notifications cannot renew local deadlines. Expiry closes the local
  client and all owned fan-out work settles before return. No global deadline or
  retries are added. Checks: `tests/test_services/test_fleet_endpoints.py`.
- `REQ-FLEET-SSH-004`: Remote command is the installed `recall` CLI with structured
  output (`--json` or equivalent non-TTY default). Remote daemon auto-fork /
  existing RPC path is used as today — fleet does not open the remote DuckDB file
  over SSH.
  The entire calling CLI invocation for the five fleet
  verbs and default census uses one local-read policy, for primary, advisory,
  guidance, notice and fallback reads. Its restricted aggregate capability connects
  with auto_fork=False, without lifecycle callbacks, snapshot selection/execution,
  poll coverage reuse, service-manager access or direct database reads; ordinary
  caller defaults cannot upgrade it. Workers explicitly receive that capability.
  Failed or unselected local is not retried for notices. After local success,
  enabled notices permit at most one best-effort live status reading; its failure
  is omitted without changing data/exit. Default census failure emits no census
  data and never starts local or uses snapshots even if remotes succeed.
  Ordinary local-only primary lifecycle, including `stats skills --local`, and
  the remote installed CLI's lifecycle remain unchanged. Checks:
  `test_fleet_zero_tool_results_have_no_local_side_effects`,
  `test_fleet_notices_use_only_live_selected_local_status`,
  `test_fleet_read_policy_ends_at_invocation_close`.
- `REQ-FLEET-SSH-005`: Unreachable, auth-failed, or timed-out hosts are **skipped
  with an explicit per-host error** in the command summary/stderr; other hosts
  still contribute. Fan-out succeeds if at least one selected endpoint succeeds, including an
  empty valid reply, unless zero endpoints succeeded (**Decision:** exit non-zero if every host failed; exit
  zero if any host succeeded, with warnings for skips). The per-host error is a
  single bounded line and MUST NOT report an informational SSH client notice
  (pseudo-terminal, known-hosts) or search advisory (`search:` /
  `search (attempt N):`) as the failure when the remote command's own output
  carries the real message. Signal on stderr still takes precedence over stdout.
  Checks: `test_extract_remote_error_drops_ssh_transport_noise`,
  `test_extract_remote_error_ignores_search_advisories`,
  `test_extract_remote_error_is_bounded`.
  The same bounded `fleet: skip <name>: <error>` stderr
  diagnostic applies once per selected local failure in every format. A valid
  empty reply is endpoint success. List/search/live/usage exit 0 when any selected
  endpoint succeeds and 1 when all fail; invalid input exits 2. Show retains
  unique-hit success, ambiguity/exit 2, and not-found/exit 1; a healthy not-found
  is not an unreachable endpoint. Explicitly selected not-found retains its
  diagnostic. Census overrides partial success with REQ-SKILL-005. Checks:
  `test_fleet_local_failure_diagnostic_and_exit`.
#### Fan-out commands — REQ-FLEET-CMD

- `REQ-FLEET-CMD-001` **[RISK-HIGH — public CLI]**: `recall fleet status` probes
  each inventory host (e.g. `recall --version` and/or `recall daemon status`) and
  reports name, reachability, binary version, daemon version / drift when
  available, and error if any.
- `REQ-FLEET-CMD-002` **[RISK-HIGH — public CLI]**: Fleet-scoped query verbs cover
  at least: `stats usage`, `list`, and `search` (via `--fleet` on existing
  commands and/or `recall fleet <subcommand>` — **Decision:** prefer `--fleet` on
  existing verbs for agent discoverability, plus `fleet status` as a dedicated
  subcommand). Filters (`--since`, `--source`, `--project`, query string, etc.)
  pass through to each selected endpoint's equivalent local RPC or remote invocation
  where applicable. Membership, including live and census, follows CFG-004.
- `REQ-FLEET-CMD-003`: `show` under fleet either accepts an explicit host
  (`--host` / `--fleet-host`) or probes hosts until the session id resolves
  (**Decision:** require `--host` when using fleet show if ambiguous; allow
  omit-when-unique after single-host hit). Documented in CLI help.
  Hosts include selected local; local and remote hits require explicit endpoint disambiguation.
- `REQ-FLEET-CMD-004`: Ordinary local-only behavior is unchanged except for
  REQ-HOST-API field additions and unsafe-host text encoding in ordinary usage,
  skill census and host-naming diagnostics (MERGE-001). `stats skills --local`
  keeps that ordinary lifecycle.
  Default `stats skills` is aggregate despite having no `--fleet` switch and takes
  CFG-004/SSH-004/SKILL-005 membership and unavailable-local lifecycle.
#### Merge and host stamping — REQ-FLEET-MERGE

- `REQ-FLEET-MERGE-001`: Every row in a fleet-merged structured result MUST
  include a non-empty `host` field.
  Fleet text list/search/live primary rows and the show session header append
  `host=NAME` from that same merged field, matching stats usage text. Nonempty
  names containing only ASCII letters, digits, `.`, `_`, and `-` remain plain;
  every other name MUST be a JSON string literal with ASCII escaping
  (`json.dumps(..., ensure_ascii=True)`). For strings of Unicode scalar values
  plus isolated surrogates, the encoding is injective and exactly recoverable
  on one physical line. Adjacent high/low surrogate code points forming a pair
  are outside this domain: storage rejects them, remote JSON combines escaped
  pairs into a scalar, inventory UTF-8/TOML cannot represent them, and OS
  hostname decoding cannot produce them. All host text renderers, including
  usage, skill census, inventory names and host-naming diagnostics, share this
  encoding. Plain-name diagnostic text and structured errors retain their
  bytes, codes and shapes. Typed local refusals retain their host fragments
  through fleet skip warnings and coverage; endpoint error excerpts apply
  their existing length bound after host encoding in the terminal view,
  while structured error strings retain the existing raw excerpt. Other ordinary text is unchanged. Checks:
  `test_session_diagnostic_host_text`, `test_host_text_encoding_public_cli`,
  `test_default_census_inventory_host_text`, `test_inventory_failure_host_text`,
  and `test_host_encoding_surrogate_pair_boundary`.
- `REQ-FLEET-MERGE-002`: Host precedence for each row is an attributed payload
  `host`, otherwise the queried endpoint label (canonical caller locally; inventory
  name remotely). Never drop `host`. Endpoint identity is independent of stored
  origin identity; row labels never suppress reads or deduplicate records.
  The sentinel is the literal `local` that REQ-HOST-API-004 has surfaces emit for
  a session they cannot attribute to a named machine — it states "unattributed in
  this database's own frame of reference" and carries no identity for the control
  host, so over an SSH hop it MUST lose to the inventory name exactly as a missing
  label does. Matching is exact after stripping, so real hostnames that merely
  contain `local` (`localhost`, `local-dev`) stay attributed. This applies to
  every fan-out surface — `list`, `search`, `show`, `live`, and `stats usage` — which
  share one stamping implementation.
- `REQ-FLEET-MERGE-003`: `stats usage` fleet merge groups by
  `(source, model, host)` (and day if requested) and **sums** numeric token fields
  and session counts; does not invent cost fields.
- `REQ-FLEET-MERGE-004`: Fleet list concatenates successful local/remote lists,
  stamps hosts, globally sorts by existing recency (`ended_at`, otherwise
  `started_at`, otherwise `indexed_at`) and applies one global positive `--limit`.
  Each endpoint may first return at most that limit; no per-host share is promised.
  Ties preserve resolved endpoint order (local then inventory), then within-endpoint
  order, independent of completion order. Search/live keep their primary
  score/liveness order and the same endpoint-order tie rule. Checks:
  `tests/test_services/test_fleet_endpoints.py`, `test_fleet_includes_caller_absent_from_inventory`.
- `REQ-FLEET-MERGE-005`: `search` fleet merge concatenates hits, stamps host, sorts
  by score descending, applies global `--limit`. Scores are not re-normalized
  across hosts in v1 (per-host ranking only).
- `REQ-FLEET-MERGE-006`: Session `id` remains the recall session id from the
  queried daemon. Fleet does not rewrite ids. Callers that need a globally unique
  agent handle use `(host, id)` or pass `--host` on show.

- `REQ-FLEET-MERGE-007` **[RISK-HIGH — public CLI]**: Structured fleet list and search return their existing arrays by default. `--with-coverage` (or boolean `with_coverage` via `--params`) requires fleet scope and structured output and selects live's version-2 fleet envelope with `schema_version`, `watching: null`, `sessions` (list rows or search hits), `next_cursor: null` and `coverage`. `--fields` projects rows inside `sessions`. `--cta` wraps the selected payload per REQ-CLI-015. Each selected endpoint appears in `coverage.hosts` in resolved order. A success reports `name` and pre-merge `received`, including zero for an empty reply. A failure reports `name`, `coverage: null` and `error`. Totals are `hosts_ok`, `hosts_failed`, `received` and `returned`. `truncated` signals that the fleet merge omitted received rows. `complete` requires every endpoint to answer, no such omission, and no reply that may have reached its endpoint cap. For list with `--subagents`, caps are the tree limit and the linked-child limit per tree (REQ-CLI-031). Accepted legacy blank replies count as zero rows. Fleet text list and search report the number of received rows omitted by the merge on stderr when nonzero. The all-failed result follows REQ-FLEET-SSH-005. Checks: `test_fleet_query_coverage`, `test_fleet_query_coverage_params_formats_and_validation`, `test_fleet_subagent_coverage_uses_tree_and_child_limits`.

### Invariants

- Edge daemon + local DuckDB is the write authority for that host’s sessions and
  Grok usage; fleet fan-out is read-only.
- Structured fleet results never omit `host`.
- No multi-writer access to a remote DuckDB file over SSH.
- Fail soft per selected endpoint; invalid inventory or every endpoint failing
  fails the query. Census has the complete-coverage override in REQ-SKILL-005.
- SSH options neutralize interactive `RemoteCommand` hijacks (`RemoteCommand=none`).

### Non-goals

- Rsync / home-tree pull as the primary fleet path (remains REQ-MULTIHOST ingest).
- Re-harvesting remote Grok logs on a hub for normal fleet queries.
- Daemon-resident fleet worker, permanent ControlMaster, or always-on mesh.
- Pair codes, public internet pairing, or new auth beyond SSH.
- Cross-host global search re-ranking / shared embedding space.
- Multi-master DB merge, snapshot exchange, or FTS index federation (optional
  later export/import is out of this section).
- Exposing remote daemon Unix sockets on the network without SSH.

### Decisions

1. Live fleet = local RPC to the selected calling daemon plus SSH fan-out to selected remote edge daemons; not hub re-index (ratified 2026-08-07; amended for #355).
2. On-demand transport; local RPC for a selected calling endpoint and one-shot SSH per selected remote endpoint per invocation in v1 (ratified; amended for #355).
3. `ControlPath=none` (or no user mux) in v1; recall-private short ControlPersist
   is a later optimization (provisional until measured need).
4. Prefer `--fleet` on existing verbs + `fleet status` (ratified for SPEC; CLI
   shape may use `fleet list` aliases if discoverability suffers — record if so).
5. Exit zero if any host succeeded for query verbs; non-zero if all failed or
   inventory invalid (ratified).
6. `show --fleet` requires `--host` when not uniquely resolved (ratified).
7. Host API exposure (list/show/search) ships with or before fleet fan-out so
   agents are not trained on host-blind rows (ratified).

2026-11-10 — Fleet defaults include the calling daemon. Optional inventory
`hostname`, `--fleet-inventory-only`, and caller-only empty-inventory queries are
ratified human choices for #355 (plan revision 3 with the three approved text
corrections). Default census keeps strict inventory/coverage and adopts aggregate
no-start/no-snapshot lifecycle. Structured output shapes remain unchanged.

Fleet text list/search/live rows and the show session header
append `host=NAME`, matching stats usage and the merged JSON host field
(#355). Host text uses plain nonempty ASCII letters,
digits, `.`, `_`, `-`, or a JSON string literal with ASCII escaping otherwise,
including ordinary usage, skill census, inventory diagnostics and host-naming
ambiguity/scope/failure diagnostics. Other ordinary text output remains unchanged
except for this encoding of unsafe host values. Inventory names, SSH destinations,
identities and endpoint display names carry a host type at construction; ordinary
string conversion uses the shared encoding. SSH argv and structured values use
the raw host, and inventory diagnostics retain historical quotes around plain names.

### Risk tags

- **[RISK-HIGH]** Public CLI/RPC shape: `host` on list/show/search — REQ-HOST-API-001–003.
- **[RISK-HIGH]** Public CLI: `--fleet` / `fleet status` — REQ-FLEET-CMD-*.
- **[RISK-MEDIUM]** SSH option interaction with operator `~/.ssh/config` (mitigate
  with explicit `RemoteCommand=none`, BatchMode, timeouts).
- **[RISK-MEDIUM]** Partial fleet results look complete to agents — mitigate with
  stderr/summary listing skipped hosts and structured optional `fleet_errors`.

### Acceptance criteria

- [ ] `recall list --json` includes `host` on each row; `--fields` can select `host`.
- [ ] `recall show <id> --json` includes `host`.
- [ ] `recall search "…" --json` includes `host` on each hit.
- [ ] `~/.config/recall/fleet.toml` with two hosts: `recall fleet status` shows both;
      one forced-down host is skipped with error, the other still reports.
- [ ] `recall stats usage --fleet --since 7d --json` returns rows with `host` and
      totals consistent with summing resolved selected endpoints, including local
      (within skip set).
- [ ] `recall list --fleet --since 7d --json` every row has non-empty `host`; global
      limit honored.
- [ ] `recall search "…" --fleet --json` every hit has non-empty `host`.
- [ ] SSH invocation includes `RemoteCommand=none` and `BatchMode=yes` (unit or
      integration assertion on constructed argv).
- [ ] Without `--fleet`, list/search/show remain single-host; only additive `host`
      field appears.
- [ ] Full `uv run pytest -q -n auto`, lint, typecheck green for the ship train.

- [ ] All five fleet verbs return seeded local contributions; recognized canonical/declared self contributes once; undeclared FQDN/case variants remain separate endpoints.
- [ ] Duplicate names/identities, invalid hostname and ambiguous output labels fail before any read; missing identity permits only pure inventory mode.
- [ ] Inventory-only mode omits absent caller, retains declared self locally, requires fleet, and refuses empty inventory; params match flags.
- [ ] Missing/empty default inventory answers from local; default census refuses before reads and fails without data for unavailable selected local.
- [ ] Global limits/ties, origin-host preservation, local/remote failures, live coverage, worker deadlines/settlement and runtime help/schema match the contract.

### Test traceability

Filled during TDD (paths provisional):

| REQ | Tests (planned) |
|-----|-----------------|
| REQ-HOST-API-* | `tests/test_services/test_sessions.py`, search/show CLI tests |
| REQ-MIG-008/009 | `tests/test_db/test_migrations.py` (0022 backfill, pre-image, idempotency) |
| REQ-FLEET-CFG-* | `tests/test_core/test_fleet_config.py` |
| REQ-FLEET-SSH-* | `tests/test_services/test_fleet_transport.py` (argv/mocks) |
| REQ-FLEET-CMD-* / MERGE-* | `tests/test_cli/test_fleet_scope.py`, `tests/test_services/test_fleet_query.py`, `test_fleet_usage.py` |

## Live Agent Sessions

Status: implemented. Extends `REQ-DAEMON-043..050` (the daemon's in-memory live set),
`REQ-FLEET-CMD-*` (fan-out), and the `recall show` contract. One additive
migration (`REQ-LIVE-006`, schema version 24).

**Problem.** An operator driving several agents (a "lane driver" starting and
steering harness sessions in terminal multiplexer shells across three hosts)
has no reliable read of what those agents are doing. recall models the past;
it has no notion of a session that is *happening*. Observed while a driver
session monitored four lanes:

1. **No liveness.** `is_complete` means "parsed without JSON errors", not
   "ended". `ended_at` is the last message timestamp. Nothing says whether an
   agent is still running, waiting for input, or gone. The driver derived it
   from `ps` output, the session multiplexer's session list, and hand-written Python tailing the raw jsonl in
   a `wc -l` poll loop, which re-implements per-harness transcript knowledge
   outside recall.
2. **No freshness contract.** The driver "trusts the daemon is up-to-date".
   At one observation the index trailed the on-disk transcript by 117 KB and
   74 s (`file_size` 10,896,104 indexed vs 11,013,475 on disk; watch debounce
   is 5 s, so the lag came from a queued write behind other live sessions).
   Nothing on `list`/`show` exposes that lag, and `--fields` rejects
   `file_mtime` and `indexed_at`.
3. **No tail or delta read.** `recall show` returns the whole session (1,591
   messages, 10 MB for the driver session) and `--message-limit N` is the
   *first* N. There is no cursor, so a monitor loop re-reads everything.
4. **No join to the steering surface.** The driver steers with
   the session multiplexer's send command, addressed by pane handle, but recall
   knows nothing of handles. The mapping was recovered by comparing process
   start times to the multiplexer's session reservation timestamps. Claude Code hook payloads carry
   `session_id`, `transcript_path`, and `cwd`, and the session multiplexer's attention hook
   receives them and discards them.
5. **No turn state.** recall discards `tool_result` records and
   `stop_reason`, so "mid-tool", "turn finished, awaiting input", and
   "running subagents" cannot be derived from the index at all.
6. **Fleet latency.** `recall list --fleet` uses local RPC for a selected caller and one SSH per selected remote per call
   (11 s for four hosts vs 1–3 s local). Fine for a sitrep, wrong inside a
   monitor loop.

**Why recall, not the session multiplexer.** The session multiplexer already
has the *surface* half: attention states (`blocked`/`done`/`working`), a
planned PTY read path (history/tail, and a viewport with cursor as the
input-readiness signal), and steering (its send command). Those answer "is the
terminal ready for input" and are deliberately harness-agnostic (the
multiplexer forbids special-casing coding agents, and a cross-host inventory
service is outside its scope). They cannot answer "what did the agent just
decide, which tool is it in, is it blocked on a question, how many subagents
are running" — that is transcript knowledge, alt-screen redraws never commit
to scrollback, and recall already owns five harness parsers, a watch daemon
with a live-session set on every fleet host, host-labeled rows, and fleet
fan-out. The split is therefore:

| Question | Owner | Source |
|---|---|---|
| Is the agent process alive; is the PTY accepting input; is it `blocked` on a permission prompt | session multiplexer | attention envelope, viewport cursor |
| What is the agent doing, what did it last say, is the turn over, which tool, which subagents, what changed since I last looked | recall | transcript, indexed live |
| Steer it | session multiplexer | its send command |

recall never claims `blocked`: permission prompts are not in any transcript.
The session multiplexer never parses transcripts. The join key is the harness session id.

### Domain model

```text
LiveSession                       # one per roster row; --all includes ended sessions
  id, source, source_session_id, host, cwd, git_repo, git_branch, model
  liveness        : enum { active, idle, ended, unknown }      # REQ-LIVE-001
  last_activity_at: datetime                                   # max(last message ts, file_mtime)
  freshness       : Freshness                                  # REQ-LIVE-003
  turn            : TurnState                                  # REQ-LIVE-005
  cursor          : str                                        # opaque; REQ-LIVE-004
  writer_pid      : int?                                       # enrichment only; REQ-LIVE-008

Freshness
  file_mtime, file_size            # on-disk now (stat at query time)
  indexed_mtime                    # session_state row: mtime of the last observation
  indexed_size                     # bytes acknowledged (catalog committed_offset)
  lag_seconds, lag_bytes           # file minus indexed; 0 when current; lag_seconds
                                   # null when the last observation was not acknowledged whole
  current         : bool           # validated catalog boundary (REQ-LIVE-003); implies lag_bytes == 0

TurnState
  state           : enum { working, awaiting_input, subagents_running, ended, unknown }
  last_user_at, last_assistant_at
  last_user_text, last_assistant_text        # truncated (default 400 chars)
  running_tool    : { name, summary, started_at }?   # open tool_use with no tool_result
  subagents_active: int
  stop_reason     : str?                     # harness-native, passthrough
```

### Requirements

- `REQ-LIVE-001`: **Liveness is derived, never declared.** `active` iff the
  session's transcript path is a member of the daemon live set (`REQ-DAEMON-043`,
  demotion after `live_idle_threshold`, default 300 s). `ended` iff the parser
  observed a harness end marker for the session or a pid stamped on the
  session (`REQ-LIVE-008`) no longer exists. `idle` iff neither, and
  `last_activity_at` is within `live.idle_window` (default 24 h). Otherwise
  `unknown`. The existing `is_complete` field keeps its meaning ("parsed
  clean") and is not renamed; it is a public list field.
- `REQ-LIVE-002`: `recall live` **[public CLI]** lists sessions with liveness
  `active` by default; `--all` also includes ended rows still in the watched
  set and recent indexed `idle`/`ended` sessions within `live.idle_window`
  (default 24 h); `--source`, `--project`, `--host`,
  `--fleet` compose as on `list`. Rows are `LiveSession` objects sorted by
  `last_activity_at` descending. Structured output obeys `REQ-CLI-004/012`.
- `REQ-LIVE-003`: **Freshness is always reported and never assumed.** Every
  `LiveSession` and every `recall show` on a non-ended session carries
  `freshness`. `current` is true only after validated catalog progress through
  the complete captured source boundary. A source whose `committed_generation`
  is 0, or that has no committed catalog row, is `current: false` with
  limitation `not_yet_indexed`. An unsupported record is a content limitation,
  not a freshness failure: when the observed identity, parser inputs, committed
  generation and acknowledged offset validate the complete file, the source is
  current with `unsupported_records` in `freshness.limitations`. Bytes after its
  committed boundary remain non-current. A caught-up source does not trigger a
  false behind warning from `show --fresh`. Held by
  `test_unsupported_source_currency_tracks_its_committed_boundary`.

  `--fresh` on `live` is a bounded catch-up of already-indexed rows on the
  selected page (`committed_generation > 0` and not current). It does not
  first-index never-indexed rows; those stay on the fair coordinator after
  resume and inventory. The wait is bounded by the lesser of
  `live.fresh_timeout` and the responsive-read floor (2 s). On timeout the
  listing still answers, with `freshness.current = false` and a `note:` on
  stderr that counts the rows still behind and says to run the command again in
  about 10 seconds, when recent writes are saved (REQ-RECON-034).

  `--fresh` on `show` asks the daemon to index that one already-known
  session's pending bytes synchronously before answering, bounded by
  `live.fresh_timeout` (default 10 s); on timeout the command still answers,
  with `freshness.current = false` and a `note:` on stderr.

  A known transcript that is missing, cannot be opened/read, or is not a
  regular file carries `source_unreadable`, independently of existing catalog
  limitations. Its observed file size/mtime and lag are unknown, and it is
  non-current/unvalidated. A readable zero-byte file is not unreadable.
  When `freshness.limitations` contains `source_unreadable`, text `show`
  (with or without `--fresh`) and `live` identify that the transcript file
  could not be read, that the content shown is stored, and that the caller
  should check the file exists and is readable. Fresh-read advisory notices
  derive the same reason from that payload on stderr (`REQ-CLI-012`);
  structured stdout retains its fields and successful exit codes are unchanged.
  Checks: `test_source_readability_and_restore`,
  `test_unreadable_source_preserves_catalog_diagnostics`,
  `test_text_show_names_unreadable_transcript`,
  `test_text_live_names_unreadable_transcript` and their readable controls.

  Without a daemon, `--fresh` fails closed with a stable error code rather
  than reading stale rows silently.
- `REQ-LIVE-004`: **Tail and cursor reads.** `recall show <id> --tail N`
  returns the last N messages (existing `--message-limit` stays head-anchored;
  the two are mutually exclusive). `recall show <id> --after <cursor>` returns
  only messages appended after the cursor and a new cursor; an empty delta is
  a successful, empty response. Cursors are opaque strings encoding
  `(session id, last message idx)`; a cursor for another session is a
  validation error. `--follow` (in v1, decided 2026-09-07) streams deltas as newline-delimited
  JSON, one object per line regardless of `--format`, until `--timeout`
  (default 60 s) or the session reaches `ended`. Each delta is produced by the
  daemon's session-indexed event (`REQ-LIVE-011`), not by client polling; a
  quiet session yields no lines, and the final line is a terminal object
  naming why the stream closed (`timeout` | `ended` | `daemon_stopped`).
  Window reads select narrow message identities before fetching payloads in
  explicit-key groups of at most 256. Metadata, identities, payload pages and
  selected-message tools share one snapshot. A library-owned connection owns
  that transaction; a supplied connection leaves transaction and connection
  ownership with its caller. Returned messages remain ascending and exclude
  tools outside the selected window. Checked by `test_tail_snapshots.py`.
- `REQ-LIVE-005`: **Turn state comes from the transcript tail.** Parsers
  must surface the records needed to derive it: tool results paired to their
  tool_use id, harness stop/end-of-turn markers, and session-end markers.
  A named harness stop field is recorded verbatim. A harness that has no
  named stop field still surfaces a marker when its own protocol
  distinguishes mid-turn from end-of-turn. Derivation is generic over
  `Message`/`ToolCall`: an assistant tool_use with no paired result →
  `working` with `running_tool`, except an unanswered `AskUserQuestion` →
  `awaiting_input` with `running_tool` (the turn pauses for the user's answer;
  once its result is paired while the turn remains open, it reads `working`
  again); a last stop with `ends_turn=False` and no
  later user record → `working` (the harness left the turn open, even after
  the tool result landed; a tool-result envelope with no user text is not a
  user turn); a subagent message stream (`agent_id`) with no
  terminal marker → `subagents_running`; a final assistant message with an
  end-of-turn stop reason and no later user record → `awaiting_input`; a
  session-end marker → `ended`. A harness that emits none of these resolves
  to `unknown`, never to a guess. A stop event that carries no message anchors
  to the preceding normalized message, if one exists. That message can be in
  the committed prefix of a resumed parse. Codex `task_started` keeps subsequent
  main-thread assistant records mid-turn until `task_complete` or `turn_aborted`.
  A later lifecycle event at the same message position replaces that marker,
  including repeated positions across input batches;
  re-presenting unchanged marker facts remains a no-op. Turn state is computed
  at read time from the tail; it is not stored.
- `REQ-LIVE-006`: **Tool results are indexed in their own table.** A new
  `tool_results(tool_call_id PRIMARY KEY, result_summary TEXT, is_error BOOLEAN,
  completed_at TIMESTAMP)` table holds the paired result (summary truncated,
  default 1 KB). It is insert-only: a result arriving in a later incremental
  chunk than its tool_use inserts a row, it never updates `tool_calls`.
  Rationale: DuckDB UPDATE is DELETE+INSERT, and `tool_calls` is the row set
  whose churn produced the 140 GiB `tool_call_embeddings` bloat
  (`REQ-INDEX-017`); widening it with mutable columns would reopen that path.
  This is the one schema addition (additive migration); a tool_call with no
  `tool_results` row derives `unknown`, not `working`, when the session is
  not `active`.
- `REQ-LIVE-007`: **Fleet live view.** `recall live --fleet` fans out per
  `REQ-FLEET-CMD-*` and REQ-FLEET-CFG-004; each row carries `host`. A single fan-out is the unit;
  `--follow --fleet` is rejected in v1 (one SSH per poll is the wrong
  transport; ControlMaster is the "later" already named in the fleet section).
- `REQ-LIVE-008`: **The writer pid is enrichment, supplied by the harness
  plugin, never inferred from process trees.** recall accepts an optional
  sidecar record per session `(source, source_session_id, host, pid)` written
  by a hook (`recall live mark --session <id> --pid $PPID` from the harness
  `SessionStart` hook). When present it feeds `ended` detection
  (`kill(pid,0)` on the same host) and appears on the row as `writer_pid`.
  A terminal's own session keys are not recorded: a join to a particular
  terminal belongs to that terminal, keyed on `(host, source, source_session_id)`.
  When absent everything else in this section still works.
- `REQ-LIVE-009`: **Read-only and lock-safe.** `live`, `show --tail/--after`,
  and `--follow` use read-only connections per `REQ-CONC-001`. `--fresh` is
  the only write path and goes through the daemon RPC, never a CLI-held
  write lock.
- `REQ-LIVE-010`: `recall daemon status` exposes `live_session_count` (already
  `REQ-DAEMON-050`) and additionally `live_fresh_requests`, `live_fresh_timeouts`
  so a driver can see whether `--fresh` is being served.

- `REQ-LIVE-011`: **One daemon primitive serves `--fresh` and `--follow`.**
  The daemon exposes `index_session_now(path)` which bypasses the debounce
  queue for that one path, runs the existing `index_single_session` under the
  write lock for exactly one incremental parse, and then fires a per-session
  "indexed" event carrying the new high-water `idx`. The drain loop fires the
  same event after every ordinary watch write. `--fresh` awaits one firing
  with a timeout; `--follow` subscribes until its deadline. A follow
  subscription holds no DB connection and no write lock while waiting; client
  disconnect cancels the subscription (the single-user shared-connection rule
  of REQ-RESIL-021 applies).
- `REQ-LIVE-012`: **Discovery roots are per-source config.** `[sources.<source>]
  roots = [...]` replaces that parser's default roots; an empty list disables
  discovery. Directory links encountered below a root delegate their targets,
  including external targets, to that source (REQ-RECON-031). File links delegate
  only their encountered matching filename. Discovery, live candidates, capture,
  inventory and event routing share canonical scope and originating-root ownership.
  Checks: `tests/test_parsers/test_source_roots.py`.

### Refactors this depends on (prefactoring)

1. Expose the daemon `LiveSessionSet` over RPC (`live_sessions`: path, mtime,
   last_event_at) and join paths to `session_state.source_path`; today it is
   reachable only as a capped path list in status.
2. Add `file_mtime`, `file_size`, `indexed_at` to the `list`/`show` field
   manifests so freshness is projectable before `live` exists.
3. Parser protocol: `ParseResult` gains `tail_facts` (tool results keyed by
   tool_use id, stop reasons, session-end markers); each of the five parsers
   declares which markers it emits, `unknown` otherwise. Pairing across
   incremental chunks happens at write time against stored `tool_calls`.
4. `services/sessions.py`: split head (`--message-limit`) from tail/cursor
   reads; add a tail query (last K by `idx`, plus open tool_calls with no
   `tool_results` row) so turn state never scans the session.
5. RPC client (`core/rpc_client.py`): generalize the `progress`-only
   notification hook to `on_notification(method, params)` and make the socket
   timeout an idle timeout for streaming methods; today `READ_TIMEOUT` (30 s)
   would kill any `--follow` longer than one quiet period.
6. RPC server: a streaming-handler pattern (handler that emits notifications
   and returns a final result) with cancellation on client disconnect, built
   on the existing `ClientConnection.send_notification`.
7. Drain loop (`rpc_server._drain_loop`): after each session write, fire the
   per-session indexed event of `REQ-LIVE-011`; add `queue.flush(path)` to
   `DebouncedIndexQueue` for the `--fresh` bypass.
8. `list_sessions` ordering: add `last_activity_at` (max of `ended_at` and
   `file_mtime`) so `live` and `list` can sort by it without a second query.
9. Manifest and contract: register `live` and the new `show` flags in
   `cli/manifest.py` so `recall --llms` / `recall schema` and
   `tests/test_cli/test_agent_contract.py` cover them; add `fleet_live` beside
   `fleet_list`/`fleet_search`/`fleet_show`.
10. Fixtures: three cut Claude Code transcripts (mid-tool, post-`end_turn`,
    subagent stream) plus one per other harness where the marker exists;
    `tests/test_parsers_live_candidates.py` is the seed for live-set tests.

### Non-goals

- Attention states (`blocked`, `done`, `stale`) — the session multiplexer owns them.
- Steering, PTY input, scrollback, viewport — the session multiplexer owns them.
- Summarizing "what the agent is doing" with an LLM. `TurnState` is
  structural; a driver reads `last_assistant_text` itself.
- A push channel from recall to the session multiplexer or its command center.
- Terminal-specific surface keys on rows, marks, or filters. A terminal joins on
  `(host, source, source_session_id)` itself.
- Sub-second freshness. The floor is the watch debounce (5 s) plus queueing;
  `--fresh` bounds it, it does not eliminate it.

### Acceptance

- `recall live --json` on a host with one running Claude Code session and one
  finished session returns exactly one `active` row whose `freshness.current`
  is true within one debounce window after the agent writes. A session's
  *first* appearance waits for the daemon's discovery loop
  (`live_discovery_interval`, 30 s) rather than the 5 s debounce, because
  nothing subscribes to a transcript before it is discovered; the debounce
  bounds updates to a session already in the live set.
- `recall show <id> --tail 3 --json` returns the last three messages by `idx`;
  `--after <cursor>` twice in a row returns a delta then an empty delta.
- A session whose last record is an unpaired tool_use reports
  `turn.state = working` with `running_tool.name`, except an unpaired
  `AskUserQuestion`, which reports `turn.state = awaiting_input` with
  `running_tool.name = AskUserQuestion`; after the result lands it reports
  `working` while the turn stays open and `awaiting_input` when the assistant
  ended the turn.
- `--fresh` against a stopped daemon exits nonzero with a stable code.
- Fixture-driven: `tests/fixtures/` gains a live Claude Code transcript cut
  mid-tool, one cut after end_turn, and one with subagent records.

### Test traceability

| REQ | Tests |
|-----|-------|
| REQ-LIVE-001 | `tests/test_services/test_live_derivations.py`, `tests/test_services/test_live_sessions.py` |
| REQ-LIVE-002 | `tests/test_services/test_live_view.py`, `tests/test_cli/test_live.py` |
| REQ-LIVE-003 | `tests/test_cli/test_live.py` (unreadable-source text and readable controls), `tests/test_services/test_fresh_reads.py`, `tests/test_cli/test_show_fresh.py`, `tests/test_core/test_config.py` (`fresh_timeout`) |
| REQ-LIVE-004 | `tests/test_services/test_tail_snapshots.py`, `tests/test_services/test_show_tail.py`, `tests/test_cli/test_show_tail.py`, `tests/test_services/test_show_follow.py`, `tests/test_cli/test_show_follow.py` |
| REQ-LIVE-005 | `tests/test_services/test_live_derivations.py` (turn state), `tests/test_parsers/test_tail_facts.py` (including `test_stop_events_require_a_preceding_message`) |
| REQ-LIVE-006 | `tests/test_db/test_migrations.py` (0024), `tests/test_services/test_indexer.py` (tool results) |
| REQ-LIVE-007 | `tests/test_services/test_fleet_query.py` (`merge_live_rows`, `fleet_live`), `tests/test_cli/test_live.py` (`--fleet`) |
| REQ-LIVE-008 | `tests/test_services/test_live_marks.py`, `tests/test_services/test_live_mark_rpc.py`, `tests/test_cli/test_live_mark.py` |
| REQ-LIVE-009 | `tests/test_cli/test_cli_import_lint.py`, `tests/test_services/test_live_view.py` (read-only connection) |
| REQ-LIVE-010 | `tests/test_services/test_fresh_reads.py` (counters), `tests/test_cli/test_daemon_cli.py` |
| REQ-LIVE-011 | `tests/test_services/test_index_session_now.py`, `tests/test_services/test_live_events.py`, `tests/test_services/test_rpc_server.py::TestBoundedReadRequests::test_a_quiet_stream_releases_its_subscription`, `tests/test_services/test_rpc_integration.py::test_quiet_follow_releases_subscription_when_peer_leaves` |
| REQ-LIVE-012 | `tests/test_parsers/test_source_roots.py`, `tests/test_services/test_catch_up_scope.py`, `tests/test_services/test_index_scoping.py` |

### Risks

- **[RISK-HIGH — public CLI]** `recall live`, `show --tail/--after/--follow`
  are new agent-facing contracts; field names above are the proposal.
- **[RISK-MEDIUM — schema]** three new tables (`REQ-LIVE-006`,
  `REQ-LIVE-008`); the migration is additive and `tool_calls` is untouched,
  because widening it would reopen the `REQ-INDEX-017` churn path.
- **[RISK-LOW]** `--fresh` adds a synchronous path on the daemon; it must not
  take the write lock for longer than one session's incremental parse.

## Cross-Harness Skill Census

### Problem and solution

Skill archival decisions need a fleet-wide control population, but typed skill
calls exist only in some harnesses and historical rows may predate parser-side
attribution. A zero from one transcript format is therefore not evidence of
non-use. Recall owns the normalized session/tool data and exposes one census
that attributes every supported harness, derives historical NULL rows at query
time, and refuses to produce an authoritative result when fleet coverage is
incomplete.

### Domain model

- A census row is `(skill_name, source, host, invocations, sessions)`. `host`
  identifies the queried endpoint that observed the invocation, not an imported
  session's stored origin host; fleet merge replaces a remote endpoint's local
  name with its inventory name.
- A coverage object names its `scope`, `expected_hosts`, `successful_hosts`,
  `covered_sources`, windowed `considered_sessions`, `attributed_invocations`,
  and `unattributed_candidates`, plus the same population totals under
  `control` without the requested time bound.
- An unattributed candidate is a typed `Skill` call or a tool call whose stored
  command/input mentions `SKILL.md` but does not satisfy parser attribution.
  Candidates are diagnostic coverage debt, never invocations.

The local query reads candidate tool rows only; it does not scan transcript
files. Its work is linear in stored candidate rows plus one grouped session
count, bounded by the caller's source/time filters. Because an all-time census
can legitimately inspect tens of thousands of sessions, the command has a
10-minute local RPC allowance and fleet fan-out has an 11-minute per-host
allowance. Other RPC and fleet commands retain their shorter generic bounds.

### Requirements

- `REQ-SKILL-001`: `recall stats skills` MUST return rows grouped by
  `(skill_name, source, host)` with invocation count and distinct-session count.
  Supported sources are Claude Code, Codex, Pi Agent, Grok, and Kimi Code.
- `REQ-SKILL-002`: Attribution MUST apply parser SPEC `REQ-PARSE-017` to every
  stored candidate call at query time, with the session cwd, so a corrected rule
  reaches history without a reparse. The persisted `skill_name` holds one name
  from whichever rules indexed the row and is not the census source. A call that
  loaded several skills counts one invocation per skill. Shipping this command
  MUST require neither a data migration nor a full reindex.
- `REQ-SKILL-003`: Structured output MUST be an object with `rows` and
  `coverage`. Coverage MUST contain scope, expected and successful hosts,
  covered sources, considered sessions, attributed invocations, unattributed
  candidates, and an all-time `control` population unaffected by `--since`.
- `REQ-SKILL-004` **[RISK-HIGH — public CLI/RPC]**: The command accepts the
  standard output controls plus `--since`, repeatable `--source`, `--local`, and
  `--fleet-config`. `--source` uses the normal source aliases and filters both
  rows and coverage. `--local` explicitly limits the query to the current
  daemon. Without `--local`, scope is the current daemon plus distinct configured fleet
  endpoints after recognized-self folding per REQ-FLEET-CFG-004.
  Membership and recognized-self folding follow REQ-FLEET-CFG-004; self is one population.
- `REQ-SKILL-005`: The default local-plus-fleet census MUST fail closed before
  emitting data when inventory is missing/empty, any selected endpoint, including local, is
  unreachable or times out, a remote CLI lacks the command, a remote query
  fails, its payload is invalid, or its covered sources do not equal the
  request. This command deliberately overrides the partial-success rule in
  `REQ-FLEET-SSH-005`: a partial census cannot support a never-fired claim.
  An unavailable selected local daemon also makes census
  incomplete: existing runtime error/exit 1 and no census rows/coverage payload,
  without auto-start or inactive-poll fallback, even if all remotes succeed.
  `stats skills --local` retains ordinary primary lifecycle. Membership follows
  CFG-004. Checks: `test_fleet_local_failure_diagnostic_and_exit[True-skills]`.
- `REQ-SKILL-006` **[RISK-HIGH — public RPC/agent contract]**: The local query is
  exposed as `recall.stats_skills`; the CLI manifest, parameter validation,
  output projection, Recall skill documentation, and CLI reference MUST expose
  the same options and object shape.
- `REQ-SKILL-007`: Fleet merge MUST stamp remote rows with the inventory host,
  merge identical row keys by summing invocation/session counts, preserve the
  local endpoint host, and report the exact expected/successful endpoint set.
  Recognized inventoried self is one endpoint under REQ-FLEET-CFG-004; local endpoint labels are canonical caller names.
- `REQ-SKILL-008`: Filters use the same duration grammar and session timestamp
  fallback as other stats surfaces. The all-time control population keeps the
  source filter but ignores only `--since`, so a recent empty window is
  distinguishable from a broken or empty detector.
- `REQ-SKILL-009`: The skill census MUST remain bounded while allowing a
  fleet-scale historical query to complete: local RPC waits up to 600 seconds
  and each remote endpoint waits up to 660 seconds. These allowances are
  specific to `stats skills` and MUST NOT lengthen the default bounds of other
  RPC or fleet commands.
- `REQ-SKILL-010`: The census MUST count each transcript once. A transcript
  whose project or cwd directory was renamed is indexed again under its new
  path; rows of one source and host whose path below the project or cwd
  directory (below `projects/<dir>/` or `sessions/<dir>/`) is equal are one
  transcript. The row whose catalog file is present wins, then the latest to
  run. Considered sessions and invocations both use the surviving rows. A
  Codex code-mode program counts only through the inner calls its wrapper
  resolved to literal commands; the program text itself is not analyzed.

### Invariants

- Incomplete host or source coverage never emits census rows that a caller can
  mistake for an authoritative never-fired result.
- Persisted and query-time attribution share one pure implementation.
- Discovery, editing, and quoted pseudo-calls never increment an invocation
  count. A plain read of a repository's own project skill is a load.
- The command is read-only and does not mutate the derived database.

### Non-goals

- Declaring, renaming, or archiving skills.
- Inferring skill use from prose, descriptions, or assistant claims.
- Migrating historical rows solely to populate `skill_name`.
- Making other fleet query verbs fail on partial coverage.

### Decisions

1. Skill census defaults to local plus all configured remotes; `--local` is the
   explicit opt-out (ratified 2026-08-30).
2. Partial fleet results are invalid for archival decisions even though they
   remain useful for other fleet views (ratified 2026-08-30).
3. Historical fallback is computed at query time; future parses persist it
   without requiring a fleet-wide reindex (ratified 2026-08-30).
4. A read of a repository's own `.agents|.claude|.codex/skills` project skill
   counts as a load even inside the session cwd (ratified 2026-09-24). Codex
   code-mode program text is not analyzed for skill loads; only inner calls the
   wrapper resolved to literal commands attribute (ratified 2026-10-06,
   superseding the 2026-09-24/25 literal and static-template analysis).
5. The census counts each transcript once and re-derives attribution for every
   candidate at query time (ratified 2026-09-24).

### Risk tags

- **[RISK-HIGH]** New public CLI, RPC, manifest, and default fleet fan-out —
  REQ-SKILL-004/006.
- **[RISK-MEDIUM]** False positive attribution could archive a live skill;
  negative authoring and pseudo-call cases are release gates.
- **[RISK-MEDIUM]** False complete coverage could turn missing telemetry into a
  never-fired claim; all host and source failures are fail-closed.

### Acceptance criteria

- [ ] All five harnesses produce attributed rows through their real invocation shapes.
- [ ] Historical NULL rows produce the same result without migration or reindex.
- [ ] Source and time filters affect rows/window coverage while control ignores only time.
- [ ] Discovery, editing, quoted pseudo-calls, and Grok working-copy reads stay unattributed.
- [ ] Missing inventory and every remote failure class exit nonzero without data.
- [ ] Local-plus-fleet output names every expected/successful host and all covered sources.
- [ ] CLI schema and Recall's agent docs expose the complete contract.
- [ ] Fleet-scale historical queries use census-specific bounded timeouts without changing other command defaults.

### Test traceability

| REQ | Tests |
|-----|-------|
| REQ-SKILL-001/002/003/008 | `tests/test_services/test_skill_stats.py` |
| REQ-SKILL-004/006 | `tests/test_cli/test_skill_stats.py`, `tests/test_cli/test_agent_contract.py`, `tests/test_services/test_rpc_server.py` |
| REQ-SKILL-005/007 | `tests/test_services/test_fleet_skills.py` |
| REQ-SKILL-009 | `tests/test_cli/test_skill_stats.py`, `tests/test_services/test_fleet_skills.py` |
| REQ-PARSE-017 | `tests/test_parsers/test_common.py`, `tests/test_parsers/test_grok.py`, `tests/test_parsers/test_kimi_code.py` |

## File Locations

| File | Location |
|------|----------|
| Database | `~/.local/share/recall/recall.duckdb` |
| Lock file | `~/.local/share/recall/recall.lock` |
| Config | `~/.config/recall/config.toml` (optional) |
| Fleet inventory | `~/.config/recall/fleet.toml` (optional; REQ-FLEET-CFG) |
| Daemon logs | `~/.local/share/recall/logs/daemon.{log,err.log}` |

## Implementation Notes

Learnings captured during v1 implementation:

### DuckDB Constraints

1. **No FK constraints used**: The schema does not use foreign key constraints (see `REQ-SCHEMA-003`). Referential integrity is guaranteed by construction via deterministic SHA256 IDs and atomic session writes.

2. **FTS extension autoloads**: The FTS extension is automatically loaded when `PRAGMA create_fts_index` is called. No need for explicit `INSTALL fts; LOAD fts;` in most cases.

3. **FTS creates schema**: Creating an FTS index generates a `fts_main_<table>` schema with the `match_bm25()` macro for queries.

### uv Workspace Setup

For monorepo with `uv` workspaces:
- Dev dependencies go in root `pyproject.toml` under `[dependency-groups]`
- Workspace packages need `[tool.uv.sources]` mapping: `recall = { workspace = true }`
- Set `default-groups = ["dev"]` in `[tool.uv]` for automatic dev dep installation
- Package `readme` paths cannot reference files outside the package directory

### Testing

- Fixtures should be accessible from test files via relative paths
- Use `Path(__file__).resolve().parents[N]` carefully - verify the correct ancestor level
- DuckDB in-memory databases work well for isolated test runs

## Decisions

- 2026-10-14 — Tail payload reads use explicit 256-key pages under one owned or caller-owned snapshot; default BGE-small MLX inference uses a 16,384 padded-cell budget. These address measured payload scans and inference peaks without changing schema, pending enrichment targets, model/cache ownership or explicit DuckDB overrides. **ratified (human release order, 2026-10-15)**
- 2026-09-08 — The watch debounce having no max-wait cap — a session written to steadily is never indexed while it stays busy, measured at 96 s over 26 turns — is recorded for a follow-up campaign, not fixed here. It is index lag, not liveness: round 5 confirmed the row reads `active` and reports `freshness.current: false` honestly throughout, and `--fresh` (REQ-LIVE-010/011) exists for exactly this. Capping the debounce changes the daemon write cadence on the hot path, which is the overcorrection three rounds were spent ruling out; doing it at 22/24 with no margin for its own bug bash is the expensive option. CLI_REFERENCE now states the real duration instead of `a few seconds`. **provisional (driver)**
- 2026-09-08 — LiveMember.last_event_at is float | None, where None means no fsevent has ever fired for that member — it is NOT `an event just now`. A new member promoted from an mtime alone carries no event evidence, so demote_idle lets its mtime decide alone; only a real fsevent stamps the monotonic clock. seed() therefore promotes with bump_event=False: seeding is an inventory of what is on disk, not an observation of activity. Rejected deriving the initial stamp from the file age (monotonic_now - (wall_now - mtime)): it converts between the two clocks REQ-DAEMON-046 keeps independent, and needs wall_now threaded into promote/seed. last_event_at is internal — no CLI or RPC reader — so the Optional does not reach the output shape. **provisional (driver)**
- 2026-09-08 — `live --source` dropping a live-but-unindexed row is documented, not fixed: everything past path and mtime comes from the index, and giving LiveMember a source means threading the discovering parser through promote/seed/the event handler. The window lasts until the row's first index pass, which for a steadily-written session is as long as it stays busy (measured at 96 s); an unfiltered `recall live` always shows the row. **provisional (driver)**
- 2026-09-08 — The discovery sweep enumerates with max(live_idle_threshold, 2 * live_discovery_interval) and promotes with live_idle_threshold. The two windows had been one, so a config that set the threshold below the discovery interval — which config.py accepts, validating only <= 0 — silently and permanently dropped any transcript that quiesced inside the gap. Rejected cross-field config validation: refusing the configuration removes a legitimate operator choice and still leaves the invariant stated in prose rather than held by the sweep. At the shipped defaults (300 s over 30 s) the max collapses to the threshold and nothing changes. **provisional (driver)**
- 2026-09-08 — A resumed session reading `idle` for up to one discovery interval is documented, not fixed. Liveness comes from live-set membership; making it mtime-derived for already-indexed rows is a change to REQ-LIVE-001's derivation, and the observed defect is Minor, bounded by one tick, and self-healing. **provisional (driver)**
- 2026-09-07 — Tool results live in an insert-only tool_results table, never as columns on tool_calls (DuckDB UPDATE is DELETE+INSERT; REQ-INDEX-017 churn). **ratified (human)**
- 2026-09-07 — One daemon primitive index_session_now + a per-session indexed event serves both --fresh and --follow. **ratified (human)**
- 2026-09-07 — live_marks ships in migration 0024 with tool_results so there is one schema bump. **ratified (human)**
- 2026-09-07 — --follow emits NDJSON regardless of --format and is rejected with --fleet. **ratified (human)**
- 2026-09-07 — --follow is in v1. **ratified (human)**
- 2026-09-07 — The harness tool_use id lives in an insert-only side table tool_use_ids(tool_call_id PK, session_id, tool_use_id) in migration 0024 — NOT as a column on tool_calls, which would make a full re-parse UPDATE every existing row (NULL vs parsed id) and reopen the REQ-INDEX-017 churn path. **provisional (driver)**
- 2026-09-07 — Claude Code end-of-turn stop reasons are end_turn and stop_sequence; tool_use means mid-turn. **provisional (driver)**
- 2026-09-08 — live_path_key is str(path.expanduser().resolve()) — byte-identical to what parsers write into sessions.source_path — and is the one spelling for both the event channel key and the index lookup. **provisional (driver)**
- 2026-09-08 — Configured `[sources.<source>] roots` REPLACE the parser's built-in location rather than extend it: an operator who moved a harness's home stops paying to scan the old one. A configured root that does not exist is skipped, not raised on, so one config can list the lanes a fleet host *may* have. **provisional (driver)**
- 2026-09-08 — Configured `[sources.<source>] roots = []` means the host scans nothing for that source; an ABSENT section means the built-in root. `SourceConfig.roots` and the parser field are `tuple | None` so the two are distinguishable. Found by dogfooding: without it a scratch config swept the operator's whole corpus for every source it did not name. **provisional (driver)**
- 2026-09-08 — Harness stop markers persist in `session_stop_markers(session_id, message_idx, reason, ends_turn)`, added to the unshipped migration 0024 rather than a new 0025. `ends_turn` is the PARSER's reading of its own vocabulary, so the read-time derivation stays generic; `reason` passes through unnormalized as the SPEC requires. **provisional (driver)**
- 2026-09-08 — `subagents_running` is derived from OPEN TOOL CALLS carrying an `agent_id`, not from messages carrying one: a finished subagent's messages stay in the transcript forever, so their presence cannot distinguish running from finished. The parent's own open `Agent` call alone is `working`. **provisional (driver)**
- 2026-09-08 — `session_ended` is NOT persisted in U11: no parser on any of the five harnesses emits a session-end marker (censused in iteration 2), so a column for it would have no writer. `derive_liveness`/`derive_turn_state` already take it as a parameter, and `ended` comes from the REQ-LIVE-008 pid stamp that U16 lands. **provisional (driver)**
- 2026-09-08 — `recall.live` returns `{watching, sessions}` and the CLI emits the array plus a stderr note when `watching` is false. The array keeps `list`'s output contract while the caveat lands where warnings already go. **provisional (driver)**
- 2026-09-08 — A `--fresh` index that runs out of budget is SHIELDED, not cancelled. `_await_shared_conn_work` only honours cancellation once the executor finishes (REQ-RESIL-021), so `wait_for` without a shield would extend the wait instead of bounding it; abandoning the write lock mid-statement is the interleaving REQ-RESIL-021 rules out. The answer returns on time and the index completes on its own. **provisional (driver)**
- 2026-09-08 — `recall show` reports `freshness` on EVERY read, not only `--fresh` ones (REQ-LIVE-002): a caller cannot tell a finished transcript from a lagging one by reading its messages. `resolve_session_path` shares `load_session`'s identifier resolution so the refresh and the read can never disagree about which session was asked for. **provisional (driver)**
- 2026-09-08 — `show` returns a `cursor` on EVERY read, and an empty `--after` delta hands back the cursor it was given rather than a lower one — nothing arrived, so the caller has still seen everything it had. Cursor idx defaults to -1 for a session with no messages, matching what `live_view` already encodes. **provisional (driver)**
- 2026-09-08 — `--tail`/`--after` are REFUSED alongside `--message-limit` (head-anchored vs tail-anchored) and alongside `--fleet` (`run_fleet_show` cannot carry a window). Silently dropping a bound is how a monitor loop that asked for 20 messages gets 10 MB. **provisional (driver)**
- 2026-09-08 — `default_watch_roots` and `default_discover` RESOLVE every path they return. The watcher hands these to the filesystem observer and the kernel reports events under the real path, so a root reached through a symlink was watched under a spelling the kernel never uses — discovered, promoted into the live set, then never indexed again while `daemon status` reported it live. Now the same canonical spelling the parsers write into `sessions.source_path` and `live_path_key` reads back. **provisional (driver)**
- 2026-09-08 — The close reasons shipped are `timeout` and `daemon_stopped` only. `ended` waits for U16: no parser emits a session-end marker, so REQ-LIVE-008's pid stamp is its only writer, and an enum value no code can produce is the same defect as a permanently-null column. **provisional (driver)**
- 2026-09-08 — `merge_live_rows` orders by liveness rank (active, idle, unknown, ended) and then by most recent activity, comparing EPOCH SECONDS rather than datetimes. Rows arrive from several hosts and one may stamp an aware value while another stamps a naive one; comparing those raises. A row with no stamp at all is still live, so it sorts last within its rank instead of being dropped. **provisional (driver)**
- 2026-09-08 — `live --fresh --fleet` is REFUSED. `--fresh` is not forwarded over the hop for the same reason `--host` is not (an edge on an older build fails the whole host on an unknown flag), so answering would hand back rows that are stale by construction under a flag promising the opposite. **provisional (driver)**
- 2026-09-08 — `live --fleet` prints NO combined `not running a live watcher` note. Selected local and v2 remote watch state is reported per host in `coverage.hosts`; legacy array endpoints have unknown coverage. Combined top-level `watching` remains null, so no local-only caveat is presented as fleet-wide. **provisional (driver)**
- 2026-09-08 — `recall live mark` FAILS OPEN: a daemon it cannot reach yields `{marked: false, reason}` on stdout, the reason on stderr, and exit 0. It also passes `auto_fork=False`. The command runs inside a harness SessionStart hook, so a non-zero exit or a cold daemon fork would put recall's failure -- or an index pass -- inside the agent's own session start. A refusal the caller can fix (missing session, non-positive pid) is still exit 2; only the daemon's absence is survived. **provisional (driver)**
- 2026-09-08 — `live_view` takes `local_host` as a REQUIRED keyword and probes a marked pid only when the row's own host matches it. A pid number means nothing off the machine that stamped it, so probing a foreign mark would report a running agent as `ended` -- the exact false answer REQ-LIVE-001 forbids. The SQL join already pairs `live_marks.host` with `session_state.host`; the parameter is the second half, for a database copied between machines. **provisional (driver)**
- 2026-09-25 — Surface keys are removed before the first public release: `live --surface`, `live mark --surface`, the row's `surface` object and the mark's `surface_key` field. A key only one terminal understands does not belong in a harness-agnostic roster. The row carries `writer_pid` instead. The nullable `live_marks.surface_key` column is left in place, unwritten and unread, so no migration ships for it; the next schema migration drops it. **ratified (human)**
- 2026-09-08 — `live mark --source` is forwarded ONLY when given; the daemon owns the `claude-code` default. One default in one place, and the manifest documents it. Both `--session` and `--pid` are required. **provisional (driver)**
- 2026-09-08 — A pid the kernel recycled onto an unrelated process reads as alive, and nothing cheap distinguishes it. Accepted: the failure direction is safe -- the session stays `idle` rather than being wrongly declared `ended`. `kill(pid, 0)` treats EPERM as alive (a harness running as another user can still own the pid) and refuses non-positive pids, which would otherwise signal the caller's own process group. **provisional (driver)**
- 2026-09-08 — `tail_facts` is a REQUIRED keyword on `_write_session`, `_incremental_write_session` and the three helpers they delegate to. Its `= _NO_TAIL_FACTS` default let all four WATCH call sites omit it silently, so the daemon -- the only writer a live session ever goes through -- persisted no `tool_results` and no `session_stop_markers`: every finished turn read `working` on a tool that had already returned, and `awaiting_input` was unreachable. Same shape as the `_discover_paths(source, *, sources)` fix, and the same remedy: make the next omission a type error. Note ty does NOT catch a `**kwargs` forwarder (one test helper still failed at runtime after ty was clean). **provisional (driver)**
- 2026-09-08 — `derive_liveness` now ranks a marked pid probed DEAD above live-set membership; the previous order is reversed. `kill(pid, 0)` is re-observed on every read, while membership is an inference from a write up to `live_idle_threshold` (300 s) old -- and the bug bash measured a SIGKILLed agent reading `active` for 5.5 minutes. The stale-mark case the old order protected is covered by the hook re-marking at SessionStart before the resumed harness writes. `watched` still outranks a harness end MARKER, which is a record rather than a fresh observation. **provisional (driver)**
- 2026-09-08 — `live --fresh` READS FIRST, then refreshes eligible rows of that answer, then re-reads. The previous scope (the watched set only, on the reasoning that an idle row `has nothing pending by definition`) was wrong: a session being written to right now but not yet promoted -- discovery runs every 30 s -- is unwatched and stale, which is exactly the row a `--fresh` caller is chasing. Reading first makes the scope exact rather than assumed, and a fully current listing now spends nothing at all. Eligible catch-up is later narrowed to already-indexed rows (2026-09-09). **provisional (driver)**
- 2026-09-08 — `--fresh` bounds INDEX lag, not DISCOVERY lag, and both SPEC's acceptance line and CLI_REFERENCE now say so. A transcript's first appearance in `recall live` waits for the daemon's 30 s discovery loop, not the 5 s watch debounce; the debounce governs updates to a session already in the live set. The bug bash measured 14-20 s to first appearance and reasonably read the old wording as a missed contract. **provisional (driver)**
- 2026-09-09 — `live --fresh` is a roster catch-up, not a first-index. It refreshes only already-indexed behind rows (`committed_generation > 0`) and is bounded by the responsive-read floor (2 s). Never-indexed rows stay `current: false` with limitation `not_yet_indexed`; first index remains the fair coordinator's after resume and inventory. `show --fresh` remains the one already-known session write, bounded by `live.fresh_timeout` (10 s). Do not lengthen the operator RPC deadline or `live.fresh_timeout` to hide first-index cost. This supersedes treating `live --fresh` as indexing every behind row on the page. **ratified (human)**
- 2026-09-11 — Pi Agent `stopReason` (`toolUse` mid-turn; `stop`/`aborted`/`error` end the turn) is recorded as stop markers; a text-only assistant without the field is `stop`. Grok has no named stop field: the parser reads assistant `tool_calls` as mid-turn and a text-only assistant as the end of the turn. A last stop with `ends_turn=False` and no later user record is `working` even after the tool result has landed — otherwise a Pi/Grok tool loop reads `unknown` for almost the entire turn. This does not guess in the absence of markers. **provisional (driver)**
- 2026-09-11 — Codex `event_msg` `turn_aborted` is an end-of-turn stop (`reason` passed through). Completed activity items `Extension` and `CollabAgentToolCall` are skipped like `FileChange`: they are UI/collab mirrors; `response_item` remains the tool record. A user-only synthetic transcript with no agent turn still resolves `unknown`. **provisional (driver)**
- 2026-09-08 — Discovery promotion ENQUEUES the promoted path for indexing, but only on the transition into the live set. A file written entirely between two discovery ticks has no observer subscription while it is being written, so no event ever fires for it; once it quiesces there is no future write to ride on, and its bytes were never indexed at all. Promotion is the one moment that observes the file exists and is behind. Marking on every re-sweep instead would re-index the entire live set every 30 s, which is why the transition -- not membership -- is the trigger. **provisional (driver)**
- 2026-09-15 — Architecture and isolated local implementation are approved by the human; prior release-specific exceptions do not apply. **ratified (human)**
- 2026-09-15 — First attempt preserves logical schema and engine and moves preparation outside critical sections; a missed floor requiring staged storage needs a separate human proposal. **ratified (human)**
- 2026-09-19 — Rollup: a guarded set-based rollup of every sid on every tick replaces the seed's skip-plus-touched-sids plan. Measured 0.03 CPU-s per no-op tick; it heals cleared token columns with no new state. **provisional (driver)**
- 2026-09-19 — Walk cadence: min(daemon.interval, 30 s), measured from the end of the walk. Moving to daemon.interval (300 s) would push old-mtime import discovery past the BRIEF 45 s floor. Keep the 30 s safety walk unless another design proves the 45 s floor. **ratified (human)**
- 2026-12-25 — Periodic looks compare the catalog with retained directory listings and the filesystem instead of walking, under the 2026-09-19 allowance for another design that keeps the 45 s floor. Every directory and every transcript is still checked each 30 s, so a change whose event was lost is found as soon as before; only the hourly walk, unexplained changes and sources that support no view list whole trees. One symbolic link in a source's tree costs that source the saving: deciding which links matter was the cause of four missed changes. A view keeps no copy of what the catalog knows: two reviews found writers that left such a copy stale, and reading every present row costs 56 ms of CPU for 43,260 transcripts, once each 30 s. **provisional (driver)**
- 2026-12-25 — Idle raw drain waits for the earliest retry deadline among sources it could serve, compared with the wall clock every 5 s, with a 300 s rescan behind it, replacing the 5 s rescan decided below as U6. **provisional (driver)**
- 2026-09-19 — Walk filter: each root's present catalog rows are read once per walk (27k Codex rows = 17 MiB transient, 54 ms CPU) instead of a per-batch lookup (2-3 CPU-s/walk; parameterized IN is a per-row OR chain). Unchanged sources never reach the writer. **provisional (driver)**
- 2026-09-19 — Threads: unchanged. On a large append commit, SET threads=4 cut CPU 22% (4.21 -> 3.29 CPU-s) but raised wall time 23% (1.45 -> 1.78 s), and threads is engine-wide, so vector/keyword search would pay too. **provisional (driver)**
- 2026-10-20 — Ordinary DuckDB parallelism is capped at four workers and native allocator flush thresholds are 1MiB on managed opens. A scan permit alone exceeded 4GiB on the populated concurrent drain; reduced parallelism alone still retained too much native memory. Status pending counts use separate capacity shared with enrichment, and progressing background drains receive up to 5 seconds of search preference within the existing 30-second request deadline. This supersedes the provisional choice to leave thread counts unchanged; writer, status, memory and drain-completion gates remain binding. **provisional (driver)**
- 2026-09-19 — Raw commits: no change here. They dominate on an active host, but the cost is structural: prepare_raw_sources re-parses each source from offset 0 and the commit re-reads and diffs the whole persisted session, so cost scales with session size. An incremental append path needs per-adapter resumable normalization under the REQ-INDEX-010..016 prefix contracts. Proposed as a follow-up campaign, not a simple removal of work. **provisional (driver)**
- 2026-09-19 — DuckDB 1.5.5 probes `import pandas` twice per bound non-NULL parameter and never caches the failure (pandas is absent from the daemon env): 25,310 failed imports, ~1 CPU-s, in one 2.9k-message commit. A sys.modules None marker is unsafe (DuckDB reads sys.modules['pandas'].__version__ and a write transaction failed); a bound Arrow ID table is 60x slower on these PK lookups; validated literal IDs save ~0.3 CPU-s per large commit. Not shipped; follow-up with options. **provisional (driver)**
- 2026-09-19 — Ship validated literal ID sets only on the measured raw-commit primary-key paths: IDs matching `[A-Za-z0-9_.:+@-]{1,128}` render as SQL literals and any other value keeps parameter binding. Three fresh-process 2.9k-message samples reduced failed pandas probes from 35,264 to 90 and median total CPU from 1.0151s to 0.4055s; injection-shaped and historical IDs retain exact behavior. Retire the workaround when the pinned DuckDB caches unavailable optional imports. **provisional (driver)**
- 2026-09-19 — reconciliation_roots scan-record upserts stay: they are two small real state changes per root per walk. **provisional (driver)**
- 2026-09-19 — Idle raw drain (U6): after a turn that finds nothing eligible, the poll loop waits for an edge (source activity, a catalogued source, a released claim, a request left to the drain, a resume, lifted write pressure) or a 5 s rescan, a constant rather than a config key. The rescan bounds the delay for work that becomes eligible with time alone (retry backoff) and keeps the keyword repair on its debounce. Worked turns are unchanged. **provisional (driver)**
- 2026-09-19 — Schema removal is one separate version-30 migration; it does not authorize row deletion. **ratified (human)**
- 2026-09-19 — The exact orphan manifest is a destructive boundary: produce and review it, then stop for explicit approval before deleting any row. **ratified (human)**
- 2026-09-19 — Migration 0030 drops every secondary source_files index before DROP COLUMN because DuckDB rejects the DDL otherwise, then recreates the retained source/path index in the same transaction. Injected failure proves rollback restores the version-29 shape. **ratified (human)**
- 2026-09-19 — Compaction is storage-format neutral: it retains the persisted source compatibility tag, while only the separately backed-up migrate-storage workflow may advance that tag. **ratified (human)**
- 2026-09-19 — A resumable checkpoint is trusted only when it was committed atomically with the catalog acknowledgement, carries the matching parser revision, and its complete-prefix digest verifies; every failed precondition takes the full reference path. **ratified (human)**
- 2026-09-19 — An adapter may decline resume at an open normalization boundary; this is a correctness fallback, not permission to skip that adapter from append and fallback coverage. **ratified (human)**

## Daemon reconciliation contract

The daemon must reconcile filesystem discovery, live session state, indexing, and public status views while historical work, enrichment, and continuous appends proceed concurrently. The domain consists of discovered transcript paths, bounded capture/index work, session rows and cursors, live notifications, and RPC/CLI status projections.

### Requirements

- **REQ-RECON-001:** Every discovered configured source, including delegated linked targets (REQ-RECON-031), has a durable accounted state and complete source scans report scope and unresolved work.
- **REQ-RECON-002:** Missed events, old-mtime imports in ordinary or delegated targets, retries, and subscription overflow converge through periodic reconciliation (REQ-LIVE-015).
- **REQ-RECON-003:** Service distinguishes captured sources with live/activity/request evidence, recent arrivals awaiting first capture, and history/backlog. Only already-captured sources receive active preference; a recent source or sidecar modification time supplies activity evidence even without notifications, while inventory observation time alone does not. A source with nothing left to commit, such as a park reopened for a new parser build, receives active preference only when requested, however recently its file was written. Creation, move, modification and discovery events cannot grant that preference to an uncaptured arrival. Checks: `test_inventory_catchup_leaves_active_service_for_captured_appends`, `test_recent_captured_changes_precede_arrivals_without_notifications`, `test_an_append_is_served_before_a_burst_of_reopened_parks`. The 4 active : 2 recent : 1 oldest schedule serves recent work newest-first so a later transcript need not wait for an arrival burst to drain; the reserved oldest slot retains durable admission/service ordering, starvation freedom and the 7*N service-slot bound for pending sources. This fairness and writer-occupancy contract applies to normal operation, including ordinary historical discovery, genuine rewrites, and checkpoints against a populated database. It is not the versioned historical index-migration contract (REQ-RECON-010..016). A capacity-refused candidate MUST NOT prevent admissible work in another lane from being selected in the same turn. Such service borrows the refused slot without consuming its obligation: selection retries that slot first on subsequent turns, preserving the 7*N bound over capacity-admissible service opportunities. A refused oldest slot receives service first when its capacity returns. Borrowed preparation plus existing shared reservations must leave enough of the shared budget for a preparation-refused owed candidate, independent of raw claim concurrency. Incompatible active borrows pause until pre-existing blocking claims drain, at worst for their remaining lifetimes; new borrows cannot extend that interval. This is a claim-drain bound, not a wall-clock preparation deadline. Admission carries the actual refusal reason: checkpoint-only deferral reserves no preparation bytes. Checks: `test_contended_checkpoint_preserves_active_service_and_oldest_claim`, `test_original_backlog_finishes_within_bound_under_continuous_arrivals`, `test_three_claims_cannot_perpetuate_an_owed_memory_refusal`, `test_borrowed_headroom_uses_the_actual_refusal_reason`.
- **REQ-RECON-004:** Checkpoints acknowledge complete committed records and validated prefixes; rewrites cannot masquerade as appends.
- **REQ-RECON-005:** Parser incompleteness and unsupported content remain visible; supported current Codex records are indexed.
- **REQ-RECON-006:** Rewrites preserve equivalent derived inputs, invalidate different ones, and reset incompatible tail cursors.
- **REQ-RECON-007:** Activity, freshness, coverage, and runtime readiness are independently inspectable. Versioned index-migration phase, captured-scope progress, and applied migration version are part of this inspectable surface.
- **REQ-RECON-008:** Raw indexing progresses independently of model work; derived artifacts are generation-bound and repairable.
- **REQ-RECON-009:** Maintenance pause persists across client auto-start; poll mode reconciles all roots. Operator pause is distinct from versioned index-migration maintenance (REQ-RECON-013).
  The pause RPC takes the daemon's writer turn before setting the durable marker and returning `{"paused": true}`. No raw acknowledgement, captured-key settlement, or index-migration version advance is still in flight when the marker becomes visible. `reconciliation.paused` reports the live marker, including during storage maintenance.
  The server waits up to 29 seconds for the writer, leaving one second of the existing 30-second client silence budget to deliver the reply. If the wait expires, the RPC returns `APP_LOCKED` (-32000) and the CLI exits 1 with `LOCKED`. RPC `error.data` and CLI `error.details` carry `{"kind":"daemon_busy","phase":"pause_writer","retryable":true}`. The expired request has no later effect.
  Resume clears the marker without waiting for the writer and supersedes any pause already waiting. If a superseded request acquires the writer before its deadline, it returns the same error codes with `{"kind":"reconciliation_pause_superseded","retryable":false}`. Checks include `test_pause_confirms_only_after_the_raw_transaction_commits` and `test_maintenance_pause_survives_restart_and_read_clients`.
- **REQ-RECON-010:** Versioned historical index migration is eligible only when the package-declared durable `INDEX_MIGRATION_VERSION` is greater than the database's applied index-migration version. A package upgrade, schema-only upgrade, daemon restart, or parser-source hash change does not by itself start this migration. Fresh databases record the current version as applied and do not enter maintenance.
- **REQ-RECON-011:** Index migration updates Recall's derived index from the current transcript files. It does not modify those files. Current supported transcript contents are authoritative; the prior index snapshot and the recorded discrepancy record remain preserved, and only those documented historical differences may be accepted.
- **REQ-RECON-012:** Before mutating derived-index state for an eligible versioned migration, the daemon takes a consistent DuckDB and FTS-sidecar backup with an explicit complete manifest. New migration backups record canonical absolute references under the selected root and qualify before the first migration write; existing records are not rewritten. An incomplete or unqualified backup never authorizes mutation. Resume, inspection, transition and rollback requalify the original reference against the selected root before effects. Backup traversal and manifest/payload reads use pinned descriptors without following descendant links; manifest reads are bounded to 1 MiB and admit only regular `recall.duckdb` and optional `recall.fts.sqlite` inputs. Rollback copies those opened inputs without reopening source pathnames; foreign refusal leaves destination DB/WAL/sidecar unchanged. Same-schema migration rollback requires a unique failed-set archive outside automatic GC, retains post-backup data/config/markers/oracles and pinned inputs before effects, persists refusal before file replacement and leaves the restored active files non-authoritative until the per-item recovery ledger is settled. It never lowers the logical fence. The restored backup leaves the applied index-migration version unchanged; the copy itself grants no service or manual-release authority. Checks: `test_created_backup_remains_local_through_selected_root_spellings`, `test_foreign_backup_refuses_operational_readers_without_effects`, `test_invalid_input_refuses_before_destination_effects`, `test_restore_keeps_open_inputs_when_backup_directory_is_replaced`.
- **REQ-RECON-013:** **[RISK-HIGH — public status/recovery contract]** An eligible versioned migration runs in an explicit inspectable maintenance state, distinct from operator pause and from normal reconciliation. Status reports phase, target and applied versions, captured-scope counts, completed and remaining work, backup identity, timestamps, and errors. RPC/status remain usable for reads during this phase. Backup identity preserves the exact nonempty recorded `backup_path` (null for a null/empty record). `backup_path_present` is a confined observation: true/false for a qualified local entry, null for no recorded backup or an uninspected foreign/unqualified reference. Consumers distinguish those null cases by path nullness, without parsing its content. There is no additional scope field; presence and qualification stay outside migration identity and storage-plan digests. Only the selected data root is resolved to its canonical existing directory; relative records start there, and normalized absolute records must be contained component-wise. Relative traversal above the root, noncanonical absolute root aliases, every descendant symlink, NUL/unencodable records, paths over 4,096 encoded bytes or 256 slash-separated components are unqualified and never probed outside the root. The selected root itself may contain symlinks. Errors other than safe absence propagate rather than fabricating a presence reading. Checks: `test_backup_status_path_matrix`, `test_backup_absolute_containment`, `test_closed_database_copy_and_move_backup_identity`, `test_selected_root_binding_is_independent_of_record`, `test_ancestor_substitution_never_follows_replacement`.
  | `backup_path` | `backup_path_present` | Meaning |
  | --- | --- | --- |
  | null | null | No backup recorded. |
  | Exact nonempty string | null | Foreign/unqualified; presence uninspected. |
  | Exact nonempty string | true | Qualified local entry exists. |
  | Exact nonempty string | false | Qualified local entry absent. |

- **REQ-RECON-014:** Versioned migration is crash-safe: an interrupted run resumes only after its complete local backup qualifies, before concurrent raw scheduling or direct captured-key settlement. A foreign/unqualified reference refuses resume with a persisted failed-maintenance diagnostic, without captured completion or version advancement; status/stats/read RPC remain usable. A copied unfinished job requires separately authorized local backup/reference repair or selecting the original installation; no automatic relocation or override occurs. An admitted run resumes the same captured scope, does not redo already-verified captured sources, and does not treat transcript changes observed after capture as in-scope until the captured scope is verified. A captured source whose parse is a stable unsupported classification, with prior indexed history left intact, settles its captured key. A capture-limit park (`REQ-PARSE-035`) is such a classification: wherever migration completion is evaluated (`maybe_complete_migration`), captured keys whose sources are actively limit-parked under the current parser revision settle without modifying `session_state.indexed_at`, including parks recorded before this rule, because nothing reselects a parked source until its bytes or parser change (check: `test_capture_limit_park_settles_its_captured_key`). That settlement alone does not acknowledge the source as current, erase diagnostics, or replace history; currentness requires the complete committed boundary in REQ-LIVE-003. When a complete source inventory proves that an open captured pathname resolves to the same regular transcript under its current physical leaf spelling, the obligation follows that catalog path. The original capture count and backup stay fixed, including when multiple captured spellings converge. A successful reconciliation or current-parser limit park under the canonical spelling settles the open obligations bound to it (check: `test_migration_settles_captured_spellings`). Outside a running migration, captured-scope settlement is a no-op. Transient failures, malformed input, and other incomplete captures are not settled by this rule.
- **REQ-RECON-015:** The applied index-migration version advances only after the captured scope is verified for current-file fidelity, equivalent enrichment preservation, current keyword membership, and truthful coverage. Every captured key's effective source path must have been written successfully or received the history-preserving unsupported classification in REQ-RECON-014. Keyword verification covers the captured key and its effective catalog binding. Transcript changes after capture are then caught up by normal operation after maintenance exits. A failed or unverified run does not mark the version complete. Settling an unsupported captured key alone does not make that source current; REQ-LIVE-003 independently validates its committed boundary.
- **REQ-RECON-016:** Versioned migration has a separately declared overall runtime budget. The five-second exclusive-writer ceiling and the concurrent active-freshness gate do not apply inside this explicit maintenance phase. Correctness, equivalent enrichment preservation, current keyword membership, truthful coverage, and the 4GiB RSS ceiling remain in force. Relabeling ordinary backlog, discovery, rewrites, or checkpoints as migration to evade normal-operation floors is forbidden.

- **REQ-RECON-017:** Production pins an exact tested DuckDB engine and fixed storage target, never the moving `latest` alias. New databases use the selected format. Ordinary opens preserve existing format. Selection compares legacy, fixed v1.2.0, and relevant newer stable capabilities on owned populated copies, and demonstrates read/write/reopen/rollback compatibility for every retained supported runtime, including the rollback installation. Engine upgrades alone never trigger transcript reparse.
- **REQ-RECON-018:** Existing storage conversion is explicit inspectable maintenance with a complete consistent DuckDB/sidecar backup before mutation. The existing connection owner drains database work, safely closes the shared handle, attaches with the selected format, commits a legitimate durable maintenance-state transition, checkpoints, reopens and verifies persisted format identity. Diagnostic create/drop-table tricks are forbidden. Existing backup, migration, coordinator and recovery mechanisms own this path; resume retains captured scope and the original matching qualified local backup. Foreign/unqualified inspection, apply and direct transition refuse before transition connection, attempt increment or checkpoint; startup follows the same refusal policy. Checks: `test_foreign_backup_refuses_operational_readers_without_effects`, `test_delayed_foreign_admission_precedes_raw_scheduling_and_keeps_reads_usable`, `test_storage_interruption_resumes_original_backup`. Completion requires persisted format identity and any applicable index verification. Format identity remains distinct from `INDEX_MIGRATION_VERSION`. Recovery backup directories, including interrupted/incomplete artifacts, are retained independently of query-snapshot age-based garbage collection; retiring them requires explicit operator removal.

  Owned connections use automatic compression with Roaring excluded before any schema/data writes. Existing Roaring segments remain readable and writable; opening a database does not schedule a historical codec conversion or fence ingestion. Compaction applies the same policy and verifies a closed/reopened replacement has the expected table counts and no Roaring segments before publication. Existing fixed-header maintenance remains separate; while its explicit operation is active every RPC database writer obeys storage-maintenance admission. Status marks its frozen observation only while running, then returns current state with the terminal error, if any. Checks: `tests/test_services/test_runtime_codec.py`, `tests/test_services/test_storage_rpc.py`, `tests/test_services/test_compaction.py`.

- **REQ-RECON-019:** Storage/write simplification preserves keyword visibility, row identity, ordering, no-op behavior, equivalent enrichment and recovery. Duplicated batching/change detection/checkpoint policy is consolidated where measured evidence supports it. Retained engine workarounds have a current reproducer and removal condition near authoritative code/tests. Behavior-preserving refactoring remains separately verifiable from behavior changes; no broader logical-schema or public-contract redesign is implied.
- **REQ-RECON-020:** The repository harness provides reusable small and populated performance checks for first indexing, append, rewrite, no-op reconciliation, checkpoint, keyword/vector search, freshness, RSS, WAL and database growth. Evidence records source/relevant dirty state, environment and input identities, all samples and predeclared tolerances. Short comparisons use at least three fresh processes and report median and worst sample, never acceptance by fastest sample. Future DuckDB engine/storage upgrades repeat the documented comparison and applicable correctness/durability gates. Existing hard floors remain mandatory.
- **REQ-RECON-021:** A dated human performance exception may authorize one identified local rollout candidate despite named measured latency failures. The exception records the exact measurements and preserves their raw red outcomes; it does not create a new threshold, excuse unmeasured regression, change timeouts, or waive correctness, durability, resource, readiness/responsiveness, freshness, fairness, corpus fidelity, discrepancy-record retention, or recovery gates.
- **REQ-RECON-022:** A dated human resource exception may authorize one identified candidate, local rollout, PR, and release despite named measured RSS failures. It preserves the observations as raw failures, keeps memory measurement and reporting mandatory, and creates no replacement threshold. Every unexcepted correctness, durability, backup/rollback, readiness, responsiveness, freshness, fairness, discovery, corpus fidelity, discrepancy-record, recovery, installed-host, CI, and publication gate remains required.
- **REQ-RECON-023:** A dated human migration-read exception may authorize one identified candidate, local rollout, PR, and release despite commands hanging or timing out only while installed historical reconciliation is running. Raw timeouts remain reported. The exception changes no runtime/client timeout and creates no numerical replacement ceiling. Migration completion within its declared overall budget, integrity, current-content fidelity, recovery, all post-migration host tasks, normal-operation responsiveness/freshness, CI, and publication verification remain required.
- **REQ-RECON-026:** When no transcript observation or derived total has changed, periodic reconciliation performs no per-source writer update. Inventory walks may read the durable catalog once per root and persist bounded scan state; usage rollups update only differing totals; an idle raw scheduler waits for a relevant edge with a bounded eligibility rescan. Periodic work must not grow with tick count or create writer work proportional to the total unchanged corpus.
- **REQ-RECON-027:** Repeated scalar binding in a raw commit must not repeatedly probe an unavailable optional pandas installation. The fix must not place a `None` sentinel in `sys.modules` and must not add pandas solely as a workaround without measurements showing that dependency to be the simplest viable design. A red-then-green import-probe reproducer and three fresh-process large-commit samples prove the failed imports are gone without a CPU regression.
- **REQ-RECON-029:** A parked unsupported file stores a bounded diagnostic payload (`kind`, `detail`, `byte_offset`; at most 32 records, detail truncated at 160 characters; any record that stopped a capture is listed before the unsupported ones). `reconciliation.unsupported_summary` aggregates those parks by source and detail, with a file count and at most three sample paths per group, at most eight groups, and an explicit truncated flag when the catalog page or group list is cut. A kind-only payload from an older daemon is reported as detail omitted, not invented. Daemon startup reopens parks from an older parser through the writer (REQ-RECON-033), including opaque diagnostics and short committed boundaries. The next raw commit rewrites the payload and acknowledges the supported content past the record (REQ-INDEX-025). Parser identity controls retry eligibility under REQ-RECON-033, including detailed complete parks; raw scheduling itself performs no reopen write (REQ-RECON-026). A reopened file re-parks with its diagnostic visible. A parked source whose committed generation and acknowledged offset reach the observed file size counts as current, leaves pending, and does not block raw or keyword readiness; unacknowledged bytes, mismatched generations and blocking errors still do. The unsupported count, notices and summary remain visible independently of currentness. Held by `test_unsupported_source_currency_tracks_its_committed_boundary` (real DuckDB and transcript, caught-up and torn-tail cases).
- **REQ-RECON-033:** Every unsupported park stores the parsing adapter's current normalization fingerprint in its existing diagnostics payload. At startup, present unsupported parks with an absent or different fingerprint become eligible for one retry through the writer; no supported source is re-queued. A successful retry clears its diagnostic, while a still-unsupported retry records the current fingerprint and stays parked across restarts, even with a short committed boundary. Interrupted attempts remain eligible and rejected captures follow ordinary failure backoff. A park for an unterminated tail (`incomplete capture`) stores the same fingerprint and is retried by the same rule: builds up to 0.50.9 could park a source that had grown while they read it, leaving bytes unread or a read generation unclaimed, and nothing else offers such a file again. A malformed-record park is not retried, since every parse stops at that record until the bytes change. No schema or index-migration version changes. Checks: `test_a_park_an_older_build_left_behind_its_source_is_read_at_startup`, `test_a_line_left_unfinished_is_reread_once_per_parser_build`, `test_parser_upgrade_retries_detailed_parks_without_reparsing_supported_sources`, `test_still_unsupported_reparks_once_per_parser_build`, `test_reopen_retries_legacy_parks_but_not_current_parser_or_missing_sources`.
- **REQ-RECON-034:** An observed change to an already-captured session may be coalesced before raw commit and is committed within 10 seconds (quiet window at most 5 seconds, maximum window at most 10 seconds, both bounded by `daemon.debounce`), keeping normal active freshness within `BRIEF.md`. Readers of session content (`search`, `show`, and `live`) first save recent writes the daemon knows of when the read arrives—noticed writes, held lines, and sessions being saved because of either (most-recently-written first, bounded per read on the event loop, or scoped to the requested `--session` or `--project` first via one batched lookup)—for up to 1 second before serving their read, with no overhead when nothing is outstanding; any waiting sessions not committed within that budget remain pending for their normal tick. Finding which sessions to save spends the same second. Neither that lookup nor the save decides whether the read is answered: a session that cannot be saved stays pending and does not keep the other sessions from being tried. It counts as waiting in this read and in later ones while its last write is recent, within `daemon.live_idle_threshold`; after that the notice about an aged backlog and `daemon status` speak for it. A transcript the daemon knows to be gone never counts. A failure the catalog has recorded is not tried again by reads before its retry time or a newer write. Only a fatal database error still fails the read (REQ-RESIL-011), and `show --fresh` keeps its error for the session it names. Historical catch-up waiting for its turn is never waited for, counted, or named there (existing keyword-search readiness guidance speaks for it), while a session with both history and a recent write counts as recent. For `--project` and `--source`, the sessions in scope are found among all waiting ones before any cut: observed writes from memory, and noticed paths past the per-read event-loop bound by one catalog lookup. When a recent write could not be placed inside or outside the scope, `flush_incomplete` carries `uninspected_waiting` and `search` says that some waiting sessions were not checked; old files waiting their turn and folders not yet walked never cause that. Neither `live` nor `live --fresh` first-indexes a transcript the catalog has never stored, while `search` may when that transcript was written just now. `live` counts after its read, from the roster it read, only the rows of the returned page that are not current; its `waiting_sessions` is that count, and a page with none of them behind has no note. Its text rows show byte lag alone (`lag=<size>` or `lag=?`) with no time, its note names only that count and no time, and the `--fresh` command in the note carries every option that chose that page (`--all`, `--source`, `--project`, `--session`, `--host`, `--limit`, `--cursor`, shell-quoted where needed). A note that advises repeating a search says to do so in about 10 seconds. When a reader flush ends with in-scope sessions still waiting, the daemon emits a `flush_incomplete` notice naming the exact waiting count on stderr for `search`, `show`, and `live` (silent when none wait and never emitted for `list` or `stats`), while `show`/`live` JSON continue to report per-session `freshness` and `daemon status` exposes `reconciliation.coalesced_pending`. A search naming one session checks that transcript once against its stored boundary as `live` does, even without a watch event. Other searches skip this check. In `search`, when lines may be missing (the named transcript is unreadable or missing, its stored copy may be behind, or `flush_incomplete` or `recent_writes` applies), stderr emits one note naming what is missing and what to do (`run the search again`, or `recall show SESSION --fresh` for one session) and omits the general zero-hit advice when nothing was found. A file-specific note takes precedence, advises checking access for a missing or unreadable file, and is shorter when there are matches. Search results and exit codes are unchanged. Readers of lists, aggregates, and daemon status (`list`, `stats` and its subcommands, `daemon status`) do not trigger a flush and may lag by up to the 10-second coalescing window, while `daemon status` reports waiting sessions as ordinary pending work rather than retries or errors. Maintenance pause blocks both coalesced commits and reader flushes until resumed, and graceful shutdown flushes waiting coalesced updates within a bounded window while leaving any remaining observations durable in `source_files` for recovery on restart. Checks: `tests/test_services/test_commit_coalescing.py`, `tests/test_cli/test_search_progress.py`, `tests/test_cli/test_search_guidance.py`.
- **REQ-RECON-028:** Reconciliation status reports `index_only_sessions`, a per-source count of this host's indexed sessions whose transcript no longer has eligible configured-catalog backing. A session counts as backed when any indexed row with the same source session identity maps to a present, non-missing catalog file, so a transcript that was only moved and indexed again under its new path is not counted as lost. Rows attributed to another host are excluded. The text summary appends `index_only_sessions=<total>` to its `reconciliation:` line when the total is nonzero. The count describes history without configured-catalog backing, including lost discovery eligibility; it does not prove physical deletion or that Recall holds the only copy. It is not an actionable per-command warning, so no status notice renders it.

- **REQ-RECON-030:** A configured or default source root whose stat reports `FileNotFoundError` completes as an empty inventory scope for readiness. It remains listed in `coverage` with its configuration and `available=false`; absence never authorizes deleting indexed history. Permission errors, non-directory roots, and other scan failures remain incomplete, preserve prior membership, and block readiness. Text daemon status names every root with incomplete inventory, a scan inherited from a previous process, or pending files, with the recorded errors or the scan/pending reason. Live RPC coverage exposes `scan_current_process` per root; disabled roots need no scan, and enabled roots require this process's own observation before readiness. A root that appears later is inventoried without restart by periodic reconciliation; watch mode also retries its structural watch on discovery ticks (REQ-DAEMON-078).

- **REQ-RECON-031:** A bounded source-wide scope follows relative, absolute and
  chained directory links, including external targets. Canonical directories are
  visited once, so resolvable cycles terminate; dangling links, unresolvable loops,
  inaccessible targets and exceeded limits leave the entire source incomplete.
  An absent top-level root remains an empty scope under REQ-RECON-030. Source plus
  canonical pathname remains one catalog identity; hard links at different paths
  remain distinct. Canonical roots are deduplicated and sorted: the first root
  reaching a directory or eligible file owns it. Counts partition this ownership.
  File-link exceptions retain encountered-name eligibility without admitting their
  siblings. Sidecars belong beside the resolved transcript. Captured directory
  identities and link topology are revalidated before absence settles; a mutation
  leaves coverage incomplete and periodic inventory retries. A plain Codex
  representation absent beside a compressed rollout in the listing is checked
  by name before coverage settles, including when directory timestamps match.
  Incomplete scans may admit content but cannot transfer old ownership or finalize
  absence. Complete scans reconcile catalog membership in pages, including formerly configured roots;
  losing the final route marks the file missing even if its target still exists,
  without deleting history or invoking physical-move proof. Retained/reassigned
  targets preserve generations, IDs, cursors and equivalent derived rows. REQ-INDEX-027
  continues governing proven physical moves, including stable IDs at this base.
  Initial ceilings per source scan are 1,024 configured roots, 100,000 canonical
  directories, 100,000 file-link targets, depth 256, 65,536 entries per directory,
  and 2,000,000 examined entries across construction and streaming. Entries are
  bounded before sorting; iterators close before descent. Inventory chunks default
  to 128 and never exceed 256. Cancellation is checked between entries/batches;
  diagnostics retain at most 32 samples of at most 256 characters and name source,
  root and exceeded limit. Checks: `test_source_roots.py`, `test_reconciler.py`,
  `test_moves.py`, `test_reconciliation_public.py`, and
  `test_plain_representation_appearing_after_listing_fails_revalidation`.
  Populated resource floors remain required. **[RISK-HIGH — public discovery/coverage]**
  Human approved #151 plan revision 1 and the source-path schema amendment on 2026-10-23; normalization and
  historical repair remain outside this change.

- `REQ-LIVE-015`: Watch routing uses canonical component membership and configured
  provenance, including directory delegation. Known unreadable or catalog-missing retained rows stay non-current in a fresh
  roster and are excluded from catch-up; a read cannot reacquire eligibility that
  only inventory owns. Catalogued notifications retain their
  source identity; every eligible source may claim an uncatalogued target. Watch
  mode deduplicates external delegated structural targets, omits descendants of
  covered targets, caps additional delegated watches at 1,024, refreshes topology
  on discovery ticks, and removes its stale watches. Failed/excess watches expose
  existing runtime diagnostics and fall back to complete periodic inventory; missed
  events and old mtimes never prevent discovery. Content subscription limits remain
  unchanged. Checks: `test_watcher_integration.py`, `test_reconciliation_public.py`;
  native macOS watch/resource qualification remains unchecked in Linux evidence. Structural directory/link creation, moves and deletion wake inventory without waiting for the periodic interval. A bounded generation notice blocks readiness until a covering inventory settles it; a change arriving during that walk remains pending. Diagnostic samples reserve space for the short reason before bounded root/path context, so long configured roots cannot hide the limit or IO failure class. Checks: `test_native_directory_link_changes_notice_old_transcripts_without_a_discovery_tick`, `test_structural_notices_survive_an_inventory_that_started_before_the_change`, and `test_long_roots_preserve_failure_reasons_within_the_diagnostic_bound`.

- 2026-10-23 — Directory links deliberately placed under configured roots delegate
  external content to the originating parser, including its configured enrichment
  backend. The local account and its chosen links are trusted; malformed input,
  IO failure and ordinary filesystem changes remain operating failures. This is
  eventual reconciliation, not an atomic snapshot or a filesystem access-control
  boundary against hostile local accounts. **ratified (human, #151 plan revision 1)**

- 2026-11-03 — Migration backup strings are metadata, not access authority.
  D1 option B extends null presence to foreign/unqualified paths without another
  field; D2 refuses foreign/unqualified resume, inspection, transition and rollback.
  The selected root defines the installation; descendant links are not delegated
  backup access. **ratified (human, #257 plan revision 3)**. Native Linux syscall
  evidence and external consumer qualification remain unchecked by macOS evidence.

### Invariants and non-goals

The daemon never reports readiness before its RPC/status contract is usable, never lets historical work starve recent or finite work, and never trades correctness for a latency result. Resource bounds named as ceilings are hard except for an exact candidate covered by a dated REQ-RECON-022 human decision. Schema migration, versioned index migration, and concurrency behavior are high-risk and require real database/crash-barrier evidence. Public CLI/RPC contracts require contract evidence. Parser behavior is specified by the ingestion worker's parser SPEC.

The domain is readable, supported transcripts under configured roots, including old imports, resumed sessions and supported subagent paths. Missing or unreadable roots, unsupported records and disappeared sources remain accounted limitations. Missing sources never authorize deletion of indexed history. A finite stable source converges; active sources advance through finite complete prefixes.

Versioned historical index migration and normal reconciliation are separate acceptance paths. Migration mutates only derived index state. Transcript files are never inputs for in-place edit. Normal-operation responsiveness, freshness, fairness, writer occupancy, and checkpoint bounds remain required against a populated database, including ordinary historical discovery and genuine rewrites. A checkpoint deferred by an active transaction holds non-active raw admission while captured active appends remain eligible; a refused history slot cannot block their selection (REQ-RECON-003). WAL pressure at 192 MiB still blocks all raw work. Successful maintenance releases the deferral; selection retries the retained slot before resuming ordinary rotation.

Non-goals are another storage engine, broker, distributed scheduler, new harness-control features, rebuilding unchanged embeddings, remote deployment, converting DuckDB storage format as a prerequisite for either path, and treating every package upgrade or restart as a historical reparse.

### Amendments to existing contracts

The following clauses replace the conflicting behavior in earlier sections and their acceptance items; unrelated clauses remain in force.

- `REQ-INDEX-010/011/012/015/016`, `REQ-DAEMON-030`: append-only parsing is an optimization whose precondition is a verified complete-prefix digest and compatible parser normalization checkpoint. Legacy byte offsets alone confer no trust. Arbitrary rewrites, shrink, absent trusted checkpoints and per-source parser-revision mismatch require full reconciliation of that source under the path that owns the work. Adapters without proven resumable normalization use full parsing. `next_byte_offset` acknowledges complete committed records only. Prefix verification may read all prior bytes; the earlier acceptance requiring only new bytes to be read is replaced by this verified-prefix contract. Source-aware token merging remains required when resumable normalization is used. A parser-source hash change does not by itself start versioned historical index migration or suspend normal-operation floors; only `INDEX_MIGRATION_VERSION` (REQ-RECON-010) does that.
- `REQ-INDEX-002/003/018`: discovery compares durable source observations: file identity, nanosecond ctime/mtime, size and declared sidecars. Matching size/mtime alone cannot establish currentness. The device number is recorded but is not content: a volume renumbered by a reboot or remount updates the stored device without making its sources pending (#418). Enumeration and hashing occur outside the writer lock. The parser revision is not an observation: a new parser build neither re-queues an unchanged supported source nor makes its indexed content stale in freshness reports. It gates checkpoint resume (REQ-INDEX-025), so a supported source re-parses in full the next time its content changes. Unsupported parks alone retry once per changed parser identity (REQ-RECON-033). Rebuilding indexed history for a parser change is a versioned index migration (REQ-RECON-010), declared by the change that needs it (decided 2026-10-06).
- `REQ-RECON-024`: Raw source admission bounds concurrent preparation, and no source may be refused admission forever. `FairScheduler.select` retains a refused slot while serving admissible alternatives (REQ-RECON-003). A source whose reservation exceeds its preparation budget has exclusive oversized ownership and may coexist with ordinary claims in either admission order; two oversized preparations cannot run together, and only one historical preparation runs at a time. For an ordinary preparation-refused owed candidate, admission charges total existing shared occupancy plus the proposed borrow against the budget remaining after its reservation. Incompatible active work may pause until pre-existing blocking claims finish, at worst for their remaining lifetimes, with no fixed wall-clock bound; continued borrowing cannot prolong that drain. Checkpoint-only deferral holds no memory headroom. Checks: `test_three_claims_cannot_perpetuate_an_owed_memory_refusal`, `test_borrowed_headroom_uses_the_actual_refusal_reason`. Such an oversized claim already exceeds the budget on its own, so it is not also charged against it: every other source is admitted as if it were absent, which keeps the active-protected slice available to live sources for the length of its preparation. Rationale: four codex transcripts of 143-301 MiB reserved 574-1204 MiB against a 512 MiB budget, refused every turn, and wedged raw reconciliation for the life of the daemon -- 1,376 scheduling calls with zero commits and 9,607 sources pending; charging one of them to the shared budget instead refuses every `live`/`show --fresh` refresh until it commits.
- `REQ-RECON-025`: A requested path waits on the shared scheduler, so its wait is bounded by scheduler *progress* rather than by a fixed duration: any turn the scheduler serves renews the budget -- this caller's or another worker's -- as does a preparation claim in flight, and a scheduler that neither serves nor prepares anything within the bound must fail the request with a message naming the path, the elapsed bound, and where to inspect reconciliation state. A requested index must never wait indefinitely on work the scheduler will never do, and never on work that is not its own: a plain incremental `recall index` waits only for the sources whose pending state its own observation created or advanced, hands every source that was already pending when it observed it to the shared drain, and returns a summary carrying the backlog still pending and the sources served in the last minute. A request whose per-path options must ride with each source -- `--full`, `--recreate`, `--since`, `--project`, `--root/--host`, `--context` -- keeps waiting for every source it observes, because those options exist only while it is in flight. Rationale: a plain `recall index` against a 6,515-source backlog blocked for the whole drain to report work the daemon was already doing, and a background worker's 300 MiB parse made a truthful wait read as a wedged scheduler.
- `REQ-INDEX-013`, `REQ-DAEMON-049`: asynchronous complete inventory replaces catch-up-before-discovery ordering. All pending paths share the fair coordinator; newest-first preference does not override reserved historical service. Subscription capacity never bounds source coverage. Versioned index migration (REQ-RECON-010..016) is a distinct maintenance phase that uses the same coordinator and catalog rather than a second work queue; it must not be used as a label for ordinary pending work.
- `REQ-RECON-001/002/019`: periodic reconciliation looks at every configured root `min(daemon.interval, 30 s)` after the previous look ends; the 30 s cap keeps old-mtime imports, which no event has to announce, inside the discovery floor. A source's first look, and one at least every hour, is a complete inventory walk. A walk leaves a view of the source in memory: its directory listings. A later look reads the present transcripts from the catalog—reusing the prior snapshot while the database's write generation and epoch are unchanged—lists again only directories whose own facts changed, compares the two both ways, and compares each transcript and its sidecars with the filesystem; it observes only transcripts that the catalog does not hold as present or that differ from their row. The view retains per-transcript prepared checks keyed to the catalog row and settled directories they were made from, while reusing the catalog snapshot only while the database's write generation and epoch are unchanged; any database write advances the connection owner's write generation and forces a fresh catalog read, and any changed row or directory evicts its prepared check without requiring catalog writers to notify the view. A directory changed within 2 s of being listed is listed again, so a coarse filesystem clock cannot hide a second change. A view is never changed: a look replaces it. Looks are made one at a time, and only a look that began from the view's present directories may replace them. A walk leaves one only when the look can answer every question the walk does: nothing but folders that cannot be read kept the scan from complete, the tree holds no symbolic link and no directory named like a transcript, and a complete walk left no departed transcript present. A folder that is there but cannot be read (or a configured root that is not a directory) hides only what is under it: its scan stays incomplete, so nothing under it or elsewhere is marked missing, and the view covers the rest. The view keeps the present transcripts such a walk did not find as unproven, and a look does not ask for a walk over them. Each look tries only the unreadable folders again, and one that can be read, or is gone, asks for a walk, which catches up its sessions. A capture under an unreadable folder fails as unreadable, never as absent, and does not walk the source. `reconciliation.unreadable_folders` in `daemon status` gives the count and first path from the last walks, and text status names them. A present transcript under the source's roots that no directory lists, or one cataloged under another root than the one that lists it, asks for a walk; transcripts cataloged under other roots, as `recall index --root` does, are not looked at. Any other source is walked every period, and the log names the reason once, until it changes. A view holds the entries its walk refused: each look tries them again, and records only a refusal that differs from the recorded one. A view rests on the scan that made it: when a root's latest scan record is another scan's, or began before the daemon did, the source is walked in the same look. Only a walk may conclude that a source is absent. A removed name, a link, a replaced directory, one that became unreadable, a refused entry the last walk did not meet, a failed capture or any other error ends that source's view and walks that source in the same look, and leaves every other source's look as it was. A replaced database or changed source configuration ends the views. A reported directory change asks for a look at directories alone, at most once a second. Transcripts whose catalog row was written within `daemon.live_idle_threshold` are compared with that row every second whether or not an event named them. Root scan records are written by walks, so their times are those of the last walk. A walk reads each root's present catalog rows once and hands the writer only the sources whose observation would change them: new, changed file identity, marked missing, or catalogued under another root. A walk over an unchanged root therefore writes only its scan record. After every enabled root of a source completes, paged canonical membership establishes eligibility (REQ-RECON-031); counts alone never prove membership when aliases or topology changes are possible. Missing includes both physical absence and loss of the final configured route. Only physical absence is offered to existing move proofs; detached readable targets are never departed predecessors. The shared raw drain idles the same way: after a turn that finds nothing eligible, it waits for source activity, a newly catalogued source, a released claim, a request left to the drain, a resume, or lifted write pressure. Work that becomes eligible with time alone, such as an expiring retry backoff, is served at the earliest retry deadline among the sources the scheduler could serve: a claimed source or one outside the configured roots neither sets nor hides a deadline. The deadline is compared with the wall clock at least every 5 s, so host sleep and clock steps delay it by no more than that. With no deadline, the drain rescans after 300 s. A turn that leaves due work unserved, that a pause refused, or that failed is tried again within 5 s.
- `REQ-INDEX-014`, `REQ-INDEX-021`, `REQ-CTX-004/006/020`: raw supported conversation/tool content and keyword progress are independent of model preparation. Equivalent effective derived inputs retain enrichment, including across positional shifts. Changed conversations with legacy context lacking dependency provenance cannot reuse summaries solely by ID. Derived writes bind to content/input generation; required backend failures are visible without disabling historical reads or status.
- `REQ-LIVE-001/002`: observed writes and available process marks determine activity independently of indexing success and subscription capacity. The roster exposes pagination/truncation and incomplete filtered coverage where an unindexed path has unknown metadata; absent metadata cannot prove filtered absence.
- `REQ-LIVE-002/007/009`: structured `live` output is a version-2 object with `schema_version`, `watching`, `sessions`, `next_cursor`, and `coverage`. `--fields` projects session fields inside this envelope; coverage and continuation survive projection. Local `--cursor` resumes a bounded page; activity changes between calls may reorder the roster. Fleet returns per-host observation, coverage and continuation plus explicit global truncation; legacy array-only hosts have unknown coverage. A combined fleet cursor is not supported; continuation is per host. `daemon status --limit/--cursor` pages durable source coverage (default 10 rows per `REQ-DAEMON-075`). Default offline status explicitly marks runtime coverage unavailable; an RPC pagination error cannot silently fall back to a different local page. Socket admission EAGAIN/EWOULDBLOCK instead returns the RUNTIME/exit-1 busy error with `details.kind=daemon_busy`, `phase=connect`, and `retryable=true` (REQ-CLI-027). Retry a new invocation; no automatic retry or offline read occurs.
- `REQ-LIVE-003`: currentness requires validated catalog progress through the complete captured source boundary. Partial tails, blocking diagnostics, mismatched generations, and never-indexed sources (`committed_generation = 0` or no committed catalog row) remain non-current, the last with limitation `not_yet_indexed`. `lag_bytes` counts from the acknowledged boundary (`committed_offset`), not from the size the last parse observed, so a source stalled on a malformed record reports every byte past its last acknowledged record as lag. `live --fresh` catches up already-indexed behind rows on the page and is bounded by the responsive-read floor (2 s); it does not first-index. `show --fresh` remains the one-session write, bounded by `live.fresh_timeout`. Fresh writes are coalesced through the fair coordinator.
- `REQ-LIVE-004/011`: cursors include a content epoch. Verified appends preserve it; semantic rewrites return a structured reset requirement and close follow explicitly. Fresh/follow use coordinator commit notifications; explicit fresh calls cannot bypass fairness or duplicate jobs. The earlier direct `index_single_session` debounce-bypass requirement is replaced.
- The earlier Decisions deferring a maximum debounce, relying on live membership for coverage, or accepting silent filtered absence are superseded within this reconciliation contract. Quantitative acceptance targets are the named floors in `BRIEF.md`.

### Acceptance

- [ ] REQ-RECON-001 through REQ-RECON-027 satisfy the mapped QA gates in `RECONCILIATION_QA.md`; any REQ-RECON-021/022/023 exception is recorded separately from its raw verdict.
- [ ] Complete inventory accounts for old imports, missed events, overflow, retries, unsupported sources and missing roots; continuing arrivals and appends satisfy the declared fairness bound under normal operation.
- [ ] Real parser/database rewrite, partial-record, crash and concurrent-generation regressions preserve exact supported semantic content and valid derived inputs.
- [ ] Public status, bounded live/tail/follow, pagination, cursor reset, persistent pause, and index-migration phase/progress tasks pass on the assembled daemon.
- [ ] Schema 24 through current schema applies on a retained host clone. Versioned historical index migration and normal daemon operation pass as separate paths: migration verifies the captured source scope, backup/resume/rollback, and overall runtime budget without applying the five-second writer or concurrent active-freshness floors; normal operation then verifies responsiveness, freshness, fairness, ordinary historical discovery, genuine rewrites, and checkpoints against the populated database.
- [ ] Full local checks, the driver-executed ten-task objective operator charter defined in `RECONCILIATION_QA.md` (<=30 minutes), both split clone paths, and the installed-host gate pass on their recorded artifact identities.

### Risk tags

- **[RISK-HIGH] Versioned historical index migration**: additive durable applied-version and in-flight job state, consistent backup before mutation, crash-safe resume, verified completion, and rollback on a populated database. Requires real database/crash-barrier and full captured-scope evidence; not a schema-only DDL change and not a DuckDB storage-format conversion.

### Decisions

- 2026-09-08 — The reconciliation requirements and execution-based QA are authorized. **ratified (human)**
- 2026-09-08 — The prior unlimited-debounce decision is superseded: continuous appends have a 10-second maximum coalesce window and finite captures yield. **provisional (driver)**
- 2026-09-09 — Current supported transcript files are authoritative. Preserve the prior index snapshot and the recorded discrepancy record; only those documented historical differences may be accepted. **ratified (human)**
- 2026-09-09 — Versioned historical index migration during daemon upgrades is separate from normal daemon reconciliation. Migration updates the derived index from current transcript files and does not modify those files. Eligibility is a durable `INDEX_MIGRATION_VERSION`, not every package upgrade or restart. This split supersedes the combined recovery/performance gate and the storage-format-first proposal; that hypothesis remains evidence, not a prerequisite or presumed fix. Prefer existing migration and coordinator mechanisms. **ratified (human)**
- 2026-09-09 — Overall index-migration runtime budget is 4 hours (14400s) for the reference corpus. The five-second writer ceiling and concurrent active-freshness gate do not apply during that explicit maintenance phase. **provisional (driver)**
- 2026-09-11 — A stable unsupported parse with preserved indexed history settles its captured migration key so versioned migration can finish. The catalog row stays pending with `last_error=unsupported` until the source or parser changes. This does not index unsupported content, replace history, or waive current-content/freshness floors for supported sources. **provisional (driver)**
- 2026-10-16 — An unsupported record no longer stops a live transcript (#86, option a). The capture acknowledges it and the supported records around it publish whenever no indexed message or tool call is dropped; the source stays parked `unsupported` with its diagnostic, and every append to it takes the full reference parse instead of a resumed suffix. Unsupported content itself is still not indexed. **provisional (driver)**
- 2026-09-09 — `live --fresh` is a roster catch-up, not a first-index. It refreshes only already-indexed behind rows (`committed_generation > 0`) and is bounded by the responsive-read floor (2 s). Never-indexed rows stay `current: false` with limitation `not_yet_indexed`; first index remains the fair coordinator's after resume and inventory. `show --fresh` remains the one already-known session write, bounded by `live.fresh_timeout` (10 s). Do not lengthen the operator RPC deadline or `live.fresh_timeout` to hide first-index cost. This supersedes treating `live --fresh` as indexing every behind row on the page. **ratified (human)**

- 2026-09-10 — The user authorizes explicit backed-up storage-format modernization, scoped storage/write simplification and reusable performance checks, superseding the earlier storage-conversion exclusion. Exact engine and fixed format are selected from current capabilities and owned populated evidence; v1.2.0 is a comparison point. Real-DuckDB backup, interruption, resume, rollback and connection-ownership evidence remain required. No broader logical-schema/public-contract redesign is authorized. **ratified (human)**

- 2026-09-10 — Select exact DuckDB1.5.5 and fixed storage `v1.2.0`, based on the owned-populated legacy/1.2/1.4/1.5 comparison and real interoperability with checkout1.5.2 and staged/rollback1.5.5. Newer formats expose DICT_FSST but show no measured workload benefit;1.5 has first/rewrite samples above5s. The fixed target retains the modern engine independently. All final floors still require evidence bound to the selected candidate. **provisional (driver)**

- 2026-12-08 — Upgrade the pinned engine from DuckDB 1.5.5 to exact DuckDB `2.0.1` while keeping fixed storage `v1.2.0` and logical schema 44, to include `duckdb/duckdb#25771` ("Fix index entry loss during shutdown checkpoint") and eliminate WAL-replay + shutdown-checkpoint ART secondary-index entry loss (#366). Default `[fts] backend = "sqlite_sidecar"` retains full bidirectional downgrade compatibility with v0.50.3 (DuckDB 1.5.5). For legacy `[fts] backend = "duckdb"` (`REQ-FTS-SIDECAR-015`), DuckDB 2.0.1 rewrites `fts_main_*` to its 2.0 layout, so downgrading to v0.50.3 requires either starting the v0.50.3 daemon once (which rebuilds `fts_main_*` at startup) or restoring a pre-upgrade matched backup before offline compaction/repair (`docs/storage.md`). Populated-corpus daemon quality floors (`BRIEF.md`: idle CPU, write bound, RSS) remain unqualified for DuckDB 2.0.1 until measured on a populated corpus; small-corpus synthetic benchmark runs do not establish them. **ratified (human, 2026-12-07T18:30Z & 2026-12-08T16:11Z)**

- 2026-10-17 — A parked unsupported source is current once its committed generation and acknowledged offset validate the complete file, with the diagnostic retained as a content limitation. It leaves pending and permits readiness; unacknowledged bytes remain non-current. Supersedes the 2026-09-11 pending semantics. **ratified (human, 02:51Z)**

### MLX reusable buffer budget

- `REQ-SEM-018`: The MLX embedding backend sets its process-wide Metal buffer cache limit before model loading, independent of physical host RAM and model size. Its allowance is one eighth of the 4 GiB whole-process budget remaining after the default 2 GB DuckDB buffer allowance (286,870,912 bytes). The shared core budget supplies both defaults. The other seven eighths remain for live MLX tensors, native engine allocations, Python, FTS and libraries; the cache limit alone does not bound total process memory. Explicit DuckDB overrides retain their existing semantics. Smaller cache capacity may increase buffer allocation work; populated backlog drain with concurrent vector/hybrid search must meet the existing resource floor and stay within 20% of matched baseline drain time. Existing daemon diagnostics report `telemetry.backend.cache_limit_bytes` beside sampled MLX active/cache/peak bytes and their timestamp. The configured cap is not an observed peak, and allocator counters are not whole-process RSS or physical footprint.

- `REQ-SEM-019`: MLX BERT inference compiles encoder layers after quantization and evaluates each layer before constructing the next layer's work, bounding simultaneously live intermediates to one encoder layer. BGE-small admits at most 8,754 padded token cells per forward pass: one quarter of the shared 4 GiB process budget remaining after the decimal 2 GB DuckDB allowance, reserving 64 KiB per padded token. Inputs are grouped by token length, padded only within each run, and results return in caller order. A real cached-model regression checks fully padded batches against the 573,741,824-byte native MLX allocation allowance and compares batched vectors with singleton inference. This bounds inference working sets independently of reusable Metal cache; it is not a total-process allocator limit. Populated concurrent qualification remains required. Linux ONNX capacity and DuckDB default/clamp semantics retain their existing policies.
- `REQ-SEM-020`: A companion holds a vector in every field whose input is nonempty (`has_non_whitespace`; message `content` and `thinking`, tool-call `bash_command`) unless its target has a `semantic_repair_queue` row. Queue membership follows the companion's state after each write, in the same transaction: a write that leaves a nonempty input beside a NULL field queues the target, and a write that leaves only empty inputs beside NULL fields removes any queue row. Each queue row is classified when it is written, in that transaction: an input whose conservative estimate (`REQ-ADAPT-020`) exceeds the exclusive admission limit gets `excluded_reason`; any other input is queued. When one input of a message changes while its sibling field holds a vector, the writer sets only the changed field to NULL and keeps the sibling vector unchanged. While a target has a queue row, no write removes its companion except deletion of the target: a write that would otherwise delete it sets each changed field to NULL and reclassifies the queue row against the new input. One module owns every companion and queue-row write outside session and target deletion. It refuses NULL beside nonempty input without a queue row, and moves and copies carry queue rows with their companions in the same transaction. Checks: `test_req_sem_020_one_field_edit_keeps_sibling_and_queues`, `test_req_sem_020_edit_to_empty_field_is_not_queued`, `test_req_sem_020_queue_rows_are_classified_on_write`, `test_req_sem_020_edited_excluded_tool_stays_excluded`, `test_req_sem_020_edited_excluded_message_stays_excluded`, `test_req_sem_020_queued_target_keeps_companion_on_context_change`, `test_req_sem_020_writers_never_store_unqueued_null_beside_text`, `test_req_sem_020_moves_and_compaction_carry_queue_rows`.

- `REQ-LIVE-013`: A fresh request normalizes and deduplicates at most 256 paths,
  observes newly owned paths as one bounded batch, and waits for the captured
  database epoch and desired generations, sharing existing per-path jobs with
  concurrent callers. A committed target or a subsequent attributable service
  failure ends that path's wait; later observations do not extend it. Database
  replacement invalidates the captured targets. The final read derives actual
  currentness independently: a later append, incomplete tail, or failed parse
  remains visibly non-current. One timeout covers the batch; expiry or waiter
  cancellation leaves shared work owned and errors reported. Capacity is admitted
  atomically, without changing worker limits or fair scheduling. Option-bearing
  index requests wait for preceding work before capturing their own targets, so
  their options cannot be lost through coalescing. Checks:
  `tests/test_services/test_fresh_batch.py`, `test_fresh_reads.py`,
  `test_index_session_now.py`, and `test_reconciliation_lifecycle.py`.
  **[RISK-HIGH — fresh waiting contract]** Human approved plan v1 on 2026-10-22;
  schema, page ordering/envelope, timeout values and scheduler capacities are
  outside this change.

- 2026-11-07 — The drain-end change for #57 sets enrichment idle when a background cycle that commits rows leaves no eligible session outside cooldown (REQ-RPC-020); a cycle that leaves only cooled-down sessions counts as a finished drain, while status still counts their rows as eligible. The human selected at 2026-11-07T01:52Z: "Drain-end fix only (Recommended)": "Ship only the part that stops searches waiting 5 s for up to 120 s after a drain has already finished (measured 1.07x, one sample). Smaller REQ-RPC-020 timing change: specialist review, then your merge approval. The skip goes back for a redesign." The measurement is the option's own words; populated drain completion is unqualified (#327). Ongoing drains retain the bounded preference; REQ-CLI-025, REQ-RPC-022/029, deadlines, rendering and BRIEF floors remain unchanged. **provisional; ratified only at the human's merge approval**

- 2026-11-04 — Search callers allow silence strictly above the five-second enrichment preference plus a one-second scheduling/transport margin (REQ-RPC-029); local CLI/RpcClient keep their 30-second default. REQ-RPC-022, the preference, absolute request deadlines and CLI rendering remain unchanged. **ratified (human, #280 keep-the-contract decision)**

- 2026-10-22 — Search wait visibility and phase-attributed timeouts follow REQ-RPC-022/023 and REQ-CLI-025. The five-second preference in REQ-RPC-020 is preserved; the earlier decision’s 20-second wording is corrected to match the selected runtime and this approval. **ratified (human, #118 plan revision 1)**
### Responsive snapshot cohorts and complete read budgets

- `REQ-RPC-024`: Matching CLI/server builds budget responsive `live` and
  `daemon status` requests (including session-scoped live RPCs) from the lightweight CLI entrypoint through response
  output. The typed RPC parameters accept optional `remaining_read_ms`, a strict
  integer in 1..2000 (booleans, null, strings and floats are invalid). Omission
  grants 2000 ms from server admission; a hint can only shorten that server
  budget. Only a remaining duration crosses the wire, never a monotonic clock
  value. Ordinary RPC retains its 30 s outer bound. `show --fresh` retains its
  configured one-session timeout. Old servers may ignore the unknown hint;
  mixed-version payloads remain compatible but have no complete-budget latency
  qualification. Fleet hosts apply their budgets independently; SSH transport
  is measured separately. No new CLI flag, negotiation RPC or response field
  is introduced. Expiry before or during connect, send, receive or server work is an explicit error,
  never a successful local fallback. Admission pressure follows `REQ-RPC-027`; such an error does not satisfy the successful-read latency floor.
- `REQ-LIVE-014`: For `live --fresh`, the same deadline covers membership probe,
  optional captured-generation catch-up, and mandatory final snapshot. Catch-up
  waits at most 1 s, as long as `live` spends saving recent writes
  (REQ-RECON-034): the note of `live` advises this command, and each session is
  its own commit, so a shorter wait left rows below the size `live` had just
  reported. The wait is bounded also by `live.fresh_timeout` and the remaining
  budget after reserving 0.85 s for final hydration and serialization. If that
  reserve leaves no time, the request skips catch-up submission and waiting;
  ordinary coordinator discovery still owns pending raw work. Submitted shared
  raw work stays owned after the caller stops waiting. The final snapshot independently derives
  currentness from committed generations and actual byte boundaries; later
  appends and torn tails remain non-current. The 2 s responsive-read floor
  covers every supported page size and the whole successful CLI request, with
  startup before the entrypoint retained in wall-time evidence.
- `REQ-RPC-025`: Equivalent queued live/status reads may share an ephemeral
  snapshot only when every admitted member arrived before its transaction
  began. The owner freezes membership before opening that transaction. A caller
  arriving during execution or after completion gets a later snapshot. Keys
  distinguish database epoch, method, phase, page size/cursor and all applicable
  source/project/host/session/idle filters and watched membership. Probe and final phases
  never share. Results remain private to the owner; transitively immutable live values may
  be shared, while mutable values are copied for each caller's projection and
  status overlays. The owner encodes the immutable live envelope once; each
  RPC reply retains its own request id and configuration metadata. There is no TTL or completed
  result cache. This extends `REQ-ADAPT-022`: each frozen status cohort reads its
  eligible/held/measured-at triple and coverage on one transaction after all its
  callers arrived. Different coverage pages require different transactions;
  unavailable values remain null and real zeros remain zero. Time-only idle
  eligibility, strict cutoffs, and processed NULL-vector markers are unchanged.
- `REQ-RPC-026`: Cohort ownership admits at most the existing 64 connection-derived
  waiters, plus ownership for up to 8 draining read workers. Abandoned queued
  work is removed; executing cursors drain even after their last waiter leaves.
  One waiter's deadline/disconnect cannot interrupt another's query. Shutdown
  interrupts and drains owned cursors; database replacement rejects old-epoch
  results and captured targets together. Status retains one count slot independent
  of the primary heavy-scan and writer permits (`REQ-RPC-020`). The 8 reader
  workers, 2 preparation slots, 256 fresh-path admission, engine policy and fair
  4:2:1 raw scheduler remain unchanged. Checks:
  `tests/test_services/test_snapshot_cohorts.py`, `test_fresh_batch.py`,
  `test_rpc_client.py` and `tests/test_core/test_read_budget_params.py`.
  **[RISK-HIGH — public waiting/coherence contract]** Human approved candidate A,
  plan revision 1, on 2026-10-23. Specialist review and populated author rehearsal
  remain required before landing; measurements, rather than earlier expiry,
  establish the successful-read floor.

### Owned systemd poll snapshots

- 2026-11-02 — **provisional.** Between ticks, the enumerated read commands may inspect an existing index under canonical ownership after positive matching-systemd inactivity proof. This implements approved plan revision 2 and the binding CLI design/contract review; specialist review, native rehearsal and human merge remain required. The threat model is trusted local cooperating binaries sharing one canonical database pathname. Hard links, noncooperating older binaries and network filesystems are not newly qualified. Launchd/cron snapshot reads, offline writes/fresh/follow, migrations and production rollout are out of scope.

- `REQ-CONC-009` **[high risk: database ownership and read-only storage]**: Eligible ordinary local-only poll reads acquire the canonical nonblocking ownership gate, open only existing compatible DuckDB data read-only, materialize results and provenance in one read transaction, close every handle before releasing ownership, and never create, migrate, initialize, repair or checkpoint either index. Lexical search uses an escaped SQLite `mode=ro` URI, validates schema/fingerprint format, configured fields and durable pending publication, and fails explicitly for unavailable lexical data; vector-only reads require no sidecar. Connection-local TEMP candidates and engine auxiliary state are permitted, without persistent logical index changes or `immutable=1`. Legacy DuckDB FTS loads only an installed extension. One 30-second operation budget includes preparation and both possible acquisitions; embeddings are prepared outside final ownership and the final mode is revalidated. A tick that wins ownership after admission produces LOCKED/exit 1; a tick starting during a read retains its bounded ownership wait. Checks: `tests/test_services/test_poll_reads.py`; native R3/R5 (author native rehearsal recorded in PR evidence).

- `REQ-RPC-028` **[high risk: public CLI/RPC contract and service identity]**: Only for ordinary non-fleet local-only reads, after pre-submission missing/refused RPC endpoint discovery, the eligible requests are `recall.search`, `recall.search_filtered`, `recall.list`, `recall.list_by_session`, `recall.show` with `fresh=false`, `recall.stats`, `recall.stats_filtered`, `recall.stats_tools`, `recall.stats_tools_filtered`, `recall.stats_bash` and `recall.stats_bash_filtered` including suggestions, `recall.stats_tokens`, `recall.stats_tokens_filtered`, `recall.stats_usage`, `recall.stats_usage_filtered`, and `recall.stats_skills`. A typed capability binds the request and selected scope to an unambiguously matching installed systemd poll service with LoadState loaded, ActiveState inactive, MainPID zero, no job, no pending reload and consistent identity evidence. Every disallowed or uncertain matching-service state refuses before schema preflight, ownership or storage. Watch, launchd/cron, noneligible methods, maintenance, pressure, deadlines, authoritative errors and lost accepted answers retain existing policies. Confirmed no-service/different-directory outcomes retain invoked-build auto-fork. A reachable owner still serves RPC first. Checks: `tests/test_cli/test_poll_reads.py`, existing RPC admission/answer-loss suites; native R1–R4 (author native rehearsal recorded in PR evidence).
  For stats skills, eligibility is limited to --local. Ordinary
  local search reprobes retain their existing eligibility. Fleet invocations,
  default census, ancillary tool guidance and status notices cannot acquire a poll
  capability or consume snapshot coverage (SSH-004). Remote installed CLI behavior
  is unchanged.
- `REQ-CLI-028` **[high risk: public CLI contract]**: Each successful local snapshot invocation emits exactly one essential stderr notice in text/JSON/JSONL/TOON, with `--fields`, `--params` and `--cta`, including search reprobes. It cannot be suppressed by `status_notices` or `include_informational=False`: `Poll mode: reading the last indexed snapshot; last successful index: <ISO-8601 UTC> (<age> ago); no refresh ran. Update with: RECALL_DATA_DIR=<shell-quoted-data-dir> recall daemon --once.` The timestamp is detached from the same owned snapshot. If unavailable, the provenance clause is `last successful index time: unknown`; a valid empty index still succeeds. Stdout gains no field or envelope. Ordinary show retains source/catalog-derived freshness, lag, cursor epoch and reset semantics; poll transport alone does not set current=false. Checks: `tests/test_cli/test_poll_reads.py`, existing show/freshness suites; native R1–R5 (author native rehearsal recorded in PR evidence).
- `REQ-CLI-029` **[high risk: public CLI/RPC contract]**: `recall search` supports repeatable `--role` (`user`, `assistant`, `system`; mutually exclusive with `--tool` with local exit 2 before transport dispatch), `--project` (case-insensitive substring over `session_state.git_repo`), `--since` (message-level `COALESCE(ms.timestamp, ss.ended_at, ss.started_at, ss.indexed_at) >= since`, tool-call `COALESCE(ss.ended_at, ss.started_at, ss.indexed_at) >= since`), `--host` (local `session_state.host` filter and `--session` scope; endpoint selector under `--fleet`), and `--per-session <N>` (positive integer capping returned hits per session locally and per `(endpoint, session_id)` across `--fleet`, matching `REQ-FLEET-MERGE-006`). Because older daemons ignore unknown `recall.search` params, filtered invocations MUST dispatch fail-closed `recall.search_filtered` (and owned poll snapshots `SearchFilteredRead`), and `--fleet` MUST validate filtered replies before merging so older peers fail cleanly rather than returning unfiltered rows. Unfiltered searches continue dispatching `recall.search`.
- `REQ-CLI-030` **[high risk: public CLI/RPC contract]**: `recall stats`, `recall stats tools`, `recall stats bash` (including `--suggest`), and `recall stats tokens` support `--source`, `--since`, `--fleet`, `--fleet-inventory-only`, and `--fleet-config`, and `recall stats usage` supports `--source` alongside `--since` and `--fleet`. Options placed before a `recall stats <subcommand>` are rejected with exit 2 rather than silently dropped. All `since` comparisons bind `to_naive_utc(parse_since(...))` in DuckDB, reject blank/invalid/overflowing inputs (duration or ISO-8601 UTC conversion overflow) with exit 2 / `INVALID_PARAMS`, and resolve relative windows once into a single canonical absolute UTC cutoff (`...Z`) before fleet fan-out. Unfiltered calls keep legacy `recall.stats*` methods for v0.48.0 compatibility; calls using new filters dispatch fail-closed `recall.stats_filtered`, `recall.stats_tools_filtered`, `recall.stats_bash_filtered`, `recall.stats_tokens_filtered`, and `recall.stats_usage_filtered` (all registered in `_BOUNDED_READ_METHODS` and `REQ-RPC-028` owned poll snapshots), emitting a `recall daemon restart` hint on local `method not found` in both local and `--fleet` invocations. On `--fleet`, `recall stats` sums exact host counters (with single-daemon `last_*` fields `None`), while grouped rollups (`stats tools`, `stats bash`, `stats tokens`, `stats usage`) strictly validate every host reply (rejecting blank SSH stdout, wrong types, missing/null `cached_input_tokens`, negative numbers, duplicate per-host grouping keys, wrong `source`, and oversized replies exceeding per-host limits `50`/`100`/`500` for `--suggest`/`50`/`200`) before merging bounded per-host top-K contributions (`stats bash --suggest --fleet` fans out `--suggest` per host so top-500 patterns are preserved, merges counts and compound flags, and re-classifies tiers once over combined totals).
- `REQ-CLI-031` **[high risk: public CLI/RPC contract]**: Readers present subagent sessions (`REQ-SCHEMA-007`) under their root. A selector that is a source session id resolves to the single root session with that id in scope before considering linked sessions, so a Claude Code session id shared by a transcript and its subagents resolves to the transcript; when no root matches, the existing source-id step and its ambiguity rule apply (`REQ-CLI-026`). `show` returns `lineage` (null for a root), `root_session_id` (the resolved root's recall id, else null) `subagent_count` (the root's linked sessions, else 0) and `subagents`, at most the first 1000 linked sessions ordered by start time with `id`, `agent_id`, `agent_type`, `agent_description`, `started_at` and `message_count`; text output adds a `Root session:` line or a `Subagents:` block. `list` omits a linked session whose root is indexed and adds `lineage`, `root_session_id` and `subagent_count` (linked sessions of a root row, else 0) to every row; `--subagents` (RPC `subagents: true`) includes linked sessions, and with `--session` it lists the selected session together with the sessions linked under it. With `--subagents`, `--limit` counts session trees rather than rows, so a page never splits a tree: a tree is a root, or a linked session whose root is not indexed, with the matching sessions linked under it, listed root first and then at most 1000 linked sessions by start time. Trees order by their indexed root's start time (missing last), even when filters leave the root out. With `--subagents`, `--fleet` merges the hosts' pages by whole tree, ordered by each tree's first row, keeps at most a head and 1000 linked rows per tree from any peer, and counts each row from an older host as its own tree; without it, the fleet merge stays per row. `stats usage` counts `session_count` as distinct session trees per row (the root source session id, else the source session id, else the recall id), and counts tokens as `REQ-USAGE-024` describes. Older daemons ignore the unknown parameter and return their unlinked rows, so fleet rows from them carry no lineage and count each transcript; an older remote CLI that rejects `--subagents` is asked once more with its plain `list`, which already returns every transcript. Checks: `tests/test_services/test_session_lineage.py`, `tests/test_cli/test_list_subagents.py`, `test_fleet_list_subagents_reads_a_host_that_predates_the_option` in `tests/test_services/test_fleet_query.py`.
- `REQ-RPC-030` **[high risk: public RPC contract]**: `recall.stats_filtered`, `recall.stats_tools_filtered`, `recall.stats_bash_filtered`, `recall.stats_tokens_filtered`, and `recall.stats_usage_filtered` carry strict typed parameters (`StatsFilteredParams`, `StatsBashFilteredParams`, `StatsUsageFilteredParams`, all rejecting unknown keys with `extra="forbid"`), validate `source` and `since` via `normalize_stats_filters` (including legacy `recall.stats_usage` rejecting blank/invalid/overflowing `since`), and return `INVALID_PARAMS` on validation failure. Every grouped analytics SQL query defines a complete deterministic tie-breaker over its grouping keys with explicit `NULLS LAST` ordering.

**Dated supersessions, 2026-11-02 (selected base a061715):** The requirements and architecture prose retained above are narrowed by REQ-RPC-028/REQ-CONC-009 and aggregate local-read exclusion in REQ-FLEET-SSH-004. This supersedes REQ-CONC-001's nonblocking/concurrent-write promise and REQ-CONC-003's missing-file creation fallback for this route: local snapshots serialize with writers and refuse absent storage. REQ-CONC-005's ordinary daemon-health notices remain RPC-only; its offline-status return contract is unchanged.

The final REQ-DAEMON-089 rule (base line 1129) is superseded by: **Except for aggregate local reads under SSH-004 and the enumerated ordinary local-only poll reads under RPC-028, every other command keeps the auto-fork rule and its installed-service refusal.** REQ-RPC-004/005 and the RPC solution's “No CLI process opens database connections” (base line 1699), request lifecycle step 2 (1765), auto-fork sequence step 1 (1772), and the single-daemon/no-CLI-database invariant (1788) have the same narrow exception: an admitted poll read opens the existing database only within REQ-CONC-009 ownership. Ordinary noneligible methods, watch/launchd/cron, active or unknown state, pressure and uncertain outcomes keep those rules; aggregate local reads instead obey SSH-004.

CLI-019/023 status acquisition is conditional on an enabled, permitted, available observation. Ordinary local-only reads attempt live status only when no owned-poll coverage is available; aggregate reads cannot acquire that coverage. For ordinary non-fleet local-only poll search, list, stats and eligible stats subcommands (stats skills only with --local), the reconciliation coverage needed by REQ-CLI-019/023 is detached from the same owned snapshot and passed through an internal invocation-scoped channel, never stdout. Pending and unsupported coverage retain the existing `status_notices` opt-out, age floor and deduplication. No public `recall.daemon_status` local read is added; daemon version, bloat and other health notices remain RPC-only.

**Pinned refusals (RUNTIME/exit 1):**

- Active, activating, deactivating, reloading, pending job or pending reload: `installed systemd poll service for data dir <data-dir> is <state-or-job-detail>; refusing a local snapshot read. Retry after the tick, when the service is inactive, or when its RPC endpoint is reachable.`
- Failed: `installed systemd poll service for data dir <data-dir> is failed; refusing a local snapshot read. Inspect with: RECALL_DATA_DIR=<quoted-data-dir> recall daemon status. After correcting the failure, update with: RECALL_DATA_DIR=<quoted-data-dir> recall daemon --once.`
- Unknown, maintenance, malformed, conflicting, unavailable or timed-out discovery: `cannot prove the installed systemd poll service for data dir <data-dir> is inactive: <reason>; refusing a local snapshot read or auto-fork. Retry when the systemd user manager is reachable and the service state is known.`

Launchd, cron and systemd watch retain their existing managed-service refusal naming the data dir and `recall daemon start`. Storage/discovery failures remain RUNTIME/exit 1, ownership and DuckDB conflicts LOCKED/exit 1, validation VALIDATION/exit 2 and not-found NOT_FOUND/exit 1. Existing structured error envelopes and text stderr behavior remain unchanged. `recall --llms` records ordinary non-fleet local-only eligibility (stats skills only with --local), aggregate no-start/no-snapshot policy, notice, scoped update, unchanged stdout and fresh/follow exclusions, retaining safety/idempotence metadata.

Acceptance:

- [x] R1/R2: snapshot output, append visibility and all formats preserve data and provenance across automatic ticks.
- [x] R3: competing reader/tick processes serialize and recover after interruption without index changes from reads.
- [x] R4: manager/transport/storage failures refuse truthfully before unsafe access and recover later.
- [x] R5: real CPU-backend vector/hybrid/auto/tool retrieval and populated-store preservation are observed.

### Confined snapshot inventory and garbage collection

- `REQ-RECALL-0145-H5` **[high risk: filesystem security boundary]**: After binding the selected data root once (including its configured trusted aliases), snapshot list and GC, including startup and compaction callers, perform metadata queries, enumeration, sizing, deletion and absence verification only through pinned no-follow directory descriptors within that canonical root. Descendant link admission is stricter: every component must remain within snapshots. Foreign, dangling foreign, escape/reentry, parent-traversing and unbound absolute-alias links are retained without querying their targets; listing uses the link's own mtime and size. The configured absolute root spelling is captured against the operation's cwd without collapsing `link/..`; only it and the canonical spelling admit absolute internal targets. Stale admitted internal links, including internal dangling links, are unlinked at their original names without deleting target contents. Missing/non-directory intermediates latch absence even through later `..`; existing internal directory aliases use physical parent semantics. Ordinary nested links are sized and removed as local links only. Unsafe directory payload links retain the containing snapshot (`kept_paths`, inventory `retained=true, partial=false`); warnings containing `unsafe payload link` distinguish that reason from recovery retention. Inspection failures report failed/unreadable paths instead of invented presence or completeness. Only an absent snapshots child (or missing/non-directory selected data root) sets `snapshots_dir_missing=true`; a linked child, including a dangling link, or ordinary non-directory child is refused nonfatally with `false`. Root-open EACCES/EIO, enumeration, traversal and deletion failures remain nonfatal and diagnostic. Traversal permits at most 128 real-directory levels below snapshots, 100,000 enumerated entries per operation and 132 simultaneously held tree descriptors; internal link expansion permits 40 hops, 4,096 encoded pathname bytes and 256 components. Exhaustion is failed/unreadable, never silent; operation-wide visit exhaustion permits no deletion. All discovery and bounded post-order removal planning finishes before deletion; removal never discovers new entries. Unexpected unplanned entries or failed no-follow absence verification report failure, including a still-present dangling link. Unsupported descriptor operations fail nonfatally without following-path fallback. This supersedes only H1/H4's incidental acceptance of the refused links, unsafe payload categorization and dangling-root status; their age, pairing, partial, legacy, WAL, dry-run, ordering and output-field contracts remain. REQ-RECON-018 recovery retention remains independent of manifest qualification. Local accounts, OS and installed dependencies are trusted; concurrent malicious replacement, mounts and hardlink manipulation are outside the threat model. Checks: `test_snapshot_foreign_links_never_inspect_targets`, `test_snapshot_root_status_does_not_follow_links`, `test_snapshot_payload_absence_is_latched_through_dotdot`, `test_snapshot_internal_links_unlink_only_the_local_name`, `test_snapshot_escape_is_refused_even_if_text_returns_inside`, `test_snapshot_selected_root_accepts_only_its_two_bound_spellings`, `test_snapshot_root_open_failure_is_nonfatal_and_truthful`, snapshot traversal/removal regressions, and retained native Linux/macOS startup syscall rehearsals (macOS qualification pending).

### Claude response accounting storage (`REQ-PARSE-045`)

The per-response-table design A, plan revision 1 dated 2026-11-10 (and schema-42
port plan revision 4 dated 2026-11-22), was approved by the human for
implementation, including absolute nullable Claude full totals and the
equal-200-line performance gate. Migration `0042_claude_response_usage` advances
schema 41 to 42 after verifying the schema-41 recovery fence (`ensure_schema_on`
refuses damaged post-fence recovery singletons before running pending migrations,
and `0042` independently requires `current >= FENCE_VERSION` and a valid fence)
without changing historical session totals. Storage specialist review, populated
rehearsals on both platforms and a fresh guest remain release gates.

`claude_usage_scopes` certifies complete file-local response coverage through a
committed offset and prefix digest. `claude_response_usage` stores four nullable
BIGINT cells under an exact length-framed scope/response primary key. Full
publication allocates an incarnation transactionally in `runtime_state`, replaces
the complete scope, and assigns Claude input/output totals including NULL; the
writer refuses any Claude full publication lacking a `ClaudeUsageFull` capture
and prefix digest. A failed publication rolls back the allocation with its
content and acknowledgement.

Preparation is database-free: `JsonlCapture` bounds JSON integer decoding to 100
digits (decoding oversized JSON integers to `None` so valid records never abort
on Python's integer-string limit and never collide with quoted response IDs),
counter admission accepts only exact non-negative integers up to `10**12`
(rejecting negative, boolean, fractional, string, and oversized counters as
unsupplied without overwriting earlier valid values), and aggregate totals are
checked against signed 64-bit bounds in both full and suffix paths. A full parse
emits an unbound absolute projection; a suffix emits folded patches and anonymous
additive cells with its prior scope reference. Inside the content transaction,
suffix resolution verifies the scope boundary and reads only touched exact keys.
Supplied cells contribute signed new-minus-old deltas; omitted cells retain their
prior values. Unchanged response rows receive no DML, and indexed keys are
excluded from ordinary UPDATE masks. Missing or mismatched scope rejects the turn
and invalidates resume permission; the next preparation takes the full-reference
path outside the writer.

The checkpoint carries a constant format/scope reference alongside existing
native metadata. Prefix verification still reads historical bytes. Metadata,
diagnostic and record-limit checkpoint refusal still selects full parsing; only
response-count-driven refusal is removed. Deletes remove owned usage rows;
adopted moves transfer the survivor's scope indirection with its content.

### UTC Timestamp Storage, Wire Contract, and Display (`REQ-TIME-001`, `#356`)

- `REQ-TIME-001` **[high risk: schema/data migration & public wire contract]**:
  Every DuckDB `TIMESTAMP` column across recall stores **naive UTC** (never host-local wall-clock and never `TIMESTAMPTZ`, avoiding the optional `pytz` runtime dependency). All write bindings and query parameters (`--since`, move lookups, live windows, context recompute, sidecar queue, embedding cache, schema/migration audit tables) normalize inputs via `to_naive_utc()` / `utcnow_naive()`, SQL epoch conversions use `to_timestamp(...) AT TIME ZONE 'UTC'`, and table defaults use `DEFAULT (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')`. Every structured wire/JSON/RPC timestamp emits canonical RFC3339 UTC (`...Z`) via `core.time.format_utc_iso()`. At the fleet reader boundary (`services/fleet_query.py:decode_object`), legacy offsetless ISO strings from pre-cutover peers are canonicalized to `...Z` (top-level and nested `turn.*` / `messages[*]`) and compared on UTC epoch order. Only human-facing CLI text rendering (`cli/utils.py:format_datetime`, used by `list`, `show`, `live`, `search`) converts UTC timestamps to the host's local timezone (`%Y-%m-%d %H:%M`).
- Migration `0043_utc_timestamps` advances schema `42 -> 43` inside one observed lease transaction after verifying schema 42 and the schema-41 recovery fence (`require_schema_fence`) with an inside-transaction idempotency guard (`schema_migrations` / `tx_version >= 43`) so double-shifting is impossible by construction. It updates installed column defaults on all 6 default-bearing tables to `(CURRENT_TIMESTAMP AT TIME ZONE 'UTC')` and converts the three small operational tables (`usage_events`, `usage_log_cursors`, `live_marks`) from host-local naive `TIMESTAMP` to naive UTC with `REQ-MIG-008` `schema_migration_undo` pre-images (using injective JSON array `to_json([source, source_session_id, host])::VARCHAR` for composite-PK `live_marks`) only where `(col::TIMESTAMPTZ AT TIME ZONE 'UTC') IS DISTINCT FROM col` (zero-row no-op on UTC hosts).
- Large historical tables (`session_state`, `message_state`, `tool_results`) are NOT rewritten on startup; `INDEX_MIGRATION_VERSION` bumps `1 -> 2` (`REQ-RECON-010`) so existing hosts become eligible for operator-triggered backed-up historical index migration restoring exact transcript UTC (without corrupting sessions indexed in another timezone). During versioned migration, `coordinator.py:acknowledge` commits `mark_captured_complete_in_tx` (scope completion, `session_state.indexed_at = utcnow_naive()`, and `completed_count`) atomically inside the indexing transaction; `verify_and_complete` credits `GREATEST(COALESCE(index_migration_version, 0), job["target_version"])` so an in-flight v1 job never skips v2; and `insert_tool_results` preserves `INSERT OR IGNORE` first-wins on suffix batches (`REQ-LIVE-006`) while scoping full-reparse updates to `completed_at` only (`WHERE tool_results.completed_at IS DISTINCT FROM excluded.completed_at`, `REQ-INDEX-017`). Checks: `tests/test_db/test_utc_timestamps_migration.py`, `tests/test_services/test_utc_timestamps.py`, 33 GiB clone rehearsal (populated Linux rehearsal remains a disclosed pre-rollout gap).
Compaction and paired backup/restore preserve both tables and the allocator.
`rollback_migration` verifies exact `SCHEMA_VERSION` equality (with
`SCHEMA_VERSION >= FENCE_VERSION`) on both live and backup databases.

Existing indexes initialize scopes lazily on a changed source or explicit
reparse. Unchanged historical totals can remain overcounted until a separately
authorized reparse. The old binary refuses schema 42. Rollback restores a
consistent pre-upgrade DuckDB/keyword pair and its matching old binary; dropping
the ledger or lowering the schema version is not a supported downgrade.
