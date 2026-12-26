# CLI Reference

The live source of truth is `recall <command> --help` and the machine-readable
`recall --llms` / `recall schema <command>` — flags and output fields appear there
first. This file is a quick human-oriented reference. Note: non-TTY output defaults
to compact **TOON** (not the human text shown in the examples below); pass `--json`
only when you'll pipe through `jq`.

`--json` with `--format auto` or `--format json` produces JSON. Combining
`--json` with `--format text`, `jsonl`/`ndjson`, or `toon` is a validation
error (exit 2), as is any unsupported format name. The same rules apply to
`json` and `format` supplied through `--params`.

## Session identifiers

`show` (including `--fresh`, `--after`, and `--follow`), `search --session`,
`list --session`, `live --session`, and `live mark --session` accept either
recall's `id` or the harness's `source_session_id`. Unique lowercase hex recall
ID prefixes of 6-31 characters also work. Exact recall IDs take precedence,
then exact source IDs, then prefixes. Where available, `--source` and `--host`
scope source-ID lookup. Ambiguity names the candidate recall IDs, sources, and
hosts; retry with an exact recall ID. An exact recall ID or an exact source ID
found only outside the supplied source/host scope is an error, even if the same
text could match a recall ID prefix in scope.

Unknown read IDs fail explicitly: unindexed sources were not searched. A
resolved session with no matching query/time/project/liveness results can
still return an empty page. Search/list/live session filters are local-only;
combine them with neither `--fleet` nor a fleet cursor.

Filtered list/live calls require a daemon supporting `recall.list_by_session` /
`recall.live_by_session`. An older daemon returns a method-not-found error rather
than an unfiltered roster. Restart the daemon after upgrading before using these
filters; unfiltered list/live calls remain compatible.

`live mark` resolves indexed IDs on the local host and infers their source.
Before indexing, its argument remains a source ID under `--source` (default
`claude-code`). Marks for ambiguous IDs or indexed sessions outside the
requested source/local-host scope fail without writing a mark.

## recall index

Reconcile sessions from all configured source roots through the daemon.

```bash
recall index [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--full` | Force full reindex of all sessions |
| `--source` | Filter by source: `claude-code`, `codex`, `pi-agent`, `grok`, `kimi-code`, `antigravity-cli` |
| `--recreate` | Backup and rebuild a disposable database from scratch; not a recovery for an upgraded database |
| `--context` | Context mode for this run: `off`, `template`, `llm-local`, `llm-remote`, `llm-codex` (overrides config) |
| `--recompute-context` | Rebuild stored context for existing CONTENT and THINKING rows without reparsing JSONL |
| `--since` | Bound raw source mtime or context recomputation by a window such as `7d`, `24h`, or `2024-01-01` |
| `--project` | Limit reconciliation to an indexed git repo path match |
| `--no-embed` | Omit embedding generation for this request |
| `--only-mode` | Only recompute rows currently marked with this context mode |
| `--root` | Alternate home directory for multi-host ingest, laid out like `$HOME` (`.claude/`, `.codex/`, `.pi/`, `.grok/`, `.kimi-code/`, `.gemini/`) |
| `--host` | Host label stored on every session indexed in this run; defaults to the machine's short hostname, or the basename of `--root` |
| `-v, --verbose` | Enable verbose logging |
| `--json` | Output results as JSON |

**Multi-host ingest:** sync a remote machine's session trees to a local directory,
then index that directory under the remote host's name. Re-indexing the same tree
is idempotent (session identity is a source+path hash), so host and token totals
update in place.

```bash
recall index --root ~/.local/share/recall/hosts/build-box --host build-box
```

Grok token totals come only from `~/.grok/logs/unified.jsonl`, which rotates
(roughly 22 hours on a busy host). Harvest host-side or sync that log faster than
it rotates, or the usage is lost.

**Example output:**
```
Indexed 15 sessions, skipped 42, failed 0 (total 57).
```

**Contextual JSON output:**
```json
{
  "total": 57,
  "indexed": 15,
  "skipped": 42,
  "failed": 0,
  "changed": 15,
  "fts_rebuilt": true,
  "total_seconds": 12.34,
  "context_messages": 273129,
  "context_mode": "template",
  "context_input_tokens": 0,
  "context_output_tokens": 0,
  "context_model": null
}
```

## recall search

Full-text search across session content and tool calls.

```bash
recall search <query> [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--tool` | Restrict results to one tool's calls — accepts any tool name (`Bash`, `Read`, `Edit`, …). **Excludes all message/conversation text;** see caveat below. |
| `--session` | Restrict to either session ID or a unique recall ID prefix (local only) |
| `--source` | Filter by source: `claude-code`, `codex`, `pi-agent`, `grok`, `kimi-code`, `antigravity-cli` |
| `--mode` | `keyword`, `vector`, `hybrid`, `auto` (default `auto` → hybrid when embeddings exist, else keyword) |
| `--limit` | Max results to return (default 20) |
| `--fleet` | Query calling daemon over local RPC plus distinct inventory remotes; merge results |
| `--fleet-inventory-only` | With --fleet, select only inventory endpoints; listed self still uses local RPC |
| `--fleet-config` | Alternate fleet inventory path |
| `--with-missing` | Local JSON only. Return `sessions` and `missing` even for zero hits. |
| `--with-coverage` | With `--fleet`, wrap structured results in the v2 fleet coverage envelope |
| `--format` | Output format: `auto`, `text`, `json`, `jsonl`, `toon` |
| `--json` | Output results as JSON |

Run `recall search "deploy" --json --with-missing` to check for gaps without reading stderr.
Use `--fields` to select hit fields inside `sessions`. With `--cta`, read both keys under `data`.
An empty `missing` object means no gap was reported. Status may be unavailable or disabled.

- Retry after about `retry_after_seconds` for recent writes. A flush reports `waiting_sessions`, including `unknown_scope_sessions` that may fall outside your filter. If `uninspected_waiting` is true, even a zero count can miss lines.
- For `--session`, `stored_copy_behind` means the stored copy may be stale. Try `recall show <id> --fresh`. For `unreadable`, check the file and folder before retrying.
- `keyword_search_state` can be `recent_writes` or `unready`. For `unready`, wait for `keyword_search_ready` in `recall daemon status --json`.
- `pending` counts discovered transcripts still awaiting indexing across the index. Check `catalog_scan_complete` and wait for the backlog to clear. A poll snapshot reflects the last index run.

Results preserve attributed stored `host`; missing/empty/`local` uses the canonical
caller locally or inventory name remotely under `--fleet`.

**Example output:**
```
[0.85] abc123def456 (claude_code)
  assistant: Implemented OAuth2 authentication flow using...
  source: ~/.claude/projects/my-app/session.jsonl
  time: 2024-01-15T10:30:00
```

**Empty results rarely mean a session is missing.** Most "not indexed" conclusions are actually query problems:

- `--tool Bash` returns only Bash *tool calls* — anything discussed in messages won't match. Drop the filter and re-run.
- Widen with `--mode keyword` and fewer terms; many rare terms together can score everything near zero.
- Confirm indexing with `recall list --project <path> --since 30d` or `recall show <id>` before blaming the daemon. `show` accepts the source UUID or the recall id.
- If `coverage.unsupported` is nonzero, those transcripts are parked on parser diagnostics, not missing. File a recall issue or fix the parser.
- recall only indexes what agents did through tools + conversation. Commands a human typed directly in a terminal are **not** in recall — they're in shell history (`~/.zsh_history`).

**Output fields.** Each result includes `lexical_match`: `true` when it matched the query terms textually (keyword/BM25 leg), `false` for a vector-only semantic neighbor. When **every** row is `lexical_match: false` there were no keyword matches at all — vector search always returns up to `--limit` nearest neighbors, even for gibberish. `recall search` also writes a `note:` to **stderr** when results are empty or semantic-only (ordinary local-only zero-result tool search may re-probe; fleet never does and
gives retry-without-tool guidance without an unfiltered count), so don't discard stderr.

## recall list

List sessions with optional filters.

```bash
recall list [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--session` | Filter by either session ID or a unique recall ID prefix (local only) |
| `--source` | Filter by source: `claude-code`, `codex`, `pi-agent`, `grok`, `kimi-code`, `antigravity-cli` |
| `--since` | Time window: `7d`, `24h`, `2024-01-01` |
| `--project` | Filter by git repo path |
| `--host` | Local origin host filter; in fleet select a canonical/inventory endpoint or declared self alias |
| `--fleet` | Query calling daemon over local RPC plus distinct inventory remotes; merge results |
| `--fleet-inventory-only` | With --fleet, select only inventory endpoints; listed self still uses local RPC |
| `--fleet-config` | Alternate fleet inventory path |
| `--with-coverage` | With `--fleet`, wrap structured results in the v2 fleet coverage envelope |
| `--json` | Output results as JSON |

Each session includes `id`, `source_session_id`, and `host`; all are projectable
with `--fields`. Under `--fleet`, genuine payload origin hosts are preserved;
unattributed labels use canonical caller or remote inventory name.

**Example output:**
```
[2024-01-15 10:30] abc123 (claude_code) /path/to/repo messages=25 tools=12
[2024-01-14 14:22] def456 (codex) /path/to/project messages=8 tools=3
```

## recall daemon status and maintenance

`recall daemon status --json --fields reconciliation` separates RPC readiness,
catalog scan completion, live observation, raw progress, keyword readiness, and
enrichment readiness. Source coverage reports scan errors, counts and oldest
pending age. A nonzero `unsupported` count is a parser gap: read `reconciliation.unsupported_summary`
(source, record detail, file count, sample path), then file a recall issue or fix the parser. Use `--limit` (1..256, default 10) and `--cursor` for source pages.
`enrichment_ready` is the embedding drain signal: it is true when embedding
is disabled, or when an embed phase is running, `raw_indexing_ready` is true,
`embed_pending_eligible` and `embed_pending_held` (both read fresh on every
status call) are 0, and no embed error is set. With embedding disabled it is true whatever the counts. `embed_pending` is the embed
loop's last eligible snapshot and reads 0 while a fresh session waits out
`embed_idle_session`, so never declare a drain from it. With embedding enabled,
`enrichment_ready` is the complete drain. In watch mode `noticed_pending` counts
files with reported writes awaiting observation. A mark leaves after observation
commits or after three failed captures; give-up lists the path in
`reconciliation.error`. All enabled readiness flags stay false while the count
is nonzero; with embedding disabled, `enrichment_ready` stays true. In poll mode
a write is seen only at the next inventory walk.
A configured or default root observed absent by inventory is an empty scope for
readiness. It stays listed with `available=false`, and indexed history is retained.
Permission errors, non-directory roots, and other scan failures remain incomplete
and block readiness (`REQ-RECON-030`).
Out-of-scope historical rows remain visible with `eligible: false` and separate
counts. An offline fallback explicitly marks runtime coverage unavailable.

`recall daemon pause` waits for the database writer before confirming a durable
pause. Reads stay available. A writer-busy error can be retried and leaves no
pause queued. `recall daemon resume` restores work and supersedes a waiting
pause. The pause survives client auto-start. Poll mode is ordinary
reconciliation without notifications, not a maintenance pause. An unavailable
embedding or context model degrades enrichment readiness only; it does not mean
history is missing. After a consistent
DB/sidecar backup, authorized historical repair should pin context and embeddings,
for example `recall index --full --no-embed --context template --since 30d`.
Confirmed `--recreate` reports its retained backup path; do not use it merely to
resolve lag or version drift. For a damaged or upgraded database use offline
`recall db rebuild-indexes`, confirmed `recall compact --yes` or a matched restore;
the released 0.46.1 `recall index --recreate --yes` is prohibited there.

## recall live

Inspect current agent activity, turn state, and index freshness. The default
roster includes `active` sessions from recent source observations in watch or
poll mode, unless an observed writer has exited. Indexing success and watcher
subscription capacity do not determine roster membership. Read `turn` to
distinguish working from awaiting input.

Structured output is a version-2 object: `schema_version`, `watching`, `sessions`,
`next_cursor`, and `coverage`. `watching` describes the notification accelerator;
poll mode can still observe writes. `coverage.complete` concerns the scanned
roster and known metadata, while `next_cursor` indicates more candidate rows.
An empty page can have a continuation after dead-process candidates are filtered.
Activity can reorder pages between calls. `--fields` projects fields inside
`sessions`, retaining coverage and continuation. Fleet returns per-host coverage,
watch state and cursors plus explicit global truncation. Legacy array-only hosts
have unknown coverage; continue on each host separately rather than passing a
fleet cursor.

```bash
recall live [OPTIONS]
recall live mark --session <id> --pid <pid>
```

| Option | Description |
|--------|-------------|
| `--all` | Also include recent idle and ended sessions (idle window defaults to 24 h), plus ended rows still watched |
| `--session` | Filter by either session ID or a unique recall ID prefix (local only) |
| `--source` | Filter by source: `claude-code`, `codex`, `pi-agent`, `grok`, `kimi-code`, `antigravity-cli` |
| `--project` | Filter by git repo path |
| `--host` | Local origin host filter; in fleet select a canonical/inventory endpoint or declared self alias |
| `--fresh` | Catch up already-indexed rows on this page; does not first-index |
| `--limit` | Maximum live candidates inspected per page (1..256, default 50) |
| `--cursor` | Continue a local page with the prior `next_cursor` and the same filters |
| `--fleet` | Query calling daemon over local RPC plus distinct inventory remotes; merge results |
| `--fleet-inventory-only` | With --fleet, select only inventory endpoints; listed self still uses local RPC |
| `--fleet-config` | Alternate fleet inventory path |
| `--json` | Output results as JSON |

Each row carries `liveness` (`active`, `idle`, `ended`, `unknown`), `freshness`
(how far the index is behind the file on disk), `turn` (what the agent is doing
this turn, including any running tool — an unanswered `AskUserQuestion` reports
`turn.state = awaiting_input` with `running_tool.name = AskUserQuestion`, while
other unpaired tool calls report `working`), `cursor` for a follow-up
`show --after`, and `writer_pid` when a hook marked the session.

Select an indexed row's `id` or `source_session_id` for a bounded read:

```bash
recall live --json
recall live --project <path> --json
recall live --all --json
recall show <session-id> --tail 20 --fresh --json
```

An `ended` row records observed exit evidence; it is excluded by default and
available through `--all` while still watched or within the recent window.
Use `recall list` for older history. A filtered empty roster can exclude a
session before its first index pass; retry unfiltered before concluding absence.

`--fresh` on `live` catches up already-indexed rows on the selected page whose
index is behind the file, then re-reads. The wait is at most 1 s, or
`live.fresh_timeout` when that is less. It does not first-index
a transcript the coordinator has not committed: those rows stay
`current: false` with limitation `not_yet_indexed`. A catch-up that blows the
budget still comes back, and a `note:` on stderr names how many rows are still
behind and says to run it again in about 10 seconds. `--fresh` cannot be combined with `--fleet`: the flag is not
forwarded over the SSH hop, so the combination would promise freshness it did
not deliver.

`--fresh` does not force discovery of an unseen path. First index is the fair
coordinator's after resume and inventory. Periodic inventory reconciles old
imports, missed events and subscription overflow. Continuous writes have a
maximum coalescing delay, so a busy source cannot remain unindexed merely by
resetting a quiet-time debounce. A resumed source becomes active when its next
write is observed. Use `show --fresh` to index one already-known session's
pending bytes, bounded by `live.fresh_timeout` (default 10 s). A brand-new or
resumed transcript waits for the discovery loop (default 30 s).

Before indexing, a catalog path has a source but may lack project, host and session
identity. Such unknowns appear in `coverage.unknown_count`
and a sample of at most sixteen `filtered_unknown_paths`; retry unfiltered to
inspect them. Matching a known source does not require the first parse.

**Example output:**
```
[2026-09-08 12:00] active abc123 (claude_code) /path/to/repo turn=working tool=Bash fresh
[2026-09-08 11:40] idle def456 (codex) /path/to/other turn=awaiting_input lag=2.0KiB
```

### recall live mark

Records the writer PID observed for a harness session. The
mark supplies evidence for `ended` detection; it does not
send input, stop a process, or resume work. Use either indexed session ID
(or the source ID before indexing), and the actual writer PID:

```bash
recall live mark --session <source-session-id> --pid <writer-pid> --source <source> --json
```

In a `SessionStart` hook, use the IDs and process relationship that the harness
actually supplies. `$PPID` is suitable only when that hook's parent is the
writer; an observing shell's PID does not identify the observed agent.

| Option | Description |
|--------|-------------|
| `--session` | Either indexed session ID or unique recall ID prefix; source ID before indexing (required) |
| `--pid` | Process id of the agent writing this session (required) |
| `--source` | Source scope; inferred for indexed sessions, defaults to `claude-code` before indexing |
| `--json` | Output the recorded mark as JSON |

The mark is enrichment, so the command **exits 0 even with no daemon running**
and never forks one — a hook must not fail the agent's session start. It then
reports `"marked": false` with the reason. Inspect `marked`, not only the exit
code. Everything else about `recall live`
works without a mark; what a mark adds is `ended` detection (the pid is probed
with `kill(pid, 0)` on the host that stamped it) and the row's `writer_pid`.

## recall show

Read a current or historical session, with bounded tails, cursor deltas, or a
deadline-limited stream for ongoing work. `recall live` discovers current
activity; `recall list` and `recall search` locate past work.

```bash
recall show <session-id> [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--tools` | Include tool calls in output |
| `--thinking` | Include thinking blocks (Claude Code); absent from every message without it |
| `--tail` | Last N messages by index, instead of the whole session |
| `--after` | Only messages after an opaque `cursor` from an earlier read |
| `--fresh` | Have the daemon index pending bytes before answering |
| `--follow` | Stream new messages as NDJSON until a deadline |
| `--timeout` | Seconds `--follow` streams for (default 60) |
| `--message-limit` | First N messages (head-anchored; refused with `--tail`/`--after`) |
| `--fleet` | Query calling daemon over local RPC plus distinct inventory remotes; merge results |
| `--fleet-inventory-only` | With --fleet, select only inventory endpoints; listed self still uses local RPC |
| `--host` | Fleet host name (required when the id exists on multiple hosts) |
| `--fleet-config` | Alternate fleet inventory path |
| `--json` | Output results as JSON |

Each message carries only what was asked for. Without `--thinking` the
`thinking` field is absent (not null) and `has_thinking` still tells you it
exists; without `--tools` a turn whose payload is tool calls collapses to a
summary row — `id`, `idx`, `role`, `timestamp`, `has_thinking`, `summary` —
naming the flag that reveals the rest. Re-read with `--tools` (or
`--tools --thinking`) rather than treating a summary row as an empty turn.

If the transcript file cannot be read, text `show` and `live` say that the
content shown is stored and ask the caller to check that the file exists and
is readable. This includes missing files, permission denial, and a path replaced
with a directory or other non-file. The reason comes from `source_unreadable` in
`freshness.limitations`, alongside existing catalog limitations. Observed source
size/mtime and byte/time lag are unknown for these sources; they remain
non-current and unvalidated. A readable zero-byte file gets no unreadable notice.
`--fresh` also names the reason in the stderr advisory. Stored reads still exit 0.

Every `show` reports `freshness` and a `cursor`, not just a `--fresh` one: a
caller cannot tell a finished transcript from a lagging one by reading its
messages. Feed the `cursor` back as `--after` to read only what arrived since;
an empty delta hands the same cursor back rather than a lower one.

```bash
recall show <session-id> --tail 20 --fresh --json
recall show <session-id> --after '<cursor>' --fresh --json
recall show <session-id> --after '<cursor>' --follow --timeout 60
```

A rewrite invalidates an incompatible cursor: `show` returns `cursor_reset: true`
and a replacement window; follow closes explicitly with `content_rewritten`.
Replace the old window and adopt the new cursor instead of treating replacement
messages as an append.

Copy the opaque cursor from the previous response unchanged. Check
`freshness.current` and stderr after `--fresh`; reaching its refresh budget
still returns the available data, which can be stale.

For `--tail`, `--after`, or `--fresh`, an incompatible daemon response produces
a `RUNTIME` error. Run the client and daemon from the same recall revision.

`--follow` emits NDJSON regardless of `--format` — one JSON object per line,
deltas and then exactly one `closed` line naming why the stream ended
(`timeout`, `daemon_stopped`, or `content_rewritten`) — so a `while read line` consumer terminates.
It cannot be combined with `--fleet` (fleet queries use bounded endpoint fan-out)
or with `--tail` (a follower starts from `--after` or from now, so it has no
tail window), and `--timeout` only applies to it. `--tail`/`--after` are
likewise refused with `--message-limit`, which anchors at the head, and with
`--fleet`.

**Example output:**
```
[2024-01-15 10:30] Session abc123def456 (claude_code)
Project: /path/to/my-app
Duration: 1234s | Messages: 25 | Tools: 12

[10:30:15] user:
Fix the authentication bug

[10:30:45] assistant:
I'll look into the authentication code...
  [Read] src/auth.py
  [Edit] src/auth.py
```

## recall stats

Analytics subcommands for usage patterns.

### recall stats (overview)

```bash
recall stats [--json]
```

**Output:**
```
Overview
  Sessions: 142
  Messages: 3567
  Tool calls: 1234
  Bash calls: 456
```

### recall stats tools

Tool usage frequency.

```bash
recall stats tools [--json]
```

**Output:**
```
Bash: 456
Read: 312
Edit: 234
Glob: 156
Grep: 89
Write: 45
```

### recall stats bash

Bash command breakdown and permission suggestions.

```bash
recall stats bash [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--suggest` | Generate permission suggestions for auto-approval |
| `--json` | Output results as JSON |

**Without --suggest:**
```
git status: 45
npm test: 32
git diff: 28
npm install: 15 (compound)
```

**With --suggest --json:**
```json
{
  "suggestions": [{"pattern": "git status *", "count": 45, "confidence": "high", "reason": "..."}],
  "skipped": [{"pattern": "rm *", "count": 12, "reason": "Destructive command"}]
}
```

`confidence` is `high`, `medium`, or `review`; `review` covers compound commands
and low usage volume and needs a human decision before it becomes an allow rule.
`skipped` lists destructive commands that are never suggested.

### recall stats skills

Fail-closed skill invocation census across Claude Code, Codex, Pi Agent, Grok,
and Kimi Code.

```bash
recall stats skills [--since 30d] [--source codex --source grok] [--local] [--json]
```

| Option | Description |
|--------|-------------|
| `--since` | Time window such as `30d` or `12h`; the all-time control ignores this bound |
| `--source` | Source to include; repeat for multiple sources |
| `--local` | Query only the current daemon instead of the configured fleet |
| `--fleet-config` | Alternate fleet inventory path |
| `--json` | Emit `{rows, coverage}` as JSON |

Without `--local`, the command queries local once plus distinct configured
endpoints; recognized inventoried self folds into local. Missing inventory,
any selected endpoint failure (including local), unsupported remote CLI,
invalid payload, or incomplete source coverage exits nonzero and emits no
census. Each row reports `skill_name`, `source`, `host`, `invocations`, and
distinct `sessions`. Coverage reports expected/successful hosts, covered
sources, windowed population counts, unattributed candidates, and an all-time
`control` population. An empty control is a broken or empty detector, not a
never-fired result.

Default scope never starts its unavailable local daemon or uses a poll snapshot:
it fails with exit 1 and no census rows/coverage, even if all remotes succeed.
Structured output retains the error envelope; text stdout is empty. Explicit
`stats skills --local` keeps ordinary local-only startup/snapshot eligibility.

### recall stats tokens

Token usage by project.

```bash
recall stats tokens [--json]
```

**Output:**
```
/path/to/project-a: 125000 in / 45000 out
/path/to/project-b: 89000 in / 32000 out
```

### recall stats usage

Token totals for the fleet ledger, grouped by source x model x host.

```bash
recall stats usage [--since 30d] [--fleet] [--json]
```

| Option | Description |
|--------|-------------|
| `--since` | Time window like `30d` or `12h`, same grammar as `recall list --since` |
| `--fleet` | Query calling daemon over local RPC plus distinct inventory remotes; merge results |
| `--fleet-inventory-only` | With --fleet, select only inventory endpoints; listed self still uses local RPC |
| `--fleet-config` | Alternate fleet inventory path |
| `--json` | Output rows as JSON |

Each row reports `input_tokens`, `cached_input_tokens`, `output_tokens`,
`fresh_input_tokens` (`input - cached`, when both are known), and `session_count`.
Sessions whose input and output tokens are both NULL are excluded, so a Grok
session that has not been harvested yet does not dilute totals. There are no cost
or currency fields.

**JSON row:**
```json
{
  "source": "claude_code",
  "model": "claude-opus-4-8",
  "host": "build-box",
  "input_tokens": 5875495890,
  "cached_input_tokens": 0,
  "output_tokens": 28721331,
  "fresh_input_tokens": null,
  "session_count": 125
}
```

The `host` dimension is populated by `recall index --host` (see `recall index`)
and is always present on list / search / show / stats usage rows.

## recall fleet status

Probe hosts listed in `~/.config/recall/fleet.toml` (or `RECALL_FLEET_PATH` /
`--config`): reachability, binary version, daemon version, version drift.

```toml
# ~/.config/recall/fleet.toml
[[host]]
name = "devbox"
ssh = "devbox.example.ts.net"
```

```bash
recall fleet status
recall fleet status --json
```

Live fleet uses local RPC for the selected caller and one-shot SSH per selected
remote (`BatchMode=yes`, `RemoteCommand=none`). Offline ingest (`index --root`)
remains available for bulk import.

`list`, `search`, `show`, `live`, and `stats usage` accept `--fleet` to query
the calling daemon over local RPC plus inventory endpoints. Recognized self
contributes once. List/search/live apply a single global limit, so a selected
host may have no rows in the returned page. Failed selected endpoints, including
the caller, produce `fleet: skip` warnings on stderr; list/search/live/usage
succeed if any selected endpoint succeeds (even with an empty reply), while show
keeps unique-hit/ambiguity/not-found rules. The census requires every endpoint.
Keep stderr for partial-result diagnostics with fleet `show`, `stats usage`,
and the default `list` and `search` arrays. Fleet `live` and list/search with
`--with-coverage` also report endpoint failures in `coverage`.
Fleet list and search return JSON arrays by default. Use
`--fleet --with-coverage --json` for the v2 envelope with `sessions` for rows,
`coverage` for endpoint accounting and truncation, and null `watching` and
`next_cursor`. `coverage.hosts` records `received` for answering endpoints,
including zero, or `error` on failure. The flag also supports JSONL and TOON.
Fleet text list and search report received rows omitted by merging on stderr.
Fleet text `list`, `search`, and `live` rows and the `show` session header
append `host=NAME` using the same `host` value as JSON, matching `stats usage`.
Names containing only ASCII letters, digits, `.`, `_`, and `-` remain plain;
other names are quoted JSON strings with non-ASCII and control characters escaped.
The same encoding applies to usage, skill-census and inventory host text, and
host fragments in ambiguity, scope and fleet failure diagnostics, including
ordinary commands. Plain host names and raw structured error messages retain
their existing output.
Other ordinary text is unchanged.
`--host` on fleet list/live/show selects an endpoint before reads, using its
inventory name, canonical caller name or declared self alias; it does not filter
stored origins. Search and usage have no endpoint selector. Genuine stored
origin hosts survive; missing/empty/`local` labels use the canonical caller or
remote inventory name. IDs and duplicate imported histories are not deduplicated.
`fleet status` tests only inventory SSH routes.

Aggregate fleet reads and default `stats skills` never start the calling daemon
or select/use a poll snapshot, including guidance/notices. With an unavailable
local daemon, default `stats skills` fails with exit 1 and no census rows or
coverage payload, even if all remotes succeed: structured output is the existing
error envelope, text has empty stdout and an error on stderr.
`stats skills --local` retains ordinary local-only startup/snapshot eligibility.

Set `hostname` to the caller's exact short hostname when a self entry uses an
alias, an FQDN such as `caller.example.com`, or different case such as `CALLER`. For
caller `caller`, `hostname = "caller"` folds either entry into local RPC once.
Alternatively rename the entry to `caller`. Without the declaration or rename,
those names remain separate SSH endpoints and can count the same machine twice.
No automatic DNS, domain removal or case folding occurs. Distinct machines with
the same short hostname require distinct effective identities and display names
for foreign entries; a foreign endpoint must not use the caller's identity.
Automatic identity discovery is outside this contract.

With `--fleet`, `--fleet-inventory-only` selects only inventory endpoints; an
explicitly listed caller still uses local RPC. This restores inventory membership,
including empty-inventory refusal, but not byte-for-byte SSH-to-self failures,
tie order or fallback labels. It requires `--fleet` (otherwise exit 2) and also
accepts the JSON parameter `fleet_inventory_only`. No config/environment toggle
changes this default. The census accepts neither compatibility switch.

```bash
recall list --fleet --fleet-inventory-only --since 7d
```

With no fleet inventory, default `--fleet` queries read the calling daemon
alone. Default `stats skills` still requires a nonempty configured inventory and
complete coverage; `--local` selects a local-only census. Invalid inventory fails
validation (exit 2) before primary or advisory reads. `fleet status` still succeeds
with zero inventory hosts and an empty table.

## JSON Output

All commands support `--json` for machine-readable output. JSON output includes all fields and is suitable for piping to `jq` or programmatic processing.

```bash
recall list --json | jq '.[] | .id'
recall stats tools --json | jq 'max_by(.count)'
```

## Data Locations

| Data | Path |
|------|------|
| Database | `~/.local/share/recall/recall.duckdb` |
| Lock file | `~/.local/share/recall/recall.lock` |
| Claude Code sessions | `~/.claude/projects/**/*.jsonl` |
| Codex sessions | `~/.codex/sessions/**/rollout*.jsonl` |
| Pi Agent sessions | `~/.pi/agent/sessions/**/*.jsonl` |
| Grok sessions | `~/.grok/sessions/**/chat_history.jsonl` |
| Grok usage log | `~/.grok/logs/unified.jsonl` |
| Kimi Code sessions | `~/.kimi-code/sessions/**/wire.jsonl` |
| Antigravity CLI sessions | `~/.gemini/antigravity-cli/brain/**/.system_generated/logs/transcript_full.jsonl` |
