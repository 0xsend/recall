# Contextual retrieval

[Contextual retrieval](https://www.anthropic.com/news/contextual-retrieval) improves retrieval by prepending a small context prefix to each chunk before embedding and BM25 indexing. recall applies that prefix to CONTENT and THINKING messages at index time; search queries are left unchanged. Bash commands are deliberately not contextualized so normalized bash cache reuse remains stable. Reranking is out of scope.

## Daemon enrichment capacity

The daemon processes missing message and tool embeddings in units of at most
128 items. Each unit has an 8 MiB payload budget; a single larger item can occupy
an exclusive unit up to 64 MiB. Budgets use a conservative UTF-8 estimate of four
bytes per character. Existing processed rows, including NULL-vector markers,
are preserved during ordinary enrichment.

LLM context keeps its existing history input, separately from the messages that
receive new embeddings. A full-history dependency admits at most 65,536 message
and tool rows and 128 MiB. An input above capacity remains pending with its raw
history intact. `recall daemon status --json` reports the last enrichment error;
requested indexing or recomputation reports the failure to its caller. Context
is not shortened to conceal an admission failure.

Independent items within capacity continue to make progress even when an earlier
item is oversized. A requested run processes its admissible portion and then
reports retained oversized inputs as a failure. A full-history LLM dependency
failure still prevents publication of the messages that depend on that history.

Explicit `recall index --recompute-context` operates in the same bounded units.
With embedding enabled it replaces selected message vectors even when the new
context prefix is identical. Tool vectors retain their existing values.

## Modes

| Mode | Behavior |
|------|----------|
| `off` | Default. No prefix and no LLM calls. |
| `template` | Static `[{git_repo} {branch}]` prefix. No LLM calls. Cheapest option. |
| `llm-local` | Per-message 50-100 token context through a local MLX model. Defaults to `mlx-community/Llama-3.2-3B-Instruct-4bit` (~2 GB on disk), runs on Apple Silicon Metal GPU, uses no network after the model download, and requires the `[mlx]` extra. Set `model = "mlx-community/Llama-3.2-1B-Instruct-4bit"` under `[embedding.context]` (~700 MB, roughly 3x faster) on tight RAM budgets at the cost of summary quality. |
| `llm-remote` | Per-message context through the Anthropic API with prompt caching. Defaults to `claude-haiku-4-5-20251001`, requires the `[anthropic]` extra and an API key, and uses the paid API. Sends transcript text (the message and a window of its surrounding session) off the host to Anthropic's API. |
| `llm-codex` | Context through the local `codex exec` CLI. Defaults to `gpt-5.4-mini` and requires the `codex` CLI on `PATH`. Sends transcript text (the message and a window of its surrounding session) off the host to OpenAI through the Codex CLI. |

`off`, `template`, and `llm-local` keep all transcript data on the host. Only `llm-remote` and `llm-codex` send transcript text to a third-party model provider.

`template` mostly reorders results without large quality wins: the repeated repo/branch prefix can dilute IDF for common path and branch terms. The LLM modes are where meaningful retrieval gains are expected, because they match Anthropic's per-chunk context technique.

Gains depend on the corpus and the queries. In a small development pilot, per-message LLM prefixes did not improve task completion over keyword retrieval; that result does not establish how other workloads or backends behave. Start with `off` or `template`, and enable an `llm-*` mode only after measuring a benefit on your own workload.

When a request to `llm-remote` or `llm-codex` fails, the daemon log names the kind of failure, the HTTP status when there is one, and the setting to check. It leaves out the provider's own error text, because that text can repeat parts of the session. To read it, send a small request yourself: call the endpoint at `base_url`, or run `codex exec` with the configured model.

The daemon checks configured LLM prerequisites before listening, even when
embeddings are disabled. A missing extra, credential, executable, or proven
native dependency failure makes startup exit 1. The diagnostic names the
failed prerequisite and how to fix it. You can also set `mode = "template"`
or `"off"` and start again.

MLX startup checks local dependencies without loading model weights. If the
native import does not finish within its check window, the daemon logs that
availability is unconfirmed. `recall index` checks the selected backend at
run start, including whether it can load the configured model. It reports an
unavailable backend before writing any data for the request.

## Configuration

Configure contextual retrieval in `~/.config/recall/config.toml`:

```toml
[embedding.context]
mode = "off"           # off | template | llm-local | llm-remote | llm-codex
fallback = "template"  # template | off | error
model = "mlx-community/Llama-3.2-3B-Instruct-4bit"
max_tokens = 120
batch_size = 8
min_chars = 50
```

| Key | Purpose |
|-----|---------|
| `mode` | Context mode to use for new writes. Existing rows keep their stored mode until `--recompute-context` is used. |
| `fallback` | Policy for transient per-message failures of an available `llm-*` backend (timeout, rate limit, network, or an `llm-remote` endpoint that answers with something other than a model message, such as a web page, or a `codex exec` run that ends without an answer). A model message with no text is not a failure: it is written with no prefix. `template` writes the template prefix and continues; `off` writes no prefix and continues; `error` aborts the run. |
| `model` | LLM model for the `llm-*` modes. The remote and codex backends substitute their own default when this remains at the default local model value. |
| `max_tokens` | Maximum generated prefix length for LLM modes. |
| `batch_size` | LLM context-generation batch size during indexing. |
| `min_chars` | Skip LLM contextualization for tiny messages. Skipped rows make no LLM call, spend no tokens, and are written with no prefix. |

Environment variables override the config file. Indexing runs inside the daemon, so set them in the daemon's environment (its launchd/systemd unit), not only in your shell:

| Variable | Purpose |
|----------|---------|
| `RECALL_CONTEXT_MODE` | Override `mode` |
| `RECALL_CONTEXT_FALLBACK` | Override `fallback`: `template`, `off`, or `error` |
| `RECALL_CONTEXT_MODEL` | Override the context model |

## CLI

`recall index` accepts per-run context controls. `--context` travels with the request to the daemon, so it is the reliable per-run override:

```bash
recall index --context template --recompute-context --since 7d
recall index --context llm-local --recompute-context --since 24h
recall index --recompute-context --only-mode off
```

| Flag | Purpose |
|------|---------|
| `--context MODE` | Override the configured context mode for this run. |
| `--recompute-context` | Rebuild stored context for existing CONTENT and THINKING rows, re-embed those rows, and rebuild FTS. |
| `--since DUR` | Limit context recomputation to recent sessions, such as `7d` or `24h`. |
| `--only-mode MODE` | Limit context recomputation to rows currently stored with the given mode. |

On a host whose configured mode is `llm-local`, `llm-remote`, or `llm-codex`, pin `--context template` for any full re-parse; see [Full re-parse on an LLM-context host](reconciliation-operations.md#full-re-parse-on-an-llm-context-host).

## Enabling llm-local

The bootstrap installer auto-selects the `[mlx]` extra on Darwin arm64. From a clone, install it with:

```bash
uv pip install -e 'packages/recall[mlx]'
```

For an existing stable install, reinstall with the extra from a release tag:

```bash
uv tool install --reinstall "recall[mlx] @ git+https://github.com/0xsend/recall.git@<TAG>#subdirectory=packages/recall"
```

## Enabling llm-remote

Install the `[anthropic]` extra (the installer does not select it):

```bash
uv tool install --reinstall "recall[anthropic] @ git+https://github.com/0xsend/recall.git@<TAG>#subdirectory=packages/recall"
```

Provide the key through `ANTHROPIC_API_KEY` in the daemon's environment, or through `api_key` under `[embedding.context]` in `~/.config/recall/config.toml`. Never pass the key on the command line.

## Visibility

`recall stats` surfaces contextualization counters from the most recent successful run:

| Counter | Meaning |
|---------|---------|
| `last_context_messages` | Messages whose context was written or rewritten. |
| `last_context_mode` | Resolved context mode for that run. |
| `last_context_input_tokens` | LLM input tokens used by that run. |
| `last_context_output_tokens` | LLM output tokens used by that run. |
| `last_context_model` | Context model used by that run, or empty for non-LLM modes. |

These counters describe the most recent successful run, not the current config.
