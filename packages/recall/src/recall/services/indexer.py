from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from array import array
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from functools import partial
from itertools import batched
from pathlib import Path
from typing import BinaryIO, Literal, NamedTuple, TypedDict, cast

import duckdb

from recall.core.config import AppConfig, ContextConfig, EmbeddingConfig, SourceConfig
from recall.core.embeddings import EmbeddingBackend
from recall.core.failure_observation import FailureObserver
from recall.core.fts_text import derive_fts_text, has_non_whitespace, sql_derive_fts
from recall.core.ids import message_id as make_message_id
from recall.core.ids import session_id as make_session_id
from recall.core.ids import tool_call_id as make_tool_call_id
from recall.core.index_request import resolve_worker_count
from recall.core.models import (
    ClaudeUsageFull,
    ClaudeUsageSuffix,
    Message,
    ParseResult,
    Session,
    TailFacts,
    ToolCall,
    check_claude_aggregate,
)
from recall.core.source_io import open_source, read_blocks
from recall.core.source_path import SourcePath
from recall.core.telemetry import Stage, measured
from recall.core.time import to_naive_utc, utcnow_naive
from recall.core.tool_format import derive_tool_call_fts_text
from recall.core.transcripts import require_transcript_path, transcript_file, transcript_identity
from recall.core.types import ABSOLUTE_TOKEN_SOURCES, Role, RunKind, Source
from recall.db import (
    claude_usage,
    create_fts_indexes,
    fts_sidecar,
    insert_messages,
    insert_session,
    insert_tool_calls,
)
from recall.db.connection import batched_read_batches, registered_relation
from recall.db.fatal import is_fatal_db_invalidation
from recall.db.fts_sidecar import ensure_sidecar
from recall.db.fts_sidecar_stage import KeywordStage, KeywordTurn, OwnedKeywordTurn, Publication
from recall.db.lease import DbLease, StandaloneLifetime, TransactionCapability
from recall.db.mutations import execute_count
from recall.db.pending_embeds import batch_pending_embeds
from recall.db.queries import (
    delete_removed_messages,
    delete_removed_tool_calls,
    delete_tool_call_tail_facts,
    fetch_tool_use_ids,
    id_set_predicate,
    insert_tool_results,
    insert_tool_use_ids,
    resolve_tool_call_ids,
    retire_stop_markers,
    upsert_stop_markers,
)
from recall.db.semantic_repair import (
    insert_message_embeddings,
    insert_tool_call_embeddings,
    invalidate_message_embeddings,
    invalidate_tool_call_embeddings,
    reclassify_message_embeddings,
)
from recall.parsers import SessionParser, all_parsers, get_parser
from recall.services.context import resolve_message_contexts_on
from recall.services.context_backends import ContextBackend, ensure_context_backend
from recall.services.moves import find_moved_predecessors
from recall.services.preparation import PreparationFactory, PreparationQueue, StandalonePreparation
from recall.services.run_completion import (
    Cancelled,
    Failed,
    RunAttempt,
    RunScope,
    begin_run_on,
    index_record,
    record_completion_on,
    report_completion_failure,
)

logger = logging.getLogger("recall.indexer")

# TailFacts is frozen with only immutable fields, so one shared empty value is
# a safe default for every write path that has none.
_NO_TAIL_FACTS = TailFacts()


def _bootstrap_logging_for_bare_caller(verbose: bool) -> None:
    """Give a bare in-process caller a log handler, and only a bare one.

    A script or test that calls this module directly has no logging set up, so
    without this its output goes through Python's lastResort handler (bare
    WARNING+ text, no timestamp) or nowhere at all. An entry point that owns its
    own logging — the daemon (`recall.cli.daemon._configure_daemon_logging`) —
    has already put a handler on the root logger, and a library call must not
    re-level the process it happens to be running inside.
    """
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)


def _prepare_context_run(context_config: ContextConfig) -> ContextRun:
    # ensure_context_backend hard-fails (ContextBackendUnavailableError) when an
    # llm-* mode is configured but its backend is unsupported on this host —
    # always, independent of `fallback`. `fallback` now governs only transient
    # per-message generation failures (resolve_message_context), not a missing
    # backend: silently degrading to template hid misconfiguration (REQ-CTX-020).
    backend = ensure_context_backend(context_config)
    return ContextRun(config=context_config, backend=backend, mode=context_config.mode)


def _resolve_session_message_contexts(
    session: Session,
    context_config: ContextConfig,
    backend: ContextBackend | None,
    *,
    targets: list[Message] | None = None,
) -> SessionContextStats:
    return _resolve_session_message_contexts_on(
        session, context_config, backend, targets=targets, observer=StandaloneLifetime()
    )


@measured(Stage.CONTEXT)
def _resolve_session_message_contexts_on(
    session: Session,
    context_config: ContextConfig,
    backend: ContextBackend | None,
    *,
    targets: list[Message] | None = None,
    observer: FailureObserver,
) -> SessionContextStats:
    target_messages = session.messages if targets is None else targets
    input_tokens = 0
    output_tokens = 0
    model: str | None = None
    contextualized_messages = 0
    results = resolve_message_contexts_on(
        session, target_messages, context_config, backend, observer=observer
    )
    for message, result in zip(target_messages, results, strict=True):
        message.context_text = result.prefix
        message.context_mode = result.mode
        if result.mode != "off" and result.prefix and (message.content or message.thinking):
            contextualized_messages += 1
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        if result.model is not None:
            model = result.model
    return SessionContextStats(
        messages=contextualized_messages,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
    )


def _resolve_session_write_contexts(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    context_run: ContextRun,
    *,
    is_full_parse: bool,
    observer: FailureObserver,
    snapshot: SessionWriteSnapshot | None = None,
) -> SessionContextStats:
    if is_full_parse:
        # Re-parsing is not re-summarizing.  Message ids are deterministic and
        # transcripts are append-only, so a stored LLM summary is still valid;
        # re-earning it costs a model call per message, and resolving it under
        # a cheaper mode would overwrite it with nothing (REQ-INDEX-021).
        reused = _apply_stored_contexts(conn, session, snapshot=snapshot)
        pending = [message for message in session.messages if not message.context_text]
        stats = _resolve_session_message_contexts_on(
            session,
            context_run.config,
            context_run.backend,
            observer=observer,
            targets=pending,
        )
        return replace(stats, messages=stats.messages + reused, reused=reused)
    # Checkpoint normalization restores the complete native metadata before
    # applying current overrides. Context uses that same projection as storage.
    if context_run.config.mode not in {"llm-local", "llm-remote"}:
        return _resolve_session_message_contexts_on(
            session,
            context_run.config,
            context_run.backend,
            observer=observer,
        )

    context_session = session.model_copy(
        update={"messages": [*_load_session_messages(conn, session.id), *session.messages]}
    )
    return _resolve_session_message_contexts_on(
        context_session,
        context_run.config,
        context_run.backend,
        observer=observer,
        targets=session.messages,
    )


def _apply_stored_contexts(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    snapshot: SessionWriteSnapshot | None = None,
) -> int:
    """Stamp previously stored LLM context onto freshly parsed messages.

    Only `llm-*` context is carried forward: it costs a model call to produce
    and is the value a re-parse would otherwise destroy.  Template prefixes
    are derived and free to rebuild, so they stay out of this and refresh
    with the session metadata they are built from.

    Legacy contexts have no saved dependency fingerprint, so the stored
    normalized conversation, tools and their association included, must be
    exactly a prefix of the parsed one. An append keeps every stored context,
    as the suffix write and a moved transcript's carry-over do (REQ-CTX-004,
    REQ-INDEX-027). The one stored message a later record may still complete
    is the last: a step stored mid-stream is amended in place by the records
    after it. When only that message differs, every earlier context is kept
    and the amended message is rendered again. A change anywhere earlier keeps
    none.

    Returns how many messages kept a stored context.
    """
    if not session.messages:
        return 0
    previous_rows = (
        snapshot.rows if snapshot is not None else _load_persisted_session_rows(conn, session.id)
    )
    if previous_rows is None:
        return 0
    if not any(row[10] in _LLM_CONTEXT_MODES for row in previous_rows.message_rows):
        return 0
    previous = _stored_contexts(previous_rows)
    parsed = _context_inputs(session)
    if _is_context_prefix(previous.inputs, parsed):
        return _stamp_message_contexts(previous.contexts, session)
    if _completes_last_message(previous.inputs, parsed):
        assert previous.last_message_id is not None
        previous.contexts.pop(previous.last_message_id, None)
        return _stamp_message_contexts(previous.contexts, session)
    return 0


@dataclass(frozen=True)
class _StoredContexts:
    inputs: tuple[object, ...]
    contexts: dict[str | int, tuple[str, str]]
    last_message_id: str | None


def _stored_contexts(previous: PersistedSessionRows) -> _StoredContexts:
    """Project the writer's stored rows onto the exact context dependency proof.

    The same snapshot supplies context reuse and the subsequent changed-column
    comparison. Vector references stay unread and no message models are built.
    """
    rows = previous.message_rows
    tools: dict[str | None, list[tuple[object, ...]]] = {str(row[0]): [] for row in rows}
    tools[None] = []
    for call in previous.tool_call_rows:
        # Calls whose message companion is absent are orphans, as in show.
        tools.get(cast(str | None, call[2]), tools[None]).append(
            (call[3], call[4], _normalize_json_value(call[5]), call[6])
        )
    return _StoredContexts(
        inputs=(
            previous.identity_row[1],
            tuple(
                (row[2], row[3], row[4], row[5], row[8], tuple(tools[str(row[0])])) for row in rows
            ),
            tuple(tools[None]),
        ),
        contexts={
            str(row[0]): (cast(str, row[9]), cast(str, row[10]))
            for row in rows
            if row[10] in _LLM_CONTEXT_MODES
        },
        last_message_id=str(rows[-1][0]) if rows else None,
    )


def _completes_last_message(stored: tuple[object, ...], parsed: tuple[object, ...]) -> bool:
    """Whether `parsed` is `stored` with its last message only extended, then appended to.

    Extended means what a step still streaming gains: text that grows from what
    was stored, and tool calls after the stored ones. Any other difference in
    that message, such as an edited text or a changed tool input, is a change.
    """
    source, messages, orphans = stored
    _, parsed_messages, _ = parsed
    assert isinstance(messages, tuple) and isinstance(parsed_messages, tuple)
    if not messages or len(parsed_messages) < len(messages):
        return False
    # Everything before it, and the orphan calls, must already be an exact prefix.
    if not _is_context_prefix((source, messages[:-1], orphans), parsed):
        return False
    idx, role, content, thinking, agent_id, tools = messages[-1]
    new_idx, new_role, new_content, new_thinking, new_agent_id, new_tools = parsed_messages[
        len(messages) - 1
    ]
    assert isinstance(tools, tuple) and isinstance(new_tools, tuple)

    def grows(old: object, new: object) -> bool:
        return old is None or (
            isinstance(old, str) and isinstance(new, str) and new.startswith(old)
        )

    return (
        (idx, role, agent_id) == (new_idx, new_role, new_agent_id)
        and grows(content, new_content)
        and grows(thinking, new_thinking)
        and new_tools[: len(tools)] == tools
    )


_LLM_CONTEXT_MODES = ("llm-local", "llm-remote", "llm-codex")


def _is_context_prefix(previous: tuple[object, ...], current: tuple[object, ...]) -> bool:
    """Whether `current` is `previous` with messages and orphan calls appended."""
    source, messages, orphans = previous
    current_source, current_messages, current_orphans = current
    assert isinstance(messages, tuple) and isinstance(orphans, tuple)
    assert isinstance(current_messages, tuple) and isinstance(current_orphans, tuple)
    return (
        source == current_source
        and current_messages[: len(messages)] == messages
        and current_orphans[: len(orphans)] == orphans
    )


def _stamp_contexts(
    previous: Session,
    session: Session,
    *,
    by_position: bool = False,
    except_ids: frozenset[str] = frozenset(),
) -> int:
    """Stamp `previous`'s stored `llm-*` contexts onto matching messages of `session`."""
    stored = {
        (message.idx if by_position else message.id): (message.context_text, message.context_mode)
        for message in previous.messages
        if message.context_mode in _LLM_CONTEXT_MODES and message.id not in except_ids
    }
    return _stamp_message_contexts(stored, session, by_position=by_position)


def _stamp_message_contexts(
    stored: Mapping[str | int, tuple[str, str]], session: Session, *, by_position: bool = False
) -> int:
    if not stored:
        return 0
    reused = 0
    for message in session.messages:
        entry = stored.get(message.idx if by_position else message.id)
        if entry is None or not entry[0]:
            continue
        message.context_text, message.context_mode = entry
        reused += 1
    return reused


def _context_inputs(session: Session) -> tuple[object, ...]:
    def tools(calls: list[ToolCall]) -> tuple[object, ...]:
        return tuple(
            (call.idx, call.tool_name, _normalize_json_value(call.tool_input), call.bash_command)
            for call in calls
        )

    return (
        session.source,
        tuple(
            (
                message.idx,
                message.role,
                message.content,
                message.thinking,
                message.agent_id,
                tools(message.tool_calls),
            )
            for message in session.messages
        ),
        tools(session.orphan_tool_calls),
    )


def _message_context(
    message: Message,
    *,
    fallback_context_text: str = "",
    fallback_context_mode: str = "off",
) -> tuple[str, str]:
    if message.context_text or message.context_mode != "off":
        return message.context_text, message.context_mode
    return fallback_context_text, fallback_context_mode


def _log_failed_transaction(exc: BaseException, *, session_id: str, site: str) -> None:
    """Record what failed a write transaction *before* the rollback runs.

    A rollback is not a safe place to learn the cause.  DuckDB reverts a failed
    commit internally, and when that revert throws it raises ``FatalException``
    -- an uncaught C++ exception that ``abort()``s the process.  The original
    error dies with it, the client sees only ``connection closed by daemon``,
    and ``is_fatal_db_invalidation`` never runs because there is no process
    left to run it.  Diagnosing one such abort took seven discarded hypotheses
    precisely because nothing had written the cause down.

    This is the last point that is guaranteed to execute while the cause is
    still in hand, so it logs unconditionally rather than depending on the
    exception propagating.
    """
    detail = ""
    if isinstance(exc, duckdb.FatalException):
        detail = (
            " (fatal: DuckDB has invalidated this database instance for the"
            " life of the process; the daemon must restart to recover)"
        )
    logger.error(
        "write transaction failed site=%s session=%s %s: %s%s",
        site,
        session_id,
        type(exc).__name__,
        exc,
        detail,
    )


def _insert_messages(
    conn: duckdb.DuckDBPyConnection,
    messages: Iterable[Message],
    *,
    stage: KeywordStage,
    context_text: str = "",
    context_mode: str = "off",
) -> None:
    materialized = list(messages)
    contexts = {
        message.id: _message_context(
            message,
            fallback_context_text=context_text,
            fallback_context_mode=context_mode,
        )
        for message in materialized
    }
    insert_messages(stage.transaction, materialized, context_by_message=contexts)
    stage.messages(
        (
            message.id,
            derive_fts_text(contexts[message.id][0], message.content),
            derive_fts_text(contexts[message.id][0], message.thinking),
        )
        for message in materialized
    )


def _context_version_for_mode(mode: str) -> int:
    from recall.services.embeddings import context_version_for_mode

    return context_version_for_mode(mode)


@dataclass(frozen=True)
class IndexSummary:
    total: int
    indexed: int
    skipped: int
    failed: int
    changed: int = 0
    fts_rebuilt: bool = False
    total_seconds: float = 0.0
    context_messages: int = 0
    context_reused: int = 0
    context_mode: str = "off"
    context_input_tokens: int = 0
    context_output_tokens: int = 0
    context_model: str | None = None
    # Sources reconciliation still owed when the request returned, and how many
    # it served in the last minute (None before it has served any). A plain
    # incremental request reports the backlog it handed to the shared drain
    # rather than waiting it out (`REQ-RECON-025`).
    backlog_pending: int = 0
    backlog_drain_per_minute: float | None = None
    # source -> count of sidecar-bearing sessions that parsed with no start
    # timestamp this run. Empty is the healthy case (REQ-INDEX-019).
    metadata_drift: dict[str, int] = field(default_factory=dict)
    backup_path: str | None = None


@dataclass(frozen=True)
class StoredVector:
    """Whatever embedding the database stores at one row's field, unread.

    Reading a long session's vectors, even only whether each is present,
    fetches every vector block and costs seconds under the writer, while a
    rewrite leaves almost all of them where they are. Persisted rows carry
    this reference in each vector's place; `_read_stored_vectors` reads the
    few that move, are compared or are invalidated, absent ones as None.
    """

    owner_id: str
    column: Literal["content_embedding", "thinking_embedding", "bash_embedding"]


@dataclass(frozen=True)
class PersistedSessionRows:
    identity_row: tuple[object, ...]
    session_row: tuple[object, ...]
    message_rows: list[tuple[object, ...]]
    tool_call_rows: list[tuple[object, ...]]


@dataclass(frozen=True)
class SessionWriteSnapshot:
    """Stored rows shared by capture validation, context resolution and writing."""

    rows: PersistedSessionRows | None


def _load_session_write_snapshot(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    host: str | None,
    capture: ParseResult | None = None,
) -> SessionWriteSnapshot:
    """Normalize identity before loading rows for validation and publication."""
    assert capture is None or capture.session is session
    _normalize_session_identity(conn, session, host=host, capture=capture)
    return SessionWriteSnapshot(_load_persisted_session_rows(conn, session.id))


@dataclass(frozen=True)
class _BoundSessionIdentity:
    """Session binding facts read once during identity normalization."""

    session_id: str
    catalog_session_id: str | None
    identity: tuple[object, ...] | None


@dataclass(frozen=True)
class _ExistingSessionState:
    """Existing session_state row read once on the incremental suffix path."""

    started_at: datetime | None
    cwd: str | None
    git_repo: str | None
    input_tokens: int | None
    output_tokens: int | None
    host: str | None


def _normalize_session_identity(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    host: str | None = None,
    capture: ParseResult | None = None,
    known_session_id: str | None = None,
) -> _BoundSessionIdentity | None:
    """Use the persisted path binding, or adopt one uniquely proven move.

    Adapters allocate path-derived ids without a database. All publication paths
    normalize those ids before comparing history or deriving context. Children
    keep their positional identity in the adopted session's namespace.
    """
    from recall.core.types import default_session_host
    from recall.db.source_files import source_key

    if known_session_id is not None:
        catalog_sid: str | None = known_session_id
    else:
        catalog_row = conn.execute(
            "SELECT session_id FROM source_files WHERE source_key = ?",
            [source_key(session.source.value, session.source_path)],
        ).fetchone()
        catalog_sid = (
            str(catalog_row[0]) if catalog_row is not None and catalog_row[0] is not None else None
        )
    stored_identity: tuple[object, ...] | None = None
    if catalog_sid is not None:
        session_row = conn.execute(
            """SELECT id, source, source_path, source_session_id,
                      root_source_session_id, agent_id, agent_type, agent_description
               FROM sessions WHERE id = ?""",
            [catalog_sid],
        ).fetchone()
        if (
            session_row is not None
            and session_row[1] == session.source.value
            and session_row[2] == session.source_path
        ):
            bound: tuple[object, ...] | None = (session_row[0],)
            stored_identity = tuple(session_row[3:])
        else:
            bound = None
    else:
        bound_row = conn.execute(
            """SELECT id, source_session_id, root_source_session_id,
                      agent_id, agent_type, agent_description
               FROM sessions WHERE source = ? AND source_path = ?""",
            [session.source.value, session.source_path],
        ).fetchone()
        if bound_row is not None:
            bound = (bound_row[0],)
            stored_identity = tuple(bound_row[1:])
        else:
            bound = None
    predecessors: tuple[str, ...] = ()
    if bound is not None:
        identity = str(bound[0])
    elif capture is not None and capture.next_byte_offset > 0:
        predecessors = find_moved_predecessors(
            conn,
            capture,
            host=host if host is not None else default_session_host(),
        )
        identity = predecessors[0] if predecessors else session.id
    else:
        identity = session.id
    allocated = (
        conn.execute("SELECT source_path FROM sessions WHERE id = ?", [identity]).fetchone()
        if bound is None
        else None
    )
    if (
        allocated is not None
        and str(allocated[0]) != session.source_path
        and not predecessors
        and identity == make_session_id(session.source.value, session.source_path)
    ):
        # The original path can be reused after its identity moved away.
        # Its path hash is occupied; allocate from this file's incarnation.
        signature = transcript_file(Path(session.source_path)).stat()
        incarnation = (
            f"{session.source.value}:{session.source_path}:{signature.st_dev}:"
            f"{signature.st_ino}:{signature.st_ctime_ns}"
        )
        identity = hashlib.sha256(incarnation.encode()).hexdigest()[:32]
        assert conn.execute("SELECT 1 FROM sessions WHERE id = ?", [identity]).fetchone() is None
    if identity != session.id:
        session.id = identity
        for message in session.messages:
            message.id = make_message_id(identity, message.idx)
            message.session_id = identity
            for call in message.tool_calls:
                call.session_id = identity
                call.message_id = message.id
                call.id = make_tool_call_id(message.id, call.idx)
        for call in session.orphan_tool_calls:
            call.session_id = identity
            call.message_id = None
            call.id = make_tool_call_id(None, call.idx, identity)
    if bound is not None:
        return _BoundSessionIdentity(
            session_id=identity,
            catalog_session_id=catalog_sid,
            identity=stored_identity,
        )
    return None


def _publish_session_binding(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    bound_identity: _BoundSessionIdentity | None = None,
) -> None:
    """Transfer catalog ownership and publish native identity inside the content transaction."""
    from recall.db.source_files import source_key as catalog_key

    lineage = session.lineage
    lineage_values = (
        (None, None, None, None)
        if lineage is None
        else (
            lineage.root_source_session_id,
            lineage.agent_id,
            lineage.agent_type,
            lineage.agent_description,
        )
    )
    identity = (session.source_session_id, *lineage_values)
    if (
        bound_identity is not None
        and bound_identity.session_id == session.id
        and bound_identity.identity is not None
    ):
        stored: tuple[object, ...] | None = bound_identity.identity
        catalog_bound = bound_identity.catalog_session_id == session.id
    else:
        stored_row = conn.execute(
            """SELECT source_session_id, root_source_session_id,
                   agent_id, agent_type, agent_description
               FROM sessions WHERE id = ?""",
            [session.id],
        ).fetchone()
        stored = tuple(stored_row) if stored_row is not None else None
        catalog_bound = False
    if stored is None:
        return
    if not catalog_bound:
        key = catalog_key(session.source.value, session.source_path)
        sf_row = conn.execute(
            "SELECT session_id FROM source_files WHERE source_key = ?",
            [key],
        ).fetchone()
        if sf_row is not None and sf_row[0] != session.id:
            conn.execute(
                "UPDATE source_files SET session_id = ? WHERE source_key = ?",
                [session.id, key],
            )
    # Only a changed identity rewrites its row (REQ-SCHEMA-007).
    if tuple(stored) != identity:
        conn.execute(
            """UPDATE sessions SET source_session_id = ?, root_source_session_id = ?,
                   agent_id = ?, agent_type = ?, agent_description = ?
               WHERE id = ?""",
            [*identity, session.id],
        )


@dataclass(frozen=True)
class ContextRun:
    config: ContextConfig
    backend: ContextBackend | None
    mode: str


@dataclass(frozen=True)
class SessionContextStats:
    messages: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None
    reused: int = 0


@dataclass(frozen=True)
class ContextRecomputeGroup:
    session: Session
    targets: list[Message]


@dataclass(frozen=True)
class DiscoveredSessionPath:
    parser: SessionParser
    path: Path
    resolved_path: str
    file_mtime: float
    file_size: int
    sidecar_mtime: float = 0.0
    sidecar_error: OSError | None = None

    @property
    def key(self) -> SourcePath:
        return SourcePath(self.parser.source.value, self.resolved_path)


@dataclass(frozen=True)
class IndexProgress:
    processed: int
    total: int
    indexed: int
    skipped: int
    failed: int
    status: Literal["start", "indexed", "skipped", "failed", "done"]
    path: str | None = None


class _BoundedEmbeddingCache(OrderedDict[str, list[float]]):
    """OrderedDict with LRU eviction to cap in-memory embedding vector storage."""

    def __init__(self, max_size: int = 10_000) -> None:
        super().__init__()
        self._max_size = max_size

    def __getitem__(self, key: str) -> list[float]:
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key: str, default: list[float] | None = None) -> list[float] | None:  # type: ignore
        # Intentional: narrows dict.get() to cache's concrete key/value types
        if key in self:
            self.move_to_end(key)
            return super().__getitem__(key)
        return default

    def __setitem__(self, key: str, value: list[float]) -> None:
        if key in self:
            super().__setitem__(key, value)
            self.move_to_end(key)
            return
        if len(self) >= self._max_size:
            self.popitem(last=False)
        super().__setitem__(key, value)


@contextmanager
def _standalone_index_lease(
    config: AppConfig,
    connection: duckdb.DuckDBPyConnection | None,
    *,
    recreate: bool,
) -> Generator[DbLease, None, None]:
    from recall.services.recreation import prepare_recreation_on, replace_schema_on
    from recall.services.write_access import standalone_write_lease

    with standalone_write_lease(config, connection) as lease:
        if recreate:
            capability = prepare_recreation_on(lease, config)
            replace_schema_on(lease, config, capability)
        yield lease


def index_sessions(
    *,
    source: Source | None,
    full: bool,
    recreate: bool,
    verbose: bool,
    embed: bool = False,
    workers: int | str = "auto",
    persist_runtime_state: bool = True,
    run_kind: RunKind = RunKind.INDEX,
    config: AppConfig | None = None,
    progress_callback: Callable[[IndexProgress], None] | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
    home_root: Path | None = None,
    host: str | None = None,
    since: datetime | None = None,
    project: str | None = None,
) -> IndexSummary:
    config = config or AppConfig.load()
    full = full or recreate
    with _standalone_index_lease(config, conn, recreate=recreate) as lease:
        return index_sessions_on(
            lease,
            source=source,
            full=full,
            verbose=verbose,
            embed=embed,
            workers=workers,
            persist_runtime_state=persist_runtime_state,
            run_kind=run_kind,
            config=config,
            progress_callback=progress_callback,
            home_root=home_root,
            host=host,
            since=since,
            project=project,
            preparation=StandalonePreparation(),
        )


def index_sessions_on(
    lease: DbLease,
    *,
    source: Source | None,
    full: bool,
    verbose: bool,
    embed: bool = False,
    workers: int | str = "auto",
    persist_runtime_state: bool = True,
    run_kind: RunKind = RunKind.INDEX,
    config: AppConfig,
    progress_callback: Callable[[IndexProgress], None] | None = None,
    home_root: Path | None = None,
    host: str | None = None,
    since: datetime | None = None,
    project: str | None = None,
    preparation: PreparationFactory,
) -> IndexSummary:
    return lease.call(
        "index_sessions",
        lambda conn: _index_sessions(
            lease,
            conn,
            source=source,
            full=full,
            verbose=verbose,
            embed=embed,
            workers=workers,
            persist_runtime_state=persist_runtime_state,
            run_kind=run_kind,
            config=config,
            progress_callback=progress_callback,
            home_root=home_root,
            host=host,
            since=since,
            project=project,
            preparation=preparation,
        ),
    )


def _index_sessions(
    lease: DbLease,
    conn: duckdb.DuckDBPyConnection,
    *,
    source: Source | None,
    full: bool,
    verbose: bool,
    embed: bool = False,
    workers: int | str = "auto",
    persist_runtime_state: bool = True,
    run_kind: RunKind = RunKind.INDEX,
    config: AppConfig,
    progress_callback: Callable[[IndexProgress], None] | None = None,
    home_root: Path | None = None,
    host: str | None = None,
    since: datetime | None = None,
    project: str | None = None,
    preparation: PreparationFactory,
) -> IndexSummary:
    from recall.core.types import default_session_host
    from recall.parsers.common import use_home_root

    resolved_host = host if host is not None else default_session_host()
    _bootstrap_logging_for_bare_caller(verbose)
    context_run = _prepare_context_run(config.embedding.context)

    backend: EmbeddingBackend | None = None
    embedding_cache: _BoundedEmbeddingCache | None = None
    if embed:
        from recall.services.embeddings import get_backend

        backend = get_backend(config.embedding)
        embedding_cache = _BoundedEmbeddingCache(max_size=10_000)

    # When a connection is provided by the caller (e.g. daemon RPC server),
    # the caller owns the connection and lock lifecycle.
    start_time = time.perf_counter()
    completion_scope = RunScope()
    attempt = begin_run_on(lease, run_kind) if persist_runtime_state else None
    try:
        ensure_sidecar(config)
        if persist_runtime_state:
            _acknowledge_library_startup_on(lease, config, completion_scope)
        turn = OwnedKeywordTurn.for_config(lease, config)
        with use_home_root(home_root):
            paths = _discover_paths(source, sources=config.sources, receipt=completion_scope)
        completion_scope.inventory_completed()
        paths = _scope_paths(conn, paths, since=since, project=project)
        if host is not None:
            relabel_sessions(lease, (path.key for path in paths), host)
        session_states = _load_session_states(conn) if not full else {}
        changed_paths = [
            discovered
            for discovered in paths
            if full
            or discovered.sidecar_error is not None
            or not _is_unchanged(discovered, session_states)
        ]
        resolved_workers = resolve_worker_count(workers, len(changed_paths))
        total = len(paths)
        skipped_count = total - len(changed_paths)
        indexed = 0
        failed = 0
        context_messages = 0
        context_reused = 0
        context_input_tokens = 0
        context_output_tokens = 0
        context_model: str | None = None
        # Sidecar-bearing sessions that still parsed without a start time.
        sidecar_sessions_seen: dict[str, int] = {}
        sidecar_sessions_missing_start: dict[str, int] = {}
        fts_rebuild_needed = False
        _emit_progress(progress_callback, 0, total, indexed, skipped_count, failed, "start")
        with _submit_parse_futures(
            changed_paths, resolved_workers, preparation
        ) as prepared_sessions:
            for idx, discovered in enumerate(changed_paths, start=1):
                processed = skipped_count + idx
                try:
                    if discovered.sidecar_error is not None:
                        raise discovered.sidecar_error
                    result = prepared_sessions.take(discovered.key)
                    # Discovery already stat'd the sidecars; carry that
                    # fingerprint onto the row so the next run can compare
                    # it (REQ-INDEX-018). Parsers stamp file_mtime from
                    # their own stat, but the sidecar set is the indexer's
                    # question, not theirs.
                    if not result.reached_end or any(
                        item.kind != "unsupported_record" for item in result.diagnostics
                    ):
                        completion_scope.incomplete("a selected parser capture is incomplete")
                    _sidecar_fingerprint(discovered.parser, discovered.path)
                    _normalize_session_identity(conn, result.session)
                    snapshot = (
                        _load_session_write_snapshot(
                            conn,
                            result.session,
                            host=resolved_host,
                            capture=result,
                        )
                        if result.is_full_parse
                        else None
                    )
                    result = _require_committable_capture(
                        Path(discovered.resolved_path),
                        result,
                        has_indexed_history=(snapshot is not None and snapshot.rows is not None)
                        or _path_is_indexed(conn, discovered.key),
                        conn=conn,
                        snapshot=snapshot,
                    ).result
                    session = result.session.model_copy(
                        update={"sidecar_mtime": discovered.sidecar_mtime}
                    )
                    if discovered.sidecar_mtime > 0.0:
                        source_name = str(discovered.parser.source)
                        sidecar_sessions_seen[source_name] = (
                            sidecar_sessions_seen.get(source_name, 0) + 1
                        )
                        if session.started_at is None:
                            sidecar_sessions_missing_start[source_name] = (
                                sidecar_sessions_missing_start.get(source_name, 0) + 1
                            )
                    session_context = _resolve_session_write_contexts(
                        conn,
                        session,
                        context_run,
                        is_full_parse=result.is_full_parse,
                        snapshot=snapshot,
                        observer=lease.observer,
                    )
                    context_messages += session_context.messages
                    context_reused += session_context.reused
                    context_input_tokens += session_context.input_tokens
                    context_output_tokens += session_context.output_tokens
                    if session_context.model is not None:
                        context_model = session_context.model
                    if backend is not None:
                        from recall.services.embeddings import embed_session

                        embed_session(
                            session,
                            backend,
                            config.embedding.batch_size,
                            conn=conn,
                            resolved_cache=embedding_cache,
                            context_version=_context_version_for_mode(context_run.mode),
                        )
                    if _write_parsed_session(
                        conn,
                        replace(result, session=session),
                        turn=turn,
                        host=resolved_host,
                        snapshot=snapshot,
                    ):
                        fts_rebuild_needed = True
                    if turn.staged_rows >= fts_sidecar.FTS_SIDECAR_BATCH_SIZE:
                        publication = turn.publish(attempt=True)
                        completion_scope.publication(publication)
                        if not _retire_library_publication_on(lease, publication):
                            completion_scope.incomplete(
                                "an earlier keyword batch remains unresolved"
                            )
                    indexed += 1
                    logger.info("indexed %s", discovered.path)
                    _emit_progress(
                        progress_callback,
                        processed,
                        total,
                        indexed,
                        skipped_count,
                        failed,
                        "indexed",
                        str(discovered.path),
                    )
                except Exception as err:
                    if lease.observe(err, "index_sessions"):
                        raise
                    failed += 1
                    logger.error("failed to index %s: %s", discovered.path, err)
                    _emit_progress(
                        progress_callback,
                        processed,
                        total,
                        indexed,
                        skipped_count,
                        failed,
                        "failed",
                        str(discovered.path),
                    )
        # REQ-USAGE-010: harvest Grok usage log during index (fail soft).
        try:
            from recall.services.usage_harvest import (
                HarvestResult,
                default_grok_unified_log,
                harvest_calls_to_cover,
                harvest_grok_unified_log_on,
            )

            log_path = default_grok_unified_log(home=home_root)

            def harvest_next() -> HarvestResult:
                harvest = harvest_grok_unified_log_on(lease, log_path, host=resolved_host)
                if harvest.events_upserted or harvest.rotated:
                    logger.info(
                        "usage harvest path=%s upserted=%s rolled_up=%s rotated=%s",
                        harvest.path,
                        harvest.events_upserted,
                        harvest.sessions_rolled_up,
                        harvest.rotated,
                    )
                return harvest

            harvest = harvest_next()
            for _ in range(harvest_calls_to_cover(harvest.log_size_bytes) - 1):
                if harvest.caught_up:
                    break
                harvest = harvest_next()
        except Exception as err:
            if lease.observe(err, "index_sessions"):
                raise
            if is_fatal_db_invalidation(err):
                raise
            # Names its site and carries the traceback: three loops swallow
            # this failure and `str(err)` alone hid which statement it was
            # (REQ-RESIL-023).
            completion_scope.incomplete(f"usage capture failed: {err}")
            logger.warning("usage harvest failed after index run: %s", err, exc_info=True)
        if fts_rebuild_needed or (config.fts.fields and not _fts_indexes_exist(conn)):
            create_fts_indexes(conn, config.fts, observer=lease.observer)
            fts_rebuild_needed = True
        publication = turn.publish(attempt=True)
        summary = IndexSummary(
            total=total,
            indexed=indexed,
            skipped=skipped_count,
            failed=failed,
            changed=len(changed_paths),
            fts_rebuilt=fts_rebuild_needed,
            total_seconds=time.perf_counter() - start_time,
            metadata_drift=dict(sidecar_sessions_missing_start),
            context_messages=context_messages,
            context_reused=context_reused,
            context_mode=context_run.mode,
            context_input_tokens=context_input_tokens,
            context_output_tokens=context_output_tokens,
            context_model=context_model,
        )
        _warn_on_metadata_drift(sidecar_sessions_missing_start, sidecar_sessions_seen)
    except asyncio.CancelledError as error:
        completion_scope.cancel("cancelled: index run was interrupted")
        _report_library_outcome_on(lease, attempt, config, error, "index_sessions")
        raise
    except Exception as error:
        _report_library_outcome_on(lease, attempt, config, error, "index_sessions")
        raise
    _finish_library_run_on(
        lease, completion_scope, attempt, summary, publication, data_dir=config.data_dir
    )
    _emit_progress(
        progress_callback, total, total, summary.indexed, summary.skipped, summary.failed, "done"
    )
    return summary


def _acknowledge_library_startup_on(lease: DbLease, config: AppConfig, scope: RunScope) -> None:
    from recall.services.daemon import FtsSidecarStartupResult, run_startup_fts_sidecar_sync_on

    result = run_startup_fts_sidecar_sync_on(lease, config)
    if (
        isinstance(result, FtsSidecarStartupResult)
        and result.error is None
        and (
            not result.enabled
            or (result.bootstrap_messages_done and result.bootstrap_tool_calls_done)
        )
        and not any(result.reconcile_pending_remaining.values())
    ):
        scope.keyword_acknowledged()
    else:
        scope.incomplete("startup keyword reconciliation is unresolved")


def _retire_library_publication_on(lease: DbLease, publication: Publication) -> bool:
    if publication.applied:
        with lease.transaction("library_keyword_retirement") as transaction:
            publication.retire_on(transaction)
            return not publication.scope_pending_on(transaction)
    return publication.outcome == "nothing"


def _report_library_outcome_on(
    lease: DbLease,
    attempt: RunAttempt | None,
    config: AppConfig,
    error: BaseException,
    operation: str,
) -> None:
    from recall.services.self_repair import DaemonStartupRefused

    if lease.observe(error, operation) or lease.completion_unresolved:
        return
    if attempt is None or isinstance(error, DaemonStartupRefused):
        return
    outcome = (
        Cancelled(attempt.record(), "cancelled: library run was interrupted")
        if isinstance(error, asyncio.CancelledError)
        else Failed(attempt.record(), str(error))
    )
    try:
        record_completion_on(lease, attempt.permit, outcome, data_dir=config.data_dir)
    except BaseException as reporting:
        report_completion_failure(lease.observer, error, reporting, operation)


def _finish_library_run_on(
    lease: DbLease,
    scope: RunScope,
    attempt: RunAttempt | None,
    summary: IndexSummary,
    publication: Publication,
    *,
    data_dir: Path,
) -> None:
    if attempt is None:
        _retire_library_publication_on(lease, publication)
    else:
        record_completion_on(
            lease,
            attempt.permit,
            scope.prepare(
                index_record(attempt.run_kind, attempt.attempted_at, summary), publication
            ),
            data_dir=data_dir,
        )


def recompute_context_for_rows(
    *,
    config: AppConfig | None = None,
    since: datetime | None = None,
    only_mode: str | None = None,
    embed: bool = False,
    get_backend: Callable[[EmbeddingConfig], EmbeddingBackend] | None = None,
    verbose: bool = False,
    persist_runtime_state: bool = True,
    run_kind: RunKind = RunKind.INDEX,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> IndexSummary:
    config = config or AppConfig.load()
    with _standalone_index_lease(config, conn, recreate=False) as lease:
        return recompute_context_for_rows_on(
            lease,
            config=config,
            since=since,
            only_mode=only_mode,
            embed=embed,
            get_backend=get_backend,
            verbose=verbose,
            persist_runtime_state=persist_runtime_state,
            run_kind=run_kind,
        )


def recompute_context_for_rows_on(
    lease: DbLease,
    *,
    config: AppConfig,
    since: datetime | None = None,
    only_mode: str | None = None,
    embed: bool = False,
    get_backend: Callable[[EmbeddingConfig], EmbeddingBackend] | None = None,
    verbose: bool = False,
    persist_runtime_state: bool = True,
    run_kind: RunKind = RunKind.INDEX,
) -> IndexSummary:
    return lease.call(
        "recompute_context_for_rows",
        lambda conn: _recompute_context_for_rows(
            lease,
            conn,
            config=config,
            since=since,
            only_mode=only_mode,
            embed=embed,
            get_backend=get_backend,
            verbose=verbose,
            persist_runtime_state=persist_runtime_state,
            run_kind=run_kind,
        ),
    )


def _recompute_context_for_rows(
    lease: DbLease,
    conn: duckdb.DuckDBPyConnection,
    *,
    config: AppConfig,
    since: datetime | None = None,
    only_mode: str | None = None,
    embed: bool = False,
    get_backend: Callable[[EmbeddingConfig], EmbeddingBackend] | None = None,
    verbose: bool = False,
    persist_runtime_state: bool = True,
    run_kind: RunKind = RunKind.INDEX,
) -> IndexSummary:
    """Rewrite persisted CONTENT/THINKING context without reparsing JSONL."""

    context_run = _prepare_context_run(config.embedding.context)
    if only_mode is not None and only_mode not in {
        "off",
        "template",
        "llm-local",
        "llm-remote",
        "llm-codex",
    }:
        raise ValueError(f"unsupported context mode: {only_mode}")
    _bootstrap_logging_for_bare_caller(verbose)

    backend: EmbeddingBackend | None = None
    embedding_cache: _BoundedEmbeddingCache | None = None
    if embed:
        if get_backend is None:
            from recall.services.embeddings import get_backend as default_get_backend

            get_backend = default_get_backend

        backend = get_backend(config.embedding)
        embedding_cache = _BoundedEmbeddingCache(max_size=10_000)

    start_time = time.perf_counter()
    completion_scope = RunScope()
    attempt = begin_run_on(lease, run_kind) if persist_runtime_state else None
    try:
        ensure_sidecar(config)
        if persist_runtime_state:
            _acknowledge_library_startup_on(lease, config, completion_scope)
        turn = OwnedKeywordTurn.for_config(lease, config)
        groups = _load_context_recompute_groups(conn, since=since, only_mode=only_mode)
        completion_scope.inventory_completed()
        selected_count = sum(len(group.targets) for group in groups)
        context_messages = 0
        context_reused = 0
        context_input_tokens = 0
        context_output_tokens = 0
        context_model: str | None = None
        embedding_rows: list[tuple[str, list[float] | None, list[float] | None]] = []
        updates: list[tuple[str, str, str, str, str]] = []
        for group in groups:
            if not group.targets:
                continue
            session_context = _resolve_session_message_contexts_on(
                group.session,
                context_run.config,
                context_run.backend,
                targets=group.targets,
                observer=lease.observer,
            )
            context_messages += session_context.messages
            context_reused += session_context.reused
            context_input_tokens += session_context.input_tokens
            context_output_tokens += session_context.output_tokens
            if session_context.model is not None:
                context_model = session_context.model
            if backend is not None:
                from recall.services.embeddings import embed_session

                embed_session(
                    group.session.model_copy(update={"messages": group.targets}),
                    backend,
                    config.embedding.batch_size,
                    conn=conn,
                    resolved_cache=embedding_cache,
                    context_version=_context_version_for_mode(context_run.mode),
                )
            for message in group.targets:
                context_text, context_mode = _message_context(message)
                updates.append(
                    (
                        context_text,
                        context_mode,
                        derive_fts_text(context_text, message.content),
                        derive_fts_text(context_text, message.thinking),
                        message.id,
                    )
                )
                if backend is not None:
                    embedding_rows.append(
                        (
                            message.id,
                            message.content_embedding,
                            message.thinking_embedding,
                        )
                    )

        if selected_count:
            with turn.transaction(conn) as stage:
                message_ids = [row[4] for row in updates]
                placeholders = ", ".join("?" for _ in message_ids)
                stored_by_id = {
                    str(row[0]): (row[1], row[2], row[3], row[4])
                    for row in conn.execute(
                        "SELECT message_id, context_text, context_mode, fts_content, fts_thinking "
                        f"FROM message_state WHERE message_id IN ({placeholders})",
                        message_ids,
                    ).fetchall()
                }
                col_names = ("context_text", "context_mode", "fts_content", "fts_thinking")
                cohorts: dict[tuple[int, ...], list[tuple[object, ...]]] = {}
                for ctx_text, ctx_mode, fts_c, fts_t, message_id in updates:
                    desired = (ctx_text, ctx_mode, fts_c, fts_t)
                    existing = stored_by_id.get(message_id)
                    if existing is None:
                        continue
                    diff_idx = tuple(i for i in range(4) if existing[i] != desired[i])
                    if not diff_idx:
                        continue
                    cohorts.setdefault(diff_idx, []).append(
                        (*(desired[i] for i in diff_idx), message_id)
                    )
                for diff_idx, rows_for_cohort in cohorts.items():
                    set_sql = ", ".join(f"{col_names[i]} = ?" for i in diff_idx)
                    conn.executemany(
                        f"UPDATE message_state SET {set_sql} WHERE message_id = ?",
                        rows_for_cohort,
                    )
                if embedding_rows:
                    insert_message_embeddings(stage.transaction, embedding_rows, replace=True)
                else:
                    invalidate_message_embeddings(stage.transaction, message_ids)
                stage.messages(
                    (message_id, fts_content, fts_thinking)
                    for _context, _mode, fts_content, fts_thinking, message_id in updates
                )
            create_fts_indexes(conn, config.fts, observer=lease.observer)

        publication = turn.publish(attempt=True)
        summary = IndexSummary(
            total=selected_count,
            indexed=0,
            skipped=0,
            failed=0,
            changed=selected_count,
            fts_rebuilt=selected_count > 0 and bool(config.fts.fields),
            total_seconds=time.perf_counter() - start_time,
            context_messages=context_messages,
            context_reused=context_reused,
            context_mode=context_run.mode,
            context_input_tokens=context_input_tokens,
            context_output_tokens=context_output_tokens,
            context_model=context_model,
        )
    except asyncio.CancelledError as error:
        completion_scope.cancel("cancelled: context recompute was interrupted")
        _report_library_outcome_on(lease, attempt, config, error, "recompute_context_for_rows")
        raise
    except Exception as error:
        _report_library_outcome_on(lease, attempt, config, error, "recompute_context_for_rows")
        raise
    _finish_library_run_on(
        lease, completion_scope, attempt, summary, publication, data_dir=config.data_dir
    )
    return summary


def _submit_parse_futures(
    changed_paths: list[DiscoveredSessionPath],
    workers: int,
    preparation: PreparationFactory,
) -> PreparationQueue[SourcePath, ParseResult]:
    def work(discovered: DiscoveredSessionPath) -> Callable[[], ParseResult]:
        # Only raw reconciliation holds the proof a suffix parse needs, so a
        # changed source here is always read whole.
        return partial(discovered.parser.parse, Path(discovered.resolved_path), offset=0)

    # A source whose sidecar capture failed raises in the index loop and is never parsed.
    return preparation.prepare(
        ((item.key, work(item)) for item in changed_paths if item.sidecar_error is None),
        workers=workers,
    )


def relabel_sessions(
    lease: DbLease,
    paths: Iterable[SourcePath],
    host: str,
) -> None:
    """Apply a requested host to indexed paths without reparsing their content.

    Session labels and linked usage move together (REQ-MULTIHOST-002). Only
    paths selected by the request participate, including its source/time/project
    filters; missing transcripts and unrelated usage retain their labels.
    """
    for batch in batched(paths, 256):
        with lease.transaction("relabel_sessions") as transaction:
            rows = transaction.call(
                "relabel_sessions:select",
                lambda conn, batch=batch: conn.execute(
                    "SELECT s.id FROM sessions s JOIN "
                    "(SELECT unnest(?) AS source, unnest(?) AS source_path) selected "
                    "ON s.source = selected.source AND s.source_path = selected.source_path",
                    [[path.source for path in batch], [path.path for path in batch]],
                ).fetchall(),
            )
            session_ids = [str(row[0]) for row in rows]
            for table in ("session_state", "usage_events"):
                transaction.call(
                    f"relabel_sessions:{table}",
                    lambda conn, table=table, session_ids=session_ids: conn.execute(
                        f"UPDATE {table} SET host = ? "
                        "WHERE session_id IN (SELECT unnest(?)) AND host IS DISTINCT FROM ?",
                        [host, session_ids, host],
                    ).fetchone(),
                )


def _set_session_host(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
    host: str | None = None,
) -> None:
    """Stamp session_state.host for multi-host analytics (REQ-MULTIHOST-002/004).

    Defaults to the short hostname so watcher and index paths share one label
    (not the DDL default ``local`` mixed with hostname from CLI index runs).
    A database error propagates: schema admission guarantees the column, so
    the only failures left are native ones the caller must observe.
    """
    from recall.core.types import default_session_host

    label = host if host is not None else default_session_host()
    current = conn.execute(
        "SELECT host FROM session_state WHERE session_id = ?",
        [session_id],
    ).fetchone()
    # Skip the write when already stamped: DuckDB UPDATE is delete+insert, so
    # an unconditional stamp rewrites the row on every re-index.
    if current is not None and current[0] == label:
        return
    conn.execute(
        "UPDATE session_state SET host = ? WHERE session_id = ?",
        [label, session_id],
    )


# Sidecar-sourced metadata that silently stops arriving is the failure this
# module already shipped twice. Report it, but as one aggregated line per source
# per interval -- a long-lived daemon re-indexes constantly, so a per-session
# warning would bury the log (REQ-INDEX-019).
_METADATA_DRIFT_WARN_INTERVAL_SECONDS = 3600.0
_last_metadata_drift_warning: dict[str, float] = {}


def _warn_on_metadata_drift(
    missing_by_source: dict[str, int], seen_by_source: dict[str, int]
) -> None:
    """Warn once per source per interval when sidecars yield no start timestamp.

    A sidecar that exists and parses, yet produces no ``started_at``, means the
    upstream format moved under the parser. That is indistinguishable from
    "session genuinely has no start time" at the row level, so it is only
    visible in aggregate -- hence the count rather than a per-session message.
    """
    now = time.monotonic()
    for source, missing in sorted(missing_by_source.items()):
        if missing <= 0:
            continue
        last_warned = _last_metadata_drift_warning.get(source)
        if last_warned is not None and now - last_warned < _METADATA_DRIFT_WARN_INTERVAL_SECONDS:
            continue
        _last_metadata_drift_warning[source] = now
        logger.warning(
            "%s: %d of %d indexed sessions parsed without a start timestamp "
            "despite a sidecar being present - the parser may be stale against "
            "an upstream format change",
            source,
            missing,
            seen_by_source.get(source, missing),
        )


def _sidecar_fingerprint(parser: SessionParser, path: Path) -> float:
    """Newest mtime across the parser's declared sidecars; 0.0 when it has none.

    A single float is enough: any edit to any sidecar moves the newest mtime,
    and that is the only question the change signal asks (REQ-INDEX-018).
    Missing sidecars contribute nothing, so a session that never had one
    fingerprints identically to a source that declares none.
    """
    from recall.services.reconciler import capture_sidecars

    newest, _signature = capture_sidecars(parser, path)
    return newest / 1_000_000_000


def _discover_paths(
    source: Source | None,
    *,
    sources: Mapping[str, SourceConfig] | None,
    receipt: RunScope | None = None,
) -> list[DiscoveredSessionPath]:
    """Every transcript the configured parsers own (REQ-LIVE-012).

    `sources` is required rather than defaulting to `None`: omitting it silently
    widens discovery back to the built-in roots, which is how the watch catch-up
    came to ignore a pinned lane and index the whole host.
    """
    parsers = [get_parser(source, sources)] if source else all_parsers(sources)
    from recall.parsers.discovery import DiscoveryScope

    paths: list[DiscoveredSessionPath] = []
    for parser in parsers:
        discovery = DiscoveryScope.build(parser)
        for item in discovery.iter_files():
            path = item.path
            try:
                stat = transcript_file(path).stat()
                resolved_path = str(transcript_identity(path))
            except OSError as error:
                if receipt is not None:
                    receipt.incomplete(f"source discovery failed: {error}")
                continue
            sidecar_error = None
            try:
                sidecar_mtime = _sidecar_fingerprint(parser, path)
            except OSError as error:
                sidecar_mtime = 0.0
                sidecar_error = error
            paths.append(
                DiscoveredSessionPath(
                    parser=parser,
                    path=path,
                    resolved_path=resolved_path,
                    file_mtime=stat.st_mtime,
                    file_size=stat.st_size,
                    sidecar_mtime=sidecar_mtime,
                    sidecar_error=sidecar_error,
                )
            )
        discovery.revalidate()
        if not discovery.complete and receipt is not None:
            receipt.incomplete("source inventory did not complete")
    # Newest first: recent sessions get indexed before old history (REQ-INDEX-013)
    paths.sort(key=lambda p: p.file_mtime, reverse=True)
    return paths


def _scope_paths(
    conn: duckdb.DuckDBPyConnection | None,
    paths: list[DiscoveredSessionPath],
    *,
    since: datetime | None,
    project: str | None,
) -> list[DiscoveredSessionPath]:
    """Narrow discovered transcripts to a slice of the corpus (REQ-INDEX-022).

    A parser change only reaches already-indexed sessions through a full
    re-parse, which on a large corpus is one very long all-or-nothing run.
    Scoping lets it be done in chunks.

    ``since`` compares the transcript's mtime rather than the session's
    recorded time: it is the file we are deciding whether to re-parse, and
    using it needs no database, so a transcript that was never indexed is
    scoped the same way as one that was.
    """
    scoped = paths
    if since is not None:
        cutoff = since.timestamp()
        scoped = [path for path in scoped if path.file_mtime >= cutoff]
    if project:
        if conn is None:
            # Silently ignoring the scope would re-parse the whole corpus when
            # the caller asked for one repo -- the opposite of the request.
            raise ValueError("project scope requires a database connection")
        allowed = _source_paths_for_project(conn, project)
        scoped = [path for path in scoped if path.key in allowed]
    return scoped


def _source_paths_for_project(conn: duckdb.DuckDBPyConnection, project: str) -> set[SourcePath]:
    """Source paths whose session sits in a matching git repo.

    Mirrors ``recall list --project`` (``git_repo ILIKE %project%``) so the
    flag means the same thing wherever it appears.
    """
    rows = conn.execute(
        """
        SELECT s.source, s.source_path
        FROM sessions s
        JOIN session_state ss ON ss.session_id = s.id
        WHERE ss.git_repo ILIKE ?
        """,
        [f"%{project}%"],
    ).fetchall()
    return {SourcePath(str(row[0]), str(row[1])) for row in rows}


@dataclass(frozen=True)
class SessionState:
    file_mtime: float
    file_size: int
    # None means the row predates sidecar fingerprinting (REQ-INDEX-018) and
    # must re-index once. Distinct from 0.0, which means "source has none".
    sidecar_mtime: float | None = None


def _load_session_states(conn: duckdb.DuckDBPyConnection) -> dict[SourcePath, SessionState]:
    rows = conn.execute(
        """
        SELECT s.source, s.source_path, ss.file_mtime, ss.file_size, ss.sidecar_mtime
        FROM sessions s
        JOIN session_state ss ON ss.session_id = s.id
        """
    ).fetchall()
    return {
        SourcePath(str(row[0]), str(row[1])): SessionState(
            file_mtime=float(row[2]),
            file_size=int(row[3]),
            sidecar_mtime=None if row[4] is None else float(row[4]),
        )
        for row in rows
    }


def _path_is_indexed(conn: duckdb.DuckDBPyConnection, key: SourcePath) -> bool:
    """Whether a session is stored for this transcript path."""
    row = conn.execute(
        """SELECT 1 FROM sessions s JOIN session_state ss ON ss.session_id = s.id
           WHERE s.source = ? AND s.source_path = ?""",
        [key.source, key.path],
    ).fetchone()
    return row is not None


def _message_from_persisted_row(
    session_id: str,
    row: tuple[object, ...],
    *,
    offset: int = 0,
) -> Message:
    return Message(
        id=str(row[offset]),
        session_id=session_id,
        idx=cast(int, row[offset + 1]),
        role=Role(cast(str, row[offset + 2])),
        content=cast(str | None, row[offset + 3]),
        thinking=cast(str | None, row[offset + 4]),
        timestamp=cast(datetime | None, row[offset + 5]),
        has_thinking=bool(row[offset + 6]),
        agent_id=cast(str | None, row[offset + 7]),
    )


def _load_session_messages(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
) -> list[Message]:
    rows = conn.execute(
        """
        SELECT
            m.id,
            m.idx,
            ms.role,
            ms.content,
            ms.thinking,
            ms.timestamp,
            ms.has_thinking,
            m.agent_id
        FROM messages m
        JOIN message_state ms ON ms.message_id = m.id
        WHERE m.session_id = ?
        ORDER BY m.idx
        """,
        [session_id],
    ).fetchall()
    return [_message_from_persisted_row(session_id, tuple(row)) for row in rows]


def _load_context_recompute_groups(
    conn: duckdb.DuckDBPyConnection,
    *,
    since: datetime | None,
    only_mode: str | None,
) -> list[ContextRecomputeGroup]:
    target_exists = """
        EXISTS (
            SELECT 1
            FROM messages target_m
            JOIN message_state target_ms ON target_ms.message_id = target_m.id
            WHERE target_m.session_id = s.id
              AND (target_ms.content IS NOT NULL OR target_ms.thinking IS NOT NULL)
        """
    session_where_parts: list[str] = []
    params: list[object] = []
    if since is not None:
        session_where_parts.append("COALESCE(ss.ended_at, ss.started_at, ss.indexed_at) >= ?")
        params.append(to_naive_utc(since))
    if only_mode is not None:
        target_exists += " AND COALESCE(target_ms.context_mode, 'off') = ?"
        params.append(only_mode)
    target_exists += "\n        )"
    session_where_parts.append(target_exists)
    target_predicate = "(ms.content IS NOT NULL OR ms.thinking IS NOT NULL)"
    if only_mode is not None:
        target_predicate += " AND COALESCE(ms.context_mode, 'off') = ?"
        params.append(only_mode)
    session_where_clause = " AND ".join(session_where_parts)
    rows = conn.execute(
        f"""
        WITH target_sessions AS (
            SELECT s.id
            FROM sessions s
            JOIN session_state ss ON ss.session_id = s.id
            WHERE {session_where_clause}
        )
        SELECT
            s.id,
            s.source,
            s.source_path,
            s.source_session_id,
            ss.started_at,
            ss.ended_at,
            ss.duration_seconds,
            ss.model,
            ss.cwd,
            ss.git_repo,
            ss.git_branch,
            ss.message_count,
            ss.tool_count,
            ss.input_tokens,
            ss.output_tokens,
            ss.is_complete,
            ss.file_mtime,
            ss.file_size,
            ss.indexed_at,
            m.id,
            m.idx,
            ms.role,
            ms.content,
            ms.thinking,
            ms.timestamp,
            ms.has_thinking,
            m.agent_id,
            {target_predicate} AS is_target
        FROM sessions s
        JOIN session_state ss ON ss.session_id = s.id
        JOIN messages m ON m.session_id = s.id
        JOIN message_state ms ON ms.message_id = m.id
        JOIN target_sessions ts ON ts.id = s.id
        ORDER BY s.id, m.idx
        """,
        params,
    ).fetchall()
    sessions: OrderedDict[str, Session] = OrderedDict()
    targets_by_session: dict[str, list[Message]] = {}
    for row in rows:
        session_id = str(row[0])
        session = sessions.get(session_id)
        if session is None:
            session = Session(
                id=session_id,
                source=Source(row[1]),
                source_path=str(row[2]),
                source_session_id=cast(str | None, row[3]),
                started_at=cast(datetime | None, row[4]),
                ended_at=cast(datetime | None, row[5]),
                duration_seconds=cast(int | None, row[6]),
                model=cast(str | None, row[7]),
                cwd=cast(str | None, row[8]),
                git_repo=cast(str | None, row[9]),
                git_branch=cast(str | None, row[10]),
                message_count=int(row[11] or 0),
                tool_count=int(row[12] or 0),
                input_tokens=cast(int | None, row[13]),
                output_tokens=cast(int | None, row[14]),
                is_complete=bool(row[15]),
                file_mtime=float(row[16] or 0.0),
                file_size=int(row[17] or 0),
                indexed_at=cast(datetime | None, row[18]),
            )
            sessions[session_id] = session
            targets_by_session[session_id] = []
        message = _message_from_persisted_row(session_id, tuple(row), offset=19)
        session.messages.append(message)
        if bool(row[27]):
            targets_by_session[session_id].append(message)
    return [
        ContextRecomputeGroup(session=session, targets=targets_by_session[session_id])
        for session_id, session in sessions.items()
        if targets_by_session[session_id]
    ]


def _fts_indexes_exist(conn: duckdb.DuckDBPyConnection) -> bool:
    """Check whether FTS indexes have been created."""
    row = conn.execute(
        "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name LIKE 'fts_main_%'"
    ).fetchone()
    return bool(row and row[0] > 0)


def _is_unchanged(
    path: DiscoveredSessionPath,
    session_states: dict[SourcePath, SessionState],
) -> bool:
    state = session_states.get(path.key)
    if state is None:
        return False
    if state.file_mtime != path.file_mtime or state.file_size != path.file_size:
        return False
    # A NULL stamp predates sidecar fingerprinting: re-index once so
    # sidecar-sourced metadata lands, then the stamp compares normally.
    if state.sidecar_mtime is None:
        return path.sidecar_mtime == 0.0
    return state.sidecar_mtime == path.sidecar_mtime


def _emit_progress(
    progress_callback: Callable[[IndexProgress], None] | None,
    processed: int,
    total: int,
    indexed: int,
    skipped: int,
    failed: int,
    status: Literal["start", "indexed", "skipped", "failed", "done"],
    path: str | None = None,
) -> None:
    if progress_callback is None:
        return
    progress_callback(
        IndexProgress(
            processed=processed,
            total=total,
            indexed=indexed,
            skipped=skipped,
            failed=failed,
            status=status,
            path=path,
        )
    )


class StoredPrefixRewritten(RuntimeError):
    """The bytes a suffix extends are no longer the committed ones."""


class _SourceChanged(RuntimeError):
    """The source stopped holding the bytes the parser captured."""

    def __init__(self) -> None:
        super().__init__("source changed while parser capture was in flight")


def _prove_capture(path: Path, result: ParseResult) -> ParseResult:
    """Reread the captured bytes once and return the result with its committed digest.

    The parser hashed the bytes it read. For a suffix those start at the stored
    prefix, which nothing has reread since it was committed, so the same pass
    checks that prefix too and takes the new committed digest on its way.
    """
    if result.session.source_path != str(path):
        raise _SourceChanged
    try:
        require_transcript_path(path)
        if result.captured_sha256 is None:
            # Adapters without a digest cannot claim a validated prefix.
            if not result.is_full_parse:
                raise _SourceChanged
            return result
        with open_source(transcript_file(path)) as source:
            committed = (
                _prove_full_capture(source, result)
                if result.is_full_parse
                else _prove_suffix(source, result)
            )
        require_transcript_path(path)
    except OSError as err:
        raise _SourceChanged from err
    return replace(result, committed_prefix_sha256=committed)


def _prove_full_capture(source: BinaryIO, result: ParseResult) -> str | None:
    captured = hashlib.sha256()
    for block in read_blocks(source, result.captured_size):
        captured.update(block)
    if captured.hexdigest() != result.captured_sha256:
        raise _SourceChanged
    return result.committed_prefix_sha256


def _prove_suffix(source: BinaryIO, result: ParseResult) -> str:
    stored = result.stored_prefix
    assert stored is not None, "a suffix names the stored prefix it extends"
    assert stored.offset <= result.next_byte_offset <= result.captured_size
    whole = hashlib.sha256()
    for block in read_blocks(source, stored.offset):
        whole.update(block)
    if whole.hexdigest() != stored.sha256:
        raise StoredPrefixRewritten("the committed prefix was rewritten")
    captured = hashlib.sha256()
    for block in read_blocks(source, result.next_byte_offset - stored.offset):
        whole.update(block)
        captured.update(block)
    for block in read_blocks(source, result.captured_size - result.next_byte_offset):
        captured.update(block)
    if captured.hexdigest() != result.captured_sha256:
        raise _SourceChanged
    return whole.hexdigest()


@dataclass(frozen=True)
class CommittableCapture:
    """A capture the writer has just found on disk, ready to publish."""

    result: ParseResult
    # A full parse that drops or changes an indexed fact, which a live cursor
    # must be told about (REQ-LIVE-004).
    rewrites_history: bool


def _require_committable_capture(
    path: Path,
    result: ParseResult,
    *,
    has_indexed_history: bool,
    conn: duckdb.DuckDBPyConnection,
    snapshot: SessionWriteSnapshot | None = None,
) -> CommittableCapture:
    """Reject a result that cannot safely replace an indexed session.

    The capture proof and the history comparison are each one pass inside the
    writer, so the publisher calls this once, immediately before its write, and
    publishes and acknowledges what it returns.

    A full parse is a replacement operation.  Publishing a parse that stopped
    at a malformed or oversized record would delete the valid rows after that
    point, so the writer leaves the last known-good session intact and the
    source stays retryable with its diagnostics.

    A torn tail or an unsupported record does not stop the parse: the first
    was never yielded, the second was skipped, and every complete record
    around them is normalized as a clean parse would.  Neither may shorten the
    indexed history.  A torn tail must also leave every indexed fact
    unchanged, because the record it cut can still amend them once finished.
    An unsupported record is skipped the same way by every parse of these
    bytes, so an amendment the complete records make (a later record closing
    an open message) is the reference result and publishes as a rewrite.

    A suffix appends after the stored prefix it is proven against here, so it
    can neither drop an indexed fact nor be a rewrite. No record may have
    stopped it. `StoredPrefixRewritten` says the prefix is not there any more:
    only a full parse can answer that source.
    """
    torn = any(diagnostic.is_unterminated_tail for diagnostic in result.diagnostics)
    unsupported = any(d.is_unsupported_record for d in result.diagnostics)
    stopping = dict.fromkeys(
        diagnostic.kind for diagnostic in result.diagnostics if diagnostic.stops_capture
    )
    rewrites_history = False
    if not result.is_full_parse:
        if stopping:
            raise RuntimeError(f"a resumed suffix stopped at a record: {', '.join(stopping)}")
    elif has_indexed_history:
        if stopping:
            raise RuntimeError(
                f"parser result is incomplete and cannot replace history: {', '.join(stopping)}"
            )
        # One comparison decides whether a diagnosed parse may advance and
        # names a semantic rewrite.
        history = _compare_indexed_history(conn, result.session, snapshot=snapshot)
        if torn and history is not IndexedHistory.PRESERVED:
            raise RuntimeError(
                "parser result ends in an unterminated record and would change indexed history"
            )
        if unsupported and history is IndexedHistory.DROPPED:
            raise RuntimeError(
                "parser result skips unsupported records and would drop indexed history"
            )
        rewrites_history = history is not IndexedHistory.PRESERVED
    # Last, so the bytes the verdict describes are the ones on disk as the
    # write begins, however long the history comparison took.
    return CommittableCapture(_prove_capture(path, result), rewrites_history)


_PREFIX_BATCH_ROWS = 256


class _PrefixMessage(NamedTuple):
    id: str
    session_id: str
    idx: int
    role: str
    content: str | None
    thinking: str | None
    timestamp: datetime | None
    has_thinking: bool
    agent_id: str | None

    def matches(self, message: Message) -> bool:
        return (
            self.id == message.id
            and self.session_id == message.session_id
            and self.idx == message.idx
            and self.role == message.role.value
            and self.content == message.content
            and self.thinking == message.thinking
            and _normalize_timestamp_for_compare(self.timestamp)
            == _normalize_timestamp_for_compare(message.timestamp)
            and self.has_thinking == message.has_thinking
            and self.agent_id == message.agent_id
        )


class _PrefixToolCall(NamedTuple):
    id: str
    session_id: str
    message_id: str | None
    idx: int
    tool_name: str
    tool_input: str | None
    bash_command: str | None
    bash_base: str | None
    bash_sub: str | None
    is_compound: bool

    def matches(self, call: ToolCall) -> bool:
        desired_input = _normalize_json_value(call.tool_input)
        return (
            self.id == call.id
            and self.session_id == call.session_id
            and self.message_id == call.message_id
            and self.idx == call.idx
            and self.tool_name == call.tool_name
            and (
                self.tool_input == desired_input
                or _normalize_json_value(self.tool_input) == desired_input
            )
            and self.bash_command == call.bash_command
            and self.bash_base == call.bash_base
            and self.bash_sub == call.bash_sub
            and self.is_compound == call.is_compound
        )


def _iter_prefix_messages(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
    *,
    snapshot: SessionWriteSnapshot | None = None,
) -> Generator[_PrefixMessage, None, None]:
    if snapshot is not None:
        if snapshot.rows is not None:
            yield from (_PrefixMessage._make(row[:9]) for row in snapshot.rows.message_rows)
        return
    # Read identities and state in one statement: executing another statement
    # on this connection would truncate an active result stream.
    # Keep the caller's transaction and fetch payloads in bounded batches.
    with batched_read_batches(
        conn,
        """SELECT m.id, m.session_id, m.idx, s.role, s.content, s.thinking,
                  s.timestamp, s.has_thinking, m.agent_id
           FROM messages m JOIN message_state s ON s.message_id = m.id
           WHERE m.session_id = ? ORDER BY m.idx""",
        [session_id],
        _PREFIX_BATCH_ROWS,
    ) as batches:
        for group in batches:
            yield from (_PrefixMessage(*row) for row in group)


def _iter_prefix_tool_calls(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
    *,
    snapshot: SessionWriteSnapshot | None = None,
) -> Generator[_PrefixToolCall, None, None]:
    if snapshot is not None:
        if snapshot.rows is not None:
            yield from (_PrefixToolCall._make(row[:10]) for row in snapshot.rows.tool_call_rows)
        return
    with batched_read_batches(
        conn,
        """SELECT id, session_id, message_id, idx, tool_name, tool_input,
              bash_command, bash_base, bash_sub, is_compound
       FROM tool_calls WHERE session_id = ? ORDER BY idx""",
        [session_id],
        _PREFIX_BATCH_ROWS,
    ) as batches:
        for group in batches:
            yield from (_PrefixToolCall(*row) for row in group)


class IndexedHistory(Enum):
    """How a full parse relates to the session history already indexed."""

    PRESERVED = "preserved"  # every indexed fact is unchanged
    AMENDED = "amended"  # every indexed fact is kept, some with new values
    DROPPED = "dropped"  # an indexed fact, or the session itself, is gone


def _compare_indexed_history(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    snapshot: SessionWriteSnapshot | None = None,
) -> IndexedHistory:
    """Classify a full parse against the indexed messages and tool calls."""
    if (
        conn.execute(
            "SELECT 1 FROM sessions s JOIN session_state ss ON ss.session_id = s.id WHERE s.id = ?",
            [session.id],
        ).fetchone()
        is None
    ):
        return IndexedHistory.DROPPED
    verdict = IndexedHistory.PRESERVED
    desired_messages = {message.id: message for message in session.messages}
    with closing(_iter_prefix_messages(conn, session.id, snapshot=snapshot)) as messages:
        for message in messages:
            desired = desired_messages.get(message.id)
            if desired is None:
                return IndexedHistory.DROPPED
            if not message.matches(desired):
                verdict = IndexedHistory.AMENDED
    desired_calls = {call.id: call for call in _collect_tool_calls(session)}
    with closing(_iter_prefix_tool_calls(conn, session.id, snapshot=snapshot)) as calls:
        for call in calls:
            desired_call = desired_calls.get(call.id)
            if desired_call is None:
                return IndexedHistory.DROPPED
            if not call.matches(desired_call):
                verdict = IndexedHistory.AMENDED
    return verdict


@dataclass(frozen=True)
class _SessionIndexedFields:
    started_at: datetime | None
    cwd: str | None
    git_repo: str | None

    def assignments_from(self, previous: _SessionIndexedFields) -> tuple[str, list[object]]:
        """Name only changed index keys: naming an unchanged key rewrites the row."""
        assignments: list[str] = []
        parameters: list[object] = []
        for column in ("started_at", "cwd", "git_repo"):
            desired = getattr(self, column)
            existing = getattr(previous, column)
            if _normalize_timestamp_for_compare(desired) != _normalize_timestamp_for_compare(
                existing
            ):
                assignments.append(f"{column} = ?,")
                parameters.append(
                    to_naive_utc(desired) if isinstance(desired, datetime) else desired
                )
        return "\n".join(assignments), parameters


def _write_parsed_session(
    conn: duckdb.DuckDBPyConnection,
    parse_result: ParseResult,
    *,
    turn: KeywordTurn | OwnedKeywordTurn,
    host: str | None = None,
    on_commit: Callable[[], None] | None = None,
    snapshot: SessionWriteSnapshot | None = None,
    existing_state: _ExistingSessionState | None = None,
    bound_identity: _BoundSessionIdentity | None = None,
) -> bool:
    """Publish one parsed capture, routing full and suffix paths through one typed boundary."""
    if parse_result.is_full_parse:
        return _write_session(
            conn,
            parse_result.session,
            turn=turn,
            last_byte_offset=parse_result.next_byte_offset,
            host=host,
            tail_facts=parse_result.tail_facts,
            capture=parse_result,
            on_commit=on_commit,
            snapshot=snapshot,
        )
    return _incremental_write_session(
        conn,
        parse_result.session,
        turn=turn,
        last_byte_offset=parse_result.next_byte_offset,
        reached_end=parse_result.reached_end,
        host=host,
        tail_facts=parse_result.tail_facts,
        capture=parse_result,
        on_commit=on_commit,
        existing_state=existing_state,
        bound_identity=bound_identity,
    )


def _incremental_write_session(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    turn: KeywordTurn | OwnedKeywordTurn,
    last_byte_offset: int = 0,
    reached_end: bool = True,
    context_text: str = "",
    context_mode: str = "off",
    host: str | None = None,
    tail_facts: TailFacts,
    capture: ParseResult,
    on_commit: Callable[[], None] | None = None,
    existing_state: _ExistingSessionState | None = None,
    bound_identity: _BoundSessionIdentity | None = None,
) -> bool:
    """Append-only write for incrementally parsed sessions (offset > 0).

    Inserts new messages/tools and replaces the complete metadata projection;
    token counters still merge according to the source's accumulation rule.
    """
    if session.source is Source.CLAUDE_CODE and not isinstance(
        capture.claude_usage, ClaudeUsageSuffix
    ):
        raise ValueError("Claude suffix publication requires a ClaudeUsageSuffix capture")
    has_searchable = _session_has_searchable_content(session)
    is_absolute_token_source = session.source in ABSOLUTE_TOKEN_SOURCES
    with turn.transaction(
        conn,
        on_failure=partial(
            _log_failed_transaction, session_id=session.id, site="_incremental_write_session"
        ),
    ) as stage:
        if existing_state is not None:
            row: tuple[object, ...] | None = (
                existing_state.started_at,
                existing_state.cwd,
                existing_state.git_repo,
                existing_state.input_tokens,
                existing_state.output_tokens,
                existing_state.host,
            )
        else:
            row = conn.execute(
                "SELECT started_at, cwd, git_repo, input_tokens, output_tokens, host "
                "FROM session_state WHERE session_id = ?",
                [session.id],
            ).fetchone()
        if row is None:
            # A suffix cannot establish the missing parent or acknowledge its prefix.
            raise RuntimeError(f"no indexed session to append to: {session.id}")
        previous = _SessionIndexedFields(
            cast(datetime | None, row[0]),
            cast(str | None, row[1]),
            cast(str | None, row[2]),
        )
        claude_resolved = False
        resolved_input = session.input_tokens
        resolved_output = session.output_tokens
        if session.source is Source.CLAUDE_CODE:
            input_delta, output_delta = claude_usage.resolve_suffix(conn, session.id, capture)
            existing_input = int(row[3]) if row[3] is not None else None
            existing_output = int(row[4]) if row[4] is not None else None
            resolved_input = (
                existing_input
                if input_delta is None
                else check_claude_aggregate(
                    (existing_input or 0) + input_delta, field="input_tokens"
                )
            )
            resolved_output = (
                existing_output
                if output_delta is None
                else check_claude_aggregate(
                    (existing_output or 0) + output_delta, field="output_tokens"
                )
            )
            claude_resolved = True
        # Native metadata is restored from the checkpoint, never from the
        # overridden stored row. A removed override may therefore publish NULL.
        desired = _SessionIndexedFields(session.started_at, session.cwd, session.git_repo)
        assignments, parameters = desired.assignments_from(previous)
        merged = execute_count(
            conn,
            f"""
            UPDATE session_state
            SET
                {assignments}
                ended_at = ?,
                duration_seconds = ?,
                model = ?,
                git_branch = ?,
                message_count = message_count + ?,
                tool_count = tool_count + ?,
                input_tokens = CASE
                    WHEN ? THEN ?
                    WHEN ? IS NULL THEN input_tokens
                    WHEN ? THEN GREATEST(COALESCE(input_tokens, 0), ?)
                    ELSE COALESCE(input_tokens, 0) + ?
                END,
                output_tokens = CASE
                    WHEN ? THEN ?
                    WHEN ? IS NULL THEN output_tokens
                    WHEN ? THEN GREATEST(COALESCE(output_tokens, 0), ?)
                    ELSE COALESCE(output_tokens, 0) + ?
                END,
                cached_input_tokens = CASE
                    WHEN ? IS NULL THEN cached_input_tokens
                    WHEN ? THEN GREATEST(COALESCE(cached_input_tokens, 0), ?)
                    ELSE COALESCE(cached_input_tokens, 0) + ?
                END,
                -- Replaced, not ANDed: a final clean suffix clears a torn
                -- tail or partial chunk's incomplete state. Partial chunks
                -- leave completeness false until the captured EOF is reached.
                is_complete = ?,
                file_mtime = ?,
                file_size = ?,
                sidecar_mtime = ?,
                last_byte_offset = ?,
                indexed_at = ?
            WHERE session_id = ?
            """,
            [
                *parameters,
                to_naive_utc(session.ended_at) if session.ended_at is not None else None,
                session.duration_seconds,
                session.model,
                session.git_branch,
                session.message_count,
                session.tool_count,
                claude_resolved,
                resolved_input,
                resolved_input,
                is_absolute_token_source,
                resolved_input,
                resolved_input,
                claude_resolved,
                resolved_output,
                resolved_output,
                is_absolute_token_source,
                resolved_output,
                resolved_output,
                session.cached_input_tokens,
                is_absolute_token_source,
                session.cached_input_tokens,
                session.cached_input_tokens,
                session.is_complete and reached_end,
                session.file_mtime,
                session.file_size if reached_end else last_byte_offset,
                session.sidecar_mtime,
                last_byte_offset,
                utcnow_naive(),
                session.id,
            ],
        )
        assert merged == 1, "session changed outside its transaction owner"
        if host is None or host != row[5]:
            _set_session_host(conn, session.id, host)
        with batch_pending_embeds(stage.transaction):
            if session.messages:
                _insert_messages(
                    conn,
                    session.messages,
                    stage=stage,
                    context_text=context_text,
                    context_mode=context_mode,
                )
            tool_calls = list(_collect_tool_calls(session))
            if tool_calls:
                insert_tool_calls(stage.transaction, tool_calls)
                _stage_tool_calls(stage, tool_calls)
            _write_tail_facts(conn, session.id, tool_calls, tail_facts)
            _insert_session_embeddings(stage.transaction, session.messages, tool_calls)
        _publish_session_binding(conn, session, bound_identity=bound_identity)
        if on_commit is not None:
            on_commit()
    return has_searchable


def _write_session(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    turn: KeywordTurn | OwnedKeywordTurn,
    last_byte_offset: int = 0,
    context_text: str = "",
    context_mode: str = "off",
    host: str | None = None,
    tail_facts: TailFacts,
    capture: ParseResult | None = None,
    on_commit: Callable[[], None] | None = None,
    snapshot: SessionWriteSnapshot | None = None,
) -> bool:
    if session.source is Source.CLAUDE_CODE:
        if (
            capture is None
            or not isinstance(capture.claude_usage, ClaudeUsageFull)
            or capture.committed_prefix_sha256 is None
        ):
            raise ValueError(
                "Claude full publication requires a ClaudeUsageFull capture and prefix digest"
            )
        acknowledge = on_commit
        claude_capture = capture

        def publish_usage() -> None:
            claude_usage.replace_full(conn, session.id, claude_capture)
            if acknowledge is not None:
                acknowledge()

        on_commit = publish_usage
    if snapshot is None:
        snapshot = _load_session_write_snapshot(conn, session, host=host)
    previous_rows = snapshot.rows
    if previous_rows is not None:
        result = _sync_existing_session(
            conn,
            previous_rows,
            session,
            turn=turn,
            last_byte_offset=last_byte_offset,
            context_text=context_text,
            context_mode=context_mode,
            tail_facts=tail_facts,
            on_commit=on_commit,
        )
    else:
        _insert_new_session(
            conn,
            session,
            turn=turn,
            last_byte_offset=last_byte_offset,
            context_text=context_text,
            context_mode=context_mode,
            tail_facts=tail_facts,
            on_commit=on_commit,
        )
        result = _session_has_searchable_content(session)
    _set_session_host(conn, session.id, host)
    return result


def _insert_new_session(
    conn: duckdb.DuckDBPyConnection,
    session: Session,
    *,
    turn: KeywordTurn | OwnedKeywordTurn,
    last_byte_offset: int = 0,
    context_text: str = "",
    context_mode: str = "off",
    tail_facts: TailFacts,
    on_commit: Callable[[], None] | None = None,
) -> None:
    with turn.transaction(
        conn,
        on_failure=partial(
            _log_failed_transaction, session_id=session.id, site="_insert_new_session"
        ),
    ) as stage:
        insert_session(conn, session, last_byte_offset=last_byte_offset)
        with batch_pending_embeds(stage.transaction):
            _insert_messages(
                conn,
                session.messages,
                stage=stage,
                context_text=context_text,
                context_mode=context_mode,
            )
            tool_calls = list(_collect_tool_calls(session))
            insert_tool_calls(stage.transaction, tool_calls)
            _stage_tool_calls(stage, tool_calls)
            _write_tail_facts(conn, session.id, tool_calls, tail_facts)
            _insert_session_embeddings(stage.transaction, session.messages, tool_calls)
        _publish_session_binding(conn, session)
        if on_commit is not None:
            on_commit()


def _write_tail_facts(
    conn: duckdb.DuckDBPyConnection,
    session_id: str,
    tool_calls: list[ToolCall],
    tail_facts: TailFacts,
    *,
    update_completed_at: bool = False,
) -> None:
    """Persist the harness id mapping and any results it lets us pair.

    The mapping is written first so a result in the same chunk pairs against
    rows this call just inserted, and one from an earlier chunk pairs against
    rows a previous call did. A result naming a call recall never saw — a codex
    exec wrapper's, or a call indexed before this schema — resolves to nothing
    and is dropped rather than stored against a guessed owner.

    Insert-only is the steady state, not an invariant of the table: a full
    re-parse of a rewritten transcript can hand the same positional tool_call
    id a different harness call, so a mapping that no longer matches is retired
    first, taking its stale result with it. A mapping that still matches is
    left alone, which is what keeps an unchanged re-index at zero new row
    versions (REQ-INDEX-017).

    Stop markers are keyed by message position. Re-presenting unchanged facts
    is a no-op; a later lifecycle event at that position replaces the marker.
    """
    if tail_facts.stop_markers:
        upsert_stop_markers(conn, session_id, tail_facts.stop_markers)
    mapped = {
        tool_call.id: tool_call.tool_use_id for tool_call in tool_calls if tool_call.tool_use_id
    }
    if mapped:
        stored = fetch_tool_use_ids(conn, list(mapped))
        delete_tool_call_tail_facts(
            conn,
            sorted(
                tool_call_id
                for tool_call_id, tool_use_id in stored.items()
                if mapped[tool_call_id] != tool_use_id
            ),
        )
        insert_tool_use_ids(
            conn,
            (
                (tool_call_id, session_id, tool_use_id)
                for tool_call_id, tool_use_id in mapped.items()
                if stored.get(tool_call_id) != tool_use_id
            ),
            assume_absent=True,
        )
    if not tail_facts.tool_results:
        return
    # A call's result usually arrives in the same chunk; resolve against the
    # chunk's just-inserted mappings first (last-write-wins, matching
    # `resolve_tool_call_ids`) and query DuckDB only for earlier chunks.
    local_resolved = {tool_use_id: tool_call_id for tool_call_id, tool_use_id in mapped.items()}
    wanted = [tool_result.tool_use_id for tool_result in tail_facts.tool_results]
    unresolved = [tool_use_id for tool_use_id in wanted if tool_use_id not in local_resolved]
    resolved = dict(local_resolved)
    if unresolved:
        resolved.update(resolve_tool_call_ids(conn, session_id, unresolved))
    insert_tool_results(
        conn,
        (
            (
                resolved[tool_result.tool_use_id],
                tool_result.result_summary,
                tool_result.is_error,
                tool_result.completed_at,
            )
            for tool_result in tail_facts.tool_results
            if tool_result.tool_use_id in resolved
        ),
        update_completed_at=update_completed_at,
    )


def _insert_session_embeddings(
    transaction: TransactionCapability,
    messages: list[Message],
    tool_calls: list[ToolCall],
    *,
    mark_all: bool = False,
    replace_messages: frozenset[str] = frozenset(),
) -> None:
    """Insert embedding rows for messages and tool_calls.

    When mark_all=True (embed phase), inserts rows for ALL items
    including those with NULL embeddings, so they're marked as processed
    and won't be re-selected by find_pending_embeds on subsequent cycles.
    When mark_all=False (index path), only inserts rows that have actual
    embedding vectors.
    """
    if mark_all:
        msg_emb_rows: list[tuple[str, list[float] | None, list[float] | None]] = [
            (msg.id, msg.content_embedding, msg.thinking_embedding) for msg in messages
        ]
    else:
        msg_emb_rows = [
            (msg.id, msg.content_embedding, msg.thinking_embedding)
            for msg in messages
            if msg.content_embedding is not None or msg.thinking_embedding is not None
        ]
    if replace_messages:
        insert_message_embeddings(
            transaction, [row for row in msg_emb_rows if row[0] in replace_messages], replace=True
        )
    insert_message_embeddings(
        transaction, [row for row in msg_emb_rows if row[0] not in replace_messages]
    )

    tc_emb_rows: list[tuple[str, list[float] | None]]
    if mark_all:
        tc_emb_rows = [(tc.id, tc.bash_embedding) for tc in tool_calls]
    else:
        tc_emb_rows = [
            (tc.id, tc.bash_embedding) for tc in tool_calls if tc.bash_embedding is not None
        ]
    if tc_emb_rows:
        insert_tool_call_embeddings(transaction, tc_emb_rows)


def _sync_existing_session(
    conn: duckdb.DuckDBPyConnection,
    previous_rows: PersistedSessionRows,
    session: Session,
    *,
    turn: KeywordTurn | OwnedKeywordTurn,
    last_byte_offset: int = 0,
    context_text: str = "",
    context_mode: str = "off",
    tail_facts: TailFacts,
    on_commit: Callable[[], None] | None = None,
) -> bool:
    stored_vectors = _preserve_existing_embeddings(
        conn, previous_rows, session, context_text=context_text, rows_kept=True
    )
    searchable_changed = _searchable_rows_changed(
        previous_rows,
        session,
        context_text=context_text,
        context_mode=context_mode,
    )
    previous_identity = previous_rows.identity_row
    assert previous_identity[0] == session.id

    existing_message_rows = {
        str(row[0]): _with_read_vectors(tuple(row), (11, 12), stored_vectors)
        for row in previous_rows.message_rows
    }
    existing_tool_call_rows = {
        str(row[0]): _with_read_vectors(tuple(row), (15,), stored_vectors)
        for row in previous_rows.tool_call_rows
    }
    desired_messages = {message.id: message for message in session.messages}
    desired_tool_calls = {tool_call.id: tool_call for tool_call in _collect_tool_calls(session)}

    with turn.transaction(
        conn,
        on_failure=partial(
            _log_failed_transaction, session_id=session.id, site="_sync_existing_session"
        ),
    ) as stage:
        identity_values = _session_identity_values(session)
        identity_columns = ("source", "source_path", "source_session_id")
        changed_identity = [
            (column, desired)
            for column, existing, desired in zip(
                identity_columns, previous_identity[1:], identity_values[1:], strict=True
            )
            if existing != desired
        ]
        if previous_identity[2] != session.source_path:
            conn.execute(
                "UPDATE source_files SET session_id = NULL WHERE source = ? AND source_path = ?",
                [session.source.value, previous_identity[2]],
            )
        if changed_identity:
            assignments = ", ".join(f"{column} = ?" for column, _ in changed_identity)
            conn.execute(
                f"UPDATE sessions SET {assignments} WHERE id = ?",
                [*(value for _, value in changed_identity), session.id],
            )
        with batch_pending_embeds(stage.transaction):
            _delete_removed_rows(
                conn,
                "tool_calls",
                existing_tool_call_rows.keys(),
                desired_tool_calls.keys(),
                stage=stage,
            )
            _delete_removed_rows(
                conn,
                "messages",
                existing_message_rows.keys(),
                desired_messages.keys(),
                stage=stage,
            )
            _update_session_row(
                conn, previous_rows.session_row, session, last_byte_offset=last_byte_offset
            )
            _upsert_messages(
                conn,
                existing_message_rows,
                desired_messages,
                stage=stage,
                context_text=context_text,
                context_mode=context_mode,
            )
            _upsert_tool_calls(
                conn,
                existing_tool_call_rows,
                desired_tool_calls,
                stage=stage,
            )
        # This parse replaces the session, so positions its predecessor left
        # behind go with the messages `_delete_removed_rows` just retired.
        retire_stop_markers(conn, session.id, tail_facts.stop_markers)
        _write_tail_facts(
            conn,
            session.id,
            list(desired_tool_calls.values()),
            tail_facts,
            update_completed_at=True,
        )
        _publish_session_binding(conn, session)
        if on_commit is not None:
            on_commit()
    return searchable_changed


def _load_persisted_session_rows(
    conn: duckdb.DuckDBPyConnection, session_id: str
) -> PersistedSessionRows | None:
    identity_row = conn.execute(
        """
        SELECT id, source, source_path, source_session_id
        FROM sessions
        WHERE id = ?
        """,
        [session_id],
    ).fetchone()
    if identity_row is None:
        return None

    session_row = conn.execute(
        """
        SELECT
            session_id, started_at, ended_at, duration_seconds,
            model, cwd, git_repo, git_branch,
            message_count, tool_count, input_tokens, output_tokens,
            is_complete, file_mtime, file_size, last_byte_offset, indexed_at,
            cached_input_tokens, host
        FROM session_state
        WHERE session_id = ?
        """,
        [session_id],
    ).fetchone()
    if session_row is None:
        return None

    return PersistedSessionRows(
        identity_row=tuple(identity_row),
        session_row=tuple(session_row),
        message_rows=_load_persisted_message_rows(conn, session_id),
        tool_call_rows=_load_persisted_tool_call_rows(conn, session_id),
    )


def _load_persisted_message_rows(
    conn: duckdb.DuckDBPyConnection, session_id: str
) -> list[tuple[object, ...]]:
    identities = conn.execute(
        "SELECT id, session_id, idx, agent_id FROM messages WHERE session_id = ? ORDER BY idx",
        [session_id],
    ).fetchall()
    rows: list[tuple[object, ...]] = []
    # Joining a session filter to the corpus-wide state/vector tables can scan
    # millions of unrelated payloads. Bound each lookup to explicit primary keys.
    for group in batched(identities, 256):
        ids = [row[0] for row in group]
        owned, params = id_set_predicate("message_id", ids)
        states = {
            row[0]: row
            for row in conn.execute(
                f"""
                SELECT message_id, role, content, thinking, timestamp, has_thinking,
                    COALESCE(context_text, ''), COALESCE(context_mode, 'off')
                FROM message_state WHERE {owned}
                """,
                params,
            ).fetchall()
        }
        for identity in group:
            state = states.get(identity[0])
            if state is None:
                continue
            rows.append(
                (
                    *identity[:3],
                    *state[1:6],
                    identity[3],
                    *state[6:],
                    StoredVector(identity[0], "content_embedding"),
                    StoredVector(identity[0], "thinking_embedding"),
                )
            )
    return rows


def _load_persisted_tool_call_rows(
    conn: duckdb.DuckDBPyConnection, session_id: str
) -> list[tuple[object, ...]]:
    calls = conn.execute(
        """
        SELECT id, session_id, message_id, idx, tool_name, tool_input,
            bash_command, bash_base, bash_sub, is_compound, agent_id,
            subagent_type, subagent_description, subagent_model, skill_name
        FROM tool_calls WHERE session_id = ? ORDER BY idx
        """,
        [session_id],
    ).fetchall()
    return [(*row, StoredVector(row[0], "bash_embedding")) for row in calls]


def _read_stored_vectors(
    conn: duckdb.DuckDBPyConnection, references: Iterable[StoredVector]
) -> dict[StoredVector, list[float] | None]:
    """Read the named fields; one with no stored vector reads as None."""
    by_table: dict[str, set[str]] = {"message_embeddings": set(), "tool_call_embeddings": set()}
    wanted = set(references)
    for reference in wanted:
        table = (
            "tool_call_embeddings" if reference.column == "bash_embedding" else "message_embeddings"
        )
        by_table[table].add(reference.owner_id)
    vectors: dict[StoredVector, list[float] | None] = {}
    for group in batched(sorted(by_table["message_embeddings"]), 256):
        owned, params = id_set_predicate("message_id", list(group))
        for owner_id, content, thinking in conn.execute(
            f"""SELECT message_id, content_embedding, thinking_embedding
                FROM message_embeddings WHERE {owned}""",
            params,
        ).fetchall():
            vectors[StoredVector(owner_id, "content_embedding")] = content
            vectors[StoredVector(owner_id, "thinking_embedding")] = thinking
    for group in batched(sorted(by_table["tool_call_embeddings"]), 256):
        owned, params = id_set_predicate("tool_call_id", list(group))
        for owner_id, bash in conn.execute(
            f"""SELECT tool_call_id, bash_embedding
                FROM tool_call_embeddings WHERE {owned}""",
            params,
        ).fetchall():
            vectors[StoredVector(owner_id, "bash_embedding")] = bash
    return {reference: vectors.get(reference) for reference in wanted}


def _delete_removed_rows(
    conn: duckdb.DuckDBPyConnection,
    table: Literal["messages", "tool_calls"],
    existing_ids: Iterable[str],
    desired_ids: Iterable[str],
    *,
    stage: KeywordStage,
) -> None:
    del conn
    removed_ids = sorted(set(existing_ids) - set(desired_ids))
    if not removed_ids:
        return
    if table == "messages":
        delete_removed_messages(stage.transaction, removed_ids)
    elif table == "tool_calls":
        delete_removed_tool_calls(stage.transaction, removed_ids)
    stage.removed("message" if table == "messages" else "tool_call", removed_ids)


def _update_session_row(
    conn: duckdb.DuckDBPyConnection,
    existing_row: tuple[object, ...],
    session: Session,
    *,
    last_byte_offset: int = 0,
) -> None:
    values = _session_row_values(session, last_byte_offset=last_byte_offset)
    if _session_update_is_noop(
        existing_row, values, preserve_null_tokens=session.source is not Source.CLAUDE_CODE
    ):
        return
    previous = _SessionIndexedFields(
        cast(datetime | None, existing_row[1]),
        cast(str | None, existing_row[5]),
        cast(str | None, existing_row[6]),
    )
    desired = _SessionIndexedFields(session.started_at, session.cwd, session.git_repo)
    assignments, parameters = desired.assignments_from(previous)
    # Preserve harvest-filled tokens when the parser leaves them None
    # (Grok chat_history has no usage — REQ-USAGE-014 / idempotency).
    # Claude Code owns absolute nullable totals from its response ledger.
    conn.execute(
        f"""
        UPDATE session_state
        SET
            {assignments}
            ended_at = ?,
            duration_seconds = ?,
            model = ?,
            git_branch = ?,
            message_count = ?,
            tool_count = ?,
            input_tokens = CASE WHEN ? AND ? IS NULL THEN input_tokens ELSE ? END,
            output_tokens = CASE WHEN ? AND ? IS NULL THEN output_tokens ELSE ? END,
            cached_input_tokens = CASE WHEN ? IS NULL THEN cached_input_tokens ELSE ? END,
            is_complete = ?,
            file_mtime = ?,
            file_size = ?,
            last_byte_offset = ?,
            indexed_at = ?
        WHERE session_id = ?
        """,
        [
            *parameters,
            values[2],  # ended_at
            values[3],  # duration_seconds
            values[4],  # model
            values[7],  # git_branch
            values[8],  # message_count
            values[9],  # tool_count
            session.source is not Source.CLAUDE_CODE,
            values[10],
            values[10],  # input_tokens null-preserve for non-Claude
            session.source is not Source.CLAUDE_CODE,
            values[11],
            values[11],  # output_tokens null-preserve for non-Claude
            values[17],
            values[17],  # cached_input_tokens null-preserve
            values[12],  # is_complete
            values[13],  # file_mtime
            values[14],  # file_size
            values[15],  # last_byte_offset
            values[16],  # indexed_at
            values[0],  # session_id
        ],
    )


class _MessageStateUpdate(TypedDict):
    message_id: str
    role: str
    content: str | None
    thinking: str | None
    timestamp: datetime | None
    has_thinking: bool
    context_text: str
    context_mode: str
    agent_id: str | None
    changed_columns: int
    agent_changed: bool


_MESSAGE_STATE_UPDATE_ASSIGNMENTS = (
    "role = incoming.role",
    "content = incoming.content",
    "thinking = incoming.thinking",
    "timestamp = incoming.timestamp",
    "has_thinking = incoming.has_thinking",
    "context_text = incoming.context_text",
    "context_mode = incoming.context_mode",
    f"fts_content = {sql_derive_fts('incoming.context_text', 'incoming.content')}",
    f"fts_thinking = {sql_derive_fts('incoming.context_text', 'incoming.thinking')}",
)


def _changed_column_mask(existing: tuple[object, ...], desired: tuple[object, ...]) -> int:
    assert len(existing) == len(desired)
    return sum(
        1 << index
        for index, (old_value, new_value) in enumerate(zip(existing, desired, strict=True))
        if old_value != new_value
    )


def _message_state_change_mask(
    existing_row: tuple[object, ...],
    values: tuple[object, ...],
    *,
    context_text: str,
    context_mode: str,
) -> int:
    existing_context = cast(str, existing_row[9] or "")
    desired_content = cast(str | None, values[4])
    desired_thinking = cast(str | None, values[5])
    existing_content = cast(str | None, existing_row[4])
    existing_thinking = cast(str | None, existing_row[5])
    existing = _canonicalize_scalar_row(
        (
            existing_row[3],
            existing_row[4],
            existing_row[5],
            existing_row[6],
            existing_row[7],
            existing_context,
            existing_row[10],
            derive_fts_text(existing_context, existing_content),
            derive_fts_text(existing_context, existing_thinking),
        )
    )
    desired = _canonicalize_scalar_row(
        (
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
            context_text,
            context_mode,
            derive_fts_text(context_text, desired_content),
            derive_fts_text(context_text, desired_thinking),
        )
    )
    return _changed_column_mask(existing, desired)


def _update_assignments(mask: int, assignments: tuple[str, ...]) -> str:
    assert 0 < mask < 1 << len(assignments)
    return ",\n                    ".join(
        assignment for index, assignment in enumerate(assignments) if mask & (1 << index)
    )


def _update_message_states(
    conn: duckdb.DuckDBPyConnection, updates: list[_MessageStateUpdate]
) -> None:
    if not updates:
        return
    import pyarrow as pa

    schema = pa.schema(
        [
            ("message_id", pa.string()),
            ("role", pa.string()),
            ("content", pa.string()),
            ("thinking", pa.string()),
            ("timestamp", pa.timestamp("us")),
            ("has_thinking", pa.bool_()),
            ("context_text", pa.string()),
            ("context_mode", pa.string()),
            ("agent_id", pa.string()),
            ("changed_columns", pa.uint16()),
            ("agent_changed", pa.bool_()),
        ]
    )
    for batch in batched(updates, 256):
        # DuckDB 1.5.5 replaced a full row when UPDATE named an indexed column,
        # even if that column kept its value. Retain exact changed-column masks
        # so unchanged has_thinking and payload columns avoid unnecessary index
        # or column work. Remove masks only when
        # test_rewrite_updates_only_changed_columns_and_preserves_related_rows
        # passes without them on every supported runtime.
        cohorts: dict[int, list[_MessageStateUpdate]] = {}
        for update in batch:
            cohorts.setdefault(update["changed_columns"], []).append(update)
        assert len(cohorts) <= 256
        for changed_columns, cohort in sorted(cohorts.items()):
            if changed_columns == 0:
                continue
            table = pa.Table.from_pylist(cohort, schema=schema)
            # Explicit registration keeps the relation scoped to this connection,
            # including when a caller wraps it for fault injection or diagnostics.
            with registered_relation(conn, "_recall_message_updates", table):
                assignments = _update_assignments(
                    changed_columns, _MESSAGE_STATE_UPDATE_ASSIGNMENTS
                )
                conn.execute(
                    f"""
                UPDATE message_state
                SET {assignments}
                FROM _recall_message_updates AS incoming
                WHERE message_state.message_id = incoming.message_id
                """
                )
        agent_updates = [update for update in batch if update["agent_changed"]]
        if agent_updates:
            table = pa.Table.from_pylist(agent_updates, schema=schema)
            with registered_relation(conn, "_recall_message_updates", table):
                conn.execute(
                    """
                UPDATE messages
                SET agent_id = incoming.agent_id
                FROM _recall_message_updates AS incoming
                WHERE messages.id = incoming.message_id
                """
                )


def _upsert_messages(
    conn: duckdb.DuckDBPyConnection,
    existing_rows: dict[str, tuple[object, ...]],
    desired_messages: dict[str, Message],
    *,
    stage: KeywordStage,
    context_text: str = "",
    context_mode: str = "off",
) -> None:
    new_messages: list[Message] = []
    keyword_rows: list[tuple[str, str, str]] = []
    emb_rows: list[tuple[str, list[float] | None, list[float] | None]] = []
    reclassify: list[str] = []
    state_updates: list[_MessageStateUpdate] = []
    invalidated: list[tuple[str, tuple[object, ...], tuple[object, ...], str]] = []
    for message_id, message in desired_messages.items():
        values = _message_row_values(message)
        existing_row = existing_rows.get(message_id)
        message_context_text, message_context_mode = _message_context(
            message,
            fallback_context_text=context_text,
            fallback_context_mode=context_mode,
        )
        has_emb = message.content_embedding is not None or message.thinking_embedding is not None
        if existing_row is None:
            new_messages.append(message)
            if has_emb:
                emb_rows.append(
                    (
                        message_id,
                        message.content_embedding,
                        message.thinking_embedding,
                    )
                )
            continue
        state_values = (*values, message_context_text, message_context_mode)
        stored_pair = (existing_row[11], existing_row[12])
        desired_pair = (message.content_embedding, message.thinking_embedding)
        if _canonicalize_scalar_row(existing_row[:11]) == _canonicalize_scalar_row(state_values):
            if has_emb and not _same_vectors(stored_pair, desired_pair):
                emb_rows.append(
                    (
                        message_id,
                        message.content_embedding,
                        message.thinking_embedding,
                    )
                )
            continue
        timestamp = message.timestamp
        state_updates.append(
            {
                "message_id": message_id,
                "role": message.role.value,
                "content": message.content,
                "thinking": message.thinking,
                "timestamp": to_naive_utc(timestamp) if timestamp is not None else None,
                "has_thinking": message.has_thinking,
                "context_text": message_context_text,
                "context_mode": message_context_mode,
                "agent_id": message.agent_id,
                "changed_columns": _message_state_change_mask(
                    existing_row,
                    values,
                    context_text=message_context_text,
                    context_mode=message_context_mode,
                ),
                "agent_changed": existing_row[8] != message.agent_id,
            }
        )
        keyword_rows.append(
            (
                message_id,
                derive_fts_text(message_context_text, message.content),
                derive_fts_text(message_context_text, message.thinking),
            )
        )
        # Preservation already resolved both fields for each replacement pair.
        if has_emb:
            if not _same_vectors(stored_pair, desired_pair):
                emb_rows.append(
                    (
                        message_id,
                        message.content_embedding,
                        message.thinking_embedding,
                    )
                )
            elif _embedding_inputs_changed(existing_row, values, message_context_text):
                reclassify.append(message_id)
        else:
            invalidated.append((message_id, existing_row, values, message_context_text))
    # Only rows whose embedding input changed need to know what they store.
    invalidated = [
        entry for entry in invalidated if _embedding_inputs_changed(entry[1], entry[2], entry[3])
    ]
    stored = _read_stored_vectors(
        conn,
        (
            reference
            for _message_id, existing_row, _values, _context in invalidated
            for reference in (existing_row[11], existing_row[12])
            if isinstance(reference, StoredVector)
        ),
    )
    invalidation_groups: dict[tuple[bool, bool, bool], list[str]] = {}
    for message_id, existing_row, values, message_context_text in invalidated:
        content, thinking = _embedding_input_changes(existing_row, values, message_context_text)
        own = _with_read_vectors(existing_row, (11, 12), stored)
        retire_unqueued = (content or own[11] is None) and (thinking or own[12] is None)
        invalidation_groups.setdefault((content, thinking, retire_unqueued), []).append(message_id)
    _update_message_states(conn, state_updates)
    reclassify_message_embeddings(stage.transaction, reclassify)
    for (content, thinking, retire_unqueued), ids in invalidation_groups.items():
        invalidate_message_embeddings(
            stage.transaction,
            ids,
            content=content,
            thinking=thinking,
            retire_unqueued=retire_unqueued,
        )
    stage.messages(keyword_rows)
    if new_messages:
        _insert_messages(
            conn,
            new_messages,
            stage=stage,
            context_text=context_text,
            context_mode=context_mode,
        )
    insert_message_embeddings(stage.transaction, emb_rows, replace=True)


def _upsert_tool_calls(
    conn: duckdb.DuckDBPyConnection,
    existing_rows: dict[str, tuple[object, ...]],
    desired_tool_calls: dict[str, ToolCall],
    *,
    stage: KeywordStage,
) -> None:
    new_tool_calls: list[ToolCall] = []
    changed_tool_calls: list[ToolCall] = []
    embedding_rows: list[tuple[str, list[float] | None]] = []
    stale_tc_ids: list[str] = []
    for tool_call_id, tool_call in desired_tool_calls.items():
        values = _tool_call_row_values(tool_call)
        existing_row = existing_rows.get(tool_call_id)
        if existing_row is None:
            new_tool_calls.append(tool_call)
            if tool_call.bash_embedding is not None:
                embedding_rows.append((tool_call_id, tool_call.bash_embedding))
            continue
        # Compare content fields only (first 15 of persisted row vs 15-wide values)
        if _canonicalize_tool_call_row(existing_row[:15]) == _canonicalize_tool_call_row(values):
            if tool_call.bash_embedding is not None and not _same_vectors(
                (existing_row[15],), (tool_call.bash_embedding,)
            ):
                embedding_rows.append((tool_call_id, tool_call.bash_embedding))
            continue
        changed_tool_calls.append(tool_call)
        if tool_call.bash_embedding is not None:
            embedding_rows.append((tool_call_id, tool_call.bash_embedding))
        elif existing_row[6] != values[6]:
            # bash_command changed, no new embedding — delete any stale row
            stale_tc_ids.append(tool_call_id)
    _update_tool_calls(conn, changed_tool_calls, existing_rows)
    _stage_tool_calls(stage, changed_tool_calls)
    if stale_tc_ids:
        invalidate_tool_call_embeddings(stage.transaction, stale_tc_ids)
    if new_tool_calls:
        insert_tool_calls(stage.transaction, new_tool_calls)
        _stage_tool_calls(stage, new_tool_calls)
    if embedding_rows:
        insert_tool_call_embeddings(stage.transaction, embedding_rows)


_TOOL_CALL_UPDATE_ASSIGNMENTS = (
    "session_id = incoming.session_id",
    "message_id = incoming.message_id",
    "idx = incoming.idx",
    "tool_name = incoming.tool_name",
    "tool_input = incoming.tool_input",
    "bash_command = incoming.bash_command",
    "bash_base = incoming.bash_base",
    "bash_sub = incoming.bash_sub",
    "is_compound = incoming.is_compound",
    "agent_id = incoming.agent_id",
    "subagent_type = incoming.subagent_type",
    "subagent_description = incoming.subagent_description",
    "subagent_model = incoming.subagent_model",
    "skill_name = incoming.skill_name",
)


def _update_tool_calls(
    conn: duckdb.DuckDBPyConnection,
    tool_calls: list[ToolCall],
    existing_rows: Mapping[str, tuple[object, ...]],
) -> None:
    if not tool_calls:
        return
    import pyarrow as pa

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("session_id", pa.string()),
            ("message_id", pa.string()),
            ("idx", pa.int64()),
            ("tool_name", pa.string()),
            ("tool_input", pa.string()),
            ("bash_command", pa.string()),
            ("bash_base", pa.string()),
            ("bash_sub", pa.string()),
            ("is_compound", pa.bool_()),
            ("agent_id", pa.string()),
            ("subagent_type", pa.string()),
            ("subagent_description", pa.string()),
            ("subagent_model", pa.string()),
            ("skill_name", pa.string()),
        ]
    )
    for batch in batched(tool_calls, 256):
        # The six indexed fields make a broad UPDATE a full-row replacement.
        # Exact masks keep payload-only changes on DuckDB's in-place update path.
        cohorts: dict[int, list[tuple[object, ...]]] = {}
        for tool_call in batch:
            values = _tool_call_row_values(tool_call)
            existing = _canonicalize_tool_call_row(existing_rows[tool_call.id][:15])
            assert tool_call.session_id == existing[1], (
                f"tool_call {tool_call.id} changed session_id during update"
            )
            desired = _canonicalize_tool_call_row(values)
            changed_columns = _changed_column_mask(existing[1:], desired[1:])
            if changed_columns:
                cohorts.setdefault(changed_columns, []).append(values)
        assert len(cohorts) <= 256
        for changed_columns, rows in sorted(cohorts.items()):
            table = pa.Table.from_arrays(
                [
                    pa.array(column, type=field.type)
                    for column, field in zip(zip(*rows, strict=True), schema, strict=True)
                ],
                schema=schema,
            )
            with registered_relation(conn, "_recall_tool_updates", table):
                assignments = _update_assignments(changed_columns, _TOOL_CALL_UPDATE_ASSIGNMENTS)
                conn.execute(
                    f"""
                UPDATE tool_calls
                SET {assignments}
                FROM _recall_tool_updates AS incoming
                WHERE tool_calls.id = incoming.id
                """,
                )


def _stage_tool_calls(stage: KeywordStage, tool_calls: Iterable[ToolCall]) -> None:
    stage.tool_calls(
        (
            tool_call.id,
            derive_tool_call_fts_text(
                tool_call.tool_name,
                tool_call.tool_input,
                tool_call.bash_command,
            ),
        )
        for tool_call in tool_calls
    )


def _preserve_existing_embeddings(
    conn: duckdb.DuckDBPyConnection,
    previous_rows: PersistedSessionRows,
    session: Session,
    *,
    context_text: str = "",
    rows_kept: bool,
) -> dict[StoredVector, list[float] | None]:
    """Give each desired row the stored vectors its unchanged inputs already have.

    Embeddings depend on effective text, not positional message/tool IDs.
    Keep independent lookups for content and thinking: changing one does not
    invalidate the other, and a prepended message does not change either input.
    Among stored rows with the same text, the last one holding a vector wins.

    When the writer keeps the stored rows (`rows_kept`), whatever a kept row
    stores for an unchanged input stays in place, unread. A row that will
    write a vector -- one it was given or one moving from another row --
    reads every candidate it takes and its own stored pair, so the pair it
    writes is complete and `_same_vectors` compares values. A writer that
    deletes and reinserts the rows reads every vector it carries.

    Returns every vector read.
    """
    rows_by_id = {str(row[0]): row for row in previous_rows.message_rows} if rows_kept else {}
    content_candidates: dict[str, list[StoredVector]] = {}
    thinking_candidates: dict[str, list[StoredVector]] = {}
    for row in previous_rows.message_rows:
        prefix = str(row[9] or "")
        if has_non_whitespace(cast(str | None, row[4])):
            content_candidates.setdefault(prefix + str(row[4]), []).append(
                cast(StoredVector, row[11])
            )
        if has_non_whitespace(cast(str | None, row[5])):
            thinking_candidates.setdefault(prefix + str(row[5]), []).append(
                cast(StoredVector, row[12])
            )

    to_read: list[StoredVector] = []

    def plan_field(
        own: tuple[object, ...] | None,
        text: str | None,
        effective_text: str,
        *,
        text_index: int,
        vector_index: int,
        candidates: dict[str, list[StoredVector]],
    ) -> tuple[list[StoredVector], bool]:
        """The stored fields this input may take, and whether it moves."""
        if not has_non_whitespace(text):
            return [], False
        if (
            own is not None
            and has_non_whitespace(cast(str | None, own[text_index]))
            and f"{own[9] or ''}{own[text_index]}" == effective_text
        ):
            return [cast(StoredVector, own[vector_index])], False
        return candidates.get(effective_text, []), True

    message_plans: list[tuple[Message, list[StoredVector], list[StoredVector]]] = []
    for message in session.messages:
        prefix, _ = _message_context(message, fallback_context_text=context_text)
        own = rows_by_id.get(message.id)
        content, content_moves = (
            plan_field(
                own,
                message.content,
                prefix + (message.content or ""),
                text_index=4,
                vector_index=11,
                candidates=content_candidates,
            )
            if message.content_embedding is None
            else ([], False)
        )
        thinking, thinking_moves = (
            plan_field(
                own,
                message.thinking,
                prefix + (message.thinking or ""),
                text_index=5,
                vector_index=12,
                candidates=thinking_candidates,
            )
            if message.thinking_embedding is None
            else ([], False)
        )
        writes_vector = (
            message.content_embedding is not None or message.thinking_embedding is not None
        )
        if rows_kept and not writes_vector and not content_moves and not thinking_moves:
            continue
        message_plans.append((message, content, thinking))
        to_read += content + thinking
        if own is not None:
            to_read += [cast(StoredVector, own[11]), cast(StoredVector, own[12])]

    tool_rows_by_id = (
        {str(row[0]): row for row in previous_rows.tool_call_rows} if rows_kept else {}
    )
    bash_candidates: dict[str, list[StoredVector]] = {}
    for row in previous_rows.tool_call_rows:
        if row[6]:
            bash_candidates.setdefault(str(row[6]), []).append(cast(StoredVector, row[15]))
    call_plans: list[tuple[ToolCall, list[StoredVector]]] = []
    for call in _collect_tool_calls(session):
        own = tool_rows_by_id.get(call.id)
        if call.bash_embedding is None:
            if not call.bash_command or (own is not None and own[6] == call.bash_command):
                continue
            candidates = bash_candidates.get(call.bash_command, [])
            if not candidates:
                continue
            call_plans.append((call, candidates))
            to_read += candidates
        if own is not None:
            to_read.append(cast(StoredVector, own[15]))

    vectors = _read_stored_vectors(conn, to_read)

    def last_stored(references: list[StoredVector]) -> list[float] | None:
        stored = [vectors[reference] for reference in references]
        return next((vector for vector in reversed(stored) if vector is not None), None)

    for message, content, thinking in message_plans:
        if content:
            message.content_embedding = last_stored(content)
        if thinking:
            message.thinking_embedding = last_stored(thinking)
    for call, candidates in call_plans:
        call.bash_embedding = last_stored(candidates)
    return vectors


def _with_read_vectors(
    row: tuple[object, ...],
    indices: tuple[int, ...],
    vectors: dict[StoredVector, list[float] | None],
) -> tuple[object, ...]:
    """The row with each stored vector that was read in its value's place."""
    values = list(row)
    for index in indices:
        reference = values[index]
        if isinstance(reference, StoredVector) and reference in vectors:
            values[index] = vectors[reference]
    return tuple(values)


def _same_vectors(stored: tuple[object, ...], desired: tuple[object, ...]) -> bool:
    """Whether writing `desired` over `stored` would change no vector.

    The one place stored and desired vectors meet. An unread reference cannot
    be compared with a value, so a caller that reaches here without reading
    the stored side has broken `_preserve_existing_embeddings`' contract.
    """
    assert not any(isinstance(value, StoredVector) for value in (*stored, *desired)), (
        "stored vectors must be read before they are compared"
    )
    return _canonicalize_scalar_row(stored) == _canonicalize_scalar_row(desired)


def _session_identity_values(session: Session) -> tuple[object, ...]:
    return (
        session.id,
        session.source.value,
        session.source_path,
        session.source_session_id,
    )


def _session_row_values(session: Session, *, last_byte_offset: int = 0) -> tuple[object, ...]:
    return (
        session.id,
        to_naive_utc(session.started_at) if session.started_at is not None else None,
        to_naive_utc(session.ended_at) if session.ended_at is not None else None,
        session.duration_seconds,
        session.model,
        session.cwd,
        session.git_repo,
        session.git_branch,
        session.message_count,
        session.tool_count,
        session.input_tokens,
        session.output_tokens,
        session.is_complete,
        session.file_mtime,
        session.file_size,
        last_byte_offset,
        to_naive_utc(session.indexed_at) if session.indexed_at is not None else utcnow_naive(),
        # Index 17 lines up with cached_input_tokens in the persisted SELECT.
        session.cached_input_tokens,
    )


def _message_row_values(message: Message) -> tuple[object, ...]:
    return (
        message.id,
        message.session_id,
        message.idx,
        message.role.value,
        message.content,
        message.thinking,
        message.timestamp,
        message.has_thinking,
        message.agent_id,
    )


def _tool_call_row_values(tool_call: ToolCall) -> tuple[object, ...]:
    return (
        tool_call.id,
        tool_call.session_id,
        tool_call.message_id,
        tool_call.idx,
        tool_call.tool_name,
        (
            json.dumps(tool_call.tool_input, sort_keys=True)
            if tool_call.tool_input is not None
            else None
        ),
        tool_call.bash_command,
        tool_call.bash_base,
        tool_call.bash_sub,
        tool_call.is_compound,
        tool_call.agent_id,
        tool_call.subagent_type,
        tool_call.subagent_description,
        tool_call.subagent_model,
        tool_call.skill_name,
    )


# Token columns are null-preserving in the session UPDATE
# (``CASE WHEN ? IS NULL THEN <stored> ELSE ? END``): a None here means "keep the
# stored value" — e.g. Grok, whose transcript carries no usage and whose token
# totals arrive only from harvest rollup — so a None must not count as a change.
# input_tokens, output_tokens, cached_input_tokens
_SESSION_NULL_PRESERVE_INDICES = frozenset({10, 11, 17})
# Columns the session UPDATE writes as a change signal. Index 16 (``indexed_at``)
# is stamped fresh on every parse and is only a COALESCE fallback for --since
# ordering, so it is excluded: an otherwise identical re-index must not rewrite
# the row just to bump it.
_SESSION_CHANGE_INDICES = (*range(16), 17)


def _normalize_timestamp_for_compare(value: object) -> object:
    """Match a parsed timestamp to how DuckDB stores it (naive UTC), for equality.

    Every ``TIMESTAMP`` column stores naive UTC. Parsers supply aware datetimes,
    so aware values normalize to naive UTC before comparing. Naive datetimes
    are already naive UTC and pass through unchanged; non-datetimes pass through.
    """
    if isinstance(value, datetime):
        return to_naive_utc(value)
    return value


def _session_update_is_noop(
    existing_row: tuple[object, ...],
    values: tuple[object, ...],
    *,
    preserve_null_tokens: bool = True,
) -> bool:
    """Whether applying the session UPDATE would leave the row unchanged.

    ``existing_row`` is the wider persisted SELECT (includes ``host``, which the
    UPDATE does not touch); ``values`` is the writer tuple, index-aligned with it
    through ``cached_input_tokens`` at 17.
    Compares only the columns the UPDATE writes as a change signal, honoring the
    null-preserve token semantics and DuckDB's naive-timestamp round-trip, so a
    no-op re-index skips the rewrite.
    """
    existing = _canonicalize_scalar_row(existing_row)
    new = _canonicalize_scalar_row(values)
    for index in _SESSION_CHANGE_INDICES:
        if (
            index in _SESSION_NULL_PRESERVE_INDICES
            and new[index] is None
            and (preserve_null_tokens or index == 17)
        ):
            continue
        if new[index] != existing[index]:
            return False
    return True


def _canonicalize_scalar_row(values: tuple[object, ...]) -> tuple[object, ...]:
    """A stored or desired row in the form both take once DuckDB holds them.

    Vectors are stored as float32 (the insert casts through Arrow float32) and
    read back as lists of floats; timestamps read back as naive wall-clock
    values. A desired row compared without this looks changed on every write
    even when storing it would change nothing.
    """
    canonical: list[object] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            canonical.append(tuple(array("f", cast(list[float], value)).tolist()))
            continue
        canonical.append(_normalize_timestamp_for_compare(value))
    return tuple(canonical)


def _canonicalize_tool_call_row(values: tuple[object, ...]) -> tuple[object, ...]:
    canonical = list(_canonicalize_scalar_row(values))
    canonical[5] = _normalize_json_value(values[5])
    return tuple(canonical)


def _embedding_input_changes(
    existing_row: tuple[object, ...], new_values: tuple[object, ...], context_text: str
) -> tuple[bool, bool]:
    """Whether the content and the thinking embedding inputs changed."""
    # Row indices: 4=content, 5=thinking, 9=context_text.
    context_changed = (existing_row[9] or "") != context_text
    return (
        existing_row[4] != new_values[4] or context_changed,
        existing_row[5] != new_values[5] or context_changed,
    )


def _embedding_inputs_changed(
    existing_row: tuple[object, ...], new_values: tuple[object, ...], context_text: str
) -> bool:
    return any(_embedding_input_changes(existing_row, new_values, context_text))


def _message_payload_signature(values: tuple[object, ...]) -> tuple[object, ...]:
    return _canonicalize_scalar_row(values[:8])


def _tool_call_payload_signature(values: tuple[object, ...]) -> tuple[object, ...]:
    return _canonicalize_tool_call_row((*values[:10], None))[:10]


def _normalize_json_value(value: object) -> str | None:
    if value is None:
        return None
    parsed = json.loads(value) if isinstance(value, str) else value
    return json.dumps(parsed, sort_keys=True)


def _searchable_rows_changed(
    previous_rows: PersistedSessionRows | None,
    session: Session,
    *,
    context_text: str = "",
    context_mode: str = "off",
) -> bool:
    if previous_rows is None:
        return _session_has_searchable_content(session)
    previous_signature = _persisted_searchable_signature(previous_rows)
    next_signature = _session_searchable_signature(
        session,
        context_text=context_text,
        context_mode=context_mode,
    )
    return previous_signature != next_signature


def _session_has_searchable_content(session: Session) -> bool:
    return any(_session_searchable_signature(session))


def _contextualized_message_count(
    session: Session,
    *,
    context_text: str = "",
    context_mode: str = "off",
) -> int:
    count = 0
    for message in session.messages:
        message_context_text, message_context_mode = _message_context(
            message,
            fallback_context_text=context_text,
            fallback_context_mode=context_mode,
        )
        if (
            message_context_mode != "off"
            and message_context_text
            and (message.content or message.thinking)
        ):
            count += 1
    return count


def _persisted_searchable_signature(rows: PersistedSessionRows) -> tuple[tuple[str, ...], ...]:
    message_signature = tuple(
        f"{row[0]!s}|{row[9] or ''}|{row[10] or 'off'}|{row[4] or ''}|{row[5] or ''}"
        for row in rows.message_rows
        if row[4] or row[5]
    )
    tool_parts: list[str] = []
    for row in rows.tool_call_rows:
        derived = derive_tool_call_fts_text(
            None if row[4] is None else str(row[4]),
            None if row[5] is None else str(row[5]),
            None if row[6] is None else str(row[6]),
        )
        if derived:
            tool_parts.append(f"{row[0]!s}|{derived}")
    return (message_signature, tuple(tool_parts))


def _session_searchable_signature(
    session: Session,
    *,
    context_text: str = "",
    context_mode: str = "off",
) -> tuple[tuple[str, ...], ...]:
    message_parts: list[str] = []
    for message in session.messages:
        if not message.content and not message.thinking:
            continue
        message_context_text, message_context_mode = _message_context(
            message,
            fallback_context_text=context_text,
            fallback_context_mode=context_mode,
        )
        message_parts.append(
            f"{message.id}|{message_context_text}|{message_context_mode}|"
            f"{message.content or ''}|{message.thinking or ''}"
        )
    message_signature = tuple(message_parts)
    tool_parts: list[str] = []
    for tool_call in _collect_tool_calls(session):
        derived = derive_tool_call_fts_text(
            tool_call.tool_name,
            tool_call.tool_input,
            tool_call.bash_command,
        )
        if derived:
            tool_parts.append(f"{tool_call.id}|{derived}")
    return (message_signature, tuple(tool_parts))


def _collect_tool_calls(session: Session) -> Iterable[ToolCall]:
    tool_calls: list[ToolCall] = []
    for message in session.messages:
        tool_calls.extend(message.tool_calls)
    tool_calls.extend(session.orphan_tool_calls)
    return tool_calls
