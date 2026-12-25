"""Raw reconciliation resume decision and its fallbacks (REQ-INDEX-025).

``prepare_raw_sources`` runs outside the writer with no connection, so the only
thing it can trust is what the ``SourceFile`` carries.  It may parse a suffix
only when the stored checkpoint was committed with the acknowledgement it names
and the bytes it describes are still on disk unchanged.  Every other outcome is
a full reference parse.

The assertions are the committed rows, not the calls: a fallback is only
correct if what lands in the database is exactly what a from-scratch
reconciliation of the same file would have landed.
"""

from __future__ import annotations

import base64
import bisect
import json
import random
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, cast

import duckdb
import pytest
from recall import _native
from recall.core.config import AppConfig
from recall.core.models import NormalizationCheckpoint, ParseResult, Session
from recall.db.schema import ensure_schema
from recall.db.source_files import SourceCatalog, SourceFile, source_key
from recall.parsers.checkpoint import ChunkTarget, is_storable
from recall.parsers.claude_code import ClaudeCodeParser
from recall.parsers.codex import CodexParser
from recall.parsers.protocol import SessionParser
from recall.services.coordinator import (
    PreparedRawSource,
    capture_path,
    commit_prepared_raw_sources,
    observe_path,
    prepare_raw_sources,
    reconciliation_status,
)

from tests.keyword_turns import without_keyword_index
from tests.test_parsers.test_normalization_checkpoint_adapters import CASES, AdapterCase


def _event(payload: dict[str, object], *, at: str) -> bytes:
    return (json.dumps({"type": "event_msg", "timestamp": at, "payload": payload}) + "\n").encode()


HEAD = (
    json.dumps(
        {
            "type": "session_meta",
            "payload": {
                "id": "codex-resume",
                "timestamp": "2026-02-01T09:00:00Z",
                "cwd": "/repo",
                "git": {"branch": "main", "root": "/repo"},
            },
        }
    )
    + "\n"
).encode()

PREFIX = (
    HEAD
    + _event({"type": "task_started"}, at="2026-02-01T09:00:01Z")
    + _event({"type": "user_message", "message": "list the repo"}, at="2026-02-01T09:00:02Z")
    + _event({"type": "agent_message", "message": "Working on it."}, at="2026-02-01T09:00:03Z")
)

APPEND = (
    _event(
        {"type": "agent_message", "message": "The repo has a README."}, at="2026-02-01T09:00:06Z"
    )
    + _event({"type": "agent_message", "message": "Anything else?"}, at="2026-02-01T09:00:07Z")
    + _event({"type": "task_complete"}, at="2026-02-01T09:00:08Z")
)

FULL = PREFIX + APPEND


@dataclass(frozen=True)
class Harness:
    config: AppConfig
    conn: duckdb.DuckDBPyConnection
    parser: SessionParser
    path: Path

    @property
    def catalog(self) -> SourceCatalog:
        import time

        return SourceCatalog(self.conn, clock=time.time)

    @property
    def source(self) -> str:
        return self.parser.source.value

    @property
    def key_path(self) -> str:
        """The catalog spells every source with its resolved path."""
        return str(self.path.resolve())

    @property
    def item(self) -> SourceFile:
        found = self.catalog.get(self.source, self.key_path)
        assert found is not None
        return found

    def reconcile(self, *, full: bool = False) -> bool:
        """One full observe/prepare/commit turn; returns whether a suffix was parsed."""
        item = observe_path(self.parser, capture_path(self.parser, self.path), conn=self.conn)
        prepared = prepare_raw_sources((item,), {self.source: self.parser}, full=full)
        resumed = prepared[0].result is not None and not prepared[0].result.is_full_parse
        commit_prepared_raw_sources(prepared, self.config, conn=self.conn)
        return resumed

    def drain(self) -> bool:
        """Serve whatever the catalog already holds, carrying no request object.

        This is the shared drain: a turn that never saw the request that made
        the source pending, which is what a backlog handoff or a daemon restart
        leaves behind.
        """
        item = self.item
        prepared = prepare_raw_sources((item,), {self.source: self.parser})
        resumed = prepared[0].result is not None and not prepared[0].result.is_full_parse
        commit_prepared_raw_sources(prepared, self.config, conn=self.conn)
        return resumed

    def stored_checkpoint(self) -> str | None:
        row = self.conn.execute(
            "SELECT normalization_checkpoint FROM source_files WHERE source_key = ?",
            [source_key(self.source, self.key_path)],
        ).fetchone()
        assert row is not None
        return None if row[0] is None else str(row[0])

    def set_checkpoint(self, value: str | None) -> None:
        self.conn.execute(
            "UPDATE source_files SET normalization_checkpoint = ? WHERE source_key = ?",
            [value, source_key(self.source, self.key_path)],
        )

    def rows(self) -> dict[str, list[tuple[object, ...]]]:
        session = self.conn.execute(
            "SELECT id, source, source_path FROM sessions ORDER BY id"
        ).fetchall()
        messages = self.conn.execute(
            """SELECT m.session_id, m.idx, m.id, m.agent_id, s.role, s.content, s.thinking,
                      s.timestamp, s.context_mode, s.context_text
               FROM messages m JOIN message_state s ON s.message_id = m.id
               ORDER BY m.session_id, m.idx"""
        ).fetchall()
        tool_calls = self.conn.execute(
            """SELECT session_id, message_id, idx, id, tool_name, CAST(tool_input AS VARCHAR),
                      bash_command
               FROM tool_calls ORDER BY session_id, message_id NULLS LAST, idx"""
        ).fetchall()
        results = self.conn.execute(
            "SELECT tool_call_id, result_summary, is_error FROM tool_results ORDER BY tool_call_id"
        ).fetchall()
        markers = self.conn.execute(
            """SELECT session_id, message_idx, reason, ends_turn
               FROM session_stop_markers ORDER BY session_id, message_idx"""
        ).fetchall()
        # Every column `_incremental_write_session` merges. A narrower
        # projection is what let a resumed append disagree with the reference
        # about first-wins metadata while the suite stayed green.
        state = self.conn.execute(
            """SELECT session_id, started_at, ended_at, duration_seconds, model, cwd, git_repo,
                      git_branch, message_count, tool_count, input_tokens, output_tokens,
                      cached_input_tokens, is_complete, file_size, sidecar_mtime,
                      last_byte_offset, host
               FROM session_state ORDER BY session_id"""
        ).fetchall()
        return {
            "sessions": session,
            "messages": messages,
            "tool_calls": tool_calls,
            "tool_results": results,
            "stop_markers": markers,
            "session_state": state,
        }


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RECALL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RECALL_CONTEXT_MODE", "off")
    return AppConfig.load()


@pytest.fixture
def harness(tmp_path: Path, config: AppConfig) -> Iterator[Harness]:
    root = tmp_path / "sessions"
    root.mkdir()
    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn, embed_dim=config.embedding.dimensions)
    try:
        yield Harness(config, conn, CodexParser(roots=(root,)), root / "rollout-resume.jsonl")
    finally:
        conn.close()


def _reference(harness: Harness, content: bytes) -> dict[str, list[tuple[object, ...]]]:
    """What a from-scratch reconciliation of ``content`` commits.

    A separate database on the same path keeps session ids and every derived
    identity identical, so the comparison is about normalization and nothing
    else.
    """
    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn, embed_dim=harness.config.embedding.dimensions)
    try:
        reference = Harness(harness.config, conn, harness.parser, harness.path)
        original = harness.path.read_bytes() if harness.path.exists() else None
        harness.path.write_bytes(content)
        assert reference.reconcile() is False
        rows = reference.rows()
        if original is not None:
            harness.path.write_bytes(original)
        return rows
    finally:
        conn.close()


def _seed_resumable_checkpoint(harness: Harness) -> str:
    harness.path.write_bytes(PREFIX)
    assert harness.reconcile() is False
    checkpoint = harness.stored_checkpoint()
    assert checkpoint is not None, "a committed prefix must leave a resume proof"
    return checkpoint


def _replace_with_distinct_identity(path: Path, content: bytes) -> None:
    """Replace an existing file without allowing its inode to be reused."""
    replacement = path.with_name(f".{path.name}.replacement")
    assert not replacement.exists()
    original = path.stat()
    replacement.write_bytes(content)
    candidate = replacement.stat()
    assert (candidate.st_dev, candidate.st_ino) != (original.st_dev, original.st_ino)
    replacement.replace(path)


def test_a_plain_append_resumes_from_the_committed_checkpoint(harness: Harness) -> None:
    _seed_resumable_checkpoint(harness)
    expected = _reference(harness, FULL)

    harness.path.write_bytes(FULL)
    assert harness.reconcile() is True

    assert harness.rows() == expected
    item = harness.item
    assert item.current
    assert item.committed_offset == len(FULL)
    assert item.content_epoch == 0


def test_a_resumed_append_advances_the_checkpoint_to_the_new_tail(harness: Harness) -> None:
    first = _seed_resumable_checkpoint(harness)

    harness.path.write_bytes(FULL)
    assert harness.reconcile() is True

    advanced = harness.stored_checkpoint()
    assert advanced is not None
    assert advanced != first
    # The proof left by a resumed turn must be the one a full parse would have
    # left, or the next append resumes from a weaker boundary than a reparse.
    reference_conn = _native.duckdb_connect(":memory:")
    try:
        ensure_schema(reference_conn, embed_dim=harness.config.embedding.dimensions)
        reference = Harness(harness.config, reference_conn, harness.parser, harness.path)
        assert reference.reconcile() is False
        assert reference.stored_checkpoint() == advanced
    finally:
        reference_conn.close()


Mutation = Callable[[Harness], bytes]


def _legacy_checkpoint(harness: Harness) -> bytes:
    harness.set_checkpoint(None)
    return FULL


def _malformed_checkpoint(harness: Harness) -> bytes:
    harness.set_checkpoint("{not json")
    return FULL


def _unknown_envelope_version(harness: Harness) -> bytes:
    stored = harness.stored_checkpoint()
    assert stored is not None
    envelope = json.loads(stored)
    envelope["version"] = int(envelope["version"]) + 1
    harness.set_checkpoint(json.dumps(envelope))
    return FULL


def _parser_revision_mismatch(harness: Harness) -> bytes:
    stored = harness.stored_checkpoint()
    assert stored is not None
    envelope = json.loads(stored)
    envelope["parser_revision"] = "0" * 64
    harness.set_checkpoint(json.dumps(envelope))
    return FULL


def _unsupported_adapter_state(harness: Harness) -> bytes:
    """State this build's adapter cannot read, in an otherwise sound envelope.

    REQ-INDEX-025 names unsupported adapter state as its own invalidation
    condition, and it is the one that does not look like damage: the offset and
    digest still describe the acknowledged prefix, so the envelope passes every
    catalog check and only the adapter can refuse it. A downgrade meets this,
    and it must reparse rather than fail the source.
    """
    stored = harness.stored_checkpoint()
    assert stored is not None
    envelope = json.loads(stored)
    assert envelope["adapter_state"], "the seeded boundary must carry adapter state"
    envelope["adapter_state"] = dict(envelope["adapter_state"]) | {"pending_turn_depth": 3}
    harness.set_checkpoint(json.dumps(envelope))
    return FULL


def _checkpoint_from_an_older_generation(harness: Harness) -> bytes:
    """A checkpoint whose offset no longer matches the acknowledged prefix.

    This is what a worker that prepared against an earlier generation would
    leave behind; the envelope is well formed and the revision matches, but it
    does not describe the bytes the catalog says are committed.
    """
    stored = harness.stored_checkpoint()
    assert stored is not None
    envelope = json.loads(stored)
    envelope["offset"] = int(envelope["offset"]) - 1
    harness.set_checkpoint(json.dumps(envelope))
    return FULL


def _same_size_rewrite(harness: Harness) -> bytes:
    rewritten = PREFIX.replace(b"Working on it.", b"Working on it!")
    assert len(rewritten) == len(PREFIX)
    return rewritten


def _shrink_below_the_committed_offset(harness: Harness) -> bytes:
    """Truncation back past every committed message.

    The reference row set for this one is empty of messages and markers, so it
    also pins that a full-parse fallback clears the stop markers the previous
    tail left behind rather than stranding them on indices that no longer
    exist.
    """
    return HEAD


def _replaced_file(harness: Harness) -> bytes:
    harness.path.unlink()
    return (
        HEAD
        + _event({"type": "task_started"}, at="2026-02-01T10:00:01Z")
        + _event(
            {"type": "user_message", "message": "different session"}, at="2026-02-01T10:00:02Z"
        )
        + _event(
            {"type": "agent_message", "message": "Different answer."}, at="2026-02-01T10:00:03Z"
        )
        + _event({"type": "task_complete"}, at="2026-02-01T10:00:04Z")
    )


FALLBACKS = (
    pytest.param(_legacy_checkpoint, id="legacy-null-checkpoint"),
    pytest.param(_malformed_checkpoint, id="malformed-checkpoint"),
    pytest.param(_unknown_envelope_version, id="unknown-envelope-version"),
    pytest.param(_parser_revision_mismatch, id="parser-revision-mismatch"),
    pytest.param(_unsupported_adapter_state, id="unsupported-adapter-state"),
    pytest.param(_checkpoint_from_an_older_generation, id="stale-generation"),
    pytest.param(_same_size_rewrite, id="same-size-rewrite"),
    pytest.param(_shrink_below_the_committed_offset, id="shrink"),
    pytest.param(_replaced_file, id="replacement"),
)


@pytest.mark.parametrize("mutate", FALLBACKS)
def test_an_invalid_checkpoint_falls_back_to_the_full_reference_parse(
    harness: Harness, mutate: Mutation
) -> None:
    _seed_resumable_checkpoint(harness)
    content = mutate(harness)
    expected = _reference(harness, content)

    harness.path.write_bytes(content)
    assert harness.reconcile() is False

    assert harness.rows() == expected


@pytest.mark.parametrize("mutate", FALLBACKS)
def test_a_fallback_leaves_a_checkpoint_the_next_append_can_use(
    harness: Harness, mutate: Mutation
) -> None:
    """A fallback is not a downgrade: the reference parse re-proves the tail."""
    _seed_resumable_checkpoint(harness)
    content = mutate(harness)

    harness.path.write_bytes(content)
    assert harness.reconcile() is False

    checkpoint = harness.stored_checkpoint()
    assert checkpoint is not None
    envelope = json.loads(checkpoint)
    item = harness.item
    assert item.current
    assert envelope["offset"] == item.committed_offset
    assert envelope["prefix_sha256"] == item.committed_prefix_sha256


def test_a_rewrite_is_never_mistaken_for_an_append(harness: Harness) -> None:
    """Growth alone must not authorize a suffix.

    A prefix edit plus an append is the failure that silently corrupts a
    session: the bytes past the old offset really are new, so only the prefix
    digest can tell the two apart. The writer finds the edit when it rereads
    the source, publishes nothing, and leaves the source owed a full parse.
    """
    _seed_resumable_checkpoint(harness)
    before = harness.rows()
    rewritten = PREFIX.replace(b"list the repo", b"list the tree") + APPEND
    assert len(rewritten) > len(PREFIX)
    expected = _reference(harness, rewritten)

    harness.path.write_bytes(rewritten)
    assert harness.reconcile() is True
    assert harness.rows() == before
    assert harness.item.last_error is None
    assert [owed.source_path for owed in harness.catalog.pending()] == [harness.key_path]

    assert harness.drain() is False
    assert harness.rows() == expected
    item = harness.item
    assert item.current
    # A semantic rewrite bumps the epoch; an append must not.
    assert item.content_epoch == 1
    # The full parse leaves a proof the next append can use.
    checkpoint = harness.stored_checkpoint()
    assert checkpoint is not None
    envelope = json.loads(checkpoint)
    assert envelope["offset"] == item.committed_offset
    assert envelope["prefix_sha256"] == item.committed_prefix_sha256


def test_a_replacement_with_an_identical_prefix_falls_back(harness: Harness) -> None:
    """A new file identity is a replacement even when its bytes begin alike."""
    _seed_resumable_checkpoint(harness)
    assert harness.item.signature is not None
    committed_identity = (harness.item.signature.dev, harness.item.signature.inode)
    expected = _reference(harness, FULL)

    _replace_with_distinct_identity(harness.path, FULL)
    current = harness.path.stat()
    assert (current.st_dev, current.st_ino) != committed_identity

    assert harness.reconcile() is False
    assert harness.rows() == expected


TORN = FULL + b'{"type": "event_msg"'
AFTER_TORN = FULL + _event({"type": "task_started"}, at="2026-02-01T09:00:09Z")


def test_a_replacement_between_the_catalog_check_and_the_parse_falls_back(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parser-handle identity closes the window after the catalog check."""
    _seed_resumable_checkpoint(harness)
    assert harness.item.signature is not None
    committed_identity = (harness.item.signature.dev, harness.item.signature.inode)
    expected = _reference(harness, FULL)
    harness.path.write_bytes(FULL)

    import recall.services.coordinator as coordinator

    resume_checkpoint = coordinator._resume_checkpoint

    def check_then_replace(*args: Any) -> NormalizationCheckpoint | None:
        checkpoint = resume_checkpoint(*args)
        _replace_with_distinct_identity(harness.path, FULL)
        current = harness.path.stat()
        assert (current.st_dev, current.st_ino) != committed_identity
        return checkpoint

    monkeypatch.setattr(coordinator, "_resume_checkpoint", check_then_replace)

    assert harness.reconcile() is False
    assert harness.rows() == expected


def test_a_torn_tail_resumes_and_is_completed_by_the_next_append(harness: Harness) -> None:
    """A half-written line is the steady state, not damage.

    The suffix stops at the same complete boundary a full parse of the torn
    bytes stops at, so it commits that parse's rows without rereading the
    history before it. The source stays pending until the line is finished,
    and the append that finishes it resumes from the boundary the torn turn
    left.
    """
    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(FULL)
    assert harness.reconcile() is True

    expected_torn = _reference(harness, TORN)
    harness.path.write_bytes(TORN)
    assert harness.reconcile() is True
    assert harness.rows() == expected_torn
    torn_checkpoint = harness.stored_checkpoint()
    assert torn_checkpoint is not None
    assert json.loads(torn_checkpoint)["offset"] == harness.item.committed_offset == len(FULL)
    assert not harness.item.current

    expected = _reference(harness, AFTER_TORN)
    harness.path.write_bytes(AFTER_TORN)
    assert harness.reconcile() is True

    assert harness.rows() == expected
    assert harness.item.current


def test_a_full_torn_commit_reads_the_capture_and_the_history_once(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clearing a capture is one digest and one history comparison per commit.

    A full parse of a session that already has history must reread the stored
    rows to prove a torn tail drops nothing, and that comparison also names a
    semantic rewrite. Each is a pass over the whole history inside the writer,
    so repeating either lengthens the turn by a session's worth of reads.
    """
    import recall.services.indexer as indexer

    _seed_resumable_checkpoint(harness)
    harness.set_checkpoint(None)
    expected = _reference(harness, TORN)
    calls = {"capture": 0, "history": 0}
    prove_capture = indexer._prove_capture
    compare_indexed_history = indexer._compare_indexed_history

    def count_capture(path: Path, result: ParseResult) -> ParseResult:
        calls["capture"] += 1
        return prove_capture(path, result)

    def count_history(
        conn: duckdb.DuckDBPyConnection,
        session: Session,
        *,
        snapshot: indexer.SessionWriteSnapshot | None = None,
    ) -> indexer.IndexedHistory:
        calls["history"] += 1
        return compare_indexed_history(conn, session, snapshot=snapshot)

    monkeypatch.setattr(indexer, "_prove_capture", count_capture)
    monkeypatch.setattr(indexer, "_compare_indexed_history", count_history)

    harness.path.write_bytes(TORN)
    assert harness.reconcile() is False

    assert harness.rows() == expected
    assert calls == {"capture": 1, "history": 1}


def test_a_malformed_tail_leaves_no_proof_past_the_committed_offset(harness: Harness) -> None:
    """Damage is still unresumable, and it never moves the stored proof.

    A stored checkpoint beside a committed offset it does not describe is the
    condition REQ-INDEX-025 forbids outright, so whether the turn defers or
    acknowledges, the two must still agree -- and the committed history the
    prefix left must be untouched.
    """
    _seed_resumable_checkpoint(harness)
    before = harness.rows()

    harness.path.write_bytes(FULL + b"{not json}\n")
    harness.reconcile()

    stored = harness.stored_checkpoint()
    assert stored is None or json.loads(stored)["offset"] == harness.item.committed_offset
    assert harness.rows() == before


def test_a_missing_source_leaves_the_prior_checkpoint_and_history_intact(
    harness: Harness, tmp_path: Path
) -> None:
    """A vanished file is not a truncation; nothing about the row may move."""
    _seed_resumable_checkpoint(harness)
    before_rows = harness.rows()
    before_checkpoint = harness.stored_checkpoint()

    backup = tmp_path / "backup.jsonl"
    item = harness.item
    shutil.move(str(harness.path), backup)
    prepared = prepare_raw_sources((item,), {harness.parser.source.value: harness.parser})
    commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)

    assert harness.rows() == before_rows
    assert harness.stored_checkpoint() == before_checkpoint


# --- Committed-row equivalence for every adapter (REQ-INDEX-026) -------------
#
# The fallback matrix above is Codex-only on purpose: it exercises catalog and
# coordinator decisions, which are adapter-independent.  What is *not* adapter
# independent is what an adapter's suffix says about the session row, so the
# append path below runs the whole observe/prepare/commit turn for every
# supported adapter and compares the committed rows against a from-scratch
# reconciliation of the same bytes.


def _case_bytes(case: AdapterCase, count: int) -> bytes:
    """Exactly what ``AdapterCase.write`` lays down for ``count`` records."""
    return "".join(f"{record}\n" for record in case.records[:count]).encode("utf-8")


def _adapter_harness(case: AdapterCase, config: AppConfig, root: Path, count: int) -> Harness:
    path = case.write(root, count)
    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn, embed_dim=config.embedding.dimensions)
    return Harness(config, conn, case.parser(root), path)


ADAPTER_CASES = [pytest.param(case, id=case.name) for case in CASES]


@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_a_resumed_append_commits_the_rows_a_full_parse_commits(
    case: AdapterCase, config: AppConfig, tmp_path: Path
) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    harness = _adapter_harness(case, config, root, case.closed_split)
    try:
        assert harness.reconcile() is False
        assert harness.stored_checkpoint() is not None, "a closed boundary must leave a proof"
        full = _case_bytes(case, len(case.records))
        expected = _reference(harness, full)

        harness.path.write_bytes(full)
        assert harness.reconcile() is True

        assert harness.rows() == expected
        assert harness.item.current
        assert harness.item.committed_offset == len(full)
    finally:
        harness.conn.close()


class _CountedReads:
    """A source stream that adds every byte read from it to `total`."""

    def __init__(self, stream: BinaryIO, total: list[int]) -> None:
        self._stream = stream
        self._total = total

    def __enter__(self) -> _CountedReads:
        self._stream.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stream.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def _count(self, data: bytes) -> bytes:
        self._total[0] += len(data)
        return data

    def read(self, size: int = -1) -> bytes:
        return self._count(self._stream.read(size))

    def readline(self, size: int = -1) -> bytes:
        return self._count(self._stream.readline(size))


@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_an_append_reads_the_stored_prefix_once(
    case: AdapterCase, config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer's reread is the only pass over bytes that were already committed.

    Transcripts grow to hundreds of megabytes a few lines at a time, so every
    further pass multiplies what an append costs. The new bytes are read twice:
    parsed, then proven still there.
    """
    from recall.core import source_io

    root = tmp_path / "roots"
    root.mkdir()
    harness = _adapter_harness(case, config, root, case.closed_split)
    try:
        assert harness.reconcile() is False
        prefix = _case_bytes(case, case.closed_split)
        full = _case_bytes(case, len(case.records))
        harness.path.write_bytes(full)

        total = [0]
        source = harness.path.stat()
        fdopen = source_io.os.fdopen

        def counted(descriptor: int, *args: Any, **options: Any) -> Any:
            stream = fdopen(descriptor, *args, **options)
            opened = source_io.os.fstat(descriptor)
            if (opened.st_dev, opened.st_ino) != (source.st_dev, source.st_ino):
                return stream
            return _CountedReads(cast(BinaryIO, stream), total)

        with monkeypatch.context() as patched:
            patched.setattr(source_io.os, "fdopen", counted)
            assert harness.reconcile() is True
        assert harness.item.current
        assert total == [len(prefix) + 2 * (len(full) - len(prefix))]
    finally:
        harness.conn.close()


@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_a_suffix_after_a_rewritten_prefix_is_never_published(
    case: AdapterCase, config: AppConfig, tmp_path: Path
) -> None:
    """Every adapter's suffix parses cleanly here, so only the reread can refuse it."""
    root = tmp_path / "roots"
    root.mkdir()
    harness = _adapter_harness(case, config, root, case.closed_split)
    try:
        # The rewrite keeps every offset, and trailing blanks change no row.
        first, rest = _case_bytes(case, case.closed_split).split(b"\n", 1)
        appended = _case_bytes(case, len(case.records))[len(first) + 1 + len(rest) :]
        harness.path.write_bytes(first + b" \n" + rest)
        harness.reconcile()
        assert harness.stored_checkpoint() is not None, "a closed boundary must leave a proof"
        before = harness.rows()
        rewritten = first + b"\t\n" + rest + appended
        expected = _reference(harness, rewritten)

        harness.path.write_bytes(rewritten)
        assert harness.reconcile() is True
        assert harness.rows() == before
        assert harness.drain() is False
        assert harness.rows() == expected
        assert harness.item.current
    finally:
        harness.conn.close()


@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_a_resumed_torn_append_commits_the_rows_a_full_parse_commits(
    case: AdapterCase, config: AppConfig, tmp_path: Path
) -> None:
    """Every adapter's suffix ends at the boundary a full parse of torn bytes reaches."""
    root = tmp_path / "roots"
    root.mkdir()
    harness = _adapter_harness(case, config, root, case.closed_split)
    try:
        assert harness.reconcile() is False
        assert harness.stored_checkpoint() is not None, "a closed boundary must leave a proof"
        full = _case_bytes(case, len(case.records))
        torn = full + b'{"type": "half-written'
        expected_torn = _reference(harness, torn)

        harness.path.write_bytes(torn)
        assert harness.reconcile() is True
        assert harness.rows() == expected_torn
        assert harness.item.committed_offset == len(full)
        assert not harness.item.current

        expected = _reference(harness, full)
        harness.path.write_bytes(full)
        harness.reconcile()
        assert harness.rows() == expected
        assert harness.item.current
    finally:
        harness.conn.close()


# --- First-wins session metadata across a resume boundary (REQ-INDEX-026) ----
#
# Claude Code and Kimi Code take the *first* value they see for the session's
# model (and, for Claude Code, cwd / git_repo / git_branch).  A suffix sees a
# different "first" than the whole file does, and the incremental merge is
# ``COALESCE(?, stored)``, so a suffix that carries any value overwrites the
# committed one.  Both transcripts below change every such field after the
# checkpoint, which is what `/model` and `git checkout` do mid-session.


def _claude_line(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload) + "\n").encode("utf-8")


CLAUDE_PREFIX = _claude_line(
    {
        "type": "user",
        "uuid": "u1",
        "timestamp": "2026-01-16T04:00:00Z",
        "cwd": "/repo",
        "sessionId": "cc-metadata",
        "gitBranch": "main",
        "git_root": "/repo",
        "message": {"role": "user", "content": [{"type": "text", "text": "run the tests"}]},
    }
) + _claude_line(
    {
        "type": "assistant",
        "uuid": "a1",
        "parentUuid": "u1",
        "timestamp": "2026-01-16T04:01:00Z",
        "cwd": "/repo",
        "gitBranch": "main",
        "git_root": "/repo",
        "message": {
            "role": "assistant",
            "model": "claude-opus-4",
            "content": [{"type": "text", "text": "All green."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 10},
        },
    }
)

# `/model` plus `git checkout` after the checkpoint: every first-wins field
# carries a different value here than the committed prefix already holds.
CLAUDE_APPEND = _claude_line(
    {
        "type": "user",
        "uuid": "u2",
        "parentUuid": "a1",
        "timestamp": "2026-01-16T04:02:00Z",
        "cwd": "/worktree",
        "sessionId": "cc-metadata",
        "gitBranch": "feature",
        "git_root": "/worktree",
        "message": {"role": "user", "content": [{"type": "text", "text": "now lint"}]},
    }
) + _claude_line(
    {
        "type": "assistant",
        "uuid": "a2",
        "parentUuid": "u2",
        "timestamp": "2026-01-16T04:03:00Z",
        "cwd": "/worktree",
        "gitBranch": "feature",
        "git_root": "/worktree",
        "message": {
            "role": "assistant",
            "model": "claude-sonnet-4",
            "content": [{"type": "text", "text": "Lint is clean."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 10},
        },
    }
)


def _kimi_line(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload) + "\n").encode("utf-8")


def _kimi_turn(step: int, *, model: str, text: str, at: int) -> bytes:
    """One closed Kimi step, preceded by the model binding that turn used."""
    return (
        _kimi_line({"type": "llm.request", "modelAlias": model, "time": at})
        + _kimi_line(
            {
                "type": "context.append_message",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": text}],
                    "toolCalls": [],
                    "origin": {"kind": "user"},
                },
                "time": at + 10,
            }
        )
        + _kimi_line(
            {
                "type": "context.append_loop_event",
                "event": {
                    "type": "step.begin",
                    "uuid": f"step-{step}",
                    "turnId": "0",
                    "step": step,
                },
                "time": at + 20,
            }
        )
        + _kimi_line(
            {
                "type": "context.append_loop_event",
                "event": {
                    "type": "content.part",
                    "uuid": f"part-{step}",
                    "turnId": "0",
                    "step": step,
                    "stepUuid": f"step-{step}",
                    "part": {"type": "text", "text": f"Answering {text}"},
                },
                "time": at + 30,
            }
        )
        + _kimi_line(
            {
                "type": "context.append_loop_event",
                "event": {
                    "type": "step.end",
                    "uuid": f"step-{step}",
                    "turnId": "0",
                    "step": step,
                    "finishReason": "stop",
                },
                "time": at + 40,
            }
        )
    )


KIMI_PREFIX = _kimi_turn(1, model="kimi-code/k3", text="list the files", at=1784300000000)
KIMI_APPEND = _kimi_turn(2, model="kimi-code/k4", text="now lint", at=1784300001000)

FIRST_WINS_METADATA = (
    pytest.param(
        "claude-code",
        "projects/repo/session.jsonl",
        CLAUDE_PREFIX,
        CLAUDE_APPEND,
        id="claude-code",
    ),
    pytest.param(
        "kimi-code",
        "workdir-key/sess-1/agents/main/wire.jsonl",
        KIMI_PREFIX,
        KIMI_APPEND,
        id="kimi-code",
    ),
)


def _first_wins_harness(source: str, relative_path: str, config: AppConfig, root: Path) -> Harness:
    """A harness under template context, which reads the session's own location.

    Template context renders `[<repo> <branch>] ` from the session metadata, so
    it is the cheapest surface on which a suffix that has forgotten the
    session's repo and branch shows up in committed rows.
    """
    from recall.parsers.claude_code import ClaudeCodeParser
    from recall.parsers.kimi_code import KimiCodeParser

    parser = {"claude-code": ClaudeCodeParser, "kimi-code": KimiCodeParser}[source](roots=(root,))
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn, embed_dim=config.embedding.dimensions)
    templated = replace(
        config,
        embedding=replace(
            config.embedding, context=replace(config.embedding.context, mode="template")
        ),
    )
    return Harness(templated, conn, parser, path)


@pytest.mark.parametrize(("source", "relative_path", "prefix", "append"), FIRST_WINS_METADATA)
def test_a_resumed_append_keeps_the_first_wins_metadata_a_full_parse_keeps(
    source: str,
    relative_path: str,
    prefix: bytes,
    append: bytes,
    config: AppConfig,
    tmp_path: Path,
) -> None:
    """A suffix must not re-elect the session's model, cwd, repo or branch.

    The stored value has to be the *file's* first, not the suffix's first, or
    the committed row depends on where the daemon happened to checkpoint.
    """
    root = tmp_path / "roots"
    root.mkdir()
    harness = _first_wins_harness(source, relative_path, config, root)
    try:
        harness.path.write_bytes(prefix)
        assert harness.reconcile() is False
        assert harness.stored_checkpoint() is not None

        full = prefix + append
        expected = _reference(harness, full)

        harness.path.write_bytes(full)
        assert harness.reconcile() is True

        assert harness.rows()["session_state"] == expected["session_state"]
        assert harness.rows() == expected
    finally:
        harness.conn.close()


# --- Durable explicit-reparse intent (REQ-INDEX-025) ------------------------


def test_an_explicit_reparse_clears_the_proof_without_moving_the_prefix(
    harness: Harness,
) -> None:
    """The reparse statement may clear the proof, never create or advance one.

    `desired_generation + 1` is all an explicit reparse leaves behind, so the
    committed offset and digest must survive it untouched -- a later turn still
    needs them to tell an append from a rewrite.
    """
    _seed_resumable_checkpoint(harness)
    before = harness.item

    harness.catalog.force_reconcile(harness.source, harness.key_path)

    after = harness.item
    assert harness.stored_checkpoint() is None
    assert after.committed_offset == before.committed_offset
    assert after.committed_prefix_sha256 == before.committed_prefix_sha256
    assert after.desired_generation == before.desired_generation + 1


def test_an_explicit_reparse_outlives_the_request_that_recorded_it(harness: Harness) -> None:
    """A drain turn carrying no request object must still rebuild the history.

    `--full --since 30d` hands its backlog to the shared drain, which pops the
    in-memory request before the source is served, and a daemon restart loses
    the whole dict. Only the catalog can carry the intent across either, and a
    source that also grew raises exactly the desired generation an ordinary
    append raises.
    """
    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(FULL)
    expected = _reference(harness, FULL)
    harness.catalog.force_reconcile(harness.source, harness.key_path)

    assert harness.drain() is False

    assert harness.rows() == expected
    assert harness.item.current
    assert harness.item.committed_offset == len(FULL)


def test_an_inflight_append_cannot_restore_a_proof_a_reparse_revoked(harness: Harness) -> None:
    """A suffix prepared before `--full` cannot erase the durable reparse intent."""
    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(FULL)
    item = observe_path(
        harness.parser, capture_path(harness.parser, harness.path), conn=harness.conn
    )
    prepared = prepare_raw_sources((item,), {harness.source: harness.parser})
    assert prepared[0].result is not None and not prepared[0].result.is_full_parse

    harness.catalog.force_reconcile(harness.source, harness.key_path)
    assert harness.stored_checkpoint() is None
    commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)
    assert harness.stored_checkpoint() is None
    assert not harness.item.current

    final = FULL + _event(
        {"type": "agent_message", "message": "A later append."}, at="2026-02-01T09:00:09Z"
    )
    expected = _reference(harness, final)
    harness.path.write_bytes(final)

    assert harness.drain() is False
    assert harness.rows() == expected
    assert harness.item.current


def test_an_append_with_no_reparse_request_still_resumes(harness: Harness) -> None:
    """The durable clear is scoped to the reparse, not to every pending source."""
    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(FULL)

    assert harness.drain() is True


# --- A suffix with nothing to append to (REQ-INDEX-025) ---------------------


def _purge_session_rows(harness: Harness) -> None:
    """Lose the session while the catalog keeps its row and its proof.

    A restored backup, a partial repair or a manual purge leaves exactly this:
    `source_files` still says the prefix is committed and still carries a valid
    checkpoint, but nothing holds the rows that checkpoint describes.
    """
    for table in (
        "message_state",
        "tool_results",
        "tool_calls",
        "session_stop_markers",
        "messages",
        "session_state",
        "sessions",
    ):
        harness.conn.execute(f"DELETE FROM {table}")


def test_a_resume_onto_a_lost_session_rebuilds_it(harness: Harness) -> None:
    """Losing the session must cost a reparse, not the prefix.

    Before raw reconciliation could resume, this condition healed itself: the
    full parse found no rows and inserted the whole session. A checkpoint must
    not take that away -- the append would land the suffix under a session that
    does not exist and acknowledge the offset, so no later pass ever rebuilds
    the missing history.
    """
    _seed_resumable_checkpoint(harness)
    _purge_session_rows(harness)
    expected = _reference(harness, FULL)

    harness.path.write_bytes(FULL)
    harness.reconcile()

    # The committed rows are the contract: a suffix appended onto nothing would
    # hold only the tail, with the prefix unreachable behind the new offset.
    assert harness.rows() == expected
    assert harness.item.current
    assert harness.item.committed_offset == len(FULL)


def test_the_incremental_write_refuses_a_session_it_cannot_find(harness: Harness) -> None:
    """Defence in depth for every caller of the append path.

    The merge is `UPDATE session_state ... WHERE session_id = ?`. A zero-row
    match is not an append: it means the row the suffix belongs to is gone, so
    the turn has to fail and leave the catalog unacknowledged rather than
    insert messages under a parent that is not there.
    """
    from recall.core.models import NormalizationCheckpoint
    from recall.services.indexer import _incremental_write_session

    stored = _seed_resumable_checkpoint(harness)
    checkpoint = NormalizationCheckpoint.decode(stored)
    assert checkpoint is not None
    harness.path.write_bytes(FULL)
    suffix = harness.parser.parse(
        harness.path,
        offset=checkpoint.offset,
        message_idx_base=checkpoint.message_idx_base,
        orphan_tool_call_idx_base=checkpoint.orphan_tool_call_idx_base,
        resume_state=checkpoint.adapter_state,
    )
    assert suffix.session.messages, "the suffix must carry rows the write could strand"
    harness.conn.execute("DELETE FROM session_state")
    before = harness.conn.execute("SELECT COUNT(*) FROM messages").fetchone()

    with pytest.raises(RuntimeError, match="session"):
        _incremental_write_session(
            harness.conn,
            suffix.session,
            last_byte_offset=suffix.next_byte_offset,
            tail_facts=suffix.tail_facts,
            capture=suffix,
            turn=without_keyword_index(),
        )

    assert harness.conn.execute("SELECT COUNT(*) FROM messages").fetchone() == before


# --- Races between preparation and the writer (REQ-INDEX-025) ----------------
#
# Preparation runs outside the writer, so everything it proved can change
# before the commit turn starts. The commit itself must notice, refuse to
# publish, keep the committed history, and leave the source retryable.


def _prepare(harness: Harness) -> tuple[PreparedRawSource, ...]:
    item = observe_path(
        harness.parser, capture_path(harness.parser, harness.path), conn=harness.conn
    )
    return prepare_raw_sources((item,), {harness.source: harness.parser})


@pytest.mark.parametrize(
    ("appended", "rewrite"),
    [
        (APPEND, (b"README", b"REDACT")),
        (APPEND + b'{"type": "event_msg"', (b'event_msg"', b'event_msX"')),
    ],
    ids=["clean", "torn"],
)
def test_a_capture_rewritten_before_its_commit_is_refused(
    harness: Harness, appended: bytes, rewrite: tuple[bytes, bytes]
) -> None:
    _seed_resumable_checkpoint(harness)
    before = harness.rows()
    harness.path.write_bytes(PREFIX + appended)
    prepared = _prepare(harness)
    assert prepared[0].result is not None and not prepared[0].result.is_full_parse

    # Same size, different bytes inside the captured suffix: only rereading the
    # captured bytes at commit time can tell.
    head, found, tail = appended.rpartition(rewrite[0])
    assert found
    rewritten = PREFIX + head + rewrite[1] + tail
    assert len(rewritten) == len(PREFIX + appended)
    harness.path.write_bytes(rewritten)
    commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)

    assert harness.rows() == before
    assert harness.item.last_error is not None
    assert "source changed" in harness.item.last_error

    expected = _reference(harness, rewritten)
    harness.reconcile()
    assert harness.rows() == expected


def _rewrite_in_place(path: Path) -> None:
    path.write_bytes(FULL.replace(b"list the repo", b"show the tree"))


def _rewrite_and_grow(path: Path) -> None:
    path.write_bytes(AFTER_TORN.replace(b"list the repo", b"show the tree"))


def _truncate(path: Path) -> None:
    path.write_bytes(HEAD)


def _replace(path: Path) -> None:
    _replace_with_distinct_identity(path, AFTER_TORN.replace(b"README", b"LICENSE"))


def _grow(path: Path) -> None:
    path.write_bytes(AFTER_TORN)


@pytest.mark.parametrize("moment", ["preparation", "parse", "commit", "reread", "write"])
@pytest.mark.parametrize(
    "change", [_rewrite_in_place, _rewrite_and_grow, _truncate, _replace, _grow]
)
def test_a_source_changed_at_any_moment_of_a_turn_ends_as_a_from_scratch_index(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], None],
    moment: str,
) -> None:
    """The change lands just before `moment` of the turn that commits an append."""
    from recall.services import coordinator, indexer

    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(FULL)
    whole = [harness.rows(), _reference(harness, FULL)]
    landed: list[bytes] = []

    def land() -> None:
        if not landed:
            change(harness.path)
            landed.append(harness.path.read_bytes())

    resume_checkpoint = coordinator._resume_checkpoint
    prove_capture = indexer._prove_capture

    def check_then_land(*args: Any) -> NormalizationCheckpoint | None:
        checkpoint = resume_checkpoint(*args)
        land()
        return checkpoint

    def land_around_the_reread(path: Path, result: ParseResult) -> ParseResult:
        if moment == "reread":
            land()
        proven = prove_capture(path, result)
        land()
        return proven

    with monkeypatch.context() as patched:
        if moment == "preparation":
            land()
        if moment == "parse":
            patched.setattr(coordinator, "_resume_checkpoint", check_then_land)
        prepared = _prepare(harness)
        if moment == "commit":
            land()
        patched.setattr(indexer, "_prove_capture", land_around_the_reread)
        commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)
    assert landed, "the change must land inside the turn"

    whole.append(_reference(harness, landed[0]))
    assert harness.rows() in whole, "a turn published rows no single version of the source holds"
    # One turn observes the change, one may refuse a suffix, one parses in full.
    for _ in range(3):
        harness.reconcile()
    assert harness.item.current
    assert harness.rows() == whole[-1]


def test_a_parser_error_is_believed_only_while_the_stored_prefix_is_intact(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rewrite can hand the adapter anything, and must not strand the source on its error."""
    _seed_resumable_checkpoint(harness)
    parse = CodexParser.parse

    def fail_on_a_suffix(
        self: CodexParser, path: Path, *, offset: int = 0, **options: Any
    ) -> ParseResult:
        if offset:
            raise ValueError("unreadable suffix")
        return parse(self, path, offset=offset, **options)

    monkeypatch.setattr(CodexParser, "parse", fail_on_a_suffix)
    harness.path.write_bytes(FULL)
    assert _prepare(harness)[0].error == "unreadable suffix"

    _rewrite_in_place(harness.path)
    expected = _reference(harness, harness.path.read_bytes())
    assert harness.reconcile() is False
    assert harness.rows() == expected
    assert harness.item.current


def test_a_generation_committed_before_a_stale_capture_is_refused(harness: Harness) -> None:
    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(FULL)
    stale = _prepare(harness)
    fresh = _prepare(harness)
    commit_prepared_raw_sources(fresh, harness.config, conn=harness.conn)
    committed = harness.rows()

    commit_prepared_raw_sources(stale, harness.config, conn=harness.conn)

    assert harness.rows() == committed == _reference(harness, FULL)


def test_a_torn_resume_onto_a_lost_session_rebuilds_it(harness: Harness) -> None:
    """A reset database loses the rows a torn suffix would append to."""
    _seed_resumable_checkpoint(harness)
    _purge_session_rows(harness)
    expected = _reference(harness, TORN)

    harness.path.write_bytes(TORN)
    harness.reconcile()

    assert harness.rows() == expected
    assert harness.item.committed_offset == len(FULL)


@pytest.mark.parametrize("change", ["rewrite", "truncate"])
def test_a_source_changed_during_the_history_comparison_is_refused(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """The capture is reread after the comparison, immediately before the write."""
    import recall.services.indexer as indexer

    _seed_resumable_checkpoint(harness)
    harness.set_checkpoint(None)
    before = harness.rows()
    changed = (
        FULL.replace(b"README", b"REDACT")
        if change == "rewrite"
        else FULL[: FULL.rindex(b"\n", 0, len(FULL) - 1) + 1]
    )
    assert changed != FULL
    compare_indexed_history = indexer._compare_indexed_history

    def change_source_while_comparing(
        conn: duckdb.DuckDBPyConnection,
        session: Session,
        *,
        snapshot: indexer.SessionWriteSnapshot | None = None,
    ) -> indexer.IndexedHistory:
        preserved = compare_indexed_history(conn, session, snapshot=snapshot)
        harness.path.write_bytes(changed)
        return preserved

    harness.path.write_bytes(FULL)
    prepared = _prepare(harness)
    assert prepared[0].result is not None and prepared[0].result.is_full_parse
    monkeypatch.setattr(indexer, "_compare_indexed_history", change_source_while_comparing)
    commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)
    monkeypatch.undo()

    assert harness.rows() == before
    assert harness.item.last_error is not None
    assert "source changed" in harness.item.last_error

    expected = _reference(harness, changed)
    harness.reconcile()
    assert harness.rows() == expected
    assert harness.item.current


# --- Torn-tail differential, every adapter (REQ-INDEX-025, REQ-INDEX-026) -----
#
# A resumed suffix whose only diagnostic is an unterminated tail is published.
# That is only sound if it commits exactly what a from-scratch full parse of
# the same bytes commits, at every place a writer can be interrupted.


@dataclass(frozen=True)
class _Reconciled:
    rows: dict[str, list[tuple[object, ...]]]
    checkpoint: dict[str, object] | None
    committed_offset: int
    committed_prefix_sha256: str | None
    current: bool
    usage_scope: tuple[object, ...] | None
    response_cells: tuple[tuple[object, ...], ...]


def _reconciled(harness: Harness) -> _Reconciled:
    stored = harness.stored_checkpoint()
    checkpoint = None if stored is None else json.loads(stored)
    usage_scope: tuple[object, ...] | None = None
    response_cells: tuple[tuple[object, ...], ...] = ()
    if checkpoint is not None:
        # File identity and the usage incarnation are local to each rebuild.
        checkpoint.pop("source_dev", None)
        checkpoint.pop("source_inode", None)
        usage = checkpoint["adapter_state"].get("usage_scope")
        if usage is not None:
            token = usage.pop("token")
            scope = harness.conn.execute(
                "SELECT session_id, format_revision, committed_offset, prefix_sha256 "
                "FROM claude_usage_scopes WHERE scope_token = ?",
                [token],
            ).fetchall()
            assert len(scope) == 1
            assert scope[0][1:] == (
                usage["format"],
                checkpoint["offset"],
                checkpoint["prefix_sha256"],
            )
            assert harness.conn.execute(
                "SELECT session_id FROM source_files WHERE source_key = ?",
                [source_key(harness.source, harness.key_path)],
            ).fetchone() == (scope[0][0],)
            usage_scope = scope[0]
            # Strip the exact scope framing, keeping the complete response ID.
            response_cells = tuple(
                harness.conn.execute(
                    "SELECT substr(response_key, ?), input_tokens, cache_creation_input_tokens, "
                    "cache_read_input_tokens, output_tokens FROM claude_response_usage "
                    "WHERE scope_token = ? ORDER BY response_key",
                    [len(f"{len(token)}:{token}") + 1, token],
                ).fetchall()
            )
    item = harness.item
    return _Reconciled(
        harness.rows(),
        checkpoint,
        item.committed_offset,
        item.committed_prefix_sha256,
        item.current,
        usage_scope,
        response_cells,
    )


def _reference_reconciled(harness: Harness, content: bytes) -> _Reconciled:
    conn = _native.duckdb_connect(":memory:")
    ensure_schema(conn, embed_dim=harness.config.embedding.dimensions)
    try:
        reference = Harness(harness.config, conn, harness.parser, harness.path)
        original = harness.path.read_bytes()
        harness.path.write_bytes(content)
        assert reference.reconcile() is False
        state = _reconciled(reference)
        harness.path.write_bytes(original)
        return state
    finally:
        conn.close()


def _with_multibyte_text(record: str) -> bytes:
    """The same record with a non-ASCII value in a key no adapter reads."""
    decoded = json.loads(record)
    decoded["recall_unread_note"] = "naïve café"
    return (json.dumps(decoded, ensure_ascii=False) + "\n").encode("utf-8")


def _cut(line: bytes, point: str) -> bytes:
    if point == "after_newline":
        return b""
    if point == "one_byte":
        return line[:1]
    if point == "mid_json":
        return line[: len(line) // 2]
    if point == "mid_utf8":
        first_multibyte = next(i for i, byte in enumerate(line) if byte >= 0x80)
        return line[: first_multibyte + 1]
    assert point == "before_newline"
    return line[:-1]


@pytest.mark.parametrize(
    "point", ["after_newline", "one_byte", "mid_json", "mid_utf8", "before_newline"]
)
@pytest.mark.parametrize("position", ["first", "last"])
@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_a_torn_suffix_commits_what_a_full_parse_of_the_same_bytes_commits(
    case: AdapterCase, config: AppConfig, tmp_path: Path, position: str, point: str
) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    harness = _adapter_harness(case, config, root, case.closed_split)
    try:
        assert harness.reconcile() is False
        assert harness.stored_checkpoint() is not None, "a closed boundary must leave a proof"
        torn_at = case.closed_split if position == "first" else len(case.records) - 1
        complete = _case_bytes(case, torn_at)
        line = _with_multibyte_text(case.records[torn_at])

        torn = complete + _cut(line, point)
        expected = _reference_reconciled(harness, torn)
        harness.path.write_bytes(torn)
        # A suffix needs bytes past the proof; with none, the turn is a full parse.
        grew = len(torn) > len(_case_bytes(case, case.closed_split))
        assert harness.reconcile() is grew
        assert _reconciled(harness) == expected
        assert expected.committed_offset == len(complete)
        assert expected.current is (point == "after_newline")

        finished = complete + line
        expected = _reference_reconciled(harness, finished)
        harness.path.write_bytes(finished)
        harness.reconcile()
        assert _reconciled(harness) == expected
        assert expected.current
    finally:
        harness.conn.close()


# --- Unsupported-record differential, every adapter (REQ-INDEX-025) ----------
#
# A live transcript keeps advancing past a record type its adapter does not
# know. Every append after it publishes exactly what a from-scratch full parse
# of the same bytes publishes, the record stays visible as a parked diagnostic,
# and serving the same bytes again changes no row.

UNSUPPORTED_RECORD = b'{"type": "future-record", "requestId": "req-1"}\n'


def _content_rows(conn: duckdb.DuckDBPyConnection) -> dict[str, list[tuple[object, ...]]]:
    """Physical content rows, rowid included, so a rewrite of equal values shows."""
    return {
        table: conn.execute(f"SELECT rowid, * FROM {table} ORDER BY rowid").fetchall()
        for table in ("messages", "message_state", "tool_calls")
    }


@pytest.mark.parametrize("point", ["one_byte", "mid_json", "mid_utf8", "before_newline"])
@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_appends_past_an_unsupported_record_commit_what_a_full_parse_commits(
    case: AdapterCase, config: AppConfig, tmp_path: Path, point: str
) -> None:
    root = tmp_path / "roots"
    root.mkdir()
    harness = _adapter_harness(case, config, root, case.closed_split)
    try:
        assert harness.reconcile() is False
        indexed = harness.rows()["messages"]
        assert indexed, "the seeded prefix must leave indexed history"
        prefix = _case_bytes(case, case.closed_split)
        middle = case.closed_split + (len(case.records) - case.closed_split) // 2
        lines = [f"{record}\n".encode() for record in case.records[case.closed_split :]]
        lines[middle - case.closed_split] = _with_multibyte_text(case.records[middle])
        boundary = prefix + UNSUPPORTED_RECORD + b"".join(lines[: middle - case.closed_split])
        unsupported = {
            "kind": "unsupported_record",
            "detail": "record: 'future-record'",
            "byte_offset": len(prefix),
        }

        # A closed boundary right after the record leaves every adapter a proof
        # that carries it, so the next append resumes past it.
        closed = prefix + UNSUPPORTED_RECORD
        contents = (
            closed,
            boundary,
            boundary + _cut(lines[middle - case.closed_split], point),
            prefix + UNSUPPORTED_RECORD + b"".join(lines),
        )
        for content in dict.fromkeys(contents):  # one adapter's middle is its closed split
            expected = _reference_reconciled(harness, content)
            proven = harness.stored_checkpoint() is not None
            harness.path.write_bytes(content)
            assert harness.reconcile() is proven
            assert content != closed or harness.stored_checkpoint() is not None

            assert _reconciled(harness) == expected
            assert harness.rows()["messages"][: len(indexed)] == indexed
            item = harness.item
            assert item.diagnostics is not None
            records = json.loads(item.diagnostics)["records"]
            if content.endswith(b"\n"):
                assert item.committed_offset == len(content)
                assert item.last_error == "unsupported"
                assert records == [unsupported]
            else:
                assert item.committed_offset == len(boundary)
                assert unsupported in records
                assert {record["kind"] for record in records} == {
                    "unterminated_tail",
                    "unsupported_record",
                }

        before = _content_rows(harness.conn)
        harness.drain()
        assert _content_rows(harness.conn) == before
        assert _reconciled(harness) == expected
    finally:
        harness.conn.close()


def test_an_unsupported_append_keeps_stored_llm_context(harness: Harness) -> None:
    """An append to a parked source keeps every stored summary (REQ-CTX-004)."""
    harness.path.write_bytes(PREFIX)
    harness.reconcile()
    harness.conn.execute(
        """UPDATE message_state SET context_mode = 'llm-codex',
               context_text = '[summary ' || message_id || '] '"""
    )
    stored = harness.conn.execute(
        "SELECT message_id, context_mode, context_text FROM message_state ORDER BY message_id"
    ).fetchall()

    harness.path.write_bytes(PREFIX + UNSUPPORTED_RECORD + APPEND)
    assert harness.reconcile() is True

    assert harness.item.committed_offset == len(PREFIX + UNSUPPORTED_RECORD + APPEND)
    kept = harness.conn.execute(
        "SELECT message_id, context_mode, context_text FROM message_state ORDER BY message_id"
    ).fetchall()
    assert [row for row in kept if row[0] in {s[0] for s in stored}] == stored
    assert len(kept) > len(stored)


def test_an_unsupported_parse_that_would_drop_history_leaves_it_intact(
    harness: Harness,
) -> None:
    """A diagnosed parse never replaces indexed history with a shorter one."""
    harness.path.write_bytes(FULL)
    harness.reconcile()
    before = harness.rows()
    committed = harness.item.committed_offset

    shortened = PREFIX.replace(b"Working on it.", b"Rewritten.") + UNSUPPORTED_RECORD
    _replace_with_distinct_identity(harness.path, shortened)
    harness.reconcile()

    assert harness.rows() == before
    item = harness.item
    assert item.committed_offset == committed
    assert item.last_error is not None and "would drop indexed history" in item.last_error
    assert item.retry_count == 1
    assert not item.current


def test_a_malformed_line_among_unsupported_records_is_reported_as_malformed(
    harness: Harness,
) -> None:
    """More unsupported records than the payload holds do not hide the line that stopped."""
    harness.path.write_bytes(PREFIX)
    harness.reconcile()
    before = harness.rows()
    committed = harness.item.committed_offset

    unsupported = UNSUPPORTED_RECORD * 40
    harness.path.write_bytes(PREFIX + unsupported + b"this is not json\n" + APPEND)
    harness.reconcile()

    assert harness.rows() == before
    item = harness.item
    assert item.committed_offset == committed
    assert item.last_error == (
        "parser result is incomplete and cannot replace history: malformed_record"
    )
    assert item.retry_count == 1
    assert item.diagnostics is not None
    first = json.loads(item.diagnostics)["records"][0]
    assert first["kind"] == "malformed_record"
    assert first["byte_offset"] == len(PREFIX + unsupported)


# --- Kimi goal, cron and subagent-failure records after indexed history -----


def test_kimi_goal_and_cron_records_append_to_indexed_history(
    config: AppConfig, tmp_path: Path
) -> None:
    """These records once parked a session with history at its committed prefix.

    The append must commit the rows a from-scratch reconciliation commits, and
    an unchanged replay must leave them untouched.
    """
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "kimi_code"
        / "goal_cron"
        / "agents"
        / "main"
        / "wire.jsonl"
    )
    lines = fixture.read_bytes().splitlines(keepends=True)
    history = b"".join(lines[:6])
    full = b"".join(lines)
    root = tmp_path / "roots"
    root.mkdir()
    harness = _first_wins_harness(
        "kimi-code", "workdir-key/sess-goal/agents/main/wire.jsonl", config, root
    )
    try:
        harness.path.write_bytes(history)
        assert harness.reconcile() is False
        assert harness.stored_checkpoint() is not None
        expected = _reference(harness, full)

        harness.path.write_bytes(full)
        assert harness.reconcile() is True
        assert harness.rows() == expected
        assert harness.item.current
        assert harness.item.committed_offset == len(full)
        checkpoint = harness.stored_checkpoint()

        assert harness.reconcile() is False
        assert harness.rows() == expected
        assert harness.item.committed_offset == len(full)
        assert harness.stored_checkpoint() == checkpoint
    finally:
        harness.conn.close()


@pytest.mark.parametrize("torn", [False, True], ids=["caught-up", "unacknowledged-tail"])
def test_unsupported_source_currency_tracks_its_committed_boundary(
    config: AppConfig, tmp_path: Path, torn: bool
) -> None:
    """A parser gap limits content coverage without inventing an indexing backlog."""
    from recall.core.config import SourceConfig
    from recall.core.types import Source
    from recall.db.fts_sidecar import ensure_sidecar, open_sidecar
    from recall.services.coordinator import reconciliation_status
    from recall.services.fts_sidecar_reconcile import repair_pending_batch
    from recall.services.live import catalog_progress_for_session, derive_freshness

    root = tmp_path / "sessions"
    root.mkdir()
    config = replace(
        config,
        sources={
            source.value: SourceConfig(roots=(root,) if source is Source.CODEX else ())
            for source in Source
        },
    )
    ensure_sidecar(config)
    with _native.duckdb_connect(str(tmp_path / "currency.duckdb")) as conn:
        ensure_schema(conn, embed_dim=config.embedding.dimensions)
        harness = Harness(config, conn, CodexParser(roots=(root,)), root / "rollout-resume.jsonl")
        harness.path.write_bytes(PREFIX)
        harness.reconcile()
        complete = PREFIX + UNSUPPORTED_RECORD + APPEND
        harness.path.write_bytes(complete + (b'{"type":' if torn else b""))
        harness.reconcile()
        item = harness.item
        assert item.last_error == "unsupported"
        assert item.committed_offset == len(complete)
        assert item.diagnostics is not None
        assert "future-record" in item.diagnostics
        assert item.current is (not torn)
        assert harness.catalog.root_census(harness.source, str(root)).entries[
            harness.key_path
        ].current is (not torn)
        session = conn.execute("SELECT id FROM sessions").fetchone()
        assert session is not None
        freshness = derive_freshness(
            harness.key_path,
            indexed_mtime=harness.path.stat().st_mtime,
            indexed_size=item.committed_offset,
            catalog=catalog_progress_for_session(
                conn, session_id=str(session[0]), source_path=harness.key_path
            ),
        )
        assert freshness.current is (not torn)
        assert freshness.validated is (not torn)
        assert "unsupported_records" in freshness.limitations
        if torn:
            assert "catalog_boundary_incomplete" in freshness.limitations

        harness.catalog.record_scan(
            harness.source, str(root), started_at=1, finished_at=2, discovered_count=1, failures=[]
        )
        with open_sidecar(tmp_path / "currency.fts.sqlite") as sidecar:
            repair = repair_pending_batch(conn, sidecar)
            assert repair.error is None and repair.remaining == 0
        status = reconciliation_status(config, conn=conn)
        assert status["pending"] == int(torn)
        assert status["raw_indexing_ready"] is (not torn)
        assert status["keyword_search_ready"] is True
        coverage_rows = status["coverage"]
        coverage = next(row for row in coverage_rows if row["source"] == harness.source)
        assert coverage["current"] == int(not torn)
        assert coverage["unsupported"] == 1
        assert (coverage["oldest_pending_age"] is not None) is torn
        summary = status["unsupported_summary"]
        groups = cast(list[dict[str, object]], summary["groups"])
        assert "record: 'future-record'" in {group["detail"] for group in groups}

        # Growth invalidates freshness before discovery, then the catalog records
        # the generation owed even though the previous park remains diagnostic.
        harness.path.write_bytes(complete + APPEND)
        progress = catalog_progress_for_session(
            conn, session_id=str(session[0]), source_path=harness.key_path
        )
        assert not derive_freshness(
            harness.key_path,
            indexed_mtime=freshness.indexed_mtime,
            indexed_size=item.committed_offset,
            catalog=progress,
        ).current
        observe_path(harness.parser, capture_path(harness.parser, harness.path), conn=conn)
        assert not harness.item.current
        pending = reconciliation_status(config, conn=conn)
        assert pending["pending"] == 1
        assert pending["raw_indexing_ready"] is False
        assert pending["keyword_search_ready"] is True


@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_req_index_028_partial_acknowledgement_stays_pending_until_final_chunk(
    case: AdapterCase, config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.parsers.checkpoint import ChunkTarget

    monkeypatch.setattr("recall.services.coordinator.RESUMED_APPEND_TARGET", ChunkTarget(1, 1))
    harness = _adapter_harness(case, config, tmp_path / "roots", 1)
    try:
        harness.reconcile()
        assert harness.stored_checkpoint() is not None
        before = harness.item
        full = _case_bytes(case, len(case.records))
        expected = _reference(harness, full)
        harness.path.write_bytes(full)
        pending = observe_path(
            harness.parser, capture_path(harness.parser, harness.path), conn=harness.conn
        )
        partials = 0
        for _ in range(len(case.records)):
            assert harness.drain()
            item = harness.item
            assert item.last_error is None
            assert item.committed_offset > before.committed_offset
            if item.current:
                break
            partials += 1
            assert item.committed_generation == before.committed_generation
            assert item.first_pending_at == pending.first_pending_at
            assert item.last_serviced_seq > before.last_serviced_seq
            assert item.normalization_checkpoint is not None
            state = harness.conn.execute(
                "SELECT is_complete, file_size, last_byte_offset FROM session_state"
            ).fetchone()
            assert state == (False, item.committed_offset, item.committed_offset)
            before = item
        else:
            pytest.fail("pending chunks did not finish")
        assert partials > 0
        assert harness.item.committed_generation == pending.desired_generation
        assert harness.rows() == expected
    finally:
        harness.conn.close()


def test_req_index_028_chunks_past_an_unsupported_record_stay_owed_until_the_last(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.parsers.checkpoint import ChunkTarget

    monkeypatch.setattr("recall.services.coordinator.RESUMED_APPEND_TARGET", ChunkTarget(2, 100000))
    _seed_resumable_checkpoint(harness)
    content = PREFIX + UNSUPPORTED_RECORD + APPEND * 3
    expected = _reference_reconciled(harness, content)
    harness.path.write_bytes(content)
    assert harness.reconcile() is True
    assert harness.item.committed_offset < len(content)
    turns = 0
    while not harness.item.current:
        # A parked source is never offered again, which would strand the rest.
        assert [item.source_path for item in harness.catalog.pending()] == [harness.key_path]
        assert harness.drain() is True
        turns += 1
        assert turns < len(APPEND)
    assert turns > 0
    assert _reconciled(harness) == expected
    assert harness.item.last_error == "unsupported"


def _append(path: Path, content: bytes) -> None:
    with path.open("ab") as handle:
        handle.write(content)


@pytest.mark.parametrize("resumed", [True, False], ids=["suffix", "full"])
@pytest.mark.parametrize("observed_by", ["watcher", "preparation"])
@pytest.mark.parametrize(
    ("captured", "appended"),
    [
        (UNSUPPORTED_RECORD, APPEND),
        (APPEND[:-20], APPEND[-20:]),
        (UNSUPPORTED_RECORD + APPEND[:-20], APPEND[-20:] + APPEND),
    ],
    ids=["unsupported", "torn", "unsupported-torn"],
)
def test_an_append_during_preparation_is_offered_again(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    captured: bytes,
    appended: bytes,
    observed_by: str,
    resumed: bool,
) -> None:
    """Bytes the parse did not read stay owed, whoever records that they exist.

    The writer goes quiet after the append, so no later notification can
    repair a source that was parked or acknowledged past what was read.
    """
    from recall.services import coordinator

    if resumed:
        _seed_resumable_checkpoint(harness)
    content = PREFIX + captured + appended
    harness.path.write_bytes(PREFIX + captured)
    expected = _reference_reconciled(harness, content)

    if observed_by == "preparation":
        parse = coordinator._parse_verified_source

        def parse_then_append(*args: Any, **options: Any) -> ParseResult:
            result = parse(*args, **options)
            _append(harness.path, appended)
            return result

        with monkeypatch.context() as patched:
            patched.setattr(coordinator, "_parse_verified_source", parse_then_append)
            prepared = _prepare(harness)
    else:
        prepared = _prepare(harness)
        _append(harness.path, appended)
        observe_path(harness.parser, capture_path(harness.parser, harness.path), conn=harness.conn)
    commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)

    item = harness.item
    assert item.signature is not None and item.signature.size == len(content)
    assert item.committed_offset < len(content)
    assert item.committed_generation < item.desired_generation
    assert [owed.source_path for owed in harness.catalog.pending()] == [harness.key_path]

    harness.drain()
    assert harness.item.current
    assert _reconciled(harness) == expected


def test_an_append_the_parse_already_read_needs_no_second_turn(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes that land before the capture opens are read, so their generation is settled."""
    from recall.services import coordinator

    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(PREFIX + UNSUPPORTED_RECORD)
    parse = coordinator._parse_verified_source

    def append_then_parse(*args: Any, **options: Any) -> ParseResult:
        _append(harness.path, APPEND)
        return parse(*args, **options)

    with monkeypatch.context() as patched:
        patched.setattr(coordinator, "_parse_verified_source", append_then_parse)
        prepared = _prepare(harness)
    commit_prepared_raw_sources(prepared, harness.config, conn=harness.conn)

    assert harness.item.current
    assert harness.item.last_error == "unsupported"
    assert harness.catalog.pending() == []


@pytest.mark.parametrize("unread", [True, False], ids=["bytes-unread", "all-read"])
@pytest.mark.parametrize(
    ("captured", "recorded_revision"),
    [(UNSUPPORTED_RECORD, "older-build"), (APPEND[:-20], None)],
    ids=["unsupported", "torn"],
)
def test_a_park_an_older_build_left_behind_its_source_is_read_at_startup(
    harness: Harness, captured: bytes, recorded_revision: str | None, unread: bool
) -> None:
    """Builds up to 0.50.9 could park a source that had grown during its capture.

    They left either a claimed generation with bytes unread, or every byte read
    under a generation nobody claimed. Neither file changes again by itself.
    """
    from recall.services.unsupported_diagnostics import reopen_outdated_parks

    appended = APPEND[-20:] if captured != UNSUPPORTED_RECORD else APPEND
    content = PREFIX + captured + appended
    harness.path.write_bytes(PREFIX + captured if unread else content)
    harness.reconcile()
    harness.path.write_bytes(content)
    observe_path(harness.parser, capture_path(harness.parser, harness.path), conn=harness.conn)
    diagnostics = {
        "records": [
            {
                "kind": "unsupported_record" if recorded_revision else "unterminated_tail",
                "detail": "left by an older build",
                "byte_offset": len(PREFIX),
            }
        ]
    }
    if recorded_revision:
        diagnostics["parser_revision"] = recorded_revision
    harness.conn.execute(
        """UPDATE source_files SET last_error = ?, diagnostics = ?, next_retry_at = 1e308,
               desired_generation = committed_generation + ?""",
        [
            "unsupported" if recorded_revision else "incomplete capture",
            json.dumps(diagnostics),
            0 if unread else 1,
        ],
    )
    assert not harness.item.current and harness.catalog.pending() == []

    assert reopen_outdated_parks(harness.conn, time.time()) == 1
    harness.drain()

    assert harness.item.current
    assert harness.catalog.pending() == []
    assert reopen_outdated_parks(harness.conn, time.time()) == 0
    assert _reconciled(harness) == _reference_reconciled(harness, content)


def test_a_line_left_unfinished_is_reread_once_per_parser_build(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that died mid-line must not cost a read at every daemon start."""
    from recall.services.unsupported_diagnostics import reopen_outdated_parks

    harness.path.write_bytes(PREFIX + APPEND[:-20])
    harness.reconcile()
    assert harness.item.last_error == "incomplete capture"
    assert reopen_outdated_parks(harness.conn, time.time()) == 0

    later = "recall.services.unsupported_diagnostics.parser_revision"
    monkeypatch.setattr(later, lambda _: "later-build")
    monkeypatch.setattr("recall.services.coordinator.parser_revision", lambda _: "later-build")
    rows = harness.rows()
    assert reopen_outdated_parks(harness.conn, time.time()) == 1
    harness.drain()
    assert harness.item.last_error == "incomplete capture"
    assert harness.catalog.pending() == []
    assert reopen_outdated_parks(harness.conn, time.time()) == 0
    assert harness.rows() == rows


def test_more_unsupported_records_than_a_checkpoint_carries_report_like_a_full_parse(
    harness: Harness,
) -> None:
    """The carried slice is the stored slice, so status cannot tell the paths apart."""
    _seed_resumable_checkpoint(harness)
    content = PREFIX
    for _ in range(3):
        content += UNSUPPORTED_RECORD * 20 + APPEND
        expected = _reference_reconciled(harness, content)
        harness.path.write_bytes(content)
        assert harness.reconcile() is True
        assert _reconciled(harness) == expected
    assert harness.item.diagnostics is not None
    assert len(json.loads(harness.item.diagnostics)["records"]) == 32


def test_a_parser_that_learns_the_record_reparses_the_source_once(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The carried diagnostic belongs to one parser build and dies with it."""
    from recall.services import coordinator
    from recall.services.unsupported_diagnostics import reopen_outdated_parks

    future = json.loads(UNSUPPORTED_RECORD)["type"]
    known = UNSUPPORTED_RECORD.replace(future.encode(), b"world_state")
    _seed_resumable_checkpoint(harness)
    harness.path.write_bytes(PREFIX + UNSUPPORTED_RECORD + APPEND)
    assert harness.reconcile() is True
    assert harness.item.last_error == "unsupported"

    # The later build: another fingerprint, and a decoder to which the record is
    # one the adapter already knows.
    decode = json.loads

    def learned(raw: str | bytes, **options: Any) -> object:
        entry = decode(raw, **options)
        if isinstance(entry, dict) and entry.get("type") == future:
            return decode(known)
        return entry

    monkeypatch.setattr(coordinator, "parser_revision", lambda _: "later-build")
    monkeypatch.setattr(
        "recall.services.unsupported_diagnostics.parser_revision", lambda _: "later-build"
    )
    monkeypatch.setattr("recall.parsers.codex.parser_revision", lambda _: "later-build")
    monkeypatch.setattr("recall.parsers.capture.json.loads", learned)
    assert reopen_outdated_parks(harness.conn, 0.0) == 1
    assert harness.drain() is False
    item = harness.item
    assert item.current and item.last_error is None
    assert reopen_outdated_parks(harness.conn, 0.0) == 0

    harness.path.write_bytes(PREFIX + UNSUPPORTED_RECORD + APPEND * 2)
    assert harness.reconcile() is True
    assert harness.item.last_error is None


def test_req_index_028_pending_chunks_do_not_starve_other_sources(
    config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.parsers.checkpoint import ChunkTarget
    from recall.services.reconciler import FairScheduler

    monkeypatch.setattr("recall.services.coordinator.RESUMED_APPEND_TARGET", ChunkTarget(1, 1))
    root = tmp_path / "roots"
    root.mkdir()
    parser = CodexParser(roots=(root,))
    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=config.embedding.dimensions)
        peers = [Harness(config, conn, parser, root / f"rollout-{idx}.jsonl") for idx in range(5)]
        for peer in peers:
            peer.path.write_bytes(PREFIX)
            peer.reconcile()
            with peer.path.open("ab") as stream:
                stream.write(APPEND * 100)
            observe_path(parser, capture_path(parser, peer.path), conn=conn)
        import time

        scheduler = FairScheduler(clock=time.time)
        first_service: dict[str, int] = {}
        active = {peers[0].key_path}
        for slot in range(7 * len(peers)):
            selected = scheduler.select(peers[0].catalog, active, limit=1)
            assert selected
            item = selected[0].source
            prepared = prepare_raw_sources((item,), {"codex": parser})
            commit_prepared_raw_sources(prepared, config, conn=conn)
            after = peers[0].catalog.get("codex", item.source_path)
            assert after is not None
            assert after.committed_offset > item.committed_offset
            assert not after.current
            assert after.first_pending_at == item.first_pending_at
            first_service.setdefault(item.source_path, slot)
        assert set(first_service) == {peer.key_path for peer in peers}
        assert max(first_service.values()) < 7 * len(peers)


def _largest_resumable_head(
    harness: Harness, head: Callable[[str], bytes], *, limit: int = 60_000
) -> bytes:
    """The longest head whose checkpoint still fits, so any growth of its state does not.

    The working directory is transcript input that no compression shortens much.
    """
    noise = base64.b64encode(random.Random(0).randbytes(limit)).decode()

    def fits(size: int) -> bool:
        harness.path.write_bytes(head(noise[:size]))
        checkpoint = harness.parser.parse(harness.path).normalization_checkpoint
        assert checkpoint is not None
        return is_storable(checkpoint, path=harness.path)

    assert fits(1) and not fits(len(noise))
    size = bisect.bisect_left(range(1, len(noise)), True, key=lambda size: not fits(size))
    return head(noise[:size])


def test_a_claude_session_whose_bound_checkpoint_outgrows_the_envelope_is_published(
    config: AppConfig, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The commit adds the usage scope to the state, after the parser judged it."""
    root = tmp_path / "claude"
    root.mkdir()

    def head(cwd: str) -> bytes:
        message = {"role": "user", "content": "kept"}
        return (json.dumps({"type": "user", "cwd": cwd, "message": message}) + "\n").encode()

    with _native.duckdb_connect(":memory:") as conn:
        ensure_schema(conn, embed_dim=config.embedding.dimensions)
        harness = Harness(
            config, conn, ClaudeCodeParser(roots=(root,)), root / "project" / "session.jsonl"
        )
        harness.path.parent.mkdir()
        content = _largest_resumable_head(harness, head)
        for count in (1, 2):
            harness.path.write_bytes(content * count)
            with caplog.at_level("WARNING", logger="recall.parsers.checkpoint"):
                harness.reconcile()
            assert harness.item.current and harness.item.last_error is None
            assert [row[5] for row in harness.rows()["messages"]] == ["kept"] * count
            assert harness.stored_checkpoint() is None
            assert "normalization checkpoint declined" in caplog.text


def test_req_index_028_a_chunk_ends_only_where_its_deferred_completions_still_fit(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completions held to the end of a chunk still add their times to its state."""
    monkeypatch.setattr("recall.services.coordinator.RESUMED_APPEND_TARGET", ChunkTarget(2, 100000))

    def head(cwd: str) -> bytes:
        return (json.dumps({"type": "session_meta", "payload": {"cwd": cwd}}) + "\n").encode()

    prefix = _largest_resumable_head(harness, head)
    harness.path.write_bytes(prefix)
    harness.reconcile()
    assert harness.stored_checkpoint() is not None
    completions = [
        _event(
            {
                "type": "item_completed",
                "item": {
                    "type": "CommandExecution",
                    "id": f"exec-{second}",
                    "command": "ls",
                    "aggregated_output": "ok",
                    "exit_code": 0,
                },
            },
            at=f"2026-02-01T09:00:0{second}.123456Z",
        )
        for second in range(1, 4)
    ]
    content = prefix + b"".join(completions)
    expected = _reference_reconciled(harness, content)
    harness.path.write_bytes(content)
    harness.reconcile()
    assert harness.item.current
    assert _reconciled(harness) == expected


def test_an_append_to_a_parked_source_is_pending_since_the_append(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status warns about a backlog by age, so a day-old park is not a day-old backlog."""
    harness.config.data_dir.mkdir()
    now = 1_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    content = PREFIX + UNSUPPORTED_RECORD
    harness.path.write_bytes(content)
    harness.reconcile()
    assert harness.item.last_error == "unsupported" and harness.item.current

    monkeypatch.setattr(
        "recall.services.coordinator.all_parsers", lambda *_args, **_kwargs: [harness.parser]
    )

    def pending_ages() -> list[object]:
        coverage = reconciliation_status(harness.config, conn=harness.conn)["coverage"]
        return [row["oldest_pending_age"] for row in coverage]

    now += 86_400
    harness.path.write_bytes(content + APPEND)
    observe_path(harness.parser, capture_path(harness.parser, harness.path), conn=harness.conn)
    now += 4
    assert pending_ages() == [4.0]

    harness.reconcile()
    assert harness.item.last_error == "unsupported" and pending_ages() == [None]
    now += 86_400
    harness.catalog.fail(harness.source, harness.key_path, "retry failed")
    now += 5
    assert pending_ages() == [5.0]
