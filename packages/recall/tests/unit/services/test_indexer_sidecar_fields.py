from __future__ import annotations

import sqlite3
from pathlib import Path

from recall import _native
from recall.core.models import Message
from recall.core.types import Role
from recall.db.fts_sidecar import open_sidecar, search_messages_fts
from recall.db.schema import ensure_schema
from recall.services.indexer import _insert_messages

from tests.keyword_turns import staged


def _message_ids(conn: sqlite3.Connection, query: str, fields: list[str]) -> list[str]:
    return [message_id for message_id, _score in search_messages_fts(conn, query, fields, 10)]


def test_insert_messages_writes_only_configured_sidecar_fields(tmp_path: Path) -> None:
    conn = _native.duckdb_connect(":memory:")
    sidecar_conn = open_sidecar(tmp_path / "recall.fts.sqlite")
    try:
        ensure_schema(conn)
        message = Message(
            id="msg-index-scope",
            session_id="session-index-scope",
            idx=0,
            role=Role.ASSISTANT,
            content="visiblecontentterm",
            thinking="thinkingonlyterm",
            has_thinking=True,
        )

        with staged(conn, tmp_path, fields=("content",)) as stage:
            _insert_messages(conn, [message], stage=stage)

        assert _message_ids(sidecar_conn, "thinkingonlyterm", ["content", "thinking"]) == []
        assert _message_ids(sidecar_conn, "visiblecontentterm", ["content"]) == ["msg-index-scope"]
    finally:
        sidecar_conn.close()
        conn.close()


def test_insert_messages_includes_thinking_when_configured(tmp_path: Path) -> None:
    conn = _native.duckdb_connect(":memory:")
    sidecar_conn = open_sidecar(tmp_path / "recall.fts.sqlite")
    try:
        ensure_schema(conn)
        message = Message(
            id="msg-index-thinking",
            session_id="session-index-thinking",
            idx=0,
            role=Role.ASSISTANT,
            content="ordinary content",
            thinking="includedthinkingterm",
            has_thinking=True,
        )

        with staged(conn, tmp_path, fields=("content", "thinking")) as stage:
            _insert_messages(conn, [message], stage=stage)

        assert _message_ids(sidecar_conn, "includedthinkingterm", ["thinking"]) == [
            "msg-index-thinking"
        ]
    finally:
        sidecar_conn.close()
        conn.close()
