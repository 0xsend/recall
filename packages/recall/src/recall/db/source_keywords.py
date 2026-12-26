"""Scoped keyword obligations tied to acknowledged canonical source bindings."""

from dataclasses import dataclass

import duckdb

from recall.core.source_path import SourcePath
from recall.db.lease import DbLease, TransactionCapability

SOURCE_SCOPE_LIMIT = 256
KEYWORD_OWNERS = """
keyword_owners AS (
    SELECT s.id AS session_id
    FROM fts_sidecar_pending p
    LEFT JOIN messages m ON p.kind='message' AND m.id=p.id
    LEFT JOIN tool_calls t ON p.kind='tool_call' AND t.id=p.id
    LEFT JOIN sessions s ON s.id=coalesce(m.session_id,t.session_id)
), unattributed AS (
    SELECT EXISTS(SELECT 1 FROM keyword_owners WHERE session_id IS NULL) AS unknown
)
"""


@dataclass(frozen=True)
class SettledKeywords:
    path: SourcePath


@dataclass(frozen=True)
class PendingKeywords:
    path: SourcePath
    reason: str


type KeywordMembership = SettledKeywords | PendingKeywords


def keyword_membership(
    path: SourcePath, *, bound: bool, pending: bool, unknown: bool, requires_session: bool = True
) -> KeywordMembership:
    if requires_session and not bound:
        return PendingKeywords(path, "captured source lacks its acknowledged canonical session")
    if unknown:
        return PendingKeywords(
            path, "unattributed keyword intents prevent proving the selected scope"
        )
    if pending:
        return PendingKeywords(
            path, "the selected source scope still has unresolved keyword intents"
        )
    return SettledKeywords(path)


@dataclass(frozen=True)
class SourceSelection:
    paths: tuple[SourcePath, ...]
    binding_optional: frozenset[SourcePath] = frozenset()

    def __post_init__(self) -> None:
        if not 1 <= len(self.paths) <= SOURCE_SCOPE_LIMIT or len(set(self.paths)) != len(
            self.paths
        ):
            raise ValueError("source selection requires 1..256 distinct identities")

    def inspect_on(self, unit: DbLease | TransactionCapability) -> tuple[KeywordMembership, ...]:
        return unit.call("source:keyword_membership", self.inspect)

    def inspect_with_pending_on(
        self, unit: DbLease | TransactionCapability
    ) -> tuple[tuple[KeywordMembership, ...], bool]:
        return unit.call("source:keyword_membership", self.inspect_with_pending)

    def inspect(self, conn: duckdb.DuckDBPyConnection) -> tuple[KeywordMembership, ...]:
        memberships, _any_pending = self.inspect_with_pending(conn)
        return memberships

    def inspect_with_pending(
        self, conn: duckdb.DuckDBPyConnection
    ) -> tuple[tuple[KeywordMembership, ...], bool]:
        # Attributing intents joins the message and tool call tables, so it runs only
        # when an intent is pending; without one, nothing is pending or unattributed.
        any_pending_row = conn.execute(
            "SELECT EXISTS(SELECT 1 FROM fts_sidecar_pending)"
        ).fetchone()
        assert any_pending_row is not None
        any_pending = bool(any_pending_row[0])
        ordered = sorted(self.paths, key=lambda path: (path.source, path.path))
        bound_sessions = self._bound_sessions(conn, ordered)
        if any_pending:
            pending_sessions, unknown = self._pending_owners(
                conn, sorted({sid for sid in bound_sessions.values() if sid is not None})
            )
        else:
            pending_sessions, unknown = set(), False
        memberships = []
        for path in ordered:
            sid = bound_sessions.get(path)
            memberships.append(
                keyword_membership(
                    path,
                    bound=sid is not None,
                    pending=sid is not None and sid in pending_sessions,
                    unknown=unknown,
                    requires_session=path not in self.binding_optional,
                )
            )
        return tuple(memberships), any_pending

    def _bound_sessions(
        self, conn: duckdb.DuckDBPyConnection, paths: list[SourcePath]
    ) -> dict[SourcePath, str | None]:
        from recall.db.queries import id_set_predicate

        key_to_path = {f"{path.source}\x1f{path.path}": path for path in paths}
        keys = list(key_to_path)
        if len(keys) == 1:
            sf_rows = conn.execute(
                "SELECT source_key, session_id FROM source_files WHERE source_key = ?",
                keys,
            ).fetchall()
        else:
            placeholders = ", ".join("?" for _ in keys)
            sf_rows = conn.execute(
                f"SELECT source_key, session_id FROM source_files"
                f" WHERE source_key IN ({placeholders})",
                keys,
            ).fetchall()
        raw_sessions = {
            key_to_path[str(key)]: str(sid)
            for key, sid in sf_rows
            if sid is not None and str(key) in key_to_path
        }
        if not raw_sessions:
            return {}
        unique_sids = list(dict.fromkeys(raw_sessions.values()))
        if len(unique_sids) == 1:
            existing = {
                str(row[0])
                for row in conn.execute(
                    "SELECT id FROM sessions WHERE id = ?", unique_sids
                ).fetchall()
            }
        else:
            pred, params = id_set_predicate("id", unique_sids)
            existing = {
                str(row[0])
                for row in conn.execute(f"SELECT id FROM sessions WHERE {pred}", params).fetchall()
            }
        return {path: sid for path, sid in raw_sessions.items() if sid in existing}

    def _pending_owners(
        self, conn: duckdb.DuckDBPyConnection, session_ids: list[str]
    ) -> tuple[set[str], bool]:
        if not session_ids:
            row = conn.execute(
                f"WITH {KEYWORD_OWNERS} SELECT unattributed.unknown FROM unattributed"
            ).fetchone()
            assert row is not None
            return set(), bool(row[0])
        from recall.db.queries import id_set_predicate

        pred, params = id_set_predicate("k.session_id", session_ids)
        rows = conn.execute(
            f"""WITH {KEYWORD_OWNERS}
            SELECT k.session_id, unattributed.unknown
            FROM unattributed
            LEFT JOIN keyword_owners k ON {pred}""",
            params,
        ).fetchall()
        assert rows, "keyword attribution lost its unattributed flag"
        unknown = bool(rows[0][1])
        pending = {str(row[0]) for row in rows if row[0] is not None}
        return pending, unknown
