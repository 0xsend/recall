"""Add durable per-session pending embedding counts (`session_pending_embeds`, REQ-MIG-013).

Creates the sparse `session_pending_embeds` table and backfills exact per-session
unembedded message and tool-call counts in bounded memory inside one observed
lease transaction after verifying schema 44 and the schema-41 recovery fence.
No existing table rows are modified (`messages`, `tool_calls`, `message_embeddings`,
and `tool_call_embeddings` are read-only scanned during backfill).

A schema-44 (or older) binary refuses the upgraded database as too new
(`REQ-SCHEMA-002`), and `index_migration`'s automatic backup runs after schema
upgrade and is already schema 45. Rollback requires restoring a separately
qualified pre-upgrade schema-44 matched backup set with the matching old binary
and settling a per-item recovery ledger (`docs/storage.md`, `REQ-MIG-005`).
"""

from __future__ import annotations

import duckdb

from recall.db.lease import DbLease
from recall.db.migrations import (
    AlreadyAudited,
    Migration,
    record_migration_audit,
    register,
    table_exists,
)
from recall.db.pending_embeds import (
    SESSION_PENDING_EMBEDS_DDL,
    rebuild_session_pending_embeds,
)
from recall.db.repair import require_schema_fence

MIGRATION_ID = "0045_session_pending_embeds"
REQUIRED_VERSION = 44
TARGET_VERSION = 45


def _upgrade(lease: DbLease) -> bool | AlreadyAudited:
    from recall.db.schema import get_schema_version, set_schema_version_to

    current = lease.call(f"{MIGRATION_ID}:_upgrade", lambda conn: get_schema_version(conn))
    if current < REQUIRED_VERSION:
        return False
    try:
        lease.call(f"{MIGRATION_ID}:fence", require_schema_fence)
    except (ValueError, duckdb.CatalogException):
        return False

    with lease.transaction("migration:0045") as transaction:
        tx_version = transaction.call("pending_embeds:tx_version", get_schema_version)
        already_present = transaction.call(
            "pending_embeds:table_check",
            lambda conn: table_exists(conn, "session_pending_embeds"),
        )
        if tx_version < TARGET_VERSION or not already_present:
            transaction.call(
                "pending_embeds:ddl",
                lambda conn: conn.execute(SESSION_PENDING_EMBEDS_DDL).fetchone(),
            )
            has_sources = transaction.call(
                "pending_embeds:sources_check",
                lambda conn: (
                    table_exists(conn, "messages")
                    and table_exists(conn, "message_embeddings")
                    and table_exists(conn, "tool_calls")
                    and table_exists(conn, "tool_call_embeddings")
                ),
            )
            if has_sources:
                rebuild_session_pending_embeds(transaction)
            if tx_version < TARGET_VERSION:
                transaction.call(
                    "pending_embeds:version",
                    lambda conn: set_schema_version_to(conn, TARGET_VERSION),
                )
        transaction.call(
            "pending_embeds:audit",
            lambda conn: record_migration_audit(conn, MIGRATION_ID),
        )
    return AlreadyAudited(MIGRATION_ID, TARGET_VERSION)


register(Migration(id=MIGRATION_ID, target_version=TARGET_VERSION, upgrade=_upgrade))
