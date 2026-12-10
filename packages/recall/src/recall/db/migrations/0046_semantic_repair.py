"""Add the sparse semantic repair queue and the resumable audit cursor."""

from __future__ import annotations

import duckdb

from recall.db.lease import DbLease
from recall.db.migrations import AlreadyAudited, Migration, record_migration_audit, register
from recall.db.repair import require_schema_fence

MIGRATION_ID = "0046_semantic_repair"
REQUIRED_VERSION = 45
TARGET_VERSION = 46


def _upgrade(lease: DbLease) -> bool | AlreadyAudited:
    from recall.db.schema import get_schema_version, set_schema_version_to
    from recall.db.semantic_repair import SEMANTIC_REPAIR_QUEUE_DDL

    def apply(conn: duckdb.DuckDBPyConnection) -> bool:
        version = get_schema_version(conn)
        if version < REQUIRED_VERSION:
            return False
        require_schema_fence(conn)
        if version == REQUIRED_VERSION:
            conn.execute(SEMANTIC_REPAIR_QUEUE_DDL)
            conn.execute(
                "ALTER TABLE runtime_state "
                "ADD COLUMN IF NOT EXISTS semantic_audit_version INTEGER DEFAULT 0"
            )
            conn.execute(
                "ALTER TABLE runtime_state ADD COLUMN IF NOT EXISTS semantic_audit_cursor TEXT"
            )
            set_schema_version_to(conn, TARGET_VERSION)
        record_migration_audit(conn, MIGRATION_ID)
        return True

    with lease.transaction("migration:0046") as transaction:
        applied = transaction.call(MIGRATION_ID, apply)
    return AlreadyAudited(MIGRATION_ID, TARGET_VERSION) if applied else False


register(Migration(id=MIGRATION_ID, target_version=TARGET_VERSION, upgrade=_upgrade))
