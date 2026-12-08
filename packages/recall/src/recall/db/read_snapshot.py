"""Read snapshots that never outlive a failed statement.

DuckDB aborts an open transaction when a statement fails during execution (out
of memory, a conversion error, `error()`): every later statement then fails
with "Current transaction is aborted" until ROLLBACK, and COMMIT silently
discards it. A read that catches such an error and keeps querying therefore
either fails later with that opaque message or commits a partial snapshot.
"""

from __future__ import annotations

from collections.abc import Callable

import duckdb

from recall.db.lease import DbLease, StandaloneLifetime

# DuckDB raises these while binding, before execution, so an open transaction
# stays usable after them. They are what an older schema raises for a missing
# table or column, which a read-only open cannot migrate. Reads that degrade on
# an older schema catch exactly these; every execution failure propagates.
SCHEMA_MISMATCH_ERRORS = (duckdb.CatalogException, duckdb.BinderException)


class AbortedReadSnapshotError(RuntimeError):
    """A read returned normally from inside a transaction a failed statement aborted."""


def read_snapshot[T](
    conn: duckdb.DuckDBPyConnection, read: Callable[[duckdb.DuckDBPyConnection], T]
) -> T:
    """Run `read` in one transaction; roll back on any exception.

    A read that swallowed an execution failure is a defect in that read. It
    fails here, by name, instead of committing whatever the read had gathered.
    """
    with StandaloneLifetime().lease(conn) as lease:
        return read_snapshot_on(lease, lambda active: active.call("snapshot:read", read))


def _ensure_syntactic_error_policy(conn: duckdb.DuckDBPyConnection) -> None:
    rows = conn.execute(
        "SELECT current_setting('default_transaction_invalidation_policy')"
    ).fetchall()
    if not rows or rows[0][0] != "SYNTACTIC_ERRORS_DO_NOT_INVALIDATE":
        conn.execute(
            "SET default_transaction_invalidation_policy = 'SYNTACTIC_ERRORS_DO_NOT_INVALIDATE'"
        )


def read_snapshot_on[T](lease: DbLease, read: Callable[[DbLease], T]) -> T:
    lease.call("read_snapshot:policy", _ensure_syntactic_error_policy)
    with lease.transaction("read_snapshot"):
        result = read(lease)
        try:
            lease.call("read_snapshot:check", lambda conn: conn.execute("SELECT 1").fetchone())
        except duckdb.TransactionException as err:
            raise AbortedReadSnapshotError(
                "read snapshot ended inside an aborted transaction: a read swallowed a "
                "DuckDB execution error"
            ) from err
        return result
