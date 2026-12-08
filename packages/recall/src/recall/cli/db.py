"""`recall db` -- local DuckDB index maintenance (REQ-RESIL-017, REQ-RESIL-018).

Like `compact`, these commands own local database access instead of routing
through the RPC client: `rebuild-indexes` must run while the daemon is stopped
(it needs the exclusive DuckDB lock), and `check-indexes` falls back to a
read-only local probe when no daemon is serving.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import duckdb
import typer

from recall.cli.contract import (
    CliError,
    ErrorCode,
    OutputFormat,
    emit_data,
    emit_error,
    parse_fields,
    parse_params,
    project_fields,
    resolve_int_param,
    resolve_output_format_early,
    resolve_output_format_from_params,
    resolve_param,
    validate_structured_fields,
)
from recall.cli.manifest import output_fields_for
from recall.cli.rpc import DaemonUnreachableError, rpc_call_or_error
from recall.core.config import AppConfig
from recall.core.schema_version import SchemaTooNewError
from recall.db import RecallLockError, advisory_lock, connect_readonly, is_lock_conflict
from recall.db.lease import StandaloneLifetime, owned_connection
from recall.db.maintenance import (
    PROBE_SAMPLE_DEFAULT,
    PROBE_SAMPLE_MAX,
    IndexRebuildResult,
    probe_index_divergence,
)
from recall.db.ownership import (
    DatabaseOwnershipBusyError,
    DatabaseOwnershipError,
    offline_writer_ownership,
)
from recall.db.pending_embeds import PendingBackfillBudgetError
from recall.services.move_census import MoveCensus, census_moved_duplicates
from recall.services.moves import MovedDuplicate, apply_moved_duplicates
from recall.services.recovery_admission import RecoveryAdmission
from recall.services.repair_progress import repair_in_progress_notice, repair_lock_message
from recall.services.self_repair import DaemonStartupRefused

app = typer.Typer(help="Local database maintenance commands")

REBUILD_PARAM_TYPES = {
    "oracle": "string",
    "fields": "string",
    "format": "string",
    "json": "boolean",
}

CHECK_PARAM_TYPES = {
    "sample": "integer",
    "fields": "string",
    "format": "string",
    "json": "boolean",
}

SUPERSEDE_PARAM_TYPES = {
    "apply": "boolean",
    "fields": "string",
    "format": "string",
    "json": "boolean",
}

SUPERSEDE_DAEMON_MESSAGE = (
    "cannot supersede moved transcripts while another process holds the database "
    "(usually the recall daemon); arrange a separately authorized shutdown of "
    "this database owner, then rerun. Installed-service stop commands can target "
    "production even when this command uses a scratch data directory."
)

DAEMON_HOLDS_DB_MESSAGE = (
    "cannot rebuild indexes while another process holds the database "
    "(usually the recall daemon); run `recall daemon stop`, rerun this command, "
    "then `recall daemon start`"
)

READONLY_BLOCKED_MESSAGE = (
    "cannot open the database read-only while another process holds it; "
    "if the daemon is running, `recall daemon status` carries its startup probe, "
    "or run `recall daemon stop` first"
)


@app.command("rebuild-indexes")
def rebuild_indexes_command(
    ctx: typer.Context,
    oracle: Annotated[
        Path | None,
        typer.Option(
            "--oracle",
            help=(
                "Matching saved pre-attempt oracle directory when the pinned reference "
                "is unavailable"
            ),
        ),
    ] = None,
    format_name: str | None = typer.Option(
        None,
        "--format",
        help="Output format: auto, text, json, jsonl, toon",
    ),
    fields: str | None = typer.Option(None, "--fields", help="Project structured output fields"),
    json_output: bool = typer.Option(False, "--json", help="JSON output"),
    params: str | None = typer.Option(None, "--params", help="Raw JSON input payload"),
) -> None:
    """Rebuild offline and verify saved content/keywords before releasing recovery."""
    output_format = resolve_output_format_early(
        ctx,
        json_output=json_output,
        format_name=format_name,
        raw_params=params,
    )
    try:
        payload = parse_params(params, allowed=set(REBUILD_PARAM_TYPES), types=REBUILD_PARAM_TYPES)
        output_format = resolve_output_format_from_params(
            ctx,
            payload,
            json_output=json_output,
            format_name=format_name,
        )
        fields_value = parse_fields(resolve_param(ctx, payload, "fields", fields))
        validate_structured_fields(output_format=output_format, fields=fields_value)

        if fields_value:
            project_fields(
                {}, fields=fields_value, allowed_fields=output_fields_for("db rebuild-indexes")
            )
        oracle_value = resolve_param(ctx, payload, "oracle", oracle)
        result = _rebuild_indexes_locally(
            AppConfig.load(),
            external_oracle=None
            if oracle_value is None
            else Path(oracle_value).expanduser().resolve(),
        )
        if output_format == OutputFormat.TEXT:
            _emit_rebuild_text(result)
        else:
            emit_data(
                _rebuild_payload(result),
                output_format=output_format,
                fields=fields_value,
                allowed_fields=output_fields_for("db rebuild-indexes"),
            )
    except CliError as err:
        emit_error(err, output_format=output_format)
        raise typer.Exit(code=err.exit_code) from None
    except ValueError as err:
        emit_error(
            CliError(code=ErrorCode.VALIDATION, message=str(err), exit_code=2),
            output_format=output_format,
        )
        raise typer.Exit(code=2) from None


@app.command("check-indexes")
def check_indexes_command(
    ctx: typer.Context,
    sample: int = typer.Option(
        PROBE_SAMPLE_DEFAULT,
        "--sample",
        help=f"Recent keys to probe per index (1-{PROBE_SAMPLE_MAX})",
    ),
    format_name: str | None = typer.Option(
        None,
        "--format",
        help="Output format: auto, text, json, jsonl, toon",
    ),
    fields: str | None = typer.Option(None, "--fields", help="Project structured output fields"),
    json_output: bool = typer.Option(False, "--json", help="JSON output"),
    params: str | None = typer.Option(None, "--params", help="Raw JSON input payload"),
) -> None:
    """Probe index/table divergence; exit 1 when any sampled key diverges (REQ-RESIL-018)."""
    output_format = resolve_output_format_early(
        ctx,
        json_output=json_output,
        format_name=format_name,
        raw_params=params,
    )
    try:
        payload = parse_params(params, allowed=set(CHECK_PARAM_TYPES), types=CHECK_PARAM_TYPES)
        output_format = resolve_output_format_from_params(
            ctx,
            payload,
            json_output=json_output,
            format_name=format_name,
        )
        sample = resolve_int_param(ctx, payload, "sample", sample)
        if not 1 <= sample <= PROBE_SAMPLE_MAX:
            raise ValueError(f"--sample must be between 1 and {PROBE_SAMPLE_MAX}, got {sample}")
        fields_value = parse_fields(resolve_param(ctx, payload, "fields", fields))
        validate_structured_fields(output_format=output_format, fields=fields_value)

        report = _probe_indexes(sample)
        if output_format == OutputFormat.TEXT:
            _emit_probe_text(report)
        else:
            emit_data(
                report,
                output_format=output_format,
                fields=fields_value,
                allowed_fields=output_fields_for("db check-indexes"),
            )
    except CliError as err:
        emit_error(err, output_format=output_format)
        raise typer.Exit(code=err.exit_code) from None
    except ValueError as err:
        emit_error(
            CliError(code=ErrorCode.VALIDATION, message=str(err), exit_code=2),
            output_format=output_format,
        )
        raise typer.Exit(code=2) from None

    if _diverged_count(report) > 0:
        raise typer.Exit(code=1)


def _daemon_holds_message(config: AppConfig) -> str:
    """Explain why the current database owner prevents an offline rebuild."""
    notice = repair_in_progress_notice(config)
    if notice is None:
        return DAEMON_HOLDS_DB_MESSAGE
    return f"{notice}. An offline rebuild would race the repair."


@contextmanager
def _translate_writer_lock_errors(held_message: Callable[[], str]) -> Generator[None, None, None]:
    """Translate lock failures after the guarded operation has unwound."""
    try:
        yield
    except (RecallLockError, DatabaseOwnershipBusyError) as err:
        raise CliError(code=ErrorCode.RUNTIME, message=held_message(), exit_code=2) from err
    except DatabaseOwnershipError as err:
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=2) from err


def _rebuild_indexes_locally(
    config: AppConfig, *, external_oracle: Path | None = None
) -> IndexRebuildResult:
    """Rebuild under the advisory lock and the exclusive DuckDB lock.

    Both locks are held by a running daemon; either failing means the daemon
    (or another indexer) owns the database, and the operator must stop it
    rather than have this command race the writer.
    """
    from recall.services.manual_repair import ManualRepair

    try:
        with _translate_writer_lock_errors(lambda: _daemon_holds_message(config)):
            return ManualRepair(config, external_oracle=external_oracle).execute()
    except (SchemaTooNewError, PendingBackfillBudgetError) as err:
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=1) from err
    except DaemonStartupRefused as err:
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=err.exit_code) from err
    except duckdb.IOException as err:
        if is_lock_conflict(err):
            raise CliError(
                code=ErrorCode.RUNTIME, message=_daemon_holds_message(config), exit_code=2
            ) from None
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=2) from err


def _probe_indexes(sample: int) -> dict[str, Any]:
    """Use a local read-only probe only when the daemon is unreachable."""
    try:
        report = rpc_call_or_error("recall.check_indexes", {"sample": sample}, auto_fork=False)
    except DaemonUnreachableError:
        return _probe_indexes_locally(AppConfig.load(), sample)
    if not isinstance(report, dict):
        raise CliError(
            code=ErrorCode.RUNTIME,
            message=f"daemon returned an unexpected check_indexes payload: {type(report).__name__}",
            exit_code=2,
        )
    return report


def _probe_indexes_locally(config: AppConfig, sample: int) -> dict[str, Any]:
    try:
        conn = connect_readonly(config)
    except SchemaTooNewError as err:
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=1) from err
    except duckdb.IOException as err:
        if is_lock_conflict(err):
            raise CliError(
                code=ErrorCode.RUNTIME,
                message=repair_lock_message(config, READONLY_BLOCKED_MESSAGE),
                exit_code=2,
            ) from None
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=2) from err
    try:
        return probe_index_divergence(conn, sample=sample).to_payload()
    finally:
        conn.close()


def _rebuild_payload(result: IndexRebuildResult) -> dict[str, Any]:
    return {
        "dropped": result.dropped,
        "created": result.created,
        "healed": list(result.healed),
        "elapsed_seconds": result.elapsed_seconds,
    }


def _emit_rebuild_text(result: IndexRebuildResult) -> None:
    typer.echo(
        f"Rebuilt {result.created} index(es): dropped {result.dropped}, "
        f"healed {len(result.healed)} in {result.elapsed_seconds:.2f}s"
    )
    for name in result.healed:
        typer.echo(f"  healed missing index: {name}")


def _diverged_count(report: dict[str, Any]) -> int:
    count = report.get("diverged_count")
    if isinstance(count, int):
        return count
    diverged = report.get("diverged")
    return len(diverged) if isinstance(diverged, list) else 0


def _emit_probe_text(report: dict[str, Any]) -> None:
    completeness = "complete" if report.get("complete", True) else "incomplete (budget exhausted)"
    typer.echo(
        f"Index probe: {report.get('indexes_probed', 0)} index(es), "
        f"{report.get('samples_checked', 0)} key(s) checked, "
        f"{report.get('samples_unverifiable', 0)} unverifiable, {completeness} "
        f"in {float(report.get('elapsed_seconds', 0.0)):.2f}s"
    )
    diverged = report.get("diverged")
    if not isinstance(diverged, list) or not diverged:
        typer.echo("No index/table divergence detected.")
        return
    typer.echo(f"Diverged keys ({len(diverged)}):")
    for entry in diverged:
        if not isinstance(entry, dict):
            continue
        typer.echo(
            f"  {entry.get('table')}.{entry.get('column')} = {entry.get('key')!r}: "
            f"index={entry.get('index_count')} full_scan={entry.get('full_count')}"
        )
    typer.echo(
        "The ART index disagrees with the table. Run `recall daemon stop`, then "
        "`recall db rebuild-indexes`, then `recall daemon start`."
    )


@app.command("supersede-moved")
def supersede_moved_command(
    ctx: typer.Context,
    apply: bool = typer.Option(
        False,
        "--apply",
        help="Remove superseded rows; requires explicit RECALL_DATA_DIR. Default: report only",
    ),
    format_name: str | None = typer.Option(
        None,
        "--format",
        help="Output format: auto, text, json, jsonl, toon",
    ),
    fields: str | None = typer.Option(None, "--fields", help="Project structured output fields"),
    json_output: bool = typer.Option(False, "--json", help="JSON output"),
    params: str | None = typer.Option(None, "--params", help="Raw JSON input payload"),
) -> None:
    """Report or explicitly repair historical moved transcripts (REQ-INDEX-027)."""
    output_format = resolve_output_format_early(
        ctx,
        json_output=json_output,
        format_name=format_name,
        raw_params=params,
    )
    try:
        payload = parse_params(
            params, allowed=set(SUPERSEDE_PARAM_TYPES), types=SUPERSEDE_PARAM_TYPES
        )
        output_format = resolve_output_format_from_params(
            ctx,
            payload,
            json_output=json_output,
            format_name=format_name,
        )
        fields_value = parse_fields(resolve_param(ctx, payload, "fields", fields))
        validate_structured_fields(output_format=output_format, fields=fields_value)
        apply_value = bool(resolve_param(ctx, payload, "apply", apply))
        if apply_value and not os.environ.get("RECALL_DATA_DIR", "").strip():
            raise ValueError(
                "--apply requires an explicit RECALL_DATA_DIR naming the owned backup-copy "
                "data directory; run the report-only form there first. Production repair "
                "requires separate per-host authorization."
            )
        if fields_value is not None:
            # Reject bad fields before any work is committed, not after.
            project_fields(
                {"applied": False, "superseded": 0, "moves": []},
                fields=fields_value,
                allowed_fields=output_fields_for("db supersede-moved"),
            )

        plans, census, superseded = _supersede_moved_locally(AppConfig.load(), apply=apply_value)
    except CliError as err:
        emit_error(err, output_format=output_format)
        raise typer.Exit(code=err.exit_code) from None
    except ValueError as err:
        emit_error(
            CliError(code=ErrorCode.VALIDATION, message=str(err), exit_code=2),
            output_format=output_format,
        )
        raise typer.Exit(code=2) from None

    result = {
        "applied": apply_value,
        "superseded": superseded,
        "census": {
            **{key: value for key, value in census.payload().items() if key != "pairs"},
            "phase": "pre_apply" if apply_value else "report",
        },
        "pairs": list(census.pairs),
        "moves": [
            {
                "predecessor_path": plan.predecessor_path,
                "successor_path": plan.successor_path,
            }
            for plan in plans
        ],
    }
    if output_format == OutputFormat.TEXT:
        verb = "Superseded" if apply_value else "Would supersede"
        typer.echo(f"{verb} {len(plans)} moved transcript row(s)")
        for plan in plans:
            typer.echo(f"  {plan.predecessor_path} -> {plan.successor_path}")
        census_label = "Pre-apply census" if apply_value else "Census"
        typer.echo(
            f"{census_label}: {census.duplicate_key_groups} repeated key group(s), "
            f"{census.excess_rows} extra row(s); candidate classes may overlap"
        )
        typer.echo(
            f"  local sessions: {census.sessions} of {census.total_sessions}; "
            f"excluded sessions: {census.excluded_sessions}"
        )
        for name, count in census.classes.items():
            typer.echo(f"  {name}: {count} group(s)")
        typer.echo(
            f"  missing timestamp: {census.timestamp_less_sessions} session(s); "
            f"changed timestamp candidates: {len(census.changed_timestamp_candidates)} group(s)"
        )
        return
    emit_data(
        result,
        output_format=output_format,
        fields=fields_value,
        allowed_fields=output_fields_for("db supersede-moved"),
    )


def _supersede_moved_locally(
    config: AppConfig, *, apply: bool
) -> tuple[list[MovedDuplicate], MoveCensus, int]:
    """Plan under the database locks; apply only when asked.

    Planning also takes the exclusive locks: a plan made beside a live writer
    could be stale by the time anyone acts on it.
    """
    from recall.core.types import default_session_host

    try:
        lifetime = StandaloneLifetime()
        admission = RecoveryAdmission(config, lifetime)
        with (
            _translate_writer_lock_errors(lambda: SUPERSEDE_DAEMON_MESSAGE),
            offline_writer_ownership(config),
            advisory_lock(config.lock_path),
            owned_connection(
                lifetime,
                "supersede",
                lambda: admission.open_preserving(read_only=not apply),
            ) as lease,
        ):
            plans, census = lease.call(
                "supersede_plan",
                lambda conn: census_moved_duplicates(conn, host=default_session_host()),
            )
            superseded = 0
            if apply:
                from recall.db.schema import SCHEMA_VERSION, ensure_schema_on, get_schema_version

                version = lease.call("supersede_schema_version", get_schema_version)
                if version is None or version < SCHEMA_VERSION:
                    ensure_schema_on(lease, embed_dim=config.embedding.dimensions, lenient=True)
                superseded = lease.call(
                    "supersede_apply",
                    lambda conn: apply_moved_duplicates(conn, plans, queue_sidecar_deletes=False),
                )
    except DaemonStartupRefused as error:
        raise CliError(
            code=ErrorCode.RUNTIME, message=str(error), exit_code=error.exit_code
        ) from error
    except (SchemaTooNewError, PendingBackfillBudgetError) as err:
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=1) from err
    except duckdb.IOException as err:
        if is_lock_conflict(err):
            raise CliError(
                code=ErrorCode.RUNTIME, message=SUPERSEDE_DAEMON_MESSAGE, exit_code=2
            ) from None
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=2) from err
    except duckdb.Error as err:
        raise CliError(code=ErrorCode.RUNTIME, message=str(err), exit_code=2) from err
    return plans, census, superseded
