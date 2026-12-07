from __future__ import annotations

from typing import Any, cast

import typer

from recall.cli.contract import (
    CliError,
    ErrorCode,
    OutputFormat,
    emit_error,
    parse_fields,
    parse_params,
    render_cta_hints,
    resolve_bool_param,
    resolve_int_param,
    resolve_output_format_early,
    resolve_output_format_from_params,
    resolve_param,
    validate_source,
    validate_structured_fields,
)
from recall.cli.cta import cta_for_list
from recall.cli.fleet import emit_omitted_rows, emit_query_rows, validate_coverage_output
from recall.cli.fleet_help import FLEET_COVERAGE_HELP, FLEET_QUERY_HELP, INVENTORY_ONLY_HELP
from recall.cli.manifest import output_fields_for
from recall.cli.rpc import rpc_call_or_error
from recall.cli.status_notices import render_status_notice
from recall.cli.utils import format_datetime, with_fleet_host
from recall.core.fleet_page import FleetCoverage
from recall.core.types import SOURCE_HELP


def command(
    ctx: typer.Context,
    source: str | None = typer.Option(None, "--source", help=SOURCE_HELP),
    since: str | None = typer.Option(None, "--since", help="Time window (7d, 24h, 2024-01-01)"),
    project: str | None = typer.Option(None, "--project", help="Filter by git repo path"),
    session: str | None = typer.Option(
        None, "--session", help="Recall session ID, source session ID, or unique recall ID prefix"
    ),
    host: str | None = typer.Option(
        None,
        "--host",
        help=(
            "Local origin host filter; with --fleet, select an endpoint "
            "by canonical name or declared self alias"
        ),
    ),
    fleet: bool = typer.Option(False, "--fleet", help=FLEET_QUERY_HELP),
    with_coverage: bool = typer.Option(False, "--with-coverage", help=FLEET_COVERAGE_HELP),
    fleet_inventory_only: bool = typer.Option(
        False,
        "--fleet-inventory-only",
        help=INVENTORY_ONLY_HELP,
    ),
    fleet_config: str | None = typer.Option(
        None, "--fleet-config", help="Fleet inventory path (default: ~/.config/recall/fleet.toml)"
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum sessions to return"),
    subagents: bool = typer.Option(
        False, "--subagents", help="Also list subagent sessions under an indexed root session"
    ),
    format_name: str | None = typer.Option(
        None, "--format", help="Output format: auto, text, json, jsonl, toon"
    ),
    fields: str | None = typer.Option(None, "--fields", help="Project structured output fields"),
    json_output: bool = typer.Option(False, "--json", help="JSON output"),
    params: str | None = typer.Option(None, "--params", help="Raw JSON input payload"),
    cta: bool = typer.Option(False, "--cta", help="Include call-to-action suggestions"),
) -> None:
    output_format = resolve_output_format_early(
        ctx,
        json_output=json_output,
        format_name=format_name,
        raw_params=params,
    )
    try:
        payload = parse_params(
            params,
            allowed={
                "source",
                "since",
                "project",
                "host",
                "session",
                "fleet",
                "with_coverage",
                "fleet_inventory_only",
                "fleet_config",
                "limit",
                "subagents",
                "fields",
                "format",
                "json",
                "cta",
            },
            types={
                "source": "string",
                "since": "string",
                "project": "string",
                "host": "string",
                "session": "string",
                "fleet": "boolean",
                "with_coverage": "boolean",
                "fleet_inventory_only": "boolean",
                "fleet_config": "string",
                "limit": "integer",
                "subagents": "boolean",
                "fields": "string",
                "format": "string",
                "json": "boolean",
                "cta": "boolean",
            },
        )
        output_format = resolve_output_format_from_params(
            ctx,
            payload,
            json_output=json_output,
            format_name=format_name,
        )
        source = resolve_param(ctx, payload, "source", source)
        validate_source(source)
        since = resolve_param(ctx, payload, "since", since)
        project = resolve_param(ctx, payload, "project", project)
        host = resolve_param(ctx, payload, "host", host)
        session = resolve_param(ctx, payload, "session", session)
        fleet = resolve_bool_param(ctx, payload, "fleet", fleet)
        with_coverage = resolve_bool_param(ctx, payload, "with_coverage", with_coverage)
        if with_coverage:
            validate_coverage_output(fleet=fleet, output_format=output_format)
        fleet_inventory_only = resolve_bool_param(
            ctx,
            payload,
            "fleet_inventory_only",
            fleet_inventory_only,
        )
        if fleet_inventory_only and not fleet:
            raise ValueError("--fleet-inventory-only requires --fleet")
        fleet_config = resolve_param(ctx, payload, "fleet_config", fleet_config)
        limit = resolve_int_param(ctx, payload, "limit", limit)
        subagents = resolve_bool_param(ctx, payload, "subagents", subagents)
        cta = resolve_bool_param(ctx, payload, "cta", cta)
        if limit <= 0:
            raise ValueError("limit must be positive")
        fields_value = parse_fields(resolve_param(ctx, payload, "fields", fields))
        validate_structured_fields(
            output_format=output_format,
            fields=fields_value,
            allowed_fields=output_fields_for("list") if with_coverage else None,
            include_cta=cta if with_coverage else False,
        )

        if fleet and session is not None:
            raise ValueError("--session is not supported with --fleet list")

        top_endpoint: str | None = None
        fleet_coverage: FleetCoverage | None = None
        if fleet:
            from recall.cli.fleet import run_fleet_list

            sessions_raw, top_endpoint, fleet_coverage = run_fleet_list(
                since=since,
                source=source,
                project=project,
                host=host,
                limit=limit,
                subagents=subagents,
                fleet_config=fleet_config,
                fleet_inventory_only=fleet_inventory_only,
            )
        else:
            rpc_params: dict[str, object] = {"limit": limit}
            if source:
                rpc_params["source"] = source
            if since:
                rpc_params["since"] = since
            if project:
                rpc_params["project"] = project
            if host:
                rpc_params["host"] = host
            if session is not None:
                rpc_params["session"] = session
            if subagents:
                rpc_params["subagents"] = True

            # A distinct method fails closed on daemons that ignore unknown filters.
            method = "recall.list" if session is None else "recall.list_by_session"
            sessions_raw = rpc_call_or_error(method, rpc_params)
        sessions = cast(list[dict[str, Any]], sessions_raw)
        ctas = (
            cta_for_list(sessions, fleet=fleet, endpoint=top_endpoint)
            if (cta or output_format == OutputFormat.TEXT)
            else []
        )

        if output_format != OutputFormat.TEXT:
            # Warnings-only on stderr so agents using --json still see health
            # issues (version drift, bloat) without the human index-freshness
            # line (REQ-CLI-021/022, REQ-CLI-012).
            health_notice = render_status_notice(include_informational=False)
            if health_notice is not None:
                typer.echo(health_notice, err=True)
            emit_query_rows(
                sessions,
                ctas,
                coverage=fleet_coverage if with_coverage else None,
                output_format=output_format,
                include_cta=cta,
                fields=fields_value,
                allowed_fields=output_fields_for("list"),
            )
            return

        emit_omitted_rows(fleet_coverage)
        notice = render_status_notice()
        if notice is not None:
            typer.echo(notice, err=True)

        if not sessions:
            typer.echo("No sessions found.")
            render_cta_hints(ctas)
            return

        for row in sessions:
            started_raw = row.get("started_at")
            started = format_datetime(
                started_raw if isinstance(started_raw, (str, type(None))) else str(started_raw)
            )
            project_label = row.get("git_repo") or row.get("cwd") or "unknown"
            sid = row.get("id", "?")
            src = row.get("source", "?")
            msg_count = row.get("message_count", 0)
            tool_count = row.get("tool_count", 0)
            tree = _tree_label(row)
            typer.echo(
                with_fleet_host(
                    f"[{started}] {sid} ({src}) {project_label} "
                    f"messages={msg_count} tools={tool_count}{tree}",
                    row,
                    fleet=fleet,
                )
            )

        render_cta_hints(ctas)
    except CliError as err:
        emit_error(err, output_format=output_format)
        raise typer.Exit(code=err.exit_code) from None
    except ValueError as err:
        emit_error(
            CliError(code=ErrorCode.VALIDATION, message=str(err), exit_code=2),
            output_format=output_format,
        )
        raise typer.Exit(code=2) from None


def _tree_label(row: dict[str, Any]) -> str:
    """` subagents=N` on a root with linked sessions, ` root=<id>` on a linked one."""
    root = row.get("root_session_id")
    if isinstance(root, str):
        return f" root={root}"
    count = row.get("subagent_count")
    return f" subagents={count}" if isinstance(count, int) and count > 0 else ""
