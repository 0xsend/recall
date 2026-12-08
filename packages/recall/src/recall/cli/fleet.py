"""Fleet status diagnostic and read-only aggregate query adapters.

Imports services for client orchestration only (no local DuckDB). Allowed by
tests/test_cli/test_cli_import_lint.py for the same reason as daemon.py.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer

from recall.cli.contract import (
    CliError,
    Cta,
    ErrorCode,
    OutputFormat,
    emit_data,
    emit_data_with_cta,
    emit_error,
    resolve_output_format,
    resolve_output_format_early,
)
from recall.core.fleet import (
    FleetConfig,
    FleetConfigError,
    default_fleet_path,
    load_fleet_config,
)
from recall.core.fleet_page import FLEET_PAGE_VERSION, FleetCoverage, FleetPage
from recall.core.host_text import HostMessage, HostText, format_host
from recall.core.types import Role, Source
from recall.services.fleet_transport import fleet_status

app = typer.Typer(help="Diagnose inventory SSH routes to edge daemons")


def _config_error(error: FleetConfigError) -> CliError:
    return CliError(
        code=ErrorCode.VALIDATION,
        message=error.host_message.raw(),
        exit_code=2,
        host_message=error.host_message,
    )


def _load_inventory(fleet_config: str | None) -> FleetConfig:
    path = Path(fleet_config).expanduser() if fleet_config else default_fleet_path()
    try:
        config = load_fleet_config(path)
    except FleetConfigError as err:
        raise _config_error(err) from err
    return config


def _query(
    fleet_config: str | None,
    *,
    inventory_only: bool = False,
    host: str | None = None,
    census: bool = False,
):
    from recall.core.read_scope import bind_aggregate
    from recall.services.fleet_endpoints import FleetExecutor

    inventory = _load_inventory(fleet_config)
    try:
        executor = FleetExecutor(
            inventory, inventory_only=inventory_only, selector=host, census=census
        )
    except FleetConfigError as err:
        raise _config_error(err) from err
    bind_aggregate(executor.local_read)
    return executor


def _emit_skips(errors: list[dict[str, str]]) -> None:
    for err in errors:
        typer.echo(
            f"fleet: skip {format_host(err.get('name', 'None'))}: {err.get('error')}", err=True
        )


def _require_any_ok(hosts_ok: int, *, verb: str) -> None:
    if hosts_ok == 0:
        raise CliError(
            code=ErrorCode.RUNTIME,
            message=f"fleet {verb}: all hosts failed",
            exit_code=1,
        )


def run_fleet_stats(
    *,
    source: str | None,
    since: str | None,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> dict[str, object]:
    """Resolved endpoint overview stats; emit skip warnings on stderr."""
    from recall.services.fleet_stats import fleet_stats_overview

    executor = _query(fleet_config, inventory_only=fleet_inventory_only)
    result = fleet_stats_overview(executor, source=source, since=since)
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="stats")
    return result.stats  # type: ignore[return-value]


def run_fleet_stats_tools(
    *,
    source: str | None,
    since: str | None,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> list[dict[str, object]]:
    """Resolved endpoint tool usage breakdown; emit skip warnings on stderr."""
    from recall.services.fleet_stats import fleet_stats_tools

    executor = _query(fleet_config, inventory_only=fleet_inventory_only)
    result = fleet_stats_tools(executor, source=source, since=since)
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="stats tools")
    return result.rows  # type: ignore[return-value]


def run_fleet_stats_bash(
    *,
    suggest: bool,
    source: str | None,
    since: str | None,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> list[dict[str, object]] | dict[str, object]:
    """Resolved endpoint bash breakdown or suggestions; emit skip warnings on stderr."""
    from recall.services.fleet_stats import FleetBashSuggestionsResult, fleet_stats_bash

    executor = _query(fleet_config, inventory_only=fleet_inventory_only)
    result = fleet_stats_bash(executor, suggest=suggest, source=source, since=since)
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="stats bash")
    if isinstance(result, FleetBashSuggestionsResult):
        return result.payload  # type: ignore[return-value]
    return result.rows  # type: ignore[return-value]


def run_fleet_stats_tokens(
    *,
    source: str | None,
    since: str | None,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> list[dict[str, object]]:
    """Resolved endpoint token usage by repository; emit skip warnings on stderr."""
    from recall.services.fleet_stats import fleet_stats_tokens

    executor = _query(fleet_config, inventory_only=fleet_inventory_only)
    result = fleet_stats_tokens(executor, source=source, since=since)
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="stats tokens")
    return result.rows  # type: ignore[return-value]


def run_fleet_stats_usage(
    *,
    source: str | None = None,
    since: str | None,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> list[dict[str, object]]:
    """Resolved endpoint usage; emit skip warnings on stderr."""
    from recall.services.fleet_usage import fleet_stats_usage

    executor = _query(fleet_config, inventory_only=fleet_inventory_only)
    result = fleet_stats_usage(executor, source=source, since=since)
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="stats usage")
    return result.rows  # type: ignore[return-value]


def run_fleet_stats_skills(
    *,
    since: str | None,
    sources: tuple[Source, ...],
    fleet_config: str | None,
) -> dict[str, object]:
    """Fail-closed endpoint query for the skill census."""
    from recall.services.fleet_skills import fleet_stats_skills

    executor = _query(fleet_config, census=True)
    result = fleet_stats_skills(
        executor,
        since=since,
        sources=sources,
    )
    if result.payload is None:
        _emit_skips(list(result.errors))
        parts: list[str | HostText] = ["fleet stats skills incomplete: "]
        for index, error in enumerate(result.errors):
            if index:
                parts.append("; ")
            parts.extend(
                [HostText(value=error.get("name", "None")), ": ", error.get("error", "None")]
            )
        message = HostMessage(parts=tuple(parts))
        raise CliError(
            code=ErrorCode.RUNTIME,
            message=message.raw(),
            exit_code=1,
            host_message=message,
        )
    return result.payload


def validate_coverage_output(*, fleet: bool, output_format: OutputFormat) -> None:
    if not fleet:
        raise ValueError("--with-coverage requires --fleet")
    if output_format == OutputFormat.TEXT:
        raise ValueError(
            "--with-coverage requires structured output. Use --format json, jsonl, or toon"
        )


def _fleet_page(rows: list[dict[str, Any]], coverage: FleetCoverage) -> FleetPage:
    return {
        "schema_version": FLEET_PAGE_VERSION,
        "watching": None,
        "sessions": rows,
        "next_cursor": None,
        "coverage": coverage,
    }


def emit_query_rows(
    rows: list[dict[str, Any]],
    ctas: list[Cta],
    *,
    coverage: FleetCoverage | None,
    output_format: OutputFormat,
    include_cta: bool,
    fields: tuple[str, ...] | None,
    allowed_fields: set[str] | None,
) -> None:
    emit_data_with_cta(
        _fleet_page(rows, coverage) if coverage is not None else rows,
        ctas,
        output_format=output_format,
        include_cta=include_cta,
        fields=fields,
        allowed_fields=allowed_fields,
        projection_target="sessions" if coverage is not None else None,
    )


def emit_omitted_rows(coverage: FleetCoverage | None) -> None:
    if coverage is None or not coverage["truncated"]:
        return
    omitted = coverage["received"] - coverage["returned"]
    noun = "row" if omitted == 1 else "rows"
    typer.echo(f"note: fleet merge omitted {omitted} received {noun}", err=True)


def run_fleet_list(
    *,
    since: str | None,
    source: str | None,
    project: str | None,
    host: str | None,
    limit: int,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
    subagents: bool = False,
) -> tuple[list[dict[str, Any]], str | None, FleetCoverage]:
    from recall.services.fleet_query import fleet_list

    executor = _query(fleet_config, inventory_only=fleet_inventory_only, host=host)
    result = fleet_list(
        executor,
        since=since,
        source=source,
        project=project,
        limit=limit,
        subagents=subagents,
    )
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="list")
    top_endpoint = result.endpoints[0].raw() if result.endpoints else None
    return result.rows, top_endpoint, result.coverage


def run_fleet_live(
    *,
    include_idle: bool,
    source: str | None,
    project: str | None,
    host: str | None,
    limit: int,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> FleetPage:
    from recall.services.fleet_query import fleet_live

    executor = _query(fleet_config, inventory_only=fleet_inventory_only, host=host)
    result = fleet_live(
        executor,
        include_idle=include_idle,
        source=source,
        project=project,
        limit=limit,
    )
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="live")
    return _fleet_page(result.rows, result.coverage)


def run_fleet_search(
    *,
    query: str,
    tool: str | None,
    source: str | None,
    mode: str | None,
    roles: tuple[Role, ...] | None = None,
    project: str | None = None,
    since: str | None = None,
    host: str | None = None,
    per_session: int | None = None,
    limit: int,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> tuple[list[dict[str, Any]], str | None, FleetCoverage]:
    from recall.services.fleet_query import fleet_search

    executor = _query(fleet_config, inventory_only=fleet_inventory_only, host=host)
    result = fleet_search(
        executor,
        query=query,
        tool=tool,
        source=source,
        mode=mode,
        roles=roles,
        project=project,
        since=since,
        per_session=per_session,
        limit=limit,
    )
    _emit_skips(result.errors)
    _require_any_ok(result.hosts_ok, verb="search")
    top_endpoint = result.endpoints[0].raw() if result.endpoints else None
    return result.rows, top_endpoint, result.coverage


def run_fleet_show(
    *,
    session_id: str,
    host: str | None,
    tools: bool,
    message_limit: int | None,
    fleet_config: str | None,
    fleet_inventory_only: bool = False,
) -> tuple[dict[str, object], str | None]:
    from recall.services.fleet_query import fleet_show

    executor = _query(fleet_config, inventory_only=fleet_inventory_only, host=host)
    result = fleet_show(
        executor,
        session_id=session_id,
        tools=tools,
        message_limit=message_limit,
    )
    _emit_skips(result.errors)
    if result.ambiguous_hosts:
        parts: list[str | HostText] = [f"session {session_id!r} found on multiple hosts ("]
        for index, name in enumerate(result.ambiguous_hosts):
            if index:
                parts.append(", ")
            parts.append(HostText(value=name))
        parts.append("); pass --host <name> to disambiguate")
        message = HostMessage(parts=tuple(parts))
        raise CliError(
            code=ErrorCode.VALIDATION,
            message=message.raw(),
            exit_code=2,
            host_message=message,
        )
    if result.session is None:
        raise CliError(
            code=ErrorCode.NOT_FOUND,
            message=f"session not found on fleet: {session_id}",
            exit_code=1,
        )
    endpoint = result.endpoint.raw() if result.endpoint is not None else None
    return result.session, endpoint  # type: ignore[return-value]


@app.command("status")
def status_command(
    ctx: typer.Context,
    config: str | None = typer.Option(
        None,
        "--config",
        help="Fleet inventory TOML (default: ~/.config/recall/fleet.toml)",
    ),
    format_name: str | None = typer.Option(
        None, "--format", help="Output format: auto, text, json, jsonl, toon"
    ),
    json_output: bool = typer.Option(False, "--json", help="JSON output"),
) -> None:
    """Probe each inventory host: reachability, binary/daemon version, drift."""
    output_format = resolve_output_format_early(
        ctx,
        json_output=json_output,
        format_name=format_name,
        raw_params=None,
    )
    try:
        output_format = resolve_output_format(json_output=json_output, format_name=format_name)
    except ValueError as err:
        emit_error(
            CliError(code=ErrorCode.VALIDATION, message=str(err), exit_code=2),
            output_format=output_format,
        )
        raise typer.Exit(code=2) from None
    path = Path(config).expanduser() if config else default_fleet_path()
    try:
        fleet_config = load_fleet_config(path)
    except FleetConfigError as err:
        err_format = output_format if output_format != OutputFormat.TEXT else OutputFormat.JSON
        emit_error(
            _config_error(err),
            output_format=err_format,
        )
        raise typer.Exit(code=2) from None

    rows = fleet_status(fleet_config.hosts)
    payload = [asdict(row) for row in rows]

    if output_format != OutputFormat.TEXT:
        emit_data(payload, output_format=output_format)
        return

    if not fleet_config.hosts:
        typer.echo(f"No fleet hosts configured ({path}). Add [[host]] entries to fleet.toml.")
        return

    for row in rows:
        if row.ok:
            drift = (
                "drift"
                if row.version_drift is True
                else ("ok" if row.version_drift is False else "unknown")
            )
            daemon = row.daemon_version or "?"
            binary = row.binary_version or "?"
            line = f"{row.name}\t{row.ssh}\tok\tbinary={binary}\tdaemon={daemon}\t{drift}"
            if row.error:
                line += f"\tnote={row.error}"
            typer.echo(line)
        else:
            typer.echo(f"{row.name}\t{row.ssh}\tFAIL\t{row.error or 'unreachable'}")
