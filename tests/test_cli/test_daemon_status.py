from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import datetime
from typing import Any

import pytest
from recall.cli.app import app
from typer.testing import CliRunner

# A bare epoch-seconds float such as "1789610011.5" — unreadable in text output.
_BARE_EPOCH = re.compile(r"\b\d{10}\.\d+\b")

_FTS_SIDECAR_FIELDS = {
    "fts_sidecar_enabled",
    "fts_sidecar_bootstrap_messages_processed",
    "fts_sidecar_bootstrap_tool_calls_processed",
    "fts_sidecar_bootstrap_messages_done",
    "fts_sidecar_bootstrap_tool_calls_done",
    "fts_sidecar_reconcile_pending_drained_messages",
    "fts_sidecar_reconcile_pending_drained_tool_calls",
    "fts_sidecar_reconcile_orphans_backfilled_messages",
    "fts_sidecar_reconcile_orphans_backfilled_tool_calls",
    "fts_sidecar_reconcile_ghosts_deleted_messages",
    "fts_sidecar_reconcile_ghosts_deleted_tool_calls",
    "fts_sidecar_reconcile_pending_remaining_messages",
    "fts_sidecar_reconcile_pending_remaining_tool_calls",
    "fts_sidecar_last_run_at",
    "fts_sidecar_error",
}


def _base_status(*, sidecar_enabled: bool = True) -> dict[str, Any]:
    return {
        "configured_scheduler": "auto",
        "scheduler": None,
        "installed": False,
        "command": "/tmp/recall daemon --once",
        "config_path": "/tmp/config.toml",
        "artifact_paths": [],
        "runtime_status": {},
        "mode": "poll",
        "resolved_mode": "poll",
        "daemon_version": None,
        "binary_version": "0.10.4",
        "version_drift": False,
        "debounce": 5,
        "fts_debounce": 10,
        "embed_phase_enabled": False,
        "embed_model_loaded": False,
        "embed_pending": 0,
        "last_fts_rebuild_failure_at": None,
        "last_fts_rebuild_failure_reason": None,
        "fts_rebuild_consecutive_failures": 0,
        "fts_rebuild_next_retry_at": None,
        "fts_sidecar_enabled": sidecar_enabled,
        "fts_sidecar_bootstrap_messages_processed": 7,
        "fts_sidecar_bootstrap_tool_calls_processed": 3,
        "fts_sidecar_bootstrap_messages_done": True,
        "fts_sidecar_bootstrap_tool_calls_done": True,
        "fts_sidecar_reconcile_pending_drained_messages": 1,
        "fts_sidecar_reconcile_pending_drained_tool_calls": 2,
        "fts_sidecar_reconcile_orphans_backfilled_messages": 3,
        "fts_sidecar_reconcile_orphans_backfilled_tool_calls": 4,
        "fts_sidecar_reconcile_ghosts_deleted_messages": 5,
        "fts_sidecar_reconcile_ghosts_deleted_tool_calls": 6,
        "fts_sidecar_reconcile_pending_remaining_messages": 0,
        "fts_sidecar_reconcile_pending_remaining_tool_calls": 0,
        "fts_sidecar_last_run_at": "2026-05-28T15:30:00+00:00",
        "fts_sidecar_error": None,
    }


@pytest.fixture(autouse=True)
def _status_notice_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "recall.cli.daemon.AppConfig.load",
        lambda: type("Config", (), {"daemon": type("Daemon", (), {"interval": 300})()})(),
    )


def test_daemon_status_json_includes_fts_sidecar_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: _base_status(sidecar_enabled=True),
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert _FTS_SIDECAR_FIELDS.issubset(payload)
    assert payload["fts_sidecar_enabled"] is True
    assert payload["fts_sidecar_bootstrap_messages_processed"] == 7
    assert payload["fts_sidecar_reconcile_pending_drained_tool_calls"] == 2
    assert payload["last_fts_rebuild_failure_at"] is None
    assert payload["last_fts_rebuild_failure_reason"] is None
    assert payload["fts_rebuild_consecutive_failures"] == 0
    assert payload["fts_rebuild_next_retry_at"] is None


@pytest.mark.parametrize(
    ("phase", "path", "presence", "expect_recovery"),
    [
        ("failed", "/foreign/backup", None, True),
        ("running", "/foreign/backup", None, False),
        ("failed", None, None, False),
        ("failed", "local/backup", True, False),
        ("failed", "local/backup", False, False),
    ],
)
def test_daemon_status_guidance_for_migration_backup(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    path: str | None,
    presence: bool | None,
    expect_recovery: bool,
) -> None:
    status = _base_status()
    status["reconciliation"] = {
        "index_migration": {
            "phase": phase,
            "backup_path": path,
            "backup_path_present": presence,
        }
    }
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_args, **_kw: status)

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert ("Select the original installation" in result.stderr) is expect_recovery
    assert ("Next: recall daemon --once" in result.stderr) is not expect_recovery


@pytest.mark.parametrize("measured_at", [None, 1793256290.0])
def test_daemon_status_text_does_not_present_unknown_service_as_absent(
    monkeypatch: pytest.MonkeyPatch, measured_at: float | None
) -> None:
    status = _base_status()
    status.update(scheduler_health_state="unknown", service_measured_at=measured_at)
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_args, **_kw: status)

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "Installed: unknown (unknown)" in result.stdout.splitlines()
    assert "scheduler=unknown" in result.stdout.splitlines()[0]


def test_daemon_status_json_emits_health_warning_on_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Structured daemon status keeps stdout clean JSON and surfaces the
    version-drift/bloat health warning on stderr (REQ-CLI-021/022, REQ-CLI-012)."""
    status = _base_status()
    status["version_drift"] = True
    status["daemon_version"] = "0.21.3"
    status["binary_version"] = "0.22.0"
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)  # stdout stays clean, parseable JSON
    assert payload["version_drift"] is True
    assert "Warning" not in result.stdout
    assert "0.21.3" in result.stderr
    assert "recall daemon restart" in result.stderr


def test_daemon_status_text_renders_embed_loop_liveness(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled embed loop must be visible as stage age, not just a frozen batch."""
    status = _base_status()
    status.update(
        {
            "embed_phase_enabled": True,
            "embed_pending": 639051,
            "embed_last_batch_at": 1789610011.5,
            "embed_last_batch_size": 467,
            "embed_loop_iterations": 12,
            "embed_loop_last_iteration_at": 1789610011.5,
            "embed_loop_stage": "snapshot",
            "embed_loop_stage_at": time.time() - 90,
            "embed_loop_last_outcome": "drained",
            "embed_loop_next_interval": 0.01,
            "embed_last_error": None,
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "Embed loop: iteration=12 stage=snapshot" in result.stdout
    assert "stage_age=9" in result.stdout
    assert "outcome=drained" in result.stdout


def test_daemon_status_reports_embed_deferral_and_pending_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reason a cycle deferred belongs beside the outcome it explains, and a
    frozen pending count must be dated so staleness is readable (REQ-ADAPT-012)."""
    status = _base_status()
    status.update(
        {
            "embed_phase_enabled": True,
            "embed_pending": 639051,
            "embed_pending_at": time.time() - 900,
            "embed_deferred_reason": (
                "load 41.0 > battery threshold 5.4 (on battery: Battery Power)"
            ),
            "embed_deferred_at": time.time() - 600,
            "embed_loop_iterations": 5,
            "embed_loop_stage": "wait",
            "embed_loop_stage_at": time.time() - 240,
            "embed_loop_last_outcome": "deferred",
            "embed_loop_last_trigger": "timer",
            "embed_loop_next_interval": 300.0,
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "pending: 639051, measured 900s ago)" in result.stdout
    assert "trigger=timer" in result.stdout
    assert (
        "Embed deferred: load 41.0 > battery threshold 5.4 (on battery: Battery Power)"
        in result.stdout
    )
    # The reason names a ceiling an operator can check against `pmset`, so it
    # must also say when it was evaluated (REQ-ADAPT-006).
    assert "evaluated" in result.stdout
    assert "(10m ago)" in result.stdout

    result = CliRunner().invoke(app, ["daemon", "status", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert (
        payload["embed_deferred_reason"]
        == "load 41.0 > battery threshold 5.4 (on battery: Battery Power)"
    )
    assert payload["embed_deferred_at"] == status["embed_deferred_at"]
    assert payload["embed_pending_at"] == status["embed_pending_at"]
    assert payload["embed_loop_last_trigger"] == "timer"


def test_daemon_status_text_separates_requested_enrichment_from_the_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requested cycles report their own count and stage, not the timer's.

    A `--full` reparse drives thousands of requested cycles while the timer
    sleeps in `wait`; reading them as timer iterations, or as a timer stage
    whose age keeps growing, is what made the loop look wedged (REQ-ADAPT-012).
    """
    status = _base_status()
    status.update(
        {
            "embed_phase_enabled": True,
            "embed_loop_iterations": 5,
            "embed_loop_stage": "wait",
            "embed_loop_stage_at": time.time() - 240,
            "embed_loop_last_outcome": "drained",
            "embed_loop_last_trigger": "requested",
            "embed_loop_next_interval": 300.0,
            "embed_requested_cycles": 812,
            "embed_requested_at": time.time() - 3,
            "embed_requested_stage": "commit",
            "embed_requested_stage_at": time.time() - 3,
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "Embed loop: iteration=5 stage=wait" in result.stdout
    assert "Embed requested: cycles=812 stage=commit stage_age=3s" in result.stdout


def test_daemon_status_text_reports_embed_last_error(monkeypatch: pytest.MonkeyPatch) -> None:
    status = _base_status()
    status.update({"embed_last_error": "RuntimeError: model unavailable"})
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "Embed last error: RuntimeError: model unavailable" in result.stdout


def test_daemon_status_text_reports_embed_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sessions skipped for cooldown must be visible, not merely slow (REQ-ADAPT-016)."""
    status = _base_status()
    status.update(
        {
            "embed_phase_enabled": True,
            "embed_cooldown_sessions": 2,
            "embed_cooldown_until": 1789613611.0,
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "Embed cooldown: 2 session(s) skipped until" in result.stdout

    result = CliRunner().invoke(app, ["daemon", "status", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["embed_cooldown_sessions"] == 2
    assert payload["embed_cooldown_until"] == 1789613611.0


def test_daemon_status_text_renders_fts_sidecar_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: _base_status(sidecar_enabled=True),
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "FTS sidecar: enabled=true" in result.stdout
    assert "bootstrap: messages=7 done=true | tool_calls=3 done=true" in result.stdout
    assert "reconcile (last run 2026-05-28T15:30:00+00:00):" in result.stdout
    assert "drained=messages=1, tool_calls=2" in result.stdout
    assert "error: —" in result.stdout


def test_daemon_status_text_names_why_keyword_search_is_unready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = _base_status(sidecar_enabled=True)
    read_failure = "keyword index read failed: OperationalError: database is locked"
    publish_failure = "keyword index publication deferred: OperationalError: database is locked"
    status["reconciliation"] = {
        **(status.get("reconciliation") or {}),
        "keyword_search_ready": False,
        "keyword_publish_error": publish_failure,
        "keyword_repair_error": read_failure,
    }
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert f"  publish error: {publish_failure}\n" in result.stdout
    assert f"  repair error: {read_failure}\n" in result.stdout


def test_daemon_status_text_dates_the_last_fatal_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-RESIL-014: an undated signature reads as live when it is months old."""
    status = _base_status()
    status["runtime_status"] = {
        "last_fatal_signature": "fresh_index:FatalException:database has been invalidated",
        "fatal_repeat_count": 1,
        "last_fatal_at": "2026-09-17T09:54:02",
    }
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert (
        "Last fatal: fresh_index:FatalException:database has been invalidated "
        "(x1) at 2026-09-17T09:54:02" in result.stdout
    )


def test_daemon_status_text_renders_disabled_under_duckdb_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: _base_status(sidecar_enabled=False),
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0
    assert "FTS sidecar: disabled (backend=duckdb)" in result.stdout
    assert "bootstrap: messages=" not in result.stdout


def _reconciliation(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "rpc_ready": True,
        "catalog_scan_complete": False,
        "live_observation_ready": True,
        "raw_indexing_ready": False,
        "keyword_search_ready": False,
        "enrichment_ready": False,
        "enrichment_deferred": None,
        "pending": 27196,
        "coverage": [],
        "source_page": [],
        "next_cursor": None,
        "error": None,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("paused", "phase", "error"),
    [
        (True, "running", None),
        (False, "failed", "Cannot read the original migration backup"),
    ],
)
def test_daemon_status_text_reports_pause_and_migration_failure(
    monkeypatch: pytest.MonkeyPatch, paused: bool, phase: str, error: str | None
) -> None:
    status = _base_status()
    status["reconciliation"] = _reconciliation(
        paused=paused,
        index_migration={"phase": phase, "error": error},
    )
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_a, **_kw: status)

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert ("paused=true" in result.stdout) is paused
    assert f"Index migration: phase={phase}" in result.stdout
    if error:
        assert f"Index migration error: {error}" in result.stdout
    else:
        assert "Index migration error:" not in result.stdout


@pytest.mark.parametrize("last_error", ["incomplete capture", "parser result is incomplete"])
def test_status_text_points_to_blocking_parse_diagnostics_on_its_page(
    monkeypatch: pytest.MonkeyPatch, last_error: str
) -> None:
    status = _base_status()
    status["reconciliation"] = _reconciliation(
        source_page=[
            {
                "source_path": "/transcripts/bad.jsonl",
                "eligible": True,
                "missing": False,
                "last_error": last_error,
                "diagnostics": json.dumps(
                    {
                        "records": [
                            {
                                "kind": "malformed_record",
                                "detail": "invalid JSON",
                                "byte_offset": 47,
                            }
                        ]
                    }
                ),
            }
        ]
    )
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_args, **_kwargs: status)
    cursor = "codex\x1f/transcripts/earlier file.jsonl"
    result = CliRunner().invoke(
        app, ["daemon", "status", "--format", "text", "--limit", "1", "--cursor", cursor]
    )
    assert result.exit_code == 0, result.output
    assert "Warning: 1 file on this source page has parse limitations" in result.stderr
    assert "recall daemon status --json --limit 1 --cursor " in result.stderr
    assert "--fields reconciliation.source_page" in result.stderr
    assert "parse limitations" not in result.stdout
    command = result.stderr.split("inspect with: ", 1)[1].splitlines()[0]
    shell = subprocess.run(
        ["bash", "-c", "recall() { printf '%s\\0' \"$@\"; }; " + command],
        capture_output=True,
        check=True,
    )
    assert shell.stdout.split(b"\0")[:-1] == [
        b"daemon",
        b"status",
        b"--json",
        b"--limit",
        b"1",
        b"--cursor",
        cursor.encode(),
        b"--fields",
        b"reconciliation.source_page",
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"missing": True},
        {"eligible": False},
        {"last_error": None},
        {"last_error": "unsupported"},
        {"diagnostics": None},
        {"diagnostics": "{}"},
    ],
)
def test_status_text_omits_parse_pointer_without_blocking_parser_records(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any]
) -> None:
    status = _base_status()
    status["reconciliation"] = _reconciliation(
        source_page=[
            {
                "eligible": True,
                "missing": False,
                "last_error": "incomplete capture",
                "diagnostics": '{"records":[{"kind":"malformed_record"}]}',
                **overrides,
            }
        ]
    )
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_args, **_kwargs: status)
    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])
    assert result.exit_code == 0, result.output
    assert "parse limitations" not in result.output


def test_daemon_status_text_renders_epoch_fields_as_iso_with_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text output states runtime timestamps the way its ISO siblings read."""
    last_batch_at = datetime(2026, 9, 17, 22, 8, 4).timestamp()
    last_iteration_at = datetime(2026, 9, 17, 22, 5, 12).timestamp()
    monkeypatch.setattr(time, "time", lambda: last_batch_at + 180.0)
    status = _base_status()
    status.update(
        {
            "reconciliation": _reconciliation(),
            "embed_phase_enabled": True,
            "embed_model_loaded": True,
            "embed_pending": 600924,
            "embed_last_batch_at": last_batch_at,
            "embed_last_batch_size": 169,
            "embed_last_batch_duration": 0.63,
            "embed_loop_iterations": 3,
            "embed_loop_last_iteration_at": last_iteration_at,
            "embed_loop_stage": "wait",
            "embed_loop_stage_at": last_batch_at + 168.0,
            "embed_loop_last_outcome": "deferred",
            "embed_loop_next_interval": 300,
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert _BARE_EPOCH.search(result.stdout) is None, result.stdout
    assert "last_batch=2026-09-17T22:08:04 (3m ago)" in result.stdout
    assert "last_iteration=2026-09-17T22:05:12 (6m ago)" in result.stdout
    assert "stage_age=12s" in result.stdout


def test_daemon_status_text_leads_with_an_operator_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first lines answer version, readiness, embed drain and reconciliation drain."""
    last_batch_at = datetime(2026, 9, 17, 22, 8, 4).timestamp()
    monkeypatch.setattr(time, "time", lambda: last_batch_at + 180.0)
    status = _base_status()
    status.update(
        {
            "reconciliation": _reconciliation(
                runtime_mode="watch",
                pending=27196,
                raw_indexing_ready=True,
                enrichment_deferred="load 20.3 > threshold 5.4",
            ),
            "daemon_version": "0.31.0",
            "binary_version": "0.31.0",
            "daemon_pid": 4242,
            "scheduler": "launchd",
            "resolved_mode": "watch",
            "embed_phase_enabled": True,
            "embed_pending": 600924,
            "embed_last_batch_at": last_batch_at,
            "embed_last_batch_size": 169,
            "embed_loop_last_outcome": "deferred",
            "bloat_ratio": 1.33,
            "bloat_ratio_threshold": 1.5,
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    summary = result.stdout.splitlines()[:6]
    assert summary[0] == "Daemon: version=0.31.0 mode=watch scheduler=launchd pid=4242"
    assert summary[1] == "  ready: raw_indexing=true keyword_search=false enrichment=false"
    assert summary[2] == (
        "  embed: pending=600924 outcome=deferred "
        "last_batch=2026-09-17T22:08:04 (3m ago) deferred=load 20.3 > threshold 5.4"
    )
    assert summary[3] == (
        "  reconciliation: pending=27196 catalog_scan_complete=false keyword_search=unready"
    )
    assert summary[4] == "  health: version_drift=no bloat=1.33/1.50"
    assert summary[5] == ""


def test_daemon_status_shows_fresh_eligible_and_held_beside_the_loop_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session inside the idle hold is visible although the loop's snapshot
    reads 0, and the fresh counts can be projected alone (REQ-ADAPT-022)."""
    status = _base_status()
    status.update(
        {
            "embed_phase_enabled": True,
            "embed_pending": 0,
            "embed_pending_at": time.time() - 30,
            "embed_pending_eligible": 0,
            "embed_pending_held": 5,
            "embed_pending_measured_at": time.time(),
            "reconciliation": _reconciliation(pending=0),
        }
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[2].startswith("  embed: pending=0 eligible=0 held=5 ")
    assert "pending: 0, measured 30s ago; now: eligible=0 held=5)" in result.stdout

    fields = "embed_pending_eligible,embed_pending_held,embed_pending_measured_at"
    result = CliRunner().invoke(app, ["daemon", "status", "--json", "--fields", fields])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "embed_pending_eligible": 0,
        "embed_pending_held": 5,
        "embed_pending_measured_at": status["embed_pending_measured_at"],
    }


@pytest.mark.parametrize(
    ("counts", "suffix"),
    [
        ({"claude_code": 3, "grok": 1}, " index_only_sessions=4"),
        ({"claude_code": 0}, ""),
        ({}, ""),
    ],
)
def test_daemon_status_summary_counts_index_only_sessions(
    monkeypatch: pytest.MonkeyPatch, counts: dict[str, int], suffix: str
) -> None:
    """Sessions whose transcript survives only in the index are named when present."""
    status = _base_status()
    status["reconciliation"] = _reconciliation(index_only_sessions=counts)
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert (
        "  reconciliation: pending=27196 catalog_scan_complete=false keyword_search=unready"
        + suffix
    ) in result.stdout.splitlines()


def test_daemon_status_distinguishes_catching_up_and_coalesced_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active writes show catching_up, coalesced subset, and unobserved_writes separately."""
    status = _base_status()
    status["reconciliation"] = _reconciliation(
        runtime_mode="watch",
        pending=7,
        coalesced_pending=6,
        noticed_pending=1,
        catalog_scan_complete=True,
        raw_indexing_ready=False,
        keyword_search_ready=False,
        keyword_search_state="recent_writes",
        enrichment_ready=True,
        coverage=[
            {
                "source": "claude_code",
                "root_path": "/tmp/a",
                "scan_complete": True,
                "pending": 7,
                "scan_current_process": True,
            }
        ],
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert (
        lines[1] == "  ready: raw_indexing=catching_up keyword_search=catching_up enrichment=true"
    )
    assert (
        lines[3] == "  reconciliation: pending=7 (6 sessions waiting up to 10s to save) "
        "unobserved_writes=1 catalog_scan_complete=true keyword_search=catching_up"
    )
    assert "coalesced" not in lines[3]
    assert "keyword_search_state=recent_writes" in result.stdout


def test_daemon_status_shows_paused_raw_indexing_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = _base_status()
    status["reconciliation"] = _reconciliation(
        runtime_mode="watch",
        pending=3,
        noticed_pending=0,
        catalog_scan_complete=True,
        raw_indexing_ready=False,
        keyword_search_ready=True,
        keyword_search_state="ready",
        enrichment_ready=True,
        paused=True,
    )
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: status,
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert (
        result.stdout.splitlines()[1]
        == "  ready: raw_indexing=paused keyword_search=true enrichment=true"
    )


def test_daemon_status_summary_names_unavailable_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An offline read reports missing coverage instead of a fabricated zero."""
    monkeypatch.setattr(
        "recall.cli.daemon.rpc_call_or_error",
        lambda *_args, **_kwargs: _base_status(),
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert "  reconciliation: coverage unavailable" in result.stdout
    # No daemon version answered, so the binary version is labelled as such.
    assert result.stdout.startswith("Daemon: version=unknown (binary 0.10.4) ")


def test_daemon_status_names_every_blocking_root_and_its_reason(monkeypatch):
    status = _base_status()
    status["reconciliation"] = {
        **_reconciliation(),
        "coverage": [
            {
                "source": "claude_code",
                "root_path": "/denied",
                "scan_complete": False,
                "errors": '["Permission denied: /denied"]',
                "pending": 0,
            },
            {
                "source": "codex",
                "root_path": "/not-scanned",
                "scan_complete": False,
                "scan_started_at": None,
                "errors": None,
                "pending": 0,
            },
            {
                "source": "pi_agent",
                "root_path": "/backlog",
                "scan_complete": True,
                "errors": "[]",
                "pending": 2,
            },
            {
                "source": "grok",
                "root_path": "/absent",
                "scan_complete": True,
                "available": False,
                "errors": "[]",
                "pending": 0,
            },
            {
                "source": "kimi_code",
                "root_path": "/previous-process",
                "scan_complete": True,
                "scan_current_process": False,
                "pending": 0,
            },
        ],
    }
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_args, **_kwargs: status)

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert "Root blocks readiness: claude_code /denied: Permission denied: /denied" in result.stdout
    assert "Root blocks readiness: codex /not-scanned: not scanned" in result.stdout
    assert "Root blocks readiness: pi_agent /backlog: 2 pending files" in result.stdout
    assert "Root blocks readiness: grok /absent" not in result.stdout
    assert (
        "Root blocks readiness: kimi_code /previous-process: not scanned since daemon start"
        in result.stdout
    )


@pytest.mark.parametrize("count", [0, 2])
def test_daemon_status_names_folders_that_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    status = _base_status()
    status["reconciliation"] = {
        **_reconciliation(),
        "unreadable_folders": {"count": count, "first_path": "/made/up" if count else None},
    }
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_args, **_kwargs: status)

    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])

    assert result.exit_code == 0, result.output
    named = "folders that cannot be read: 2 (first: /made/up)" in result.stdout
    assert named == (count == 2)


def test_daemon_status_requests_a_small_source_page_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A default status must not carry a 100-row source page."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def rpc(method: str, params: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        calls.append((method, params))
        return _base_status()

    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", rpc)

    result = CliRunner().invoke(app, ["daemon", "status", "--json"])

    assert result.exit_code == 0, result.output
    assert calls == [("recall.daemon_status", {"limit": 10})]


def test_daemon_status_default_page_still_falls_back_to_a_local_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forwarding the default limit must not break the daemon-down path (REQ-DAEMON-074)."""
    from recall.cli.contract import ErrorCode
    from recall.cli.rpc import DaemonUnreachableError

    def fail_rpc(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise DaemonUnreachableError(code=ErrorCode.RUNTIME, message="daemon down", exit_code=1)

    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", fail_rpc)
    monkeypatch.setattr(
        "recall.services.daemon.offline_daemon_status",
        lambda *_a, **_k: (_base_status(), None, False, None),
    )

    result = CliRunner().invoke(app, ["daemon", "status", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["reconciliation"]["rpc_ready"] is False


def test_daemon_status_calls_file_subscriptions_watched_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = _base_status()
    status["watched_dirs"] = ["/sessions/rollout.jsonl", "/projects/live.jsonl"]
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_a, **_k: status)
    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])
    assert result.exit_code == 0, result.output
    assert "Watched paths: /sessions/rollout.jsonl, /projects/live.jsonl" in result.stdout


@pytest.mark.parametrize("runtime_mode", ["poll", "watch", None])
def test_daemon_status_headline_uses_runtime_mode(
    runtime_mode: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = _base_status()
    status.update(
        mode="auto",
        resolved_mode="watch",
        reconciliation=_reconciliation(runtime_mode=runtime_mode),
    )
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_a, **_k: status)
    runner = CliRunner()
    text = runner.invoke(app, ["daemon", "status", "--format", "text"])
    assert text.exit_code == 0, text.output
    assert f"mode={runtime_mode or 'unknown'} " in text.stdout.splitlines()[0]
    assert "Configured mode: auto (resolved: watch)" in text.stdout

    structured = runner.invoke(app, ["daemon", "status", "--json"])
    assert structured.exit_code == 0, structured.output
    payload = json.loads(structured.stdout)
    assert payload["mode"] == "auto"
    assert payload["resolved_mode"] == "watch"
    assert payload["reconciliation"]["runtime_mode"] == runtime_mode


@pytest.mark.parametrize(
    ("phase", "snapshot", "error", "allowed", "expected"),
    [
        ("running", True, None, False, "  storage maintenance: phase=running snapshot=true"),
        ("succeeded", False, None, True, "  storage maintenance: phase=succeeded snapshot=false"),
        (
            "failed",
            False,
            "PermissionError: backup",
            True,
            "  storage maintenance: phase=failed snapshot=false error=PermissionError: backup",
        ),
    ],
)
def test_daemon_status_text_reports_maintenance_and_write_admission(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    snapshot: bool,
    error: str | None,
    allowed: bool,
    expected: str,
) -> None:
    status = _base_status()
    status["storage_maintenance"] = {
        "phase": phase,
        "snapshot": snapshot,
        "operation_id": "storage-op",
        "error": error,
    }
    status["write_admission"] = {
        "allowed": allowed,
        "reason": None if allowed else "storage_maintenance",
        "action": None,
    }
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_a, **_k: status)
    result = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])
    assert result.exit_code == 0, result.output
    assert expected in result.stdout.splitlines()
    assert (
        "  writes: allowed" if allowed else "  writes: blocked (storage_maintenance)"
    ) in result.stdout.splitlines()


@pytest.mark.parametrize("phase", ["idle", "running"])
@pytest.mark.parametrize(
    ("path", "present"),
    [
        (None, None),
        ("snapshots/b", True),
        ("snapshots/missing", False),
        ("/source/snapshots/b", None),
    ],
)
def test_status_backup_pair_survives_cli_projection_without_text_claim(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    path: str | None,
    present: bool | None,
) -> None:
    status = _base_status()
    status["reconciliation"] = {
        "rpc_ready": True,
        "index_migration": {
            "phase": phase,
            "backup_path": path,
            "backup_path_present": present,
            "completed": 1,
            "captured": 2,
            "applied_version": 0,
            "target_version": 1,
        },
    }
    monkeypatch.setattr("recall.cli.daemon.rpc_call_or_error", lambda *_a, **_kw: status)
    result = CliRunner().invoke(app, ["daemon", "status", "--json", "--fields", "reconciliation"])
    assert result.exit_code == 0, result.output
    migration = json.loads(result.stdout)["reconciliation"]["index_migration"]
    assert (migration["backup_path"], migration["backup_path_present"]) == (path, present)
    assert "backup_path_scope" not in migration
    text = CliRunner().invoke(app, ["daemon", "status", "--format", "text"])
    assert text.exit_code == 0, text.output
    summary = [line for line in text.stdout.splitlines() if line.startswith("Index migration:")]
    assert summary == (
        [] if phase == "idle" else ["Index migration: phase=running 1/2 applied=0 target=1"]
    )
    assert "backup" not in text.stdout.lower()
