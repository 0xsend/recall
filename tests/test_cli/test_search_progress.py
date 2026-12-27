"""Search diagnostics preserve structured stdout (REQ-CLI-025)."""

from __future__ import annotations

import json

import pytest
from recall.cli import search as search_cli
from recall.cli.app import app
from recall.cli.contract import CliError, ErrorCode
from typer.testing import CliRunner


@pytest.mark.parametrize("format_name", ["text", "json", "jsonl", "toon"])
def test_search_progress_stays_on_stderr_in_every_format(monkeypatch, format_name):
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)
    enabled = False

    def call(_method, _params, *, on_notification):
        if enabled:
            on_notification(
                "search_progress", {"attempt": 1, "state": "waiting", "preference_limit_ms": 5000}
            )
            on_notification(
                "search_progress",
                {
                    "attempt": 1,
                    "state": "released",
                    "wait_ms": 5000,
                    "reason": "preference_elapsed",
                },
            )
            on_notification(
                "search_progress", {"attempt": 2, "state": "waiting", "preference_limit_ms": 5000}
            )
            on_notification(
                "search_progress",
                {"attempt": 2, "state": "released", "wait_ms": 123, "reason": "drain_idle"},
            )
        return []

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    runner = CliRunner()
    args = ["search", "test", "--format", format_name]
    baseline = runner.invoke(app, args)
    enabled = True
    result = runner.invoke(app, args)
    assert result.exit_code == baseline.exit_code == 0
    assert result.stdout == baseline.stdout
    assert result.stderr.startswith(
        "search: waiting for embedding drain (preference up to 5s; request deadline 30s)\n"
        "search: embedding preference ended after 5.00s (limit reached); joining scan admission\n"
        "search (attempt 2): waiting for embedding drain "
        "(preference up to 5s; request deadline 30s)\n"
        "search (attempt 2): embedding preference ended after 0.12s "
        "(drain idle); joining scan admission\n"
    )
    if format_name == "json":
        assert json.loads(result.stdout) == []


def test_search_timeout_details_reach_structured_cli_error(monkeypatch):
    data = {"kind": "search_timeout", "phase": "scan", "largest_phase": "scan"}

    def call(*_args, **_kwargs):
        raise CliError(
            code=ErrorCode.RUNTIME,
            message="recall.search timed out after 30 seconds (phase: scan; largest phase: scan)",
            details=data,
            exit_code=1,
        )

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    result = CliRunner().invoke(app, ["search", "test", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["error"]["details"] == data
    assert "phase: scan" in json.loads(result.stdout)["error"]["message"]


def test_unknown_notifications_are_ignored(capsys):
    search_cli._render_search_progress("future_notification", {"state": "waiting"})
    search_cli._render_search_progress("search_progress", {"attempt": 1, "state": "future_state"})
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.parametrize("probe_times_out", [False, True])
def test_empty_tool_search_guidance_does_not_render_probe_progress(monkeypatch, probe_times_out):
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)

    def call(_method, params, *, on_notification=None):
        if params.get("tool"):
            return []
        if on_notification is not None:
            on_notification(
                "search_progress", {"attempt": 1, "state": "waiting", "preference_limit_ms": 5000}
            )
            on_notification(
                "search_progress",
                {"attempt": 1, "state": "released", "wait_ms": 100, "reason": "drain_idle"},
            )
        if probe_times_out:
            raise CliError(
                code=ErrorCode.RUNTIME,
                message=(
                    "recall.search timed out after 30 seconds (phase: scan; largest phase: scan)"
                ),
                exit_code=1,
            )
        return [{"lexical_match": True}]

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    result = CliRunner().invoke(app, ["search", "test", "--tool", "Bash", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == []
    assert "embedding" not in result.stderr
    assert "search:" not in result.stderr
    if probe_times_out:
        assert "retry without --tool" in result.stderr
    else:
        assert "1 results without it (1 keyword matches)" in result.stderr


@pytest.mark.parametrize("format_name", ["text", "json"])
@pytest.mark.parametrize(
    ("waiting", "expected_prefix"),
    [
        (
            1,
            "note: 1 session has recent lines (from the last 10s) not searchable yet; "
            "run the search again in about 10 seconds to include them.",
        ),
        (
            3,
            "note: 3 sessions have recent lines (from the last 10s) not searchable yet; "
            "run the search again in about 10 seconds to include them.",
        ),
    ],
)
def test_search_flush_incomplete_notice_stays_on_stderr(
    monkeypatch, format_name, waiting, expected_prefix
):
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)

    def call(_method, _params, *, on_notification):
        on_notification(
            "flush_incomplete",
            {"waiting_sessions": waiting, "window_seconds": 10},
        )
        return []

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    result = CliRunner().invoke(app, ["search", "needle", "--format", format_name])
    assert result.exit_code == 0
    assert expected_prefix in result.stderr
    assert "no matches for" not in result.stderr
    assert "Widen the query" not in result.stderr
    if format_name == "json":
        assert json.loads(result.stdout) == []


def test_search_flush_incomplete_deduplicates_recent_writes_and_omits_no_hit_advice(
    monkeypatch,
) -> None:
    """When flush_incomplete is emitted, RECENT_WRITES does not emit a second note."""
    monkeypatch.setattr(
        search_cli,
        "fetch_daemon_status",
        lambda _config: {
            "reconciliation": {
                "keyword_search_ready": False,
                "keyword_search_state": "recent_writes",
            }
        },
    )

    def call(_method, _params, *, on_notification):
        on_notification("flush_incomplete", {"waiting_sessions": 2, "window_seconds": 10})
        return []

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    result = CliRunner().invoke(app, ["search", "needle", "--format", "text"])
    assert result.exit_code == 0
    assert (
        "note: 2 sessions have recent lines (from the last 10s) not searchable yet; "
        "run the search again in about 10 seconds to include them."
    ) in result.stderr
    assert "active sessions have recent lines" not in result.stderr
    assert "no matches for" not in result.stderr
    assert "Widen the query" not in result.stderr


def test_show_and_live_flush_incomplete_notices_stay_on_stderr(monkeypatch):
    from recall.cli import live as live_cli
    from recall.cli import show as show_cli

    from tests.test_cli.test_live import _stale

    def show_call(_method, _params, *, on_notification=None):
        if on_notification is not None:
            on_notification("flush_incomplete", {"waiting_sessions": 1, "window_seconds": 10})
        return {
            "id": "s1",
            "source": "claude_code",
            "messages": [],
            "freshness": {"current": False, "lag_bytes": 42, "limitations": []},
        }

    def live_call(_method, _params, *, on_notification=None):
        if on_notification is not None:
            on_notification(
                "flush_incomplete",
                {"waiting_sessions": 1, "window_seconds": 10},
            )
        return {
            "sessions": [_stale(id="behind")],
            "coverage": {"complete": True},
            "watching": True,
            "next_cursor": None,
        }

    monkeypatch.setattr(show_cli, "rpc_call_or_error", show_call)
    monkeypatch.setattr(live_cli, "rpc_call_or_error", live_call)

    show_res = CliRunner().invoke(app, ["show", "s1", "--json"])
    assert show_res.exit_code == 0
    assert (
        "note: 1 session has recent lines (from the last 10s) not saved yet; "
        "run `recall show --fresh` to catch up."
    ) in show_res.stderr
    assert json.loads(show_res.stdout)["freshness"]["current"] is False

    live_res = CliRunner().invoke(app, ["live", "--json"])
    assert live_res.exit_code == 0
    assert (
        "note: 1 session shown has lines not saved yet; run `recall live --fresh` to catch up."
    ) in live_res.stderr
    assert json.loads(live_res.stdout)["coverage"]["complete"] is True


def test_scoped_search_flush_incomplete_names_scope_and_unknown_sessions(monkeypatch) -> None:
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)

    def run(args: list[str], payload: dict[str, int]) -> str:
        def call(_method, _params, *, on_notification):
            on_notification("flush_incomplete", payload)
            return []

        monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
        res = CliRunner().invoke(app, ["search", "needle", *args, "--format", "text"])
        assert res.exit_code == 0
        return res.stderr

    assert (
        run(["--project", "alpha"], {"waiting_sessions": 2, "window_seconds": 10})
        == "note: 2 sessions in project alpha have recent lines (from the last 10s) "
        "not searchable yet; run the search again in about 10 seconds to include them.\n"
    )
    assert (
        run(
            ["--project", "alpha"],
            {"waiting_sessions": 2, "window_seconds": 10, "unknown_scope_sessions": 2},
        )
        == "note: 2 new sessions (project not yet known) have recent lines (from the last 10s) "
        "not searchable yet; run the search again in about 10 seconds to include them.\n"
    )
    assert (
        run(
            ["--project", "alpha"],
            {"waiting_sessions": 3, "window_seconds": 10, "unknown_scope_sessions": 2},
        )
        == "note: 1 session in project alpha and 2 new sessions (project not yet known) "
        "have recent lines (from the last 10s) not searchable yet; "
        "run the search again in about 10 seconds to include them.\n"
    )
    assert (
        run(["--source", "codex"], {"waiting_sessions": 1, "window_seconds": 10})
        == "note: 1 codex session has recent lines (from the last 10s) not searchable yet; "
        "run the search again in about 10 seconds to include them.\n"
    )
    assert (
        run(["--session", "s1"], {"waiting_sessions": 1, "window_seconds": 10})
        == "note: session s1 has recent lines (from the last 10s) not searchable yet; "
        "run the search again in about 10 seconds, or run `recall show s1 --fresh`.\n"
    )
    assert (
        run(
            ["--session", "s1"],
            {"waiting_sessions": 2, "window_seconds": 10, "unknown_scope_sessions": 2},
        )
        == "note: 2 sessions have recent lines (from the last 10s) not searchable yet "
        "(session s1 is not indexed yet, so it may be among them); "
        "run the search again in about 10 seconds to include them.\n"
    )


def test_scoped_search_flush_incomplete_reports_uninspected_waiting(monkeypatch) -> None:
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)

    def run(args: list[str], payload: dict[str, int | bool]) -> str:
        def call(_method, _params, *, on_notification):
            on_notification("flush_incomplete", payload)
            return []

        monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
        res = CliRunner().invoke(app, ["search", "needle", *args, "--format", "text"])
        assert res.exit_code == 0
        return res.stderr

    assert (
        run(
            ["--project", "alpha"],
            {"waiting_sessions": 0, "window_seconds": 10, "uninspected_waiting": True},
        )
        == "note: some waiting sessions were not checked "
        "(whether project alpha is among them is not known); "
        "run the search again in about 10 seconds to include them.\n"
    )
    assert (
        run(
            ["--source", "codex"],
            {"waiting_sessions": 0, "window_seconds": 10, "uninspected_waiting": True},
        )
        == "note: some waiting sessions were not checked "
        "(whether codex sessions are among them is not known); "
        "run the search again in about 10 seconds to include them.\n"
    )
    assert (
        run(
            ["--session", "s1"],
            {"waiting_sessions": 0, "window_seconds": 10, "uninspected_waiting": True},
        )
        == "note: some waiting sessions were not checked "
        "(whether session s1 is among them is not known); "
        "run the search again in about 10 seconds, or run `recall show s1 --fresh`.\n"
    )
    assert (
        run(
            ["--project", "alpha"],
            {"waiting_sessions": 1, "window_seconds": 10, "uninspected_waiting": True},
        )
        == "note: 1 session in project alpha has recent lines (from the last 10s) "
        "not searchable yet, and other waiting sessions were not checked; "
        "run the search again in about 10 seconds to include them.\n"
    )


@pytest.mark.parametrize("unreadable", [True, False])
@pytest.mark.parametrize("waiting", [True, False])
def test_scoped_search_warns_once_before_widening(monkeypatch, unreadable, waiting):
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)
    hits = []

    def call(_method, _params, *, on_notification):
        if waiting:
            on_notification("flush_incomplete", {"waiting_sessions": 1, "window_seconds": 10})
        on_notification("_search_session", {"unreadable": unreadable})
        return hits

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    args = ["search", "needle", "--session", "s1", "--json"]
    empty = CliRunner().invoke(app, args)
    hits.append({"lexical_match": True, "snippet": ""})
    found = CliRunner().invoke(app, args)
    assert empty.exit_code == found.exit_code == 0
    assert json.loads(empty.stdout) == []
    assert json.loads(found.stdout) == hits
    for result in (empty, found):
        assert result.stderr.count("note:") == 1
        assert "Widen" not in result.stderr
        if unreadable:
            assert "could not read" in result.stderr
            assert "readable" in result.stderr
        else:
            assert "behind" in result.stderr
            assert "recall show s1 --fresh" in result.stderr
    assert len(found.stderr) < len(empty.stderr)


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid", "auto"])
def test_missing_project_writes_survive_empty_projection(monkeypatch, mode):
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)

    def call(_method, _params, *, on_notification):
        on_notification(
            "flush_incomplete",
            {
                "waiting_sessions": 2,
                "unknown_scope_sessions": 1,
                "window_seconds": 7,
                "uninspected_waiting": True,
            },
        )
        return []

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    args = [
        "search",
        "needle",
        "--mode",
        mode,
        "--project",
        "alpha",
        "--json",
        "--fields",
        "snippet",
    ]
    plain = CliRunner().invoke(app, args)
    result = CliRunner().invoke(app, [*args, "--with-missing"])
    assert result.exit_code == 0, result.output
    assert result.stderr == plain.stderr
    assert json.loads(result.stdout) == {
        "sessions": [],
        "missing": {
            "waiting_sessions": 2,
            "unknown_scope_sessions": 1,
            "retry_after_seconds": 7,
            "uninspected_waiting": True,
        },
    }


@pytest.mark.parametrize("unreadable", [True, False])
def test_missing_session_observation_overrides_flush(monkeypatch, unreadable):
    monkeypatch.setattr(search_cli, "fetch_daemon_status", lambda _config: None)

    def call(_method, _params, *, on_notification):
        on_notification("flush_incomplete", {"waiting_sessions": 1})
        on_notification("_search_session", {"unreadable": unreadable})
        return [{"lexical_match": True, "snippet": ""}]

    monkeypatch.setattr(search_cli, "rpc_call_or_error", call)
    result = CliRunner().invoke(
        app,
        [
            "search",
            "needle",
            "--session",
            "s1",
            "--fields",
            "snippet",
            "--params",
            '{"with_missing":true,"json":true}',
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "sessions": [{"snippet": ""}],
        "missing": (
            {"unreadable": True}
            if unreadable
            else {"stored_copy_behind": True, "retry_after_seconds": 10}
        ),
    }


def test_missing_keyword_state_respects_mode_and_scope(monkeypatch):
    reconciliation = {"keyword_search_state": "recent_writes", "runtime_mode": "watch"}
    monkeypatch.setattr(
        search_cli, "fetch_daemon_status", lambda _: {"reconciliation": reconciliation}
    )
    monkeypatch.setattr(search_cli, "rpc_call_or_error", lambda *args, **kwargs: [])

    def missing(*options):
        result = CliRunner().invoke(app, ["search", "needle", "--json", "--with-missing", *options])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)["missing"]

    assert missing() == {"keyword_search_state": "recent_writes", "retry_after_seconds": 10}
    assert missing("--project", "alpha") == {}
    reconciliation["keyword_search_state"] = "unready"
    assert missing("--mode", "vector") == {}
    assert missing() == {"keyword_search_state": "unready"}


@pytest.mark.parametrize(
    "options", [["--json", "--fleet"], ["--format", "jsonl"], ["--format", "text"]]
)
def test_missing_requires_local_json(options):
    result = CliRunner().invoke(app, ["search", "needle", "--with-missing", *options])
    assert result.exit_code == 2
    assert "--with-missing requires local JSON" in result.output
