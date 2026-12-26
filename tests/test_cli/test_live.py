"""`recall live` output and its RPC contract (REQ-LIVE-002/009).

The derivations and the join are proved against a real database in
`tests/test_services/`; these tests cover what the command adds — parameter
forwarding, the structured contract, and the one thing the CLI must never do,
which is let an unwatched daemon read as "nothing is running".
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from recall.cli import fleet as fleet_cli
from recall.cli import live as live_cli
from recall.cli.app import app
from recall.cli.contract import CliError, ErrorCode
from typer.testing import CliRunner


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": "/home/a/.claude/projects/p/s.jsonl",
        "liveness": "active",
        "freshness": {
            "file_mtime": 1_700_000_060.0,
            "file_size": 4096,
            "indexed_mtime": 1_700_000_000.0,
            "indexed_size": 2048,
            "lag_seconds": 60.0,
            "lag_bytes": 2048,
            "current": False,
        },
        "turn": {
            "state": "working",
            "last_user_at": "2026-09-08T12:00:00",
            "last_assistant_at": "2026-09-08T12:00:04",
            "last_user_text": "run the tests",
            "last_assistant_text": "on it",
            "running_tool": {
                "name": "Bash",
                "summary": "pytest -q",
                "started_at": "2026-09-08T12:00:04",
            },
            "subagents_active": 0,
            "stop_reason": "tool_use",
        },
        "id": "abc123",
        "source": "claude_code",
        "source_session_id": "uuid-1",
        "host": "laptop",
        "cwd": "/home/a/work",
        "git_repo": "/home/a/work/recall",
        "git_branch": "main",
        "model": "claude-opus-5",
        "last_activity_at": "2026-09-08T12:00:04",
        "cursor": "djE6YWJjMTIzOjM",
    }
    row.update(overrides)
    return row


def _envelope(sessions, *, watching=True):
    return {
        "schema_version": 2,
        "watching": watching,
        "sessions": sessions,
        "next_cursor": None,
        "coverage": {"complete": True},
    }


def _install_rpc(
    monkeypatch: pytest.MonkeyPatch, result: dict[str, Any]
) -> list[tuple[str, dict[str, object]]]:
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_rpc(method: str, params: dict[str, object], **_kwargs: object) -> dict[str, Any]:
        calls.append((method, params))
        return {**_envelope([]), **result}

    monkeypatch.setattr(live_cli, "rpc_call_or_error", fake_rpc)
    return calls


def test_live_emits_the_rows_the_daemon_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_row()]})

    result = CliRunner().invoke(app, ["live", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _envelope([_row()])


def test_live_forwards_every_filter_to_the_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(
        app,
        [
            "live",
            "--all",
            "--source",
            "codex",
            "--project",
            "recall",
            "--host",
            "laptop",
            "--limit",
            "10",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [
        (
            "recall.live",
            {
                "limit": 10,
                "all": True,
                "source": "codex",
                "project": "recall",
                "host": "laptop",
            },
        )
    ]


def test_an_unwatched_daemon_says_so_instead_of_reading_as_nothing_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty list from a daemon with no live set is not evidence of no agents."""
    _install_rpc(monkeypatch, {"watching": False, "sessions": []})

    result = CliRunner().invoke(app, ["live", "--json"])

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == _envelope([], watching=False)
    assert "not running a live watcher" in result.stderr


def test_a_watching_daemon_adds_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(app, ["live", "--json"])

    assert result.exit_code == 0, result.stdout
    assert result.stderr == ""


def test_text_output_names_the_turn_and_the_running_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_row()]})

    result = CliRunner().invoke(app, ["live", "--format", "text"])

    assert result.exit_code == 0, result.stdout
    assert "active" in result.stdout
    assert "turn=working" in result.stdout
    assert "tool=Bash" in result.stdout
    assert "lag=2.0KiB" in result.stdout
    assert "behind" not in result.stdout


def test_text_output_says_so_when_nothing_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(app, ["live", "--format", "text"])

    assert result.exit_code == 0, result.stdout
    assert "No matching sessions on this page." in result.stdout


def test_fields_projects_the_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_row()]})

    result = CliRunner().invoke(app, ["live", "--json", "--fields", "id,liveness"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _envelope([{"id": "abc123", "liveness": "active"}])


def test_an_unknown_field_is_a_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_row()]})

    result = CliRunner().invoke(app, ["live", "--json", "--fields", "id,nope"])

    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.VALIDATION.value


def test_a_non_positive_limit_is_a_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(app, ["live", "--json", "--limit", "0"])

    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.VALIDATION.value


def test_an_unknown_source_is_a_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(app, ["live", "--json", "--source", "nope"])

    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.VALIDATION.value


def test_params_carries_the_same_options(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(
        app, ["live", "--params", json.dumps({"all": True, "limit": 5, "json": True})]
    )

    assert result.exit_code == 0, result.output
    assert calls == [("recall.live", {"limit": 5, "all": True})]


def test_a_daemon_error_surfaces_as_the_cli_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_rpc(method: str, params: dict[str, object], **_kwargs: object) -> dict[str, Any]:
        raise CliError(code=ErrorCode.RUNTIME, message="daemon unavailable", exit_code=1)

    monkeypatch.setattr(live_cli, "rpc_call_or_error", failing_rpc)

    result = CliRunner().invoke(app, ["live", "--json"])

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.RUNTIME.value


def _stale(**overrides: Any) -> dict[str, Any]:
    freshness_override = overrides.pop("freshness", None)
    row = _row(**overrides)
    row["freshness"] = {**row["freshness"], "lag_bytes": 2048, "current": False}
    if freshness_override is not None:
        row["freshness"] = {**row["freshness"], **freshness_override}
    return row


def _current(**overrides: Any) -> dict[str, Any]:
    row = _row(**overrides)
    row["freshness"] = {**row["freshness"], "lag_seconds": 0.0, "lag_bytes": 0, "current": True}
    return row


def test_fresh_is_forwarded_to_the_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-LIVE-003: only the daemon may index, so `--fresh` is its job, not the CLI's."""
    calls = _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(app, ["live", "--fresh", "--json"])

    assert result.exit_code == 0, result.output
    assert calls == [("recall.live", {"limit": 50, "all": False, "fresh": True})]


def test_fresh_says_which_rows_did_not_catch_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `--fresh` answer that is still behind must not read as up to date."""
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_current(), _stale(id="behind")]})

    result = CliRunner().invoke(app, ["live", "--fresh", "--json"])

    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)["sessions"]) == 2
    assert "1 of 2" in result.stderr
    assert "still behind" in result.stderr


def test_fresh_adds_no_note_when_every_row_caught_up(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_current()]})

    result = CliRunner().invoke(app, ["live", "--fresh", "--json"])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""


def test_fresh_names_never_indexed_rows_without_claiming_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`live --fresh` did not fail; those rows were never eligible to catch up."""
    _install_rpc(
        monkeypatch,
        {
            "watching": True,
            "sessions": [
                _stale(
                    id=None,
                    freshness={
                        "lag_bytes": None,
                        "current": False,
                        "limitations": ["not_yet_indexed"],
                    },
                )
            ],
        },
    )

    result = CliRunner().invoke(app, ["live", "--fresh", "--json"])

    assert result.exit_code == 0, result.output
    assert "not yet indexed" in result.stderr
    assert "fresh_timeout" not in result.stderr


def test_a_stale_row_without_fresh_is_not_worth_a_note(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lag is the normal state of an unrefreshed read; only `--fresh` promised otherwise."""
    _install_rpc(monkeypatch, {"watching": True, "sessions": [_stale()]})

    result = CliRunner().invoke(app, ["live", "--json"])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""


def test_fresh_fails_closed_when_no_daemon_can_serve_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-LIVE-003: without a daemon there is no fresh answer, so there is no answer."""

    def failing_rpc(method: str, params: dict[str, object], **_kwargs: object) -> dict[str, Any]:
        raise CliError(code=ErrorCode.RUNTIME, message="daemon unavailable", exit_code=1)

    monkeypatch.setattr(live_cli, "rpc_call_or_error", failing_rpc)

    result = CliRunner().invoke(app, ["live", "--fresh", "--json"])

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.RUNTIME.value


def test_fresh_travels_through_params(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_rpc(monkeypatch, {"watching": True, "sessions": []})

    result = CliRunner().invoke(
        app, ["live", "--params", json.dumps({"fresh": True, "json": True})]
    )

    assert result.exit_code == 0, result.output
    assert calls == [("recall.live", {"limit": 50, "all": False, "fresh": True})]


def _install_fleet(
    monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]
) -> list[dict[str, object]]:
    """Capture what the command asks the fan-out for, in place of SSH."""
    calls: list[dict[str, object]] = []

    def fake_fan_out(**kwargs: object) -> dict[str, Any]:
        calls.append(kwargs)
        return _envelope(rows, watching=None)

    monkeypatch.setattr(fleet_cli, "run_fleet_live", fake_fan_out)
    return calls


def test_fleet_renders_combined_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combined payload stays intact through CLI formatting."""
    _install_fleet(monkeypatch, [_row(id="remote1", host="devbox")])

    result = CliRunner().invoke(app, ["live", "--fleet", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _envelope(
        [_row(id="remote1", host="devbox")], watching=None
    )


def test_fleet_forwards_every_filter_to_the_fan_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fleet(monkeypatch, [])

    result = CliRunner().invoke(
        app,
        [
            "live",
            "--fleet",
            "--all",
            "--source",
            "codex",
            "--project",
            "recall",
            "--host",
            "devbox",
            "--limit",
            "10",
            "--fleet-config",
            "/tmp/fleet.toml",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _envelope([], watching=None)


def test_fleet_does_not_claim_the_local_daemon_is_unwatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The combined roster does not substitute local observation for remote evidence."""
    _install_fleet(monkeypatch, [])

    result = CliRunner().invoke(app, ["live", "--fleet", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _envelope([], watching=None)
    assert "not running a live watcher" not in result.stderr


def test_fresh_with_fleet_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """No remote is asked to index, so a `--fresh --fleet` answer would be stale by construction."""
    calls = _install_fleet(monkeypatch, [])

    result = CliRunner().invoke(app, ["live", "--fleet", "--fresh", "--json"])

    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.VALIDATION.value
    assert calls == []


def test_fleet_travels_through_params(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fleet(monkeypatch, [])

    result = CliRunner().invoke(
        app, ["live", "--params", json.dumps({"fleet": True, "limit": 7, "json": True})]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _envelope([], watching=None)


def test_a_fan_out_failure_surfaces_as_the_cli_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_fan_out(**_kwargs: object) -> list[dict[str, Any]]:
        raise CliError(code=ErrorCode.RUNTIME, message="fleet live: all hosts failed", exit_code=1)

    monkeypatch.setattr(fleet_cli, "run_fleet_live", failing_fan_out)

    result = CliRunner().invoke(app, ["live", "--fleet", "--json"])

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["error"]["code"] == ErrorCode.RUNTIME.value


@pytest.mark.parametrize("fresh", [False, True])
def test_text_live_names_unreadable_transcript(
    monkeypatch: pytest.MonkeyPatch, fresh: bool
) -> None:
    _install_rpc(
        monkeypatch,
        {
            "sessions": [
                _stale(
                    freshness={
                        "lag_bytes": None,
                        "validated": False,
                        "limitations": ["source_unreadable"],
                    }
                )
            ]
        },
    )
    result = CliRunner().invoke(
        app, ["live", "--all", "--format", "text", *(["--fresh"] if fresh else [])]
    )
    assert result.exit_code == 0, result.output
    assert "transcript file could not be read; showing stored content" in result.stdout
    assert "Check that the transcript file exists and is readable" in result.stdout
    assert "lag=?" not in result.stdout
    assert "still behind" not in result.stderr
    if fresh:
        assert result.stderr == (
            "note: 1 of 1 session(s): transcript file could not be read; showing stored content."
            " Check that the transcript file exists and is readable.\n"
        )


@pytest.mark.parametrize("current, label", [(False, "lag=2.0KiB"), (True, "fresh")])
def test_text_live_readable_transcript_keeps_output(
    monkeypatch: pytest.MonkeyPatch, current: bool, label: str
) -> None:
    from recall.cli.utils import format_datetime

    _install_rpc(monkeypatch, {"sessions": [_current() if current else _stale()]})
    result = CliRunner().invoke(app, ["live", "--all", "--format", "text"])
    assert result.exit_code == 0, result.output
    expected_ts = format_datetime("2026-09-08T12:00:00Z")
    assert result.stdout == (
        f"[{expected_ts}] active abc123 (claude_code) /home/a/work/recall "
        f"turn=working tool=Bash {label}\n"
    )
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("freshness", "expected"),
    [
        ({"current": False, "lag_bytes": 606, "lag_seconds": 4.2}, "lag=606B"),
        ({"current": False, "lag_bytes": 606, "lag_seconds": 0.3}, "lag=606B"),
        ({"current": False, "lag_bytes": 2048, "lag_seconds": None}, "lag=2.0KiB"),
        ({"current": False, "lag_bytes": None, "lag_seconds": 125.0}, "lag=?"),
        ({"current": False, "lag_bytes": None, "lag_seconds": None}, "lag=?"),
    ],
)
def test_text_live_formats_lag_bytes(
    monkeypatch: pytest.MonkeyPatch, freshness: dict[str, Any], expected: str
) -> None:
    row = _row()
    row["freshness"] = {**row["freshness"], **freshness}
    _install_rpc(monkeypatch, {"watching": True, "sessions": [row]})

    result = CliRunner().invoke(app, ["live", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert result.stdout.strip().endswith(expected)


@pytest.mark.parametrize(
    "limitations",
    [
        ["source_unreadable", "not_yet_indexed"],
        ["not_yet_indexed", "source_unreadable"],
    ],
)
def test_fresh_counts_overlapping_limitations_once(
    monkeypatch: pytest.MonkeyPatch, limitations: list[str]
) -> None:
    _install_rpc(
        monkeypatch,
        {
            "sessions": [
                _stale(id="departed", freshness={"limitations": limitations}),
                _stale(id="lagging", freshness={"limitations": []}),
                _current(id="caught-up"),
            ]
        },
    )
    result = CliRunner().invoke(app, ["live", "--all", "--fresh", "--format", "text"])
    assert result.exit_code == 0, result.output
    assert result.stderr == (
        "note: 1 of 3 session(s) are still behind the transcript;"
        " run this again in about 10 seconds, and inspect freshness if any stay behind. "
        "1 of 3 session(s): transcript file could not be read; showing stored content."
        " Check that the transcript file exists and is readable."
        " These sessions are not yet indexed; live --fresh does not first-index —"
        " wait for the coordinator or use show --fresh once the session is known\n"
    )


def _note_for(
    monkeypatch: pytest.MonkeyPatch, sessions: list[dict[str, Any]], notice: dict[str, Any]
) -> str:
    def fake_call(_method: str, _params: dict[str, Any], *, on_notification=None):
        assert on_notification is not None
        on_notification("flush_incomplete", {"window_seconds": 10, **notice})
        return _envelope(sessions, watching=True)

    monkeypatch.setattr("recall.cli.live.rpc_call_or_error", fake_call)
    result = CliRunner().invoke(app, ["live", "--format", "text"])
    assert result.exit_code == 0, result.output
    return result.stderr


def _behind(seconds: float | None, **row: Any) -> dict[str, Any]:
    behind = _stale(**row)
    behind["freshness"] = {**behind["freshness"], "lag_seconds": seconds}
    return behind


@pytest.mark.parametrize(
    ("seconds", "waiting", "expected"),
    [
        ([17.0], 1, "1 session shown has"),
        ([17.0, 4.0, None], 3, "3 sessions shown have"),
        ([None, None], 2, "2 sessions shown have"),
        # The daemon counted sessions this complete page does not list as behind.
        ([4.0], 3, "1 session shown has"),
    ],
)
def test_live_note_on_a_complete_page_speaks_only_of_its_rows(
    monkeypatch: pytest.MonkeyPatch, seconds: list[float | None], waiting: int, expected: str
) -> None:
    rows = [_behind(value, id=f"s{index}") for index, value in enumerate(seconds)]
    assert _note_for(monkeypatch, [*rows, _current(id="z")], {"waiting_sessions": waiting}) == (
        f"note: {expected} lines not saved yet; run `recall live --fresh` to catch up.\n"
    )


def test_live_note_is_silent_when_no_listed_session_is_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _note_for(monkeypatch, [_current(id="a")], {"waiting_sessions": 2}) == ""


def test_live_note_names_other_pages_the_daemon_found(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _note_for(
        monkeypatch, [_behind(4.0, id="a")], {"waiting_sessions": 4, "on_other_pages": 3}
    ) == (
        "note: 1 session shown and 3 on other pages have lines not saved yet; "
        "`recall live --fresh` catches up one page at a time.\n"
    )


def test_quiet_session_that_writes_one_line_shows_bytes_only_and_no_time_in_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _stale(
        id="quiet1",
        freshness={"current": False, "lag_bytes": 542, "lag_seconds": 3600.0},
    )

    def fake_call(_method: str, _params: dict[str, Any], *, on_notification=None):
        assert on_notification is not None
        on_notification("flush_incomplete", {"waiting_sessions": 1, "window_seconds": 10})
        return _envelope([row], watching=True)

    monkeypatch.setattr("recall.cli.live.rpc_call_or_error", fake_call)
    text_res = CliRunner().invoke(app, ["live", "--format", "text"])
    assert text_res.exit_code == 0, text_res.output
    assert text_res.stdout.strip().endswith("lag=542B")
    assert "behind" not in text_res.stdout
    assert "1h" not in text_res.stdout
    assert text_res.stderr == (
        "note: 1 session shown has lines not saved yet; run `recall live --fresh` to catch up.\n"
    )

    json_res = CliRunner().invoke(app, ["live", "--json"])
    assert json_res.exit_code == 0, json_res.output
    assert json.loads(json_res.stdout)["sessions"][0]["freshness"]["lag_seconds"] == 3600.0


@pytest.mark.parametrize(
    ("args", "notice", "expected_cmd", "other_pages"),
    [
        ([], {"waiting_sessions": 1}, "recall live --fresh", False),
        (["--limit", "50"], {"waiting_sessions": 1}, "recall live --fresh", False),
        (
            ["--project", "/path/with space/my repo", "--limit", "10"],
            {"waiting_sessions": 1},
            "recall live --project '/path/with space/my repo' --limit 10 --fresh",
            False,
        ),
        (
            [
                "--all",
                "--source",
                "claude-code",
                "--project",
                "/my repo",
                "--session",
                "sess'1",
                "--host",
                "box 1",
                "--limit",
                "5",
                "--cursor",
                "cur;2",
            ],
            {"waiting_sessions": 1},
            (
                "recall live --all --source claude-code --project '/my repo' "
                "--session 'sess'\"'\"'1' --host 'box 1' --limit 5 --cursor 'cur;2' --fresh"
            ),
            False,
        ),
        (
            ["--project", "alpha", "--limit", "2", "--cursor", "tok"],
            {"waiting_sessions": 4, "on_other_pages": 3},
            "recall live --project alpha --limit 2 --cursor tok --fresh",
            True,
        ),
        (
            ["--params", '{"project": "/my repo", "limit": 15, "all": true}'],
            {"waiting_sessions": 1},
            "recall live --all --project '/my repo' --limit 15 --fresh",
            False,
        ),
    ],
)
def test_live_note_carries_every_row_selecting_option_with_quoting(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    notice: dict[str, Any],
    expected_cmd: str,
    other_pages: bool,
) -> None:
    def fake_call(_method: str, _params: dict[str, Any], *, on_notification=None):
        assert on_notification is not None
        on_notification("flush_incomplete", {"window_seconds": 10, **notice})
        return _envelope([_behind(4.0, id="a")], watching=True)

    monkeypatch.setattr("recall.cli.live.rpc_call_or_error", fake_call)
    result = CliRunner().invoke(app, ["live", *args, "--format", "text"])
    assert result.exit_code == 0, result.output
    if other_pages:
        assert result.stderr == (
            "note: 1 session shown and 3 on other pages have lines not saved yet; "
            f"`{expected_cmd}` catches up one page at a time.\n"
        )
    else:
        assert result.stderr == (
            f"note: 1 session shown has lines not saved yet; run `{expected_cmd}` to catch up.\n"
        )
