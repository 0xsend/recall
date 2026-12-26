from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Literal

import typer

from recall.core.host_format import format_host as format_host
from recall.core.rpc_types import is_pydantic_model
from recall.core.time import format_utc_iso, to_utc


def json_default(value: Any):
    if isinstance(value, datetime):
        return format_utc_iso(value)
    if isinstance(value, Enum):
        return value.value
    if is_pydantic_model(value):
        return value.model_dump()
    if is_dataclass(value):
        return asdict(value)
    return str(value)


def print_json(data: Any) -> None:
    typer.echo(json.dumps(data, default=json_default, indent=2))


def format_datetime(value: datetime | str | None) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
        return to_utc(dt).astimezone().strftime("%Y-%m-%d %H:%M")
    return to_utc(value).astimezone().strftime("%Y-%m-%d %H:%M")


def source_unreadable_note(session: dict[str, Any]) -> str | None:
    """Explain the source limitation carried by the same payload as JSON."""
    limitations = (session.get("freshness") or {}).get("limitations") or ()
    if "source_unreadable" not in limitations:
        return None
    return (
        "transcript file could not be read; showing stored content."
        " Check that the transcript file exists and is readable."
    )


def with_fleet_host(text: str, row: dict[str, Any], *, fleet: bool) -> str:
    """Append the merged JSON host to a fleet text row or session header."""
    return f"{text} host={format_host(row['host'])}" if fleet else text


def stale_after_fresh_note(rows: list[dict[str, Any]]) -> str | None:
    """Name the rows a `--fresh` read failed to catch up (REQ-LIVE-010).

    Derived from the freshness each row already carries rather than from a
    separate signal off the daemon: the answer itself is what the caller acts
    on, so the answer is what the caveat must describe. `None` when nothing is
    behind — the note exists to contradict the flag's promise, not to narrate
    a kept one. Never-indexed rows were not eligible for `live --fresh` catch-up,
    so they are named without claiming a timeout.
    """
    behind = [row for row in rows if not (row.get("freshness") or {}).get("current")]
    if not behind:
        return None
    # Each row has one category containing all of its actionable explanations.
    # Unreadability takes precedence over never-indexed, then ordinary lag.
    categories = Counter(
        (
            source_unreadable_note(row),
            "not_yet_indexed" in ((row.get("freshness") or {}).get("limitations") or ()),
        )
        for row in behind
    )
    first_index_guidance = (
        " live --fresh does not first-index — wait for the coordinator"
        " or use show --fresh once the session is known"
    )
    parts: list[str] = []
    for (unreadable_note, not_yet), count in sorted(
        categories.items(), key=lambda item: (item[0][1], item[0][0] is not None)
    ):
        prefix = f"{count} of {len(rows)} session(s)"
        if unreadable_note is not None:
            explanation = f": {unreadable_note}"
            if not_yet:
                explanation += " These sessions are not yet indexed;" + first_index_guidance
        elif not_yet:
            explanation = " are not yet indexed;" + first_index_guidance
        else:
            explanation = (
                " are still behind the transcript;"
                f" run this again in about {RECENT_WRITE_WINDOW_SECONDS} seconds,"
                " and inspect freshness if any stay behind"
            )
        parts.append(prefix + explanation)
    sentences = [part.removesuffix(".") + "." for part in parts[:-1]]
    return "note: " + " ".join([*sentences, parts[-1]])


@dataclass(frozen=True)
class FlushIncompleteNotice:
    waiting_sessions: int
    window_seconds: int
    unknown_scope_sessions: int = 0
    uninspected_waiting: bool = False
    # Counted in `waiting_sessions`: listed by `live`, but not on the returned page.
    on_other_pages: int = 0


# A write to a stored session is searchable within this time (REQ-RECON-034).
RECENT_WRITE_WINDOW_SECONDS = 10


def search_again_advice(
    window_seconds: int = RECENT_WRITE_WINDOW_SECONDS, *, session: str | None = None
) -> str:
    """Say when a repeated search finds the missing lines, and what needs no waiting."""
    again = f"run the search again in about {window_seconds} seconds"
    if session is not None:
        return f"{again}, or run `recall show {session} --fresh`."
    return f"{again} to include them."


def format_flush_incomplete_notice(
    waiting_sessions: int,
    *,
    window_seconds: int = RECENT_WRITE_WINDOW_SECONDS,
    action: Literal["search", "show"] = "search",
    project: str | None = None,
    source: str | None = None,
    session: str | None = None,
    unknown_scope_sessions: int = 0,
    uninspected_waiting: bool = False,
) -> str:
    """Format the plain-language notice when a bounded reader flush leaves sessions waiting."""
    waiting = max(0, waiting_sessions)
    unknown = min(max(0, unknown_scope_sessions), waiting)
    if action == "search":
        if uninspected_waiting and waiting == 0:
            if session is not None:
                return (
                    "note: some waiting sessions were not checked "
                    f"(whether session {session} is among them is not known); "
                    f"{search_again_advice(window_seconds, session=session)}"
                )
            if project is not None:
                return (
                    "note: some waiting sessions were not checked "
                    f"(whether project {project} is among them is not known); "
                    f"{search_again_advice(window_seconds)}"
                )
            if source is not None:
                return (
                    "note: some waiting sessions were not checked "
                    f"(whether {source} sessions are among them is not known); "
                    f"{search_again_advice(window_seconds)}"
                )
            return (
                "note: some waiting sessions were not checked and may have recent lines "
                f"not searchable yet; {search_again_advice(window_seconds)}"
            )
        extra = ", and other waiting sessions were not checked" if uninspected_waiting else ""
        if session is not None:
            if unknown > 0:
                noun = "session has" if waiting == 1 else "sessions have"
                return (
                    f"note: {waiting} {noun} recent lines (from the last "
                    f"{window_seconds}s) not searchable yet{extra} (session {session} is not "
                    f"indexed yet, so it may be among them); {search_again_advice(window_seconds)}"
                )
            return (
                f"note: session {session} has recent lines (from the last {window_seconds}s) "
                f"not searchable yet; {search_again_advice(window_seconds, session=session)}"
            )
        if project is not None:
            matched = waiting - unknown
            if matched > 0 and unknown > 0:
                m_noun = "session" if matched == 1 else "sessions"
                u_noun = "new session" if unknown == 1 else "new sessions"
                return (
                    f"note: {matched} {m_noun} in project {project} and {unknown} {u_noun} "
                    f"(project not yet known) have recent lines (from the last {window_seconds}s) "
                    f"not searchable yet{extra}; {search_again_advice(window_seconds)}"
                )
            if unknown > 0:
                u_noun = "new session" if unknown == 1 else "new sessions"
                verb = "has" if unknown == 1 else "have"
                return (
                    f"note: {unknown} {u_noun} (project not yet known) {verb} recent lines "
                    f"(from the last {window_seconds}s) not searchable yet{extra}; "
                    f"{search_again_advice(window_seconds)}"
                )
            m_noun = "session" if waiting == 1 else "sessions"
            verb = "has" if waiting == 1 else "have"
            return (
                f"note: {waiting} {m_noun} in project {project} {verb} recent lines "
                f"(from the last {window_seconds}s) not searchable yet{extra}; "
                f"{search_again_advice(window_seconds)}"
            )
        if source is not None:
            noun = "session has" if waiting == 1 else "sessions have"
            return (
                f"note: {waiting} {source} {noun} recent lines (from the last "
                f"{window_seconds}s) not searchable yet{extra}; "
                f"{search_again_advice(window_seconds)}"
            )
        noun = "session has" if waiting == 1 else "sessions have"
        return (
            f"note: {waiting} {noun} recent lines (from the last {window_seconds}s) "
            f"not searchable yet{extra}; {search_again_advice(window_seconds)}"
        )
    if waiting == 0:
        return (
            "note: whether this session has recent lines not saved yet could not be checked; "
            "run `recall show --fresh` to catch up."
        )
    noun = "session has" if waiting == 1 else "sessions have"
    return (
        f"note: {waiting} {noun} recent lines (from the last {window_seconds}s) "
        "not saved yet; run `recall show --fresh` to catch up."
    )


def seconds_behind(freshness: dict[str, Any]) -> float | None:
    """How much older the stored copy of a transcript is than its file, when known."""
    seconds = freshness.get("lag_seconds")
    if not isinstance(seconds, int | float) or isinstance(seconds, bool) or seconds < 0:
        return None
    return float(seconds)


def format_seconds_behind(seconds: float) -> str:
    if seconds < 1.0:
        return "<1s"
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.0f}m"
    if seconds < 86400.0:
        return f"{seconds / 3600.0:.0f}h"
    return f"{seconds / 86400.0:.0f}d"


def live_flush_incomplete_note(
    notice: FlushIncompleteNotice, behind_rows: list[dict[str, Any]]
) -> str | None:
    """Say which sessions `recall live` lists without their newest lines.

    The daemon counted them on the page it returned. The times are those its rows
    print; `behind_rows` are the rows of that page that are not current, and one
    whose file cannot be read prints that instead of a time.
    """
    elsewhere = notice.on_other_pages
    shown = min(notice.waiting_sessions - elsewhere, len(behind_rows))
    subjects: list[str] = []
    if shown > 0:
        times = [
            seconds_behind(row.get("freshness") or {})
            for row in behind_rows
            if source_unreadable_note(row) is None
        ]
        known = [seconds for seconds in times if seconds is not None]
        unknown = len(times) - len(known)
        details: list[str] = []
        if known:
            details.append(f"up to {format_seconds_behind(max(known))} behind")
        if unknown:
            details.append(f"time unknown for {unknown}" if known else "time unknown")
        noun = "session" if shown == 1 else "sessions"
        subjects.append(f"{shown} {noun} shown" + (f" ({', '.join(details)})" if details else ""))
    if elsewhere > 0:
        noun = "" if subjects else " session" if elsewhere == 1 else " sessions"
        subjects.append(f"{elsewhere}{noun} on other pages")
    if not subjects:
        return None
    verb = "has" if shown + elsewhere == 1 else "have"
    advice = (
        "run `recall live --fresh` to catch up"
        if elsewhere == 0
        else "`recall live --fresh` catches up one page at a time"
    )
    return f"note: {' and '.join(subjects)} {verb} lines not saved yet; {advice}."


def parse_flush_incomplete_notice(
    method: str,
    payload: dict[str, Any],
) -> FlushIncompleteNotice | None:
    """Validate a `flush_incomplete` notification."""
    if method != "flush_incomplete":
        return None
    uninspected = payload.get("uninspected_waiting") is True
    waiting = payload.get("waiting_sessions")
    if not isinstance(waiting, int) or isinstance(waiting, bool) or waiting < 0:
        return None
    if waiting == 0 and not uninspected:
        return None
    window = payload.get("window_seconds", RECENT_WRITE_WINDOW_SECONDS)
    window_int = (
        int(window)
        if isinstance(window, (int, float)) and not isinstance(window, bool) and window > 0
        else RECENT_WRITE_WINDOW_SECONDS
    )

    def part_of_waiting(field: str) -> int:
        count = payload.get(field, 0)
        if not isinstance(count, int) or isinstance(count, bool):
            return 0
        return max(0, min(count, waiting))

    return FlushIncompleteNotice(
        waiting_sessions=waiting,
        window_seconds=window_int,
        unknown_scope_sessions=part_of_waiting("unknown_scope_sessions"),
        uninspected_waiting=uninspected,
        on_other_pages=part_of_waiting("on_other_pages"),
    )


def render_flush_incomplete_notice(
    method: str,
    payload: dict[str, Any],
    *,
    action: Literal["search", "show"] = "search",
    project: str | None = None,
    source: str | None = None,
    session: str | None = None,
) -> None:
    """Emit a bounded-flush note on stderr for any output format."""
    parsed = parse_flush_incomplete_notice(method, payload)
    if parsed is None:
        return
    typer.echo(
        format_flush_incomplete_notice(
            parsed.waiting_sessions,
            window_seconds=parsed.window_seconds,
            action=action,
            project=project,
            source=source,
            session=session,
            unknown_scope_sessions=parsed.unknown_scope_sessions,
            uninspected_waiting=parsed.uninspected_waiting,
        ),
        err=True,
    )
    sys.stderr.flush()
