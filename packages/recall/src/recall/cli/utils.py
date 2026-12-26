from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from typing import Any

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
                " inspect freshness for remaining lag or source limitations"
            )
        parts.append(prefix + explanation)
    sentences = [part.removesuffix(".") + "." for part in parts[:-1]]
    return "note: " + " ".join([*sentences, parts[-1]])


def format_flush_incomplete_notice(
    waiting_sessions: int,
    *,
    window_seconds: int = 10,
    action: str = "search",
) -> str:
    """Format the plain-language notice when a bounded reader flush leaves sessions waiting."""
    noun = "session has" if waiting_sessions == 1 else "sessions have"
    if action == "search":
        effect = "not searchable yet; run the search again to include them."
    else:
        effect = f"not saved yet; run {action} again to include them."
    return (
        f"Warning: {waiting_sessions} {noun} lines from the last {window_seconds} seconds "
        f"that are {effect}"
    )


def parse_flush_incomplete_notice(
    method: str,
    payload: dict[str, Any],
) -> tuple[int, int] | None:
    """Validate a `flush_incomplete` notification; return `(waiting, window_seconds)` or None."""
    if method != "flush_incomplete":
        return None
    waiting = payload.get("waiting_sessions")
    if not isinstance(waiting, int) or isinstance(waiting, bool) or waiting <= 0:
        return None
    window = payload.get("window_seconds", 10)
    window_int = (
        int(window)
        if isinstance(window, (int, float)) and not isinstance(window, bool) and window > 0
        else 10
    )
    return waiting, window_int


def render_flush_incomplete_notice(
    method: str,
    payload: dict[str, Any],
    *,
    action: str = "search",
) -> None:
    """Emit a bounded-flush warning on stderr for any output format."""
    parsed = parse_flush_incomplete_notice(method, payload)
    if parsed is None:
        return
    waiting, window_int = parsed
    typer.echo(
        format_flush_incomplete_notice(waiting, window_seconds=window_int, action=action),
        err=True,
    )
    sys.stderr.flush()
