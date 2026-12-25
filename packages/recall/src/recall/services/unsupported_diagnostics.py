"""Bounded parser-diagnostic payload and the status summary an agent can file from.

The catalog parks a file that holds an unsupported record. The payload must name
each record. A kind-only list cannot be filed or fixed without paging the
catalog and opening the transcript.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import duckdb

from recall.core.models import DIAGNOSTIC_RECORD_LIMIT, ParseDiagnostic
from recall.db.mutations import execute_count
from recall.db.source_files import SOURCE_PARKED_UNSUPPORTED
from recall.parsers import all_parsers
from recall.parsers.revision import parser_revision

UNSUPPORTED_SUMMARY_FILE_LIMIT = 256
UNSUPPORTED_SUMMARY_GROUP_LIMIT = 8
UNSUPPORTED_SUMMARY_PATH_LIMIT = 3

# The record that ended a capture is listed first; older payloads hold bare kinds.
_TORN_PARK = (
    "last_error = 'incomplete capture' AND COALESCE("
    "json_extract_string(diagnostics, '$.records[0].kind'), "
    "json_extract_string(diagnostics, '$.records[0]')) = 'unterminated_tail'"
)


@dataclass
class UnsupportedGroup:
    source: str
    detail: str | None
    detail_omitted: bool
    files: int = 0
    sample_paths: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "detail": self.detail,
            "detail_omitted": self.detail_omitted,
            "files": self.files,
            "sample_paths": self.sample_paths,
        }


def diagnostic_payload(diagnostics: Sequence[ParseDiagnostic]) -> dict[str, object]:
    """Serialize the first bounded slice of parser diagnostics.

    ``detail`` and ``byte_offset`` are the filing facts. A later reader treats a
    record without ``detail`` as an older payload and does not invent one.
    Unsupported records come last: a transcript can hold more of them than the
    slice, and the record that stopped a capture is the one to act on.
    """
    ordered = sorted(diagnostics, key=lambda diagnostic: diagnostic.is_unsupported_record)
    records: list[dict[str, object]] = []
    for diagnostic in ordered[:DIAGNOSTIC_RECORD_LIMIT]:
        assert diagnostic.byte_offset >= 0
        records.append(
            {
                "kind": diagnostic.kind,
                "detail": diagnostic.bounded_detail,
                "byte_offset": diagnostic.byte_offset,
            }
        )
    return {"records": records}


def reopen_outdated_parks(conn: duckdb.DuckDBPyConnection, now: float) -> int:
    """Retry parks whose parser identity is absent or no longer matches.

    The next commit that parks the source stamps the parser that actually parsed
    it. A successful retry clears the park; a rejected capture becomes an ordinary
    retryable failure. Startup itself changes only eligibility, so an interrupted
    retry remains owed. Supported sources and missing files are never reopened.

    An unterminated tail is retried too: builds up to 0.50.9 could park a source
    whose line was finished while they read it. A malformed record is not, since
    every parse stops at it until the bytes change.
    """
    revisions = [(parser.source.value, parser_revision(type(parser))) for parser in all_parsers()]
    placeholders = ", ".join("(?, ?)" for _ in revisions)
    return execute_count(
        conn,
        f"""UPDATE source_files
               SET next_retry_at = 0
              FROM (VALUES {placeholders}) AS parser(source, revision)
             WHERE source_files.source = parser.source
               AND (last_error = 'unsupported' OR {_TORN_PARK})
               AND NOT missing
               AND next_retry_at > ?
               AND json_extract_string(diagnostics, '$.parser_revision')
                   IS DISTINCT FROM parser.revision""",
        [*(value for revision in revisions for value in revision), now],
    )


def unsupported_summary(conn: duckdb.DuckDBPyConnection) -> dict[str, object]:
    """Aggregate parked unsupported files into a bounded filing summary."""
    rows = conn.execute(
        f"""SELECT source, source_path, CAST(diagnostics AS VARCHAR)
             FROM source_files
            WHERE {SOURCE_PARKED_UNSUPPORTED}
            ORDER BY source, source_path
            LIMIT ?""",
        [UNSUPPORTED_SUMMARY_FILE_LIMIT + 1],
    ).fetchall()
    truncated = len(rows) > UNSUPPORTED_SUMMARY_FILE_LIMIT
    files = rows[:UNSUPPORTED_SUMMARY_FILE_LIMIT]
    groups: OrderedDict[tuple[str, str, bool], UnsupportedGroup] = OrderedDict()
    for source, source_path, raw in files:
        for detail, omitted in _details(raw):
            key = (str(source), detail, omitted)
            group = groups.get(key)
            if group is None:
                group = UnsupportedGroup(
                    source=str(source),
                    detail=None if omitted else detail,
                    detail_omitted=omitted,
                )
                groups[key] = group
            group.files += 1
            if len(group.sample_paths) < UNSUPPORTED_SUMMARY_PATH_LIMIT:
                group.sample_paths.append(str(source_path))
    ordered = sorted(groups.values(), key=lambda group: (-group.files, group.source))
    return {
        "files": len(files),
        "groups": [group.as_dict() for group in ordered[:UNSUPPORTED_SUMMARY_GROUP_LIMIT]],
        "truncated": truncated or len(ordered) > UNSUPPORTED_SUMMARY_GROUP_LIMIT,
    }


def _details(raw: object) -> list[tuple[str, bool]]:
    payload = _decode(raw)
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        return [("unsupported_record", True)]
    found: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()
    for record in records[:DIAGNOSTIC_RECORD_LIMIT]:
        if isinstance(record, str):
            item = (record or "unsupported_record", True)
        elif isinstance(record, dict):
            detail = record.get("detail")
            if isinstance(detail, str) and detail.strip():
                item = (detail.strip(), False)
            else:
                kind = record.get("kind")
                item = (str(kind) if isinstance(kind, str) and kind else "unsupported_record", True)
        else:
            continue
        if item not in seen:
            seen.add(item)
            found.append(item)
    return found or [("unsupported_record", True)]


def _decode(raw: object) -> object:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}
