from typing import TYPE_CHECKING

from recall.core.bash import BashCommand, parse_bash_command
from recall.core.config import AppConfig, FtsConfig
from recall.core.ids import message_id, session_id, tool_call_id
from recall.core.time import parse_since
from recall.core.types import Role, Source, parse_source

if TYPE_CHECKING:
    from recall.core.models import Message, Session, ToolCall


def __getattr__(name: str):
    if name in {"Message", "Session", "ToolCall"}:
        from recall.core import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AppConfig",
    "BashCommand",
    "FtsConfig",
    "Message",
    "Role",
    "Session",
    "Source",
    "ToolCall",
    "message_id",
    "parse_bash_command",
    "parse_since",
    "parse_source",
    "session_id",
    "tool_call_id",
]
