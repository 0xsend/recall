"""Host formatting and typed diagnostics for terminal output."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.core.host_text import HostMessage, HostText


def format_host(host: str) -> str:
    """Encode scalar values and isolated surrogates as one recoverable ASCII value."""
    return host if re.fullmatch(r"[A-Za-z0-9._-]+", host) else json.dumps(host, ensure_ascii=True)


class HostValue(str):
    """Inventory identity with safe text conversion and explicit raw access.

    The underlying string stays raw for JSON encoders and string equality.
    String operations can discard the type; retain it until a data boundary.
    """

    def __new__(cls, value: str):
        return super().__new__(cls, str.__str__(value))

    def raw(self) -> str:
        return str.__str__(self)

    def __str__(self) -> str:
        return format_host(self.raw())

    def __format__(self, format_spec: str) -> str:
        return format(str(self), format_spec)

    def quoted(self) -> HostText:
        """Preserve historical quotes around plain names in inventory errors."""
        from recall.core.host_text import HostText

        return HostText(value=self.raw(), quoted=True)


class HostMessageError(ValueError):
    """A refusal with raw compatibility text and separately typed host fragments."""

    def __init__(self, message: HostMessage) -> None:
        self.host_message = message
        super().__init__(message.raw())


class HostDiagnostic(str):
    """A raw structured error string whose terminal conversion retains host typing.

    JSON encodes the underlying string without calling __str__. Ordinary text
    conversion uses the encoded view, including the existing excerpt policy.
    """

    _message: HostMessage
    _excerpt: Callable[[str], str]

    def __new__(cls, message: HostMessage, excerpt: Callable[[str], str]):
        value = super().__new__(cls, excerpt(message.raw()))
        value._message = message
        value._excerpt = excerpt
        return value

    def __str__(self) -> str:
        return self._excerpt(self._message.text())

    def raw(self) -> str:
        return str.__str__(self)

    def __format__(self, format_spec: str) -> str:
        return format(str(self), format_spec)

    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[HostMessage, Callable[[str], str]], dict[str, object]]:
        return (self._message, self._excerpt), {}
