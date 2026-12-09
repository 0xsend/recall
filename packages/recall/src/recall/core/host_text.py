"""Typed host fragments for the wire and human diagnostics."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, InstanceOf, StrictBool

from recall.core.host_format import HostDiagnostic as HostDiagnostic
from recall.core.host_format import HostMessageError as HostMessageError
from recall.core.host_format import HostValue as HostValue
from recall.core.host_format import format_host as format_host


class HostText(BaseModel):
    """A host fragment whose string conversion always uses the terminal encoding."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    value: str
    quoted: StrictBool = False

    def raw(self) -> str:
        return repr(self.value) if self.quoted else self.value

    def __str__(self) -> str:
        encoded = format_host(self.value)
        return repr(self.value) if self.quoted and encoded == self.value else encoded


class HostMessage(BaseModel):
    """Keep host fragments distinct until a structured or terminal view is selected."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    # Retain string subtypes so composed refusals keep their typed text view.
    parts: tuple[InstanceOf[str] | HostText, ...]

    def raw(self) -> str:
        return "".join(part.raw() if isinstance(part, HostText) else part for part in self.parts)

    def text(self) -> str:
        return "".join(str(part) for part in self.parts)
