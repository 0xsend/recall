"""Structured coverage shared by the fleet query commands."""

from typing import Any, Final, TypedDict

FLEET_PAGE_VERSION: Final = 2


class FleetHostRows(TypedDict):
    name: str
    received: int


class FleetHostFailure(TypedDict):
    name: str
    coverage: None
    error: str


class LiveEndpointPage(TypedDict):
    schema_version: int
    watching: bool | None
    coverage: dict[str, Any] | None
    next_cursor: str | None


class FleetLiveHost(LiveEndpointPage):
    name: str


type FleetHostReport = FleetHostRows | FleetHostFailure | FleetLiveHost


class FleetCoverage(TypedDict):
    complete: bool
    hosts: list[FleetHostReport]
    received: int
    returned: int
    truncated: bool
    hosts_ok: int
    hosts_failed: int


class FleetPage(TypedDict):
    schema_version: int
    watching: None
    sessions: list[dict[str, Any]]
    next_cursor: None
    coverage: FleetCoverage
