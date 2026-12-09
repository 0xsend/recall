"""In-process scheduler scenarios that can supply manager lifecycle results."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import pytest

from tests.scheduler_artifacts import query_artifacts
from tests.scheduler_bootstrap import account_home_within_namespace, install_scheduler_guard


def isolate_scheduler_account(root: Path) -> None:
    """Keep injected account records inside the pytest scheduler namespace."""
    install_scheduler_guard(root)
    from recall.services import service_records

    pytest.MonkeyPatch().setattr(
        service_records,
        "account_home",
        partial(account_home_within_namespace, service_records.account_home),
    )


@dataclass(frozen=True)
class SchedulerPlatform:
    """One modeled platform shared by the test and its CLI children."""

    name: Literal["linux", "darwin"]

    @property
    def environ(self) -> dict[str, str]:
        return {"FAKE_PLATFORM": self.name}

    @staticmethod
    def cli_setup() -> str:
        # Run after imports: imported native libraries still belong to the host.
        return 'sys.platform = os.environ["FAKE_PLATFORM"]\n'


class ArtifactScheduler:
    def __init__(self) -> None:
        from recall.services import daemon

        self.daemon = daemon
        self.run = subprocess.run
        self.lifecycle_query = daemon._run_lifecycle_query

    def _query_lifecycle(self, args: list[str]) -> subprocess.CompletedProcess[str] | None:
        if self.daemon._run_lifecycle_query is not self.lifecycle_query:
            return self.daemon._run_lifecycle_query(args)
        if subprocess.run is not self.run:
            return subprocess.run(args, check=False, capture_output=True, text=True, timeout=5)
        return None

    def query(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return query_artifacts(args, self._query_lifecycle)
