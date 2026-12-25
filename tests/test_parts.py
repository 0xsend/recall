"""CI runs the suite in parts; a test in no part would go missing without a failure."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _collect(tests: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            *(sys.executable, "-m", "pytest", "-p", "conftest", "--noconftest"),
            *("-o", "addopts=", "--collect-only", "-q", str(tests), *arguments),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _ids(result: subprocess.CompletedProcess[str]) -> list[str]:
    assert result.returncode == 0, result.stdout + result.stderr
    return [line for line in result.stdout.splitlines() if "::" in line]


@pytest.fixture
def forty_tests(tmp_path: Path) -> Path:
    path = tmp_path / "test_sample.py"
    path.write_text(
        "import pytest\n@pytest.mark.parametrize('n', range(40))\ndef test_sample(n): pass\n"
    )
    return path


def test_every_test_is_in_exactly_one_part(forty_tests: Path) -> None:
    parts = [_ids(_collect(forty_tests, "--part", f"{index}/3")) for index in range(3)]
    assert all(parts)
    whole = _ids(_collect(forty_tests))
    assert len(whole) == 40
    assert sorted(test for part in parts for test in part) == sorted(whole)


@pytest.mark.parametrize("part", ["3/3", "-1/3", "0/0", "1", ""])
def test_a_part_that_does_not_exist_is_refused(forty_tests: Path, part: str) -> None:
    result = _collect(forty_tests, f"--part={part}")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--part" in result.stderr
