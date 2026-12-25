"""CI runs the suite in parts; a test in no part would go missing without a failure."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORTY_TESTS = """
import os, uuid, pytest
@pytest.mark.parametrize('n', range(40))
def test_sample(n): pass
"""


def _pytest(
    tests: Path, *arguments: str, machine: str = "first"
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            *(sys.executable, "-m", "pytest", "-p", "conftest", "--noconftest"),
            *("-o", "addopts=", "-q", str(tests), *arguments),
        ],
        cwd=ROOT,
        env={**os.environ, "MACHINE": machine},
        capture_output=True,
        text=True,
        timeout=60,
    )


def _ids(result: subprocess.CompletedProcess[str]) -> list[str]:
    assert result.returncode == 0, result.stdout + result.stderr
    return [line for line in result.stdout.splitlines() if "::" in line]


def _digest(tests: Path) -> str:
    path = tests.with_name("digest")
    _ids(_pytest(tests, "--collect-only", f"--write-collection-digest={path}"))
    return path.read_text()


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    path = tmp_path / "test_sample.py"
    path.write_text(FORTY_TESTS)
    return path


def test_every_test_is_in_exactly_one_part(sample: Path) -> None:
    digest = _digest(sample)
    parts = [
        _ids(_pytest(sample, "--collect-only", f"--part={i}/3", f"--collection-digest={digest}"))
        for i in range(3)
    ]
    assert all(parts)
    whole = _ids(_pytest(sample, "--collect-only"))
    assert len(whole) == 40
    assert sorted(test for part in parts for test in part) == sorted(whole)


@pytest.mark.parametrize("part", ["3/3", "-1/3", "0/0", "1", ""])
def test_a_part_that_does_not_exist_is_refused(sample: Path, part: str) -> None:
    result = _pytest(sample, "--collect-only", f"--part={part}")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--part" in result.stderr


def test_a_part_runs_with_the_digest_of_another_machine(sample: Path) -> None:
    arguments = ("-n", "2", "--part=0/2", f"--collection-digest={_digest(sample)}")
    result = _pytest(sample, *arguments, machine="second")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "unstable",
    [
        pytest.param(
            "@pytest.mark.parametrize('n', [uuid.uuid4().hex])\ndef test_odd(n): pass\n",
            id="ID differs between processes",
        ),
        pytest.param(
            "@pytest.mark.parametrize('n', [os.environ['MACHINE']])\ndef test_odd(n): pass\n",
            id="ID differs between machines",
        ),
        pytest.param(
            "if os.environ['MACHINE'] == 'first':\n    def test_odd(): pass\n",
            id="collected by some machines",
        ),
    ],
)
def test_no_part_passes_when_it_collects_other_tests(sample: Path, unstable: str) -> None:
    sample.write_text(FORTY_TESTS + unstable)
    digest = _digest(sample)
    for index in range(2):
        arguments = ("-n", "2", f"--part={index}/2", f"--collection-digest={digest}")
        result = _pytest(sample, *arguments, machine="second")
        assert result.returncode != 0, result.stdout
        assert f"--collection-digest is {digest}" in result.stdout


def test_a_part_without_a_digest_does_not_run(sample: Path) -> None:
    result = _pytest(sample, "--part=0/2")
    assert result.returncode != 0
    assert "--collection-digest is None" in result.stdout
