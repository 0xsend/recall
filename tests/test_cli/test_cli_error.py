from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
from recall.cli.contract import CliError, ErrorCode
from recall.cli.rpc import DaemonAnswerLostError, DaemonBusyError, DaemonUnreachableError
from recall.core.host_text import HostMessage
from recall.db import advisory_lock


@contextmanager
def _scope() -> Generator[None, None, None]:
    yield


@pytest.mark.parametrize(
    "error_type", [CliError, DaemonUnreachableError, DaemonAnswerLostError, DaemonBusyError]
)
@pytest.mark.parametrize("lock", [False, True], ids=["generator", "advisory-lock"])
def test_cli_error_propagates_unchanged(
    tmp_path: Path, error_type: type[CliError], lock: bool
) -> None:
    host_message = HostMessage(parts=("bad input",))
    error = error_type(ErrorCode.VALIDATION, "bad input", {"fields": ["unknown"]}, 2, host_message)
    manager = advisory_lock(tmp_path / "recall.lock") if lock else _scope()

    with pytest.raises(error_type) as raised, manager:
        raise error

    assert raised.value is error
    assert raised.value.code == ErrorCode.VALIDATION
    assert raised.value.message == "bad input"
    assert raised.value.details == {"fields": ["unknown"]}
    assert raised.value.exit_code == 2
    assert raised.value.host_message is host_message
    assert raised.value.__traceback__ is not None
    raised.value.add_note("exception metadata")
    assert raised.value.__notes__ == ["exception metadata"]


@pytest.mark.parametrize(
    "error_type", [CliError, DaemonUnreachableError, DaemonAnswerLostError, DaemonBusyError]
)
def test_cli_error_retains_immutable_value_fields(error_type: type[CliError]) -> None:
    error = error_type(code=ErrorCode.RUNTIME, message="failed")
    equal = error_type(code=ErrorCode.RUNTIME, message="failed")
    different = replace(error, message="different")

    assert error == equal
    assert hash(error) == hash(equal)
    assert type(different) is error_type
    assert different != error
    if error_type is not CliError:
        assert error != CliError(code=ErrorCode.RUNTIME, message="failed")
    for field in ("code", "message", "details", "exit_code", "host_message"):
        with pytest.raises(FrozenInstanceError):
            setattr(error, field, getattr(error, field))
        with pytest.raises(FrozenInstanceError):
            delattr(error, field)
