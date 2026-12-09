"""Install the scheduler boundary before a test child imports the product."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import Any

_SERVICE_RECORDS = "recall.services.service_records"
_ACCOUNT_HOME_STUB = "_recall_test_account_home"
_scheduler_root: Path | None = None
_scheduler_guard_installed = False


def install_scheduler_guard(root: Path) -> None:
    global _scheduler_root, _scheduler_guard_installed
    _scheduler_root = root
    if _scheduler_guard_installed:
        return
    find_executable = shutil.which

    def guard(event: str, args: tuple[Any, ...]) -> None:
        namespace = _scheduler_root
        assert namespace is not None
        if event == "subprocess.Popen":
            executable = os.fsdecode(args[0])
            if Path(executable).name in {"systemctl", "launchctl", "crontab"}:
                env = args[3] or os.environ
                resolved = Path(
                    find_executable(executable, path=env.get("PATH", os.defpath)) or executable
                ).resolve()
                if not resolved.is_relative_to(namespace):
                    raise RuntimeError(f"test isolation forbids real scheduler: {resolved}")
        elif event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            if path.name in {
                "it.send.recall.daemon.plist",
                "xyz.metalrodeo.recall.daemon.plist",
            } and (
                not path.absolute().is_relative_to(namespace)
                or not path.resolve().is_relative_to(namespace)
            ):
                raise RuntimeError(f"test isolation forbids external service artifact: {path}")

    sys.addaudithook(guard)
    _scheduler_guard_installed = True


def account_home_within_namespace(read_account_home: Callable[[], Path]) -> Path:
    namespace = _scheduler_root
    assert namespace is not None
    for candidate in (read_account_home(), Path.home()):
        if candidate.resolve().is_relative_to(namespace):
            return candidate
    raise RuntimeError("test account home escapes scheduler namespace")


def _recall_test_account_home() -> Path:
    # The loader supplies the guarded callback before executing the product module.
    raise RuntimeError("test scheduler account seam has no guarded lookup")


def account_home() -> Path:
    return _recall_test_account_home()


class _AccountLoader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.InspectLoader) -> None:
        self.loader = loader

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        code = self.loader.get_code(module.__name__)
        if code is None:
            raise ImportError("no Python code for the test scheduler account seam")
        definitions = [
            item
            for item in code.co_consts
            if isinstance(item, CodeType) and item.co_qualname == "account_home"
        ]
        if len(definitions) != 1:
            raise ImportError("expected one test scheduler account seam")
        original = definitions[0]
        if original.co_argcount or original.co_kwonlyargcount or original.co_freevars:
            raise ImportError("test scheduler account seam signature changed")
        replacement = account_home.__code__
        protected = code.replace(
            co_consts=tuple(replacement if item is original else item for item in code.co_consts)
        )
        read_account_home = FunctionType(original, module.__dict__)
        module.__dict__[_ACCOUNT_HOME_STUB] = partial(
            account_home_within_namespace, read_account_home
        )
        exec(protected, module.__dict__)
        guarded = module.__dict__.get("account_home")
        if not isinstance(guarded, FunctionType) or guarded.__code__ is not replacement:
            raise ImportError("test scheduler account seam was not installed")


class _AccountFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != _SERVICE_RECORDS:
            return None
        if target is not None:
            raise ImportError("cannot reload the test scheduler account module")
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not isinstance(spec.loader, importlib.abc.InspectLoader):
            raise ImportError("expected a Python loader for the test scheduler account seam")
        spec.loader = _AccountLoader(spec.loader)
        return spec


def isolate_child_scheduler_account(root: Path) -> None:
    install_scheduler_guard(root)
    if _SERVICE_RECORDS in sys.modules:
        raise RuntimeError("test scheduler account module was already imported")
    sys.meta_path.insert(0, _AccountFinder())
