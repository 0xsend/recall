"""Local context prerequisites checked before the daemon starts serving."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import signal
import sys
from contextlib import suppress

from recall.core.config import ContextConfig
from recall.services.context_backends import (
    ContextBackendUnavailableError,
    ensure_context_backend,
)

logger = logging.getLogger(__name__)

NATIVE_PROBE_SECONDS = 2.0
PROBE_DIAGNOSTIC_BYTES = 4096
_PROBE_COMPLETE = b"recall prerequisites complete\n"


def require_mlx_package() -> None:
    # These are cheap, definite negative results even when the host cannot finish
    # initializing the native runtime within the startup check's budget.
    for name in ("mlx_lm", "mlx"):
        if importlib.util.find_spec(name) is None:
            raise ContextBackendUnavailableError(
                "llm-local", ModuleNotFoundError(f"No module named {name!r}")
            )


async def _read_tail(stream: asyncio.StreamReader, capacity: int) -> bytes:
    tail = b""
    while chunk := await stream.read(PROBE_DIAGNOSTIC_BYTES):
        tail = (tail + chunk)[-capacity:]
    return tail


def _exit_detail(returncode: int) -> str:
    detail = f"startup prerequisite probe exited with status {returncode}"
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        return f"{detail} ({name})"
    return f"{detail} without completing prerequisite checks"


async def _check_native_mlx() -> None:
    # Shield creation so cancellation cannot lose the process handle during spawn.
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "recall.services.context_backends.startup",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    )
    process: asyncio.subprocess.Process | None = None
    try:
        async with asyncio.timeout(NATIVE_PROBE_SECONDS):
            process = await asyncio.shield(spawn)
            assert process.stdout is not None and process.stderr is not None
            async with asyncio.TaskGroup() as tasks:
                proof = tasks.create_task(_read_tail(process.stdout, len(_PROBE_COMPLETE)))
                diagnostic = tasks.create_task(_read_tail(process.stderr, PROBE_DIAGNOSTIC_BYTES))
                try:
                    returncode = await process.wait()
                finally:
                    await _reap(process)
            if returncode != 0 or proof.result() != _PROBE_COMPLETE:
                raise ContextBackendUnavailableError(
                    "llm-local",
                    RuntimeError(
                        diagnostic.result().decode(errors="replace").strip()
                        or _exit_detail(returncode)
                    ),
                )
    except TimeoutError:
        logger.warning(
            "llm-local native prerequisites could not be confirmed within %gs; "
            "indexing will check the configured model at run start",
            NATIVE_PROBE_SECONDS,
        )
    except OSError as err:
        logger.warning("could not run the llm-local native prerequisite check: %s", err)
    finally:
        if process is None:
            # A cancellation during creation still owns the eventual child.
            with suppress(OSError):
                await _reap(await spawn)


async def _reap(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    await process.wait()


async def require_context_prerequisites(config: ContextConfig) -> None:
    """Check local support without loading context weights or requesting inference."""
    if config.mode == "llm-local":
        require_mlx_package()
        await _check_native_mlx()
    else:
        ensure_context_backend(config)


def main() -> int:
    # Set the progress defaults before importing packages that read them.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    try:
        import mlx_lm

        if not callable(mlx_lm.load) or not callable(mlx_lm.generate):
            raise RuntimeError("mlx_lm does not provide load and generate")
    except Exception as err:
        # This worker only performs the optional native import boundary. The
        # owner adds the configuration and remediation to the bounded cause.
        print(str(err), file=sys.stderr)
        return 1
    sys.stdout.buffer.write(_PROBE_COMPLETE)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
