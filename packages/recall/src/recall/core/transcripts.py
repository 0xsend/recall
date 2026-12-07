"""Logical transcript names and their selected on-disk representations."""

from __future__ import annotations

import ctypes
import errno
import fnmatch
import os
import struct
import sys
import unicodedata
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Never

CODEX_PATTERN = "rollout*.jsonl"
MAX_COMPRESSED_CAPTURE_BYTES = 96 * 1024 * 1024
DIRECTORY_ENTRY_LIMIT = 65_536

_DARWIN_PC_CASE_SENSITIVE = 11
_ATTR_CMN_NAME = 0x00000001
_FSOPT_NOFOLLOW = 0x00000001
_NAME_HEADER = struct.Struct("=IiI")
_NAME_BYTES_MAX = 1024


def transcript_name_matches(name: str, pattern: str) -> bool:
    if pattern == CODEX_PATTERN:
        name = name.removesuffix(".zst")
    return fnmatch.fnmatchcase(name, pattern)


def physical_transcript_path(path: Path) -> Path:
    """Resolve an on-disk representation without losing its physical filename."""
    resolved = Path(os.path.realpath(path, strict=True))
    return physical_leaf_spelling(resolved)


def physical_leaf_spelling(resolved: Path) -> Path:
    """Recover a resolved leaf's stored spelling where lookup ignores case."""
    if sys.platform != "darwin":
        return resolved
    try:
        case_sensitive = os.pathconf(resolved.parent, _DARWIN_PC_CASE_SENSITIVE)
    except OSError as error:
        if error.errno in {errno.EINVAL, errno.ENOTSUP, errno.ENOSYS}:
            return resolved
        raise
    if case_sensitive != 0:
        return resolved
    original = resolved.lstat()
    try:
        if original.st_nlink > 1:
            replacement = _hard_link_spelling(resolved, original)
        else:
            replacement = resolved.with_name(_darwin_leaf_name(resolved))
        if replacement == resolved:
            return resolved
        replacement_status = replacement.lstat()
    except FileNotFoundError as error:
        _unproven_leaf(resolved, cause=error)
    if not _same_link(replacement_status, original):
        _unproven_leaf(resolved)
    if not _same_link(resolved.lstat(), original):
        _unproven_leaf(resolved)
    return replacement


def _unproven_leaf(path: Path, *, cause: OSError | None = None) -> Never:
    # A transient lookup failure can also mean a rename raced the metadata read.
    # Only a fresh lookup of the requested name can prove its disappearance.
    path.lstat()
    raise OSError(errno.EAGAIN, "transcript spelling changed during lookup", path) from cause


def _same_link(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino, left.st_nlink) == (right.st_dev, right.st_ino, right.st_nlink)


def _hard_link_spelling(path: Path, original: os.stat_result) -> Path:
    # getattrlist identifies the vnode, whose cached name may belong to a
    # different hard link. The requested directory entry owns this spelling.
    candidates: list[str] = []
    with os.scandir(path.parent) as entries:
        for count, entry in enumerate(entries, start=1):
            if count > DIRECTORY_ENTRY_LIMIT:
                raise OSError(errno.EAGAIN, "transcript directory entry limit exceeded", path)
            if entry.inode() != original.st_ino:
                continue
            if not _same_link(entry.stat(follow_symlinks=False), original):
                continue
            if entry.name == path.name:
                return path
            candidates.append(entry.name)
    if len(candidates) == 1:
        return path.with_name(candidates[0])
    normalized = unicodedata.normalize("NFD", path.name).casefold()
    equivalents = [
        name for name in candidates if unicodedata.normalize("NFD", name).casefold() == normalized
    ]
    if len(equivalents) == 1:
        return path.with_name(equivalents[0])
    _unproven_leaf(path)


class _AttributeList(ctypes.Structure):
    _fields_ = [
        ("bitmapcount", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("commonattr", ctypes.c_uint32),
        ("volattr", ctypes.c_uint32),
        ("dirattr", ctypes.c_uint32),
        ("fileattr", ctypes.c_uint32),
        ("forkattr", ctypes.c_uint32),
    ]


@lru_cache(maxsize=1)
def _darwin_getattrlist() -> Callable[..., int]:
    getattrlist = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).getattrlist
    getattrlist.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_AttributeList),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    ]
    getattrlist.restype = ctypes.c_int
    return getattrlist


def _darwin_leaf_name(path: Path) -> str:
    attributes = _AttributeList(bitmapcount=5, commonattr=_ATTR_CMN_NAME)
    buffer = ctypes.create_string_buffer(_NAME_HEADER.size + _NAME_BYTES_MAX)
    result = _darwin_getattrlist()(
        os.fsencode(path), ctypes.byref(attributes), buffer, len(buffer), _FSOPT_NOFOLLOW
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), path)
    total, offset, length = _NAME_HEADER.unpack_from(buffer)
    start = 4 + offset  # attrreference_t offsets are relative to the reference.
    end = start + length
    if not (_NAME_HEADER.size <= start < end <= total <= len(buffer) and length > 1):
        raise OSError(errno.EIO, "invalid transcript name attribute bounds", path)
    data = buffer.raw
    name = data[start : end - 1]
    if data[end - 1 : end] != b"\0" or b"\0" in name or b"/" in name or name in {b".", b".."}:
        raise OSError(errno.EIO, "invalid transcript name attribute", path)
    return os.fsdecode(name)


def transcript_identity(path: Path) -> Path:
    """Resolve aliases and retain the plain name across Codex compression."""
    physical = physical_transcript_path(transcript_file(path.expanduser()))
    plain = plain_transcript_path(physical)
    if plain == physical:
        return plain
    try:
        return physical_transcript_path(plain)
    except FileNotFoundError:
        # An absent or dangling plain sibling must not redirect compressed bytes.
        return plain


def require_transcript_path(path: Path) -> None:
    """Check that a previously admitted logical pathname still owns its spelling."""
    try:
        if transcript_identity(path) == path:
            return
    except FileNotFoundError:
        pass
    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))


def plain_transcript_name(name: str) -> str:
    if name.endswith(".jsonl.zst") and transcript_name_matches(name, CODEX_PATTERN):
        return name.removesuffix(".zst")
    return name


def plain_transcript_path(path: Path) -> Path:
    """The lexical identity, for directory walkers that already resolved aliases."""
    name = path.name
    plain = plain_transcript_name(name)
    return path if plain == name else path.with_name(plain)


def transcript_file(path: Path) -> Path:
    """Select plain first; a missing Codex plain path may have a Zstd sibling.

    Only Codex rollout names admit a compressed representation. IO errors
    other than absence propagate rather than silently selecting older bytes.
    """
    if not transcript_name_matches(path.name, CODEX_PATTERN):
        return path
    plain = plain_transcript_path(path)
    try:
        plain.stat()
    except FileNotFoundError:
        return plain.with_suffix(".jsonl.zst")
    return plain


def transcript_path_key(path: str | Path) -> str:
    """Canonical channel spelling, retaining Codex's plain name across compression.

    For accessible files this matches `sessions.source_path`, because this
    is both the channel key and the key the index is queried by. The watcher
    sees the path the harness writes, a caller reads the path the index stored,
    and on a host whose `$HOME` or `~/.claude` is a symlink — or on macOS,
    where `/tmp` is one — those are different strings for the same file.
    Without one spelling, `--fresh` waits out its whole timeout on a session
    that was just indexed.

    An inaccessible representation still needs a key for notification and
    retry settlement. Best-effort alias resolution retains its plain spelling;
    content capture independently requires successful physical selection and
    reports IO failures. A channel key never establishes source currentness.
    """
    expanded = Path(path).expanduser()
    try:
        return str(transcript_identity(expanded))
    except OSError:
        return os.path.realpath(plain_transcript_path(expanded))
