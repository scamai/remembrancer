"""Stage-scoped, cross-process cache of folds over the sealed verification history.

GAPS G40. Inside a nightly stage the sealed verification history is the live
tree's (40 sealed pairs, ~4.9 GB on 2026-12-09), and every stage process that loads
the serving gate (``retrieve.verification``) or the contested labels
(``retrieve.contested``) would fold all of it again: about 1 s per sealed segment
for the gate, and the in-process caches die with each process. The runner hands
the stage one private directory (``REMEMBRANCER_VERIFICATION_SEALED_CACHE``, mode 0700,
inside the stage workspace and removed with it). The first stage process to miss
folds under an exclusive lock there and records the fold with the exact keys it
vouches for; later processes recompute those keys from the live files as they
always do and reuse the record only when the keys are equal. A changed sealed
file is therefore a miss that re-runs the full fold, exactly as it is for the
in-process caches.

Trust: a record is as trustworthy as the stage's own current ledger. Both are
writable only by the pipeline user -- the directory and every record must be
owned by this effective uid with no group or other access -- and the ledger's
head chain is a checksum, not a MAC, so a writer able to forge a record could
equally rewrite that ledger and its head. Anything unexpected (shape, owner,
mode, size, keys) is a miss, never an error. The directory is consulted only for
a root the runner bound to the live history
(``remembrancerlib.verification_audit.sealed_cache_dir``), never by the live tree.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import stat
from typing import Any, Iterator

from remembrancerlib.verification_audit import read_descriptor_all

_MAX_RECORD_BYTES = 512 * 1024 * 1024
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _private(metadata: os.stat_result) -> bool:
    return metadata.st_uid == os.geteuid() and not stat.S_IMODE(metadata.st_mode) & 0o077


@contextmanager
def locked_directory(path: str | None, name: str) -> Iterator[int | None]:
    """The cache directory's descriptor, held under ``<name>.lock`` exclusively.

    Yields ``None`` -- the caller folds without sharing -- when ``path`` is unset
    or is not a private directory of this euid (opened without following a
    symlink). The lock makes one process fold while the others wait for its
    record instead of each folding alone; a lock that cannot be taken only
    loses that, never correctness.
    """
    if not path:
        yield None
        return
    try:
        directory = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW)
    except OSError:
        yield None
        return
    lock = -1
    try:
        metadata = os.fstat(directory)
        if not stat.S_ISDIR(metadata.st_mode) or not _private(metadata):
            yield None
            return
        try:
            lock = os.open(f"{name}.lock", os.O_RDWR | os.O_CREAT | _NOFOLLOW, 0o600,
                           dir_fd=directory)
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError:
            if lock >= 0:
                os.close(lock)
                lock = -1
        yield directory
    finally:
        if lock >= 0:
            try:
                fcntl.flock(lock, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(lock)
        os.close(directory)


def read_record(directory: int, name: str, keys: Any) -> Any:
    """The ``value`` of record ``<name>.json`` when its ``keys`` equal ``keys``.

    ``keys`` must be JSON-shaped (lists, not tuples). ``None`` on any doubt.
    """
    try:
        descriptor = os.open(f"{name}.json", os.O_RDONLY | _NOFOLLOW, dir_fd=directory)
    except OSError:
        return None
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or not _private(metadata):
            return None
        payload = json.loads(read_descriptor_all(descriptor, _MAX_RECORD_BYTES))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return None
    finally:
        os.close(descriptor)
    if not isinstance(payload, dict) or payload.get("keys") != keys:
        return None
    return payload.get("value")


def write_record(directory: int, name: str, keys: Any, value: Any) -> None:
    """Best effort: write ``<name>.json`` (0600) beside, then rename over it."""
    try:
        body = json.dumps({"keys": keys, "value": value},
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        return
    temporary = f".{name}.{os.getpid()}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _NOFOLLOW,
                             0o600, dir_fd=directory)
    except OSError:
        return
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(body)
        while view:
            view = view[os.write(descriptor, view):]
        os.close(descriptor)
        descriptor = -1
        os.replace(temporary, f"{name}.json", src_dir_fd=directory, dst_dir_fd=directory)
    except OSError:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=directory)
        except OSError:
            pass


def string_map(value: Any) -> dict[str, str] | None:
    """``value`` when it is a ``dict[str, str]``, else ``None``."""
    if not isinstance(value, dict):
        return None
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        return None
    return value
