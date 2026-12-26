"""Durable queue for ``remembrancer_remember`` calls that arrive while the pipeline holds its lock.

``remember()`` writes a note under ``pipeline.lock`` and takes it with
``blocking=False``. A catch-up run holds that lock for most of the day, so a
remember call used to fail with ``PipelineBusyError`` and the caller lost the
fact (14 of the 19 remember calls in `state/mcp_audit.jsonl`, 2026-10-21 to
2026-12-08). Plan item 7a.

A busy call now writes its intent here instead and replies ``queued``. The
intent is the call's arguments plus the server-verified identity, so the
replay re-runs every gate (ACL, ``file_back``, supersession) as that same
caller. Nothing here decides whether a write is allowed.

Layout: ``state/remember_spool/intents/<queued_ms>-<idem_key>.json``, one 0600
file per distinct call. It sits inside the remember spool directory, which the
isolation contract already keeps on the serving tree only: never copied into a
stage, never copied back, never published.

* ``idem_key`` is a sha256 over the fields that define the write. A repeated
  busy call finds its key already queued and does not add a second file.
* The consumer is the pipeline run, on the live tree, under the lock it already
  holds: ``remembrancerlib.event.drain_spool_holding_pipeline_lock`` replays the
  intents right after it drains the event spool (``retrieve.query.
  replay_queued_remembers``). The run's snapshot then sees the note as live
  dirt and the same run publishes it.
* An intent is removed only after its note is on disk. A crash in between
  replays it again, and ``remember()`` finds the note it already wrote by its
  name, which is made from the intent's file name.
* An intent the replay refuses (a gate said no) moves to ``quarantine/`` with
  its reason beside it. An intent that raises stays for the next run.

This module never imports the retrieval layer: it only stores and lists.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Iterator, Optional

from .locks import remember_spool_lock

INTENTS_DIRNAME = "intents"
QUARANTINE_DIRNAME = "quarantine"
REASON_SUFFIX = ".reason"

#: The fields that define one remember write. The key is computed over these
#: only, so the queue time and the stamped date never split a duplicate.
KEY_FIELDS = ("fact", "supersedes", "entities", "domain", "identity", "source")


class IntentError(ValueError):
    """An intent file that cannot be replayed as written."""


def intents_dir(root: str) -> str:
    return os.path.join(os.path.abspath(root), "state", "remember_spool", INTENTS_DIRNAME)


def quarantine_dir(root: str) -> str:
    return os.path.join(intents_dir(root), QUARANTINE_DIRNAME)


def _normalized(fields: dict[str, Any]) -> dict[str, Any]:
    """The key fields with their types checked; raises ``IntentError``."""
    out: dict[str, Any] = {}
    fact = fields.get("fact")
    if not isinstance(fact, str) or not fact:
        raise IntentError("intent fact must be a non-empty string")
    out["fact"] = fact
    for name in ("supersedes", "domain", "identity", "source"):
        value = fields.get(name)
        if value is not None and not isinstance(value, str):
            raise IntentError(f"intent {name} must be a string or null")
        out[name] = value
    entities = fields.get("entities")
    if entities is not None:
        if not isinstance(entities, list) or not all(isinstance(e, str) for e in entities):
            raise IntentError("intent entities must be a list of strings or null")
        entities = list(entities)
    out["entities"] = entities
    return out


def intent_key(fields: dict[str, Any]) -> str:
    """sha256 over the canonical JSON of the write-defining fields."""
    canonical = json.dumps(
        {name: _normalized(fields)[name] for name in KEY_FIELDS},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fsync_directory(directory: str) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_directory(path: str) -> None:
    """Create ``path`` (0700) and persist every new directory entry."""
    missing: list[str] = []
    probe = path
    while not os.path.isdir(probe):
        missing.append(probe)
        probe = os.path.dirname(probe)
    for directory in reversed(missing):
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass
        _fsync_directory(os.path.dirname(directory))


def _intent_files(directory: str) -> list[str]:
    try:
        names = sorted(n for n in os.listdir(directory) if n.endswith(".json"))
    except FileNotFoundError:
        return []
    return [os.path.join(directory, name) for name in names]


def _key_of(path: str) -> str:
    stem = os.path.basename(path)[: -len(".json")]
    return stem.split("-", 1)[1] if "-" in stem else stem


def queued_path(root: str, key: str) -> Optional[str]:
    """The queued file for ``key``, or ``None``."""
    for path in _intent_files(intents_dir(root)):
        if _key_of(path) == key:
            return path
    return None


def queue_intent(root: str, fields: dict[str, Any], *, at: str) -> tuple[str, bool]:
    """Persist one remember intent. Returns ``(idem_key, created)``.

    ``created`` is ``False`` when the same key is already queued: the queue
    then holds one file for both calls. Never touches ``pipeline.lock``.
    """
    normalized = _normalized(fields)
    key = intent_key(normalized)
    record = dict(normalized)
    record.update({
        "idem_key": key,
        "at": at,
        "queued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    payload = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    directory = intents_dir(root)
    with remember_spool_lock(root):
        if queued_path(root, key) is not None:
            return key, False
        _ensure_directory(directory)
        name = f"{int(time.time() * 1000):015d}-{key}.json"
        from .atomic import durable_replace_bytes

        durable_replace_bytes(os.path.join(directory, name), payload, mode=0o600,
                              prefix=".intent-")
    return key, True


def read_intent(path: str) -> dict[str, Any]:
    """One intent, validated; raises ``IntentError`` or ``OSError``."""
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        record = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise IntentError(f"intent does not parse: {exc}") from exc
    if not isinstance(record, dict):
        raise IntentError("intent is not a JSON object")
    normalized = _normalized(record)
    key = intent_key(normalized)
    if record.get("idem_key") != key or _key_of(path) != key:
        raise IntentError("intent idem_key does not match its fields")
    at = record.get("at")
    if at is not None and not isinstance(at, str):
        raise IntentError("intent at must be a string or null")
    normalized.update({"idem_key": key, "at": at, "queued_at": record.get("queued_at")})
    return normalized


def iter_intent_paths(root: str) -> Iterator[str]:
    """Queued intent files, oldest first."""
    yield from _intent_files(intents_dir(root))


def queued_count(root: str) -> int:
    return len(_intent_files(intents_dir(root)))


def quarantined_intents(root: str) -> list[str]:
    return _intent_files(quarantine_dir(root))


def remove_intent(root: str, path: str) -> None:
    """Delete a replayed intent durably. Idempotent."""
    with remember_spool_lock(root):
        try:
            os.unlink(path)
        except FileNotFoundError:
            return
        _fsync_directory(os.path.dirname(path))


def quarantine_intent(root: str, path: str, reason: str) -> None:
    """Move an intent the replay refused to ``quarantine/``, reason first."""
    from .atomic import durable_replace_bytes

    with remember_spool_lock(root):
        if not os.path.exists(path):
            return
        directory = quarantine_dir(root)
        _ensure_directory(directory)
        target = os.path.join(directory, os.path.basename(path))
        durable_replace_bytes(target + REASON_SUFFIX, (reason + "\n").encode("utf-8"),
                              mode=0o600, prefix=".intent-")
        os.replace(path, target)
        _fsync_directory(directory)
        _fsync_directory(os.path.dirname(path))
    print(f"[remembrancerlib] remember intents: quarantined {os.path.basename(path)}: {reason}",
          file=sys.stderr, flush=True)
