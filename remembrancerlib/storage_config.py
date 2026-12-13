"""Resolve an event store destination without loading a storage backend."""
from __future__ import annotations

import os
from typing import Any


def event_store_target(spec: Any, events_dir: str = "events") -> tuple[str, str]:
    """Resolve a configured backend and destination without opening it."""
    if spec in (None, "", "files", "file"):
        return "files", events_dir
    if isinstance(spec, str):
        backend, sep, rest = spec.partition(":")
        if not sep:
            raise ValueError(f"event store spec needs <backend>:<target>: {spec!r}")
        spec = {"backend": backend, "target": rest}
    if not isinstance(spec, dict):
        raise ValueError(f"unsupported event store spec: {spec!r}")
    backend = str(spec.get("backend") or "").lower()
    if backend in ("files", "file"):
        return "files", spec.get("events_dir") or spec.get("target") or events_dir
    if backend == "sqlite":
        path = spec.get("path") or spec.get("target")
        if not path:
            raise ValueError("sqlite event store needs a path")
        return "sqlite", path
    if backend in ("postgres", "postgresql", "pg"):
        dsn = spec.get("dsn") or spec.get("target")
        if not dsn:
            raise ValueError("postgres event store needs a libpq conninfo")
        return "postgres", dsn
    raise ValueError(f"unknown event store backend {backend!r}")


def separate_event_store(spec: Any, root: str) -> bool:
    """Compare a Git ingestion target with this workspace's guarded L1."""
    backend, target = event_store_target(spec)
    if backend != "files":
        return True
    return os.path.realpath(os.path.join(root, target)) != os.path.realpath(
        os.path.join(root, "events")
    )
