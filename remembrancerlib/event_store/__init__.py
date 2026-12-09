"""Opt-in local storage adapters for Layer-1 events (files, SQLite, Postgres).

The default Layer-1 store is the append-only ``events/YYYY-MM-DD.jsonl``
partition set written by :func:`remembrancerlib.append_events`.  Nothing here changes
that default: a connector writes to files unless it is handed an
:class:`EventStore` (``Connector(event_store=...)``) or a config names one
(``{"event_store": "sqlite:/path/events.sqlite3"}``).

Every backend enforces the SAME immutable-event contract, by reusing the file
store's own helpers rather than re-implementing them:

* each incoming event goes through ``_prepare_event_for_append`` -- schema
  validation and ingest-time credential redaction -- and is stored as exactly
  the JSON line the file store would write (its *canonical value*);
* identity is the event ``id``; an id seen again with the same
  ``_event_fingerprint_dict`` (everything but ``ingested_at`` and the
  documented observation-only provenance keys) is an idempotent no-op, so the
  FIRST observer's record -- its ``ingested_at``, its provenance -- is the one
  kept;
* an id seen again with a different fingerprint (payload, ACL, provenance ...)
  is an :class:`~remembrancerlib.event.EventConflictError`, and the WHOLE batch it
  arrived in is refused: nothing from that batch is stored;
* stored rows can never be updated or deleted (database triggers), matching
  the append-only files.

:meth:`EventStore.digest` hashes the sorted ``(id, canonical)`` pairs, so two
stores -- of any backend -- hold identical canonical values exactly when their
digests match.

SQL stores also expose connector watermarks through ``store.cursors``.
The standard cursor-advancing connector commits its events and successor
watermark together. An explicit external cursor provider keeps its own write
semantics. Read event pages and watermarks from one snapshot::

    with open_event_store("sqlite:billing-events.sqlite3") as store:
        with store.snapshot() as snap:
            page = snap.events_after(0, limit=20)
            watermarks = snap.cursors()

Each page contains (insertion position, event) pairs. Retain the last position
you consumed for the next read, including when new events have older source
dates. On PostgreSQL, first drain older writers and ensure every appending
process uses the ordered storage API. Deleting a cursor retains its revision
to reject a fetch started before the reset.

Cursor values stay in the database archive. A cursor-bearing backup uses
format 2 and binds its cursor state and event rows in the manifest digest.
Restore it with a version that supports SQL cursors. Event-only backups keep
their original format. A PostgreSQL database owner can call ``store.initialize_cursors()``
once, then grant SELECT, INSERT and UPDATE on ``remembrancer_connector_cursors`` to
the cursor writer. This upgrades the database schema marker from 1 to 2.
Git-only writers continue to use their original event-table grants.

Spec strings accepted by :func:`open_event_store`::

    files                      # the default JSONL partitions under events_dir
    sqlite:/path/to/db.sqlite3 # stdlib sqlite3, WAL mode
    postgres:<libpq conninfo>  # driven through the installed ``psql`` client,
                               # e.g. "postgres:host=/run/pg dbname=remembrancer"
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

from ..cursor import CursorConflictError
from ..event import (
    Event,
    EventConflictError,
    _event_fingerprint_dict,
    _prepare_event_for_append,
    append_events,
    event_store_lock,
    iter_events,
)
from ..storage_config import event_store_target

__all__ = [
    "EventStore",
    "EventStoreError",
    "CursorConflictError",
    "EventSnapshot",
    "FileEventStore",
    "PreparedEvent",
    "canonical_digest",
    "find_pg_binary",
    "open_event_store",
    "prepare_batch",
]


class EventStoreError(RuntimeError):
    """A storage backend failed (not a contract violation by the caller)."""


# ─── Shared preparation ──────────────────────────────────────────────────────

class PreparedEvent:
    """One event after validation + redaction, ready for any backend."""

    __slots__ = ("id", "source", "occurred_at", "fingerprint", "canonical")

    def __init__(self, id: str, source: str, occurred_at: str,
                 fingerprint: str, canonical: str):
        self.id = id
        self.source = source
        self.occurred_at = occurred_at
        self.fingerprint = fingerprint
        self.canonical = canonical


def prepare_batch(events: Iterable[Event]) -> list[PreparedEvent]:
    """Validate, redact and fingerprint a whole batch before any write.

    Repeats inside the batch collapse to their first occurrence; an id reused
    inside the batch for different immutable data refuses the batch, exactly
    as ``append_events`` does.
    """
    out: list[PreparedEvent] = []
    seen: dict[str, str] = {}
    for position, event in enumerate(events, 1):
        prepared, data, _filename, encoded = _prepare_event_for_append(event, position)
        fingerprint = _event_fingerprint_dict(data)
        previous = seen.get(prepared.id)
        if previous is not None:
            if previous != fingerprint:
                raise EventConflictError(
                    f"event id {prepared.id!r} was reused for different immutable data"
                )
            continue
        seen[prepared.id] = fingerprint
        out.append(PreparedEvent(prepared.id, prepared.source,
                                 prepared.occurred_at, fingerprint, encoded))
    return out


def canonical_digest(records: Iterable[tuple[str, str]]) -> str:
    """sha256 over ``id<TAB>canonical`` lines sorted by id."""
    h = hashlib.sha256()
    for event_id, canonical in sorted(records):
        h.update(event_id.encode("utf-8"))
        h.update(b"\t")
        h.update(canonical.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _records_from_canonicals(canonicals: Iterable[str]) -> list[tuple[str, str]]:
    return [(json.loads(c)["id"], c) for c in canonicals]


# ─── Interface ───────────────────────────────────────────────────────────────

class EventSnapshot:
    """A read view pinned at one moment; repeated reads give the same answer."""

    def __init__(self, canonicals_fn):
        self._canonicals_fn = canonicals_fn

    def records(self) -> list[tuple[str, str]]:
        return sorted(_records_from_canonicals(self._canonicals_fn()))

    def ids(self) -> set[str]:
        return {event_id for event_id, _ in self.records()}

    def digest(self) -> str:
        return canonical_digest(self.records())


class EventStore:
    """Common contract; see the module docstring."""

    backend = "abstract"

    # Required by subclasses -------------------------------------------------
    def append(self, events: Iterable[Event]) -> int:
        """Store a batch whole or not at all; return how many ids were new."""
        raise NotImplementedError

    def _canonicals(self) -> list[str]:
        """Every stored canonical line, in insertion order."""
        raise NotImplementedError

    @contextmanager
    def snapshot(self) -> Iterator[EventSnapshot]:
        raise NotImplementedError
        yield  # pragma: no cover

    # Shared readers ---------------------------------------------------------
    def existing_ids(self, prefix: str | None = None) -> set[str]:
        ids = {event_id for event_id, _ in _records_from_canonicals(self._canonicals())}
        if prefix:
            ids = {i for i in ids if i.startswith(prefix)}
        return ids

    def iter_events(self) -> Iterator[Event]:
        for canonical in self._canonicals():
            yield Event.from_dict(json.loads(canonical))

    def records(self) -> list[tuple[str, str]]:
        return sorted(_records_from_canonicals(self._canonicals()))

    def digest(self) -> str:
        return canonical_digest(self.records())

    def count(self) -> int:
        return len(self._canonicals())

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def backup_digests(event_digest: str, cursors: list[tuple[str, str]]) -> dict:
    """Bind both parts of a checkpoint. Event-only backups retain the v1 digest."""
    if not cursors:
        return {"digest": event_digest}
    cursor_digest = canonical_digest(cursors)
    data = f"remembrancer-cursor-backup-v2:{event_digest}:{cursor_digest}".encode("ascii")
    return {"digest": hashlib.sha256(data).hexdigest(), "event_digest": event_digest,
            "cursor_digest": cursor_digest, "cursor_count": len(cursors), "backup_format": 2}


@dataclass(frozen=True)
class CursorPosition:
    revision: int
    value: str | None

    @classmethod
    def from_record(cls, record: str | None):
        if record is None:
            return cls(0, None)
        try:
            pair = json.loads(record)
        except (TypeError, ValueError) as exc:
            raise EventStoreError("invalid connector cursor record") from exc
        if (not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not int
                or pair[0] < 1 or not isinstance(pair[1], (str, type(None)))):
            raise EventStoreError("invalid connector cursor record")
        return cls(*pair)

    def encoded(self) -> str:
        return json.dumps([self.revision, self.value], separators=(",", ":"))


@dataclass(frozen=True)
class CursorChange:
    key: str
    before: str | None
    after: str | None


class SqlEventSnapshot(EventSnapshot):
    """Event reads and connector watermarks from the same database snapshot."""

    def __init__(self, canonicals_fn, cursor_rows, page_after):
        super().__init__(canonicals_fn)
        self._cursor_rows = cursor_rows
        self._page_after = page_after

    def events_after(self, position: int, *, limit: int) -> list[tuple[int, Event]]:
        """Return at most limit events after the last consumed insertion position."""
        if type(position) is not int or not 0 <= position < 2**63:
            raise ValueError("position must be a non-negative signed 64-bit integer")
        if type(limit) is not int or not 0 < limit < 2**63:
            raise ValueError("limit must be a positive signed 64-bit integer")
        return [(seq, Event.from_dict(json.loads(record)))
                for seq, record in self._page_after(position, limit)]

    def cursors(self) -> dict[str, str]:
        active = {}
        for key, record in self._cursor_rows():
            value = CursorPosition.from_record(record).value
            if value is not None:
                active[json.loads(key)] = value
        return active


class StoreCursors:
    """Opaque connector watermarks stored in the same transaction as events."""

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _key(key: str) -> str:
        if not isinstance(key, str):
            raise TypeError("cursor keys must be strings")
        return json.dumps(key)

    def position(self, key: str) -> CursorPosition:
        return CursorPosition.from_record(self.store._cursor_record(self._key(key)))

    def get(self, key: str, default: str | None = None) -> str | None:
        value = self.position(key).value
        return default if value is None else value

    def commit(self, key, position, value, events):
        if value is not None and not isinstance(value, str):
            raise TypeError("cursor values must be strings")
        before = position.encoded() if position.revision else None
        # Keep a versioned tombstone on clear to reject stale pre-clear writers.
        after = None
        if value != position.value:
            after = CursorPosition(position.revision + 1, value).encoded()
        change = CursorChange(self._key(key), before, after)
        return self.store._write_batch(events, change)

    def _set(self, key, value):
        for attempt in range(3):
            try:
                self.commit(key, self.position(key), value, [])
                return
            except CursorConflictError:
                if attempt == 2:
                    raise

    def set(self, key: str, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("cursor values must be strings")
        self._set(key, value)

    def clear(self, key: str) -> None:
        self._set(key, None)


# ─── Files (the default store, wrapped) ──────────────────────────────────────

class FileEventStore(EventStore):
    """The existing JSONL partitions, behind the adapter interface.

    ``append`` IS :func:`remembrancerlib.append_events` (pipeline lock, spool drain,
    repair-journal refusal and all), so routing a connector through this
    adapter behaves exactly like not routing it at all.
    """

    backend = "files"

    def __init__(self, events_dir: str):
        self.events_dir = events_dir

    def append(self, events: Iterable[Event]) -> int:
        return append_events(list(events), self.events_dir)

    def existing_ids(self, prefix: str | None = None) -> set[str]:
        if not os.path.isdir(self.events_dir):
            return set()
        return {e.id for e in iter_events(self.events_dir)
                if not prefix or e.id.startswith(prefix)}

    def _canonicals(self) -> list[str]:
        if not os.path.isdir(self.events_dir):
            return []
        # iter_events keeps the first record of an id, like every L1 reader.
        return [e.to_json() for e in iter_events(self.events_dir)]

    @contextmanager
    def snapshot(self) -> Iterator[EventSnapshot]:
        # Files have no MVCC: read once under the appenders' lock and serve
        # that frozen copy for the life of the snapshot.
        if os.path.isdir(self.events_dir):
            with event_store_lock(self.events_dir):
                frozen = self._canonicals()
        else:
            frozen = []
        yield EventSnapshot(lambda: list(frozen))


# ─── Factory ─────────────────────────────────────────────────────────────────

def find_pg_binary(name: str, bin_dir: str | None = None) -> str:
    """Locate a PostgreSQL client/server binary.

    Order: explicit ``bin_dir``, ``$REMEMBRANCER_PG_BIN_DIR``, ``$PATH``, then the
    newest Debian/Ubuntu ``/usr/lib/postgresql/<major>/bin``.
    """
    for directory in (bin_dir, os.environ.get("REMEMBRANCER_PG_BIN_DIR")):
        if directory:
            candidate = os.path.join(directory, name)
            if os.access(candidate, os.X_OK):
                return candidate
    found = shutil.which(name)
    if found:
        return found

    def _major(path: str) -> int:
        try:
            return int(path.rstrip("/").split("/")[-2])
        except ValueError:
            return -1

    for directory in sorted(glob.glob("/usr/lib/postgresql/*/bin"), key=_major, reverse=True):
        candidate = os.path.join(directory, name)
        if os.access(candidate, os.X_OK):
            return candidate
    raise EventStoreError(f"PostgreSQL binary {name!r} not found "
                          "(install the postgresql client or set REMEMBRANCER_PG_BIN_DIR)")


def open_event_store(spec: Any, events_dir: str = "events") -> EventStore:
    """Build a store from a spec string or dict (see module docstring).

    ``None``/``""``/``"files"`` give the default file store over
    ``events_dir``.  Dict form: ``{"backend": "sqlite", "path": ...}`` or
    ``{"backend": "postgres", "dsn": ..., "bin_dir": ...}``.
    """
    if isinstance(spec, EventStore):
        return spec
    backend, target = event_store_target(spec, events_dir)
    if backend == "files":
        return FileEventStore(target)
    if backend == "sqlite":
        from .sqlite import SQLiteEventStore
        return SQLiteEventStore(target)
    from .postgres import PostgresEventStore
    return PostgresEventStore(target, bin_dir=spec.get("bin_dir") if isinstance(spec, dict) else None)
