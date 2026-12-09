"""SQLite Layer-1 event store (stdlib ``sqlite3``, WAL mode).

* ``append`` runs in one ``BEGIN IMMEDIATE`` transaction: the writer lock is
  taken before the existing-id check, so two concurrent appenders cannot both
  decide an id is new, and a conflict rolls the whole batch back.
* ``snapshot`` opens its own connection and a read transaction; under WAL a
  reader keeps its snapshot while writers commit.
* ``backup`` uses the online backup API, then verifies the copy
  (``PRAGMA integrity_check`` + canonical digest) and writes a manifest that
  ``restore`` checks the restored database against.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from ..event import Event, EventConflictError
from . import (CursorConflictError, EventSnapshot, EventStore, EventStoreError,
               SqlEventSnapshot, StoreCursors, backup_digests, canonical_digest, prepare_batch)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS remembrancer_events (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    id          TEXT NOT NULL UNIQUE,
    source      TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    canonical   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS remembrancer_event_store_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS remembrancer_events_no_update
BEFORE UPDATE ON remembrancer_events
BEGIN SELECT RAISE(ABORT, 'remembrancer_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS remembrancer_events_no_delete
BEFORE DELETE ON remembrancer_events
BEGIN SELECT RAISE(ABORT, 'remembrancer_events is append-only'); END;
"""


def _connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=60, isolation_level=None,
                           check_same_thread=False)
    conn.execute("PRAGMA busy_timeout = 60000")
    return conn


def manifest_path(backup_path: str) -> str:
    return backup_path + ".manifest.json"


class SQLiteEventStore(EventStore):
    backend = "sqlite"

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.cursors = StoreCursors(self)
        self._lock = threading.Lock()
        self._conn = _connect(self.path)
        mode = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            raise EventStoreError(f"sqlite event store needs WAL mode, got {mode!r}")
        self._conn.execute("PRAGMA synchronous = FULL")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for statement in _SCHEMA.split(";\n"):
                    if statement.strip():
                        self._conn.execute(statement)
                self._conn.execute(
                    "INSERT OR IGNORE INTO remembrancer_event_store_meta(key, value) "
                    "VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    # ── writes ──────────────────────────────────────────────────────────────
    def append(self, events: Iterable[Event]) -> int:
        return self._write_batch(events, None)

    @staticmethod
    def _has_cursor_table(conn):
        return conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='remembrancer_connector_cursors'"
        ).fetchone() is not None

    @staticmethod
    def _install_cursors(conn):
        conn.execute("CREATE TABLE remembrancer_connector_cursors (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("UPDATE remembrancer_event_store_meta SET value='2' WHERE key='schema_version' AND value='1'")

    def initialize_cursors(self):
        with self._lock:
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if not self._has_cursor_table(self._conn):
                    self._install_cursors(self._conn)

    def _cursor_record(self, key):
        with self._lock:
            if not self._has_cursor_table(self._conn):
                return None
            row = self._conn.execute(
                "SELECT value FROM remembrancer_connector_cursors WHERE key = ?", (key,)
            ).fetchone()
            return row[0] if row else None

    def _write_batch(self, events, change):
        batch = prepare_batch(events)
        if not batch and change is None:
            return 0
        with self._lock:
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                if change is not None:
                    if not self._has_cursor_table(conn):
                        self._install_cursors(conn)
                    row = conn.execute(
                        "SELECT value FROM remembrancer_connector_cursors WHERE key = ?", (change.key,)
                    ).fetchone()
                    if (row[0] if row else None) != change.before:
                        raise CursorConflictError("connector cursor changed during fetch")
                written = 0
                for item in batch:
                    row = conn.execute(
                        "SELECT fingerprint FROM remembrancer_events WHERE id = ?",
                        (item.id,)).fetchone()
                    if row is not None:
                        if row[0] != item.fingerprint:
                            raise EventConflictError(
                                f"event id {item.id!r} was reused for different immutable data"
                            )
                        continue  # first observer already stored it
                    conn.execute(
                        "INSERT INTO remembrancer_events(id, source, occurred_at, fingerprint, canonical) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (item.id, item.source, item.occurred_at,
                         item.fingerprint, item.canonical))
                    written += 1
                if change is not None and change.after is not None:
                    conn.execute(
                        "INSERT INTO remembrancer_connector_cursors(key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (change.key, change.after),
                    )
                conn.execute("COMMIT")
                return written
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    # ── reads ───────────────────────────────────────────────────────────────
    def _canonicals(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute(
                "SELECT canonical FROM remembrancer_events ORDER BY seq")]

    def existing_ids(self, prefix: str | None = None) -> set[str]:
        with self._lock:
            if prefix:
                rows = self._conn.execute(
                    "SELECT id FROM remembrancer_events WHERE substr(id, 1, ?) = ?",
                    (len(prefix), prefix))
            else:
                rows = self._conn.execute("SELECT id FROM remembrancer_events")
            return {r[0] for r in rows}

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT count(*) FROM remembrancer_events").fetchone()[0]

    @contextmanager
    def snapshot(self) -> Iterator[EventSnapshot]:
        conn = _connect(self.path)
        try:
            conn.execute("BEGIN")
            # The first read pins the WAL snapshot for the transaction.
            conn.execute("SELECT count(*) FROM remembrancer_events").fetchone()
            reader_lock = threading.Lock()

            def canonicals() -> list[str]:
                with reader_lock:
                    return [r[0] for r in conn.execute(
                        "SELECT canonical FROM remembrancer_events ORDER BY seq")]

            def cursor_rows():
                with reader_lock:
                    if not self._has_cursor_table(conn):
                        return []
                    return list(conn.execute("SELECT key, value FROM remembrancer_connector_cursors"))

            def page_after(position, limit):
                with reader_lock:
                    return list(conn.execute(
                        "SELECT seq, canonical FROM remembrancer_events WHERE seq > ? ORDER BY seq LIMIT ?",
                        (position, limit)))

            yield SqlEventSnapshot(canonicals, cursor_rows, page_after)
            conn.execute("COMMIT")
        finally:
            conn.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ── backup / restore ────────────────────────────────────────────────────
    def backup(self, dest_path: str) -> dict:
        """Online, consistent copy; verified before the manifest is written."""
        dest_path = os.path.abspath(dest_path)
        if os.path.exists(dest_path):
            raise EventStoreError(f"backup target already exists: {dest_path}")
        dest = sqlite3.connect(dest_path)
        try:
            with self._lock:
                self._conn.backup(dest)
        finally:
            dest.close()
        info = verify_sqlite_file(dest_path)
        info["backend"] = self.backend
        with open(manifest_path(dest_path), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return info

    @classmethod
    def restore(cls, backup_path: str, target_path: str) -> "SQLiteEventStore":
        """Restore a verified backup into a NEW database file and re-verify it."""
        manifest = _load_manifest(backup_path)
        target_path = os.path.abspath(target_path)
        if os.path.lexists(target_path):
            raise EventStoreError(f"restore target already exists: {target_path}")
        directory = os.path.dirname(target_path)
        prefix = f".{os.path.basename(target_path)}."
        fd, stage_path = tempfile.mkstemp(prefix=prefix, suffix=".restore", dir=directory)
        os.close(fd)
        src = dest = None
        try:
            src = sqlite3.connect(Path(backup_path).absolute().as_uri() + "?mode=ro", uri=True)
            dest = sqlite3.connect(stage_path)
            src.backup(dest)
            dest.close()
            dest = None
            src.close()
            src = None
            restored = verify_sqlite_file(stage_path)
            verified_fields = ("digest", "count", "backup_format", "cursor_digest", "cursor_count", "event_digest")
            if any(restored.get(k) != manifest.get(k) for k in verified_fields):
                raise EventStoreError(
                    f"restored database does not match its backup manifest: "
                    f"{restored['count']} events/{restored['digest'][:12]} vs "
                    f"{manifest['count']}/{manifest['digest'][:12]}")
            try:
                os.link(stage_path, target_path)
            except FileExistsError as exc:
                raise EventStoreError(
                    f"restore target already exists: {target_path}") from exc
        finally:
            if dest is not None:
                dest.close()
            if src is not None:
                src.close()
            for path in (stage_path, stage_path + "-wal", stage_path + "-shm"):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
        return cls(target_path)


def verify_sqlite_file(path: str) -> dict:
    """integrity_check + canonical digest of a store file (opened read-only)."""
    conn = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)
    try:
        status = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if status != "ok":
            raise EventStoreError(f"sqlite integrity_check failed for {path}: {status}")
        schema_version = int(conn.execute(
            "SELECT value FROM remembrancer_event_store_meta WHERE key='schema_version'"
        ).fetchone()[0])
        exists = SQLiteEventStore._has_cursor_table(conn)
        cursors = list(conn.execute("SELECT key, value FROM remembrancer_connector_cursors")) if exists else []
        rows = [(r[0], r[1]) for r in conn.execute(
            "SELECT id, canonical FROM remembrancer_events")]
    finally:
        conn.close()
    for event_id, canonical in rows:
        if json.loads(canonical).get("id") != event_id:
            raise EventStoreError(f"row {event_id!r} does not match its canonical value")
    return {"path": os.path.abspath(path), "count": len(rows),
            "schema_version": schema_version, **backup_digests(canonical_digest(rows), cursors)}


def _load_manifest(backup_path: str) -> dict:
    try:
        with open(manifest_path(backup_path), encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError) as exc:
        raise EventStoreError(f"backup manifest unreadable for {backup_path}") from exc
    if not isinstance(manifest, dict) or "digest" not in manifest or "count" not in manifest:
        raise EventStoreError(f"backup manifest malformed for {backup_path}")
    return manifest
