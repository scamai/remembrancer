"""SQLite note-version store (stdlib ``sqlite3``, WAL mode).

The table layout is in :mod:`remembrancerlib.store.notes`.  Here:

* a batch commits in one ``BEGIN IMMEDIATE`` transaction: the writer lock is
  taken before the heads are read, so two writers can never both build on the
  same head;
* a snapshot is its own connection holding one read transaction; under WAL it
  keeps its view while writers commit;
* foreign keys are on for every connection;
* a writer waits ``busy_timeout_s`` (default 60) for another writer's lock,
  then gets :class:`NoteStoreError`, never a raw ``sqlite3`` error.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

from .notes import (APPEND_ONLY_TABLES, SCHEMA_TABLES, SCHEMA_VERSION, TABLES, UPGRADES,
                    NoteStore, NoteStoreError, _Reader)

_OLDER_VERSIONS = tuple(str(v) for v in range(1, SCHEMA_VERSION))


def _connect(path: str, busy_timeout_s: float) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=busy_timeout_s, isolation_level=None,
                           check_same_thread=False)
    conn.execute(f"PRAGMA busy_timeout = {max(1, int(busy_timeout_s * 1000))}")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _triggers(tables=None) -> list[str]:
    out = []
    for table in APPEND_ONLY_TABLES if tables is None else tables:
        for op in ("UPDATE", "DELETE"):
            out.append(
                f"CREATE TRIGGER {table}_no_{op.lower()} BEFORE {op} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END")
    return out


class _SqliteReader(_Reader):
    def __init__(self, conn: sqlite3.Connection, lock: threading.Lock):
        self._conn = conn
        self._lock = lock

    def rows(self, sql: str, args: Iterable[Any] = ()) -> list[tuple]:
        with self._lock:
            return [tuple(r) for r in self._conn.execute(sql, list(args))]

    def insert(self, table: str, rows: list[tuple]) -> None:
        columns = TABLES[table]
        with self._lock:
            self._conn.executemany(
                f"INSERT INTO {table} ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' * len(columns))})", rows)


class SQLiteNoteStore(NoteStore):
    backend = "sqlite"

    def __init__(self, path: str, *, busy_timeout_s: float = 60):
        if isinstance(busy_timeout_s, bool) or not isinstance(busy_timeout_s, (int, float)) \
                or not busy_timeout_s > 0:
            raise NoteStoreError(f"busy_timeout_s must be a positive number, got {busy_timeout_s!r}")
        self.path = os.path.abspath(path)
        self.busy_timeout_s = busy_timeout_s
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        try:
            # A new database is its owner's only, as the state/ files it replaces
            # are; SQLite gives its journal files the same mode.
            os.close(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600))
            self._conn = _connect(self.path, busy_timeout_s)
            self._open_schema()
        except (OSError, sqlite3.OperationalError) as exc:
            raise NoteStoreError(f"sqlite note store could not open {self.path}: {exc}") from exc

    def _open_schema(self) -> None:
        conn = self._conn
        mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            raise NoteStoreError(f"sqlite note store needs WAL mode, got {mode!r}")
        conn.execute("PRAGMA synchronous = FULL")
        find = ("SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='remembrancer_note_store_meta'")
        with self._lock:
            # Only a new file takes the writer lock: opening an existing store
            # must not queue behind a writer that holds it.
            if not conn.execute(find).fetchone():
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if not conn.execute(find).fetchone():
                        for statement in SCHEMA_TABLES.split(";\n"):
                            if statement.strip():
                                conn.execute(statement)
                        for statement in _triggers():
                            conn.execute(statement)
                        conn.execute(
                            "INSERT INTO remembrancer_note_store_meta(key, value) "
                            "VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            version = conn.execute(
                "SELECT value FROM remembrancer_note_store_meta WHERE key='schema_version'"
            ).fetchone()
            if version and version[0] in _OLDER_VERSIONS:
                self._upgrade()
                version = (str(SCHEMA_VERSION),)
            if not version or version[0] != str(SCHEMA_VERSION):
                raise NoteStoreError(f"unsupported note store schema version: {version!r}")

    def _upgrade(self) -> None:
        """Add the tables an older store lacks, under the writer lock."""
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            current = conn.execute(
                "SELECT value FROM remembrancer_note_store_meta WHERE key='schema_version'").fetchone()
            # Another process may have upgraded it while this one waited.
            if current and current[0] in _OLDER_VERSIONS:
                for version, ddl, tables in UPGRADES:
                    if version > int(current[0]):
                        for statement in ddl.split(";\n") + _triggers(tables):
                            if statement.strip():
                                conn.execute(statement)
                conn.execute("UPDATE remembrancer_note_store_meta SET value = ? "
                             "WHERE key = 'schema_version'", (str(SCHEMA_VERSION),))
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    @contextmanager
    def _read_txn(self) -> Iterator[_Reader]:
        conn = _connect(self.path, self.busy_timeout_s)
        try:
            conn.execute("BEGIN")
            # The first read pins the WAL snapshot for the transaction.
            conn.execute("SELECT count(*) FROM remembrancer_note_versions").fetchone()
            yield _SqliteReader(conn, threading.Lock())
            conn.execute("COMMIT")
        finally:
            conn.close()

    @contextmanager
    def _write_txn(self) -> Iterator[_SqliteReader]:
        # The store's connection is shared by its threads; the lock is held for
        # the whole transaction so no other thread's statement lands inside it.
        with self._lock:
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield _SqliteReader(conn, threading.Lock())
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            except sqlite3.OperationalError as exc:
                # "database is locked" after busy_timeout_s, a full disk, ...
                raise NoteStoreError(f"sqlite note store write failed: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()
