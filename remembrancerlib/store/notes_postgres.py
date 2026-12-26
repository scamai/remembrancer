"""PostgreSQL note-version store, driven through the installed ``psql`` client.

The table layout is in :mod:`remembrancerlib.store.notes`.  Like the PostgreSQL event
store, no Python driver is needed: statements go through one long-lived
``psql`` session per transaction (``ON_ERROR_STOP=1``), rows are written with
``COPY ... FROM STDIN`` in escaped text format, and results come back as one
``row_to_json`` line per row.

* A batch is one READ COMMITTED transaction that first takes
  ``pg_advisory_xact_lock`` and then reads the heads, so concurrent writers are
  serialized and the second one sees the first one's commit.  If the Python
  process dies before COMMIT, psql reads end-of-input and the server rolls the
  transaction back; nothing of the batch remains.
* A snapshot is one ``REPEATABLE READ READ ONLY`` transaction.
* Every session is bounded: ``lock_timeout`` (a writer waiting on another
  writer's lock), ``statement_timeout`` and
  ``idle_in_transaction_session_timeout`` (a stopped or hung process holding
  the lock or a snapshot) default to 60, 300 and 300 seconds.  Hitting one
  raises :class:`NoteStoreError`; the server rolls the transaction back.
* A secret in the DSN is refused (it would show in process arguments); supply
  it through ``~/.pgpass``, ``PGPASSFILE`` or ``PGPASSWORD``.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

from ..event_store import EventStoreError, find_pg_binary
from ..event_store.postgres import _PsqlSession, _copy_field, refuse_credential_dsn
from .notes import (APPEND_ONLY_TABLES, SCHEMA_TABLES, SCHEMA_VERSION, TABLES, UPGRADES,
                    NoteStore, NoteStoreError, _Reader)

# Arbitrary constants, distinct from the event store's keys.
_SCHEMA_LOCK_KEY = 7_406_150_370
_WRITE_LOCK_KEY = 7_406_150_371


def _trigger_sql(tables) -> str:
    return "\n".join(
        f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
        f"FOR EACH ROW EXECUTE FUNCTION remembrancer_note_store_append_only();\n"
        f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table} "
        f"FOR EACH STATEMENT EXECUTE FUNCTION remembrancer_note_store_append_only();"
        for table in tables)


def _upgrade_sql() -> str:
    """Add the tables an older store lacks (no-op on a current one)."""
    steps = "\n".join(
        f"    IF stored < {version} THEN\n{ddl};\n{_trigger_sql(tables)}\n    END IF;"
        for version, ddl, tables in UPGRADES)
    return f"""
DO $upgrade$
DECLARE
    stored integer := (SELECT value FROM remembrancer_note_store_meta WHERE key = 'schema_version');
BEGIN
    IF stored >= {SCHEMA_VERSION} THEN
        RETURN;
    END IF;
{steps}
    UPDATE remembrancer_note_store_meta SET value = '{SCHEMA_VERSION}' WHERE key = 'schema_version';
END
$upgrade$;
"""


def _schema_sql() -> str:
    triggers = _trigger_sql(APPEND_ONLY_TABLES)
    # Creation runs only when the tables are missing, so opening a store never
    # takes DDL locks that would queue behind an open snapshot.
    return f"""
DO $ddl$
BEGIN
    IF to_regclass('public.remembrancer_note_store_meta') IS NOT NULL THEN
        RETURN;
    END IF;
    {SCHEMA_TABLES};
    INSERT INTO remembrancer_note_store_meta(key, value) VALUES ('schema_version', '{SCHEMA_VERSION}');
    CREATE OR REPLACE FUNCTION remembrancer_note_store_append_only() RETURNS trigger
    LANGUAGE plpgsql AS $fn$
    BEGIN
        RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
    END
    $fn$;
    {triggers}
END
$ddl$;
"""


def _literal(value: Any) -> str:
    """A SQL literal for a bound argument (standard_conforming_strings is on)."""
    if isinstance(value, bool) or value is None:
        raise NoteStoreError(f"unsupported query argument: {value!r}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        # Backslash and line breaks would reach psql's own lexer; no name,
        # version or source reference needs them in a query argument.
        if any(ch in value for ch in ("\x00", "\\", "\n", "\r")):
            raise NoteStoreError("query argument contains a control character or backslash")
        return "'" + value.replace("'", "''") + "'"
    raise NoteStoreError(f"unsupported query argument type: {type(value).__name__}")


def _bind(sql: str, args: Iterable[Any]) -> str:
    parts = sql.split("?")
    values = [_literal(v) for v in args]
    if len(parts) != len(values) + 1:
        raise NoteStoreError("query placeholders do not match its arguments")
    out = [parts[0]]
    for value, rest in zip(values, parts[1:]):
        out += [value, rest]
    return "".join(out)


def _copy_value(value: Any) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, bool):
        raise NoteStoreError("boolean values are not stored")
    if isinstance(value, int):
        return str(value)
    try:
        return _copy_field(str(value))
    except EventStoreError as exc:
        raise NoteStoreError(str(exc)) from exc


class _PgReader(_Reader):
    def __init__(self, session: _PsqlSession):
        self._session = session

    def _query(self, sql: str) -> list[str]:
        try:
            return self._session.query(sql)
        except EventStoreError as exc:
            raise NoteStoreError(str(exc)) from exc

    def rows(self, sql: str, args: Iterable[Any] = ()) -> list[tuple]:
        lines = self._query(f"SELECT row_to_json(q)::text FROM ({_bind(sql, args)}) q")
        return [tuple(json.loads(line).values()) for line in lines if line]

    def insert(self, table: str, rows: list[tuple]) -> None:
        columns = TABLES[table]
        data = ["\t".join(_copy_value(v) for v in row) for row in rows]
        self._query("\n".join([f"COPY {table} ({', '.join(columns)}) FROM STDIN;",
                               *data, r"\.", "SELECT 1"]))


def _timeout_ms(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise NoteStoreError(f"{what} must be a positive number of seconds, got {value!r}")
    return max(1, int(value * 1000))


class PostgresNoteStore(NoteStore):
    backend = "postgres"

    def __init__(self, dsn: str, *, bin_dir: str | None = None,
                 lock_timeout_s: float = 60, statement_timeout_s: float = 300,
                 idle_timeout_s: float = 300):
        refuse_credential_dsn(dsn)  # before any tool is launched
        self.dsn = dsn
        self.bin_dir = bin_dir
        self._timeouts = {
            "lock_timeout": _timeout_ms(lock_timeout_s, "lock_timeout_s"),
            "statement_timeout": _timeout_ms(statement_timeout_s, "statement_timeout_s"),
            "idle_in_transaction_session_timeout": _timeout_ms(idle_timeout_s,
                                                               "idle_timeout_s"),
        }
        try:
            self.psql = find_pg_binary("psql", bin_dir)
        except EventStoreError as exc:
            raise NoteStoreError(str(exc)) from exc
        self._env = dict(os.environ)
        self._env.update({"PGCLIENTENCODING": "UTF8", "PGAPPNAME": "remembrancer-note-store"})
        with self._session() as session:
            reader = _PgReader(session)
            reader._query(f"BEGIN; SELECT pg_advisory_xact_lock({_SCHEMA_LOCK_KEY})")
            reader._query(_schema_sql())
            reader._query(_upgrade_sql())
            version = reader.rows(
                "SELECT value FROM remembrancer_note_store_meta WHERE key = 'schema_version'")
            if version != [(str(SCHEMA_VERSION),)]:
                raise NoteStoreError(f"unsupported note store schema version: {version!r}")
            reader._query("COMMIT")

    @contextmanager
    def _session(self) -> Iterator[_PsqlSession]:
        session = _PsqlSession(self.psql, self.dsn, self._env)
        try:
            settings = "; ".join(f"SET {name} = {ms}" for name, ms in self._timeouts.items())
            try:
                session.query(f"SET standard_conforming_strings = on; {settings}")
            except EventStoreError as exc:
                raise NoteStoreError(str(exc)) from exc
            yield session
        finally:
            # Closing stdin before COMMIT ends psql; the server rolls back.
            session.close()

    @contextmanager
    def _read_txn(self) -> Iterator[_Reader]:
        with self._session() as session:
            reader = _PgReader(session)
            reader._query("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            # The first statement takes the transaction snapshot.
            reader._query("SELECT count(*) FROM remembrancer_note_versions")
            yield reader
            reader._query("COMMIT")

    @contextmanager
    def _write_txn(self) -> Iterator[_PgReader]:
        with self._session() as session:
            reader = _PgReader(session)
            reader._query(f"BEGIN; SELECT pg_advisory_xact_lock({_WRITE_LOCK_KEY})")
            yield reader
            reader._query("COMMIT")
