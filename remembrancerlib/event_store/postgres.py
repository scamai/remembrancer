"""PostgreSQL Layer-1 event store, driven through the installed ``psql`` client.

No Python driver is required: every statement goes through ``psql`` with
``ON_ERROR_STOP=1`` and data travels by ``COPY ... FROM STDIN`` (escaped text
format) or psql variables (``:'name'``, quoted by psql), never by string
interpolation.  Connection targets are libpq conninfo strings, so a
socket-only server is simply ``host=/path/to/socket/dir dbname=...``.

* ``append`` is one transaction: ``INSERT ... ON CONFLICT (id) DO NOTHING``
  keeps the FIRST observer (a racing duplicate waits on the unique index, then
  does nothing), and a following check -- which, at READ COMMITTED, sees rows
  committed by those racers -- raises when any stored fingerprint differs from
  the incoming one.  The exception aborts the transaction, so a payload or ACL
  conflict leaves nothing of the batch behind.
* ``snapshot`` holds one ``REPEATABLE READ READ ONLY`` transaction open in a
  long-lived psql session.
* ``backup`` exports that snapshot and runs ``pg_dump --snapshot`` against it,
  so the digest written to the manifest describes exactly the dumped rows;
  restore loads only event rows and commits after verifying the manifest.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import tempfile
import threading
import urllib.parse
from contextlib import contextmanager
from typing import Iterable, Iterator

from ..event import Event, EventConflictError
from . import (CursorConflictError, EventSnapshot, EventStore, EventStoreError,
               SqlEventSnapshot, StoreCursors, backup_digests, canonical_digest,
               find_pg_binary, prepare_batch)

SCHEMA_VERSION = 1
_CONFLICT_TAG = "remembrancer_event_conflict:"
# A dedicated SQLSTATE (class P0, PL/pgSQL) so a conflict is recognised by its
# error code at the start of an ERROR line -- never by the tag appearing in some
# other error's echoed row data (COPY context lines quote commit text).
_CONFLICT_SQLSTATE = "P0M01"
_CONFLICT_LINE = re.compile(
    r"^(?:psql:[^\n]*?:\d+: )?ERROR:\s+" + _CONFLICT_SQLSTATE
    + r":\s+" + re.escape(_CONFLICT_TAG) + r"(.*)$", re.MULTILINE)
# Arbitrary constant: serializes concurrent first-time schema creation.
_SCHEMA_LOCK_KEY = 7_406_150_360
# A separate database-local key orders inserts without additional table privileges.
_APPEND_LOCK_KEY = 7_406_150_361

# Creation runs only when the table is missing: re-running DDL such as
# DROP/CREATE TRIGGER on every open would take ACCESS EXCLUSIVE on the table,
# queue behind any open snapshot (a backup's, a reader's) and block every
# later reader behind it -- opening a store must never wait on readers.
_CURSOR_TABLE = "CREATE TABLE public.remembrancer_connector_cursors (key text PRIMARY KEY, value text NOT NULL)"
_CURSOR_ROWS = "SELECT json_build_array(key, value)::text FROM public.remembrancer_connector_cursors"


_SCHEMA = f"""
DO $ddl$
BEGIN
    IF to_regclass('public.remembrancer_events') IS NOT NULL THEN
        RETURN;
    END IF;
    CREATE TABLE remembrancer_events (
        seq         bigint GENERATED ALWAYS AS IDENTITY,
        id          text PRIMARY KEY,
        source      text NOT NULL,
        occurred_at text NOT NULL,
        fingerprint text NOT NULL,
        canonical   text NOT NULL
    );
    CREATE INDEX remembrancer_events_seq ON remembrancer_events (seq);
    CREATE TABLE IF NOT EXISTS remembrancer_event_store_meta (
        key   text PRIMARY KEY,
        value text NOT NULL
    );
    INSERT INTO remembrancer_event_store_meta(key, value)
    VALUES ('schema_version', '{SCHEMA_VERSION}') ON CONFLICT (key) DO NOTHING;
    CREATE OR REPLACE FUNCTION remembrancer_events_append_only() RETURNS trigger
    LANGUAGE plpgsql AS $fn$
    BEGIN
        RAISE EXCEPTION 'remembrancer_events is append-only';
    END
    $fn$;
    CREATE TRIGGER remembrancer_events_append_only
        BEFORE UPDATE OR DELETE ON remembrancer_events
        FOR EACH ROW EXECUTE FUNCTION remembrancer_events_append_only();
    CREATE TRIGGER remembrancer_events_no_truncate
        BEFORE TRUNCATE ON remembrancer_events
        FOR EACH STATEMENT EXECUTE FUNCTION remembrancer_events_append_only();
END
$ddl$;
"""

_APPEND = f"""
BEGIN;
CREATE TEMP TABLE remembrancer_incoming (
    ord int, id text, source text, occurred_at text,
    fingerprint text, canonical text
) ON COMMIT DROP;
COPY remembrancer_incoming (ord, id, source, occurred_at, fingerprint, canonical) FROM STDIN;
{{rows}}\\.
-- Allocate event positions only when earlier writers have committed. A reader
-- may retain max(seq) and must never miss a lower position published later.
SELECT pg_advisory_xact_lock({_APPEND_LOCK_KEY});
{{cursor_check}}
WITH ins AS (
    INSERT INTO remembrancer_events (id, source, occurred_at, fingerprint, canonical)
    SELECT id, source, occurred_at, fingerprint, canonical
    FROM remembrancer_incoming ORDER BY ord
    ON CONFLICT (id) DO NOTHING
    RETURNING 1
)
SELECT 'inserted=' || count(*) FROM ins;
DO $chk$
DECLARE bad text;
BEGIN
    SELECT i.id INTO bad
    FROM remembrancer_incoming i JOIN remembrancer_events e USING (id)
    WHERE e.fingerprint <> i.fingerprint
    ORDER BY i.ord LIMIT 1;
    IF bad IS NOT NULL THEN
        RAISE EXCEPTION '{_CONFLICT_TAG}%', bad USING ERRCODE = '{_CONFLICT_SQLSTATE}';
    END IF;
END
$chk$;
{{cursor_write}}
COMMIT;
"""

# Cursor contents are opaque and can be sensitive. Feed them to COPY on stdin,
# never to a process argument or a dynamically quoted SQL statement.
def _cursor_input(key, before=None, after=None):
    values = [r"\N" if v is None else _copy_field(v) for v in (key, before, after)]
    return ("CREATE TEMP TABLE remembrancer_cursor_input "
            "(key text, before_value text, after_value text) ON COMMIT DROP;\n"
            "COPY remembrancer_cursor_input FROM STDIN;\n" + "\t".join(values) + "\n\\.\n")


_CURSOR_CHECK = r"""
SELECT (
    (SELECT value FROM remembrancer_connector_cursors WHERE key = i.key)
    IS NOT DISTINCT FROM i.before_value
) AS cursor_matches FROM remembrancer_cursor_input i \gset
\if :cursor_matches
\else
ROLLBACK;
\echo cursor-changed
\quit
\endif
"""

_CURSOR_WRITE = """
INSERT INTO remembrancer_connector_cursors(key, value)
SELECT key, after_value FROM remembrancer_cursor_input
ON CONFLICT(key) DO UPDATE SET value = EXCLUDED.value;
"""


def _copy_field(value: str) -> str:
    """Escape one value for COPY text format."""
    if "\x00" in value:
        raise EventStoreError("PostgreSQL text cannot hold NUL characters")
    return (value.replace("\\", "\\\\").replace("\n", "\\n")
            .replace("\r", "\\r").replace("\t", "\\t"))


# conninfo keys whose value is a secret.  The DSN is passed to psql, pg_dump
# and pg_restore on their command lines, which any local user can read from
# /proc, so a secret must arrive through libpq's own channels instead
# (~/.pgpass, PGPASSFILE, PGPASSWORD, a client certificate, peer auth).
_SECRET_KEYS = ("password", "sslpassword")
_CONNINFO_SECRET = re.compile(
    r"(?:^|\s)(?:" + "|".join(_SECRET_KEYS) + r")\s*=", re.IGNORECASE)


def refuse_credential_dsn(dsn: str) -> None:
    """Raise ValueError when a DSN carries a secret; never echo the DSN."""
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("postgres event store needs a libpq conninfo")
    text = dsn.strip()
    if re.match(r"(?i)^postgres(?:ql)?://", text):
        try:
            parts = urllib.parse.urlsplit(text)
            has_password = parts.password is not None
        except ValueError:
            raise ValueError("postgres event store DSN is not a valid URI") from None
        query = {k.lower() for k in urllib.parse.parse_qs(parts.query, keep_blank_values=True)}
        if has_password or query & set(_SECRET_KEYS):
            raise ValueError(_CREDENTIAL_REFUSAL)
        return
    if _CONNINFO_SECRET.search(text):
        raise ValueError(_CREDENTIAL_REFUSAL)


_CREDENTIAL_REFUSAL = (
    "postgres event store DSN carries a password; it would be visible in child "
    "process arguments. Supply it through ~/.pgpass, PGPASSFILE or PGPASSWORD")


def manifest_path(backup_path: str) -> str:
    return backup_path + ".manifest.json"


def _archive_rows(output, header, columns, *, event_positions=False):
    lines = iter(output.split("\n"))
    if not any(line == header for line in lines):
        raise EventStoreError("archive contains no supported data for the requested relation")
    rows = []
    for line in lines:
        if line == r"\.":
            return rows
        values = line.split("\t")
        if len(values) != columns:
            raise EventStoreError("invalid column count in archive data")
        if event_positions and (not values[0].isascii() or not values[0].isdecimal()):
            raise EventStoreError("invalid event position in archive")
        rows.append(line)
    raise EventStoreError("incomplete data in archive")


class _PsqlSession:
    """One long-lived psql process; each query ends at a random sentinel."""

    def __init__(self, psql: str, dsn: str, env: dict):
        self._sentinel = "__remembrancer_" + secrets.token_hex(8) + "__"
        self._errfile = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self._proc = subprocess.Popen(
            [psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-d", dsn],
            # stderr goes to a file, never an undrained pipe: a burst of
            # notices must not block psql while we wait on stdout.
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errfile,
            text=True, encoding="utf-8", bufsize=1, env=env)
        self._lock = threading.Lock()

    def query(self, sql: str) -> list[str]:
        with self._lock:
            proc = self._proc
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(sql.rstrip().rstrip(";") + ";\n")
                proc.stdin.write(f"\\echo {self._sentinel}\n")
                proc.stdin.flush()
            except BrokenPipeError as exc:
                raise EventStoreError(f"psql session ended: {self._stderr()}") from exc
            lines: list[str] = []
            # readline splits on "\n" only; canonical JSON may hold raw
            # U+2028/U+2029/U+0085, which str.splitlines() would split on.
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line == self._sentinel:
                    return lines
                lines.append(line)
            raise EventStoreError(f"psql session ended: {self._stderr()}")

    def _stderr(self) -> str:
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._errfile.seek(0)
        return self._errfile.read().strip()[:500]

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self._proc.kill()
            self._proc.wait()
        finally:
            if self._proc.stdout:
                self._proc.stdout.close()
            self._errfile.close()


class PostgresEventStore(EventStore):
    backend = "postgres"

    def __init__(self, dsn: str, *, bin_dir: str | None = None,
                 timeout: float = 600.0, ensure_schema: bool = True):
        refuse_credential_dsn(dsn)  # before any tool is launched
        self.cursors = StoreCursors(self)
        self._cursor_table_ready = False
        self.dsn = dsn
        self.bin_dir = bin_dir
        self.timeout = timeout
        self.psql = find_pg_binary("psql", bin_dir)
        self._env = dict(os.environ)
        self._env.update({"PGCLIENTENCODING": "UTF8", "PGAPPNAME": "remembrancer-event-store"})
        if ensure_schema:
            self._run(f"BEGIN; SELECT pg_advisory_xact_lock({_SCHEMA_LOCK_KEY}); {_SCHEMA} COMMIT;")

    # ── plumbing ────────────────────────────────────────────────────────────
    def _run(self, script: str, variables: dict[str, str] | None = None,
             dsn: str | None = None) -> list[str]:
        args = [self.psql, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
                "-v", "VERBOSITY=verbose", "-d", dsn or self.dsn, "-f", "-"]
        for key, value in (variables or {}).items():
            args[1:1] = ["-v", f"{key}={value}"]
        try:
            res = subprocess.run(args, input=script, capture_output=True, text=True,
                                 encoding="utf-8", timeout=self.timeout, env=self._env)
        except subprocess.TimeoutExpired as exc:
            raise EventStoreError(f"psql timed out after {self.timeout:g}s") from exc
        if res.returncode != 0:
            stderr = res.stderr.strip()
            match = _CONFLICT_LINE.search(stderr)
            if match:
                event_id = match.group(1).strip()
                raise EventConflictError(
                    f"event id {event_id!r} was reused for different immutable data")
            raise EventStoreError(f"psql failed (exit {res.returncode}): {stderr[:500]}")
        # Split on "\n" only: canonical JSON keeps U+2028/U+2029/U+0085 raw
        # (ensure_ascii=False), and str.splitlines() would break rows there.
        return [line for line in res.stdout.split("\n") if line != ""]

    # ── writes ──────────────────────────────────────────────────────────────
    def append(self, events: Iterable[Event]) -> int:
        return self._write_batch(events, None)

    def _has_cursor_table(self):
        if not self._cursor_table_ready:
            self._cursor_table_ready = self._run(
                "SELECT to_regclass('public.remembrancer_connector_cursors') IS NOT NULL;"
            ) == ["t"]
        return self._cursor_table_ready

    def initialize_cursors(self):
        # Version 1 Git writers and cursor readers need no DDL privilege.
        if self._has_cursor_table():
            return
        try:
            self._run(f"""
                BEGIN;
                SELECT pg_advisory_xact_lock({_SCHEMA_LOCK_KEY});
                DO $ddl$ BEGIN
                    IF to_regclass('public.remembrancer_connector_cursors') IS NULL THEN
                        {_CURSOR_TABLE};
                        UPDATE public.remembrancer_event_store_meta SET value='2'
                            WHERE key='schema_version' AND value='1';
                    END IF;
                END $ddl$;
                COMMIT;
            """)
        except EventStoreError as exc:
            if "42501:" in str(exc):
                raise EventStoreError("a database owner must call initialize_cursors() and grant "
                                      "SELECT, INSERT, UPDATE on remembrancer_connector_cursors") from exc
            raise
        self._cursor_table_ready = True

    def _cursor_record(self, key):
        if not self._has_cursor_table():
            return None
        rows = self._run("BEGIN;\n" + _cursor_input(key) +
                         "SELECT m.value FROM remembrancer_connector_cursors m "
                         "JOIN remembrancer_cursor_input i USING (key); COMMIT;")
        return rows[0] if rows else None

    def _write_batch(self, events, change):
        batch = prepare_batch(events)
        if not batch and change is None:
            return 0
        rows = "".join(
            "\t".join([str(ordinal), *(_copy_field(v) for v in (
                item.id, item.source, item.occurred_at, item.fingerprint, item.canonical))])
            + "\n"
            for ordinal, item in enumerate(batch))
        check = write = ""
        if change is not None:
            self.initialize_cursors()
            check = _CURSOR_CHECK
            if change.after is not None:
                write = _CURSOR_WRITE
        cursor_input = _cursor_input(change.key, change.before, change.after) if change else ""
        out = self._run(_APPEND.format(rows=rows, cursor_check=cursor_input + check,
                                      cursor_write=write))
        if "cursor-changed" in out:
            raise CursorConflictError("connector cursor changed during fetch")
        for line in out:
            if line.startswith("inserted="):
                return int(line.split("=", 1)[1])
        raise EventStoreError(f"psql append returned no insert count: {out!r}")

    # ── reads ───────────────────────────────────────────────────────────────
    def _canonicals(self) -> list[str]:
        return self._run("SELECT canonical FROM remembrancer_events ORDER BY seq;")

    def existing_ids(self, prefix: str | None = None) -> set[str]:
        if prefix:
            return set(self._run(
                "SELECT id FROM remembrancer_events WHERE left(id, length(:'prefix')) = :'prefix';",
                {"prefix": prefix}))
        return set(self._run("SELECT id FROM remembrancer_events;"))

    def count(self) -> int:
        return int(self._run("SELECT count(*) FROM remembrancer_events;")[0])

    def server_setting(self, name: str) -> str:
        out = self._run("SELECT current_setting(:'name');", {"name": name})
        return out[0] if out else ""

    @contextmanager
    def _repeatable_session(self) -> Iterator[_PsqlSession]:
        session = _PsqlSession(self.psql, self.dsn, self._env)
        try:
            session.query("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            # The first statement takes the transaction snapshot.
            session.query("SELECT count(*) FROM remembrancer_events")
            yield session
            session.query("COMMIT")
        finally:
            session.close()

    @staticmethod
    def _snapshot_cursor_rows(session):
        if session.query("SELECT to_regclass('public.remembrancer_connector_cursors') IS NULL") == ["t"]:
            return []
        return [tuple(json.loads(line)) for line in session.query(_CURSOR_ROWS)]

    @contextmanager
    def snapshot(self) -> Iterator[EventSnapshot]:
        with self._repeatable_session() as session:
            def page_after(position, limit):
                # SqlEventSnapshot validates these two integers before this query.
                rows = session.query(
                    "SELECT json_build_array(seq, canonical)::text FROM remembrancer_events "
                    f"WHERE seq > {position} ORDER BY seq LIMIT {limit}")
                return [json.loads(row) for row in rows]

            yield SqlEventSnapshot(
                lambda: session.query("SELECT canonical FROM remembrancer_events ORDER BY seq"),
                lambda: self._snapshot_cursor_rows(session), page_after)

    # ── backup / restore ────────────────────────────────────────────────────
    def backup(self, dest_path: str) -> dict:
        """pg_dump of one exported snapshot + a manifest of that snapshot's digest."""
        dest_path = os.path.abspath(dest_path)
        if os.path.exists(dest_path):
            raise EventStoreError(f"backup target already exists: {dest_path}")
        pg_dump = find_pg_binary("pg_dump", self.bin_dir)
        pg_restore = find_pg_binary("pg_restore", self.bin_dir)
        with self._repeatable_session() as session:
            snapshot_id = session.query("SELECT pg_export_snapshot()")[0]
            canonicals = session.query("SELECT canonical FROM remembrancer_events ORDER BY seq")
            cursor_rows = self._snapshot_cursor_rows(session)
            cursor_dump = ["--table=public.remembrancer_connector_cursors"] if cursor_rows else []
            res = subprocess.run(
                [pg_dump, "--format=custom", "--no-owner", "--no-privileges",
                 "--data-only", "--table=public.remembrancer_events", *cursor_dump, "--lock-wait-timeout=60s",
                 f"--snapshot={snapshot_id}", "--file", dest_path, "--dbname", self.dsn],
                capture_output=True, text=True, timeout=self.timeout, env=self._env)
            if res.returncode != 0:
                raise EventStoreError(f"pg_dump failed: {res.stderr.strip()[:500]}")
        listing = subprocess.run([pg_restore, "--list", dest_path],
                                 capture_output=True, text=True, timeout=self.timeout,
                                 env=self._env)
        if listing.returncode != 0 or "TABLE DATA public remembrancer_events" not in listing.stdout:
            raise EventStoreError(f"backup archive unreadable or missing event rows: "
                                  f"{listing.stderr.strip()[:300]}")
        records = [(json.loads(c)["id"], c) for c in canonicals]
        info = {"backend": self.backend, "schema_version": 2 if cursor_rows else SCHEMA_VERSION,
                "path": dest_path, "count": len(records),
                **backup_digests(canonical_digest(records), cursor_rows)}
        with open(manifest_path(dest_path), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return info

    @classmethod
    def restore(cls, backup_path: str, target_dsn: str, *,
                bin_dir: str | None = None) -> "PostgresEventStore":
        """Install the verified event store in a single transaction."""
        refuse_credential_dsn(target_dsn)
        try:
            with open(manifest_path(backup_path), encoding="utf-8") as fh:
                manifest = json.load(fh)
            expected = (manifest["digest"], int(manifest["count"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise EventStoreError(f"backup manifest unreadable for {backup_path}") from exc
        probe = cls(target_dsn, bin_dir=bin_dir, ensure_schema=False)
        pg_restore = find_pg_binary("pg_restore", bin_dir)
        # Forward validated COPY rows only. Never execute SQL supplied by the archive.
        cursor_backup = manifest.get("backup_format", 1)
        if cursor_backup not in (1, 2):
            raise EventStoreError("unsupported event-store backup format")
        tables = ["--table=remembrancer_events"]
        if cursor_backup == 2:
            tables.append("--table=remembrancer_connector_cursors")
        dump = subprocess.run(
            [pg_restore, "--data-only", "--schema=public", *tables,
             "--file=-", backup_path], capture_output=True, text=True,
            encoding="utf-8", timeout=probe.timeout, env=probe._env)
        if dump.returncode:
            raise EventStoreError(f"pg_restore failed: {dump.stderr.strip()[:500]}")
        header = "COPY public.remembrancer_events (seq, id, source, occurred_at, fingerprint, canonical) FROM stdin;"
        rows = _archive_rows(dump.stdout, header, 6, event_positions=True)
        cursor_header = "COPY public.remembrancer_connector_cursors (key, value) FROM stdin;"
        cursors = _archive_rows(dump.stdout, cursor_header, 2) if cursor_backup == 2 else []

        session = _PsqlSession(probe.psql, target_dsn, probe._env)
        try:
            session.query(f"BEGIN; SET LOCAL search_path TO public; "
                          f"SELECT pg_advisory_xact_lock({_SCHEMA_LOCK_KEY})")
            occupied = session.query(
                "SELECT to_regclass('public.remembrancer_events') IS NOT NULL OR "
                "to_regclass('public.remembrancer_event_store_meta') IS NOT NULL OR "
                "to_regclass('public.remembrancer_connector_cursors') IS NOT NULL OR "
                "to_regprocedure('public.remembrancer_events_append_only()') IS NOT NULL")
            if occupied == ["t"]:
                raise EventStoreError("restore target already has event store objects")
            session.query(_SCHEMA)
            session.query("\n".join([header, *rows, r"\.",
                "SELECT setval(pg_get_serial_sequence('public.remembrancer_events', 'seq'), "
                "COALESCE(max(seq), 1), count(*) > 0) FROM public.remembrancer_events"]))
            canonicals = session.query("SELECT canonical FROM public.remembrancer_events ORDER BY seq")
            cursor_records = []
            if cursor_backup == 2:
                session.query(_CURSOR_TABLE)
                session.query("UPDATE public.remembrancer_event_store_meta SET value='2' "
                              "WHERE key='schema_version'")
                session.query("\n".join([cursor_header, *cursors, r"\.", "SELECT 1"]))
                cursor_records = [tuple(json.loads(r)) for r in session.query(_CURSOR_ROWS)]
            fields = backup_digests(canonical_digest([(json.loads(c)["id"], c) for c in canonicals]),
                                    cursor_records)
            if ((fields["digest"], len(canonicals)) != expected
                    or any(manifest.get(k) != v for k, v in fields.items())):
                raise EventStoreError("restored database does not match its backup manifest")
            session.query("COMMIT")
        finally:
            session.close()
        return probe
