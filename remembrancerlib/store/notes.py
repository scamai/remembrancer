"""Note-version store: note identity, versions, evidence and supersession.

OPT-IN.  The default corpus stays the Markdown tree under ``context/``;
distillation opens this store only when configured.  ``open_note_store("files")``
returns ``None`` to say exactly that.

Design note.  Full-text search and decisions build on this layout,
so change it only together with ``SCHEMA_VERSION``.
SQLite and PostgreSQL hold the same tables, columns and meaning.  Every table
but the schema-version row's is append-only: database triggers refuse UPDATE, DELETE (and TRUNCATE on
PostgreSQL).

==========================  ==============================================
table                       columns (primary key first)
==========================  ==============================================
remembrancer_note_store_meta       key, value              -- schema_version
remembrancer_note_batches          batch_id, run_id, author, committed_at,
                            versions, stamps        -- one row per committed batch
remembrancer_notes                 name, first_version_id, created_batch_id
                                                    -- note identity (corpus-global name)
remembrancer_note_versions         version_id, name, version, parent_version,
                            batch_id, run_id, author, domain, project,
                            state, content_sha256, markdown
                                                    -- UNIQUE (name, version)
remembrancer_note_sources          (version_id, kind, ord), ref
                                                    -- kind 'event' = provenance,
                                                    -- 'lineage' = source_lineages;
                                                    -- index on ref
remembrancer_note_stamps           stamp_id, version_id, kind, value, batch_id,
                            run_id, author          -- derived metadata bound to
                                                    -- one version ('confidence')
remembrancer_note_supersessions    (old_name, version_id), new_name, batch_id
                                                    -- version_id (of old_name)
                                                    -- was retired for new_name
remembrancer_note_decisions        seq, decision_id, kind, name, action, actor,
                            reviewed_version_id, version_id,
                            content_fingerprint, evidence, batch_id, run_id,
                            recorded_at          -- suppression, trust and
                                                 -- verification decisions in
                                                 -- order (see
                                                 -- remembrancerlib.store.decisions)
remembrancer_note_journal          (journal, ord), line, batch_id, run_id, recorded_at
                                                 -- the exact lines of the other
                                                 -- governance journals: approval
                                                 -- queue, source retirements,
                                                 -- producer lifecycles
==========================  ==============================================

Rules the code enforces:

* A note's head is its row with the highest ``version``.  Version 1 has no
  parent; version n has parent n-1.  Old versions are never changed.
* ``markdown`` is the note exactly as the file-backed reader renders it
  (``Note.to_markdown()`` of the parsed note), minus the ``confidence`` line.
  Confidence lives in ``remembrancer_note_stamps`` and names the version it scored,
  so a recomputed score never rewrites content, and a score computed for an
  old version never attaches to newer content.  Export puts it back.
* A note's sources (provenance event ids, source lineages) are copied into
  ``remembrancer_note_sources`` per version, so "which notes cite event X" is an
  indexed query and an old version keeps its own evidence.
* Every write names the version it was derived from (``base_version``; 0 for
  a new note).  When the head has moved on, the whole batch is refused with
  :class:`NoteVersionConflictError`.  Content equal to the head is an
  identical replay and writes nothing.
* A batch is buffered in memory and committed in ONE short transaction when
  its ``with`` block ends.  An exception inside the block, a conflict, or a
  process killed before COMMIT leaves nothing of the batch behind.
  Writers serialize on the database's own lock (SQLite ``BEGIN IMMEDIATE``;
  PostgreSQL ``pg_advisory_xact_lock``), and ids are allocated as max + 1
  under that lock.
* :meth:`NoteStore.snapshot` reads one consistent database snapshot (SQLite
  WAL read transaction; PostgreSQL ``REPEATABLE READ READ ONLY``), so a reader
  keeps seeing its versions and evidence while a batch commits.
* :meth:`NoteSnapshot.dump` / :func:`restore_dump` move a whole store as a
  backend-neutral row dump with a digest manifest, so a SQLite store restores
  into PostgreSQL and back.  Restore verifies the digest before it commits.
  Row order for the digest and the dump is the primary key compared in
  Python, never the database's collation (``_KEY_COLUMNS``).
* :meth:`NoteBatch.supersede` writes only a ``remembrancer_note_supersessions`` row
  bound to the retired head version.  It does not change the note's content
  or its ``state``.

The store is a storage layer.  It refuses the names, types, domains and
states ``write_note`` refuses, but it does not run the write door's
governance (suppression, machine-draft review, trust transitions).  A stored
``state`` is content, not an effective state: ``verified`` or ``superseded``
counts only where ``note.effective_state`` finds its proof bindings, exactly
as for a file.  Callers that replace ``write_note`` must keep its checks in
front of the store.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator

from ..note import (VALID_DOMAINS, VALID_NAME_RE, VALID_STATES, VALID_TYPES, Note,
                    _is_suppressed, _suppressed_slugs, index_notes_by_name, load_notes,
                    load_suppressed, parse_frontmatter, slugify)

SCHEMA_VERSION = 3
#: Schema versions a dump may carry.  Version 1 had no decision table and
#: version 2 no journal table; their dumps restore unchanged (no rows for the
#: missing tables, same digest).
DUMP_SCHEMA_VERSIONS = (1, 2, 3)
DUMP_FORMAT = "remembrancer-note-store-dump"
DUMP_VERSION = 1
SOURCE_KINDS = ("event", "lineage")
#: Journals ``remembrancer_note_journal`` holds.  Each is the file
#: ``state/<journal>.jsonl``, line for line.
JOURNALS = ("approval_queue", "source_lifecycle", "producer_lifecycle")

#: Canonical column order of every table, in insert (dependency) order.  The
#: dump, the digest and restore all use this order.
TABLES: dict[str, tuple[str, ...]] = {
    "remembrancer_note_batches": ("batch_id", "run_id", "author", "committed_at", "versions", "stamps"),
    "remembrancer_notes": ("name", "first_version_id", "created_batch_id"),
    "remembrancer_note_versions": ("version_id", "name", "version", "parent_version", "batch_id",
                            "run_id", "author", "domain", "project", "state",
                            "content_sha256", "markdown"),
    "remembrancer_note_sources": ("version_id", "kind", "ord", "ref"),
    "remembrancer_note_stamps": ("stamp_id", "version_id", "kind", "value", "batch_id", "run_id",
                          "author"),
    "remembrancer_note_supersessions": ("old_name", "version_id", "new_name", "batch_id"),
    "remembrancer_note_decisions": ("seq", "decision_id", "kind", "name", "action", "actor",
                             "reviewed_version_id", "version_id", "content_fingerprint",
                             "evidence", "batch_id", "run_id", "recorded_at"),
    "remembrancer_note_journal": ("journal", "ord", "line", "batch_id", "run_id", "recorded_at"),
}
#: Primary-key columns of every table.  Canonical row order is these columns
#: compared in Python (code points for text, numbers for ids), never the
#: database's ORDER BY: text collation differs between SQLite (bytewise) and a
#: PostgreSQL database created with a non-C locale, where "foobar" sorts
#: before "foo-baz".  A digest or dump that followed the database's order
#: would not restore across backends.
_KEY_COLUMNS = {
    "remembrancer_note_batches": ("batch_id",),
    "remembrancer_notes": ("name",),
    "remembrancer_note_versions": ("version_id",),
    "remembrancer_note_sources": ("version_id", "kind", "ord"),
    "remembrancer_note_stamps": ("stamp_id",),
    "remembrancer_note_supersessions": ("old_name", "version_id"),
    "remembrancer_note_decisions": ("seq",),
    "remembrancer_note_journal": ("journal", "ord"),
}
_KEY_INDEX = {table: tuple(TABLES[table].index(c) for c in cols)
              for table, cols in _KEY_COLUMNS.items()}

# Shared DDL.  Types are spelled so both SQLite and PostgreSQL accept them.
# Tables added after schema version 1 are their own strings: opening an older
# store runs only the ones it lacks (``UPGRADES``).
DECISIONS_DDL = """
CREATE TABLE remembrancer_note_decisions (
    seq                 bigint PRIMARY KEY,
    decision_id         text NOT NULL UNIQUE,
    kind                text NOT NULL CHECK (kind IN ('suppression', 'trust', 'verification')),
    name                text NOT NULL,
    action              text NOT NULL,
    actor               text NOT NULL,
    reviewed_version_id bigint REFERENCES remembrancer_note_versions (version_id),
    version_id          bigint REFERENCES remembrancer_note_versions (version_id),
    content_fingerprint text,
    evidence            text NOT NULL,
    batch_id            bigint REFERENCES remembrancer_note_batches (batch_id),
    run_id              text NOT NULL,
    recorded_at         text NOT NULL
);
CREATE INDEX remembrancer_note_decisions_target ON remembrancer_note_decisions (kind, name, seq)
"""

JOURNAL_DDL = """
CREATE TABLE remembrancer_note_journal (
    journal     text NOT NULL CHECK (journal IN
                    ('approval_queue', 'source_lifecycle', 'producer_lifecycle')),
    ord         bigint NOT NULL CHECK (ord >= 1),
    line        text NOT NULL,
    batch_id    bigint REFERENCES remembrancer_note_batches (batch_id),
    run_id      text NOT NULL,
    recorded_at text NOT NULL,
    PRIMARY KEY (journal, ord)
)
"""

SCHEMA_TABLES = """
CREATE TABLE remembrancer_note_store_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);
CREATE TABLE remembrancer_note_batches (
    batch_id     bigint PRIMARY KEY,
    run_id       text NOT NULL,
    author       text NOT NULL,
    committed_at text NOT NULL,
    versions     integer NOT NULL,
    stamps       integer NOT NULL
);
CREATE TABLE remembrancer_notes (
    name             text PRIMARY KEY,
    first_version_id bigint NOT NULL,
    created_batch_id bigint NOT NULL REFERENCES remembrancer_note_batches (batch_id)
);
CREATE TABLE remembrancer_note_versions (
    version_id     bigint PRIMARY KEY,
    name           text NOT NULL REFERENCES remembrancer_notes (name),
    version        integer NOT NULL CHECK (version >= 1),
    parent_version integer,
    batch_id       bigint NOT NULL REFERENCES remembrancer_note_batches (batch_id),
    run_id         text NOT NULL,
    author         text NOT NULL,
    domain         text NOT NULL,
    project        text NOT NULL,
    state          text,
    content_sha256 text NOT NULL,
    markdown       text NOT NULL,
    UNIQUE (name, version),
    CHECK ((version = 1 AND parent_version IS NULL) OR parent_version = version - 1)
);
CREATE TABLE remembrancer_note_sources (
    version_id bigint NOT NULL REFERENCES remembrancer_note_versions (version_id),
    kind       text NOT NULL CHECK (kind IN ('event', 'lineage')),
    ord        integer NOT NULL,
    ref        text NOT NULL,
    PRIMARY KEY (version_id, kind, ord)
);
CREATE INDEX remembrancer_note_sources_ref ON remembrancer_note_sources (ref);
CREATE TABLE remembrancer_note_stamps (
    stamp_id   bigint PRIMARY KEY,
    version_id bigint NOT NULL REFERENCES remembrancer_note_versions (version_id),
    kind       text NOT NULL,
    value      text NOT NULL,
    batch_id   bigint NOT NULL REFERENCES remembrancer_note_batches (batch_id),
    run_id     text NOT NULL,
    author     text NOT NULL
);
CREATE INDEX remembrancer_note_stamps_version ON remembrancer_note_stamps (version_id, kind, stamp_id);
CREATE TABLE remembrancer_note_supersessions (
    old_name   text NOT NULL REFERENCES remembrancer_notes (name),
    version_id bigint NOT NULL REFERENCES remembrancer_note_versions (version_id),
    new_name   text NOT NULL REFERENCES remembrancer_notes (name),
    batch_id   bigint NOT NULL REFERENCES remembrancer_note_batches (batch_id),
    PRIMARY KEY (old_name, version_id)
);
""" + DECISIONS_DDL + ";\n" + JOURNAL_DDL

APPEND_ONLY_TABLES = ("remembrancer_note_batches", "remembrancer_notes", "remembrancer_note_versions",
                      "remembrancer_note_sources", "remembrancer_note_stamps", "remembrancer_note_supersessions",
                      "remembrancer_note_decisions", "remembrancer_note_journal")
#: (schema version, its DDL, the tables that DDL creates), in order.  Opening
#: an older store creates what it lacks (and the append-only triggers) under
#: the writer lock.
UPGRADES = ((2, DECISIONS_DDL, ("remembrancer_note_decisions",)),
            (3, JOURNAL_DDL, ("remembrancer_note_journal",)))

_HEAD = ("v.version = (SELECT max(w.version) FROM remembrancer_note_versions w "
         "WHERE w.name = v.name)")
_VERSION_COLUMNS = TABLES["remembrancer_note_versions"]
_CHUNK = 500   # names per IN list; old SQLite builds allow 999 bound variables


class NoteStoreError(RuntimeError):
    """The store or its backend failed, or a caller broke the store contract."""


class NoteVersionConflictError(NoteStoreError):
    """A write was derived from a version that is no longer the note's head."""


# ─── Content ─────────────────────────────────────────────────────────────────

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_segment(value: str, what: str) -> str:
    if (not value or value in (".", "..") or os.path.isabs(value)
            or "/" in value or "\\" in value or "\x00" in value):
        raise NoteStoreError(f"unsafe {what} path segment: {value!r}")
    return value


def _encode_stamp(value: Any) -> str:
    # Key order is kept, not sorted: export must reproduce the original line.
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _parse(markdown: str) -> Note:
    fm, body = parse_frontmatter(markdown)
    return Note.from_frontmatter(fm, body, "")


def render_markdown(markdown: str, confidence: dict | None) -> str:
    """The note's full Markdown: stored content plus its confidence stamp."""
    if confidence is None:
        return markdown
    note = _parse(markdown)
    note.confidence = confidence
    return note.to_markdown()


@dataclass
class _Content:
    name: str
    domain: str
    project: str
    state: str | None
    markdown: str
    sha256: str
    confidence: dict | None
    sources: list[tuple[str, str]]


def note_content(note: Note) -> _Content:
    """Split a note into stored content (Markdown without confidence) and its stamp.

    Refuses a name, type, domain or state that ``write_note`` refuses, so an
    export never yields a file the write door would not write.  Also refuses
    a note whose rendering the Markdown reader would not give back unchanged,
    so exported Markdown always equals what was stored.  (``write_note``'s
    trust checks are not run; see the module docstring.)
    """
    name = str(note.name or "")
    if VALID_NAME_RE.fullmatch(name) is None:
        raise NoteStoreError(f"note name must match [a-z0-9][a-z0-9-]*: {name!r}")
    domain = _safe_segment(str(note.domain or ""), "domain")
    project = _safe_segment(str(note.project), "project") if note.project else ""
    if domain not in VALID_DOMAINS:
        raise NoteStoreError(f"note {name!r} has an unsupported domain: {domain!r}")
    if str(note.type or "").strip() not in VALID_TYPES:
        raise NoteStoreError(f"note {name!r} has an unsupported type: {note.type!r}")
    if note.state is not None and note.state not in VALID_STATES:
        raise NoteStoreError(f"note {name!r} has an unsupported state: {note.state!r}")
    if note.superseded and note.state != "superseded":
        raise NoteStoreError(f"note {name!r}: superseded: true needs state: superseded")
    full = note.to_markdown()
    if "\x00" in full:
        raise NoteStoreError(f"note {name!r} contains a NUL character")
    if _parse(full).to_markdown() != full:
        raise NoteStoreError(
            f"note {name!r} does not round-trip through the Markdown reader")
    bare = copy.copy(note)
    bare.confidence = None
    markdown = bare.to_markdown()
    confidence = note.confidence if note.confidence else None
    sources = ([("event", str(ref)) for ref in note.provenance]
               + [("lineage", str(ref)) for ref in note.source_lineages])
    for _kind, ref in sources:
        if "\x00" in ref:
            raise NoteStoreError(f"note {name!r} has a NUL character in a source reference")
    return _Content(name, domain, project, note.state, markdown, _sha256(markdown),
                    confidence, sources)


# ─── Read model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NoteVersion:
    """One stored version of a note, with its evidence."""

    name: str
    version: int
    version_id: int
    parent_version: int | None
    batch_id: int
    run_id: str
    author: str
    domain: str
    project: str
    state: str | None
    content_sha256: str
    markdown: str
    sources: tuple[tuple[str, str], ...] = ()
    confidence: dict | None = None
    superseded_by: str | None = None

    @property
    def provenance(self) -> list[str]:
        return [ref for kind, ref in self.sources if kind == "event"]

    @property
    def source_lineages(self) -> list[str]:
        return [ref for kind, ref in self.sources if kind == "lineage"]

    def to_markdown(self) -> str:
        return render_markdown(self.markdown, self.confidence)

    def note(self) -> Note:
        return _parse(self.to_markdown())

    def relative_path(self) -> str:
        """Where the file-backed corpus keeps this note (``write_note``'s layout)."""
        parts = [self.domain] + ([self.project] if self.project else [])
        return os.path.join(*parts, slugify(self.name) + ".md")


@dataclass
class BatchResult:
    batch_id: int | None = None
    versions: list[tuple[str, int]] = field(default_factory=list)
    stamps: int = 0
    unchanged: list[str] = field(default_factory=list)
    #: (name, version) pairs a supersession row was recorded for.
    retired: list[tuple[str, int]] = field(default_factory=list)
    #: import_markdown only: notes whose file differs from the reader's
    #: canonical rendering, which is what was stored.
    normalized: list[str] = field(default_factory=list)
    #: import_markdown only: tombstoned notes stored (``suppressed="include"``)
    #: or left out (``"skip"``).
    suppressed: list[str] = field(default_factory=list)
    suppressed_skipped: list[str] = field(default_factory=list)
    #: Sequence numbers of the decisions this batch recorded, in order.
    decisions: list[int] = field(default_factory=list)
    #: Decision ids already recorded with the same content (a replay).
    replayed: list[str] = field(default_factory=list)
    #: Decision ids that would not change the effective state (not recorded).
    no_effect: list[str] = field(default_factory=list)
    #: (journal, ord) of the journal lines this batch recorded, in order.
    journal: list[tuple[str, int]] = field(default_factory=list)


class _Reader:
    """A backend's read access inside one transaction: ``rows(sql, args)``.

    SQL uses ``?`` placeholders; backends bind them safely.
    """

    def rows(self, sql: str, args: Iterable[Any] = ()) -> list[tuple]:
        raise NotImplementedError


def _marks(n: int) -> str:
    return ", ".join("?" * n)


def _load_versions(reader: _Reader, where: str, args: list[Any]) -> list[NoteVersion]:
    rows = reader.rows(
        f"SELECT {', '.join('v.' + c for c in _VERSION_COLUMNS)} "
        f"FROM remembrancer_note_versions v WHERE {where}", args)
    if not rows:
        return []
    picked = f"SELECT v.version_id FROM remembrancer_note_versions v WHERE {where}"
    sources: dict[int, list[tuple[int, str, str]]] = {}
    for version_id, kind, ord_, ref in reader.rows(
            "SELECT s.version_id, s.kind, s.ord, s.ref FROM remembrancer_note_sources s "
            f"WHERE s.version_id IN ({picked})", args):
        sources.setdefault(version_id, []).append((SOURCE_KINDS.index(kind), ord_, kind, ref))
    stamps: dict[int, dict | None] = {}
    for version_id, value in reader.rows(
            "SELECT s.version_id, s.value FROM remembrancer_note_stamps s "
            f"WHERE s.kind = 'confidence' AND s.version_id IN ({picked}) "
            "AND s.stamp_id = (SELECT max(t.stamp_id) FROM remembrancer_note_stamps t "
            "WHERE t.version_id = s.version_id AND t.kind = s.kind)", args):
        stamps[version_id] = json.loads(value)
    retired = dict(reader.rows(
        "SELECT p.version_id, p.new_name FROM remembrancer_note_supersessions p "
        f"WHERE p.version_id IN ({picked})", args))
    out = []
    for row in rows:
        record = dict(zip(_VERSION_COLUMNS, row))
        version_id = record["version_id"]
        ordered = sorted(sources.get(version_id, []))
        out.append(NoteVersion(
            **record,
            sources=tuple((kind, ref) for _k, _o, kind, ref in ordered),
            confidence=stamps.get(version_id),
            superseded_by=retired.get(version_id)))
    return sorted(out, key=lambda v: (v.name, v.version))


def canonical_rows(table: str, rows: Iterable[Iterable[Any]]) -> list[tuple]:
    """``rows`` in canonical order: primary key compared in Python."""
    key = _KEY_INDEX[table]
    return sorted((tuple(r) for r in rows), key=lambda r: tuple(r[i] for i in key))


def table_rows(reader: _Reader, table: str) -> list[tuple]:
    return canonical_rows(table, reader.rows(
        f"SELECT {', '.join(TABLES[table])} FROM {table}"))


def rows_digest(tables: dict[str, list]) -> str:
    """sha256 over every row of every table in canonical order."""
    h = hashlib.sha256()
    for table in TABLES:
        for row in canonical_rows(table, tables.get(table, [])):
            h.update(json.dumps([table, list(row)], ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


class NoteSnapshot:
    """Reads from ONE database snapshot; later commits stay invisible."""

    def __init__(self, reader: _Reader):
        self._reader = reader

    def names(self) -> list[str]:
        return sorted(r[0] for r in self._reader.rows("SELECT name FROM remembrancer_notes"))

    def heads(self) -> list[NoteVersion]:
        return _load_versions(self._reader, _HEAD, [])

    def head(self, name: str) -> NoteVersion | None:
        found = _load_versions(self._reader, f"v.name = ? AND {_HEAD}", [name])
        return found[0] if found else None

    def version(self, name: str, version: int) -> NoteVersion | None:
        found = _load_versions(self._reader, "v.name = ? AND v.version = ?", [name, int(version)])
        return found[0] if found else None

    def history(self, name: str) -> list[NoteVersion]:
        return _load_versions(self._reader, "v.name = ?", [name])

    def notes(self) -> list[Note]:
        return [v.note() for v in self.heads()]

    def cited_by(self, ref: str) -> list[str]:
        """Names whose HEAD version cites ``ref`` (an event id or a lineage)."""
        return sorted({r[0] for r in self._reader.rows(
            "SELECT v.name FROM remembrancer_note_versions v JOIN remembrancer_note_sources s "
            f"ON s.version_id = v.version_id WHERE s.ref = ? AND {_HEAD}", [ref])})

    def supersessions(self) -> list[tuple[str, int, str]]:
        """(old name, version that retired it, new name), oldest first."""
        return [(old, version, new) for old, version, new in self._reader.rows(
            "SELECT p.old_name, v.version, p.new_name FROM remembrancer_note_supersessions p "
            "JOIN remembrancer_note_versions v ON v.version_id = p.version_id "
            "ORDER BY p.version_id")]

    def journal(self, name: str) -> bytes:
        """One governance journal as ``state/<name>.jsonl`` would hold it."""
        rows = self._reader.rows(
            "SELECT j.ord, j.line FROM remembrancer_note_journal j WHERE j.journal = ?", [name])
        return "".join(line + "\n" for _ord, line in sorted(rows)).encode("utf-8")

    def revision(self) -> tuple[int, int, int]:
        """Capture the append logs.  Decision-only and journal-only writes have
        no batch id."""
        batch, decision, lines = self._reader.rows(
            "SELECT (SELECT COALESCE(MAX(batch_id), 0) FROM remembrancer_note_batches) AS last_batch, "
            "(SELECT COALESCE(MAX(seq), 0) FROM remembrancer_note_decisions) AS last_decision, "
            "(SELECT COUNT(*) FROM remembrancer_note_journal) AS journal_lines"
        )[0]
        return int(batch), int(decision), int(lines)

    def batches(self) -> list[dict]:
        return [dict(zip(TABLES["remembrancer_note_batches"], row))
                for row in table_rows(self._reader, "remembrancer_note_batches")]

    def tables(self) -> dict[str, list[tuple]]:
        return {table: table_rows(self._reader, table) for table in TABLES}

    def digest(self) -> str:
        return rows_digest(self.tables())

    def export_markdown(self, dest_dir: str) -> list[str]:
        """Write every head as the file-backed corpus would hold it."""
        return export_versions(self.heads(), dest_dir)

    def dump(self, path: str) -> dict:
        """Write a backend-neutral row dump of this snapshot plus its manifest."""
        return write_dump(self.tables(), path)


def export_versions(versions: Iterable[NoteVersion], dest_dir: str) -> list[str]:
    dest_abs = os.path.abspath(dest_dir)
    if os.path.exists(dest_abs) and os.listdir(dest_abs):
        raise NoteStoreError(f"export target is not empty: {dest_abs}")
    planned: dict[str, NoteVersion] = {}
    for version in versions:
        path = os.path.abspath(os.path.join(dest_abs, version.relative_path()))
        if os.path.commonpath((dest_abs, path)) != dest_abs:
            raise NoteStoreError(f"note {version.name!r} would export outside {dest_abs}")
        if path in planned:
            raise NoteStoreError(
                f"notes {planned[path].name!r} and {version.name!r} export to the same file")
        planned[path] = version
    for path, version in sorted(planned.items()):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "x", encoding="utf-8", newline="") as fh:
            fh.write(version.to_markdown())
    return sorted(planned)


# ─── Writes ──────────────────────────────────────────────────────────────────

@dataclass
class _Put:
    name: str
    base_version: int
    content: _Content | None = None     # None: a supersession row only
    retire_for: str | None = None


class NoteBatch:
    """Writes of one derivation run, committed together or not at all."""

    def __init__(self, store: "NoteStore", run_id: str, author: str,
                 committed_at: str | None):
        for what, value in (("run_id", run_id), ("author", author)):
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise NoteStoreError(f"a batch needs a non-empty {what}")
        self._store = store
        self.run_id = run_id
        self.author = author
        self.committed_at = committed_at
        self._puts: dict[str, _Put] = {}
        self._decisions: list[Any] = []   # remembrancerlib.store.decisions.DecisionDraft
        self._journal: list[tuple[str, str]] = []
        self._done = False
        self.result: BatchResult | None = None
        self._expected_revision: tuple[int, int, int] | None = None

    def require_revision(self, revision: tuple[int, int, int]) -> None:
        """Also guard read dependencies, e.g. a linked note or suppression decision."""
        self._expected_revision = revision

    def _add(self, put: _Put) -> None:
        if self._done:
            raise NoteStoreError("this batch has already been committed")
        name = put.name
        if name in self._puts:
            raise NoteStoreError(f"note {name!r} is written twice in one batch")
        if isinstance(put.base_version, bool) or not isinstance(put.base_version, int) \
                or put.base_version < 0:
            raise NoteStoreError(f"base_version must be an integer >= 0 for {name!r}")
        self._puts[name] = put

    def put(self, note: Note, *, base_version: int) -> None:
        """Write ``note`` as the successor of ``base_version`` (0 = a new note)."""
        content = note_content(note)
        self._add(_Put(content.name, base_version, content))

    def supersede(self, name: str, *, by: str, base_version: int) -> None:
        """Record that version ``base_version`` (the head) of ``name`` was
        retired in favour of note ``by``.

        This writes a relation row and nothing else.  The note's content, and
        so its stored ``state``, stay as they are: a lifecycle state counts
        only with the proof bindings ``effective_state`` checks, which the
        store cannot mint.  A caller that has such proof writes the retired
        note with :meth:`put`, as ``write_note`` would.
        """
        if VALID_NAME_RE.fullmatch(str(name or "")) is None:
            raise NoteStoreError(f"note name must match [a-z0-9][a-z0-9-]*: {name!r}")
        if VALID_NAME_RE.fullmatch(str(by or "")) is None or by == name:
            raise NoteStoreError(f"supersede needs a different valid note name, got {by!r}")
        if isinstance(base_version, bool) or not isinstance(base_version, int) \
                or base_version < 1:
            raise NoteStoreError(f"supersede needs the stored version it retires, got "
                                 f"{base_version!r} for {name!r}")
        self._add(_Put(name, base_version, retire_for=by))

    def decide(self, draft: Any) -> None:
        """Record a decision (``remembrancerlib.store.decisions.DecisionDraft``) in
        this batch's transaction, bound to the version the batch leaves as the
        note's head.  See :mod:`remembrancerlib.store.decisions`."""
        from .decisions import DecisionDraft
        if self._done:
            raise NoteStoreError("this batch has already been committed")
        if not isinstance(draft, DecisionDraft):
            raise NoteStoreError("decide() takes a DecisionDraft")
        if any(d.decision_id == draft.decision_id for d in self._decisions):
            raise NoteStoreError(f"decision {draft.decision_id!r} is recorded twice in one batch")
        self._decisions.append(draft)

    def journal(self, name: str, line: str) -> None:
        """Append one exact line to a governance journal in this batch's
        transaction.  The caller has validated the line with the journal's own
        rules (``govern``, ``source_lifecycle``, ``producer_lifecycle``)."""
        if self._done:
            raise NoteStoreError("this batch has already been committed")
        if name not in JOURNALS:
            raise NoteStoreError(f"unknown governance journal {name!r}")
        if not isinstance(line, str) or not line.strip() \
                or any(ch in line for ch in ("\x00", "\n", "\r")):
            raise NoteStoreError(f"a {name} row must be one non-empty line")
        self._journal.append((name, line))

    def commit(self) -> BatchResult:
        """Commit now (the ``with`` block otherwise commits on exit).  A batch
        commits at most once; after a refused commit it stays refused."""
        if self._done:
            if self.result is None:
                raise NoteStoreError("this batch was refused; start a new one")
            return self.result
        self._done = True
        self.result = self._store._commit(self)
        return self.result


def _plan(batch: NoteBatch, tx: _Reader) -> tuple[dict[str, list[tuple]], BatchResult]:
    """Decide every write against the committed heads; raise before any insert."""
    puts = batch._puts
    names = sorted(puts)
    heads: dict[str, NoteVersion] = {}
    for start in range(0, len(names), _CHUNK):
        chunk = names[start:start + _CHUNK]
        heads.update((v.name, v) for v in _load_versions(
            tx, f"v.name IN ({_marks(len(chunk))}) AND {_HEAD}", chunk))
    for put in puts.values():
        if put.retire_for and put.retire_for not in puts:
            found = tx.rows("SELECT name FROM remembrancer_notes WHERE name = ?", [put.retire_for])
            if not found:
                raise NoteStoreError(
                    f"{put.name!r} cannot be superseded by unknown note {put.retire_for!r}")
    # action: version | stamp | retire
    plan: list[tuple[_Put, NoteVersion | None, str]] = []
    result = BatchResult()
    for name in names:
        put, head = puts[name], heads.get(name)
        content = put.content
        head_version = head.version if head else 0
        if content is None:
            if head is None:
                raise NoteStoreError(f"note {name!r} has no version {put.base_version}")
            if put.base_version != head_version:
                recorded = tx.rows(
                    "SELECT p.new_name FROM remembrancer_note_supersessions p JOIN "
                    "remembrancer_note_versions v ON v.version_id = p.version_id "
                    "WHERE v.name = ? AND v.version = ?", [name, put.base_version])
                if recorded == [(put.retire_for,)]:
                    result.unchanged.append(name)  # identical replay
                    continue
                raise NoteVersionConflictError(
                    f"note {name!r} was retired from version {put.base_version}, "
                    f"but its head is version {head_version}")
            if head.superseded_by == put.retire_for:
                result.unchanged.append(name)
            elif head.superseded_by is not None:
                raise NoteStoreError(f"version {head_version} of {name!r} is already "
                                     f"superseded by {head.superseded_by!r}")
            else:
                plan.append((put, head, "retire"))
            continue
        same = head is not None and head.content_sha256 == content.sha256
        stamp_same = head is not None and head.confidence == content.confidence
        if put.base_version != head_version:
            if same and stamp_same:
                result.unchanged.append(name)      # identical replay
                continue
            raise NoteVersionConflictError(
                f"note {name!r} was derived from version {put.base_version}, "
                f"but its head is version {head_version}")
        if same:
            # Content unchanged: only a changed score (or a removed one) is new.
            if stamp_same:
                result.unchanged.append(name)
            else:
                plan.append((put, head, "stamp"))
            continue
        plan.append((put, head, "version"))
    rows: dict[str, list[tuple]] = {table: [] for table in TABLES}
    if not plan:
        return rows, result

    def next_id(table: str, column: str) -> int:
        return int(tx.rows(f"SELECT coalesce(max({column}), 0) FROM {table}")[0][0]) + 1

    batch_id = next_id("remembrancer_note_batches", "batch_id")
    version_id = next_id("remembrancer_note_versions", "version_id")
    stamp_id = next_id("remembrancer_note_stamps", "stamp_id")
    run_id, author = batch.run_id, batch.author
    for put, head, action in plan:
        content = put.content
        if action == "retire":
            rows["remembrancer_note_supersessions"].append(
                (put.name, head.version_id, put.retire_for, batch_id))
            result.retired.append((put.name, head.version))
            continue
        if action == "version":
            number = (head.version + 1) if head else 1
            if head is None:
                rows["remembrancer_notes"].append((content.name, version_id, batch_id))
            rows["remembrancer_note_versions"].append((
                version_id, content.name, number, head.version if head else None, batch_id,
                run_id, author, content.domain, content.project, content.state,
                content.sha256, content.markdown))
            ords: dict[str, int] = {}
            for kind, ref in content.sources:
                ords[kind] = ords.get(kind, -1) + 1
                rows["remembrancer_note_sources"].append((version_id, kind, ords[kind], ref))
            target = version_id
            result.versions.append((content.name, number))
            version_id += 1
        else:
            target = head.version_id
        # A new version starts unscored; a stamp-only write may record a
        # removed score as JSON null.
        if content.confidence is not None or action == "stamp":
            rows["remembrancer_note_stamps"].append((
                stamp_id, target, "confidence", _encode_stamp(content.confidence),
                batch_id, run_id, author))
            stamp_id += 1
            result.stamps += 1
    committed_at = batch.committed_at or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")
    rows["remembrancer_note_batches"].append((batch_id, run_id, author, committed_at,
                                       len(result.versions), result.stamps))
    result.batch_id = batch_id
    return rows, result


def _plan_journal(batch: NoteBatch, tx: _Reader, rows: dict[str, list[tuple]],
                  result: BatchResult) -> None:
    """Number the batch's journal lines after the committed ones."""
    recorded_at = batch.committed_at or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")
    last = {name: int(ord_) for name, ord_ in tx.rows(
        "SELECT journal, max(ord) AS last FROM remembrancer_note_journal GROUP BY journal")}
    for name, line in batch._journal:
        last[name] = last.get(name, 0) + 1
        rows["remembrancer_note_journal"].append(
            (name, last[name], line, result.batch_id, batch.run_id, recorded_at))
        result.journal.append((name, last[name]))


class NoteStore:
    """Base class.  Backends implement the two transaction context managers."""

    backend = "abstract"

    # ── backend hooks ───────────────────────────────────────────────────────
    @contextmanager
    def _read_txn(self) -> Iterator[_Reader]:
        raise NotImplementedError
        yield  # pragma: no cover

    @contextmanager
    def _write_txn(self) -> Iterator[Any]:
        """Yield a reader with ``insert(table, rows)``; commit on clean exit."""
        raise NotImplementedError
        yield  # pragma: no cover

    #: Called with the open transaction after a batch's rows are inserted and
    #: before COMMIT.  Tests use it to interrupt a batch; it stays None in
    #: normal operation.
    _before_commit = None

    # ── public API ──────────────────────────────────────────────────────────
    @contextmanager
    def snapshot(self) -> Iterator[NoteSnapshot]:
        with self._read_txn() as reader:
            yield NoteSnapshot(reader)

    @contextmanager
    def locked_suppressions(self) -> Iterator[set[str]]:
        """Serialize a direct file producer with concurrent decision commits.

        Acquire the workspace suppression lock first. Keep this section short:
        it holds the same database lock as a note batch through the file write.
        """
        from .decisions import decisions, fold

        with self._write_txn() as tx:
            rows = decisions(NoteSnapshot(tx), kind="suppression")
            yield set(fold(rows).suppressed)

    @contextmanager
    def batch(self, *, run_id: str, author: str,
              committed_at: str | None = None) -> Iterator[NoteBatch]:
        batch = NoteBatch(self, run_id, author, committed_at)
        yield batch
        if not batch._done:
            batch.commit()

    def _commit(self, batch: NoteBatch) -> BatchResult:
        if not (batch._puts or batch._decisions or batch._journal
                or batch._expected_revision is not None):
            return BatchResult()
        with self._write_txn() as tx:
            if (
                batch._expected_revision is not None
                and NoteSnapshot(tx).revision() != batch._expected_revision
            ):
                raise NoteVersionConflictError(
                    "the note store changed during derivation"
                )
            rows, result = _plan(batch, tx)
            if batch._decisions:
                from .decisions import plan_decisions
                plan_decisions(batch, tx, rows, result)
            if batch._journal:
                _plan_journal(batch, tx, rows, result)
            if not any(rows.values()):
                return result
            for table in TABLES:
                if rows[table]:
                    tx.insert(table, rows[table])
            if self._before_commit is not None:
                self._before_commit(tx)
        return result

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _normalization(note: Note) -> tuple[bool, list[str]]:
    """Whether the file differs from the reader's rendering, and which of its
    frontmatter keys that rendering drops."""
    with open(note.path, encoding="utf-8", newline="") as fh:
        raw = fh.read()
    rendered = note.to_markdown()
    if raw == rendered:
        return False, []
    try:
        kept = set(parse_frontmatter(rendered)[0])
        dropped = sorted(set(parse_frontmatter(raw)[0]) - kept)
    except Exception:  # noqa: BLE001 - the reader already parsed it; report the diff only
        dropped = []
    return True, dropped


SUPPRESSED_MODES = ("skip", "include", "refuse")


def suppressed_note_files(context_dir: str) -> list[Note]:
    """The note files ``load_notes`` skips because ``state/suppressed.json``
    tombstones their name or slug.  Parsed the same way; never served."""
    repo_root = os.path.dirname(os.path.abspath(context_dir))
    suppressed = load_suppressed(repo_root)
    if not suppressed:
        return []
    slugs = _suppressed_slugs(suppressed)
    found: list[Note] = []
    for dirpath, _dirs, files in os.walk(context_dir):
        for fn in sorted(files):
            if not fn.endswith(".md") or fn in ("INDEX.md", "index.md"):
                continue
            path = os.path.join(dirpath, fn)
            with open(path, encoding="utf-8") as fh:
                fm, body = parse_frontmatter(fh.read())
            if not fm:
                continue
            note = Note.from_frontmatter(fm, body, path)
            if _is_suppressed(note.name, suppressed, slugs):
                found.append(note)
    return found


def import_markdown(store: NoteStore, context_dir: str, *, run_id: str, author: str,
                    committed_at: str | None = None,
                    allow_normalize: bool = False,
                    suppressed: str = "skip") -> BatchResult:
    """Load a Markdown corpus with the file-backed reader and store it as one batch.

    What is stored is the reader's canonical rendering (``Note.to_markdown()``),
    not the file's bytes.  A file that differs from it (keys out of order,
    another spacing, frontmatter keys the Note model does not know) is
    refused, naming the notes and any dropped keys, unless
    ``allow_normalize=True``; then it is stored normalized and listed in
    ``BatchResult.normalized``.

    Tombstoned notes (``state/suppressed.json``) are not served on the files
    but their files stay on disk, so a restore brings them back.
    ``suppressed`` says what happens to them: ``"skip"`` leaves them out
    (listed in ``BatchResult.suppressed_skipped``), ``"include"`` stores them
    like any other note, where every reader of the store still hides them by
    the same tombstones, and ``"refuse"`` raises
    when there is any, so a cutover cannot drop them without saying so.

    A note already stored with the same content is unchanged; a changed note
    becomes a new version of its current head.
    """
    if suppressed not in SUPPRESSED_MODES:
        raise ValueError(f"suppressed must be one of {SUPPRESSED_MODES}, got {suppressed!r}")
    tombstoned = suppressed_note_files(context_dir)
    if tombstoned and suppressed == "refuse":
        names = sorted(n.name for n in tombstoned)
        raise NoteStoreError(
            f"{len(names)} tombstoned note file(s) would be left out of the store: "
            f"{'; '.join(names[:20])}{f'; and {len(names) - 20} more' if len(names) > 20 else ''}."
            "  Store them hidden behind their tombstones (suppressed='include') or "
            "leave them out (suppressed='skip')")
    loaded = load_notes(context_dir)
    if suppressed == "include":
        loaded = loaded + tombstoned
    notes = index_notes_by_name(loaded, operation="note import")
    normalized: dict[str, list[str]] = {}
    for name in sorted(notes):
        differs, dropped = _normalization(notes[name])
        if differs:
            normalized[name] = dropped
    if normalized and not allow_normalize:
        shown = [f"{name} (drops {', '.join(keys)})" if keys else name
                 for name, keys in list(normalized.items())[:20]]
        more = len(normalized) - len(shown)
        raise NoteStoreError(
            f"{len(normalized)} note file(s) differ from the reader's canonical form and "
            f"would be stored normalized: {'; '.join(shown)}"
            + (f"; and {more} more" if more else "")
            + ".  Pass allow_normalize=True to store them normalized.")
    with store.snapshot() as snap:
        heads = {v.name: v.version for v in snap.heads()}
    with store.batch(run_id=run_id, author=author, committed_at=committed_at) as batch:
        for name in sorted(notes):
            batch.put(notes[name], base_version=heads.get(name, 0))
    result = batch.result or BatchResult()
    result.normalized = sorted(normalized)
    names = sorted(n.name for n in tombstoned)
    if suppressed == "include":
        result.suppressed = names
    else:
        result.suppressed_skipped = names
    return result


# ─── Dump / restore ──────────────────────────────────────────────────────────

def manifest_path(dump_path: str) -> str:
    return dump_path + ".manifest.json"


def write_dump(tables: dict[str, list[tuple]], path: str) -> dict:
    path = os.path.abspath(path)
    lines = [json.dumps({"format": DUMP_FORMAT, "version": DUMP_VERSION,
                         "schema_version": SCHEMA_VERSION})]
    for table in TABLES:
        for row in canonical_rows(table, tables[table]):
            lines.append(json.dumps([table, list(row)], ensure_ascii=False,
                                    separators=(",", ":")))
    data = ("\n".join(lines) + "\n").encode("utf-8")
    with open(path, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    info = {"format": DUMP_FORMAT, "version": DUMP_VERSION, "schema_version": SCHEMA_VERSION,
            "digest": rows_digest(tables), "file_sha256": hashlib.sha256(data).hexdigest(),
            "counts": {table: len(tables[table]) for table in TABLES}}
    with open(manifest_path(path), "x", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return info


def read_dump(path: str) -> tuple[dict, dict[str, list[tuple]]]:
    """Read a dump and check it against its manifest before anything is loaded."""
    try:
        with open(manifest_path(path), encoding="utf-8") as fh:
            manifest = json.load(fh)
        with open(path, "rb") as fh:
            data = fh.read()
    except (OSError, ValueError) as exc:
        raise NoteStoreError(f"note dump or its manifest is unreadable: {path}") from exc
    if (not isinstance(manifest, dict) or manifest.get("format") != DUMP_FORMAT
            or manifest.get("version") != DUMP_VERSION):
        raise NoteStoreError("unsupported note dump format")
    if hashlib.sha256(data).hexdigest() != manifest.get("file_sha256"):
        raise NoteStoreError("note dump does not match its manifest (file hash)")
    lines = data.decode("utf-8").split("\n")
    header = json.loads(lines[0])
    if header.get("format") != DUMP_FORMAT \
            or header.get("schema_version") not in DUMP_SCHEMA_VERSIONS:
        raise NoteStoreError("unsupported note dump header")
    tables: dict[str, list[tuple]] = {table: [] for table in TABLES}
    for line in lines[1:]:
        if not line:
            continue
        table, row = json.loads(line)
        if table not in TABLES or len(row) != len(TABLES[table]):
            raise NoteStoreError(f"note dump has an invalid row for {table!r}")
        tables[table].append(tuple(row))
    if rows_digest(tables) != manifest.get("digest"):
        raise NoteStoreError("note dump does not match its manifest (row digest)")
    return manifest, tables


def restore_dump(dump_path: str, store: NoteStore) -> dict:
    """Load a verified dump into an EMPTY store in one transaction.

    The restored rows are read back and digested inside that transaction; a
    mismatch rolls everything back.
    """
    manifest, tables = read_dump(dump_path)
    with store._write_txn() as tx:
        occupied = [t for t in APPEND_ONLY_TABLES
                    if tx.rows(f"SELECT count(*) FROM {t}")[0][0]]
        if occupied:
            raise NoteStoreError(f"restore target is not empty: {', '.join(occupied)}")
        for table in TABLES:
            if tables[table]:
                tx.insert(table, tables[table])
        restored = rows_digest({table: table_rows(tx, table) for table in TABLES})
        if restored != manifest["digest"]:
            raise NoteStoreError("restored note store does not match its dump manifest")
    return {"digest": restored, "counts": manifest["counts"], "backend": store.backend}


# ─── Factory ─────────────────────────────────────────────────────────────────

def note_store_target(spec: Any) -> tuple[str, Any]:
    """Resolve a spec without opening anything: ("files"|"sqlite"|"postgres", target)."""
    if spec in (None, "", "files", "file"):
        return "files", None
    if isinstance(spec, str):
        backend, sep, rest = spec.partition(":")
        if not sep:
            raise ValueError(f"note store spec needs <backend>:<target>: {spec!r}")
        spec = {"backend": backend, "target": rest}
    if not isinstance(spec, dict):
        raise ValueError(f"unsupported note store spec: {spec!r}")
    backend = str(spec.get("backend") or "").lower()
    if backend in ("files", "file"):
        return "files", None
    if backend == "sqlite":
        path = spec.get("path") or spec.get("target")
        if not path:
            raise ValueError("sqlite note store needs a path")
        return "sqlite", path
    if backend in ("postgres", "postgresql", "pg"):
        dsn = spec.get("dsn") or spec.get("target")
        if not dsn:
            raise ValueError("postgres note store needs a libpq conninfo")
        return "postgres", dsn
    raise ValueError(f"unknown note store backend {backend!r}")


# ─── Store mode ──────────────────────────────────────────────────────────────

class StoreModeRefusal(NoteStoreError):
    """A reader with no note-store path refused to serve the ``context/`` files
    while a note store is configured."""


def note_store_mode(cfg: dict) -> bool:
    """True when ``config.json`` opts the root into the note store.

    That is ``retrieval.note_store`` naming a SQLite or PostgreSQL store, or
    ``retrieval.decisions`` set to anything but ``"files"`` (decisions kept in
    a store must never be served from ``state/``).  A malformed spec counts as
    store mode: a misconfigured store must fail, never fall back to files.
    """
    retrieval = cfg.get("retrieval") if isinstance(cfg, dict) else None
    if not isinstance(retrieval, dict):
        return False
    if retrieval.get("decisions") not in (None, "files"):
        return True
    try:
        return note_store_target(retrieval.get("note_store"))[0] != "files"
    except ValueError:
        return True


def refuse_file_reader(cfg: dict, reader: str) -> None:
    """Raise :class:`StoreModeRefusal` when ``cfg`` is in store mode.

    Called by each reader that still reads the ``context/`` files and has no
    note-store path: it refuses, so a note the store suppressed, replaced or
    never held is never served from the files without anyone knowing.
    """
    if note_store_mode(cfg):
        raise StoreModeRefusal(
            f"{reader} is unavailable: config.json sets retrieval.note_store or "
            f"retrieval.decisions, and {reader} cannot read the note store yet. "
            "It refuses instead of reading the context/ files.")


def writes_to_store(cfg: dict, writer: str) -> bool:
    """Where a writer with a store path must write: False, the files; True, the store.

    A person's change is one transaction only when the decisions are in the
    store with the notes.  With ``retrieval.note_store`` alone the writer
    refuses, as :func:`refuse_file_reader` does.
    """
    if not note_store_mode(cfg):
        return False
    retrieval = cfg["retrieval"]
    if retrieval.get("decisions") in (None, "files"):
        raise StoreModeRefusal(
            f"{writer} is unavailable: config.json sets retrieval.note_store but not "
            'retrieval.decisions: "store", and a decision must be written with the note it '
            "is about.")
    try:
        usable = (retrieval["decisions"] == "store"
                  and note_store_target(retrieval.get("note_store"))[0] != "files")
    except ValueError:
        usable = False
    if not usable:
        raise NoteStoreError(f"{writer}: the configured note store is unusable")
    return True


def open_note_store(spec: Any) -> NoteStore | None:
    """Open an opt-in note store.  ``None``/``"files"`` returns None: keep the
    file-backed ``context/`` tree, which stays the default."""
    if isinstance(spec, NoteStore):
        return spec
    backend, target = note_store_target(spec)
    if backend == "files":
        return None
    options = spec if isinstance(spec, dict) else {}
    if backend == "sqlite":
        from .notes_sqlite import SQLiteNoteStore
        return SQLiteNoteStore(target, **{k: options[k] for k in _SQLITE_OPTIONS if k in options})
    from .notes_postgres import PostgresNoteStore
    return PostgresNoteStore(target, **{k: options[k] for k in _POSTGRES_OPTIONS if k in options})


#: Keys of a dict spec passed on to the backend's constructor.
_SQLITE_OPTIONS = ("busy_timeout_s",)
_POSTGRES_OPTIONS = ("bin_dir", "lock_timeout_s", "statement_timeout_s", "idle_timeout_s")
