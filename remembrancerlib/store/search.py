"""Full-text search over the note-version store.  OPT-IN.

The note-version store (:mod:`remembrancerlib.store.notes`) keeps every version of
every note.  This module adds a DERIVED search index next to it, in the same
database, and the queries that serve a caller's results from it:

* SQLite: FTS5 tables (external content) over the head text and the index keys.
* PostgreSQL: ``tsvector`` columns with GIN indexes over the same.

==========================  ==============================================
table                       columns (primary key first)
==========================  ==============================================
remembrancer_note_search_meta      key, value   -- index_version, tokenizer, keys_batch
remembrancer_note_search           version_id, name, is_public, head_tokens, head_len,
                            body_tokens       (+ PostgreSQL: head_doc tsvector)
remembrancer_note_search_acl       (version_id, label)     -- the version's acl
remembrancer_note_search_links     (version_id, target)    -- its supersedes links
remembrancer_note_search_keys      version_id, key_tokens, key_len
                                              (+ PostgreSQL: key_doc tsvector)
remembrancer_note_fts              SQLite only: FTS5 over remembrancer_note_search.head_tokens
remembrancer_note_keys_fts         SQLite only: FTS5 over remembrancer_note_search_keys.key_tokens
==========================  ==============================================

What is searched is retrieval's stage-one document (``retrieve.query.
_ranking_text``): a note's name, description and tags, plus its index keys,
the most distinctive body terms by TF-IDF over the corpus
(``remembrancerlib.note.compute_index_keys``).  The body is kept as tokens for the
caller's second-stage re-rank.

Rules the code enforces:

* One row per stored version in ``remembrancer_note_search``, written by
  :func:`refresh_search_index` inside the store's writer lock.  Versions never
  change, so such a row never goes stale.  Index keys depend on the whole
  corpus, so they are recomputed for every head whenever a batch has
  committed since the last refresh.  A version without a row, or keys older
  than the last batch, make every search refuse (:class:`SearchIndexError`)
  instead of answering from a partial or stale index.
* Documents are TOKENS, not text.  The caller's tokenizer (retrieval's
  ``retrieve.bm25.tokenize``) runs at index time and again on the query, and
  the database matches those tokens exactly: FTS5 with a tokenizer that keeps
  ``_`` inside a token and leaves diacritics alone; PostgreSQL with
  ``array_to_tsvector`` and quoted lexemes, which skip the text parser.  The
  tokenizer's id is recorded; a different id refuses until the index is
  rebuilt.
* Every query that returns rows or counts is restricted IN SQL to the head
  version of each note, to versions the caller's ACL labels may read, and to
  names outside the caller's suppression list.  An older version, a forbidden
  version or a suppressed note never leaves the database, so no snippet or
  citation can be built from it.  ACL semantics are those of
  ``retrieve.query.visible``: ``acl: []`` is public, otherwise any shared label.
* Ranking statistics (document counts, lengths, term document frequencies)
  are counted over that same visible set, so a caller's scores do not depend on
  notes the caller cannot read.  (FTS5's own ``bm25()`` counts every row; it
  is not used.)  Index keys, like the file-backed index's, are chosen over the
  whole corpus.

Like the store itself this module is a storage layer: lifecycle, trust,
verification and entity gates stay in ``retrieve/store_search.py``.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

from ..note import compute_index_keys
from .notes import (_CHUNK, _HEAD, NoteSnapshot, NoteStore, NoteStoreError, NoteVersion,
                    _load_versions, _marks, _parse)

INDEX_VERSION = 1
#: Longest token the index keeps.  PostgreSQL refuses lexemes over 2047 bytes;
#: the same cut applies to both backends and to the query.
MAX_TOKEN_CHARS = 200
#: Body characters kept, the same cap retrieval's body re-rank reads.
BODY_CHARS = 4000
#: Query tokens used; the rest are dropped.
MAX_QUERY_TOKENS = 64

SEARCH_TABLES = ("remembrancer_note_search_meta", "remembrancer_note_search", "remembrancer_note_search_acl",
                 "remembrancer_note_search_links", "remembrancer_note_search_keys")
_FTS_TABLES = ("remembrancer_note_keys_fts", "remembrancer_note_fts")

_SHARED_DDL = """
CREATE TABLE remembrancer_note_search_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);
CREATE TABLE remembrancer_note_search_acl (
    version_id bigint NOT NULL REFERENCES remembrancer_note_versions (version_id),
    label      text NOT NULL,
    PRIMARY KEY (version_id, label)
);
CREATE INDEX remembrancer_note_search_acl_label ON remembrancer_note_search_acl (label, version_id);
CREATE TABLE remembrancer_note_search_links (
    version_id bigint NOT NULL REFERENCES remembrancer_note_versions (version_id),
    target     text NOT NULL,
    PRIMARY KEY (version_id, target)
)"""

_SQLITE_DDL = """
CREATE TABLE remembrancer_note_search (
    version_id  bigint PRIMARY KEY REFERENCES remembrancer_note_versions (version_id),
    name        text NOT NULL,
    is_public   integer NOT NULL CHECK (is_public IN (0, 1)),
    head_tokens text NOT NULL,
    head_len    integer NOT NULL,
    body_tokens text NOT NULL
);
CREATE TABLE remembrancer_note_search_keys (
    version_id bigint PRIMARY KEY REFERENCES remembrancer_note_versions (version_id),
    key_tokens text NOT NULL,
    key_len    integer NOT NULL
);
CREATE VIRTUAL TABLE remembrancer_note_fts USING fts5(
    head_tokens, content='remembrancer_note_search', content_rowid='version_id',
    tokenize="unicode61 remove_diacritics 0 tokenchars '_'"
);
CREATE VIRTUAL TABLE remembrancer_note_keys_fts USING fts5(
    key_tokens, content='remembrancer_note_search_keys', content_rowid='version_id',
    tokenize="unicode61 remove_diacritics 0 tokenchars '_'"
)"""

_TSVECTOR = "array_to_tsvector(array_remove(string_to_array({col}, ' '), ''))"
_POSTGRES_DDL = f"""
CREATE TABLE remembrancer_note_search (
    version_id  bigint PRIMARY KEY REFERENCES remembrancer_note_versions (version_id),
    name        text NOT NULL,
    is_public   integer NOT NULL CHECK (is_public IN (0, 1)),
    head_tokens text NOT NULL,
    head_len    integer NOT NULL,
    body_tokens text NOT NULL,
    head_doc    tsvector GENERATED ALWAYS AS ({_TSVECTOR.format(col='head_tokens')}) STORED
);
CREATE INDEX remembrancer_note_search_head_doc ON remembrancer_note_search USING gin (head_doc);
CREATE TABLE remembrancer_note_search_keys (
    version_id bigint PRIMARY KEY REFERENCES remembrancer_note_versions (version_id),
    key_tokens text NOT NULL,
    key_len    integer NOT NULL,
    key_doc    tsvector GENERATED ALWAYS AS ({_TSVECTOR.format(col='key_tokens')}) STORED
);
CREATE INDEX remembrancer_note_search_key_doc ON remembrancer_note_search_keys USING gin (key_doc)"""

_COLUMNS = {
    "remembrancer_note_search": ("version_id", "name", "is_public", "head_tokens", "head_len",
                          "body_tokens"),
    "remembrancer_note_search_acl": ("version_id", "label"),
    "remembrancer_note_search_links": ("version_id", "target"),
    "remembrancer_note_search_keys": ("version_id", "key_tokens", "key_len"),
    "remembrancer_note_search_meta": ("key", "value"),
}


class SearchIndexError(NoteStoreError):
    """The search index is missing, behind the store, or built by another tokenizer."""


# ─── Documents ───────────────────────────────────────────────────────────────

def note_acl(note: Any) -> list[str]:
    """The note's ACL labels exactly as ``retrieve.query.visible`` reads them."""
    acl = note.acl
    if isinstance(acl, str):
        acl = [acl]
    return list(acl or [])


def head_text(note: Any) -> str:
    """Name, description and tags: ``retrieve.query._ranking_text`` without keys."""
    tags = note.tags or []
    if isinstance(tags, str):
        tags = [tags]
    tags_text = " ".join(str(t) for t in tags if t)
    return f"{note.name or ''} {note.description or ''} {tags_text}".strip()


def body_text(note: Any) -> str:
    return str(note.body or "")[:BODY_CHARS]


def _tokens(tokenize: Callable[[str], list[str]], text: str) -> list[str]:
    return [t for t in tokenize(text) if t and len(t) <= MAX_TOKEN_CHARS and " " not in t]


def query_tokens(tokenize: Callable[[str], list[str]], query: str) -> list[str]:
    """The query as index tokens, duplicates kept (BM25 counts them)."""
    return _tokens(tokenize, query)[:MAX_QUERY_TOKENS]


# ─── Backend dialect ─────────────────────────────────────────────────────────

def _backend(store_or_search: Any) -> str:
    backend = getattr(store_or_search, "backend", None)
    if backend not in ("sqlite", "postgres"):
        raise NoteStoreError(f"full-text search needs a sqlite or postgres store, got {backend!r}")
    return backend


def _json_values(backend: str) -> str:
    """A subquery yielding the strings of one bound JSON array argument."""
    if backend == "sqlite":
        return "SELECT value FROM json_each(?)"
    return "SELECT jsonb_array_elements_text(CAST(? AS jsonb))"


def _json_arg(values: Iterable[str]) -> str:
    return json.dumps(sorted(set(values)), ensure_ascii=False, separators=(",", ":"))


def _match(backend: str, tokens: list[str]) -> tuple[str, list[Any]]:
    """SQL condition: the version's head text or index keys hold any token."""
    distinct = sorted(set(tokens))
    if backend == "sqlite":
        expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in distinct)
        return ("(s.version_id IN (SELECT rowid FROM remembrancer_note_fts WHERE remembrancer_note_fts "
                "MATCH ?) OR s.version_id IN (SELECT rowid FROM remembrancer_note_keys_fts "
                "WHERE remembrancer_note_keys_fts MATCH ?))", [expr, expr])
    for t in distinct:
        if "'" in t or "\\" in t:
            raise NoteStoreError("query token cannot be quoted as a lexeme")
    tsquery = " | ".join("'" + t + "'" for t in distinct)
    return ("(s.head_doc @@ CAST(? AS tsquery) OR EXISTS (SELECT 1 FROM "
            "remembrancer_note_search_keys kk WHERE kk.version_id = s.version_id "
            "AND kk.key_doc @@ CAST(? AS tsquery)))", [tsquery, tsquery])


def _visible(backend: str, labels: Iterable[str] | None,
             excluded: Iterable[str]) -> tuple[str, list[Any]]:
    """FROM/WHERE for the caller's readable head versions.

    ``labels`` None is full access; an empty collection reads public notes only.
    """
    sql = ("FROM remembrancer_note_search s JOIN remembrancer_note_versions v "
           "ON v.version_id = s.version_id "
           "LEFT JOIN remembrancer_note_search_keys k ON k.version_id = s.version_id "
           f"WHERE {_HEAD}")
    args: list[Any] = []
    if labels is not None:
        labels = sorted(set(labels))
        if labels:
            sql += (" AND (s.is_public = 1 OR EXISTS (SELECT 1 FROM remembrancer_note_search_acl a "
                    "WHERE a.version_id = s.version_id AND a.label IN "
                    f"({_json_values(backend)})))")
            args.append(_json_arg(labels))
        else:
            sql += " AND s.is_public = 1"
    excluded = sorted(set(excluded))
    if excluded:
        sql += f" AND s.name NOT IN ({_json_values(backend)})"
        args.append(_json_arg(excluded))
    return sql, args


# ─── Index maintenance ───────────────────────────────────────────────────────

def _execute(backend: str, tx: Any, sql: str, args: list[Any] | tuple = ()) -> None:
    if backend == "sqlite":
        with tx._lock:
            tx._conn.execute(sql, list(args))
    else:
        from .notes_postgres import _bind
        tx._query(_bind(sql, args))


def _insert(backend: str, tx: Any, table: str, rows: list[tuple]) -> None:
    if not rows:
        return
    columns = _COLUMNS[table]
    if backend == "sqlite":
        with tx._lock:
            tx._conn.executemany(f"INSERT INTO {table} ({', '.join(columns)}) "
                                 f"VALUES ({', '.join('?' * len(columns))})", rows)
        return
    from .notes_postgres import _copy_value
    data = ["\t".join(_copy_value(v) for v in row) for row in rows]
    tx._query("\n".join([f"COPY {table} ({', '.join(columns)}) FROM STDIN;",
                         *data, r"\.", "SELECT 1"]))


def _ddl(backend: str) -> list[str]:
    own = _SQLITE_DDL if backend == "sqlite" else _POSTGRES_DDL
    # The content tables come before the FTS5 tables that name them.
    statements = (_SHARED_DDL + ";\n" + own).split(";\n")
    return [s for s in statements if s.strip()]


def _drop(backend: str, tx: Any) -> None:
    tables = (_FTS_TABLES if backend == "sqlite" else ()) + tuple(reversed(SEARCH_TABLES))
    for table in tables:
        _execute(backend, tx, f"DROP TABLE IF EXISTS {table}")


def _tables_exist(backend: str, reader: Any) -> bool:
    if backend == "sqlite":
        found = reader.rows("SELECT name FROM sqlite_master WHERE type = 'table' "
                            "AND name = 'remembrancer_note_search_meta'")
    else:
        found = reader.rows("SELECT 1 AS present WHERE to_regclass("
                            "'remembrancer_note_search_meta') IS NOT NULL")
    return bool(found)


def _meta(reader: Any) -> dict[str, str]:
    return dict(reader.rows("SELECT key, value FROM remembrancer_note_search_meta"))


def _last_batch(reader: Any) -> str:
    return str(int(reader.rows(
        "SELECT coalesce(max(batch_id), 0) FROM remembrancer_note_batches")[0][0]))


@dataclass
class RefreshResult:
    indexed: int = 0       # versions given a search row
    keyed: int = 0         # heads whose index keys were recomputed
    rebuilt: bool = False
    total: int = 0


def _index_rows(version_id: int, name: str, markdown: str,
                tokenize: Callable[[str], list[str]]) -> dict[str, list[tuple]]:
    note = _parse(markdown)
    head = _tokens(tokenize, head_text(note))
    acl = note_acl(note)
    links = sorted({target for relation, target in (note.typed_links or [])
                    if relation == "supersedes" and target})
    return {
        "remembrancer_note_search": [(version_id, name, 0 if acl else 1, " ".join(head), len(head),
                               " ".join(_tokens(tokenize, body_text(note))))],
        "remembrancer_note_search_acl": [(version_id, label) for label in sorted(set(acl))],
        "remembrancer_note_search_links": [(version_id, target) for target in links],
    }


def _recompute_keys(backend: str, tx: Any, tokenize: Callable[[str], list[str]],
                    excluded: set[str]) -> int:
    """Index keys for every head, chosen as ``regen_index`` chooses them.

    ``compute_index_keys`` returns keys by ``note.path``.  Each head gets its
    version id as that key, never its file path: the store keeps names unique,
    not slugs, so two names may share a file path (``foo-bar`` and
    ``foo--bar``, or names that agree in their first 80 characters) and one
    would be handed the other's body terms."""
    heads = []
    for version in _load_versions(tx, _HEAD, []):
        if version.name in excluded:
            continue
        note = version.note()
        note.path = str(version.version_id)
        heads.append((version, note))
    keys = compute_index_keys([note for _, note in heads])
    rows = []
    for version, note in heads:
        tokens = _tokens(tokenize, " ".join(keys.get(str(version.version_id), [])))
        rows.append((version.version_id, " ".join(tokens), len(tokens)))
    _execute(backend, tx, "DELETE FROM remembrancer_note_search_keys")
    _insert(backend, tx, "remembrancer_note_search_keys", rows)
    if backend == "sqlite":
        _execute(backend, tx, "INSERT INTO remembrancer_note_keys_fts (remembrancer_note_keys_fts) "
                              "VALUES ('rebuild')")
    return len(rows)


def refresh_search_index(store: NoteStore, *, tokenize: Callable[[str], list[str]],
                         tokenizer_id: str, excluded: Iterable[str] = (),
                         rebuild: bool = False) -> RefreshResult:
    """Bring the search index up to the store's last committed batch.

    Indexes every version without a row, then (when a batch committed since
    the last refresh) recomputes every head's index keys.  ``excluded`` names
    (the corpus's suppressed notes) take no part in choosing keys, as
    ``load_notes`` skips them for ``regen_index``.  Runs in the store's write
    transaction, so it serializes with batches.  A different ``tokenizer_id``
    (or ``rebuild=True``) drops the derived tables and indexes everything
    again.  Idempotent: a second call with nothing new writes nothing.
    """
    backend = _backend(store)
    if not tokenizer_id or "\x00" in tokenizer_id or "\\" in tokenizer_id:
        raise NoteStoreError("tokenizer_id must be a plain non-empty string")
    excluded = set(excluded)
    result = RefreshResult()
    with store._write_txn() as tx:
        meta = _meta(tx) if _tables_exist(backend, tx) else None
        if meta is None or rebuild or {k: meta.get(k) for k in ("index_version", "tokenizer")} \
                != {"index_version": str(INDEX_VERSION), "tokenizer": tokenizer_id}:
            if meta is not None:
                _drop(backend, tx)
            for statement in _ddl(backend):
                _execute(backend, tx, statement)
            _insert(backend, tx, "remembrancer_note_search_meta",
                    [("index_version", str(INDEX_VERSION)), ("tokenizer", tokenizer_id)])
            meta = {}
            result.rebuilt = True
        missing = sorted(row[0] for row in tx.rows(
            "SELECT v.version_id FROM remembrancer_note_versions v WHERE NOT EXISTS "
            "(SELECT 1 FROM remembrancer_note_search s WHERE s.version_id = v.version_id)"))
        for start in range(0, len(missing), _CHUNK):
            chunk = missing[start:start + _CHUNK]
            rows: dict[str, list[tuple]] = {
                t: [] for t in ("remembrancer_note_search", "remembrancer_note_search_acl",
                                "remembrancer_note_search_links")}
            for version_id, name, markdown in tx.rows(
                    "SELECT v.version_id, v.name, v.markdown FROM remembrancer_note_versions v "
                    f"WHERE v.version_id IN ({_marks(len(chunk))})", chunk):
                for table, new in _index_rows(version_id, name, markdown, tokenize).items():
                    rows[table].extend(new)
            for table, new in rows.items():
                _insert(backend, tx, table, new)
            if backend == "sqlite":
                _execute(backend, tx,
                         "INSERT INTO remembrancer_note_fts (rowid, head_tokens) "
                         "SELECT version_id, head_tokens FROM remembrancer_note_search "
                         f"WHERE version_id IN ({_marks(len(chunk))})", chunk)
            result.indexed += len(rows["remembrancer_note_search"])
        last = _last_batch(tx)
        scope = _json_arg(excluded)
        if result.indexed or meta.get("keys_batch") != last or meta.get("keys_scope") != scope:
            result.keyed = _recompute_keys(backend, tx, tokenize, excluded)
            _execute(backend, tx, "DELETE FROM remembrancer_note_search_meta "
                                  "WHERE key IN ('keys_batch', 'keys_scope')")
            _insert(backend, tx, "remembrancer_note_search_meta",
                    [("keys_batch", last), ("keys_scope", scope)])
        result.total = int(tx.rows("SELECT count(*) FROM remembrancer_note_search")[0][0])
    return result


# ─── Reads ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Candidate:
    """A readable head version that matched, with its stage-one tokens."""

    version_id: int
    name: str
    version: int
    tokens: tuple[str, ...]      # head tokens + index-key tokens


@dataclass(frozen=True)
class Matches:
    """Candidates plus the ranking statistics of the caller's visible set."""

    candidates: list[Candidate]
    visible: int                 # readable head versions
    length_total: int            # sum of their stage-one document lengths
    df: dict[str, int]           # token -> readable heads whose document holds it
    truncated: bool              # more matches than ``limit`` (never, without one)


class NoteSearch:
    """Search reads inside ONE store snapshot (see :func:`search_snapshot`)."""

    def __init__(self, snapshot: NoteSnapshot, backend: str):
        self.snapshot = snapshot
        self.backend = backend
        self._reader = snapshot._reader

    def check(self, tokenizer_id: str) -> None:
        """Refuse unless the index exists, uses ``tokenizer_id`` and is current:
        every stored version has a row and the keys follow the last batch.

        A suppression made after the last refresh does not refuse: queries
        exclude suppressed names themselves, and only the choice of other
        notes' keys still counts the suppressed note until the next refresh
        (as a file-backed index regenerated before the suppression does)."""
        reader = self._reader
        if not _tables_exist(self.backend, reader):
            raise SearchIndexError("the note store has no search index; "
                                   "run refresh_search_index")
        meta = _meta(reader)
        built = {k: meta.get(k) for k in ("index_version", "tokenizer")}
        if built != {"index_version": str(INDEX_VERSION), "tokenizer": tokenizer_id}:
            raise SearchIndexError(f"search index was built with {built!r}, not "
                                   f"tokenizer {tokenizer_id!r}; rebuild it")
        behind = int(reader.rows(
            "SELECT count(*) FROM remembrancer_note_versions v WHERE NOT EXISTS "
            "(SELECT 1 FROM remembrancer_note_search s WHERE s.version_id = v.version_id)")[0][0])
        if behind:
            raise SearchIndexError(f"search index is behind the store by {behind} "
                                   "version(s); run refresh_search_index")
        if meta.get("keys_batch") != _last_batch(reader):
            raise SearchIndexError("search index keys are behind the store's last batch; "
                                   "run refresh_search_index")

    def match(self, tokens: list[str], *, labels: Iterable[str] | None,
              excluded: Iterable[str] = (), limit: int | None = None) -> Matches:
        """Readable head versions whose stage-one document holds any of
        ``tokens``, with the BM25 statistics of the caller's visible set.

        Without ``limit`` every match is returned, so the caller can score
        them all before it cuts (a cut here would keep the newest matches,
        not the best).  With ``limit``: the newest ``limit`` matches."""
        distinct = sorted(set(tokens))
        if not distinct:
            return Matches([], 0, 0, {}, False)
        visible_sql, visible_args = _visible(self.backend, labels, excluded)
        parts = ["SELECT 'n' AS kind, '' AS t, count(*) AS c, "
                 "coalesce(sum(s.head_len + coalesce(k.key_len, 0)), 0) AS l "
                 f"{visible_sql}"]
        args = list(visible_args)
        for token in distinct:
            cond, cond_args = _match(self.backend, [token])
            parts.append(f"SELECT 'd' AS kind, ? AS t, count(*) AS c, 0 AS l "
                         f"{visible_sql} AND {cond}")
            args += [token, *visible_args, *cond_args]
        visible = length_total = 0
        df: dict[str, int] = {}
        for key, token, count, length in self._reader.rows(" UNION ALL ".join(parts), args):
            if key == "n":
                visible, length_total = int(count), int(length)
            else:
                df[token] = int(count)
        cond, cond_args = _match(self.backend, distinct)
        sql = ("SELECT s.version_id, s.name, v.version, s.head_tokens, "
               f"coalesce(k.key_tokens, '') {visible_sql} AND {cond} "
               "ORDER BY s.version_id DESC")
        args = [*visible_args, *cond_args]
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit) + 1)
        rows = self._reader.rows(sql, args)
        kept = rows if limit is None else rows[:limit]
        candidates = [Candidate(int(vid), name, int(version),
                                tuple(head.split()) + tuple(keys.split()))
                      for vid, name, version, head, keys in kept]
        return Matches(candidates, visible, length_total, df, len(rows) > len(kept))

    def body_tokens(self, version_ids: Iterable[int]) -> dict[int, tuple[str, ...]]:
        """Stored body tokens of already-authorized versions (for the re-rank)."""
        ids = sorted({int(i) for i in version_ids})
        out: dict[int, tuple[str, ...]] = {}
        for start in range(0, len(ids), _CHUNK):
            chunk = ids[start:start + _CHUNK]
            for version_id, body in self._reader.rows(
                    "SELECT version_id, body_tokens FROM remembrancer_note_search "
                    f"WHERE version_id IN ({_marks(len(chunk))})", chunk):
                out[int(version_id)] = tuple(body.split())
        return out

    def readable_heads(self, names: Iterable[str], *, labels: Iterable[str] | None,
                       excluded: Iterable[str] = ()) -> list[NoteVersion]:
        """The head versions of ``names`` the caller may read (others are absent)."""
        names = sorted(set(names))
        visible_sql, visible_args = _visible(self.backend, labels, excluded)
        ids: list[int] = []
        for start in range(0, len(names), _CHUNK):
            chunk = names[start:start + _CHUNK]
            ids += [r[0] for r in self._reader.rows(
                f"SELECT s.version_id {visible_sql} AND s.name IN ({_marks(len(chunk))})",
                [*visible_args, *chunk])]
        return sorted(self.versions(ids), key=lambda v: v.name)

    def superseding_heads(self, *, labels: Iterable[str] | None,
                          excluded: Iterable[str] = ()) -> list[NoteVersion]:
        """Every readable head version that carries a ``supersedes`` link."""
        visible_sql, visible_args = _visible(self.backend, labels, excluded)
        ids = [r[0] for r in self._reader.rows(
            f"SELECT s.version_id {visible_sql} AND EXISTS (SELECT 1 FROM "
            "remembrancer_note_search_links l WHERE l.version_id = s.version_id)", visible_args)]
        return self.versions(ids)

    def versions(self, version_ids: Iterable[int]) -> list[NoteVersion]:
        ids = sorted({int(i) for i in version_ids})
        out: list[NoteVersion] = []
        for start in range(0, len(ids), _CHUNK):
            chunk = ids[start:start + _CHUNK]
            out += _load_versions(self._reader,
                                  f"v.version_id IN ({_marks(len(chunk))})", chunk)
        return out

    def resolve_citation(self, name: str, version: int, ref: str, *,
                         labels: Iterable[str] | None,
                         excluded: Iterable[str] = ()) -> NoteVersion | None:
        """The cited version when ``ref`` is one of its sources AND it is the
        caller's readable head of ``name``; otherwise None.

        This proves only that a citation a row carried belongs to the version
        that was served (``name``, ``version`` and ``ref`` all match).  It
        does not open the cited event or lineage, or check that the caller may
        read it.  No entry point calls it yet."""
        visible_sql, visible_args = _visible(self.backend, labels, excluded)
        ids = [r[0] for r in self._reader.rows(
            f"SELECT s.version_id {visible_sql} AND s.name = ? AND v.version = ? "
            "AND EXISTS (SELECT 1 FROM remembrancer_note_sources c "
            "WHERE c.version_id = s.version_id AND c.ref = ?)",
            [*visible_args, name, int(version), ref])]
        found = self.versions(ids)
        return found[0] if found else None


@contextmanager
def search_snapshot(store: NoteStore) -> Iterator[NoteSearch]:
    """One consistent snapshot of the store and its index."""
    backend = _backend(store)
    with store.snapshot() as snap:
        yield NoteSearch(snap, backend)
