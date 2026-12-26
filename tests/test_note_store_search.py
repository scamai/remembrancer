"""Full-text search and cited reads served from the note-version store.

One synthetic workspace, served three ways: the file-backed path, a SQLite
store and a PostgreSQL store.  The same identities and queries go through the
normal entry points (``retrieve.query.search`` / ``get_note`` and the MCP
``_do_search`` / ``_do_get_note`` above them):

* ``alice`` holds ``team-red`` and may read the restricted note;
* ``bob`` holds another label and ``visitor`` is unmapped: both are denied it;
* ``pub-falcon-plan`` has an older version whose words and source must never
  be served;
* ``pub-falcon-retired`` is tombstoned in ``state/suppressed.json``;
* ``xylophone narwhal`` has no supporting note.

PostgreSQL runs in disposable clusters (helpers from ``test_note_store``); a
host without the binaries skips those cases and says why.  All notes are
synthetic.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from remembrancerlib import Note, write_note
from remembrancerlib.store.notes import import_markdown, restore_dump
from remembrancerlib.store import search as store_search_db
from remembrancerlib.store.search import SearchIndexError, search_snapshot
from retrieve import query as q
from retrieve import store_search
from tests.test_note_store import _dsn, _new_db, _start_cluster, _stop_cluster

BACKENDS = ["sqlite", "postgres"]
IDENTITIES = ["alice", "bob", "visitor", None]
QUERIES = ["falcon", "harbor hours", "quokka budget", "zeppelin", "walrus",
           "falcon budget harbor plan", "xylophone narwhal"]
FORBIDDEN_WORDS = ("quokka", "42 units")         # only in the restricted note
FORBIDDEN_REFS = ("ev:red-1",)                   # its source
OLD_WORDS = ("zeppelin",)                        # only in pub-falcon-plan v1
OLD_REFS = ("ev:old-1",)
SUPPRESSED_WORDS = ("walrus",)
SUPPRESSED_REFS = ("ev:sup-1",)


@pytest.fixture(scope="module")
def pg_search_cluster():
    cluster = _start_cluster(54356)
    yield cluster
    _stop_cluster(cluster)


@pytest.fixture(scope="module")
def pg_search_clean_cluster():
    cluster = _start_cluster(54357)
    yield cluster
    _stop_cluster(cluster)


@pytest.fixture
def spec_for(tmp_path, request):
    """spec_for(backend, clean=False) -> a ``retrieval.note_store`` spec for a new store."""
    counter = iter(range(1000))

    def factory(backend, clean=False):
        if backend == "sqlite":
            return f"sqlite:state/notes-{next(counter)}.sqlite3"
        cluster = request.getfixturevalue(
            "pg_search_clean_cluster" if clean else "pg_search_cluster")
        return {"backend": "postgres", "dsn": _dsn(cluster, _new_db(cluster)),
                "bin_dir": cluster["bin_dir"]}
    return factory


# ─── Synthetic workspace ─────────────────────────────────────────────────────

def _note(name, description, body, provenance, acl=()):
    return Note(name=name, description=description, type="reference", domain="company",
                acl=list(acl), provenance=list(provenance), updated="2026-12-01",
                body=body)


PLAN_V1 = _note("pub-falcon-plan", "Falcon plan zeppelin draft",
                "Draft: the falcon goes by zeppelin.", ["ev:old-1"])
PLAN_V2 = _note("pub-falcon-plan", "Falcon plan final",
                "Final: the falcon route goes via the harbor.", ["ev:new-1"])
NOTES = [
    _note("pub-harbor-hours", "Harbor office hours",
          "The harbor office opens at nine.\nIt closes at five.", ["ev:pub-1"]),
    _note("red-falcon-budget", "Falcon budget for the red team",
          "The falcon budget is 42 units.\nCodename quokka.", ["ev:red-1"],
          acl=["team-red"]),
    _note("pub-falcon-retired", "Falcon retired memo walrus",
          "Retired walrus plan for the falcon.", ["ev:sup-1"]),
]


def _config(root: Path, note_store=None) -> None:
    retrieval = {"query_log": False}
    if note_store is not None:
        retrieval["note_store"] = note_store
    (root / "config.json").write_text(json.dumps({
        "identities": {"alice": ["team-red"], "bob": ["team-blue"]},
        "retrieval": retrieval}), encoding="utf-8")


def _workspace(tmp_path: Path, spec) -> Path:
    """A root whose files hold the current notes and whose store holds them
    plus pub-falcon-plan's older version.  Config points at the store."""
    root = tmp_path / "ws"
    context = root / "context"
    (root / "state").mkdir(parents=True)
    _config(root, spec)
    write_note(PLAN_V1, str(context))
    store = store_search.open_configured_store(json.loads((root / "config.json").read_text()),
                                               str(root), create=True)
    try:
        import_markdown(store, str(context), run_id="v1", author="test")
        write_note(PLAN_V2, str(context))
        for note in NOTES:
            write_note(note, str(context))
        import_markdown(store, str(context), run_id="v2", author="test")
    finally:
        store.close()
    (root / "state" / "suppressed.json").write_text(json.dumps(["pub-falcon-retired"]))
    store_search.refresh(str(root))
    return root


def _files_root(root: Path) -> Path:
    """The same workspace with the store switched off (the file-backed baseline)."""
    _config(root, None)
    return root


def _serve(root: Path, spec):
    _config(root, spec)
    return root


def _names(rows):
    return [row["name"] for row in rows]


@pytest.fixture
def no_full_access(monkeypatch):
    # The pytest conftest grants an anonymous caller everything; a deployment does not.
    monkeypatch.delenv("REMEMBRANCER_ALLOW_FULL_ACCESS", raising=False)


# ─── Same answers as the file-backed path ────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_search_and_read_match_the_file_backed_path(tmp_path, spec_for, backend,
                                                    no_full_access):
    spec = spec_for(backend)
    root = _workspace(tmp_path, spec)
    baseline = {}
    _files_root(root)
    for identity in IDENTITIES:
        for query in QUERIES:
            baseline[identity, query] = _names(q.search(query, identity, root=str(root)))
        for name in ["pub-harbor-hours", "red-falcon-budget", "pub-falcon-plan",
                     "pub-falcon-retired", "no-such-note"]:
            note = q.get_note(name, identity, root=str(root))
            baseline[identity, "get", name] = note and (note["body"], note["provenance"])
    _serve(root, spec)
    served = {}
    for identity in IDENTITIES:
        for query in QUERIES:
            rows = q.search(query, identity, root=str(root))
            assert all(row["note_version"]["backend"] == backend for row in rows)
            served[identity, query] = _names(rows)
        for name in ["pub-harbor-hours", "red-falcon-budget", "pub-falcon-plan",
                     "pub-falcon-retired", "no-such-note"]:
            note = q.get_note(name, identity, root=str(root))
            served[identity, "get", name] = note and (note["body"], note["provenance"])
    # Result SETS and reads are identical; order may differ (BM25 statistics
    # come from the caller's visible heads).
    assert {k: sorted(v) if isinstance(v, list) else v for k, v in served.items()} == \
           {k: sorted(v) if isinstance(v, list) else v for k, v in baseline.items()}
    # The fixture exercises every case it claims to.
    assert "red-falcon-budget" in served["alice", "quokka budget"]
    assert "red-falcon-budget" not in served["bob", "quokka budget"]
    assert served["visitor", "quokka budget"] == served[None, "quokka budget"] == []
    assert served["alice", "zeppelin"] == served["alice", "walrus"] == []
    assert all(served[i, "xylophone narwhal"] == [] for i in IDENTITIES)
    assert served["alice", "get", "red-falcon-budget"] is not None
    assert served["bob", "get", "red-falcon-budget"] is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_full_access_flag_matches_the_file_backed_path(tmp_path, spec_for, backend,
                                                      monkeypatch):
    """Anonymous + REMEMBRANCER_ALLOW_FULL_ACCESS reads everything, as grants_for says."""
    spec = spec_for(backend)
    root = _workspace(tmp_path, spec)
    monkeypatch.setenv("REMEMBRANCER_ALLOW_FULL_ACCESS", "1")
    assert "red-falcon-budget" in _names(q.search("quokka budget", None, root=str(root)))
    monkeypatch.delenv("REMEMBRANCER_ALLOW_FULL_ACCESS")
    assert _names(q.search("quokka budget", None, root=str(root))) == []


# ─── Forbidden, old and suppressed content stays hidden ──────────────────────

def _mcp(root: Path, identity, query=None, name=None):
    import mcp.server as server

    saved = server.ROOT
    token = server._REQUEST_IDENTITY.set(identity)
    try:
        server.ROOT = str(root)
        if name is not None:
            return server._do_get_note(name, None)
        return server._do_search(query, None, 20, None, root=str(root),
                                 include_workspace=False)
    finally:
        server._REQUEST_IDENTITY.reset(token)
        server.ROOT = saved


@pytest.mark.parametrize("backend", BACKENDS)
def test_forbidden_old_and_suppressed_content_never_leaves(tmp_path, spec_for, backend,
                                                          no_full_access):
    root = _workspace(tmp_path, spec_for(backend))
    for identity in ("bob", "visitor", None):
        for query in QUERIES + ["quokka 42 units codename"]:
            text = json.dumps([q.search(query, identity, root=str(root)),
                               _mcp(root, identity, query)])
            for secret in FORBIDDEN_WORDS + FORBIDDEN_REFS:
                assert secret not in text, (identity, query, secret)
        assert q.get_note("red-falcon-budget", identity, root=str(root)) is None
        assert "error" in _mcp(root, identity, name="red-falcon-budget")
    for identity in IDENTITIES:
        for query in QUERIES:
            text = json.dumps([q.search(query, identity, root=str(root)),
                               _mcp(root, identity, query)])
            for secret in OLD_WORDS + OLD_REFS + SUPPRESSED_WORDS + SUPPRESSED_REFS:
                assert secret not in text, (identity, query, secret)
        assert q.get_note("pub-falcon-retired", identity, root=str(root)) is None
    # The read serves the head version, never the older one.
    plan = q.get_note("pub-falcon-plan", "bob", root=str(root))
    assert plan["note_version"]["version"] == 2 and "zeppelin" not in plan["body"]
    assert plan["citations"] == [{"kind": "event", "ref": "ev:new-1"}]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unsupported_queries_return_nothing(tmp_path, spec_for, backend, no_full_access):
    root = _workspace(tmp_path, spec_for(backend))
    for identity in IDENTITIES:
        for query in ("xylophone narwhal", "", "   ", "!!! ???"):
            assert q.search(query, identity, root=str(root)) == []
            assert _mcp(root, identity, query)["results"] == []


# ─── Snippets and citations ──────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_returned_citations_resolve_to_the_served_version(tmp_path, spec_for, backend,
                                                          no_full_access):
    root = _workspace(tmp_path, spec_for(backend))
    cfg = q._load_config(str(root))
    seen = 0
    for identity in IDENTITIES:
        labels = store_search._labels(q.grants_for(identity, str(root)))
        rows = q.search("falcon budget harbor plan", identity, root=str(root))
        mcp_rows = _mcp(root, identity, "falcon budget harbor plan")["results"]
        assert [(r["name"], r["citations"], r["note_version"]) for r in rows] == \
               [(r["name"], r["citations"], r["note_version"]) for r in mcp_rows]
        store = store_search.open_configured_store(cfg, str(root))
        try:
            with search_snapshot(store) as s:
                for row in rows:
                    assert row["citations"], row["name"]
                    assert row["snippet"] and any(
                        w in row["snippet"].lower() for w in ("falcon", "harbor", "budget"))
                    for citation in row["citations"]:
                        found = s.resolve_citation(row["name"], row["note_version"]["version"],
                                                   citation["ref"], labels=labels)
                        assert found is not None
                        assert found.content_sha256 == row["note_version"]["content_sha256"]
                        assert found.version_id == row["note_version"]["version_id"]
                        assert found.version == s.snapshot.head(row["name"]).version
                        seen += 1
                    # A reference the version does not hold does not resolve,
                    # nor does a real one under another version or another name.
                    assert s.resolve_citation(row["name"], row["note_version"]["version"],
                                              "ev:not-a-source", labels=labels) is None
                    for citation in row["citations"]:
                        assert s.resolve_citation(row["name"],
                                                  row["note_version"]["version"] + 1,
                                                  citation["ref"], labels=labels) is None
                        assert s.resolve_citation("no-such-note",
                                                  row["note_version"]["version"],
                                                  citation["ref"], labels=labels) is None
                # An older version's source, a forbidden one and a suppressed
                # note's source do not resolve for a caller who may not read them.
                assert s.resolve_citation("pub-falcon-plan", 1, "ev:old-1", labels=labels) is None
                assert s.resolve_citation("pub-falcon-retired", 1, "ev:sup-1", labels=labels,
                                          excluded=["pub-falcon-retired"]) is None
                if identity in ("bob", "visitor"):
                    assert s.resolve_citation("red-falcon-budget", 1, "ev:red-1",
                                              labels=labels) is None
        finally:
            store.close()
        # remembrancer_get_note hands out the same citations and version.
        for row in mcp_rows:
            got = _mcp(root, identity, name=row["name"])
            assert (got["citations"], got["note_version"]) == \
                   (row["citations"], row["note_version"])
    assert seen >= 4


# ─── The database gate itself ────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_database_returns_and_counts_only_readable_heads(tmp_path, spec_for, backend):
    """The SQL layer, without the Python re-checks: forbidden, old and excluded
    versions are neither returned nor counted in the ranking statistics."""
    root = _workspace(tmp_path, spec_for(backend))
    store = store_search.open_configured_store(q._load_config(str(root)), str(root))
    tokens = ["falcon", "quokka", "zeppelin", "walru", "harbor"]   # tokenizer stems
    try:
        with search_snapshot(store) as s:
            denied = s.match(tokens, labels=["team-blue"], excluded=["pub-falcon-retired"])
            allowed = s.match(tokens, labels=["team-red"], excluded=[])
            everyone = s.match(tokens, labels=None, excluded=[])
    finally:
        store.close()
    names = sorted(c.name for c in denied.candidates)
    assert names == ["pub-falcon-plan", "pub-harbor-hours"]
    assert denied.visible == 2
    # Document frequencies count only what the caller may read.
    assert denied.df == {"falcon": 1, "harbor": 2, "quokka": 0, "walru": 0, "zeppelin": 0}
    assert all(c.version == 2 for c in denied.candidates if c.name == "pub-falcon-plan")
    assert sorted(c.name for c in allowed.candidates) == [
        "pub-falcon-plan", "pub-falcon-retired", "pub-harbor-hours", "red-falcon-budget"]
    assert allowed.df["falcon"] == 3 and allowed.df["walru"] == 1
    assert allowed.df["zeppelin"] == 0          # only the older version said it
    assert allowed.df["quokka"] == 1            # a body term, found as an index key
    assert everyone.visible == 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_python_gates_hold_when_the_database_gate_is_bypassed(tmp_path, spec_for, backend,
                                                              monkeypatch, no_full_access):
    """Defence in depth: with the SQL ACL and suppression filters removed, the
    entry points still hide what the file-backed gates hide."""
    root = _workspace(tmp_path, spec_for(backend))
    original = store_search_db._visible

    def no_gate(backend_name, labels, excluded):
        return original(backend_name, None, ())

    monkeypatch.setattr(store_search_db, "_visible", no_gate)
    assert "red-falcon-budget" not in _names(q.search("quokka falcon", "bob", root=str(root)))
    assert q.get_note("red-falcon-budget", "bob", root=str(root)) is None
    assert _names(q.search("walrus", "alice", root=str(root))) == []
    assert q.get_note("pub-falcon-retired", "alice", root=str(root)) is None


# ─── Opt-in, index freshness ─────────────────────────────────────────────────

def test_without_a_configured_store_nothing_changes(tmp_path, monkeypatch, no_full_access):
    root = tmp_path / "ws"
    for note in NOTES + [PLAN_V2]:
        write_note(note, str(root / "context"))

    def refuse(*args, **kwargs):
        raise AssertionError("the store path ran without retrieval.note_store")

    monkeypatch.setattr(store_search, "search", refuse)
    monkeypatch.setattr(store_search, "get_note", refuse)
    for spec in (None, "files", {"backend": "files"}):
        _config(root, spec)
        rows = q.search("falcon", "alice", root=str(root))
        assert rows and all("note_version" not in row for row in rows)
        assert q.get_note("pub-harbor-hours", "alice", root=str(root))["body"]
        assert q.search_full_scan("falcon", "alice", root=str(root))


def test_a_malformed_store_spec_never_falls_back_to_files(tmp_path, no_full_access):
    root = tmp_path / "ws"
    write_note(NOTES[0], str(root / "context"))
    for spec in ("bogus:thing", {"backend": "oracle"}):
        _config(root, spec)
        for call in (lambda: q.search("harbor", "alice", root=str(root)),
                     lambda: q.search_full_scan("harbor", "alice", root=str(root)),
                     lambda: q.get_note("pub-harbor-hours", "alice", root=str(root))):
            with pytest.raises(ValueError):
                call()


@pytest.mark.parametrize("backend", BACKENDS)
def test_recovery_path_serves_the_store_too(tmp_path, spec_for, backend, no_full_access):
    root = _workspace(tmp_path, spec_for(backend))
    rows = q.search_full_scan("falcon", "alice", root=str(root))
    assert rows and all(row["note_version"]["backend"] == backend for row in rows)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_index_behind_the_store_refuses_until_refreshed(tmp_path, spec_for, backend,
                                                           no_full_access):
    spec = spec_for(backend)
    root = _workspace(tmp_path, spec)
    cfg = q._load_config(str(root))
    store = store_search.open_configured_store(cfg, str(root))
    try:
        with store.batch(run_id="v3", author="test") as batch:
            batch.put(_note("pub-osprey-note", "Osprey harbor note", "Osprey.", ["ev:o-1"]),
                      base_version=0)
    finally:
        store.close()
    with pytest.raises(SearchIndexError, match="behind the store by 1 version"):
        q.search("osprey", "alice", root=str(root))
    with pytest.raises(SearchIndexError, match="behind the store by 1 version"):
        q.get_note("pub-harbor-hours", "alice", root=str(root))
    # The MCP surface fails closed: no results, and no switch to the files.
    assert _mcp(root, "alice", "harbor")["results"] == []
    assert store_search.refresh(str(root))["indexed"] == 1
    assert store_search.refresh(str(root)) == {"indexed": 0, "keyed": 0, "rebuilt": False,
                                               "total": 6, "backend": backend}
    assert "pub-osprey-note" in _names(q.search("osprey", "alice", root=str(root)))

    # Each staleness check refuses on its own: index keys chosen before the
    # last batch, then a version that lost its index row.
    def tamper(sql):
        store = store_search.open_configured_store(cfg, str(root))
        try:
            with store._write_txn() as tx:
                store_search_db._execute(backend, tx, sql)
        finally:
            store.close()
    tamper("UPDATE remembrancer_note_search_meta SET value = '0' WHERE key = 'keys_batch'")
    with pytest.raises(SearchIndexError, match="keys are behind"):
        q.search("osprey", "alice", root=str(root))
    assert store_search.refresh(str(root))["keyed"] == 4   # 5 heads, 1 suppressed
    tamper("DELETE FROM remembrancer_note_search WHERE name = 'pub-osprey-note'")
    with pytest.raises(SearchIndexError, match="behind the store by 1 version"):
        q.search("harbor", "alice", root=str(root))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_different_tokenizer_refuses_until_rebuilt(tmp_path, spec_for, backend,
                                                     monkeypatch, no_full_access):
    root = _workspace(tmp_path, spec_for(backend))
    monkeypatch.setattr(store_search, "TOKENIZER_ID", "retrieve.bm25.tokenize/999")
    with pytest.raises(SearchIndexError, match="tokenizer"):
        q.search("falcon", "alice", root=str(root))
    result = store_search.refresh(str(root))
    assert result["rebuilt"] and result["indexed"] == result["total"] == 5
    assert "pub-falcon-plan" in _names(q.search("falcon", "alice", root=str(root)))


def test_missing_sqlite_store_is_refused_not_created(tmp_path, no_full_access):
    root = tmp_path / "ws"
    write_note(NOTES[0], str(root / "context"))
    _config(root, "sqlite:state/absent.sqlite3")
    with pytest.raises(Exception, match="does not exist"):
        q.search("harbor", "alice", root=str(root))
    assert not (root / "state" / "absent.sqlite3").exists()


# ─── Backup and restore ──────────────────────────────────────────────────────

def _answers(root: Path):
    out = {}
    for identity in IDENTITIES:
        for query in QUERIES:
            out[identity, query] = [
                (r["name"], r["score"], r["snippet"], r["citations"],
                 {k: v for k, v in r["note_version"].items() if k != "backend"})
                for r in q.search(query, identity, root=str(root))]
        note = q.get_note("pub-falcon-plan", identity, root=str(root))
        out[identity, "get"] = note and (note["body"], note["citations"],
                                         note["note_version"]["content_sha256"])
    return out


@pytest.mark.parametrize("source,dest", [("sqlite", "postgres"), ("postgres", "sqlite"),
                                         ("sqlite", "sqlite"), ("postgres", "postgres")])
def test_results_survive_dump_and_restore(tmp_path, spec_for, source, dest, no_full_access):
    spec = spec_for(source)
    root = _workspace(tmp_path, spec)
    before = _answers(root)
    cfg = q._load_config(str(root))
    store = store_search.open_configured_store(cfg, str(root))
    try:
        with store.snapshot() as snap:
            snap.dump(str(tmp_path / "notes.dump"))
    finally:
        store.close()
    restored_spec = spec_for(dest, clean=True)
    _config(root, restored_spec)
    target = store_search.open_configured_store(q._load_config(str(root)), str(root),
                                                create=True)
    try:
        restore_dump(str(tmp_path / "notes.dump"), target)
    finally:
        target.close()
    with pytest.raises(SearchIndexError):      # the dump carries no derived index
        q.search("falcon", "alice", root=str(root))
    assert store_search.refresh(str(root))["indexed"] == 5
    assert _answers(root) == before


def test_native_sqlite_backup_carries_the_index(tmp_path, spec_for, no_full_access):
    spec = spec_for("sqlite")
    root = _workspace(tmp_path, spec)
    before = _answers(root)
    source = sqlite3.connect(str(root / spec.split(":", 1)[1]))
    copy = sqlite3.connect(str(root / "state" / "copy.sqlite3"))
    with copy:
        source.backup(copy)
    source.close()
    copy.close()
    _config(root, "sqlite:state/copy.sqlite3")
    assert _answers(root) == before


# ─── Index keys per head, not per file path ──────────────────────────────────

LONG_PREFIX = "long-" + "x" * 80        # slugify keeps the first 80 characters
SHARED_PATH_PAIRS = [
    # (public name, restricted name, the restricted note's secret body term)
    ("foo--bar", "foo-bar", "quokkaprime"),
    ("baz-qux", "baz--qux", "ocelotsecret"),
    (LONG_PREFIX + "-public", LONG_PREFIX + "-restricted", "marmosetcode"),
]


def _store_root(tmp_path: Path, spec, notes) -> Path:
    """A root whose store (and nothing else) holds ``notes``, indexed."""
    root = tmp_path / "ws"
    (root / "state").mkdir(parents=True)
    (root / "context").mkdir()
    _config(root, spec)
    store = store_search.open_configured_store(q._load_config(str(root)), str(root),
                                               create=True)
    try:
        with store.batch(run_id="r1", author="test") as batch:
            for note in notes:
                batch.put(note, base_version=0)
    finally:
        store.close()
    store_search.refresh(str(root))
    return root


@pytest.mark.parametrize("backend", BACKENDS)
def test_names_that_share_a_file_path_keep_their_own_index_keys(tmp_path, spec_for, backend,
                                                               no_full_access):
    """Two names with one slug (``foo-bar`` / ``foo--bar``, or one 80-character
    prefix) are two notes.  Keys chosen per file path gave one of them the
    other's body terms: a public note answered for a restricted note's secret,
    or the restricted note became unfindable.  Both orders are covered."""
    notes = []
    for public, restricted, secret in SHARED_PATH_PAIRS:
        notes.append(_note(public, "Public memo", "Plain public text about gardens.",
                           [f"ev:{public[:20]}"]))
        notes.append(_note(restricted, "Restricted memo",
                           f"The codename is {secret}. {secret} {secret} again.",
                           [f"ev:{restricted[:20]}"], acl=["team-red"]))
    notes += [_note(f"filler-{i}", f"Filler {i}", f"Filler body {i} about other things.",
                    [f"ev:f-{i}"]) for i in range(6)]
    root = _store_root(tmp_path, spec_for(backend), notes)
    for public, restricted, secret in SHARED_PATH_PAIRS:
        for identity in ("bob", "visitor", None):
            assert q.search(secret, identity, root=str(root)) == [], (identity, secret)
            assert _mcp(root, identity, secret)["results"] == []
        # The secret is a body term only: alice finds it through the note's own keys.
        assert _names(q.search(secret, "alice", root=str(root))) == [restricted]
    store = store_search.open_configured_store(q._load_config(str(root)), str(root))
    try:
        with search_snapshot(store) as s:
            keys = {name: set(tokens.split()) for name, tokens in s._reader.rows(
                "SELECT s.name, k.key_tokens FROM remembrancer_note_search s "
                "JOIN remembrancer_note_search_keys k ON k.version_id = s.version_id")}
    finally:
        store.close()
    for public, restricted, secret in SHARED_PATH_PAIRS:
        stem = store_search.tokenize(secret)[0]
        assert stem in keys[restricted] and stem not in keys[public], (public, restricted)


# ─── The candidate cap keeps the best matches ────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_the_candidate_cap_keeps_the_best_matches_and_says_it_cut(
        tmp_path, spec_for, backend, monkeypatch, no_full_access):
    """More matches than MAX_CANDIDATES: the cut drops the lowest scores, not
    the oldest notes, and the MCP audit row records that a cut happened."""
    monkeypatch.setattr(store_search, "MAX_CANDIDATES", 3)
    target = _note("aaa-target", "zephyr zephyr zephyr zephyr zephyr", "Target.", ["ev:t"])
    fillers = [_note(f"filler-{i:02d}", f"zephyr mention {i} among other words here",
                     f"Filler {i}.", [f"ev:f{i}"]) for i in range(8)]
    root = _store_root(tmp_path, spec_for(backend), [target] + fillers)   # target oldest
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv("REMEMBRANCER_AUDIT_LOG", str(audit))
    rows = _mcp(root, "bob", "zephyr")["results"]
    assert rows[0]["name"] == "aaa-target" and len(rows) == 3
    _mcp(root, "bob", "aaa target")
    calls = [json.loads(line) for line in audit.read_text().splitlines()]
    assert [(c["path"], c["note_store_truncated"]) for c in calls] == [
        ("note_store", True), ("note_store", False)]
    # The file-backed path ranks the same note first.
    for note in [target] + fillers:
        write_note(note, str(root / "context"))
    _files_root(root)
    assert _names(q.search("zephyr", "bob", root=str(root)))[0] == "aaa-target"
    _mcp(root, "bob", "zephyr")
    assert "note_store_truncated" not in json.loads(audit.read_text().splitlines()[-1])


# ─── The SQL gate at the entry points ────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_entry_points_hand_the_database_only_the_callers_labels(
        tmp_path, spec_for, backend, monkeypatch, no_full_access):
    """search and get_note (and the supersession heads they read) restrict
    every query to the caller's labels and suppressions, not full access."""
    root = _workspace(tmp_path, spec_for(backend))
    seen: list = []
    original = store_search_db._visible

    def spy(backend_name, labels, excluded):
        seen.append((None if labels is None else sorted(labels), sorted(excluded)))
        return original(backend_name, labels, excluded)

    monkeypatch.setattr(store_search_db, "_visible", spy)
    for identity, labels in (("bob", ["team-blue"]), ("visitor", []), (None, [])):
        seen.clear()
        q.search("quokka falcon harbor", identity, root=str(root))
        q.get_note("pub-falcon-plan", identity, root=str(root))
        q.get_note("red-falcon-budget", identity, root=str(root))
        assert len(seen) >= 4, seen          # match, superseding heads, two reads
        assert all(call == (labels, ["pub-falcon-retired"]) for call in seen), (identity, seen)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scores_do_not_depend_on_notes_the_caller_cannot_read(
        tmp_path, spec_for, backend, monkeypatch, no_full_access):
    """Adding a restricted note changes the scores of a caller who may read it
    and leaves everyone else's unchanged.  Index keys are pinned to each
    note's own text, because keys are chosen over the whole corpus by design."""
    monkeypatch.setattr(store_search_db, "compute_index_keys",
                        lambda notes: {n.path: [] for n in notes})
    spec = spec_for(backend)
    root = _workspace(tmp_path, spec)

    def scores(identity):
        return {query: [(r["name"], r["score"]) for r in q.search(query, identity,
                                                                    root=str(root))]
                for query in ("falcon", "falcon budget harbor plan", "harbor hours")}

    before = {identity: scores(identity) for identity in IDENTITIES}
    store = store_search.open_configured_store(q._load_config(str(root)), str(root))
    try:
        with store.batch(run_id="v3", author="test") as batch:
            batch.put(_note("red-falcon-harbor", "Falcon harbor falcon plan for red",
                            "Red only.", ["ev:red-2"], acl=["team-red"]), base_version=0)
    finally:
        store.close()
    store_search.refresh(str(root))
    after = {identity: scores(identity) for identity in IDENTITIES}
    for identity in ("bob", "visitor", None):
        assert after[identity] == before[identity], identity
    assert after["alice"] != before["alice"]     # the control: alice reads it


# ─── Suppression by slug, and suppression changes after a refresh ────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_tombstone_written_as_a_slug_counts_as_the_name(tmp_path, spec_for, backend,
                                                          no_full_access):
    """``Pub Falcon Retired`` tombstones ``pub-falcon-retired``: the database
    excludes it from rows AND statistics, so every score equals the one served
    when the tombstone names the note exactly."""
    root = _workspace(tmp_path, spec_for(backend))
    exact = _answers(root)
    (root / "state" / "suppressed.json").write_text(json.dumps(["Pub Falcon Retired"]))
    assert store_search.refresh(str(root))["keyed"] == 0     # the same scope
    assert _answers(root) == exact
    assert all("pub-falcon-retired" not in _names(q.search("walrus falcon", i, root=str(root)))
               for i in IDENTITIES)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_changed_suppression_list_recomputes_the_keys(tmp_path, spec_for, backend,
                                                        no_full_access):
    root = _workspace(tmp_path, spec_for(backend))
    (root / "state" / "suppressed.json").write_text(json.dumps([]))
    assert store_search.refresh(str(root))["keyed"] == 4      # every head, none suppressed
    assert store_search.refresh(str(root))["keyed"] == 0
    assert "pub-falcon-retired" in _names(q.search("walrus", "alice", root=str(root)))
