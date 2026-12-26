"""Note-version store on a real SQLite file and a real PostgreSQL.

PostgreSQL runs in disposable socket-only clusters built here with the
installed ``initdb``/``pg_ctl``; a second cluster is the "clean instance"
restores go to, and a third uses a non-C locale (en_US.UTF-8, the stock
docker postgres default) so collation-dependent ordering is exercised.  A
host without PostgreSQL binaries skips those cases with the reason.
``REMEMBRANCER_NOTE_STORE_PG=skip`` or ``REMEMBRANCER_EVENT_STORE_PG=skip`` skips them
deliberately.

All notes are synthetic.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

from remembrancerlib import Note, load_notes
from remembrancerlib.note import effective_state
from remembrancerlib.event_store import EventStoreError, find_pg_binary
from remembrancerlib.store.notes import (NoteStoreError, NoteVersionConflictError, import_markdown,
                                  manifest_path, note_store_target, open_note_store,
                                  restore_dump, rows_digest)
from remembrancerlib.store.notes_sqlite import SQLiteNoteStore

REMEMBRANCER_DIR = str(Path(__file__).resolve().parents[1])
BACKENDS = ["sqlite", "postgres"]
T0 = "2026-12-01T00:00:00.000000Z"


# ─── Disposable socket-only PostgreSQL ───────────────────────────────────────

def _start_cluster(port, locale="C"):
    for switch in ("REMEMBRANCER_NOTE_STORE_PG", "REMEMBRANCER_EVENT_STORE_PG"):
        if os.environ.get(switch, "").lower() == "skip":
            pytest.skip(f"{switch}=skip: PostgreSQL runs deliberately skipped")
    try:
        initdb = find_pg_binary("initdb")
        pg_ctl = find_pg_binary("pg_ctl", os.path.dirname(initdb))
        find_pg_binary("psql", os.path.dirname(initdb))
    except EventStoreError as exc:
        pytest.skip(f"no PostgreSQL binaries on this host: {exc}")
    base = tempfile.gettempdir()
    if len(base) > 60:  # Unix socket paths are limited to ~107 bytes
        base = "/tmp"
    root = tempfile.mkdtemp(prefix="pgns-", dir=base)
    data, user = os.path.join(root, "data"), "remembrancer_test"
    try:
        subprocess.run([initdb, "-D", data, "-U", user, "-A", "trust", "--no-sync",
                        "-E", "UTF8", f"--locale={locale}"], check=True, capture_output=True)
        subprocess.run([pg_ctl, "-D", data, "-l", os.path.join(root, "server.log"), "-w",
                        "-o", f"-c listen_addresses='' -k {root} -p {port} -c fsync=off",
                        "start"], check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(root, ignore_errors=True)
        pytest.skip(f"disposable PostgreSQL (locale {locale}) did not start: {exc.stderr!r}")
    return {"sock": root, "port": port, "user": user, "bin_dir": os.path.dirname(initdb),
            "pg_ctl": pg_ctl, "data": data, "root": root}


def _stop_cluster(cluster):
    subprocess.run([cluster["pg_ctl"], "-D", cluster["data"], "-m", "fast", "-w", "stop"],
                   capture_output=True)
    shutil.rmtree(cluster["root"], ignore_errors=True)


@pytest.fixture(scope="session")
def pg_cluster():
    cluster = _start_cluster(54349)
    yield cluster
    _stop_cluster(cluster)


@pytest.fixture(scope="session")
def pg_clean_cluster():
    """A second, separate instance: restores land on a server that never saw the source."""
    cluster = _start_cluster(54350)
    yield cluster
    _stop_cluster(cluster)


@pytest.fixture(scope="session")
def pg_locale_cluster():
    """An instance whose databases collate text by en_US.UTF-8, not bytewise."""
    cluster = _start_cluster(54351, locale="en_US.UTF-8")
    yield cluster
    _stop_cluster(cluster)


def _dsn(cluster, dbname):
    return f"host={cluster['sock']} port={cluster['port']} user={cluster['user']} dbname={dbname}"


def _new_db(cluster):
    name = "n_" + secrets.token_hex(6)
    psql = find_pg_binary("psql", cluster["bin_dir"])
    subprocess.run([psql, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-d", _dsn(cluster, "postgres"),
                    "-c", f'CREATE DATABASE "{name}"'], check=True, capture_output=True)
    return name


@pytest.fixture
def target(tmp_path, request):
    """target(backend, clean=False) -> a spec for a NEW empty store.

    ``backend`` "postgres-locale" is PostgreSQL on the en_US.UTF-8 instance."""
    def factory(backend, clean=False):
        if backend == "sqlite":
            return "sqlite:" + str(tmp_path / f"notes-{secrets.token_hex(4)}.sqlite3")
        cluster = request.getfixturevalue(
            "pg_locale_cluster" if backend == "postgres-locale"
            else "pg_clean_cluster" if clean else "pg_cluster")
        return {"backend": "postgres", "dsn": _dsn(cluster, _new_db(cluster)),
                "bin_dir": cluster["bin_dir"]}
    return factory


# ─── Synthetic notes ─────────────────────────────────────────────────────────

def _note(name="acme-renewal", body="Acme renewed for two years.", *,
          provenance=("slack:C0SYNTH/1700000000.000100",), confidence=None,
          description="Synthetic customer note", **kw):
    kw.setdefault("domain", "customers")
    kw.setdefault("type", "project")
    return Note(name=name, description=description,
                provenance=list(provenance), updated="2026-12-01", body=body,
                confidence=confidence, acl=["team-synthetic"], entities=["customer:acme"],
                **kw)


CONF_A = {"score": 0.8, "level": "high", "sources": 1, "computed_at": "2026-12-01"}
CONF_B = {"score": 0.4, "level": "low", "sources": 2, "computed_at": "2026-12-02"}


def _seed(store, run="run-1", author="distiller"):
    with store.batch(run_id=run, author=author, committed_at=T0) as b:
        b.put(_note(confidence=CONF_A), base_version=0)
        b.put(_note("beta-pilot", "Beta pilot started.", provenance=("gmail:synthetic-1",),
                    domain="prospect", project="pilots"), base_version=0)
    return b.result


def _edited(base_body="Acme renewed for two years.", **kw):
    return _note(body=base_body + " Edited: price rose 5%.",
                 provenance=("slack:C0SYNTH/1700000000.000100", "gmail:synthetic-2"), **kw)


# ─── Contract ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_store(target, backend, tmp_path):
    store = open_note_store(target(backend))
    with store.snapshot() as snap:
        assert snap.names() == [] and snap.heads() == [] and snap.batches() == []
        assert snap.digest() == rows_digest({})
        assert snap.export_markdown(str(tmp_path / "export")) == []
        info = snap.dump(str(tmp_path / "empty.dump"))
    assert all(n == 0 for n in info["counts"].values())
    clean = open_note_store(target(backend, clean=True))
    assert restore_dump(str(tmp_path / "empty.dump"), clean)["digest"] == rows_digest({})
    # An empty batch records nothing.
    with store.batch(run_id="run-0", author="distiller") as b:
        pass
    assert b.result.batch_id is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_original_and_edited_versions_keep_history_and_evidence(target, backend):
    store = open_note_store(target(backend))
    first = _seed(store)
    assert first.versions == [("acme-renewal", 1), ("beta-pilot", 1)] and first.stamps == 1
    with store.batch(run_id="run-2", author="remembrancer_remember:dana", committed_at=T0) as b:
        b.put(_edited(), base_version=1)
    assert b.result.versions == [("acme-renewal", 2)]
    with store.snapshot() as snap:
        v1, v2 = snap.history("acme-renewal")
        assert (v1.version, v1.parent_version, v1.run_id, v1.author) == (1, None, "run-1", "distiller")
        assert (v2.version, v2.parent_version, v2.run_id, v2.author) == (
            2, 1, "run-2", "remembrancer_remember:dana")
        assert v1.provenance == ["slack:C0SYNTH/1700000000.000100"]
        assert v2.provenance == ["slack:C0SYNTH/1700000000.000100", "gmail:synthetic-2"]
        assert v1.to_markdown() == _note(confidence=CONF_A).to_markdown()
        # A new version starts unscored: the old score described old content.
        assert v1.confidence == CONF_A and v2.confidence is None
        assert snap.head("acme-renewal") == v2
        assert v2.to_markdown() == _edited().to_markdown()
        assert snap.cited_by("gmail:synthetic-2") == ["acme-renewal"]
        assert snap.cited_by("slack:C0SYNTH/1700000000.000100") == ["acme-renewal"]
        assert snap.version("beta-pilot", 1).relative_path() == "prospect/pilots/beta-pilot.md"
        assert [b["batch_id"] for b in snap.batches()] == [1, 2]
    # A scored edit: the score belongs to the new version only.
    with store.batch(run_id="run-3", author="distiller", committed_at=T0) as b:
        b.put(_edited("Third.", confidence=CONF_B), base_version=2)
    with store.snapshot() as snap:
        v1, v2, v3 = snap.history("acme-renewal")
        assert (v1.confidence, v2.confidence, v3.confidence) == (CONF_A, None, CONF_B)


@pytest.mark.parametrize("backend", BACKENDS)
def test_identical_replay_writes_nothing(target, backend):
    store = open_note_store(target(backend))
    _seed(store)
    with store.snapshot() as snap:
        before = snap.digest()
    again = _seed(store)
    assert again.batch_id is None and again.versions == []
    assert sorted(again.unchanged) == ["acme-renewal", "beta-pilot"]
    with store.batch(run_id="run-2", author="distiller") as b:
        b.put(_edited(), base_version=1)
    with store.snapshot() as snap:
        middle = snap.digest()
    # Replaying the latest batch, even from its stale base, is a no-op ...
    with store.batch(run_id="run-2", author="distiller") as b:
        b.put(_edited(), base_version=1)
    assert b.result.batch_id is None and b.result.unchanged == ["acme-renewal"]
    # ... while replaying an older batch over newer content is refused.
    with pytest.raises(NoteVersionConflictError):
        _seed(store)
    with store.snapshot() as snap:
        assert snap.digest() == middle != before


@pytest.mark.parametrize("backend", BACKENDS)
def test_score_change_is_a_stamp_not_a_version(target, backend, tmp_path):
    store = open_note_store(target(backend))
    _seed(store)
    with store.snapshot() as old:
        with store.batch(run_id="score-1", author="confidence") as b:
            b.put(_note(confidence=CONF_B), base_version=1)
        assert b.result.versions == [] and b.result.stamps == 1
        assert old.head("acme-renewal").confidence == CONF_A   # old snapshot keeps its score
    with store.batch(run_id="score-2", author="confidence") as b:
        b.put(_note(), base_version=1)                       # the score was removed
    with store.snapshot() as snap:
        head = snap.head("acme-renewal")
        assert head.version == 1 and head.confidence is None
        assert head.to_markdown() == _note().to_markdown()
        assert "confidence:" not in head.to_markdown()


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_writers_changing_the_same_prior_version(target, backend):
    """A builds on version 1 and stops inside its commit, rows written, before
    COMMIT.  B also builds on version 1 and commits meanwhile.  B must wait for
    A's commit and then be refused as a conflict, not fail on a duplicate id."""
    spec = target(backend)
    _seed(open_note_store(spec))
    a_inside, release = threading.Event(), threading.Event()
    outcomes, errors = {}, []

    # Both stores are open before either commits: their own connections.
    stores = {"a": open_note_store(spec), "b": open_note_store(spec)}

    def writer(label, hold):
        store = stores[label]
        if hold:
            def pause(_tx):
                a_inside.set()
                release.wait(30)
            store._before_commit = pause
        try:
            with store.batch(run_id=f"run-{label}", author=f"writer-{label}") as b:
                b.put(_note(body=f"Writer {label} edit."), base_version=1)
            outcomes[label] = "ok"
        except NoteVersionConflictError:
            outcomes[label] = "conflict"
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(repr(exc))

    a = threading.Thread(target=writer, args=("a", True))
    a.start()
    assert a_inside.wait(30)
    b = threading.Thread(target=writer, args=("b", False))
    b.start()
    b.join(1.0)                 # B is blocked behind A's open transaction
    assert b.is_alive()
    release.set()
    a.join(60)
    b.join(60)
    assert errors == [] and outcomes == {"a": "ok", "b": "conflict"}, (outcomes, errors)
    with open_note_store(spec).snapshot() as snap:
        history = snap.history("acme-renewal")
        assert [v.version for v in history] == [1, 2]
        assert history[1].author == "writer-a"
        assert "Writer a edit." in history[1].markdown


@pytest.mark.parametrize("backend", BACKENDS)
def test_error_after_rows_are_written_rolls_back(target, backend):
    store = open_note_store(target(backend))
    _seed(store)
    with store.snapshot() as snap:
        before = snap.digest()

    def fail(tx):
        assert tx.rows("SELECT count(*) FROM remembrancer_note_versions")[0][0] == 3
        raise OSError("disk went away mid-batch")

    store._before_commit = fail
    with pytest.raises(OSError, match="mid-batch"):
        with store.batch(run_id="run-x", author="distiller") as b:
            b.put(_edited(), base_version=1)
    store._before_commit = None
    with store.snapshot() as snap:
        assert snap.digest() == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_conflict_or_error_refuses_the_whole_batch(target, backend):
    store = open_note_store(target(backend))
    _seed(store)
    with store.snapshot() as snap:
        before = snap.digest()
    with pytest.raises(NoteVersionConflictError):
        with store.batch(run_id="run-x", author="distiller") as b:
            b.put(_note("gamma-new", "A brand-new note."), base_version=0)
            b.put(_edited(), base_version=7)          # stale/unknown base
    with pytest.raises(RuntimeError, match="derivation crashed"):
        with store.batch(run_id="run-y", author="distiller") as b:
            b.put(_note("delta-new", "Another new note."), base_version=0)
            raise RuntimeError("derivation crashed")
    with store.snapshot() as snap:
        assert snap.digest() == before
        assert "gamma-new" not in snap.names() and "delta-new" not in snap.names()


_CHILD = textwrap.dedent("""
    import json, os, sys
    sys.path.insert(0, sys.argv[1])
    from remembrancerlib import Note
    from remembrancerlib.store.notes import open_note_store
    store = open_note_store(json.loads(sys.argv[2]))
    def die(tx):
        print(tx.rows("SELECT count(*) FROM remembrancer_note_versions")[0][0], flush=True)
        os._exit(9)
    store._before_commit = die
    with store.batch(run_id="run-killed", author="distiller") as b:
        b.put(Note(name="acme-renewal", description="Synthetic customer note",
                   domain="customers", updated="2026-12-01", body="Half-written edit."),
              base_version=1)
        b.put(Note(name="epsilon-new", description="Synthetic", domain="customers",
                   updated="2026-12-01", body="New in the killed batch."), base_version=0)
""")


@pytest.mark.parametrize("backend", BACKENDS)
def test_process_killed_before_commit_leaves_nothing(target, backend):
    spec = target(backend)
    store = open_note_store(spec)
    _seed(store)
    with store.snapshot() as snap:
        before = snap.digest()
        versions_before = len(snap.tables()["remembrancer_note_versions"])
    proc = subprocess.run([sys.executable, "-c", _CHILD, REMEMBRANCER_DIR, json.dumps(spec)],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 9, proc.stderr
    # The child had inserted both versions inside its transaction when it died.
    assert int(proc.stdout.strip()) == versions_before + 2
    with open_note_store(spec).snapshot() as snap:
        assert snap.digest() == before
    # The store is not wedged: the next writer commits.
    with open_note_store(spec).batch(run_id="run-after", author="distiller") as b:
        b.put(_edited(), base_version=1)
    assert b.result.versions == [("acme-renewal", 2)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_snapshot_keeps_its_versions_while_a_batch_commits(target, backend):
    store = open_note_store(target(backend))
    _seed(store)
    with store.snapshot() as old:
        original = old.head("acme-renewal")
        writer = open_note_store(target_spec(store))
        with writer.batch(run_id="run-2", author="distiller") as b:
            b.put(_note("zeta-replacement", "Replaces the Acme note."), base_version=0)
            b.put(_note("beta-pilot", "Beta pilot ended.", domain="prospect",
                        project="pilots", confidence=CONF_B), base_version=1)
        with writer.batch(run_id="run-3", author="distiller") as b:
            b.supersede("acme-renewal", by="zeta-replacement", base_version=1)
        assert old.head("acme-renewal") == original
        assert old.head("acme-renewal").superseded_by is None
        assert old.names() == ["acme-renewal", "beta-pilot"]
        assert old.head("beta-pilot").version == 1 and old.head("beta-pilot").confidence is None
        assert old.cited_by("gmail:synthetic-1") == ["beta-pilot"]
    with store.snapshot() as new:
        assert new.head("acme-renewal").version == 1
        assert new.head("acme-renewal").superseded_by == "zeta-replacement"
        assert new.head("beta-pilot").confidence == CONF_B


def target_spec(store):
    if store.backend == "sqlite":
        return "sqlite:" + store.path
    return {"backend": "postgres", "dsn": store.dsn, "bin_dir": store.bin_dir}


@pytest.mark.parametrize("backend", BACKENDS)
def test_supersession_keeps_history(target, backend):
    store = open_note_store(target(backend))
    _seed(store)
    with pytest.raises(NoteStoreError, match="unknown note"):
        with store.batch(run_id="run-2", author="distiller") as b:
            b.supersede("acme-renewal", by="no-such-note", base_version=1)
    with store.snapshot() as snap:
        before = snap.head("acme-renewal")
    with store.batch(run_id="run-2", author="distiller") as b:
        b.put(_note("acme-renewal-2027", "Acme renewal, 2027 terms."), base_version=0)
        b.supersede("acme-renewal", by="acme-renewal-2027", base_version=1)
    assert b.result.retired == [("acme-renewal", 1)]
    assert b.result.versions == [("acme-renewal-2027", 1)]
    with store.snapshot() as snap:
        (v1,) = snap.history("acme-renewal")
        assert v1.superseded_by == "acme-renewal-2027"
        # A relation row only: content and its stored state are untouched, so the
        # reader's lifecycle verdict is what it was.  The store cannot mint the
        # proof ``effective_state`` needs for "superseded".
        assert v1.markdown == before.markdown and v1.state is None
        assert effective_state(v1.note()) == effective_state(before.note()) == "proposed"
        assert snap.supersessions() == [("acme-renewal", 1, "acme-renewal-2027")]
    # Replaying the same retirement writes nothing; retiring it again for another
    # note is refused.
    with store.batch(run_id="run-2", author="distiller") as b:
        b.supersede("acme-renewal", by="acme-renewal-2027", base_version=1)
    assert b.result.batch_id is None and b.result.unchanged == ["acme-renewal"]
    with pytest.raises(NoteStoreError, match="already superseded"):
        with store.batch(run_id="run-3", author="distiller") as b:
            b.supersede("acme-renewal", by="beta-pilot", base_version=1)
    # A new version is not retired; retiring from the old version is now stale,
    # except as a replay of the retirement already recorded there.
    with store.batch(run_id="run-4", author="distiller") as b:
        b.put(_edited(), base_version=1)
    with store.snapshot() as snap:
        assert snap.head("acme-renewal").superseded_by is None
    with store.batch(run_id="run-2", author="distiller") as b:
        b.supersede("acme-renewal", by="acme-renewal-2027", base_version=1)
    assert b.result.unchanged == ["acme-renewal"]
    with pytest.raises(NoteVersionConflictError):
        with store.batch(run_id="run-5", author="distiller") as b:
            b.supersede("beta-pilot", by="acme-renewal-2027", base_version=7)
    with pytest.raises(NoteStoreError, match="stored version"):
        with store.batch(run_id="run-6", author="distiller") as b:
            b.supersede("beta-pilot", by="acme-renewal-2027", base_version=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_stored_state_is_content_not_an_effective_state(target, backend):
    """A put with state superseded and no proof bindings is stored as written,
    and the reader's rules still read it as proposed, exactly as for a file."""
    store = open_note_store(target(backend))
    _seed(store)
    with store.batch(run_id="run-2", author="distiller") as b:
        b.put(_note(state="superseded", superseded=True), base_version=1)
    with store.snapshot() as snap:
        head = snap.head("acme-renewal")
        assert head.state == "superseded" and head.note().superseded is True
        assert effective_state(head.note()) == "proposed"


@pytest.mark.parametrize("backend", BACKENDS)
def test_tables_are_append_only(target, backend):
    store = open_note_store(target(backend))
    _seed(store)
    if backend == "sqlite":
        conn = sqlite3.connect(store.path)
        for sql in ("UPDATE remembrancer_note_versions SET markdown = 'x'",
                    "DELETE FROM remembrancer_note_sources", "DELETE FROM remembrancer_note_stamps",
                    "UPDATE remembrancer_notes SET first_version_id = 9"):
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                conn.execute(sql)
        conn.close()
    else:
        psql = find_pg_binary("psql", store.bin_dir)
        for sql in ("UPDATE remembrancer_note_versions SET markdown = 'x'",
                    "DELETE FROM remembrancer_note_sources",
                    "TRUNCATE remembrancer_note_stamps CASCADE",
                    "UPDATE remembrancer_notes SET first_version_id = 9"):
            res = subprocess.run([psql, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-d", store.dsn,
                                  "-c", sql], capture_output=True, text=True)
            assert res.returncode != 0 and "append-only" in res.stderr, (sql, res.stderr)


# ─── Markdown parity with the file-backed reader ─────────────────────────────

HAND_WRITTEN = """---
type: decision
name: hand-written-note
description: Written by hand, fields out of order
acl:
  - team-synthetic
domain: company
updated: 2026-11-30
provenance: [git:abc123, slack:C0SYNTH/1]
state: verified
confidence: {"score":0.9,"level":"high","sources":2}
---
Body with a line separator inside, and a [[relates:acme-renewal]] link.
"""


def _corpus(root: Path):
    context = root / "context"
    files = {
        "customers/acme-renewal.md": _note(confidence=CONF_A).to_markdown(),
        "prospect/pilots/beta-pilot.md": _note(
            "beta-pilot", "Beta.", domain="prospect", project="pilots",
            structured={"kind": "deal", "stage": "pilot"},
            source_lineages=["gmail:synthetic-thread-1"]).to_markdown(),
        "company/hand-written-note.md": HAND_WRITTEN,
    }
    for rel, text in files.items():
        path = context / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return context, files


def _reader_view(context_dir):
    return {n.name: (n.to_markdown(), os.path.relpath(n.path, context_dir))
            for n in load_notes(str(context_dir))}


@pytest.mark.parametrize("backend", BACKENDS)
def test_markdown_import_export_matches_the_file_reader(target, backend, tmp_path):
    context, files = _corpus(tmp_path / "src")
    store = open_note_store(target(backend))
    # The hand-written note is stored in the reader's canonical form, so the
    # import says so, and refuses unless asked to normalize.
    with pytest.raises(NoteStoreError, match="hand-written-note"):
        import_markdown(store, str(context), run_id="import-0", author="import")
    with store.snapshot() as snap:
        assert snap.names() == []
    result = import_markdown(store, str(context), run_id="import-1", author="import",
                             allow_normalize=True)
    assert result.normalized == ["hand-written-note"]
    assert sorted(n for n, _ in result.versions) == [
        "acme-renewal", "beta-pilot", "hand-written-note"]
    out = tmp_path / "export" / "context"
    with store.snapshot() as snap:
        written = snap.export_markdown(str(out))
        assert snap.head("hand-written-note").provenance == ["git:abc123", "slack:C0SYNTH/1"]
        assert snap.head("beta-pilot").source_lineages == ["gmail:synthetic-thread-1"]
    assert len(written) == 3
    # What the reader sees is identical, note for note and path for path.
    assert _reader_view(out) == _reader_view(context)
    # Canonical files come back byte for byte.
    for rel in ("customers/acme-renewal.md", "prospect/pilots/beta-pilot.md"):
        assert (out / rel).read_text(encoding="utf-8") == files[rel]
    # Re-importing the export changes nothing.
    again = import_markdown(store, str(out), run_id="import-2", author="import")
    assert again.batch_id is None and len(again.unchanged) == 3 and again.normalized == []
    with pytest.raises(NoteStoreError, match="not empty"):
        with store.snapshot() as snap:
            snap.export_markdown(str(out))


def test_import_names_frontmatter_keys_it_would_drop(tmp_path):
    context = tmp_path / "context" / "customers"
    context.mkdir(parents=True)
    canonical = _note().to_markdown()
    extra = canonical.replace("---\n", "---\ncustom_field: kept-by-hand\nverified_by: someone\n", 1)
    (context / "acme-renewal.md").write_text(extra, encoding="utf-8")
    store = SQLiteNoteStore(str(tmp_path / "s.sqlite3"))
    with pytest.raises(NoteStoreError, match=r"acme-renewal \(drops custom_field, verified_by\)"):
        import_markdown(store, str(tmp_path / "context"), run_id="i", author="import")
    result = import_markdown(store, str(tmp_path / "context"), run_id="i", author="import",
                             allow_normalize=True)
    assert result.normalized == ["acme-renewal"]
    with store.snapshot() as snap:
        stored = snap.head("acme-renewal").to_markdown()
    assert stored == canonical and "custom_field" not in stored


@pytest.mark.parametrize("bad, match", [
    (_note(name="Bad Name"), "note name"),
    (_note(domain="../escape"), "unsafe domain"),
    (_note(domain="not-a-domain"), "unsupported domain"),
    (_note(type="memo"), "unsupported type"),
    (_note(state="approved"), "unsupported state"),
    (_note(superseded=True), "needs state: superseded"),
    (_note(project="a/b"), "unsafe project"),
    (_note(description="two\nlines"), "round-trip"),
    (_note(body="nul\x00byte"), "NUL"),
])
def test_unsafe_or_lossy_notes_are_refused(tmp_path, bad, match):
    store = SQLiteNoteStore(str(tmp_path / "s.sqlite3"))
    with pytest.raises(NoteStoreError, match=match):
        with store.batch(run_id="r", author="a") as b:
            b.put(bad, base_version=0)


# ─── Backup and restore on a clean instance ──────────────────────────────────

def _build_history(store):
    _seed(store)
    with store.batch(run_id="run-2", author="remembrancer_remember:dana", committed_at=T0) as b:
        b.put(_edited(), base_version=1)
        b.put(_note("acme-renewal-2027", "Acme 2027 terms."), base_version=0)
    with store.batch(run_id="run-3", author="confidence", committed_at=T0) as b:
        b.put(_edited(confidence=CONF_B), base_version=2)
    with store.batch(run_id="run-4", author="distiller", committed_at=T0) as b:
        b.supersede("acme-renewal", by="acme-renewal-2027", base_version=2)


def _observed(store, export_dir):
    with store.snapshot() as snap:
        export = sorted(snap.export_markdown(str(export_dir)))
        return {
            "digest": snap.digest(),
            "history": {n: snap.history(n) for n in snap.names()},
            "cited": snap.cited_by("gmail:synthetic-2"),
            "supersessions": snap.supersessions(),
            "markdown": {os.path.relpath(p, export_dir): Path(p).read_bytes() for p in export},
        }


@pytest.mark.parametrize("source, dest", [("sqlite", "sqlite"), ("postgres", "postgres"),
                                          ("sqlite", "postgres"), ("postgres", "sqlite")])
def test_dump_restores_on_a_clean_instance(target, tmp_path, source, dest):
    store = open_note_store(target(source))
    _build_history(store)
    with store.snapshot() as snap:
        info = snap.dump(str(tmp_path / "notes.dump"))
    assert info["counts"]["remembrancer_note_versions"] == 4
    assert info["counts"]["remembrancer_note_supersessions"] == 1
    clean = open_note_store(target(dest, clean=True))
    restored = restore_dump(str(tmp_path / "notes.dump"), clean)
    assert restored["digest"] == info["digest"]
    expected = _observed(store, tmp_path / "a")
    actual = _observed(clean, tmp_path / "b")
    assert actual == expected
    assert expected["cited"] == ["acme-renewal"]   # the retired head keeps its evidence
    # Restore refuses a store that already holds notes.
    with pytest.raises(NoteStoreError, match="not empty"):
        restore_dump(str(tmp_path / "notes.dump"), clean)
    # The restored store keeps working: the next version follows the restored ids.
    with clean.batch(run_id="run-5", author="distiller") as b:
        b.put(_note("acme-renewal-2027", "Acme 2027 terms, signed."), base_version=1)
    assert b.result.versions == [("acme-renewal-2027", 2)]


# Hyphenated names, the normal case under [a-z0-9-]: code points put "-" before
# letters, while en_US.UTF-8 ignores it on the first pass ("foobar" < "foo-baz").
COLLATION_NAMES = ["a-b", "ab", "foo-bar", "foo-baz", "foobar"]


def _collation_history(store):
    with store.batch(run_id="c-1", author="distiller", committed_at=T0) as b:
        for name in COLLATION_NAMES:
            b.put(_note(name, f"Synthetic {name}."), base_version=0)
    with store.batch(run_id="c-2", author="distiller", committed_at=T0) as b:
        b.supersede("foo-baz", by="foobar", base_version=1)
        b.supersede("foo-bar", by="foobar", base_version=1)
        b.supersede("a-b", by="ab", base_version=1)


@pytest.mark.parametrize("source, dest", [("sqlite", "postgres-locale"),
                                          ("postgres-locale", "sqlite"),
                                          ("postgres-locale", "postgres")])
def test_restore_does_not_depend_on_text_collation(target, tmp_path, source, dest):
    store = open_note_store(target(source))
    _collation_history(store)
    clean = open_note_store(target(dest, clean=True))
    with store.snapshot() as snap:
        info = snap.dump(str(tmp_path / "notes.dump"))
    restored = restore_dump(str(tmp_path / "notes.dump"), clean)
    assert restored["digest"] == info["digest"]
    assert _observed(clean, tmp_path / "b") == _observed(store, tmp_path / "a")
    # The premise: the en_US.UTF-8 database really orders these names otherwise.
    locale_store = store if source == "postgres-locale" else clean
    with locale_store.snapshot() as snap:
        server_order = [r[0] for r in snap._reader.rows(
            "SELECT name FROM remembrancer_notes ORDER BY name")]
    assert sorted(server_order) == sorted(COLLATION_NAMES)
    assert server_order != sorted(COLLATION_NAMES), server_order


def _with_options(spec, **options):
    if isinstance(spec, str):
        backend, _, path = spec.partition(":")
        spec = {"backend": backend, "path": path}
    return {**spec, **options}


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_writer_stuck_behind_a_held_lock_gets_a_store_error(target, backend):
    """A writer that stops while holding the write lock must not block the next
    one forever: after its timeout the next writer gets NoteStoreError (not a
    raw driver error, and not a version conflict)."""
    spec = target(backend)
    _seed(open_note_store(spec))
    holder = open_note_store(spec)
    inside, release = threading.Event(), threading.Event()
    outcome = []

    def pause(_tx):
        inside.set()
        release.wait(30)

    holder._before_commit = pause

    def hold():
        with holder.batch(run_id="run-holder", author="holder") as b:
            b.put(_note(body="Holder edit."), base_version=1)
        outcome.append(b.result.versions)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert inside.wait(30)
        option = "busy_timeout_s" if backend == "sqlite" else "lock_timeout_s"
        waiter = open_note_store(_with_options(spec, **{option: 0.5}))
        with pytest.raises(NoteStoreError, match="locked|lock timeout") as caught:
            with waiter.batch(run_id="run-waiter", author="waiter") as b:
                b.put(_note(body="Waiter edit."), base_version=1)
        assert not isinstance(caught.value, NoteVersionConflictError)
    finally:
        release.set()
        thread.join(60)
    assert outcome == [[("acme-renewal", 2)]]


def test_postgres_sessions_are_bounded(target):
    spec = _with_options(target("postgres"), lock_timeout_s=2, statement_timeout_s=3,
                         idle_timeout_s=0.5)
    store = open_note_store(spec)
    with store.snapshot() as snap:
        settings = snap._reader.rows(
            "SELECT current_setting('lock_timeout') AS l, "
            "current_setting('statement_timeout') AS s, "
            "current_setting('idle_in_transaction_session_timeout') AS i")
    assert settings == [("2s", "3s", "500ms")]
    # A snapshot left idle past its bound is ended by the server, and the next
    # read says so as a NoteStoreError.
    with pytest.raises(NoteStoreError):
        with store.snapshot() as snap:
            time.sleep(1.5)
            snap.names()
    with pytest.raises(NoteStoreError, match="positive"):
        open_note_store(_with_options(target("postgres"), lock_timeout_s=0))


def test_tampered_dump_is_refused(target, tmp_path):
    store = open_note_store(target("sqlite"))
    _seed(store)
    with store.snapshot() as snap:
        snap.dump(str(tmp_path / "n.dump"))
    data = (tmp_path / "n.dump").read_text(encoding="utf-8")
    (tmp_path / "n.dump").write_text(data.replace("Acme renewed", "Acme REFUSED"),
                                     encoding="utf-8")
    with pytest.raises(NoteStoreError, match="file hash"):
        restore_dump(str(tmp_path / "n.dump"), open_note_store(target("sqlite")))
    # A manifest rewritten to the new file hash still fails on the row digest.
    manifest = json.loads(Path(manifest_path(str(tmp_path / "n.dump"))).read_text())
    import hashlib
    manifest["file_sha256"] = hashlib.sha256((tmp_path / "n.dump").read_bytes()).hexdigest()
    Path(manifest_path(str(tmp_path / "n.dump"))).write_text(json.dumps(manifest))
    with pytest.raises(NoteStoreError, match="row digest"):
        restore_dump(str(tmp_path / "n.dump"), open_note_store(target("sqlite")))


def test_restore_rolls_back_when_the_loaded_rows_differ(target, tmp_path, monkeypatch):
    from remembrancerlib.store import notes_sqlite
    store = open_note_store(target("sqlite"))
    _build_history(store)
    with store.snapshot() as snap:
        snap.dump(str(tmp_path / "n.dump"))
    real_insert = notes_sqlite._SqliteReader.insert

    def lossy_insert(self, table, rows):     # a backend that silently drops a row
        real_insert(self, table, rows[:-1] if table == "remembrancer_note_stamps" else rows)

    monkeypatch.setattr(notes_sqlite._SqliteReader, "insert", lossy_insert)
    clean = open_note_store(target("sqlite", clean=True))
    with pytest.raises(NoteStoreError, match="does not match its dump manifest"):
        restore_dump(str(tmp_path / "n.dump"), clean)
    monkeypatch.undo()
    with clean.snapshot() as snap:
        assert snap.digest() == rows_digest({})      # nothing of the restore remains


def test_export_refuses_paths_outside_the_target_and_slug_collisions(target, tmp_path):
    from remembrancerlib.store.notes import TABLES, read_dump, write_dump
    store = open_note_store(target("sqlite"))
    stem = "a" * 80
    with store.batch(run_id="r", author="a") as b:
        b.put(_note(stem + "-one"), base_version=0)
        b.put(_note(stem + "-two"), base_version=0)
    with pytest.raises(NoteStoreError, match="same file"):
        with store.snapshot() as snap:
            snap.export_markdown(str(tmp_path / "collide"))
    # A crafted dump whose domain column climbs out of the export directory.
    _seed(store_b := open_note_store(target("sqlite")))
    with store_b.snapshot() as snap:
        tables = snap.tables()
    idx = TABLES["remembrancer_note_versions"].index("domain")
    tables["remembrancer_note_versions"] = [
        tuple("../../escape" if i == idx else v for i, v in enumerate(row))
        for row in tables["remembrancer_note_versions"]]
    write_dump(tables, str(tmp_path / "evil.dump"))
    evil = open_note_store(target("sqlite"))
    restore_dump(str(tmp_path / "evil.dump"), evil)
    with pytest.raises(NoteStoreError, match="outside"):
        with evil.snapshot() as snap:
            snap.export_markdown(str(tmp_path / "out" / "context"))
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("backend", BACKENDS)
def test_query_arguments_are_bound_not_spliced(target, backend):
    store = open_note_store(target(backend))
    ref = "slack:C0'SYNTH/1"
    with store.batch(run_id="r", author="a") as b:
        b.put(_note(provenance=(ref,)), base_version=0)
    with store.snapshot() as snap:
        assert snap.cited_by(ref) == ["acme-renewal"]
        assert snap.cited_by("x' OR '1'='1") == []
        if backend == "postgres":
            with pytest.raises(NoteStoreError, match="backslash"):
                snap.cited_by("a\\b")


def test_sqlite_native_backup_restores_on_a_clean_file(target, tmp_path):
    store = open_note_store(target("sqlite"))
    _build_history(store)
    copy_path = tmp_path / "clean" / "restored.sqlite3"
    copy_path.parent.mkdir()
    dest = sqlite3.connect(copy_path)
    store._conn.backup(dest)
    dest.close()
    restored = SQLiteNoteStore(str(copy_path))
    assert _observed(restored, tmp_path / "b") == _observed(store, tmp_path / "a")


def test_postgres_native_dump_restores_on_a_clean_instance(target, tmp_path, pg_clean_cluster):
    store = open_note_store(target("postgres"))
    _build_history(store)
    pg_dump = find_pg_binary("pg_dump", store.bin_dir)
    pg_restore = find_pg_binary("pg_restore", store.bin_dir)
    archive = tmp_path / "notes.pgdump"
    subprocess.run([pg_dump, "--format=custom", "--no-owner", "--file", str(archive),
                    "--dbname", store.dsn], check=True, capture_output=True)
    name = _new_db(pg_clean_cluster)
    clean_dsn = _dsn(pg_clean_cluster, name)
    subprocess.run([pg_restore, "--no-owner", "--exit-on-error", "--single-transaction",
                    "--dbname", clean_dsn, str(archive)], check=True, capture_output=True)
    restored = open_note_store({"backend": "postgres", "dsn": clean_dsn,
                                "bin_dir": pg_clean_cluster["bin_dir"]})
    assert _observed(restored, tmp_path / "b") == _observed(store, tmp_path / "a")
    with pytest.raises(NoteVersionConflictError):      # the restored store still guards bases
        with restored.batch(run_id="late", author="distiller") as b:
            b.put(_note(body="Stale writer."), base_version=1)


# ─── Opt-in wiring ───────────────────────────────────────────────────────────

def test_default_is_the_file_corpus_and_specs_resolve():
    assert open_note_store(None) is None and open_note_store("files") is None
    assert note_store_target("sqlite:/x/n.sqlite3") == ("sqlite", "/x/n.sqlite3")
    assert note_store_target({"backend": "pg", "dsn": "dbname=n"}) == ("postgres", "dbname=n")
    for bad in ("sqlite", {"backend": "sqlite"}, {"backend": "mysql", "target": "x"}, 3):
        with pytest.raises(ValueError):
            note_store_target(bad)


def test_postgres_dsn_with_password_is_refused():
    with pytest.raises(ValueError, match="password"):
        open_note_store("postgres:host=/tmp dbname=n password=synthetic")


def test_batch_needs_run_id_and_author(tmp_path):
    store = SQLiteNoteStore(str(tmp_path / "s.sqlite3"))
    for run_id, author in (("", "a"), ("r", " "), (None, "a")):
        with pytest.raises(NoteStoreError):
            store.batch(run_id=run_id, author=author).__enter__()
    with pytest.raises(NoteStoreError, match="twice"):
        with store.batch(run_id="r", author="a") as b:
            b.put(_note(), base_version=0)
            b.put(_note(), base_version=0)


def test_a_new_sqlite_store_is_readable_by_its_owner_only(tmp_path):
    """It holds restricted notes and the approval queue, which the files keep at 0600."""
    path = tmp_path / "notes.db"
    old = os.umask(0o022)
    try:
        open_note_store({"backend": "sqlite", "path": str(path)}).close()
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o600
