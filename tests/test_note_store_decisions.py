"""Suppression, trust and verification decisions kept in the note store.

One synthetic workspace per test, its notes in a SQLite or PostgreSQL note
store, with ``retrieval.decisions: "store"``.  Identities:

* ``alice`` is a trust approver holding ``team-red``;
* ``bob`` holds ``team-red`` and wrote ``red-held-deal`` and
  ``pub-harbor-hours`` (``by:bob``), but approves nothing;
* ``carol`` is an approver holding only ``team-blue``: she cannot read the
  restricted notes;
* ``dave`` holds ``team-red`` but neither wrote the notes nor approves;
* ``mallory`` is unmapped.

``red-held-deal`` carries a mandatory-review hold (``customer-deal``), so it is
hidden until a content-bound approval exists.  Reads go through the normal
entry points (``retrieve.query.search`` / ``get_note``).  All notes are
synthetic.  PostgreSQL runs in disposable clusters (helpers from
``test_note_store``); a host without the binaries skips those cases.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import textwrap
import threading
from contextlib import closing
from pathlib import Path

import pytest

from remembrancerlib import Note
from remembrancerlib.event_store import find_pg_binary
from remembrancerlib.store import notes as notes_module
from remembrancerlib.store.decisions import (DecisionBindingError, DecisionConflictError,
                                      DecisionDraft, decision_state, decisions)
from remembrancerlib.store.notes import NoteVersionConflictError, open_note_store, restore_dump
from remembrancerlib.verification import apply_governance_hold, verification_content_fingerprint
from retrieve import query as q
from retrieve import store_decisions, store_search
from tests.test_note_store import REMEMBRANCER_DIR, _dsn, _new_db, _start_cluster, _stop_cluster

BACKENDS = ["sqlite", "postgres"]


@pytest.fixture(scope="module")
def pg_decisions_cluster():
    cluster = _start_cluster(54358)
    yield cluster
    _stop_cluster(cluster)


@pytest.fixture(scope="module")
def pg_decisions_clean_cluster():
    cluster = _start_cluster(54359)
    yield cluster
    _stop_cluster(cluster)


@pytest.fixture
def spec_for(request):
    counter = iter(range(1000))

    def factory(backend, clean=False):
        if backend == "sqlite":
            return f"sqlite:state/notes-{next(counter)}.sqlite3"
        cluster = request.getfixturevalue(
            "pg_decisions_clean_cluster" if clean else "pg_decisions_cluster")
        return {"backend": "postgres", "dsn": _dsn(cluster, _new_db(cluster)),
                "bin_dir": cluster["bin_dir"]}
    return factory


@pytest.fixture(autouse=True)
def no_full_access(monkeypatch):
    # The conftest grants an anonymous caller everything; a deployment does not.
    monkeypatch.delenv("REMEMBRANCER_ALLOW_FULL_ACCESS", raising=False)


# ─── Synthetic workspace ─────────────────────────────────────────────────────

def _note(name, description, body, *, acl=(), provenance=("by:bob",)):
    return Note(name=name, description=description, type="reference", domain="company",
                acl=list(acl), provenance=list(provenance), updated="2026-12-01",
                state="proposed", body=body)


def _held():
    note = _note("red-held-deal", "Walrus deal draft", "The walrus deal closes in March.",
                 acl=["team-red"])
    apply_governance_hold(note, "customer-deal")
    return note


NOTES = [
    _held(),
    _note("pub-harbor-hours", "Harbor office hours", "The harbor office opens at nine."),
    _note("red-plan", "Red plan", "The red plan uses the harbor.", acl=["team-red"],
          provenance=("ev:red-1",)),
]


def _config(root: Path, spec, decisions="store") -> None:
    retrieval = {"query_log": False, "note_store": spec}
    if decisions is not None:
        retrieval["decisions"] = decisions
    (root / "config.json").write_text(json.dumps({
        "identities": {"alice": ["team-red"], "bob": ["team-red"], "carol": ["team-blue"],
                       "dave": ["team-red"]},
        "trust": {"approver_identities": ["alice", "carol"],
                  "hide_verification_failures": True},
        "retrieval": retrieval}), encoding="utf-8")


def _workspace(tmp_path: Path, spec, *, name="ws") -> Path:
    root = tmp_path / name
    (root / "state").mkdir(parents=True)
    _config(root, spec)
    store = _store(root)
    try:
        with store.batch(run_id="seed", author="test") as batch:
            for note in NOTES:
                batch.put(note, base_version=0)
    finally:
        store.close()
    store_search.refresh(str(root))
    return root


def _store(root: Path):
    cfg = json.loads((root / "config.json").read_text())
    return store_search.open_configured_store(cfg, str(root), create=True)


def _rows(root: Path) -> dict[str, int]:
    store = _store(root)
    try:
        with store.snapshot() as snap:
            tables = snap.tables()
    finally:
        store.close()
    return {t: len(rows) for t, rows in tables.items()}


def _log(root: Path):
    store = _store(root)
    try:
        with store.snapshot() as snap:
            return decisions(snap)
    finally:
        store.close()


def _head(root: Path, name: str):
    store = _store(root)
    try:
        with store.snapshot() as snap:
            return snap.head(name)
    finally:
        store.close()


def _names(rows) -> set[str]:
    return {row["name"] for row in rows}


def _promote(root, identity, *, base_version=1, name="red-held-deal", **kw):
    return store_decisions.transition(str(root), name, "promote", identity,
                                      base_version=base_version, **kw)


# ─── Who may decide ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_denied_identities_write_nothing(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    before = _rows(root)
    # Suppression: reader + writer grant + (author or approver).
    for identity, name in (("mallory", "pub-harbor-hours"), (None, "pub-harbor-hours"),
                           ("carol", "red-plan"),      # approver who cannot read it
                           ("dave", "red-plan"),       # reader, not author or approver
                           ("dave", "pub-harbor-hours")):
        out = store_decisions.suppress(str(root), name, identity, base_version=1)
        assert out["ok"] is False, (identity, name, out)
    # Trust: approver role + ACL grant, as retrieve.query._transition.
    for identity in ("bob", "dave", "carol", "mallory", None):
        out = _promote(root, identity)
        assert out["ok"] is False, (identity, out)
    assert _rows(root) == before
    # The allowed ones.
    assert store_decisions.suppress(str(root), "pub-harbor-hours", "bob", base_version=1)["ok"]
    assert store_decisions.suppress(str(root), "red-plan", "alice", base_version=1)["ok"]
    assert _promote(root, "alice")["ok"]
    log = _log(root)
    assert [(d.kind, d.name, d.action, d.actor) for d in log] == [
        ("suppression", "pub-harbor-hours", "suppress", "bob"),
        ("suppression", "red-plan", "suppress", "alice"),
        ("trust", "red-held-deal", "promote", "alice")]
    assert log[0].evidence["authority"] == "author" and log[1].evidence["authority"] == "approver"


def test_a_transition_without_the_signing_credential_writes_nothing(tmp_path, spec_for,
                                                                     monkeypatch):
    root = _workspace(tmp_path, spec_for("sqlite"))
    before = _rows(root)
    monkeypatch.delenv("REMEMBRANCER_APPROVAL_PRIVATE_KEY")
    with pytest.raises(PermissionError, match="signing credential"):
        _promote(root, "alice")
    assert _rows(root) == before


# ─── Suppressed or unapproved notes stay hidden ──────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_suppressed_and_unapproved_notes_stay_hidden(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    r = str(root)
    # Held: hidden from its own team until approved.
    assert "red-held-deal" not in _names(q.search("walrus deal", "alice", root=r))
    assert q.get_note("red-held-deal", "alice", root=r) is None
    assert "pub-harbor-hours" in _names(q.search("harbor", "dave", root=r))

    assert _promote(root, "alice", reason="checked the contract")["ok"]
    store_search.refresh(r)   # the approved version is a new version
    assert "red-held-deal" in _names(q.search("walrus deal", "alice", root=r))
    read = q.get_note("red-held-deal", "alice", root=r)
    assert read is not None and read["note_version"]["version"] == 2
    # Still hidden from an identity that cannot read it.
    assert q.get_note("red-held-deal", "carol", root=r) is None

    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)["ok"]
    for identity in ("bob", "dave", "mallory"):
        assert "pub-harbor-hours" not in _names(q.search("harbor", identity, root=r))
        assert q.get_note("pub-harbor-hours", identity, root=r) is None
    # The tombstone lives in the store, not in state/.
    assert not (root / "state" / "suppressed.json").exists()
    # refresh takes the store's tombstones out of the index-key corpus.
    store_search.refresh(r)
    store = _store(root)
    try:
        with store.snapshot() as snap:
            scope = snap._reader.rows("SELECT value FROM remembrancer_note_search_meta "
                                      "WHERE key = 'keys_scope'")
    finally:
        store.close()
    assert json.loads(scope[0][0]) == ["pub-harbor-hours"]

    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1,
                                    restore=True)["ok"]
    assert "pub-harbor-hours" in _names(q.search("harbor", "dave", root=r))


@pytest.mark.parametrize("backend", BACKENDS)
def test_store_decisions_replace_the_files_not_add_to_them(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    r = str(root)
    (root / "state" / "suppressed.json").write_text(json.dumps(["pub-harbor-hours"]))
    # The file tombstone does not apply: the store holds the decisions.
    assert "pub-harbor-hours" in _names(q.search("harbor", "dave", root=r))
    _config(root, json.loads((root / "config.json").read_text())["retrieval"]["note_store"],
            decisions=None)
    # With decisions in files (the default), the same file tombstone hides it.
    assert "pub-harbor-hours" not in _names(q.search("harbor", "dave", root=r))


def test_store_decisions_need_a_store_and_a_known_value(tmp_path):
    root = tmp_path / "ws"
    (root / "state").mkdir(parents=True)
    _config(root, None, decisions="store")
    for call in (lambda: q.search("harbor", "alice", root=str(root)),
                 lambda: q.search_full_scan("harbor", "alice", root=str(root)),
                 lambda: q.get_note("pub-harbor-hours", "alice", root=str(root))):
        with pytest.raises(ValueError, match="note_store is not set"):
            call()
    with pytest.raises(ValueError, match="'files' or 'store'"):
        store_decisions.decisions_source({"retrieval": {"decisions": "db"}})
    assert store_decisions.decisions_source({}) == "files"


# ─── A decision lands on the version it reviewed ─────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_decision_binds_the_version_it_reviewed(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    r = str(root)
    store = _store(root)
    try:
        edited = _held()
        edited.body = "The walrus deal closes in April."
        apply_governance_hold(edited, "customer-deal")
        with store.batch(run_id="edit", author="distiller") as batch:
            batch.put(edited, base_version=1)
    finally:
        store.close()
    before = _rows(root)
    # The approver reviewed version 1; the head is now version 2.
    out = _promote(root, "alice", base_version=1)
    assert out["ok"] is False and out["stale"] is True
    assert _rows(root) == before

    # The store refuses a stale reviewed version itself, not only the caller.
    store = _store(root)
    try:
        with pytest.raises(NoteVersionConflictError):
            with store.batch(run_id="stale", author="alice") as batch:
                batch.decide(DecisionDraft(kind="suppression", name="red-held-deal",
                                           action="suppress", actor="alice", evidence={},
                                           base_version=1))
    finally:
        store.close()
    assert _rows(root) == before

    assert _promote(root, "alice", base_version=2)["ok"]
    [decision] = _log(root)
    store = _store(root)
    try:
        with store.snapshot() as snap:
            reviewed, approved = snap.version("red-held-deal", 2), snap.version("red-held-deal", 3)
    finally:
        store.close()
    assert decision.reviewed_version_id == reviewed.version_id
    assert decision.version_id == approved.version_id
    assert decision.content_fingerprint == verification_content_fingerprint(approved.note())
    assert decision.evidence["content_fingerprint"] == decision.content_fingerprint
    store_search.refresh(r)
    assert q.get_note("red-held-deal", "alice", root=r)["note_version"]["version"] == 3

    # New content keeps the approval block but not the approval.
    store = _store(root)
    try:
        changed = approved.note()
        changed.body = "The walrus deal closes in May."
        with store.batch(run_id="edit-2", author="distiller") as batch:
            batch.put(changed, base_version=3)
        # A decision may not name content its version does not hold.
        with pytest.raises(DecisionBindingError):
            with store.batch(run_id="forge", author="distiller") as batch:
                batch.decide(DecisionDraft(
                    kind="verification", name="red-held-deal", action="verified",
                    actor="verifier", evidence={"note": "red-held-deal"}, base_version=4,
                    content_fingerprint=decision.content_fingerprint))
    finally:
        store.close()
    store_search.refresh(r)
    assert q.get_note("red-held-deal", "alice", root=r) is None
    assert "red-held-deal" not in _names(q.search("walrus deal", "alice", root=r))


# ─── Duplicates replay safely ────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_duplicate_decisions_replay_safely(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    r = str(root)
    first = _promote(root, "alice", reason="ok")
    after_first = _rows(root)
    again = _promote(root, "alice", reason="ok")
    assert first["ok"] and again["ok"] and again["replayed"] and again["seq"] == first["seq"]
    assert _rows(root) == after_first
    # Another request on the approved version is a new transition, and
    # verified -> verified is not one (as on the files).
    out = _promote(root, "alice", base_version=2, reason="again")
    assert out["ok"] is False and "invalid trust transition" in out["reason"]
    assert _rows(root) == after_first

    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)["seq"]
    out = store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)
    assert out["ok"] and out["seq"] is None      # already suppressed: nothing recorded
    assert [d.kind for d in _log(root)] == ["trust", "suppression"]

    out = store_decisions.record_verification(r, "pub-harbor-hours", base_version=1,
                                              status="verified", audit_id="a1", actor="cove")
    again = store_decisions.record_verification(r, "pub-harbor-hours", base_version=1,
                                                status="verified", audit_id="a1",
                                                actor="cove")
    assert out["seq"] and again["seq"] is None

    # The same id with other content is refused, and refuses its whole batch.
    store = _store(root)
    try:
        draft = dict(kind="suppression", name="red-plan", action="suppress", actor="alice",
                     evidence={"reason": "x"}, decision_id="request-7")
        with store.batch(run_id="a", author="alice") as batch:
            batch.decide(DecisionDraft(**draft))
        with store.batch(run_id="b", author="alice") as batch:
            batch.decide(DecisionDraft(**draft))
        assert batch.result.replayed == ["request-7"] and not batch.result.decisions
        before = _rows(root)
        with pytest.raises(DecisionConflictError):
            with store.batch(run_id="c", author="alice") as batch:
                batch.decide(DecisionDraft(**{**draft, "name": "pub-harbor-hours",
                                              "decision_id": "request-8"}))
                batch.decide(DecisionDraft(**{**draft, "evidence": {"reason": "y"}}))
        assert _rows(root) == before
    finally:
        store.close()


# ─── Guards behind the authorization rule ────────────────────────────────────
# Each test below covers one guard in retrieve/store_decisions.py or
# remembrancerlib/store that the tests above do not reach.

def _put(root: Path, *notes) -> None:
    store = _store(root)
    try:
        with store.batch(run_id="extra", author="test") as batch:
            for note in notes:
                head = None
                with store.snapshot() as snap:
                    head = snap.head(note.name)
                batch.put(note, base_version=head.version if head else 0)
    finally:
        store.close()


def test_a_suppressed_note_cannot_change_trust(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    assert store_decisions.suppress(str(root), "red-held-deal", "bob", base_version=1)["ok"]
    before = _rows(root)
    out = _promote(root, "alice")
    assert out["ok"] is False and "suppressed" in out["reason"], out
    assert _rows(root) == before


def test_a_transition_refuses_unsafe_links_and_supersession(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    r = str(root)
    _put(root,
         _note("pub-red-link", "Red link", "Ask about [[red-plan]]."),
         _note("pub-missing-target", "Missing", "[[supersedes:no-such-note]] replaced."),
         _note("pub-harbor-hours-v2", "Harbor hours v2",
               "[[supersedes:pub-harbor-hours]] The harbor office opens at ten."))
    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)["ok"]
    before = _rows(root)
    # A public note may not name a restricted one (forward_link_validation_error).
    out = _promote(root, "alice", name="pub-red-link")
    assert out["ok"] is False and "would reveal restricted target" in out["reason"], out
    # Promotion activates supersession edges: the target must exist ...
    out = _promote(root, "alice", name="pub-missing-target")
    assert out["ok"] is False and "missing or ambiguous" in out["reason"], out
    # ... and a suppressed target is missing, as load_notes skips it on the files.
    out = _promote(root, "alice", name="pub-harbor-hours-v2")
    assert out["ok"] is False and "missing or ambiguous" in out["reason"], out
    assert _rows(root) == before
    # Restored, the same promotion goes through: the tombstone was the reason.
    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1,
                                    restore=True)["ok"]
    assert _promote(root, "alice", name="pub-harbor-hours-v2")["ok"]


def test_the_corpus_sees_approved_notes_as_approved(tmp_path, spec_for):
    # x supersedes y.  Once x is approved, y is historical: z may not take it
    # over again, but w may supersede x.  Both answers need x's approval,
    # which lives in the store's trust log, bound onto the corpus the
    # supersession check reads.
    root = _workspace(tmp_path, spec_for("sqlite"))
    _put(root, _note("x-note", "X", "[[supersedes:y-note]] X holds."),
         _note("y-note", "Y", "Y holds."),
         _note("z-note", "Z", "[[supersedes:y-note]] Z holds."),
         _note("w-note", "W", "[[supersedes:x-note]] W holds."))
    assert _promote(root, "alice", name="x-note")["ok"]
    before = _rows(root)
    out = _promote(root, "alice", name="z-note")
    assert out == {"ok": False, "reason": "supersession target 'y-note' is not current"}, out
    assert _rows(root) == before
    assert _promote(root, "alice", name="w-note")["ok"]


def test_a_transition_on_other_reviewed_content_is_stale(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    before = _rows(root)
    out = _promote(root, "alice", expected_content_fingerprint="0" * 64)
    assert out["ok"] is False and out["stale"] is True, out
    assert _rows(root) == before
    reviewed = verification_content_fingerprint(_head(root, "red-held-deal").note())
    assert _promote(root, "alice", expected_content_fingerprint=reviewed)["ok"]


def test_demote_leaves_a_skipped_verdict_for_reverification(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    assert _promote(root, "alice")["ok"]
    out = store_decisions.transition(str(root), "red-held-deal", "demote", "alice",
                                     base_version=2, reason="recheck")
    assert out["ok"] and out["state"] == "proposed", out
    verdict = _head(root, "red-held-deal").note().confidence["verification"]
    assert verdict["status"] == "skipped"
    assert verdict["reason"] == "human-demoted-for-reverification"


def test_a_trust_row_that_fails_its_own_schema_is_not_recorded(tmp_path, spec_for,
                                                               monkeypatch):
    from remembrancerlib import verification

    root = _workspace(tmp_path, spec_for("sqlite"))
    before = _rows(root)
    sign = verification.sign_human_trust_row

    def sign_badly(*args, **kwargs):
        row, approval = sign(*args, **kwargs)
        return {**row, "signature": "A" * len(row["signature"])}, approval

    monkeypatch.setattr(verification, "sign_human_trust_row", sign_badly)
    with pytest.raises(ValueError, match="signed journal schema"):
        _promote(root, "alice")
    assert _rows(root) == before


def test_record_verification_refuses_auto_approval_and_malformed_rows(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    r = str(root)
    before = _rows(root)
    # Auto-approval's config and ACL gates live on the file path only.
    with pytest.raises(notes_module.NoteStoreError, match="auto-approval"):
        store_decisions.record_verification(r, "pub-harbor-hours", base_version=1,
                                            status="verified", audit_id="a1", actor="cove",
                                            fields={"method": "auto-approve"})
    # A row the file journal would reject is never recorded: it would fail
    # the whole replayed journal closed.
    with pytest.raises(notes_module.NoteStoreError, match="audit schema"):
        store_decisions.record_verification(r, "pub-harbor-hours", base_version=1,
                                            status="verified", audit_id="", actor="cove")
    assert _rows(root) == before
    assert "pub-harbor-hours" in _names(q.search("harbor", "dave", root=r))


def test_a_required_verification_journal_fails_closed_while_empty(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    r = str(root)
    assert q.get_note("pub-harbor-hours", "dave", root=r) is not None
    cfg = json.loads((root / "config.json").read_text())
    cfg["trust"]["verification_audit_required"] = True
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    # As a missing required state/verification.jsonl: nothing is answerable.
    assert q.get_note("pub-harbor-hours", "dave", root=r) is None
    assert "pub-harbor-hours" not in _names(q.search("harbor", "dave", root=r))


def test_a_batch_tracks_the_effect_of_its_own_decisions(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    store = _store(root)
    try:
        def draft(action):
            return DecisionDraft(kind="suppression", name="red-plan", action=action,
                                 actor="alice", evidence={}, only_if_effective=True)

        with store.batch(run_id="flip", author="alice") as batch:
            for action in ("suppress", "restore", "restore"):
                batch.decide(draft(action))
        assert len(batch.result.decisions) == 2 and len(batch.result.no_effect) == 1
        with store.snapshot() as snap:
            assert decision_state(snap).suppressed == frozenset()
    finally:
        store.close()


def test_one_batch_may_not_record_a_decision_id_twice(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    before = _rows(root)
    store = _store(root)
    try:
        draft = DecisionDraft(kind="suppression", name="red-plan", action="suppress",
                              actor="alice", evidence={}, decision_id="request-9")
        refused = None
        try:
            with store.batch(run_id="twice", author="alice") as batch:
                batch.decide(draft)
                batch.decide(DecisionDraft(kind="suppression", name="red-plan",
                                           action="restore", actor="alice", evidence={},
                                           decision_id="request-9"))
        except Exception as exc:  # noqa: BLE001 - the type is asserted below
            refused = exc
    finally:
        store.close()
    assert isinstance(refused, notes_module.NoteStoreError), refused
    assert "recorded twice in one batch" in str(refused)
    assert _rows(root) == before


def test_a_suppression_on_a_stale_version_is_reported_stale(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    edited = next(n for n in NOTES if n.name == "pub-harbor-hours")
    edited = _note(edited.name, edited.description, "The harbor office opens at ten.")
    _put(root, edited)
    before = _rows(root)
    out = store_decisions.suppress(str(root), "pub-harbor-hours", "bob", base_version=1)
    assert out == {"ok": False, "stale": True,
                   "reason": "the note changed after review; reload and review again"}
    assert _rows(root) == before


def test_timeline_and_graph_honour_a_suppression_in_the_store(
        tmp_path, spec_for, monkeypatch):
    # The note's file stays in context/ and state/ holds no tombstone: only
    # the store hides it.
    import mcp.server as mcp_server
    from remembrancerlib import write_note

    root = _workspace(tmp_path, spec_for("sqlite"))
    r = str(root)
    spec = json.loads((root / "config.json").read_text())["retrieval"]["note_store"]
    harbor = _note("pub-harbor-hours", "Harbor office hours", "The harbor office opens at nine.")
    harbor.entities = ["org:harbor"]
    write_note(harbor, str(root / "context"))
    monkeypatch.setattr(mcp_server, "ROOT", r)
    monkeypatch.setattr(mcp_server, "_iter_events_safe", lambda *a, **k: [])

    def timeline() -> set:
        out = mcp_server._do_timeline("org:harbor", "dave", 20, root=r)
        return {row.get("name") for row in out["events"] if row.get("kind") == "note"}

    def evidence() -> set:
        return set(mcp_server._notes_by_evidence_key({"team-red"}))

    # No store configured: the files are the corpus and the note is served (control).
    _config(root, None, decisions=None)
    assert (timeline(), evidence()) == ({"pub-harbor-hours"}, {"pub-harbor-hours"})
    # The store holds the decisions and has suppressed the note: neither serves it.
    _config(root, spec, decisions="store")
    assert "pub-harbor-hours" in evidence()
    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)["ok"]
    assert timeline() == set()
    assert "pub-harbor-hours" not in evidence()


# ─── Concurrent and interrupted writes ───────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_concurrent_decisions_keep_one_gap_free_order(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    errors: list[BaseException] = []
    rounds = 6

    def writer(actor):
        try:
            store = _store(root)
            try:
                for i in range(rounds):
                    with store.batch(run_id=f"{actor}-{i}", author=actor) as batch:
                        batch.decide(DecisionDraft(
                            kind="suppression", name=f"{actor}-entry", actor=actor,
                            action="suppress" if i % 2 == 0 else "restore",
                            evidence={"i": i}, decision_id=f"{actor}-{i}"))
            finally:
                store.close()
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(a,)) for a in ("w1", "w2", "w3")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=200)
    assert not errors
    log = _log(root)
    assert [d.seq for d in log] == list(range(1, 3 * rounds + 1))
    for actor in ("w1", "w2", "w3"):
        mine = [d for d in log if d.actor == actor]
        assert [d.decision_id for d in mine] == [f"{actor}-{i}" for i in range(rounds)]
    store = _store(root)
    try:
        with store.snapshot() as snap:
            assert decision_state(snap).suppressed == frozenset()   # each ends on restore
    finally:
        store.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_identical_approvals_at_once_record_one(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    results: list[dict] = []
    # All three pass the replay check and sign before any commits: the two
    # that lose the race must find the winner's decision, not report stale.
    from remembrancerlib import verification
    barrier = threading.Barrier(3, timeout=60)
    sign = verification.sign_human_trust_row

    def sign_together(*args, **kwargs):
        row = sign(*args, **kwargs)
        barrier.wait()
        return row

    def approve():
        results.append(_promote(root, "alice", reason="same request"))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(verification, "sign_human_trust_row", sign_together)
        threads = [threading.Thread(target=approve) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=200)
    assert len(results) == 3 and all(r["ok"] for r in results), results
    assert len({r["seq"] for r in results}) == 1
    assert [d.kind for d in _log(root)] == ["trust"]
    assert _head(root, "red-held-deal").version == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_failure_before_commit_leaves_neither_version_nor_decision(tmp_path, spec_for,
                                                                    backend, monkeypatch):
    root = _workspace(tmp_path, spec_for(backend))
    before = _rows(root)
    seen = {}

    def fail(tx):
        seen["decisions"] = tx.rows("SELECT count(*) FROM remembrancer_note_decisions")[0][0]
        raise OSError("disk went away mid-transition")

    monkeypatch.setattr(notes_module.NoteStore, "_before_commit", staticmethod(fail))
    with pytest.raises(OSError, match="mid-transition"):
        _promote(root, "alice")
    assert seen["decisions"] == 1    # the decision row was in the transaction
    monkeypatch.setattr(notes_module.NoteStore, "_before_commit", None)
    assert _rows(root) == before
    assert q.get_note("red-held-deal", "alice", root=str(root)) is None
    assert _promote(root, "alice")["ok"]    # not wedged


_CHILD = textwrap.dedent("""
    import json, os, sys
    sys.path.insert(0, sys.argv[1])
    from remembrancerlib.store import notes
    from retrieve import store_decisions
    def die(self, tx):
        print(tx.rows("SELECT count(*) FROM remembrancer_note_decisions")[0][0], flush=True)
        os._exit(9)
    notes.NoteStore._before_commit = die
    store_decisions.transition(sys.argv[2], "red-held-deal", "promote", "alice",
                               base_version=1)
""")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_process_killed_before_commit_leaves_nothing(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    before = _rows(root)
    proc = subprocess.run([sys.executable, "-c", _CHILD, REMEMBRANCER_DIR, str(root)],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 9, proc.stderr
    assert int(proc.stdout.strip()) == 1
    assert _rows(root) == before
    assert _promote(root, "alice")["ok"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_decision_table_is_append_only(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    assert _promote(root, "alice")["ok"]
    store = _store(root)
    try:
        sqls = ("UPDATE remembrancer_note_decisions SET action = 'demote'",
                "DELETE FROM remembrancer_note_decisions")
        if backend == "sqlite":
            conn = sqlite3.connect(store.path)
            for sql in sqls:
                with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                    conn.execute(sql)
            conn.close()
        else:
            psql = find_pg_binary("psql", store.bin_dir)
            for sql in sqls + ("TRUNCATE remembrancer_note_decisions",):
                res = subprocess.run([psql, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-d",
                                      store.dsn, "-c", sql], capture_output=True, text=True)
                assert res.returncode != 0 and "append-only" in res.stderr, (sql, res.stderr)
    finally:
        store.close()


# ─── Restore on a clean instance ─────────────────────────────────────────────

def _history(root: Path) -> None:
    r = str(root)
    assert _promote(root, "alice", reason="approved")["ok"]
    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)["ok"]
    assert store_decisions.suppress(r, "red-plan", "alice", base_version=1)["ok"]
    assert store_decisions.suppress(r, "red-plan", "alice", base_version=1, restore=True)["ok"]
    assert store_decisions.record_verification(r, "red-plan", base_version=1, status="flagged",
                                               audit_id="cove-1", actor="cove")["ok"]
    store_search.refresh(r)


def _observed(root: Path) -> dict:
    r = str(root)
    return {
        "effective": store_decisions.effective_decisions(r),
        "search": {i: sorted(_names(q.search("harbor walrus red plan", i, root=r)))
                   for i in ("alice", "bob", "dave", "mallory")},
        "reads": {(i, n): q.get_note(n, i, root=r) is not None
                  for i in ("alice", "dave") for n in ("red-held-deal", "pub-harbor-hours",
                                                       "red-plan")},
    }


@pytest.mark.parametrize("source, dest", [("sqlite", "sqlite"), ("sqlite", "postgres"),
                                          ("postgres", "sqlite"), ("postgres", "postgres")])
def test_restore_gives_the_same_effective_decisions(tmp_path, spec_for, source, dest):
    root = _workspace(tmp_path, spec_for(source))
    _history(root)
    expected = _observed(root)
    assert expected["effective"]["suppressed"] == ["pub-harbor-hours"]
    assert expected["effective"]["verification"] == {
        "red-plan": ["flagged", expected["effective"]["verification"]["red-plan"][1], "cove-1"]}
    assert expected["reads"][("alice", "red-held-deal")] is True
    assert expected["reads"][("alice", "red-plan")] is False      # flagged verdict hides it
    dump = tmp_path / "decisions.dump"
    store = _store(root)
    try:
        with store.snapshot() as snap:
            snap.dump(str(dump))
    finally:
        store.close()

    restored = tmp_path / "restored"
    (restored / "state").mkdir(parents=True)
    _config(restored, spec_for(dest, clean=True))
    store = _store(restored)
    try:
        restore_dump(str(dump), store)
    finally:
        store.close()
    store_search.refresh(str(restored))
    assert _observed(restored) == expected
    assert [(d.seq, d.decision_id) for d in _log(restored)] == \
        [(d.seq, d.decision_id) for d in _log(root)]


# ─── Cutover from the file workspace ─────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_import_from_files_gives_the_files_decisions(tmp_path, spec_for, backend):
    from remembrancerlib import write_note
    from remembrancerlib.verification_audit import append_verification_audit_record

    root = tmp_path / "ws"
    (root / "state").mkdir(parents=True)
    spec = spec_for(backend)
    _config(root, spec, decisions=None)            # files are the source of truth
    for note in NOTES:
        write_note(note, str(root / "context"))
    _config(root, None, decisions=None)
    assert q.promote("red-held-deal", "alice", root=str(root))["ok"]
    (root / "state" / "suppressed.json").write_text(json.dumps(["Pub Harbor Hours"]))
    plan = next(n for n in NOTES if n.name == "red-plan")
    assert append_verification_audit_record(
        {"note": "red-plan", "status": "flagged", "audit_id": "cove-9",
         "content_fingerprint": verification_content_fingerprint(plan)},
        str(root / "state" / "verification.jsonl"))
    _config(root, spec, decisions="store")
    store = _store(root)
    try:
        notes_module.import_markdown(store, str(root / "context"), run_id="import",
                                     author="test")
    finally:
        store.close()
    store_search.refresh(str(root))

    assert store_decisions.compare_with_files(str(root))["equal"] is False
    assert store_decisions.main(["--root", str(root), "status"]) == 1
    assert store_decisions.main(["--root", str(root), "import", "--run-id", "cutover-1"]) == 0
    assert store_decisions.compare_with_files(str(root)) == {"equal": True, "differs": []}
    assert store_decisions.main(["--root", str(root), "status"]) == 0
    assert len(_log(root)) == 3
    again = store_decisions.import_file_decisions(str(root), run_id="cutover-2")
    assert again["recorded"] == 0
    # The imported approval is the file's signed row, bound to the stored head.
    [trust] = [d for d in _log(root) if d.kind == "trust"]
    assert trust.version_id == _head(root, "red-held-deal").version_id
    # Served from the store, the same notes answer as from the files.
    r = str(root)
    from_store = {(i, n): q.get_note(n, i, root=r) is not None
                  for i in ("alice", "dave") for n in ("red-held-deal", "pub-harbor-hours",
                                                       "red-plan")}
    _config(root, None, decisions=None)
    from_files = {(i, n): q.get_note(n, i, root=r) is not None
                  for i in ("alice", "dave") for n in ("red-held-deal", "pub-harbor-hours",
                                                       "red-plan")}
    assert from_store == from_files
    assert from_files[("alice", "red-held-deal")] and not from_files[("dave", "pub-harbor-hours")]
    # A row already imported keeps its recorded binding when the note moves on.
    _config(root, spec, decisions="store")
    store = _store(root)
    try:
        edited = _head(root, "red-held-deal").note()
        edited.body = "The walrus deal closes in June."
        with store.batch(run_id="edit", author="distiller") as batch:
            batch.put(edited, base_version=_head(root, "red-held-deal").version)
    finally:
        store.close()
    assert store_decisions.import_file_decisions(r, run_id="cutover-3")["recorded"] == 0


def test_an_untrustworthy_file_journal_is_not_imported(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    journal = root / "state" / "trust_audit.jsonl"
    journal.write_text('{"note": "red-held-deal", "action": "promote"}\n')
    journal.chmod(0o600)
    before = _rows(root)
    with pytest.raises(notes_module.NoteStoreError, match="not trustworthy"):
        store_decisions.import_file_decisions(str(root), run_id="cutover")
    assert _rows(root) == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_import_is_refused_once_the_store_decides(tmp_path, spec_for, backend):
    root = _workspace(tmp_path, spec_for(backend))
    r = str(root)
    tombstones = root / "state" / "suppressed.json"
    tombstones.write_text(json.dumps(["red-plan"]))
    assert store_decisions.import_file_decisions(r, run_id="cutover-1")["recorded"] == 1
    # While the store holds only imports, a re-run catches up with state/.
    tombstones.write_text(json.dumps([]))
    assert store_decisions.import_file_decisions(r, run_id="cutover-2")["recorded"] == 1
    tombstones.write_text(json.dumps(["red-plan"]))
    assert store_decisions.import_file_decisions(r, run_id="cutover-3")["recorded"] == 1
    # Then the store decides on its own: state/ is no longer the source.
    assert store_decisions.suppress(r, "pub-harbor-hours", "bob", base_version=1)["ok"]
    before = _rows(root)
    with pytest.raises(notes_module.NoteStoreError, match="did not record"):
        store_decisions.import_file_decisions(r, run_id="cutover-4")
    assert _rows(root) == before
    assert store_decisions.effective_decisions(r)["suppressed"] == ["pub-harbor-hours",
                                                                    "red-plan"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("restore", [True, False], ids=["restore", "no-op"])
def test_import_rechecks_snapshot_when_store_decides(
    tmp_path, spec_for, backend, restore, monkeypatch
):
    root = _workspace(tmp_path, spec_for(backend))
    r = str(root)
    tombstones = root / "state" / "suppressed.json"
    tombstones.write_text(json.dumps(["red-plan"]))
    assert store_decisions.import_file_decisions(r, run_id="initial")["recorded"] == 1
    if restore:
        tombstones.write_text("[]")

    # Commit on an independent connection after file import has planned its
    # batch, just before the transaction that would restore red-plan.
    commit = notes_module.NoteBatch.commit
    after_writer = []

    def interleave(batch):
        if batch.run_id == "racing-import":
            result = store_decisions.suppress(
                r, "pub-harbor-hours", "bob", base_version=1
            )
            assert result["ok"]
            after_writer.append(_rows(root))
        return commit(batch)

    monkeypatch.setattr(notes_module.NoteBatch, "commit", interleave)
    with pytest.raises(NoteVersionConflictError, match="changed during derivation"):
        store_decisions.import_file_decisions(r, run_id="racing-import")
    assert after_writer == [_rows(root)]
    assert store_decisions.effective_decisions(r)["suppressed"] == [
        "pub-harbor-hours",
        "red-plan",
    ]
    with pytest.raises(notes_module.NoteStoreError, match="did not record"):
        store_decisions.import_file_decisions(r, run_id="retry")
    assert after_writer == [_rows(root)]


# ─── Governance journals ───────────────────────────────────────────

def _write_journal(root: Path, name: str, raw: bytes) -> None:
    path = root / "state" / f"{name}.jsonl"
    path.touch(mode=0o600)
    path.write_bytes(raw)


def test_a_batch_takes_only_whole_lines_of_a_known_journal(tmp_path, spec_for):
    with closing(open_note_store(f"sqlite:{tmp_path}/journal.sqlite3")) as store:
        with store.batch(run_id="r", author="test") as batch:
            for name, line in (("trust_audit", "{}"), ("approval_queue", '{"a":1}\n{"b":2}'),
                               ("approval_queue", " "), ("approval_queue", '{"a":"\x00"}')):
                with pytest.raises(notes_module.NoteStoreError):
                    batch.journal(name, line)
            batch.journal("approval_queue", '{"a":1}')
        with store.snapshot() as snap:
            assert snap.journal("approval_queue") == b'{"a":1}\n'


@pytest.mark.parametrize("name", notes_module.JOURNALS)
def test_a_malformed_file_journal_is_not_imported(tmp_path, spec_for, name):
    root = _workspace(tmp_path, spec_for("sqlite"))
    _write_journal(root, name, b'{"not":"a row"}\n')
    before = _rows(root)
    with pytest.raises(notes_module.NoteStoreError, match=f"{name} journal is not trustworthy"):
        store_decisions.import_file_decisions(str(root), run_id="import")
    assert _rows(root) == before


def test_journals_import_once_and_refuse_other_rows(tmp_path, spec_for):
    root = _workspace(tmp_path, spec_for("sqlite"))
    rows = [json.dumps({"id": "aq_1", "event": "enqueued", "ts": "2026-12-01T00:00:00Z",
                        "note": "red-plan"}) + "\n",
            json.dumps({"id": "aq_1", "event": "approved", "ts": "2026-12-02T00:00:00Z",
                        "actor": "alice"}) + "\n"]
    first, both = rows[0].encode(), "".join(rows).encode()
    _write_journal(root, "approval_queue", first)
    run = lambda: store_decisions.import_file_decisions(str(root), run_id="i")  # noqa: E731
    assert [run()["journal_rows"], run()["journal_rows"]] == [1, 0]
    _write_journal(root, "approval_queue", both)       # the file moved on: only its new row
    assert run()["journal_rows"] == 1
    _write_journal(root, "approval_queue", first)      # the file is behind: nothing
    assert run()["journal_rows"] == 0
    assert store_decisions.export_to_files(str(root))["journal_rows"]["approval_queue"] == 1
    assert (root / "state/approval_queue.jsonl").read_bytes() == both
    _write_journal(root, "approval_queue", first.replace(b"red-plan", b"pub-harbor-hours"))
    for refused in (run, lambda: store_decisions.export_to_files(str(root))):
        with pytest.raises(notes_module.NoteStoreError, match="different rows"):
            refused()


@pytest.mark.parametrize("name", notes_module.JOURNALS)
def test_a_malformed_stored_journal_is_not_exported(tmp_path, spec_for, name):
    root = _workspace(tmp_path, spec_for("sqlite"))
    with closing(_store(root)) as store, store.batch(run_id="r", author="test") as batch:
        batch.journal(name, '{"not":"a row"}')
    with pytest.raises(notes_module.NoteStoreError, match=f"{name} journal is not trustworthy"):
        store_decisions.export_to_files(str(root))
    assert not (root / f"state/{name}.jsonl").exists()


# ─── Older schema versions ────────────────────────────────────────────────────────

def _refused_delete(store, table: str) -> str:
    """What the database itself answers to a DELETE from outside the store."""
    if store.backend == "sqlite":
        with closing(sqlite3.connect(store.path)) as conn, \
                pytest.raises(sqlite3.DatabaseError) as refused:
            conn.execute(f"DELETE FROM {table}")
        return str(refused.value)
    done = subprocess.run(
        [find_pg_binary("psql", store.bin_dir), "-X", "-q", "-v", "ON_ERROR_STOP=1",
         "-d", store.dsn, "-c", f"DELETE FROM {table}"], capture_output=True, text=True)
    assert done.returncode != 0
    return done.stderr


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_older_store_gains_the_tables_it_lacks(tmp_path, spec_for, backend, version,
                                                  monkeypatch):
    from remembrancerlib.store import notes_postgres, notes_sqlite

    spec = spec_for(backend)
    if backend == "sqlite":
        spec = "sqlite:" + str(tmp_path / "old.sqlite3")
    later = [step for step in notes_module.UPGRADES if step[0] > version]
    ddl = notes_module.SCHEMA_TABLES
    for _version, added, _tables in later:
        ddl = ddl.replace(";\n" + added, "")
    added_tables = {table for _v, _ddl, tables in later for table in tables}
    assert not any(table in ddl for table in added_tables)
    old_only = tuple(t for t in notes_module.APPEND_ONLY_TABLES if t not in added_tables)
    with monkeypatch.context() as m:
        for module in (notes_sqlite, notes_postgres):
            m.setattr(module, "SCHEMA_TABLES", ddl)
            m.setattr(module, "SCHEMA_VERSION", version)
            m.setattr(module, "APPEND_ONLY_TABLES", old_only)
        m.setattr(notes_postgres, "_upgrade_sql", lambda: "SELECT 1")
        m.setattr(notes_sqlite.SQLiteNoteStore, "_upgrade", lambda self: None)
        old = open_note_store(spec)
        with old.batch(run_id="v1", author="test") as batch:
            batch.put(NOTES[1], base_version=0)
        old.close()
    store = open_note_store(spec)
    try:
        with store.batch(run_id="v2", author="test") as batch:
            batch.decide(DecisionDraft(kind="suppression", name="pub-harbor-hours",
                                       action="suppress", actor="bob", evidence={},
                                       base_version=1))
            batch.journal("approval_queue", '{"id":"aq_1"}')
        with store.snapshot() as snap:
            assert decision_state(snap).suppressed == {"pub-harbor-hours"}
            assert snap.journal("approval_queue") == b'{"id":"aq_1"}\n'
            assert snap.revision() == (1, 1, 1)
            assert snap.head("pub-harbor-hours").version == 1
        meta = store._read_txn
        with meta() as reader:
            assert reader.rows("SELECT value FROM remembrancer_note_store_meta "
                               "WHERE key = 'schema_version'") == [("3",)]
        for table in sorted(added_tables):   # the append-only rule came with it
            assert "append-only" in _refused_delete(store, table)
    finally:
        store.close()


@pytest.mark.parametrize("version", [1, 2])
def test_an_older_dump_restores(tmp_path, spec_for, version):
    root = _workspace(tmp_path, spec_for("sqlite"))
    store = _store(root)
    dump = tmp_path / "old.dump"
    try:
        with store.snapshot() as snap:
            tables = snap.tables()
    finally:
        store.close()
    assert not tables["remembrancer_note_decisions"] and not tables["remembrancer_note_journal"]
    info = notes_module.write_dump(tables, str(dump))
    # Rewrite the header and manifest as an older dump would hold them.
    lines = dump.read_text().split("\n")
    lines[0] = lines[0].replace('"schema_version": 3', f'"schema_version": {version}')
    assert f'"schema_version": {version}' in lines[0]
    dump.write_text("\n".join(lines))
    manifest = json.loads(Path(notes_module.manifest_path(str(dump))).read_text())
    import hashlib
    manifest["file_sha256"] = hashlib.sha256(dump.read_bytes()).hexdigest()
    manifest["schema_version"] = version
    Path(notes_module.manifest_path(str(dump))).write_text(json.dumps(manifest))
    clean = open_note_store("sqlite:" + str(tmp_path / "clean.sqlite3"))
    try:
        out = restore_dump(str(dump), clean)
    finally:
        clean.close()
    assert out["digest"] == info["digest"]
