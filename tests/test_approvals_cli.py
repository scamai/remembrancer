"""tools/approvals.py: the operator's approve/reject door to the approval queue.

Every case drives the command line (``main``), the entry point an operator
uses, and reads what it leaves on disk: the note file, the queue ledger and
the signed trust journal.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import pytest

import govern
from remembrancerlib import (Note, load_human_trust_audit, load_notes,
                      verification_content_fingerprint, write_note)
from retrieve import query as Q
from tools import approvals as A


def _config(root: Path) -> None:
    (root / "config.json").write_text(json.dumps({
        "identities": {
            "reviewer": ["eng"],        # approver who can read the note
            "second-reviewer": ["eng"],  # another approver who can read it
            "reader": ["eng"],          # can read it, is not an approver
            "ml-approver": ["ml"],      # approver who cannot read an eng note
        },
        "retrieval": {"query_log": False},
        "trust": {"approver_identities": ["reviewer", "second-reviewer", "ml-approver"],
                  "hide_verification_failures": False},
    }), encoding="utf-8")


def _held(root: Path, name: str = "dec-ship-pilot") -> str:
    """A decision note held by govern, as distill leaves it. Returns the item id."""
    note = Note(name=name, description="ship the pilot", domain="company",
                type="decision", state="proposed", acl=["eng"],
                provenance=["by:distill"], body="We decided to ship the pilot.")
    write_note(note, str(root / "context"))
    routed = govern.route(note, govern.RouteMeta(requester="distill"), str(root))
    assert routed["decision"] == govern.APPROVAL, routed
    return routed["id"]


@pytest.fixture
def root(tmp_path):
    _config(tmp_path)
    return tmp_path


def _note_path(root: Path, name: str = "dec-ship-pilot") -> Path:
    [path] = list((root / "context").rglob(f"{name}.md"))
    return path


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def _snapshot(root: Path) -> tuple:
    state = root / "state"
    return (_read(_note_path(root)), _read(state / "approval_queue.jsonl"),
            _read(state / "trust_audit.jsonl"))


def _run(root: Path, *argv: str, capsys) -> tuple[int, dict]:
    rc = A.main(["--root", str(root), *argv, "--json"])
    return rc, json.loads(capsys.readouterr().out)


def _run_no_crash(root: Path, *argv: str, capsys) -> tuple[int, dict]:
    """``_run`` for a fault the CLI must answer with a status, never a traceback."""
    try:
        return _run(root, *argv, capsys=capsys)
    except Exception as exc:   # an escape is the failure under test, not an error
        raise AssertionError(f"tools/approvals.py let {exc!r} escape") from exc


def _queue_rows(root: Path) -> list[dict]:
    raw = (root / "state" / "approval_queue.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in raw.splitlines()]


def _stored(root: Path, name: str = "dec-ship-pilot"):
    return next(n for n in load_notes(str(root / "context")) if n.name == name)


# ─── Approve and reject write the expected receipts ───

def test_approve_signs_the_queued_bytes_and_closes_the_item(root, capsys):
    item_id = _held(root)
    item = govern.get_item(str(root), item_id)

    rc, receipt = _run(root, "approve", "--as", "reviewer", "--item", item_id, capsys=capsys)

    assert rc == A.EXIT_OK
    assert receipt["status"] == "applied" and receipt["ok"] is True
    assert (receipt["note"], receipt["from"], receipt["state"]) == (
        "dec-ship-pilot", "proposed", "verified")
    # The signed journal row binds the exact preimage the item queued, and the
    # verified bytes it wrote.
    row = load_human_trust_audit(str(root)).latest["dec-ship-pilot"]
    assert (row["action"], row["identity"], row["from"], row["to"]) == (
        "promote", "reviewer", "proposed", "verified")
    assert row["expected_existing_sha256"] == item["expected_existing_sha256"]
    assert row["content_fingerprint"] == verification_content_fingerprint(_stored(root))
    assert receipt["trust"]["approval_id"] == row["approval_id"]
    # The queue closes the item, naming the door.
    resolved = govern.get_item(str(root), item_id)
    assert (resolved.get("latest"), resolved.get("last_actor")) == ("approved", "reviewer")
    assert _queue_rows(root)[-1].get("via") == "approvals-cli"
    # The note is verified on disk and a reader can now open it.
    assert _stored(root).state == "verified"
    assert Q.get_note("dec-ship-pilot", "reader", root=str(root))["state"] == "verified"


def test_reject_supersedes_the_note_and_closes_the_item(root, capsys):
    _held(root)

    rc, receipt = _run(root, "reject", "--as", "reviewer", "--note", "dec-ship-pilot",
                       "--reason", "wrong pilot", capsys=capsys)

    assert rc == A.EXIT_OK and receipt["status"] == "applied"
    assert receipt["state"] == "superseded" and receipt["queue_event"] == "rejected"
    row = load_human_trust_audit(str(root)).latest["dec-ship-pilot"]
    assert (row["action"], row["identity"], row["to"], row["reason"]) == (
        "reject", "reviewer", "superseded", "wrong pilot")
    assert govern.pending(str(root), reconcile=False) == []
    assert _stored(root).state == "superseded"
    assert Q.get_note("dec-ship-pilot", "reader", root=str(root)) is None


# ─── A wrong identity changes nothing ───

@pytest.mark.parametrize("command", ["approve", "reject"])
@pytest.mark.parametrize("identity, why", [
    ("reader", "not in trust.approver_identities"),
    ("stranger", "not in trust.approver_identities"),
    ("ml-approver", "not permitted to read this note"),
])
def test_a_wrong_identity_leaves_note_queue_and_audit_unchanged(root, capsys, command,
                                                                identity, why):
    item_id = _held(root)
    before = _snapshot(root)

    rc, result = _run(root, command, "--as", identity, "--item", item_id, capsys=capsys)

    assert rc == A.EXIT_REFUSED and result["ok"] is False
    assert why in result["reason"]
    assert _snapshot(root) == before
    assert [item["id"] for item in govern.pending(str(root), reconcile=False)] == [item_id]


def _commit_without_queue_record(root: Path, item_id: str,
                                 identity: str = "reviewer") -> None:
    """A crash between the signed transition and the queue append."""
    item = govern.get_item(str(root), item_id)
    result = Q.promote("dec-ship-pilot", identity=identity, root=str(root),
                       expected_content_fingerprint=item["content_fingerprint"],
                       expected_existing_sha256=item["expected_existing_sha256"])
    assert result["ok"], result


@pytest.mark.parametrize("identity", ["reader", "ml-approver"])
def test_a_wrong_identity_cannot_even_trigger_the_recovery_append(root, capsys, identity):
    """The role and ACL checks come before the crash-recovery queue write."""
    item_id = _held(root)
    _commit_without_queue_record(root, item_id)
    before = _snapshot(root)

    rc, _result = _run(root, "approve", "--as", identity, "--item", item_id, capsys=capsys)

    assert rc == A.EXIT_REFUSED
    assert _snapshot(root) == before


# ─── Stale, resolved, recovered, busy ───

def test_a_note_changed_after_it_was_queued_is_refused(root, capsys):
    item_id = _held(root)
    path = _note_path(root)
    path.write_text(path.read_text(encoding="utf-8").replace(
        "ship the pilot.", "ship the pilot to everyone."), encoding="utf-8")
    before = _snapshot(root)

    rc, result = _run(root, "approve", "--as", "reviewer", "--item", item_id, capsys=capsys)

    assert rc == A.EXIT_REFUSED and result.get("stale") is True
    assert _snapshot(root) == before
    assert _stored(root).state == "proposed"


def test_an_item_already_resolved_is_refused(root, capsys):
    item_id = _held(root)
    govern.record(str(root), item_id, "rejected", "someone")   # queue only, note untouched
    before = _snapshot(root)

    rc, result = _run(root, "approve", "--as", "reviewer", "--item", item_id, capsys=capsys)

    assert rc == A.EXIT_REFUSED
    assert "already rejected by someone" in result["reason"]
    assert _snapshot(root) == before
    assert _stored(root).state == "proposed"


def test_a_committed_transition_is_recovered_not_signed_twice(root, capsys):
    item_id = _held(root)
    _commit_without_queue_record(root, item_id)
    journal = (root / "state" / "trust_audit.jsonl").read_bytes()

    rc, result = _run(root, "approve", "--as", "reviewer", "--note", "dec-ship-pilot",
                      capsys=capsys)

    assert rc == A.EXIT_OK and result["status"] == "recovered"
    assert (root / "state" / "trust_audit.jsonl").read_bytes() == journal
    last = _queue_rows(root)[-1]
    assert (last["id"], last["event"], last["actor"], last["recovered"]) == (
        item_id, "approved", "reviewer", True)


@pytest.mark.parametrize("command", ["approve", "reject"])
def test_another_approvers_recovered_decision_is_not_reported_as_yours(root, capsys,
                                                                      command):
    """The item closes with the decision the journal proves, but the run is not ok."""
    item_id = _held(root)
    _commit_without_queue_record(root, item_id, identity="second-reviewer")
    journal = (root / "state" / "trust_audit.jsonl").read_bytes()

    rc, result = _run(root, command, "--as", "reviewer", "--item", item_id, capsys=capsys)

    assert rc == A.EXIT_REFUSED
    assert (result["ok"], result["status"]) == (False, "recovered-other")
    assert "already approved by second-reviewer" in result["reason"]
    assert (root / "state" / "trust_audit.jsonl").read_bytes() == journal
    last = _queue_rows(root)[-1]
    assert (last["id"], last["event"], last["actor"], last["recovered"]) == (
        item_id, "approved", "second-reviewer", True)


def test_a_queue_append_failure_after_the_transition_exits_3_until_closed(
        root, capsys, monkeypatch):
    """Exit 3: the signed transition committed, the queue was not updated."""
    item_id = _held(root)
    real_append = govern._append

    def disk_full(*_args, **_kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(govern, "_append", disk_full)
    rc, result = _run_no_crash(root, "approve", "--as", "reviewer", "--item", item_id,
                               capsys=capsys)
    assert rc == A.EXIT_UNRECORDED
    assert (result["ok"], result["status"], result["state"]) == (True, "unrecorded",
                                                                 "verified")
    assert load_human_trust_audit(str(root)).latest["dec-ship-pilot"]["identity"] == "reviewer"
    assert govern.get_item(str(root), item_id)["latest"] == "enqueued"
    journal = (root / "state" / "trust_audit.jsonl").read_bytes()

    # The next run proves the decision from the journal; its own append fails too.
    rc, result = _run_no_crash(root, "approve", "--as", "reviewer", "--item", item_id,
                               capsys=capsys)
    assert rc == A.EXIT_UNRECORDED and result["status"] == "unrecorded"
    assert govern.get_item(str(root), item_id)["latest"] == "enqueued"

    monkeypatch.setattr(govern, "_append", real_append)
    rc, result = _run(root, "approve", "--as", "reviewer", "--item", item_id, capsys=capsys)
    assert rc == A.EXIT_OK and result["status"] == "recovered"
    assert (root / "state" / "trust_audit.jsonl").read_bytes() == journal
    assert govern.get_item(str(root), item_id)["latest"] == "approved"


@pytest.mark.parametrize("argv", [
    ("approve", "--as", "reviewer", "--note", "dec-ship-pilot"),
    ("list", "--as", "reviewer"),
], ids=["decide", "list"])
def test_an_unreadable_queue_is_a_refusal_not_a_traceback(root, capsys, monkeypatch, argv):
    """``_fold`` raises a bare OSError for a ledger over its size bound."""
    _held(root)
    before = _snapshot(root)
    monkeypatch.setattr(govern, "_MAX_QUEUE_BYTES", 16)

    rc, result = _run_no_crash(root, *argv, capsys=capsys)

    assert rc == A.EXIT_REFUSED and result["status"] == "refused"
    assert "approval queue unavailable: ledger exceeds safety bound" in result["reason"]
    assert _snapshot(root) == before


@pytest.mark.parametrize("crashed", [False, True], ids=["open", "committed-unrecorded"])
def test_a_running_pipeline_makes_it_exit_75_and_change_nothing(root, capsys, crashed):
    """The whole decision, the recovery append included, waits for the lock."""
    item_id = _held(root)
    if crashed:
        _commit_without_queue_record(root, item_id)
    before = _snapshot(root)
    fd = os.open(root / "state" / "pipeline.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rc, result = _run(root, "approve", "--as", "reviewer", "--item", item_id,
                          capsys=capsys)
    finally:
        os.close(fd)

    assert rc == A.EXIT_BUSY and result["status"] == "busy"
    assert _snapshot(root) == before


def test_a_note_without_an_open_item_is_refused(root, capsys):
    _held(root)
    rc, result = _run(root, "approve", "--as", "reviewer", "--note", "no-such-note",
                      capsys=capsys)
    assert rc == A.EXIT_REFUSED
    assert "no open approval item" in result["reason"]


# ─── List ───

def test_list_shows_the_approver_what_they_may_read(root, capsys):
    item_id = _held(root)

    rc, listed = _run(root, "list", "--as", "reviewer", capsys=capsys)
    assert rc == A.EXIT_OK
    assert [(row["item"], row["note"], row["current"]) for row in listed["items"]] == [
        (item_id, "dec-ship-pilot", True)]

    rc, hidden = _run(root, "list", "--as", "ml-approver", capsys=capsys)
    assert rc == A.EXIT_OK and hidden["items"] == []

    rc, refused = _run(root, "list", "--as", "reader", capsys=capsys)
    assert rc == A.EXIT_REFUSED and refused["ok"] is False


def test_the_human_output_names_the_outcome(root, capsys):
    item_id = _held(root)
    assert A.main(["--root", str(root), "list", "--as", "reviewer"]) == 0
    assert item_id in capsys.readouterr().out
    assert A.main(["--root", str(root), "approve", "--as", "reviewer",
                   "--item", item_id]) == 0
    assert "[approvals] applied dec-ship-pilot: verified" in capsys.readouterr().out
    assert A.main(["--root", str(root), "reject", "--as", "reader", "--item", item_id]) == 1
    assert ("[approvals] refused: 'reader' is not in trust.approver_identities"
            in capsys.readouterr().out)
