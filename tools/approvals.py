#!/usr/bin/env python3
"""Operator approve/reject for held notes: the command-line door to the approval queue.

``govern.py`` holds high-stakes notes (decisions, restricted labels, outside
authors, customer deal status) in ``state/approval_queue.jsonl``. This tool
lets a configured approver list those items and decide one, through the same
two steps every other door takes:

1. the signed trust transition (``retrieve.query.promote`` / ``reject``),
   bound to the exact bytes the item queued, which appends a signed row to
   ``state/trust_audit.jsonl`` and rewrites the note; then
2. the queue resolution (``govern.record``), which closes the item.

    python3 tools/approvals.py list    --as IDENTITY [--json]
    python3 tools/approvals.py approve --as IDENTITY (--item ID | --note NAME) [--reason TEXT] [--wait] [--json]
    python3 tools/approvals.py reject  --as IDENTITY (--item ID | --note NAME) [--reason TEXT] [--wait] [--json]

Who may decide. ``--as`` must be in ``trust.approver_identities`` and hold a
grant on the note's ACL in ``identities``. The signing key comes from
``REMEMBRANCER_APPROVAL_PRIVATE_KEY`` and must match ``trust.approval_public_key``;
holding that key is what makes a shell user an approver. A refusal -- not an
approver, cannot read the note, the note changed since it was queued, the item
is already resolved, the queue cannot be read -- happens before anything is
written, so the note, the queue and the trust journal are left byte-for-byte
as they were.

One outcome writes without applying the operator's decision. When the signed
journal proves the item was already decided (a transition that committed
before a crash stopped its queue append), the tool closes the item with that
decision instead of signing a second one. If the proven decision is this
identity's own and the same action, the status is ``recovered`` (exit 0);
if it is anyone else's, or the other action, the status is
``recovered-other``: the queue row is appended, the requested decision is not
applied, and the tool exits 1.

The whole decision runs inside one hold of ``state/pipeline.lock``. A pipeline
run holds that lock, so a decision taken during one exits 75 and changes
nothing; ``--wait`` blocks until the run finishes instead.

Exit codes: 0 applied (or found already applied by this identity), 1 refused
or ``recovered-other``, 2 usage, 3 the signed transition committed but the
queue could not be updated (the next ``approve``/``reject`` of the item closes
it), 75 the pipeline is busy.
"""
# With ``retrieval.decisions: "store"`` the notes, the queue and the trust
# journal come from the note-version store, both steps are one database
# transaction, and nothing under ``state/`` or ``context/`` changes. There,
# exit 3 can also mean that only the search index is behind: the next pipeline
# run, or ``retrieve/store_search.py refresh``, brings it up to date.
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import govern  # noqa: E402
from remembrancerlib import PipelineBusyError, load_notes, pipeline_mutation_lock  # noqa: E402
from remembrancerlib import load_human_trust_audit  # noqa: E402
from retrieve import query as Q  # noqa: E402

EXIT_OK, EXIT_REFUSED, EXIT_USAGE, EXIT_UNRECORDED, EXIT_BUSY = 0, 1, 2, 3, 75
#: action -> (the trust transition, the queue event it closes the item with)
_ACTIONS = {
    "approve": (Q.promote, "approved"),
    "reject": (Q.reject, "rejected"),
}
_VIA = "approvals-cli"


# ─── Shared checks ───

def _is_approver(identity: str | None, root: str) -> bool:
    return Q.can_promote(identity, None, Q._load_config(root))


def _refused(reason: str, **extra) -> dict:
    return {"ok": False, "status": "refused", "reason": reason, **extra}


def _queue_unavailable(exc: Exception) -> dict:
    # ``_fold`` raises ApprovalQueueError for an unsafe ledger and a bare
    # OSError for one it cannot read (over the size bound, a short read, a
    # failed lock). Both mean the queue cannot be trusted: one refusal path.
    return _refused(f"approval queue unavailable: {exc}")


#: what the recovery and closing appends may raise (govern.record -> _append)
_APPEND_ERRORS = (OSError, ValueError, govern.ApprovalQueueError)


def _current_note(root: str, name: str):
    """The one current note with this name, or ``None`` (missing, suppressed, ambiguous)."""
    matches = [note for note in load_notes(os.path.join(root, "context")) if note.name == name]
    return matches[0] if len(matches) == 1 else None


def _resolve_item(items: dict[str, dict], *, item_id: str | None,
                  note: str | None) -> tuple[dict | None, str]:
    """Pick the queue item a decision names: by id, or the single open item for a note."""
    if item_id:
        item = items.get(item_id)
        return (item, "") if item is not None else (None, f"no approval item {item_id!r}")
    open_items = [item for item in items.values()
                  if item.get("note") == note and item.get("latest") in govern._BINDING_OPEN]
    if not open_items:
        return None, f"no open approval item for note {note!r}"
    if len(open_items) > 1:
        ids = ", ".join(sorted(str(item.get("id")) for item in open_items))
        return None, f"note {note!r} has {len(open_items)} open items ({ids}); pass --item"
    return open_items[0], ""


def _trust_receipt(root: str, note_name: str, row: dict | None = None) -> dict:
    """The signed trust-journal row the transition just appended, minus the signature."""
    row = row or load_human_trust_audit(root).latest.get(note_name)
    if not isinstance(row, dict):
        return {}
    keep = ("ts", "action", "identity", "from", "to", "approval_id",
            "content_fingerprint", "expected_existing_sha256", "key_id")
    return {key: row.get(key) for key in keep}


# ─── The note-version store ───

def _in_store(root: str, run, *, deciding: bool = False) -> dict | None:
    """``run(workspace, publish)`` on a private projection of the configured
    note store, or ``None`` when this root keeps its notes in files.

    The projection is the file layout, so every check below is the same code.
    Only ``publish`` and the store's own transition write to the store."""
    from contextlib import closing

    from distill.store_writer import project_notes
    from remembrancerlib.store.notes import NoteStoreError
    from retrieve.store_decisions import decisions_source
    from retrieve.store_search import open_configured_store

    cfg = Q._load_config(root)
    if not Q._note_store_configured(cfg):
        return None
    try:
        in_store = decisions_source(cfg) == "store"
        if deciding and not in_store:
            return _refused('deciding on a stored note needs retrieval.decisions: "store"')
        with closing(open_configured_store(cfg, root)) as store, project_notes(
                root, cfg, store, in_store, history=None, author=_VIA) as (context, publish):
            return run(os.path.dirname(context), publish)
    except NoteStoreError as exc:
        return _refused(f"note store unavailable: {exc}")


def _store_transition(store_root: str, action: str):
    """The store's signed transition with the signature of ``Q.promote``."""
    from retrieve.store_decisions import transition_head

    def transition(name, *, root, identity, reason, **expected) -> dict:
        return transition_head(store_root, name, action, identity, reason=reason, via=_VIA,
                               **expected)
    return transition


def _decide_in_store(root: str, event: str, **request) -> dict | None:
    """``_decide_locked`` against the store, or ``None`` on a file root."""
    def run(workspace, publish):
        from remembrancerlib.store.notes import NoteStoreError
        from retrieve.store_search import refresh

        verb = {"approve": "promote", "reject": "reject"}[request["action"]]
        result = _decide_locked(workspace, _store_transition(root, verb), event, **request)
        try:
            if result["status"].startswith("recovered"):
                publish()   # the closing row, appended to the projection so far
            elif result["status"] == "applied":
                refresh(root)
        except (NoteStoreError, OSError) as exc:
            return {**result, "status": "unrecorded",
                    "reason": f"decided, but the store is not up to date: {exc}"}
        return result

    return _in_store(root, run, deciding=True)


# ─── List ───

def list_items(root: str, identity: str) -> dict:
    """Open items whose note ``identity`` may read, newest first. Read-only."""
    root = os.path.abspath(root)
    if not _is_approver(identity, root):
        return _refused(f"{identity!r} is not in trust.approver_identities")
    stored = _in_store(root, lambda workspace, _publish: _list(workspace, identity))
    if stored is not None:
        return stored
    return _list(root, identity)


def _list(root: str, identity: str) -> dict:
    corpus = load_notes(os.path.join(root, "context"))
    grants = Q.grants_for(identity, root)
    by_name: dict[str, list] = {}
    for note in corpus:
        by_name.setdefault(note.name, []).append(note)
    try:
        items = govern.pending(root, reconcile=False)
    except (govern.ApprovalQueueError, OSError) as exc:
        return _queue_unavailable(exc)
    rows = []
    for item in items:
        notes = by_name.get(item.get("note"), [])
        if len(notes) != 1 or not Q.visible(notes[0], grants):
            continue
        exact, _binding = govern.approval_item_matches(item, notes[0], root, corpus=corpus)
        rows.append({
            "item": item.get("id"), "note": item.get("note"), "class": item.get("class"),
            "requester": item.get("requester"), "source": item.get("source"),
            "queued": item.get("ts"), "due": item.get("due"), "latest": item.get("latest"),
            "current": exact,
        })
    return {"ok": True, "status": "listed", "items": rows}


# ─── Decide ───

def decide(root: str, *, action: str, identity: str, item_id: str | None = None,
           note: str | None = None, reason: str = "", wait: bool = False) -> dict:
    """Approve or reject one held note. Returns a receipt; ``ok`` says whether it applied.

    Every refusal returns before any write. The order matters: the approver
    role and the ACL are checked before the queue is touched, so even the
    crash-recovery append below (status ``recovered`` or ``recovered-other``)
    is out of reach of a wrong identity.
    """
    if action not in _ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    if bool(item_id) == bool(note):
        raise ValueError("name exactly one of item_id or note")
    root = os.path.abspath(root)
    if not _is_approver(identity, root):
        return _refused(f"{identity!r} is not in trust.approver_identities")
    transition, event = _ACTIONS[action]
    try:
        with pipeline_mutation_lock(root, blocking=wait):
            stored = _decide_in_store(root, event, action=action, identity=identity,
                                      item_id=item_id, note=note, reason=reason)
            if stored is not None:
                return stored
            return _decide_locked(root, transition, event, action=action, identity=identity,
                                  item_id=item_id, note=note, reason=reason)
    except PipelineBusyError as exc:
        return {"ok": False, "status": "busy", "reason": str(exc)}


def _decide_locked(root: str, transition, event: str, *, action: str, identity: str,
                   item_id: str | None, note: str | None, reason: str) -> dict:
    try:
        items = govern._fold(root)
    except (govern.ApprovalQueueError, OSError) as exc:
        return _queue_unavailable(exc)
    item, why = _resolve_item(items, item_id=item_id, note=note)
    if item is None:
        return _refused(why)
    name = str(item.get("note") or "")
    receipt = {"item": item.get("id"), "note": name, "action": action, "identity": identity}
    current = _current_note(root, name)
    if current is None:
        return _refused(f"note {name!r} is missing, suppressed or ambiguous", **receipt)
    if not Q.visible(current, Q.grants_for(identity, root)):
        return _refused("not permitted to read this note", **receipt)
    latest = item.get("latest")
    if latest not in govern._BINDING_OPEN:
        return _refused(f"item is already {latest} by {item.get('last_actor') or 'someone'}",
                        **receipt)
    # A transition that committed before a crash stopped its queue append is
    # proven from the signed journal and closed, never signed a second time.
    # Closing it with someone else's decision is not this operator's decision.
    recovered = govern._completed_resolution(root, item)
    if recovered is not None:
        same = recovered["event"] == event and recovered["actor"] == identity
        receipt.update({"ok": same, "status": "recovered" if same else "recovered-other",
                        "reason": f"already {recovered['event']} by {recovered['actor']}",
                        "queue_event": recovered["event"],
                        "trust": _trust_receipt(root, name)})
        try:
            govern.record(root, recovered["id"], recovered["event"], recovered["actor"],
                          recovered=True, via=_VIA)
        except _APPEND_ERRORS as exc:
            return {**receipt, "status": "unrecorded",
                    "reason": f"{receipt['reason']}; the queue was not updated: {exc}"}
        return receipt
    # The transition refuses unless the note's bytes are the ones this item
    # queued: approval is consent to what was reviewed, not to the same name.
    reason = reason or f"{event} via tools/approvals.py"
    try:
        result = transition(
            name, identity=identity, reason=reason, root=root,
            expected_content_fingerprint=item.get("content_fingerprint"),
            expected_existing_sha256=item.get("expected_existing_sha256"),
        )
    except PermissionError as exc:
        return _refused(f"approval signing key unavailable: {exc}", **receipt)
    if not result.get("ok"):
        return _refused(str(result.get("reason") or "the transition did not commit"),
                        stale=bool(result.get("stale")), **receipt)
    receipt.update({"from": result.get("from"), "state": result.get("state"),
                    "trust": _trust_receipt(root, name, result.get("trust"))})
    if item["id"] in result.get("queue_closed", ()):   # closed by the transition itself
        return {**receipt, "ok": True, "status": "applied", "queue_event": event}
    try:
        govern.record(root, item["id"], event, identity, via=_VIA)
    except _APPEND_ERRORS as exc:
        return {**receipt, "ok": True, "status": "unrecorded",
                "reason": f"the transition committed but the queue was not updated: {exc}"}
    return {**receipt, "ok": True, "status": "applied", "queue_event": event}


# ─── CLI ───

def _exit_code(result: dict) -> int:
    status = result.get("status")
    if status == "busy":
        return EXIT_BUSY
    if status == "unrecorded":
        return EXIT_UNRECORDED
    return EXIT_OK if result.get("ok") else EXIT_REFUSED


def _print_human(command: str, result: dict) -> None:
    if command == "list" and result.get("ok"):
        rows = result["items"]
        if not rows:
            print("[approvals] nothing awaiting a decision")
        for row in rows:
            flag = "" if row["current"] else "  (note changed since queued)"
            print(f"{row['item']}  {row['note']}  class={row['class']}  "
                  f"queued={row['queued']}  source={row['source']}{flag}")
        return
    target = f" {result['note']}" if result.get("note") else ""
    detail = result.get("state") or result.get("reason") or ""
    print(f"[approvals] {result.get('status')}{target}: {detail}")


def main(argv: list[str] | None = None) -> int:
    # A local, shell-privileged operator tool, like retrieve/query.py's CLI.
    # The approver role, the note's ACL and the signing key still gate a decision.
    os.environ.setdefault("REMEMBRANCER_ALLOW_FULL_ACCESS", "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=ROOT,
                    help="workspace containing config.json, context and state")
    sub = ap.add_subparsers(dest="command", required=True)
    lister = sub.add_parser("list", help="open items the approver may read")
    lister.add_argument("--as", dest="identity", required=True)
    lister.add_argument("--json", action="store_true")
    for command in _ACTIONS:
        parser = sub.add_parser(command, help=f"{command} one held note")
        parser.add_argument("--as", dest="identity", required=True,
                            help="approver identity (trust.approver_identities)")
        target = parser.add_mutually_exclusive_group(required=True)
        target.add_argument("--item", help="approval item id (from `list`)")
        target.add_argument("--note", help="note name with exactly one open item")
        parser.add_argument("--reason", default="")
        parser.add_argument("--wait", action="store_true",
                            help="wait for a running pipeline instead of exiting 75")
        parser.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = os.path.realpath(args.root)
    if not os.path.isdir(root):
        ap.error("--root must name an existing directory")
    if args.command == "list":
        result = list_items(root, args.identity)
    else:
        result = decide(root, action=args.command, identity=args.identity,
                        item_id=args.item, note=args.note, reason=args.reason,
                        wait=args.wait)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        _print_human(args.command, result)
    return _exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
