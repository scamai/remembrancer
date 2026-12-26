#!/usr/bin/env python3
"""Suppression, trust and verification decisions kept in the note store.

OPT-IN.  Nothing here runs unless ``config.json`` sets both
``retrieval.note_store`` and ``retrieval.decisions: "store"``.
Then ``retrieve/store_search.py`` reads tombstones, human trust and verifier
verdicts from the store's decision log (``remembrancerlib.store.decisions``), in the
same database snapshot as the notes it serves, instead of from
``state/suppressed.json``, ``state/trust_audit.jsonl`` and
``state/verification.jsonl``.  The approval queue, source retirements and
producer lifecycles come from the store too: ``remembrancer_note_journal``
holds the lines of ``state/approval_queue.jsonl``,
``state/source_lifecycle.jsonl`` and ``state/producer_lifecycle.jsonl``.

What stays the same as the file workspace:

* Who may decide.  ``suppress`` / ``restore`` need a mapped writer
  who can read the note, holds its ACL, and wrote it (``by:<identity>``) or is
  a trust approver.  ``promote`` /
  ``demote`` / ``reject`` apply ``retrieve.query._transition`` and
  ``authorize_human_trust_identity``: approver role, ACL grant, the same
  allowed transitions, link and supersession checks, and a row signed with
  the approver's credential.  A refused decision writes nothing.
* What a decision means.  The rows are the file journals' rows.  They are
  replayed in ``seq`` order and parsed by the file path's own validators
  (``_parse_human_trust_audit`` with the configured verifier key,
  ``_parse_verification_audit_bytes``, ``audit_with_config``), so the read
  gates (``human_trust_valid``, ``verification_allows_answer``,
  ``auto_approval_valid``) see the same audits.  Any malformed row fails
  closed for the whole journal, as a malformed file does.

What is better than the files: a trust transition and the approved version are
one transaction (the files write the journal, then the note, and recover from
a crash in between), and so is the approval-queue row that closes the item;
every decision names the version it binds; a replay of the same request writes
nothing.

    python3 retrieve/store_decisions.py --root . import --run-id cutover-1   # files -> store, once
    python3 retrieve/store_decisions.py --root . status                      # parity with files
    python3 retrieve/store_decisions.py --root . export                      # store -> state/ (rollback)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from contextlib import closing
from dataclasses import dataclass
from typing import Any

if os.path.dirname(os.path.dirname(os.path.abspath(__file__))) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from remembrancerlib.store.decisions import (DecisionConflictError, DecisionDraft, DecisionState,
                                      decision_by_id, decision_state)
from remembrancerlib.store.notes import (JOURNALS, NoteStoreError, NoteVersionConflictError,
                                  note_store_target)

DECISION_SOURCES = ("files", "store")

__all__ = ["decisions_source", "served_decisions", "suppress", "transition",
           "record_verification", "import_file_decisions", "compare_with_files",
           "export_to_files", "IMPORT_ID_PREFIX"]


# ─── Configuration ───────────────────────────────────────────────────────────

def decisions_source(cfg: dict) -> str:
    """``"files"`` (default) or ``"store"``.

    ``retrieval.decisions: "store"`` without a configured note store, or any
    other value, raises ``ValueError``: decisions kept in a store must never be
    quietly served from the files.
    """
    retrieval = cfg.get("retrieval") or {}
    value = retrieval.get("decisions") if isinstance(retrieval, dict) else None
    if value in (None, "files"):
        return "files"
    if value != "store":
        raise ValueError(f"retrieval.decisions must be 'files' or 'store', got {value!r}")
    if note_store_target(retrieval.get("note_store"))[0] == "files":
        raise ValueError("retrieval.decisions is 'store' but retrieval.note_store is not set")
    return "store"


# ─── Reads ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ServedDecisions:
    """The decisions one store snapshot serves, as the read gates take them."""

    suppressed: set
    human_audit: Any        # remembrancerlib.verification.HumanTrustAudit
    verification_audit: Any  # retrieve.verification.VerificationAudit
    source_audit: Any       # remembrancerlib.source_lifecycle.SourceLifecycleAudit
    producer_audit: Any     # remembrancerlib.producer_lifecycle.ProducerLifecycleAudit
    state: DecisionState


def audits_from_state(state: DecisionState, root: str) -> tuple[Any, Any]:
    """(human trust audit, verification audit) parsed exactly as from files."""
    from remembrancerlib.verification import (HumanTrustAudit, _approval_public_key,
                                       _parse_human_trust_audit)
    from retrieve.verification import (VerificationAudit, _bad_audit,
                                       _parse_verification_audit_bytes,
                                       _verification_audit_required, audit_with_config)

    trust = state.trust_journal()
    human = (_parse_human_trust_audit(trust, _approval_public_key(root)) if trust
             else HumanTrustAudit({}))
    raw = state.verification_journal()
    if raw:
        verification = audit_with_config(_parse_verification_audit_bytes(raw), root)
    elif _verification_audit_required(root):
        verification = _bad_audit()   # as a missing required file
    else:
        verification = audit_with_config(VerificationAudit({}), root)
    return human, verification


def served_decisions(snapshot, root: str) -> ServedDecisions:
    """Read the effective decisions from ``snapshot`` (the snapshot that also
    serves the notes, so a decision and the notes it hides are consistent)."""
    from remembrancerlib import producer_lifecycle, source_lifecycle

    state = decision_state(snapshot)
    human, verification = audits_from_state(state, root)
    return ServedDecisions(
        set(state.suppressed), human, verification,
        source_lifecycle._parse_audit(snapshot.journal("source_lifecycle")),
        producer_lifecycle._parse_audit(snapshot.journal("producer_lifecycle")), state)


# ─── Writes ──────────────────────────────────────────────────────────────────

def _open(root: str):
    from retrieve import query as q
    from retrieve.store_search import open_configured_store

    root = os.path.abspath(root)
    cfg = q._load_config(root)
    if decisions_source(cfg) != "store":
        raise NoteStoreError("retrieval.decisions is not 'store'; decisions stay in state/")
    return root, cfg, open_configured_store(cfg, root)


def _corpus(snapshot, served: ServedDecisions, root: str) -> dict:
    """{name: (note, version)} for every stored head the file reader would load,
    as ``load_notes`` loads them for ``query._transition``: tombstoned names
    skipped, and every lifecycle binding made, with trust bound against the
    store's own audit.  An unbound corpus would show every approved note as
    proposed to the link and supersession checks."""
    from retrieve.store_search import _bound_notes

    heads = [v for v in snapshot.heads() if not served.state.is_suppressed(v.name)]
    return _bound_notes(heads, root, served.verification_audit, served)


def _request_id(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def suppress(root: str, name: str, identity: str | None, *, base_version: int | None,
             restore: bool = False, reason: str = "", run_id: str = "store-decisions") -> dict:
    """Tombstone (or restore) a stored note.

    ``base_version`` is the version the actor saw; a newer head refuses with
    ``stale``.  ``None`` takes the head whose author and label are checked here.
    Suppressing a suppressed note (or restoring a visible one)
    records nothing, as the file set is unchanged by it.
    """
    from retrieve import query as q

    root, cfg, store = _open(root)
    action = "restore" if restore else "suppress"
    try:
        with store.snapshot() as snap:
            head = snap.head(name) if isinstance(name, str) else None
        if head is None:
            return {"ok": False, "reason": f"note {name!r} is missing"}
        note = head.note()
        if not identity:
            return {"ok": False, "reason": "an identity is required"}
        owner = f"by:{identity}" in set(note.provenance or [])
        approver = q.can_promote(identity, note, cfg)
        if not (q.visible(note, q.grants_for(identity, root))
                and q._writer_authorized(identity, list(note.acl or []), root)
                and (owner or approver)):
            return {"ok": False, "reason": "not permitted to modify this note; author "
                                           "ownership or approver role is required"}
        draft = DecisionDraft(
            kind="suppression", name=name, action=action, actor=identity,
            evidence={"reason": str(reason or ""),
                      "authority": "author" if owner else "approver"},
            base_version=head.version if base_version is None else base_version,
            only_if_effective=True)
        try:
            with store.batch(run_id=run_id, author=identity) as batch:
                batch.decide(draft)
        except NoteVersionConflictError:
            return {"ok": False, "stale": True,
                    "reason": "the note changed after review; reload and review again"}
        result = batch.result
        return {"ok": True, "note": name, "action": action,
                "seq": result.decisions[0] if result.decisions else None}
    finally:
        store.close()


def transition(root: str, name: str, action: str, identity: str | None, *,
               base_version: int, reason: str = "",
               expected_content_fingerprint: str | None = None,
               expected_existing_sha256: str | None = None,
               via: str = "store-decisions", run_id: str = "store-decisions") -> dict:
    """``promote`` / ``demote`` / ``reject`` a stored note: ``query._transition``
    on the store.  Writes the transitioned version, its signed decision and,
    for a promote or a reject, the row that closes each open approval item
    holding these bytes (``queue_closed``) in one transaction.  The same
    request (name, reviewed version, action, identity, reason) replayed after
    it committed returns the recorded result and writes nothing."""
    import govern
    from remembrancerlib import effective_state, forward_link_validation_error
    from remembrancerlib.note import set_state
    from remembrancerlib.verification import (_HUMAN_ACTION_STATE, _approval_public_key,
                                       _parse_human_trust_audit, authorize_human_trust_identity,
                                       invalidate_verification, sign_human_trust_row,
                                       verification_content_fingerprint)
    from retrieve import query as q

    if action not in _HUMAN_ACTION_STATE:
        return {"ok": False, "reason": f"unknown trust action {action!r}"}
    target_state = _HUMAN_ACTION_STATE[action]
    root, cfg, store = _open(root)
    decision_id = "trust-" + _request_id(name, base_version, action, identity, reason)
    try:
        def replayed() -> dict | None:
            with store.snapshot() as snap:
                done = decision_by_id(snap, decision_id)
            if done is None:
                return None
            return {"ok": True, "note": name, "state": done.evidence.get("to"),
                    "seq": done.seq, "trust": done.evidence, "replayed": True}

        done = replayed()
        if done:
            return done
        with store.snapshot() as snap:
            head = snap.head(name) if isinstance(name, str) else None
            served = served_decisions(snap, root)
            corpus = _corpus(snap, served, root)
            queue = govern.fold_queue(snap.journal("approval_queue"))
        if head is None or served.state.is_suppressed(name):
            return {"ok": False, "reason": f"note {name!r} not found or suppressed"}
        if head.version != base_version:
            return {"ok": False, "stale": True,
                    "reason": "approval target changed after review; reload and review again"}
        # As on the files, the note under review is the corpus's own object.
        notes = [n for n, _version in corpus.values()]
        note = corpus[name][0]
        if (expected_content_fingerprint is not None
                and expected_content_fingerprint != verification_content_fingerprint(note)):
            return {"ok": False, "stale": True,
                    "reason": "approval target changed after review; reload and review again"}
        existing_sha256 = hashlib.sha256(head.to_markdown().encode("utf-8")).hexdigest()
        if expected_existing_sha256 not in (None, existing_sha256):
            return {"ok": False, "stale": True,
                    "reason": "approval target changed after review; reload and review again"}
        if not q.visible(note, q.grants_for(identity, root)):
            return {"ok": False, "reason": "not permitted to read this note"}
        if not q.can_promote(identity, note, cfg):
            return {"ok": False, "reason": "not permitted to change trust state"}
        try:
            authorize_human_trust_identity(cfg, identity, list(note.acl or []))
        except PermissionError as exc:
            return {"ok": False, "reason": str(exc)}
        link_error = forward_link_validation_error(note, notes)
        if link_error:
            return {"ok": False, "reason": link_error}
        prev = effective_state(note, served.human_audit, served.verification_audit)
        if (prev, target_state) not in {("proposed", "verified"), ("verified", "proposed"),
                                        ("proposed", "superseded")}:
            return {"ok": False, "reason": f"invalid trust transition {prev}->{target_state}"}
        if target_state == "verified":
            error = q._supersession_validation_error(note, notes, q.grants_for(identity, root))
            if error:
                return {"ok": False, "reason": error}
        set_state(note, target_state)
        note.superseded = target_state == "superseded"
        stamp = f"{action}-by:{identity}"
        if stamp not in note.provenance:
            note.provenance = list(note.provenance) + [stamp]
        if action == "demote":
            invalidate_verification(note, reason="human-demoted-for-reverification")
        fingerprint = verification_content_fingerprint(note)
        row, approval = sign_human_trust_row(
            root, action=action, name=name, identity=identity, previous_state=prev,
            target_state=target_state, reason=reason, content_fingerprint=fingerprint,
            expected_existing_sha256=existing_sha256)
        encoded = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        if not _parse_human_trust_audit(encoded, _approval_public_key(root)).trustworthy:
            raise ValueError("human trust row violates the signed journal schema")
        note.approval = approval
        event = {"promote": "approved", "reject": "rejected"}.get(action)
        closed = [item["id"] for item in queue.values()
                  if event and item.get("note") == name
                  and item.get("latest") in govern._BINDING_OPEN
                  and item.get("expected_existing_sha256") in (None, existing_sha256)]
        try:
            with store.batch(run_id=run_id, author=identity) as batch:
                batch.put(note, base_version=base_version)
                batch.decide(DecisionDraft(
                    kind="trust", name=name, action=action, actor=identity, evidence=row,
                    base_version=base_version, content_fingerprint=fingerprint,
                    decision_id=decision_id))
                for item_id in closed:
                    batch.journal("approval_queue", govern._encode(
                        govern.resolution(item_id, event, identity, via=via)
                    ).decode("utf-8").removesuffix("\n"))
        except (NoteVersionConflictError, DecisionConflictError):
            done = replayed()   # a concurrent identical request committed first
            if done:
                return done
            return {"ok": False, "stale": True,
                    "reason": "approval target changed after review; reload and review again"}
        result = batch.result
        return {"ok": True, "note": name, "from": prev, "state": target_state,
                "version": result.versions[0][1], "seq": result.decisions[0],
                "trust": row, "queue_closed": closed}
    finally:
        store.close()


def transition_head(root: str, name: str, action: str, identity: str | None, *,
                    reason: str = "", via: str, **expected) -> dict:
    """:func:`transition` on the note's current version.  A version newer than
    the reviewed one fails the bindings in ``expected``."""
    root, _cfg, store = _open(root)
    with closing(store), store.snapshot() as snap:
        head = snap.head(name) if isinstance(name, str) else None
    if head is None:
        return {"ok": False, "reason": f"note {name!r} not found or suppressed"}
    return transition(root, name, action, identity, reason=reason, base_version=head.version,
                      via=via, run_id=via, **expected)


def record_verification(root: str, name: str, *, base_version: int, status: str,
                        audit_id: str, actor: str, fields: dict | None = None,
                        run_id: str = "store-decisions") -> dict:
    """Record one verifier verdict on the reviewed version.

    The fingerprint is computed from that stored version; a caller cannot
    bind a verdict to other content.  A verdict equal to the note's latest one
    records nothing.  Machine auto-approval (``method: auto-approve``) stays on
    the file path: its config and ACL gates (``authorize_auto_approval``) are
    not reimplemented here, so it is refused.
    """
    from datetime import datetime, timezone
    from remembrancerlib.store.decisions import content_fingerprint_of
    from remembrancerlib.verification import AUTO_APPROVAL_METHOD
    from retrieve.verification import VERIFICATION_STATUSES, _parse_verification_audit_bytes

    extra = dict(fields or {})
    if status not in VERIFICATION_STATUSES:
        raise NoteStoreError(f"unknown verification status {status!r}")
    if extra.get("method") == AUTO_APPROVAL_METHOD:
        raise NoteStoreError("auto-approval is not recorded in the store; use the file path")
    root, _cfg, store = _open(root)
    try:
        with store.snapshot() as snap:
            reviewed = snap.version(name, base_version)
        if reviewed is None:
            raise NoteStoreError(f"note {name!r} has no version {base_version}")
        fingerprint = content_fingerprint_of(reviewed.markdown)
        row = {**extra, "note": name, "status": status, "content_fingerprint": fingerprint,
               "audit_id": audit_id, "actor": actor,
               "ts": extra.get("ts") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        encoded = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        if not _parse_verification_audit_bytes(encoded).trustworthy:
            raise NoteStoreError("verification row violates the audit schema")
        with store.batch(run_id=run_id, author=actor) as batch:
            batch.decide(DecisionDraft(
                kind="verification", name=name, action=status, actor=actor, evidence=row,
                base_version=base_version, content_fingerprint=fingerprint,
                only_if_effective=True))
        result = batch.result
        return {"ok": True, "note": name, "status": status,
                "seq": result.decisions[0] if result.decisions else None}
    finally:
        store.close()


# ─── Cutover: files -> store, and parity ─────────────────────────────────────

def _file_decisions(root: str) -> tuple[set, list[dict], Any]:
    """(tombstones, trust rows in file order, verification audit) from state/.

    Refuses an untrustworthy journal: importing it would hand the store a
    history the file path itself does not honour."""
    from remembrancerlib import load_human_trust_audit, load_suppressed
    from retrieve.verification import load_verification_audit

    suppressed = load_suppressed(root)
    human = load_human_trust_audit(root)
    if not human.trustworthy:
        raise NoteStoreError("state/trust_audit.jsonl is not trustworthy; nothing imported")
    rows: list[dict] = []
    path = os.path.join(root, "state", "trust_audit.jsonl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            rows = [json.loads(line) for line in fh.read().splitlines() if line]
    verification = load_verification_audit(root)
    if not verification.trustworthy:
        raise NoteStoreError("state/verification.jsonl is not trustworthy; nothing imported")
    return suppressed, rows, verification


def read_state_files(root: str, names) -> dict[str, bytes]:
    """The named files under ``state/`` that exist, never through a symlink.  A
    ``.jsonl`` journal must be a private file, as its own reader requires."""
    from remembrancerlib.locks import open_repository_state_directory

    result: dict[str, bytes] = {}
    directory, _created = open_repository_state_directory(root, create=False)
    if directory < 0:
        return result
    try:
        for name in names:
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            except FileNotFoundError:
                continue
            with os.fdopen(fd, "rb") as handle:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    raise NoteStoreError(f"invalid state file {name}")
                if name.endswith(".jsonl") and stat.S_IMODE(info.st_mode) != 0o600:
                    raise NoteStoreError(f"refusing non-private journal {name}")
                result[name] = handle.read()
    finally:
        os.close(directory)
    return result


def _trustworthy(journals: dict[str, bytes]) -> dict[str, bytes]:
    """``journals`` if each one parses for the file path's own reader."""
    import govern
    from remembrancerlib import producer_lifecycle, source_lifecycle

    try:
        govern.fold_queue(journals["approval_queue"])
    except govern.ApprovalQueueError as exc:
        raise NoteStoreError(f"the approval_queue journal is not trustworthy: {exc}") from exc
    for name, module in (("source_lifecycle", source_lifecycle),
                         ("producer_lifecycle", producer_lifecycle)):
        if not module._parse_audit(journals[name]).trustworthy:
            raise NoteStoreError(f"the {name} journal is not trustworthy")
    return journals


def _file_journals(root: str) -> dict[str, bytes]:
    files = read_state_files(root, [f"{name}.jsonl" for name in JOURNALS])
    return {name: files.get(f"{name}.jsonl", b"") for name in JOURNALS}


def journal_rest(name: str, have: bytes, want: bytes) -> list[str]:
    """The lines of ``want`` after ``have``; ``have`` must be its first lines."""
    if not want.startswith(have):
        raise NoteStoreError(
            f"state/{name}.jsonl and the store's {name} journal hold different rows: import "
            "the file, or reconcile a file written after the cutover. Nothing written")
    return want[len(have):].decode("utf-8").split("\n")[:-1]


def _verification_rows(audit) -> dict[str, dict]:
    out = {}
    for name, status in audit.statuses.items():
        row = {"note": name, "status": status}
        if name in (audit.content_fingerprints or {}):
            row["content_fingerprint"] = audit.content_fingerprints[name]
            row["audit_id"] = audit.audit_ids[name]
        out[name] = row
    return out


#: Every decision ``import_file_decisions`` records has an id with this prefix.
IMPORT_ID_PREFIX = "import-"


def import_file_decisions(root: str, *, run_id: str, actor: str = "file-import") -> dict:
    """Make the store's effective decisions equal the file workspace's, in one
    transaction.  A cutover step: it runs only while ``state/`` is still the
    source of truth.

    Refused, writing nothing, once the store holds any decision the import did
    not record (an id without :data:`IMPORT_ID_PREFIX`).  From then on the
    store is the source of truth, and making it equal ``state/`` again would
    restore notes deleted since and put older verdicts back.  Until then a
    re-run writes nothing new, or catches up with what changed in ``state/``:

    * tombstones: one ``suppress`` per entry only in the file, one
      ``restore`` per entry only in the store;
    * trust: every journal row not yet imported, in file order (id = the
      row's hash), bound to the stored head when its fingerprint matches;
    * verification: the latest verdict per note where it differs.  The file
      segments keep the history before the import;
    * approval queue, source retirements, producer lifecycles: every line the
      store lacks, unchanged and in order.  A file that is behind the store
      adds nothing; one that holds other rows is refused.

    The batch rechecks the snapshot revision under the writer lock, even
    if there are no changes. Keep file writers stopped during import.
    """
    import uuid

    root, _cfg, store = _open(root)
    try:
        file_suppressed, trust_rows, verification = _file_decisions(root)
        file_journals = _trustworthy(_file_journals(root))
        from remembrancerlib.store.decisions import content_fingerprint_of, decisions
        with store.snapshot() as snap:
            state = decision_state(snap)
            revision = snap.revision()
            recorded = decisions(snap)
            stored_journals = {name: snap.journal(name) for name in JOURNALS}
            head_fingerprints = {v.name: content_fingerprint_of(v.markdown)
                                 for v in snap.heads()}
        own = [d for d in recorded if not d.decision_id.startswith(IMPORT_ID_PREFIX)]
        if own:
            first = own[0]
            raise NoteStoreError(
                f"the store holds {len(own)} decision(s) the import did not record (first: "
                f"seq {first.seq}, {first.kind} {first.action} {first.name!r}); the store is "
                "the source of truth, and importing state/ again would undo them. Nothing "
                "imported")
        imported = {d.decision_id for d in recorded if d.kind == "trust"}
        lines = [(name, line) for name in JOURNALS
                 if not stored_journals[name].startswith(file_journals[name])
                 for line in journal_rest(name, stored_journals[name], file_journals[name])]

        def local_id(kind: str) -> str:
            return f"{IMPORT_ID_PREFIX}{kind}-{uuid.uuid4().hex}"

        evidence = {"source": "state/suppressed.json"}
        drafts = []
        for entry in sorted(file_suppressed - state.suppressed):
            drafts.append(DecisionDraft(kind="suppression", name=entry, action="suppress",
                                        actor=actor, evidence=evidence, only_if_effective=True,
                                        decision_id=local_id("suppression")))
        for entry in sorted(state.suppressed - file_suppressed):
            drafts.append(DecisionDraft(kind="suppression", name=entry, action="restore",
                                        actor=actor, evidence=evidence, only_if_effective=True,
                                        decision_id=local_id("suppression")))
        for row in trust_rows:
            decision_id = IMPORT_ID_PREFIX + "trust-" + _request_id(row)
            if decision_id in imported:
                continue   # imported by an earlier run; its binding stays as recorded
            fp = row.get("content_fingerprint")
            drafts.append(DecisionDraft(
                kind="trust", name=row["note"], action=row["action"],
                actor=str(row.get("identity") or actor), evidence=row,
                content_fingerprint=fp if fp and head_fingerprints.get(row["note"]) == fp
                else None,
                decision_id=decision_id))
        for name, row in sorted(_verification_rows(verification).items()):
            fp = row.get("content_fingerprint")
            drafts.append(DecisionDraft(
                kind="verification", name=name, action=row["status"], actor=actor,
                evidence=row, only_if_effective=True, decision_id=local_id("verification"),
                content_fingerprint=fp if fp and head_fingerprints.get(name) == fp else None))
        with store.batch(run_id=run_id, author=actor) as batch:
            batch.require_revision(revision)
            for draft in drafts:
                batch.decide(draft)
            for name, line in lines:
                batch.journal(name, line)
        result = batch.result
        return {"recorded": len(result.decisions), "replayed": len(result.replayed),
                "no_effect": len(result.no_effect), "journal_rows": len(result.journal)}
    finally:
        store.close()


def _effective_from(suppressed, human, verification, journals: dict[str, bytes]) -> dict:
    return {
        **{name: {"rows": raw.count(b"\n"), "sha256": hashlib.sha256(raw).hexdigest()}
           for name, raw in journals.items()},
        "suppressed": sorted(suppressed),
        "trust": {name: {k: row.get(k) for k in ("action", "to", "identity",
                                                  "approval_id", "content_fingerprint")}
                  for name, row in sorted(human.latest.items())},
        "trust_trustworthy": human.trustworthy,
        "verification": {name: [status, (verification.content_fingerprints or {}).get(name),
                                (verification.audit_ids or {}).get(name)]
                         for name, status in sorted(verification.statuses.items())},
        "verification_trustworthy": verification.trustworthy,
    }


def effective_decisions(root: str) -> dict:
    """The store's effective decisions in a comparable form."""
    root, _cfg, store = _open(root)
    try:
        with store.snapshot() as snap:
            served = served_decisions(snap, root)
            journals = {name: snap.journal(name) for name in JOURNALS}
    finally:
        store.close()
    return _effective_from(served.suppressed, served.human_audit, served.verification_audit,
                           journals)


def compare_with_files(root: str) -> dict:
    """Do the store and ``state/`` give the same effective decisions?"""
    from remembrancerlib import load_human_trust_audit, load_suppressed
    from retrieve.verification import load_verification_audit

    store_side = effective_decisions(root)
    files = _effective_from(load_suppressed(root), load_human_trust_audit(root),
                            load_verification_audit(root), _file_journals(root))
    differs = sorted(k for k in files if files[k] != store_side[k])
    return {"equal": not differs, "differs": differs}


# ─── Rollback: store -> files ────────────────────────────────────────────────

def _verdict_key(status: Any, fingerprint: Any, audit_id: Any) -> tuple:
    return (status, fingerprint, audit_id)


def export_to_files(root: str, *, dry_run: bool = False) -> dict:
    """Make ``state/``'s effective decisions equal the store's (rollback).

    The inverse of :func:`import_file_decisions`, for switching back to the
    files after the store has decided things.  Each file is written only when
    it differs, so an export with nothing new leaves ``state/`` byte-identical.

    * ``state/trust_audit.jsonl``: the file's rows must be the first rows of
      the store's trust log, in order (the import copied them there).  The
      store's later rows are appended with the file path's own appender, which
      checks each row's schema and signature.  A file row the store lacks
      means the files were written after the cutover: refused.
    * ``state/verification.jsonl``: for every note whose latest verdict
      differs, the store's latest verdict row is appended through the
      rollback-evident head transaction.  The store keeps the older rows; the
      file keeps its own history.  A note with a file verdict and no stored
      one is refused, for the same reason.
    * ``state/suppressed.json``: replaced atomically with the store's
      tombstones, under the suppression lock, when the sets differ.
    * ``state/approval_queue.jsonl``, ``state/source_lifecycle.jsonl`` and
      ``state/producer_lifecycle.jsonl``: as for the trust journal, the file
      must hold the store's first lines.  A longer stored journal replaces
      the file atomically, under the pipeline lock, with its exact bytes.

    Nothing is written when any check refuses.  Export the notes first
    (``store_search.py export``): an appended trust row names content the
    exported note carries.
    """
    from remembrancerlib import durable_replace_json, pipeline_mutation_lock, suppression_lock
    from remembrancerlib.atomic import durable_replace_bytes
    from remembrancerlib.verification import _append_human_trust_row
    from remembrancerlib.verification_audit import append_verification_audit_record

    root, _cfg, store = _open(root)
    try:
        with store.snapshot() as snap:
            served = served_decisions(snap, root)
            stored_journals = _trustworthy({name: snap.journal(name) for name in JOURNALS})
    finally:
        store.close()
    if not (served.human_audit.trustworthy and served.verification_audit.trustworthy):
        raise NoteStoreError("the store's decision log does not parse as trustworthy "
                             "journals; nothing exported")
    state = served.state
    file_suppressed, file_trust, file_verification = _file_decisions(root)
    file_journals = _file_journals(root)
    new_lines = {name: journal_rest(name, raw, stored_journals[name])
                 for name, raw in file_journals.items()}

    store_trust = list(state.trust_rows)
    if store_trust[:len(file_trust)] != file_trust:
        first = next((i for i, row in enumerate(file_trust)
                      if i >= len(store_trust) or store_trust[i] != row), len(file_trust))
        raise NoteStoreError(
            f"state/trust_audit.jsonl row {first + 1} is not the store's trust row "
            f"{first + 1}: the files were written after the cutover. Nothing exported")
    new_trust = store_trust[len(file_trust):]

    stored_audit = served.verification_audit
    stored_verdicts = {
        name: _verdict_key(status, (stored_audit.content_fingerprints or {}).get(name),
                           (stored_audit.audit_ids or {}).get(name))
        for name, status in stored_audit.statuses.items()}
    file_verdicts = {
        name: _verdict_key(status, (file_verification.content_fingerprints or {}).get(name),
                           (file_verification.audit_ids or {}).get(name))
        for name, status in file_verification.statuses.items()}
    unknown = sorted(set(file_verdicts) - set(stored_verdicts))
    if unknown:
        raise NoteStoreError(
            f"state/verification.jsonl has verdicts for {len(unknown)} note(s) the store "
            f"never recorded (first: {unknown[0]!r}): the files were written after the "
            "cutover. Nothing exported")
    latest: dict[str, tuple[int, dict]] = {}
    for position, row in enumerate(state.verification_rows):
        latest[row["note"]] = (position, row)
    new_verification = [row for _pos, row in sorted(
        latest[name] for name, key in stored_verdicts.items()
        if file_verdicts.get(name) != key)]

    tombstones = set(state.suppressed)
    write_tombstones = tombstones != file_suppressed
    plan = {"trust_rows": len(new_trust), "verification_rows": len(new_verification),
            "tombstones_added": len(tombstones - file_suppressed),
            "tombstones_removed": len(file_suppressed - tombstones),
            "write_suppressed_json": write_tombstones,
            "journal_rows": {name: len(lines) for name, lines in new_lines.items()},
            "dry_run": dry_run}
    if dry_run:
        return {**plan, "equal": not (new_trust or new_verification or write_tombstones
                                      or any(new_lines.values()))}

    for row in new_trust:
        _append_human_trust_row(root, row)
    path = os.path.join(root, "state", "verification.jsonl")
    for row in new_verification:
        if not append_verification_audit_record(row, path):
            raise NoteStoreError(f"state/verification.jsonl refused the verdict for "
                                 f"{row['note']!r} (segment full?); re-run after rotation")
    if write_tombstones:
        with suppression_lock(root):
            durable_replace_json(os.path.join(root, "state", "suppressed.json"),
                                 sorted(tombstones), indent=2, sort_keys=True)
    with pipeline_mutation_lock(root):   # held by every writer of these files
        if _file_journals(root) != file_journals:
            raise NoteStoreError("a journal in state/ changed during the export; run it again")
        for name, lines in new_lines.items():
            if lines:
                durable_replace_bytes(os.path.join(root, "state", f"{name}.jsonl"),
                                      stored_journals[name], mode=0o600)
    after = compare_with_files(root)
    return {**plan, "equal": after["equal"], "differs": after["differs"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=".")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="make the store's decisions equal state/'s; refused "
                                         "once the store holds decisions of its own")
    imp.add_argument("--run-id", required=True)
    sub.add_parser("status", help="compare the store's effective decisions with state/'s")
    exp = sub.add_parser("export", help="rollback: make state/'s decisions equal the "
                                         "store's; writes only the files that differ")
    exp.add_argument("--dry-run", action="store_true", help="say what would be written")
    args = parser.parse_args(argv)
    root = os.path.abspath(args.root)
    if args.command == "import":
        out = import_file_decisions(root, run_id=args.run_id)
    elif args.command == "export":
        out = export_to_files(root, dry_run=args.dry_run)
    else:
        out = compare_with_files(root)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("equal", True) else 1


if __name__ == "__main__":
    sys.exit(main())
