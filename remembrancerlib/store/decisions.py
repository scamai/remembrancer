"""Decisions on the note-version store: suppression, trust, verification.

OPT-IN.  The file workspace keeps these decisions in three files under
``state/``: ``suppressed.json`` (tombstones), ``trust_audit.jsonl`` (signed
human promote / demote / reject rows) and ``verification.jsonl`` (verifier
verdicts).  This module keeps the same decisions as rows of one append-only
table, ``remembrancer_note_decisions``, in the note store's database, so that a store
restored on a clean SQLite or PostgreSQL instance gives the same effective
decisions.  Authorization (who may decide what) lives one layer up, in
``retrieve/store_decisions.py``; this module is storage.

==========================  ==============================================
column                      meaning
==========================  ==============================================
seq                         total order: the replay order of every decision
decision_id                 idempotency key (UNIQUE).  The same id with the
                            same content is a replay and writes nothing; the
                            same id with other content is refused
kind                        'suppression' | 'trust' | 'verification'
name                        target: a tombstone entry (name or display form,
                            as ``suppressed.json`` holds it) or a note name
action                      suppression: 'suppress' | 'restore';
                            trust: 'promote' | 'demote' | 'reject';
                            verification: the verdict's status
actor                       who decided (identity, verifier, importer)
reviewed_version_id         the version the actor saw (``base_version``)
version_id                  the version the decision binds: the head the
                            same transaction leaves (a trust transition
                            writes the approved version in that transaction)
content_fingerprint         ``verification_content_fingerprint`` of that
                            version; checked against it before insert
evidence                    the decision's own record, canonical JSON: the
                            signed trust row, the verifier row, or the
                            suppression reason
batch_id                    the batch that also wrote versions, else NULL
run_id, recorded_at         which run, and when
==========================  ==============================================

Rules the code enforces:

* Decisions commit in the note batch's transaction (``NoteBatch.decide``):
  a trust transition and the approved version it binds are written together
  or not at all.  ``seq`` is allocated as max + 1 under the writer lock, so
  concurrent writers get one gap-free order.
* ``base_version`` must still be the head, or the whole batch is refused with
  ``NoteVersionConflictError``: a decision never lands on a version the actor
  did not review.  A given ``content_fingerprint`` must equal the bound
  version's, or the batch is refused with :class:`DecisionBindingError`.
* ``only_if_effective`` drafts (suppression, verification) are dropped when
  they would not change the effective state at commit time, so a retried or
  concurrent duplicate adds no row.
* The effective state is a fold in ``seq`` order (:func:`decision_state`):
  tombstones are added and removed by exact entry, as an edit of
  ``suppressed.json``; trust and verification rows are replayed in order as
  the file journals are, and parsed by the same validators one layer up.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from ..note import VALID_NAME_RE, _is_suppressed, _suppressed_slugs
from .notes import (_CHUNK, _HEAD, TABLES, NoteSnapshot, NoteStoreError,
                    NoteVersionConflictError, _load_versions, _marks, _parse, canonical_rows)

KINDS = ("suppression", "trust", "verification")
SUPPRESSION_ACTIONS = ("suppress", "restore")
TRUST_ACTIONS = ("promote", "demote", "reject")
_COLUMNS = TABLES["remembrancer_note_decisions"]
#: Longest tombstone entry or actor kept.  ``suppressed.json`` entries are
#: free text matched by name or slug; the cap keeps one row bounded.
MAX_TEXT = 512
#: Largest evidence record (canonical JSON bytes); the file trust journal
#: caps a line at 256 KiB.
MAX_EVIDENCE_BYTES = 256 * 1024


class DecisionConflictError(NoteStoreError):
    """A decision id is already recorded with different content."""


class DecisionBindingError(NoteStoreError):
    """A decision's content fingerprint does not match the version it binds."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _plain_text(value: Any, what: str, *, limit: int = MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise NoteStoreError(f"a decision needs a non-empty {what} of at most {limit} characters")
    # PostgreSQL query arguments may not hold these (notes_postgres._literal).
    if any(ch in value for ch in ("\x00", "\\", "\n", "\r")):
        raise NoteStoreError(f"decision {what} contains a control character or backslash")
    return value


def content_fingerprint_of(markdown: str) -> str:
    """``verification_content_fingerprint`` of a stored version's Markdown.

    Confidence is excluded from the fingerprint, so the stored content alone
    (without its stamp) gives the same value as the full note."""
    from ..verification import verification_content_fingerprint
    return verification_content_fingerprint(_parse(markdown))


# ─── Drafts ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DecisionDraft:
    """One decision to record with :meth:`NoteBatch.decide`."""

    kind: str
    name: str
    action: str
    actor: str
    evidence: dict
    #: The version the actor reviewed; must be the head when the batch commits.
    base_version: int | None = None
    #: Must equal the bound version's fingerprint (checked under the lock).
    content_fingerprint: str | None = None
    #: Idempotency key.  Default: a new random id (no replay detection; use
    #: ``only_if_effective`` or pass a deterministic id).
    decision_id: str = ""
    #: Drop the draft when it would not change the effective state.
    only_if_effective: bool = False
    evidence_json: str = field(init=False, default="")

    def __post_init__(self):
        if self.kind not in KINDS:
            raise NoteStoreError(f"unknown decision kind {self.kind!r}")
        if self.kind == "suppression":
            _plain_text(self.name, "target")
        elif VALID_NAME_RE.fullmatch(str(self.name or "")) is None:
            raise NoteStoreError(f"note name must match [a-z0-9][a-z0-9-]*: {self.name!r}")
        allowed = {"suppression": SUPPRESSION_ACTIONS, "trust": TRUST_ACTIONS}.get(self.kind)
        if allowed is not None and self.action not in allowed:
            raise NoteStoreError(f"{self.kind} action must be one of {allowed}, got {self.action!r}")
        _plain_text(self.action, "action", limit=64)
        _plain_text(self.actor, "actor")
        if self.base_version is not None and (
                isinstance(self.base_version, bool) or not isinstance(self.base_version, int)
                or self.base_version < 1):
            raise NoteStoreError(f"base_version must be a stored version >= 1, "
                                 f"got {self.base_version!r}")
        if self.content_fingerprint is not None and (
                not isinstance(self.content_fingerprint, str)
                or len(self.content_fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in self.content_fingerprint)):
            raise NoteStoreError("content_fingerprint must be a sha256 hex digest")
        if not isinstance(self.evidence, dict):
            raise NoteStoreError("decision evidence must be a JSON object")
        try:
            encoded = canonical_json(self.evidence)
        except (TypeError, ValueError) as exc:
            raise NoteStoreError(f"decision evidence is not plain JSON: {exc}") from exc
        if len(encoded.encode("utf-8")) > MAX_EVIDENCE_BYTES or "\x00" in encoded:
            raise NoteStoreError("decision evidence is too large or holds a NUL")
        object.__setattr__(self, "evidence_json", encoded)
        if not self.decision_id:
            object.__setattr__(self, "decision_id", "auto-" + uuid.uuid4().hex)
        _plain_text(self.decision_id, "decision_id", limit=200)


# ─── Read model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Decision:
    seq: int
    decision_id: str
    kind: str
    name: str
    action: str
    actor: str
    reviewed_version_id: int | None
    version_id: int | None
    content_fingerprint: str | None
    evidence: dict
    batch_id: int | None
    run_id: str
    recorded_at: str


def _decision(row: tuple) -> Decision:
    record = dict(zip(_COLUMNS, row))
    record["evidence"] = json.loads(record["evidence"])
    return Decision(**record)


def decisions(snapshot: NoteSnapshot, *, kind: str | None = None,
              name: str | None = None) -> list[Decision]:
    """Recorded decisions in ``seq`` order, optionally for one kind / target."""
    where, args = [], []
    if kind is not None:
        where.append("kind = ?")
        args.append(kind)
    if name is not None:
        where.append("name = ?")
        args.append(_plain_text(name, "target"))
    sql = f"SELECT {', '.join(_COLUMNS)} FROM remembrancer_note_decisions"
    if where:
        sql += " WHERE " + " AND ".join(where)
    return [_decision(r) for r in canonical_rows("remembrancer_note_decisions",
                                                  snapshot._reader.rows(sql, args))]


def decision_by_id(snapshot: NoteSnapshot, decision_id: str) -> Decision | None:
    rows = snapshot._reader.rows(
        f"SELECT {', '.join(_COLUMNS)} FROM remembrancer_note_decisions WHERE decision_id = ?",
        [_plain_text(decision_id, "decision_id", limit=200)])
    return _decision(rows[0]) if rows else None


def _jsonl(rows: Iterable[dict]) -> bytes:
    # The file journals' own line encoding (``_append_human_trust_row``).
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in rows).encode("utf-8")


@dataclass(frozen=True)
class DecisionState:
    """The effective decisions after replaying every row in ``seq`` order."""

    suppressed: frozenset[str]
    trust_rows: tuple[dict, ...]
    verification_rows: tuple[dict, ...]
    last_seq: int

    def is_suppressed(self, name: str) -> bool:
        """``load_suppressed`` semantics: the exact name or its slug."""
        return _is_suppressed(name, set(self.suppressed), _suppressed_slugs(set(self.suppressed)))

    def trust_journal(self) -> bytes:
        """The trust rows as ``state/trust_audit.jsonl`` would hold them."""
        return _jsonl(self.trust_rows)

    def verification_journal(self) -> bytes:
        """The verdicts as ``state/verification.jsonl`` would hold them."""
        return _jsonl(self.verification_rows)


def fold(rows: Iterable[Decision]) -> DecisionState:
    suppressed: set[str] = set()
    trust: list[dict] = []
    verification: list[dict] = []
    last = 0
    for d in sorted(rows, key=lambda d: d.seq):
        last = d.seq
        if d.kind == "suppression":
            if d.action == "suppress":
                suppressed.add(d.name)
            else:
                suppressed.discard(d.name)
        elif d.kind == "trust":
            trust.append(d.evidence)
        else:
            verification.append(d.evidence)
    return DecisionState(frozenset(suppressed), tuple(trust), tuple(verification), last)


def decision_state(snapshot: NoteSnapshot) -> DecisionState:
    """The effective decisions in this snapshot."""
    return fold(decisions(snapshot))


# ─── Commit planning (called by NoteStore._commit under the writer lock) ────

def _effect_key(kind: str, action: str, evidence: dict) -> Any:
    if kind == "suppression":
        return action
    if kind == "verification":
        return (evidence.get("status"), evidence.get("content_fingerprint"),
                evidence.get("audit_id"))
    return None   # trust rows always record


def _same(prior: Decision, draft: DecisionDraft, reviewed: int | None) -> bool:
    return (prior.kind, prior.name, prior.action, prior.actor, canonical_json(prior.evidence),
            prior.content_fingerprint, prior.reviewed_version_id) == (
        draft.kind, draft.name, draft.action, draft.actor, draft.evidence_json,
        draft.content_fingerprint, reviewed)


def plan_decisions(batch: Any, tx: Any, rows: dict[str, list[tuple]], result: Any) -> None:
    """Add the batch's decision rows to ``rows``; raise before any insert."""
    drafts: list[DecisionDraft] = batch._decisions
    names = sorted({d.name for d in drafts if VALID_NAME_RE.fullmatch(d.name)})
    heads = {}
    for start in range(0, len(names), _CHUNK):
        chunk = names[start:start + _CHUNK]
        heads.update((v.name, v) for v in _load_versions(
            tx, f"v.name IN ({_marks(len(chunk))}) AND {_HEAD}", chunk))
    written = {row[1]: (row[0], row[11]) for row in rows["remembrancer_note_versions"]}
    seq = int(tx.rows("SELECT coalesce(max(seq), 0) FROM remembrancer_note_decisions")[0][0]) + 1
    recorded_at = batch.committed_at or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")
    pending: dict[tuple[str, str], Any] = {}   # (kind, name) -> effect key in this batch
    for draft in drafts:
        head = heads.get(draft.name)
        reviewed = None
        if draft.base_version is not None:
            found = tx.rows("SELECT version_id FROM remembrancer_note_versions "
                            "WHERE name = ? AND version = ?", [draft.name, draft.base_version])
            reviewed = found[0][0] if found else None
        prior = tx.rows(f"SELECT {', '.join(_COLUMNS)} FROM remembrancer_note_decisions "
                        "WHERE decision_id = ?", [draft.decision_id])
        if prior:
            if _same(_decision(prior[0]), draft, reviewed):
                result.replayed.append(draft.decision_id)
                continue
            raise DecisionConflictError(
                f"decision {draft.decision_id!r} is already recorded with other content")
        if draft.base_version is not None and (head is None or head.version != draft.base_version):
            raise NoteVersionConflictError(
                f"decision on {draft.name!r} reviewed version {draft.base_version}, but its "
                f"head is version {head.version if head else 0}")
        if draft.name in written:
            bound_id, markdown = written[draft.name]
        elif head is not None:
            bound_id, markdown = head.version_id, head.markdown
        else:
            bound_id, markdown = None, None
        if draft.content_fingerprint is not None:
            if markdown is None or content_fingerprint_of(markdown) != draft.content_fingerprint:
                raise DecisionBindingError(
                    f"{draft.kind} decision on {draft.name!r} names content the version it "
                    "would bind does not hold")
        elif draft.kind != "suppression":
            bound_id = None   # an unbound (legacy or historical) row names no version
        if draft.only_if_effective:
            key = (draft.kind, draft.name)
            if key in pending:
                current = pending[key]
            else:
                last = tx.rows(
                    f"SELECT {', '.join(_COLUMNS)} FROM remembrancer_note_decisions WHERE kind = ? "
                    "AND name = ? AND seq = (SELECT max(seq) FROM remembrancer_note_decisions "
                    "WHERE kind = ? AND name = ?)", [draft.kind, draft.name] * 2)
                if last:
                    d = _decision(last[0])
                    current = _effect_key(d.kind, d.action, d.evidence)
                else:
                    current = "restore" if draft.kind == "suppression" else None
            wanted = _effect_key(draft.kind, draft.action, draft.evidence)
            if wanted == current:
                result.no_effect.append(draft.decision_id)
                continue
            pending[key] = wanted
        rows["remembrancer_note_decisions"].append((
            seq, draft.decision_id, draft.kind, draft.name, draft.action, draft.actor,
            reviewed, bound_id, draft.content_fingerprint, draft.evidence_json,
            result.batch_id, batch.run_id, recorded_at))
        result.decisions.append(seq)
        seq += 1


__all__ = ["KINDS", "SUPPRESSION_ACTIONS", "TRUST_ACTIONS", "Decision", "DecisionDraft",
           "DecisionState", "DecisionConflictError", "DecisionBindingError",
           "canonical_json", "content_fingerprint_of", "decision_by_id", "decision_state",
           "decisions", "fold"]
