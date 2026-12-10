"""L1 raw-event search — BM25 over raw events when L2 notes miss. Stdlib-only, ACL-gated.

Every hit carries its source event id so the answer is grounded/clickable. Gmail events
store only subject+snippet (no full body) — that lives at L0 (live fetch)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from retrieve.bm25 import rank  # noqa: E402
from remembrancerlib import (  # noqa: E402
    iter_validated_events, event_text, restrict_sensitive_acl, FULL_ACCESS,
)


def _event_text(e) -> str:
    parts = [event_text(e), " ".join(getattr(e, "entities", []) or []),
             str(getattr(e, "author", "") or "")]
    return " ".join(x for x in parts if x).strip()


def event_visible(acl, grants) -> bool:
    """Return whether an event ACL is visible to explicit caller grants.

    ``None`` and other non-set values deliberately do not mean full access.
    Keeping this as a public helper lets non-retrieval consumers apply exactly
    the same fail-closed rule when rendering raw event evidence.
    """
    if grants is FULL_ACCESS:
        return True
    if not acl:
        return True
    if not isinstance(grants, (set, frozenset)):
        return False
    return bool(set(acl) & set(grants))


# Backward-compatible private spelling used by older callers/tests.
_visible = event_visible


# ─── Read-time sensitive relabel (F6b, gap G29) ───
#
# Layer 1 is immutable, so a meeting filed before #1947 (or a Slack message
# filed before #1664) keeps the ACL it was emitted with even when its text is
# salary/visa/termination material that ingest now labels ``secrets``.  Every
# MCP read of a raw event therefore re-runs the ingest check over the same text
# ingest scans (``event_text`` of the payload, plus a meeting's stored
# transcript ``excerpt``) and requires the caller to pass BOTH the stored ACL
# and the relabelled one.  The relabel only ever hides more: a caller holding
# ``secrets`` but not the stored label still does not see the event.
READ_TIME_SENSITIVE_SOURCES = frozenset({"meeting", "slack"})


def _field(event, name):
    if isinstance(event, dict):
        return event.get(name)
    return getattr(event, name, None)


def _stored_acl(event) -> list:
    acl = _field(event, "acl") or []
    if isinstance(acl, str):
        acl = [acl]
    return list(acl)


def _read_time_sensitive(event) -> bool:
    if _field(event, "source") in READ_TIME_SENSITIVE_SOURCES:
        return True
    payload = _field(event, "payload")
    # ingest.meeting_events.is_meeting_event: a meeting may also be marked by kind.
    return isinstance(payload, dict) and payload.get("kind") == "meeting"


def read_time_event_acl(event) -> list:
    """The ACL a raw event is served under: its stored ACL, or ``["secrets"]``
    when it is a meeting/Slack event whose text matches the sensitive check."""
    stored = _stored_acl(event)
    if not _read_time_sensitive(event):
        return stored
    payload = _field(event, "payload")
    payload = payload if isinstance(payload, dict) else {}
    text = event_text({"payload": payload})
    excerpt = str(payload.get("excerpt") or "")
    return restrict_sensitive_acl(f"{text}\n{excerpt}" if excerpt else text, stored)


def event_record_visible(event, grants, visible=event_visible) -> bool:
    """Whether a raw event may be shown to ``grants``: its stored ACL AND its
    read-time relabel must both admit the caller.  ``visible`` lets a consumer
    with its own ACL predicate (the MCP server's ``_visible``) keep it."""
    stored = _stored_acl(event)
    if not visible(stored, grants):
        return False
    relabelled = read_time_event_acl(event)
    return relabelled == stored or visible(relabelled, grants)


def search_events(query, grants, k=8, events_dir="events"):
    evs, docs = [], []
    for e in iter_validated_events(events_dir):
        if not event_record_visible(e, grants):
            continue
        evs.append(e)
        docs.append(_event_text(e))
    out = []
    for idx, score in rank(query, docs)[:k]:
        if score <= 0:
            break
        e = evs[idx]
        snippet = event_text(e)
        out.append({"id": e.id, "date": (getattr(e, "occurred_at", "") or "")[:10],
                    "source": e.source, "snippet": snippet.strip(" —")[:240],
                    "score": round(score, 4), "acl": read_time_event_acl(e)})
    return out
