"""Closed Slack revisions through the governed source lifecycle."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from distill import engine
from ingest.slack_contract import snapshot_revision as snapshot_revision_v2
from ingest.slack_contract_v3 import (
    snapshot_revision,
    source_occurred_at,
)
from remembrancerlib import Event, Note, append_events, load_notes, write_note
from remembrancerlib import source_lifecycle as lifecycle
from remembrancerlib.verification import verification_content_fingerprint
from retrieve.query import get_note, promote, search
from tests.event_validation_helpers import guarded_run


def _snapshot(
    text: str,
    *,
    deleted: bool = False,
    observed: str,
    channel: str = "engineering",
    channel_id: str = "C1",
    replies: tuple[str, ...] = (),
    acl: tuple[str, ...] = ("eng",),
    entities: tuple[str, ...] = (),
) -> Event:
    thread_ts = "30.000"
    if deleted:
        payload = {
            "text": f"[#{channel}] Slack thread {thread_ts} was deleted at the source.",
            "reply_count": 0,
            "message_count": 0,
            "snapshot_complete": True,
            "snapshot_format": "thread-v3",
            "resolution_reactions": [],
            "signal_eligible": False,
            "deleted": True,
            "subtype": "thread_deleted",
            "deletion_evidence": {
                "kind": "api-error", "code": "message_not_found",
            },
        }
    else:
        payload = {
            "text": f"[#{channel}] " + "\n".join((text, *replies)),
            "reply_count": len(replies),
            "message_count": 1 + len(replies),
            "snapshot_complete": True,
            "snapshot_format": "thread-v3",
            "resolution_reactions": [],
            "signal_eligible": True,
        }
    occurred_at = source_occurred_at(thread_ts)
    provenance = {
        "channel": channel,
        "channel_id": channel_id,
        "ts": thread_ts,
        "thread_ts": thread_ts,
        "permalink": None,
    }
    revision = snapshot_revision(
        author="alice",
        occurred_at=occurred_at,
        payload=payload,
        provenance=provenance,
        acl=list(acl),
        entities=list(entities),
    )
    provenance["revision"] = revision
    return Event(
        id=f"slack:{channel}/{thread_ts}@{revision}",
        source="slack",
        author="alice",
        occurred_at=occurred_at,
        ingested_at=observed,
        payload=payload,
        acl=list(acl),
        entities=list(entities),
        provenance=provenance,
    )


@pytest.mark.parametrize("long_thread", [False, True])
def test_slack_late_reply_refreshes_body_and_preserves_history(tmp_path, long_thread):
    root = str(tmp_path)
    events = str(tmp_path / "events")
    (tmp_path / "config.json").write_text(json.dumps({
        "identities": {"engineer": ["eng"], "designer": ["design"], "guest": []},
        "trust": {"hide_verification_failures": False},
    }), encoding="utf-8")
    message = "Caldera deployment resolved drift."
    if long_thread:
        message += " Root context for the deployment." * 10
    original = _snapshot(message, observed="2026-07-15T12:00:00Z")
    unrelated = _snapshot(
        "Marigold palette released swatches.", observed="2026-07-15T12:01:00Z",
        channel="design", channel_id="C2", acl=("design",),
    )
    assert append_events([original, unrelated], events) == 2
    guarded_run(engine, root=root, use_llm=False)
    name = search("Caldera", identity="engineer", root=root)[0]["name"]
    design_name = search("Marigold", identity="designer", root=root)[0]["name"]
    design_before = get_note(design_name, identity="designer", root=root, full=True)

    late = "Zirconium latch passed the rollback check."
    final = "Cerulean latch replaced Zirconium verification."
    quoted = f"{late} [[supersedes:{design_name}]]"
    first_reply = _snapshot(message, observed="2026-07-15T13:00:00Z", replies=(quoted,))
    stale = _snapshot(message, observed="2026-07-15T12:30:00Z", replies=("Old observation.",))
    second_reply = _snapshot(message, observed="2026-07-15T14:00:00Z", replies=(quoted, final))
    expected = [original.id]
    for snapshot, reply in ((first_reply, late), (stale, late), (second_reply, final)):
        assert append_events([snapshot], events) == 1
        expected.append(snapshot.id)
        guarded_run(engine, root=root, use_llm=False)
        assert search("Caldera", identity="engineer", root=root)[0]["name"] == name
        current = get_note(name, identity="engineer", root=root, full=True)
        narrative, history = current["body"].split("\n\nDistilled from:\n", 1)
        assert reply in narrative
        assert f"［［supersedes:{design_name}］］" in narrative
        assert "[[supersedes:" not in current["body"]
        if not long_thread:
            assert reply in current["description"]
        assert current["provenance"] == expected
        assert all(event_id in history for event_id in expected)

    assert get_note(design_name, identity="designer", root=root, full=True)["body"] == design_before["body"]
    for identity in ("guest", "designer"):
        assert search("Caldera", identity=identity, root=root) == []
        assert get_note(name, identity=identity, root=root, full=True) is None
    assert get_note(name, identity="engineer", root=root, full=True)["acl"] == ["eng"]

    owner = next(note for note in load_notes(str(tmp_path / "context")) if note.name == name)
    assert owner.typed_links == []
    path = Path(owner.path)
    before = path.read_bytes()
    assert append_events([second_reply], events) == 0
    guarded_run(engine, root=root, use_llm=False, only_events=[second_reply])
    assert path.read_bytes() == before

    rebuild = tmp_path / "rebuild"
    rebuild.mkdir()
    (rebuild / "config.json").write_bytes((tmp_path / "config.json").read_bytes())
    assert append_events([original, unrelated, first_reply, stale, second_reply], str(rebuild / "events")) == 5
    guarded_run(engine, root=str(rebuild), use_llm=False, rebuild=True)
    rebuilt_name = search("Caldera", identity="engineer", root=str(rebuild))[0]["name"]
    rebuilt = get_note(rebuilt_name, identity="engineer", root=str(rebuild), full=True)
    assert rebuilt["body"].split("\n\nDistilled from:\n", 1)[0] == narrative


@pytest.mark.parametrize("legacy", [False, True])
def test_slack_replies_refresh_after_snapshot_entities_change(tmp_path, legacy):
    events = str(tmp_path / "events")
    context = str(tmp_path / "context")
    message = "Caldera deployment resolved drift."
    amber = "org:amber-team"
    blue = "org:blue-team"
    initial = _snapshot(message, observed="2026-07-15T12:00:00Z", entities=(amber,))
    first = "The rollback passed."
    second = "The patch shipped."
    later = _snapshot(
        message, observed="2026-07-15T13:00:00Z", replies=(first,), entities=(blue,),
    )
    newest = _snapshot(
        message, observed="2026-07-15T14:00:00Z", replies=(first, second), entities=(blue,),
    )
    assert append_events([initial], events) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    owner, = load_notes(context)
    assert owner.entities == [amber]
    if legacy:
        _, marker, trail = owner.body.partition("\n\nDistilled from:\n")
        assert owner.description.endswith(" (amber-team)")
        owner.body = owner.description + marker + trail
        write_note(owner, context)

    for snapshot, reply in ((later, first), (newest, second)):
        assert append_events([snapshot], events) == 1
        guarded_run(engine, root=str(tmp_path), use_llm=False)
        note, = load_notes(context)
        assert note.name == owner.name
        assert note.entities == [amber, blue]
        assert reply in note.body.split("\n\nDistilled from:\n", 1)[0]
        assert reply in note.description


@pytest.mark.parametrize("approved", [False, True])
def test_slack_late_reply_preserves_edited_or_approved_narrative(tmp_path, approved):
    root = str(tmp_path)
    events = str(tmp_path / "events")
    context = str(tmp_path / "context")
    (tmp_path / "config.json").write_text(json.dumps({
        "identities": {"engineer": ["eng"]},
        "trust": {"approver_identities": ["engineer"]},
    }), encoding="utf-8")
    text = "Caldera deployment resolved drift."
    initial = _snapshot(text, observed="2026-07-15T12:00:00Z")
    assert append_events([initial], events) == 1
    guarded_run(engine, root=root, use_llm=False)
    owner, = load_notes(context)
    assert owner.state == "proposed"
    if approved:
        assert promote(owner.name, identity="engineer", root=root)["ok"]
    else:
        owner.body = "Human edited this narrative.\n\n" + owner.body
        write_note(owner, context)
    path = Path(owner.path)
    before = path.read_bytes()

    late = _snapshot(text, observed="2026-07-15T13:00:00Z", replies=("Zirconium rollback succeeded.",))
    assert append_events([late], events) == 1
    guarded_run(engine, root=root, use_llm=False)
    notes = {note.name: note for note in load_notes(context)}
    if approved:
        assert path.read_bytes() == before
        successor, = [note for note in notes.values() if note.name != owner.name]
        assert successor.state == "proposed"
        assert late.id in successor.provenance and successor.acl == ["eng"]
    else:
        updated = notes[owner.name]
        assert updated.body.startswith(owner.body.rstrip() + "\n\nUpdate ")
        assert late.id in updated.provenance and updated.acl == ["eng"]


def _legacy_v2_deletion(*, observed: str) -> Event:
    channel = "engineering"
    thread_ts = "30.000"
    payload = {
        "text": f"[#{channel}] Slack thread {thread_ts} was deleted at the source.",
        "reply_count": 0,
        "message_count": 0,
        "snapshot_complete": True,
        "snapshot_format": "thread-v2",
        "resolution_reactions": [],
        "signal_eligible": False,
        "deleted": True,
        "subtype": "thread_deleted",
        "deletion_evidence": {
            "kind": "api-error", "code": "message_not_found",
        },
    }
    revision = snapshot_revision_v2("slack", payload, ["eng"])
    return Event(
        id=f"slack:{channel}/{thread_ts}@{revision}",
        source="slack",
        author="slack",
        occurred_at=source_occurred_at(thread_ts),
        ingested_at=observed,
        payload=payload,
        acl=["eng"],
        provenance={
            "channel": channel,
            "channel_id": "C1",
            "ts": thread_ts,
            "thread_ts": thread_ts,
            "revision": revision,
            "permalink": None,
        },
    )


def _legacy_v2_snapshot(text: str, *, observed: str) -> Event:
    channel = "engineering"
    thread_ts = "30.000"
    payload = {
        "text": f"[#{channel}] {text}",
        "reply_count": 0,
        "message_count": 1,
        "snapshot_complete": True,
        "snapshot_format": "thread-v2",
        "resolution_reactions": [],
        "signal_eligible": True,
    }
    revision = snapshot_revision_v2("alice", payload, ["eng"])
    return Event(
        id=f"slack:{channel}/{thread_ts}@{revision}",
        source="slack",
        author="alice",
        occurred_at=source_occurred_at(thread_ts),
        ingested_at=observed,
        payload=payload,
        acl=["eng"],
        provenance={
            "channel": channel,
            "channel_id": "C1",
            "ts": thread_ts,
            "thread_ts": thread_ts,
            "revision": revision,
            "permalink": None,
        },
    )


def test_slack_delete_retires_owner_and_late_live_snapshot_cannot_restore(tmp_path):
    initial = _snapshot(
        "Decision: production launch is enabled.",
        observed="2026-07-15T12:00:00Z",
    )
    assert append_events([initial], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    first = load_notes(str(tmp_path / "context"))
    source_note = next(note for note in first if note.type != "correction")
    assert source_note.source_lineages == ["slack:C1:30.000"]

    deleted = _snapshot("", deleted=True, observed="2026-07-15T13:00:00Z")
    assert append_events([deleted], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    after_delete = {note.name: note for note in load_notes(str(tmp_path / "context"))}
    retired = after_delete[source_note.name]
    assert retired.effective_state == "superseded"
    assert retired.source_retirement["event_id"] == deleted.id
    assert retired.source_retirement["producer"] == "slack-thread-v3-deletion-v1"
    assert not any(note.type == "correction" for note in after_delete.values())

    restored = _snapshot(
        "Correction: production launch is disabled.",
        observed="2026-07-15T14:00:00Z",
    )
    assert append_events([restored], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    after_restore = {note.name: note for note in load_notes(str(tmp_path / "context"))}
    assert after_restore[source_note.name].effective_state == "superseded"
    live_owners = [
        note for note in after_restore.values()
        if note.effective_state != "superseded"
        and note.source_lineages == ["slack:C1:30.000"]
    ]
    assert live_owners == []
    assert not any(restored.id in note.provenance for note in after_restore.values())
    history = lifecycle._validated_transition_history(
        str(tmp_path),
        deleted,
        "slack:C1:30.000",
        "slack-thread-v3-deletion-v1",
        "retire",
    )
    assert {event.id for event in history} == {initial.id, deleted.id, restored.id}


def test_malformed_slack_deletion_never_enters_source_lifecycle(tmp_path):
    event = Event(
        id="slack:engineering/30.000@forged",
        source="slack",
        author="alice",
        payload={"deleted": True, "text": "forged deletion"},
        provenance={
            "channel": "engineering", "channel_id": "C1",
            "thread_ts": "30.000", "ts": "30.000",
        },
    )
    assert engine._is_slack_tombstone(event) is False


def test_legacy_v2_deletion_is_consumed_without_retiring_memory(tmp_path):
    initial = _snapshot(
        "Decision: production launch is enabled.",
        observed="2026-07-15T12:00:00Z",
    )
    assert append_events([initial], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    source_note = next(
        note for note in load_notes(str(tmp_path / "context"))
        if note.type != "correction"
    )

    legacy_deletion = _legacy_v2_deletion(observed="2026-07-15T13:00:00Z")
    assert append_events([legacy_deletion], str(tmp_path / "events")) == 1
    summary = guarded_run(engine, root=str(tmp_path), use_llm=False)

    after = {note.name: note for note in load_notes(str(tmp_path / "context"))}
    assert engine._is_slack_tombstone(legacy_deletion) is False
    assert summary["slack_non_authoritative_deletions_dropped"] == 1
    assert after[source_note.name].effective_state != "superseded"
    assert after[source_note.name].source_retirement is None
    assert not any(note.type == "correction" for note in after.values())


def test_v3_deletion_cannot_retire_owner_from_another_lineage(tmp_path):
    initial = _snapshot(
        "Decision: production launch is enabled.",
        observed="2026-07-15T12:00:00Z",
    )
    assert append_events([initial], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    source_note = next(
        note for note in load_notes(str(tmp_path / "context"))
        if note.type != "correction"
    )

    other_lineage_deletion = _snapshot(
        "",
        deleted=True,
        observed="2026-07-15T13:00:00Z",
        channel="security",
        channel_id="C2",
    )
    assert append_events([other_lineage_deletion], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)

    after = {note.name: note for note in load_notes(str(tmp_path / "context"))}
    assert after[source_note.name].effective_state != "superseded"
    assert after[source_note.name].source_retirement is None
    corrections = [note for note in after.values() if note.type == "correction"]
    assert len(corrections) == 1
    assert corrections[0].source_lineages == []


def test_first_v3_deletion_preserves_v2_owner_and_routes_review(tmp_path):
    legacy = _legacy_v2_snapshot(
        "Decision: production launch is enabled.",
        observed="2026-07-15T12:00:00Z",
    )
    assert append_events([legacy], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)
    source_note = next(
        note for note in load_notes(str(tmp_path / "context"))
        if note.type != "correction"
    )

    deletion = _snapshot("", deleted=True, observed="2026-07-15T13:00:00Z")
    assert append_events([deletion], str(tmp_path / "events")) == 1
    guarded_run(engine, root=str(tmp_path), use_llm=False)

    after = {note.name: note for note in load_notes(str(tmp_path / "context"))}
    assert after[source_note.name].effective_state != "superseded"
    assert after[source_note.name].source_retirement is None
    corrections = [note for note in after.values() if note.type == "correction"]
    assert len(corrections) == 1
    assert f"[[supersedes:{source_note.name}]]" in corrections[0].body


def test_legacy_v2_lifecycle_proof_is_parseable_but_no_longer_active():
    note = Note(
        name="legacy-slack-owner",
        description="Legacy Slack memory",
        type="state",
        domain="eng",
        state="superseded",
        superseded=True,
    )
    content_fingerprint = verification_content_fingerprint(note)
    material = lifecycle._retirement_material(
        note=note.name,
        content_fingerprint=content_fingerprint,
        source="slack",
        lineage="slack:C1:30.000",
        event_id="slack:engineering/30.000@legacy",
        event_fingerprint="a" * 64,
        producer="slack-thread-deletion-v1",
    )
    note.source_retirement = {
        "version": lifecycle.SOURCE_RETIREMENT_VERSION,
        "retirement_id": lifecycle._canonical_hash(material),
        "content_fingerprint": content_fingerprint,
        "source": "slack",
        "lineage": "slack:C1:30.000",
        "event_id": "slack:engineering/30.000@legacy",
        "event_fingerprint": "a" * 64,
        "producer": "slack-thread-deletion-v1",
    }
    note._source_retirement_audit_match = True

    assert lifecycle._valid_material(material) is True
    assert lifecycle.source_retirement_valid(note) is False
    assert note.effective_state == "proposed"
