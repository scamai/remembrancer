import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from remembrancerlib import Cursors, Event, append_events
from remembrancerlib.event import EventConflictError, iter_events, iter_validated_events
from retrieve.query import get_note, search
from scripts import import_markdown


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "memory"
    root.mkdir()
    config = {
        "acl_defaults": {"upload": ["eng"]},
        "identities": {"dana": ["eng"], "guest": [], "pat": ["ops"]},
        "trust": {"hide_verification_failures": False},
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    source = tmp_path / "library"
    (source / "docs").mkdir(parents=True)
    (source / "docs" / "queue.md").write_text(
        "# Caldera runbook\nQueue recovery uses the blue console.\n", encoding="utf-8",
    )
    return root, source


def test_command_replay_and_authorized_citation(workspace):
    root, source = workspace
    script = Path(import_markdown.__file__)
    command = [
        sys.executable, str(script), "--root", str(root), "--source-root", str(source),
        "--namespace", "operations", "docs/queue.md",
    ]
    env = {"PATH": os.defpath, "HOME": str(root)}
    cursor = Cursors(str(root / "state" / "cursors.json"))
    cursor.set("distill", "git:existing-watermark")
    first = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    repeat = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    assert "(1 new event)" in first.stdout
    assert "(0 new event)" in repeat.stdout
    assert Cursors(str(root / "state" / "cursors.json")).get("distill") == "git:existing-watermark"
    event, = iter_validated_events(str(root / "events"))
    assert event.provenance["namespace"] == "operations"
    assert event.provenance["path"] == "docs/queue.md"
    assert str(source) not in event.to_json()
    note, = search("Caldera runbook", identity="dana", k=3, root=str(root))
    assert event.id in note["provenance"]
    assert event.id in get_note(note["name"], identity="dana", root=str(root))["provenance"]
    for identity in ("guest", "pat"):
        assert not search("Caldera runbook", identity=identity, k=3, root=str(root))
        assert get_note(note["name"], identity=identity, root=str(root)) is None


def test_resume_after_append_before_guard(workspace, monkeypatch):
    root, source = workspace
    env_guard = import_markdown.guard_corpus
    monkeypatch.setattr(import_markdown, "guard_corpus", lambda root: {"ok": False})
    args = (root, source, "operations", "docs/queue.md")
    with pytest.raises(RuntimeError, match="corpus guard failed"):
        import_markdown.import_markdown(*args)
    stored, = iter_events(str(root / "events"))
    assert not search("Caldera runbook", identity="dana", k=3, root=str(root))

    monkeypatch.setattr(import_markdown, "guard_corpus", env_guard)
    assert import_markdown.import_markdown(*args) == (stored.id, 0)
    approved, = iter_validated_events(str(root / "events"))
    assert approved.to_json() == stored.to_json()
    assert search("Caldera runbook", identity="dana", k=3, root=str(root))


def test_existing_history_requires_attended_checkpoint_bootstrap(workspace):
    root, source = workspace
    events = root / "events"
    historical = Event(id="upload:existing", source="upload", author="Fixture", payload={})
    append_events([historical], str(events))
    existing_file, = events.glob("*.jsonl")
    before = existing_file.read_bytes()

    with pytest.raises(RuntimeError, match="attended bootstrap required"):
        import_markdown.import_markdown(root, source, "operations", "docs/queue.md")

    assert existing_file.read_bytes() == before
    assert list(events.glob("*.jsonl")) == [existing_file]
    assert not (root / "state" / "event_validation_checkpoint.json").exists()


def test_existing_revision_refuses_changed_acl(workspace):
    root, source = workspace
    args = (root, source, "operations", "docs/queue.md")
    first, _ = import_markdown.import_markdown(*args)
    config = json.loads((root / "config.json").read_text())
    config["acl_defaults"]["upload"] = ["ops"]
    (root / "config.json").write_text(json.dumps(config))

    with pytest.raises(EventConflictError):
        import_markdown.import_markdown(*args)
    event, = iter_validated_events(str(root / "events"))
    assert event.id == first
    assert event.acl == ["eng"]


def test_refuses_links_unsafe_paths_and_missing_acl(workspace):
    root, source = workspace
    (source / "linked.md").symlink_to(source / "docs" / "queue.md")
    (source / "linked-directory").symlink_to(source / "docs", target_is_directory=True)
    for relative in ("../outside.md", "/outside.md"):
        with pytest.raises(ValueError, match="relative Markdown path"):
            import_markdown.import_markdown(root, source, "operations", relative)
    for relative in ("linked.md", "linked-directory/queue.md"):
        with pytest.raises(OSError):
            import_markdown.import_markdown(root, source, "operations", relative)
    (root / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="nonempty acl_defaults.upload"):
        import_markdown.import_markdown(root, source, "operations", "docs/queue.md")
    assert not list(iter_events(str(root / "events")))


@pytest.mark.parametrize("setting", ["verify", "auto_create_project"])
def test_model_required_workspace_refuses_before_append(workspace, setting):
    root, source = workspace
    config = json.loads((root / "config.json").read_text())
    config["distill"] = {setting: True}
    (root / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match=setting):
        import_markdown.import_markdown(root, source, "operations", "docs/queue.md")
    assert not list(iter_events(str(root / "events")))


def test_unrepresentable_acl_is_rejected_before_event(workspace):
    root, source = workspace
    (root / "config.json").write_text(json.dumps({"acl_defaults": {"upload": ["eng, ops"]}}))
    with pytest.raises(ValueError, match="round-trip"):
        import_markdown.import_markdown(root, source, "operations", "docs/queue.md")
    assert not list(iter_events(str(root / "events")))
