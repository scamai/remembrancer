import json
import os
from pathlib import Path
import subprocess
import sys

from remembrancerlib import Event, Note, append_events, write_note
from tests.event_validation_helpers import guard_events


def test_cli_uses_selected_data_root_for_identity_and_notes(tmp_path):
    script = Path(__file__).resolve().parents[1] / "retrieve" / "query.py"
    data = tmp_path / "memory"
    data.mkdir()
    (data / "config.json").write_text(json.dumps({
        "identities": {"dana": ["eng"], "guest": []},
    }), encoding="utf-8")
    source = "git:" + "b" * 40
    write_note(Note(
        name="caldera-runbook",
        description="Caldera queue recovery uses the blue console",
        body="Queue recovery uses the blue console.",
        domain="eng",
        acl=["eng"],
        provenance=[source],
    ), str(data / "context"))
    guard_events(str(data))
    append_events([Event(
        id=source,
        source="git",
        author="Fixture Author <author@example.invalid>",
        payload={"subject": "Caldera queue recovery uses the blue console"},
        acl=["eng"],
    )], str(data / "events"))
    guard_events(str(data))

    selected = tmp_path / "selected"
    selected.symlink_to(data, target_is_directory=True)
    command = [sys.executable, str(script), "--root", str(selected), "--q", "Caldera queue"]
    env = {"PATH": os.defpath, "HOME": str(tmp_path), "REMEMBRANCER_QUERY_LOG": "off"}
    allowed = subprocess.run(
        [*command, "--as", "dana"], cwd=tmp_path, env=env,
        check=True, capture_output=True, text=True,
    )
    denied = subprocess.run(
        [*command, "--as", "guest"], cwd=tmp_path, env=env,
        check=True, capture_output=True, text=True,
    )
    assert "blue console" in allowed.stdout
    assert source in allowed.stdout
    assert "(no matches)" in denied.stdout
    assert source not in denied.stdout

    raw = subprocess.run(
        [*command, "--as", "dana", "--insist"], cwd=tmp_path, env=env,
        check=True, capture_output=True, text=True,
    )
    assert source in raw.stdout
    assert "blue console" in raw.stdout
