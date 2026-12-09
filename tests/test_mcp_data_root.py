import json
import os
from pathlib import Path
import subprocess
import sys

from remembrancerlib import Note, write_note


def test_server_process_reads_workspace_acl_and_notes_from_selected_root(tmp_path):
    code = Path(__file__).resolve().parents[1]
    release = tmp_path / "current"
    release.symlink_to(code, target_is_directory=True)
    script = release / "mcp" / "server.py"
    data = tmp_path / "workspace"
    data.mkdir()
    selected = tmp_path / "selected"
    selected.symlink_to(data, target_is_directory=True)
    (data / "config.json").write_text(json.dumps({
        "identities": {"dana": ["eng"], "guest": []},
        "identity": {"trust_caller_claims": False},
    }), encoding="utf-8")
    source = "git:" + "b" * 40
    write_note(Note(
        name="caldera-recovery",
        description="Caldera recovery requires a blue console",
        domain="eng",
        acl=["eng"],
        provenance=[source],
    ), str(data / "context"))
    worker = """
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("local_server", sys.argv[1])
server = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = server
spec.loader.exec_module(server)
print(json.dumps({
    "code_root": server.CODE_ROOT,
    "data_root": server.ROOT,
    "results": server._do_search("Caldera recovery", None, 3, None)["results"],
}))
"""
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "REMEMBRANCER_DATA_ROOT": str(selected),
        "REMEMBRANCER_QUERY_LOG": "off",
        "REMEMBRANCER_AUDIT_LOG": "off",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    receipts = {}
    for identity in ("dana", "guest"):
        result = subprocess.run(
            [sys.executable, "-c", worker, str(script)], cwd=tmp_path,
            env={**env, "REMEMBRANCER_IDENTITY": identity},
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout)
        assert receipt["code_root"] == str(code)
        assert receipt["data_root"] == str(data)
        receipts[identity] = receipt["results"]
    assert len(receipts["dana"]) == 1
    assert receipts["dana"][0]["name"] == "caldera-recovery"
    assert source in receipts["dana"][0]["provenance"]
    assert receipts["guest"] == []
