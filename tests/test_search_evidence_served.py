"""The ``evidence`` block of ``remembrancer_search``, read from the response a caller gets.

On a file workspace and on a note store in SQLite: it never changes a result
row, it is absent when switched off, and it judges the note that was served.
All notes are synthetic.
"""
from __future__ import annotations

import inspect
import json

import pytest

import mcp.server as server
from tests.test_note_store_search import _config, _workspace, no_full_access  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_full_access")
STORE = "sqlite:state/notes.sqlite3"


@pytest.fixture(params=["files", "store"])
def root(request, tmp_path, monkeypatch):
    root = _workspace(tmp_path, STORE)
    (root / "state" / "suppressed.json").write_text(json.dumps(["pub-falcon-retired"]))
    if request.param == "files":
        _config(root)
    monkeypatch.setenv("REMEMBRANCER_IDENTITY", "alice")   # the server's pin, never a claim
    return root


def _search(root, question):
    return server._do_search(question, None, 5, None, root=str(root), include_workspace=False)


def _switch(root, on):
    config = json.loads((root / "config.json").read_text())
    config["retrieval"]["evidence_advisory"] = on
    (root / "config.json").write_text(json.dumps(config))


def test_a_name_found_only_in_the_body_counts(root):
    out = _search(root, "Is Quokka in the falcon budget?")
    assert out["results"][0]["name"] == "red-falcon-budget"
    assert "quokka" not in json.dumps(out["results"]).lower()   # the body alone has it
    assert out["evidence"]["status"] == "no_gap_detected"


def test_a_note_the_caller_cannot_read_counts_for_nothing(root, monkeypatch):
    monkeypatch.setenv("REMEMBRANCER_IDENTITY", "bob")
    out = _search(root, "Is Quokka in the falcon budget?")
    assert out["results"] and out["evidence"]["status"] == "insufficient_evidence"
    assert "red-falcon-budget" not in json.dumps(out)


def test_a_replaced_version_counts_for_nothing(root):
    out = _search(root, "Does the falcon plan use the Zeppelin?")
    assert "pub-falcon-plan" in [row["name"] for row in out["results"]]
    assert out["evidence"]["status"] == "insufficient_evidence"


def test_the_rows_are_the_same_with_the_block_off(root):
    on = _search(root, "Is Quokka in the falcon budget?")
    _switch(root, False)
    off = _search(root, "Is Quokka in the falcon budget?")
    assert "evidence" not in off
    assert {k: v for k, v in on.items() if k != "evidence"} == off


def test_the_block_never_costs_a_row_at_the_size_cap(root, monkeypatch):
    question = "Is Quokka in the falcon budget?"
    _switch(root, False)
    off = _search(root, question)
    assert len(off["results"]) > 1
    size = len(json.dumps(off, default=str))
    _switch(root, True)
    monkeypatch.setattr(server, "MAX_RESPONSE_CHARS", size)     # exactly full without it
    full = _search(root, question)
    assert full["results"] == off["results"] and "evidence" not in full
    monkeypatch.setattr(server, "MAX_RESPONSE_CHARS", size + 2000)
    assert "evidence" in _search(root, question)


def test_an_unreadable_store_gives_no_verdict(tmp_path, monkeypatch):
    # "The notes hold no answer" must never stand for "the notes could not be read".
    from retrieve import store_search

    root = _workspace(tmp_path, STORE)

    def down(*_args, **_kwargs):
        raise OSError("database gone")

    monkeypatch.setattr(store_search, "served_bodies", down)
    out = _search(root, "Is Quokka in the falcon budget?")
    assert out["results"] and "evidence" not in out


def test_a_failed_search_gives_no_verdict(root, monkeypatch):
    from retrieve import query

    def down(*_args, **_kwargs):
        raise OSError("notes gone")

    monkeypatch.setattr(query, "search", down)
    monkeypatch.setattr(query, "search_full_scan", down)
    out = _search(root, "Is Quokka in the falcon budget?")
    assert out["results"] == [] and "evidence" not in out


def test_an_unreadable_note_file_gives_no_verdict(tmp_path, monkeypatch):
    from remembrancerlib import note

    root = _workspace(tmp_path, STORE)
    _config(root)
    monkeypatch.setenv("REMEMBRANCER_IDENTITY", "alice")
    parse, calls = note.parse_frontmatter, []

    def unreadable(text):
        if server._search_evidence.__name__ in _callers():
            calls.append(1)
            raise UnicodeDecodeError("utf-8", b"x", 0, 1, "bad")
        return parse(text)

    monkeypatch.setattr(note, "parse_frontmatter", unreadable)
    out = _search(root, "Is Quokka in the falcon budget?")
    assert calls and out["results"] and "evidence" not in out


def test_a_search_that_found_nothing_says_so(root):
    out = _search(root, "xylophone")
    assert out["results"] == [] and out["evidence"]["status"] == "insufficient_evidence"


def _callers():
    return {frame.function for frame in inspect.stack(0)}


class _Registry:
    """Stands in for FastMCP: keeps the description each tool is registered with."""

    def __init__(self, *_args, **_kwargs):
        self.described: dict[str, str] = {}

    def tool(self):
        def register(fn):
            self.described[fn.__name__] = fn.__doc__ or ""
            return fn
        return register


@pytest.mark.parametrize("on", [True, False])
def test_the_search_tool_speaks_of_the_block_only_when_it_is_on(root, monkeypatch, on):
    _switch(root, on)
    monkeypatch.setattr(server, "ROOT", str(root))
    monkeypatch.setattr(server, "_import_fastmcp", lambda: _Registry)
    described = server._build_server().described
    assert ("evidence.status" in described["remembrancer_search"]) is on
