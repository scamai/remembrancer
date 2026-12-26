"""The rule behind the ``evidence`` advisory on ``remembrancer_search`` (retrieve/evidence.py).

What a caller receives (rows unchanged, nothing revealed, the off switch) is in
``tests/test_search_evidence_served.py``.
"""
from __future__ import annotations


import pytest

from retrieve import evidence


# ─── The rule, unit level ───

@pytest.mark.parametrize("question, expected", [
    ("Who is our contact at Polaris Mining?", ["polaris", "mining"]),
    ("What was the outcome of the 2025 Series A?", ["2025", "series"]),
    ("Do CI jobs run on hosted runners?", ["ci"]),
    ("Why did we move to ClickHouse?", ["clickhouse"]),
    ("Kestrel battery life?", []),                       # sentence start: not a name
    ("What changed in May 2026?", ["2026"]),             # calendar words never count
    ("what is the parking policy at the reno warehouse", []),  # lower case fails open
    ("Is it 4.0? Polaris said so.", ["4", "0"]),         # second sentence start too
    ("Ask Polaris. Reno is next", ["polaris"]),
    ("", []),
])
def test_question_identifiers(question, expected):
    assert evidence.question_identifiers(question) == expected


def _row(name, description="", body=""):
    return {"name": name, "description": description, "body": body}


def test_assess_statuses():
    empty = evidence.assess("Who is our contact at Polaris Mining?", [])
    assert (empty["status"], empty["reason"]) == (evidence.INSUFFICIENT, "no_results")

    near_miss = evidence.assess("Who is our contact at Polaris Mining?",
                                [_row("sales-meridian-contact", "Our contact at Meridian",
                                      "Dario Lindqvist")])
    assert near_miss["status"] == evidence.INSUFFICIENT
    assert near_miss["unmatched"] == ["polaris", "mining"]
    assert "polaris, mining" in near_miss["advisory"]

    answered = evidence.assess("Who is our contact at Polaris Mining?",
                               [_row("a", "Polaris Mining contact", "")])
    assert (answered["status"], answered["reason"]) == (evidence.NO_GAP,
                                                        "identifiers_matched")
    generic = evidence.assess("what is our runway", [_row("a")])
    assert (generic["status"], generic["reason"]) == (evidence.NO_GAP, "no_identifiers")


def test_one_note_must_name_every_identifier():
    split = [_row("a", "Polaris quarterly review"), _row("b", "Mining equipment")]
    out = evidence.assess("Who is our contact at Polaris Mining?", split)
    assert out["status"] == evidence.INSUFFICIENT
    assert len(out["unmatched"]) == 1


def test_only_the_first_rows_are_read():
    filler = [_row(f"n{i}", "unrelated") for i in range(evidence.EVIDENCE_ROWS)]
    out = evidence.assess("Where is Reno?", filler + [_row("late", "Reno office")])
    assert out["status"] == evidence.INSUFFICIENT
    assert out["checked_rows"] == evidence.EVIDENCE_ROWS
    early = evidence.assess("Where is Reno?", [_row("first", "Reno office")] + filler)
    assert early["status"] == evidence.NO_GAP


def test_matching_is_stemmed_and_reads_body_and_entities():
    assert evidence.assess("How many Antennas?", [_row("a", "", "one antenna")])[
        "status"] == evidence.NO_GAP
    by_entity = evidence.assess("Status of Acme?", [{"name": "x", "entities": ["customer:acme"]}])
    assert by_entity["status"] == evidence.NO_GAP


