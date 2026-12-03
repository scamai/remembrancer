"""Coverage uses visible prose, excluding complete Markdown comments."""

from types import SimpleNamespace

import pytest

from distill.verify import (
    _body_material_candidates,
    _material_claim_units,
    _visible_body_lines,
)


@pytest.mark.parametrize(
    "title, expected",
    [
        ("Atlas<!-- hidden\nreview -->launched", "Atlas launched"),
        (
            "Atlas <!-- one --> launched <!-- two\nlines --> today",
            "Atlas launched today",
        ),
        ("Atlas <!-- unfinished", "Atlas <!-- unfinished"),
    ],
)
def test_note_title_coverage_preserves_visible_text(title, expected):
    note = SimpleNamespace(name="atlas", title=title)

    units, complete = _material_claim_units(note)

    assert units == [expected]
    assert complete


def _body_units(body: str) -> list[str]:
    units, complete = _material_claim_units(
        SimpleNamespace(name="atlas", title="atlas", body=body)
    )
    assert complete
    return units


@pytest.mark.parametrize(
    "body, expected",
    [
        # Visible text after a closing delimiter that ends a multi-line comment.
        ("<!-- hidden\nreview --> Atlas launched today.", ["Atlas launched today."]),
        # Visible suffix after a single-line comment that opens the line.
        ("<!-- note --> Atlas launched today.", ["Atlas launched today."]),
        # Visible prefix and suffix around a comment spanning lines stay one claim.
        ("Atlas <!-- a\nb --> launched today.", ["Atlas launched today."]),
        # Several comments on one line and across lines.
        (
            "<!-- a --> Atlas <!-- b --> launched <!-- c\nd --> today.",
            ["Atlas launched today."],
        ),
        # Comment-only lines still end the paragraph before them.
        (
            "Atlas launched.\n<!-- review -->\nBeta shipped.",
            ["Atlas launched.", "Beta shipped."],
        ),
        # A list item whose comment closes mid-item keeps the item.
        (
            "- Atlas <!-- x\ny --> launched.\n- Beta shipped.",
            ["Atlas launched.", "Beta shipped."],
        ),
        # A list item after a comment's closing delimiter is still a list item.
        (
            "<!-- review -->- Atlas launched.\n- Beta shipped.",
            ["Atlas launched.", "Beta shipped."],
        ),
        # A heading after the closing delimiter of a multi-line comment survives.
        ("<!-- a\nb -->\n# Atlas launched", ["Atlas launched"]),
    ],
)
def test_body_coverage_keeps_visible_text_after_comments(body, expected):
    assert _body_units(body) == expected


def test_body_comment_hides_fence_markers_inside_it():
    body = "<!-- draft\n```\nsecret\n```\n--> Atlas launched."

    assert _body_units(body) == ["Atlas launched."]


def test_body_fence_keeps_comment_syntax_literal():
    body = "```html\n<!-- shown --> code\n```\nAtlas <!-- x --> launched."

    # Body parsing keeps fenced text verbatim; the per-unit normaliser
    # (_plain_coverage_unit) then drops complete comments from every unit.
    assert _body_material_candidates(body)[0] == "<!-- shown --> code"
    assert _body_units(body) == ["code", "Atlas launched."]


def test_unclosed_body_comment_stays_visible():
    # An unclosed comment never hides the rest of the body from coverage.
    body = "Atlas launched.\n\n<!-- unfinished\nBeta shipped."

    assert _body_units(body) == ["Atlas launched.", "<!-- unfinished Beta shipped."]


def test_unclosed_comment_after_a_closed_one():
    body = "<!-- ok --> Atlas <!-- open\nBeta."

    assert _body_units(body) == ["Atlas <!-- open Beta."]


@pytest.mark.parametrize(
    "body, expected",
    [
        ("<!--" * 200_000 + " Atlas launched.", None),
        ("A<!--c-->" * 200_000, [("A " * 200_000, "text")]),
        ("<!-- c -->" * 200_000 + " Atlas launched.", [("Atlas launched.", "text")]),
        ("<!--\n" * 100_000 + "Atlas launched.", None),
    ],
)
def test_comment_scan_is_linear(body, expected):
    import time

    start = time.perf_counter()
    lines = _visible_body_lines(body)
    elapsed = time.perf_counter() - start
    if expected is None:
        # Unclosed: nothing hidden, every physical line kept as written.
        expected = [(line, "text") for line in body.splitlines()]
    assert lines == expected
    assert elapsed < 1.0
