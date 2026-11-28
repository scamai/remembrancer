"""Coverage uses visible prose, excluding complete Markdown comments."""

from types import SimpleNamespace

import pytest

from distill.verify import _material_claim_units


@pytest.mark.parametrize("title, expected", [
    ("Atlas<!-- hidden\nreview -->launched", "Atlas launched"),
    ("Atlas <!-- one --> launched <!-- two\nlines --> today", "Atlas launched today"),
    ("Atlas <!-- unfinished", "Atlas <!-- unfinished"),
])
def test_note_title_coverage_preserves_visible_text(title, expected):
    note = SimpleNamespace(name="atlas", title=title)

    units, complete = _material_claim_units(note)

    assert units == [expected]
    assert complete
