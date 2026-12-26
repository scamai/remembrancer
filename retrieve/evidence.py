"""Evidence advisory for a search page: does any top note name what was asked?

BM25 returns lexical near-misses for questions the corpus cannot answer
("Who is our contact at Polaris Mining?" ranks the Meridian contact note
first). Search must keep returning those rows — they are useful navigation —
but the caller should be told when none of them is about the specific thing
the question names.

The rule (``identifier-coverage-v1``) is deterministic, needs no model call and
reads only rows the caller may already see:

1. **Identifiers** are the question words that name something specific: a word
   with a digit (``2025``, ``Q3``, ``4.0``), an acronym (``CI``, ``API``), a
   word with an inner capital (``ClickHouse``), or a capitalised word that does
   not start a sentence (``Polaris``, ``Reno``). Function words and calendar
   words (month and weekday names) never count: notes write dates as numbers.
2. A page is **insufficient** when it is empty, or when no single note among the
   first ``EVIDENCE_ROWS`` rows mentions every identifier (stemmed, in its name,
   description, body, entities or tags).
3. Otherwise the status is ``no_gap_detected``. That is NOT a claim that the
   page answers the question: a question with no identifiers is never flagged,
   so a lower-case or wholly generic question fails open to plain search.

It compares words, not meaning: a detail missing about something the notes do
name is not caught, and a synonym can be flagged although a note answers.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping

from retrieve.bm25 import STOPWORDS, _strip_suffix, tokenize

METHOD = "identifier-coverage-v1"
EVIDENCE_ROWS = 5
INSUFFICIENT = "insufficient_evidence"
NO_GAP = "no_gap_detected"

_CALENDAR_WORDS = frozenset(
    "january february march april may june july august september october "
    "november december jan feb mar apr jun jul aug sep sept oct nov dec "
    "monday tuesday wednesday thursday friday saturday sunday".split()
)
_CHUNK_RE = re.compile(r"\S+")
_WORD_RE = re.compile(r"[^\W_]+")
_SENTENCE_END_RE = re.compile(r"[.?!:]['\")\]]*\s+$")
_TEXT_FIELDS = ("name", "description", "body", "snippet")
_LIST_FIELDS = ("entities", "tags")


def _is_identifier(word: str, sentence_start: bool) -> bool:
    lowered = word.lower()
    if _strip_suffix(lowered) in STOPWORDS or lowered in _CALENDAR_WORDS:
        return False
    if any(ch.isdigit() for ch in word):
        return True
    if len(word) > 1 and word.isupper():
        return True
    if any(ch.isupper() for ch in word[1:]):
        return True
    return word[:1].isupper() and not sentence_start


def question_identifiers(query: str) -> list[str]:
    """Lower-cased identifier words of ``query`` in first-seen order, unique."""
    text = str(query or "")
    out: list[str] = []
    for chunk in _CHUNK_RE.finditer(text):
        sentence_start = chunk.start() == 0 or bool(
            _SENTENCE_END_RE.search(text[:chunk.start()]))
        for index, word in enumerate(_WORD_RE.findall(chunk.group())):
            if _is_identifier(word, sentence_start and index == 0):
                lowered = word.lower()
                if lowered not in out:
                    out.append(lowered)
    return out


def _row_terms(row: Mapping) -> set[str]:
    parts: list[str] = []
    for key in _TEXT_FIELDS:
        value = row.get(key)
        if value:
            parts.append(str(value))
    for key in _LIST_FIELDS:
        value = row.get(key) or []
        if isinstance(value, str):
            value = [value]
        parts.extend(str(item) for item in value if item)
    return set(tokenize(" ".join(parts)))


def assess(query: str, rows: Iterable[Mapping]) -> dict:
    """The ``evidence`` block of a search response.

    ``rows`` are the caller-visible ranked notes, best first, each a mapping
    with any of ``name``, ``description``, ``body``, ``snippet``, ``entities``
    and ``tags``. Only the first ``EVIDENCE_ROWS`` are read. Nothing here can
    see a note the caller could not, and the advisory names only words taken
    from the caller's own question.
    """
    checked = list(rows)[:EVIDENCE_ROWS]
    identifiers = question_identifiers(query)
    out: dict = {"method": METHOD, "checked_rows": len(checked),
                 "identifiers": identifiers}
    if not checked:
        out.update(status=INSUFFICIENT, reason="no_results", unmatched=[],
                   advisory="No readable note matched this question.")
        return out
    stems = {word: _strip_suffix(word) for word in identifiers}
    best_unmatched = identifiers
    for row in checked:
        terms = _row_terms(row)
        unmatched = [word for word in identifiers if stems[word] not in terms]
        if len(unmatched) < len(best_unmatched):
            best_unmatched = unmatched
        if not unmatched:
            break
    if best_unmatched:
        out.update(
            status=INSUFFICIENT, reason="unmatched_identifiers",
            unmatched=best_unmatched,
            advisory=("No single top result names everything asked; the closest does not"
                      " mention " + ", ".join(best_unmatched) + ". The results are related notes, not an answer; say the"
                        " evidence is insufficient rather than answer from them."))
        return out
    out.update(status=NO_GAP, reason=("no_identifiers" if not identifiers
                                      else "identifiers_matched"),
               unmatched=[])
    return out
