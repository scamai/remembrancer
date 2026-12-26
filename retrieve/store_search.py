#!/usr/bin/env python3
"""Serve ``search`` and ``get_note`` from the opt-in note-version store.

OPT-IN.  ``retrieve.query.search``, ``search_full_scan`` and ``get_note`` call
into this module only when ``config.json`` sets ``retrieval.note_store`` to a
SQLite or PostgreSQL store spec; absent, ``"files"`` or null, nothing here runs
and the file-backed path is unchanged.  ``remembrancer_search`` / ``remembrancer_get_note``
reach it through those functions.

What is the same as the file-backed path (``retrieve/query.py``):

* ACL: the same ``grants_for`` / ``visible`` semantics.  The database applies
  them first (forbidden versions never leave it), and every returned note is
  checked again with ``visible``.
* Suppression (``state/suppressed.json``, name or slug), trust, verification,
  lifecycle, supersession edges, entity scope, history opt-in, score
  penalties, ranking terms, freshness, memory, query log and open log: the
  same helpers, run on the notes the store returns.
* With ``retrieval.decisions: "store"`` (``retrieve/store_decisions.py``)
  the tombstones, the human trust journal and the verifier verdicts come from
  the store's decision log, and source retirements and producer lifecycles
  from its governance journals, read in the same snapshot as the notes.  They
  go through the same parsers and gates.
* Only the head version of a note is served.  Older versions and their
  sources are never searched, snipped or cited.

What differs:

* Ranking has the file path's two stages: Okapi BM25 (same constants and
  tokenizer) over name, description, tags and index keys, then a BM25 re-rank
  of the top ``body_rerank_pool`` bodies blended in with
  ``body_rerank_weight``.  Stage-one statistics come from every head version
  the caller may read, not from the notes that pass every gate; index keys are
  chosen when the index is refreshed.  SQLite and PostgreSQL return the same
  scores, because the score is computed here from the tokens the database
  stores.
* A time range filters the candidates after matching.
* At most ``MAX_CANDIDATES`` matches go through the gates: every matching
  head is scored, and the lowest scores are cut.  ``note_store_truncated`` in
  the call's telemetry says whether a cut happened.
* A query with no searchable token returns nothing (the file path ranks every
  note by date for a time-only query).
* Each row carries ``snippet`` (from the served version only), ``citations``
  (that version's sources) and ``note_version`` (number, id, content hash,
  backend), so a reader can tell which version a citation came from.  Nothing
  here opens the cited event.

    python3 retrieve/store_search.py --root . import --run-id import-1   # Markdown -> store
    python3 retrieve/store_search.py --root . refresh                    # index new versions
    python3 retrieve/store_search.py --root . status
    python3 retrieve/store_search.py --root . export --out /tmp/context  # store -> Markdown
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

if os.path.dirname(os.path.dirname(os.path.abspath(__file__))) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from remembrancerlib import FULL_ACCESS, bind_loaded_auto_approvals, bind_loaded_human_trust, \
    bind_loaded_producer_lifecycles, bind_loaded_source_retirements, load_suppressed, \
    active_supersession_targets, human_trust_valid, producer_lifecycle_valid, \
    source_retirement_valid
from remembrancerlib.note import _is_suppressed, _suppressed_slugs
from remembrancerlib.store.notes import NoteStoreError, import_markdown, note_store_mode, \
    note_store_target, open_note_store, suppressed_note_files
from remembrancerlib.store.search import (Matches, SearchIndexError, query_tokens,
                                   refresh_search_index, search_snapshot)
from retrieve.bm25 import B, K1, TOKENIZER_VERSION, _strip_suffix, tokenize, word_spans
from retrieve.store_decisions import ServedDecisions, decisions_source, served_decisions

_log = logging.getLogger("remembrancer.store_search")
#: Recorded in the index; a tokenizer change refuses searches until a rebuild.
TOKENIZER_ID = f"retrieve.bm25.tokenize/{TOKENIZER_VERSION}"
#: Best-scored matches kept per query for the gates.  Every matching head is
#: scored first, so the cut drops the lowest scores, never an older note.
MAX_CANDIDATES = 2000
SNIPPET_CHARS = 240

__all__ = ["store_spec", "open_configured_store", "search", "get_note", "refresh",
           "refresh_committed",
           "import_corpus", "export_corpus", "load_corpus", "corpus_revision",
           "SearchIndexError", "TOKENIZER_ID"]


# ─── Configuration ───────────────────────────────────────────────────────────

def store_spec(cfg: dict, root: str) -> Any | None:
    """The configured store spec, or None for the file-backed default.

    A relative SQLite path is resolved against ``root``.  A malformed spec
    raises ``ValueError``: a misconfigured store must not quietly serve files.
    """
    spec = (cfg.get("retrieval") or {}).get("note_store")
    backend, target = note_store_target(spec)
    if backend == "files":
        return None
    if backend == "sqlite":
        path = target if os.path.isabs(target) else os.path.join(root, target)
        options = dict(spec) if isinstance(spec, dict) else {}
        options.update(backend="sqlite", path=path)
        options.pop("target", None)
        return options
    return spec


def open_configured_store(cfg: dict, root: str, *, create: bool = False):
    spec = store_spec(cfg, root)
    if spec is None:
        return None
    # SQLite specs are normalized to a mapping. PostgreSQL also accepts a string.
    if (isinstance(spec, dict) and spec.get("backend") == "sqlite"
            and not create and not os.path.exists(spec["path"])):
        raise NoteStoreError(f"configured note store does not exist: {spec['path']}")
    return open_note_store(spec)


# ─── Notes from the store ────────────────────────────────────────────────────

def _labels(grants) -> list[str] | None:
    """Database ACL labels: None is full access, [] public notes only."""
    return None if grants is FULL_ACCESS else sorted(grants)


@dataclass(frozen=True)
class _Decided:
    """The decisions one call serves: tombstones, trust audit, verifier audit.

    ``stored`` holds the store's audits that notes are bound against; ``None``
    means re-read the journals in ``state/`` per binding, as ``load_notes`` does."""

    suppressed: set
    human_audit: Any
    verification_audit: Any
    stored: ServedDecisions | None = None


def _file_decisions(root: str, suppressed: set | None = None) -> _Decided:
    from retrieve.verification import load_verification_audit
    from remembrancerlib import load_human_trust_audit

    verification_audit = load_verification_audit(root)
    human_audit = load_human_trust_audit(root)
    return _Decided(load_suppressed(root) if suppressed is None else suppressed,
                    human_audit, verification_audit)


def _store_decisions(snapshot, root: str) -> _Decided:
    """The store's decision log, read in the snapshot that serves the notes."""
    served = served_decisions(snapshot, root)
    return _Decided(served.suppressed, served.human_audit, served.verification_audit, served)


def _excluded(snapshot, suppressed: set[str]) -> list[str]:
    """Stored names that ``state/suppressed.json`` tombstones (name or slug)."""
    if not suppressed:
        return []
    slugs = _suppressed_slugs(suppressed)
    return [name for name in snapshot.names() if _is_suppressed(name, suppressed, slugs)]


def _bound_notes(versions, root: str, verification_audit,
                 stored: ServedDecisions | None = None) -> dict[str, tuple[Any, Any]]:
    """{name: (note, version)} with every lifecycle binding ``load_notes`` makes.

    ``stored`` given (decisions kept in the store): trust, source retirements
    and producer lifecycles are bound against its audits; otherwise against
    the journals in ``state/``, as ``load_notes`` does."""
    pairs: dict[str, tuple[Any, Any]] = {}
    for version in versions:
        note = version.note()
        note.path = os.path.join(root, "context", version.relative_path())
        pairs[version.name] = (note, version)
    notes = [note for note, _ in pairs.values()]
    if stored is None:
        bind_loaded_human_trust(notes, root)
        bind_loaded_source_retirements(notes, root)
        bind_loaded_producer_lifecycles(notes, root)
    else:
        for note in notes:
            note._human_trust_audit_match = human_trust_valid(note, stored.human_audit)
            note._source_retirement_audit_match = source_retirement_valid(
                note, stored.source_audit)
            note._producer_lifecycle_audit_match = producer_lifecycle_valid(
                note, stored.producer_audit)
    bind_loaded_auto_approvals(notes, root, verification_audit)
    return pairs


def _edge_targets(served: dict, superseding: dict, human_audit) -> set[str]:
    """Active supersession targets among the caller's readable heads.

    Every readable head that carries a ``supersedes`` link is in
    ``superseding``, so each served note's incoming edges, competing heads and
    any cycle through it are all present: the result equals the full-corpus
    projection for every served note.  One note per name (a note in both maps
    counted twice would read as an ambiguous duplicate).
    """
    by_name = {name: pair[0] for name, pair in superseding.items()}
    by_name.update((name, pair[0]) for name, pair in served.items())
    return active_supersession_targets(list(by_name.values()), human_audit)


def _memory_view(root: str, cfg: dict, names, others):
    """``MemoryView`` for the notes called ``names``, with the other notes of
    their relationships taken from the store, whatever ``context/`` still holds.

    ``others(names)`` gives those notes without the suppressed ones; one that is
    absent or changed expires the relationship."""
    from retrieve.maintenance import MemoryView, _fingerprint

    view = MemoryView(root, cfg)
    rows = view.snapshot.get("notes", {})
    needed: set[str] = set()
    for name in names:
        row = rows.get(name)
        dependencies = row.get("dependencies") if isinstance(row, dict) else None
        needed.update(dependencies if isinstance(dependencies, dict) else ())
    by_name = {note.name: note for note in others(needed)} if needed else {}

    def dependency(name, _binding):
        note = by_name.get(name)
        return (None, None) if note is None else (note, _fingerprint(note))

    view._dependency = dependency
    return view


def _store_fields(entry: dict, version, backend: str) -> dict:
    entry["citations"] = [{"kind": kind, "ref": ref} for kind, ref in version.sources]
    entry["note_version"] = {"backend": backend, "version": version.version,
                             "version_id": version.version_id,
                             "content_sha256": version.content_sha256}
    return entry


# ─── The whole corpus ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StoredCorpus:
    """What ``load_notes`` returns, from the store: one snapshot's heads without
    the suppressed ones, each bound to its decisions, and the verifier audit the
    read gates take.  ACL, verification and supersession stay with the caller."""

    notes: list
    verification_audit: Any

    def memory_view(self, root: str, cfg: dict):
        """``_memory_view`` over this corpus."""
        return _memory_view(root, cfg, [note.name for note in self.notes],
                            lambda _names: self.notes)


def _opened(root: str, cfg: dict):
    """(decisions source, store) in store mode; an unusable setting raises."""
    try:
        return decisions_source(cfg), open_configured_store(cfg, root)
    except ValueError as exc:
        raise NoteStoreError(f"the configured note store is unusable: {exc}") from exc


def load_corpus(root: str, cfg: dict) -> StoredCorpus | None:
    """Every stored note a reader of the whole corpus may start from, or None
    when files are the corpus (read them with ``load_notes``).

    A missing database or a malformed setting raises ``NoteStoreError``: never
    the files, and never an empty corpus that would look like no notes.
    """
    if not note_store_mode(cfg):
        return None
    root = os.path.abspath(root)
    source, store = _opened(root, cfg)
    try:
        decided = None if source == "store" else _file_decisions(root)
        with store.snapshot() as snapshot:
            decided = decided or _store_decisions(snapshot, root)
            hidden = set(_excluded(snapshot, decided.suppressed))
            heads = [head for head in snapshot.heads() if head.name not in hidden]
        pairs = _bound_notes(heads, root, decided.verification_audit, decided.stored)
        return StoredCorpus([note for note, _ in pairs.values()], decided.verification_audit)
    finally:
        store.close()


def served_bodies(root: str, cfg: dict, entries: list[dict]) -> dict[int, str]:
    """version_id -> body of the versions :func:`search` just served as ``entries``.

    It takes ids search returned, so the read gates have already run; an older
    or forbidden version is never among them.
    """
    store = open_configured_store(cfg, root)
    try:
        with search_snapshot(store) as s:
            found = s.versions([entry["note_version"]["version_id"] for entry in entries])
            return {version.version_id: version.note().body or "" for version in found}
    finally:
        store.close()


def corpus_revision(root: str, cfg: dict) -> tuple | None:
    """The store's append position (a new note, decision or journal line moves
    it), for a cache of :func:`load_corpus`; None when files are the corpus."""
    if not note_store_mode(cfg):
        return None
    _source, store = _opened(os.path.abspath(root), cfg)
    try:
        with store.snapshot() as snapshot:
            return snapshot.revision()
    finally:
        store.close()


# ─── Ranking ─────────────────────────────────────────────────────────────────

def _bm25(docs: list[tuple[str, ...]], tokens: list[str], n: int, avgdl: float,
          df: dict[str, int]) -> list[float]:
    """``retrieve.bm25.BM25.score`` on token lists, with given corpus statistics."""
    scores = []
    for doc in docs:
        freqs = Counter(doc)
        norm = K1 * (1.0 - B + B * (len(doc) / avgdl)) if avgdl else K1
        score = 0.0
        for term in tokens:
            f = freqs.get(term, 0)
            if f:
                d = df.get(term, 0)
                score += (math.log(1.0 + (n - d + 0.5) / (d + 0.5))
                          * (f * (K1 + 1.0)) / (f + norm))
        scores.append(score)
    return scores


def _stage_one(matches: Matches, tokens: list[str]) -> list[tuple[Any, float]]:
    """(candidate, score) above zero, best first.  Statistics: the caller's
    readable heads (the file path uses its eligible notes)."""
    n = matches.visible
    if not n or not tokens:
        return []
    scores = _bm25([c.tokens for c in matches.candidates], tokens, n,
                   matches.length_total / n, matches.df)
    out = [(c, score) for c, score in zip(matches.candidates, scores) if score > 0]
    out.sort(key=lambda pair: (-pair[1], pair[0].name))
    return out


def _body_rerank(ranked: list[tuple[Any, float]], bodies: dict[str, tuple[str, ...]],
                 tokens: list[str], weight: float) -> list[tuple[Any, float]]:
    """The file path's second stage: BM25 over the bodies of the top pool only
    (statistics from that pool), blended in with ``weight``."""
    docs = [bodies.get(note.name, ()) for note, _ in ranked]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n if n else 0.0
    df: Counter = Counter()
    for doc in docs:
        df.update(set(doc))
    scores = _bm25(docs, tokens, n, avgdl, df)
    return [(note, score + weight * body) for (note, score), body in zip(ranked, scores)]


def snippet(note, tokens: list[str], width: int = SNIPPET_CHARS) -> str:
    """The description or body line holding most query terms, cut to ``width``."""
    wanted = set(tokens)
    best, best_hits = "", 0
    lines = [str(note.description or "")] + str(note.body or "").splitlines()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        hits = len(wanted & set(tokenize(line)))
        if hits > best_hits:
            best, best_hits = line, hits
    if len(best) <= width:
        return best
    start = 0
    for offset, word in word_spans(best):
        if _strip_suffix(word) in wanted:
            start = max(0, offset - width // 4)
            break
    cut = best[start:start + width].strip()
    return ("…" if start else "") + cut + ("…" if start + width < len(best) else "")


# ─── Entry points ────────────────────────────────────────────────────────────

def search(query: str, identity: str | None, k: int | None, entity: str | None,
           root: str, current_only: bool, verified_only: bool, include_history: bool,
           *, cfg: dict) -> list[dict]:
    """``retrieve.query.search`` served from the configured note store."""
    from retrieve import query as q
    from retrieve import telemetry
    from retrieve.freshness import FreshnessContext
    from retrieve.timeparse import parse_time_range

    started = time.monotonic()
    rcfg = q._retrieval_cfg(cfg)
    tcfg = q._trust_cfg(cfg)
    pool = max(0, int(k if k is not None else rcfg["candidate_pool"]))
    grants = q.grants_for(identity, root)
    labels = _labels(grants)
    hide = False if include_history else bool(rcfg.get("hide_superseded", True))
    current = False if include_history else current_only
    from_store = decisions_source(cfg) == "store"   # malformed: raises, never files
    decided = None if from_store else _file_decisions(root)
    time_range = parse_time_range(query)
    tokens = query_tokens(tokenize, q._rank_query(time_range[2] if time_range else query, rcfg))
    ranking = q.RankingContext.load(root, cfg, include_history=include_history)
    body_pool = rcfg["body_rerank_pool"]
    body_weight = rcfg["body_rerank_weight"]
    window = max(2 * pool, body_pool, 50)

    store = open_configured_store(cfg, root)
    try:
        with search_snapshot(store) as s:
            d = _store_decisions(s.snapshot, root) if from_store else decided
            verification_audit, human_audit, suppressed = (
                d.verification_audit, d.human_audit, d.suppressed)
            excluded = _excluded(s.snapshot, suppressed)
            s.check(TOKENIZER_ID)
            matches = s.match(tokens, labels=labels, excluded=excluded)
            scored = _stage_one(matches, tokens)
            truncated = len(scored) > MAX_CANDIDATES
            scored = scored[:MAX_CANDIDATES]
            superseding = _bound_notes(
                s.superseding_heads(labels=labels, excluded=excluded) if scored else [],
                root, verification_audit, d.stored)
            raw = {candidate.name: score for candidate, score in scored}
            served: dict[str, tuple[Any, Any]] = {}
            eligible: list = []
            edge_targets: set[str] = set()
            for start in range(0, len(scored), window):
                chunk = [candidate.version_id for candidate, _ in scored[start:start + window]]
                served.update(_bound_notes(s.versions(chunk), root, verification_audit,
                                           d.stored))
                edge_targets = _edge_targets(served, superseding, human_audit)
                eligible = [
                    note for note, _ in served.values()
                    if not _is_suppressed(note.name, suppressed)  # the database excluded it too
                    and q._eligible(
                        note, ambiguous_names=set(), grants=grants, entity=entity,
                        root=root, current_only=current, hide_superseded=hide,
                        verified_only=verified_only, edge_targets=edge_targets,
                        verification_audit=verification_audit, human_audit=human_audit,
                        hide_verification_failures=tcfg["hide_verification_failures"])
                ]
                if len(eligible) >= max(pool, body_pool):
                    break
            eligible = q._apply_time_filter(eligible, time_range)
            first = sorted(((note, raw[note.name]) for note in eligible),
                           key=lambda pair: (-pair[1], pair[0].name))
            if body_pool > 0 and body_weight > 0 and len(first) > 1:
                top = first[:body_pool]
                ids = {served[note.name][1].version_id: note.name for note, _ in top}
                bodies = {ids[vid]: body for vid, body in s.body_tokens(ids).items()}
                first = _body_rerank(top, bodies, tokens, body_weight) + first[body_pool:]
            memory_view = _memory_view(
                root, cfg, [note.name for note, _ in first],
                lambda names: [head.note() for head in s.readable_heads(
                    names, labels=None, excluded=excluded)])
    finally:
        store.close()

    ranked = [(note, q._adjust_score(note, score, edge_targets,
                                     tcfg["proposed_rank_penalty"], human_audit, ranking))
              for note, score in first]
    ranked = q._sort_ranked(q._apply_recency(ranked, ranking))
    ranked = memory_view.rank(ranked, include_history=include_history)
    freshness = FreshnessContext.load(root, cfg)
    contested_root = q._contested_root(root, cfg)
    entries = []
    for note, score in ranked[:pool]:
        entry = q._note_to_entry(note, score, root, verification_audit, human_audit,
                                 freshness=freshness, contested_root=contested_root,
                                 memory_view=memory_view)
        entry["snippet"] = snippet(note, tokens)
        entries.append(_store_fields(entry, served[note.name][1], store.backend))
    duration_ms = int((time.monotonic() - started) * 1000)
    telemetry.set_value("duration_ms", duration_ms)
    telemetry.set_value("path", "note_store")
    telemetry.set_value("note_store_truncated", truncated)
    q._log_query(root, query, identity, entries, cfg, duration_ms=duration_ms)
    return entries


def get_note(name: str, identity: str | None, root: str, full: bool,
             include_history: bool, *, cfg: dict) -> dict | None:
    """``retrieve.query.get_note`` served from the configured note store."""
    from retrieve import query as q
    from retrieve.freshness import FreshnessContext
    from retrieve.maintenance import record_open
    from retrieve.verification import verification_allows_answer

    rcfg = q._retrieval_cfg(cfg)
    tcfg = q._trust_cfg(cfg)
    grants = q.grants_for(identity, root)
    labels = _labels(grants)
    from_store = decisions_source(cfg) == "store"   # malformed: raises, never files
    decided = None
    if not from_store:
        suppressed = load_suppressed(root)
        if _is_suppressed(str(name or ""), suppressed):
            return None
        decided = _file_decisions(root, suppressed)
    store = open_configured_store(cfg, root)
    try:
        with search_snapshot(store) as s:
            d = _store_decisions(s.snapshot, root) if from_store else decided
            verification_audit, human_audit, suppressed = (
                d.verification_audit, d.human_audit, d.suppressed)
            if _is_suppressed(str(name or ""), suppressed):
                return None
            excluded = _excluded(s.snapshot, suppressed)
            s.check(TOKENIZER_ID)
            heads = s.readable_heads([name], labels=labels, excluded=excluded)
            if len(heads) != 1:
                return None   # absent, suppressed or forbidden: indistinguishable
            served = _bound_notes(heads, root, verification_audit, d.stored)
            superseding = ({} if include_history else _bound_notes(
                s.superseding_heads(labels=labels, excluded=excluded),
                root, verification_audit, d.stored))
            memory_view = _memory_view(
                root, cfg, [name],
                lambda names: [head.note() for head in s.readable_heads(
                    names, labels=None, excluded=excluded)])
    finally:
        store.close()
    note, version = served[name]
    if not q.visible(note, grants):
        return None
    if not verification_allows_answer(note, verification_audit,
                                      enabled=tcfg["hide_verification_failures"],
                                      human_audit=human_audit):
        return None
    if not include_history and q._is_superseded(
            note, _edge_targets(served, superseding, human_audit), human_audit):
        return None
    entry = q._note_to_entry(note, 0.0, root, verification_audit, human_audit,
                             freshness=FreshnessContext.load(root, cfg),
                             memory_view=memory_view)
    body = note.body or ""
    if not full:
        cap = rcfg["max_slice_tokens"] * 4
        if len(body) > cap:
            body = body[:cap].rstrip() + "\n\n…[truncated]"
    entry["body"] = body
    entry["structured"] = getattr(note, "structured", None)
    entry.pop("score", None)
    _store_fields(entry, version, store.backend)
    record_open(root, name, cfg)
    return entry


# ─── Maintenance ─────────────────────────────────────────────────────────────

def refresh(root: str, *, rebuild: bool = False) -> dict:
    """Index every stored version that has no index row yet."""
    from retrieve import query as q

    root = os.path.abspath(root)
    store = open_configured_store(q._load_config(root), root)
    if store is None:
        raise NoteStoreError("retrieval.note_store is not set; nothing to index")
    try:
        with store.snapshot() as snap:
            if decisions_source(q._load_config(root)) == "store":
                suppressed = served_decisions(snap, root).suppressed
            else:
                suppressed = load_suppressed(root)
            excluded = _excluded(snap, suppressed)
        result = refresh_search_index(store, tokenize=tokenize, tokenizer_id=TOKENIZER_ID,
                                      excluded=excluded, rebuild=rebuild)
    finally:
        store.close()
    return {"indexed": result.indexed, "keyed": result.keyed, "rebuilt": result.rebuilt,
            "total": result.total, "backend": store.backend}


def refresh_committed(root: str) -> None:
    """Index what a person's write just committed.  The commit stands either
    way: the next refresh, by any writer or the pipeline, catches up."""
    try:
        refresh(root)
    except (NoteStoreError, OSError):
        _log.exception("a committed change is not in the search index yet")


def import_corpus(root: str, *, run_id: str, author: str = "store-import",
                  allow_normalize: bool = False, suppressed: str = "refuse") -> dict:
    """``context/`` -> the configured store as one batch, then ``refresh``.

    ``suppressed`` is ``import_markdown``'s: by default a tombstoned note file
    refuses the import, so a cutover never drops one silently.  With
    ``"include"`` and ``retrieval.decisions: "store"``, every tombstoned note
    must already be hidden by the store's own decision log (import the
    decisions first): otherwise it would be served from the moment it is
    stored.  With decisions in ``state/`` the same ``suppressed.json`` that
    selected them hides them.
    """
    from retrieve import query as q

    root = os.path.abspath(root)
    cfg = q._load_config(root)
    store = open_configured_store(cfg, root, create=True)
    if store is None:
        raise NoteStoreError("retrieval.note_store is not set")
    context = os.path.join(root, "context")
    try:
        if suppressed == "include" and decisions_source(cfg) == "store":
            with store.snapshot() as snap:
                hidden = served_decisions(snap, root).suppressed
            slugs = _suppressed_slugs(hidden)
            exposed = sorted(n.name for n in suppressed_note_files(context)
                             if not _is_suppressed(n.name, hidden, slugs))
            if exposed:
                raise NoteStoreError(
                    f"{len(exposed)} tombstoned note(s) are not suppressed in the store's "
                    f"decision log (first: {exposed[0]!r}) and would be served once stored. "
                    "Run store_decisions.py import first. Nothing imported")
        result = import_markdown(store, context, run_id=run_id, author=author,
                                 allow_normalize=allow_normalize, suppressed=suppressed)
    finally:
        store.close()
    return {"versions": len(result.versions), "unchanged": len(result.unchanged),
            "normalized": result.normalized, "suppressed_stored": len(result.suppressed),
            "suppressed_skipped": result.suppressed_skipped, "index": refresh(root)}


def export_corpus(root: str, dest_dir: str) -> dict:
    """Every stored head as Markdown into an empty directory (rollback).

    Tombstoned notes stored with ``--include-suppressed`` are exported too, as
    their files were on disk before the import; ``state/suppressed.json``
    (``store_decisions.py export``) keeps hiding them."""
    from retrieve import query as q

    root = os.path.abspath(root)
    store = open_configured_store(q._load_config(root), root)
    if store is None:
        raise NoteStoreError("retrieval.note_store is not set; nothing to export")
    try:
        with store.snapshot() as snap:
            written = snap.export_markdown(dest_dir)
    finally:
        store.close()
    return {"exported": len(written), "dest": os.path.abspath(dest_dir)}


def main(argv: list[str] | None = None) -> int:
    from retrieve import query as q

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=".")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="store the Markdown corpus, then index it")
    imp.add_argument("--run-id", required=True)
    imp.add_argument("--author", default="store-import")
    imp.add_argument("--allow-normalize", action="store_true")
    tomb = imp.add_mutually_exclusive_group()
    tomb.add_argument("--include-suppressed", dest="suppressed", action="store_const",
                      const="include", help="store tombstoned notes; the tombstones keep "
                                            "hiding them")
    tomb.add_argument("--skip-suppressed", dest="suppressed", action="store_const",
                      const="skip", help="leave tombstoned notes out of the store")
    imp.set_defaults(suppressed="refuse")
    ref = sub.add_parser("refresh", help="index stored versions that have no index row")
    ref.add_argument("--rebuild", action="store_true")
    sub.add_parser("status", help="say whether searches would be served")
    exp = sub.add_parser("export", help="write every stored head as Markdown (rollback)")
    exp.add_argument("--out", required=True, help="an empty or new directory")
    args = parser.parse_args(argv)
    root = os.path.abspath(args.root)
    cfg = q._load_config(root)
    if args.command == "import":
        if store_spec(cfg, root) is None:
            parser.error("retrieval.note_store is not set")
        out = import_corpus(root, run_id=args.run_id, author=args.author,
                            allow_normalize=args.allow_normalize, suppressed=args.suppressed)
    elif args.command == "export":
        out = export_corpus(root, args.out)
    elif args.command == "refresh":
        out = refresh(root, rebuild=args.rebuild)
    else:
        store = open_configured_store(cfg, root)
        if store is None:
            parser.error("retrieval.note_store is not set")
        try:
            with search_snapshot(store) as s:
                try:
                    s.check(TOKENIZER_ID)
                    out = {"ready": True, "notes": len(s.snapshot.names())}
                except SearchIndexError as exc:
                    out = {"ready": False, "reason": str(exc)}
        finally:
            store.close()
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ready", True) else 1


if __name__ == "__main__":
    sys.exit(main())
