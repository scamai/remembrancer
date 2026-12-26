"""Opt-in database stores for the engine's layers.

Nothing here is the default: the corpus is still the Markdown tree
under ``context/`` read by :func:`remembrancerlib.load_notes`.  A deployment opts in by
opening a store explicitly, or by setting ``retrieval.note_store`` in
``config.json`` to serve search and reads from one (``retrieve/store_search.py``).

* :mod:`remembrancerlib.store.notes` -- note identity, versions, evidence and
  supersession, with SQLite and PostgreSQL backends.
* :mod:`remembrancerlib.store.search` -- the derived full-text index over those
  versions and its permission-restricted reads.
* :mod:`remembrancerlib.store.decisions` -- suppression, trust and verification
  decisions as one ordered, version-bound log; served with
  ``retrieval.decisions: "store"`` (``retrieve/store_decisions.py``).

Layer-1 events have their own opt-in stores in :mod:`remembrancerlib.event_store`.
"""
