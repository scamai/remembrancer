"""Stub the model's consolidation decision for ``distill.engine.run``.

``run`` asks for decisions in waves (``consolidate_many``) and re-asks one
cluster alone (``consolidate``) when an earlier write changed its prompt, so a
test that fakes the model's answer replaces both doors with the same function.
"""
from __future__ import annotations


def stub_consolidation(monkeypatch, engine_module, fake) -> None:
    """Answer every engine decision with ``fake(cluster, candidates, client)``."""
    monkeypatch.setattr(engine_module, "consolidate", fake)
    monkeypatch.setattr(
        engine_module,
        "consolidate_many",
        lambda pairs, client, **_kwargs: [
            fake(cluster, candidates, client) for cluster, candidates in pairs
        ],
    )
