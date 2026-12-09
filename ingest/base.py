"""The connector contract — every source implements the SAME four stages, so
adding a source never changes anything downstream (the extensibility property).

    fetch(cursor)  -> raw items          # pull new items from the source API
    filter(raw)    -> kept               # THE anti-blowup valve: drop noise here
    normalize(kept)-> list[Event]        # map to the standard event shape
    + a watermark cursor so runs are incremental & idempotent

Concrete connectors subclass Connector and implement fetch/filter/normalize and
the `name`/`cursor_key` attributes. `run()` ties them together: pull from the
watermark, filter, normalize, label (domain+acl via governance), resolve entities
later in distillation, append to the event log, advance the cursor.

Credentials come from environment variables at runtime — NEVER committed.

Storage is the JSONL event log by default.  A connector may instead be handed
an opt-in local store (``event_store=`` an :class:`remembrancerlib.event_store.EventStore`,
e.g. SQLite or Postgres); ``run()`` then appends through that store, which
enforces the same immutable-event contract (validation, redaction, first
observer wins, whole-batch refusal on conflict).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from remembrancerlib import Event, append_events, iter_events, Cursors, Labeler  # noqa: E402
from remembrancerlib.cursor import CursorConflictError  # noqa: E402


def strict_connector_health() -> bool:
    """Whether an unavailable configured source must fail its process status.

    Connector CLIs remain convenient no-ops in credential-free developer/CI
    environments.  Governed unattended runs set ``REMEMBRANCER_CONNECTORS_STRICT=1``
    so missing auth, incomplete pagination, and corrupt continuation state are
    visible to per-source health monitoring instead of looking like zero deltas.
    """
    return os.environ.get("REMEMBRANCER_CONNECTORS_STRICT", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


class Connector:
    name: str = "base"            # source label, e.g. "slack"
    cursor_key: str = "base"      # key in state/cursors.json

    def __init__(self, config: dict[str, Any], events_dir: str = "events",
                 cursors: Cursors | None = None, labeler: Labeler | None = None,
                 event_store: Any = None):
        self.config = config
        self.events_dir = events_dir
        # None = the default file store via append_events (unchanged behavior).
        self.event_store = event_store
        # Explicit cursor providers and specialized run methods keep their own
        # semantics. The standard cursor-advancing runner can commit both writes.
        standard_runner = (type(self).run is Connector.run
                           and type(self).append is Connector.append
                           and type(self).new_cursor is not Connector.new_cursor)
        store_cursors = getattr(event_store, "cursors", None)
        use_store_cursors = standard_runner and (cursors is None or cursors is store_cursors)
        self._sql_cursors = store_cursors if use_store_cursors else None
        self.cursors = self._sql_cursors or cursors or Cursors()
        self.labeler = labeler or Labeler()

    # --- the three stages a subclass MUST implement -------------------------
    def fetch(self, cursor: str | None) -> Iterable[Any]:
        """Pull raw items newer than `cursor` from the source. Yield raw objects."""
        raise NotImplementedError

    def filter(self, raw: Any) -> bool:
        """Return True to keep this raw item. THE anti-blowup valve — be strict."""
        return True

    def normalize(self, raw: Any) -> Event:
        """Map one kept raw item to a standard Event. Use self.labeler.label(...)
        to set domain+acl; set provenance + a stable id (source:natural-id)."""
        raise NotImplementedError

    # --- the orchestration (subclasses usually don't override) --------------
    def new_cursor(self, raw_items: list[Any]) -> str | None:
        """Compute the new watermark from the items just pulled. Override if the
        source's cursor isn't simply 'the last item's id'."""
        return None

    def append(self, events: list[Event]) -> int:
        """Append one batch: through the opt-in store if set, else the files."""
        if self.event_store is not None:
            return self.event_store.append(events)
        return append_events(events, self.events_dir)

    def existing_event_ids(self, prefix: str | None = None,
                           source: str | None = None) -> set[str]:
        """Ids already stored, optionally only those starting with ``prefix``
        and (file store) recorded under ``source``.  Database stores validated
        every id's prefix against its source at append time."""
        if self.event_store is not None:
            return set(self.event_store.existing_ids(prefix))
        if not os.path.isdir(self.events_dir):
            return set()
        return {e.id for e in iter_events(self.events_dir)
                if (not prefix or e.id.startswith(prefix))
                and (source is None or e.source == source)}

    def run(self) -> int:
        for attempt in range(3):
            position = self._sql_cursors.position(self.cursor_key) if self._sql_cursors else None
            cursor = position.value if position is not None else self.cursors.get(self.cursor_key)
            raw_items = list(self.fetch(cursor))
            kept = [r for r in raw_items if self.filter(r)]
            events = [self.normalize(r) for r in kept]
            if position is None:
                written = self.append(events)
                nc = self.new_cursor(raw_items)
                if nc:
                    self.cursors.set(self.cursor_key, nc)
            else:
                nc = self.new_cursor(raw_items)
                try:
                    written = self._sql_cursors.commit(self.cursor_key, position, nc or cursor, events)
                except CursorConflictError:
                    if attempt == 2:
                        raise
                    continue
            cursor_status = nc if position is None else ("advanced" if nc and nc != cursor else "unchanged")
            print(f"[{self.name}] pulled={len(raw_items)} kept={len(kept)} "
                  f"written={written} cursor={cursor_status}", file=sys.stderr)
            return written
