"""Consume one guarded Git snapshot from SQL and publish a searchable note batch.

Run with python3 -m distill.store_worker --root WORKSPACE. Use --init once
on a new empty store pair, before ingestion. No background process is started.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from distill import engine, store_writer
from remembrancerlib.event import (
    EventValidationError,
    append_events,
    load_event_validation_checkpoint,
    replay_queued_remembers_best_effort,
)
from remembrancerlib.event_store import canonical_digest, open_event_store
from remembrancerlib.locks import serialized_pipeline_mutation
from remembrancerlib.storage_config import event_store_target
from retrieve import store_search
from retrieve.store_decisions import decisions_source
from tools import corpus_guard

PROGRESS = "git_worker.json"
PAGE = 1000


def _event_spec(cfg, root, initialize):
    spec = cfg.get("event_store")
    backend, target = event_store_target(spec)
    if backend == "files" or store_search.store_spec(cfg, root) is None:
        raise ValueError("the Git worker requires SQL event and note stores")
    if backend == "sqlite":
        path = Path(root) / target
        if not initialize and not path.is_file():
            raise ValueError("missing event database")
        return {"backend": backend, "path": str(path)}
    return spec


def _prefix(rows):
    """Bind the exact insertion order, including backdated additions."""
    digest = hashlib.sha256()
    for event in rows:
        digest.update(event.to_json().encode("utf-8"))
        digest.update(b"\n")
    return {"count": len(rows), "sha256": digest.hexdigest()}


def _snapshot(events):
    rows = []
    position = 0
    with events.snapshot() as snap:
        while page := snap.events_after(position, limit=PAGE):
            for seq, event in page:
                if seq <= position or event.source != "git":
                    raise EventValidationError("expected ordered Git events only")
                rows.append(event)
                position = seq
        # Event.from_dict supplies defaults. Reject a missing field or a
        # lossy round-trip (in particular a missing ACL) before projection.
        if canonical_digest((e.id, e.to_json()) for e in rows) != snap.digest():
            raise EventValidationError("SQL snapshot is not canonical")
    return rows


def _check_prefix(rows, marker):
    count = marker["count"]
    if (
        type(count) is not int
        or not 0 <= count <= len(rows)
        or _prefix(rows[:count]) != marker
    ):
        raise EventValidationError("SQL event prefix changed")
    return count


def _load_progress(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            type(data["version"]) is not int
            or data["version"] != 1
            or not isinstance(data["guard"], dict)
            or type(data["guard"]["records"]) is not int
            or not isinstance(data["done"], dict)
            or not isinstance(data["batch"], (dict, type(None)))
            or not isinstance(data["pending"], (dict, type(None)))
        ):
            raise ValueError
        for marker in (data["done"], data["pending"]):
            if marker is not None and set(marker) != {"count", "sha256"}:
                raise ValueError
        return data
    except (ValueError, KeyError, TypeError) as exc:
        raise EventValidationError("invalid Git worker checkpoint") from exc


def _guard(stage, rows, previous):
    """Apply the existing physical-prefix, schema and tail-budget checks."""
    events_dir = stage / "events"
    events_dir.mkdir()
    checkpoint = stage / "state/event_validation_checkpoint.json"
    corpus_guard._atomic_write_json(str(checkpoint), previous)
    if append_events(rows, str(events_dir)) != len(rows):
        raise EventValidationError("duplicate SQL event")
    result = corpus_guard.inspect(str(stage))
    if not result["ok"]:
        raise EventValidationError("SQL event corpus guard refused the snapshot")
    return load_event_validation_checkpoint(str(checkpoint))


def _empty_progress(stage):
    corpus_guard.ensure_empty_checkpoint(str(stage))
    guard = load_event_validation_checkpoint(
        str(stage / "state/event_validation_checkpoint.json")
    )
    return {
        "version": 1,
        "guard": guard,
        "done": _prefix([]),
        "batch": None,
        "pending": None,
    }


@serialized_pipeline_mutation()
def run_once(root=".", *, initialize=False):
    """One pass, then the facts people stated while a pass held the lock."""
    summary = _run_pass(root, initialize=initialize)
    if not initialize:
        replay_queued_remembers_best_effort(os.path.abspath(root))
    return summary


def _run_pass(root, *, initialize):
    root = os.path.abspath(root)
    cfg = engine._load_config(root)
    sql_decisions = decisions_source(cfg) == "store"
    spec = _event_spec(cfg, root, initialize)
    path = Path(root) / "state" / PROGRESS
    if path.is_symlink() or (initialize and path.exists()):
        raise EventValidationError("refusing to replace a Git worker checkpoint")
    if not initialize:
        if not path.is_file():
            raise EventValidationError("Git worker checkpoint missing")
        progress = _load_progress(path)
    with (
        open_event_store(spec) as events,
        closing(
            store_search.open_configured_store(cfg, root, create=initialize)
        ) as notes,
        TemporaryDirectory(prefix="remembrancer-git-input-") as tmp,
    ):
        stage = Path(tmp)
        with notes.snapshot() as snap:
            if initialize:
                if events.count() or any(snap.revision()):
                    raise ValueError("initialization requires two empty stores")
                corpus_guard._atomic_write_json(str(path), _empty_progress(stage))
                return {"processed": 0}
            if (
                progress["batch"] is not None
                and progress["batch"] not in snap.batches()
            ):
                raise EventValidationError("note store lacks the checkpointed batch")

        rows = _snapshot(events)
        start = _check_prefix(rows, progress["done"])
        # A crash may leave a committed batch without its search refresh.
        # Replay exactly its input before considering more recent appends.
        if progress["pending"] is not None:
            stop = _check_prefix(rows, progress["pending"])
            if stop <= start:
                raise EventValidationError("invalid pending Git batch")
            rows = rows[:stop]
        else:
            rows = rows[: start + PAGE]
        guard = _guard(stage, rows, progress["guard"])
        if guard["records"] != len(rows) or progress["guard"]["records"] != start:
            raise EventValidationError("Git worker checkpoint count mismatch")
        if len(rows) == start:
            # A restored dump contains all note versions but no derived index.
            if engine._load_config(root) != cfg:
                raise EventValidationError(
                    "configuration changed during Git distillation"
                )
            store_search.refresh(root)
            return {"processed": 0}
        if progress["pending"] is None:
            progress["pending"] = _prefix(rows)
            corpus_guard._atomic_write_json(str(path), progress)

        with store_writer.project_notes(
            root, cfg, notes, sql_decisions, history=stage
        ) as (context, publish):
            summary = engine._distill(
                root,
                cfg,
                use_llm=False,
                rebuild=False,
                skip_machine=None,
                only_events=rows[start:],
                context_dir=context,
                publish=publish,
                events_dir=str(stage / "events"),
            )
        with notes.snapshot() as snap:
            batches = snap.batches()
        progress.update(
            guard=guard,
            done=progress["pending"],
            pending=None,
            batch=batches[-1] if batches else None,
        )
        corpus_guard._atomic_write_json(str(path), progress)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--init",
        action="store_true",
        help="initialize empty SQL stores before ingestion",
    )
    args = parser.parse_args()
    try:
        summary = run_once(args.root, initialize=args.init)
    except Exception as exc:
        # Driver errors and configuration values may contain connection details.
        parser.exit(
            1,
            f"Git worker stopped ({type(exc).__name__}). Check the store pair and checkpoint.\n",
        )
    print(f"[git worker] processed {summary['processed']} events")


if __name__ == "__main__":
    main()
