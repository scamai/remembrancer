#!/usr/bin/env python3
"""Local pipeline orchestrator — the runtime (no CI/CD). ingest -> guard -> distill."""
import argparse, json, os, sys
from importlib.util import find_spec
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest.git_events import GitConnector
from distill import engine as distiller
from remembrancerlib import Cursors, iter_events, pipeline_mutation_lock, regen_index
from remembrancerlib.storage_config import event_store_target
from remembrancerlib.verification_audit import rotate_verification_audit_if_full
from tools.corpus_guard import ensure_empty_checkpoint, inspect as guard_corpus

#: The audit distill appends each verdict to (``distill/engine.py``).
VERIFICATION_AUDIT = os.path.join("state", "verification.jsonl")


def _rotate_full_audit(root="."):
    """Seal the verification audit once it nears its size cap.

    An append never rotates the audit: a full one refuses every new verdict.
    Sealing belongs here, under the pipeline lock and before this run appends
    anything. A failure is a warning, not an abort: the run goes on, and new
    verdicts are refused until a later run seals the file.
    """
    try:
        sealed = rotate_verification_audit_if_full(os.path.join(root, VERIFICATION_AUDIT))
    except OSError as exc:
        print(f"[run] verification audit not rotated: {exc}", file=sys.stderr)
        return 0
    if sealed:
        print(f"[run] sealed verification audit segment {sealed}", file=sys.stderr)
    return sealed


def _event_ids(root="."):
    events = os.path.join(root, "events")
    return {ev.id for ev in iter_events(events)} if os.path.isdir(events) else set()


def _behind_watermark(root, before):
    """The events this run appended that the distill watermark has already passed.

    The store is ordered by day-file, each named from its events' own dates,
    and the watermark is a position in that order. A repository ingested after
    an earlier run files its older commits into past day-files, behind the
    watermark, where the normal pass never reads them.
    """
    events = os.path.join(root, "events")
    new = [ev for ev in iter_events(events) if ev.id not in before]
    watermark = Cursors(os.path.join(root, "state", "cursors.json")).get("distill")
    if not new or watermark is None:
        return []
    ahead = {ev.id for ev in iter_events(events, after_id=watermark)}
    return [ev for ev in new if ev.id not in ahead]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest-git", nargs="*", action="append", default=None,
                    help="Repo paths to ingest. Bare flag (no paths) ingests the "
                         "config.json `monorepos` via auto-maintained mirrors.")
    ap.add_argument("--no-distill", action="store_true",
                    help="Skip note generation. Use this for ingestion into a separate event store.")
    ap.add_argument("--lint", action="store_true")
    ap.add_argument("--rebuild", action="store_true",
                    help="Ignore distill watermark and reprocess all events.")
    args = ap.parse_args()
    config = {}
    if args.ingest_git is not None and os.path.exists("config.json"):
        try:
            with open("config.json", encoding="utf-8") as handle:
                config = json.load(handle)
        except (UnicodeError, json.JSONDecodeError):
            ap.error("config.json must be a valid JSON object.")
        if not isinstance(config, dict):
            ap.error("config.json must be a JSON object.")
    store_spec = config.get("event_store")
    separate_store = False
    if store_spec in ("file", "files"):
        store_spec = None
    if store_spec:
        try:
            backend, target = event_store_target(store_spec)
            separate_store = backend != "files" or os.path.realpath(target) != os.path.realpath("events")
        except (TypeError, ValueError):
            ap.error("Invalid Git event_store configuration. Check its backend and destination.")
        if separate_store and not args.no_distill:
            ap.error("Git ingestion targets a separate event store. Distillation and search read "
                     "the workspace events directory. Add --no-distill for ingestion only, or "
                     "select the workspace file store to produce searchable notes.")
        if separate_store and find_spec("remembrancerlib.event_store") is None:
            ap.error("This installation supports only the workspace file store for Git ingestion.")
    with pipeline_mutation_lock(".", blocking=True):
        _rotate_full_audit(".")
        ensure_empty_checkpoint(".")
        # A rebuild reprocesses every event, so it needs no catch-up pass.
        catch_up = args.ingest_git is not None and not args.no_distill and not args.rebuild
        before = _event_ids(".") if catch_up else set()
        if args.ingest_git is not None:
            repos = [repo for group in args.ingest_git for repo in group]
            if repos:
                for repo in repos:
                    # GitConnector expects config with "repos" (list of dicts with
                    # "path"), not a bare "repo" string key — adapt accordingly.
                    repo_config = {"repos": [{"path": repo}]}
                    if store_spec:
                        repo_config["event_store"] = store_spec
                    GitConnector(repo_config, events_dir="events").run()
            else:
                # Config-driven: ingest the config.json `monorepos` (the nightly path;
                # git_events.py maintains bare mirror clones under state/git_mirrors/).
                if config.get("repos") or config.get("monorepos"):
                    GitConnector(config, events_dir="events").run()
                else:
                    print("[run] --ingest-git given but no monorepos in config.json",
                          file=sys.stderr)
        guarded = guard_corpus(".")
        if not guarded["ok"]:
            raise RuntimeError("event corpus guard failed: " + "; ".join(guarded["errors"]))
        if not args.no_distill:
            # Found before the pass below, which moves the watermark past them.
            behind = _behind_watermark(".", before) if catch_up else []
            distiller.run(root=".", rebuild=args.rebuild)
            if behind:
                print(f"[run] distilling {len(behind)} ingested events behind the "
                      "distill watermark", file=sys.stderr)
                distiller.run(root=".", only_events=behind)
        if args.lint:
            from lint import engine as linter
            linter.run(root=".")
        regen_index("context")
    if separate_store:
        print("[run] Git ingestion complete in the configured event store (ingestion only)")
    else:
        print("[run] pipeline complete")

if __name__ == "__main__":
    main()
