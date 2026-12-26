"""Run the existing governed note handlers against a private snapshot projection.

Only the SQL batch is durable. Never import the possibly stale live Markdown
tree, and never discard an approval or signed journal write on the way out:
with ``retrieval.decisions: "store"`` the rows a handler appended to the
projected journals commit in the same transaction as the notes; with file
decisions such a pass is refused.
"""

from __future__ import annotations

import json
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from remembrancerlib.storage_config import separate_event_store
from remembrancerlib import verification_content_fingerprint
from remembrancerlib.locks import pipeline_mutation_lock
from remembrancerlib.note import index_notes_by_name, load_notes, suppression_lock
from remembrancerlib.verification_audit import encode_head, make_head
from remembrancerlib.store.decisions import DecisionDraft, decision_state
from remembrancerlib.store.notes import (
    JOURNALS,
    NoteStoreError,
    NoteVersionConflictError,
    export_versions,
)
from retrieve import store_search
from retrieve.store_decisions import (
    decisions_source,
    journal_rest,
    read_state_files,
)

#: The authenticated-prefix record of ``events/``: an input of the projection,
#: never a governance write of the pass.
_CHECKPOINT = "event_validation_checkpoint.json"


def _journals(root: str, *, store_decisions: bool) -> dict[str, bytes]:
    names = [f"{name}.jsonl" for name in JOURNALS]
    if not store_decisions:
        names.extend(
            [
                "suppressed.json",
                "trust_audit.jsonl",
                "verification.jsonl",
                "verification.head.jsonl",
                "verification.segments.json",
            ]
        )
    result = read_state_files(root, names)
    if "verification.segments.json" in result:
        raise NoteStoreError("import sealed verification decisions into the store first")
    return result


def _project(path: Path, raw: bytes) -> None:
    path.touch(mode=0o600, exist_ok=False)
    path.write_bytes(raw)


def _state_files(state: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in state.iterdir()
        if not path.name.endswith(".lock") and path.name != _CHECKPOINT
    }


def _appended(before: dict[str, bytes], after: dict[str, bytes]) -> dict[str, list[str]]:
    """The whole lines a pass appended to each governance journal.

    Anything else -- an edited or removed row, a partial line, another state
    file -- has no place in the store, so the pass is refused as a unit."""
    changed = {
        name for name in {*before, *after} if before.get(name, b"") != after.get(name, b"")
    }
    if "verification.jsonl" in changed:
        changed.discard("verification.head.jsonl")  # derived from the journal
    result = {}
    for name in sorted(changed):
        old, new = before.get(name, b""), after.get(name, b"")
        if (
            name not in {"verification.jsonl", *(f"{j}.jsonl" for j in JOURNALS)}
            or not new.startswith(old)
            or not new.endswith(b"\n")
        ):
            raise NoteStoreError(
                f"distillation requires a separate governance journal write ({name})"
            )
        result[name] = new[len(old) :].decode("utf-8").split("\n")[:-1]
    return result


def _verdict(row: dict, notes: dict) -> DecisionDraft:
    """One verifier verdict, bound to the committed version when it is about it.

    A later write of the same pass may have changed the content; that verdict
    is recorded as history, unbound, exactly as the journal would keep it."""
    note = notes.get(row["note"])
    fingerprint = row.get("content_fingerprint")
    current = note is not None and fingerprint == verification_content_fingerprint(note)
    return DecisionDraft(
        kind="verification",
        name=row["note"],
        action=row["status"],
        actor="distill",
        evidence=row,
        content_fingerprint=fingerprint if current else None,
    )


@contextmanager
def workspace(root: str, cfg: dict):
    """Yield the projection and a publish step to run before advancing the cursor."""
    try:
        separate = separate_event_store(cfg.get("event_store"), root)
    except (TypeError, ValueError):
        raise ValueError("invalid event_store configuration") from None
    if separate:
        raise ValueError(
            "store distillation requires the guarded workspace events directory"
        )
    sql_decisions = decisions_source(cfg) == "store"
    store = store_search.open_configured_store(cfg, root)
    if store is None:
        yield str(Path(root) / "context"), None
        return

    with (
        closing(store),
        project_notes(root, cfg, store, sql_decisions, history=root) as projection,
    ):
        yield projection


@contextmanager
def project_notes(
    root: str, cfg: dict, store, sql_decisions: bool, *, history, author="distill"
):
    """Project and publish one note snapshot for a caller with guarded input.

    ``history`` is the directory whose guarded ``events/`` the handlers may
    read as authenticated source history (a source retirement needs it);
    ``None`` for a caller that runs no event handler."""
    with TemporaryDirectory(prefix="remembrancer-distill-") as tmp:
        stage = Path(tmp)
        context = stage / "context"
        state = stage / "state"
        state.mkdir(mode=0o700)
        context.mkdir()
        # The governed file handlers do not need the database connection string.
        projected = {
            key: value
            for key, value in cfg.items()
            if key not in ("retrieval", "event_store")
        }
        file_back = (cfg.get("retrieval") or {}).get("file_back")
        if file_back is not None:  # the gate of the writers a person calls
            projected["retrieval"] = {"file_back": file_back}
        _project(stage / "config.json", json.dumps(projected).encode())
        inputs = _journals(root, store_decisions=sql_decisions)
        if not sql_decisions:
            for name, raw in inputs.items():
                _project(state / name, raw)
        if history is not None:
            (stage / "events").symlink_to(Path(history).resolve() / "events")
            for name, raw in read_state_files(str(history), [_CHECKPOINT]).items():
                _project(state / name, raw)

        with store.snapshot() as snap:
            revision = snap.revision()
            heads = {v.name: v for v in snap.heads()}
            if sql_decisions:
                for name in JOURNALS:
                    raw = snap.journal(name)
                    # Rows only the file holds would vanish from the pass.
                    journal_rest(name, inputs.get(f"{name}.jsonl", b""), raw)
                    if raw:
                        _project(state / f"{name}.jsonl", raw)
                decisions = decision_state(snap)
                (state / "suppressed.json").write_text(
                    json.dumps(sorted(decisions.suppressed))
                )
                for name, raw in (
                    ("trust_audit.jsonl", decisions.trust_journal()),
                    ("verification.jsonl", decisions.verification_journal()),
                ):
                    if raw:
                        _project(state / name, raw)
                        if name == "verification.jsonl":
                            _project(
                                state / "verification.head.jsonl",
                                encode_head(make_head(raw, None)),
                            )
        export_versions(heads.values(), str(context))
        original = _state_files(state)

        def check_config():
            if (
                json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))
                != cfg
            ):
                raise NoteVersionConflictError(
                    "configuration changed during distillation"
                )

        def publish(*, refresh=True):
            appended = _appended(original, _state_files(state))
            if appended and not sql_decisions:
                # A batch cannot atomically append to journals kept in files.
                raise NoteStoreError(
                    "distillation requires a separate governance journal write; "
                    'set retrieval.decisions to "store"'
                )
            notes = index_notes_by_name(
                load_notes(str(context)), operation="publish distillation"
            )
            with suppression_lock(root):
                check_config()
                if _journals(root, store_decisions=sql_decisions) != inputs:
                    raise NoteVersionConflictError(
                        "governance files changed during distillation"
                    )
                with store.batch(
                    run_id=f"{author}-{uuid4().hex}", author=author
                ) as batch:
                    batch.require_revision(revision)
                    for note in notes.values():
                        previous = heads.get(note.name)
                        if (
                            previous
                            and Path(note.path).read_text(encoding="utf-8")
                            == previous.to_markdown()
                        ):
                            continue
                        batch.put(
                            note, base_version=previous.version if previous else 0
                        )
                    for line in appended.pop("verification.jsonl", ()):
                        batch.decide(_verdict(json.loads(line), notes))
                    for name, lines in appended.items():
                        for line in lines:
                            batch.journal(name.removesuffix(".jsonl"), line)
            # A failed refresh leaves the cursor behind. The next pass replays
            # against committed heads and repairs the index before moving it.
            if refresh:
                check_config()
                store_search.refresh(root)
                check_config()

        # Handlers that write under this root require its mutation lock.
        with pipeline_mutation_lock(str(stage)):
            yield str(context), publish


#: How often a person's write starts again when another writer committed first.
_WRITE_ATTEMPTS = 3
_EDIT_AUDIT = "agent_edits_audit.jsonl"


def write_in_store(root: str, run, *, author: str | None, commit: bool = True) -> str:
    """Run one of the file writers against the stored notes, as one transaction.

    ``run(stage)`` is the file writer itself, on a private workspace that holds
    the stored notes and decisions: every check it makes on files it makes
    there, on what the store holds now.  It returns the path it wrote, or ``""``
    when a gate refused, and then nothing is committed.  A commit by somebody
    else in between starts it again on the new state.  Returns
    ``note-store/<name>``, whose last part is the note's name.

    ``commit=False`` only asks: the result of ``run``, nothing written.
    """
    from retrieve.query import _append_audit, _load_config

    root = str(Path(root).resolve())
    for attempt in range(1, _WRITE_ATTEMPTS + 1):
        cfg = _load_config(root)
        store = store_search.open_configured_store(cfg, root)
        if store is None:
            raise NoteStoreError("the note store was switched off during a write")
        with closing(store), project_notes(
            root, cfg, store, True, history=None, author=author or "unknown"
        ) as (context, publish):
            stage = Path(context).parent
            path = run(str(stage))
            if not commit or not path:
                return path
            address = f"note-store/{Path(path).stem}"
            audit = stage / "state" / _EDIT_AUDIT
            rows = audit.read_text(encoding="utf-8").splitlines() if audit.exists() else []
            audit.unlink(missing_ok=True)
            try:
                publish(refresh=False)
            except NoteVersionConflictError:
                if attempt == _WRITE_ATTEMPTS:
                    raise
                continue
        for row in rows:
            _append_audit(root, {**json.loads(row), "path": address})
        store_search.refresh_committed(root)
        return address
    raise AssertionError("unreachable")
