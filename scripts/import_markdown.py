#!/usr/bin/env python3
"""Import one local Markdown file as a versioned, ACL-filtered upload."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distill import engine
from remembrancerlib import Event, append_events, pipeline_mutation_lock, restrict_sensitive_acl
from remembrancerlib.event import iter_events, iter_validated_events
from remembrancerlib.note import parse_frontmatter
from remembrancerlib.redact import redact_text
from tools.corpus_guard import ensure_empty_checkpoint, inspect as guard_corpus

MAX_MARKDOWN_BYTES = 256 * 1024
_NAMESPACE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")


def _read_document(source_root: Path, relative: str) -> bytes:
    parts = relative.split("/")
    if (
        len(relative) > 1024
        or any(part in {"", ".", ".."} for part in parts)
        or any(ord(char) < 32 or char == "\\" for char in relative)
        or PurePosixPath(relative).suffix.lower() not in {".md", ".markdown"}
    ):
        raise ValueError("use a relative Markdown path below the source root")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as files:
        directory = os.open(source_root, directory_flags)
        files.callback(os.close, directory)
        for part in parts[:-1]:
            directory = os.open(part, directory_flags, dir_fd=directory)
            files.callback(os.close, directory)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Markdown input must be a regular file")
            if before.st_size > MAX_MARKDOWN_BYTES:
                raise ValueError("Markdown input exceeds 256 KiB")
            content = stream.read(MAX_MARKDOWN_BYTES + 1)
            after = os.fstat(fd)
    if (
        len(content) != before.st_size
        or after.st_size != before.st_size
        or after.st_ctime_ns != before.st_ctime_ns
        or after.st_mtime_ns != before.st_mtime_ns
    ):
        raise ValueError("Markdown input changed while it was being read")
    return content


def _upload_acl(root: Path, text: str) -> list[str]:
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    defaults = config.get("acl_defaults") if isinstance(config, dict) else None
    acl = defaults.get("upload") if isinstance(defaults, dict) else None
    if (
        not isinstance(acl, list)
        or not acl
        or any(
            not isinstance(label, str) or not label.strip() or not label.isprintable()
            for label in acl
        )
    ):
        raise ValueError("configure a nonempty acl_defaults.upload list in config.json")
    distill = config.get("distill") or {}
    if not isinstance(distill, dict):
        raise ValueError("distill must be an object in config.json")
    if distill.get("verify"):
        raise ValueError("offline Markdown import requires a workspace without distill.verify")
    if distill.get("auto_create_project"):
        raise ValueError("offline Markdown import requires distill.auto_create_project to be off")
    acl = sorted({label.strip() for label in acl})
    frontmatter, _ = parse_frontmatter(f"---\nacl: [{', '.join(acl)}]\n---\n")
    if frontmatter.get("acl") != acl:
        raise ValueError("upload ACL labels must round-trip through note frontmatter")
    restricted = restrict_sensitive_acl(text, acl)
    if not set(restricted).issubset(acl):
        raise ValueError("Markdown sensitivity requires an explicit upload ACL grant")
    return restricted


def import_markdown(
    root: Path, source_root: Path, namespace: str, relative: str,
) -> tuple[str, int]:
    if not _NAMESPACE.fullmatch(namespace):
        raise ValueError("namespace must be 1–63 lowercase letters, digits or hyphens")
    if redact_text(relative)[1]:
        raise ValueError("Markdown path contains a credential pattern")
    raw = _read_document(source_root, relative)
    text = raw.decode("utf-8-sig")
    if not text.strip() or any(ord(char) < 32 and char not in "\r\n\t" for char in text):
        raise ValueError("Markdown input must contain UTF-8 text")
    first_line = text.lstrip().splitlines()[0]
    title = PurePosixPath(relative).stem
    if first_line.startswith("# ") and first_line[2:].strip():
        title = first_line[2:].strip()
    doc = hashlib.sha256(f"{namespace}\0{relative}".encode()).hexdigest()
    revision = hashlib.sha256(raw).hexdigest()
    source_id = f"markdown:{doc}:{revision}"
    event_id = f"upload:{source_id}"
    events = str(root / "events")
    with pipeline_mutation_lock(str(root)):
        event = Event(
            id=event_id,
            source="upload",
            author="Local Markdown import",
            payload={"title": title[:200], "text": text},
            acl=_upload_acl(root, f"{relative}\n{title}\n{text}"),
            provenance={"upload_id": source_id, "namespace": namespace, "path": relative},
        )
        ensure_empty_checkpoint(str(root))
        # Use the existing timestamp even if the previous process stopped
        # between the L1 append and the guard. Distillation still requires the
        # canonical record from the newly validated prefix.
        prior = next((row for row in iter_events(events) if row.id == event_id), None)
        if prior is not None:
            event.occurred_at = prior.occurred_at
        inserted = append_events([event], events)
        if not guard_corpus(str(root))["ok"]:
            raise RuntimeError("event corpus guard failed")
        stored = next(row for row in iter_validated_events(events) if row.id == event_id)
        engine.run(root=str(root), use_llm=False, only_events=[stored])
    return event_id, inserted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="workspace with config.json")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--namespace", required=True, help="stable label for this source directory")
    parser.add_argument("path", help="relative .md or .markdown file path")
    args = parser.parse_args()
    try:
        event_id, inserted = import_markdown(args.root, args.source_root, args.namespace, args.path)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Markdown import failed: {exc}\n")
    print(f"Imported {event_id} ({inserted} new event)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
