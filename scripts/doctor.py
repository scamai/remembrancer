#!/usr/bin/env python3
"""Check a Remembrancer setup before the first ingest, and say how to fix it.

    python3 scripts/doctor.py [--mcp | --mcp-http] [--json]

It checks what the shipped code needs to start: Python and git, config.json
(valid JSON, and each setting the code reads of the type it reads), the memory
folders (events/, context/, state/, registry/), and, when you ask with --mcp or
--mcp-http, the Python packages and secret the MCP server needs.

It only reads. It writes no file, starts no server, reaches no network, and
never prints a value from config.json, a note or a secret: it names the
setting and the type it expected.

Exit codes:
  0  ready: nothing to fix (warnings may remain)
  1  something to repair: a missing requirement or damaged config or memory
  2  not set up yet: only first-setup steps are missing, such as config.json
 64  the command line was wrong

Standard library only, so it runs before anything is installed.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # a check must not leave __pycache__ behind

import argparse  # noqa: E402
import glob  # noqa: E402
import importlib.metadata  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

READY, REPAIR, SETUP, USAGE = 0, 1, 2, 64
OK, WARN, TODO, FAIL = "ok", "warn", "setup", "FAIL"

MIN_PYTHON = (3, 12)          # pyproject.toml: requires-python
MCP_SDK = ((1, 30), (2, 0))   # requirements.txt: mcp>=1.30,<2
PROXY_SECRET = "REMEMBRANCER_MCP_PROXY_SECRET"
STATELESS_ENV = "REMEMBRANCER_MCP_STATELESS"  # overrides mcp.http.stateless when set
STATELESS_WORDS = {"1", "true", "yes", "on", "0", "false", "no", "off"}
MIN_SECRET = 32               # mcp/server.py refuses a shorter one
LLM_NEEDS = ("REMEMBRANCER_LLM_API_KEY", "REMEMBRANCER_LLM_MODEL")  # distill/llm.py available()
MEMORY = ("events", "context", "state", "registry")  # the image's volumes
READ_ONLY = {"registry"}      # the code only reads registry/*.yml
CHECKPOINT = os.path.join("state", "event_validation_checkpoint.json")
CHECKPOINT_VERSION = 1        # remembrancerlib/event.py: EVENT_CHECKPOINT_VERSION
LOCK = os.path.join("state", "pipeline.lock")
WORKER_PROGRESS = os.path.join("state", "git_worker.json")  # distill/store_worker.py: PROGRESS
FILES = (None, "", "file", "files")  # the settings that keep events and notes in files


class Report:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, status: str, check: str, message: str, fix: str = "") -> None:
        self.checks.append({"check": check, "status": status, "message": message, "fix": fix})

    def exit_code(self) -> int:
        statuses = {c["status"] for c in self.checks}
        if FAIL in statuses:
            return REPAIR
        return SETUP if TODO in statuses else READY


# ─── Interpreter and git ─────────────────────────────────────────────────────

def check_python(report: Report, version=None) -> None:
    version = tuple(version or sys.version_info[:3])
    shown = ".".join(str(part) for part in version[:3])
    if version[:2] < MIN_PYTHON:
        report.add(FAIL, "python", f"Python {shown} is older than 3.12, which the code needs.",
                   "Run it with Python 3.12 or newer, e.g. python3.12 scripts/run.py.")
    else:
        report.add(OK, "python", f"Python {shown}")


def check_git(report: Report) -> None:
    git = shutil.which("git")
    if not git:
        report.add(FAIL, "git", "git is not on PATH; ingest reads each repository's history with it.",
                   "Install git, then run the doctor again.")
        return
    try:
        done = subprocess.run([git, "--version"], capture_output=True, text=True, timeout=20,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        report.add(FAIL, "git", f"git is on PATH but did not run ({type(exc).__name__}).",
                   "Reinstall git, then run the doctor again.")
        return
    if done.returncode != 0:
        report.add(FAIL, "git", f"git --version exited {done.returncode}.",
                   "Reinstall git, then run the doctor again.")
        return
    report.add(OK, "git", done.stdout.strip() or "git")


# ─── config.json ─────────────────────────────────────────────────────────────

def _kind(value) -> str:
    """A value's JSON type, never the value itself."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    return "an object"


def _strings(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _entries(numbers: list[int], total: int) -> str:
    shown = ", ".join(str(n) for n in numbers[:5]) + (", ..." if len(numbers) > 5 else "")
    return f"entr{'y' if len(numbers) == 1 else 'ies'} {shown} of {total}"


def _whole(value) -> bool:
    """Whether int() takes it, as the code converts these settings."""
    try:
        int(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: JSON's Infinity
        return False
    return True


def config_problems(cfg: dict, http: bool = False, tools: set | None = None) -> list[tuple[str, str, str]]:
    """``(status, message, fix)`` for each setting the shipped code would trip
    on or ignore. A setting the code reads without a type check (and would
    crash on) is FAIL; one it ignores when malformed is WARN. An empty fix means
    the generic one. Messages name settings and types, never values; entries of
    a user's own map go by position."""
    out: list[tuple[str, str, str]] = []

    def fail(msg, fix=""):
        out.append((FAIL, msg, fix))

    def warn(msg):
        out.append((WARN, msg, ""))

    # Read as cfg.get(key, {}).get(...): the query CLI, the MCP server, ingest
    # and lint stop on anything but an object, null and [] included.
    for key in ("identities", "acl_defaults", "retrieval", "lint"):
        if key in cfg and not isinstance(cfg[key], dict):
            fail(f"{key} must be an object, not {_kind(cfg[key])}.")
    # Read as (cfg.get(key) or {}).get(...): empty counts as unset, anything else stops ingest.
    for key in ("distill", "git_org"):
        if cfg.get(key) and not isinstance(cfg[key], dict):
            fail(f"{key} must be an object, not {_kind(cfg[key])}.")

    identities = cfg.get("identities")
    if isinstance(identities, dict):
        bad = [n for n, labels in enumerate(identities.values(), 1) if not _strings(labels)]
        if bad:
            fail(f"identities: {_entries(bad, len(identities))} must be an array of label strings.")
        if not identities:
            warn("identities is empty: every caller reads only notes with no label.")
    elif "identities" not in cfg:
        warn("identities is not set: every caller reads only notes with no label.")

    acl = cfg.get("acl_defaults")
    if isinstance(acl, dict):
        keys = list(acl)
        bad_lists = [n for n, k in enumerate(keys, 1) if not k.endswith(".domain") and not _strings(acl[k])]
        bad_domains = [n for n, k in enumerate(keys, 1) if k.endswith(".domain") and not isinstance(acl[k], str)]
        if "git" in acl and not _strings(acl["git"]):
            fail(f"acl_defaults.git must be an array of label strings, not {_kind(acl['git'])}.")
            bad_lists.remove(keys.index("git") + 1)
        if bad_lists:
            fail(f"acl_defaults: {_entries(bad_lists, len(keys))} must be an array of label strings.")
        if bad_domains:
            fail(f"acl_defaults: {_entries(bad_domains, len(keys))} (a .domain key) must be a string.")

    retrieval = cfg.get("retrieval")
    if isinstance(retrieval, dict):
        for key in ("candidate_pool", "deliver_max_notes", "max_slice_tokens"):
            if key in retrieval and not _whole(retrieval[key]):
                fail(f"retrieval.{key} must be a whole number (it is {_kind(retrieval[key])} that is not one).")

    distill = cfg.get("distill")
    if isinstance(distill, dict):
        if "stale_days" in distill and not _whole(distill["stale_days"]):
            fail(f"distill.stale_days must be a whole number (it is {_kind(distill['stale_days'])} "
                 "that is not one); every distill pass stops on it.")
        if distill.get("verify"):  # distill/engine.py: bool(...), then it needs the LLM
            missing = [name for name in LLM_NEEDS if not os.environ.get(name)]
            if _find("anthropic") is None:
                missing.append("the anthropic package")
            if missing:
                fail(f"distill.verify is on, but {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
                     "missing here, so every ingest refuses to write.",
                     f"Set {' and '.join(LLM_NEEDS)} in this environment and install the requirements, "
                     "or set distill.verify to false.")

    lint = cfg.get("lint")
    if isinstance(lint, dict) and "contradiction_policy" in lint and not isinstance(lint["contradiction_policy"], str):
        warn(f"lint.contradiction_policy must be a string, not {_kind(lint['contradiction_policy'])}.")

    # ingest/git_events.py: an entry is found by its path, its url, or an
    # owner/name ("name" in repos, "repo" in monorepos) it mirrors from GitHub.
    for key, name_key in (("repos", "name"), ("monorepos", "repo")):
        listed = cfg.get(key)
        if listed is None:  # absent or null: the code treats both as unset
            continue
        if not isinstance(listed, list):
            fail(f"{key} must be an array of objects, not {_kind(listed)}.")
            continue
        not_objects = [n for n, item in enumerate(listed, 1) if not isinstance(item, dict)]
        if not_objects:
            fail(f"{key}: {_entries(not_objects, len(listed))} must be an object, such as "
                 f'{{"{name_key}": "owner/name"}} or {{"path": "/repos/app"}}.')

        def found(item):
            text = {f: item.get(f) for f in ("path", "url", name_key)
                    if isinstance(item.get(f), str) and item.get(f)}
            return "path" in text or "url" in text or "/" in text.get(name_key, "")
        unnamed = [n for n, item in enumerate(listed, 1) if isinstance(item, dict) and not found(item)]
        if unnamed:
            one = len(unnamed) == 1
            warn(f"{key}: {_entries(unnamed, len(listed))} give{'s' if one else ''} no path, url or "
                 f"owner/name {name_key}, so ingest skips {'it' if one else 'them'}.")
    if cfg.get("repos") is not None and cfg.get("monorepos"):
        warn("repos and monorepos are both set: ingest reads repos and ignores every monorepos entry.")
    git_org = cfg.get("git_org")
    if isinstance(git_org, dict) and git_org and not isinstance(git_org.get("org"), str):
        warn("git_org.org must be a string naming the organisation.")

    # retrieve/verification.py: a trust that is set but not an object keeps the
    # verification gate on and also demands a verification audit (null = unset).
    trust = cfg.get("trust")
    if trust is not None and not isinstance(trust, dict):
        fail(f"trust must be an object, not {_kind(trust)}: the code then requires a verification "
             "audit and hides every note it has not verified.")
    for key, field, rule in (("identity", "trust_caller_claims", "only true trusts callers"),
                             ("trust", "hide_verification_failures", "only false turns the gate off"),
                             ("git", "sensitive_acl", "only true turns it on")):
        section = cfg.get(key)
        if key == "trust" and not isinstance(section, dict):
            continue  # reported above
        if key in cfg and not isinstance(section, dict):
            warn(f"{key} must be an object, not {_kind(section)}; the code ignores it.")
        elif isinstance(section, dict) and field in section and not isinstance(section[field], bool):
            warn(f"{key}.{field} must be true or false, not {_kind(section[field])}; {rule}.")

    governance = cfg.get("governance")
    if "governance" in cfg and not isinstance(governance, dict):
        warn(f"governance must be an object, not {_kind(governance)}; the code ignores it.")
    elif isinstance(governance, dict):
        domains = governance.get("internal_domains")
        if "internal_domains" in governance and not (isinstance(domains, str) or _strings(domains)):
            warn("governance.internal_domains must be an array of strings; this value counts as none.")
        if "admission_mode" in governance and not isinstance(governance["admission_mode"], str):
            warn("governance.admission_mode must be a string; only \"automatic\" changes anything.")

    mcp = cfg.get("mcp")
    if "mcp" in cfg and not isinstance(mcp, dict):
        warn(f"mcp must be an object, not {_kind(mcp)}; the server ignores it.")
        mcp = {}
    mcp = mcp or {}
    if "organization" in mcp and not isinstance(mcp["organization"], str):
        warn("mcp.organization must be a string; the server ignores it.")
    if "instructions" in mcp and not (isinstance(mcp["instructions"], str) or isinstance(mcp["instructions"], list)):
        warn("mcp.instructions must be a string or an array of strings; the server ignores it.")
    if "tools" in mcp:
        listed = mcp["tools"]
        if isinstance(listed, str):
            listed = listed.split(",")
        if not isinstance(listed, list):
            warn(f"mcp.tools must be an array of tool names, not {_kind(listed)}; the server serves every tool.")
        else:
            wanted = [str(item).strip() for item in listed]
            if not any(wanted):
                warn("mcp.tools is empty: the server offers no tool at all.")
            elif tools:
                unknown = [n for n, name in enumerate(wanted, 1) if name and name not in tools]
                if unknown:
                    one = len(unknown) == 1
                    warn(f"mcp.tools: {_entries(unknown, len(wanted))} name{'s' if one else ''} no tool "
                         f"this server has, so the server skips {'it' if one else 'them'}.")
    section = mcp.get("http")
    if "http" in mcp and not isinstance(section, dict):
        warn(f"mcp.http must be an object, not {_kind(section)}; the server ignores it.")
    elif isinstance(section, dict):
        hosts = section.get("allowed_hosts")
        if "allowed_hosts" in section and not (isinstance(hosts, str) or isinstance(hosts, list)):
            warn("mcp.http.allowed_hosts must be an array of host names; the server uses its defaults.")
        stateless = section.get("stateless")
        overridden = os.environ.get(STATELESS_ENV, "").strip() != ""
        if stateless is not None and not isinstance(stateless, bool) and not overridden:
            msg = f"mcp.http.stateless must be true or false, not {_kind(stateless)}: the HTTP server refuses to start."
            if http:
                fail(msg)
            else:
                warn(msg)
    return out


def _server_tools() -> set:
    """The tool names mcp/server.py registers, read from its text (no import)."""
    try:
        with open(os.path.join(ROOT, "mcp", "server.py"), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return set()
    return set(re.findall(r"@_maybe_register\(\)\s*\n\s*(?:async\s+)?def (\w+)\(", text))


def check_config(report: Report, http: bool = False) -> None:
    path = os.path.join(ROOT, "config.json")
    if not os.path.lexists(path):
        example = os.path.isfile(os.path.join(ROOT, "config.example.json"))
        report.add(TODO, "config", "No config.json yet. It holds the identities, their access labels "
                   "and the MCP tool list; the Docker image will not start without it.",
                   "Create it next to compose.yaml: cp config.example.json config.json, then set "
                   "identities and acl_defaults.git." if example else
                   "Create config.json (the release's config.example.json is missing from this folder).")
        return
    if os.path.islink(path) and not os.path.exists(path):
        report.add(FAIL, "config", "config.json is a link to a file that does not exist.",
                   "Point it at your config file, or replace it with a copy of config.example.json.")
        return
    if os.path.isdir(path):
        report.add(FAIL, "config", "config.json is a folder, not a file. Docker creates one when it "
                   "mounts a config.json that did not exist yet.",
                   "Remove the empty folder, then cp config.example.json config.json.")
        return
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as exc:
        report.add(FAIL, "config", f"config.json cannot be read by this user (uid {os.getuid()}): "
                   f"{exc.strerror or type(exc).__name__}.",
                   "Make it readable by the user that runs the pipeline, e.g. chmod a+r config.json.")
        return
    try:
        cfg = json.loads(data.decode("utf-8"))  # as the code reads it: UTF-8 text, no BOM
    except UnicodeDecodeError:
        report.add(FAIL, "config", "config.json is not UTF-8 text.",
                   "Save it as UTF-8, or start again from config.example.json.")
        return
    except json.JSONDecodeError as exc:
        report.add(FAIL, "config", f"config.json is not valid JSON: {exc.msg} at line {exc.lineno}, "
                   f"column {exc.colno}. Ingest stops on it; search and the MCP server ignore it, "
                   "so every caller would read only unlabelled notes.",
                   "Fix that line (a trailing comma or a missing quote, often), or start again "
                   "from config.example.json.")
        return
    except (ValueError, RecursionError) as exc:  # a 4300+ digit number, or nesting too deep
        report.add(FAIL, "config", f"config.json cannot be parsed ({type(exc).__name__}): it holds a "
                   "number too long or nesting too deep for the code to read.",
                   "Start again from config.example.json.")
        return
    if not isinstance(cfg, dict):
        report.add(FAIL, "config", f"config.json must hold one JSON object, not {_kind(cfg)}.",
                   "Start again from config.example.json.")
        return
    problems = config_problems(cfg, http=http, tools=_server_tools())
    for status, message, fix in problems:
        report.add(status, "config", message, fix or (
                   "Edit config.json; config.example.json shows each setting's shape." if status == FAIL else ""))
    if not any(status == FAIL for status, _, _ in problems):
        report.add(OK, "config", f"config.json is valid JSON with {len(cfg)} top-level setting"
                   f"{'' if len(cfg) == 1 else 's'} of the types the code reads.")


# ─── The memory folders ──────────────────────────────────────────────────────

def check_memory(report: Report) -> None:
    uid = os.getuid() if hasattr(os, "getuid") else "?"
    missing = []
    for name in MEMORY:
        path = os.path.join(ROOT, name)
        if os.path.islink(path):
            if name == "state":
                report.add(FAIL, name, "state/ is a symbolic link; the pipeline refuses to follow it.",
                           "Replace the link with the folder it points to (move it into place), "
                           "or mount a volume there.")
            else:
                report.add(WARN, name, f"{name}/ is a symbolic link; v0.1 expects a real folder or a volume.",
                           "Move the folder into place, or mount a volume there.")
            continue
        if not os.path.exists(path):
            checkpoint = os.path.join(ROOT, CHECKPOINT)
            if name != "events" or not (os.path.exists(checkpoint) and _checkpoint_files(checkpoint)[0]):
                missing.append(name)  # else lost, not new: check_checkpoint reports it
            continue
        if not os.path.isdir(path):
            report.add(FAIL, name, f"{name} is a file, not a folder.",
                       f"Move the file aside; the first ingest creates {name}/.")
            continue
        if name in READ_ONLY:
            if not os.access(path, os.R_OK | os.X_OK):
                report.add(FAIL, name, f"{name}/ is not readable by this user (uid {uid}).",
                           f"chmod -R a+rX {name}, or for a Docker volume, recreate the volume.")
            else:
                report.add(OK, name, f"{name}/ is a readable folder.")
            continue
        if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            report.add(FAIL, name, f"{name}/ is not readable and writable by this user (uid {uid}).",
                       f"chown -R {uid} {name}, or for a Docker volume, recreate the volume.")
            continue
        report.add(OK, name, f"{name}/ is a writable folder.")
    if missing:
        if os.access(ROOT, os.W_OK | os.X_OK):
            report.add(OK, "memory", f"{', '.join(m + '/' for m in missing)} not created yet; "
                       "the first ingest creates them.")
        else:
            report.add(FAIL, "memory", f"{', '.join(m + '/' for m in missing)} missing, and this user "
                       f"(uid {uid}) cannot create {'them' if len(missing) > 1 else 'it'} here.",
                       "Create them and give this user write access, or mount a volume at each.")

    check_checkpoint(report)
    if os.path.islink(os.path.join(ROOT, LOCK)):
        report.add(FAIL, "state", f"{LOCK} is a symbolic link; the pipeline refuses to open it.",
                   f"Remove the link {LOCK}; the next run creates the file.")


def _days(n: int) -> str:
    return f"{n} day file{'' if n == 1 else 's'}"


def _checkpoint_files(path: str):
    """``(files, problem)``: the day files the checkpoint validated, name ->
    size, or why the pipeline would refuse it (remembrancerlib/event.py:
    load_event_validation_checkpoint). Reads only; prints nothing from it."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError:
        return None, "cannot be read by this user"
    except (ValueError, RecursionError):
        return None, "is not valid JSON (a crash or a full disk can cut it short)"
    if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
        return None, "is not a version 1 checkpoint"
    files = data.get("files")
    if not isinstance(files, dict):
        return None, "has no list of validated files"
    sizes = {}
    for name, meta in files.items():
        if name != os.path.basename(name) or not name.endswith(".jsonl") or not isinstance(meta, dict):
            return None, "names a file that is not a day file of events/"
        size, lines, digest = meta.get("size"), meta.get("lines"), meta.get("sha256")
        if (not isinstance(size, int) or isinstance(size, bool) or size < 0
                or not isinstance(lines, int) or isinstance(lines, bool) or lines < 0
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            return None, "has a malformed entry"
        sizes[name] = size
    return sizes, ""


def check_checkpoint(report: Report) -> None:
    """What tools/corpus_guard.py would refuse before any pass, short of
    re-hashing every event: a missing or unreadable checkpoint over stored
    events, and validated day files that are gone or shorter."""
    events = os.path.join(ROOT, "events")
    checkpoint = os.path.join(ROOT, CHECKPOINT)
    have_events = os.path.isdir(events) and not os.path.islink(events)
    live = {}
    if have_events and os.access(events, os.R_OK | os.X_OK):
        try:
            for name in os.listdir(events):
                if name.endswith(".jsonl"):
                    live[name] = os.path.getsize(os.path.join(events, name))
        except OSError:
            live = {}
    stored = sum(1 for size in live.values() if size > 0)
    over = " To start over instead, move events/, context/ and state/ aside; the next ingest rebuilds them."

    def restore(lost, kept):
        return f"Restore {lost}/ from the same backup as {kept}/.{over}"
    if not os.path.exists(checkpoint):  # as scripts/run.py tests it
        if stored:
            report.add(FAIL, "events", f"events/ holds {_days(stored)}, but {CHECKPOINT} is missing, so "
                       "the pipeline refuses to run. This is not a first setup: state/ was lost or "
                       "comes from somewhere else.", restore("state", "events"))
        return
    validated, problem = _checkpoint_files(checkpoint)
    if problem:
        report.add(FAIL, "state", f"{CHECKPOINT} {problem}, so the pipeline refuses to run.", restore("state", "events"))
        return
    if not have_events:
        if validated:
            report.add(FAIL, "events", f"events/ is missing, but {CHECKPOINT} validated {_days(len(validated))} "
                       "in it, so the pipeline refuses to run. This is not a first setup: the events "
                       "folder or volume was lost or recreated.", restore("events", "state"))
        return
    gone = [name for name in validated if name not in live]
    shorter = [name for name, size in validated.items() if name in live and live[name] < size]
    if gone or shorter:
        said = []
        if gone:
            said.append(f"{_days(len(gone))} it validated {'is' if len(gone) == 1 else 'are'} gone from events/")
        if shorter:
            said.append(f"{_days(len(shorter))} {'is' if len(shorter) == 1 else 'are'} shorter than it validated")
        report.add(FAIL, "events", f"{' and '.join(said)}, so the pipeline refuses to run "
                   f"({CHECKPOINT} does not match events/).", restore("events", "state"))
    elif stored:
        report.add(OK, "events", f"events/ holds {_days(stored)} and its validation checkpoint.")


# ─── Database mode ───────────────────────────────────────────────────────────

def _postgres(spec) -> bool:
    backend = spec.get("backend") if isinstance(spec, dict) else str(spec).partition(":")[0]
    return str(backend).lower() in ("postgres", "postgresql", "pg")


def _has_psql(spec) -> bool:
    """Mirror find_pg_binary without importing the project or starting a client."""
    local = spec.get("bin_dir") if isinstance(spec, dict) else None
    locations = [local, os.environ.get("REMEMBRANCER_PG_BIN_DIR")]
    locations.extend(glob.glob("/usr/lib/postgresql/*/bin"))
    for directory in locations:
        if isinstance(directory, str) and directory:
            path = os.path.join(directory, "psql")
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return True
    return shutil.which("psql") is not None


def check_store(report: Report) -> None:
    """The worker's setup when config.json keeps events or notes in a database
    (docs/database-worker.md). It opens no database and names no target."""
    try:
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        retrieval = cfg.get("retrieval") or {}
        specs = {"event_store": cfg.get("event_store"),
                 "retrieval.note_store": retrieval.get("note_store")}
        decisions = retrieval.get("decisions")
    except (OSError, ValueError, RecursionError, AttributeError):
        return  # check_config reports it
    postgres = [spec for spec in specs.values() if _postgres(spec)]
    if not all(_has_psql(spec) for spec in postgres):
        report.add(FAIL, "database", "PostgreSQL needs the psql client.",
                   "Install postgresql-client or set REMEMBRANCER_PG_BIN_DIR to its bin folder.")
        return
    if specs["retrieval.note_store"] in FILES and decisions in (None, "files"):
        return  # an event_store alone is a plain ingestion target
    in_files = [name for name, spec in specs.items() if spec in FILES]
    if in_files:
        report.add(FAIL, "database", f"{' and '.join(in_files)} must also name a database: the worker "
                   "reads events from one and writes notes to the other.",
                   "Copy event_store and retrieval from config.store.example.json.")
        return
    if decisions != "store":
        report.add(WARN, "database", 'retrieval.decisions is not "store": the worker stops at the first '
                   "note it has to hold for approval.")
    paths = [spec.partition(":")[2] for spec in specs.values()
             if isinstance(spec, str) and spec.startswith("sqlite:")]
    found = [os.path.isfile(os.path.join(ROOT, path)) for path in paths]
    progress = os.path.isfile(os.path.join(ROOT, WORKER_PROGRESS))
    if progress and all(found) and postgres:
        report.add(OK, "database", "Worker checkpoint and psql found. PostgreSQL databases not checked.")
    elif progress and all(found):
        report.add(OK, "database", "the databases and the worker's checkpoint are in place.")
    elif not progress and not any(found):
        report.add(TODO, "database", "The databases are not initialized yet.",
                   "Before the first ingest: docker compose run --rm remembrancer worker-init, "
                   "or python3 -m distill.store_worker --init.")
    else:
        report.add(FAIL, "database", f"state/ holds only part of the databases and {WORKER_PROGRESS}, "
                   "so the worker refuses to run.",
                   "Restore state/ from one backup, or move it aside and run worker-init to start over.")


def check_registry_reader(report: Report) -> None:
    """registry/*.yml needs PyYAML; without it the registry reads as empty."""
    registry = os.path.join(ROOT, "registry")
    try:
        ymls = [n for n in os.listdir(registry) if n.endswith((".yml", ".yaml"))]
    except OSError:
        return
    if ymls and _find("yaml") is None:
        report.add(WARN, "registry", "registry/ holds YAML files but PyYAML is not installed, so the "
                   "registry reads as empty, with no other warning.",
                   "python -m pip install -r requirements.txt")


# ─── The MCP server's packages ───────────────────────────────────────────────

def _find(name: str):
    """The installed module's spec, never this tree's own folder of that name
    (mcp/ here shadows the SDK). Finds without importing."""
    saved = sys.path[:]
    root = os.path.realpath(ROOT)
    try:
        sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.getcwd()) != root]
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    finally:
        sys.path[:] = saved
    # Only this tree's own folder of that name shadows the package; a virtual
    # environment inside the tree (.venv/, as the README makes) is a real install.
    own = os.path.join(root, name.split(".")[0]) + os.sep
    if spec is None or (spec.origin and os.path.realpath(spec.origin).startswith(own)):
        return None
    return spec


def _version(dist: str):
    try:
        raw = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None, ""
    parts = []
    for piece in raw.split(".")[:2]:
        digits = re.match(r"\d+", piece)
        parts.append(int(digits.group(0)) if digits else 0)
    return tuple(parts + [0] * (2 - len(parts))), raw


def check_mcp(report: Report, http: bool) -> None:
    install = "In the environment that will run the server: python -m pip install -r requirements.txt"
    if _find("mcp") is None:
        report.add(FAIL, "mcp", "The mcp Python package is not installed, so mcp/server.py cannot start.", install)
    else:
        version, raw = _version("mcp")
        low, high = MCP_SDK
        if version is not None and not (low <= version < high):
            report.add(FAIL, "mcp", f"mcp {raw} is installed; the server needs >=1.30,<2.", install)
        else:
            report.add(OK, "mcp", f"mcp {raw or '(version unknown)'} is installed.")
    if _find("yaml") is None:
        report.add(WARN, "mcp", "PyYAML is not installed: the server reads registry files as empty.", install)
    if not http:
        return
    for module in ("uvicorn", "starlette"):
        if _find(module) is None:
            report.add(FAIL, "mcp-http", f"{module} is not installed; the HTTP transport needs it.", install)
        else:
            report.add(OK, "mcp-http", f"{module} is installed.")
    stateless = os.environ.get(STATELESS_ENV, "").strip()
    if stateless and stateless.lower() not in STATELESS_WORDS:
        report.add(FAIL, "mcp-http", f"{STATELESS_ENV} is set to a value the server does not accept, "
                   "so it refuses to start.", f"Set {STATELESS_ENV} to 1 or 0, or unset it.")
    credential_length = len(os.environ.get(PROXY_SECRET, "").strip())
    if credential_length < MIN_SECRET:
        reason = "unset" if credential_length == 0 else "shorter than 32 characters"
        report.add(FAIL, "mcp-http", f"REMEMBRANCER_MCP_PROXY_SECRET is {reason}; "
                   "the HTTP server refuses to start without it.",
                   "Put REMEMBRANCER_MCP_PROXY_SECRET=<32+ random characters> in .env next to compose.yaml, or export it. "
                   "Compose hands it only to the http service, so check there: "
                   "docker compose run --rm http doctor --mcp-http")
    else:
        report.add(OK, "mcp-http", "REMEMBRANCER_MCP_PROXY_SECRET is set (32+ characters; not shown).")


# ─── Output ──────────────────────────────────────────────────────────────────

VERDICT = {
    READY: "ready: nothing to fix.",
    SETUP: "not set up yet: do the setup steps above, then run the doctor again.",
    REPAIR: "something to repair: fix each FAIL above, then run the doctor again.",
}


def render(report: Report) -> str:
    lines = [f"Remembrancer doctor: {ROOT}"]
    for c in report.checks:
        lines.append(f"  {c['status']:<5} {c['check']:<9} {c['message']}")
        if c["fix"] and c["status"] != OK:
            lines.append(f"  {'':<5} {'':<9} fix: {c['fix']}")
    code = report.exit_code()
    lines.append(f"Result: {VERDICT[code]} (exit {code})")
    return "\n".join(lines)


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 64, not argparse's 2, which means "not set up yet" here
        self.print_usage(sys.stderr)
        self.exit(USAGE, f"{self.prog}: error: {message}\n")


def main(argv=None) -> int:
    ap = _Parser(prog="scripts/doctor.py",
                 description="Check this Remembrancer folder before the first ingest. Reads only.",
                 epilog="Exit codes: 0 ready, 1 something to repair, 2 not set up yet, 64 usage.")
    serve = ap.add_mutually_exclusive_group()
    serve.add_argument("--mcp", action="store_true", help="also check the MCP server's packages (stdio)")
    serve.add_argument("--mcp-http", action="store_true",
                       help="also check the packages and proxy secret of the HTTP transport")
    ap.add_argument("--json", action="store_true", help="print the checks as JSON")
    args = ap.parse_args(argv)
    transport = os.environ.get("REMEMBRANCER_MCP_TRANSPORT", "").strip().lower()
    http = args.mcp_http or transport in ("http", "streamable-http", "streamable_http")

    report = Report()
    check_python(report)
    check_git(report)
    check_config(report, http=http)
    check_memory(report)
    check_store(report)
    check_registry_reader(report)
    if args.mcp or http:
        check_mcp(report, http)
    if os.path.realpath(os.getcwd()) != os.path.realpath(ROOT):
        report.add(WARN, "folder", "The current folder is not the repository folder; "
                   "scripts/run.py reads and writes memory in the current folder.",
                   f"cd {ROOT} before running the pipeline.")
    code = report.exit_code()
    if args.json:
        print(json.dumps({"root": ROOT, "exit": code,
                          "result": {READY: "ready", SETUP: "setup", REPAIR: "repair"}[code],
                          "checks": report.checks}, indent=2))
    else:
        print(render(report))
    return code


if __name__ == "__main__":
    sys.exit(main())
