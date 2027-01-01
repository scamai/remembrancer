# Threat model

**Status: first draft, for v1.0.** It covers the engine as this tree ships it: the MCP server, the ingest connectors, the access labels, the stores, what leaves the deployment, and the release image. It has not had an external review yet. Each open item at the end is a gap we know of; none is fixed by writing it down.

To report a problem, use [SECURITY.md](SECURITY.md), never a public issue.

## Contents

- [What we protect](#what-we-protect)
- [Who we defend against](#who-we-defend-against)
- [Trust boundaries](#trust-boundaries)
- [MCP server](#mcp-server)
- [Ingest connectors](#ingest-connectors)
- [Access labels](#access-labels)
- [Stores](#stores)
- [What leaves the deployment](#what-leaves-the-deployment)
- [Release image and supply chain](#release-image-and-supply-chain)
- [Open items](#open-items)

Each surface is read through STRIDE: **S**poofing, **T**ampering, **R**epudiation, **I**nformation disclosure, **D**enial of service and **E**levation of privilege. A row says what the engine does today and what it leaves to the operator.

## What we protect

1. **Memory content.** Events in `events/`, notes in `context/`, and what the stores hold. Notes can carry sensitive text from commits or imported documents.
2. **Who may read what.** The grants in `config.json` → `identities` and the `acl` labels on each event and note.
3. **Integrity of memory.** Events are append-only and notes cite them. A forged or altered event becomes a confident wrong answer.
4. **Credentials the operator configures.** The HTTP proxy secret, an LLM API key, a PostgreSQL connection, Git credentials for mirrored repositories.
5. **The image people run.** A tampered release image runs with access to all of the above.

## Who we defend against

- **A teammate reading past their grant**, through an agent connected over MCP. This is the main case.
- **Content an attacker can write into a source**, such as a commit message or a Markdown file, which later reaches an agent as a note (prompt injection) or tries to land under a wider label.
- **A host on the same network** that can reach the HTTP port but does not hold the proxy secret.
- **A compromised dependency, action or registry path** between this repository and the image a user pulls.

Out of scope for v0.1: an attacker with a shell as the user who runs the engine (they can read the files directly), and a malicious operator (they write `config.json`).

## Trust boundaries

| Boundary | Trusted side | Untrusted side |
|---|---|---|
| MCP stdio | the operator, who sets `REMEMBRANCER_IDENTITY` in the client's server settings | the agent's tool arguments |
| MCP over HTTP | the reverse proxy, proven by `X-Remembrancer-Proxy-Secret` | everything a caller sends, including identity headers it should not set |
| Ingest | `config.json` and the repository list | commit text, file paths, imported Markdown |
| Distill with an LLM | the engine | the model's output, and the endpoint that receives commit text |
| Release | this repository's workflow, identified by GitHub's OIDC token | the registry, mirrors and anything between them and the user |

## MCP server

`mcp/server.py`, over stdio by default or streamable HTTP. Every tool call runs with one identity and reads only what that identity's grants allow.

| | Threat | What v0.1 does | Left open |
|---|---|---|---|
| S | A caller claims another identity | stdio: the identity comes from the server settings. HTTP: only the proxy's identity header counts, and only with the proxy secret, compared in constant time. A caller's own `as_identity` is ignored unless `identity.trust_caller_claims` is `true`. | The proxy must sign callers in and replace the identity header. No built-in sign-in until a later release. |
| S | Session reuse in stateful HTTP mode | Stateless by default: each request carries its own identity. | Stateful mode binds a session to its first identity; [SECURITY.md](SECURITY.md) says to use it only behind a one-person proxy. |
| T | DNS rebinding to the loopback port | Only `Host` values in `mcp.http.allowed_hosts` (default the loopback address) are served; others get 421. | |
| T | An agent rewrites a note | `remembrancer_remember` writes a new note or a `type: correction` with a `supersedes` edge; the original file is not overwritten. Writes need `retrieval.file_back` on. | A correction's wording is the caller's; admission rules decide whether others see it. |
| R | A caller denies a read or a write | Each tool call is logged with its caller and question in `state/mcp_audit.jsonl` (`REMEMBRANCER_AUDIT_LOG`). Writes are stamped `by:<identity>` from the verified caller. | The log is a local file the operator can edit or turn off. The `source` a caller passes for a remembered fact is their own claim. |
| I | Search or dig returns notes outside the caller's grant | Retrieval filters by the caller's labels before ranking; `dig` filters raw events by the same grants and marks its answers unverified. | See [Access labels](#access-labels) for what a label can and cannot express. |
| I | The audit log holds every question asked | It is written under `state/`, next to the memory. | Questions can be sensitive; protect `state/` as you protect the notes. |
| D | Large or many requests | Each response is capped (about 25,000 tokens) and pages are capped at 20 results. | No rate limit or request-size limit of its own; set them in the proxy. |
| E | A request without proxy proof, or with an `Authorization` header | HTTP refuses to start without a 32-character secret; requests without it get 403, and any `Authorization` header gets 401 rather than falling back. | |

## Ingest connectors

The git connector (`ingest/git_events.py`) reads commit metadata; `scripts/import_markdown.py` imports one local Markdown file at a time.

| | Threat | What v0.1 does | Left open |
|---|---|---|---|
| S | A commit forges its author | The author recorded is the commit's own `Name <email>`. | Git authorship is unauthenticated; signed commits are not checked. Treat attribution from git as a claim. |
| T | Commit or document text carries instructions for an agent (prompt injection) | Notes cite their events, and machine-written notes start `proposed`. | Nothing strips instructions from text. An agent reading notes must treat them as data. |
| T | An import escapes its source directory | The importer refuses symlinks in the source directory and path, files over 256 KiB, and non-UTF-8 files. | |
| R | Where a note came from | Every event keeps its source id and the note cites it; replaying a source adds nothing twice. | |
| I | A credential committed to a repository is copied into memory | Credential-shaped strings are redacted when events are written (`remembrancerlib/redact.py`). | Redaction is pattern-based and misses secrets that look like ordinary words. Events written before a pattern existed keep their text. |
| I | Sensitive text lands under a wide label | The importer requires an upload ACL that includes `secrets` for text matching the sensitivity rule. For git the same rule is **off by default** and turned on with `git.sensitive_acl: true`. | The rule is a fixed list of words and misses other wording. Turned on, it labels new commits only, and `ingest/git_events.py --repo` does not read the setting. |
| D | A huge repository or history | Each git subprocess has a timeout; a failed org listing is reported, not read as empty. | No cap on the number of commits per run. |
| E | A repository URL or org name in `config.json` passes options to git | `config.json` is operator input and trusted. | URLs are not checked for a leading `-`. Open item 4. |

## Access labels

A note's `acl` labels are matched against the grants in `config.json` → `identities`; `remembrancerlib/acl.py` combines labels when notes merge.

| | Threat | What v0.1 does | Left open |
|---|---|---|---|
| S | An identity name collides with another person's login | Grants are keyed by the exact identity string the proxy sets. | Choosing identity names that cannot collide is the operator's job. |
| T | A merge or correction widens who can read a fact | Combining incompatible labels raises an error instead of choosing one; a correction may not reveal a source to readers who could not see it. | |
| I | A note with no label is public | Documented: every caller, anonymous included, reads unlabelled notes. | A deployment that wants deny-by-default must label at ingest (`acl` in the connector's config). Open item 2. |
| I | One wide label (any one label grants a read) | A reader needs **any one** of a note's labels. | Labels cannot express "both A and B". |
| E | The query CLI reads everything | Without `--as` it runs as the local operator, who can read the files anyway. | |
| R | Who widened a grant, and when | Grants live in `config.json`. | The engine keeps no history of grant changes. Keep `config.json` under change control. |
| D | A label no identity holds hides a note from every caller | The operator can still read it with the query CLI. | Nothing reports notes that no identity can read. |

## Stores

Files under `events/`, `context/`, `state/` and `registry/` by default; git events may also go to SQLite or PostgreSQL (`remembrancerlib/event_store/`), and so may notes, decisions and the approval queue (`remembrancerlib/store/`).

| | Threat | What v0.1 does | Left open |
|---|---|---|---|
| T | Someone with file access edits events or notes | Events are append-only by convention and an event's id is its dedup key. Human approvals are signed with Ed25519. | Event files are not signed or hash-chained; file permissions are the only guard. Open item 3. |
| I | The memory folder or a backup is copied | `.gitignore` keeps memory out of commits. | Nothing is encrypted at rest. Protect the folders, the database and every backup like the sources themselves. |
| I | PostgreSQL credentials leak through a connection string | The README uses socket authentication and says to keep credentials out of the string. | |
| D | Two pipelines write at once | One pipeline runs at a time under a lock. | |
| S | A process writes events as if a source had sent them | | Whoever can write the data folder or the database can append events under any source and author. File permissions and database roles are the only guard. |
| R | When an event arrived | Each event records when it happened, when it was ingested, and its provenance back to the source. | Nothing records which process or person wrote a file. |
| E | The database role does more than store events | The engine needs only to create and write its own tables. | Give it a role limited to one database, never a superuser. |

## What leaves the deployment

Data leaves only through paths the operator sets up.

| | Threat | What v0.1 does | Left open |
|---|---|---|---|
| I | Commit text sent to an LLM endpoint | Off unless `REMEMBRANCER_LLM_API_KEY` is set; then distill sends the commits it processes to `REMEMBRANCER_LLM_BASE_URL` or Anthropic's API. | Whatever that endpoint keeps is under its own terms. Labels do not limit what is sent. |
| T | The model writes a wrong or injected note | Machine-written notes start `proposed` and cite their events; govern holds decisions for a person. | |
| I | Mirroring repositories by URL or organisation | Only with `repos` URLs or `git_org` in `config.json`. | Mirrors are full bare clones, kept in `state/git_mirrors/` unless `mirrors_dir` says otherwise. |
| I | MCP answers reach an agent and its vendor | Answers hold only what the caller may read. | What the agent does next is outside the engine. |
| S | Commit text goes to an endpoint posing as the LLM provider | The endpoint is `REMEMBRANCER_LLM_BASE_URL` or Anthropic's API, over the client library's TLS checks. | The base URL is trusted as configured. |
| R | Which commits were sent to a model | Each completed model call is appended to a local usage log. | |
| D | The model endpoint is slow, rate-limited or down | Calls back off on rate limits, errors and timeouts. After repeated failures distill falls back to its rule-based path and logs each failed job. | |
| E | A model reply tries to act | The model answers through one forced, structured reply that distill parses as data; it is given no tool that acts. | |

## Release image and supply chain

`.github/workflows/release.yml` builds the image on a published release, pushes it to the GitHub Container Registry, signs it and attaches its SBOM. `.github/workflows/ci.yml` runs the tests on every push and pull request.

| | Threat | What the release does | Left open |
|---|---|---|---|
| S | A look-alike image | Images are signed with cosign keyless signing: the certificate names this repository's release workflow and tag, issued for GitHub's OIDC token. [SECURITY.md](SECURITY.md#verify-a-release-image) shows the check. | Users who do not verify get no protection. |
| T | A moved tag or swapped image | The image is signed and verified by digest, and the digest is attached to the release. | |
| T | A compromised action | Every action in both workflows is pinned to a full commit SHA; cosign and syft versions are pinned. The token of `ci.yml` can only read. | |
| R | Which build produced an image | The signature is logged in the public Sigstore transparency log; the image carries its source and revision labels. | |
| I | A secret baked into the image | The build context excludes `config.json`, `.env` and memory (`.dockerignore`). No secret exists in the workflow to leak. | |
| D | A dependency is yanked or a registry is down | | The image pins Python 3.12 but resolves requirements by range at build time. Open item 6. |
| E | A pull request gets write access | The pull request job builds and scans with a read-only token and no OIDC token; only a published release gets `packages: write` and `id-token: write`. | |

The SBOM (SPDX and CycloneDX, written by syft) is checked by `scripts/check_sbom.py` before signing: a scan that lists no Python package, or misses one `requirements.txt` names, stops the release.

## Open items

A closed item keeps its number.

1. **Closed: the README said that the git sensitivity rule is always on.** It is off by default, and the README's "Who sees what" now says so.
2. **No deny-by-default for unlabelled notes.** Consider a config switch that hides notes without a label from anonymous callers.
3. **Events are not tamper-evident.** Consider hash-chaining event files or signing each day's file.
4. **Repository URLs from `config.json` are passed to git unchecked.** Refuse a URL or org name that starts with `-`.
5. **Closed: `ci.yml` pinned actions by major version.** It pins them by commit SHA, as the release workflow does.
6. **Image dependencies resolve by range.** Build from a lock file with hashes so an SBOM describes a reproducible set.
7. **No rate limiting.** Document proxy limits for the HTTP transport, or add a per-identity limit.
8. **External review.** v1.0 waits on an outside review of this model and on fixes for every high or critical finding.
