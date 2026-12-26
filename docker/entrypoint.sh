#!/bin/sh
# Commands of the Remembrancer image. compose.yaml mounts the memory folders
# and your config.json into /app, where the code reads them.
set -eu
cd /app

usage() {
  cat <<'EOF'
Usage: docker compose run --rm remembrancer <command>

  demo                   build a fictional repository, index it, and ask it a question
  ingest [PATH ...]      ingest, distill, lint and index git repositories mounted into
                         the container; with no PATH, the repositories config.json
                         lists under "monorepos" (a URL or an owner/name each)
  query [ARGS ...]       ask the memory: query --as dana --q "who owns ledger-service"
  mcp                    the MCP server over stdio (docker compose run --rm -T ...)
  mcp-http               the MCP server over streamable HTTP on port 8790, for a team
                         behind a reverse proxy (compose's http profile; SECURITY.md)
  worker-init            create the two empty databases config.store.example.json names;
                         once, before the first ingest (docs/database-worker.md)
  worker [PATH ...]      database mode: ingest the repositories as ingest does, distill
                         them, and repeat every REMEMBRANCER_WORKER_INTERVAL seconds
                         (300; compose's store profile). A failed pass stops it
  doctor [--mcp|--mcp-http] [--json]
                         check Python, git, config.json and the memory folders, and
                         say how to fix what is wrong. compose needs config.json to
                         start; docker run remembrancer:local doctor works without it.
                         --mcp-http: run it in the http service, which has the secret.
                         Exit 0 ready, 1 something to repair, 2 not set up yet
  help                   this text

Any other command runs as given, inside /app.
EOF
}

cmd=${1:-help}
[ $# -gt 0 ] && shift
case "$cmd" in
  help|-h|--help)
    usage; exit 0 ;;
  doctor)
    exec python scripts/doctor.py "$@" ;;
esac

if [ ! -f config.json ]; then
  echo "No config.json in /app. Create one next to compose.yaml first:" >&2
  echo "  cp config.example.json config.json" >&2
  echo "The doctor command checks the rest of the setup." >&2
  exit 2
fi

case "$cmd" in
  demo)
    [ -d /tmp/demo-repo ] || examples/demo-repo.sh /tmp/demo-repo
    python scripts/run.py --ingest-git /tmp/demo-repo --lint
    exec python retrieve/query.py --as dana --q "who is on call for ledger-service" ;;
  ingest)
    exec python scripts/run.py --ingest-git "$@" --lint ;;
  query)
    exec python retrieve/query.py "$@" ;;
  mcp)
    exec python mcp/server.py ;;
  mcp-http)
    export REMEMBRANCER_MCP_TRANSPORT=http REMEMBRANCER_MCP_HOST=0.0.0.0
    exec python mcp/server.py ;;
  worker-init)
    exec python -m distill.store_worker --init ;;
  worker)
    # An ingest before worker-init would fill the databases it needs empty.
    if [ ! -f state/git_worker.json ]; then
      echo "The databases are not initialized. Run this once first:" >&2
      echo "  docker compose run --rm remembrancer worker-init" >&2
      exit 1
    fi
    # Between passes a stop is immediate; a pass that is cut resumes on the next.
    trap 'exit 0' TERM INT
    while :; do
      python scripts/run.py --no-distill --ingest-git "$@"
      python -m distill.store_worker
      sleep "${REMEMBRANCER_WORKER_INTERVAL:-300}" &
      wait $!
    done ;;
  *)
    exec "$cmd" "$@" ;;
esac
