# Run the database worker

This setup keeps events and notes in two SQLite databases in the state volume. One worker container ingests your Git repositories, distills them and repeats on a timer. It is a source preview. Files stay the default, and the two modes do not share data: start in a fresh checkout, with empty volumes.

## Start

```sh
cp config.store.example.json config.json
docker compose build
docker compose run --rm remembrancer worker-init
```

`worker-init` creates both databases. Run it once, before the first ingest; it refuses databases that already hold something.

Set `identities` and `acl_defaults.git` in `config.json`, and list the repositories to ingest under `monorepos`, each with a `url` or an owner/name `repo`. Then start the worker:

```sh
docker compose --profile store up -d worker
docker compose logs worker
```

Each pass prints `[git worker] processed N events`. A pass takes at most 1,000 events, so a long history needs several before every note is there. The worker waits 300 seconds between passes; set `REMEMBRANCER_WORKER_INTERVAL` in `.env` to change that.

To ingest a checkout on this machine instead, mount it and pass its path:

```sh
docker compose run -d --name remembrancer-worker -v "$HOME/code/billing:/repos/billing:ro" worker worker /repos/billing
```

Compose does not manage a container started this way: stop it with `docker stop remembrancer-worker`, before a backup too, and remove it with `docker rm remembrancer-worker` before you start the next one. It is not started again after a failure.

Run one worker at a time. Ask the memory as before:

```sh
docker compose run --rm remembrancer query --as dana --q "release checklist"
```

A fact stated with `remembrancer_remember`, or an answer filed with `remembrancer_file_answer`, is written to the database at once, with an approval item when the governance rules ask for one. The example `config.json` offers the assistant only `remembrancer_remember`; add `remembrancer_file_answer` to its tool list to file answers. The write copies every stored note, so it takes longer as the memory grows. If a pass is running, the fact waits in the state volume and the worker writes it at the end of this pass or the next one, as the person who stated it and under the rules that hold then. A fact those rules refuse is not written: it moves to `state/remember_spool/intents/quarantine/`, with the reason beside it. If the worker is cut off between writing a fact and clearing it from the queue, the next pass finds the note it wrote. A filed answer is refused while a pass runs, and can be sent again.

## Stop and resume

`docker compose --profile store stop worker` stops it. A pass that was cut resumes on the next start and writes no event or note twice. A pass that fails ends the container, and Compose starts it again. When that repeats, read `docker compose logs worker` and run `docker compose run --rm remembrancer doctor`.

## Back up and restore

The state volume holds both databases, their decisions and the worker's checkpoint. They belong together, so stop everything that uses the volume and copy it whole, with `config.json`:

```sh
docker compose --profile store --profile http down
docker compose run --rm -T remembrancer tar -C /app -cf - state > state.tar
cp config.json config.backup.json
```

To restore, put `config.json` back beside a checkout whose volumes are empty, then unpack the archive instead of running `worker-init`:

```sh
docker compose run --rm -T remembrancer tar -C /app -xf - < state.tar
docker compose --profile store up -d worker
```

## What does not work in this mode yet

- The `demo` and `ingest` commands and `--lint` refuse to run: they work on the note files.
- `remembrancer_timeline` reads the database but knows only when a note was last updated, not when its events happened, and `remembrancer_graph` has no relationships to show. `remembrancer_dig` and `remembrancer_recent_git_activity` read the event files, which stay empty. `config.store.example.json` offers only search, reading a note, `remembrancer_remember` and `remembrancer_whoami`.
- The worker reads Git only and never calls an LLM.
- A note held for approval is listed and decided with `tools/approvals.py`, as in file mode ([AGENTS.md](../AGENTS.md#approval-and-governance)).
