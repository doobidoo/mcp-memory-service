# Job watcher (reference)

A small worker for the pattern in [docs/agents/jobs.md](../../docs/agents/jobs.md):
it watches one store for memories tagged `job`, claims a pending one with a conditional
`memory_update`, runs a local command, and writes the outcome back.

It is a reference, not a product. One file, standard library only, one job at a time,
no leases, and a failed job is not run again. Read the "Trust" section of the guide before running it: this
program runs commands on your machine because of what is written in a memory store.

## What a job can and cannot do

A job names an action. The action is looked up in a file on the worker's machine:

```json
{
  "actions": {
    "build-docs": {"argv": ["/usr/bin/make", "docs"], "cwd": "/srv/site", "timeout_seconds": 900}
  }
}
```

```bash
curl -X POST $HUB/api/memories \
  -H "Authorization: Bearer $POSTER" -H "Content-Type: application/json" \
  -d '{"content": "2027-01-05: rebuild the docs after the release.", "tags": ["job"],
       "store": "jobs", "conversation_id": "docs-2027-01-05",
       "metadata": {"job_status": "pending", "job_action": "build-docs"}}'
```

- The job supplies the **name** only. It cannot supply a command, arguments, a working
  directory or environment variables. The memory's `content` is a note for people and is
  never executed or parsed.
- A job whose content hash is not 64 hex digits is skipped, because the hash becomes part
  of a URL.
- Commands run without a shell, with no stdin, under the timeout from the file.
- A job whose action is not in the file is left `pending` and logged once, so another
  watcher on the same queue can take it.

Check `success` in the answer: a refused job can also answer `200`. An exact repeat of a
stored text is refused, even when that job is done, so put a date or a run number in a job
that recurs. A text that is merely similar to one from the last 24 hours is refused too,
unless the request has a `conversation_id` (see the guide).

## What it refuses

The watcher exits with status 2 at start-up if:

| Check | Why |
|---|---|
| The store is `default`, `all`, `docs` or not a plain lowercase name | Jobs need a store nothing else writes to |
| The token's scope is not exactly `read:<store> write:<store>` | A wider token can be handed jobs from elsewhere, and is worth more if stolen |
| The hub answers a cross-store search with anything but 403 | The hub does not enforce store scopes |
| The hub answers an anonymous update with anything but 401/403 | Anonymous callers can write, so anyone can post a job |
| The hub is plain `http` on another machine | The token and the jobs would cross the network unprotected |
| The actions file belongs to another user (root is accepted), is writable by group or others, or is malformed | Whoever can edit it decides what runs. The directory it is in is not checked. |

These are checked at start-up, before anything is polled. The scope check is repeated
whenever the token is renewed. Ownership and mode of the actions file are checked on POSIX
only.

One more check needs a memory to try it on, so it runs once, on the first job, before the
claim: if the hub does not support `if_metadata`, or is too old to know it and ignores it,
the watcher exits with status 2 and leaves the job `pending`. Without the conditional
update a job could run twice.

**What it cannot check.** Anyone holding a global `write` can post a job, and the
watcher cannot see who that is: the master API key, a scoped key with a bare `write`, any
client registered without a scope, and every node that syncs into the hub. Other clients
with `write:<store>` can post too. Keeping those to
parties you would let run the listed commands is the operator's job.

The anonymous probe covers the REST API only. The SSE and Streamable HTTP transports
ignore `MCP_ALLOW_ANONYMOUS_ACCESS` and let every local caller write unless an API key or
OAuth is configured, so configure one for every process that serves this database.

## Running it

Register a client for the watcher with only the two scopes (this needs
`MCP_DCR_REGISTRATION_KEY` on the hub; see the guide). It uses an OAuth client and not a
scoped API key, because only a token response tells it which scopes it holds. Set
`MCP_OAUTH_STORAGE_BACKEND=sqlite` on the hub: by default it keeps clients in memory, so
after a restart it would no longer know the watcher, and the watcher would exit. Then:

```bash
cp actions.example.json actions.json   # then list your own commands in it
chmod 600 actions.json
export JOB_WATCHER_CLIENT_ID=...       # from the registration response
export JOB_WATCHER_CLIENT_SECRET=...
python watcher.py --hub https://hub.example --store jobs --actions actions.json --name builder-1
```

| Option | Meaning |
|---|---|
| `--hub` | The one node that takes claims for this queue. Not a local replica. |
| `--store` | The jobs store. |
| `--actions` | The actions file. |
| `--name` | Written to `job_claimed_by`, followed by an ID that is new for every claim. Defaults to the host name; give each watcher its own. |
| `--interval` | Seconds between polls (default 30). |
| `--once` | Handle what is pending now and exit, with status 1 if the hub failed. If it fails around a job, that can take 10 minutes (see "Limits"). For cron or a test. |
| `--heartbeat SECONDS` | Write `job_last_seen` when a job is claimed and at this interval while its command runs, so a reader can tell a stalled job from a slow one. Off by default; 10 seconds at least, and minutes are usually enough. |
| `--record-output CHARS` | Also store the last CHARS of the command's output in `job_result`, at most 4000. Off by default: everyone who can read the store can read it, and build output often contains things that should not be shared. |

The credentials are read from the environment and removed from the environment of the
commands it runs.

## What ends up on the job

```json
{"job_status": "done", "job_action": "build-docs", "job_claimed_by": "builder-1/9c41d07e",
 "job_claimed_at": "2026-12-22T13:56:22Z", "job_finished_at": "2026-12-22T13:56:24Z",
 "job_result": "exit 0 in 2.0s"}
```

`failed` instead of `done` for a non-zero exit, a timeout or a command that could not
start.

## Limits

- If the watcher dies mid-job, the job stays `running` until someone resets it (see
  "When a worker dies" in the guide).
- If the hub cannot be reached when a command has finished, the watcher keeps trying to
  record the result for about 10 minutes, with pauses of up to 60 seconds, and takes no
  other job meanwhile. After that, or if it is stopped while it tries, it logs that the
  work is done but the result is not recorded, and the job stays `running`. It does not
  keep the result anywhere else.
- If the answer to a claim is lost, the watcher reads the job, for as long as above, and
  runs the command only if the job holds its claim. If the hub cannot be read in that
  time, or applies the claim only after the watcher has read the job, the job stays
  `running` although nothing ran.
- The watcher takes a 404 to mean that the job was deleted. A proxy that answers 404 while
  the hub restarts makes it give up the job without trying again.
- An error on one job ends the round, and the next poll starts with the oldest job again. A
  job the hub can never update therefore holds up the ones behind it.
- If a job is reset while the command is still running, a watcher with `--heartbeat` stops
  the command at its next heartbeat; without it the command runs to its end. Either way no
  result is recorded, because the watcher no longer holds the job. The command itself has
  to be safe to run twice.
- SIGTERM, SIGHUP and Ctrl-C stop the running command too. SIGKILL does not: the command
  then keeps running without a timeout, so look for it before you reset the job.
- A command is finished when it has exited and its output is closed. Redirect the output
  of anything it leaves in the background, or it counts as a timeout.
- On POSIX a command runs in its own session, and stopping it, at a timeout for example,
  stops its process group. A process that left the group survives, and so does one the
  watcher may not signal, such as a command run through `sudo`.
- With `--heartbeat`, a hub that hangs during a heartbeat can delay the timeout by the
  length of that call, normally 30 seconds at most.
- The output of a command is held in memory until it ends, also without
  `--record-output`. Redirect the output of a command that prints a lot.
- On Windows only the command itself is stopped, not the processes it started. They can go
  on after the job says `failed`, so look for them before you reset it. The watcher is not
  tested there.
- Restart the watchers if you downgrade the hub; `if_metadata` is tried only once.
- Each poll reads every memory tagged `job` in the store, finished ones included. Clear
  out old jobs in a long-lived queue.
- Jobs are taken oldest first, one at a time.

Tests: `pytest tests/examples/test_job_watcher.py`.
