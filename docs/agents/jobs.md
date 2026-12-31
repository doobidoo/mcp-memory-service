# Jobs: handing work to another agent

One agent writes a memory that describes a piece of work. Another agent, usually on a
different machine, finds it, claims it, does it and writes the result back. This page
describes how to do that with what the server already has: a store, a tag, a metadata
field and the conditional `memory_update` (`if_metadata`). There are no job tools.

The pattern has two halves, and the second matters more than the first:

1. **The claim.** Two workers that see the same pending job must not both run it.
2. **Trust.** A worker that acts on a memory is executing instructions from whoever
   could write that memory. Read [Trust](#trust) before running any worker.

Requirements: the sqlite-vec or hybrid backend (the other backends refuse
`if_metadata`), and one credential per client that is limited to one store: a scoped
API key, or an OAuth client registered with a scope.

## The shape of a job

| Part | Value | Used for |
|---|---|---|
| store | a dedicated store, `jobs` in the examples | who may post and claim (see [Trust](#trust)) |
| tag | `job` | how a worker finds jobs (tag search) |
| `metadata.job_status` | `pending`, `running`, `done`, `failed` | the state a worker claims on |
| `metadata.job_claimed_by` | worker name plus an ID that is new for every claim | which attempt holds it |
| `metadata.job_progress` | short text, optional | the latest step, written while the job runs |
| `metadata.job_last_seen` | Unix time, optional | heartbeat, see [When a worker dies](#when-a-worker-dies) |
| `metadata.job_result` | short text | outcome, written by the worker |

Tags are for finding, the metadata field is for claiming. `if_metadata` compares
metadata only.

**One job is one memory.** The worker writes every status and progress step into that
same memory with a conditional update, as the work goes on, and never as new memories.
Metadata updates do not change the content hash, so whoever posted the job has one
place to look and always reads the latest state there.

```
pending ──claim──▶ running ──▶ done
                      │
                      └──────▶ failed
```

Every arrow is a conditional update that names the state it expects to leave.

## The flow

The examples use REST. `$POSTER` and `$WORKER` are the credentials from
[Setting up the credentials](#setting-up-the-credentials).

**Post.** The store is part of the request; a memory cannot be moved into a store
afterwards.

```bash
curl -X POST $HUB/api/memories \
  -H "Authorization: Bearer $POSTER" -H "Content-Type: application/json" \
  -d '{"content": "2027-01-05: rebuild the docs site from main and publish it.",
       "tags": ["job"], "store": "jobs", "conversation_id": "docs-2027-01-05",
       "metadata": {"job_status": "pending"}}'
```

Keep the returned `content_hash`, and check `success` in the body: a job that was not
stored because it looks like a duplicate still answers `200`. Two checks can refuse it.
Semantic deduplication (on by default) rejects text that is close to a memory stored in
the last 24 hours; a `conversation_id` skips that check. An exact repeat of a text that
is already stored is refused as well. So is one that was deleted, with `409`, if the
server records sync events (`MCP_SYNC_EVENTLOG=on`). Put a date or a run number in a job
that recurs.

**Find.** Tag search inside the store, then keep the rows whose `job_status` is
`pending`. The search does not filter on metadata.

```bash
curl -X POST $HUB/api/search/by-tag \
  -H "Authorization: Bearer $WORKER" -H "Content-Type: application/json" \
  -d '{"tags": ["job"], "store": "jobs"}'
```

**Claim.** Apply only if the job is still pending. Put a new ID in `job_claimed_by` for
every claim (`7f3a` here): with the bare worker name, an old attempt would still pass the
holder check after the same worker claimed the job again.

```bash
curl -X PUT "$HUB/api/memories/$HASH?store=jobs" \
  -H "Authorization: Bearer $WORKER" -H "Content-Type: application/json" \
  -d '{"metadata": {"job_status": "running", "job_claimed_by": "builder-1/7f3a"},
       "if_metadata": {"job_status": "pending"}}'
```

- `200` with `"success": true`: the claim is yours. Do the work.
- `409`: the job is no longer pending, and this request wrote nothing. The body names
  what is there now. Normally someone else got there first: move on to the next job, this
  is not an error. If you are retrying a claim whose response was lost, read the job
  first: if `job_claimed_by` holds the ID you sent, the claim is yours.

```json
{"detail": {"applied": false, "reason": "precondition_failed",
            "current": {"job_status": "running"}}}
```

**Report progress** (optional). The same kind of update, while the work runs:

```bash
curl -X PUT "$HUB/api/memories/$HASH?store=jobs" \
  -H "Authorization: Bearer $WORKER" -H "Content-Type: application/json" \
  -d '{"metadata": {"job_progress": "build done, publishing", "job_last_seen": 1799160000},
       "if_metadata": {"job_status": "running", "job_claimed_by": "builder-1/7f3a"}}'
```

A `409` here means the job is no longer running under this attempt: it was reset, or this
attempt has already finished it. A worker that has not finished it should stop.

**Finish.** Name both the state and the holder, so an attempt whose job was reset and
re-claimed in the meantime cannot overwrite the new holder's result.

```bash
curl -X PUT "$HUB/api/memories/$HASH?store=jobs" \
  -H "Authorization: Bearer $WORKER" -H "Content-Type: application/json" \
  -d '{"metadata": {"job_status": "done", "job_result": "published, 214 pages"},
       "if_metadata": {"job_status": "running", "job_claimed_by": "builder-1/7f3a"}}'
```

Over MCP the same claim is one `memory_update` call. Unless the call fails for another
reason, the last line of the tool result is JSON, `{"applied": true}` or
`{"applied": false, "reason": "precondition_failed", "current": {...}}`; a lost race is
not reported as a tool error.
A store-scoped token has to pass `store`; without it the call needs the global `write`
scope and is refused (403 on the REST server's `/mcp` endpoint, a tool error on the SSE
and Streamable HTTP transports).

```json
{
  "content_hash": "<hash>",
  "store": "jobs",
  "updates": {"metadata": {"job_status": "running", "job_claimed_by": "builder-1/7f3a"}},
  "if_metadata": {"job_status": "pending"}
}
```

### What `if_metadata` compares

- Every key must equal the stored value. Up to 20 keys; values are strings, numbers,
  booleans or `null`.
- `null` means the key is absent or stored as JSON null.
- Types are strict: `1` does not match `"1"` or `true`.
- It cannot be combined with `versioned=true`. New content next to it is refused over
  REST (400); `memory_update` drops the content, applies the rest and says so.
- Change the field you compare. A claim that leaves `job_status` as it was does not stop
  the next one.
- A failed check writes nothing and appends no sync event.
- By default a metadata-only update leaves `updated_at` unchanged. Do not use
  `updated_at` to detect that a job changed hands or is still alive; read `job_status`
  and `job_last_seen`.

## One node takes all claims

The server reads the row, compares it and writes it under one write lock, so the claim
is atomic **on one server**, also when several processes share the database file. It is
not atomic across servers that sync with each other.

If two nodes each accept a claim for the same job, both claims succeed locally, both
workers run the job, and sync later merges the two records field by field, so the result
can mix both workers' values. Sync does not report this.

So: posters and workers all talk to the same node (the hub) for a given queue. A worker
must not claim against a local replica that syncs to the hub. Other nodes only receive
the outcome; they never re-evaluate the check.

### Writers that can still undo a claim

An ordinary metadata update merges into the row as it is at that moment, so it cannot
put an old `job_status` back. Code that writes a whole copy of the metadata it read
earlier still can, if a claim lands in between:

- Consolidation, which works on the `default` store. This is another reason to keep jobs
  in a store of their own.
- The drift check of a hybrid server with Cloudflare, which copies tags and metadata
  back when the Cloudflare row is newer.
- An edit of the job's text (`PUT` with new `content`, or `versioned=true`). It creates a
  new memory from the metadata it read. Do not edit a posted job.

## Trust

A worker should run a job **because of the store it is in**, and for no other reason.
The store is the part of a job that the server checks against the writer's credential.
The text, the tags and the job fields, including the `agent:<id>` tag that `X-Agent-ID`
produces, are whatever the writer chose to send.

That makes the rule: *only clients that are allowed to instruct the worker can write to
the jobs store.* The server enforces per-store scopes (`read:<store>`,
`write:<store>`), and it confines updates addressed by hash to the store the caller
named, so a client holding `write:notes` can neither post into `jobs` nor change a job
it knows the hash of.

The rule only holds if nothing else can write to the store. These can, and each needs a
decision:

| Who | Why it reaches the jobs store | What to do |
|---|---|---|
| The master API key | `MCP_API_KEY` carries `read write admin` for every store. An `MCP_API_KEYS` entry with a bare `write` reaches every store too | Treat both as root. Give agents keys limited to a store. |
| Anonymous access | On the REST API and its `/mcp` endpoint, anonymous callers get `read write` by default once anonymous access is on. The SSE and Streamable HTTP transports ignore both anonymous settings: without an API key or OAuth configured, every local caller has full access | Keep `MCP_ALLOW_ANONYMOUS_ACCESS=false` and configure an API key or OAuth. |
| A client registered without a scope | No scope at registration means no ceiling, and its tokens default to the global `read write` | Register every agent client with an explicit scope. A chat connector approved without one can post jobs. |
| Open client registration | Without `MCP_DCR_REGISTRATION_KEY`, anyone who can reach `/oauth/register` picks their own ceiling | Set the registration key. Machine clients (`client_credentials`) cannot be registered without it anyway. |
| Sync peers | `POST /api/sync/events` requires the global `write` scope and can deliver rows for any store | Every node that syncs into the hub is inside the trust boundary. A store-scoped credential cannot push sync events. |

`MCP_SYNC_PUSH_ALLOWED_AGENTS` does not close the last one. It compares the `agent_id`
inside each event, which the sender sets itself, and it does not look at the store the
event writes to.

What the store rule does not give you:

- **It says which store, not which client.** Two posters that share `write:jobs` are
  indistinguishable to the worker. The server does not record the authenticated client
  on a memory.
- **A worker can post jobs too.** Claiming needs `write:jobs`, and that scope also
  allows posting. A compromised worker can instruct the other workers on the queue. Use
  separate stores for queues that must not influence each other.
- **It does not make the job text safe.** A trusted poster can still relay text it got
  from somewhere else. A worker should map jobs onto a fixed set of actions it knows
  how to perform rather than execute free text.

A worker should refuse to start unless it is pointed at one named store and its
credential holds only `read:<store> write:<store>`. A worker with global access can be
handed a job from any store by a bug or a misconfiguration.

[`examples/job-watcher`](../../examples/job-watcher/README.md) is a reference worker built
this way: it makes those checks itself, and a job can only name one of the commands listed
in a file on the worker's machine.

## Setting up the credentials

Give every poster and every worker its own credential with the narrowest scope. There
are two ways, and both can be used on one server.

**Scoped API keys.** One entry per client in `MCP_API_KEYS`, sent as
`Authorization: Bearer <key>` or `X-API-Key`:

```bash
MCP_ALLOW_ANONYMOUS_ACCESS=false
MCP_API_KEYS="planner:<key 1>:read:jobs,write:jobs;builder-1:<key 2>:read:jobs,write:jobs"
```

Adding or removing a key needs a restart. The format is described in
[One key, full access](../guides/self-hosted-sync-hub.md#one-key-full-access).

**OAuth clients.** On the hub:

```bash
MCP_OAUTH_ENABLED=true
MCP_ALLOW_ANONYMOUS_ACCESS=false
MCP_API_KEY=<long random value; root>
MCP_DCR_REGISTRATION_KEY=<long random value; needed to register clients>
```

Register one client per poster and per worker. The scope given here is that client's
permanent ceiling.

```bash
# A worker: may read and update jobs, nothing else.
curl -X POST $HUB/oauth/register \
  -H "Authorization: Bearer $MCP_DCR_REGISTRATION_KEY" -H "Content-Type: application/json" \
  -d '{"client_name": "builder-1", "grant_types": ["client_credentials"],
       "scope": "read:jobs write:jobs"}'
# -> client_id, client_secret

curl -X POST $HUB/oauth/token -u "$CLIENT_ID:$CLIENT_SECRET" -d grant_type=client_credentials
# -> access_token, scope "read:jobs write:jobs"
```

A poster that should see results needs the same two scopes. An agent that must not
instruct workers gets scopes for its own store only, for example
`read:notes write:notes`.

With this setup, checked against a local server:

| Call | Scope | Result |
|---|---|---|
| post a job into `jobs` | `read:notes write:notes` | 403 |
| update a job by hash, `store=jobs` | `read:notes write:notes` | 403 |
| update a job by hash, `store=notes` | `read:notes write:notes` | 404 |
| claim a pending job | `read:jobs write:jobs` | 200, then 409 for the second caller |
| search with `store: "all"` | `read:jobs write:jobs` | 403 |
| push sync events | `read:jobs write:jobs` | 403 |
| register a client without the key | none | 401 |

## When a worker dies

There is no lease or timeout. A job claimed by a worker that then crashed, or whose
machine went to sleep, stays `running`.

An optional heartbeat makes that visible. The worker sets `job_last_seen` when it claims
the job and again at a fixed interval while it runs, with or without a new
`job_progress`. A reader treats a `running` job with an old `job_last_seen` as stalled,
not as still at work. The time comes from the worker's clock, so allow several missed
intervals before calling a job stalled. Each heartbeat is a write that is also synced
where sync is on, so choose minutes rather than seconds. Short jobs do not need one.

The server does nothing with this field. Putting a job back is a deliberate, conditional
update by someone who has checked that the worker is gone:

```bash
curl -X PUT "$HUB/api/memories/$HASH?store=jobs" \
  -H "Authorization: Bearer $OPERATOR" -H "Content-Type: application/json" \
  -d '{"metadata": {"job_status": "pending", "job_claimed_by": null, "job_last_seen": null,
                    "job_progress": null},
       "if_metadata": {"job_status": "running", "job_claimed_by": "builder-1/7f3a",
                       "job_last_seen": 1799160000}}'
```

Naming the `job_last_seen` you read means the reset is refused if the worker reported
again in the meantime. Leave it out when the job has no heartbeat.

If the worker was only slow, its next call now fails with 409 because that attempt no
longer holds the job. That is why every call after the claim names the holder in
`if_metadata`, with the ID of the claim.

Work that must not happen twice needs more than this: the worker has to make its own
action idempotent, because a job can be reset while the first attempt is still running.

## Acknowledging messages

The same update gives the [inbox](README.md#the-inbox-reading-it-without-a-manual-poll)
a read state that lives on the server instead of in a local marker file.

- **One reader should handle a message.** Claim it like a job:
  `if_metadata: {"ack_by": null}` with `metadata: {"ack_by": "<agent>"}`. Exactly one
  agent gets `applied: true`.
- **Every reader should see it once.** Each reader sets its own key,
  `metadata: {"read_by_<agent>": true}` with `if_metadata: {"read_by_<agent>": null}`,
  and skips messages that already carry it.

The inbox in `claude-hooks` and the OpenCode plugin does not do this yet; it still
tracks what it delivered locally. Acknowledging needs `write` on the store the messages
are in, and peer messages remain untrusted data either way.

## Not covered

- Leases, timeouts and retries. The heartbeat only shows that a job may have stalled.
- Claims across more than one node.
- Recording which client posted a job.
- `if_metadata` on the cloudflare, milvus and remote-http backends.
- Cleaning up. Consolidation does not archive jobs in a store of their own, so delete
  finished jobs you no longer need.
