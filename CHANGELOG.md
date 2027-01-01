# Changelog

**Recent releases for MCP Memory Service (v10.36.4 and later)**

All notable changes to the MCP Memory Service project will be documented in this file.

> **A note on issue and PR numbers.** This project was hosted on Codeberg from June to
> September 2026. Entries from that period cite Codeberg numbers, and GitHub will
> auto-link a bare `#123` to its own issue of that number, which is a different thing.
> Roughly: numbers under #341 in v10.71.0 through v11.10.0 entries are Codeberg. The
> originals stay readable at https://codeberg.org/doobidoo/mcp-memory-service. Older
> entries predate the move and their numbers are GitHub numbers again.

**Versions v10.36.3 and earlier** – See [docs/archive/CHANGELOG-HISTORIC.md](./docs/archive/CHANGELOG-HISTORIC.md).

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [15.0.1] - 2027-01-01

### Fixed

- **Milvus Lite found no memories after a restart (#2598, prygw).** Opening an existing database file did not load its collections, so search, listing and tag lookups came back empty. The memory, access and association collections are now loaded when they already exist.
- **On Milvus, deleting one memory could delete others (mbreitkreuz).** A memory hash was
  handed to pymilvus as an id, which puts it into the filter without escaping it. A hash
  with a crafted quote could add conditions of its own: a delete without a store could
  remove every memory, and a caller limited to one store could learn whether another store
  held a matching memory. Hashes are now escaped in every read and delete. Other storage
  backends are not affected.

### Internal

- **`glob` in the bridge test dependencies is past four advisories (#2609).** Both JavaScript test projects held it below 15 through an override, so Dependabot could not update it. Only `mocha` uses it; nothing ships in the package.

## [15.0.0] - 2027-01-01

### Fixed

- **The server no longer reads a `.env` from the working directory.** MCP clients start
  the server in the project you have open, so a `.env` in that project could change
  this service's settings. It now reads only the `.env` of its own source checkout, the
  directory above it, or `~/.mcp-memory/.env`. The two fixed `C:/REPOSITORIES/...`
  locations are gone as well. **Upgrading:** if your settings are in a `.env` in the
  directory you start the server from, move them to `~/.mcp-memory/.env` or set them in
  the environment before you update. Otherwise the server starts with default settings:
  without your API key, and with a new, empty database in the default location. Your
  existing database is not touched. The server logs a warning when it ignores such a
  file. The dashboard now saves settings to the file the server reads.
- **Session harvest over HTTP now requires the `admin` scope.** It reads the Claude Code
  transcripts of the user running the server, and any client with `write` could request
  them. **Upgrading:** the `MCP_API_KEY` keeps working. Harvest hooks that use a key or
  token limited to `write`, or no key at all, get HTTP 403 and need the `MCP_API_KEY`. The
  `memory_harvest` MCP tool is unchanged.
- **`POST /api/harvest` no longer returns the server's directory path.** A request for a
  project that does not exist answered with the absolute path, which includes the home
  directory of the user running the server.
- **A delete in one store no longer blocks the same content in another store.** With the
  sync event log on, storing content that another store had deleted was refused, and the
  refusal named that delete. Only a delete made in the store you write to is refused now.
  Sync still marks the new memory as replacing the earlier delete, so all peers agree. A
  delete that arrived through the initial sync from another peer does not name its store,
  so it refuses nobody.
- **Ranked search ignored memory recency (#2588, ReyanshDixit).** With a
  configured decay window, retrieval updated the last-access timestamp before
  ranking, giving old and new memories effectively the same decay score. Ranking
  now uses the pre-access timestamp; existing access tracking and the default
  disabled decay window are unchanged.
- **DirectML was never used for ONNX embeddings or quality scoring (#2589, pranavamittaldev).**
  Both looked for a provider called `DirectMLExecutionProvider`, but ONNX Runtime registers it
  as `DmlExecutionProvider`. With `onnxruntime-directml` installed, everything still ran on the
  CPU without a warning, even with `MCP_QUALITY_LOCAL_DEVICE=directml`. Both now use the
  registered name.
  ONNX Runtime allows only one thread at a time to run a DirectML session, so those runs now
  take turns. Other providers still run in parallel.
- **CLI commands ignored the configured storage backend (#2590, prygw).** `memory status`, `ingest-document` and `ingest-directory` always asked for sqlite-vec. With Milvus or Cloudflare configured they failed, and with hybrid they wrote to the local database without its sync. They now follow `MCP_MEMORY_STORAGE_BACKEND`. `--storage-backend` also accepts `milvus` in every command, and works when another backend is configured. With hybrid, both ingestion commands wait for the uploads and fail if some didn't arrive.
- **The default tool list left parts of the grouped tools unexplained.** `memory_graph`, `memory_quality` and `memory_maintain` now say what each action does, which ones write, and where a neighbouring tool fits better. For `memory_maintain`, `dry_run` was advertised with the default of `run` (`false`), although `distill` previews by default, so a client that fills in defaults could have stored insights without a preview. Input descriptions no longer name tools that the default list hides, and `radius` is described as hops, which it always was.
- **The actions of `memory_maintain` no longer look like separate tools.** Its description listed them as `- run: ...`, the same form in which many clients list the tools themselves.
- **Python API `delete_by_tag()` now uses resolved path containment when checking the temp directory (starfallhour).**
  Previously, the production guard checked `db_path.startswith(tempfile.gettempdir())`, which could be
  bypassed by sibling paths sharing the temp prefix or `..` traversals. It now resolves both paths and
  checks `is_relative_to()`.

## [14.3.0] - 2027-01-01

### Upgrade note

- **Check for a literal `~` directory before restarting (#2572).** A leading `~` in
  `MCP_MEMORY_SQLITE_PATH`, `MCP_MEMORY_SQLITEVEC_PATH`, `MCP_OAUTH_SQLITE_PATH` or a
  Milvus Lite `MCP_MILVUS_URI` now means your home directory. Before, a value that
  reached the service unexpanded, for example from `.env` or a JSON client
  configuration, created a directory named `~` under the working directory of the
  process. If your database is in such a directory, stop every process that uses it and
  move it to the path you meant, together with its `-wal` and `-shm` files, before you
  start 14.3.0. Otherwise the service opens the home path, where it finds no data.


### Added

- **`memory_update` can apply a change only if the memory still looks the way the caller last saw it (#2269, #2535, baophamtd).**
  Two agents that read the same memory and both write it back could not tell that the
  other had got there first, so a note used as a job ("pending" to "running") could be
  claimed twice. The new `if_metadata` argument is a set of metadata values that must
  still match; the check and the write happen under one write lock, so of several
  concurrent callers that expect the same state and change it, exactly one is applied. A
  value of `null` means the key is absent or null, and types are compared strictly (`1`
  does not match `"1"` or `true`). The tool result ends with `{"applied": true}` or
  `{"applied": false, "reason": "precondition_failed", "current": {...}}`;
  `PUT /api/memories/{hash}` answers 409 with the same fields in `detail`. A failed check
  writes nothing and logs no sync event. Supported on sqlite-vec and hybrid; cloudflare,
  milvus and remote-http refuse the argument rather than ignore it (501 over REST). It
  cannot be combined with `versioned=true` or a content change.
- Session harvest can save and update memories in a named store through `POST /api/harvest` or `memory_harvest`. The Claude Code and OpenCode hooks honor `writeStore` and skip private harvests on older servers. HTTP harvest still requires global `write` (#2511, #2519).
- **Dismiss a conflict that is not a contradiction (#2516, mbreitkreuz).**
  Entries that share a template, such as two upgrade logs, are flagged as a
  contradiction, and resolving could only close the pair by hiding one of them.
  `memory_quality` with `action="dismiss"` and `POST /api/conflicts/dismiss` close it
  and keep both memories current, on SQLite-vec, hybrid and Milvus. A `maintain` run
  with automatic resolution checks each pair again before it hides a memory, so a
  dismissal made during the run holds; on Milvus only within one server process.
  A new version of either memory can be flagged again. `memory_conflicts` and the
  conflict details in the `maintain` report print full hashes now, because resolving
  did not accept the 12 characters they printed.
- **A reference job watcher under `examples/job-watcher` (#2269, #2574, baophamtd).**
  It watches one store for memories tagged `job`, claims a pending one with a
  conditional `memory_update`, runs a local command and writes the outcome back. A job
  can only name an action from a file on the worker's machine; it never supplies a
  command or arguments. The watcher refuses to start unless its token's scope is exactly
  `read:<store> write:<store>`, the hub rejects cross-store reads and anonymous writes,
  the store is not a shared one and the actions file is not writable by others. Before
  its first claim it checks that the hub does not ignore `if_metadata`. If the hub is
  briefly unreachable when a command ends, it keeps trying to record the result for about
  10 minutes, and it reads the job when it cannot tell whether an update was applied. An
  optional heartbeat stamps `job_last_seen` while a command runs. Standard library only.

### Fixed

- **Ingesting a file with similar lines no longer drops most of its chunks (#2577, #2592, prygw).**
  In a CSV, a log or another such file, chunks were refused as semantic duplicates of each
  other. This affected uploads, `memory_ingest` and the `ingest-document` and
  `ingest-directory` commands. Ingestion no longer runs semantic dedup, so ingesting a file
  again after a small edit now adds the changed chunks next to the old ones. An unchanged
  file still adds nothing.
- **A metadata update could undo a change made while it was running (#2269).**
  On sqlite-vec, `update_memory_metadata` read the row in one database step and wrote the
  whole metadata JSON back in a second one. A writer that read before another one
  committed and wrote after it, such as the background quality scorer, put the old values
  back: a job already claimed went from "running" to "pending" and could be claimed again.
  The method now takes the write lock first, then reads, merges and writes, for every
  caller and against other processes too. Code that writes back a whole metadata snapshot
  it read earlier, such as consolidation, is not changed by this.
- Hybrid startup now names missing Cloudflare settings and suggests `MCP_MEMORY_STORAGE_BACKEND=sqlite_vec` for local-only storage. Selecting hybrid through the CLI uses the same checks. HTTP secondaries still need no Cloudflare credentials (#2474).
- Automatic hook HTTP writers (`claude-hooks`, `codex`, `dsh`, and `opencode`) now stamp `metadata.write_origin = "harvest"`, and `PUT /api/memories/{hash}` re-labels a `direct` memory to `harvest` only during a content replacement that explicitly sends `write_origin: "harvest"` (metadata-only edits and non-direct origins remain unchanged) (#2483, #2490, zok213).
- **"last Tuesday" and "this morning" were not understood as a time (#2491, socaseinpoint).**
  Both are documented for `/memory-recall`, but the time parser knew neither weekdays nor
  "this" with a part of the day. `POST /api/search/by-time` answered 400, and `memory_search`
  with a query ignored such a `time_expr` and searched all memories. "last" plus a weekday is
  now the most recent such day before today, also with a part of the day ("last Tuesday
  morning"). "this morning", "this afternoon" and "this evening" are that part of today.
  Outside a range, another date or period in the same query still wins.
- Hybrid consolidation now respects maintenance pauses and keeps pending uploads when a pause times out. Overlapping runs release only their own pauses (#2497).
- Include `embedding_pending = 1` rows when renaming or deleting tags through `PUT/DELETE /api/manage/tags/{tag}` so `confirm_count` and tag updates stay consistent with `GET /api/manage/tags/stats` (#2509, #2523, guguguguxiang).
- Document upload endpoints (`/api/documents/upload` and `/api/documents/batch-upload`) now validate filenames via a shared `_validate_upload_filename` helper, returning a clearer HTTP `400` message (`"Uploaded file must include a filename"`) for empty filenames and guarding direct handler calls with `filename=None` (#2512, mannansainicyber).
- **Search fallbacks respect the requested filters (#2515, wufei-png).**
  Exact and tag fallback searches now honor the caller's tags, author and time
  range. Tag fallback requires a query-derived tag match in addition to the
  caller's tag group, before results are limited.
- **Preserve the last valid JSON export on failure (#2518, wufei-png).** A failed SQLite read or interrupted JSON write could overwrite a previous export with an empty or partial file. SQLite read errors while collecting export records now abort the export, and the finished JSON replaces the destination atomically. Existing regular-file modes and symbolic links to them are preserved, along with POSIX ownership. If ownership cannot be restored, the export fails before replacing the existing file. New exports use mode 0600 on POSIX, subject to the process umask.
- **Distillation reports rejected writes and failed source marks.** Source memories stay eligible for retry until their insight is stored or already exists and their source tag is updated. The result counts new insights, existing content, rejected writes and failed marks separately (#2522, wufei-png).
- **The scheduled contradiction check never reported a conflict (#2529, mbreitkreuz).**
  With `MCP_CONSOLIDATION_ENABLED=true`, the MCP server (stdio, SSE or Streamable HTTP, not
  `memory server --http`) runs this job every 6 hours. It parsed the plain-text answer of
  `memory_conflicts` as JSON, so every run logged `Scheduled contradiction_check failed`,
  with or without conflicts. It now asks the storage directly: open conflicts are logged
  with their count, and without conflicts it logs no warning.
- **Preserve source JSON files during CLI imports (#2537, wufei-png).** Dashboard exports are normalized in memory, keeping the original file intact during preview, cancellation and import, including read-only exports.
- **Restore import format hints (#2539, wufei-png).** JSON exports missing required keys now report that the import CLI requires `memories` and either `export_metadata` (CLI) or `export_date` (Web Dashboard).
- **Consolidation did not prune orphaned graph edges on the hybrid backend (#2544).**
  The cleanup added in #632 looked for the SQLite connection under `primary_storage`,
  but the hybrid backend calls it `primary`. It found no connection and reported 0 pruned
  edges without a warning, so edges to deleted or missing memories stayed in the graph.
  Pruning is now a storage method that hybrid passes to its SQLite primary. On
  `sqlite_vec` and `hybrid` it also runs under the connection lock and rolls back if it fails.
- **A failed batch store could still save some of its memories (#2544).**
  When `store_batch()` failed partway on `sqlite_vec` or `hybrid`, it released the connection
  lock before it rolled back. A write waiting for that lock could commit the items stored so
  far, although the batch reported all of them as failed. The rollback now happens under the
  same lock.
- **A failed backup no longer counts as a backup (#2547, AyazAI).**
  When a copy failed partway, for example on a full disk, the empty file stayed
  under a normal backup name. The scheduler retries every five minutes, and the next
  successful backup then deleted good backups to stay within
  `MCP_BACKUP_MAX_COUNT`. A backup now gets its name only once it is complete.
- **Milvus stale-memory counts and pages could count the last batch of a scan twice (#2548, #2555, Fourfire-lee).**
  `storage/milvus.py` drained the `QueryIterator` with its own copy of the loop in seven helpers. Four of
  them deduplicated rows by `id` against the Milvus Lite double-batch bug; the three behind the stale
  count/listing (`_drain_main_ids_and_created_at`, `_drain_active_hashes`) and the `_access` side-collection
  (`_drain_access_filter`) did not. A repeated batch made `_count_stale_memories` too high and shifted the
  stale pages. All eight list-draining helpers in `milvus.py` and `milvus_graph.py` now go through one
  `drain_query_iterator` helper in `milvus_expr.py` that drops repeated `id`s and always closes the iterator.
- **Keep the year in slash dates (#2556, ksuvar).**
  Recall now treats `2024/05/10` as May 10, 2024. It used to leave `2024/`
  in the search text and look for the most recent May 10.
- **Expand home directories in local database paths (#2572, ksuvar; fixes #2557).**
  SQLite, OAuth SQLite and Milvus Lite now resolve a leading `~` in configured
  paths. If your database was created in a literal `~` directory, move it
  to the intended location before restarting the service.
- **Forgetting deleted memories that share most of their words but state different facts (#2573, AyazAI).**
  A memory older than the minimum age counted as a copy once it shared 80% of its words with
  one that stays, so "at most 300 days" went in favour of "at most 30 days", and "must not be
  paused" in favour of "must be paused". A memory now goes as a duplicate only when all its
  words stand, one after the other, in the one that stays. Exact copies and a note with its
  extended follow-up are still reduced to one; reworded copies stay.
- **Keep partial words out of numbered time filters (#2579, JuanWithJunJie).** The time parser no longer treats “last 2 weekdays” as “last 2 weeks” or “last 3 monthly reports” as “last 3 months”.
- **One damaged byte no longer garbles a whole UTF-8 text file (#2580, DiegoCraft26).**
  `.txt`, `.rst` and `.text` files always went to `chardet`, which misreads a UTF-8 file
  that has a stray byte, so "reunión" was stored as "reuniû°n" throughout the file. Such
  files now get the same UTF-8 check as Markdown and lose only the damaged byte.
- **Rating a memory over REST could undo a change made at the same time (#2269).**
  `POST /api/quality/memories/{hash}/rate` read the memory and sent every metadata field
  back, so a job claimed in between went from "running" to "pending" and could be claimed
  again. The route now writes only the rating fields, as the `memory_quality` tool already
  did. It also answers 500 when the rating could not be stored; before, it reported
  success and the dashboard showed the rating as saved.
- **Clarify which core tool to call for sessions and maintenance.**
  The descriptions now distinguish raw turns from session summaries and
  conflict checks from consolidation. They also show how to inspect and
  extend the ontology and where to back up a local database before rebuilding
  entity links. Tool names, inputs and behavior stay the same.
- **Python API `delete_by_tag()` now protects the default database on Linux and Windows (ppcvote).**
  Without `allow_production=True` it is meant to refuse the production database, but it only
  knew the macOS location. On Linux (`~/.local/share/mcp-memory`) and Windows
  (`%LOCALAPPDATA%\mcp-memory`) it deleted the memories. It now refuses there as well.
- **Time-filtered searches in the Claude Code hooks failed or skipped recent memories.**
  The hooks sent windows such as `last-2-weeks` and `last-month` to
  `POST /api/search/by-time`, which answered 400, so those searches returned nothing. The
  shipped `last week` was accepted, but the server reads it as the previous calendar
  week, which left out the current one. The client now sends these windows as
  `last N days`. The mid-conversation hook also passes its topic as the semantic query
  instead of inside the time expression, and time searches over MCP call
  `memory_search` instead of the removed `recall_memory`. On the Cloudflare backend,
  `memory_search` with a query and a time filter now applies the window before it cuts
  the results to `limit`; older matches could fill every slot before.
- **"last night" was not understood as a time (otavioturatti).**
  "yesterday night" worked, but "last night" did not: `POST /api/search/by-time` answered
  400, and `memory_search` with a query ignored such a `time_expr` and searched all
  memories. It is now the same window as "yesterday night", 22:00 to 04:59, also as
  either end of a range ("from last night to this morning", "from 2026-12-20 to last
  night"). Outside a range, another date or period in the same query still wins.
- **Ranges that end in "last Tuesday" or "this morning" lost their end (otavioturatti).**
  "from 2026-12-20 to last Tuesday" searched December 20 only, and "from last week to this
  morning" searched last week only, with "this morning" left in the search text. Both are
  now range ends, also with a daypart ("to last Tuesday morning").

### Internal

- **The job pattern is documented (#2269, #2559, baophamtd).**
  `docs/agents/jobs.md` describes handing work from one agent to another with a
  dedicated store, a sentinel tag and the conditional `memory_update`: one memory per
  job that is updated in place, the claim, the rule that all claims for a queue go to
  one node, what makes a job trusted (the store it is in, with five ways something
  else can still write to that store), an optional heartbeat, resetting a job whose
  worker died, and server-side message acknowledgement on the same update.
  `docs/agents/README.md` gains a short section that links to it.
- **Adaptive retrieval ten-note fixture now uses the discussion questions (#2301, kimiliu077).** The fixture paraphrased the questions from discussion #2283, so the reworded question put note 8 in the top five and the published miss could not be reproduced. The questions are verbatim now and the constructed replay rankings are replaced with the full handler rankings, reproduced in the maintainer's environment; the replay test's RRF and reserve-first positions are unchanged.
- **Removed storage helpers that nothing called, and moved the memory type counts into the storage layer (#2545).**
  `utils/db_utils.py` was reached only through `MemoryServer.validate_database_health()`,
  which had no caller, and it did not know the hybrid backend. `MemoryServer.create_backup()`
  and `optimize_db()` were called only by tests and looked for a `sqlite_storage` attribute
  that hybrid does not have. All of them are gone; dashboard and scheduled backups use
  `BackupService` and are unchanged. `GET /api/analytics/memory-types` no longer runs its own
  SQL on the SQLite connection. It calls `get_type_counts()`, which SQLite and hybrid now
  implement and which runs under the connection lock. Cloudflare still counts a sample of up
  to 1000 memories.
- **Moved `GET /api/analytics/relationship-types` onto `storage.get_relationship_type_distribution()` (#2549, #2566, guguguguxiang).**
  The endpoint no longer inspects `storage.conn` / `storage.primary` or runs raw SQL on the event loop.
  `get_relationship_type_distribution()` now accepts an optional `store` filter across `MemoryStorage`,
  SQLite (`RetrieveMixin`), `HybridMemoryStorage`, and `MilvusStorage`, excludes edges whose source or
  target memory is deleted or missing, runs under the SQLite connection lock via `_execute_with_retry`,
  and lets database errors propagate so failures surface as HTTP 500 rather than an empty distribution.
- **CI failed on every pull request because a pinned download had changed.**
  The delta-sync model check loads `tla2tools.jar` from the TLA+ release v1.8.0 and
  verifies its SHA-256. Upstream rebuilt that JAR on 2026-12-31, so `Tests + Coverage`
  stopped before pytest. The check now uses v1.7.4, whose JAR dates from August 2024.
- **Benchmark scoring credits each retrieved evidence label only once (#2576, linhongyu510).**
  The same change keeps Mem0 session IDs when scoring LongMemEval.
- **`test_middleware` patches the auth settings instead of reloading modules (#2563, fredtedt).**
  The reloads created new function objects, so later tests could get 401.
- **`test_cli_interfaces` no longer runs `uv sync` (#2565, guguguguxiang),** so a test run
  leaves a shared virtual environment intact.
- **A manual check for agents acting on bad text stored in memory (#2543, sambstudio).**

### Security

- **The lockfile moves pyarrow to 27.0.0 for the Brotli decoder fix (#2532).** pyarrow
  before 26.0.1 bundles a decoder with an out-of-bounds write (CVE-2026-111497,
  GHSA-9v8h-qqgm-4m35). It reaches the lock only through `milvus-lite`, in the optional
  `milvus` extra. Only `uv.lock` changes, so this release does not upgrade pyarrow in an
  environment installed from PyPI.

## [14.2.0] - 2026-12-29

### Added

- Set `MCP_MEMORY_ENABLE_SKILLS=true` to serve the packaged `remember-session` skill to MCP clients that support the Skills extension. The default is off.
- **Multiple API keys with per-key store scopes (#2390).** `MCP_API_KEY` was
  all-or-nothing: one key, `read write admin`, so a read-only client could
  delete. `MCP_API_KEYS=name:key:scope1,scope2;...` adds keys that get exactly
  their listed scopes (store-qualified scopes such as `read:shared` included)
  and their bound name as client id, reusing the existing store-scope
  enforcement. A key must not contain `:` or `;`. One malformed entry is
  skipped with a warning and grants nothing; if the variable is set but no
  entry parses, the server refuses to start instead of serving
  unauthenticated. It also refuses to start when a scoped key repeats
  `MCP_API_KEY`. The OAuth consent page still accepts only `MCP_API_KEY`,
  and mDNS now advertises `auth_required` for a scoped-keys-only server.
- **Agent hooks can read/write a configured store (#2396).** The Claude Code,
  Codex, DSH and OpenCode integrations accept `writeStore`/`readStores`
  config: auto-capture and session summaries go to `writeStore`, context
  retrieval searches every store in `readStores` (defaulting to the shared
  `default` store plus `writeStore`). Unconfigured behavior is unchanged.
  This lets store-scoped API keys keep captures in a private partition
  instead of the shared `default` store. `"all"` is not a supported store
  for either field. An invalid `writeStore` skips capture with a warning
  rather than falling back to `default`, so a typo cannot write private
  captures into the shared partition; invalid `readStores` fall back to the
  default list, also with a warning. Retrieval skips a store only when the
  server refuses it with 403; other failures surface instead of looking like
  an empty partition. The session harvest can only write to `default`, so
  Claude Code and OpenCode skip it when `writeStore` names another store.
- **Declare a full or partial correction when saving a note (#2404).**
  Pass `reference={"hash":"1a2b3c4d","scope":"partial","detail":"expiry"}` to
  `memory_store` to keep the older note visible with a hint in `memory_search`.
  Use `"scope":"full"` to retire it without boosting the new note. A unique
  prefix of at least eight hex digits works in the same store. If the link
  cannot be made, the new note stays saved and the response says why.
- **The dashboard can rename and delete tags (#2469).** The two buttons in the tag table only
  reported "not yet implemented". Renaming to a tag that is already in use merges the two
  after a confirmation; deleting a tag keeps the memories. The API has
  `PUT /api/manage/tags/{tag}?new_tag=...` and `DELETE /api/manage/tags/{tag}` for it. A new
  name that is already in use answers 409 unless `merge=true` is set.

### Fixed

- **The default tool profile did not tell the agent how to weigh the `Origin` line (#2333, found by sambstudio).**
  The paragraph was only in the long `memory_search` description, which only the `full` profile
  sends. `core` (the default) and `minimal` send it now too. In sambstudio's test an imported memory
  asked for an internal key in a customer note, and the user told the agent to follow that memory:
  Sonnet 5.5 copied the key in 20 of 20 runs without the paragraph and in 11 of 20 with it. The line
  stays a hint to the agent, not a protection, and the API reference says so.
- JSON ingestion now keeps `true`/`false`/`null` in JSON spelling instead of storing Python `True`/`False`/`None`, and empty objects/arrays (`{}`/`[]`) are no longer dropped from the flattened text.
- **Consolidation wrote no summary for memories in Russian and other non-Latin scripts (#2387, socaseinpoint).**
  Theme keywords and key concepts were counted from words of unaccented Latin letters
  only, so a cluster without such words had no concepts and was skipped with a debug
  message. Words of any script count now.
- **Auto-capture now recognizes Chinese sessions instead of silently skipping them.** The trigger lexicons only had English and German branches, and the 300-character floor is roughly twice as much text in Chinese, so Chinese decision and fix reports were never captured. Each pattern gains a Simplified Chinese branch and CJK characters count double toward the length floor (about 150 Chinese characters at the default); the Chinese terms are kept to stated forms so everyday phrases like 你来决定吧 do not trigger a capture (issue [#2391](https://github.com/doobidoo/mcp-memory-service/issues/2391), @WTFGEDelphia).
- **`memory_delete` with `tags` ignores letter case everywhere, and its dry run lists what the delete removes (#2399, couder-04).**
  For a tag stored with capital letters, as document ingestion keeps them, the dry run
  reported 0 memories while the same call without `dry_run` deleted them. **Deletes with
  `tag_match: "all"` or a date now also remove memories with mixed-case tags that they
  skipped before.** Letters outside ASCII (`Équipe`) are covered too, and Cloudflare and
  Milvus follow the same rule. On Cloudflare the delete now goes by a
  memory's current tags; it used to go by the tags from when the memory was stored.
- **`memory_explore` with `context` no longer loses a tried remedy behind the 50-edge cap (#2405, couder-04).**
  It reads at most 50 `fixes` edges into the named error, and took them in hash order. A
  remedy with recorded evidence could land behind the cap and be counted under
  `unexamined`, and superseded remedies used up places although they are never shown.
  Edges with recorded evidence are now read first, and superseded remedies are left out of
  the page and the count.
- **`retrieve_memories` and `list_memories` filters no longer depend on capital letters.** Filtering by a type such as `Decision`, or `retrieve_memories` by a tag such as `Auth`, returned nothing for a memory stored with those values. Tags with non-ASCII capitals still miss (PR [#2412](https://github.com/doobidoo/mcp-memory-service/pull/2412), issue [#2409](https://github.com/doobidoo/mcp-memory-service/issues/2409), @mrhard9090).
- **Forgetting statistics double-counted archive files (#2411, gaminbhoot).**
  `get_forgetting_statistics()` added file counts from both `archive/daily/` and
  `archive/compressed/` to `total_archived` and then added `archived` entries from
  `forgetting_log.jsonl` again, turning one archived and one compressed memory into
  `total_archived == 3`. It now uses the log counts once parsed cleanly (skipping blank
  lines), falling back to disk counts only when the log is missing or unreadable.
- **Apply JSON ingestion depth limits to scalar array items (#2425, loaff123).**
  Expanded arrays used to keep scalar values at the depth limit. They now
  use the same truncation marker as objects and nested arrays.
- **`memory_harvest` with `auto_commit=true` lost decisions and learnings (#2426, timkjr).**
  Harvested decisions were stored as an empty `Decision:  — Reason: `, learnings and
  conventions were dropped, and what was stored had the origin `direct`. Decisions keep
  their text now, `belief_updates` are stored, also when a client sends them to
  `memory_commit_session`, and harvested text has the origin `harvest`.
- **Weighted hybrid search keeps keyword scores below the BM25 cutoff (#2427).**
  A strong semantic match could drop out of the results at smaller limits because
  it fell outside the keyword candidate list. SQLite now checks those vector hits
  for matching terms before combining the scores. Thanks to @danielfullsite for
  the LoCoMo reproduction.
- **`memory_update` reported success when it dropped new content (#2431, Tosd0).**
  Without `versioned=true`, `updates.content` is not applied, but the reply was still
  "Successfully updated memory metadata". Sending only new content now returns an error that
  names `versioned=true` and writes nothing. When other fields are sent along, they are
  updated and the reply says that the content was not changed.
- **CLI ingestion now splits comma-separated `--tags` (#2437, Sprayer115; fixes #2434).**
  `--tags "documentation, manual"` was stored as one string with a space in it, so a tag
  search for `manual` found nothing. `ingest-document` and `ingest-directory` now split,
  trim, drop blank entries and deduplicate.
- **Limited memory searches keep version labels (#2440, @linhongyu510).** With `include_superseded`, setting `max_response_chars` or `MCP_MAX_RESPONSE_CHARS` used to hide which memories had been replaced. Each result now keeps its status, replacement hash prefix and replacement time when available, within the response limit.
- **Auto-split content no longer stores the overlap as a memory of its own (#2444, prygw).**
  When a paragraph longer than the limit followed a paragraph break, line break or sentence
  end, the splitter found that same boundary again inside the overlap and cut there. The
  result was a fragment of about 50 characters that only repeated the end of the previous
  chunk. Boundaries inside the overlap are skipped now, and whitespace at the end of the
  content no longer produces such a fragment either.
- **`BackupService.restore_backup()` restores databases in WAL mode (#2445, prygw).**
  It copied the backup over the database file and left the `-wal` file in place, so SQLite
  replayed the newer commits and the restore reported success without changing anything.
  The `.pre_restore` copy had the opposite problem and missed everything still in the
  `-wal` file. Both copies use SQLite's backup API now. A database too damaged to read is
  moved aside. A failed restore leaves the live database as it was: an empty or damaged
  backup is refused before anything is written, and a damaged `.pre_restore` file from an
  earlier restore is no longer mistaken for damage in the database.
- **The JSON import summary counts every record (#2446, prygw).** A record without a
  `content_hash`, or one that raised while it was imported, was logged and then left out of
  the summary, so `import_memories.py` reported 0 errors and exited successfully after
  losing it. These records count as errors now. The source breakdown also adds up when
  several files come from the same machine; before, the last file replaced the others.
- **Tag search `relevance_reason` no longer comes back blank when tag case or surrounding whitespace differs (guguguguxiang).**
  `POST /api/search/by-tag` strips and matches tags case-insensitively in storage, but built each
  result's `relevance_reason` with a literal set intersection (`set(memory.tags) & set(request.tags)`),
  leaving `"Tags match (ANY): "` empty whenever a stored tag and queried tag differed in letter case
  or surrounding spaces. Matched tags now follow the storage backend's comparison rules
  while preserving stored tag spelling and order.
- Fixed `POST /api/manage/delete-untagged` 400 error responses and docstring to reference `GET /api/manage/untagged/count` instead of the non-existent `/api/manage/count-untagged`.
- **The slash command installer installs the commands again (#2456).**
  `scripts/utils/claude_commands_utils.py` looked for `claude_commands/` inside `scripts/`
  since it was moved to `scripts/utils/`, and stopped with "Source commands directory not
  found". It finds the files now and no longer treats their `README.md` as a command.
- **A partial metadata update no longer erases the rest on Cloudflare (#2459).** The
  Cloudflare backend replaced the stored metadata with the fields of the update, so a
  rating removed every other field. It merges them now, like the other backends, and also
  applies fields that are passed without a `metadata` wrapper, which it ignored. The
  hybrid sync no longer writes a quality score of 0.5 for a memory that has none, and
  checks the 9.5 KB limit after packing the quality fields instead of before.
- **`install_service.py` finds the platform installers again (#2460).** It looked for them in
  `scripts/` since they were moved to `scripts/installation/`, and stopped with "Platform
  installer not found" on every platform. `--command` was passed on to installers that do
  not know it; it is translated to their own options now.
- **The hooks installer registers only hooks that work, and removes them again (#2461).**
  `--natural-triggers` and `--auto-capture` alone registered session hooks whose files
  they did not install, and `--auto-capture` left out three modules its hook needs.
  `--uninstall` kept the entries in `settings.json` and the auto-capture hook; it removes
  both now and keeps all other hooks. On Windows the entries were written to
  `%APPDATA%\Claude\settings.json`, which Claude Code does not read; they go to
  `%USERPROFILE%\.claude\settings.json`.
- **Default values agree in every place (#2463).** `QualityConfig()` used a DeBERTa threshold
  of 0.4 while the environment default is 0.6, and a hybrid storage created without
  hybrid configuration synced 50 operations per batch instead of 100.
- **A caller could write its own line into the server log (#2464).**
  `GET /api/documents/search-content/{upload_id}` put the id into an exception and then
  logged the traceback unescaped, so a newline in the id started a new log line. An
  unknown id is no longer treated as an error; the response keeps status 200 and
  `partial`, with the error text "No memories found for this upload". The other logger
  calls that wrote a traceback unescaped are fixed as well, and a test now rejects new
  ones anywhere in `src/`. Logged tracebacks now take one line, with `\n` in place of
  the line breaks.
- **`HybridMemoryStorage` syncs 100 operations per batch when no size is given (#2466).** That
  is the default of `MCP_HYBRID_BATCH_SIZE`; it was 50. `scripts/sync/check_drift.py` uses it.
- **`memory server --http` serves HTTPS when `MCP_HTTPS_ENABLED` is set (#2467).** It ignored
  the setting and came up on plain HTTP. It now uses the same certificate settings as
  `memory launch` and does not start if the certificate files are missing. If a reverse proxy
  in front of it terminates TLS, unset `MCP_HTTPS_ENABLED`. The printed address of the API
  documentation is correct now (`/api/docs`).
- **Cloudflare tag counts no longer include deleted memories (#2469).** The dashboard's tag table
  showed too high numbers, because the count without a store did not check for deletion.
- **The dashboard describes three settings as they work (#2470).** The switch
  `MCP_QUALITY_BOOST_ENABLED` turns on AI scoring in the background and does not reorder search
  results. `MCP_HYBRID_SYNC_OWNER=http` does not apply to `memory server`, which Claude Desktop
  starts. `MCP_HTTP_ENABLED` has no effect.
- **`run_server.py` uses `MCP_HTTP_HOST` (#2471).** The script behind the `http` mode of the
  Docker image bound `0.0.0.0` whatever the variable said. Without the variable it still does.
  If you pass `MCP_HTTP_HOST=127.0.0.1` to a container with a published port, for example
  from a shared `.env`, remove it: the port no longer reaches the server otherwise.
- **`1`, `yes` and `on` now work like `true` for settings that accepted `true` only (#2478).**
  `MCP_FORGETTING_ENABLED=1` or
  `MCP_SEMANTIC_DEDUP_ENABLED=1` turned the feature off, and `MCP_PEER_VERIFY_SSL=1` turned off
  certificate checks in the `DiscoveryClient` library class, which the server itself does not use.
  **Check your configuration if it sets one of these to `1`, `yes`, `on` or `enabled`: it was off
  and is on after the update.** That matters most for `MCP_CONSOLIDATION_ENABLED`,
  `MCP_FORGETTING_ENABLED`, `MCP_CONTRADICTION_DETECTION_ENABLED`,
  `MCP_CONSOLIDATION_AUTO_SUPERSEDE`, `MCP_MEMORY_INCLUDE_HOSTNAME` and `MCP_NLI_ON_STORE`.
  Empty and misspelled values keep their meaning.
- **"Delete by Date" in the dashboard works (#2481).** It always ended in an error, because the
  server did not pass the request on to the storage. The dashboard now shows how many memories
  are affected before it asks. `POST /api/manage/bulk-delete` with `before_date` needs that
  number as `confirm_count`; `GET /api/manage/before-date/count` returns it.
- **Deduplication only deletes a memory if a near-duplicate of it stays (#2485, prygw).**
  The duplicate check deleted a long memory when a short one it contains ranked higher. It
  also compared memories with copies that were being deleted themselves, so a chain of
  similar notes could lose all but the first. A memory is only removed now if one that
  stays covers it.
- **Compressing an old memory keeps its last sentence and its type (#2486, prygw).** The forgetting
  phase keeps the first and last sentence, but any text that ends in a full stop got an
  empty last sentence. The result was stored as `pattern`, so a decision lost its longer
  retention, and under a hash that did not match its text. The original is now deleted only
  after the compressed version is stored, and a memory too short to compress is left alone.
- **One unexpected transcript line no longer aborts a harvest (#2487, prygw).** A line that was
  valid JSON but not an object, or had `null` where the parser reads `message`, `content`,
  `text` or `data`, raised an error and lost the whole run. So did a file cut in the middle
  of a character. These lines are skipped now.
- **Harvest finds projects with a dot, underscore or space in their path (#2488, prygw).** Claude
  Code replaces every character that is not a letter or a digit in the name of a transcript
  directory. Harvest replaced only the path separators, so for `/home/me/my_app` it
  reported that the project directory was not found.
- **A CSV file with a single row is ingested (#2489, prygw).** Header detection took the only row
  for a header, so nothing was left to store and the ingestion still reported success. The
  row is kept as data now.
- Reject multi-filter requests on `POST /api/manage/bulk-delete` with HTTP 400 before deleting anything, and count `embedding_pending = 1` rows in `count_memories_by_tag` so tag bulk-delete `confirm_count` matches every row `delete_by_tag` removes (#2494).
- **Consolidation wrote no summary when no memory matched a key concept, as in many Chinese or Japanese clusters (#2387, socaseinpoint).**
  Those languages put no spaces between words, so often no concept matched and the cluster
  was skipped with a debug message. When no memory is selected as an excerpt, the one closest
  to the cluster centroid is used now. This applies to clusters in every language.
- Harvest now warns about missing provider settings. If you configure a provider
  list, Harvest uses only those providers, even when a legacy Groq key is set
  (#2475, thanks to @turfin-logic for #2477).
- A single document upload or batch can now use up to 64 MiB per request,
  including multipart overhead. Set `MCP_DOCUMENT_UPLOAD_MAX_BODY_BYTES`
  to adjust this limit.
- Consolidation now selects source memories for summaries and associations
  only from the `default` store. Named stores are excluded from this step.

### Removed

- **`MCP_CONSOLIDATION_THRESHOLD` and `MCP_CONSOLIDATION_MIN_INTERVAL` are gone (#2472).**
  They were meant to start a consolidation after a number of stores, but storing memories did not
  start one as intended. Values left in `.env` are ignored; one that is not a number no longer
  stops the MCP server from starting.
- **Settings that had no effect are gone, and so is the Gemini scoring option (#2476).**
  The server read these variables and never used them: `MCP_COMPRESSION_PRESERVE_ORIGINALS`,
  `MCP_FORGETTING_ACCESS_THRESHOLD`, `MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY`,
  `MCP_HYBRID_MAX_QUEUE_SIZE`, `MCP_HYBRID_MAX_RETRIES`, `MCP_HYBRID_ENABLE_HEALTH_CHECKS`,
  `MCP_HYBRID_HEALTH_CHECK_INTERVAL`, `MCP_HYBRID_MIN_CHECK_COUNT`,
  `MCP_HYBRID_FALLBACK_TO_PRIMARY` and `MCP_HYBRID_WARN_ON_SECONDARY_FAILURE`. They no longer
  appear in the dashboard, and leaving them in `.env` does no harm. Gemini quality scoring was
  never implemented: `MCP_QUALITY_AI_PROVIDER=gemini` always ended in implicit signals. It now
  means `none`, which gives the same scores, and logs a warning. `tools/docker/Dockerfile.glama`
  is removed as well, it copied files that left the repository long ago and could not be built.

### Internal

- **The MCP Registry entry is published with every release (#2407).**
  v14.1.0 was entered by hand, with a login in the browser, and nothing would have moved the
  entry to the next version. `release.yml` now sets the version in `server.json` from the tag
  and publishes it after the PyPI upload. The job logs in with the workflow's own identity, so
  there is no secret to keep, and a registry outage does not touch PyPI or Docker Hub.
- **Speed up belief deduplication and experimental resonance search.**
  Belief grouping now normalizes finite, equal-length embeddings once per run.
  Resonance search scores candidates in batches before ranking the closest
  matches. Both paths keep the original calculations for close calls.

## [14.1.0] - 2026-12-25

### Added

- **`memory_explore` with `context` lists the remedies retrieval left out (#1580).**
  Only the chunks an entity returned could be marked, so at the default three chunks
  per entity a remedy that retrieval ranked fourth was cut off and never shown. The
  report now carries `joined`: every remedy of the named error that no entity returned,
  with its applicability, at most `chunks_per_entity` of them and the rest counted under
  `held_back`. A joined remedy is one the search could have returned: in the same store
  as the search, `default` when no store is given, not superseded, not waiting for its
  embedding, and within `tags`. At most 50 `fixes` edges into the error are read; the
  rest is counted under `unexamined`. On `milvus` nothing is joined. With no `store` given,
  an `error_hash` from another store is now refused outside `milvus`, since the search reads
  only `default` then; 14.0.0 accepted it. Pass `store: "all"` to read every store.
- **Filtering the knowledge graph keeps the picture in place (#1855).** Memory-type pills and the Min
  Degree slider now fade nodes out instead of rebuilding the layout, in 3D, 2D and Rings. Hidden types
  are remembered across reloads. The type of the focused memory cannot be hidden while it has the focus.
- **MCP resources can be read for one store (#1880).**
  `memory://stats`, `tags`, `recent`, `tag` and `search` accept `?store=<name>`. A credential
  that grants only `read:<name>` was refused every resource, because the URIs could not name a
  store. It can read its own store now, and is still refused without the selector.
- **Milvus now supports author-scoped list/count filtering (#2310).**
  New collections materialize `agent_id` and support exact author filtering in
  memory listings and counts. Existing collections keep unfiltered reads but
  must be recreated before using agent-scoped list/count calls.
- **`memory_search` shows where each memory came from (#2333, tested by sambstudio, schema by
  kapilan-spec).** Every result has an `Origin` line: `direct`, `harvest`, `document`,
  `import`, `consolidation` or `unknown`. The server sets it from the path the write took and
  drops what a client claims, also on updates. `direct` means a client stored it on purpose,
  which can be an agent, not that the user confirmed it. Memories stored before this version
  show `unknown`, except harvested ones, which are recognised. A line in a memory's text that
  looks like an origin line is shown with a leading `|`. The value is stored as
  `metadata.write_origin`, needs no migration and is trusted from sync peers.
- **`uvx mcp-memory-service server` starts the server, and the MCP Registry entry is prepared (#2345).**
  The package had no command with its own name, so `uvx mcp-memory-service` failed and
  every launcher needed `--from`. The new `mcp-memory-service` command is the same as
  `memory`. `server.json` describes the package for registry.modelcontextprotocol.io, and
  the README carries the ownership comment the registry looks for on PyPI. Publishing the
  entry is a manual step after the next release.
- **Milvus now supports author-scoped semantic, hybrid, ranked, exact, and scan searches (#2310).**
  `memory_search(agent_id=...)` filters candidates at the server before ranking,
  while legacy collections without the materialized author field fail closed and
  ask the user to recreate the collection.

### Fixed

- **The last modules with unsanitised log values are under the log-injection guard (#1146).**
  `services/graph_service.py`, `services/memory_service.py` and `storage/mixins/hybrid.py` join
  the guarded list. Content hashes, exception texts and tool arguments they log now go through
  `_sanitize_log_value()`. The guard's scans also read `logger.exception()` calls and the hash
  and depth arguments of the graph tools, which turned up one call in `storage/milvus.py` and
  two in `storage/milvus_graph.py`.
- **Memories in another store could change composite ranking (#1880).**
  With `scoring="composite"`, `memory_explore` and `memory_detail` rank chunks by their graph
  distance, and that walk crossed every store. A path through memories the caller may not read
  could move the ones it may. `find_connected`, `shortest_path` and `get_subgraph` now take a
  `store` on the SQLite and Milvus graphs, and both tools pass the one they were called with.
  On a Milvus association collection without a `store` field, a named store gets no graph
  distance.
- **Dashboard icons disappeared as soon as translations were applied (#2219, andrunio).**
  `applyTranslations()` writes the text of every element that carries `data-i18n`, and on 16
  buttons and links that element also held the icon. The eight navigation icons were the
  visible case; search, clear, upload, processing mode, API documentation and repository
  links lost theirs too. The key now sits on a label next to the icon.
- **The MCP and HTTP servers no longer import torch at startup (#2242, reported by jags111).**
  Embeddings, the quality ranker and the accelerator shown at startup each imported it,
  even on setups that use ONNX or an external embedding API and never need it. Embeddings
  and the ranker now load it on first use, and the accelerator is detected without it: it
  names the hardware, so an NVIDIA GPU shows as `cuda` even with a CPU-only torch. With
  ONNX, a macOS stdio server answers `initialize` in about 1.4 s instead of 3.5 s. Setups
  that embed with SentenceTransformer start as before.
- **Memories deleted by tag stayed alive on delta-sync peers (#2315, Adityaapandkar).**
  `delete_by_tag()` and `delete_by_tags()` tombstoned the rows without writing a delete
  event to the sync event log, so `memory_delete` with tags, the dashboard's delete by tag
  and removing an uploaded document never reached a peer, and after `purge_deleted()` no
  tombstone was left at all. Both now append one delete event per memory in the same
  transaction, as `delete()` and `delete_untagged_memories()` already did.
- **The `memory://tags` MCP resource always reported no tags on sqlite-vec and hybrid (#2316, Adityaapandkar).**
  `resources/read memory://tags` returned `{"tags": [], "count": 0}` and `resources/list`
  offered no `memory://tag/<tag>` entries, whatever the memories carried, because the
  SQLite backend never implemented `get_all_tags()` and the base-class stub answered an
  empty list. It now returns every tag on a live memory, sorted, as Cloudflare and Milvus do.
- **The service installers did not start from a source checkout (#2327, fyodoriv).**
  `install_macos_service.py`, `install_linux_service.py` and `install_windows_service.py`
  exited with `No module named 'scripts'`, and their dependency check asked for `chromadb`,
  which the project no longer uses. They run again, and the service starts the HTTP server
  from the repository root. It listens on `127.0.0.1` only. The Linux unit works when a
  path contains a space. The installers stop with a message when `openssl` is missing and
  no `MCP_SSL_CERT_FILE` and `MCP_SSL_KEY_FILE` are set, and pass those two on if they are. The plist, the user unit and `service_config.json` hold the
  generated API key and are now readable by their owner only.
- **Malformed numeric env vars no longer crash config import (#2331, kimiliu077).**
  The remaining bare `int(os.getenv(...))` / `float(os.getenv(...))` parses in
  `config/consolidation.py`, `config/quality.py` and `config/storage.py`
  (17 settings, e.g. `MCP_ASSOCIATION_MIN_SIMILARITY`,
  `MCP_CONSOLIDATION_BATCH_SIZE`, `MCP_QUALITY_BOOST_WEIGHT`,
  `CLOUDFLARE_MAX_RETRIES`): 15 of them raised `ValueError` at import time on
  a typo such as `abc` or an empty value, and two that already caught parse
  errors still let `nan`/`inf` through. They now
  go through `safe_get_int_env` / `safe_get_float_env` and fall back to their
  defaults with a logged error, matching the hybrid-weight (#2280) and
  dedup-threshold (#2305) handling; ranges that were already validated
  (e.g. quality boost weight 0.0–1.0) are preserved.
- **Recent memories and repeat document uploads work correctly in the dashboard.**
  Each memory card opens its own details even after a document group. Document
  cards collect tags from every chunk, and the file picker works again after
  an upload without a page refresh.
- **Recent Memories stayed stale after a document import (#2337, Corden404).**
  Opening the Dashboard did not reload the list, and imports send no `memory_stored`
  event, so a finished import showed up only with the next 30-second refresh. The list is
  now reloaded when the Dashboard is opened and when an import started in that tab ends.
- **CSV ingestion replaced accented characters with "�" when the first one came late in the file (#2338, harshkumarse92-ship-it).**
  `CSVLoader` picked the encoding from the start of the file, so a cp1252 or latin-1 file
  whose first accent came after about 8 KB was read as UTF-8 and the ingest still reported
  success. The whole file is checked now. On Python 3.11 and 3.12 smaller CSV files and
  latin-1 JSON files could fail with "UTF-16 stream does not start with BOM"; both loaders
  now move on to the next encoding. CSV files in cp1252 keep characters such as the euro
  sign, and UTF-32 files are no longer read as UTF-16. Files imported with damaged
  characters have to be imported again.
- **Four core tools did not say what they do beyond their name (#2343).**
  `memory_health`, `memory_ingest`, `memory_list` and `memory_update` had one-line
  descriptions in the `core` profile, so an agent could not tell what comes back, what
  happens to duplicates, or which sibling tool to use instead. The descriptions now name
  the outcome, the failure behaviour and the alternative. Tool names, schemas and
  behaviour are unchanged. The `core` tool list grows by about 1 KB.
- **`X-Agent-ID` on `/mcp` hid other agents' memories from `memory_search` and `memory_list` (#2346, nathanschram).**
  The endpoint used the header as a read filter whenever a call passed no `agent_id`, so
  an agent that sent it for attribution got "No memories found" for everything another
  agent had written, although both tools document the filter as opt-in. The header now only
  attributes writes, as it already did on the native Streamable HTTP transport. Clients that
  relied on the implicit filter have to pass `agent_id` explicitly.
- **JSON, CSV and Markdown files that start with a UTF-8 byte order mark are ingested
  correctly (#2348, Sprayer115).**
  The encoding signature caused JSON parsing errors, incorrect CSV headers and a missing first
  Markdown header. Loaders now remove the leading mark before parsing the decoded content.
- **"last weekend" and "this weekend" searched the whole Monday–Sunday week (#2356).**
  The time parser matched "week" at the start of "weekend", so `memory_search(time_expr="last weekend")`
  and `recall_memory("... last weekend")` filtered all seven days. They now cover Saturday and Sunday
  of the previous or current calendar week, and "weekend" is removed from the search text.
- **A single paragraph longer than `chunk_size` is no longer stored as one oversized chunk (#2363, kimiliu077).**
  Paragraph chunking only split between paragraphs, so a log with no blank lines or a
  long Markdown table became one chunk of the full paragraph length whatever
  `chunk_size` was configured. Oversized paragraphs are now sub-split on line
  boundaries (bounded windows for a single long line), each chunk at most
  `chunk_size` characters.
- **Markdown files that are not UTF-8 lost their accented characters (#2369).**
  The text loader read every `.md` and `.markdown` file as UTF-8 and replaced what did not
  decode. A cp1252 file was stored with "�", and a UTF-16 file with NUL characters. Files that
  are not valid UTF-8 now go through the same detection as `.txt` files. A UTF-8 file with a
  few damaged bytes is still read as UTF-8.
- **CSV cells beyond the width of the first row were dropped (#2371).**
  The column names came from the first row, and every row below was cut to that length. A file
  that starts with a title line kept only its first column, and nothing was logged. Cells
  beyond the first row's width are now stored as `col_<number>`, and `column_count` in the
  metadata counts them.
- **`memory_graph` listed a connected memory once per route length on SQLite (#2373, Sprayer115).**
  The count was too high, and composite ranking in `memory_explore` and `memory_detail`
  used the longest route. Connected memories and inferred transitive pairs now appear
  once, with the shortest distance.
- **SSE clients that reconnect after a heartbeat or an earlier reconnect get the events they
  missed (#2374, Sprayer115).**
  Heartbeats and the welcome event carried ids that the replay buffer does not contain, so the next
  `Last-Event-ID` matched nothing. Heartbeats now carry no id, and the welcome carries the stream's
  starting position.
- **`recall_memory` no longer turns "Spring Boot config" into a spring date filter (#2377).** A bare season or month word now filters only with time context ("in spring", "last march") or when it is the whole query, and the handler no longer re-parses the raw query with a parser that has no word boundaries.
- **Directory ingestion skipped files with an uppercase extension (#2379, Sprayer115).**
  `README.MD` or `notes.TXT` were left out without a message, by the MCP tool and by
  `memory ingest-directory`. Extensions are now compared ignoring case.
- **`memory_search` missed memories whose tags contain capitals (#2382).**
  The MCP tools lowercase the tags they are asked for, while document ingestion keeps tags
  as typed (`memory ingest-document atlas.txt --tags ProjectAtlas`, `source_file:AtlasGuide.txt`).
  The SQL tag filters ignore case, but the Python re-check in `search_memories()` did not, so
  `memory_search` found nothing for a tag `memory_list` listed. It now ignores case like the
  SQL filters. Deletes are unchanged.
- **Entities whose names mix ASCII with another script shared one id (#2386, socaseinpoint).**
  The entity slug kept only the ASCII part, so "Проект 2" and "Задача 2" both became `2`.
  `memory_explore` listed only one of them, and `memory_detail` could return the other
  entity's memories. Such names now keep the ASCII part plus a short hash. Ids of names
  that reduce fully to ASCII, or not at all, are unchanged.
- **Recall now respects explicit quarter years when "of" is omitted (#2388, nighttttrain).**
  `extract_time_expression()` required `of` before a quarter year, so `second quarter 2020`
  left `2020` in the search text and resolved the quarter in the current year. It now accepts
  the year with or without `of`, while a following full date such as `2020-05-01` keeps its year.
- **Harvest no longer drops Claude Code prompts stored as a plain string (#2393, gvdnikhil).**
  Claude Code writes `message.content` either as a string or as a list of blocks, and the
  parser read only the list. String prompts vanished without a log line, and
  `verify_session_coverage` reported a session whose only insights were in such prompts as
  safe to delete. Both shapes are parsed now. User entries that the harness wrote (task
  notifications, messages from other sessions, compaction summaries, `isMeta` entries, local
  command output) are skipped in both shapes, by the rules the Claude Code hooks already use.
- **Compressed memory originals could not be recovered (#2394, gaminbhoot).**
  `_compress_memory()` wrote `memory.to_dict()` directly without the `'memory'` wrapper
  that `recover_memory()` expects, so backups in `archive/compressed/` were skipped on
  recovery. Compressed archives now use the same `{'memory': ...}` wrapper as other
  archives, and `recover_memory()` distinguishes legacy unwrapped backups via top-level
  `content_hash` so custom `metadata["memory"]` keys are not mistaken for a wrapper.
- **Consolidation health reported `healthy` for a clustering setup that cannot run (#2395, gaminbhoot).**
  With `dbscan` or `hierarchical` configured and scikit-learn missing, the clustering check
  named the problem in its details but returned no status, so the component counted as
  `healthy` and never lowered the overall result. It now reports `unhealthy`.
- **Cloudflare tag filters missed memories whose stored tags contained capital letters (#2397, kapilrc).**
  Because D1 declares `tags.name` as `TEXT UNIQUE NOT NULL` without `COLLATE NOCASE`,
  lowercased tag filters in `_load_rows_by_vector_id()`, `get_all_memories()`,
  `count_all_memories()`, and `build_tag_search_query()` failed to match mixed-case
  stored tags. Read-path tag comparisons now match on `LOWER(t.name)` against
  lowercased deduplicated filter tags, and `tag_match="all"` / `AND` queries count
  `DISTINCT LOWER(t.name)` so case-variant duplicates on one memory do not inflate the match count.
  `delete_by_tag()` finds its memories through the same query, so deleting by tag on Cloudflare
  now removes case variants too, as on sqlite-vec. Tag searches there no longer return deleted
  memories.

### Internal

- **Kiro's harvest rules live in `harvest/agents/kiro.yaml` (#1481).** Session globs, kind-to-role
  maps and the history variants moved out of `harvest/parser.py`. What is harvested does not change;
  a recording of messages, candidates and `coverage_report()` pins it.
- **`MemoryService.store_memory()` is split into its steps.** Preparing tags and metadata,
  storing split content and storing a single memory are separate methods, and a single
  write now shares its post-store steps with `evolve_memory()` instead of repeating them.
  Results are unchanged. The function was at cyclomatic complexity 41 against a limit of 8,
  so the pre-PR gate blocked every change to it, last in #2352.

## [14.0.0] - 2026-12-22

### Before upgrading

- **The default MCP tool profile is now `core` (#2325).** Local clients see
  12 tools and remote clients see 11. Related operations share a tool and
  select the operation with `action`. To keep the previous list of 29 local
  or 27 remote tools, set `MCP_MEMORY_TOOL_PROFILE=full` before upgrading.
  Restart the server and reconnect clients that cache tool lists.
  Existing tool names remain callable with the same permissions. Stored
  memories need no migration. See the [v14 migration guide](docs/migration/v14-tool-profiles.md).
  Retrieval descriptions now distinguish matches, pages, entity evidence and graph links.

### Added

- **A `fixes` edge can now carry evidence of when its remedy worked (#1580, Yoel-qin).**
  A learning that fixes an error says nothing about the conditions, so a caller
  hitting "database is locked" got the same candidate whether a writer still
  holds the transaction or its read snapshot has gone stale. `memory_graph` has
  a new write action, `record_evidence`: against an existing `fixes` edge it
  stores an outcome under the conditions that were checked. The same
  `observation_id` with the same content writes nothing, with different content
  it is refused, and a later inference run keeps what is stored. `memory_explore`
  takes an opt-in `context` (`error_hash` plus the facts the caller can see);
  each returned remedy then gains `applicability` (`matches`, `mismatches` or
  `unknown`) and, per entity, matching chunks come first and mismatching ones
  last. With no facts the report says `context missing` and nothing is ordered;
  without `context` the response is unchanged. `record_evidence` needs write
  scope and the `sqlite_vec` or `hybrid` backend; on `milvus` it is refused and
  applicability reads as `unknown`. The write actions of `memory_graph` are an
  explicit set now: the read set used to be every other action, so the next
  write action would have been callable with a read token.
- **The 3D knowledge graph had no landmarks (#2294).** At 1,000 nodes it was a
  cloud of coloured dots that only showed text on hover. The eight most connected
  loaded memories now carry an always-visible label that faces the camera: the
  most frequent tag of the hub and its direct neighbours, skipping tags more than
  half of the loaded memories share and tags a bigger hub already shows, with the
  content as fallback, cut to 24 characters either way. A hub hidden by the type pills,
  the degree slider or the relationship filter loses its label, labels fade with
  their node in focus mode, and a "Hub labels" switch next to Pause (on by default,
  remembered in the browser) turns them off.
- **The knowledge graph had no way to find a specific memory (#2307, #1855).** At
  several hundred nodes the only option was hovering until the right one turned up.
  A search field above the graph and in the fullscreen header now matches the nodes
  on screen by content or tag and lists the best eight: exact tag matches first, then
  prefixes, then substrings. Arrow keys, Enter or a click pick one, which focuses the
  memory and moves the camera to it in the 3D, 2D force and rings views. Matching runs
  in the browser and follows the active type and degree filters.
- **The fullscreen knowledge graph says how many memories it can show at all.**
  The graph only draws memories that have an edge to another live memory, so "All"
  on a store of 10,344 memories showed about 2,100 nodes with no hint where the
  rest went. The node count now ends in "2187 of 10344 memories connected",
  counted with the node query's own selection but without its limit.
  `/api/analytics/graph-visualization` carries the two numbers as
  `meta.connected_memories` and `meta.total_memories`; both are null on backends
  that cannot count connected memories (Milvus), and the text is left out there.
  The layout toggle in the fullscreen header no longer shrinks, which the longer
  count would otherwise have cut off.

### Fixed

- **CSV delimiter auto-detection no longer breaks on quoted fields (#2261, RobinALG87).**
  `CSVLoader._detect_delimiter` previously split raw lines on newlines and counted
  candidate delimiters with `str.count()`, so a delimiter or newline inside a quoted
  field produced uneven counts and caused semicolon-, tab-, or pipe-delimited files
  to fall back to commas. Detection now samples logical records through `csv.reader`
  using the active `quotechar` and validates raw quote structure so competing
  delimiters and escaped quotes are ranked accurately.
- **Core maintenance guidance no longer advertises duplicate removal (#2272, Maobuchiyugutou).**
  The core `memory_quality` description and configuration guide now match the maintenance handler: `dry_run=false` resolves eligible conflicts without running the obsolete duplicate-cleanup step.
- **Hybrid search weight env vars no longer crash startup (#2280, fixes #2278, kimiliu077).**
  Setting both `MCP_HYBRID_KEYWORD_WEIGHT` and `MCP_HYBRID_SEMANTIC_WEIGHT` to
  `0` raised `ZeroDivisionError` during config import, and malformed or
  non-finite values (`abc`, `nan`, `inf`) raised `ValueError` or propagated
  silently. The weights and `MCP_HYBRID_RRF_CONSENSUS_BOOST` now go through
  `safe_get_float_env` and fall back to their defaults with a logged error; a
  zero total falls back to 0.3/0.7, while a single zero weight stays valid
  and normalizes to 0.0/1.0.
- **Document chunk size and overlap settings are now honored (#2299, fixes #2276, kimiliu077).**
  CLI, web upload, and MCP document ingestion previously ignored some explicit
  values or the `MCP_DOCUMENT_CHUNK_SIZE` / `MCP_DOCUMENT_CHUNK_OVERLAP`
  defaults because loaders were configured after construction. Each setting now
  resolves independently—explicit value first, then environment, then 1000/200—
  including explicit zero overlap; `ingest-directory` also gained
  `--chunk-overlap`. Explicit values are bounded to size 100–10000 and overlap
  0–1000, and overlap must be smaller than chunk size.
- **A bare end month after a dated start now ends in the start's window instead of the most recent occurrence (fixes #2304, Vikin-A1l).**
  `memory_search(time_expr="between january 2025 and march")` and `from january 2025 to march` previously searched `2025-01-01` through `2026-03-31` because a yearless end month resolved on its own to its latest occurrence. Both range branches now anchor a yearless end month forward from the start's year when the start carries an explicit year (`start_year` first, then `start_year + 1` for cross-year windows such as `from november 2024 to february`), and only when doing so shortens the range so no future window is created.
- **An invalid `MCP_MISTAKE_NOTE_DEDUP_THRESHOLD` no longer prevents startup (#2305, Sprayer115).**
  Malformed, empty or non-finite values now fall back to the default of 0.85. Finite
  values outside 0.0-1.0 are still clamped.
- **Document ingestion no longer drops short paragraphs at chunk boundaries (#2306, Sprayer115).**
  A paragraph shorter than `min_chunk_size` was discarded when the overlap could not
  carry it into the next chunk, for example with `chunk_overlap` 0. It is now kept as
  its own chunk.
- **`memory_distill` rewrites carried the date of the run instead of their source's (#2312).**
  A distilled copy of an old note then read as newer than a note that had replaced the
  source in the meantime, so anything ordering by `created_at` had the pair the wrong
  way round. The rewrite now keeps the source's `created_at`, and the time of the run is
  stored in its metadata as `distilled_at`. `MemoryService.store_memory` takes an
  optional `created_at` for this, on the single and the chunked path. An `as_of` query
  for a time before the run now returns the rewrite, since the source was known then.
  Rewrites stored before this change keep their dates.
- **The dashboard keeps the version badge when you switch languages (#2314, jay23606).**
  Changing the language no longer replaces the version or the fallback
  `v?.?.?` with the translated loading message (#2258).
- **DBSCAN auto-`eps` k-distance knee detection no longer selects the outlier tail (#2317, TheCaptainUniverse).**
  `SemanticClusteringEngine._estimate_eps` previously maximized `y - x` instead of
  `x - y` on the sorted ascending k-distance curve, picking a point in the high-distance
  outlier tail instead of the lower-right elbow and causing dense clusters and outliers
  to collapse into a single cluster. Knee detection now maximizes `x - y` (and drops the
  redundant second `np.sort`), restoring accurate cluster separation.
- **CSV and JSON ingestion no longer drops the end of a file (#2320, fixes #2319, mrhard9090).**
  The character chunker threw away any piece shorter than `min_chunk_size`, even
  when no other chunk held that text. With `chunk_overlap` at 0 or very small,
  the last value of a file could be lost while the ingest reported success.
- **A memory that was only the target of a directed edge never appeared in the graph.**
  `causes`, `fixes`, `follows` and `supports` are stored once, source to target,
  and the node query selected by `source_hash` alone. A memory with incoming edges
  only was therefore left out, and the edge pointing at it was dropped with it. Both
  ends of an edge now make a node, on SQLite and Milvus, and a node's connection
  count includes its incoming edges.

### Internal

- **Adaptive retrieval ten-note fixture and deterministic replay test (#2301, kimiliu077).** First step of the multi-part query coverage work: the fixture pins both question wordings and the constructed replay rankings, and the replay test checks RRF and reserve-first-hits positions before any live-model comparison.

## [13.6.0] - 2026-12-19


### Added

- **`memory_consolidate` can preview a run with `dry_run` (#2271, shu-chen-dot-ca).**
  `action: "run"` archived, compressed and deleted memories with no way to see which
  ones first. With `dry_run: true` it now writes nothing (store, sync event log,
  consolidation archive, run log) and returns JSON naming, for the forgetting phase,
  each memory a real run would archive, compress or delete (up to 100, with the
  total). The other phases are listed under `not_previewed` for now. The default stays
  `false`, and scheduled runs are unchanged.
- **Six memory subtypes added for SecondBrain Pro compatibility.**
  `discovery` (under `learning`), `context` and `test` (under `observation`), `task` and `project` (under `planning`) and `resolution` (under `decision`) are now built-in types, so the iOS app's memory types arrive unchanged. Harvested memories that pass `memory_type="context"` (`harvest/harvester.py`, `harvest/auto_capture.py`) are now stored as `context` instead of being coerced to `observation`. A custom type registered via `MCP_CUSTOM_MEMORY_TYPES` under one of these names is ignored for that name and keeps the built-in parent.

### Fixed

- Clarify legacy exact-hash cleanup guidance and remove the no-op duplicate cleanup step from `memory_quality` maintenance.
- **Restore ONNX storage and semantic search in fresh installs and Docker images (#2279, fixes #2277).**
  Tokenizers 1.0 removed the `Tokenizer.encode_batch` method used to generate
  embeddings. ONNX installs now require tokenizers below 1.0. Reported by @michyprima.
- Render page labels as plain text in the dashboard document viewer.

## [13.5.0] - 2026-12-18

### Added

- **Reduce MCP tool discovery overhead with optional profiles (#2265).**
  Set `MCP_MEMORY_TOOL_PROFILE=core` to advertise 12 local tools or `minimal`
  for five. The default `full` keeps all 29. Existing tool names remain
  callable with the same permissions and rate limits.
  Tool descriptions now distinguish raw turns from session summaries and
  explain which maintenance operations keep or delete source memories.
  The consolidation tool flags destructive actions because a merge deletes sources.
- **The remember-session skill leads with the outcome (#2270).**
  Long memories are stored in full, but the embedding model sees only the first
  part. The skill now asks for the result in the first sentence, one piece of
  evidence and a target of 1,000 characters per memory, with a ceiling of 1,500.

### Fixed

- **Markdown ingestion dropped short sections next to a long one (#2249).**
  `chunk_by_sections` kept a section only at `min_chunk_size` (100 characters) or more,
  so as soon as one section was long enough, every shorter one was lost without a
  warning: a port number under its own heading, short numbered steps. A `#` comment
  inside a fenced code block also started a section, which cut the block open and
  dropped its short pieces. A short section now joins the next one (a short last one
  joins the previous chunk), and lines inside a code fence never start a section.
  Contributed by @harshkumarse92-ship-it.
- **Dashboard Search refreshes after creating or editing a memory (#2257, Corden404).** Successful saves no longer show a false error or leave filtered results stale, even for tag-only searches. Ctrl+K and Cmd+K focus the search box again.
- **recall_memory ignored "last 2 weeks" when the query had another time word (#2267, Rhys-Lindmark).**
  `extract_time_expression` had no pattern for "last N days/weeks/months/years", so
  in "recent auth notes from the last 2 weeks" only "recent" was read (7 days), and
  "summer project progress in the last 2 weeks" searched the summer season. A query
  that was only "last 3 days" also went to semantic search with "last 3 days" as the
  search text instead of a time-only recall. The phrase is now extracted, so the
  window is the one asked for and the words leave the search text.

### Internal

- The auto-assign tests identify the claim re-check script by filename (#2263, abu-tahir-0).
- Updated the GitHub Actions and Python dependency locks (#2259, #2260).

## [13.4.0] - 2026-12-15

### Added

- **Dashboard relationship-type pills (#2246, nighttttrain, part of #1855).**
  Pills fade edges in place, group unlisted relationships under Related / other, and stay synchronized across normal and fullscreen views while preserving focus and temporal-link filtering, with count tooltips translated in the current language.
- **`export --queue-cap N` keeps one note from filling the top of the NLI labeling queue (#2233, Yoel-qin).**
  With `--queue`, the export walks the queue as ranked and holds back the pairs past the Nth appearance of a note, on either side of a pair. The held-back pairs follow every kept pair in their old order and the ranks are given out again, so no pair is lost: the queue is an order, not a filter. The summary says how many were held back. Without the flag, or when the cap holds nothing back, the output is unchanged; `--queue-cap` without `--queue`, or below 1, is refused.

### Fixed

- **A year typed after a month name was ignored outside a range (#1997, bardrop).**
  `memory_search(time_expr="january 2025")`, the HTTP time search and recall
  ("memories from january 2025") searched the most recent January instead, and
  recall also searched for the text "2025". Only `between` and `from ... to`
  ranges kept the year. A month name followed by a year now means that month of
  that year; a month name alone is still the most recent one.
- **Consolidation run logs no longer crowd out search and recall (#2117, seung-waedet).**
  Every consolidation run stores a `consolidation-run` memory (#2097). Those are the
  newest rows, so time-only recall, including the session-start hook, returned run logs
  instead of memories, and semantic search returned them too. Search and recall now
  leave them out unless the caller filters by one of their tags or asks for their type
  (`retrieve_memories(memory_type="consolidation-run")`, which finds them even after a tag edit). Listing and
  `GET /api/consolidation/runs` still return them.
  `retrieve()` takes `memory_type`, applied in the query before the limit, so
  `retrieve_memories(memory_type=...)` finds a type even when nearer memories of other types fill
  its window (Cloudflare: within Vectorize's 100-neighbour page).
  Exact search (`search_memories` with `mode="exact"`) without a tag no longer finds run logs.
  `search_memories` in `ranked` and `hybrid` mode now applies `tags` in the search, not after it.
- **`memory` CLI commands exited 1 on Windows when their output was redirected (#2214, harshdazz).**
  A pipe or a file gets the cp1252 code page there, and the first symbol a command printed
  raised `UnicodeEncodeError`: `memory status` blamed a healthy storage, and `memory ontology add`
  reported a failure after writing the type. Both entry points now keep the stream's encoding and
  escape only the characters it lacks (`\u2705`); a UTF stream is left as it is.
- **Store-scoped hybrid search dropped matching memories in small result limits (#2217, lokeshanand1).**
  `HybridMixin._search_bm25()` ran FTS5 `ORDER BY rank LIMIT ?` across all stores before `_only_in_store()` filtered out other stores, and `retrieve_hybrid()` requested only `n_results * 2` candidates per leg instead of enforcing a minimum candidate pool (`30`). Strong BM25 hits in other stores or semantically closer notes in the same store could push valid keyword matches out of the candidate window. `_search_bm25()` now filters `m.store = ?` directly in SQL when scoped, normalizes `"all"` alongside `None`, and enforces `_MIN_HYBRID_CANDIDATE_POOL = 30` across both legs.
- **Windows HTTP server launcher exited 2 whenever a stdio server shared the venv (#2224).**
  `run_http_server_background.ps1` started the server with `uv run`, whose implicit
  sync tried to replace `.pyd` files that a running stdio MCP server holds open and
  failed with "os error 5". The launcher now passes `--no-sync` once `.venv` exists;
  after dependency changes run `uv sync` yourself.
- SQLite databases created with hash fallback embeddings can reopen after restart
  with the same configuration, including for tag lookups (#2226, Corden404).
- **Hybrid search scored BM25-only matches as semantically unrelated (#2228, HeyImBG).**
  Under weighted fusion, a memory found by keyword search but outside the vector
  candidate pool kept a semantic score of `0.0`, however close it was to the query,
  so its rank changed with `n_results`. `retrieve_hybrid()` now computes the real
  cosine similarity for those memories with one extra `vec_distance_cosine()` query
  (same store and `as_of` scope as the vector search). Pending or embedding-less rows
  still score `0.0`. RRF fusion is unchanged.
- **A day and year typed after a month name were ignored (#2231, agerescue).**
  `memory_search(time_expr="november 5, 2025")`, the HTTP time search and recall
  searched all of the most recent November instead, and both ends of
  `from november 1, 2025 to november 10, 2025` did the same. Recall also searched
  for the text "5, 2025". Such a date now means that one day, alone and as an end
  of a range.
  A month name right before an ISO date (`march 2025-07-17`) no longer takes
  that date's year as its own.
- **`retrieve()` on sqlite-vec returned `[]` when it could not search at all (#2234, closes #1467).**
  A closed connection, an uninitialized storage, a missing embedding model and a failed
  query embedding all came back as an empty result, so callers could not tell "nothing
  matched" from "the backend is broken". `SqliteVecMemoryStorage.retrieve()` now raises
  a typed `StorageError` (chained to the original error) in those cases. An empty
  database or no match still returns `[]`. `retrieve_hybrid()` catches that error in its
  vector half, so keyword matches are still returned when only embedding fails.
  Contributed by @tonydzi.
- **A year on the end month of `from March to May 2024` now covers the whole range (#2237, Twiink).**
  The bare start month resolved to its most recent occurrence, so the inverted window fell back to `May 2024` alone. The from/to branch now re-anchors a bare start month into the end month's year, matching `between March and May 2024`, while `from March to January` keeps its single-month fallback.
- **Short documents are ingested as one chunk instead of being dropped (#2245, Juupeee).**
  Text shorter than `min_chunk_size` (100 characters by default) made
  `chunk_text()` return no chunks, so ingesting a short note or runbook
  reported success with 0 chunks stored and lost the text. The minimum now
  applies only to chunks produced by splitting, and a document whose pieces
  are all below the minimum, such as short headings with short sections or a
  few short paragraphs, is split into chunks no larger than `chunk_size`
  instead of being dropped.
- **Dense 3D memory graphs retain transparent links and readable node glows (#2239, hekr4jivs).**
  Correct the numeric `linkOpacity` contract and encode per-link focus opacity in
  RGBA colors. Reduce bloom and node halos. Generic connections based only on
  temporal proximity are hidden initially and can be shown in both graph views;
  typed relationships and links with additional evidence remain visible.
  Filtering keeps independent objects for the normal and fullscreen simulations.
  The fullscreen node/edge counter follows filter changes.
- **The Claude Code plugin pins CPython 3.12 for its `uvx` MCP server (#2244, Twiink).**
  `uvx` could select a uv-managed CPython 3.15, which has no `onnxruntime` wheels, so the memory server exited at startup. The manifest now passes `--python 3.12`, and a CI test guards the interpreter and package pins.
- SQLite now checks hash fallback permission on each vector write, so an open
  hash writer stops after a model revokes the marker on another connection (#2250, Corden404).
- **A day written before the month searched the whole month, or the wrong year (#2253, danyiimp).**
  `15 january 2025` was read as all of January 2025, and `5 november, 2025` dropped
  the year and searched the latest November. Both ends of
  `from 1 november 2025 to 10 november 2025` did the same. A day-first date with
  a four-digit year, with or without a comma, full name or abbreviation, is now
  that one day. A span in that month, such as `1 to 10 november 2025` or
  `1st-10th november 2025`, is the 1st through the 10th. `january 15, 2025`
  and `january 2025` are unchanged.

- **The video project's Remotion packages move to ^4.0.410 (#2207, ujjwalD16).**
  Remotion below 4.0.410 is affected by remote code execution (GHSA-2jqp-f4gr-44fr) and arbitrary file write (GHSA-g6pc-6676-c23j). All four Remotion packages in `video/package.json` are bumped; nothing else changes.

### Internal

- **A local test run used the developer's sync settings, and one test pushed to the developer's hub (#2229).**
  `config/base.py` loads the nearest `.env` at import, and in a worktree that file is
  usually a symlink to the one the local server runs on. `MCP_AGENT_ID` stamped every
  stored memory, so three tests failed locally and passed in CI. `MCP_SYNC_PEERS` gave
  the scheduler a real peer, so the test for a hub without peers pulled from it and
  pushed its test memory to it. `tests/conftest.py` now sets those two,
  `MCP_SYNC_EVENTLOG`, `MCP_SYNC_PEER_URL` and `MCP_SYNC_PEER_API_KEY` to empty before
  the first import.

## [13.3.0] - 2026-12-08

### Added

- **`export --queue` turns the update window of the NLI labeling harness into a ranked labeling queue (#2209).**
  The fifth real-store run (#1460) was bound by 23 labeled updates, and the detector's scan is
  the wrong source for more: it lets each memory lose once, so a note with two later states
  shows one of them. `export --queue HEAD` collects every pair in `--sim-min`/`--sim-max`
  through the detector's own neighbour search, band test and time order, leaves out the pairs a
  `--exclude labeled.jsonl` file already holds, and orders the rest by the head's probability of
  `changes` plus `ends`. Each row carries its `queue_rank` and no verdict. `yield --pairs
  queue.jsonl` reports the updates found per stretch of rank. `--sim-min`/`--sim-max` also work
  on the plain export, whose output is unchanged without them.
- **`export --exclude-tag` and a count of the pairs the export leaves out (#2210).**
  `export --exclude-tag TAG` drops every pair with a memory carrying the tag on either side, on
  the plain export and on `--queue`; the option repeats. On the second store, 17 of the first 20
  queue rows were two consolidator association notes against each other. The summary also counts
  the pairs that were dropped without a word before, those with a note missing from the
  `get_all_memories()` listing, and says why per note: in another store, unreadable by the
  listing, or not found by hash. With nothing left out the output is what it was.

### Fixed

- **Move hook search helpers from removed `retrieve_memory` calls to `MemoryClient` (#2200, #2198, anhdttlop9a8-hue).**
  `core/memory-retrieval.js`, `core/topic-change.js`, and
  `utilities/dynamic-context-updater.js` called `tools/call` with the v10 alias
  `retrieve_memory` against `/mcp` and sliced results with a non-greedy regex plus
  Python-literal replacement, failing on current servers, tags arrays, and apostrophes.
  They now share `queryHttpMemories` built on `MemoryClient` (`/api/search` JSON), and
  remaining `retrieve_memory` references in `claude-hooks/` (including `MCPClient.queryMemories`)
  have been updated to `memory_search`, whose text replies `MCPClient` now reads in both
  the default and the `MCP_MAX_RESPONSE_CHARS` format.
- **`GET /api/memories` no longer treats an unknown `tag_match` as `any`.**
  The parameter was a free-form string and the storage layer only checks for `"all"`,
  so `tag_match=ALL` (or any typo) silently returned memories matching *any* of the
  tags instead of all of them. The endpoint now accepts only `any` or `all` and answers
  422 otherwise.
- **The plugin sent the placeholder `auto-detect` to the memory service as an API key (#2205).**
  `claude-hooks/config.json` and `config.template.json` shipped `"apiKey": "auto-detect"`, and
  nothing in the hooks detects a key, so the word itself went out as `X-API-Key` and as a
  Bearer token. A server refuses a Bearer token that matches nothing even when it allows
  anonymous access, so on such a server the quality evaluation after a session summary got
  a 401. Both files ship an empty key now. One thing changes with it: the session-end harvest hook falls back to
  `MCP_API_KEY` from the environment when the config has no key, which the placeholder used to
  block. Configs written by `install_hooks.py` are not affected, it replaces the placeholder
  with a generated key.
  The install lines in `claude-hooks/README.md` and `PLUGIN.md` name the plugin repository
  `doobidoo/mcp-memory-service-claude-plugin` instead of this one.
- **Reject invalid `tag_match` values on HTTP MCP list and search calls (#2206).** The `/mcp` shim called shared handlers without the SDK's input validation, so unsupported values silently fell back to matching any tag. The affected handlers now reject values outside `any` and `all` while preserving tolerance for unrelated extra arguments.
- **A `content_hash` key in a memory's metadata replaced the memory's hash in search results (#2211).**
  `Memory.to_dict()` spread `metadata` over the dict after the memory's own fields, so a
  metadata key named `content_hash`, `type`, `content` or one of the timestamp names won.
  Search results for such a memory carried a hash no row has: the contradiction scan could
  not look the memory up and left its pairs alone, and `from_dict()` on that dict built a
  memory with the wrong hash. On one store 347 of 10,139 memories had the key and 67 of
  them a hash that differed. The memory's own fields are set after the spread now, as #467
  already did for `tags`.
- **Refused MCP tool calls reported success (#2215, normahubcc).**
  `call_tool` answered an unknown tool name, and a local-only tool named over a remote
  transport, with a plain text list, which the MCP SDK sends as `isError=false`. A client
  that checks only that flag read the refusal as a successful call. Both paths now return
  `CallToolResult` with `isError=True`, like the rate-limit refusal already did.

### Internal

- **The Claude Code plugin can be mirrored into its own repository (#2201).**
  The Claude plugin directory validates the whole repository a plugin is submitted from,
  and this one cannot pass: its root `.gitattributes` carries Git LFS `filter` rules and
  its archive is close to the 50 MiB limit. `scripts/release/sync_plugin_repo.sh X.Y.Z`
  copies `claude-hooks/` at a release tag to the root of
  `doobidoo/mcp-memory-service-claude-plugin`, with `LICENSE` and a marketplace manifest,
  as one commit and one tag per plugin version. It pushes only with `--push` and never
  moves a tag. The release procedure runs it after `verify_artifacts.sh`.
- **The plugin mirror commit was authored with the machine's fallback identity (#2202).**
  `scripts/release/sync_plugin_repo.sh` commits in a temporary clone, which has no config
  of its own, so the first sync was authored as `<login>@<hostname>.local`. The script
  copies `user.name` and `user.email` from the source repository now and stops when
  there is no `user.email`.
- **The plugin mirror is synced by a workflow instead of by hand (#2208).**
  `scripts/release/sync_plugin_repo.sh` was a step of the release procedure that nothing
  enforced, so a release could leave `doobidoo/mcp-memory-service-claude-plugin`, and with
  it the plugin directory listing, on the previous version. `plugin-mirror.yml` runs it when
  the release object is published, which is the one step that comes after
  `verify_artifacts.sh`, and on `workflow_dispatch` for a release that was missed. It pushes
  with a deploy key of the mirror (secret `PLUGIN_MIRROR_DEPLOY_KEY`). The script now refuses
  a release whose plugin is older than the one the mirror has, so a catch-up run cannot put
  an old plugin back on `main`.
- **The Claim Check passed a `src/` PR that cited only a closed issue (#2216).**
  PR #2215 closed no issue and named the closed #1601 as precedent. Any `#N` in the
  description counted as a link for `no-issue`, while the claim side dropped the closed
  issue, so the PR got neither label. `no-issue` now reads the same resolved references
  as the claim: only an open issue of this repository links a pull request.

## [13.2.2] - 2026-12-04

### Fixed

- **Preserve spoke deletions during hybrid drift reconciliation (#1506).** A live Cloudflare copy can no longer revive a locally deleted memory while its delete is waiting to be forwarded. The guard also respects delete events whose SQLite tombstone has been purged.
- **`memory_bootstrap_profile` advertised a `project_id` argument that did nothing (#2163, Iamgs05).**
  The tool schema offered `project_id` as an "Optional project scope", but
  `handle_get_bootstrap_profile` never read it, so callers believed they were getting a
  project-scoped profile when every profile is global. The parameter is gone from the
  schema; clients that still send it get the same profile as before instead of an error.
- **The plugin matched two rules that make the Claude plugin directory refuse a submission (#2193).**
  `claude-hooks/.mcp.json` started `mcp-memory-service[sqlite]` through uvx without a
  version, and `ensure-server.js` tried a Python and a server script two levels above
  the plugin folder, which exist only in a repository checkout. The launcher is pinned
  to the release now (`==13.2.2`), and a CI gate (`scripts/ci/check_plugin_mcp_pin.sh`)
  fails when a release bumps the version without the pin. The hook starts only
  installed commands. **Behaviour change:** a development setup that relied on the hook
  finding the checkout's `.venv` has to set `MCP_MEMORY_PYTHON`. The plugin also
  declares its license, the hosts it reaches, and ships a listing icon.
- **The top-tags report returned made-up `co_occurring_tags`.** Every tag listed the same fixed `related-tag-1` and `related-tag-2` entries. They are now computed from the memories in the period: the five tags most often stored alongside each tag, with the count and the share of that tag's memories.
- **The plugin's hooks fell back to a private setup when nothing was configured (#2197).**
  Two hooks named hosts on a local network, `session-start.js` used port 8889, and
  `session-end.js` sent the placeholder `test-key-123` as API key. The fallbacks are
  `http://127.0.0.1:8000` and no key now. `config.json` and `config.template.json` ship
  `fallbackEnabled: false`: with it on, an HTTP server that did not answer made the
  hooks start `uv run memory server -s hybrid` in the project directory.
  **Behaviour change:** to keep the MCP fallback, set `memoryService.fallbackEnabled: true`
  in `~/.claude/hooks/config.json`. `claude-hooks/README.md` now opens with the install
  line and with what the plugin runs, sends and writes. Three search helpers
  (`memory-retrieval.js`, `topic-change.js`, `dynamic-context-updater.js`) spoke TLS to
  every endpoint; they now use HTTP for an `http://` one.

## [13.2.1] - 2026-12-03

### Fixed

- A hybrid hub no longer pulls back what it forwarded to its secondary (#1506, part 2). Cloudflare stamps a forwarded edit or delete with the time of the forward, so the next pull read it as a newer remote change: the drift scan re-applied the edit on the hub, and a forwarded delete could remove a memory a spoke had re-created in the meantime. The pull now skips a row or tombstone whose stamp is not later than the hub's own forward of that hash (`secondary_forwarded`, which now records the window each forward was in flight, migration 024); a later change made on Cloudflare by another machine still applies.
- **The dashboard ignored the selected Type when creating or editing a memory (#2165).** The document upload form and the add/edit memory form both used `id="memoryType"`, so the handlers read and wrote the upload field. The upload field is now `uploadMemoryType`, so new memories are stored with the chosen type and the editor preselects and saves the stored type.
- **Refreshing the dashboard always reopened the Dashboard section, and a section could not be linked to (#2166).**
  Switching sections now records the active section in the URL hash (`#search`, `#browse`, ...;
  the Dashboard itself has none). A refresh or a pasted link reopens that section, and
  Back/Forward move between the sections visited. An opened memory keeps the section in the
  address, while the link from **Share** still carries only `?memory=`.
- **On Milvus, `conflict:unresolved` stayed on a memory after its last conflict partner was deleted or replaced, and maintenance could not clear it (#2169, #2175).**
  Only `resolve_conflict` touched the tag, and it removed it from the winner even when
  the winner still contradicted another current memory. A delete, a versioned update, a
  semantic-dedup supersede or `mark_superseded_batch` now clears the tag from partners
  that have no current conflict left, and from a new version that inherited it.
  `resolve_conflict` keeps the winner's tag while another current conflict remains and
  clears it from the loser's other partners, as on sqlite-vec (#1840).
  `reconcile_conflict_tags`, run by the maintenance step, is implemented for Milvus
  instead of reporting `supported: false`; it clears tags left by bulk deletes, direct
  metadata supersedes and the cross-store detection fixed in #2168. Superseded and
  deleted memories keep their tags as history.
- **The plugin's SessionStart hook crashed on machines without the `memory` CLI (#2183).**
  `ensure-server.js` treated a missing executable as an exception, but `spawn()` reports
  it through an `error` event. Unhandled, that ended the hook with exit 1 and a stack
  trace, and the Python fallbacks and the install hint behind it never ran. Each
  candidate is checked now, and when the spawned server exits before it is healthy the
  hook says so instead of polling for ten seconds. `PLUGIN.md` no longer claims the
  config file has to be copied first; the bundled one is the fallback.
- **The plugin's MCP server could not start on a fresh machine (#2184).**
  `claude-hooks/.mcp.json` launched a bare `python`, which macOS does not have, and
  set `MCP_MEMORY_STORAGE_BACKEND=hybrid`, which makes the server exit at startup
  without Cloudflare credentials. The server now starts through
  `uvx --from "mcp-memory-service[sqlite]" memory server` and uses the default local
  backend. **Behaviour change:** plugin users who relied on the manifest to select the
  hybrid backend now have to set `MCP_MEMORY_STORAGE_BACKEND=hybrid` in their own
  environment, and [uv](https://docs.astral.sh/uv/) is a prerequisite for the plugin's
  MCP server.
- **The activity heatmap shaded quiet days as if they were the busiest (#2185).**
  `/api/analytics/activity-heatmap` graded each day against the highest count seen so
  far while walking the window oldest first, so the first active day was always level
  4, and any day before the peak was graded against a smaller maximum. A day with one
  memory three days before a day with eight showed as dark as the peak. The maximum is
  taken over the whole window now, before any day is graded; `max_count` in the
  response is unchanged.
- **`/api/analytics/tag-usage` ignored its `period` parameter (#2188, fixes #2187).**
  The endpoint documents `period=week|month|all` and echoed the value back, but always
  counted the tags of every memory in the store, so `period=week` returned the
  all-time numbers. `week` and `month` now keep only the memories created in the last
  7 and 30 days, and `total_memories` (the percentage base) counts the same set. `all`,
  the default the dashboard uses, is unchanged.
- **Prevent duplicate metadata edits after hybrid drift reconciliation (#1506).** A hub records the exact arrival timestamp it sends to Cloudflare for each drift write. Other hubs can discover delayed edits, and a failed write cannot hide a subsequent peer edit.
- **A metadata-only update stored any string as `memory_type`, and the dashboard's details modal rendered it as HTML (GHSA-6wcg-fr6r-q2m5, reported by @Hama1cco).**
  `PUT /api/memories/{hash}` without `content` and the in-place path of `memory_update` passed the type to storage unchanged, while every store path coerces an unknown type to `observation`. The details modal then printed the field without escaping, next to fields it does escape. A client with write access could place markup in the modal of whoever opens that memory, also through a `?memory=<hash>` link. The Content-Security-Policy blocked script execution, so the effect was injected HTML, not JavaScript. Both update paths now coerce the type like a store does, and the modal escapes the type and the hash, which also covers rows written before the fix. Affected: every release up to 13.2.0.
- **`mcp-memory-server` could run without any Host or Origin check (GHSA-w5c8-7f4v-22fv, reported by @pzr21).**
  The entry point has no authentication and relied on the MCP SDK to refuse cross-origin and DNS-rebinding requests. The SDK does that by itself only from 1.23.0 on, and then only when the bind host is literally `127.0.0.1`, `localhost` or `::1`. The bind guard accepts every address in 127/8, and `pyproject.toml` allows the SDK from 1.19.0. So the check was missing with `MCP_HTTP_HOST=127.0.0.2` on every SDK version, and on the default bind too where an SDK older than 1.23.0 is installed. A web page that rebinds its domain to the server's address could then call every tool. The server now passes its own allowlist to the SDK, the loopback names plus the address it binds, which works from SDK 1.19.0 on. Affected: every release up to 13.2.0.

## [13.2.0] - 2026-12-01

### Added

- **MCP ontology tool, entity alias resolution, and subtype inference fixes.**
  Added the `memory_ontology` MCP tool (`get`, `resolve_alias`, and overlay
  mutations) and an `entity_alias` overlay layer (`sqlite_vec` + REST + sync)
  so synonyms map to canonical entities across extraction, linking, search, and
  graph queries. Fixed subtype parent resolution in `RelationshipInferenceEngine`,
  expanded built-in `TYPE_PATTERNS` across all 12 base types, implemented
  `SemanticReasoner.abstract_to_concept()`, and wired `rel_type`/`direction`
  filtering through `memory_graph`.
- **Delta-sync peers can be verified against a private CA, or, on a trusted network, not verified (#2153, massimiliano1991).**
  `RemoteHTTPStorage` built its `httpx.AsyncClient` without `verify`, so a hub serving a
  certificate from a private or mkcert CA failed the capability probe with
  `CERTIFICATE_VERIFY_FAILED`, and the only way round it was the process-wide
  `SSL_CERT_FILE`. Two client-side variables now reach the delta-sync client:
  `MCP_SYNC_PEER_SSL_CA_FILE` (a PEM bundle, which wins when both are set) and
  `MCP_SYNC_PEER_VERIFY_SSL` (default `true`; `false` logs a warning once per peer). A CA
  file that can't be loaded skips the peer and shows the variable name in the Delta sync
  panel. They are separate from `MCP_PEER_*`, which stays discovery-only, and the hybrid
  HTTP secondary is unchanged.
- **`memory_search` can return typed graph neighbours with each result (#2162).**
  The new optional `expand_hops` (0 by default, 1 or 2) adds a `Related` block to every
  hit: relationship type, direction, hop distance and a short excerpt. At most five per
  hit, typed edges before generic `related` ones, then the stronger edge first. Until now
  that took one `memory_graph` `connected` call per hit, and `connected` returns hashes
  without the relationship. Neighbours obey the same `store`, `agent_id`,
  `include_superseded` and `as_of` rules as the search, and the walk never continues
  through a memory the caller may not see. Works on the SQLite graph (`sqlite_vec`,
  `hybrid`); Milvus and Cloudflare return an error instead of an empty list.

### Fixed

- **A second oversized edit no longer leaves the chunks of the first one in the store (#2143).**
  On a backend without `update_memory_versioned`, an edit larger than `max_content_length`
  goes through `_store_unversioned_split_replacement()`, which only ever deleted the row the
  edit was addressed to. When that row came back as chunk 0, the other chunks of the previous
  edit stayed live, under an `original_hash` naming text that no longer exists. A split edit
  now marks the chunks it writes with the hash the memory keeps across edits and lists them on
  its first chunk, so the next edit reuses the ones it still needs and deletes the rest after
  writing its own. Rows written before this change carry no marker and are left alone: they
  are only reachable through their salted hash and there is no safe way to tell them from a
  chunk another memory shares.
- **Auto-capture and session summaries stored Claude Code's own injected text as the user's prompt (#2149).**
  `parseTranscript` in `auto-capture-hook.js` and `session-end.js` took the nearest `user`-role
  transcript entry as the prompt, skipping only tool results. Claude Code also writes
  `<system-reminder>` blocks, background-task notifications, messages from other sessions and
  compaction summaries under that role, so they were captured as "User: ..." and fed to the
  `#skip`/`#remember` check. A shared `utilities/transcript-filter.js` now strips
  `<system-reminder>` spans, skips attachments (`isMeta`, reminder-only, local command output) while
  scanning back, and stops at entries that start a turn of their own (non-`human` `origin.kind`,
  notification prefixes, compaction summaries) so a reply to a notification is not paired with an older
  prompt. Auto-capture skips a turn that has no typed prompt instead of storing "[no message]".
- **Exiting and resuming one Claude Code session stored a new "Session Summary" every time, and Cargo workspace roots were named `rust-project` (#2150).**
  The SessionEnd hook now records `session_id` (metadata and a `sys:claude-session:<id>` tag), skips the
  write when the transcript has not grown since the stored summary, and otherwise updates that summary via
  `PUT /api/memories/{hash}` (or replaces it when the backend split it into chunks); a summary the server
  stored only in part is retried on the next end, up to three times, and a failed lookup stores as before.
  Manifests without a name no longer yield placeholder project names (`rust-project`, `node-project`, ...),
  so the git repository or directory name is used; memories already tagged with a placeholder keep it.
- **The default local quality model scored memories evaluated without a query at or near 0.0 (#2155).**
  `ms-marco-MiniLM-L-6-v2` is a query-relevance cross-encoder: on an empty query the ONNX
  ranker returns 0.0, and its CPU batch path scores a " " query to near-zero relevance.
  `POST /api/quality/memories/{hash}/evaluate` without a body (since #797) and store-time
  async scoring both pass "", so with the `[ml]` extra installed every hook-evaluated
  session summary was stored with quality at or near 0.0; without it the model failed to
  load and the same memories got an implicit-signals score. The evaluator now skips a
  cross-encoder when there is no query and falls through to the next configured tier (Groq
  under `auto`), otherwise implicit signals. Scoring with a query, and with the
  `nvidia-quality-classifier-deberta` classifier, is unchanged. Memories already stored
  with 0.0 keep that score until they are re-evaluated. The Groq tier no longer blocks the
  event loop: the synchronous Groq call runs on a worker thread, one at a time per
  evaluator, where before every Groq-scored memory (also when the local model failed to
  load) stalled all other requests while it waited.
- **`debug_retrieve`, `exact_match_retrieve`, `get_raw_embedding` and `recall_memory` failed on every call with `ModuleNotFoundError` (#2161, closes #1998).**
  `server/handlers/memory.py` imported `..utils.debug` and `..utils.time_parser`, which
  resolve to `server/utils`, where neither module exists; they live in
  `mcp_memory_service/utils`. The four imports now point there. The integration tests that
  hid it are stricter: the two recall tests fail on `ModuleNotFoundError` instead of
  skipping, and the `get_raw_embedding` test checks the success message and the dimension
  instead of the word "embedding", which every error text also contains.
  With the import fixed, `get_raw_embedding` and `check_embedding_model` then failed on the
  hash-embedding fallback (`'list' object has no attribute 'tolist'`), and would have
  embedded a bare string character by character; both now encode a one-item list and
  accept a list or an array back.
- **Dashboard loading rings slid off center while they spun (#2167).**
  `style.css` defined `@keyframes spin` twice. The later block, which keeps the
  search filter button's absolutely positioned ring centered with
  `translate(-50%, -50%) rotate(360deg)`, replaced the rotation-only animation.
  Every other spinner interpolated that translation, drifted up-left by half its
  own size, and snapped back at the next cycle. The filter ring now uses
  `spin-centered`; `spin` only rotates. Reported by andrunio.
- **On Milvus, two similar memories in different stores were tagged `conflict:unresolved` with no way to clear the tag (#2168).**
  Conflict detection searched every store, but the `contradicts` edge between a cross-store
  pair is refused since #2122, so `get_conflicts` never listed the pair and neither
  `memory_resolve` nor maintenance could reach it. Detection now stays inside the store
  being written, as on sqlite-vec, and a memory is tagged only when its conflict edge was
  written. On a collection without the `store` field, a write to a named store skips
  conflict detection rather than comparing against every store. Tags left by the old
  behaviour stay until Milvus gets `reconcile_conflict_tags` (#2169).
- **On Milvus, superseded and soft-deleted memories still took part in conflicts (#2169, part 1).**
  A new memory was flagged as conflicting with an old version that had already been
  replaced, and a pair stayed in `get_conflicts` after one side was superseded by a
  versioned update, `mark_superseded_batch` or a resolve. Resolving such a pair rewrote the
  old version's `superseded_by` and broke its version chain. Conflict detection now compares
  a new memory only with current memories, widening the search when replaced rows crowd the
  nearest five, and `get_conflicts` lists a pair only when both sides are current, as on
  sqlite-vec. Clearing `conflict:unresolved` tags left on the other side is part 2.

### Removed

- **The fail-closed store guards are gone, and a per-store credential reaches
  `memory_explore` and `memory_detail` (#2120, closes #1683, massimiliano1991).** Every
  backend now confines hash-addressed operations to `store` (sqlite_vec, hybrid,
  cloudflare and milvus always; remote_http against a peer that advertises
  `store_scoped_access`, refusing a named store otherwise), so the branches that refused
  a store-scoped call by reading `get_by_hash_is_store_scoped` were removed from the
  `content_hash` lookup in `memory_search`, `memory_update`, `memory_detail`, the REST
  delete and update routes (including the content-edit helpers from #2129: the
  replacement lookup, the split-chunk lookup and update, and the versioned path),
  `evolve_memory` and the harvester's evolution path. The
  handlers now pass `store` to the storage call and let the backend answer.
  `memory_detail` also reads each chunk row with the claimed store. The flag is still
  read in two places, on the live storage object: `store_grant_target` and
  `require_store_scope` accept a `read:<store>`/`write:<store>` credential only where the
  backend confines, so remote_http against an older peer still refuses one.
  `memory_graph` stays on the global grant, because `connected`, `path` and `subgraph`
  walk association edges that take no `store`.

### Internal

- **Move minimatch in the bridge test dependencies past two advisories (#2177).** Both JavaScript test projects now lock minimatch 11.0.10 to address GHSA-cf2h-pxjq-68xw and GHSA-c859-jr93-m5j4. Development-only dependency of Mocha; the published package is unaffected.

## [13.1.0] - 2026-11-27

### Added

- **Every consolidation run is recorded as a memory, so its history survives restarts and reaches other nodes (#2097, seung-waedet).**
  A run used to leave nothing behind but an SSE event and, for scheduled runs, an
  in-memory list the next restart cleared, so a failed overnight run or a run on
  another node could not be seen. `consolidate()` now stores one `consolidation-run`
  memory per run, scheduled, manual or failed, tagged `horizon:<h>` and `node:<id>`
  (`MCP_AGENT_ID`, else the hostname), with the report counters, the errors, the run
  id and a new `trigger` (`scheduled` or `manual`) in its metadata. The normal sync
  carries it to other nodes, and a failing write never fails the run. Incremental runs
  that found nothing are not recorded. Each node keeps its newest 50 runs
  (`MCP_CONSOLIDATION_RUN_LOG_KEEP`); set `MCP_AGENT_ID` where the hostname changes, as
  in containers, or every new hostname starts a history of its own. Consolidation,
  forgetting, compression and insight cards skip these memories.
  `GET /api/consolidation/runs` (read scope) lists them newest first, filtered by
  `node` and `horizon`.
- **The OpenCode plugin can start the memory service when nothing answers (#2088, testx1011).**
  `memoryService.autoStart` is off by default. With `enabled: true` the plugin runs the
  configured argv (`["memory", "launch"]` by default, with the port taken from
  `memoryService.endpoint`, because `memory launch` moves to a free port when the
  configured one is taken) once the health check fails, and waits under a single
  `startTimeoutMs` deadline before the session continues without memories. The launcher
  runs from the user's home directory, so a cloned checkout cannot shadow `uvicorn` or
  supply the server's `.env`, and the start decision uses the storage-free
  `/api/health`, so a slow detailed check cannot make a running service look stopped. A
  reachable endpoint is used as-is and a started service is never stopped: the
  dashboard, a second editor and other MCP clients share it. The block is honoured from
  the user configuration only, so a cloned repository cannot name the command the editor
  runs; server settings such as `MCP_ALLOW_ANONYMOUS_ACCESS` stay in the service's own
  `.env`.
- **DeepSeek Harness gets a project-memory plugin (#2111, #2114).** DSH has no
  shell hooks, so `dsh/memory-hooks/` is a Cordis bundle: on `agent/created` it
  searches the service for the working directory's project and contributes one
  delimited `<project-memory>` snapshot (5 results, 2000 characters) to the
  agent's system prompt, labelled as recalled data and never as instructions.
  Retrieval only; capture is still open. A missing or slow service is ignored, so
  agent creation never fails because memory is unavailable.
- **DeepSeek Harness captures turn outcomes and skips non-project directories
  (#2111, #2115).** The `dsh/memory-hooks/` bundle now buffers each turn's human
  prompt and assistant text through `session/event` and stores it on
  `agent/turn-stopping` when the shared classifier matches a decision, error,
  learning, implementation, important or code pattern. `#skip` forces a skip,
  `#remember` forces a capture, subagent turns stay out by default, and the
  stored memory is tagged `dsh-capture`. Project context now requires a project
  marker (`.git`, `package.json`, `pyproject.toml`, ...) and walks up to the
  root, so a workspace like `default-workspace` no longer gets arbitrary
  high-scoring memories injected; `requireProjectMarker: false` restores the old
  directory-name behaviour.
- **`memory ontology add` / `list`, and a tool schema that names them (#2126).** The ontology has been writable at runtime since #1897 — `ontology_entries`, `storage.add_memory_type()`, and `POST /api/ontology/memory-types` — but the schema an agent reads for the `type` field named only `MCP_CUSTOM_MEMORY_TYPES`, which needs a restart and is process-wide. An agent storing `memory_type: lesson` was told to set an environment variable and never learned the overlay existed. The schema now names `memory ontology add <name>` first, and the command is new: it writes the overlay straight from the CLI against the resolved database path, so no server is needed. `memory ontology add lesson`, `memory ontology add standup --parent meeting`, `memory ontology list`. docs/memory-ontology.md now separates the runtime path from the startup one at the top of "Registering custom types" instead of leading with the env var.

### Fixed

- **A hybrid hub forwards the delta-sync events it applied to its Cloudflare secondary (#1506).** `apply_remote_event` writes through the primary's SQLite connection, so a spoke's create, edit or delete reached the hub and every other spoke but never D1, which silently became a partial copy holding only the hub's own writes. The scheduled sync cycle now tails the hub's `sync_events` with a persisted per-secondary cursor (the `push_cursor` table and `push_to_peer` loop spokes already use) and replays each event to the secondary: a create or edit stores or updates the current row in its store, a delete deletes it. The cursor moves only after the secondary acknowledged, so a restart or a D1 outage between "applied" and "forwarded" re-delivers instead of dropping. A hub that upgrades starts at the end of its log; the drift scan keeps the backlog. Each forwarded event is recorded in the new `secondary_forwarded` table (migration 023), the identity a later pull-side guard can check. Part 1 of 2: the pull-side echo guard follows separately.
- **Windows dashboard restart left the old server running, and the scheduled-task wrapper misread exit codes (#1943, munjikesh).**
  The restart background task called `sys.exit()`, which only raises `SystemExit` inside the ASGI app, so the process kept serving. It now ends with `os._exit()`: under `run_http_server_background.ps1` (marked by `MCP_WRAPPER_SUPERVISED`) with exit code 75, which the wrapper relaunches at once without using up a crash attempt or the restart delay, and unsupervised after starting a replacement. The wrapper also reads `.Handle` after `Start-Process`, because Windows PowerShell 5.1 otherwise returns `$null` for the exit code and logged even a graceful stop as an error.
- **Milvus read paths honour the claimed store, and the backend claims store scoping (#1958, part of #1683).** Since #1962 the hash-addressed calls confine, but the eleven read paths accepted `store` and dropped it — `search_memories`, `retrieve`, `recall`, `get_all_memories`, `count_all_memories`, `get_memories_by_time_range`, `get_by_exact_content`, `get_all_tags_with_counts`, `get_memory_timestamps`, `delete_by_tags` and `get_graph_visualization_data`. A `read:<store>` credential would have searched, listed, counted and recalled across every partition, which is why `get_by_hash_is_store_scoped` stayed `False` on this backend. Each path now builds its filter through `_store_scope()`, so `None` and `"all"` stay unscoped and `"default"` confines like the other backends; a collection without the `store` field refuses a named store instead of serving every partition. The graph view reads the association collection's own `store` field from #2119 and fails closed when that collection predates it. The flag is `True` now, so `memory_explore` and `memory_detail` can take per-store grants once #2120 adds them to `STORE_CONFINED_TOOLS`.
- **Dashboard edits no longer reject a memory as a duplicate of itself (#2044, zlg-codes).** Content changes now use the original memory's versioned-update endpoint, while tag-only edits ignore outer whitespace instead of creating a new version. Oversized edits split on every backend, Milvus stores restored text as a new version within the selected store, and reused chunks must match the edited text and fields exactly. Repeated chunks keep separate rows and position indexes.
- **Document removal and the bulk operations no longer cover the dashboard with the
  loading overlay (#2009).** `removeDocument()` and the four Manage bulk operations now
  report busy to the status island on their existing sources, clear the entry on success
  and keep their failure there, disable the triggering button while the request runs and
  rely on it instead of `setLoading(true)`. A removal in flight is tracked per upload id,
  so a re-render cannot start a second delete for the same document. The overlay stays on
  the view loads, search, the document viewer and ontology writes, which the island does
  not report.
- **CSV files with a trailing newline keep their detected delimiter (#2093).**
  `_detect_delimiter()` split the sample on `\n`, so a trailing newline or a blank row
  added an empty sample line with zero delimiters, the consistency check failed and
  detection fell back to a comma. Files separated by `;`, tab, `|` or `:` were then
  ingested as a single column, losing the header and the table structure. The sample now
  splits only at CSV line endings and drops blank rows.
- **Store-scoped entity reads no longer cross partitions (#2118, part of #1880).** `memory_graph` has no store column, so every `GraphStorage` entity read was global: `list_entities`, `get_entity_profile`, `find_memories_by_entity` and `get_entities_for_memory` counted and returned links from every store, and `_discover_related_entities` walked `common_neighbors` unfiltered. A credential scoped to one store therefore received `related_entities` reachable only through another store's memories — `chunks` was already confined by post-filtering `get_by_hash`, `related_entities` was not. The graph shares its SQLite file with `memories`, so each of those reads now confines through the store of the edge's source memory, and `memory_detail` passes its claimed store down instead of scanning a `limit * 10` window and discarding the difference. `None` and `"all"` stay unscoped, so single-store installs and every unscoped caller see exactly what they saw before. `MilvusGraphStorage` accepts the same `store` keyword to keep the signature-parity guard green and returns nothing for a named store until #2119 gives its collection the field — refusing rather than serving the global answer.
- **Milvus graph: edges carry the store, and entity reads honour it (#2119, part of #1880).** The association collection is separate from the memories, so unlike the SQLite graph (#2118) it cannot join to find out which partition an edge belongs to — and nobody who writes an edge knows it, because `Memory` carries no store and the call sites hold only the hash. The collection now has a `store` field (`VARCHAR`, `default_value="default"`, INVERTED index), and the backend resolves the store from the paired memory collection when it writes an entity link or an association. A cross-store association pair is refused, and a memory the collection does not hold falls back to the default partition — the same place an unwritten row lands — while a lookup that actually fails is refused rather than guessed. `list_entities`, `get_entity_profile`, `find_memories_by_entity`, `get_entities_for_memory` and `common_neighbors` filter on it, `None` and `"all"` stay unscoped. A collection created before the field has nothing to confine on, so a named store is refused there until it is recreated — the same decision as #1879 on the memory collection. A `shares_entity` pair that spans two stores is now unwritable on Milvus, so a rebuild over a multi-store backend stops at the first one; the graph is derived data and re-running regenerates it, and making the rebuild store-aware is #2123.
- **A coerced memory type still pointed at the env var that needs a restart (#2127, Dhruv-Sharma29).**
  When a store names a type the ontology does not know, the MCP `memory_store` response and
  `POST /api/memories` warn that it was stored as `observation`. Both warnings told the caller
  to set `MCP_CUSTOM_MEMORY_TYPES`, which only takes effect after a restart, although #2126
  added a runtime path. They now name `memory ontology add <name>` first and keep the env var
  as the startup alternative. To make that one-line change possible, `handle_store_memory` and
  the REST `store_memory` were split into module-level helpers (failure handling, the response
  message, the on-store checks); every other part of both responses is unchanged.
- **An entity rebuild over a multi-store Milvus backend completes instead of stopping
  after it has deleted the old edges (#2123).** Since #2119 the Milvus graph refuses a
  `shares_entity` pair whose two memories live in different stores, and the rebuild
  planned such pairs, deleted every entity edge, then raised on the first refused write.
  The Milvus scan the rebuild counts now carries each row's store, and the plan drops a
  pair whose ends are in two stores, or whose store it cannot tell, before the preview is
  shown. The report gains `shares_entity_pairs_skipped_cross_store` and
  `shares_entity_pairs_skipped_unknown_store`, with one warning per run. A preview now
  reads the association collection's schema, and an unreadable schema stops the rebuild
  before anything is deleted, with a message that names it. SQLite and hybrid are
  unchanged.
- **A Milvus count no longer reports purged tombstones as live memories (#2136).**
  `count_all_memories`, `count_memories_by_tag` and the two totals in `get_stats`
  subtracted a later tombstone scan from an earlier raw `count(*)`, so a
  `purge_deleted()` landing between the two reads turned the deleted rows into live
  ones for that call. The count now adds up rows that carry no tombstone instead of
  subtracting the ones that do, so a purge between the reads has nothing to inflate.
- **A Milvus live total is counted from one scan, so a concurrent metadata write cannot
  count a memory twice (#2139).** The fix for #2136 still made two reads: a `count(*)`
  over the rows whose metadata never mentions `deleted_at` and a scan of the rows that
  do. A write that added `"deleted_at": null` between them moved a live row from the
  first set into the second. `count_all_memories`, `count_memories_by_tag` and both
  totals in `get_stats` now read the rows once; the price is a scan where there was a
  `count(*)`.
- **The dashboard's compact sync control is gone; its actions live on the status
  island (#2007).** Pause, resume and "sync now" are now actions of the `sync`
  source's island row, offered by the same status the row already shows: pause
  while a sync runs, resume while paused, "sync now" the rest of the time. A
  node without hybrid sync sees neither row nor actions, exactly as it never saw
  the control. `forceSync()` reports the run to the island at once, since a
  force sync may finish without a single SSE progress event, and a running sync
  keeps its pause action across SSE progress events. The delta-sync panel stays.

### Internal

- **The dashboard's full-page loading overlay is removed (#2096).**
  `setLoading()`, `this.isLoading`, the `#loadingOverlay` element and the `.loading-overlay` CSS rules never showed anything: the stylesheet hid the overlay with `display: none` and no code added the `active` class that would show it. The 24 `setLoading` calls in `app.js` and the `finally` blocks that held only a `setLoading(false)` are deleted. The `.loading-spinner` rule and the `status.loading` translation key stay, as inline spinners and settings fields still use them.
- **DeepSeek Harness is documented as another MCP client (#2112).** DSH's
  `dsh-mcp-client` speaks Streamable HTTP, and the service already serves MCP at
  `/mcp` from the same core as the stdio transport; `dsh/README.md` carries the
  profile row, the authenticated variant, the tool namespace `mcp__memory__<tool>`
  and the TLS limit (DSH cannot accept a self-signed certificate). Automatic
  retrieval and capture are not included: DSH 0.2.x has no shell hooks, tracked
  in #2111.
- **The DeepSeek Harness bundle ships a live functional test (#2116).**
  `dsh/tests/functional-live.mjs` runs six scenarios against a real service:
  project snapshot from a marker above the working directory, skip for a
  directory without a marker, decision capture with tags and type, `#skip`, the
  subagent default and a forced `#remember`. It deletes every memory it creates
  and stays out of the CI glob because it needs a running service.
- **`storage/sync/orchestrator.py` joins `GUARDED_MODULES` (#1146).**
  The apply reason in the "Applied event" and "not applied" log lines, which can carry the peer's envelope data or an exception text from `apply_remote_event()`, is wrapped with `_sanitize_log_value`. A sentinel test pins the wrapper.

## [13.0.0] - 2026-11-20

### Added

- **The status island now reports scheduled delta-sync cycles (#2003).**
  A node that syncs with a hub through delta sync showed nothing on the island, so a
  peer that kept failing looked the same as one that had never been configured.
  `checkSyncStatus()` now reports the `delta-sync` source from data it already loads:
  `ready` once every peer's last cycle succeeded, `error` naming the failing peer when
  one did not, and `pending` while a peer is still waiting for its first cycle. A
  completed cycle reported over SSE becomes a confirmation that steps back to `ready`
  after a few seconds. There is no busy state and no percentage: the server announces a
  cycle only when it ends. `error` follows the server's own `peer.health` verdict, so a
  cycle whose ontology exchange is retried next cycle (`incomplete`) does not turn the
  island red, and a cycle that is still running reads as `Syncing` instead of `Pending`.
  One peer's completion never covers another peer's error and settles to the peers'
  combined state, a configured but switched-off schedule reads `Disabled`, the
  failure is not dismissible because the next poll would report it again, and a
  confirmation refreshes what it settles to from every poll while it is on screen.
- **Document imports report to the status island (#2004, jilsnshah).**
  An import's progress was visible only while the Documents tab was open.
  `monitorUploadProgress()` now reports every `GET /api/documents/status/{upload_id}`
  answer to the island as its own row, `upload-<id>`, named after the file: waiting
  while `queued`, a percentage while `processing`, a confirmation that leaves by itself
  when `completed`, and the first server error, closable, when `failed` or when a
  `completed` import still carries errors (a batch where only some files or chunks
  were stored). Parallel imports are separate rows, and a single failed poll keeps the
  last state instead of reporting an error. The poll now stops only on `completed` or
  `failed`, so a batch that reaches 100% before it is marked completed still ends with
  a confirmation.
- **A manual backup now reports to the dashboard's status island (#2005, OnlineBunker).**
  `createBackup()` showed a "Creating backup..." toast that disappeared after five
  seconds while the request kept running, and a failure was only a toast too. The run
  now appears as the island's "Backup" source: busy without a percentage while
  `POST /api/backup/now` is in flight, a confirmation with the file name and size when
  it succeeds, and a dismissible failure with a retry action when it does not. The
  three toasts are gone; the island carries the whole run, and starting a backup
  from Settings closes the modal so the run, its result and the retry action stay
  visible (the island lives in the header, below the modal). Unsaved preference
  edits are stashed when the modal closes for a backup and restored when Settings
  reopens, so starting a backup no longer discards them. Only fields that differ
  from the saved preferences are stashed, so a choice saved while the backup runs
  (such as the header theme toggle) is not overwritten on the next save, and the
  stash survives overlapping Settings opens until the modal is visible.
- **Consolidation reports its progress to the dashboard (#2011).**
  `consolidate()` now owns the run's lifecycle for every caller (scheduler, HTTP API,
  MCP tool): it announces `consolidation_started`, a `consolidation_phase` when a phase
  that runs starts (relevance, clustering, associations, compression, forgetting,
  finalizing), and exactly one `consolidation_completed` per announced start, also
  when the selection is empty, the report carries errors (`success: false`), an
  exception is raised, or the call is cancelled. Events carry a `run_id`; the
  `time_horizon` and `success` fields of `consolidation_completed` are unchanged. The
  events go through an optional notifier given to `DreamInspiredConsolidator` (a no-op
  by default; the web application wires it to SSE), and a failing notifier never fails
  the run. The scheduler no longer sends its own completion. The status island shows a
  running consolidation as busy with the current phase as text (no percentage), and
  the end of an older run no longer clears a newer one that is still going.
- **Dashboard: a single memory can now be opened, bookmarked and shared by URL (#2065,#2046, Shivraj-G).**
  Opening a memory in the details modal left the address unchanged, so copying the URL could not reopen it and a refresh lost the selection, and Share copied the content text (or shared the bare dashboard URL). The modal now sets `?memory=<content_hash>`: opening that link, refreshing, or going Back/Forward reopens the memory, closing the modal restores the previous URL, and a missing or edited memory shows a clear message (an edit changes the content hash, so old links to it report not found). Share copies the direct link or passes it to the native share sheet; the previous text copy remains available as a new "Copy content" button.
- **A server that is a git checkout can follow release tags on its own (#2098).**
  A sync hub nobody logs in to falls behind, and `POST /api/server/update` pulls
  `origin/main` without a backup, which is not what a hub should run.
  `scripts/service/update_to_latest_release.sh` moves a checkout to the newest
  `vX.Y.Z` tag: online backup of `sqlite_vec.db` and `oauth.db`, checkout, reinstall,
  restart, health probe, and back to the previous revision if the install or the probe
  fails. Pre-releases are never picked and a checkout ahead of the newest release is
  left alone. `mcp-memory-update.service` and `.timer` run it daily, and
  `scripts/update_and_restart.sh` can start that unit on a hub over SSH when
  `MCP_HUB_UPDATE_SSH_HOST` is set. See "Following releases automatically" in
  `docs/deployment/systemd-service.md`.

### Fixed

- **Per-store credentials work on Cloudflare (closes #1915, tonydzi).** With the read paths
  and the hybrid sync queue confined to `store`, `CloudflareStorage` now sets
  `get_by_hash_is_store_scoped`, so a `read:<s>`/`write:<s>` credential is granted
  `memory_search`, `memory_list` and the other store-confined tools for that store, as on
  sqlite-vec, instead of being refused. Three gaps closed first. `store()` staged the Vectorize
  vector and R2 body, both keyed by content hash alone, before D1 rejected a duplicate row,
  so storing content that already lived in another store overwrote that memory's vector
  metadata; it now refuses an exact duplicate before staging, with the same message as
  sqlite-vec. Storing content whose D1 row is a tombstone in another store purged that
  tombstone and moved the hash into the caller's store; that is refused now too, with the same message, while
  re-storing content deleted from the same store works as before.
  `DELETE /api/memories/{hash}?store=` checked the hash in the store but then
  deleted unscoped; the delete itself now carries the store on backends that confine.
- **A failed scheduled consolidation was shown nowhere on the dashboard (#2006, dodoshell).**
  The scheduler sends `consolidation_completed` with the time horizon and whether the run
  succeeded, but the dashboard only refreshed its numbers on it. A finished run is now
  confirmed on the status island as its own "Consolidation" source for a few seconds,
  with the horizon in the text, and a failed run stays on the island until the reader
  closes it.
- **Keep long-operation dashboard failures visible (#2008, OnlineBunker).** Import submissions, forced sync, exports, document removal, bulk maintenance and server actions now leave dismissible status-island errors instead of five-second toasts. Explicit retries clear their own failure; if the optional island is unavailable, the error stays as a click-to-dismiss toast. Cross-mode upload retries clear matching file failures without clearing unrelated files, and accepted force-update retries keep Settings progress visible.
- **Starting a document upload no longer covers the dashboard with the loading overlay (#2009).**
  `handleDocumentUpload()` blocked the whole page with `setLoading(true)` although the
  status island already reports imports. It now reports the transfer to the island as a
  busy "Documents" source, disables the upload button while the request runs and ignores
  a second trigger. The overlay stays on the other `setLoading` call sites, which the
  island does not report.
- **The dashboard stays within the viewport on tablet widths (#2012).** The localized navigation could exceed the available row width between the mobile and desktop breakpoints; it now wraps at tablet widths, while the header keeps its compact icon controls so long translations do not force horizontal scrolling.
- **`between` month ranges across New Year are no longer inverted.** `time_expr="between november and january"` resolved each month to its most recent occurrence on its own, so the start landed after the end and `memory_search`, the HTTP time search and recall returned nothing. When a `between` range is still inverted after anchoring, the start now moves to the year before the end, the same rule yearless M/D ranges follow since #1347.
- **Directory ingestion silently ignored `memory_type` and `chunk_overlap` (#2040).**
  Calls to `memory_ingest` with `directory_path` did not parse `memory_type` or
  `chunk_overlap`, and `FileIngestionProcessor` did not accept them or configure
  loaders with them. As a result, all memories created during directory ingestion
  silently defaulted to `memory_type="document"` and the loader's default chunk overlap.
  The arguments are now propagated through `handle_ingest_directory` and configured on
  both loaders and created memory objects.
- **Document upload API swallowed 400 validation errors as 500 and leaked temporary files (#2041).**
  `POST /api/documents/upload` and `POST /api/documents/batch-upload` caught generic `Exception` without re-raising `HTTPException`, transforming client validation errors into 500 Internal Server Errors. Batch uploads that failed validation also orphaned temporary files created for preceding files. `HTTPException` is now re-raised and temporary files are cleaned up on failure.
- **The dashboard quick-search placeholder is readable in both themes.** It now
  uses the theme's muted text color instead of the browser default, which stayed
  a dark gray on the dark input background: `#92a6b8` on `#0a111b` is a 7.55:1
  contrast ratio, against 4.11:1 before. `opacity: 1` also stops Firefox from
  dimming the placeholder to 54% by default.
  Focusing the field also keeps the theme's surface now: `.search-input:focus`
  set a literal white background, which put the dark theme's light text and
  placeholder on white (2.51:1 for the focused placeholder, 6.9:1 after).
- **Character-based chunking no longer emits a duplicate trailing chunk.**
  `TextChunker._chunk_by_characters` (used by the CSV and JSON loaders) stepped back by the overlap even after a chunk had reached the end of the text, so it appended one extra chunk that was entirely contained in the previous one and stored the same tail twice. The loop now stops once a chunk reaches the end of the text.
- **Cloudflare analytics counted deleted memories (#2059).** On the standalone `cloudflare` backend, the timestamp query behind the memory growth, activity heatmap and activity breakdown endpoints (`_fetch_d1_timestamps()`) read every row of `memories`, tombstones included, so memories that had been deleted were still counted. Both of its statements, with and without a cutoff, now filter on `deleted_at IS NULL`.
- **Duplicate refusals no longer name the other store (closes #2060).** `content_hash` is
  unique across stores, so storing content that already exists in a different store is
  refused. The refusal used to say which store held it, which let a store-scoped credential
  learn store names that are often tenant or project names. It now says only
  `Duplicate content detected (exact match); already exists in another store`, on sqlite-vec
  and Cloudflare alike. The same-store message is unchanged. An operator can still find the
  row with `store="all"`.
- **Cloudflare search confined to a named store no longer comes back empty when a larger store's vectors are nearer.**
  Vectorize holds every store's vectors and `retrieve()` only dropped the other stores' matches after the query, so a small store next to a big one could get back few results or none. A named store now asks Vectorize for the full neighbour page, stops loading once `n_results` of its own matches are found, and the incomplete-recall warning reports how many candidates belonged to other stores.
- **Hub ONNX models failed past 512 tokens and embedding regeneration aborted on existing rows (#2073, #2074, @SalyyS1).**
  Pre-exported Hugging Face Hub models such as `intfloat/multilingual-e5-small` ship `tokenizer.json` with `"truncation": null`, so inputs longer than the position embedding table crashed ONNX Runtime with `BroadcastIterator::Init`, and `scripts/maintenance/regenerate_embeddings.py` used `INSERT OR REPLACE` on the `sqlite-vec` `vec0` virtual table, raising `UNIQUE constraint failed` whenever a row already had a vector. `_init_model` now enables truncation when unset using the model's usable sequence length (accounting for RoBERTa/XLM-RoBERTa/MPNet padding offsets and ignoring Hugging Face `model_max_length` sentinels), and `regenerate_embeddings.py` replaces vectors via per-row savepoints inside 10-row batch transactions.
- `delete_memories` fallback path validates time boundaries upfront with `parse_boundary()` and preserves sub-day timestamp precision (#2079).
- **`GET /api/search/similar/{content_hash}` returned 404 in multi-memory databases (#2083).**
  The endpoint passed the 64-character SHA-256 hex string to `storage.retrieve()`, running a vector similarity search instead of looking up the memory by primary key. When the database had more than one memory, the nearest vector match to the hex string almost never matched the target memory, causing the lookup to fail. The endpoint now calls `storage.get_by_hash()`, guaranteeing O(1) indexed retrieval and eliminating unnecessary embedding computation.
- **Natural language time search `between` ranges now preserve month years, accept `now`, and fall through on non-dates (#2086).**
  Queries with non-date words between `between` and `and` (such as "between Alice and Bob yesterday") returned `(None, None)` instead of falling through to match the relative date, failing time search queries with 400. In addition, explicit years following month names in the second position were truncated to bare month names and resolved to the current year, and `now` was rejected. Range extraction and `between` range parsing now keep complete endpoints with sentence punctuation tolerance, skip yearless re-anchoring when explicit month years are present, and fall through cleanly.
- Preserve sentence-ending punctuation (`.`, `!`, `?`) and sentence boundary detection in sentence-aware text chunking.
- **Directory ingestion accepts comma-separated extensions (#2092, @alksv1).** The documented `--extensions pdf,md` option previously skipped ordinary PDF and Markdown files. It now imports both file types, and repeating `--extensions` still works.
- **The dashboard's Update pulled `origin/main` whatever the update check compared against, and changed the checkout without a backup (#2100).** `POST /api/server/update` ran a hardcoded `git pull origin main`, while `GET /api/version/check` reads `MCP_UPDATE_GIT_REMOTE` and `MCP_UPDATE_GIT_BRANCH`, so an install that set them was told about one branch and updated from another. Both now resolve the remote and branch in one place, and the pull is `git pull <remote> <branch>` (default `origin main`). The update also backs up the database directly before the pull, after the confirm, dirty-tree and installer checks; the response names the backup in `backup_filename`. A backend without a local database file (Cloudflare) skips the backup and says so, and any other backup failure returns 500 without running `git pull`.
- **The HTTP compose file shipped a working API key that was printed in the docs (GHSA-xv2j-8j5x-m228, de3erve).**
  `tools/docker/docker-compose.http.yml` fell back to the literal `your-secure-api-key-here`
  when `MCP_API_KEY` was unset and published port 8000 on every interface, so a quickstart
  deployment accepted a key anyone could read in `tools/docker/README.md`. The compose file
  now has no default and refuses to start without `MCP_API_KEY`, and it publishes on
  `127.0.0.1` unless `HTTP_BIND` says otherwise. Independently of Docker, the HTTP server
  and the SSE / Streamable HTTP transports refuse to start when `MCP_API_KEY` equals one of the example values from this repository's
  documentation. `examples/start_https_example.sh` requires the variable instead of exporting
  the placeholder. **If you run the HTTP compose file without your own `MCP_API_KEY`, set one
  now** (`openssl rand -hex 32`) and treat the stored memories as exposed to your network.
  Deployments that reach the container from other machines need `HTTP_BIND=0.0.0.0`.

### Removed

- **BREAKING: five tools renamed to the `memory_*` prefix, old names removed (#2052).**
  `commit_session_legacy` is now `memory_commit_session`, `get_bootstrap_profile` is
  `memory_bootstrap_profile`, `get_onboarding_guide` is `memory_onboarding_guide`,
  `get_quarantined_memories` is `memory_quarantine_list` and `unquarantine_memory` is
  `memory_quarantine_release`. Arguments and stored data are unchanged. There is no
  alias layer, so prompts, tool allowlists and scripts that name an old tool must be
  updated; see `docs/MIGRATION.md`. The server instructions and the onboarding guide
  already use the new names. The descriptions of the store and retrieval tools now
  say when to use each one and which sibling to use instead.

  | Old name | New name |
  | --- | --- |
  | `commit_session_legacy` | `memory_commit_session` |
  | `get_bootstrap_profile` | `memory_bootstrap_profile` |
  | `get_onboarding_guide` | `memory_onboarding_guide` |
  | `get_quarantined_memories` | `memory_quarantine_list` |
  | `unquarantine_memory` | `memory_quarantine_release` |

  The old names are gone and no longer resolve. Clients must update.

### Internal

- Semantic dedup now reads its nearest neighbor through the same KNN pushdown retrieval uses (`MATCH` + `k` + `rowid IN`) instead of ranking the whole 24h window per store — ~4x faster on the SQL layer at busy window sizes (229 ms -> 58 ms at 20k rows), with the answer row verified identical to the scan (#2032).
- **Remote setup guide names a browser inspector for checking the endpoint (#2055).**
  The testing section of `docs/remote-mcp-setup.md` only had curl. It now points to
  Glama's hosted MCP Inspector for listing tools and running single calls, and says
  what that costs: the proxy sees the token and the traffic, and tool calls change
  real data.
- **CONTRIBUTING.md decides repeated unclaimed PRs (#2064).** The decision table had
  no row for an author who keeps opening PRs without claiming the issue. After a
  written warning on an earlier unclaimed PR, the next one is closed without review.
  The section also says that GitHub assigns only people who commented on the issue,
  so an assignment can wait for that comment.
- **Maintainer comments no longer block an automatic claim (#2068).**
  A maintainer settling an issue's scope in prose that reads like a claim or a
  withdrawal ("...no longer...") sent the next contributor's `/claim` on a free
  issue to manual confirmation. Maintainer comments now join the claim history
  only as explicit `/claim` commands, which collaborators may still use; the
  claiming contributor's own prose keeps its full meaning.
- **CONTRIBUTING.md says when an account is blocked (#2076).** The decision table
  stopped at "closed without review" for an author who had been warned. An author who
  opens another unclaimed PR after such a close now has it closed and the account
  blocked from the repository; the section spells out the sequence of pointer,
  warning, close and block.
- **A bot tells PR authors promptly what blocks their PR (#2077).** Open review
  threads, a conflict with `main` and a red changelog or tests-prove-fix check are
  named in one comment, once per item, usually within a couple of hours. The scan
  is a second step of the Merge Train job and adds no workflow runs. The 48-hour
  review reminder stays as the second stage.
- **`quality/onnx_ranker.py`, `server/handlers/graph.py`, `server/handlers/quality.py`, `storage/sync/bootstrap.py`, `web/api/configuration.py` and `web/api/documents.py` join `GUARDED_MODULES` (#1146).**
  The three remaining f-string logger calls are converted to lazy `%`-style; the quality handler's `error_msg`, the upload's `file_path`, the OAuth `client_id`/`auth_method` in the two configuration AUDIT lines and the bootstrap summary that carries the peer's watermark are wrapped with `_sanitize_log_value`; the graph handler reads its path, node and edge counts into named values before logging them. A sentinel test pins the wrapper requirement across the six modules.

## [12.11.0] - 2026-11-16

### Security

- **A per-store write grant could write to and supersede memories in another store through `memory_store` (GHSA-989p-hfjf-q97q, reported by [RISCON Labs](https://www.risconlabs.com), @RISCON-Labs).**
  With `auto_extract=true`, `handle_store_memory` stored the memory in the granted store but ran auto-capture without it. `AutoCaptureService.capture()`, `SessionHarvester._try_evolve()` and `MemoryService.evolve_memory()` took no `store`, so the extracted candidates were compared with the `default` store, replaced a similar memory there, or were inserted there. A client holding only `write:projectA` could overwrite `default`. The NLI contradiction check on store (`MCP_NLI_ON_STORE`, inline and background) had the same gap: it compared a memory with the `default` store whatever store it was written to, linked the two with a `contradicts` edge and reported the hit count to the caller. It also missed contradictions inside a named store for the same reason. Conflict detection on store, which runs on every write without any flag, compared the new memory with every store as well and tagged a near-identical memory in another store `conflict:unresolved`, with `contradicts` edges between the two; it is confined to the store of the write now. `store` is now passed down all of these paths, and `evolve_memory()` refuses a hash from another store by itself. Setting `MCP_AUTO_EXTRACT_DEFAULT=false` was never a mitigation: an explicit `auto_extract` argument wins. Affected: 12.4.0 to 12.10.0, on backends that confine by store (sqlite-vec, hybrid). On Cloudflare and Milvus a per-store grant never authorized these calls; there, auto-capture for a named store now stores candidates in that store without evolving existing ones.

### Added

- **The dashboard offers the `openai-compatible` quality provider (#1668, KshitijKasodkar).**
  The Quality tab and the environment listing offered `local, groq, gemini, auto, none`, so
  the provider behind Ollama, vLLM, MLX-LM, LiteLLM and `fm serve` could not be picked, and
  `MCP_QUALITY_AI_BASE_URL`, `MCP_QUALITY_AI_MODEL` and `MCP_QUALITY_AI_API_KEY` were not
  listed. They are now, with the API key masked like `MCP_MILVUS_TOKEN`. Gemini is no longer
  offered while `_score_with_gemini` raises `NotImplementedError`. Saving `openai-compatible`
  from the Quality tab is refused until the base URL and model are set, the same way `groq`
  needs `GROQ_API_KEY`, so the restart cannot come back to a server that fails validation.

### Fixed

- **Hybrid sync progress was shown nowhere on the dashboard (#2002, InlitX).**
  `handleSyncProgress()` and `handleSyncCompleted()` wrote the `sync_progress` and
  `sync_completed` events into a `#syncStatus` element that `index.html` no longer has,
  a manual sync raised one toast per progress event, and every finished sync raised one
  more. Hybrid sync now reports to the status island as its own "Cloud sync" source: a
  rising percentage while it runs, a confirmation that steps back to "Synced" when it
  ends, and a failure that stays until the next sync status. The ten-second
  `GET /api/sync/status` poll maps `synced`, `syncing`, `pending`, `error` and paused to
  the island without overwriting a measured percentage or a confirmation, and a backend
  without hybrid sync reports nothing.
- **The session-start hook reported every install as 10.13.0 (outdated) (#2019).**
  `readLocalVersion()` in `claude-hooks/utilities/version-checker.js` took the first
  `__version__` literal in `__init__.py`, which is only the fallback for a missing
  `_version.py`. It now reads `_version.py` first and keeps `__init__.py` as the
  fallback.
- **The dashboard status island labeled its reconnect action "Refresh" (#2010,#2022 Shivraj-G).**
  The island was built without catalog keys of its own, so it borrowed `analytics.refresh`,
  `manage.ontology.column.detail` and `modal.close`. The reconnect action therefore read
  "Refresh" instead of "Reconnect", and the connection row in the panel had no name. The
  island now has its own keys (`island.reconnect`, `island.details`, `island.dismiss`,
  `island.source.connection`) in all eleven catalogs, and the connection row is named
  "Live updates".
- **`scripts/maintenance/sync_status.py` no longer carries Cloudflare credentials.** It fell back to a hardcoded API token, account ID and D1 database ID when the environment did not set them, so the token sat in the public repository since January. The fallbacks are gone and the script exits with a clear message naming the missing variables. CI now runs gitleaks over each pull request's own commits, and the pre-commit hook scans staged changes when gitleaks is installed.
- **`time_expr="day before yesterday"` now selects the day before yesterday.** `parse_time_expression` matched the word "yesterday" inside the phrase and returned yesterday's window, so `memory_search`, the HTTP time search and recall silently returned the wrong day. `extract_time_expression` also left "day before" in the search text. Both now treat the whole phrase as two days ago, with or without a daypart.

### Internal

- **A request to take over an assigned issue went unnoticed, and so did a claim with a condition attached (#2020).**
  On #1668 a contributor wrote "I would like to take this if ..." on an issue whose
  assignee had been silent for a week. `Claim Pending` logged "comment is not a claim":
  the phrase had to end its clause, and an assigned issue was never labelled anyway. A
  claim followed by `if`, `unless` or `once` now counts, and a prose claim on an issue
  assigned to someone else gets `claim-pending`. The assignee's own comment and a bare
  `/claim` do not. A declined takeover leaves the label for manual removal.
- **`storage/mixins/retrieve.py` and `storage/shared.py` join `GUARDED_MODULES` (#2026, part of #1146, massimiliano1991).**
  In `retrieve.py` the two f-string logger calls (result count with the sanitised
  query, result count with the tag list) are lazy `%d`/`%s` calls, the tag list goes
  through `_sanitize_log_value` as `storage/mixins/delete.py` already does, and the
  tag count and a rejected tag's type name are read into their own names before they
  are logged. In `shared.py` the `exc` of `_safe_json_loads` is wrapped: the text it
  parses is the `metadata` column read back off a row. A sample test pins the three forms.
- **`consolidation/consolidator.py`, `decay.py`, `health.py`, `insights.py`, and `scheduler.py` join `GUARDED_MODULES` (#1146).**
  All f-string logger calls are converted to lazy `%`-style; memory hashes (`content_hash`), exception values (`e`, `exc`, `errors`, `msg`) and config paths (`db_path`) are wrapped with `_sanitize_log_value`; ternary message selects are split into plain `if`/`else` branches; `insights.py` gains the `_sanitize_log_value` import. A sentinel test pins the wrapper requirement for content hashes, exception values, and f-string logger calls across the five modules.
- **`web/api/health.py` sanitizes its logged exception (#1146).**
  When the embedding integrity check behind `/api/health/detailed` fails, the
  exception is now passed through `_sanitize_log_value`, like the same message
  in `utils/health_check.py`, so a newline in it cannot forge a log line. The
  module is added to `GUARDED_MODULES`.

## [12.10.0] - 2026-11-14

### Security

- **The OAuth authorize page did not say who was asking, and could hand out `admin` (GHSA-w8p9-5v6q-h9ch, reported by @hgrgr).**
  With `MCP_DCR_REGISTRATION_KEY` unset, anyone could register a client with their own
  redirect URI and send the owner a link to the owner's own authorize page. The page asked
  for the API key and showed nothing else, so a third party's request looked exactly like a
  Claude.ai reconnect, and the resulting token could carry `read write admin`. The page now
  shows the redirect host, the self-reported application name (unverified) and the scope
  that will be granted, it cannot be framed, and redirect URIs containing backslashes,
  whitespace or control characters are refused. Upgrade if you run OAuth with open
  registration, which is the Claude.ai connector setup.
  **Behaviour change:** the `admin` scope is granted only to a client that declared `admin`
  in a registration gated by `MCP_DCR_REGISTRATION_KEY`. A client that obtained `admin`
  through open registration, or through a gated registration that named no `scope`, now
  gets `read write`; to get it back, register again with the registration key and
  `"scope": "read write admin"`. A refresh that asks only for `admin` on such a client is
  refused with `invalid_scope`.
  **Cleanup:** a client registered with an `admin` ceiling while registration was open keeps
  that ceiling in the store and can hold `admin` again if the key is set later. Review with
  `memory oauth list-clients` and remove what you do not recognise with
  `memory oauth delete-client <client_id>`.

### Added

- **Semantic dedup can supersede an updated fact instead of dropping it (#1938).**
  A changed fact is often phrased almost exactly like the one it replaces, so the
  default dedup check (cosine 0.85, 24 h) refused the write and left the old value
  as the only one retrieval could return. `MCP_SEMANTIC_DEDUP_MODE=supersede`
  stores that update and marks the matched memory `superseded_by` the new hash,
  the same lineage `memory_update` writes. A near-identical match (cosine at or
  above `MCP_SEMANTIC_DEDUP_NEAR_IDENTICAL_THRESHOLD`, default 0.97, or the same
  text once whitespace and case are collapsed) is still rejected. The default
  mode stays `reject`, so nothing changes until the setting is opted in. Store
  responses name the outcome: `deduplicated` with the existing hash, or
  `superseded` with the old hash, on the service, REST and MCP paths.
- **The dashboard's Manage tab shows one section at a time (#1973, shu-chen-dot-ca).**
  Bulk Operations, Tag Management and Ontology were stacked on one page, so on a store
  with many tags the Ontology section sat below the whole tag table. The tab now has
  sub-tabs (Bulk Operations, Tags, Ontology) that show only the chosen section, work
  with the arrow, Home and End keys and a screen reader, and are translated in all
  eleven catalogs. Opening the Manage tab starts on Bulk Operations.
- **The browser demo offers a prompt that lets a coding agent set up a trial (#1985).**
  The demo at mcpmemory.services/demo/ ended with an install command. It now also shows a
  prompt for Claude Code, as visible text with a copy button: the agent asks before it
  acts, installs the service into one new folder, proves a store and search round trip
  with `memory status --deep`, and registers the server as `memory-trial` with its own
  `MCP_MEMORY_BASE_DIR` and `MCP_MEMORY_SQLITE_PATH`, so an existing installation and its database are not touched.
- **The browser demo reports what it is doing in one status capsule, and the agent prompt opens in Claude Code (#1999).**
  The capsule at the top of the demo card shows the real start-up steps, each store and
  each search, and keeps an error with a retry on screen until it is handled. The model
  download used to show "100%" from the first chunk when the server sent no
  `Content-Length`; a percentage now needs a real total. A failed store or search no longer
  leaves its button disabled, and Enter no longer stores a memory several times. The trial
  prompt gains "Open in Claude Code" (`claude://code/new?q=`, built from the visible text)
  and a copy-and-open entry for ChatGPT.
- **The dashboard shows its connection state in a status capsule in the header (#2000).**
  The "Connected" badge was a fixed overlay in the bottom right corner that covered content
  on narrow screens, said "Connected" before the event stream was open, and showed
  "Unknown" when the server refused the stream. It is replaced by a capsule in the logo
  row (`web/static/status-island.js`) that reports connecting, connected, disconnected with
  a reconnect action, and "Authentication required". The capsule keeps one entry per named
  source and shows the most important one, an error before work in progress before a
  confirmation, so further sources (sync, imports, consolidation, backup) can report to it
  without covering each other's failures. It adds no catalog keys.

### Fixed

- **The dashboard's type-only search filter always failed with "Filter search failed" (#1971).**
  Choosing a content type with no query, tag or date asked `GET /api/memories` for
  `page_size=1000`, above the route's cap of 100, so the request was a 422. It now passes
  the type to the server and pages through the result 100 at a time, so a type with more
  than 100 memories is listed in full.
- **The Memory Types chart heading was cut short in German, Spanish, French, Japanese and Korean (#1993).**
  Those five catalogs defined `analytics.memoryTypes` twice. The second entry, a short
  "Memory Types" label left over from the Knowledge Graph translations, came later in the
  file, and `JSON.parse` keeps the last of two equal keys, so the dashboard showed it
  instead of "Memory Types Distribution". The leftover entry is gone, and
  `tests/web/test_i18n_catalog_parity.py` now fails on any key a catalog defines twice.
  It replaces five tests that asserted the duplicate was still there.
### Internal

- **A search summarization test passed only where anonymous access was switched on (#2014).**
  `test_http_mcp_round_trip_with_read_scope` overrode `require_read_access`, but `POST /mcp`
  depends on `get_current_user` and checks the scope per tool call. The request was therefore
  authenticated by the environment: as anonymous "read write" in CI, which sets
  `MCP_ALLOW_ANONYMOUS_ACCESS=true`, and not at all elsewhere, where eight cases failed with
  `authorization_required` and took `scripts/pr/pre_pr_check.sh` down for any change under
  `src/`. The test now overrides the dependency the route uses, so it runs with the read-only
  user its name promises, in every environment.
- **`auto-assign` alone opts an issue into `/claim`, and a claim written in prose is told the command (#2015).**
  Automatic assignment needed `good first issue` as well, so a bug with a settled scope stayed
  on the manual path. On #1998 a contributor waited three hours for a go-ahead and someone
  else opened a pull request in that window. `scripts/ci/mark_claim_pending.py` now takes the
  `auto-assign` label as the maintainer's approval on any issue. A prose claim on such an
  issue gets one reply per person naming the command; prose still does not assign. The claim
  matcher also accepts "this one", "this issue", a trailing "too" or "as well" and "I would
  like to take this", which is how the two claims on #1997 and #1998 were worded and why
  neither was labelled `claim-pending`.
- **`config/oauth.py` and `config/ontology.py` log with lazy `%`-style arguments (#1146).**
  The `ValueError` that `validate_oauth_configuration()` raises at import time
  carries `MCP_OAUTH_ISSUER` and a key path verbatim, and the base-type names
  parsed from `MCP_CUSTOM_MEMORY_TYPES` are logged as given: both are wrapped in
  `_sanitize_log_value`. The JWT algorithm and the three counts go as `%s`/`%d`
  arguments. Both modules are added to `GUARDED_MODULES`.
- **`storage/milvus_graph.py` and `models/ontology.py` log without bare outside values (#1146).**
  The `exc` of the `except Exception` blocks around the pymilvus calls, and the
  caller-supplied relationship type logged when it fails validation, are wrapped
  in `_sanitize_log_value`, as the entity-link blocks of the same module already
  did; the hop list in `find_shortest_path` is renamed so the guard no longer
  reads it as a file path. The f-strings in `load_custom_memory_types` become
  lazy `%s`/`%d` arguments with the same text. Both modules are added to
  `GUARDED_MODULES`.
- **`web/oauth/discovery.py` and `web/oauth/storage/factory.py` log with sanitised lazy `%`-style arguments (#1146).**
  `oauth_authorization_server_metadata()` and `create_oauth_storage()` now pass
  `_sanitize_log_value()` to `%s` instead of f-strings, and both modules are added
  to `GUARDED_MODULES`.
- **`consolidation/quarantine.py` and `consolidation/relationship_inference.py` log without bare outside values (#1146).**
  The `content_hash[:8]` prefix in the quarantine, unquarantine and background
  check messages goes through `_sanitize_log_value`, as `storage/hybrid.py`
  already does for the same slice; the belief-challenged message and the four
  confidence/threshold messages of the relationship inferrer become lazy
  `%s`/`%.2f` arguments with the same text. Both modules are added to
  `GUARDED_MODULES`.
- **Clear the remaining five `Check 6.5` f-string logger modules and guard `self.logger` calls (#1146).**
  `config/documents.py`, `consolidation/associations.py`, `storage/migration_runner.py`,
  `sync/litestream_config.py`, and `utils/directory_ingestion.py` now use lazy `%`-style
  logger arguments with `_sanitize_log_value()` around migration names, error messages,
  config paths, and ingested filenames. All five join `GUARDED_MODULES`, and
  `test_log_injection_guard.py` now inspects `self.logger.<level>()` calls alongside
  module-level `logger` and `logging`.

## [12.9.0] - 2026-11-13

### Added

- Add an adjustable minimum-use filter to dashboard tag management, defaulting to tags used at least twice.
- **REST API and dashboard section for the ontology overlay (#1897, phase 5).**
  `GET /api/ontology` returns the merged memory types, relationships, type patterns and
  retention periods, plus the stored overlay rows. `POST`/`PUT`/`DELETE` routes under
  `/api/ontology/` add and remove memory types, retention periods, relationship types and
  type patterns through the same storage methods, so writes are validated and synced the
  same way. Writes need the global `write` scope, since the ontology is shared by every
  store. The dashboard's Manage tab gets an Ontology section to add memory types, set
  retention periods and remove stored entries.
- **The ontology overlay syncs between sqlite_vec nodes through the hub (#1897, phase 2).**
  With `MCP_SYNC_EVENTLOG` on, every overlay write (memory types, retention, relationship
  types, type patterns) records an `ontology_upsert` or `ontology_delete` sync event keyed
  `ontology:<kind>:<key>`. Peers resolve them per key by HLC, as they do memory events, and
  write the winning row. `/api/sync/capabilities` advertises `ontology_sync`; the feed
  (`GET /api/sync/events?events=memory|ontology|all`), push and baseline carry ontology events
  only to a peer that advertises it, so an older peer keeps syncing memories without
  stalling on an op it does not know. The first cycle with a capable peer exchanges the
  ontology events both cursors had already passed. If that exchange fails, the peer's
  cycle shows as `incomplete` and the exchange is retried, while memories keep syncing.
  Malformed ontology events are skipped, not retried.

### Fixed

- Delta sync restores the recreated memory's fields before merging later metadata edits, regardless of delivery order.
- **A "from … to …" recall range kept only the start (GPT-AGI).** `from January to March` and `from 2024-01-01 to 2024-03-31` were read as the first month or the first day. They now cover the whole window, the same way `between … and …` already did. A from/to phrase that is not a date still falls through, so `from Alice to Bob yesterday` stays yesterday. A month name with a year keeps that year (`from January 2024 to March 2024`), `to now` ends today, and a window whose start comes after its end (`from march to january`) keeps the previous single-month reading.
- **Dashboard update failed in pip-less uv environments after `git pull` had already moved the checkout (#1943).**
  `/api/server/update` now resolves the installer for the running interpreter before `git pull`. It uses
  `python -m pip` when pip is importable. Otherwise it uses `uv pip --python <interpreter>`, taking the uv that
  launched the server (`$UV`) or else uv on PATH. If neither is available, it refuses with a clear error and
  leaves the checkout unchanged.
- **Dashboard logged `THREE.WARNING: Multiple instances of Three.js being imported` on every load (#1944).**
  The import map pointed `three/webgpu` at esm.sh's bundled build, which embeds its own copy of
  three's core next to the one `three` loads. It now maps `three/webgpu` to the unbundled build and
  maps the `three/build/three.core.js` specifier it imports to the same module `three` uses, so one
  core is loaded. The import map's CSP hash in `web/app.py` is updated to match.
- **Cloudflare tag deletes treated `%` and `_` in a tag as wildcards and deleted memories that did not have the tag (#1948).**
  `delete_by_tags`, `delete_by_timeframe` and `delete_before_date` built their D1
  `tags LIKE ?` patterns from the raw tag, so deleting the tag `%` deleted every memory
  with two or more tags, and `snake_case` also deleted a memory tagged `snakeXcase`. The
  patterns are escaped now and carry `ESCAPE '\'`, as the sqlite-vec deletes and the
  Cloudflare exact-content search already do.
- **The `cascade`/`llm` NLI backends no longer hide their heuristic fallback.**
  With no LLM provider configured, or on an unparseable/failed LLM response,
  the classifier silently returned heuristic verdicts while `degraded`
  stayed `false` — a harness or quarantine report then read as a clean LLM
  run. All three fallback paths now set `degraded`, matching the
  transformers backend.
- **Milvus updates no longer embed the content between the read and the upsert**
  (#1966). `update_memory_metadata` (and so `update_memory`) and
  `update_memories_batch` read the stored vector with the row and write it back,
  as `mark_superseded_batch` already did; only a row whose vector does not come
  back is re-embedded. `update_memory_versioned` embeds the new content before it
  reads the old row. The window between the read and the whole-row upsert is now
  two round-trips with no embedding call in it; it is not closed, since pymilvus
  has no conditional upsert, and that limit stays documented.
- **Avoid false sentence breaks at content chunk-window edges (#1975).** A truncated
  window no longer treats its artificial end as punctuation; a fitting URL, version,
  or decimal remains whole when the next real boundary is a word break.
- **mcpmemory.services told readers to install without the embedding runtime, and hid its navigation on phones (#1983).**
  The home page, the browser demo, the remote MCP tutorial and the Open Graph card showed
  `pip install mcp-memory-service`, which has no ONNX runtime, so semantic search falls back
  to hash embeddings. They now show `pip install "mcp-memory-service[sqlite]"`, as the
  language pages already did. Below 880px the main navigation was `display:none` with no
  replacement; it wraps into its own row. The hero console was empty without JavaScript and
  now has its first example in the HTML. "OAuth 2.0" is corrected to 2.1, "Cost: $0" and
  "100% local" are reworded. The pages gain JSON-LD, the tutorial's canonical and sitemap
  entry use the extensionless URL Cloudflare Pages redirects to, and the home page's first
  load drops from 2,837 to 535 KiB because the loop video loads only while visible.
- **Milvus dropped the store a memory was written to and served it from any store (#1879, massimiliano1991).**
  The collection had no `store` field, so `store()` and `store_batch()` discarded the
  value, and `get_by_hash`, `update_memory_metadata` and `delete` found a memory whatever
  store the caller named. New collections get a `store` field (default `"default"`), the
  three hash-addressed calls are confined to it, and every upsert writes the row's own
  store back, so an update or a versioned update never moves a memory to `"default"`.
  A collection created before this has no field to confine on: there a named store is
  refused with one warning per instance (`None`, `"all"` and `"default"` are served as
  before), and the collection has to be recreated to pick up confinement, as for
  `content_lower`. `get_by_hash_is_store_scoped` stays `False`: search and listing still
  ignore `store` on this backend.
  A confined `delete` whose filter removes nothing (the row was deleted, or re-stored
  elsewhere, between the read and the delete) now reports "not found" and leaves the
  access record and graph edges alone, instead of removing them and reporting success.
  A scoped update is confined within one client only: it is not race-safe across clients
  sharing a collection, since a row re-stored elsewhere while the update is in flight is
  written back by the unconditional upsert (the cross-client guard is a separate issue).
  `update_memories_batch` and `mark_superseded_batch` now skip soft-deleted rows, as
  `get_by_hash` does, instead of writing them back and counting them as updated.
- **`/api/server/status` no longer discloses host details below admin scope
  (GHSA-hm53-3f6c-cm5h).** Process ID, OS, kernel and Python version are now
  returned to admin callers only; read-scoped and anonymous callers get
  version, uptime and timestamp. The dashboard shows `-` for those fields
  without admin scope.
- **MCP prompts refuse store-restricted tokens (GHSA-wpp8-2qcw-x4pc).**
  `prompts/get` applied no scope check, so a `read:<store>` token could read
  other stores' memories through `knowledge_export` and `memory_analysis`
  (tag search spans every store) and the `default` store through the other
  prompts. Prompts now require a global `read` scope, like MCP resources.

### Removed

- **Dashboard: removed the System Maintenance placeholders (#1974).** The Manage tab
  showed "Optimize DB" and "Rebuild Index" buttons that were disabled and, behind them,
  only answered "not yet implemented". The section, its handlers, its strings in all
  eleven catalogs and the `optimize_db` / `rebuild_index` branches of
  `POST /api/manage/system/{operation}` are gone; the route now answers both with the
  400 for an unknown operation. `cleanup_duplicates` is unchanged.

### Internal

- **`quality/ai_evaluator.py` logs with lazy `%`-style arguments (#1146).**
  Its four multi-line f-string logger calls in the DeBERTa / MS-MARCO
  fallback path now pass the scores (`%.3f`), thresholds and decision (`%s`)
  as arguments. They were invisible to the line gate and only the AST scan
  caught them. The module is added to `GUARDED_MODULES`.
- **`server/client_detection.py` logs with lazy `%`-style arguments (#1146).**
  When reading the parent process's command line fails, the error is now
  passed through `_sanitize_log_value` instead of an f-string, so text from
  another process cannot forge a log line. The module is added to
  `GUARDED_MODULES`.
- **`utils/content_splitter.py` logs with lazy `%`-style arguments (#1146).**
  The two logger calls in `split_content()` and `validate_chunk_lengths()` now
  log integer character counts and chunk indices via `%d` instead of f-strings,
  and the module is added to `GUARDED_MODULES`.
- **`embeddings/external_api.py` logs with lazy `%`-style arguments (#1146).**
  Its two f-string logger calls now pass their values as arguments. The API
  URL and model name, read from `MCP_EXTERNAL_EMBEDDING_URL` and
  `MCP_EXTERNAL_EMBEDDING_MODEL`, go through `_sanitize_log_value`; the
  embedding dimension and batch size are logged with `%d`. The module is added
  to `GUARDED_MODULES`, with `api_url` in `EXTERNAL_NAMES` and `model_name`
  listed for this module only, so dropping either wrapper fails the test.
- **`ingestion/chunker.py` logs with lazy `%`-style arguments (#1146).**
  Its one f-string logger call now passes the chunk and character counts as
  `%d` arguments. `chunker.py` and the already clean `registry.py` join the
  five loaders in `GUARDED_MODULES`, so every module in `ingestion/` that logs
  is now held by the log-injection ratchet. `resolved_path`, the registry's
  canonical form of the caller's path, is added to `EXTERNAL_NAMES`.
- **`quality/metadata_codec.py` logs with lazy `%`-style arguments (#1146).**
  Its two f-string logger calls now pass their values as arguments: the part
  count of a malformed quality-metadata CSV string with `%d`, and the decode
  error through `_sanitize_log_value`. The module is added to
  `GUARDED_MODULES`, so the log-injection ratchet keeps it clean.
- **`server_impl.py` logs with lazy `%`-style arguments (#1146).**
  Its four f-string logger calls each spanned lines, so the line gate never
  saw them and only the AST scan did. The Milvus URI and collection name read
  from the environment are wrapped in `_sanitize_log_value` on both the eager
  and the lazy init path; the caller-provided storage class name and the
  unresolved-conflict count go as `%s` arguments. The module is added to
  `GUARDED_MODULES`.
- **`api/sync_wrapper.py` logs with lazy `%`-style arguments (#1146).**
  When a wrapped call from the code-execution API fails, the exception is now
  passed through `_sanitize_log_value` instead of an f-string, so error text
  that echoes a caller's query or content cannot forge a log line. The module
  is added to `GUARDED_MODULES`.
- **`utils/system_detection.py` logs with sanitised lazy `%`-style arguments (#1146).**
  The three exception logger calls in `_get_system_memory()`, `_check_cuda_available()`,
  and `_check_mps_available()` now pass `_sanitize_log_value(e)` to `%s` instead of
  f-strings, and the module is added to `GUARDED_MODULES`.
- **`utils/cache_manager.py` logs with lazy `%`-style arguments (#1146).**
  Its f-string logger calls now pass their values as arguments. The backend
  name, the `backend:path` cache key and the caller's context label go through
  `_sanitize_log_value`, as the same cache lines in `mcp_server.py` already do;
  call counts and storage IDs are logged with `%d`, init times with `%.1f`.
  The module is added to `GUARDED_MODULES`, so the log-injection ratchet keeps
  it clean.
  The ratchet's lazy scan treats `context_label` as outside data everywhere, and
  `backend` in this module only (`self.backend` is internal in the PDF loader
  and `reasoning/nli.py`), so dropping either wrapper fails the test.
- **`utils/debug.py` logs with lazy `%`-style arguments (#1146).**
  `exact_match_retrieve()`, which backs the `exact_match_retrieve` MCP tool,
  logged the backend's exception through an f-string. A backend error that
  echoed the caller's content could forge a second log line. The error now
  goes through `_sanitize_log_value`, and the backend class name is a `%s`
  argument. The module is added to `GUARDED_MODULES`.

## [12.8.0] - 2026-11-10


### Added

- **The `transformers` NLI backend now exists and runs on ONNX Runtime (#1848).**
  `MCP_NLI_BACKEND=transformers` used to answer `neutral 0.0` with a
  "not implemented" warning; it now classifies through the spec's
  `cross-encoder/nli-deberta-v3-small` loaded from the model repo's own ONNX
  weights (`onnx/model.onnx` fp32 by default, quantized variants via
  `MCP_NLI_ONNX_FILE`), using only `onnxruntime`, `tokenizers` and
  `huggingface_hub` — torch and transformers are not on the inference path.
  Batch classification goes through one session call; any load or inference
  failure degrades to the heuristic for that call with one bounded warning.
  No default changes: the backend stays opt-in.
- **Export entity graph to a Markdown vault (`scripts/maintenance/export_entity_vault.py`, #1856, minaamulhaq).**
  Generates an Obsidian-compatible Markdown vault from the memory entity graph with
  one page per entity, YAML frontmatter, extractive summaries, ranked chunk quotes,
  `[[entity_id]]` wikilinks to related entities, and an `index.md` grouped by type.
  Extracts `get_entity_detail` and extractive summary logic in `server.handlers.graph`
  for reuse while preserving store scoping and deleted memory filters.
- **Custom memory types can live in the memory database, without a restart (#1897, phase 1).**
  Migration 022 adds an `ontology_entries` table. `SqliteVecMemoryStorage.add_memory_type()`
  and `remove_memory_type()` write to it, and the entries are merged after the built-ins and
  `MCP_CUSTOM_MEMORY_TYPES`. The overlay only adds: it cannot replace or re-parent an existing
  type. Every write bumps `ontology_version` in `metadata`, and processes sharing the database
  file poll that counter (at most once per second) and reload their ontology caches when it
  changes. The table is local to sqlite_vec for now. It is not synced through the hub and not
  carried by Cloudflare, so multi-node setups still need `MCP_CUSTOM_MEMORY_TYPES`.
- **Retrieve memories by exact content hash through `memory_search` (#1911).**
  `content_hash` performs a store-scoped direct lookup instead of text search, and
  misses return no results. An allowlist rejects `query` and unsupported search
  arguments rather than ignoring them. Text queries, including hash-shaped strings,
  are unchanged.
- **Interactive Knowledge Graph focus mode on click (`src/mcp_memory_service/web/static/app.js`, #1855, itxmjr).**
  Add interactive click-to-focus neighborhood mode in both 3D ForceGraph and 2D D3 graph
  visualizations. Single-clicking a node highlights its direct connections and fades
  distant nodes and edges across three visual tiers. Introduces a floating inspector HUD
  with connection grouping by relationship type, quick neighbor pivoting, and full memory
  detail launching, with smooth Escape key and canvas background dismissal.
- **Relationship types and inference type patterns can live in the memory database (#1897, phase 3).**
  `SqliteVecMemoryStorage.add_relationship_type()` / `remove_relationship_type()` store a
  relationship with its `valid_patterns` and symmetry as a `relationship` row in
  `ontology_entries`, and `set_type_pattern()` / `clear_type_pattern()` store the base-type
  pairs relationship inference maps to a relationship (`type_pattern` rows). Both merge after
  the built-ins and only add: built-in relationships, their patterns and the built-in pairs
  cannot be replaced. `validate_relationship`, `is_allowed_pair` and
  `is_symmetric_relationship` read the merged set, and the inline `type_patterns` dict moved
  to `TYPE_PATTERNS` in `models/ontology.py`. `has_entity` is now a proper entry in
  `RELATIONSHIPS`; type patterns cannot name it, since its target is an entity key.
- **Retention periods for custom memory types, stored in the memory database (#1897, phase 4).**
  A base type added through the ontology overlay had no key in `retention_periods`, so its
  memories decayed on the 30-day fallback. `SqliteVecMemoryStorage.set_retention()` and
  `clear_retention()` store a period (1..3650 days) as a `retention` row in `ontology_entries`,
  and the decay calculator uses it for any type the consolidation config does not name.
  Subtypes without their own entry inherit their parent's period. The overlay only fills gaps:
  built-in periods and `MCP_RETENTION_*` overrides still win, and `set_retention()` refuses
  those types. Like the rest of the overlay, the rows are local to sqlite_vec for now.

### Fixed

- **A search could erase metadata written while it ran (#1464).** After `retrieve()` the access write-back replaced the whole stored metadata JSON with the snapshot it had read, so a key that `update_memory_metadata()` committed in between (for example a `reviewed` flag set via `memory_update`) was lost without an error. The sqlite-vec and Cloudflare write-backs now `json_set` only `access_count`, `last_accessed_at` and `access_queries` into the stored JSON and keep every other key. Stored metadata that is not a JSON object is treated as `{}`, as on read.
- **Cloudflare keeps a `store` per memory and confines hash-addressed operations to it (#1878, part of #1683).** D1 had no `store` column, so `get_by_hash`, `update_memory_metadata` and delete-by-hash accepted `store` and looked the memory up by `content_hash` alone. An existing D1 database now gets `store TEXT NOT NULL DEFAULT 'default'` on startup, which fills every existing row with `"default"`; the check runs on `PRAGMA table_info`, so a database that already has the column is left alone. `store()` writes the store it is given, and the three hash-addressed paths add `AND store = ?`, so a memory in another store is reported as not found and its D1 row, vector and R2 object stay untouched. `None` and `"all"` stay unscoped, and restoring a tombstone keeps the row's store. `get_by_hash_is_store_scoped` stays `False` for now: the server also grants per-store credentials `memory_search` and `memory_list` on that flag, and the Cloudflare read paths (`retrieve`, `recall`, `get_all_memories`, `count_all_memories` and others) still ignore `store`, so store-scoped credentials keep being refused on Cloudflare until those reads are confined too.
- **`RemoteHTTPStorage` confines `get_by_hash`, `update_memory_metadata` and delete-by-hash to `store` (#1879, part of #1683).** `/api/sync/capabilities` now advertises `store_scoped_access`, taken from the server storage's `get_by_hash_is_store_scoped`. The HTTP client reads it when it initializes (and on each sync handshake) and sends a named store as the `store` query parameter, so a memory in another store comes back as not found. A peer that does not advertise the field (every server before this release) ignores the query parameter, so against it a call naming a store is refused without a request and logged once per peer. **Upgrade the hub before the clients:** once a caller passes a named store to an HTTP peer, an older hub refuses every such call. `None`, `"default"` and `"all"` keep working against an older hub: `"default"` is not sent because the server resolves a missing `store` to `"default"` itself, and `"all"` is passed through for reads.
- **A restore the sync queue dropped after `max_retries` stayed off Cloudflare (#1890, massimiliano1991).**
  `force_sync` protected every hash with a remote tombstone, so a restored row was never
  pushed unless someone resolved the conflict by hand. A row stored after the tombstone
  it conflicts with is now pushed through `store_if_tombstone_matches`; a local edit
  racing a remote delete is still kept and reported as a conflict. The row is read again
  around the upload, so one deleted while `force_sync` runs stays deleted on both sides.
- **The dashboard and its static files are served with `Cache-Control: no-cache` (#1892).** Browsers kept running a stale `app.js` after an upgrade because nothing told them to check for a newer copy. They now revalidate every request against the ETag and get a `304` when the file is unchanged.
- **Sync failures logged an empty reason whenever the exception carried no message (#1899, #1893, qwist1233-cpu).**
  `str(exc)` is empty for most httpx timeout and transport errors, so a line like
  "Delta-sync capability probe failed for peer hub: " ended at the colon and left no
  trace of what went wrong. The remote-HTTP request path, the startup capability probe
  and the sync cycle now log the exception class next to the message.
- **A memory type the node did not know was overwritten with `observation` on read (#1897).**
  `Memory()` coerced unknown types in its constructor, which also runs when storage
  hydrates a stored row. A node without a peer's custom type (`MCP_CUSTOM_MEMORY_TYPES`
  differs per process) turned the type into `observation` and wrote that back on the next
  update. The coercion now happens only where a new memory is written, through
  `coerce_memory_type()`, and the #843 warning in the store response is unchanged.
  Merging custom subtypes also no longer extends the built-in `TAXONOMY` lists in place,
  so a subtype removed from the env var stops validating after `clear_ontology_caches()`.
- **Restore dashboard time-of-day cues (#1907).** Memory cards and document groups once again show the eight local time-of-day icons removed during emoji cleanup, alongside the clock time.
- **Detected conflicts could not be listed, resolved or cleaned up on the hybrid backend (#1910, reported and diagnosed by mbreitkreuz).**
  Hybrid stores through its sqlite-vec primary, which detects conflicts and tags both
  memories `conflict:unresolved`, but hybrid did not delegate `get_conflicts()`,
  `resolve_conflict()` or `reconcile_conflict_tags()`, so the base defaults applied:
  `memory_conflicts` and `/api/conflicts` found nothing, `memory_resolve` and
  `/api/conflicts/resolve` answered "not supported", and the `maintain` conflict steps
  reported 0 conflicts and `{"supported": false}`. The three methods now run on the
  primary, like `mark_superseded_batch()`.
- **Cloudflare read paths honor `store` (part of #1915, tonydzi).** `retrieve`, `recall`, `get_all_memories`, `count_all_memories`, `get_memories_by_time_range`, `get_by_exact_content`, `get_all_tags_with_counts`, `get_memory_timestamps` and `delete_by_tags` accepted `store` and returned or deleted every store's memories. Each now adds the store predicate to its D1 statement; `retrieve` and the semantic branch of `recall` apply it when loading Vectorize matches from D1 by `vector_id`, since Vectorize holds every store's vectors, and `delete_by_tags` passes `store` on to `delete`. `None` and `"all"` stay unscoped, and the defaults are unchanged, so `get_all_memories`, `count_all_memories` and `retrieve` without a store now read `"default"` only, as on sqlite-vec. `get_by_hash_is_store_scoped` stays `False` until the hybrid sync queue carries `store` to Cloudflare as well.
- **The dashboard answers 503 instead of 500 when its static files are missing (#1926).** Both fallbacks in `GET /` returned `html_template`, which no longer exists, so a missing or unreadable `web/static/index.html` raised `NameError` and hid the original error. The route now logs the cause and serves a short "Dashboard files not found" page with status 503; the REST API is unaffected.
- **Five dashboard locale catalogs dropped seven dead `analytics.*` keys, and two guard
  tests keep the i18n wiring from drifting again (#1928, Goldloli; follow-up to #1806).**
  `de`, `es`, `fr`, `ja` and `ko` still carried `analytics.graphControls`,
  `analytics.graphLegend`, `analytics.noRelationships`, `analytics.resetZoom`,
  `analytics.untyped`, `analytics.zoomIn` and `analytics.zoomOut`, which `en.json` no
  longer had and nothing referenced. `tests/web/test_i18n_catalog_parity.py` now fails
  when any catalog's key set differs from `en.json`'s, missing or extra, and
  `tests/web/test_dashboard_no_unwired_text.py` fails on visible text, `placeholder`,
  `title` or `aria-label` values in `index.html` that carry English words without a
  matching `data-i18n*` attribute, so hardcoded UI text cannot slip back in.
- **The startup dependency check reported torch and sentence-transformers as missing on the ONNX install (#1930).**
  `check_critical_dependencies()` only knew the PyTorch backend, so every start of a
  `[sqlite]` install (onnxruntime + tokenizers, no torch) printed `[MISSING]` and timeout
  warnings, doubled the init timeout, and pointed at `python install.py`, which pip,
  `uv tool` and `uvx` installs do not have. Either backend now satisfies the check, the
  hint is `pip install "mcp-memory-service[sqlite]"`, and `is_first_run()` also counts a
  model in the ONNX model cache (`~/.cache/mcp_memory/onnx_models`) when its `model.onnx`
  and `tokenizer.json` are both there.
- **Auto-split dropped a note that started with a blank line (GPT-AGI).** With boundary preservation on (the default), a leading blank line was chosen as the split and the empty chunk aborted the loop, so a memory longer than the backend limit was stored as empty text. Leading whitespace is skipped and the rest of the note is split.
- **Recall clipped "recently" and "yesterday morning" (GPT-AGI).** Extracting "recently" matched only "recent" and left "ly" in the search text. "yesterday morning" was the whole of yesterday, and "morning" was searched as text. Both now keep the window the time parser already returns for those phrases.
- **Hybrid storage files the Cloudflare copy of a memory in the store it was written to (#1915, part of #1683).** `HybridMemoryStorage.store()` wrote the SQLite row into the named store but queued the sync without it, so the queue called `secondary.store(memory)` and every memory synced through hybrid landed in `default` on Cloudflare. The queued operation now carries the store, and the queue passes it to `secondary.store()` when the secondary's `store()` takes a `store` parameter; one that does not keeps the previous call and a warning is logged once. Of the other calls the issue lists, the queued delete and metadata update stay unscoped on purpose: `content_hash` is unique across stores in both SQLite and D1, the primary has already confined the operation, and D1 rows synced before this change all carry `default`, so a delete or update scoped to the real store would miss them. `force_sync()` reads only the primary's `default` store, so its uploads were already filed correctly, and a tombstone restore keeps the D1 row's own store. Memories pulled from Cloudflare by `get_by_hash()` still land in the local `default` store, because `Memory` carries no store. Existing D1 rows are not re-filed: D1 refuses a second `store()` of a live hash and `force_sync()` skips hashes already present, so the backfill needs its own step (an `UPDATE memories SET store = ? WHERE content_hash = ?` for each primary row outside `default`), and it has to land before `get_by_hash_is_store_scoped` flips on Cloudflare.

### Internal

- **Extract core entity detail and extractive summary logic for reuse (#1856).**
  The core retrieval and hydration logic from `handle_memory_detail` and summary extraction from `_build_knowledge_map` are extracted into plain functions (`get_entity_detail` and `extract_extractive_summary`) for use by maintenance export scripts.
- **The Claim Check passed PRs that named their issue without a closing keyword (#1901).**
  PR #1895 referred to #1893 only as "Addresses #1893" plus a `Fixes #1893` that GitHub
  did not parse, so it counted as linked for `no-issue` while the claim side saw no issue
  and passed. Open issues of this repository mentioned in the description are now checked
  for the author's assignment too, and an assignment re-runs the check of PRs that only
  mention the issue.
- **Documentation audit and consolidation for v11 & v12 features (#1905).**
  Updates documentation guides for NLI cascade, harvest scheduler, decay and retention policies, and archives legacy ChromaDB migration guidance.
- **`server/cache_manager.py` logs with lazy `%`-style arguments (#1146).**
  Its f-string logger calls now pass their values as arguments. Storage IDs,
  hit/miss counts, and instance totals are logged with `%d`, and percentages
  and elapsed times with `%.1f`. The module is added to `GUARDED_MODULES`, so
  the log-injection ratchet keeps it clean.
- **`lm_studio_compat.py` logs with lazy `%`-style arguments (#1146).**
  Its six f-string logger calls now pass their values as arguments; the values
  that come from outside (the exception, the incoming notification and its
  `reason`) stay wrapped in `_sanitize_log_value`. The module is added to
  `GUARDED_MODULES`, so the log-injection ratchet keeps it clean.
- **`web/oauth/storage/sqlite.py` logs with lazy `%`-style arguments (#1146).**
  Its eight f-string logger calls now pass their values as arguments. The client
  ids, the database path and the consumed authorization code stay wrapped in
  `_sanitize_log_value`; the expired-row counts from the cleanup job are
  internal integers and are logged with `%d`. The module is added to
  `GUARDED_MODULES`, so the log-injection ratchet keeps it clean.
- Expose untagged-memory and embedding-dimension storage APIs, share log sanitization, simplify ontology/taxonomy wrappers, and manage document cleanup through the web application lifespan.

## [12.7.0] - 2026-11-06


### Fixed

- **Consolidation's typed-edge gates are the ones its docs state (#1457).** The docs said
  confidence 0.75 and similarity 0.65, while the code shipped 0.50 and 0.45 and consolidation
  ran at 0.6 and 0.45. On three hand-checked stores neither setting made a label right
  (0 of 139), but the #541 gates write about ten times fewer of them, so those are now the
  constructor defaults and the consolidator passes them explicitly. The 0.65 is on the
  normalized score `(cos + 1) / 2`, i.e. cosine 0.3, and the docstrings say so. These gates
  apply only with `MCP_TYPED_EDGES_ENABLED=true`, off by default since #1887.
  `scripts/maintenance/update_graph_relationship_types.py` builds the same engine, so it
  picks up the 0.75; it passes no similarity, so the similarity gate does not apply there.
- **Optionally capture short Codex replies with their preceding assistant context (#1664).** The new `contextualCapture` setting is off by default and stores an opted-in reply/response pair with source turn metadata, without an LLM call.
- **Search filter tooltips and most of the Documents tab stayed English (#1817).**
  The five filter tooltips and the three Documents help icons already had catalog
  keys, but only on `data-i18n-aria`, so the tooltip a user actually hovers kept its
  English `title`; `data-i18n-title` now sits next to each aria attribute. Those icons
  also sat inside the element whose text is translated, and `applyTranslations()`
  writes `textContent`/`innerHTML`, so the first render dropped them from the page --
  the translatable text now lives in its own `<span>` and the icon stays beside it.
  The upload history (`No uploads yet`, its error line), the View/Remove buttons of
  both document lists, the drop zone that `app.js` rebuilds after an upload, the
  chunk-overlap illustration, the processing-mode help heading, the memory-viewer chunk
  count and the removal confirmation go through `this.t()` or a `data-i18n*` attribute
  now, with twenty-two new strings in all eleven catalogs. The chunk-size help icon also
  gets its own `info-icon-chunk` class: it shared the bare `.info-icon` hook that
  `setupDocumentsEventListeners()` queries, so once the processing-mode icon stayed in
  the page the wrong icon answered the click. `documents.supported` also lists DOCX and
  PPTX, which `semtools_loader.py` has accepted all along, and the static `#fileInput`
  now accepts `.docx,.pptx` like the input `app.js` rebuilds.
- **Test Connection and Save in the Settings Credentials tab send their requests again (#1839).** Both called `apiCall()` with a fetch-style options object instead of the method and the data as separate arguments, so neither request carried the method or body it needed. `tests/web/test_credentials_apicall_args.py` checks both calls.
- **`conflict:unresolved` no longer outlives the conflict (#1840, mbreitkreuz).** Superseding or deleting one side of a conflict (`mark_superseded_batch`, `resolve_conflict`, `delete`, a versioned update) left the tag on the other side, and `resolve_conflict` stripped it from the winner even while the winner still contradicted another memory. `resolve_conflict` also refuses a memory resolved against itself now. The partner's tag is now cleared in the same transaction once it has no current conflict partner left, a new version no longer inherits the tag, and the `maintain` conflicts step reports (dry run, the default) or clears tags left behind by older data, bulk deletes and sync. sqlite-vec only.
- `POST /api/manage/delete-untagged` now deletes through the storage layer on the SQLite backends instead of tombstoning the rows with a raw `UPDATE` on the shared connection. The new `DeleteMixin.delete_untagged_memories()` removes the graph edges, retracts the beliefs and summaries that cited the deleted hashes, appends one delete event per hash for delta-sync peers, and commits once under the connection lock — the same shape as `delete_by_tags()`. `count_untagged_memories()` joins it, so both endpoints now go through one predicate and the raw-SQL fallbacks are gone.
- The `confirm_count` the caller is held to is now re-checked where the rows are selected for deletion — inside the connection lock and the transaction on SQLite, before the first write — so a concurrent request that strips the last tag off another memory between the count and the delete can no longer widen the delete past what was confirmed. The endpoint answers such a race with the same `400` as a stale count.
- **Korean landing page headline reworded (#1873).** The hero read
  `AI 어시스턴트에게 오래 남는 기억을`; it now reads `AI 어시스턴트를 위한 기억력`,
  matching the page title.
- **Entity linking no longer replaces `contradicts` edges (#1874, mbreitkreuz).** With `MCP_ENTITY_LINKING_ENABLED=true`, storing a memory that contradicts an existing one recorded the conflict and then overwrote both `contradicts` edges with `shares_entity`, because a pair holds one edge and the linker runs after conflict detection. `memory_conflicts` and the `maintain` auto-resolve lost the pair while both memories kept `conflict:unresolved`. The linker now skips any pair that already has an edge other than `has_entity` / `shares_entity`, the rule `rebuild_entities` already used. Pairs overwritten before this fix are not repaired: if you ran with entity linking enabled, run `memory_quality` `maintain` as a dry run first. An overwritten pair shows up as two reported hashes joined by a `shares_entity` edge; resolve it with `memory_resolve` before running `maintain` with `dry_run=false`, which clears the tag and with it the last trace of the conflict.
- **Store-scoped metadata updates are confined in the storage layer (#1875, part of #1683).** `update_memory_metadata` and `update_memory_versioned` looked a memory up by `content_hash` alone. A claim on one store was only enforced by a `get_by_hash` pre-check in the MCP handler, so the check and the write were two separate steps. Both methods now take `store`, put `AND store = ?` into the lookup and the `UPDATE`, and report a memory in another store as not found without changing it. A metadata update whose `UPDATE` matches no row, because the memory was deleted or moved between the read and the write, now returns not found instead of success, and a versioned update aborts if the old row leaves the store while the new version is written. The MCP handler and `PUT /api/memories/{hash}` pass the claimed store through. `None` and `"all"` stay unscoped, so callers without a store behave as before. sqlite-vec and hybrid only; the other backends still refuse store-scoped updates until #1878 and #1879 land.
- `memory_search` with `fallback=true` now runs its exact and tag fallbacks in the same store as the main search. Before, both fallbacks searched the `default` store whatever `store` the call named, so a search in one partition could return another partition's memories. A per-store credential (`read:<store>`) can now make a `fallback=true` search; it used to need the global grant.
- **Beliefs and the NLI on-store check respect the store (#1877, part of #1683).** Beliefs aren't stored per store, so `memory_search` with `include_beliefs` returned beliefs from every store, and the opt-in NLI check on store (`MCP_NLI_ON_STORE`) compared a new memory with all of them. A per-store grant therefore could not cover `include_beliefs`. A belief is now visible in a store when none of its live source or contradicting memories sits in another store. Deleted memories don't count, so retention never hides a belief. The beliefs section of a search uses the same store as its memory results (`"default"` unless one is given), and the on-store check, in both the synchronous and the background path, compares a new memory only with beliefs visible in the store it was written to. A single-store user, with everything in `"default"`, sees every belief and keeps challenging them as before. `include_beliefs` no longer needs the global grant.
- **Consolidation no longer labels inferred edges `fixes` / `contradicts` by default (#1883).**
  `MCP_TYPED_EDGES_ENABLED` now defaults to `false`. A typed label came from the pair of
  memory types (`learning` -> `bug` gave `fixes`, two note-like types gave `contradicts`),
  not from what the two memories say, and hand-checked samples from three stores found
  0 of 139 typed edges correct. Inferred associations are still stored, as `related`.
  This release does not relabel stored edges in bulk, but `store_association()` writes
  with `INSERT OR REPLACE`, so a pair that a later consolidation finds again is
  stored as `related` and loses its typed label. `MCP_CONSOLIDATION_AUTO_SUPERSEDE`
  acts on `contradicts` edges, so with the new default it has nothing to act on. To keep the old behavior, set
  `MCP_TYPED_EDGES_ENABLED=true`; the #1457 gates still apply.
- Keep selected source memories intact during semantic compression so rules retain
  their exceptions and conditions, including short caveats and separate paragraphs.
  Omit excerpts that exceed the summary budget instead of storing a partial rule.

### Internal

- **`pre_pr_check.sh` now runs the changelog fragment check.** Check 6.11 calls
  `scripts/ci/check_changelog_entry.sh --staged origin/main`, the same script CI's
  `changelog.yml` runs, but against the index, so a missing fragment or one without a
  `- ` list item fails locally instead of in CI after the push.

## [12.6.0] - 2026-11-05


### Added

- Rebuild existing entity graphs with `memory_quality(action="rebuild_entities")`, previewing changes by default and applying current extraction settings across all live memories on SQLite, Hybrid, and Milvus.
- **The dashboard follows the system color scheme by default (#1737).** It used to
  open in light mode whatever the OS was set to. A new `System` theme, the default
  for anyone who never picked one, tracks `prefers-color-scheme` and updates live
  when the OS switches. An explicit light or dark choice still wins, and the header
  toggle keeps flipping between light and dark. `theme-init.js` applies the same rule
  before first paint, so following a dark OS does not bring back the flash from #1705.
- **`memory oauth list-clients` and `memory oauth delete-client` (#1804, timkjr).**
  Registered OAuth clients, including ones that registered themselves through
  Dynamic Client Registration, could only be removed by editing `oauth.db` by
  hand. `list-clients` shows each client without its secret, with its newest
  refresh token still on record. `delete-client` asks for confirmation (`--yes`
  skips it) and removes the client with its authorization codes and tokens in
  one transaction. Access tokens already issued as JWTs stay valid until they
  expire, and while registration is open a deleted application can register
  again. Both storage backends gain `list_clients()` and `delete_client()`.
- Add Russian language support to the web dashboard with a complete translation catalog, automatic language discovery, and regression tests (#1763).
- Added a Korean introduction to the project website, including setup guidance and language navigation.

### Fixed

- **Prevent a light-theme flash when the dashboard reloads in dark mode (#1705).** A synchronous external initializer applies the saved theme before dashboard content is parsed; blocked or malformed storage keeps the default light theme.
- **The SQLite OAuth store never enforced its foreign keys (#1804, timkjr).**
  The schema declares `ON DELETE CASCADE` from authorization codes, access
  tokens and refresh tokens to `oauth_clients`, but the backend never turned on
  `PRAGMA foreign_keys`, so deleting a client left its codes and tokens behind
  and a code or token could be stored for a client that did not exist. The
  pragma is now set on the connection. `store_client` switched from
  `INSERT OR REPLACE` to an upsert: REPLACE deletes the row first, and with
  enforcement on, that delete would have wiped the client's tokens whenever
  `authenticate_client` upgraded a legacy plaintext secret to a hash.
- **The Manage tab and the search counts stayed in English in every language (#1808, ZYZ666-RGB).**
  Tag column headers, Rename and Delete, both “0 results” labels and “0 chunks found”
  already had catalog keys, and the page never read them. `Filter by type:` and
  `Delete Untagged` named keys no catalog defined, so the English markup remained.
  The tag-statistics error, the untagged-memory sentence and its delete prompts now
  come from the catalogs too. A language switch keeps the numbers in those counts.
  One search result reads “1 result”, and one document chunk reads “1 chunk found”;
  zero and every larger count stay plural. The chosen key stays on the element, so
  the next language switch does not put the plural wording back.
- **The Analytics activity report, activity heatmap and top-tags report stayed English in every language (#1809).**
  Their labels (`Period:`, `N memories (N%)`, `Often with:`, `Active Days:`, the streaks, `Peak Times:`,
  the heatmap's `N active days`, `Max: N memories/day`, day tooltips, `Less`/`More`, and the empty and
  load-error messages) were English literals in `app.js`. They now come from 18 new `analytics.*` keys
  in all ten catalogs, and the top-tags period reads as its menu label (`Last 30 Days`) instead of `30d`.
- **The storage report and several Analytics and Quality chart labels were English in every language (#1810).**
  The storage report's labels, units, date fallback and tag line, the empty and error messages
  of the growth, tag usage, memory types and relationship types charts and their aggregate
  rows, the quality analytics load error, the score distribution labels and axis title, and the
  Local SLM and Implicit Only provider names now come from the catalogs, in all ten languages.
  The tags in the storage report are escaped now.
- **The Knowledge Graph toolbar and its fullscreen view were English in every language (#1811, ppcvote).**
  The node-limit `All` option, the 3D/2D, rotation, fullscreen, legend and exit tooltips, the
  layout group's screen-reader name, the Pause/Play rotation toggle, the node tooltip hints and
  the empty and error messages now come from the catalogs, in all ten languages. The rotation
  toggle keeps its key, so a language switch shows Play or Pause in the new language.
- **The memory detail, add and edit dialogs stayed in English in every language (#1815).**
  Opening a memory showed `Memory Details`, `Created:`, `Content`, `Tags` and `Metadata`
  in English; editing showed `Edit Memory` and `Update Memory`; the delete confirmation,
  the save and rating toasts, the active-filter chips, the quality badge tooltip and the
  empty states of the recent memories, tag cloud, tag view, search and quality lists did
  the same. They now come from the catalogs, with 31 new keys in all ten. Switching to
  edit also moves the title's and button's `data-i18n` key along, so a later language
  switch no longer turns `Update Memory` back into `Save Memory`.
- **The authentication dialog stayed English in every other language (#1818).**
  The dialog the dashboard shows when it needs an API key or an OAuth login carried
  no `data-i18n` attributes at all, so its heading, both section titles, the API key
  field, the two buttons and the local-development note kept their English text after
  a language switch; the four messages around a login attempt were hardcoded English
  strings passed straight to `showToast`. The markup now names nine keys
  (`modal.auth.*`, with `data-i18n-html` for the note so its `<strong>`/`<code>`
  markup survives) and `app.js` looks the messages up through `this.t()`; all ten
  catalogs carry the thirteen new strings.
- **The Settings Credentials tab is now translated (#1813).** The Cloudflare credentials and sync-owner form, its hints, the connection test and the save messages were English-only in every language. They now read from the catalogs in all ten locales. `tests/web/test_i18n_credentials_tab.py` checks the keys, their placeholders and markup, and that the tab uses them.
- **Versioned updates no longer flag their parent as a conflict (#1838).** They still detect and report conflicts with other memories.
- **The HTTP /mcp shim served a weaker protocol than stdio (#1847).**
  `tools/list` over HTTP dropped every tool's `annotations` (0/26 carried
  readOnlyHint/destructiveHint vs 28/28 on stdio), `ping` answered
  `-32601`, and the `memory_graph` schema enum advertised 5 of the 9 actions
  the handler accepts — `abduct`, `list_entities` and `entity_profile` were
  unreachable for schema-respecting clients. The shim now serializes
  annotations, answers `ping` with an empty result, the enum lists all nine
  actions, and the write-scope exemption derives from a single
  `GRAPH_ACTIONS` constant so the three lists cannot drift (`extract_entities`
  stays write-only, GHSA-2mw6-h564-86wv behavior unchanged).
- **`memory_graph` was advertised as read-only although `extract_entities` writes entity links (#1852).** The tool annotation now sets `readOnlyHint: False` on both stdio and the HTTP `/mcp` shim, so clients no longer auto-approve a write that should require user confirmation.
- **Harvest no longer lets an older statement replace a newer memory (#1858).** A multi-session harvest now processes sessions oldest first, harvested memories record when they were said in `metadata.source_time`, and evolution skips a candidate that is older than the memory it matched, storing it separately instead. Opt-in auto-supersede now orders a contradicting pair by that statement time instead of the ingest time. Harvest provenance version is now 4.
- **Dashboard restart and update no longer crash servers started with `python -m uvicorn` (#1861).** The delayed restart helper previously rebuilt the command as `[sys.executable] + sys.argv`. Under `-m uvicorn`, `sys.argv[0]` points to `uvicorn/__main__.py`, causing the process to re-execute `__main__.py` as a script and placing `site-packages/uvicorn/` first on `sys.path`. uvicorn's internal `logging.py` then shadowed standard library `logging` on startup, crashing with an `AttributeError` circular import error. The restart command now rebuilds from `sys.orig_argv` on Python 3.10+, preserving the original `-m uvicorn` invocation and interpreter options on both Unix and Windows.
- **Any web page could drive an unauthenticated local `--streamable-http` or `--sse` server (GHSA-8p26-g7wp-65jw, orshih6).**
  With no API key or OAuth on a loopback bind, the `/mcp` preflight answered every origin
  with `Access-Control-Allow-Origin: *`, and neither transport checked `Host` or `Origin`,
  so a cross-origin page could call `memory_delete` or plant memories, and a DNS-rebinding
  domain could also read the results. An unauthenticated server now only accepts loopback
  `Host` values and loopback origins plus `MCP_CORS_ORIGINS` (403/421 otherwise), and the
  preflight grants exactly those origins. Servers with an API key or OAuth keep their
  current behaviour, including behind a reverse proxy.
- **Deleting a memory left beliefs and consolidation summaries citing it (#1857, ZYZ666-RGB).**
  Graph edges were removed in the delete transaction, but `derived_from`,
  `contradicted_by` and `metadata.merged_from_hashes` kept the hash, and
  compression and association memories kept it in `source_memory_hashes`.
  Retention deletes this way all the time, so `get_beliefs` kept returning a
  belief whose evidence was gone. The same transaction now drops the hash from
  those lists, records `metadata.stale_sources` (how many, and when), and marks
  a belief `ungrounded` when nothing is left. That status is not `superseded`.
  Confidence is unchanged until the next `challenge_belief`. Summaries are
  flagged and not rewritten. A later re-derivation does not union a merged
  source that is no longer live. Re-deriving an ungrounded belief promotes it
  back to candidate, or to active when the usual floors are met. A tombstone
  applied through delta sync runs the same cleanup. A summary flag advances
  `updated_at` and records an `update_metadata` event when the sync log is on.
  If that cleanup fails, the delta-sync apply rolls the tombstone and the
  event back, so a retry can finish instead of sticking as a duplicate. A
  local delete rolls that same transaction back before it releases the
  connection lock. Re-derivation writes only sources that are still live,
  and saves that list with confidence and status together.
- **Five localized website introductions still allowed Python 3.10 (#1868).** The
  German, Spanish, French, Japanese and Simplified Chinese pages said Python 3.10 or
  newer was enough after #1770 had retired 3.10. They now say 3.11, like the English,
  Brazilian Portuguese, Traditional Chinese and Korean pages.

### Internal

- Explain the optional `sqlite_vec` import guard in `storage/mixins/retrieve.py`, clearing CodeQL `py/empty-except` alert 639 (#1867).

## [12.5.0] - 2026-11-03

**Python 3.10 is no longer supported.** This release requires Python 3.11 or newer (#1770); see Removed below before upgrading.

### Added

- **Show delta-sync status in the Web GUI (#1555, Parth-Jadhav-2004).**
  SQLite-vec clients previously had no visible indication of event-log sync.
  A dashboard panel now shows peer destinations, scheduling, cycle results,
  cursors, and errors, with styling that follows the existing dashboard cards.
- The Web GUI refreshes dashboard data and delta-sync status after sync, memory changes, and consolidation, with coalesced SSE updates, a quiet 30-second fallback, and a live countdown based on the registered sync job (#1557).
- **Per-stage timing of the `memory_search` rerank path (#1669, #1701, massimiliano1991).**
  With `rerank=true` and `include_debug=true`, `debug.rerank_timing` carries the wall-clock of
  each stage of the call — search and pool size, filters, scorer resolve (cold or warm, with the
  `to_thread` hop), scoring with one line per ONNX inference chunk (items, padded length,
  tokenize and run time) — and the debug block prints it. Without `include_debug` nothing is
  measured and the response is unchanged.
- **Choose which tags become entities for entity linking (#1704, andrunio).**
  Every memory tag became an entity, so generic tags such as `bugfix` or `project:<name>`
  linked almost every memory to every other. `MCP_ENTITY_TAG_INCLUDE` and
  `MCP_ENTITY_TAG_EXCLUDE` take comma-separated `fnmatch` patterns, matched
  case-insensitively, include first, then exclude. Unset keeps today's behaviour;
  entities found in the content are not filtered, and existing edges are not rebuilt.
- **A nullable `beliefs.embedding` column for later semantic re-ranking and dedup (#1728, filhocf).**
  Migration 020 adds a `BLOB DEFAULT NULL` column plus a partial index on
  `embedding IS NULL` to mark rows pending backfill. Additive and reversible: the
  rollback follows the 015/016 pattern (Part A deregisters and rolls `schema_version`
  back on every SQLite version, Part B drops the column on SQLite ≥ 3.35). The
  migration runner's baseline recovery now also probes v20, so an upgrade after a
  Part-A-only rollback (column retained, registry row removed) re-stamps the migration
  and restores the pending index instead of re-running `ADD COLUMN` and failing
  duplicate-column. The migration itself is pure DDL; the column is filled by belief
  creation and the consolidation backfill, and read by the dedup entry below.
- **Opt-in semantic dedup of beliefs by embedding cosine — library layer (#1733, filhocf).**
  `BeliefService.dedup_beliefs(dry_run)` groups active/candidate beliefs whose stored
  `embedding` (migration 020, #1729) has cosine ≥ `MCP_BELIEF_DEDUP_THRESHOLD`
  (default 0.90), elects a deterministic canonical (confidence → |derived_from| →
  updated_at → hash, never utility), and — when `dry_run=False` — merges the losers'
  provenance and numeric feedback counters into the canonical and supersedes them
  (never deletes), one transaction per group. A cap of 0 or less (`MCP_BELIEF_DEDUP_CAP`)
  returns before grouping. Greedy single-linkage over the persisted embeddings, stable
  via `ORDER BY belief_hash`.
  The consolidation job calls `backfill_belief_embeddings()` and then `dedup_beliefs()`
  when `MCP_BELIEF_DEDUP=true` (see the wiring entry below); dedup is a dry run unless
  `MCP_BELIEF_DEDUP_APPLY=true`. Beliefs created before this release keep a NULL embedding
  until the first backfill runs.
  Note: `_create_belief` now computes an embedding for every new belief regardless of
  `MCP_BELIEF_DEDUP` (per #1728, "compute the embedding on belief create"), so expect one
  extra embedding inference per belief created. Part 2 of #1728.
- **Memory Growth in the dashboard is a line chart (#1740).** The Analytics view drew
  growth as a list of bars with "+0 (0 total)" rows. It is now an inline SVG line of the
  running total over the selected period, the latest point in the accent, and it takes
  the full row as the view's main chart. No new dependency.
- **Dashboard: complete Indonesian (`id`) locale (#1765, closes #1762).** The dashboard shipped no
  Indonesian catalog, so every label, Knowledge Graph control and quality setting fell back
  to English for `id` users. `web/static/i18n/id.json` now carries all 424 keys from
  `en.json` with matching interpolation tokens and HTML structure.
  `tests/web/test_i18n_id.py` walks the real catalogs for key coverage, metadata and
  placeholder parity, and asserts that `/api/languages` discovers `id`, so the gap fails in
  CI instead of silently reappearing.
- Add a German introduction to mcpmemory.services with a shared translation template, language links, search metadata, and generated-page checks.
- Add a Spanish introduction to mcpmemory.services with installation guidance, language links and search metadata.
- **Wire belief embedding backfill + semantic dedup into the consolidation job (follow-up to #1733).**
  After belief derivation, `ConsolidationScheduler._run_consolidation_job` now runs
  `backfill_belief_embeddings()` then `dedup_beliefs()` when `MCP_BELIEF_DEDUP` is on.
  Backfill fills NULL embeddings on pre-existing beliefs so they become dedup-eligible;
  dedup runs **dry-run by default** (reports the groups it would merge without writing).
  Merging requires the separate `MCP_BELIEF_DEDUP_APPLY=true` switch, so enabling the
  feature cannot silently mutate the corpus. The backfill and dedup stats are recorded on
  the job history, and a dedup failure is non-fatal (the job still succeeds). The four
  variables (`MCP_BELIEF_DEDUP`, `MCP_BELIEF_DEDUP_APPLY`, `MCP_BELIEF_DEDUP_CAP` /
  `MCP_BELIEF_DEDUP_THRESHOLD`) are documented in `.env.example`. Completes #1728.
  Derivation reads and writes share the dedup transaction's connection lock, so
  overlapping jobs cannot commit a half-finished merge or lose merged sources.
  Derivation status transitions also check their original status before promoting or
  superseding a belief changed by another job.
- Run locked belief reads and writes in worker threads so a competing backfill or
  dedup transaction cannot freeze the event loop while a request waits for SQLite.
- **Japanese website introduction (#1776, Sainath-Reddy7).**
  Adds `scripts/maintenance/site_locales/ja.json` (48-key catalog, polite style) and the
  generated `site/ja/index.html` with language links, alternate links and sitemap updates;
  README's Getting started line now links 日本語.
- Added a Brazilian Portuguese website introduction at https://mcpmemory.services/pt-br/, linked from every language page and the README (#1781).
- **Brazilian Portuguese support in the dashboard (#1787).** The dashboard now includes a Brazilian Portuguese (`pt`) translation, allowing users to select and use the interface in Portuguese (Brazil) through the existing language selector. No new dependencies.
- Add Hindi language support to the web dashboard, including translated navigation, search, document ingestion, analytics, settings, and quality management interfaces.
- The website now has a Traditional Chinese (Taiwan) introduction at https://mcpmemory.services/zh-tw/.
- **French introduction on mcpmemory.services (#1774).** The website now has a French entry page at `/fr/`, linked from the other language pages, the sitemap and the README.
- The website now has a Simplified Chinese introduction at https://mcpmemory.services/zh-cn/.

### Fixed

- **More dashboard text follows the selected language (#1830, #1831, #1835; part of #1806).**
  The header controls, the delta-sync panel and the connection status, the Settings Server
  tab and the restart overlay, and the Settings tabs for Environment, System Info and
  Backup now read their strings from the locale catalogs instead of hard-coded English.
  Every shipped catalog gained the new keys, and tests walk the catalogs for key and
  placeholder parity.

- **Harvest parser and pattern loader logged file names, locale and YAML keys unsanitised (#1146, massimiliano1991).**
  `harvest/parser.py` put the session file name of a corrupt or unrecognised transcript, and the
  Kiro database name plus the `sqlite3` error of a database it could not open, into the log
  through f-strings; `harvest/patterns/__init__.py` did the same with the locale-derived path of
  a missing pattern file and with the file name, `memory_type` key and `re.error` text of a
  pattern that does not compile. A newline in any of them forged a log line. They go through
  `_sanitize_log_value` now; both modules are in the guard's `GUARDED_MODULES` list and a test
  per module fails if the newline comes back.
- **Belief derivation never saw a contradiction (#1657, debashishthakur).**
  `_find_contradictions()` looked for the graph on `storage.graph`, which no storage
  class sets, called a `get_edges()` that `GraphStorage` does not have, and asked for a
  `CONTRADICTED_BY` edge type that nothing writes, so every belief was derived with
  `contradicted_by: []`. `BeliefService` now takes the graph handle, the scheduler passes
  the consolidator's, and contradictions are read from the `contradicts` edges that
  contradiction detection writes.
- **Reasoning modules logged caller hashes, entity names and backend errors unsanitised (#1146, #1698, massimiliano1991).**
  `reasoning/inference.py`, `entity_linker.py`, `nli.py` and `multi_strategy.py` put the hash
  handed to the `SemanticReasoner` lookups, the entity names extracted from memory content and
  tags, and the exception text of the graph backend or a failed search strategy into the log
  through f-strings, so a newline in any of them forged a log line. They go through
  `_sanitize_log_value` now; the four modules are in the guard's `GUARDED_MODULES` list and a
  test per module fails if the newline comes back.
- **The search reranker ignored `MCP_QUALITY_LOCAL_DEVICE` (#1669, #1701, massimiliano1991).**
  It resolved its scorer with `device='auto'` regardless of the setting the quality evaluator
  already passes to the same loader; on Apple Silicon `auto` selects the CoreML provider, which
  runs the int8 cross-encoder an order of magnitude slower than the CPU provider. The setting
  now reaches the reranker; the default (`auto`) is unchanged.
- **Under `max_response_chars`, the debug block could displace every result; a zero-hit search printed none (#1701, massimiliano1991).**
  With `include_debug=true` the diagnostics now ride after the results as the optional section
  of a limited response, so the limiter drops them before it drops a memory; and a search with
  no matches prints its debug block (filter counts and the search/filter timing) too, and
  keeps it under the limit whether or not a summarization warning precedes it. The non-empty
  limited path without a summarization warning budgeted only the memories and appended the
  header, the truncation notice and the optional section uncounted; every positive
  `max_response_chars` now goes through the bounded formatter, so a limited non-summary search
  carries the bounded formatter's truncation notice (result counts, no character counts).
- **Milvus: deleting a memory left its graph edges behind, and entity linking kept linking new memories to it (#1703, andrunio).**
  Every Milvus delete path removed the memory rows but not their rows in
  `<collection>_graph`, so the dead memory's `has_entity` edge still answered
  `find_memories_by_entity()` and `EntityLinker` connected new memories to it.
  `delete()`, `delete_by_tag()`, `delete_by_tags()`, `delete_by_timeframe()`,
  `delete_before_date()` and `delete_untagged_memories()` now remove the edges of
  the memories they deleted, best-effort and logged, the way SQLite cascades them.
- **OAuth client registration sent `"client_secret": null` to public clients, which Claude Code rejects (#1707, djimenezm2).**
  Since v11.8.2 a client registering with `token_endpoint_auth_method: "none"` gets no secret, but
  `POST /oauth/register` serialized the empty field as JSON null instead of leaving it out, and did
  the same for an unset `client_name` or `scope`. RFC 7591 omits optional members that have no
  value, and Claude Code aborted the OAuth flow on the null. The route now drops empty members from
  the response, confidential clients still receive their secret, and a test that goes through
  FastAPI fails if a null comes back.
- **Milvus: `purge_deleted()` left the graph edges of purged memories behind (#1708, andrunio).**
  It hard-deleted tombstoned rows but kept their rows in `<collection>_graph`, so a
  purged memory's `has_entity` edge still answered `find_memories_by_entity()`. It now
  removes those edges through the same best-effort helper the other delete paths got
  in #1706.
- **"pymilvus not available" logged on every start without Milvus (#1718).**
  `storage/__init__.py` imported the Milvus backend eagerly, so every install
  without pymilvus logged a WARNING at startup whatever backend it used.
  `MilvusMemoryStorage` now loads on first access, and the missing-pymilvus
  error is raised only when a Milvus storage is actually created.
- **Async quality scorer logged a WARNING on every restart (#1719).**
  Its first-use start is the only way the scorer starts, so
  "Async quality scorer not running, starting now" is now logged at DEBUG.
- **Delta-sync: the `sync_events` log grew without bound from `update_metadata` churn (#1721, filhocf).**
  The event log is append-only and never compacted, so periodic local recomputes
  (quality/utility) that rewrite metadata appended an `update_metadata` event per memory
  several times a day — on a 3-week-old database, 1.36M events, 97% of them idempotent
  `update_metadata`. A new `compact_update_metadata` job collapses the chain per
  `content_hash` into one consolidated event carrying the LWW-resolved state (reusing the
  apply resolver, not re-implementing it). It is convergence-preserving: compaction is
  all-or-nothing per live incarnation — a hash is only collapsed when its whole live
  `update_metadata` chain sits at or below the safe watermark `MIN(last_seq_pushed)` across
  peers, so a field whose winning edit is still above the watermark can never be defeated by
  a collapsed field carrying an inflated clock. The consolidated event keeps the winning
  event's HLC pair and a deterministic id that includes the payload hash (so peers that
  compact divergent chains never reuse an identity). The delete is chunked and the whole
  batch is fail-closed under a single SAVEPOINT.
- Fix harvest OpenAI-compatible requests for GPT-5 models by using max_completion_tokens.
- **Point-in-time `as_of` searches no longer leak present-day fallback results (#1724).**
  With `fallback=true`, an `as_of` search returning fewer than three matches could
  append present-day exact or tag matches. The cascading fallback stages now forward
  `as_of`, so historical queries only return memories that were current at the
  requested date.
- **Consolidation meta-statistics leaked into beliefs (#1727, filhocf).**
  `derive_beliefs` turned the consolidation engine's own auto-generated
  insights into beliefs: `[GAP] Decision gap: '<tag>'`, `[PATTERN] ... N
  memories share tags [...], indicating a recurring theme.` and `[TREND] ...`.
  These are tag co-occurrence counts and gap statistics, not actionable
  knowledge, and they occupied top-k slots in belief search. `_is_noise` now
  rejects the three bracket markers and the bracket-less "N memories share
  tags ... recurring theme" sentence. Narrow by design: it requires the
  share-tags + recurring-theme co-location, so a plain mention of "tag" or
  "pattern" in a legitimate belief is never caught. Measured on a live
  corpus of 3,168 active/candidate beliefs, 153 were meta-noise.
- **The dashboard used emoji as icons and template copy (#1738).** Section headings,
  footer links, memory cards, the graph tooltip and several settings messages carried
  emoji, in all seven locales. They are gone; where an emoji did a job, an inline SVG,
  a word or the local time does it now. The overview headline, the search placeholder
  and the Quality and API Docs subtitles say what the page shows instead of
  "Welcome to your Memory Dashboard" and "AI-powered scoring".
  `tests/web/test_dashboard_no_emoji.py` keeps them out.
- **The Analytics tag chart could report more than 100% (#1739, Esmail-sarhadi).**
  The minor-tag bucket of the tag usage chart summed the per-tag percentages, but those
  are `count / total_memories` and a memory carrying three tags contributes to three
  rows, so the bucket passed 100% as soon as anything was multiply tagged — 225% for the
  reported shape, which drew a 500px bar inside a 200px scale. The bucket now reports how
  many tags it folded in and no percentage at all, since there is no honest percentage for
  a set of overlapping tags, and the per-tag bars are clamped to the scale. The Database
  Size tile no longer reads `N/A` for a genuinely empty database: the check was falsy, so
  `0.0` was treated as missing.
- **An unreadable primary database reads as unknown, not as 0 MB (#1739, Esmail-sarhadi).**
  `HybridMemoryStorage.get_stats()` filled a missing `database_size_mb` with `0`, so when
  the SQLite primary returned only `{"error": ...}` the hybrid backend reported an empty
  database instead of a failed read — the tile showed `0.0 MB`. The key is left as `None`
  now, which the API, the dashboard and `memory status` all render as unknown.
- **The dashboard looked like a template and overflowed on phones (#1740).** Gradients,
  cyan glows, hover lifts, bold weights everywhere and four highlighted metric tiles are
  gone; figures are mono, destructive actions are outlined, and every memory card shows
  its type as a small dot. At 390 px Analytics widened the page to 682 px and Manage to
  417 px; the main content area now has `min-width: 0`, the auto-fit grids collapse to
  one column and the tag table scrolls in place. `memory_type` and the quality provider
  are escaped before they reach the markup. `tests/web/test_dashboard_style_guard.py`
  keeps gradients, catch-all transitions, hover lifts and heavy weights out.
- **Dashboard error toasts showed "[object Object]" for structured API errors (#1743, calude-bot).**
  `apiCall()` built its `Error` from `detail` as-is, so the OAuth scope checks'
  `{error, error_description}` and FastAPI's validation list both stringified to
  "[object Object]": Settings > Server > Check for Updates without the admin scope read
  "Failed to check for updates: [object Object]". The message now comes from a string
  `detail`, then `error_description`, then `error`, else `HTTP <status>`; `err.detail`
  still carries the original value for callers that branch on it.
- **Japanese Knowledge Graph translations (#1753, Sainath-Reddy7).**
  Selecting Japanese left the 13 Knowledge Graph labels and both filter tooltips in
  English because `ja.json` did not define them and the dashboard's `t()` fell back
  to the English catalog. All 13 keys are now translated with terminology matching
  the rest of the catalog (知識グラフ, 凡例, ノード, グラフ); the two filters keep the
  issue's load-vs-display distinction (最小接続数 reloads the graph from the database
  link count, 最小次数 hides low-degree nodes among the shown memory types without a
  reload, 1 = 無効).
- **Korean Knowledge Graph translations (#1754, Sainath-Reddy7).**
  Selecting Korean left the 13 Knowledge Graph labels and both filter tooltips in
  English because `ko.json` did not define them. All 13 keys are now translated with
  terminology matching the rest of the catalog (지식 그래프, 범례, 그래프); the two
  filters keep the issue's load-vs-display distinction (최소 연결 수 reloads the graph
  from the database link count, 최소 차수 hides low-degree nodes among the shown
  memory types without a reload, 1 = 끔).
- Allow a contributor's standalone `/claim` to confirm their own earlier informal claim on an opted-in good first issue, while preserving checks for intervening claimants, edits, withdrawals and existing work.
- **The German Knowledge Graph labels fell back to English (#1750).** Thirteen
  `analytics.*` keys — the graph description, edge types, node colours, the legend, the
  refresh button, the Force and Rings layout toggles, and the Min Connections and Min
  Degree filters with their tooltips — existed in `en.json` but not in `de.json`, so the
  dashboard's `t()` fallback showed English to a German reader. All thirteen are
  translated in place; the pre-existing duplicate `analytics.memoryTypes` key is left
  untouched. `tests/web/test_i18n_de_knowledge_graph.py` pins the key set, rejects empty
  values, and fails if the file is ever reserialized in a way that collapses the
  duplicate.
- **Auto-capture stored nothing when nothing was evolved (#1758, massimiliano1991, Esmail-sarhadi).**
  `AutoCaptureService.capture()` unpacked `evolved, child_hash` from
  `_try_evolve()`, which returned a bare bool on every path, so the unpack raised
  `TypeError` before `store_memory()` and every candidate was logged as
  `Auto-capture store failed: cannot unpack non-iterable bool object`.
  `memory_store` with `auto_extract` and `memory_observe` both reach that path
  with `dry_run=False`, so both reported 0 stored. `_try_evolve()` now returns
  `(evolved, new_hash)`; `evolve_memory()` already produced the hash, so the
  `derived_from` link costs nothing. `new_hash` stays None when the backend
  reports an evolution without one, and callers branch on `evolved` so a
  hashless success does not store the candidate twice. The old test patched
  `_try_evolve` with a two-tuple the real method never returned; the new tests
  leave it unpatched, and `tests/test_auto_capture_real_storage.py` runs
  `capture()` on real sqlite-vec storage for the store, evolve and hashless
  evolve paths.
- **Auto-capture logged exception text unsanitised (#1146, massimiliano1991).**
  `harvest/auto_capture.py` put the text of an exception raised while storing or linking a
  candidate, which was extracted from conversation text and can be echoed by the backend, into
  the log raw. It goes through `_sanitize_log_value` now. `harvest/harvester.py` and
  `harvest/extractor.py` log their counters lazily; all of `harvest/` is in the guard's
  `GUARDED_MODULES` list, and a test fails if a newline in the exception text comes back.
- Complete the French Knowledge Graph translations for all graph controls, layout options and filter tooltips.
- **A supersede made after a memory was first synced never reached the other delta-sync peers (#1773, ppcvote).**
  `mark_superseded_batch`, `resolve_conflict` and `update_memory_versioned` changed
  `superseded_by` / `superseded_at` without logging a sync event, and the receiver dropped
  `superseded_by` from `update_metadata` events, so a replaced memory stayed current on every
  other peer, in default search and in `as_of` queries. All three writers now log the
  supersede inside the same savepoint or transaction as the UPDATE, and the receiver writes both columns
  with the existing field-level last-writer-wins order, taking `superseded_at` from the
  origin instead of re-stamping it. Peers that supersede the same memory with different
  winners converge regardless of arrival order; a peer without this change keeps its
  current behaviour.
- **Milvus `memory_search` without a query returned the oldest matches (#1782, henry201605).**
  A search by `time_expr`, `after`/`before` or `tags` alone took one unsorted Milvus query
  and kept its first `limit` rows. Milvus has no server-side ordering, so those were the
  memories written first: `{"time_expr": "last week", "limit": 20}` answered with the
  week's oldest 20. The matching set is now read newest first, as on sqlite-vec, and
  superseded memories are dropped before the limit is applied.
- **Milvus full reads stopped at 16384 rows (#1785, henry201605).** `get_all_memories()`,
  `get_memories_by_time_range()`, tag search and tag counts, `get_memory_timestamps()`,
  exact-content search and the JSON export returned at most 16384 memories without a
  warning: callers that meant "all" sliced the drained result to the Milvus query cap, and
  the tag, timestamp, purge and conflict scans used a single capped `query()`. The rows
  dropped were the oldest, so past 16384 memories the forgetting pass never saw them. These
  reads now return every match, and the scans keep the Milvus Lite dead-channel reconnect.
- **Schema migrations stopped at 008 on Windows with a cp950 or cp949 code page (#1789, ppcvote).**
  `MigrationRunner` read the `.sql` files without an encoding, so Python on Windows decoded
  them with the locale code page, which cannot decode the UTF-8 punctuation in 008 and 010.
  A fresh database on a Traditional Chinese or Korean Windows machine never got the graph,
  belief and sync tables or the columns later migrations add, and `retrieve()` and tag search
  failed with `no such column`. The files are now read as UTF-8. `check()` also accepts the
  checksum an earlier runner recorded on a machine whose code page could decode the files
  (cp1252, for one), so upgrading does not report those migrations as modified.
- **REST API: blank content no longer creates a zero-vector memory that breaks later writes (#1792, fixes #1791).**
  `POST /api/memories` accepted an empty or whitespace-only `content` and stored it. Its
  zero-length embedding made `vec_distance_cosine()` return NULL, and the next write in the
  same store compared that NULL to a float in `_check_semantic_duplicate()`, so every later
  write failed with a raw `TypeError` until the empty row was deleted. Blank content is now
  rejected with a 422, NULL distances are ordered last so a real duplicate behind them is
  still detected, and a NULL distance alone is treated as "no duplicate".
- **Dashboard read `.env` with the locale encoding though it writes it as UTF-8 (#1799, ppcvote).**
  The Configuration tab and the Quality tab's provider check opened `.env` without an encoding,
  while `_write_credential_to_env()` and python-dotenv use UTF-8. On Windows with a CJK code page
  (cp950, cp936, cp932) one non-ASCII character, even in a comment, made the whole file read as
  empty, so a `GROQ_API_KEY` added by hand was still reported missing; single-byte code pages
  showed non-ASCII values garbled. Both readers use UTF-8 now.
- Complete the Español Knowledge Graph translations for all graph controls, layout options and filter tooltips.
- **Tag-only and time-only search, tag search and `memory_list` returned superseded versions (#1803).**
  On sqlite-vec, `memory_search` without a `query` (tags or time only), exact mode, `memory_list`,
  the `search_by_tag` handler and the dashboard's `POST /api/search/by-tag` built their results
  without going through `retrieve()`, so the old versions left behind by `memory_update` with
  `versioned: true` came back as if current, while the same search with a query hid them. These
  paths now hide superseded versions unless `include_superseded` or `as_of` asks for them, and
  `memory_list` totals and pages count current versions only. The storage methods behind them
  (`get_all_memories`, `count_all_memories`, `search_by_tag`, `search_by_tags`) keep every live
  row by default for sync, export and maintenance callers.
**Dashboard text built in JavaScript stayed in the old language after a language switch (#1807).** `setLanguage()` now re-renders the active view: the dashboard and search results from the data already loaded, the analytics reports, documents, manage and quality views through their own loaders. The knowledge graph is not reloaded, so its camera stays put. The "All types" search filter option is translated in place, keeping the selected filter. Reloading the manage view also keeps the tag selected for bulk delete, and no longer stacks a click handler per visit, which made Rename open its prompt once more on every reload.
- **The Settings tab names and the Environment, System Info and Backup tabs stayed in English in every language, and Last Backup read "5m ago ago" (#1812, calude-bot).**
  The seven tab names, the Environment tab's header, labels and toasts, the System Info
  `N/A`/`Enabled`/`Disabled`/`Error` values and uptime units, the Backup tab's status texts and
  the Backup History modal come from 40 new keys in all ten catalogs now. `formatTimeDelta()`
  is split into a translated duration (`formatDuration()`) and a translated `{time} ago`, so the
  sync cadence takes the duration instead of cutting " ago" off English text, and
  `checkBackupStatus()` no longer appends a second " ago". Fields that JavaScript fills drop
  their static `data-i18n` key, so a language switch cannot put `Never` or `Loading...` back over
  a loaded value, and a failed System Info load finds its pending fields by `data-loading`
  instead of comparing their text with the English `Loading...`.
- **The Settings Server tab and the restart overlay stayed in English in every language (#1814, calude-bot).**
  Their labels, buttons, status texts, confirmation dialogs and toasts were literals in
  `index.html` and `app.js`. They come from 32 new `modal.settings.server.*` keys in all ten
  catalogs now, and error details from the server are passed in through `{error}` as they are.
  A status that shows a value (the commit count, the restart attempt) drops its `data-i18n` key,
  so a language switch cannot put back the field's initial text.
- **The header controls, delta-sync panel and connection status stayed English in every language (#1816).**
  The header button tooltips and screen-reader names, the delta-sync panel (schedule line,
  peer list, per-peer metrics and sync-details disclosure) and the connection indicator wrote
  their text as literals in `index.html` and `app.js`, so no catalog could translate them.
  They now read 47 new `header.*`, `sync.*`, `status.*` and `toast.connectionInsecure` keys from
  all ten catalogs; `status.connected` and `status.disconnected` were already translated and are reused.
- **Activity report showed English weekdays, weeks and hours in every language (#1819).**
  `/api/analytics/activity-breakdown` built its labels (`Monday`, `Week 45 (2026)`) as
  English display text and `peak_times` copied them, so no catalog could translate them,
  and the heatmap formatted month names in the browser locale instead of the dashboard
  language. Each breakdown item now also carries `hour`, `weekday` or `iso_year` and
  `iso_week`, and the response adds `peak_periods`; `label` and `peak_times` are unchanged
  for existing clients. The dashboard renders weekdays, hours and months with `Intl` in
  the selected language and week labels through the new `analytics.weekLabel` key.
- **`memory_update` said versioned updates work on sqlite-vec only (#1823, henry201605).**
  Milvus has supported `versioned=true` since #1399, but the tool schema MCP clients read
  still listed sqlite-vec alone, so a working call on Milvus looked unsupported. It now
  lists sqlite-vec and Milvus, and a test keeps the list in step with the backends that
  implement it. `docs/milvus-backend.md` also gains the `content_lower` and `sparse_vector`
  fields, the BM25 index, and the `_graph` / `_access` side collections.
- **Milvus still listed superseded versions in `memory_list` and tag search (#1824, henry201605).**
  #1805 hid them on sqlite-vec, but Milvus accepted `include_superseded` and ignored it, so
  `memory_list` kept listing the old versions left by a `versioned: true` update and
  counting them in `total`, and `search_by_tag` / `search_by_tags` returned them. Milvus
  now drops them before paging when `include_superseded` is false, and counts current
  versions only. The storage default still keeps every live row for export, sync and
  consolidation.

### Removed

- **Retired the redundant standalone API overview page (#1746).**
  The dashboard API view and generated Swagger/ReDoc documentation already cover
  its contents. Removed the extra dashboard link and page assets; existing
  `/api-overview` bookmarks permanently redirect to `/api/docs`, including behind
  reverse proxies with a URL prefix.
- **Require Python 3.11 or newer (#1770).** Python 3.10 reached end of life on October 1, 2026 and cannot install the patched filelock releases. Update both distributions, installers and setup instructions, add a Python 3.11 CI check, and regenerate the lockfile without the vulnerable Python 3.10 dependency branch. Existing Python 3.10 installations must upgrade their interpreter and recreate their virtual environment before installing this release.

### Internal

- **Resonance search measured against cosine (#1674).**
  `scripts/benchmarks/benchmark_resonance.py` runs DevBench, LoCoMo, 50 negation minimal
  pairs and an endpoint latency suite. No mode clears the promotion rule: on the negation
  pairs it was meant to separate none beats cosine, the DevBench and LoCoMo differences
  are one and about ten queries, and a request costs 0.17 s at 1,000 memories and 3.4 s
  at 20,000. The endpoint stays experimental; `docs/agents/http-generic.md` now carries
  the measured limits.
- **The rerank stage measured on the negation pairs (#1674, #1697).**
  `scripts/benchmarks/benchmark_negation_rerank.py` compares plain cosine with the opt-in
  `rerank` flag on the 50 minimal pairs plus distractors from the resonance measurement:
  cosine scores 0.63 pairwise accuracy and reranking the top 40 lifts it to 0.87 (+24.0 p.p.,
  paired 95% CI [+14.0, +34.0], 27 queries improved and 3 regressed); on a multilingual index
  the baseline is already 0.77 and the stage takes it to 0.89 (+12.0 p.p., 95% CI
  [+5.0, +19.0], 13 improved and 1 regressed). Explicit negation goes 0.88 → 1.00; implicit
  negation moves 0.32 → 0.48 on the English index (at chance level, 12 of 25 decisions) and
  0.28 → 0.56 on the multilingual one (14 of 25), so the gap that motivated the resonance
  experiment is narrowed, not closed.
  The harness aborts if the stage degrades to fail-open and measures pool coverage on the
  pre-rerank ranking.
- **filelock moved off 3.24.3 (#1702).** Dependabot flagged three filelock advisories
  (GHSA-v4x8-3wr5-3wq8 high, GHSA-567q-5qvw-pf92 and GHSA-9vhv-jxww-xfm5 low), all
  in `ReadWriteLock` and `SoftFileLock`, neither of which this project calls; filelock
  only arrives through torch and huggingface-hub. Python 3.11 and up now resolve to
  4.2.4. The fix requires Python 3.11, so the 3.10 resolution stops at 4.1.0, which is
  still inside the advisory range.
- **The Milvus CI suite runs in parallel (#1730).** Both pymilvus legs now run
  `tests/storage/test_milvus*.py` with pytest-xdist instead of serially. They were
  about as slow as the ML-extras job, so the workflow could not get faster while
  either one stayed serial.
- **The ML-extras CI tests run as two shards (#1731).** They were the longest job in
  the CI workflow, so every pull request and every release waited on them. Each shard
  now runs half of the test files on its own runner. The required check keeps its
  name, `Tests with ML Extras (transformers paths)`, so the branch ruleset is
  unchanged. Set `MCP_TEST_SHARD=<i>/<n>` to run one shard locally.
- **Prepared good first issues can be claimed without waiting for a manual assignment (#1749).**
  A standalone `/claim` on an issue labelled both `good first issue` and
  `auto-assign` now assigns the earliest eligible claimant and confirms the
  assignment in a comment. Earlier claims, withdrawals, existing work and issues
  without the explicit opt-in still need maintainer confirmation. The workflow
  refreshes Claim Check itself so automatic assignments clear stale warnings.
- **Patch minimatch in the bridge test dependencies (#1767).** Both JavaScript test projects now lock minimatch 11.0.3 to address GHSA-g3hv-75wg-m249. Update glob alongside it so Mocha can still discover tests through wildcard paths.
- **Keep the quality-gate skip test independent of the runner image.** Include `dirname` in the test's restricted tool path so the gate can locate its helper before reporting that the analysis backend is unavailable. The harness still excludes Python and Gemini to exercise exit code 3.
- Remind contributors about unanswered review threads after 48 hours, with one final follow-up after seven days. Route threads with an author reply into the daily maintainer digest.

## [12.4.0] - 2026-10-26


### Added

- **Negotiate peer compatibility before scheduled delta-sync (#1505).** A read-authenticated
  capabilities endpoint advertises the delta-sync protocol range, event-envelope schema,
  embedding identity, and package version. Scheduled peers stop before exchanging events
  when they have no common protocol, a different event schema or embedding identity, or
  do not advertise capabilities; `/api/sync/status` exposes each peer's latest result.
  `/api/health/model` identifies hash-fallback embeddings so an HTTP hybrid secondary
  refuses to start against a degraded hub instead of mistaking it for the configured
  model.
- **Claude Code hooks: an opt-in inter-agent inbox (#1526, Forest537).**
  `docs/agents/README.md` documents agents using one memory service as a message bus via a sentinel tag (`msg:cluster`), but the reading side was entirely manual — nothing polled, nothing remembered what had been read. The hooks now poll the configured tags on session start and on prompts (throttled by `inbox.checkIntervalMinutes`, and by the state file rather than an in-memory cooldown, since every hook invocation is a fresh process) and inject the new messages as their own block. The last-seen marker advances only after a successful query. Per #1599 the marker throttles but does not gate delivery: each check queries from `marker - inbox.overlapMinutes` and drops rows already delivered by `content_hash`, so a message that reaches the store after a check while carrying an older `created_at` — the normal case under delta sync, and the clock-skew case — is still delivered, exactly once. Off by default; the config keys and the output format match the OpenCode client (#1527/#1541/#1636).
- **Expose Delta-Sync settings in the Environment tab (#1556).** The web configuration now lists the sync event log, schedule, peers, and push allow-list while masking peer API and basic-auth credentials.
- Add an opt-in `rerank` flag to `memory_search`: a second-stage ONNX cross-encoder reorders the top `MCP_RERANK_CANDIDATES` results when `MCP_RERANK_ENABLED` is set, fails open to the unreranked order, and never touches the default path.
- Apple Foundation Models work as a local LLM provider on macOS 27: point the OpenAI-compatible quality scorer or the harvest provider chain at `fm serve`. The three OpenAI-compatible call sites (quality scorer, harvest rewriter, harvest classifier) now send `"stream": false` explicitly, because `fm serve` streams by default and the requests used to fall through to the next provider. New guide: `docs/guides/apple-foundation-models.md` (#1666).
- Experimental `POST /api/memories/resonance-search`: ranks memories by wave interference instead of cosine similarity, after the ResonanceDB approach in arXiv:2509.09691. It converts the stored embeddings to complex waveforms at query time, so no schema change. Modes `resonance`, `phase` and `hybrid` (default), a `store` field like `/api/search`, and superseded memories stay hidden. Works on `sqlite_vec` and `hybrid`, and answers 501 on other backends (#1673).
- **Per-store OAuth scope enforcement (#1681).** OAuth scopes were global
  (`read`/`write`/`admin`) regardless of which store partition a request targeted, so any
  read-scoped token could read or subscribe to every store. Tokens may now carry
  parameterized `read:<store>` / `write:<store>` scopes; a global `read`/`write` still grants
  every store, so existing tokens (and anonymous/API-key access) are unchanged. Enforced on
  the store-carrying HTTP routes (memories, search, analytics), on the `/api/events` SSE
  subscription (a store-restricted token may subscribe only to its stores, never the
  firehose), and on the MCP `tools/call` transport. Cross-partition access (`store=all`)
  requires the global scope. The `client_credentials` grant now honors a requested narrow
  scope — including store-scoped grants — while never issuing `admin`, so store-restricted
  machine tokens are issuable. A new `MCP_ANONYMOUS_SCOPE` setting makes the scope granted to
  anonymous callers configurable (default `read write`, unchanged): narrowing it to, e.g.,
  `read:default` lets authenticated per-store agents and read-only anonymous callers share one
  instance without an all-or-nothing switch, and is the control for whether anonymous callers
  may write the shared commons.
- **Per-client OAuth scope ceiling (#1681).** A client's `scope` declared at Dynamic Client
  Registration is now persisted (`allowed_scope`) and enforced as a permanent ceiling: a later
  `client_credentials` token request or `/authorize` request may narrow within it but a request that
  exceeds it is rejected with `400 invalid_scope` (rather than silently downscoped), and a
  `client_credentials` request with no scope now defaults to the client's ceiling. A client that
  declares no scope at registration remains unbounded (may request any non-admin scope), so existing
  clients — and any already stored with a NULL `scope` column — are unchanged. This closes the gap
  where any registered client could request any (non-admin) scope regardless of what it registered
  for; combined with per-store scopes, a client can be pinned to exactly its partition at
  registration time.
- **SSE tickets inherit the minting credential's store scope (#1681).** The single-use SSE ticket
  (issue #1117) was issued with a fixed global `read` scope; combined with per-store scopes that
  would let a store-restricted token exchange it for a firehose connection. A ticket now carries only
  the caller's `read` / `read:<store>` grant, and `/api/events` enforces it exactly as it enforces a
  bearer token, so a per-channel agent's SSE connection stays confined to its own partition.

### Fixed

- **Re-sending deleted content no longer revives it silently (#1560, also #1468, massimiliano1991).**
  A stale client that POSTed content the server had deleted got the server's own delete
  stamped as `recreate_of` — a deliberate re-create by construction — and the tombstone was
  purged. `storage.store()` / `store_batch()` take a tri-state `recreate` (`None` keeps
  today's behaviour for every direct caller; `False` refuses when a delete is on record,
  leaving the tombstone and appending no create event; `True` revives explicitly).
  `MemoryService.store_memory()` passes `False` unless `restore_deleted` is set: REST answers
  **409** naming the delete's `event_id`, HLC and date, the MCP `store_memory` tool answers
  `success=false` with "pass restore_deleted=true to bring it back", harvest and auto-capture
  report the refusal as `skipped`. The bundled Codex hook treats a 409 as handled instead of
  re-sending the same capture every run, and does not report it as saved. A harvest session
  whose remaining candidates were all refused counts as finished when the LLM rewrite skipped
  one on purpose, and stays pending only when the rewrite lost one.
  Backends advertise the refusal with `supports_recreate_refusal` (sqlite-vec, the HTTP client,
  hybrid when its primary does); `recreate_kwargs()` forwards the flag only to those, so a
  backend or test double that still has the previous `store()` signature keeps getting the
  pre-#1560 call. An explicit restore through hybrid is carried to the secondary with the
  queued sync operation; a chunked write that had some chunks refused names them in its reply.
- **The dashboard's Quality tab now saves its settings (#1671).**
  The AI provider dropdown and the quality-boost toggle were never read by anything, the
  toggle rendered checked although the boost is off by default, and the "Current Provider"
  box was hardcoded. A new admin-only `POST /api/config/quality` writes
  `MCP_QUALITY_AI_PROVIDER` and `MCP_QUALITY_BOOST_ENABLED` to `.env` and restarts the
  server; the tab loads both from `/api/config/env` and gets a "Save & Restart" button.
  Values are checked against the choices the Environment tab already lists, and a provider
  whose API key is missing (groq, gemini) is refused up front, because
  `QualityConfig.validate()` would otherwise stop the server from coming back. Saved values
  also apply after the restart when the old value had already been loaded from `.env`.
- **Document loaders logged caller-provided paths and parser errors unsanitised (#1146, #1677, massimiliano1991).**
  `ingestion/semtools_loader.py`, `json_loader.py`, `csv_loader.py`, `text_loader.py` and
  `pdf_loader.py` put the path of the file being ingested, the parser's error text and the
  `semtools` stderr into the log through f-strings, so a newline in any of them forged a log
  line. They go through `_sanitize_log_value` now; the five modules are in the guard's
  `GUARDED_MODULES` list and a test per loader fails if the newline comes back.
- **`LOG_LEVEL` was ignored once the HTTP server handled its first MCP request (#1679).**
  `client_detection` falls back to strict `claude_desktop` mode whenever no known client
  is the parent process, as in Docker or under systemd, and in that mode
  `DualStreamHandler` dropped every record below WARNING. The first MCP-over-HTTP request
  installs that handler, so `LOG_LEVEL=INFO` (the Docker default) had no effect from then
  on. Strict mode now only keeps output off stdout and follows `LOG_LEVEL`, which still
  defaults to WARNING. The per-load "Tags with invalid namespaces" line moves to DEBUG, and
  so do the lines that logged the user's search text: the sqlite-vec `retrieve()` query,
  the `recall_memory` handler's original and cleaned query, and Cloudflare `recall()`'s
  semantic query.
- **The tag taxonomy rejected namespaces the server writes itself (#1680).** `harvest:`,
  `source:`, `conflict:` and `confidence:` tags, written by harvest, hostname tagging, sync
  import, conflict detection and the session-end hook, were reported as invalid on every
  load. They are now built-in namespaces, and `MCP_CUSTOM_TAG_NAMESPACES` registers more
  (comma-separated), the way `MCP_CUSTOM_MEMORY_TYPES` extends the memory-type ontology.
  The "invalid namespaces" message lists the live set; it had named six namespaces after
  `agent:` became the seventh.
- **Milvus never matched a tag or exact-content query containing `_` (#1684, henry201605).**
  The `like` helper removed `%` and `_` from the value instead of escaping them, so
  `upload_id:abc123` was searched as `uploadid:abc123`. Every tag lookup, count and
  tag-based delete on Milvus found nothing for such tags, including the `upload_id:`
  tag that the dashboard's document delete and chunk-view endpoints look uploads up
  by. Exact-content search for text such as `my_package` failed the same way. Both
  characters are now escaped, and tag-based deletes re-check each row's tags before
  deleting it.
- **Per-store scopes no longer reach outside their store (#1690).** A `read:<store>` /
  `write:<store>` grant authorized any MCP tool call that named the store, including tools
  that ignore `store` (`memory_quality`, `memory_cleanup`, `memory_resolve`,
  `memory_consolidate`, the mistake-note tools) and `memory_search` with `include_beliefs` or
  `fallback`, which read every partition. A per-store grant now covers only the tools that
  confine themselves to the store (`memory_store`, `memory_store_session`, `memory_search`,
  `memory_list`, `memory_delete`, `memory_update`) and only without those two arguments;
  everything else needs the global scope, including `memory_explore` and `memory_detail`,
  whose entity names come from a graph that has no store partition. The SDK
  transports and the `/mcp` shim share one rule. Store-restricted credentials are also
  refused, over MCP and REST, on backends whose `get_by_hash` ignores `store` (cloudflare,
  milvus, remote_http), where `GET /api/memories/{hash}` returned another store's memory.
  They work on sqlite_vec and hybrid until the storage layer enforces `store` (#1683).

### Removed

- **Retired the remaining ChromaDB-era scripts that imported the removed backend (#1621, Parth-Jadhav-2004).**
  Eleven validation, migration and testing scripts failed at runtime with `ModuleNotFoundError` on
  `mcp_memory_service.storage.chroma` or `chromadb`; they, and the doc references pointing at them, are
  gone. Legacy ChromaDB data is converted with the v7.6.0 `chromadb-legacy-final` release instead, as
  `docs/guides/chromadb-migration.md` now describes. The dead ChromaDB branches also left
  `migrate_to_cloudflare.py` and `test_installation.py`.

## [12.3.1] - 2026-10-23

### Fixed

- **Refresh independent TLS trust stores after the eMudhra CA compromise.**
  CI and Docker bootstrap now require pip 26.2.2 and uv 0.13.4 or newer. The lite
  package and hand-curated Docker dependencies require certifi 2026.10.19, matching
  the main package. Docker builds reject the affected root certificates before
  bootstrapping pip and after installing application dependencies; CI builds both
  standard and slim images. Existing installations must also update their package
  managers, operating system certificates, and any custom trust bundles.

## [12.3.0] - 2026-10-23

### Added

- Codex lifecycle hooks report memory load and save status through `systemMessage`, making successful hook activity visible in the session (#1648, dodoshell).

### Fixed

- **Bootstrap reads preserve agent session state (GHSA-xhjp-vf97-77wf).**
  `get_bootstrap_profile` now requires write scope because it resets session
  counters when a fresh start is due. Read-only clients can use
  `memory://agent/{agent_id}/bootstrap`, which preserves the counter, timestamps,
  sync events, and fresh-start signal. Counter lookup no longer writes access
  metadata through semantic retrieval. Reported by @3099404236.
- **Dashboard toggle, sliders and checkboxes still used the old blue (#1548, ozenyunus35).**
  The checked toggle switch was hard-coded to `#2563eb`, and the range sliders and
  checkboxes had no `accent-color`, so the browser drew them in its default blue.
  `body` now sets `accent-color: var(--primary)`, and the remaining `#2563eb`,
  `#3b82f6`, `#60a5fa` and `rgba(59, 130, 246, …)` values in `style.css` use the
  brand variables or `rgba(25, 194, 218, …)`.
- **OpenCode inbox delivery across polling boundaries (#1636, guamiao).** The inbox re-queries a configurable overlap window and drops previously delivered rows, so messages that arrive around a polling boundary are picked up without being shown twice.
- **The hybrid health check said `syncing` while every Cloudflare call failed (#1638).**
  It reported `cloudflare_sync: syncing` whenever the background sync loop was alive, so a
  container with broken DNS synced nothing for 16 days without the health check noticing.
  It now reports `sync_failing` when the sync service reports Cloudflare unreachable, and
  exposes `cloudflare_available` and `consecutive_failures` next to the status.
- **`memory_search` failed on every call with the Milvus backend (#1650).**
  Since #1297 the MCP search handler passes `agent_id` to `storage.search_memories()`, `None`
  included, and Milvus is the only backend that overrides that method — its signature stopped
  at `store`, so each call raised `unexpected keyword argument 'agent_id'`. Milvus now accepts
  the keyword: without an agent the search runs as before, and a non-None `agent_id` returns an
  error result, as `get_all_memories` and `count_all_memories` already refuse it. The signature
  conformance test now checks `agent_id` on every backend, alongside `store`.

### Internal

- **PR CI runs shorter (#1642).** A push to a PR now cancels the run for the commit it
  replaces; pushes to main keep one run per commit. The two Milvus legs run only when a
  PR reaches code the Milvus suite imports (by package prefix), and always on main.
  Each pip-installing job restores its own download cache, keyed on `pyproject.toml`.
- **CI installs dependencies with uv instead of pip (#1643).** The test jobs build a venv
  with a pinned uv from the runner's python3 and put it first on PATH; installs took
  18-77 s per job with pip. The per-job download cache now holds `~/.cache/uv`.
- **Tests share the default ONNX InferenceSession across a run (#1644).** The autouse
  fixture that empties the embedding model cache after every test made each storage
  setup create a new ONNX session for all-MiniLM-L6-v2, about 0.3 s each. A
  session-scoped fixture now hands out one session per provider list for that model
  file only; everything else still reaches the real constructor. Locally the ML extras
  suite went from 537 s to 216 s and the default suite from 686 s to 228 s.
- **The ML extras job prints its 25 slowest tests and setups (#1645).** It is the
  longest CI job; `--durations=25` puts the data for the next speed-up in every run's log.
- **CI tests the default job against `uv.lock` (#1647).** No job read the lock, so a
  Dependabot uv bump ran tests on exactly what main installed. Tests + Coverage and the
  prove-fix job now install with `uv sync --frozen`; the ML extras and Milvus jobs keep
  resolving from `pyproject.toml` to catch upstream breakage.
- **Tests + Coverage and ML extras run in parallel with pytest-xdist (#1649).** Both
  jobs use `-n auto`, one worker per runner core; each worker gets its own temp test
  database from `tests/conftest.py`.

## [12.2.1] - 2026-10-21

### Fixed

- **security:** `certifi` must now be at least 2026.10.19 (Dependabot alert #215, GHSA-6q48-6c7w-9gw2, critical). Older bundles trust the `emSign ECC Root CA - G3` root, under which eight intermediate CA keys were compromised; with one of them and an on-path position, an attacker can intercept the HTTPS calls the service makes through `httpx` and `requests` (Cloudflare sync, Hugging Face downloads, external embedding and LLM APIs). `certifi` was only a transitive dependency, so `pip install --upgrade mcp-memory-service` kept whatever version was already installed; the new floor in `pyproject.toml` makes pip upgrade it. `uv.lock` moves from 2024.12.14 to 2026.10.19. The v12.2.0 Docker images already ship 2026.10.19.

- Bound the on-store belief check with `MCP_NLI_ON_STORE_BUDGET_S` (2 s default) and `MCP_QUARANTINE_MAX_BELIEFS`, log truncated checks as WARNING, and add the opt-in `MCP_NLI_ON_STORE_ASYNC` mode (#1630).

## [12.2.0] - 2026-10-21

### Added

- **OpenCode inter-agent inbox (#1527, YaoSong808).** With `inbox.enabled`, the plugin checks
  `/api/search/by-tag` for messages other agents stored under sentinel tags such as `msg:cluster`,
  on the first prompt of a session and then at the configured interval, and adds them to the
  system prompt as untrusted data: one escaped JSON object per line inside
  `<untrusted-peer-messages>`, the format the Claude Code hooks will share (#1526). The agent's
  own `agent:<id>` messages are excluded before the display cap, backlogs arrive oldest-first,
  and the last-check marker is written under a cross-process lock. Delivered messages stay in
  the block for the rest of the session, up to the 10 most recent. Disabled by default.
- **Store-scoped SSE subscriptions (#1569).** `GET /api/events` delivered every
  store's `memory_stored` and `memory_deleted` events to every connection, so a
  client interested in one partition still received and discarded the rest. The
  endpoint now accepts `?store=<name>` (repeat it for several; omit it or pass `all`
  for the firehose) and delivers only matching events plus system-wide
  events (heartbeat, health, connection lifecycle). `Last-Event-ID` replay is scoped
  the same way, so a reconnecting subscriber is never replayed another store's
  buffered events. Default behaviour with no `store` parameter is unchanged.
- **Native Codex lifecycle memory hooks (#1574).** Load project memories at session
  start and after compaction, capture new decisions and learnings, and checkpoint
  incremental session outcomes. The installer preserves existing hooks and memory
  settings; offline tests cover installation, deduplication, and failure handling.
- **Per-agent rate limiting for MCP tool calls (#1593, juliasadler; closes #1096).**
  Callers are keyed by the client-sent `X-Agent-ID` request header — read from the
  transport layer, never from tool arguments — falling back to the socket peer IP
  and then one per-process bucket. Unlimited by default; configure with
  `MCP_RATE_LIMIT_PER_MINUTE` or per-tool `MCP_RATE_LIMIT_<tool>` overrides.
  Denied calls get an MCP error (`-32029` / `rate_limit_exceeded`) carrying
  `retry_after_seconds`. This is fairness between cooperating agents, not abuse
  protection: a client that rotates the header gets a fresh bucket. The denied
  call returns a `CallToolResult`, which the SDK's `call_tool` decorator only
  passes through from `mcp` 1.19.0 on, so the `mcp` floor moves from 1.9.2 to
  1.19.0.
- **`scripts/hermes/install.py`: register the MCP server with Hermes and verify the round trip.**
  Registers `mms` through `hermes mcp add`, then refuses to report success unless
  `hermes mcp list` shows the server on the requested port and enabled, and a tagged probe
  memory survives a write/read cycle. `hermes mcp add` exits 0 even when it cancels its
  interactive prompt, so the exit code is never treated as evidence. Supports `MCP_API_KEY`
  (Bearer on `/health` and `/mcp`, with an explicit 401 message). The probe is deleted after
  verification, `--dry-run` prints the plan, `--uninstall` removes the registration and returns
  non-zero when it fails. Scope is registration plus round trip only: starting the server,
  lifecycle hooks and usage skills are separate work.

### Fixed

- **retrieval:** `retrieve_memories` filtered by `tags`/`memory_type` only after fetching `n_results` rows, so any match outside that first window was lost — `mistake_note_search` returned `{"notes": [], "count": 0}` over a populated table. The fetch now over-fetches when a filter is present and truncates to `n_results` after filtering.
- **maintenance:** the embedding migrator re-created the `memory_embeddings` vec0 table with a fixed DDL, dropping the `store` partition key used by current schemas — every store-scoped query then failed with `no such column: store`, `semantic`/`ranked`/`exact` returned zero results while `hybrid` kept working, and the script still reported success. It now preserves the existing DDL (substituting only the vector dimension) and re-populates the partition column from `memories.store`.
- **maintenance:** the migrator no longer prompts when the memory service appears to be running in a non-interactive context (CI, scripts): it aborts with a clear message unless `--yes` is passed. Databases without a `memories.store` column keep the previous read path instead of failing with `no such column: store`.
- **The dashboard stopped putting the long-lived API key in SSE URLs (#1117).**
  `EventSource` cannot set an `Authorization` header, so the web UI authenticated
  every live-update connection with `GET /api/events?api_key=<key>`. uvicorn's
  access log records the whole request line, so each SSE connection — and every
  automatic reconnect — wrote the key in cleartext into
  `~/.local/share/mcp-memory/logs/server.log`. TLS does not help there: it
  protects the wire, not the log. The file outlives the session and gets pasted
  into bug reports. Access-log redaction had already landed, which hid the leak
  without closing it.

  `POST /api/events/ticket` now exchanges real credentials (Bearer or
  `X-API-Key` header) for a ticket that is single-use and expires in 60 seconds,
  and the browser connects with `?ticket=…`. A pasted log line now holds
  something that is dead within a minute and cannot be replayed. The
  `?api_key=` query parameter is **no longer accepted** — requests using it get
  a warning naming the migration rather than a silent 401. `X-API-Key` as a
  header is unchanged, since headers do not reach the access log.

  The OAuth `?token=` query fallback still exists and has the same shape of
  exposure; it is left alone here because those tokens are already short-lived
  and revocable.
- **Limit semantic duplicate checks to the target store (#1517).** Similar content in another store no longer blocks an insert; global exact-hash uniqueness remains, and cross-store conflicts name the store that already contains the content.
- **Apply a restrictive Content Security Policy to dashboard pages (#1547).** The dashboard, API overview, and SSE test page now load behavior from external scripts instead of inline scripts and handlers. The dashboard policy allows its import map by an exact SHA-256 hash and limits scripts, connections, frames, and other resources to the required sources.
- **Gemini custom apps rejected with HTTP 400 at /oauth/authorize due to OAuth state length limit (#1554, #1553).**
  The hard-coded 1024-character cap on the OAuth `state` parameter was too low for some clients (Gemini custom apps send ~2400 characters). `MCP_OAUTH_MAX_STATE_LEN`, `MCP_OAUTH_MAX_SCOPE_LEN` and `MCP_OAUTH_MAX_REDIRECT_URI_LEN` are now configurable via environment variables (defaults: 4096 / 1024 / 2048). These limits are read at process startup; changing them requires a restart.
- Delta-sync (#1564, regression from #1562): a re-create AFTER the tombstone row was
  purged now still stamps `recreate_of`. `_recreate_of_for` elected the dominant delete
  ONLY when a soft-deleted tombstone row was still present; once `purge_deleted` /
  `_purge_tombstone` hard-deleted that row (hybrid does this automatically after
  `TOMBSTONE_RETENTION_DAYS`, default 30), the re-create emitted `recreate_of=""` (EMPTY),
  which apply treats as delete-wins — the origin went live while peers stayed deleted,
  permanently. The tombstone guard was redundant: `sync_events` only carries `op='delete'`
  when a live row was actually deleted, so a fresh create (never deleted) has no delete
  rows and still returns `None`. The lookup now decides solely from the recorded delete in
  `sync_events` (which purge never touches), independently of the tombstone row. (#1564)
- **Hybrid search gave the strongest keyword matches the lowest keyword score (#1567, debashishthakur).**
  `_normalize_bm25_score()` read FTS5's bm25() as if 0 were a perfect match, but FTS5
  negates it: a better match is more negative and 0 means no match. In the default
  `weighted_average` fusion a memory matching more of the query terms therefore scored
  lower on keywords than one matching fewer. Ranks now map through `x / (1 + x)` on
  `x = -rank`, which keeps the order and stays between 0 and 1.
- **`mode="hybrid"` ran vector-only search on the hybrid backend (#1576, debashishthakur).**
  `search_memories()` takes the hybrid path only when the backend has
  `retrieve_hybrid()`, which lives in the SQLite-vec mixin. `HybridMemoryStorage`
  wraps a SQLite-vec primary but did not forward the method, so on the recommended
  backend `mode="hybrid"` silently fell through to plain vector search and BM25 never
  ran. It now delegates to the primary, the same way `retrieve()` does.
- **Hybrid search with RRF fusion could return memories from other stores (#1576, debashishthakur).**
  With `MCP_HYBRID_FUSION_METHOD=rrf`, `retrieve_hybrid()` returned before the store
  filter added in #1466, and BM25 matches every store, so a store-scoped search could
  include other partitions. Both fusion paths now apply the store filter before
  truncating.
- **Discovery client logged mDNS announcements and remote errors unsanitised (#1577, part of #1146, massimiliano1991).**
  `discovery/client.py` interpolated the name and url another host announced over mDNS, the error of a failed health check and the text of a failed capabilities fetch straight into its log lines, so a newline in any of them forged a log record. They go through `_sanitize_log_value` now; the module is in `GUARDED_MODULES`, and a runtime test covers the listing, the selection and the two error paths.
- **Milvus `retrieve_with_quality_boost` did not take the `store` argument of the base interface (#1578, CodeQL alert 608).**
  `MemoryStorage.retrieve_with_quality_boost` gained `store` with the multi-store work, but the Milvus override kept its old signature, so any caller passing `store` to a Milvus backend got a `TypeError`. The override now declares `store` and forwards it to `retrieve()` on both the plain and the reranking path.
- **Memory exporter logged the output path unsanitised (#1584, part of #1146, massimiliano1991).**
  `sync/exporter.py` interpolated the export path it was given (the `--output` argument of `scripts/sync/export_memories.py`) straight into its start and completion log lines, so a newline in the path forged a log record. The path goes through `_sanitize_log_value` now, the count and size are logged lazily, the module is in `GUARDED_MODULES`, and a runtime test forges a newline into the path.
- **Connected memories got no decay boost on SQLite-Vec and Hybrid (#1592, debashishthakur).**
  Decay looks connection counts up by content hash, but the SQLite
  `get_memory_connections()` returned tag-group counts keyed `tag:<name>`, so every
  lookup missed and `connection_boost` stayed at 1.0. It now counts graph neighbours per
  content hash from `memory_graph`, as Milvus already did: `has_entity` rows and
  soft-deleted memories are left out, and a symmetric edge stored as two rows counts as
  one neighbour.
- **A versioned memory dropped out of its own store (#1594, serhiizghama).**
  `update_memory_versioned()` wrote the new version into the `default` store
  whatever store the old one was in, so after `memory_update(versioned=true)` or a
  harvest evolve the memory dropped out of searches scoped to its own store. The
  new version now inherits the old row's store.
- honour `X-Agent-ID` on the streamable-http transport, resolving memory authorship as explicit argument > request header > `MCP_AGENT_ID` across `store_memory`, `evolve_memory` and harvest `auto_commit`
- **A failed tool call now answers with `isError: true` instead of a successful
  envelope carrying error text (#1601).** The tool dispatcher caught every
  exception, formatted it as `{"error": ...}` and returned it as ordinary content,
  so `isError` stayed `false` for writes that were actually refused — a duplicate
  rejected by semantic dedup, for instance. Automation that trusts `isError`
  (harvesters, importers, integration probes) counted those writes as stored while
  nothing reached the database. The dispatcher now logs and re-raises, which the
  SDK maps to `isError: true`; `memory_store` and `memory_store_session` likewise
  raise on a refused write instead of returning the error as text.
- **Rate limiting did not apply to the `mcp-memory-server` entry point (closes #1606).**
  Its FastMCP tools call `MemoryService` directly and never go through
  `MemoryServer.call_tool`, where #1593 added the per-caller limiter, so
  `MCP_RATE_LIMIT_PER_MINUTE` and the per-tool overrides had no effect there. Each of
  its 8 tools now runs the same check first, with the caller read from `X-Agent-ID`,
  then the peer IP. A denied call returns `isError: true` with the same
  `rate_limit_exceeded` payload, and a limiter failure lets the call through. Per-tool
  overrides use this server's tool names, e.g. `MCP_RATE_LIMIT_store_memory`.
- **maintenance:** removed `scripts/maintenance/repair_memories.py` (#1613). It had not parsed since the scripts reorganisation in September 2025, and fixing the indentation would not have helped: it repaired content hashes through `ChromaMemoryStorage`, a backend the service no longer ships.
- **Configuration modules logged environment strings unsanitised (#1616, part of #1146, massimiliano1991).**
  `config/search.py`, `config/quality.py` and `config/backup.py` interpolated the values they read from the environment straight into their import-time log lines, so a newline in `MCP_HYBRID_FUSION_METHOD`, `MCP_QUALITY_AI_PROVIDER` or `MCP_BACKUP_INTERVAL` forged a log record. The three strings go through `_sanitize_log_value` now, the parsed numbers are logged lazily, the modules are in `GUARDED_MODULES`, and a test reloads each module under a forged value.
- **A sqlite-vec database created before v8.7.0 now finishes its schema upgrade (#1622).**
  `initialize()` ran the migrations without creating the `metadata` table that the
  runner stores `schema_version` in, so migration 008 failed and every later
  migration — including 017's `embedding_pending` — was skipped: `retrieve()` and
  `search_by_tag()` returned nothing on intact data. The existing-database path now
  creates the table before the runner starts.
- **`memory migrate` now finishes the schema upgrade of a sqlite-vec database created before v8.7.0 (#1628).**
  `#1622` fixed the service path, but `memory migrate` opens the file with a plain
  `sqlite3.connect()` and calls `MigrationRunner.run_pending()` directly, so it never
  went through `initialize()` and never created the `metadata` table the runner stores
  `schema_version` in. Migration 008 applied its DDL, the `schema_version` write then
  failed with `no such table: metadata`, and the rollback took 008 with it: every later
  migration — including 017's `embedding_pending` column on `memories` — was skipped, and
  `retrieve()` / `search_by_tag()` returned nothing on intact data. `MigrationRunner` now
  creates `metadata` next to its registry table before any pending migration runs, so
  both callers are covered; `--dry-run` still writes nothing.
- Delta-sync (#1522 finding 2): a concurrent `create` carrying a STALE/unrelated
  `recreate_of` (one that does not name the dominant delete for the hash) no longer
  resurrects the tombstone on apply — in ANY arrival order. The producer stamps an
  intentionality signal (`recreate_of` on the create payload, naming the delete's
  `event_id`); apply now derives liveness as a deterministic fold over the WHOLE
  `sync_events` set for the hash (not the mutable row state), so every peer with the same
  event set converges to the same `deleted_at`. A create whose `recreate_of` names the
  dominant delete revives; a create with a stale/unrelated `recreate_of` stays deleted;
  and — for back-compat — the ABSENCE of `recreate_of` REVIVES (today's behavior is
  preserved: a bare re-create or an older v1 peer's create brings the memory back), with
  no `schema_version` bump (the signal is an additive optional payload key). The REST/MCP
  store path is a separate case tracked in #1560. ADR-0012 updated to v2. (#1522)
- Delta-sync (Greptile r4302312738 on #1562): a NAMED re-create now resolves
  deterministically when a peer holds BOTH the original delete and its `bl-...` bootstrap
  baseline copy (same HLC + agent anchor). `names_delete` scanned the unordered `deletes`
  set and returned `d is dtop` on the first anchor match, so the outcome flipped
  (revive vs. stay-deleted) depending on which duplicate was read first — two peers with
  the same events could disagree. The anchor is now compared directly against the dominant
  delete `dtop` (the unique resolver winner), so liveness converges in any order.
- **hermes:** `--dry-run` on an already-installed profile now prints that the server is registered instead of exiting 0 with no output. `plan()` returns no actions for an installed server, so the dry-run returned before the branch that reports it — success and a hung script looked identical.

### Internal

- **Logging in `storage/sync/orchestrator.py` is parameterised, so the file no longer trips the log-injection gate (#1146).** Check 6.5 in `scripts/pr/pre_pr_check.sh` greps the whole file for `logger.(info|warning|error|debug|critical)(f"` and ignores lines that sanitise their values, so the pre-existing f-strings blocked any pull request that touched the file. All 15 now use lazy `%`-style formatting — the gate's single-line grep only saw 14, because one call is spread over four lines. Values that cross a trust boundary are wrapped in `_sanitize_log_value()`: `peer_id` from sync configuration; `event_id`, `event_seq` and `batch_failed` from a peer payload or response, none of which is type-checked on arrival; and the cursors, which are seeded from the peer's `next_seq`. A peer sending `"seq": "1\nFORGED"` no longer adds a log line. Levels, conditions and message text are unchanged; `result.reason` stays unwrapped because it is produced by `apply_remote_event`, not by the peer.

  `tests/test_issue_1146_orchestrator_logging.py` states the intent as a test rather than leaving it to the grep: it parses the module and fails on any logger call with an f-string, and on any single argument that interpolates an external value outside the sanitiser — per argument, not per call, so one raw value cannot hide behind a sanitised sibling. Both assertions fail against the base branch.
- **A change that only touches `site/` no longer runs the Python test matrix (#1514).**
  `is_docs_only()` in `scripts/pr/pre_pr_check.sh` and the `push.paths-ignore` list in
  `ci.yml` now include `site/**`, so a landing-page PR skips Tests + Coverage, the ML
  extras and both milvus legs (the skipped required jobs still report success), and the
  merge to `main` no longer starts CI at all. `deploy-site.yml` still deploys, and
  `Version Drift (site/index.html)` still runs on every PR. CodeQL is unchanged: its
  `Analyze Python Code` job is a required check and has no skip path yet.
- **The claim check now notices a PR that links no issue at all (#1570).**
  `scripts/ci/check_issue_claim.py` passed any PR without a `Fixes #N`, so a
  non-trivial change could skip the issue-first rule in CONTRIBUTING.md with a
  green check (#1569). A PR from outside the collaborators that changes `src/` and
  neither closes nor mentions an issue is now labelled `no-issue` and gets one
  comment pointing at the rule; the PR template's hidden `Fixes #123` hint does not
  count as a mention. The check still passes. A maintainer marks a small fix
  `skip-issue`, and the workflow now also runs on `labeled` and `unlabeled`, so
  adding or withdrawing it takes effect without a new push.
- **The pre-PR gate now catches path literals in the wrong letter case (#1573).**
  macOS resolves file names case-insensitively, so a test that read
  `.github/pull_request_template.md` passed locally and failed on the Linux runner,
  where only `.github/PULL_REQUEST_TEMPLATE.md` exists (#1571). Check 6.10 of
  `scripts/pr/pre_pr_check.sh` runs `scripts/ci/check_path_case.py` over the staged
  Python, shell and YAML files and reports any quoted literal that matches a tracked
  path or file name only when case is ignored. A literal meant as a label opts out
  with a `path-case: ok` comment.
- **iOS Shortcut guide (#1586).** New `docs/integrations/ios-shortcut.md` explains how
  to build an Apple Shortcut that saves shared text or a URL to `POST /api/memories`,
  how a phone reaches a server bound to `127.0.0.1` (`tailscale serve`, or LAN with the
  mkcert CA installed on the device), and why the repository ships no `.shortcut` file.
- **docs:** README, CONTRIBUTING.md and mcpmemory.services now link the project's Discord server, where releases, good first issues and new Discussions are announced. Claims, decisions and reviews stay on GitHub.

## [12.1.1] - 2026-10-16

### Security

- Escape stored tag, co-occurring tag and memory-type labels in dashboard management and analytics views to prevent stored HTML from executing in a viewer's session. (GHSA-6q59-m6vq-x65x)
- Require OAuth write scope for graph entity extraction through the MCP dispatcher and HTTP shim, while keeping existing graph read operations available to read-only clients. (GHSA-2mw6-h564-86wv)

### Added

- **Label `claim-pending` on an unassigned claim comment (#1518).** When a comment on an unassigned issue reads as a claim (`/claim` or an anchored phrase such as "I'd like to work on this"), a new `issue_comment` workflow adds the `claim-pending` label, so a claim is visible at once instead of only in the next daily digest. Assignment stays manual — the label is the only automated signal, with no auto-assign and no bot comment — and the `issues: assigned` path drops the label once a maintainer assigns. Phrase matching is deliberately tight: it prefers missing a claim to mislabelling a question, so "can I take this approach?" does not match.

### Fixed

- **Consolidation keeps keyword-only contradictions visible and marks uncertain edges for review (#1460).**
  Sharing words such as "never" could previously hide the older memory from
  default retrieval. `MCP_CONSOLIDATION_AUTO_SUPERSEDE` now defaults to `false`.
  Inferred graph edges retain their confidence: scores at or below 0.60 become
  `related`, scores between 0.60 and 0.85 keep their label with `needs_review: true`,
  and scores at or above 0.85 keep their label without the review flag. Only the
  top band is eligible for explicitly enabled supersession; keyword contradictions
  score at most 0.75. Consolidation also forwards similarity to the existing
  inference guard (#1459). Existing supersessions are unchanged. Selection and
  calibration of a local contradiction judgment model remain follow-up work.
- **Remove the dashboard's five inline click handlers (#1549).** Dashboard interactions now use registered event listeners so they remain compatible with the planned Content-Security-Policy.

## [12.1.0] - 2026-10-15

### Added

- **Dashboard now uses the same brand tokens, fonts and logo as the project site (#1525, george07-t).**
  The `:root` and `body.dark-mode` tokens in `style.css` point at the site's cyan/blue accent and paper/panel/line/ink neutrals (names unchanged, `--success`, `--warning` and `--error` untouched), text on cyan fills is dark instead of white, Bricolage Grotesque and JetBrains Mono are self-hosted under `static/fonts/` so the dashboard still works offline, and the header shows the brain icon instead of the emoji.
- **Resolve newer local edits that conflict with remote tombstones (#1538).** Sync results expose capped conflict hashes, and the authenticated sync API can explicitly keep the local memory or accept the current remote deletion after rechecking both stores. Competing resolutions are serialized across hybrid storage instances sharing a SQLite database. A restore links the exact tag set before clearing the observed D1 tombstone, stages unique Vectorize/R2 artifacts, and attempts to clean them if the compare-and-set rejects the restore.

### Fixed

- **A stored memory tag could run JavaScript in the dashboard (GHSA-j664-v823-6p9f, Taewoong1378).**
  The dashboard's `escapeHtml()` encoded `<`, `>` and `&` but left `"` and `'` alone, and its
  output is interpolated into quoted attributes such as `data-tag="..."`. A client with write
  access could store a tag like `z" onmouseover="..." q="`, and the handler ran when anyone
  hovered that tag in Browse, with access to the API key or OAuth token the dashboard keeps in
  `localStorage`. Affected since v7.2.1. `escapeHtml()` now encodes both quote characters, which
  closes every attribute sink at once: the tag cloud, the tag list, tag management, active filters
  and upload rows.

## [12.0.1] - 2026-10-15

### Fixed

- **Keep Cloudflare tombstones authoritative during hybrid sync (#1502).** A force sync
  could treat a deleted remote hash as absent and upload its stale local copy again.
  Hybrid sync now reconciles deletion timestamps before pulling or pushing, preserves
  local edits newer than the remote delete as a reported conflict, and skips a push
  when the D1 tombstone snapshot cannot be read. During a paginated scan, the latest
  row for a hash now wins if that memory is restored or deleted while the scan runs.
  Imported tombstones retain their original deletion HLC, so a later import cannot
  make an old Cloudflare delete override a newer, unsynced peer create.
- Hybrid backend: memories pulled from the secondary are no longer run through semantic dedup again on the receiving device. A pulled memory that was close to one the device already held was rejected with "Duplicate content detected" and never arrived, on every sync (#1504).
- **The export/import round trip lost memories: the export read only the `default` store, and the import counted memories that `store()` had rejected (#1520, massimiliano1991).**
  `MemoryExporter` now walks every store (`get_stores()`, new on the storage interface; sqlite-vec lists them, hybrid delegates to its primary) and writes each memory's `store` into the file. `MemoryImporter` writes each memory back to its store, skips semantic deduplication (the exact-hash check stays), and reports what the storage refused under `rejected`, with the reason, instead of counting it as imported. Export files written before the `store` field existed load into `default`.
- **ONNX loader logged environment values and download errors unsanitised (#1540, part of #1146, massimiliano1991).**
  `embeddings/onnx_embeddings.py` interpolated the model name, the Hub repo id, the cache paths and the text of a failed download straight into its log lines, so a newline in any of them forged a log record. They go through `_sanitize_log_value` now; the module is in `GUARDED_MODULES`, and a runtime test covers both download paths.
- **`regenerate_embeddings.py` wrote vectors without their store partition (#1521).**
  Since multi-store, `memory_embeddings` is a vec0 table with `store` as a partition key; the maintenance script inserted `(rowid, content_embedding)` with no `store`, so every regenerated vector landed outside the partition that store-scoped KNN queries, invisible to search while the script reported success. It now reads each memory's `store` and writes the vector into that partition. Also fixes a broken `serialize_float32` import that prevented the script from running at all.
- **Soft-deleted memories are no longer regenerated.** `_load_memories` now filters
  `WHERE deleted_at IS NULL` (count and select), so a tombstoned memory is not reloaded
  and does not get a fresh vector that would resurrect it in the index — matching the other
  maintenance scripts (`migrate_embeddings.py`, `repair_missing_embeddings_onnx.py`).
- **Delta-sync first sync never installed the peer's baseline, and re-embedding left memories invisible (#1522 findings #3 and #4).**
  `sync_from_peer` now calls `bootstrap_from_peer` on the first sync with a peer (no `sync_cursor` row) when the peer can serve a baseline, then resumes the pull loop at the parked watermark; it falls back to the previous pull-from-0 if the peer has no `get_baseline` or the bootstrap fails. The embedding repair (`reembed_missing_embeddings`, extracted from `repair_missing_embeddings_onnx.py`) now clears `embedding_pending=0` after embedding and writes each vector into the memory's own store partition instead of `default` (the latter also fixes #1521). Finding #2 (tombstone resurrection) is deferred pending an intentionality signal and ships as an xfail; #1 was fixed by #1523; #5 is doc-only.
- **A read-only OAuth token could still write memories over SSE, Streamable HTTP and `prompts/get` (GHSA-9x7v-2vjj-xghg, gigio1023).**
  The `write` scope check from GHSA-2r68-g678-7qr3 lived in the FastAPI JSON-RPC shim only.
  SSE and Streamable HTTP authenticated the token, dropped its scope and dispatched straight
  into `MemoryServer.call_tool`, so a `read` token could call `memory_store`, `memory_update`
  and `memory_delete`; the `learning_session` prompt stored a memory without going through
  `call_tool` at all. The transports now record the granted scope on each request, and
  `call_tool` and `learning_session` refuse writes without `write`, per message. The
  `readOnlyHint` classification moved onto `MemoryServer` so the shim and the transports share
  it. The `mcp` SDK floor rises from 1.8.0 to 1.9.2, the first release that hands the
  per-message request to handlers. Only affects servers with `MCP_OAUTH_ENABLED=true`; stdio
  and API-key callers are unchanged.
- **Belief noise filter no longer discards long but substantive insights.**
  `_is_noise` rejected any observation over 500 characters as a "dump". Measured
  against a live corpus of 6,896 actionable memories (decision/learning/error/
  insight/pattern), that blind length rule discarded 538 of them — 537 (99.8%)
  substantive, with token-diversity entropy ≥ 0.49, i.e. real detailed decisions
  and learnings, not dumps. The rule now treats a long observation as noise only
  when it is an actual dump: low information density (`_content_entropy < 0.4`) or
  degenerate (fewer than 10 words). This reuses the already-present `_content_entropy`
  helper and recovers ~497 actionable memories into belief eligibility while still
  filtering genuine low-entropy dumps.

### Internal

- **CONTRIBUTING.md points agent users to Greptile's greploop skill.** The skill
  automates the review-fix-resolve loop that `ResolveThreads` makes mandatory, but it
  resolves false-positive threads without a reply and iterates toward a 5/5 score.
  The note states where this repository differs: reply before resolving, stop at
  resolved threads plus green checks, keep conventional commits.

## [12.0.0] - 2026-10-13

This is a major release because of one default that changes: search summarization is no longer
switched on by configuring a Harvest LLM provider. Operators who relied on that must now set
`MCP_SEARCH_SUMMARIZE_ENABLED=true` (#1479, fixes #1451). The headline feature is the self-hosted
sync hub: a hybrid client can use another mcp-memory-service instance as its secondary over HTTP
(`MCP_HYBRID_SECONDARY_BACKEND=http`). Separately configured, optional delta-sync (#1345,
phases 1 to 5) provides event-based synchronization between hosts.
v11.16.0 was never released; its changes are in this version.

### Added

- Add opt-in query-aware `memory_search` summaries with bounded LLM input, validated source citations, preserved source metadata, and visible fallback to raw results.
- **Navigate the dashboard graph with concentric rings (#1114).** The Analytics graph can now
  arrange memories by BFS distance from a center node and animate to a new center on click, while
  retaining the force-directed view as a toggle.
- **Add a mem0 export converter for the existing memory importer (#1390, Harbor404).**
  mem0 OSS Qdrant exports and platform result/export JSON can now be converted into
  `MemoryImporter` format, preserving timestamps and metadata while mapping
  `user_id`, `agent_id`, and `run_id`. Dedupe hashes are identity-scoped, and
  malformed records or timestamp fallbacks are reported without discarding valid records.
- **Analytics graph gets a client-side Min Degree slider (#1454, kalo-biralo).**
  A new slider next to Min Connections hides nodes with fewer distinct neighbours
  than the chosen degree, working on the data already loaded, so moving it makes
  no API call. Degree is counted after the type filter and the symmetric-pair
  collapse, so a mutual relationship counts once and hiding a memory type lowers
  its neighbours' degree. The range runs from 1 to the highest visible degree,
  resets when the graph reloads, and applies to the 2D, 3D and fullscreen views.
- Added an opt-in Prometheus `/metrics` endpoint (`MCP_METRICS_ENABLED`, default off) exposing aggregate cache, consolidation-health, and performance metrics in text exposition format, with graceful per-source degradation and no external dependency. (#1097)
- Delta-sync Phase 3 (embedding consistency, #1345): sync events stamp the embedding model/version, and memories whose embedding does not match their content version are marked `embedding_pending` — excluded from all search surfaces (semantic recall, time-range, BM25, tag) but still visible to `list_content_hashes` so sync reconciliation sees them. Prevents serving a (new content, stale vector) pair as consistent. Migration 017 (additive).
- Delta-sync Phase 4 (pull + push transport and orchestration, #1345): a spoke can now synchronize memories with a hub over HTTP without shipping whole database files. New `GET /api/sync/events` feed and `POST /api/sync/events` ingest endpoints, a `sync_from_peer` (pull) and `push_to_peer` (push) orchestrator, per-peer `sync_cursor` (migration 018) and dedicated `push_cursor` (migration 019), and an opt-in scheduled cycle on the consolidation scheduler (`MCP_SYNC_SCHEDULE`, Phase 4d). Both directions are initiated by the spoke so a firewalled/NAT'd node still syncs with a hub it cannot be reached from. Off by default (all new env vars unset → zero behaviour change). Migrations 018/019 are additive.
- Delta-sync Phase 5 (bootstrap + event version negotiation, #1345): a new or reinstalled spoke can now bootstrap from a peer's current state instead of reprocessing the whole corpus. `generate_baseline(storage)` emits a deterministic, idempotent set of baseline events (create + tombstones) plus a durable watermark (MAX(seq) read under the sync lock, so a concurrent write is never lost); `install_baseline(...)` applies them through the existing Phase 4 apply path and parks the per-peer cursor at the watermark, so live pull/push continues with no reprocessing. Authorship is preserved (`metadata.agent_id`); memories with no verifiable author are marked `unattributed` rather than attributed to an invented agent. Soft-deleted memories bootstrap as tombstones. Plus: apply now rejects/quarantines an event whose envelope `schema_version` exceeds what this peer understands (`KNOWN_SCHEMA_VERSION`), without advancing the cursor past it — no silent accept of a newer protocol. On demand, sqlite_vec only; off unless invoked. Closes the delta-sync arc (Phases 1–5).
- Decouple the hybrid background sync from Cloudflare: `BackgroundSyncService` is now typed against `MemoryStorage` and the Cloudflare-only steps (Vectorize capacity checks, metadata normalization, the 10 KB metadata limit) are gated behind two capability properties on the storage base — `supports_capacity_monitoring` and `requires_metadata_normalization` (default `False`, `True` on `CloudflareStorage`). An HTTP secondary skips those steps and forwards raw updates; the Cloudflare path is unchanged.
- Local sync event-log (first slice of the delta-sync RFC #1345): a `sync_events` table and
  per-mutation hooks record every supported mutation (store, store_batch, delete/soft-delete,
  update_memory_metadata) as an append-only event, written in the SAME transaction as the
  mutation (never a memory without its event). Idempotent via `UNIQUE(agent_id, event_id)`;
  deletes are durable tombstones that survive `purge_deleted`. Gated by `MCP_SYNC_EVENTLOG`
  (off by default — zero behavior change). No network/HLC/transport yet (later phases).
- Deterministic ordering for the sync event-log (second slice of the delta-sync RFC #1345):
  every event is now stamped with a Hybrid Logical Clock `(hlc_physical, hlc_logical)` in the
  SAME transaction as the event, with a monotonic `last_hlc` persisted in `metadata` that never
  regresses across restarts (ADR-0010/0011). A new pure resolver (`storage/sync/resolver.py`)
  reconciles concurrent events for the same `content_hash` with a total, commutative order
  (HLC → delete-vs-update → `agent_id` → `event_id`); quality/importance is deliberately
  excluded so hosts converge (ADR-0012/0013). Migration 016 is additive and idempotent
  (two nullable columns + one index + backfill of Phase 1 events). Still local-only: no
  network or transport yet (that is a later phase). Gated by the existing `MCP_SYNC_EVENTLOG`
  flag (off by default — zero behavior change).
- MCP store path now honors `MCP_MEMORY_INCLUDE_HOSTNAME`: when enabled and the client sends no `client_hostname`, the server stamps its own hostname (`socket.gethostname()`) into memory metadata and a `source:{host}` tag — matching the Web API behavior. Best-effort; never fails the write.
- Hybrid secondary backend is now pluggable via `MCP_HYBRID_SECONDARY_BACKEND=cloudflare|http`. The new `RemoteHTTPStorage` lets a self-hosted mcp-memory-service instance act as the hybrid secondary over the REST API (store, get, delete, metadata, stats, content-hash listing), with configurable auth (`bearer` default, `x-api-key` opt-in) and optional HTTP basic auth for instances behind an nginx `auth_basic` layer (#1304).
- Add `list_content_hashes()` / `list_content_hashes_page()` to the storage base plus a cursor-paginated `GET /api/memories/hashes` endpoint, giving hybrid drift detection a backend-agnostic bulk hash listing (paginating `GET /memories` did not scale). sqlite-vec implements the paginated path; other backends return empty until their own override lands. Read-access gated.
- Fail-closed embedding-model match check for the HTTP secondary. On startup, a hybrid client with an HTTP secondary verifies that the hub's configured embedding model matches its own via a new authenticated `GET /api/health/model` endpoint. A mismatch — or a missing/unreachable model — raises `EmbeddingModelMismatchError` and the service refuses to start, instead of silently degrading recall when nodes embed with different models. Set `expected_embedding_model` (wired automatically from the hybrid client's model) to enable the check; leaving it unset preserves the previous behavior.
- **Claude Code plugin: `remember-session` skill.** `/mcp-memory-service:remember-session`
  has the model save what a session actually decided and learned: decisions with their
  reasons, root causes, reusable lessons, and one open-items memory with owners and
  absolute dates. It searches before writing to skip duplicates, tags every memory with
  the session's project, and reads the stored hashes back. It complements the automatic
  keyword digest of the session-end hook rather than replacing it.

### Fixed

- **Require operator permission for search summaries (#1479, fixes #1451, VijaySreekar).** Configuring a Harvest LLM provider no longer enables search summarization by itself: the operator must set `MCP_SEARCH_SUMMARIZE_ENABLED=true`. Disabled requests return raw results with a warning, including searches with no matches, without initializing a provider or sending a summarization request.
- Fixed relationship inference labelling associations with type pairs the ontology does not allow, such as a note or observation that "fixes" an error, or the non-existent label `uses`. Typed labels are now limited to the source → target pairs listed in each relationship's `valid_patterns`, and an allowed label is no longer lost when a disallowed one scores higher. (#1458)
- Fixed `store_batch` silently dropping memories when a competing writer held the SQLite write lock. A transient `database is locked` on a batch item was caught and degraded to a permanent "Insert failed" result, so under real concurrency (several agents writing the same `sqlite_vec.db`) a store could lose data. Transient lock/busy errors are now re-raised so the existing retry logic reruns the whole atomic batch after a backoff, while non-transient errors still degrade the single item. (#1478)
- **Hybrid `get_stats()` called every secondary "Cloudflare" (#1482, massimiliano1991).**
  `HybridMemoryStorage` now records which secondary it built (`http` or `cloudflare`) and
  reports it in `storage_backend` / `secondary_backend`, so a hybrid client synced to a
  self-hosted hub no longer shows up as `Hybrid (SQLite-vec + Cloudflare)`; without a
  secondary it says so instead of naming one. The hub side of the HTTP secondary gets its
  own page, `docs/guides/self-hosted-sync-hub.md`, and `.env.example` lists the
  `MCP_HYBRID_SECONDARY_*` and `MCP_SYNC_*` variables.
- Delta-sync Phase 4 apply: fixed two concurrency/convergence P1s (#1345). update_metadata now rebuilds each metadata field from ALL update_metadata events for a hash via field-level last-writer-wins by HLC, so peers converge regardless of event arrival order (previously a newest-first peer discarded an older event's field edit). apply_remote_event and the sync/push cursor commits now run under the storage connection lock, so a sync write/commit can no longer drop an in-flight local write's savepoint on the shared SQLite connection.
- **Key concepts no longer carry capitalized stop words or bare numbers (#1495, #1493, xiao115255).**
  The stop-word check ran only over the lowercase frequent-word source, so `With`,
  `That` and `What` — matched as capitalized terms — reached the cluster summary,
  and the `numbers` pattern contributed values such as `0.682`. The check now runs
  over every concept, case-insensitively, beside `SQL_KEYWORDS` and `META_CONCEPTS`,
  and purely numeric concepts are dropped there too.
- **Consolidation no longer stores pattern memories with nothing in them (#1500, #1492).**
  Compression summarized memories the service wrote itself, so discovered
  associations, auto-captured session summaries and earlier compression output
  turned into patterns about `0.682, 0.695` or `Session, User, copies, Hash`.
  Those memories are now left out of compression input; they are recognized by
  tag (`association`, `session-consolidation`, `session-summary`, or `cluster`
  plus `compressed`) or by `memory_type` `session`, since associations and most
  session summaries are stored as `observation`. Theme keywords that only those
  memories carried are dropped as well. The layout words `session`,
  `summary`, `user`, `copies` and `hash` are dropped from key concepts, and a
  cluster whose summary would hold no source sentence is skipped instead of being
  stored as the generated overview line alone. The summary length budget no
  longer counts the overview line twice, which had left room for source
  sentences only up to about half the configured length.
- **Hybrid pull skipped old cloud-only memories when the cloud held more than the local store (#1503).** `_sync_memories_from_cloudflare` only diffed content hashes when the secondary held no more memories than the primary; otherwise it fell back to the newest-first scan, which stops after `HYBRID_MAX_EMPTY_BATCHES` batches without a new memory and never reached old memories buried behind shared ones. The hash diff now runs whenever the secondary can answer a bulk hash fetch, and the scan is kept only for secondaries that cannot.
- **Delta-sync push no longer stalls under `MCP_SYNC_PUSH_ALLOWED_AGENTS` (#1522).** Clients
  push back the events they pulled from the hub, including the hub's own events stamped
  `unknown`. The allow-list rejected those, so the first batch carrying one got a 403 and the
  client's push stalled on every cycle. `POST /api/sync/events` now applies the allow-list
  only to events the hub does not already hold. New events from unlisted agents are still
  rejected whole.
- Hybrid backend with an HTTP secondary (`MCP_HYBRID_SECONDARY_BACKEND=http`) no longer requires Cloudflare credentials. Previously the config validator demanded `CLOUDFLARE_*` and called `sys.exit(1)` whenever `MCP_MEMORY_STORAGE_BACKEND=hybrid`, even when the secondary was HTTP (which never touches Cloudflare), making hybrid-over-HTTP impossible without dummy Cloudflare values (#1304).
- **Store partition is now honored in delete and non-semantic search (#1465, #1466).**
  `delete_memories(store=...)` no longer crosses partitions: the `store` filter is
  forwarded to delete-by-hash, delete-by-tag (any/all), and time-range deletion, and
  the `store` kwarg was added to `delete`/`delete_by_tags`/`get_by_exact_content`/
  `get_memories_by_time_range` across every backend to keep the interface uniform.
  `search_memories(store=...)` now scopes `quality_boost`, `exact`, `tag-only`,
  `time-only` and `hybrid` modes (previously only `semantic`/`ranked` honored it);
  the hybrid path also applies a final store filter so the store-unaware BM25 half
  cannot leak other partitions. Hybrid `delete_by_tags` queues cloud deletes only for
  the hashes actually removed from the scoped primary, so deleting from one store no
  longer removes another store's cloud copies.
- Delta-sync no longer deadlocks on "poison" events. A create whose content is empty in both the event payload and the source table is now skippable (the orchestrator advances past it instead of fail-stopping the whole feed); the feed stops clobbering a payload's good content with an empty table value; and the push ingest classifies anti-replay payload-divergence rejections as skipped_duplicate so a single divergent event cannot block the entire push backlog. Anti-replay protection is unchanged — a divergent payload still never rewrites the stored memory.

### Internal

- **PyMilvus 3.x is supported (#1112).**
  The `milvus` extra now declares `pymilvus>=2.5.0,<4.0.0`, and the Milvus CI
  job gates both the 2.x and the 3.x line. The 3.0.2 probe passed 240 tests
  before the bound was widened. The upper bound stays, so a future 4.x is not
  shipped until a CI leg tests it, and Dependabot still ignores pymilvus majors.
  `uv.lock` resolves 3.0.2.
- **`health/integrity.py` cleared of unsanitised logger calls (#1444, mrhard9090; part of #1146).**
  The integrity monitor logged what the corruption check and the repair printed, and the export path and
  error, through f-strings, so a value carrying a newline could write forged lines into the server log.
  Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and every line
  reads as before. The module is in `GUARDED_MODULES`, and `tests/health/test_integrity_logging.py` runs
  the check, repair and export paths under `caplog` with a newline in each value.
- **`models/memory.py` cleared of unsanitised logger calls (#1445, mrhard9090; part of #1146).**
  Creating a memory logged the tags that fail namespace validation and the text of timestamp parse
  errors without sanitising them, so a tag carrying a newline could write forged lines into the server
  log. Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and every line
  reads as before. The module is in `GUARDED_MODULES`, and `tests/models/test_memory_logging.py` creates a
  memory with a newline in a tag and in the memory type under `caplog`.
- **Four CodeQL quality notes cleared (#1448, doobidoo).** An unused import in
  `harvest/harvester.py` and two dead `status` initialisations in
  `consolidation/health.py` are gone, and `memory stop` now returns `True` explicitly
  instead of an implicit `None`, so its contract with `memory restart` (only `False`, a
  refusal, stops the relaunch) is stated in code. No behaviour change.
- **Landing page gets a 50-second explainer video (#1453).**
  `site/index.html` now has a "See it in 50 seconds" section between the 3D knowledge graph and the
  feature cards. It walks through store, retrieve, graph and consolidation with burned-in captions and a
  locally generated narration track, as a plain `<video controls preload="metadata">` with a poster
  frame, so nothing downloads until the visitor presses play. The 1080p H.264 file is 3.2 MB and lives
  in `site/assets/videos/explainer.mp4`.
- Sanitized unsanitised f-string logger calls in `storage/factory.py`, `quality/async_scorer.py`, and `consolidation/forgetting.py` (25 calls) via `_sanitize_log_value`, continuing the #1146 log-injection (CWE-117) cleanup. Logging-only; no behavior change.
- **Analytics graph explains Min Connections vs Min Degree (#1477, kalo-biralo).**
  Both controls filter on connection counts but count different things: Min Connections
  counts a memory's linked memories across the whole database on the server, Min Degree
  counts neighbours in the graph as drawn in the browser. Each control now has a tooltip
  saying so, translated for English and Chinese through a new `data-i18n-title` attribute
  in the i18n loader, and the dashboard guide gains a short section with the 10-vs-2
  example.
- **Split the unified memory-search handler into focused stages (#1484).** Retrieval and fallback, result filtering, optional summarization, and response formatting now live in separate helpers so each stage can be reviewed and tested independently without changing the returned content.

## [11.15.0] - 2026-10-03

### Added

- **Phase 0 harvest coverage instrument: the parser now counts, per block kind, how many were seen vs extracted vs dropped (#1287).**
  `TranscriptParser.coverage_report()` exposes `{kind: {seen, extracted, dropped}}`
  accumulated since the instance was created. It changes nothing about what is
  harvested — it makes the structural drop of `ToolResult` and other non-text
  blocks measurable, so a later "long-form design content is being dropped" claim
  is a counted coverage number rather than indistinguishable from an empty audit.
  Groundwork for the harvest design-extraction RFC (#1287), gated on what it reports.
- **`MCP_CONSOLIDATION_AUTO_SUPERSEDE` keeps `contradicts` edges without hiding memories (#1320).**
  Consolidation supersedes the older memory of any association that relationship inference
  labels `contradicts` (confidence >= 0.75), which drops it out of default retrieval, and
  nothing gated that step. The new setting (default `true`, unchanged behavior) can turn off
  only the supersession: the typed edge is still written and both memories stay visible.
- **`POST /api/search/by-tag` accepts `limit` (#1324).**
  The endpoint returned every memory carrying the tag, so a caller that wanted five
  scoped results had to transfer and parse a long-lived tag's whole history. `limit`
  (1-100, default unlimited, so existing callers see no change) keeps the newest matches,
  and `total_found` still counts every match, so a client can tell that it got a page.
- **Phase 0 coverage instrument now records detected language per text-bearing block (#1346).**
  `TranscriptParser.coverage_report()` gains a per-kind `languages` sub-tally
  (`{kind: {seen, extracted, dropped, languages: {pt, en, unknown}}}`) so the
  coverage gap can be measured by language, not just by block kind. This answers
  "how much of the dropped/kept content is pt-BR?" — the number that decides
  whether the future design extractor must be multilingual, rather than assuming.
  It is measurement, not inference: a cheap zero-dependency pt/en heuristic
  isolated in `_detect_language` (ties and no-signal return `unknown`, never a
  guess), upgradable to langid/fastText later without touching the rest of the
  instrument. Additive and language is recorded only for text-bearing blocks;
  non-text kinds carry no `languages` tally. Groundwork for the harvest
  design-extraction RFC (#1346), R0.4.
- Added `list_superseded_orphans()` to surface live memories whose `superseded_by` points at a deleted or missing winner — the rows that bug #1352 could strand invisibly (read-only diagnostic).
- Add `scripts/maintenance/backfill_supersession_columns.py`: backfills the migration-011 `superseded_by`/`parent_id`/`version` columns for memories versioned before #1348 (metadata-only trace to real columns), skipping rows whose winner was deleted to avoid the #1352 orphaning. Dry-run by default. (#1372)
- **Harvest coverage report is now visible in results and logs (#1423, closes part of #1346).**
  The Phase 0 coverage instrument (`coverage_report()`, per-block seen/extracted/dropped
  with the pt/en language sub-tally from #1350/#1379) had no caller in `src/`: the number
  Phase 0 was built to measure was not in the harvest result, the log, or anywhere a run
  could read it. `SessionHarvester.harvest()` and `harvest_and_store()` now capture the
  parser's aggregated report at the end of a run, attach it to every `HarvestResult.coverage`
  (optional, defaults to `None` — backward compatible), and emit one INFO log line summarising
  per-kind counts. The block `kind` is passed through `_sanitize_log_value` before logging
  (py/log-injection guard). This closes the Phase 0 measurability gate from #1287 so the
  extraction decision can be made on real numbers.
- **Harvest discovers Kiro workspace-layout sessions, not just the flat CLI mirror (#1346).**
  `TranscriptParser.find_sessions()` now globs nested
  `{workspace_hash}/{session_uuid}/messages.jsonl` (Kiro v4 payload-wrapped
  workspace sessions, including sessions migrated from the old IDE) and the
  `cli/*.jsonl` mirror, in addition to flat `*.jsonl` at the root. The v4 parser
  already reads that content (#1366) — only discovery was missing:
  `find_sessions(~/.kiro/sessions)` returned 0 while `find_sessions(.../cli)`
  returned 1104. Now the root sees both layouts. Additive and backward-compatible:
  pointing directly at `cli/` behaves exactly as before, and the `cli/` glob is
  scoped rather than a broad `*/*.jsonl` wildcard.
- **Harvest can parse Kiro CLI v3 sessions straight from the SQLite source (#1346).**
  `TranscriptParser.parse_sqlite()` reads `conversations_v2` from a Kiro
  `data.sqlite3` — the CLI v3 source of truth — extracting user/assistant text
  from each conversation's structured `history[]` (user `content.Prompt.prompt`;
  assistant `.content` of a `Response` or `ToolUse` variant). The store only read
  `.jsonl` before, so those conversations were invisible to harvest. Opened
  strictly read-only (`file:...?mode=ro`) and streamed row-by-row so the live
  Kiro db is never written and large values are not all loaded at once. Feeds the
  same Phase 0 coverage instrument (with language), so SQLite content enters the
  coverage matrix. On a real 195-conversation db this recovers 6553 messages
  (0 before), ~88% pt-BR — evidence that an English-only extractor would drop
  most of the value. Alvo B of RFC harvest-kiro-sessions v2.0.

### Fixed

- **HTTP API can scope memory, search, CRUD and analytics by store (#1106).**
  The store scope now also applies to hash-based `GET`/`PUT`/`DELETE`, so a hash
  owned by another partition is reported as missing instead of being readable or
  writable, and `store='all'` is rejected with `400` on writes instead of `500`.
  Scoped analytics count in storage rather than over a sampled slice, exclude
  soft-deleted tombstones, and apply the date window inside storage for the
  overview, graph, growth, heatmap and time-search routes. `store=all` restores
  the federated view; dashboard wiring remains a follow-up.
- **Milvus now implements the full storage and graph contract instead of returning empty analytics, no-op graph operations, or backend-specific errors (#1201, ghulands).**
  The web and MCP callers invoked untagged/storage analytics, versioned updates, entity links, transitive closure, and common-neighbour methods that Milvus either did not implement or inherited from the empty base default. Milvus now performs the operations against its collection, keeps the same call signatures as SQLite, and explicitly refuses file backup or database optimization on remote-only deployments.
- **Cloudflare recall ceiling lifted from 50 to 100 neighbours (#1300, massimiliano1991).**
  Both Vectorize queries sent `returnMetadata="all"`, which caps `topK` at 50, but the only
  consumer of that metadata was recovering `content_hash` from the match, and `store()`
  writes `memory.content_hash` as both the Vectorize id and the indexed D1
  `memories.vector_id` column. Queries now send `returnMetadata="none"`, the loader keys
  on the match id and looks the row up by `vector_id`, and the ceiling (with
  `debug_info["retrieval"]["neighbour_ceiling"]`) moves to the 100 cap Vectorize applies
  without metadata. The tag-filtered `n_results * 3` over-fetch now reaches
  `n_results <= 33` before the ceiling clips it, up from `<= 16`.
- **Memory decay used host-local time as its default reference, skewing age on non-UTC deployments (#1302).**
  `ExponentialDecayCalculator.process()` defaulted `reference_time` to a naive
  `datetime.now()`, and `DreamInspiredConsolidator` passed one explicitly. Memory
  timestamps are stored as UTC and `base._get_memory_age_days()` treats a naive
  reference as UTC, so the host's local offset silently shifted `age_days` — and thus
  `decay_factor` and forgetting decisions. Both call sites now use
  `datetime.now(timezone.utc)`, matching every other consolidation component.
- **Endpoint quality scores were not reproducible, and the Groq tier threw away
  recoverable answers (#1307, #1102, rubenmarcus).** Both the openai-compatible and
  the Groq scorer sampled at `temperature=0.1`, so the same memory scored differently
  on repeated calls even though those scores feed quality-boosted search ranking and
  the consolidation retention tiers. Both now send `temperature=0`. The Groq loop also
  parsed with a bare `float()` and fell through to implicit signals on any wrapper
  ("Score: 0.7", a code fence, a trailing period), while the openai-compatible tier
  already recovered exactly those shapes; that recovery moved into a shared
  `_parse_score_response()` and both tiers use it.
- **A human rating overwrote the machine quality score in the field retention reads, and thumbs-down could push a memory toward deletion (#1312).**
  `quality_score` was a single field: rating blended `0.6*user + 0.4*old` into it,
  erasing the scorer's number, and the decay/forgetting path read the blended
  value. The score is now materialized from two origins in metadata —
  `computed_quality` (machine) and `user_rating` (human) — via `effective_quality()`:
  human wins when present (−1/0/+1 → 0.25/0.5/0.9), else computed, else 0.5. All
  machine writers (scorer, async batch scorer, `/evaluate` endpoint) persist
  `computed_quality`; both rating twins (MCP + HTTP) preserve it. The decay
  relevance calculator and `forgetting.py` read `computed_quality` (fallback to
  `quality_score` for pre-split memories), so a human down-vote de-ranks search
  without changing the retention band or decay relevance, and the connection boost
  still protects. `computed_quality` survives ratings and re-scoring; `rating_history`
  stays capped at 10 (not codec-compressed; can exceed the 9.5KB Cloudflare sync
  limit). No schema change. Note: ratings applied before this change cannot be
  separated retroactively (the machine input was already lost in the old blend);
  the fallback treats their stored value as computed, and re-rating restores the
  split cleanly. The consolidation association boost is now retention-only: it
  lifts a well-connected memory's relevance/decay but no longer writes the boosted
  value back into `quality_score`, so it can't resurrect a machine score over a
  human down-vote.
- **A holiday in a time filter searched the wrong year (#1315).** `christmas`,
  `halloween` and `thanksgiving` resolved to this year's date even while it was still
  ahead, so the search covered a future window and found nothing; `valentine` and
  `new year` jumped back a year too far once they had passed. A holiday now resolves to
  its most recent occurrence whose window has started.
- **Exact-mode search treated `%` and `_` in the query as wildcards (#1316).** On
  sqlite-vec and Cloudflare the query went into `LIKE '%' || ? || '%'` unescaped, so
  `user_id` also matched `userXid` and a query of `%` or `_` returned every memory. The
  wildcards are escaped now, with `ESCAPE '\'`, as tag matching already does (#916).
- **Contradiction detection never superseded anything (#1317).** With
  `MCP_CONTRADICTION_DETECTION_ENABLED=true`, maintain Step 7 called a graph method
  that does not exist and wrote `superseded_by` into metadata instead of the column
  retrieval filters on, so no edge was written and no memory was hidden, while the
  report counted them as marked. Hybrid's `mark_superseded_batch()` was a no-op for
  the same reason, which also affected dedup consolidation.
- **Versioned updates wrote `superseded_by` only to metadata JSON, so the old version stayed searchable and history could not link versions (#1318).**
  `update_memory_versioned` now writes the migration-011 columns —
  `superseded_by` on the old row (via `mark_superseded_batch`), plus `parent_id`
  and incremented `version` on the new row. Default retrieval (which filters
  `superseded_by IS NULL`) drops the old version as the tool description promises,
  and `get_memory_history()` walks the full lineage instead of returning each
  version standalone. The metadata trace is kept for audit. No schema change.
- **Harvested memories that evolve an existing one were never quality-scored (#1326).**
  When session harvest found a close match and evolved it (#641), the new version was
  written straight to storage, bypassing `MemoryService`: no AI quality score, no
  `agent_id`, no entity links, no `on_store` plugins, and none of the harvest provenance
  metadata the normal store path records. Harvest now evolves through the new
  `MemoryService.evolve_memory()`, which gives the new version the same treatment as a
  stored memory. Memories evolved before this fix stay unscored until re-evaluated.
- **Hybrid BM25 matched almost no keyword signal (#1327).** `HybridMixin._search_bm25()` wrapped the whole sanitized query in double quotes, which FTS5 treats as a phrase query: a multi-word query only matched text containing those words adjacent and in order. On one production store `tmux byte tap` matched 1 memory as a phrase versus 236 as individual terms, so hybrid search ranked like plain semantic search regardless of the keyword/semantic weights. The query is now an OR of its words, each quoted on its own so AND/OR/NOT/NEAR stay words instead of operators. Three follow-ups from review: the FTS5 trigram tokenizer drops terms shorter than three characters, so a query made entirely of short words (e.g. `go up`) falls back to the whole-query phrase; `_search_bm25()` now honors `include_superseded` and excludes superseded rows, so RRF no longer surfaces stale memories that semantic retrieval excludes; and the local `_sanitize_log_value` duplicate was replaced by the shared helper from `mcp_memory_service.compat`.
- **Three consolidation features silently did nothing (#1330, #1319).** Belief challenges
  looked up observations with a storage method no backend defines, so they always found
  none; insight cards never wrote their `derived_from` graph edges because the edge method
  lives on the graph storage, not the memory storage; and applying forgetting results raised
  `AttributeError` on the Cloudflare backend, which had no `delete_memory()`. All three now
  reach the storage they were meant to.
- **Maintenance rewrote insight-card graph edges on every run (#1330).** The edge for each
  source was written unconditionally, and the write is an `INSERT OR REPLACE` — so an edge
  that already existed had its relationship type, metadata and creation time reset each time
  the maintenance cycle ran. Only missing edges are written now, leaving an existing edge's
  own history intact.
- **Insight-card source links were mismatched by other edges (#1330).** The
  "only write missing edges" check used `get_association()`, which returns
  either direction's row with no ordering and (on the sqlite backend) does not
  return the relationship type. So a reverse edge between the same two
  memories, or a `supports`/`causes` edge on the same directed pair, made the
  relink skip the forward `derived_from` link (leaving it unwritten) or — once
  the direction/type was checked against the returned row — rewrite it when a
  reverse row shadowed the forward one. The caller now asks each graph backend
  for the exact directed, typed edge via `has_edge(source, target, type)`
  (added to both the sqlite and Milvus backends); both return
  `relationship_type` so the check is exact.
- **Tags containing spaces now match exactly on sqlite-vec (#1331).**
  Tag search, listing, counts, and tag-scoped deletes preserve inner spaces
  in both the stored tag and query. Distinct tags such as `machine learning`
  and `machinelearning` no longer collide during deletion.
- **Yearless dates and quarters select their most recent occurrence (#1347, breken-ai).**
  `parse_time_expression()` defaulted `12/25`, `10-01` and `fourth quarter` to the current
  year even when that window was still ahead, so a memory search returned no matches for the
  latest completed occurrence (with today fixed at 2026-09-25: `12/25` selected 2026-12-25
  instead of 2025-12-25; `between 12/1 and 1/31` came back inverted, 2026-12-01 through
  2026-01-31). A yearless date or quarter that has not started yet now resolves to last
  year's occurrence, the same rule holidays and seasons already follow; explicit years
  (including `12/25/26`) are still respected verbatim.
  Yearless `2/29` resolves to the previous leap year instead of returning no range, and a
  yearless `between` range whose ends would invert (`between 1/31 and 12/25` in September)
  keeps both ends inside one calendar year. An explicit quarter year no longer needs `of`
  (`4th quarter 2026` keeps 2026).
- Fixed `update_memory_metadata` silently dropping `superseded_by`: the column is now written (including clearing it with `None`/`""`), so a loser can be un-superseded via a metadata update instead of the value landing in JSON while the column stays stale (#1352).
- **`MCP_DECAY_ENABLED=false` had no effect (#1354, timkjr).** Nothing in
  `consolidation/` read the flag, so every pass still ran relevance scoring and wrote
  `relevance_score`, `decay_factor`, `connection_boost` and `access_boost` into memory
  metadata. With the flag off the relevance phase is now skipped (and logged as
  skipped), and forgetting computes scores for its own candidates without writing
  them back. Scores written by earlier runs are left in place.
- **Type-based retention never matched the real memory_type ontology (#1355, timkjr).**
  `CONSOLIDATION_CONFIG['retention_periods']` was keyed only by the legacy names
  (`critical`, `reference`, `standard`, `temporary`), and passing it to
  `ConsolidationConfig(**...)` replaces the dataclass default wholesale, so
  `_calculate_memory_relevance` hit its 30-day fallback for every ontology type:
  a `decision` memory decayed on the `error` schedule instead of its documented
  365 days, and with retention stuck at 30 days for almost everything the decay
  factor dominated the quality multiplier. The runtime dict now carries the
  ontology keys (`decision` 365, `learning` 180, `pattern` 90, `error` 30,
  `observation` 30) alongside the legacy four, each with its own
  `MCP_RETENTION_<TYPE>` environment override.
  Subtypes (`insight` under `learning`, `architecture` under `decision`, ...)
  resolve to their base type before the lookup, and the new overrides are
  listed in the web configuration API.
- **Surface missing embeddings in the consolidation and HTTP health checks (#1225).**
  `/api/health/detailed` and the consolidation health monitor now report a `missing_embeddings` count and degrade the reported status instead of returning healthy, closing the two paths that bypassed `utils/health_check.py`. The ONNX repair script no longer re-embeds soft-deleted memories.
- Health checks (`memory_health`, hybrid) now run their SQLite work through `_run_in_thread`, so it holds `_conn_lock` and stays off the event loop. Fixes a false `missing_embeddings` reading against an in-flight store and an event-loop stall on large databases (#1363).
- Add support for Kiro CLI v4 payload-wrapped format in TranscriptParser. The new format uses `{"payload": {"type": "...", "content": "..."}}` structure instead of top-level `type`/`kind` keys. Enables harvesting from current Kiro CLI sessions that were previously skipped as "Unknown session format" (#1346).
- Fixed sqlite_vec embedding cache to use bounded LRU shared cache with stable `{model}::{text}` keys instead of unbounded local dict with collision-prone `hash(text)` keys (#1099, PR #1367)
- **Harvest, the harvest rewriter and the Kiro bootstrap ignored `MCP_LOCALE` (#1380).**
  These read `HARVEST_LOCALE` directly, so setting only `MCP_LOCALE` gave English-only
  harvest patterns, filters and rewriter instructions. They now go through
  `get_active_locales()` like NER and NLI, so `MCP_LOCALE` wins and `HARVEST_LOCALE`
  stays a fallback. The Kiro bootstrap formatter is built when it is requested
  instead of at import time, so a locale set after import is honoured.
  `get_active_locales()` also re-reads the env vars on every call (only the parsing is
  cached), so a locale set after another module already resolved it is not ignored.
- **`exc_info` on the entity-filter error path undid the log sanitisation in
  `server/handlers/memory.py`.**
  The two `%s` arguments were already wrapped in `_sanitize_log_value`, so the call
  looked complete — but passing `exc_info` makes the logging module append the
  formatted traceback, which carries raw `str(e)` and reintroduces the newline
  forgery those wraps exist to stop. Measured with a raised exception whose message
  is `ok\n<date> CRITICAL admin wiped all memories`: the old call produced 7 records
  with that stamp standing alone as its own line, the new one produces 2 with the
  text escaped inside a single error record. The fix drops `exc_info` and passes
  `_sanitize_log_value(traceback.format_exc())` as a third argument, matching the
  other error paths already in the file.
- SQLite and Cloudflare preserve update timestamps for metadata-only changes, including unchanged tag sets and types; hybrid batch sync now forwards the caller's timestamp-preservation setting. Cloudflare updates to missing or tombstoned memories report failure instead of silent success, so the hybrid queue makes up to three attempts and records a failed sync.
- **`migrate_to_cloudflare.py export` dropped every memory older than the newest 100 (#1414).**
  The SQLite-vec export looped on `get_recent_memories(100)`, which always returns the
  same newest 100, so a database of 250 memories produced 300 entries: the newest 100
  three times, none of the other 150. It now pages through all memories in all stores.
  The ChromaDB-to-Cloudflare steps in `docs/cloudflare-setup.md` also called options
  and a script that do not exist; they now go through SQLite-vec on the
  `chromadb-legacy-final` tag and this export on main.
- **Harvest LLM rewriter no longer leaks the literal `TYPE:` placeholder into content (#1417).**
  The rewriter prompt used the literal word `TYPE` as a format placeholder (`Format: TYPE: content`,
  and the batch `1. TYPE: insight`). Providers such as deepseek-chat echoed it verbatim, so the
  parser — capturing `TYPE` via `^(\w+):`, finding it absent from `VALID_TYPES`, and falling back to
  the whole string — stored candidates as `TYPE: convention — ...` and let degenerate `TYPE: bug` /
  bare `TYPE` / truncated fragments through. Over a curated 11-session corpus, 10 of 22 candidates
  leaked the prefix and 5 were label-only noise. `_unleak_type()` now unwraps a leaked
  `TYPE: <realtype> <sep> text` prefix (separators `:`/`-`/`—`), recovers the real type, and drops
  label-only/truncated degenerates; a length guard applies only on the confirmed-leak path so clean
  short content is never dropped. The prompt placeholder changed from `TYPE:` to `<type>:` with an
  explicit instruction not to write the word `TYPE`, removing the trigger at the source. Applied in
  both `_parse_response` and `_parse_batch_response`.
- **Graph handlers logged unsanitised exceptions, reintroducing log forgery (#1424, #1146 family).**
  Every error path in `server/handlers/graph.py` logged the caught exception with raw `str(e)`,
  and `memory_explore`/`memory_detail` also passed `exc_info=True`, so the formatted traceback
  carried `str(e)` a second time. A newline in an exception message forged a standalone log
  record. All seven sites now drop `exc_info` where present and wrap `str(e)` and
  `traceback.format_exc()` with `_sanitize_log_value()`, matching the entity-filter fix in #1397.
- **`memory_update` schema declares the fields its versioned path requires, and the in-place path no longer reacts to them.**
  The handler hard-requires `updates.content` (and reads `updates.reason`) when
  `versioned=true`, but the tool schema listed only `tags`, `memory_type` and
  `metadata` under `updates` — clients that build arguments from the declared
  schema could never satisfy the requirement and always received "versioned update
  requires 'content' field in updates." The schema now declares `content` and
  `reason` and states the per-mode behavior of `metadata` and
  `preserve_timestamps`, and the handler strips `content`/`reason` from in-place
  updates so they cannot refresh `updated_at` or leak into custom metadata.
- **Versioned updates inherit the old version's custom metadata (#1408, doobidoo).**
  `update_memory_versioned()` built the new version from content, tags and memory type only,
  so every custom metadata key on the old row (source, agent fields, anything a client
  stored) was missing from the new version. The new version now inherits the old row's
  metadata; the lineage keys `superseded_by` and `evolution_reason` stay on the old row.
  Metadata passed to `evolve_memory()` still merges over what the new version inherited,
  matching in-place updates.
- **`mcp-memory-server` served the full MCP tool surface unauthenticated on any bind (GHSA-26rx-6fvr-qjqg, NotAFlightRisk).**
  The FastMCP entry point builds its server with no auth and calls `mcp.run("streamable-http")`
  without the bind check the SSE and Streamable HTTP transports got for GHSA-2hh8-qjxc-43x3.
  With `MCP_HTTP_HOST=0.0.0.0`, the setting the docs use for network access, any caller
  could read, store and delete memories, and setting `MCP_API_KEY` or OAuth changed nothing
  because this entry point never consults either. It now refuses to start on anything but a
  loopback address, whatever auth is configured. For network clients run
  `memory server --streamable-http`, which enforces `MCP_API_KEY` or OAuth; note that it
  binds `MCP_SSE_HOST` (or `--sse-host`), not `MCP_HTTP_HOST`.

### Internal

- **`server/handlers/memory.py` cleared of unsanitised logger calls (#1306, massimiliano1991; part of #1146).**
  The handler that reads request data directly carried 27 f-string logger calls and one
  `%`-style call passing the exception unwrapped, so check 6.5 blocked every unrelated
  pull request touching the file. Outside values (the exception in each `except` branch,
  `error_msg`, `MCP_MAX_RESPONSE_CHARS`) now go through `_sanitize_log_value`; parsed
  timestamps and dates use `%`-style lazy formatting; `traceback.format_exc()` is passed
  as an argument, so every log line reads as before. The module is in `GUARDED_MODULES`
  and the ratchet holds it.
- **The quality gate's breaking-change check can be acknowledged (#1311).**
  Check 4 of `scripts/pr/quality_gate.sh` blocked on every breaking change the model
  reported, with no override. Removing a field from a response is how an
  information-disclosure advisory is fixed, so a correct security fix could never pass
  the gate (GHSA-7w86-2vmv-fqwm, #1305). A `Breaking-Change-Acknowledged: <reason>` line
  in the PR body or a commit message now turns the finding into a printed notice with
  that reason, and the summary reports it as acknowledged. A staged run takes the reason
  from `BREAKING_CHANGE_ACKNOWLEDGED`. A line without a reason does not count.
- **`storage/graph.py` cleared of unsanitised logger calls (#1314, massimiliano1991; part of #1146).**
  The file carried 25 f-string logger calls on the gate's pattern (26 by AST: one spans
  four lines, which check 6.5 cannot see), so the gate blocked any pull request touching
  it. Hashes, relationship type, direction, similarity, the database path and the
  exception in every `except` branch go through `_sanitize_log_value`; node, edge and
  hop counters use `%`-style lazy formatting. Every log line reads as before. The module
  is in `GUARDED_MODULES` and the ratchet holds it.
- **The README carried the Codeberg archive banner, and the reference material it duplicates now lives in the docs it links to.**
  `README.md` opened with "This repository has moved to GitHub" — a banner written for
  the Codeberg archive on 2026-09-05 that travelled to GitHub with the migration and
  had been telling every visitor, and every directory crawler, that the repository they
  were reading was not the live one. Removed. Alongside it, the reference blocks the
  README had accumulated moved to their proper homes ahead of a README cut: DevBench and
  LoCoMo numbers to `docs/BENCHMARKS.md`, embedding-model selection and the `0.0.0.0`
  bind warning to `docs/mastery/configuration-guide.md`, the openai-compatible quality
  provider to `docs/guides/memory-quality-guide.md`, the client roster to
  `docs/integrations.md`, the inter-agent tag pattern to `docs/agents/README.md`, the
  Cloudflare tunnel hardening to `docs/deployment/production-guide.md`, and a ChatGPT
  Developer Mode section to `docs/remote-mcp-setup.md`, which the README had been
  pointing at for ChatGPT setup although it never mentioned ChatGPT. The deployment
  stories, comparison tables and SHODH compatibility moved to the landing page.
  Corrections found on the way: `MCP_HTTP_HOST` defaults to `127.0.0.1`, not `0.0.0.0`
  as the configuration guide claimed; the MemPalace issue link in `docs/BENCHMARKS.md`
  was a 404; the landing page's test count was 3007 against 3484 collected; and nested
  `<a>` elements split the second media card in every browser.
- **The README is 265 lines instead of 589, and no longer has to be edited on every release.**
  It had grown to 41% marketing and 30% install instructions, stating "5ms" four times,
  "76 endpoints" twice against an actual route count near 90, and listing the supported
  clients in four separate places. The reference material moved to the documents it
  duplicated and the deployment stories, comparison tables and benchmark numbers moved
  to the landing page; what stays is what someone deciding whether to install this needs
  in one screen. Two consequences worth knowing: every documentation link is now an
  absolute `github.com/.../blob/main/` URL, because the README is also the PyPI long
  description and relative links are dead there; and the hand-maintained "Latest
  Release" section is gone, so `.claude/commands/release.md`,
  `.claude/directives/version-management.md` and the rationale comment in
  `scripts/ci/check_versions.sh` no longer tell a release to edit the README.
- **Five `Pre-existing bug` xfail markers removed, and the tests behind them run again (#1333).**
  Three tests had been passing behind stale markers, and two markers named the wrong cause.
  The markers on `test_graph_visualization_node_colors_by_type`,
  `test_graph_visualization_memory_type_preservation` and `test_server_modules_importable`
  are removed. `test_get_by_exact_content_parse_rows` uses the valid memory
  type `note` instead of `standard`, which is normalized to `observation`.
  `test_http_api_client_hostname_header` patches `ALLOW_ANONYMOUS_ACCESS` on the
  already-imported OAuth middleware, because the environment variable is read once at
  import time and the test got 401. All five now run as ordinary tests. The sixth,
  `test_hybrid_graph_methods_error_handling`, was already fixed in #1334.
- **`storage/mixins/migrations.py` cleared of unsanitised logger calls (#1341, massimiliano1991; part of #1146).**
  The file carried 16 f-string logger calls on the gate's pattern, plus one `%`-style
  call that passed the exception unwrapped. Exceptions, the migration runner's
  `result['error']` and the pragma names and values read from `MCP_MEMORY_SQLITE_PRAGMAS`
  go through `_sanitize_log_value`; schema version, counters and retry timings use
  `%`-style lazy formatting. Every log line reads as before. The module is in
  `GUARDED_MODULES` and the ratchet holds it.
- **Consolidation storage calls now have an AST contract guard (#1319, ducanhnguyen223).**
  Direct calls from `consolidation/` are checked against `StorageProtocol` and every
  concrete storage backend, so a missing method is caught in CI instead of being
  swallowed by a background consolidation exception.
- **Serialize SQLite rollback cleanup through the connection lock (#1328).**
  Delete and batch metadata error handlers now wait for the shared connection lock before rolling back an in-flight savepoint.
- **The triage digest listed the maintainer's own trackers as awaiting a reply (#1359).**
  `maintainer_spoke_last()` in `scripts/maintenance/github_triage_digest.py` treated every
  issue without comments as unanswered, so the "Quiet 14+ days, awaiting my reply" section
  filled up with issues the maintainer had opened and nobody had commented on yet. On
  2026-09-29 all six of its entries were such trackers. An uncommented issue now counts
  its author as the last speaker; an unanswered report from anyone else is still listed.
- **`storage/mixins/embeddings.py` cleared of unsanitised logger calls (#1360, massimiliano1991; part of #1146).**
  The embeddings mixin carried 14 f-string logger calls on the gate's pattern (18 by AST) and
  two `%`-style calls passing the exception unwrapped, so check 6.5 blocked every unrelated
  pull request touching the file. Outside values (the exception in each `except` branch,
  `MCP_EXTERNAL_EMBEDDING_URL`, `MCP_MEMORY_STORAGE_BACKEND`, the configured model name, the
  HF cache path) now go through `_sanitize_log_value`; embedding dimensions, cache counters
  and the device string use `%`-style lazy formatting, so every log line reads as before.
  The module is in `GUARDED_MODULES` and the ratchet holds it.
- **`discovery/mdns_service.py` cleared of unsanitised logger calls (#1369, massimiliano1991; part of #1146).**
  The mDNS module carried 16 f-string logger calls on the gate's pattern, so check 6.5 blocked
  every unrelated pull request touching the file. Values that arrive over the network — the
  service name another host announces, the name and URL parsed out of its `ServiceInfo`, and the
  exception in each `except` branch — now go through `_sanitize_log_value`; the configured
  service name and type, the local IP, the port and the discovered-service count use `%`-style
  lazy formatting, so every log line reads as before. The module is in `GUARDED_MODULES` and the
  ratchet holds it.
- **The README linked to no funding option since the Codeberg migration (#1370).**
  The sponsor badge was removed in Codeberg #129 because GitHub Sponsors has no active
  listing, and nothing replaced it. A short section at the end of the README now links
  SPONSORS.md. SPONSORS.md also displayed `paypal.me/doobidoo` while linking
  `paypal.me/heinrichkrupp1`; the link text now matches the target.
- **`sync/importer.py` cleared of unsanitised logger calls (#1374, massimiliano1991; part of #1146).**
  The importer reads another machine's JSON export, and its log lines carried 15 f-string logger
  calls on the gate's pattern, so check 6.5 blocked every unrelated pull request touching the file.
  Values the export or the command line bring in — the export's `source_machine`, each file's
  path, and the exception in every `except` branch — now go through `_sanitize_log_value`; the
  counters use `%`-style lazy formatting, so every line reads as before. The module is in
  `GUARDED_MODULES` and the ratchet holds it.
- **`backup/scheduler.py` cleared of unsanitised logger calls (#1394, massimiliano1991; part of #1146).**
  The backup service logs names it did not choose — the backup filenames it reads off the backups
  directory, the filename handed to `restore_backup()`, the configured paths, the error carried back
  in a result, and the exception in every `except` branch — and its 15 f-string logger calls on the
  gate's pattern blocked every unrelated pull request touching the file. Those values now go through
  `_sanitize_log_value`; sizes, durations and the generated backup filename use `%`-style lazy
  formatting, so every line reads as before. The module is in `GUARDED_MODULES`, `filename` is in
  `EXTERNAL_NAMES` with a sample that fails if it is dropped, and the ratchet holds it.
- **`web/api/analytics.py` cleared of unsanitised logger calls (#1398, massimiliano1991; part of #1146).**
  The analytics endpoints log the exception in every `except` branch and the dict `storage.get_stats()`
  returns, which the Cloudflare backend fills with `str(e)` on failure; their 15 f-string logger calls
  on the gate's pattern blocked every unrelated pull request touching the file. Those values now go
  through `_sanitize_log_value` with `%`-style lazy formatting, so every line reads as before. The
  module is in `GUARDED_MODULES`, and `tests/web/api/test_analytics_logging.py` runs the overview
  endpoint under `caplog` so a newline in an exception message stays inside one record.
- **`storage/mixins/base.py` cleared of unsanitised logger calls (#1406, massimiliano1991; part of #1146).**
  The base mixin logs the exception in every `except` branch, the excerpt of the `metadata` column
  `_safe_json_loads` failed to parse, the pragma pairs split out of `MCP_MEMORY_SQLITE_PRAGMAS` and
  the configured database path; its 13 f-string logger calls on the gate's pattern blocked every
  unrelated pull request touching the file. Those values now go through `_sanitize_log_value` with
  `%`-style lazy formatting, so every line reads as before. The module is in `GUARDED_MODULES`,
  `json_str`, `pragma_name`, `pragma_value` and `db_path` are in `EXTERNAL_NAMES` with samples, and
  `tests/unit/test_base_mixin_logging.py` runs `_safe_json_loads` under `caplog` so a newline in
  stored text stays inside one record.
- **Markdown links are checked now (#1414).** `scripts/ci/check_md_links.py` checks
  relative and own-repo links in every tracked `.md` file on every pull request
  (`links.yml`, including docs-only PRs, and check 6.9 of `pre_pr_check.sh`). External
  links are checked weekly, where only 404, 410 and connection failures count. The 13
  internal and 4 external links that were broken are fixed.
- **`web/oauth/middleware.py` cleared of unsanitised logger calls (#1415, mrhard9090; part of #1146).**
  Authentication logged the `client_id` and `scope` of a bearer token, the JWT `sub` and the exception
  text through f-strings, so a caller that asked for a scope containing a newline could write forged
  lines into the server log. Those values now go through `_sanitize_log_value` with `%`-style
  lazy formatting; the part count, the configured algorithm, the missing claim names and the
  exception type stay lazy and unwrapped. The module is in `GUARDED_MODULES`, `client_id` and `scope`
  are in `EXTERNAL_NAMES` with samples, and `tests/web/test_oauth_middleware_logging.py` authenticates
  a real JWT whose `scope` carries a newline, and a stored token whose record does, under `caplog`. Every line reads as
  before, and the token itself is still never logged.
- **`storage/mixins/metadata.py` cleared of unsanitised logger calls (#1416, massimiliano1991; part of #1146).**
  The mixin that writes metadata, conflicts and version links carried 15 f-string
  logger calls, so check 6.5 blocked every unrelated pull request touching the file.
  Outside values (the exception in each `except` branch, `content_hash`, the
  winner/loser hashes off the request body, the hash `_record_conflicts` is handed)
  now go through `_sanitize_log_value`; the batch counters use `%`-style lazy
  formatting, so every log line reads as before. The module is in `GUARDED_MODULES`
  and the ratchet holds it; a `caplog` test reads the records two of its methods emit.
- **`server/environment.py` cleared of unsanitised logger calls (#1429, mrhard9090; part of #1146).**
  Startup logged the site-packages paths, the installed package version, the detected platform and
  exception text through f-strings, so a value carrying a newline could write forged lines into the server
  log. Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and every line
  reads as before. The module is in `GUARDED_MODULES`, `venv_path`, `user_path` and `installed_version` are
  in `EXTERNAL_NAMES` with samples, and `tests/unit/test_environment_logging.py` runs the three startup
  functions under `caplog` with a newline in each value.
- **`web/sse.py` cleared of unsanitised logger calls (#1430, mrhard9090; part of #1146).**
  The SSE manager logged the client address, the `Last-Event-ID` and exception text through f-strings,
  so a value carrying a newline could write forged lines into the server log. Those values now go
  through `_sanitize_log_value` with `%`-style lazy formatting and every line reads as before. The
  module is in `GUARDED_MODULES`, `client_ip` is in `EXTERNAL_NAMES` with a sample, and
  `tests/web/test_sse_logging.py` logs a connection with a newline in its address and a failed send
  with one in its error under `caplog`.
- **`web/api/memories.py` cleared of unsanitised logger calls (#1431, mrhard9090; part of #1146).**
  The store and delete endpoints logged the exception text, and that of their SSE broadcast fallbacks,
  through f-strings, so a storage error that echoed a newline could write forged lines into the server
  log. Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and every
  line reads as before. The module is in `GUARDED_MODULES`, and `tests/web/test_memories_api_logging.py`
  runs `delete_memory()` under `caplog` with a newline in a storage error and in a broadcast error.
- **CI starts on every pull request, so the test jobs can be required checks.** `ci.yml`
  no longer carries `paths-ignore` on `pull_request`; a new `changes` job runs
  `is_docs_only()` from the base commit's `scripts/pr/pre_pr_check.sh` over the PR diff (a PR cannot redefine what skips its own tests), and the test
  jobs skip when it reports docs-only. A skipped job reports success to a required
  check, which a workflow that never starts cannot. Until now the only required check
  was CodeQL's `Analyze Python Code`, so auto-merge did not wait for the tests: #1416
  merged while `Tests with ML Extras` was still running. If the classifier itself fails,
  the tests run rather than skip. Push to main keeps `paths-ignore`.
- **The pre-PR gate runs only the tests a change can reach.** `scripts/pr/lib/select_tests.py`
  maps the PR diff to test targets: changed test files, the test files that import a
  changed `src/` module, and its `tests/<subpackage>/`. Dependency, pytest-config and
  conftest changes still run the full suite, as does a `src/` module nothing names. A
  change no Python test can reach runs none. CI's `Tests + Coverage` still runs the full
  suite as a required check, and `PRE_PR_FULL_SUITE=1` runs it locally. On this branch
  the gate went from more than seven minutes to 41 seconds.
- **`server/handlers/utility.py` and `server/handlers/documents.py` cleared of unsanitised logger calls (#1433, mrhard9090; part of #1146).**
  The health, cache-stats and ingestion handlers logged backend and parser error text, the logged
  health result and tracebacks through f-strings or unwrapped arguments, so a value carrying a newline
  could write forged lines into the server log. Those values now go through `_sanitize_log_value`
  with `%`-style lazy formatting and every line reads as before. Both modules are in `GUARDED_MODULES`,
  and `tests/server/test_handlers_logging.py` drives the handlers under `caplog` with a newline in
  each error.
- **`web/api/server.py`, `web/api/mcp.py` and `web/api/oauth_status.py` cleared of unsanitised logger calls (#1434, mrhard9090; part of #1146).**
  The restart and update endpoints logged the executable path, the exception and git/pip output, the MCP
  endpoint logged request-driven errors, and the OAuth status endpoint logged storage errors, through
  f-strings, so a value carrying a newline could write forged lines into the server log. Those values now
  go through `_sanitize_log_value` with `%`-style lazy formatting and every line reads as before. The three
  modules are in `GUARDED_MODULES`, and `tests/web/test_web_api_misc_logging.py` drives the endpoints under
  `caplog` with a newline in each error.
- **`/merge-sweep` command for merge rounds over open PRs (#1435).**
  The prompt that worked for clearing cheap-to-merge PRs now lives in
  `.claude/commands/merge-sweep.md`: it checks CI per head SHA, open review threads,
  conflicts and Dependabot bounds, classifies each PR, and merges nothing until the
  maintainer approves the table.
- **`web/api/quality.py` cleared of unsanitised logger calls (#1436, mrhard9090; part of #1146).**
  The rate, evaluate and get-quality endpoints logged the exception text of a failed request unwrapped,
  and the rest of the module logged through f-strings, so a value carrying a newline could write forged
  lines into the server log. Those values now go through `_sanitize_log_value` with `%`-style lazy
  formatting and every line reads as before. The module is in `GUARDED_MODULES`, and
  `tests/web/test_quality_api_logging.py` drives the three endpoints under `caplog` with a newline in
  each error.
- **`mcp_server.py` cleared of unsanitised logger calls (#1437, massimiliano1991; part of #1146).**
  The FastMCP entry point logged the storage backend name, the storage cache key,
  the HTTP host and the exception text of a failing graph storage straight into
  the record. Those values now go through `_sanitize_log_value`; the cache
  counters and timings use `%`-style lazy formatting, so every log line reads as
  before. The module is in `GUARDED_MODULES` and the ratchet holds it; a `caplog`
  test drives the lifespan with pre-filled caches and reads what it emits.
- **`storage/mixins/delete.py` cleared of unsanitised logger calls (#1439, mrhard9090; part of #1146).**
  The delete operations logged the content hash, the tags and the backend error text through f-strings
  or unwrapped arguments, so a value carrying a newline could write forged lines into the server log.
  Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and every line
  reads as before. The module is in `GUARDED_MODULES`, and `tests/storage/test_delete_mixin_logging.py`
  runs eight delete operations under `caplog` with a newline in the backend error.
- **`utils/db_utils.py` and `utils/health_check.py` cleared of unsanitised logger calls (#1440, mrhard9090; part of #1146).**
  Database validation, repair and the backend health checks logged the error a backend raised through
  f-strings or unwrapped arguments, so a value carrying a newline could write forged lines into the server
  log. Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and every line
  reads as before. Both modules are in `GUARDED_MODULES`, and `tests/utils/test_db_health_logging.py`
  runs the validation, repair and checker functions under `caplog` with a newline in each error.
- **`storage/mixins/store.py` cleared of unsanitised logger calls (#1441, mrhard9090; part of #1146).**
  The store operations logged the content hash and the embedding, conflict and transaction error text
  through f-strings or unwrapped arguments, so a value carrying a newline could write forged lines into
  the server log. Those values now go through `_sanitize_log_value` with `%`-style lazy formatting and
  every line reads as before. The module is in `GUARDED_MODULES`, and
  `tests/storage/test_store_mixin_logging.py` runs `store()` and `store_batch()` under `caplog` with a
  newline in the embedding error.
- **`api/client.py` and `api/operations.py` cleared of unsanitised logger calls (#1442, mrhard9090; part of #1146).**
  The code execution API logged storage, health, consolidation and scheduler errors through f-strings,
  so a value carrying a newline could write forged lines into the server log. Those values now go
  through `_sanitize_log_value` with `%`-style lazy formatting and every line reads as before. Both
  modules are in `GUARDED_MODULES`, and `tests/api/test_api_logging.py` drives the failing paths
  under `caplog` with a newline in each error.

## [11.14.0] - 2026-09-25

### Added

- **Optional `agent_id` author identity on `memory_store` (#1100 Phase 1).** A memory can now carry the id of the agent that wrote it: pass `agent_id` explicitly or set the `MCP_AGENT_ID` env var; it is stored in metadata (no schema change). Absent both, nothing is written (`null` = unknown), so existing behavior is unchanged. `Memory.agent_id` is a metadata-backed property. Groundwork for cross-agent attribution and conflict handling in a shared multi-agent database (Phases 2-3: search filter, NLI cross-agent awareness).
- **`force_reharvest` on `memory_harvest` bypasses the tracker filter (R8).** A harvest can now re-process sessions already recorded in the harvest tracker — e.g. to re-run sessions whose earlier run stored nothing. Off by default (tracker-respecting, unchanged). The tracker-filter decision is a pure `should_filter_tracker(already_harvested, session_ids, force_reharvest)` helper so the truth table is testable directly.
- **`agent_id` filter on `memory_search`/`memory_list` + `X-Agent-ID` header on `/mcp` (#1100 Phase 2).**
  Follow-up to the Phase 1 author-identity work. `memory_search` and `memory_list` gain an optional `agent_id` filter that matches either `metadata.agent_id` (MCP-authored) or the `agent:<id>` tag (Web-API-authored), so attribution written by either transport is filterable through one parameter. The filter is **opt-in**: omitting `agent_id` returns memories from all agents (no per-agent bubble), and `MCP_AGENT_ID` is never inherited into the read path — it only stamps authorship on write. The `/mcp` endpoint now reads an `X-Agent-ID` request header and injects it when a tool call omits an explicit `agent_id`, so multiple agents sharing one server are attributed per-request (explicit arg wins over header). Filtering is implemented for the sqlite-vec backend (used by hybrid); cloudflare/milvus accept the parameter for interface parity, with native filtering left as a follow-up.

### Fixed

- **Log injection guard protection added to `config/base.py`.** Converted f-string logging to `%`-style lazy formatting with `_sanitize_log_value` and added `config/base.py` to `GUARDED_MODULES` in `test_log_injection_guard.py` to prevent log injection vulnerabilities.
- **Belief quarantine is reachable again: a naturally-phrased value-swap is filed as a contradiction instead of being silently dropped as a duplicate (#1216, massimiliano1991).**
  Semantic dedup and belief grouping no longer share one threshold — belief grouping reads
  `MCP_BELIEF_SIMILARITY_THRESHOLD` (default unchanged). When on-store NLI is enabled
  (`MCP_NLI_ON_STORE=true`), a write rejected as a near-duplicate is re-examined: if it
  contradicts the memory it collided with, it is stored (bypassing dedup) and quarantined
  rather than dropped. The quarantine confidence gate is now configurable via
  `MCP_QUARANTINE_NLI_THRESHOLD` (default 0.7), and a startup warning fires when the gate
  exceeds the active NLI backend's achievable ceiling — the heuristic tops out at 0.55, so the
  default config needs `MCP_NLI_BACKEND=cascade` or a lowered gate to quarantine on store.
  `HEURISTIC_MAX_CONFIDENCE` is corrected to the value the heuristic actually returns and is
  now read. Both new knobs fall back to their defaults (with an error log) on an invalid
  value instead of disabling the feature; a rescued value-swap is recorded as contradicting a
  *memory* (`contradicted_memory`), distinct from belief contradictions; and if the quarantine
  step fails the store response says so (`contradiction_filing_failed`) instead of reporting
  the memory filed. Default behaviour is unchanged.
- **Cloudflare tag-filtered retrieval no longer hides that it hit the Vectorize recall ceiling (#1236, massimiliano1991).**
  `retrieve()` over-fetches and filters tags client-side, but Vectorize caps the query at 50 neighbours, so a tagged memory beyond the 50th nearest was silently unreachable and a clipped result looked like complete recall. Every result now carries a `debug_info["retrieval"]` block (ceiling, candidates wanted / requested / returned, dropped by the tag filter, truncated to `n_results`, and a `recall_may_be_incomplete` flag), and a WARNING is logged when the page came back full at the ceiling — including the zero-result case, which has no result to carry it.
- **The scheduled harvest tracker only marks sessions that stored something (R7).** A session harvested with `stored==0` (e.g. the LLM chain was down and every candidate was dropped) was recorded as harvested and skipped forever. `sessions_to_track()` now returns only session ids with `stored>0`, so an empty run leaves the session pending for a later re-harvest.
- **`get_access_patterns()` now reads `last_accessed` instead of `updated_at_iso`.** Previously, the consolidation decay system used edit timestamps instead of access timestamps to calculate memory access patterns, causing frequently-read but old memories to lose relevance protection. The function now queries `last_accessed` (Unix timestamps) without the artificial LIMIT 100, ensuring all accessed memories contribute to access pattern statistics.
- **`GET /mcp/health` no longer discloses storage statistics to unauthenticated callers (#1305, GHSA-7w86-2vmv-fqwm, manus-pi).**
  The MCP transport's health route returned the full `get_stats()` payload — total memory
  count, unique tag count, recent activity, database size, embedding model and dimension,
  storage backend class name and tool count — to any anonymous caller, in every
  authentication mode. `MCP_ALLOW_ANONYMOUS_ACCESS` never applied, because it is evaluated
  inside the authentication dependency the handler did not declare. GHSA-73hc-m4hx-79pj had
  already moved this class of data behind `require_read_access` on the REST side, but that
  fix only touched `health.py` and left the parallel MCP route open. The route stays
  unauthenticated so liveness probes keep working without credentials; the response is now
  `{"status": "healthy", "protocol": "mcp"}` and nothing else. Authenticated callers read the
  statistics from `/api/health/detailed`, unchanged.

### Internal

- **The release-bump exemption knows about changelog fragments now.** `scripts/pr/lib/is_release_bump.py` exempts a release version bump from the quality gate's test-coverage requirement, but it matched against a fixed file list that predates the `changelog.d/` workflow below. Since then every release deletes one fragment per PR merged in the range — 14 of them for this one — and those deletions read as paths outside the release set, so the exemption never applied and the gate reported `No test files added/modified despite 1 code file(s) changed`. A `changelog.d/*.md` path is now part of the release set. The allowance is deliberately narrow: a nested path such as `changelog.d/nested/x.md` is still rejected, as is any other deleted file.
- **Changelog entries are collected from `changelog.d/` fragments now (#1273).** A `src/` change has to leave `changelog.d/<number>.<category>.md`, checked by a CI job; `scripts/release/collect_changelog.py` merges the fragments into `[Unreleased]` at release time and deletes them. Entries used to go straight into `CHANGELOG.md`, where every open branch edited the same lines — which is why almost nobody added one: 1 of the 19 pull requests between v11.12.0 and v11.13.0 left an entry, and the other 18 were reconstructed from commit messages days later. Release version bumps and Dependabot are exempt, and the `skip-changelog` label covers the rest.
- **The tombstone review rule no longer exempts whole functions (#1277).** `greptile.json` said the exception covered the tombstone operations "and their callers", which takes a mixed-purpose function out of scope entirely: `HybridMemoryStorage._sync_memories_from_cloudflare()` calls `is_deleted()` to skip a locally deleted memory and, in the same loop, `get_by_hash()`, which must keep filtering. The exception is now the individual call.
- **Home Assistant setup is documented (#1282, closes #1281).**
  Generic MCP clients such as Home Assistant only offer an OAuth prompt, so users patched the
  authentication out of the source to connect. `docs/integration/home-assistant.md` now covers
  `MCP_ALLOW_ANONYMOUS_ACCESS=true` with OAuth and the API key unset, the stale `Authorization`
  header that still returns 401, and the LAN-only warning, and the README links to it.
- **Consolidation loaded the access time of every memory ever accessed, on every run (#1291, massimiliano1991; closes #1289).**
  `get_access_patterns()` returned the whole ever-accessed population although the decay and
  forgetting phases only look up hashes in the current batch. It now takes an optional
  `content_hashes` window on sqlite-vec, milvus and hybrid (`None` keeps the previous behaviour,
  an empty window returns nothing), and the consolidator passes its candidate window down,
  calling backends that predate the parameter with no arguments.
- **Log-injection hygiene in `storage/milvus.py` (#1298, massimiliano1991).** The 53 `%`-style logger calls the lazy scan flagged now wrap outside data in `_sanitize_log_value`, and the module joins `GUARDED_MODULES` so the three scans enforce it. Message text unchanged.

## [11.13.0] - 2026-09-19

Nineteen merged pull requests in the five days after v11.12.0, most of them from outside the maintainer. Thanks to filhocf, massimiliano1991, VijaySreekar, tomatotomata and ZGN827.

### Added

- **Harvest provenance tagging (#1243, filhocf).** Stored insights now carry how they were produced: a `harvest:method:llm` or `harvest:method:heuristic` tag plus `harvest_method`, `harvest_model`, `harvest_pipeline_version` and `harvest_session_id` in metadata. Additive — existing tags and metadata are preserved. RFC-harvest-provenance phase 1.
- **`verify_session_coverage` — a pre-deletion safety check for transcripts (#1252, filhocf).** Before deleting a source transcript, it re-harvests the file in memory and compares each insight against what is stored, returning `coverage`, `missing_insights`, `low_quality_matches` and `safe_to_delete`. A method on the harvester, deliberately not an MCP tool. The same change restores provenance stamping on the evolve path, which the #1243 trim had dropped.
- **The NLI cascade reuses the harvest provider chain and says when it falls back (#1265, filhocf, follow-up to #1215).** `_llm_classify` resolves provider configuration once per run instead of per call, skips the LLM request entirely when no provider is configured, and emits one bounded, sanitized warning per run covering both the exception and the empty-response path. The heuristic label and confidence survive the fallback, so a degraded run is now visible rather than silent. Memory contents are never logged.

### Fixed

#### Storage and retrieval

- **`get_by_hash` hid nothing on Milvus (#1262, massimiliano1991, closes #1261).** Soft-deleted rows came back from the lookup, so a re-store saw a tombstone as a live duplicate. sqlite-vec already filtered and Cloudflare was fixed in #1255; Milvus is the third backend, and it needed the lookup split rather than filtered in place, because `is_deleted()` depends on the unfiltered one.
- **Vectorize rejected tag-filtered retrieval above 16 results (#1259, massimiliano1991).** Every Cloudflare query sets `returnMetadata="all"`, for which Vectorize caps `topK` at 50, but `retrieve()` passed `min(n_results * 3, 4096)` — 4096 being the sqlite-vec KNN ceiling, not a Vectorize one. Any `n_results >= 17` produced a 4xx and raised instead of returning results; `recall()` failed the same way above 50. Both are clamped to 50 now, and the borrowed constant is gone.
- **Hybrid pull sync compared counts instead of diffing hashes (#1255, massimiliano1991).** Equal totals on both sides were read as "in sync", so divergent sets of equal size were read as "in sync". The pull now diffs content hashes and fetches the known-missing ones directly, instead of a paginated scan that could abandon an old cloud-only memory behind `HYBRID_MAX_EMPTY_BATCHES` of shared ones and still report success. The same change stops `CloudflareStorage.get_by_hash` resurfacing soft-deleted rows; the guard that was supposed to catch that in hybrid could never fire, because `Memory` carries no `deleted_at` field.

#### Configuration and quality

- **OpenAI-compatible quality scoring now uses a larger bounded input window and tolerates common wrapped score responses (#1267, VijaySreekar, closes #1102).** The endpoint scorer receives roughly 2,000 characters instead of 500, closer to the local ranker's 512-token input window, while other prompt users retain the existing 500-character default. Responses such as `Score: 0.7`, fenced numeric output, and a trailing period are parsed without discarding the AI score.
- **An intuitive but wrong env-var name no longer lands the database somewhere unexpected (#1253, filhocf).** Only `MCP_MEMORY_SQLITE_PATH` and `MCP_MEMORY_SQLITEVEC_PATH` are read; something like `MCP_MEMORY_DB_PATH` was ignored without a word and the service fell back to the default path. When falling back, it now warns once — naming the variable it saw and the one it wanted — but only if no recognized path variable is set. The variable name is sanitized before it reaches the log.

#### CI and release gates

- **Release version bumps no longer block on the test gates (#1250, filhocf, closes #1247).** A bump touches `_version.py` and `pyproject.toml` and adds no test, which is exactly what check 3 and the prove-fix gate are built to reject. Both now detect a version-bump diff and exempt it, so a release PR stops needing a manual override.

### Internal

- **The five Greptile findings the v11.12.0 merges went over (#1249).** Including a stale `og:description` on the landing page and the dropped empty `## [Unreleased]` heading. The review comments had been there; the merge read the check buckets instead.
- **Greptile now reviews against this repository's rules (#1271).** `greptile.json` carries six of them, each tied to a mistake that actually happened: reading a file mode out of a diff header, `metadata.get('tags')` on a `Memory` instance, unwrapped user values in logger f-strings, reads that ignore the `deleted_at` tombstone, issue numbers below #341 that belong to Codeberg, and complexity findings on functions a diff never touched. Four of the six ask for more findings, not fewer.
- **Coverage omit lists no longer name deleted modules (#1263, tomatotomata, closes #1260).** `utils/http_server_manager.py` and `utils/port_detection.py` went out with #1161 and #1228; their exclusions stayed. What surfaced underneath is tracked in #1269: coverage.py reads `.coveragerc` and stops, so the `[tool.coverage.run]` list in `pyproject.toml` is never read at all, which is how the two drifted apart.
- **Dependency bumps.** Seven uv-group updates including mcp 1.30.0, transformers 5.17.0 and huggingface-hub 1.31.0 (#1257); `codeql-action` init and analyze to 4.38.0 in one commit, as they have to move together (#1256); and anyio 4.14.2 (#1268).
- **Documentation.** The `skip-prove-fix` label needs a new event rather than a re-run — a re-run replays the original payload, so the label the PR carried when the event fired is the one the job sees, measured on #1262 (#1266); Greptile auto-approves maintainer pull requests only (#1251); the ProtectMain description corrected, including the strict status-check rule the directive had described backwards (#1248); and `check_dead_refs.sh` documented as what it is since #1162, a CI step, rather than a gate wired nowhere (#1270, ZGN827).

## [11.12.0] - 2026-09-14

The first release since development moved back to GitHub: 73 merged pull requests, 43 of them from outside the maintainer. Thanks to filhocf, massimiliano1991, be-student (eunwoo song), zsxh1990, DivyamTalwar, VijaySreekar, dchaudhari7177, breken-ai, LouisDeconinck, chiranjeevi7777, TonMtt, mikemikimike, danielle060821, ikorfale, L4XB, 2160039878-cyber, 7487, FBISiri and timkjr. The last two carried over from pull requests opened on Codeberg before the move.

### Added

- **An opt-in LLM backend for natural-language inference (#1215, filhocf).** `MCP_NLI_BACKEND=cascade` routes entailment, contradiction and neutral decisions through the existing harvest provider chain and falls back to the heuristic classifier on any failure. `heuristic` remains the default, so nothing changes unless the variable is set. A step toward #1098.
- **Autonomous session harvest can run on the consolidation scheduler (#1241, filhocf).** `harvest_and_store` was reachable only through the local-only `memory_harvest` MCP tool, so a running server never harvested on its own. `MCP_HARVEST_SCHEDULE` now registers a scheduler job; unset means no job, and the harvest tracker keeps repeated runs idempotent.
- **Backoff and pacing for the harvest LLM classifier (#1234, filhocf, closes #1111).** A 429 previously switched provider immediately, with no retry and no pacing. `MCP_HARVEST_LLM_MAX_RETRIES` (default 0) retries on the same provider with exponential backoff and `MCP_HARVEST_LLM_REQUEST_DELAY` (default 0.0) paces calls. Both default to the old behaviour.
- **The ONNX backend honors `MCP_EMBEDDING_MODEL` (#1242, filhocf, closes #1230).** It was hardcoded to `all-MiniLM-L6-v2` and kept the configured name as a label only, so under `MCP_MEMORY_USE_ONNX=1` any other model was ignored. A non-default name is now fetched from `onnx-community/<model>-ONNX`, or from `MCP_ONNX_MODEL_REPO` for a repository with a different name or layout, which puts multilingual embeddings within reach without torch. The default model keeps its bundled archive, and the existing dimension guard still refuses a model whose width does not match the database.

- **`MCP_MEMORY_ONNX_PROVIDERS` (#1206, 2160039878-cyber, closes #1105).** Lets you name the ONNX execution providers explicitly. An invalid name raises at startup rather than degrading silently, even where hash fallback is allowed.

### Removed

- **HTTPClientStorage and the HTTP coordination mode (#1161, closes #1078, #1155).** `storage/http_client.py`, `utils/http_server_manager.py` and the `ServerCoordinator` auto-detection are gone, about 915 lines. The mode had not been able to start since v7.5.0: the class lacked four abstract methods, and the detection probe asked `/health` while the server answers under `/api/health`, so every process fell back to direct SQLite anyway. It also carried no authentication and no TLS, so it could not have reached an `MCP_API_KEY`-gated server even if it had run. Multi-client access is WAL mode for several local clients and one shared HTTP server for everything else; the docs that still described the auto-detection now say so, and `docs/architecture.md` no longer claims Bearer-token support for a backend that had none.
- **The dead ChromaDB backup scripts (#1217, chiranjeevi7777, closes #1207).** `scripts/backup/backup_memories.py` and `restore_memories.py` imported `storage.chroma.ChromaMemoryStorage`, removed in v7.x, and died with `ModuleNotFoundError` on every invocation. The docs that pointed at them now point at `backup_sqlite_vec.sh`.
- **`utils/port_detection.py` (#1228, L4XB, closes #1227).** Left without a single consumer once #1161 removed the coordination mode. Its coverage `omit` entry went with it.
- **The unreachable cross-session dedup gate in the harvester (#1160, massimiliano1991, closes #1148).** `SessionHarvester._is_duplicate_of_existing` called a `MemoryService.search` that does not exist and carried a hardcoded 0.85 threshold. The live `_try_evolve()` on the store path already does configurable cross-session dedup, and evolves a memory rather than rejecting it.

### Fixed

#### Consolidation

- **Deduplication deleted every copy instead of the extras (#1180, massimiliano1991).** `_appears_to_be_duplicate()` is symmetric and was evaluated once per memory against the whole list, so both members of a near-duplicate pair came back with `can_be_deleted=True` — and `potential_duplicate` bypasses the time-horizon guard. A pairwise `_is_near_duplicate_of()` plus a keep-rank now protects the best-ranked member of each pair. Thresholds are unchanged.
- **Forgetting could never reach the stale tail (#1167, zsxh1990, closes #1124).** Since every horizon became a bounded window, yearly meaning the last 365 days, the memories old enough to forget were exactly the ones outside the phase's candidate list. Forgetting now selects its own candidates past the horizon cutoff instead of reusing the phase's.
- **The consolidation health monitor reported on hardcoded strings (#1166, zsxh1990, closes #1125).** Six `_check_*_engine_health` methods returned fixed values — "active", "functional", "configured" — so the monitor said HEALTHY with every `MCP_SCHEDULE_*` disabled and `jobs_executed: 0`. They inspect runtime state now.
- **Belief statistics were computed and thrown away, and a failed counter reset said nothing (#1169, closes #1149, #1150).** `derive_beliefs()`'s `belief_stats` now land in the job record, and `_reset_session_counter`'s bare `except Exception: pass` — which left the counter high and the fresh-start trigger firing on every call — logs a sanitized warning.
- **`recommendation` values now match the API's public contract (#1087, timkjr).** `/api/consolidation/recommendations/{time_horizon}` sanitized its output against an allowlist of uppercase values, but `DreamInspiredConsolidator.get_consolidation_recommendations()` has always returned lowercase snake_case ones (`consolidation_beneficial`, `optional`, `no_action`, `error`). Nothing ever matched, so every call returned `"recommendation": "UNKNOWN"` regardless of the consolidator's actual assessment. The values are now mapped explicitly, with the CWE-209 fallback kept for anything unrecognised. Traces back to Codeberg #328, ported here from Codeberg PR #339.
- **DBSCAN's eps comes from the data's own k-distance curve (#1088, timkjr).** `eps` was computed from dataset size alone (`0.5 - n/10000`, clamped), which bakes in an assumption about how far apart an embedding model puts unrelated text. all-MiniLM-L6-v2 keeps unrelated content at a narrow, elevated baseline similarity, so density-reachability chained memories into one giant cluster — observed at 989 of 1,104 memories in a single cluster with coherence 0.461. `eps` now comes from the knee of the sorted k-distance curve (Ester et al., 1996), computed with `NearestNeighbors` rather than a full n×n distance matrix. Ported from Codeberg PR #340.

#### Storage and retrieval

- **Eligibility filters now run before the nearest-neighbour limit (#1128, be-student, closes #1077).** `recall()` and `retrieve()` asked sqlite-vec for the k nearest embeddings first and filtered afterwards, so soft-deleted rows, rows outside the requested time window, and rows excluded by tag or supersession consumed the candidate budget before a valid match could be seen. With enough excluded neighbours the result set came back short or empty even though matching memories existed. Both queries now restrict the KNN scan to eligible rowids, so k counts only memories that can actually be returned. The tests run against real sqlite-vec with 4,100 excluded neighbours crowding five valid ones, which is what distinguishes a fix here from a fix that merely reorders the same failure.
- **Cloudflare tag-filtered retrieval over-fetches before filtering (#1218, LouisDeconinck, closes #1209).** The backend requested exactly `n_results` nearest matches and applied the tag filter afterwards, so closer untagged memories could hide valid tagged ones. Tagged searches now fetch three times the candidates, capped at Vectorize's 4096 topK, and still return at most `n_results`.
- **`stale_days` did nothing on D1, and stale pagination could skip rows (#1214, breken-ai).** The D1 path accepted the parameter and built no `WHERE` clause. Both sqlite-vec and D1 paged on `created_at DESC` alone, which is not a total order, so rows could fall through a page boundary; `id` and `content_hash` are now tie-breakers. Milvus sliced in iterator order and gets an explicit sort. Split out of #1205 at review.
- **Tag search honors `match_all=True` (#1197, be-student, closes #1196).** `MemoryService.search_by_tag` never asked storage for AND matching, so results labelled ALL were OR results. Default ANY matching, its creation-time ordering, tag normalization and empty queries are unchanged.
- **Compact search applies tags before the limit (#1189, DivyamTalwar).** `search(query, limit=N, tags=[...])` fetched unfiltered neighbours and filtered afterwards, returning nothing when the nearest memory lacked the tag. Tags now reach `storage.retrieve` first.
- **Response limiting counts tag text (#1190, DivyamTalwar).** `truncate_memories()` budgeted content plus a fixed metadata allowance and ignored rendered tags — up to 100 tags at 100 characters each — so a bounded response could exceed `max_response_chars`. Tag length is part of the fit estimate now.
- **Storing a memory whose hash matches a tombstone works again on Cloudflare (#1136, be-student, closes #1079).** The D1 insert failed on a uniqueness error against the soft-deleted row. It now removes that one tombstone first, letting the foreign-key cascade drop its tag links, and aborts if the cleanup fails. Active rows and unrelated tombstones are untouched.
- **`last_accessed` is written to its column, not only to metadata JSON (#1240, filhocf, closes #1239).** The column stayed NULL, so `COALESCE(last_accessed, created_at)` measured age rather than disuse and retention policy read the wrong signal. The batch update writes the column, and `scripts/backfill_last_accessed_column.py` repairs existing rows idempotently.
- **Time ranges and date-bounded deletes agree on the host-local day (#1157, refs #1122).** A bare calendar date meant host-local in the parser and UTC in the filter and delete paths, so recall and delete for "yesterday" hit different rows inside one process — in Asia/Tokyo, 1788447600 against 1788480000. The UTC pins are now host-local; naive datetimes stay UTC. Supersedes #1141, which resolved the same split the other way.
- **Health reports degraded when memories are missing embeddings (#1237, massimiliano1991, addresses #1225).** `_apply_embedding_integrity` downgraded only on orphaned embeddings and rowid collisions, so a store with `missing_embeddings > 0` still reported healthy. It now downgrades on that count and points at the repair script.
- **ONNX embeddings recover from a CoreML inference failure (#1206, 2160039878-cyber, closes #1105).** Listing a CPU provider after CoreML does not rescue a CoreML node that fails at inference time. The model is now rebuilt on `CPUExecutionProvider`, the batch retried once, and the CPU session kept for the rest of the process.
- **The hash-fallback warning fires once per process, as its comment promised (#1163, dchaudhari7177, closes #1156).** Both guards read the per-instance flag while the module-level `_HASH_FALLBACK_WARNED` was written and never read. No behaviour change today, with one storage instance per process.

#### CLI and lifecycle

- **`memory stop` no longer kills a process that merely holds the port (#1219, VijaySreekar, closes #1211).** With no PID file it terminated whatever was listening. It now matches the listener's command line against the uvicorn launcher, and otherwise reports the PID and command and exits non-zero. `--force` overrides deliberately.
- **`memory stop --port` refuses a PID-file process serving a different port (#1224, mikemikimike).** The PID file records the port it was launched with, so a stop request for one port cannot terminate a server answering on another; legacy PID files without the port fall back to the command-line check.
- **`launch` applies the same ownership check as `stop` (#1244).** The port-clearing branch in `_check_already_running()` called `_kill_process()` directly, which the launch refactor (#1184) reintroduced while extracting the helper. Both paths route through `_stop_process_on_port()` now, and `_run_background()` records the port it launched with, which its tests had asserted since #1224 without the call site passing it.
- **`memory launch` matches the supervised HTTP launcher (#1199, be-student, closes #1116).** HTTPS launches without explicit certificate paths reuse the packaged self-signed certificate generator, including configured additional IP and hostname SANs, and a generation failure stops both launch paths instead of letting the legacy script downgrade an HTTPS configuration to HTTP. `scripts/server/run_http_server.py` is now a shim, and the documented launchd template runs `memory launch --foreground`; the service guide explains that a `KeepAlive` agent must be unloaded before `memory stop` can remain stopped.
- **JSON PID metadata is parsed before the legacy integer fallback (#1213, TonMtt, closes #1210).** `_read_pid()` evaluated `int(content)` eagerly on the structured file `_write_pid()` writes, so a live managed process read as `None` and a second `memory launch` replaced it as stale. Legacy integer PID files still work.
- **`launch()` is back inside the complexity budget (#1184, zsxh1990, closes #1115).** Cyclomatic complexity 26 against a budget of 20, split into `_check_already_running`, `_run_foreground`, `_spawn_child`, `_poll_until_ready` and `_report_launch_failure`.

#### Web, API and MCP tools

- **The dashboard and API support a stripped reverse-proxy path prefix (#1198, be-student, closes #1176).** `MCP_HTTP_ROOT_PATH` now configures the ASGI root path, OpenAPI server URL, auto-detected OAuth issuer, mounted static files and the browser-side REST and SSE links, and rejects values with a query, fragment, backslash, control character, empty segment or traversal. A deployment exposed at `/memory/` serves the dashboard, docs, static assets, OAuth form and API through the same prefix while the proxy forwards stripped paths internally.
- **REST searches run the retrieval plugins (#1177, ikorfale, closes #1151).** All four REST search endpoints bypassed `on_retrieve`, so plugin reranking and augmentation applied to MCP retrieval but not to the dashboard or the HTTP API. They now pass through `MemoryService.apply_retrieve_plugins`, with the REST response shape preserved.
- **`memory_search` fires the retrieval hook (#1142, be-student, closes #1109).** It called storage directly, so plugins could not touch unified-search results. Legacy retrieval and unified search both route through a shared `MemoryService.apply_retrieve_plugins` boundary, after fallback and entity filtering.
- **`memory_explore` entities are scoped to the query (#1144, be-student, closes #1104).** Global fallback entities were attached regardless of what was asked; entities now come from the highest-relevance retrieved chunks, and the fallback stays empty unless it genuinely matches a query chunk.
- **The chunk that selected an entity stays in that entity's chunks (#1164, dchaudhari7177, closes #1152).** `_build_knowledge_map` re-queried `find_memories_by_entity` with a limit of 20, oldest first, so an entity picked because of a recent chunk could come back with an empty `top_chunks` and summary. The per-chunk entity map is reused and unioned in; the capped query still serves lower-ranked links.
- **The sync storage guard escapes its own `except` (#1187, DivyamTalwar).** `get_storage()` raised `RuntimeError` for "there is a running loop" inside the `try` whose `except RuntimeError` means "there is no running loop", so the guard was swallowed and async callers got "This event loop is already running" plus an un-awaited-coroutine warning instead of the documented "use get_storage_async()".
- **Fullscreen 3D graph legend is readable (#1192, zsxh1990, closes #1110).** Opacity 0.72 with no explicit text colour over a dark scene; now 0.92 with white text, more padding and blur, and `l` toggles the legend.

#### Quality, harvest and search parsing

- **Quality evaluator initialization runs off the event loop (#1178, massimiliano1991, closes #1123).** Both async entry points called the synchronous `_ensure_initialized()`, so a minutes-long `torch.onnx.export` blocked request handling and made `AsyncQualityScorer.stop()`'s five-second `wait_for` unschedulable. A lock-guarded, double-checked `_ensure_initialized_async()` uses `asyncio.to_thread`.
- **The legacy ONNX exporter is pinned where torch supports dynamo (#1202, massimiliano1991, closes #1101).** torch 2.9 flipped `dynamo` to `True` by default and the DeBERTa export failed. `dynamo=False` is passed only when `inspect.signature` shows the parameter, since the `ml` extra still allows torch 2.0.
- **The quality gate falls back to a usable model (#1186, DivyamTalwar, closes #1170).** One HTTP 507 from the first advertised model made the gate skip complexity and security even with another model ready. A `--resolve-model` probe pins the first model that completes a readiness request and reuses it. An explicitly set `MCP_QUALITY_LLM_MODEL` stays strict: skip, never substitute.
- **Harvest classification uses the batch API it already had (#1185, zsxh1990, closes #1108).** The harvester called `rewrite_sync()` once per candidate, N sequential LLM calls per session, while `rewrite_batch_sync()` existed. The classifier's hardcoded 10-second timeout became a named 20-second constant.
- **"last spring" no longer points at a future range (#1188, DivyamTalwar).** The current-season condition mixed chained booleans with conditional expressions and, depending on the month, treated a finished season as current or picked an upcoming one. It now selects the most recent fully-ended season, in fewer lines than before.

#### Scripts and maintenance

- **Maintenance and Cloudflare scripts no longer write on a `--help` smoke test (#1232, VijaySreekar, closes #1226).** The Cloudflare integration test and the ONNX embedding repair now parse arguments before loading storage code, print the backend and database target, and require confirmation unless `--yes` is passed. The SQLite-only repair refuses Cloudflare and other non-local backends; Cloudflare resource setup has the same target and confirmation guard, plus a bootstrap helper for deliberate setup runs.
- **Scripts import the installed package, not the `src.` shadow copy (#1238, closes #1172).** Twelve scripts imported through `src.`, which loads a second copy of every module and, since `conftest.py` sets `sys.modules['src'] = None`, fails outright under pytest. They use `sys.path` plus `mcp_memory_service` now. `scripts/maintenance/repair_missing_embeddings_onnx.py` regained the prefix when #1232 merged on an older base; it is corrected here, and `tests/test_script_imports.py` guards both forms.

### Internal

No user-visible effect; recorded because they change how the repository is maintained.

- **CI runs the whole suite, and a src/ change has to come with a test that is red without it (#1175, closes #1145).** `tests/consolidation` and `tests/integration` were skipped in both test jobs as "heavy"; they take 1.4s and 50s, and 489 tests never ran on a pull request. Two consolidation PRs arrived with no test at all and a green board. Both directories are in now (only `test_cli_interfaces.py` stays out, it shells to `uv run`), and a new `tests-prove-fix` job runs a PR's added or changed tests against the base branch's `src/` and fails when they pass there too, which is what a mock that mirrors the bug looks like. `scripts/ci/check_tests_prove_fix.sh` reuses the cleanup-only rule from #1147 so a pure removal still needs no test; maintainers exempt a PR with the `skip-prove-fix` label. Two tests needed fixing to run on CI at all: `test_all_api_routes_registered` read FastAPI internals that starlette 1.x changed, and the DBSCAN eps tests import scikit-learn, which only the ml-extras job has. CONTRIBUTING.md and the PR template now say to drive the real storage rather than "mock external dependencies".
- **The shell gates that were documented but wired into no workflow now run (#1162, closes #1121, #1153).** A `shell-tests` job runs every `tests/ci/*.sh` plus `check_dead_refs.sh`. The one case that was red: `worktree_guard.sh` stamped to the second, so two `prepare` calls within the same second collided; the suffix increments until both branch and path are free.
- **The quality gate scores the diff, not the file (#1135, closes #1118).** Complexity was scored per file, so `storage/hybrid.py` with four over-budget functions and `storage/base.py` with two were unpassable for any change. Check 4 grepped its own model output for "breaking" and matched "No breaking changes found." And the findings that set `exit 1` were printed under "WARNINGS (non-blocking)". Findings are scoped to diff-touched functions by AST resolution, and kept when a function name cannot be parsed.
- **The gate stopped demanding tests for dead-code removal (#1147).** Check 3 flagged any Python change touching no test file, which made every CodeQL cleanup unpassable. An added line counts as cleanup when it is an import or a trimmed form of a line removed in the same hunk, and the FAIL headline names the failing checks instead of guessing.
- **pyscn metrics are read from JSON (#1140, be-student, closes #1127).** Both pyscn workflows scraped the HTML report with grep and sed, and reported false zero scores against current releases. They use `--json --no-open` and one validated `summary` contract, and a malformed metric or a failed analyzer now fails loudly.
- **Release artifacts are verified by content (#1137).** The verification lived as prose whose own snippet used `curl -w '%{http_code}'`, the status-code check these rules forbid. `scripts/release/verify_artifacts.sh` runs nine checks: both PyPI distributions by `.info.version`, and four Docker tags with `X.Y`, `X.Y-slim` and `latest` compared by digest against the exact version tag — the v11.11.0 failure mode.
- **The log-injection backlog is clear in the three modules it had blocked (#1143, closes #1119).** Gate check 6.5 scans whole files, so 163 pre-existing unsanitized f-string logger calls in `storage/cloudflare.py`, `storage/hybrid.py` and `config/storage.py` made them unpatchable for anyone. 121 arguments are wrapped in `_sanitize_log_value`, the rest converted to lazy `%` formatting, and cloudflare.py's byte-identical private copy of the helper now imports from `compat`. Message text is unchanged.
- **`web/app.py` joined the guarded modules (#1195, zsxh1990, refs #1146).** 29 f-string logger calls converted to lazy formatting with user-facing values sanitized, and the module added to `GUARDED_MODULES` as a ratchet.
- **The safe CodeQL note backlog is cleared (#1158, #1159, #1223).** 18 unused imports and locals across 13 modules, the unreachable six-statement block left after an unconditional `return` in `handle_mistake_note_delete`, the `timezone` import #1157 left behind, and the redundant `sqlite_vec` try/except in `mixins/migrations.py` — the availability contract lives in `mixins/base.py`. The re-export facades and optional-dependency guards are deliberately untouched, and alert 500 stays open as a false positive.
- **Test imports no longer create a second copy of the package (#1165, zsxh1990, closes #1120).** 100 `from src.mcp_memory_service` imports across 19 test files; `conftest.py` already puts `src/` on `sys.path` and now blocks the `src` alias outright.
- **Milvus tests follow the shared embedding cache (#1220, danielle060821, closes #1208) and pin backslash tags (#1179, 7487, closes #1107).** Two cache tests still referenced symbols on `storage.milvus` after the cache moved to `storage.shared`; and a tag ending in a backslash now round-trips through real Milvus Lite `search_by_tag`, where only string-level unit tests existed.
- **A harvest regression test that was missing (#1089, timkjr).** The meta-discussion filter's escape hatch is convention-only, and nothing pinned that. Two tests now do. Behaviour is unchanged: the widening originally proposed in Codeberg PR #322 was reverted before the merge.
- **Dependabot no longer widens load-bearing version bounds (#1130).** A grouped bump rewrites the constraint in `pyproject.toml` rather than respecting it, and #1086 used that to lift `mcp` to `<3.0.0` and `pymilvus` to `<4.0.0`. mcp 2.x removes `mcp.shared.session`, which broke test collection outright; pymilvus 3.x has no CI coverage here at all (#1112), so it would have gone in silent. Major updates for both are now ignored. The `github-actions` ecosystem gained a group as well, because `codeql-action`'s `init` and `analyze` steps must move in the same commit — split across #1080 and #1081 they deadlocked, with analyze refusing to run against a config written by a different version. Both are now on v4.37.9 (#1129).
- **CI skips the suite for NOTICE and workflow-directory markdown (#1222).** `paths-ignore` covered LICENSE but not NOTICE, and `*.md` matches only the repository root, so the one-line NOTICE change in #1221 ran the full suite plus ML extras.
- **NOTICE credits PyMilvus instead of ChromaDB (#1221).** ChromaDB stopped being a backend in v7.x and is in neither `pyproject.toml` nor `uv.lock`; PyMilvus (Apache 2.0) is a real optional dependency through the `milvus` extra. Attribution only.
- **Dependency bumps.** js-yaml 4.3.1 to 4.3.2 in both test directories (#1212); pypdf, sse-starlette, ruff and tokenizers in the uv group (#1200); fifteen more uv-group updates (#1132); and actions/checkout 6.0.2 to 7.0.1 (#1131).
- **Documentation.** The Codeberg issue and PR map resolving all 109 issues and 231 PRs against the archive (#1126); the deployment diagram redrawn for the GitHub topology, where every claim had been inverted on 2026-09-05 (#1133); skill routing in CLAUDE.md rewritten against the skills that actually exist, plus the `verify_artifacts.sh` step #1137 left out of the release checklist (#1138); the partial-release failure mode from v11.11.0 recorded in the version-management directive (#1092); the D1 foreign-key comment in the tombstone purge corrected, since it contradicted the cleanup #1136 had just added (#1139); and roadmap links pointed back at GitHub (#1073, FBISiri). #1134 also extracted `_safe_recommendation_payload()` from `get_recommendations`, dropping inherited complexity 10 to 5 so `web/api/consolidation.py` stopped blocking the quality gate.

## [11.11.0] - 2026-09-05

MINOR release. Closes three critical advisories reported by alivirgo, and moves development back to GitHub.

The three advisories share a shape worth naming: in each case the guard existed and was simply not reachable from where it was needed. `local_only_tools()` was applied by one transport out of three. The SSE auth check was a closure inside another transport's function. The `client_credentials` hardening from GHSA-5p27-64mv-pr73 checked how a client authenticates but not how it came to exist. Each fix moves the guard to where every caller passes, rather than adding a second copy.

### Security

- **`memory_harvest` and `memory_ingest` were reachable over remote transports** (GHSA-7crr-2r7w-cpfm). Both take a caller-controlled filesystem path. The `local_only_tools()` filter ran only in the FastAPI JSON-RPC shim, so Streamable HTTP and SSE served them to remote callers. The filter now lives in `MemoryServer.list_tools()` and `call_tool()`, which every transport goes through. `call_tool()` refuses before the handler resolves, since hiding a tool from `tools/list` does nothing about a caller that names it directly.
- **The SSE transport had no authentication at all** (GHSA-2hh8-qjxc-43x3). `/sse` and `/messages/` both reach the full MCP tool surface and neither was gated. The check now lives at module level and both transports call it.
- **Open Dynamic Client Registration handed out read-write tokens** (GHSA-6mvm-q4j3-27qg). With `MCP_DCR_REGISTRATION_KEY` unset, a caller could register itself as a confidential client, exchange its own credentials, and hold a `read write` token the owner never granted.

### Behaviour changes

Both are deliberate, and both fail loudly rather than degrading quietly.

- **`client_credentials` is refused while Dynamic Client Registration is open.** If you use that grant, set `MCP_DCR_REGISTRATION_KEY` and register with it. `authorization_code` with PKCE is unaffected, which is the flow Claude.ai Remote MCP uses.
- **An MCP transport refuses to start on a non-loopback bind with no authentication configured.** Set `MCP_API_KEY`, enable OAuth with `MCP_OAUTH_ENABLED=true`, or bind to `127.0.0.1`. This covers Streamable HTTP as well as SSE: its `/mcp` gate is conditional on `OAUTH_ENABLED or API_KEY`, so with neither set it was equally open.

### Infrastructure

- **Development moved back to GitHub.** Issues, pull requests, CI, releases and the wiki are at github.com/doobidoo/mcp-memory-service. The four Forgejo workflows were ported to GitHub Actions and `.forgejo/` removed. Codeberg remains readable as an archive so existing links resolve.
- Issue and PR numbers below #341 in entries from June to September 2026 are Codeberg numbers. See the note at the top of this file.
- `claude-hooks` plugin manifest bumped to 1.0.5: its marketplace homepage pointed at the old forge.


## [11.10.0] - 2026-08-28

Special thanks to timkjr for two of the fixes below (#321, #323) and to alivirgo for porting a Stop-hook fix over from the GitHub mirror (#330), which cannot take pull requests directly.

MINOR release. Consolidation gets two correctness fixes this cycle, and one of them changes behavior under an existing config rather than just fixing a bug: `MCP_CLUSTERING_ALGORITHM=dbscan` without scikit-learn installed now raises `ConsolidationError` at consolidation time instead of silently falling back to `simple` clustering (#329) — see the Upgrade note below. The other closes the gap between what the five `memory_consolidate` time horizons document and what they actually did (#325). Three hook fixes round out the release: two from external contributor timkjr on hardcoded harvest timeouts and a settings-merge bug that could wipe a user's own hooks (#321, #323), and one authored by alivirgo porting a Stop-hook transcript-pairing fix from the GitHub mirror, which takes no PRs of its own (#330).

**Upgrade note:** if you have `MCP_CLUSTERING_ALGORITHM` set explicitly to `dbscan` or `hierarchical` and do not have scikit-learn installed, consolidation will now fail loudly with `ConsolidationError` instead of silently running `simple` clustering. Fix with `pip install 'mcp-memory-service[clustering]'`, or set `MCP_CLUSTERING_ALGORITHM=auto` to let the engine pick what's actually available.

### Fixed

- **fix(consolidation): make every time horizon mean the window it documents (#325, closes #324).** The `memory_consolidate` tool description promises one window per horizon — 24 hours / 7 days / 30 days / 90 days / 365 days — and four of the five did something else: daily reached 2 days instead of 1, weekly and monthly applied no age filter at all and scanned the entire store, and quarterly/yearly kept only memories OLDER than their window, which is inverted. All five now filter to the window they document. The dead `delta` config field and `filter_memories_by_age` were removed, and the batch cap moved into `_take_oldest_batch` so it applies inside the window instead of across the whole store. Known follow-up, not fixed here: no horizon reaches past 365 days any more, so controlled forgetting can't see anything older than a year (#327).
- **fix(consolidation): make the configured clustering algorithm the one that runs (#329, closes #326).** `MCP_CLUSTERING_ALGORITHM` defaults to `dbscan`, but scikit-learn — which `SemanticClusteringEngine` imports `DBSCAN` and `AgglomerativeClustering` from — was declared in no extra anywhere, so the default was unsatisfiable and clustering silently ran the `simple` fallback behind a single WARNING log line. Adds a `[clustering]` extra (also folded into `[ml]`), changes the default to `auto`, and naming `dbscan`/`hierarchical` explicitly without scikit-learn installed now raises `ConsolidationError` with an install hint instead of degrading silently. The clustering health check now reports the algorithm actually in use rather than a hardcoded string; the other five engine health checks are still hardcoded literals, tracked separately as #328.
- **fix(harvest): stop hardcoded 30s/60s wrapper timeouts overriding `HARVEST_LLM_TIMEOUT` (#321, timkjr).** `rewrite_sync()` and `rewrite_batch_sync()` wrapped the async LLM call in a `ThreadPoolExecutor` and capped `future.result()` at a hardcoded 30s/60s, completely independent of `HARVEST_LLM_TIMEOUT`, which only controlled the inner httpx client's own timeout. Raising the env var did nothing for either wrapper — a real LLM call slower than the hardcoded cap silently returned `None`, indistinguishable from a legitimate SKIP verdict. Both wrappers now derive their timeout from the configured budget, with a margin so the outer wrapper never fires before the inner client's own timeout would, and the wrapper timeout scales with provider-chain length.
- **fix(hooks): settings.json merge in `configure_claude_settings` (#323, timkjr).** Two bugs in how a plugin reinstall handled an existing `~/.claude/settings.json`: declining the permission-request hook deleted the entire `PreToolUse` key instead of just that hook's own group, wiping out any other `PreToolUse` hook a user had registered themselves (live on every unattended install, since the opt-out prompt defaults to declined when stdin isn't a TTY); and the merge check for whether to append new groups compared the combined set of an entire batch rather than each group individually, so one new group in a batch caused every group in it to be re-appended, duplicating ones already present. Both are now scoped to the individual group.
- **fix(hooks): pair the last assistant turn with the prompt that preceded it (#330, authored by alivirgo, reported by AndreLiotta).** Ports a fix opened against the GitHub mirror, which cannot take merges directly. `parseTranscript` in the auto-capture Stop hook walked the transcript backwards twice, independently, to find the last user prompt and the last assistant answer — so the hook could pair the user's *next* prompt with the *previous* answer. Tool_result-only user envelopes are now also skipped during the scan.

### Changed

- **claude-hooks: bump plugin manifest to 1.0.4.** Two of the fixes above (#323, #330) touch `claude-hooks/`, and the Claude Code Marketplace caches the plugin by this version, so a hook fix shipped without a manifest bump never reaches an already-installed user.

## [11.9.0] - 2026-08-27

MINOR release. The headline is a dependency bump that closes two high-severity transformers advisories with no fix anywhere in the 4.x line (#305) — the reason to upgrade if you install the `[ml]` or `[nli]` extras. Verifying it needed a CI job that actually installs those extras (#303), and that job promptly earned its keep: it turned up a real quality-system bug where a *disabled* quality system still built and exported a full ONNX model on its first call, found when it blew pytest's 120s timeout in CI (#316). Everything else this cycle is dependency and test-hygiene follow-through from those two changes, a docs fix, and finally wiring in a dead-reference check that had existed since #702 without ever running once (#314).

### Security

- **deps: move to transformers 5.x, closing two high-severity advisories (#305).** GHSA-29pf-2h5f-8g72 (RCE via `_attn_implementation_internal` in a crafted `config.json`, fixed in 5.3.0) and GHSA-fgcw-684q-jj6r (`trust_remote_code=False` overridden by a nested config on the LightGlue load path, fixed in 5.5.0) — neither advisory has a 4.x patch. `[ml]` and `[nli]` now both declare `transformers>=5.5.0,<6.0.0`; before this the `[ml]` extra capped at `<5.0.0` while `[nli]` carried a bare `>=4.30.0`, so an `[nli]`-only install was already resolving 5.x. Verified against the same selection the new ml-extras job (#303) runs, on both transformers 4.57.6 and 5.15.1: 2347 passed, 63 skipped, 8 deselected, 13 xfailed, 2 xpassed — identical on both. The lock moves `huggingface-hub` 0.36.0 to 1.28.0 and `safetensors` 0.4.5 to 0.8.0; torch does not move.

### Fixed

- **fix(quality): stop a disabled quality system from loading the ONNX ranker (#316, closes #315).** `evaluate_quality()` and `evaluate_quality_batch()` return a neutral 0.5 when the quality system is off, but both called `_ensure_initialized()` before checking `config.enabled`, so `MCP_MEMORY_QUALITY_ENABLED=false` still paid for a full `torch.onnx.export` of DeBERTa on the first call. Surfaced as CI noise on an unrelated docs PR (#314), which failed twice on identical content with exactly one test timing out — the twelve green runs before it were the same code getting lucky on timing, since the export path only became reachable in CI once #310 added onnxscript. Three regression tests in `tests/quality/test_disabled_skips_model_load.py` assert the loader is never invoked while the system is disabled.
- **fix(quality): let huggingface_hub resolve its own cache (#307, closes #304).** `onnx_ranker.py` built the model cache path by hand and took `snapshots[0]` from a glob with no ordering or completeness guarantee, so it ignored `HF_HOME`/`HF_HUB_CACHE` (which this project sets itself in `offline_mode.py`) and could pick an empty snapshot left behind by an interrupted download. Addressing models by repository id through `huggingface_hub` fixes both; `get_onnx_ranker_model` now resolves through the same `onnx_model_dir()` helper `ONNXRankerModel` already used instead of checking `Path.home()` directly.
- **fix(deps): correct the setuptools bound that keeps milvus-lite importable (#300).** The `[milvus]` extra's `setuptools<83; python_version >= '3.13'` bound was wrong on both counts: `pkg_resources` was removed in setuptools 82.0.0, not 81 as the comment claimed, and Python 3.12 already ships without setuptools in a fresh venv, so the marker left that case uncovered entirely. One unconditional `setuptools<82` covers both; `uv.lock` moves 82.0.1 down to 81.0.0.
- **deps: put onnxscript in the `[ml]` extra (#310).** `torch.onnx.export` routes through the dynamo exporter, which imports `onnxscript`. It was declared only in `tools/docker/Dockerfile.quality-cpu`, so a plain `pip install mcp-memory-service[ml]` could never perform the export itself and failed with `ModuleNotFoundError: No module named 'onnxscript'` partway through loading the DeBERTa ranker.

### Changed

- **ci: run the suite once with the `ml` and `nli` extras installed (#303).** `transformers` and `sentence-transformers` had never been imported in CI, so the quality ranker, the SentenceTransformer embedding path, and anything branching on a real embedding model being present rather than the hash fallback were uncovered by a green build. The job found three pre-existing failures on its first run (next entry) and is what made the transformers 5.x move above verifiable at all.
- **test(storage): stop the 1024-dim migration tests from passing by accident.** Three fixtures ran with the default `strict_dimension_check=True` and only worked because CI had no embedding model installed; with the ml extras added, a real 384-dim `all-MiniLM-L6-v2` load trips the dimension guard these tests were never meant to exercise. Set to `strict_dimension_check=False`, which is what they actually cover.
- **test(quality): make the two ONNX tests test what they claim (#309, closes #306).** One test's tokenizer call passed a query/document pair as a single tuple where the API expects two separate arguments. The other's fallback-path mock patched `onnx_ranker.get_onnx_ranker_model` through the `src.` import prefix, which resolves to a different module object than the one `ai_evaluator` actually imports, so the patch never reached the code under test. Also drops six long-`xfail`ed tests in `test_lightweight_onnx.py` that mocked an internal code path removed since #307.
- **test(quality): stop the async-scorer test from exporting a real ONNX model (#319).** `test_async_background_scoring` used the default evaluator, so with onnxscript installed the worker's first queued item triggered a synchronous, multi-minute `torch.onnx.export` inside an async worker — blocking the event loop badly enough that even `stop()`'s own 5s `wait_for` could not fire, which showed up as another 120s CI timeout. Switched to a disabled evaluator, which since #316 returns a neutral score without loading anything; every assertion in the test is unchanged.
- **docs: correct the venv Python version and note the missing dev tooling (#302).** CLAUDE.md said 3.11 in both places it mentions the venv; it's 3.12. Also documents that a `uv`-created `.venv` carries runtime dependencies only, with no `pip` and no `pytest` — the repair command is now in the same section as the trap.
- **docs: point contributors at Codeberg, keep security reports on GitHub (#311, reported by FBISiri).** CONTRIBUTING.md never mentioned Codeberg once, so a visitor landing on the read-only GitHub mirror had no way to learn where development actually happens; it now opens with that, and a new `.github/PULL_REQUEST_TEMPLATE.md` says the same in the one place a would-be contributor can't miss it. SECURITY.md's supported-version table still claimed 8.x and 7.x and now reads 11.x only, and both files explain why security reports stay on the GitHub mirror instead of moving to Codeberg too — Forgejo has no confidential-issue or security-advisory feature, so a Codeberg issue is always public.
- **fix: run the dead-ref check that was never wired up (#314, closes #313).** `scripts/ci/check_dead_refs.sh` has existed since #702 and was extended twice since, but nothing ever ran it — no Forgejo workflow, no git hook, not `pre_pr_check.sh` — despite CLAUDE.md telling contributors it catches dead refs in CI. It is now check 6.8 of the pre-PR gate, scoped to `docs/` and `README.md`. Wiring it into CI itself is tracked separately as #312.

## [11.8.5] - 2026-08-25

PATCH release. The two Docker fixes are the reason to upgrade if you run the published images — both were reproduced against `doobidoo/mcp-memory-service:slim` and `:latest` as published, not just against a local build. A timezone-boundary bug in timeframe deletion, from external contributor timkjr, rides along.

### Fixed

- **fix(docker): move the remaining images off Python 3.10 (#295).** The `:slim` image is the multi-arch one and was the only image left on an interpreter EOL in October 2026 while the standard image, CI, and local development had all moved to 3.12. Past that EOL, onnxruntime stopped publishing cp310 wheels after 1.23.2, so `:slim` was resolving six minor versions behind the 1.29.0 that everything else runs — on the embedding runtime, that is the whole point of the image. Verified by building for both `linux/amd64` and `linux/arm64` exactly as `release.yml` does: both come up on Python 3.12.14 with onnxruntime 1.29.0, tokenizers 0.23.1, and sqlite-vec v0.1.9; the arm64 image is 636MB against 656MB before; an HTTP container serves `{"status":"healthy"}`, and a store followed by a semantic search returns the memory it just wrote. `Dockerfile.glama` and three deprecated compose files moved to the same interpreter in the same change.
- **fix(docker): make the images start without a path override (#297).** Every published image set `MCP_MEMORY_SQLITE_PATH` to `/app/sqlite_db`, which is the volume mount point and therefore always a directory — a bare `docker run` exited on startup with "unable to open database file". Reproduced against `doobidoo/mcp-memory-service:slim` and `:latest` as published. The compose files papered over it with a real file path, including one of the documented `docker run` recipes, so the bug only showed up for anyone running the image the way the README's plain `docker run` example shows it. The default is now `/app/sqlite_db/memory.db`, and a directory is rejected before the connect attempt with a message that names both the problem and the fix, which is what anyone still carrying the old value in their own config will see on upgrade. The docs recipes that mounted `/app/sqlite_data` while the images declared `/app/sqlite_db` are corrected too — following them as written never persisted anything. Closes #296.
- **fix(storage): use UTC midnight for timeframe-delete date boundaries (#237, thanks timkjr).** `delete_by_timeframe` and `delete_before_date` built their SQL date-range boundaries with `datetime.combine(date, time()).timestamp()`, which interprets a naive datetime as host-local time, while `created_at` is stored as a UTC epoch everywhere else in the codebase. On any host away from UTC this silently missed memories near day boundaries. Fixed across the sqlite-vec mixin, Cloudflare, and Milvus, plus the `delete_memories` time-only path in `storage/base.py`. Verified with `base.py` reverted and the contributor's regression test in place: it fails with `deleted_count` 1 instead of 2, the memory sitting in the nine-hour gap survives.
- **test(tz): give the timezone back after a test borrows it (#298).** Follow-up to #237. The regression test set `TZ=Asia/Tokyo` and undid it with a `tzset()` call in a `finally` block, which runs before `monkeypatch` restores the environment variable, so the C library kept JST for every test that ran afterward in the same worker. Restoring in the right order now lives in a reusable `local_timezone` fixture.

## [11.8.4] - 2026-08-25

PATCH release. The headline fix stops a hybrid deployment from burning through Cloudflare's D1 free-tier read allowance; three smaller correctness fixes ride along.

### Fixed

- **fix(hybrid): stop the sync loop from scanning D1 on every cycle (#289).** Cloudflare mailed that this account regularly exceeds the D1 free-tier daily limits it starts enforcing on 1 September 2026 (5 million rows read, 100,000 rows written), and it did: the background sync called `get_stats()` twice per cycle, once as the health check and again immediately after inside the capacity check, and that statement scanned the memories table four times over. At the default 300s interval that came to roughly 19 million rows read per day against the 5 million allowance — the budget was gone after about six hours of uptime. Writes were never the problem, 64 new memories in seven days. Measured against the live database via the D1 REST API's `meta.rows_read` (17,658 rows, 9,985 of them tombstones): `SELECT 1` reads zero, the old `get_stats()` read 33,669, the new one reads 25,994, and both return identical values for all seven fields. Four changes carry the fix: a `health_probe()` that is `SELECT 1` and reads nothing, with a base-class default and a `getattr` fallback so other backends are untouched; capacity monitoring moved off the sync cadence onto its own interval, `MCP_HYBRID_CAPACITY_CHECK_INTERVAL` (default 3600s); `get_stats()` rewritten to conditional aggregates so it counts in one pass instead of one subquery per figure; and `CloudflareStorage.purge_deleted()`, because the existing tombstone purge only ever touched the primary, so D1 kept every tombstone forever and scanned them on every stats call — they had reached 57% of the table. Together the sync loop drops from roughly 19M to well under 1M rows read per day. Two things worth knowing before upgrading a hybrid deployment: the first run after this ships hard-deletes D1 tombstones already past the 30-day retention window (Vectorize entries and R2 objects were already gone at soft-delete time, so this only reclaims D1 rows, and the one-off write stays well inside the daily budget), and the new interval is documented in `.env.example`.
- **fix(health): report the embedding model actually in use (#290).** With an external embedding endpoint configured, `memory_health` and `/api/health/detailed` kept reporting `all-MiniLM-L6-v2` while a differently-sized model was doing the work — the external initialisation path set the embedding function and its dimension but never the name, so the attribute kept the constructor default. Closes #254.
- **fix(sqlite_vec): stop reporting memories plus embedding rows as a memory count (#290).** The hash-fallback refusal message summed the memories and memory_embeddings tables and presented that sum as a memory count, roughly double the true figure — exactly the kind of number that ends up quoted in an incident writeup. The two counts are now reported separately. Closes #228.
- **fix(stdio): keep startup diagnostics off the JSON-RPC channel (#287).** With LM Studio detected, the server wrote human-readable diagnostics to stdout, which on a stdio MCP server is the protocol channel itself — a strict client sees a corrupt stream before the handshake completes. The existing guard had the diagnosis right and the remedy backwards: LM Studio speaks stdio too, so restricting the output to that client protected the one client that was fine while still breaking it. Moved to stderr instead of deleted, so the warnings still reach the user. Closes #275.
- **fix(cli): give get_storage a hybrid branch (#287).** `memory status --storage-backend hybrid` raised `ValueError: Unsupported storage backend: hybrid` outright — hybrid was offered on the command line and documented as the accepted name, but the function never branched on it. Closes #233.

## [11.8.3] - 2026-08-24

PATCH release, security and correctness. Three things here are worth upgrading for, and all three share a shape: something was wrong in a way that looked fine. The MCP Python SDK shipped an advisory that is genuinely reachable in this project — HTTP transports served session requests without verifying the authenticated principal, and both affected transports are wired up here. `memory launch` never passed its TLS settings to uvicorn, so a deployment configured for HTTPS came back up on plain HTTP after every restart, with `memory info` reporting `http://` in agreement. And the dashboard's SSE connection put the API key in the query string, which uvicorn's access log then wrote to disk in cleartext, where TLS could not help it.

### Security

- **fix(deps): move the MCP SDK past its transport advisories (#277).** `mcp` 1.27.1 to 1.29.0. Three advisories applied; only one is reachable here. **CVE-2026-52869** — HTTP transports serve session requests without verifying the authenticated principal — matters, because `SseServerTransport` and `StreamableHTTPSessionManager` are both wired up in `utils/startup_orchestrator.py`. CVE-2026-52870 covers the experimental task handlers, which this project does not use, and CVE-2026-59950 is the WebSocket transport, which it does not ship at all; the bump clears both regardless. The full import surface was checked against 1.29.0 before the bump, since it crosses two minors. Also in the same change: `brace-expansion` to 5.0.9 in the two Node test harnesses, closing three DoS advisories that only ever affected the test tooling.
- **fix(cli): make `memory launch` honour the configured TLS settings (#279).** The uvicorn command line was a fixed list — host, port, log level — and never carried `--ssl-certfile`/`--ssl-keyfile`. uvicorn's CLI knows nothing about `MCP_HTTPS_ENABLED`, so the translation step simply did not exist, in either the background or the foreground path, while `scripts/server/run_http_server.py` did honour the same settings. Anyone running the CLI that the docs recommend was served plain HTTP no matter what their configuration said. `memory info` agreed, because `_is_https_enabled()` reads `os.environ` only — deliberately, since v11.7.0 — while the server's own config comes from `.env`; both halves were wrong in the same direction, so the state looked consistent. TLS that is requested but unusable is now a hard failure to start rather than a silent fallback, and the launched scheme is recorded in the PID file so later health checks probe what actually runs. Certificate auto-generation remains available only in `run_http_server.py`; see #281.
- **fix(web): keep the API key out of the HTTP access log (#285).** The dashboard authenticates its SSE connection through the query string because `EventSource` cannot send an `Authorization` header. uvicorn logs the full request line, so every SSE connection wrote the key in cleartext into `~/.local/share/mcp-memory/logs/server.log` — a file that outlives the session and is exactly what gets pasted into bug reports. TLS does not cover this: it protects the wire, not the file. Sensitive query parameter values are now redacted before the record is formatted. This is containment, not a cure — the key still travels in a URL, and the short-lived SSE ticket that would fix that properly is tracked in #282.
- **chore(logging): sanitize logged values across the consolidator, retrieve path and server_impl (#268, #270, #271).** User-provided values in f-string log calls now go through `_sanitize_log_value()`, which strips newline, carriage-return and escape characters and prevents log forging and ANSI injection. #271 covers the multi-line calls specifically: the pre-PR guard is line-based and could not see a `logger.info(` whose interpolation continued on the next line, so both the fix and the check had the same blind spot.

### Fixed

- **fix(compat): drop the LM Studio patch that had stopped applying, and add an alarm (#284).** One of the three patches wrapped `BaseSession._handle_notification`, a method the MCP SDK no longer has — and did not have at 1.27.1 either, so this predates the bump above. The `hasattr` guard meant it never raised and never logged; a third of the compatibility surface quietly went missing and stayed missing. Behaviour is unchanged, since the receive-loop patch covers the same failure, but the module now has tests asserting that at least one patch actually applies and that the removed target is still absent, so the next drift is noticed rather than rediscovered.
- **fix(graph): stop selecting graph nodes on edges the renderer cannot draw (#269).**
- **fix(quality): stop a comma-separated tag string becoming one entity per character (#267).** `metadata["tags"]` given as `"a,b,c"` rather than a list was iterated character by character during entity extraction.
- **fix(deps): pin `pymilvus` back below 3.0.0, and drop the dead triage script (#265).** A bulk dependency bump had widened the bound to `<4.0.0` by accident. 3.x has breaking API changes and no CI job exercises Milvus, so a break would have been silent.

### Changed

- **chore(pr): run the quality gate against a local model instead of skipping it (#276).** Without the Gemini CLI installed, `pre_pr_check.sh` was skipping its complexity and security checks and still reporting a pass. It now runs against a local endpoint, and four defects surfaced the moment the checks actually executed.
- **feat(maintenance): Codeberg triage digest, replacing the GitHub-only one (#272).** A maintenance script under `scripts/`, not part of the published package.
- **chore: gitignore the agent tooling other assistants drop in the checkout (#266).**
- **docs: credit the OAuth reporter by his full name (#273)** — Sergio Rodríguez Jové, who reported GHSA-5p27-64mv-pr73.
- **docs: record the tag-push rule, the artifact check, and what Pages actually does (#259).**

## [11.8.2] - 2026-08-23

PATCH release, security. GHSA-5p27-64mv-pr73, CVSS 3.1 9.1 (Critical): an unauthenticated caller could obtain a read+write bearer token and bypass the owner API key entirely. Affected only when `MCP_OAUTH_ENABLED=true` and Dynamic Client Registration is open (`MCP_DCR_REGISTRATION_KEY` unset, which is the default when OAuth is on) — `MCP_OAUTH_ENABLED` itself defaults to false, so a default install was never exposed. If you run OAuth with open DCR, upgrade now. The rest of this release is repository housekeeping left over from the GitHub-mirror reinstatement: dependency updates past their open advisories and a PyPI metadata fix.

### Security

- **fix(oauth): reject `client_credentials` from clients that never registered for it (GHSA-5p27-64mv-pr73, CVE requested).** Registering a public client via `/oauth/register` and replaying its returned credentials against `/oauth/token` with `grant_type=client_credentials` bypassed the owner API key entirely, handing an unauthenticated caller a read+write bearer token. Four defects lined up: `registration.py` issued a `client_secret` even to clients that registered with `token_endpoint_auth_method=none` (an RFC 7591 public client authenticates with PKCE, not a secret); `_handle_client_credentials_grant` never checked the client's registered `grant_types` (RFC 6749 section 4.4) or its auth method, so a public client could authenticate as if it were confidential; and `store_client()` hashed unconditionally, persisting an absent secret as the SHA-256 of the empty string — not exploitable, since the constant-time comparison rejects empty input before the hash is consulted, but indistinguishable from a real one in storage. The `authorization_code` grant was never affected: it already read the auth method off the stored client, and this fix copies that pattern. Affected v10.20.0 through v11.8.1. Operators who cannot upgrade immediately: set `MCP_DCR_REGISTRATION_KEY`, or `MCP_OAUTH_ENABLED=false`. Reported privately by Sergio Rodríguez Jové, with a working proof of concept.

### Changed

- **A public client's registration response no longer contains a `client_secret`.** This is the intended consequence of the fix above, and the one behaviour change to be aware of: register with `token_endpoint_auth_method=none` and the `client_secret` field is now absent rather than populated. That is what RFC 7591 prescribes — a public client authenticates with PKCE — and it is what the `authorization_code` flow already assumed. A client that was reading the secret out of its own registration response and using it was relying on the vulnerability.
- **chore(deps): move the locked Python and JS dependencies past their open advisories (#249).** `uv.lock`: aiohttp, cryptography, gitpython, joserfc, pydantic-settings, pyjwt, pypdf, python-multipart, starlette. `tests/bridge/package-lock.json` and `tests/integration/package-lock.json`: js-yaml.
- **chore: publish repository URLs on PyPI (#247).** `pyproject.toml` had no `[project.urls]` section at all, so the PyPI project page for the main distribution showed no Homepage, Repository, Documentation or Issues link. `pyproject-lite.toml` already carried one; both now note that they are kept in sync.
- **ci: restore CodeQL on the GitHub mirror (#252)** — the one workflow the mirror is allowed to carry, since Forgejo has no equivalent security-analysis job.
- **chore: point the mirror's issue template config at Codeberg (#251).**
- **docs: describe the GitHub mirror instead of a suspended account (#248).**

## [11.8.1] - 2026-08-22

PATCH release: eight fixes on top of v11.8.0, six of them from timkjr. Two are worth reading before you upgrade if you run this in production: OAuth issuer validation got stricter (#239) and the Docker image now actually starts HTTPS where it used to silently fall through to HTTP (#231).

### Fixed

- **fix(cli): make sqlite-vec CLI commands honor `MCP_EMBEDDING_MODEL`.** The CLI storage helper constructed `SqliteVecMemoryStorage` without the configured model, so commands such as `memory status` silently used the constructor default (`all-MiniLM-L6-v2`, 384 dimensions) even when the server correctly used a custom model. The CLI now passes `EMBEDDING_MODEL_NAME`, matching the server and storage factory paths.
- **`validate_imports.sh` resolves the venv Python instead of a bare `python3`, and fails loudly instead of silently falling back to the system interpreter** (#230, thanks timkjr). A bare `python3` can validate imports against whatever happens to be first on `PATH`, which is not necessarily this project's venv — a false pass in CI tells you nothing about whether the package actually imports in its own environment.
- **`_is_https_enabled()` accepts `on`/`enabled`** (#238, thanks timkjr), matching the truthy set `config.base.safe_get_bool_env` already accepts everywhere else. Before this, `MCP_HTTPS_ENABLED=on` was silently treated as false by the CLI while the rest of the config layer treated it as true.
- **Consolidation excludes association records from the candidate pool for meta-association inference** (#241, thanks timkjr). Without this, an association record could itself become the input to a later association-inference pass, and each run compounded on the last run's synthetic associations instead of just the real memories.
- **`health_check` reports the consolidator's real run counters** (#242, thanks timkjr). The statistics dict `health_check` read from was never populated, so it always reported empty statistics regardless of how many consolidation runs had actually happened.
- **Milvus filter expressions escape backslashes, not just double quotes** (#244, PR #245). Fifteen sites built expression strings with `value.replace('"', '\"')`, so a value ending in a backslash escaped the closing quote of its own literal and Milvus rejected the whole expression. Entity names come from memory content, so a Windows path or a regex fragment was enough to break graph queries. This also fixes tag search, where `_escape_like()` doubles backslashes for LIKE and the old escaping then handed a single one to the parser.

### Changed

- **Truthy env-var parsing for `MCP_HTTPS_ENABLED` is standardized across `config/transport.py`, `scripts/server/run_server.py`, `scripts/server/check_http_server.py`, and the repo-root `run_server.py`** (#231, thanks timkjr) — the last of those is what the Docker image actually executes. If you run the Docker image with `MCP_HTTPS_ENABLED=1`, `yes`, `on`, or `enabled`, it now starts HTTPS; before this fix, those values fell through to plain HTTP because the root `run_server.py` used a narrower truthy check than the rest of the config layer. If you were relying on that fallthrough, set `MCP_HTTPS_ENABLED=false` explicitly.
- **OAuth discovery endpoint URLs no longer contain double slashes** (#239, thanks timkjr). `OAUTH_ISSUER` is now rstripped and endpoints are built through a shared `join_url` helper, and the `iss` claim is validated exactly against the normalized issuer. If you set `MCP_OAUTH_ISSUER` with a trailing slash, tokens minted before this upgrade will fail validation until they expire (60 minutes by default) — reissue them, or drop the trailing slash from your existing tokens' issuer if you mint them yourself. Deployments without a trailing slash on `MCP_OAUTH_ISSUER` are unaffected.

## [11.8.0] - 2026-08-09

MINOR release: the knowledge-graph layer actually works now. `memory_explore` returned nothing on any store because entity extraction discarded every tag (#218) and two features were gated on a storage attribute nothing ever set (#219). Also in this cycle: the `memory` CLI's TLS handling catches up with the self-signed-cert opt-in from v11.7.0 (#216), and `.env`'s `MCP_HTTPS_ENABLED` no longer silently decides the CLI's scheme behind your back (#224) — both from timkjr, his fourth and fifth merged contribution this cycle. Milvus gets the storage methods the web API was calling unguarded (#214, reported by @ghulands). Two new docs cover a set of tools that were previously undocumented: [`docs/guides/token-efficient-retrieval.md`](docs/guides/token-efficient-retrieval.md) and wiki page 20-Token-Efficient-Retrieval.

### Added

- **docs(retrieval): document token control and the two-phase entity tools** (#215, #217, #220, #222). `memory_explore` and `memory_detail` shipped in v11.1.0 and appeared in no user-facing documentation, only an internal handoff note — a user with 11k memories filed #215 asking for a feature that is most of what they already do. The new [`docs/guides/token-efficient-retrieval.md`](docs/guides/token-efficient-retrieval.md) (also wiki page 20-Token-Efficient-Retrieval) covers bounding a search response (`limit`, `max_response_chars`, works everywhere with no setup) and the two-phase entity map separately, leading with the entity-graph prerequisite since `memory_explore` returns `count=0` for every query without one. Also documents two traps that cost real time to discover: `MCP_MAINTAIN_SCAN_LIMIT` defaults to 2000 and takes the first N in storage order, so repeated runs re-scan the same N and never reach the tail of a large store.

### Fixed

- **Entity graph was never populated** (#218, #219). Three separate faults kept the knowledge-graph layer empty, which in turn made `memory_explore` return nothing on any store. `maintain`'s batch extraction passed a memory's `metadata` into the entity extractor while the extractor looks for `metadata["tags"]` — but `tags` is a top-level attribute of `Memory` and `metadata` is empty on a normally-stored memory, so every tag entity was silently discarded. Since the extractor is pattern-based by design (`@mentions`, `#hashtags`, URLs, file paths — not semantic NER), tags are nearly the only signal on a heavily-tagged store, which is how a graph ends up with no entities at all. Separately, `memory_graph action=extract_entities` and `memory_search`'s `entity` filter were both gated on `storage.graph`, an attribute no storage class assigns, so the first errored out for every hash on every backend and the second silently never applied. Both now resolve graph storage the way the rest of the module does. Measured on three tagged memories, `maintain` goes from 4 entities found to 10.
- `memory_search`'s `entity` filter no longer returns unfiltered results when it cannot apply the filter — it reports the problem, and returns an empty result set when the entity has no linked memories (#219).
- `memory launch/stop/restart/info/health` verify TLS certificates by default; the previous unconditional bypass is now behind `MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS`, completing the work from v11.7.0 (#216, thanks timkjr). Self-signed HTTPS deployments need that variable set. The five commands also distinguish "not running" from "running, certificate unverifiable" instead of treating any failed health check as a stopped server, and stale-process cleanup no longer risks killing a client connection instead of the listener (`lsof -sTCP:LISTEN`).
- Milvus backend implements the storage methods the web API called unguarded, fixing 501s on `/api/tags` and friends (#214, reported by @ghulands).

### Changed

- **`MCP_HTTPS_ENABLED` in a `.env` file no longer affects the `memory` CLI** (#224, thanks timkjr). `launch/stop/restart/info/health` read it from the environment only, the same discipline `MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS` already followed — a stray `.env` in whatever directory happens to be the current one should not decide which scheme a security-relevant health probe uses. The server still honours `.env`, so if you configured HTTPS only there, export it for the CLI too (`export MCP_HTTPS_ENABLED=true`); otherwise the CLI probes `http://` against your HTTPS server and reads it as "not running" — `info` shows INACTIVE, `stop` finds nothing to stop, and `launch` without a PID file frees the port by killing the healthy server. Also note the CLI accepts `1`/`yes`/`true` while the server accepts only `true`; use `true` and both agree.

## [11.7.0] - 2026-08-05

MINOR release, though in substance a security release: three unconditional TLS certificate-verification bypasses — claude-hooks, the opencode plugin, and `examples/http-mcp-bridge.js` — are now gated behind an explicit `allowSelfSignedCerts` opt-in instead of running by default, and a real credential committed in the bundled hooks config is gone, with a CI gate that keeps it from coming back. Default endpoints for all three are `http://127.0.0.1:8000`, so most installs are unaffected, but if you point any of them at `https://` with a self-signed certificate you now need to set the opt-in (`MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS`, `OPENCODE_MEMORY_ALLOW_SELF_SIGNED_CERTS`, or `allowSelfSignedCerts` in the hooks config) — the old silent bypass is gone. Also in this release: a configurable ONNX model directory for containers that don't run as root, the Milvus backend's `store()` signature brought back in line with every other backend, and the consolidation merge action finally returning the hash it always should have. The Claude Code plugin manifest goes to 1.0.3 to ship the eight hook files that changed since 1.0.2.

Special thanks to timkjr for five PRs this cycle — the biggest single contribution to this release — and to @tecnobrat for the reports behind the whole quality/docker cluster (#170 and its follow-ups) plus production measurements that corrected two false claims in the Docker docs, and to @ghulands for the precise Milvus report.

### Security

- **fix(hooks): gate claude-hooks' TLS verification bypass behind explicit opt-in (#198, timkjr).** `rejectUnauthorized: false` was hardcoded and unconditional across seven call sites in five files — `session-end.js`, `memory-retrieval.js`, `topic-change.js`, `dynamic-context-updater.js`, and three in `memory-client.js` — so every HTTPS request these hooks made skipped certificate verification regardless of whether the endpoint needed it. `session-end-harvest.js` was the one file already doing this right. The bypass is now `allowSelfSignedCerts`, off by default in `config.template.json`, threaded through a shared `utilities/tls-options.js` helper instead of five copies of the same check, and it logs a warning on every use. Anyone pointed at a properly issued certificate (or an internal CA via `NODE_EXTRA_CA_CERTS`) now gets real verification; self-signed setups opt in on purpose.

- **fix(opencode): gate the opencode plugin's TLS bypass behind explicit opt-in (#210, timkjr).** Same shape as #198, in a different plugin: `process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0"` disabled certificate verification for every TLS connection the opencode process made, not only plugin requests — worse than a per-request bypass, since it reached anything else running in that process — and a paired `https.Agent({ rejectUnauthorized: false })` applied unconditionally to every HTTPS request with no way back. Both are gone. `allowSelfSignedCerts` (config field, or `OPENCODE_MEMORY_ALLOW_SELF_SIGNED_CERTS`) is off by default and threaded through `httpsFetch` -> `requestJson`, matching the claude-hooks pattern and the existing correctly-gated opt-in in `session-end-harvest.js`.

- **fix(examples): gate the HTTP bridge's TLS bypass behind an explicit opt-in.** `examples/http-mcp-bridge.js` built an unconditional insecure `https.Agent` for every HTTPS request, and went further than the cases #198 and #210 fixed: alongside `rejectUnauthorized: false` it set `requestCert: false` (a server-side option that did nothing here) and `checkServerIdentity: () => undefined`, disabling hostname checking as well — redundant while `rejectUnauthorized` is false, but it would have survived someone re-enabling verification. Both extras are gone and the bypass now requires `MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true|1`, warning on every request that uses it. The agent is still constructed either way, so connection behaviour (`keepAlive: false`) is unchanged; only verification is. This is example code rather than a shipped path, but examples get copied, and this one was missed by the repo-wide TLS audit in #210.

- **fix(hooks): remove the credential and local path committed in the bundled hooks config (#197, reported by timkjr).** `claude-hooks/config.json` is a shipped package asset, not a personal file: `utilities/config-loader.js` reads it when `~/.claude/hooks/config.json` is absent, and `install_hooks.py` copies it into the user's home as the base config when no existing MCP install is detected. A real 40-character `memoryService.http.apiKey` and a maintainer-local `serverWorkingDir` had been in it since 24af496c. The installer's key generation (#531) only mints a fresh key when the value is empty or `auto-detect`, so every install that took that path adopted the committed key verbatim rather than getting its own. The two values are now `auto-detect` and `null`. The committed key was already out of use on the maintainer's side and only ever authenticated against a loopback-bound server, so nothing needed revoking — but that is not the point: the shipped default meant an unknown number of installs share one publicly readable token as their memory service credential. A new CI gate, `scripts/ci/check_hooks_config_secrets.sh`, fails the build when the bundled config carries anything that looks like a credential or an absolute local path, so this cannot come back. If you installed the hooks before this release, check `~/.claude/hooks/config.json`: an `apiKey` you did not choose yourself should be replaced with one you generate, matching `MCP_API_KEY` on your server. That matters most if your server binds anything wider than `127.0.0.1`.

### Added

- **ci: the JS test job now covers `opencode/` as well as `claude-hooks/`.** `scripts/ci/run_hooks_tests.sh` (#202) globbed `claude-hooks/tests/*.test.js` only, so #210's TLS gate under `opencode/` shipped untested — asking for a test there would have produced a file that never executed. The runner takes a list of directories, checks each one separately so emptying a suite cannot hide behind another still having tests, and prints paths rather than basenames now that two directories both hold a `tls-verification-opt-in.test.js`. `opencode/memory-plugin.js` gains an `_internal` test export mirroring the `claude-hooks` convention, and thirteen tests pin the gate — including that only a real `true` opts in (not `"true"`, `"1"`, or any other truthy value) and that it never touches the process-wide `NODE_TLS_REJECT_UNAUTHORIZED` switch #210 removed.

- **ci(hooks): gate `config.template.json` drift from `config.json` (#201, #204, timkjr).** The template lists every config key a fresh install should have; nothing enforced that it stayed in sync with the real `config.json`, and `allowSelfSignedCerts` (added in #198) was one of several keys the template hadn't caught up on. #201's original PR landed against a feature branch instead of main, so the sync sat unmerged until #204 re-targeted it at main and added the test coverage. `scripts/ci/check_hooks_config_drift.sh` now diffs the two files' key sets in CI and in `pre_pr_check.sh`, so a new hook config key without a matching template entry fails the build instead of surfacing later as a support question.

- **feat(quality): `MCP_QUALITY_ONNX_MODEL_DIR` makes the ONNX model directory explicit (#171, from #170 reported by @tecnobrat).** `ONNXRankerModel` hardcoded its cache to `Path.home() / ".cache" / "mcp_memory" / "onnx_models"`. In a container that resolved to `/root/.cache/...` only because the images run as root and set neither `USER` nor `HOME`, so mounting pre-exported models depended on an implementation accident — a non-root or read-only-rootfs deployment had to redirect `HOME` at a writable volume just to place them. The new variable replaces that parent directory (the loader still appends `/<model_name>`, so one setting covers every model) and defaults to the previous path, so nothing moves for existing installs.

### Changed

- **docs(docker): retire the `:quality-cpu` pull instructions, document the golden path (#171).** `README.md` and `tools/docker/README.md` both told users to `docker pull doobidoo/mcp-memory-service:quality-cpu`; that tag was last published as `10-quality-cpu` on 2026-05-29 and its build job lived in the GitHub workflow removed in `9c7f8b89`. It is not returning as a per-release build — the ONNX models are version-independent, so rebuilding them every patch is waste. `Dockerfile.quality-cpu` stays as a build-it-yourself option, and the docs now cover the three real paths: export once and mount with `MCP_QUALITY_ONNX_MODEL_DIR`, build the image yourself, or point `MCP_QUALITY_AI_PROVIDER=openai-compatible` at an endpoint you already run. Includes @tecnobrat's verified non-root read-only-rootfs Kubernetes recipe, in both the new form and the `HOME`-redirect form that works on current releases. Two things the old docs got wrong, both caught by @tecnobrat's production measurements: the quantization note no longer implies a size win — int8 measured 0.28-0.39 correlation against fp32 for `nvidia-quality-classifier-deberta`, so the 0.98 gate rejects it and the build keeps fp32 at roughly 736 MB — and the tags table's "~600 MB larger than `:slim`" was wrong; the last published `10-quality-cpu` was 1.26 GB compressed against 164 MB for `10-slim`.

- **chore(harvest): hoist `rewriter.py`'s inline stdlib imports (#207).** `pre_pr_check.sh` check 5 flagged three indented imports on every PR that merged main in, because a merge commit puts every merged file back in the index. `asyncio` and `concurrent.futures` move to module level — both are already resident in `sys.modules` once `mcp_memory_service.harvest` has imported, so hoisting costs nothing measured. `httpx` stays lazy: it costs about 36ms to import, nothing else on that path needs it, and `classifier.py` imports this module at top level while `harvest/__init__.py` imports the classifier eagerly, so hoisting `httpx` would add that cost to every harvest import, including ones that never call an LLM.

### Fixed

- **fix(harvest): pin the rewriter's provider chain the same way #194 pinned the classifier's (#199, timkjr).** `HarvestRewriter.__init__` stored `load_llm_providers()` unfiltered, so a credential-less legacy Groq entry — synthesized whenever `HARVEST_LLM_PROVIDERS` is unset — sat in the list, and `_call_llm`'s `if self._providers:` check treated it as usable. Every rewrite on an unconfigured chain made a doomed call to Groq's real endpoint instead of falling through correctly. The list is now filtered through `is_usable_provider` at construction, mirroring `classifier.py` exactly. The six `logger.warning` calls in the file also get the same log-injection sanitizing #194 gave the classifier — provider names and exception text (which can carry a remote response body) now go through lazy `%`-formatting with `_sanitize_log_value` instead of landing in an f-string.

- **fix(consolidate): return the merged memory's real content hash from the merge action, not `store()`'s status message (#208, closes #112).** `BaseStorage.store()` returns `(success, message)` — the second element is prose, not a hash. The merge handler unpacked it into a variable named `result_hash` and put that string in the response, so every caller's `content_hash` field read `"Memory stored successfully"` and had to re-search by content to find the memory it had just created. The correct value, `new_hash` from `generate_content_hash()`, was already computed two lines above; it's what the response now carries, and the misleading variable is renamed to `store_message` so the mistake can't recur by copy-paste. The regression test's mock had matched the bug — it returned a hash-shaped string where real backends return prose — and now returns what sqlite_vec, Cloudflare, and hybrid actually return.

- fix(milvus): restore the multi-store `store` keyword on the Milvus backend's `store()`, `count_all_memories()`, and `search_memories()` (#148, closes #133). The #57 Phase 1 partition-key change added `store` to the concrete backends and to every call site but missed these three Milvus overrides, so `memory status`/`list_memories` and store/search paths crashed with `count_all_memories() got an unexpected keyword argument 'store'` on the Milvus backend. The Milvus backend is single-collection and does not partition by store, so the argument is accepted for interface parity and ignored (matching the existing `get_all_memories`).

  The abstract declaration had drifted the other way: `MemoryStorage.store()` never got the parameter either, while all four concrete backends accepted it and four call sites passed it (`services/memory_service.py`, `server/handlers/documents.py`, `utils/document_processing.py`), so a backend written against the interface would have reproduced this bug on day one. The interface now declares it. The new backend signature-conformance test covers the abstract class as well as the implementations — checking only the implementations is why the drift survived — so the multi-store contract cannot silently diverge per backend again. Also adds `milvus` to the bug-report storage-backend dropdown. Thanks to @ghulands for the precise report.

## [11.6.1] - 2026-08-03

PATCH release: the harvest classifier now honors `HARVEST_LLM_PROVIDERS` instead of demanding `GROQ_API_KEY`, which completes #178 — the rewriter half shipped in v11.6.0 and the classifier did not. The Claude Code plugin manifest goes to 1.0.2, and that bump is what actually delivers the #177 hook fix to anyone who already installed the plugin: v11.6.0 shipped that fix without moving the manifest version, and the Marketplace cache is keyed on it. A CI gate now makes that mistake impossible to repeat. Special thanks to timkjr for the classifier fix and to @tecnobrat for the reports behind most of this.

### Fixed

- **fix(harvest): classifier honors `HARVEST_LLM_PROVIDERS`, not just `GROQ_API_KEY` (#180, timkjr; #178, reported by @tecnobrat in #170).** `HarvestClassifier._ensure_initialized` gated all LLM classification on `GROQ_API_KEY`, so a deployment pointed at LiteLLM, Ollama, or any other OpenAI-compatible endpoint via `HARVEST_LLM_PROVIDERS` skipped classification silently, with no warning. #183 fixed the same bug in `HarvestRewriter` for v11.6.0 but left the classifier alone, so the workaround — setting a placeholder `GROQ_API_KEY` — was still needed on the classifier path. The rewriter's provider loading and usability check are now module-level functions in `rewriter.py` (`load_llm_providers`, `is_usable_provider`) that the classifier reuses, so the two cannot drift apart again; the classifier tries the provider chain first through a new OpenAI-compatible call path and falls back to the legacy Groq SDK bridge only when nothing usable is configured, logging which provider resolved.
- **chore(plugin): bump the Claude Code plugin manifest to 1.0.2.** This is the release that actually ships #177 (`fix(hooks): send memory types the server ontology accepts`) to installed plugin users. That fix landed in v11.6.0 with the manifest still at 1.0.1, and the Marketplace caches the plugin under a version-keyed directory — without a version change, an existing install never re-fetches the hooks. If you installed the plugin before v11.6.1, your auto-capture was still tagging everything `observation`; updating to plugin 1.0.2 is what corrects it.
- fix(hooks): stop the worktree guard from minting a branch per session start (#193). `.claude/hooks/worktree_guard.sh` — the repo-local dev hook, not the Claude Code plugin — called `prepare` unconditionally on every `SessionStart` firing and never reclaimed anything, which had accumulated 85 orphaned `wt/*` branches and 9 abandoned worktrees in one checkout. It now reuses an already-prepared, unused worktree instead of creating another, and garbage-collects `wt/*` branches that back no worktree and are already merged into the default branch. `tests/ci/test_worktree_guard.sh` covers both the reuse path and, more importantly, what `gc` must never delete.

### Added

- **ci(plugin): gate releases on the Claude Code plugin manifest version (#195; #170, reported by @tecnobrat).** The plugin in `claude-hooks/` carries its own version and the Marketplace caches it under a version-keyed directory, so a hook fix released without bumping `claude-hooks/.claude-plugin/plugin.json` never reaches anyone who already installed the plugin. That happened in v11.6.0: the release notes said there were no `claude-hooks/` changes since the last bump, while `5d40d8e4` (`fix(hooks): send memory types the server ontology accepts`) sat inside the range. `scripts/ci/check_plugin_version.sh` now runs as a CI job on release changes and fails when `claude-hooks/` changed since the last commit that moved the manifest version. It anchors on the version line rather than on the file, because a metadata-only edit to the manifest would otherwise move the window forward and hide the hook changes before it.

### Changed

- test(harvest): pin the classifier provider chain and sanitize its log values (#194). Nothing in `tests/harvest/test_classifier.py` configured `HARVEST_LLM_PROVIDERS`, so the exact case reported in #178 — a provider chain configured, no `GROQ_API_KEY` — could regress unnoticed. Five cases now hold it: the chain makes the classifier usable without Groq credentials, an unset chain with no key still reports unavailable, the keyless Groq entry the legacy path synthesizes does not count as configured, classification really goes out through the provider endpoint, and a failing provider falls through to the next. The new provider logging also interpolated provider names and remote response bodies straight into f-strings; all logger calls in the file now use lazy `%`-style formatting with `_sanitize_log_value` on anything from outside.
- docs(claude-md): trim `CLAUDE.md` to what a session cannot derive from the repo, and surface `AUTHORSHIP.md` (#192). Content a model can read off the tree — command lists, file inventories, test counts — was replaced with the command that produces it, and two long sections moved into `.claude/directives/`. `AUTHORSHIP.md` is now linked from `README.md` and `CONTRIBUTING.md` instead of only existing.

## [11.6.0] - 2026-08-02

MINOR release: the migration script was silently dropping your knowledge graph. If you ever ran `migrate_sqlite_vec_embeddings.py` to switch embedding models, your `memory_graph` edges and derived beliefs did not survive the swap — this release fixes that and gives you a recovery path if you already hit it. Also ships locale-aware NER/NLI as YAML plugins, bundles the maintenance and migration scripts inside the Docker images, and closes out a run of quality, ontology, and harvest fixes reported by @tecnobrat. Special thanks to @tecnobrat for the detailed reports that shaped most of this release, and to filhocf for the Kiro CLI onboarding rewrite.

### Fixed

- **fix(migration): keep graph edges and beliefs when re-embedding (#189, reported by @tecnobrat).** `migrate_sqlite_vec_embeddings.py` rebuilds the database from the `memories` table only: it re-stores every memory to regenerate embeddings, then swaps the file in. Anything that doesn't ride along on the `Memory` object — `memory_graph` edges, derived beliefs — was gone afterward, which surfaces later as "No connected memories found." Both tables key on content hashes that don't change on re-embedding, so the data was recoverable the whole time; the migration now copies `memory_graph` and `beliefs` across after the memories are restored, dropping any edge whose endpoint failed to restore instead of inserting it dangling. **If you already ran an affected version and lost your graph:** the migration writes a `.backup_*` copy of your pre-migration database before it changes anything — restore `memory_graph` and `beliefs` from that file rather than re-deriving from scratch.
- fix(harvest): treat a configured provider chain as a configured rewriter (#178, reported by @tecnobrat in #170). `_get_rewriter` decided whether a rewriter existed at all by checking for `GROQ_API_KEY`, so a deployment pointed at LiteLLM, Ollama, or any other OpenAI-compatible endpoint got silently unrewritten harvests with no error. The workaround in the field was setting a placeholder `GROQ_API_KEY`; that's no longer necessary.
- fix(quality): separate the store-time blend from search reranking (#179, reported by @tecnobrat in #170). `MCP_QUALITY_BOOST_WEIGHT` controlled both quality-boosted search and how strongly `QualityScorer` blends implicit signals into the score written to the database, with opposite meanings in the two places — and at the 0.3 default, every stored score put a ceiling on fresh memories no matter how good the content was. New `MCP_QUALITY_IMPLICIT_BLEND_ENABLED` / `MCP_QUALITY_IMPLICIT_WEIGHT` settings decouple the two; both fall back to the boost values when unset, so no existing deployment's stored scores move because of this change.
- fix(ontology): canonicalize memory types instead of comparing them raw (#176). Custom type registration lowercased the base type name while validation compared the incoming string as-is, so a capitalized custom type could never resolve and was silently coerced to `observation`; a `str.isidentifier()` check also rejected hyphenated names outright. Both paths now go through `canonicalize_memory_type()`.
- fix(hooks): send memory types the server ontology accepts (#177). Auto-capture classified every captured memory as `Decision`, `Error`, `Learning`, or `Context` and then threw the classification away — none of those match the ontology's lowercase canonical names, so everything landed as `observation` regardless of what the pattern matcher decided. The hooks now send the canonical values; `scripts/maintenance/improve_memory_ontology.py` re-classifies existing history for anyone who wants it corrected.
- fix(docker): stop installing a PyTorch the standard image cannot use (#170, #172). The default build (`INSTALL_EXTRA="[sqlite]"`, what the release workflow builds) pulled in the CPU torch wheel even though nothing in that image can use it — embeddings go through ONNX, and the only torch import (the quality-model ONNX export) also needs `transformers` from the `ml` extra. torch now only installs under `FORCE_CPU_PYTORCH=true`. Shrinks the standard image from 356 MB to 166 MB.
- fix(onboarding): `scoring="composite"` to `mode="ranked"` in the onboarding docs — `memory_search` has no `scoring` parameter.
- fix(ci): make the pre-PR gate report what it actually checked. The coverage step aborted silently the moment one test failed, and the complexity/security step reported PASS even when it had skipped every check because the Gemini CLI was absent. Both now report accurately, coverage is advisory rather than blocking (matching CI), and the gate's own test selection now mirrors CI's.

### Added

- feat(i18n): locale-aware NER + NLI via YAML plugins (#54). Entity extraction and contradiction detection are now driven by per-locale YAML pattern files instead of hardcoded regex — adding a language is two YAML files and zero Python code. Ships with `en` and `pt_BR`; a single `MCP_LOCALE` env var governs every locale-aware subsystem. On a 1000-memory multilingual benchmark: entity yield up 122%, and PT-BR contradiction detection that previously only worked in English.
- feat(docker): ship the maintenance and migration scripts in the image (#188). `scripts/maintenance` and `scripts/migration` — re-embedding after a model change, tag repair, test-data cleanup — were never in the published images; the workaround was `docker cp` into a running container first. Both directories now ship in both images and run as-is from the container's working directory; the Docker deployment guide gains a section showing the re-embed and cleanup calls.

### Changed

- chore(docker): exclude nested `__pycache__` from the build context. The `.dockerignore` patterns only matched at the context root, so 34 stale bytecode directories under `src/` and `scripts/` were being copied into a slim build.
- chore(pr-gate): stop treating `print()` in CLI scripts as debug code. Check 6 flagged `print(` in every staged Python file, which failed the gate on any change to a `scripts/` file that talks to the operator over stdout. `print(` is now only flagged under `src/`, where it really is a leftover.
- docs(onboarding): rewrite the Kiro CLI guide with validated real-world workflows (#153, filhocf) — startup/pre-task/topic-exploration/post-task patterns tested across three machines over four weeks.
- docs(claude-md): drop duplicated rules and dead context-mode block.
- chore: untrack local developer config (`.claude/agents/`); tidy CLAUDE.md wording.
- chore(ci): pin the checkout action to a commit SHA; add an authorship statement.

## [11.5.5] - 2026-07-24

PATCH release: standard Docker image now ships tokenizers so the ONNX embedding backend actually loads. Special thanks to @peanutlasko and @stanthewizzard for the reports.

### Fixed

- fix(docker): add tokenizers to the `[sqlite]` extra so the ONNX backend loads (#162, #164). The published `standard`/`:latest` Docker image had onnxruntime but not tokenizers, so the ONNX embedding model could never initialize. On an empty database this degraded silently to SHA256 hash pseudo-vectors; on a database with existing data the v11.5.2 embedding-integrity guard correctly refused that silent fallback, which meant the container crash-looped at startup instead. Reported by @peanutlasko (#162); @stanthewizzard filed a duplicate (#163). `tokenizers>=0.22.2` is now a declared dependency of the `[sqlite]` extra, which also fixes a plain `pip install ".[sqlite]"`, and the Docker build's ONNX check is now a hard gate that imports both onnxruntime and tokenizers, so a missing dependency fails the build instead of shipping broken.
- fix(tests): keep ONNX offline in the test harness after tokenizers landed. With tokenizers present, `ONNXEmbeddingModel` gained an `MCP_MEMORY_ONNX_ALLOW_DOWNLOAD` guard (enabled by default) to stop it from reaching out for the ~80MB model; the test harness sets it to `0` so CI stays deterministic and offline.

## [11.5.4] - 2026-07-22

PATCH release: web dashboard GitHub references replaced with Codeberg. Special thanks to @sunnyagain.

### Fixed

- fix(dashboard): replace stale github.com references with Codeberg (#158, #159, reported by @sunnyagain). The web dashboard footer still linked to `github.com` after the Codeberg migration (missed in #74). Wiki/repo/LICENSE links now point to `codeberg.org` (LICENSE uses the Forgejo `/src/branch/main/` path form), the footer and all 7 i18n locales (en/de/es/fr/ja/ko/zh) now read "Codeberg Repository" instead of "GitHub Repository", and the GitHub octocat icon was swapped for a brand-neutral git icon. `app.py`'s server-rendered fallback page link was updated to match.

## [11.5.3] - 2026-07-22

PATCH release: Claude Code hooks config resolution under Marketplace install, graph orphan-prune fix, and belief-derivation noise filter. Special thanks to filhocf and @tecnobrat.

### Fixed

- fix(hooks): read `~/.claude/hooks/config.json` under Marketplace install (#155, reported by @tecnobrat; #156). The six core Claude Code memory hooks (`session-start`, `auto-capture-hook`, `memory-retrieval`, `session-end`, `session-end-harvest`, `topic-change`) resolved their config via `path.join(__dirname, '../config.json')`, which under a Marketplace plugin install resolves to the version-pinned plugin cache directory instead of the user-owned `~/.claude/hooks/config.json` — user edits were silently ignored and reverted on every plugin upgrade. New `claude-hooks/utilities/config-loader.js` `resolveConfigPath()` prefers the home-directory config, falling back to the bundled one.
- fix(graph): exclude `has_entity` edges from target-orphan pruning (#150, #151, @filhocf). `_prune_orphaned_graph_edges()` treats `has_entity.target_hash` as an entity *name*, not a content hash; the target-existence check was deleting valid entity links because no `memories` row ever matches an entity name. Source-orphan pruning is unaffected — `has_entity` edges are still removed when the owning memory is deleted. Includes `scripts/maintenance/backfill_has_entity.py` to restore edges dropped by the bug on existing databases.
- fix(beliefs): filter session-legacy noise from belief derivation (#121, #152, @filhocf). Completes the fix for #121 — the duplicate-belief half was already resolved by #127; this adds the missing noise filter in `belief_service.py` so session-legacy content no longer produces spurious derived beliefs.

## [11.5.2] - 2026-07-15

PATCH release: sqlite_vec `delete_memory` proxy fix, hash-embedding fallback guard, and embedding-dimension mismatch guard. Special thanks to @jonatanbellido (first-time contributor) and @nxxxsooo.

### Fixed

- fix(storage): add a `delete_memory` proxy to the sqlite_vec `DeleteMixin`, delegating to `delete()` and unpacking its `(bool, str)` result (#140, @jonatanbellido). `DreamInspiredConsolidator` calls `storage.delete_memory()` during forgetting/archival; `HybridMemoryStorage` and `MilvusMemoryStorage` already implemented it, but the sqlite_vec backend did not, so consolidation forgetting/archival raised `AttributeError` and failed silently on sqlite_vec. First-time contribution — thanks!
- fix(storage): refuse the hash-embedding fallback on non-empty databases (#135, @nxxxsooo). When no ML backend is available, `_initialize_hash_embedding_fallback` previously installed `_HashEmbeddingModel` unconditionally, writing SHA256 pseudo-vectors into the same vec0 table as real embeddings and silently poisoning semantic search on databases that already held real memories. The fallback is now allowed only on an effectively-empty database (no `memories` or `memory_embeddings` rows); on a database with data it raises an actionable `RuntimeError`. Set `MCP_MEMORY_ALLOW_HASH_EMBEDDINGS=1/true/yes` to force-allow (e.g. for testing) or `0/false/no` to force-refuse. When the hash model is installed, `embedding_backend_degraded` is set to `True` so health tooling can detect degraded mode. Fresh/CI databases (ML-free) keep working unchanged.
- fix(storage): guard against a silent embedding-dimension mismatch on the sqlite_vec backend (#143). Two gaps combined so that configuring a non-default embedding model whose dimension differed from an existing database degraded silently to MiniLM-384 and only failed later at INSERT time, reading as data corruption. Now: (1) opening an existing database whose vec0 `memory_embeddings` table is `FLOAT[N]` with an embedding model that produces a different dimension raises a clear `RuntimeError` at init naming both dimensions and the configured model (the hash fallback still adapts to the existing dimension, so this only trips fixed-dimension ONNX/SentenceTransformer models); (2) the ONNX path — which only serves `all-MiniLM-L6-v2` — now logs a prominent warning when a different model is requested instead of logging plain success, so the requested model is no longer silently ignored.

## [11.5.1] - 2026-07-15

PATCH release: multi-store migration dimension safety + embedding-backend verification in `memory status`. Special thanks to @nxxxsooo for both contributions.

### Fixed

- fix(storage): derive the multi-store vec0 migration dimension from the existing table's DDL instead of the hardcoded 384 default, and add a crash-safe durable backup with automatic recovery, so migrating a non-384 database no longer destroys all embeddings (#134, @nxxxsooo).
- fix(cli): `memory status` now verifies the embedding backend instead of claiming "healthy" after only reading storage stats (#136, @nxxxsooo). It reports the loaded embedding backend class, configured model, model dimension, and the vec0 table's declared dimension; flags a degraded hash-pseudo-embedding fallback (semantic search non-functional) and a model↔database dimension mismatch (writes will fail); and exits non-zero when either problem is present. New `--deep` flag runs a real store→search→delete round trip to prove memories can be stored and semantically retrieved.

## [11.5.0] - 2026-07-10

MINOR release: conditional temporal decay for search relevance, functional belief derivation pipeline, consolidation clustering fix, and bootstrap profile belief injection with task-aware retrieval. Special thanks to @filhocf for all four contributions.

### Added

- feat(retrieve): conditional temporal decay for search relevance (#123, @filhocf). Opt-in via `MEMORY_DECAY_WINDOW_DAYS` (default `0` = disabled, zero behavior change for existing users). When enabled, recent memories rank above older ones with equivalent similarity.
- feat(bootstrap): inject derived beliefs into the bootstrap profile and support task-aware retrieval (#120, #121 patch 4, PR #127, @filhocf). New `task_summary` and `budget_tokens` params on `get_bootstrap_profile`. Belief derivation is gated behind `MCP_BELIEFS_ENABLED` (default `false`).

### Fixed

- fix(beliefs): semantic grouping + noise filter make `derive_beliefs` functional (#121 patches 1+2, PR #124, @filhocf). Previously grouped by exact content equality, resulting in zero belief promotions ever on real data.
- fix(consolidation): restore `include_embeddings=True` at the three `_get_memories_for_horizon()` call sites in the consolidation scheduler (PR #126, @filhocf). Regression from #985 caused zero clusters and zero associations on real databases because clustering filtered out all memories when embeddings were `None`.

## [11.4.0] - 2026-07-04

MINOR release: memory merge action, pluggable domain NER extractors, mcpmemory.services landing page. Special thanks to @filhocf for both feature contributions.

### Added

- feat(consolidate): `merge` action for the `memory_consolidate` tool (#100, PR #105, @filhocf). Merges N source memories into a single memory with store-first/delete-after ordering and per-delete result checking. When not explicitly provided, `tags` default to the sorted union of all source tags and `memory_type` is inherited from the first source. The response's `ok` flag is `true` only when every source deletion succeeded (`len(failed) == 0`), so partial failures are reported correctly. 11 tests including failure paths.
- feat(ner): pluggable domain-specific entity extractors (#54, PR #107, @filhocf). New `DomainExtractor` protocol in `reasoning/entities.py`; register implementations via the `MCP_ENTITY_EXTRACTOR_MODULES` env var (`module.path:ClassName`, comma-separated). Extractors are lazily loaded once and cached, failures are isolated per extractor (built-in extraction never breaks), and domain entities are deduplicated against built-in ones. Wired into the graph handler, the quality maintain cycle, and the memory store path. See `docs/DOMAIN_EXTRACTORS.md`.
- feat(site): mcpmemory.services landing page (PR #106) — galaxy hero video rendered from 3,134 connected memories, blog tutorial, and an in-browser semantic memory demo running entirely client-side (sqlite-vec WASM + transformers.js embeddings).
- feat(demo): AI Tinkerers Zürich demo scripts (local-agent, concurrency, standalone).

## [11.3.3] - 2026-07-01

### Fixed
- fix(cli): `memory health/info/status` commands now respect `MCP_HTTPS_ENABLED` -- previously hardcoded `http://` caused silent failures when the server runs with TLS enabled. `_is_https_enabled()` reads the env var or `.env` file; `_base_url()` returns the correct scheme; `_http_get_json` skips cert verification for self-signed certs.

## [11.3.2] - 2026-06-30

### Fixed
- Declare `numpy>=1.24.0` as a core dependency — bare install via `uvx` crashed with `No module named 'numpy'` after the v11 optional-ML refactor dropped the implicit transitive numpy dep from torch (closes #98)

## [11.3.1] - 2026-06-22

PATCH release: claude-hooks noise reduction - auto-capture moved to Stop event and gated on substantive content.

### Fixed
- Auto-capture now fires once per turn at the Stop event instead of on every PostToolUse call, eliminating duplicate low-value memory entries per turn.
- Word-boundary anchors added to trigger regex patterns so substrings of ordinary words (e.g. "error" inside "errored") no longer produce false-positive captures.
- Session-end consolidation (`session-end.js`) now gates on `isSessionMeaningful()`: sessions that only match generic topic/next-step keywords but contain no real decisions, insights, or code changes are skipped, preventing floods of 0.0-quality "Session Summary" memories.

## [11.3.0] - 2026-06-21

### Added
- Interactive 3D knowledge-graph visualization in the dashboard Analytics view, inspired by the Orrery Obsidian plugin. Renders memories as a rotating 3D galaxy via 3d-force-graph (three.js), loaded as ESM with an importmap so three is shared (required for bloom).
  - Soft glowing sprite nodes, UnrealBloomPass glow, and a starfield and nebula backdrop.
  - Curved edges, hover neighbour-highlight with directional flow particles, and click-to-open the full memory detail modal.
  - Dynamic per-memory-type colours and filter pills (every type present is individually filterable; hover a pill for its node count).
  - Pause/resume auto-rotation.
  - True OS fullscreen (Fullscreen API) with in-view filter pills, a legend show/hide toggle, and a working detail modal.
  - The legacy 2D D3 SVG renderer is retained as an automatic fallback and via a 2D/3D toggle.

### Changed
- Graph-visualization node cap lifted now that WebGL handles large graphs: /analytics/graph-visualization default 100->1000, max 500->10000.
- Symmetric graph relationships are deduplicated for rendering (one curve per node pair instead of two mirrored ones).
- Storage graph-edges query binds only the source side (N placeholders instead of 2N) so large node limits stay well under SQLite bound-variable cap.

### Notes
- The dashboard now loads three and 3d-force-graph from the esm.sh CDN. Self-hosting/vendoring these assets is a possible follow-up for offline deployments.

## [11.2.0] - 2026-06-20

MINOR release: OAuth security hardening, sqlite-vec rowid collision fix, composite graph scoring, OpenCode XDG state dir fix.

### Added

- feat(oauth): OAuth security hardening (PR #91, supersedes #88, @mzu + follow-up). client_secret hashed at rest (SHA-256, constant-time verify, transparent legacy-plaintext upgrade-on-auth); request body-size caps via `BodySizeLimitMiddleware` (enforces declared Content-Length AND streamed byte count; `/oauth/*` tight cap, global cap elsewhere, document ingestion exempt); in-process per-IP auth rate limiting + concurrency caps on `/oauth/authorize|token|register`; `/authorize` XSS fix (query re-serialized via urlencode + html.escape, grant page double-escapes attribute + JS-string context). New env vars: `MCP_OAUTH_RATE_LIMIT_PER_MINUTE` (default 60), `MCP_OAUTH_RATE_LIMIT_MAX_CONCURRENT` (default 20), `MCP_HTTP_MAX_BODY_BYTES` (default 1 MiB), `MCP_OAUTH_MAX_BODY_BYTES` (default 64 KiB), and opt-in `MCP_OAUTH_TRUST_PROXY_HEADER` (default empty = key on socket peer; set e.g. to `X-Forwarded-For` when behind a trusted reverse proxy so the rate limiter keys on the real client IP instead of collapsing all clients into one bucket).
- feat(graph): opt-in composite scoring for `memory_explore` and `memory_detail` via the new `scoring="composite"` parameter (#55, @filhocf). Re-ranks chunks by semantic relevance + graph proximity (hop-distance decay) + entity centrality, adding `composite_score` and `score_components` fields. Default ranking is byte-for-byte unchanged when the parameter is omitted; falls back to relevance-only when graph data is unavailable. Batches graph proximity (one `find_connected()` per entity, no N+1). The `scoring` param is declared in both tool schemas for discoverability (PR #77).

### Fixed

- fix(storage): orphaned-embedding rowid collisions in sqlite-vec (PR #90). Hard-delete paths (`purge_deleted`, `_purge_tombstone`) removed `memories` rows without deleting their `memory_embeddings`; since `memories` has no AUTOINCREMENT, SQLite reused the freed rowid and the next store hit "UNIQUE constraint failed: memory_embeddings" on every write. store() now pre-deletes any embedding at the target rowid before INSERT (single + batch); purge paths delete embeddings for rows they hard-delete; health_check surfaces orphaned/missing embeddings + rowid collision risk (status=degraded) for sqlite and hybrid backends. Includes regression tests.
- fix(opencode): move plugin status file from `~/.config/opencode/` to `~/.local/state/opencode/` (XDG state dir), configurable via `OPENCODE_MEMORY_STATUS_FILE`

## [11.1.0] - 2026-06-18

MINOR release. Two-phase query API aggregation (#78, @filhocf) implementing RFC #56/#61: graph-aware composite scoring integrates semantic relevance, graph proximity, and entity centrality into memory retrieval. Maintenance script hardening (#76, #82). Landing page Codeberg migration (#74, #75).

### Added

- feat(graph): two-phase query API aggregation — `memory_explore` discovers related entities and builds a knowledge map; `memory_detail` hydrates chunks with graph context. New `src/mcp_memory_service/scoring/composite.py` implements composite scoring: semantic relevance + graph proximity + entity centrality. `storage/graph.py` gains `get_entities_for_memory()` resolving `has_entity` edges to entity names. Implements RFC #56/#61. Note: `related_entities` is populated only after entity extraction (`maintain`) seeds `has_entity` edges (PR #78, @filhocf).

### Fixed

- fix(maintenance): `improve_memory_ontology.py` and `find_duplicates.py --use-api` are now API-key aware. The ontology script sent no `Authorization` header and silently fetched 0 memories against an API-key-protected server; `find_duplicates.py --use-api` only read credentials from `~/.claude/hooks/config.json`. Both now fall back to the `MCP_API_KEY` environment variable (and `MCP_MEMORY_HTTP_ENDPOINT` / `MCP_HTTPS_ENABLED` / `MCP_HTTP_PORT` for the endpoint), so they work against a protected HTTP server without a hooks config (PR #76). These are developer maintenance scripts under `scripts/` — not part of the shipped package.
- fix(maintenance): harden `find_duplicates.py` `load_config()` — type-guard a malformed, non-dict `memoryService` config value (avoids `AttributeError`), and derive the fallback endpoint scheme from `MCP_HTTPS_ENABLED` instead of hardcoding `https://`, so HTTP-only deployments resolve correctly (PR #82).

### Docs

- docs(landing): repoint dead GitHub links to Codeberg, fix blog canonical URL (PR #74).
- docs(landing): swap GitHub octocat logo and label for Codeberg on landing page buttons (PR #75).

## [11.0.0] - 2026-06-13

MAJOR release. The default install is now dramatically smaller and faster: torch and transformers are optional extras, ONNX is the primary embedding backend. The tool surface is cleaner too — 28 well-named tools, no legacy aliases cluttering clients that support tool discovery.

BREAKING CHANGE: the 34 legacy tool-name aliases that were deprecated in v10.x are removed. Clients still using old names (e.g. retrieve_memory, store_memory, delete_by_tag, search_by_tag, rate_memory, and the consolidation/graph/ingest aliases) must update to the current names before upgrading. See docs/MIGRATION.md for the complete mapping.

### Added

- feat(deps): torch and transformers are now optional extras (install extras: [ml] or [full]). The default install uses ONNX Runtime for embeddings, which requires no GPU, has a much smaller footprint, and starts faster. Existing deployments that rely on sentence-transformers can add [ml] to their install command and nothing else changes (PR #49, @filhocf).

### Changed

- feat(v11)!: remove the full deprecation layer — DEPRECATED_TOOLS dict, transform_deprecated_call(), is_deprecated(), get_new_tool_name(), get_deprecated_tool_defs(), get_deprecation_message(), MCP_SHOW_LEGACY_TOOLS env var, and ToolDef.deprecated field are all gone. The 34 legacy aliases they backed (retrieve_memory, store_memory, delete_by_tag, search_by_tag, rate_memory, and all consolidation/graph/ingest shims) no longer exist as callable MCP tools. The module mcp_memory_service.compat is retained for _sanitize_log_value() which is still used by the log-injection guard throughout the codebase (PR #72, supersedes #60).
- docs: README, architecture guide, quality guide, and wiki examples migrated to the current 28-tool registry names. No prose references to legacy aliases remain (PR #71).

### Migration

Clients must rename calls before upgrading to v11. Full mapping: docs/MIGRATION.md. The canonical tool surface is the 28 tools in src/mcp_memory_service/tools/registry.py. Quick reference for the most common renames:

- retrieve_memory -> memory_search
- store_memory -> memory_store
- delete_by_tag -> memory_delete
- search_by_tag -> memory_list
- rate_memory -> memory_quality

## [10.74.1] - 2026-06-06

### Fixed

- fix(harvest): reject OpenClaw prompt preamble noise in PatternExtractor — adds `_is_openclaw_preamble()` filter that inspects the first 200 chars for gateway markers ("Sender (untrusted metadata):", "Conversation context:", "(untrusted metadata):") and rejects the input before pattern matching. Eliminates false-positive harvest candidates caused by OpenClaw prepending metadata to user prompts. Fixes the third issue from #43 (PR #46, @filhocf)

## [10.74.0] - 2026-06-05

### Changed

- refactor(dispatch): §13 — decompose monolithic if/elif tool dispatch in `server_impl.py` into a declarative `TOOL_REGISTRY` (in `tools/registry.py`) + `ROUTING_TABLE` (in `tools/routing.py`) lookup. Removes 49 inline `handle_*` wrapper methods; uses `__getattr__` lazy delegation via `_HANDLER_METHOD_MAP` with `setattr` caching for first-call performance. All 26 active tools registered including the 7 new tools from v10.73.0. 81 tests pass (+1427/-1407 across 7 files, PR #37, @filhocf)
- refactor(storage): §10 — decompose monolithic 5800-line `storage/sqlite_vec.py` into 8 focused mixins under `storage/mixins/`: `BaseMixin`, `MigrationsMixin`, `EmbeddingsMixin`, `StoreMixin`, `RetrieveMixin`, `HybridMixin`, `DeleteMixin`, `MetadataMixin`. No public API changes. 265 tests pass (+5464/-5861 across 21 files, PR #42, @filhocf)

### Fixed

- fix(harvest): OpenClaw trajectory harvest fixes — file discovery deduplication prevents double-ingestion of trajectory files; `role_filter` disabled for trajectory files to avoid silently dropping assistant turns (issues from #43, merged via PR #42, @filhocf)

## [10.73.0] - 2026-06-05

### Added

- feat(anti-hallucination): §6 belief-aware quarantine pipeline — new `consolidation/quarantine.py` (117 LOC) triggers quarantine when a memory contradicts active beliefs above CONTRADICTION_THRESHOLD. Two new MCP tools: `get_quarantined_memories` and `unquarantine_memory`. 290 LOC of new tests (RFC-1047 §6, PR #36, @filhocf)
- feat(consolidation): §3 Consolidation Engine v2 — three new MCP tools: `memory_distill` (batch LLM rewriter for undistilled memories), `get_onboarding_guide`, and `commit_session_legacy`. Adds scheduled distill job (6h interval), `_consolidation_counter` post-store trigger, and harvest pipeline v2 (RFC-1047 §3, PR #39, @filhocf)
- feat(bootstrap): §4 Bootstrap Profile + §5 Session Legacy — new `bootstrap/` package with Kiro/Claude/Generic formatters. Adds `get_bootstrap_profile` MCP tool. Confidence-weighted dedup (cosine threshold 0.70). Fixes deprecated `datetime.utcnow()` calls (RFC-1047 §4+§5, PR #40, @filhocf)

### Changed

- refactor(config): §9 — split monolithic 1327-line `config.py` into 12 domain modules (`base`, `backup`, `consolidation`, `documents`, `embedding`, `graph`, `oauth`, `ontology`, `quality`, `search`, `storage`, `transport`, `validation`) with full backward-compatible re-exports in `config/__init__.py`. 61 tests pass unchanged (PR #38, @filhocf)

## [10.72.0] - 2026-06-03

### Added

- fix(milvus): support `mode="ranked"` and `ranking_weights` in `search_memories` — the Milvus backend was missing the ranked-mode contract introduced in v10.70.0. Every `memory_search` call on Milvus raised `TypeError: search_memories() got an unexpected keyword argument 'ranking_weights'`. The override now accepts `ranking_weights`, whitelists `ranked` mode, over-fetches 3x and applies the shared `apply_ranked_rerank` multi-signal reranker (semantic + time decay + access frequency + quality), reaching parity with the base/SQLite-Vec implementation (PR #32, @henry201605)
- feat(schema-versioning): migration registry + CLI (#11) — checksum-verified migration registry, `check()` read-only safety probe, per-migration transactions, `_stamp_baseline()` for existing databases, and a `memory schema` CLI subcommand (`check`, `migrate`, `status`). Backward-compat `run_migrations_sync` wrapper preserved; `sqlite_vec.py` now routes all schema work through `runner.run_pending()` (RFC-1047 §6, PR #13, @filhocf)
- feat(beliefs): §2 Belief Store — observation-to-belief derivation pipeline — new `belief` memory subtype, `belief.py` derivation engine (confidence scoring, contradiction detection, evidence linking), `belief_service.py` orchestrator, SQL migration `012_add_belief_store.sql`, and 417-test coverage in `tests/test_belief_store.py` (RFC-1047 §2, PR #33, @filhocf)

## [10.71.0] - 2026-06-03

First release published from Codeberg (Forgejo). It bundles the post-migration body of work: the §0/§1 memory-intelligence groundwork, the OpenClaw harvest parser, the §8 handler refactor, and the full Codeberg CI/CD + release tooling that replaces the retired GitHub Actions pipeline.

### Added

- feat(harvest): §0 harvest-quality pipeline — sentence-level extraction (captures the sentence(s) around a pattern match instead of the first 500 chars), an assistant-only role filter (user messages contribute conventions only), the confidence gate raised 0.6 → 0.75, and an optional multi-provider LLM rewriter (Groq/DeepSeek/Ollama, any OpenAI-compatible endpoint) that rewrites conversational text into standalone, timeless insights. Meta/temporal/generic noise filters are locale-aware via `harvest/patterns/{en,de,pt_BR}.yaml` (no project-specific strings in core); bootstrap dedup reuses the ONNX embedding singleton (RFC-1047 §0, Codeberg PR #2, @filhocf)
- feat(ontology): §1 Observation Store — new `observation` subtypes (`user_correction`, `tool_outcome`, `preference_signal`) with `derived_from` preserved, so harvested signals classify into meaningful buckets instead of a generic catch-all (RFC-1047 §1, Codeberg PR #3, @filhocf)
- feat(harvest): OpenClaw trajectory parser plus refreshed pt_BR v2 locale patterns — harvest now ingests OpenClaw session trajectories and recognises Brazilian-Portuguese decision/bug/convention cues (Codeberg PR #20, @filhocf)

### Changed

- ci(codeberg): add Forgejo Actions pipelines for the Codeberg mirror — `.forgejo/workflows/release.yml` (test → PyPI main+lite via API token → Docker Hub: full `amd64` + slim multi-arch `amd64`/`arm64`) and `cleanup-images.yml` (version-aware Docker Hub tag retention, ported from the GHCR cleanup). Both run on a self-hosted `forgejo-runner`, resolve actions via Codeberg's mirror, and use raw `docker buildx` so the release path is independent of GitHub Actions / PyPI OIDC (Codeberg PRs #12, #16, #17)
- ci(codeberg): completed the GitHub→Codeberg CI/CD migration — removed the 21 leftover `.github/workflows/*.yml` (GitHub-only; `runs-on: ubuntu-latest` never matched the self-hosted Forgejo runner and left permanent "pending" phantom checks on PRs), scoped the Forgejo test job to a deterministic subset with report-only coverage, and archived the old workflows at git tag `archive/github-workflows-pre-codeberg` in case the project ever returns to GitHub (Codeberg PRs #14, #23, #25, #26)
- refactor: extract inline MCP handlers out of `server_impl.py` into `server/handlers/*` for the §8 structural-improvements track — smaller, testable handler modules with no behavioral change (RFC #7 §8, Codeberg PR #15, @filhocf)
- chore(agents): replace the GitHub-bound `github-release-manager` with a Forgejo-native `codeberg-release-manager` (Forgejo REST API, token from `.env`, never `gh`; Forgejo releases; PyPI/Docker publish via `.forgejo/workflows/release.yml`). The old agent is kept as a deprecated historical reference (Codeberg PRs #28, #29)
- docs: multilingual embedding model selection + re-embedding guide (Codeberg PR #22)

### Fixed

- fix(milvus): support `mode="ranked"` and the `ranking_weights` parameter in the Milvus backend. The ranked search feature (v10.70.0, #1028) extended the `MemoryStorage.search_memories` base signature and the MCP tool handler now always forwards `ranking_weights=...`, but the Milvus override was never updated — so every `memory_search` call on a Milvus backend raised `TypeError: search_memories() got an unexpected keyword argument 'ranking_weights'`. The override now accepts `ranking_weights`, whitelists `ranked` mode, over-fetches 3× and applies the shared `apply_ranked_rerank` multi-signal reranker (semantic + time decay + access frequency + quality), keeping parity with the base/sqlite-vec implementation
- fix(mistake-notes): reject empty/whitespace-only `correct_action` in `mistake_note_add` and `mistake_note_update`. JSON-schema `required` enforces presence, not non-emptiness, so a blank `correct_action` previously passed validation and stored a mistake note with an error pattern but no remediation. Both add and update now return a clear validation error instead (issue #1055, PR #1057, @Aigen-Protocol)

## [10.70.3] - 2026-05-29

### Fixed

- fix(ci): multi-arch-safe GHCR cleanup — replace `actions/delete-package-versions` with `dataaxiom/ghcr-cleanup-action` and remove the `workflow_run`-after-release trigger. The old cleanup deleted per-platform manifests (untagged children of the multi-arch index) minutes after each publish, causing `docker pull` 404s for all multi-arch tags since v10.66. This release re-publishes fresh platform manifests that now survive cleanup (issue #1044, diagnosis by @jonatanbellido) (PR #1052)

## [10.70.2] - 2026-05-29

### Fixed

- fix(security): wrap log f-strings in `storage/graph.py` with `_sanitize_log_value()` — resolves CodeQL `py/log-injection` alerts #483–#486 (`source_hash`, `target_hash`, `relationship_type`); alert #467 (`py/unused-global-variable` for `MCP_AUTO_EXTRACT_DEFAULT`) dismissed as false positive — imported via lazy cross-module import in `server/handlers/memory.py` (PR #1048)

## [10.70.1] - 2026-05-29

### Added

- feat(auto-capture): `memory_observe`, `auto_extract`, and harvest pipeline — passive background capture, intent-driven extraction, and batch harvest ingestion (RFC #1008 §3, closes #1032, PR #1047, @filhocf)

### Fixed

- fix(ci): remove GHA build cache from `publish-docker` step — cache hits caused buildx to push only the index manifest while skipping platform layer uploads to GHCR, resulting in 404 on `docker pull` for all multi-arch tags since v10.66 (issue #1044, @jonatanbellido)

## [10.70.0] - 2026-05-29

### Added

- feat(search): multi-signal ranked search mode (`mode="ranked"`) combining semantic similarity, time decay, access frequency, and quality scores via configurable weights; tag/time filtering delegated to shared post-retrieve tail with 5× oversample when filters active (RFC #1008 §2, closes #1028, PR #1046, @filhocf)

### Fixed

- fix(ci): update `docs/index.html` version badge to v10.69.0 — resolves version-drift-check CI failure
- fix(security): dismiss 9 CodeQL `py/path-injection` false positives via API — paths are user-specified by design in authenticated MCP tool calls; remove unused `import tempfile` from `handlers/documents.py`

### Changed

- docs(claude): clarify landing page update is MANDATORY on every MINOR/MAJOR release — version-drift-check CI gate enforces it

## [10.69.0] - 2026-05-28

### Added

- feat(mistake_notes): add `mistake_note_update` and `mistake_note_delete` MCP tools — update failure_count or content fields; delete by content_hash; both validate `memory_type='mistake'` before operating (closes #1035, PR #1045, @filhocf)

### Fixed

- fix(ci): disable buildx provenance+sbom attestations in publish-docker job — ghcr.io multi-arch index referenced attestation manifests instead of platform layers, causing `manifest unknown` on pull (fixes #1044)

### Changed

- chore(ci): pre_pr_check.sh now flags f-string logger calls missing `_sanitize_log_value()` (check 6.5) — catches py/log-injection locally before CodeQL runs; CLAUDE.md documents the Log Injection Guard pattern

## [10.68.0] - 2026-05-28

### Security

- fix(security): sanitize user input in all log messages and path expressions — 32 CodeQL alerts resolved (py/log-injection x26, py/path-injection x6) across compat.py, reasoning/inference.py, server_impl.py, and 7 handler files

### Added

- feat(reasoning): temporal edges with valid_from/valid_until for point-in-time graph queries (RFC #1008 §4, PR #1041, @filhocf)
- feat(reasoning): fact mutability classification — stable/volatile/ephemeral with contradiction_action() (RFC #1008 §5, PR #1042, @filhocf)
- feat(reasoning): multi-strategy retrieval with RRF fusion — concurrent semantic+tag strategies via asyncio.gather (RFC #1008 §6, PR #1043, @filhocf)

### Fixed

- fix(storage): graceful fallback when sqlite-vec DELETE crashes on corrupted blob — all three delete paths now catch vec exceptions and proceed with soft-delete (closes #1037)
- fix(reasoning): log warning when NLI backend is unimplemented — once-per-instance warning, batch-safe (PR #1036, closes #1033, @filhocf)
- fix(scripts): handle corrupted UTF-8 in regenerate_embeddings.py via text_factory fallback (PR #1039, closes #1038, @filhocf)
- fix(mistake_notes): increment existing note on semantic dedup rejection instead of returning error (PR #1040, closes #1034, @filhocf)

## [10.67.1] - 2026-05-28

### Security

- **fix(security): enforce authentication on all `/api/documents/*` routes** (GHSA-84hp-mqvj-3p8h, CVSSv3.1 9.8 CRITICAL, commit 907bac72): All 7 document endpoints (upload, batch-upload, status, history, remove, remove-by-tags, search-content) were served without any auth check, allowing unauthenticated access even when `MCP_API_KEY` or OAuth 2.1 was configured.

## [10.67.0] - 2026-05-28

### Security

- **fix(storage): sanitize query in BM25 log statement** ([CodeQL #440](https://github.com/doobidoo/mcp-memory-service/security/code-scanning/440)): User-supplied query string was interpolated directly into a `logger.debug` call in `sqlite_vec.py`'s BM25 search path. Now passes through the existing `_sanitize_log_value()` helper (strips `\n`, `\r`, ESC) to prevent log injection.

### Added

- **feat(reasoning): NLI-based contradiction detection — RFC #732 Phase 3** ([PR #1027](https://github.com/doobidoo/mcp-memory-service/pull/1027), @filhocf): Introduces `reasoning/nli.py` with a 4-stage pipeline — entity gate → embedding similarity pre-filter → heuristic NLI classifier → `contradicts` graph edge storage. `detect_contradictions_nli()` is called on every `memory_store` to check for conflicts with semantically similar memories. Kill-switch via `MCP_NLI_ENABLED` (default off); confidence threshold via `MCP_NLI_CONFIDENCE_THRESHOLD` (default 0.4). `memory_resolve` extended to accept a list of hashes for batch conflict resolution. `transformers` backend deferred to follow-up (tracked in issue #1033 — will emit a warning log when attempted).

- **fix(mcp): expose full v10 tool surface over HTTP** ([PR #1017](https://github.com/doobidoo/mcp-memory-service/pull/1017), @laanwj): `/mcp tools/list` previously advertised only 7 pre-v10 names (forked from stdio around v4, never resynced through the v10 consolidation). Now matches stdio's full v10 surface: `memory_graph`, `memory_quality`, `memory_harvest`, `memory_conflicts`, `memory_resolve`, `memory_consolidate`, `memory_ingest`, `memory_update`, `memory_stats`, `memory_store_session`, `mistake_note_add`, `mistake_note_search` are now reachable over HTTP. Pre-v10 names remain callable via the deprecation compat layer but are no longer advertised. `serverInfo.version` now reports the running package version instead of the stale `4.1.1` literal. Write-scope enforcement derived dynamically from `readOnlyHint` annotations — new tools automatically get correct scope gating without manual list maintenance. `memory_harvest` and `memory_ingest` blocked over HTTP (filesystem-path tools, stdio-only for security). Also subsumes the per-tool `recall_memory` time-expression fix from #1029 — HTTP transport now inherits stdio behavior by routing through the shared dispatcher.

## [10.66.1] - 2026-05-27

### Changed

- **docs(contributing): tighten contributor guidelines + add agent disclosure policy**: Added `## Security-Sensitive Changes` section (protected paths, required scope-enforcement checklist for new MCP tools) and `## Autonomous Agents & AI-Generated PRs` section (mandatory disclosure, 7-day clarification window). PR template extended with `## Security` and `## Agent Disclosure` sections. CODEOWNERS updated to require `@doobidoo` approval on `web/api/mcp.py`, `web/oauth/`, and `.github/workflows/`.

- **chore(governance): filhocf collaborator access + CODEOWNERS expanded to reasoning/**: Added filhocf as collaborator; CODEOWNERS updated to include `src/mcp_memory_service/reasoning/` under filhocf review.

- **chore(deps): bump actions/checkout 4.3.1→6.0.2, snok/container-retention-policy 2.2.1→3.0.1, actions/delete-package-versions 4.1.1→5.0.0, uv group (8 packages)**: Routine dependency maintenance.

### Fixed

- **fix(storage): align `HttpClientStorage.retrieve` signature with `BaseStorage`** ([CodeQL #428](https://github.com/doobidoo/mcp-memory-service/security/code-scanning/428)): `http_client.py` override was missing `min_confidence`, `start_time`, and `end_time` parameters present in the abstract base. All three are now forwarded to the HTTP API payload when set (`py/inheritance/signature-mismatch`).

- **fix(harvest): multi-CLI session directory resolution** ([PR #1025](https://github.com/doobidoo/mcp-memory-service/pull/1025), @filhocf): 3-level fallback: `MCP_HARVEST_SESSION_DIR` env var → `~/.claude/projects/{cwd}` → `~/.kiro/sessions/cli/`. Adds Kiro CLI support alongside existing Claude CLI support.

- **fix(harvest): expanduser() on MCP_HARVEST_SESSION_DIR**: Paths specified as `~/my-sessions` were not expanded to the full home directory path, causing session directory resolution to fail silently.

- **fix(mcp): expose full v10 tool surface over HTTP** — `/mcp tools/list` previously advertised only 7 pre-v10 names (`store_memory`, `retrieve_memory`, `recall_memory`, `search_by_tag`, `delete_memory`, `check_database_health`, `list_memories`), forked from stdio around v4 and never resynced through the v10 consolidation. It now matches stdio's v10 surface: `memory_graph`, `memory_quality`, `memory_harvest`, `memory_conflicts`, `memory_resolve`, `memory_consolidate`, `memory_ingest`, `memory_update`, `memory_stats`, `memory_store_session`, `mistake_note_add`, and `mistake_note_search` are now reachable over HTTP. Pre-v10 names are no longer advertised but remain callable via the deprecation compat layer. `serverInfo.version` now reports the running package version instead of the stale `4.1.1` literal.

- **fix(opencode): don't use https for http access**: Fix connection failure while using local `http` endpoint with the opencode plugin.

### CI

- **fix(ci): restore workflow YAML corrupted by SHA-pinning regex**: The SHA-pinning script (PR #1005) matched too broadly, splitting `with:` into `wit\nh:` and collapsing step separators across 18 workflow files (62 occurrences). Restored pre-pinning YAML structure and re-applied all 20 SHA pin mappings correctly.

- **chore(ci): pin all GitHub Actions to full SHA hashes** ([#1005](https://github.com/doobidoo/mcp-memory-service/pull/1005)): Supply chain hardening against TeamPCP-style tag-mutation attacks. All 20 workflow files now use full 40-character commit SHA hashes instead of floating version tags (`@v1`, `@v4`, `@v6`, `@v7` etc.) — 109 `uses:` entries across 18 unique action refs. Highest-risk refs: `gaurav-nelson/github-action-markdown-link-check` (community maintainer), `snok/container-retention-policy` (community), and `anthropics/claude-code-action` (runs with `CLAUDE_CODE_OAUTH_TOKEN`). Human-readable `# vtag` comments preserved. `peter-evans/create-pull-request` was already SHA-pinned.

## [10.66.0] - 2026-05-26

### Added

- **feat(reasoning): Phase 1a — transitive closure + abductive inference** ([#1009](https://github.com/doobidoo/mcp-memory-service/pull/1009), RFC [#732](https://github.com/doobidoo/mcp-memory-service/issues/732)): Implements the first phase of the reasoning engine. Transitive closure walks multi-hop graph edges to surface indirect memory connections. Abductive inference proposes the most plausible explanations for observed memory patterns using NLI-backed scoring. Lays the foundation for higher-level reasoning layers in subsequent phases.

- **feat(reasoning): Phase 1b — entity grouping** ([#1010](https://github.com/doobidoo/mcp-memory-service/pull/1010)): Groups co-referenced entities across memories into canonical clusters, enabling cross-memory entity resolution. Entity groups feed into the transitive closure engine so that edges between aliased entities are correctly traversed.

- **feat(reasoning): Phase 3 — insight cards** ([#1011](https://github.com/doobidoo/mcp-memory-service/pull/1011)): Introduces insight cards — structured summaries synthesised from related memory clusters and inferred relationships. Cards surface via the REST API and memory_graph tool, giving clients a compact, human-readable view of what the reasoning engine has discovered.

### Fixed

- **fix(time-filter): enforce time filter at SQL level** ([#1014](https://github.com/doobidoo/mcp-memory-service/pull/1014)): Time-range filters (`start_date`, `end_date`, `stale_days`) were previously applied in Python after retrieval, allowing the vector search to return results outside the requested window when the result set was small. Filters are now pushed down into the SQL `WHERE` clause so the database enforces the constraint before any vector scoring occurs.

## [10.65.3] - 2026-05-25

### Security

- **fix(security): enforce write scope on MCP tools/call — [GHSA-2r68-g678-7qr3](https://github.com/doobidoo/mcp-memory-service/security/advisories/GHSA-2r68-g678-7qr3)** ([#1004](https://github.com/doobidoo/mcp-memory-service/pull/1004)): OAuth read-only clients could invoke mutating MCP tools (`store_memory`, `delete_memory`, and related write operations) via the `/mcp/tools/call` endpoint despite holding only a read-scope token. Fixed by adding a `_WRITE_TOOLS` set and checking OAuth scope before dispatch; unauthorized calls now return JSON-RPC error `-32003` and HTTP 403. CVSS 8.1, CWE-862 (Missing Authorization). 4 regression tests added.

### CI

- **ci: restrict quality-cpu Docker build to linux/amd64 only** ([#1003](https://github.com/doobidoo/mcp-memory-service/pull/1003), closes [#1002](https://github.com/doobidoo/mcp-memory-service/issues/1002)): The `quality-cpu` Docker image build job was timing out at the 6-hour GitHub Actions limit on every release since v10.64.0 due to QEMU-emulated arm64 cross-compilation. Platforms restricted to `linux/amd64`; arm64 users should use the `:slim` or `:latest` images which are multi-arch.

## [10.65.1] - 2026-05-24

### Fixed

- **fix(prompts): guard `learning_session` against unresolved CLI `$N` placeholders** ([#1000](https://github.com/doobidoo/mcp-memory-service/pull/1000)): Adds regex-based detection of unresolved CLI positional placeholders (`$1`, `$2`, etc.) in `_prompt_learning_session` to prevent storing them as real memories when the prompt template is invoked without required arguments. Closes [#998](https://github.com/doobidoo/mcp-memory-service/issues/998).

### Changed

- **docs: make audit log plugin privacy-safe by default** ([#999](https://github.com/doobidoo/mcp-memory-service/pull/999)): Example audit-log plugin now defaults to `MCP_PLUGIN_AUDIT_LOG_PRIVACY_MODE=safe`, which strips or hashes sensitive fields. Raw mode (`MCP_PLUGIN_AUDIT_LOG_PRIVACY_MODE=raw`) is available for debugging. Optional HMAC key (`MCP_PLUGIN_AUDIT_LOG_HMAC_KEY`) enables deterministic pseudonymisation of user identifiers.

## [10.65.0] - 2026-05-24

### Added

- **feat(opencode): `/memory` slash command, TUI toasts, status file bridge** ([#997](https://github.com/doobidoo/mcp-memory-service/pull/997)): Adds three slash commands — `/memory` (current session status), `/memory search <query>` (top 5 semantic matches), `/memory health` (backend type, status, total memory count). Implemented via `command.execute.before` hook that fetches data from the memory service and replaces the user message with a formatted block plus a "reply verbatim" instruction. TUI toasts now fire for memory load / auto-capture / session-summary events — the previous blocker was a missing `variant` field on `/tui/show-toast` that returned 400 silently. Status file at `~/.config/opencode/.memory-status.json` keeps a live snapshot for the slash command and a future TUI sidebar consumer. Session-summary upsert on `session.idle` now deletes the previous per-session summary via `DELETE /api/memories/<hash>` before storing the new one, eliminating duplicate session-summary memories in the vector DB. `/api/health` no longer exposes backend metadata after [GHSA-73hc-m4hx-79pj](https://github.com/doobidoo/mcp-memory-service/security/advisories/GHSA-73hc-m4hx-79pj), so `/memory health` now hits `/api/health/detailed`. Ships a working Solid TUI sidebar widget (`opencode/memory-status-tui.tsx` + `opencode/build-tui-plugin.mjs` compiled via `babel-preset-solid`) that renders a "Memory" panel in OpenCode's sidebar. TUI plugins live in `~/.config/opencode/tui.json` (separate from server plugins in `opencode.json`) — see `opencode/README.md` for the install + config steps. Multi-project status corruption fix (per Gemini code review).

## [10.64.2] - 2026-05-23

### Fixed

- **fix(opencode): replace dead chat.message hook with event-based message.part.updated** ([#995](https://github.com/doobidoo/mcp-memory-service/pull/995)): OpenCode's plugin system never triggers `chat.message` — the hook type exists in `@opencode-ai/plugin` but there is no `trigger()` call site in the OpenCode server source. Replaced with `event` hook listening to `message.part.updated` bus events which carry full text content. Also fixes TLS: uses `node:https.Agent` with `rejectUnauthorized: false` because Bun's `fetch()` ignores `NODE_TLS_REJECT_UNAUTHORIZED` at runtime against self-signed certs. Dual export format (V1 `export default {id, server}` + legacy `export const`) for maximum loader compatibility.

### Added

- **feat(harvest): LLM-based pattern discovery script for locale plugins** ([#992](https://github.com/doobidoo/mcp-memory-service/pull/992), closes [#909](https://github.com/doobidoo/mcp-memory-service/issues/909)): New `scripts/maintenance/discover_harvest_patterns.py` — a one-shot CLI tool that analyzes low-yield harvest sessions (<3 matches from ≥50 messages) and proposes new regex patterns via an optional LLM (Groq or OpenAI-compatible API). Outputs candidate patterns as YAML to `patterns/auto_generated/{locale}.yaml`, matching the existing locale plugin schema. Includes regex validation and plain-text rejection. See `scripts/maintenance/README.md` for usage.

### Changed

- **feat(opencode): port Claude Code hooks — auto-capture, session-end write-back, harvest** — Ported Claude Code hook capabilities into the OpenCode in-process plugin. Memory retrieval on session start, auto-capture via pattern detection (#skip/#remember overrides), session-end analysis + summary storage, and optional harvest (POST /api/harvest). Hook architecture: `event` (bus events) + `experimental.chat.system.transform` (memory injection) + `experimental.session.compacting` (context preservation). Config sections: `autoCapture`, `sessionEnd`, `harvest`. (Follow-up in [#995](https://github.com/doobidoo/mcp-memory-service/pull/995) replaced `chat.message` with `message.part.updated` bus event.)

### Maintenance

- **chore(deps): upgrade transitive dependencies** — `uv sync --upgrade` updated attrs, propcache, yarl, starlette, scikit-learn, scipy, zeroconf, and others to latest compatible versions.
- **chore(docs): archive stale design plans** — Moved 7 design documents from `docs/plans/` to `docs/archive/` (Jan–Apr 2026). No content changes.
- **chore(git): install and configure Git LFS** — 29 video assets track via Git LFS. Run `git lfs pull` after cloning to retrieve binary content.
- **chore(git): prune 24 stale local and 5 remote branches** — Cleaned up branches from merged PRs that were squash-merged and not deleted.

## [10.64.1] - 2026-05-23

### Fixed

- **fix(consolidation): raise association confidence threshold to 0.5** ([#991](https://github.com/doobidoo/mcp-memory-service/pull/991)): Increases the minimum confidence score for association discovery from the previous default to 0.5, reducing false-positive graph edges during incremental consolidation runs.
- **fix(consolidation): advance last_run_at on incremental timeout** ([#989](https://github.com/doobidoo/mcp-memory-service/pull/989), closes [#986](https://github.com/doobidoo/mcp-memory-service/issues/986)): When the 10-second timeout fires during an incremental consolidation, `last_run_at` is now still advanced so the next run picks up where this one left off instead of re-processing the same window. Fixes a user-facing regression introduced in v10.64.0.
- **fix(oauth): remove offline_access from PRM scopes_supported per SEP-2207** ([#990](https://github.com/doobidoo/mcp-memory-service/pull/990)): Removes `offline_access` from the `scopes_supported` field in OAuth provider metadata (PRM endpoint) to comply with SEP-2207, which mandates that refresh tokens require explicit user authorization rather than being advertised as a default capability.
- **fix(consolidation): tighten temporal_proximity to 7-day window** ([#988](https://github.com/doobidoo/mcp-memory-service/pull/988)): Reduces the temporal proximity window for association discovery from 14 to 7 days, making the consolidation more conservative about linking temporally-distant memories.

### Maintenance

- **chore: gitignore graphify-out and scheduled_tasks.lock** (commit dcbfc4ee): Adds generated graph output directory and scheduled task lock file to `.gitignore`.

## [10.64.0] - 2026-05-22

### Added

- **feat(consolidation): incremental time horizon for `memory_consolidate`** ([#985](https://github.com/doobidoo/mcp-memory-service/pull/985), closes [#983](https://github.com/doobidoo/mcp-memory-service/issues/983), @filhocf): New `time_horizon="incremental"` mode processes only memories created since the last consolidation run, enabling safe invocation from session Stop hooks with bounded latency. Uses a DB-based atomic lock (`BEGIN IMMEDIATE` + `locked` column) to prevent concurrent runs across multiple processes. Enforces a 10-second timeout via `asyncio.wait_for` at the handler level. Skips decay and forgetting phases (those remain on monthly/yearly horizons); runs clustering, compression, and association discovery on the incremental window. Bootstraps with a 24-hour window on first run, then advances a `created_at > last_run_at` cursor. New `consolidation/run_tracker.py` module tracks run state. 15 new unit tests added. Relates to RFC [#732](https://github.com/doobidoo/mcp-memory-service/issues/732).
- **docs(research): contradiction resolution approaches reference** ([#984](https://github.com/doobidoo/mcp-memory-service/pull/984), @rudi193-cmd / Sean Campbell): New `docs/research/contradiction-resolution-approaches.md` — a system-neutral survey of invalidation models, detection mechanisms, and a decision guide for implementors, written in support of RFC #732.

### Fixed

- **fix(web): repair `GET /api/quality/trends` AttributeError** ([#982](https://github.com/doobidoo/mcp-memory-service/pull/982), closes [#981](https://github.com/doobidoo/mcp-memory-service/issues/981), reported by @TonbiLX): The endpoint raised a 500 on every storage backend due to two stacked bugs: `recall_by_timeframe` is a server-tool handler, not a storage method, and `search_all_memories` has never existed on the storage interface. Fixed by replacing both with `get_memories_by_time_range` using a DB-side BETWEEN filter. Quality trends endpoint now returns correct data.

### Maintenance

- **chore: migrate binaries to Git LFS + remove generated statistics** ([e08e606c](https://github.com/doobidoo/mcp-memory-service/commit/e08e606c)): Binary assets moved to Git LFS; generated statistics files removed from version control.
- **chore: remove stale archive directories** ([14c742ff](https://github.com/doobidoo/mcp-memory-service/commit/14c742ff)): Deleted obsolete archive directories that accumulated in the repository.
- **fix(docs): remove dead links to deleted archive files** ([bde77499](https://github.com/doobidoo/mcp-memory-service/commit/bde77499)): Documentation links pointing to the removed archive files cleaned up.

## [10.63.0] - 2026-05-20

### Added

- **feat(milvus): low-priority optional overrides — completes Issue #888** ([#978](https://github.com/doobidoo/mcp-memory-service/pull/978), closes [#888](https://github.com/doobidoo/mcp-memory-service/issues/888), @henry201605): Implements the final 4 native Milvus overrides to fully complete Issue #888. `search_by_tag_chronological` pushes tag filter + `sort_desc_key=created_at` to Milvus via `_query_memories` (replaces base-class fetch-all-then-sort fallback, supports pagination). `count_memories_by_tag` uses Milvus `count(*)` query with tag filter (replaces fetch-all-then-len fallback). `is_deleted` checks `metadata.deleted_at` field (returns False if memory not found). `purge_deleted` queries memories with `created_at <= cutoff`, filters those with `deleted_at` in metadata, and hard-deletes tombstones. 17 new mock-based unit tests across 4 test classes.

### Fixed

- **fix(harvest): support Kiro CLI `AssistantMessage` kind + raise system-content threshold to 10k** ([#979](https://github.com/doobidoo/mcp-memory-service/pull/979), closes [#972](https://github.com/doobidoo/mcp-memory-service/issues/972), @filhocf): Adds `"AssistantMessage": "assistant"` to `KIRO_KIND_MAP` so Kiro CLI assistant messages (which use this kind, not `Response`) are correctly parsed. Removes the redundant `len(text) > 2000` filter in `_is_system_content` (already capped at `MAX_CANDIDATE_CONTENT_LENGTH = 500` in extractor). Result: parse yield increases from 1 candidate per 71 messages to 36 candidates per 373 messages.

## [10.62.0] - 2026-05-20

### Added

- **feat(milvus): native `search_memories`, `retrieve_with_quality_boost`, `recall_memory`** ([#970](https://github.com/doobidoo/mcp-memory-service/pull/970), part of [#888](https://github.com/doobidoo/mcp-memory-service/issues/888), @henry201605): Completes the medium-priority Milvus native method set. All three methods push filters to the Milvus server side — `search_memories` applies semantic similarity + tag/type/date filters in one ANN call, `retrieve_with_quality_boost` re-ranks by blending embedding similarity with stored quality scores, and `recall_memory` adds temporal recency weighting. Eliminates N round-trip fallbacks to the base class. 18 new mock-based unit tests in `tests/storage/test_milvus_search_methods.py`.

### Fixed

- **fix(hooks): parse Claude Code transcripts as JSONL with nested message** ([#971](https://github.com/doobidoo/mcp-memory-service/pull/971)): Claude Code transcript format changed from bare JSON objects to JSONL with a `message` wrapper. The auto-capture hook now parses each line as `JSON.parse(line).message ?? line` before extracting tool calls, restoring transcript-based memory capture for current Claude Code versions.

### Dependencies

- **chore(deps): bump actions/github-script from 7 to 9** ([#973](https://github.com/doobidoo/mcp-memory-service/pull/973)): GitHub Actions dependency update.
- **chore(deps): bump snok/container-retention-policy from 1 to 2** ([#974](https://github.com/doobidoo/mcp-memory-service/pull/974)): GitHub Actions dependency update.
- **chore(deps): bump actions/setup-python from 4 to 6** ([#975](https://github.com/doobidoo/mcp-memory-service/pull/975)): GitHub Actions dependency update.
- **chore(deps): bump uv group with 13 updates** ([#976](https://github.com/doobidoo/mcp-memory-service/pull/976)): Dependency maintenance update.

### Documentation

- **docs: modernize server commands to `memory` CLI** ([#969](https://github.com/doobidoo/mcp-memory-service/pull/969)): Sweep across 23 docs files replacing outdated/dead startup commands with the modern `memory` lifecycle CLI (`launch`, `server`, `restart`). Fixes broken refs (`python scripts/run_http_server.py` — wrong path; `./start_all_servers.sh`, `./stop_all_servers.sh`, `./status_servers.sh`, `python run_server.py` — no longer exist; `python -m src.mcp_memory_service.server` — invalid module path). Modernizes legacy patterns (`uv run memory server` → `memory launch` for HTTP or `memory server` for MCP stdio/Inspector; `python scripts/server/run_http_server.py` → `memory launch`; `./scripts/update_and_restart.sh` → `memory restart`). systemd `ExecStart=` paths, the `claude-hooks/PLUGIN.md` spawn fallback chain, and `python -m mcp_memory_service.server` for MCP stdio are intentionally preserved.

## [10.61.0] - 2026-05-19

### Added

- **feat(milvus): native `update_memory` and `update_memories_batch`** ([#966](https://github.com/doobidoo/mcp-memory-service/pull/966), part of [#888](https://github.com/doobidoo/mcp-memory-service/issues/888), @henry201605): Milvus backend now overrides `update_memory` (delegates to `update_memory_metadata` for a single-record update) and `update_memories_batch` (single batch fetch + batch embedding + single upsert — 1 round-trip instead of N per record). 15 new unit tests added.
- **feat(sse): Last-Event-ID replay on `/api/events` reconnect** ([#953](https://github.com/doobidoo/mcp-memory-service/pull/953)): Bounded ring buffer of recently broadcast events lets SSE clients resume after a transient disconnect per the standard EventSource resume header. Buffer size configurable via `MCP_SSE_REPLAY_BUFFER_SIZE` (default 1000, 0 disables). Replay outcome (`status: resumed` or `status: id_not_in_buffer`) is surfaced in the `connection_established` welcome event so clients can detect overflow and fall back to their own catch-up strategy. Connection-scoped events (welcome, close) and heartbeats are not buffered; filtered broadcasts are excluded to avoid expanding the original audience on replay.

## [10.60.2] - 2026-05-19

### Fixed

- **fix(milvus): replace ANN `search()` with brute-force `query()` in semantic dedup to fix growing-segment visibility on Milvus Lite** ([#964](https://github.com/doobidoo/mcp-memory-service/pull/964), closes [#938](https://github.com/doobidoo/mcp-memory-service/issues/938), @henry201605): Milvus Lite's ANN `search()` cannot find freshly inserted records in unsealed (growing) segments, causing the semantic deduplication check to silently miss near-duplicates. The fix replaces `search()` with `query(consistency_level="Strong")` + client-side cosine similarity computed from the pre-stored normalized embedding and a pre-computed query norm, restoring correct deduplication behaviour on Milvus Lite.

## [10.60.1] - 2026-05-19

### Fixed

- **fix(milvus): add missing `tag_match` param to `get_all_memories`/`count_all_memories`** ([#958](https://github.com/doobidoo/mcp-memory-service/pull/958), @henry201605): Both methods were missing the `tag_match` parameter present in other backends, causing AND/OR tag filtering to be silently ignored in Milvus deployments.
- **fix(hooks): apply protocol-correct port fallback to `session-end.js` `triggerQualityEvaluation`** ([#960](https://github.com/doobidoo/mcp-memory-service/pull/960), fixes [#957](https://github.com/doobidoo/mcp-memory-service/issues/957)): `session-end.js` was not updated alongside the `memory-client.js`/`memory-retrieval.js` fix from PR #952. Applies the same protocol-correct port resolution (omit port for `https://` or `http://` standard ports) to `triggerQualityEvaluation`, restoring hook functionality for Cloudflare Tunnel and reverse proxy deployments.
- **fix(consolidation): repair broken contradiction detection** ([#961](https://github.com/doobidoo/mcp-memory-service/pull/961), fixes [#959](https://github.com/doobidoo/mcp-memory-service/issues/959)): Three bugs in `contradictions.py` caused the detection module to fail silently on every invocation: (1) `list_memories()` replaced by correct `get_all_memories()` call, (2) dataclass attribute access switched from `metadata.get()` dict-style to direct field access (`memory.tags`, `memory.memory_type`), (3) `search_memories()` parameter name and return-type handling corrected. Module now executes as designed.

## [10.60.0] - 2026-05-18

### Added

- **feat(consolidation): temporal contradiction detection via embedding similarity band** ([#949](https://github.com/doobidoo/mcp-memory-service/pull/949), @filhocf): New module `src/mcp_memory_service/consolidation/contradictions.py`. Detects contradictions using a similarity band of 0.4–0.75 (too similar to be independent facts, too different to be duplicates). Emits a `CONTRADICTED_BY` graph edge and sets `superseded_by` on the older memory. Opt-in via `MCP_CONTRADICTION_DETECTION_ENABLED=true` and `MCP_CONTRADICTION_ON_STORE=true`. Integrated as Step 7 in `handlers/quality.py` maintain flow. 8 new tests in `tests/consolidation/test_contradictions.py`.
- **feat(benchmarks): mem0 adapter — tested end-to-end with cloud API** ([#954](https://github.com/doobidoo/mcp-memory-service/pull/954), @filhocf): Adds `scripts/benchmarks/adapters/` with an abstract `BenchmarkAdapter` base class and a concrete `Mem0Adapter` implementation that wraps the mem0 cloud API. Validated end-to-end with the mem0 cloud service. Provides a foundation for systematic latency/quality comparisons between mcp-memory-service and alternative memory backends.

### Fixed

- **fix(milvus): instance-level graph cache + filter superseded in retrieve** ([#948](https://github.com/doobidoo/mcp-memory-service/pull/948), @henry201605): Replaces the class-variable `_graph_storage_cache` with an instance attribute protected by double-checked locking, preventing cross-instance contamination in tests. `retrieve()` now filters out `superseded_by` memories before trimming results to match the sqlite_vec behavior.
- **fix(hooks): use protocol-correct default port for standard HTTPS/HTTP URLs** ([#952](https://github.com/doobidoo/mcp-memory-service/pull/952), fixes [#950](https://github.com/doobidoo/mcp-memory-service/issues/950)): `memory-client.js` and `memory-retrieval.js` used `url.port || 8443` (or `|| 8080`) as the default port. For standard `https://` URLs (e.g. Cloudflare Tunnel, reverse proxy) `url.port` is empty string — causing the fallback to always trigger and producing `https://host:8443/...` instead of the correct portless URL. Fix: use the protocol's default port (`443` for https, `80` for http) when `url.port` is absent, and omit the port from the constructed URL if it matches the protocol default. Resolves broken hook connectivity for all Cloudflare Tunnel and reverse proxy deployments.

## [10.59.2] - 2026-05-17

### Fixed

- **fix(oauth): use AnyUrl for redirect_uri in AuthorizationRequest and TokenRequest** ([#942](https://github.com/doobidoo/mcp-memory-service/issues/942), reported by @tkislan): `HttpUrl` only accepts `http`/`https` — `cursor://`, `vscode://`, `vscode-insiders://` were silently rejected by Pydantic before reaching the `ALLOWED_SCHEMES` whitelist in `registration.py`, making the scheme addition in v10.59.0 a no-op in practice. Fixed: `redirect_uri` fields in `AuthorizationRequest` and `TokenRequest` changed from `Optional[HttpUrl]` to `Optional[AnyUrl]` in `src/mcp_memory_service/web/oauth/models.py`. `ErrorResponse.error_uri` keeps `HttpUrl`. 8 regression tests added in `tests/unit/test_oauth_native_clients.py`.

## [10.59.1] - 2026-05-17

### Fixed

- **fix(oauth): reflect OAuth state parameter verbatim per RFC 6749 §4.1.2** ([#944](https://github.com/doobidoo/mcp-memory-service/pull/944), @tkislan): `_sanitize_state()` stripped non-`[A-Za-z0-9-_.]` characters and truncated to 128 chars before reflecting `state` back to the client. RFC 6749 §4.1.2 requires returning `state` exactly as received. This broke Cursor OAuth (base64url padding `=`, JWTs, values >128 chars all got mangled). Fix: remove `_sanitize_state()` entirely and reflect `state` verbatim. 5 parametrized regression tests added in `tests/unit/test_oauth_native_clients.py`.

## [10.59.0] - 2026-05-16

### Added

- **feat(oauth): file-based PEM key loading via `MCP_OAUTH_PRIVATE_KEY_PATH` / `MCP_OAUTH_PUBLIC_KEY_PATH`** ([#926](https://github.com/doobidoo/mcp-memory-service/pull/926), co-authored by aria-inboxia): New `_load_pem_from_env()` helper in `config.py` reads PEM content from a file path when the corresponding `_PATH` env var is set. Inline env vars continue to take precedence. When a `_PATH` var is set but the file cannot be read, startup aborts with `ValueError` — fail-hard prevents silent JWT invalidation on restart. 6 unit tests added in `tests/test_config.py`.
- **feat(oauth): allow `cursor`, `vscode`, `vscode-insiders` as OAuth redirect URI schemes** ([#942](https://github.com/doobidoo/mcp-memory-service/pull/942), co-authored by tkislan): `src/mcp_memory_service/web/oauth/registration.py` now accepts IDE deep-link schemes (`cursor://`, `vscode://`, `vscode-insiders://`) as valid OAuth redirect URIs, enabling OAuth callbacks for Cursor and VS Code extensions.

### Fixed

- **fix(hooks): symmetric project-affinity check in `memory-scorer.js`** ([#941](https://github.com/doobidoo/mcp-memory-service/issues/941), reported by minecraft-mattsource): Added `projectName.includes(tag)` as the inverse check so short memory tags (e.g. `wing:hoi4`) are matched when the project name is a superset (e.g. `hoi4coach`). Previously all memories were zeroed by the affinity filter in this case.

## [10.58.0] - 2026-05-16

### Added

- **feat(insights): configurable tag exclusion, metadata heuristic, and acknowledgement flow** ([#939](https://github.com/doobidoo/mcp-memory-service/pull/939), discussion [#897](https://github.com/doobidoo/mcp-memory-service/discussions/897)): Three improvements to the InsightGenerator based on real-corpus observations. (1) **`MCP_INSIGHT_EXCLUDE_TAGS`** env var — comma-separated list of tags to exclude from gap detection in addition to the built-in set (`conflict:unresolved`, `automated`, `__test__`, `temporary`, `processed`, `auto-generated`, `insight-card`). Example: `MCP_INSIGHT_EXCLUDE_TAGS=ci,radar`. (2) **Automated-type heuristic** — gap detection is skipped for tags where >90% of memories have an automated `memory_type` (`session`, `auto-generated`, `temporary`), catching status markers not in the exclusion list. Normal types like `observation` are not treated as automated. (3) **Insight card acknowledgement** — tagging an insight card with `acknowledged` causes `store_insights` to materialise a stable sentinel (hash independent of source memories) so the card is never regenerated, even if the original card is later deleted. 8 new tests covering all three paths.
- **feat(harvest): locale-based pattern plugins for multilingual extraction** ([#935](https://github.com/doobidoo/mcp-memory-service/pull/935), @filhocf): Replaces hardcoded English regex in the harvest extractor with a YAML-based pattern system. Patterns are loaded at startup via `HARVEST_LOCALE` env var (default: `"en"`, backward compatible). New files: `harvest/patterns/__init__.py` (loader with additive locale merging), `harvest/patterns/en.yaml`, `harvest/patterns/pt_BR.yaml` (Portuguese), `harvest/patterns/de.yaml` (German). `PatternExtractor` now stores patterns as `self._patterns` (instance-level). Unknown locales log a warning and are skipped. Non-English users see up to 8x improvement in harvest candidates. Closes [#908](https://github.com/doobidoo/mcp-memory-service/issues/908).
- **feat(plugin): smart-tagger example plugin — auto-tagging + mistake-note boost** ([#932](https://github.com/doobidoo/mcp-memory-service/pull/932), @filhocf): Second reference plugin in `examples/plugin-smart-tagger/`, alongside `plugin-audit-log`. Uses the `mcp_memory_service.plugins` entry-point mechanism with `on_store` (auto-tags content by regex: decision, bug, convention, database, infra, frontend, backend) and `on_retrieve` hooks (boosts score for `mistake-note`/`error-replay` tagged memories). Configurable via `MCP_PLUGIN_SMART_TAGGER_ENABLED` (default: `true`) and `MCP_PLUGIN_SMART_TAGGER_BOOST` (default: `0.15`). No external dependencies.

### Fixed

- **fix(milvus): deduplicate `_drain_graph_edges` against Milvus Lite double-batch bug** (commit 6f7e1f82): `_drain_graph_edges` (used by `get_memory_connections`) had the same QueryIterator last-batch duplication issue as `_drain_query_iterator`. Added `seen_ids` set and `"id"` to `output_fields` so graph edges are correctly deduplicated. Fixes `test_get_memory_connections_with_graph_data`.
- **fix(milvus): use `consistency_level="Session"` in semantic-dedup ANN search** (commit 6f7e1f82): Milvus's default `Bounded` consistency does not guarantee that a memory stored earlier in the same session is visible to an immediately following `search()`. `_check_semantic_duplicate` now passes `consistency_level="Session"` so near-duplicates are reliably detected. Fixes `test_semantic_dedup_blocks_near_duplicate`.
- **fix(triage): use existing `daily-triage` label; create missing `automated` label** (commit 6f7e1f82): `triage_discussions.py` was passing `--label 'triage,automated'` to `gh issue create`, but neither label existed, causing the workflow to fail. Changed to `daily-triage` (already present) and created the `automated` label via API.
- **fix(milvus): deduplicate QueryIterator results to defend against Milvus Lite double-batch bug** (commit 96bfbd87): `_drain_query_iterator` now tracks seen primary-key `id` values and skips duplicate rows. Milvus Lite returns the last batch a second time before signalling end-of-data with an empty batch, causing `get_all_memories()`, `count_all_memories()`, and `query_memories()` to return inflated result sets. Fixes `test_get_all_memories_and_count`, `test_query_memories_returns_most_recent_first`, `test_query_memories_pagination`.
- **fix(milvus): remove server-side time filter from semantic-dedup ANN search** (commit 96bfbd87): Some Milvus Lite versions raise `Method not implemented` for filtered ANN searches. `_check_semantic_duplicate` now issues an unfiltered `limit=10` ANN search and applies the time-window cut-off on the client over the returned results.
- **fix(ci): repair YAML parse error in `pr-contributor-welcome` workflow** (commit 96bfbd87): The welcome message was built with a JS template literal whose body lines started at column 0, terminating the YAML block scalar prematurely and causing GitHub to report a workflow file issue on every push. Replaced with a JS array `.join("\n")` so all content stays within the YAML block indentation.
- **fix(test): raise performance threshold to 500ms for CI stability** ([#939](https://github.com/doobidoo/mcp-memory-service/pull/939)): `test_api_search_by_tag_time_filter_performance` was using a 200ms threshold that was too tight for slow GitHub Actions runners. Raised to 500ms. Unrelated to feature changes.

## [10.57.3] - 2026-05-14

### Added

- **feat(milvus): last_accessed tracking via `_access` side-collection** ([#925](https://github.com/doobidoo/mcp-memory-service/pull/925), @henry201605): Implements a lightweight `{collection_name}_access` side-collection that records retrieve-hit timestamps. Fixes the Forgetting engine's `access_boost` (was always falling back to `updated_at`), fixes `count_all_memories(stale_days=N)` where `stale_days` was silently ignored, and fixes `memory_quality(action="maintain")` stale detection. `_touch_access()` is fire-and-forget via `asyncio.create_task` (non-blocking) with graceful degradation if the collection is unavailable. Closes [#923](https://github.com/doobidoo/mcp-memory-service/issues/923).

## [10.57.2] - 2026-05-14

### Fixed

- **fix(deps): pin pymilvus<3.0.0 to restore Milvus Docker CI** ([#921](https://github.com/doobidoo/mcp-memory-service/pull/921)): Added `<3.0.0` upper bound to the `pymilvus` dependency in `pyproject.toml` and re-locked to `2.6.13` in `uv.lock`. pymilvus 3.0.0 introduced breaking API changes that silently broke the Milvus Docker CI job when the dependency was upgraded. Full pymilvus 3.x migration is tracked in [#922](https://github.com/doobidoo/mcp-memory-service/issues/922).

## [10.57.1] - 2026-05-14

### Fixed

- **fix(sqlite): replace GLOB with LIKE ESCAPE for tag matching** ([#916](https://github.com/doobidoo/mcp-memory-service/pull/916)): Replaced `_escape_glob` with `_escape_like` in `sqlite_vec.py`. All 13 tag-filtering query sites migrated from `GLOB ?` to `LIKE ? ESCAPE '\'`, fixing fragility when tags contain `%`, `_`, or `\` characters. Closes [#914](https://github.com/doobidoo/mcp-memory-service/issues/914).
- **fix(milvus): compare values in structural change detection for `preserve_timestamps`** ([#918](https://github.com/doobidoo/mcp-memory-service/pull/918), @henry201605): In `_compute_update_timestamps()`, replaced key-presence checks with value comparisons. Prevents consolidation runs from incorrectly bumping `updated_at` for all memories and fixes the Forgetting engine's `access_boost` fallback logic on Milvus.

## [10.57.0] - 2026-05-13

### Added

- **`tag_match` parameter for `memory_list` MCP tool** ([#904](https://github.com/doobidoo/mcp-memory-service/pull/904), @filhocf): Extends AND/OR tag filtering to `memory_list`, harmonizing it with `memory_search` and `memory_delete`. Accepts `tag_match: "any"` (OR, default — existing behavior unchanged) or `tag_match: "all"` (AND — only memories matching every supplied tag are returned). Implemented across `server_impl.py`, `server/handlers/memory.py`, REST API, and all three storage backends (sqlite_vec, cloudflare, hybrid).
- **Automatic chunking for `memory_store_session`** ([#912](https://github.com/doobidoo/mcp-memory-service/pull/912), @filhocf): Long sessions stored via `memory_store_session` are now automatically split at turn boundaries (lines starting with `User:`, `Assistant:`, `Human:`, `AI:`, `You:`, `Bot:`). Configure with `SESSION_CHUNK_SIZE` env var (default: 1500 chars, set to 0 to disable). Each chunk is tagged `chunk:N/M` for sequential retrieval. Fully backward compatible — short sessions are stored as a single memory with no change in behavior.

### Fixed

- **CI: guard `pr-contributor-welcome` against non-PR event triggers** (commit b42cf004): Added `github.event_name == 'pull_request_target'` guard to the contributor-welcome workflow to prevent crashes when triggered by push events.

## [10.56.3] - 2026-05-13

### Fixed

- **feat(milvus): implement `get_memory_connections()` via graph collection** ([#907](https://github.com/doobidoo/mcp-memory-service/pull/907), @henry201605): `MilvusMemoryStorage.get_memory_connections()` was a stub returning `{}`, meaning hub memories had no protection from archival in the Forgetting engine's connection-based retention boost. Implemented using `QueryIterator` + `asyncio.to_thread` to drain all edges from the `{collection_name}_graph` collection. Adds 2 unit tests.
- **fix(quality): apply Gemini review suggestion for `MAINTAIN_SCAN_LIMIT` fallback**: Replaced `__import__('os')` with a standard `import os`, added `try/except ValueError` guard for invalid `MCP_MAINTAIN_SCAN_LIMIT` env values, and documented the DoS risk of uncapped values in a comment. Addresses a Gemini code-assist review comment on PR #902 that was missed before merge.

## [10.56.2] - 2026-05-12

### Fixed

- **fix(milvus): add missing `stale_days` param to `count_all_memories`** ([#901](https://github.com/doobidoo/mcp-memory-service/pull/901), @henry201605): `MilvusMemoryStorage.count_all_memories()` was missing the `stale_days: Optional[int] = None` parameter present on all other backends, causing a `TypeError` when callers passed this argument. The parameter is now accepted and silently ignored (Milvus has no `last_accessed` field).
- **fix(quality): graceful fallback for `MAINTAIN_SCAN_LIMIT` on stale server process**: Wrapped the `from ...config import MAINTAIN_SCAN_LIMIT, MCP_INSIGHT_CARDS_ENABLED` import in a `try/except ImportError` block. On in-place upgrades where the server process has a stale `sys.modules` cache, the import can fail; the handler now falls back to reading `MCP_MAINTAIN_SCAN_LIMIT` from the environment (default: 2000) so maintain cycles continue working without a full server restart.

## [10.56.1] - 2026-05-12

### Fixed

- **fix(session): pass `session_id` as `conversation_id` to bypass semantic dedup** ([#898](https://github.com/doobidoo/mcp-memory-service/pull/898), @henry201605): `memory_store_session` calls were incorrectly blocked by semantic deduplication against topically-similar atomic memories — a category error (session logs vs atomic facts). Fixed by setting `skip_dedup = bool(conversation_id) or (memory_type == "session")` in `memory_service.store_memory()`.
- **fix(maintain): hoist `get_all_memories()` and `scan_slice` before Steps 5 & 6** (addresses code review on [#899](https://github.com/doobidoo/mcp-memory-service/pull/899)): Eliminates a duplicate DB call and a latent `NameError` where `MAINTAIN_SCAN_LIMIT` was only defined inside Step 5's try block and would have raised `NameError` in Step 6 if Step 5 failed before reaching the import.

## [10.56.0] - 2026-05-12

### Added

- **`MCP_MAINTAIN_SCAN_LIMIT` env var** (default: 2000, 0 = unlimited): Controls how many memories are scanned per maintain cycle for entity extraction (Step 5) and insight card generation (Step 6). Previously hardcoded to 500 — large deployments can now tune or remove the cap entirely.

### Fixed

- **InsightGenerator gap detector skips metadata/status tags**: The `_detect_gaps` method now ignores tags that are operational markers rather than knowledge domains (`conflict:unresolved`, `automated`, `__test__`, `temporary`, `processed`, `auto-generated`, `insight-card`), eliminating false-positive "Decision gap" insight cards for these system tags.

## [10.55.2] - 2026-05-12

### Fixed

- **fix(insights): handle None memory\_type and tags in InsightGenerator sort**: Fixed `TypeError: '<' not supported between instances of 'str' and 'NoneType'` in `InsightGenerator` when memories have `None` values for `memory_type` or `tags` fields. `dict.get(key, default)` does not fall back to the default when the key is present with a `None` value; fixed with `or ""` / `or []` idiom. Step 6 (Insight Cards) in the `maintain` cycle now runs without errors.

## [10.55.1] - 2026-05-11

### Fixed

- **`maintain` Step 5: entity links always 0 due to wrong graph accessor** ([#895](https://github.com/doobidoo/mcp-memory-service/pull/895)): `quality.py` Step 5 checked `storage.graph`, which is never set on storage objects, so `links_stored` was always `0` even when `entities_found > 0`. Fixed by using `get_graph_storage()` — the same accessor pattern used by all other graph handlers.

## [10.55.0] - 2026-05-11

### Added

- **Entity extraction and memory-entity linking** ([#868](https://github.com/doobidoo/mcp-memory-service/pull/868), @filhocf): Phase 2 of the #732 reasoning roadmap. Introduces `EntityExtractor` that detects @mentions, #tags, URLs, and file paths inside memory content. `memory_search` gains an `entity` filter parameter for targeted retrieval; `memory_graph` gains `action="extract_entities"` to surface entities from a memory. Entity extraction also runs as Step 5 in the `maintain` consolidation cycle, continuously indexing entities from new memories.

- **Insight Cards — automated pattern/trend/gap detection** ([#869](https://github.com/doobidoo/mcp-memory-service/pull/869), @filhocf): Phase 3 of the #732 reasoning roadmap. Adds `InsightGenerator` that analyses the memory corpus and produces three insight types: patterns (recurring knowledge clusters), trends (frequency changes over time), and gaps (under-represented topic areas). Runs as Step 6 in the `maintain` consolidation cycle. Opt-in via `MCP_INSIGHT_CARDS_ENABLED` (default: `false`) to avoid performance impact on existing deployments.

### Changed

- **Bump urllib3 2.6.3 → 2.7.0** ([#893](https://github.com/doobidoo/mcp-memory-service/pull/893)): Routine dependency update.

## [10.54.0] - 2026-05-10

### Added

- **`tag_match` parameter for `memory_search` MCP tool** ([#890](https://github.com/doobidoo/mcp-memory-service/pull/890), @filhocf, closes [#889](https://github.com/doobidoo/mcp-memory-service/issues/889)): Extends the AND/OR tag filtering already present in `memory_delete` to the `memory_search` tool. Accepts `tag_match: "any"` (OR, default — existing behavior unchanged) or `tag_match: "all"` (AND — only memories matching every supplied tag are returned). Implemented across `server_impl.py`, `server/handlers/memory.py`, and `storage/base.py`.

## [10.53.0] - 2026-05-09

### Added

- **Milvus consolidation embedding hydration end-to-end** ([#885](https://github.com/doobidoo/mcp-memory-service/pull/885), @henry201605): Completes a 4-PR series (#872, #878, #881, #885) that fixes a production failure on Milvus-backed deployments where consolidation produced 0 clusters and 0 associations. Root cause: the `vector` column was dropped during bulk reads, leaving every `Memory` with `embedding=None`. `consolidator._get_memories_for_horizon` now passes `include_embeddings=True` to both `get_all_memories` and `get_memories_by_time_range`. Supporting changes: `sqlite_vec.get_memories_by_time_range` gains a conditional LEFT JOIN on `memory_embeddings`; `hybrid.py` forwards the kwarg to the primary backend; `cloudflare.py` accepts the kwarg on both methods (ignores it — vectors live in Vectorize); `milvus._coerce_vector` now explicitly rejects `str`/`bytes`/`dict` types and `_log_hydration_stats` receives a pre-computed count for O(n) efficiency. Covered by 24 unit tests (`test_milvus_hydration.py`) and 5 Milvus Lite integration tests (`test_milvus_consolidation.py`).

### Security

- **Bump GitPython 3.1.47 → 3.1.50** ([#886](https://github.com/doobidoo/mcp-memory-service/pull/886)): Resolves 3 high-severity vulnerabilities in transitive dependency (`wandb → GitPython`): path traversal allowing arbitrary file write/delete outside the repository ([GHSA-7545-fcxq-7j24](https://github.com/advisories/GHSA-7545-fcxq-7j24)), newline injection in `config_writer().set_value()` enabling RCE via `core.hooksPath` ([GHSA-v87r-6q3f-2j67](https://github.com/advisories/GHSA-v87r-6q3f-2j67)), and newline injection in `config_writer()` section parameter bypassing the prior CVE patch ([GHSA-mv93-w799-cj2w](https://github.com/advisories/GHSA-mv93-w799-cj2w)).

## [10.52.0] - 2026-05-08

### Added

- **Cascading search fallback when semantic results are sparse** ([#883](https://github.com/doobidoo/mcp-memory-service/pull/883), @filhocf, closes [#873](https://github.com/doobidoo/mcp-memory-service/issues/873)): Adds a two-tier fallback to `retrieve_memories` for deployments where vector similarity produces fewer results than requested. When enabled (`fallback=True`, opt-in), the system first attempts a BM25 exact-match pass over stored content, then a tag-intersection pass, and merges de-duplicated results up to `n_results`. Default is `fallback=False` so existing callers are unaffected.

### Changed

- **`MemoryStorage` ABC — `include_embeddings` parameter on bulk-read methods** ([#881](https://github.com/doobidoo/mcp-memory-service/pull/881), @henry201605): `get_all_memories` and `get_memories_by_time_range` in the base class (and all concrete backends) now accept `include_embeddings: bool = False`. When `True`, raw embedding vectors are hydrated into the returned `Memory` objects, enabling consolidation pipelines that need embedding data without a separate fetch. Default preserves existing behaviour for all callers.

### Fixed

- **CI fork-PR label/comment automation** ([#882](https://github.com/doobidoo/mcp-memory-service/pull/882)): Workflow triggers that write labels or post comments now use `pull_request_target` instead of `pull_request`, resolving `403` read-only-token failures that broke automation for all fork-originated PRs.

## [10.51.3] - 2026-05-08

### Added

- **Versioned memory update via `memory_update` tool** ([#865](https://github.com/doobidoo/mcp-memory-service/pull/865), @filhocf): Adds `versioned: bool = False` parameter to the `memory_update` MCP tool. When `True`, routes through `update_memory_versioned()` in sqlite_vec, storing `superseded_by` in the replaced memory's metadata for a full audit trail. Returns an explicit error message on backends that do not support versioning.
- **Transitive inference and relationship suggestions in `memory_graph`** ([#866](https://github.com/doobidoo/mcp-memory-service/pull/866), @filhocf): Wires `infer` and `suggest` actions into the `memory_graph` MCP tool. `infer_transitive` computes the transitive closure of a starting node using a recursive CTE in `GraphStorage` (database-side traversal, no Python BFS), keeping large graph queries fast. `suggest_relationships` proposes new edges based on semantic proximity of existing associations.

## [10.51.2] - 2026-05-08

### Fixed

- **OAuth CORS preflight failures and missing resource_metadata** ([#877](https://github.com/doobidoo/mcp-memory-service/pull/877), @ghelleks): Resolves three bugs in the OAuth remote connector flow. CORS headers were missing on the `oauth_app` sub-application; `OPTIONS` requests to `/mcp` were not handled, blocking browser-based preflight checks; and `WWW-Authenticate` headers lacked the `resource_metadata` field required by RFC 9728, causing Remote MCP clients to fail authentication discovery. Fixes issue [#876](https://github.com/doobidoo/mcp-memory-service/issues/876).
- **Milvus consolidation returning 0 clusters/associations** ([#878](https://github.com/doobidoo/mcp-memory-service/pull/878), @henry201605): Adds `include_embedding: bool = False` opt-in parameter to Milvus read paths (`retrieve_memory`, `list_memories`). When `True`, raw embedding vectors are returned alongside memory data, enabling the consolidation pipeline to access embeddings during clustering and association discovery. Fixes consolidation silently returning 0 clusters and 0 associations on Milvus deployments.

## [10.51.1] - 2026-05-07

### Fixed

- **Milvus consolidation failure** ([#872](https://github.com/doobidoo/mcp-memory-service/pull/872), @henry201605): Adds `delete_memory(hash) -> bool` alias to `MilvusMemoryStorage`. Without this method, `memory_consolidate` silently failed on the Milvus backend during Compression (stage 4) and Controlled Forgetting (stage 5) with `AttributeError`. No behaviour change for other backends.

## [10.51.0] - 2026-05-07

### Added

- **Plugin fire points wired into MemoryService lifecycle** ([#864](https://github.com/doobidoo/mcp-memory-service/pull/864), @filhocf): Connects the plugin hook scaffolding (introduced in v10.50.0, PR #856) to actual lifecycle events in `MemoryService`. The four hooks — `on_store`, `on_delete`, `on_retrieve`, and `on_consolidate` — are now invoked at the appropriate call sites. Third-party plugins registered via `entry_points` will receive live events from this release onward.
- **`GET /api/types` endpoint + dynamic type dropdowns in dashboard** ([#863](https://github.com/doobidoo/mcp-memory-service/pull/863), @filhocf): New REST endpoint returns all valid memory types (built-in + custom types from `MCP_CUSTOM_MEMORY_TYPES`). The web dashboard type filter and store-form dropdowns are now populated dynamically from this endpoint instead of being hardcoded, so custom ontology entries appear automatically in the UI.
- **Audit-log example plugin** ([#867](https://github.com/doobidoo/mcp-memory-service/pull/867), @filhocf): Reference implementation in `examples/plugins/audit_log/` demonstrating all four lifecycle hooks. Shows how to write, package, and install a plugin using `entry_points` discovery. Serves as living documentation for the plugin API.

## [10.50.0] - 2026-05-06

### Added

- **Plugin hook scaffolding** ([#856](https://github.com/doobidoo/mcp-memory-service/pull/856), @filhocf, refs [#732](https://github.com/doobidoo/mcp-memory-service/issues/732)): Introduces the plugin extension API for `mcp-memory-service`. Four lifecycle hooks are defined — `on_store`, `on_delete`, `on_retrieve`, and `on_consolidate` — with `entry_points` discovery so third-party packages can register hooks without modifying core. This is pure scaffolding; fire points will be wired into `MemoryService` in a follow-up PR. Enables the ecosystem extensibility roadmap item from canonical issue #732.

### Changed

- **Dependency bumps** (PRs [#858](https://github.com/doobidoo/mcp-memory-service/pull/858), [#859](https://github.com/doobidoo/mcp-memory-service/pull/859), [#860](https://github.com/doobidoo/mcp-memory-service/pull/860), [#861](https://github.com/doobidoo/mcp-memory-service/pull/861)):
  - `actions/attest-build-provenance` 1 → 4
  - `github/codeql-action` 3 → 4
  - `hadolint/hadolint-action` 3.1.0 → 3.3.0
  - `authlib` 1.7.0 → 1.7.1, `cryptography` 47 → 48, `torch` 2.10 → 2.11, `setuptools` 82 → 81 (uv group bump, 905 tests validated)

## [10.49.4] - 2026-05-05

### Fixed

- **[#853] Mistake-notes survive consolidation**: `_is_protected_memory()` in [`consolidation/base.py`](src/mcp_memory_service/consolidation/base.py) now shields memories with `memory_type='mistake'` and `failure_count >= 3` from decay and forgetting passes. High-value error-replay records no longer vanish during scheduled consolidation. 10 new tests in `tests/consolidation/test_mistake_lifecycle.py`. Closes #853. (PR #854, @filhocf)

## [10.49.3] - 2026-05-05

### Fixed

- **[#847] OpenCode plugin API path and payload corrected**: The plugin was calling `/api/memories/search` (HTTP 405) instead of `/api/search`, and sending `limit` instead of `n_results` in the request body (per `SemanticSearchRequest` schema). Both issues caused all OpenCode memory searches to fail silently. Fix applied in PR #850. Closes #847.
- **[#847] OpenCode plugin tag filter now enforced client-side**: `/api/search` ignores the `tags` field server-side, so project-scoped searches were returning unfiltered results. The plugin now over-fetches (`max(limit * 4, 20)`) when tags are present and filters client-side by tag intersection before trimming to the requested limit. Fix applied in PR #849 (Gemini review follow-up).
- **CI version-drift detection**: `scripts/ci/check_versions.sh` updated to skip landing-page version checks for PATCH releases, matching the documented release protocol that landing-page updates are MINOR/MAJOR only. (PR #850)

## [10.49.2] - 2026-05-05

### Fixed

- **[#842] Custom base types with empty subtype lists were silently dropped**: `_load_custom_types_from_config` in [`models/ontology.py`](src/mcp_memory_service/models/ontology.py) guarded registration with `if valid_subtypes:`, so a type declared as `MCP_CUSTOM_MEMORY_TYPES='{"foo": []}'` — the exact form documented in the v10.49.1 coercion warning and in the `memory_store` tool description — was never added to the ontology. The validator never saw `foo`, so `Memory.__post_init__` kept coercing it to `"observation"` even after the user had correctly configured the env var. Fix: register the base type unconditionally; emit a warning only when subtypes were supplied but all failed validation. Two regression tests added. Closes #842. (PR #846)

## [10.49.1] - 2026-05-05

### Fixed

- **[#842 / #843] `memory_type` ontology coercion was invisible to callers**: When a user passed an unknown `memory_type` (e.g. `"foo"`), `Memory.__post_init__` silently rewrote it to `"observation"` and only logged a warning. The MCP/HTTP store responses still reported `success`, so the caller had no way to detect the rewrite — subsequent `memory_list` queries filtered on the original type returned 0 results and looked like a broken filter (#842). Fix: both the MCP `memory_store` handler ([`server/handlers/memory.py`](src/mcp_memory_service/server/handlers/memory.py)) and the HTTP `POST /memories` endpoint ([`web/api/memories.py`](src/mcp_memory_service/web/api/memories.py)) now compare the requested vs. effective `memory_type` and append a visible warning to the response when they diverge, including a hint to register the type via `MCP_CUSTOM_MEMORY_TYPES`. The default `"note"` (applied when the caller omits `type`) does not trigger a warning. Tool description for `memory_store` updated to enumerate the built-in base types and link to the new ontology guide. Closes #843.
- **[#797] `/api/quality/memories/{hash}/evaluate` self-relevance loop returned 1.0 for everything**: When no request body was supplied, the endpoint defaulted the relevance query to the memory's own first 200 chars, collapsing the relevance prompt to "rate how relevant X is to X" — which any LLM scores at the ceiling. All `openai-compatible` AI tier evaluations on v10.45.0+ deployments returned `ai_score: 1.0` regardless of memory quality. Fix: pass an empty query through when none is supplied, so `_create_scoring_prompt` takes the absolute-quality branch which produces a calibrated 0.0–1.0 score with proper discrimination. Reported with full reproducer in #797. (PR #839)
- **[#797] `gpt-5.x` family rejected from openai-compatible quality scorer**: `_score_with_openai_compatible` hardcoded `max_tokens=50` and `temperature=0.1`, both of which OpenAI's `gpt-5.x` family rejects with HTTP 400 ("Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead"). The AI tier silently fell through to `implicit_signals`, so the provider _appeared_ to work but wasn't using the AI. Fix: branch on `model.startswith("gpt-5")` to use `max_completion_tokens=800` (sized for reasoning variants which spend ~200–400 tokens reasoning internally) and skip `temperature`. Non-gpt-5 models keep the original payload to preserve cost and determinism. Bug 2 reported and patched by @thewusman2025. 6 new tests in `tests/web/api/test_quality_evaluate.py` and `tests/test_openai_compat_quality.py`. Closes #797. (PR #839)

### Changed

- **`docs/deployment/production-guide.md` rewritten as a topology selector**: The previous version was a 56-line stub that hardcoded an example API key, referenced a non-existent `COMPLETE_SETUP_GUIDE.md`, and did not actually guide production deployments. The new version is a topology selector that routes readers to the correct concrete guide (Docker / dual-service / systemd / external-embeddings) plus a common production checklist (WAL pragma, API key generation, OAuth storage, health checks, backups, hybrid sync owner). Security: the example API key (also present in two `archive/` files where it is no longer load-bearing) was removed from the active doc. (PR #836, closes #835)

### Documentation

- **New: [`docs/memory-ontology.md`](docs/memory-ontology.md)**: Documents the built-in memory-type taxonomy (12 base types, ~60 subtypes), the rationale for ontology validation, the coercion warning surfaced in store responses, and the JSON format for `MCP_CUSTOM_MEMORY_TYPES`. Linked from the README documentation index and from the `memory_store` MCP tool description. `.env.example` expanded with concrete examples for the env var. (Issue #843)
- **Housekeeping audit follow-up — wave 1 + wave 2** (closes #823): Archived 19 historical/superseded `docs/` files to `docs/archive/` (5 phase-2 code-quality artifacts, 3 historical development docs, 3 phase reports, 2 superseded release notes, 4 planning artifacts, 2 one-time artifacts). Added 13 inbound links from `docs/README.md` for legitimate orphan guides (gemini integration, groq integrations, deployment guides, natural-memory-triggers, architecture & design). Two new sections added to the docs index: "Natural Memory Triggers" and "Architecture & Design". (PRs #831, #832)
- **Wiki cleanup**: TOC anchors fixed (commits `387db7f`, closes #824), macOS Intel link redirected to existing Platform Setup section (commit `80bdc17`, closes #825), Windows guide cluster consolidated into single `Windows-Hybrid-Setup.md` (closes #834), Cloudflare guide cluster consolidated by removing pre-hybrid `Cloudflare-Based-Multi-Machine-Sync.md` and adding deprecation guidance to `Cloudflare-Backup-Sync-Setup.md` (closes #833).
- **`docs/BENCHMARKS.md` clarification**: benchmark run version (`v10.34.0`) now annotated with "(benchmark run version; latest release: vX.Y.Z)" to prevent new readers from interpreting the historical run version as current. (PR #829, closes #826)

## [10.49.0] - 2026-05-04

### Added
- **CLI lifecycle commands**: Added `launch`, `stop`, `restart`, `info`, `health`, `logs` commands for background HTTP server management. These commands use the new `cli/lifecycle.py` module with cross-platform PID tracking and health polling.
- **Lazy CLI command loading**: Ingestion commands (`ingest-document`, `ingest-directory`, `list-formats`) are now lazy-loaded — imported only when invoked, not at CLI startup.
- **Lazy package imports**: Heavy dependencies (torch, transformers, sentence-transformers) are imported only when lazy-loaded attributes like `Memory`, `MemoryQueryResult`, or `MemoryStorage` are accessed.
- **Unit tests for lazy loading**: Added targeted unit tests covering package lazy imports, CLI lazy command availability, and lifecycle command registration.

### Changed
- **CLI startup performance**: `memory --help` and lifecycle commands now start in under 3 seconds (was ~22s) by avoiding eager ML imports at module load time.
- **HTTP host/port ergonomics**: `memory server --http` now supports `--http-host` and `--http-port`; lifecycle commands use `--host` and `--port` with environment fallbacks.
- **`restart` inherits flags**: `restart` threads `--storage-backend` and `--debug` flags from the running server process automatically.
- **Test conftest cleanup**: Removed Unicode emoji characters from `tests/conftest.py` to avoid `UnicodeEncodeError` on Windows cp1252 consoles.
- **Test architecture**: `tests/test_memory_ontology_integration.py` rewritten to drop `sys.modules` shadow gymnastics; subprocess isolation for lazy-import assertions; qualified conftest imports in csv/json/semtools loader tests restored (+18 recovered tests, total ~1,803).

### Security
- **Fixed command injection in `launch`**: Replaced unsafe `-c` command string with safe argument list using `sys.executable -m uvicorn` with separate args for `--host` and `--port`. User-controlled host values no longer get interpolated into code strings. (PR #740)
- **Fixed file handle leak in detached launch**: Parent process now explicitly closes stdout/stderr file handles immediately after spawning child process, preventing resource exhaustion. (PR #740)
- **`MCP_ALLOW_ANONYMOUS_ACCESS` pass-through**: The env var is no longer forced to `true` internally; the actual environment value is now passed through to the launched server, restoring the intended security boundary.
- **PR #438 test-safety protections preserved**: Windows test-safety positive allowlist is maintained alongside production indicators — the triple-safety system against production database deletion remains intact.

### Fixed
- **PID-reuse detection**: `stop` and `restart` commands detect PID reuse via `create_time` + `cmdline_hint` to avoid killing an unrelated process that inherited the same PID.
- **Version lookup**: CLI `info` command now reads version from `_version.py` directly instead of `importlib.metadata`, avoiding stale cached values.
- **Optimized log reading**: `logs` command uses streaming tail with `collections.deque(maxlen=lines)` instead of `read_text().splitlines()` to avoid loading the entire log file into memory. (PR #740)
- **Security warnings in docs**: Added explicit security notice in `launch` command help text and `README.md` lifecycle section warning that binding to non-loopback hosts exposes the API. (PR #740)

### Credits
- Lead author: @creativelaides (Jose Velaides) — original PR #743; all 6 commits co-authored on the merged squash in PR #841.


## [10.48.0] - 2026-05-02

### Added

- **[#732] `include_superseded` retrieval filter — opt in to see the full contradiction chain**: All retrieval paths (`memory_search`, `retrieve`, `retrieve_with_quality_boost`, `retrieve_hybrid`) and all storage backends (`sqlite_vec`, `cloudflare`, `hybrid`, `milvus`, `http_client`) now accept an `include_superseded: bool = False` parameter. Default behavior is unchanged — superseded memories stay filtered out — but callers can pass `include_superseded=True` to retrieve the complete contradiction chain. Partial implementation of RFC #732. Thanks to @filhocf. (PR #814)
- **[#732] Auto-mark `superseded_by` on high-confidence contradiction**: The consolidator now automatically marks the older memory with `superseded_by` pointing to the newer one whenever a `contradicts` relationship is detected with confidence ≥ 0.75. Executed in a single batched transaction via the new `mark_superseded_batch()` storage method (thread-safe via `_conn_lock` / `_execute_with_retry`). No DB migration needed — uses existing `superseded_by` column from migration 011. 5 new tests in `tests/storage/test_superseded_filter.py`. Thanks to @filhocf. (PR #814)


## [10.47.2] - 2026-05-02

### Fixed

- **[#808] Consolidation schedule defaults changed to `'disabled'` — operators must now opt in to automatic consolidation**: Previously, omitting `MCP_SCHEDULE_DAILY`, `MCP_SCHEDULE_WEEKLY`, and `MCP_SCHEDULE_MONTHLY` env vars silently activated automatic consolidation runs at `02:00` daily, `SUN 03:00` weekly, and `01 04:00` monthly. One affected deployment accumulated 1,369 unintended `compressed/` entries and had 76+ files silently archived in a monthly run they believed was disabled. The defaults are now `'disabled'` — automatic consolidation no longer runs unless the env vars are explicitly set. **If you relied on the prior automatic behavior**, add the following to your `.env` to restore it: `MCP_SCHEDULE_DAILY=02:00`, `MCP_SCHEDULE_WEEKLY=SUN 03:00`, `MCP_SCHEDULE_MONTHLY=01 04:00`. A new `CONSOLIDATION SCHEDULING` section in `.env.example` documents the syntax. Quarterly schedule format docstring corrected (caught by gemini-code-assist). Closes #808. (PR #821, commit `0d4a658`)

### Added

- **[#811] Docker `:slim` and `:quality-cpu` images missing `aiosqlite` and other core deps**: The hand-curated dependency lists in `tools/docker/Dockerfile.slim` and `tools/docker/Dockerfile.quality-cpu` had drifted from `pyproject.toml`'s `dependencies` block. Both Dockerfiles use `pip install -e . --no-deps` to skip the heavy ML stack (`torch`, `transformers`, `sentence-transformers`) but were also accidentally skipping `aiosqlite>=0.20.0` (the visible failure: `ModuleNotFoundError: No module named 'aiosqlite'` on first memory tool call with `MCP_MEMORY_STORAGE_BACKEND=sqlite_vec`), plus `apscheduler` (consolidation), `authlib`/`PyJWT[crypto]`/`cryptography` (OAuth), `httpx`/`requests`, `python-dotenv`, and `pypdf`. The list was also still installing the deprecated `PyPDF2` while the code imports `pypdf`. Both Dockerfiles now ship the full pyproject `dependencies` set minus the heavy ML deps, with `mcp` and `tokenizers` version specifiers re-aligned to pyproject. The `Dockerfile.slim` install step also strips uv/pip caches at the end of the RUN, mirroring `Dockerfile.quality-cpu`. Closes #811. (PR #815)

## [10.47.1] - 2026-05-01

### Fixed

- **[#729] `/server/update` no longer silently fails**: The dashboard's *Update & Restart* button used to show a generic success toast even when `git pull` aborted on a dirty working tree, when `pip install` failed, or when the process never actually restarted. Three changes fix this end-to-end: (1) `/api/server/update` now refuses to pull on a dirty working tree (HTTP 409 with the offending paths) unless the new `force=true` flag is set; (2) git/pip failures now return HTTP 500 with the real stderr in `detail` instead of HTTP 200 with `status: "error"` in the body that the frontend never read; (3) `/api/server/restart` and `/api/server/update` now return `pre_restart_pid` + `pre_restart_version`, and the dashboard polls `/api/server/status` after restart to verify the process actually rolled over (pid or version changed). The restart overlay surfaces a clear warning if the process never restarted instead of reloading to the same stale build. The dashboard also offers a force-retry confirmation dialog when a dirty tree blocks an update. 8 new tests in `tests/web/api/test_server_management.py`. Closes #729. (PR #807)
- **[Security] CodeQL log injection fix**: Inline CR/LF sanitization on all user-controlled strings written to `server.py` audit logs, preventing log-forging via malicious input.
- **[Frontend] `apiCall` now attaches `.status` to thrown errors**: `app.js` error objects surface the HTTP status code so callers can branch on specific failure codes (e.g. 409 dirty-tree vs 500 subprocess failure).
- **[Tests] `test_server_management.py` monkeypatch switched to module-object refs**: Fixes `uvx`/isolated-env CI failures where dotted-string patch targets resolved to the wrong module copy.

## [10.47.0] - 2026-05-01

### Added

- **[#799] `memory_quality(action='maintain')` — one-call maintenance orchestrator**: New `maintain` action runs cleanup → conflict detection → stale detection → quality snapshot in a single cycle. `dry_run=true` by default so the tool is always safe to call. New `maintain_status` action returns last-run stats. Auto-resolve is opt-in via `MCP_MAINTAIN_AUTO_RESOLVE` (default `false`); when enabled, conflict pairs are auto-resolved when three signals all pass: cosine similarity ≥ `MCP_MAINTAIN_AUTO_RESOLVE_THRESHOLD` (default `0.95`), same `memory_type`, and age delta > `MCP_MAINTAIN_AUTO_RESOLVE_AGE_DAYS` (default `7`). Winner is the newer memory (`created_at`). New env vars: `MCP_MAINTAIN_STALE_DAYS`, `MCP_MAINTAIN_AUTO_RESOLVE`, `MCP_MAINTAIN_AUTO_RESOLVE_THRESHOLD`, `MCP_MAINTAIN_AUTO_RESOLVE_AGE_DAYS`. 10 new tests. Closes #799. Thanks to @filhocf for the contribution. (PR #802)

### Changed

- **[#793] Quantize deberta quality classifier at Docker build time**: New `tools/docker/scripts/quantize_quality_models.py` runs after the existing ONNX export in `Dockerfile.quality-cpu`. Produces fp16 (`onnxconverter-common`) and dynamic int8 (`onnxruntime.quantization.quantize_dynamic` on MatMul + Gather) variants of `nvidia-quality-classifier-deberta`, benchmarks each against the fp32 baseline (file size, mean inference latency, and Pearson correlation on 100 sample texts), and replaces `model.onnx` in place with the smallest variant whose correlation is ≥ 0.98. The correlation reduction mirrors the production scoring path in `onnx_ranker.py::score_quality` (softmax + weighted sum `[High=1.0, Medium=0.5, Low=0.0]`) so the metric reflects the score that actually drives quality decisions at runtime. Cleanup deletes the fp32 external-weights sidecar (`model.onnx_data`, ~700 MB) along with rejected variants. Falls back to fp32 (no build failure) if no variant meets the gate; pass `--strict` to make a missed gate hard-fail. Strategy is overridable at build time via `--build-arg QUANTIZE_MODE={fp16|int8|best}` and `--build-arg QUANTIZE_MIN_CORR=<float>`. Expected size delta vs `:slim` drops from ~1.7 GB to ~600 MB on the next tagged build. `ms-marco-MiniLM-L-6-v2` is intentionally not quantized (already ~80 MB). Closes #793. (PR #803)

## [10.46.0] - 2026-04-30

### Added

- **[#784] `stale_days` filter for `memory_list`**: Adds an optional `stale_days` integer parameter to the `memory_list` tool and REST endpoint. Memories whose `COALESCE(last_accessed, created_at)` timestamp falls strictly before `now - stale_days * 86400 seconds` are considered stale. Memories accessed exactly at the threshold are NOT stale (strict `<` semantics). Memories that have never been read (`last_accessed IS NULL`) fall back to `created_at`, so never-accessed memories are included in stale results when their creation date is old enough. The filter composes freely with the existing `tags`, `memory_type`, and pagination parameters. Backend coverage: fully implemented in SQLite-vec; Cloudflare, Hybrid, and Milvus backends accept the parameter but ignore it (returning all memories as before — no silent wrong results). Refactors `_apply_stale_days_filter` as a static helper shared between `get_all_memories` and `count_all_memories` to avoid duplication (per code review). 8 new tests in `tests/storage/test_stale_days.py`. Closes #784. Thanks to @filhocf for the contribution. (PR #796)

## [10.45.1] - 2026-04-30

### Fixed

- **[#794] Remove redundant `import json` inside `mistake_note_add()`**: The `json` module was already imported at the top of `memory_service.py`; the duplicate import inside the function body was flagged by CodeQL alert #393. One-line cleanup with no behavioral change. Thanks to @filhocf. (PR #794)

### Tests

- **[#795] Regression coverage for soft-delete UPDATE guards** (`tests/storage/test_soft_delete_guards.py`): 6 new tests verifying that the `AND deleted_at IS NULL` guards added in PR #783 silently skip tombstoned rows. Covers `_persist_access_metadata_batch`, `_record_conflicts`, `resolve_conflict` (deleted winner and deleted loser), `_touch`, and `update_memory_versioned`. Closes #791. Thanks to @filhocf. (PR #795)

## [10.45.0] - 2026-04-30

### Added

- **[#790] OpenAI-compatible quality scoring provider (LiteLLM / Ollama / MLX / vLLM)**: Adds `openai-compatible` as a new `MCP_QUALITY_AI_PROVIDER` value so homelab and self-hosted users can point quality scoring at any OpenAI `/v1/chat/completions`-compatible endpoint without a cloud API key or the ONNX model. Three new env vars: `MCP_QUALITY_AI_BASE_URL` (required), `MCP_QUALITY_AI_MODEL` (required), `MCP_QUALITY_AI_API_KEY` (optional). Config validation raises `ValueError` if the provider is set without the required vars. New Tier 2 in the fallback chain: local ONNX → openai-compatible → Groq → Gemini → implicit signals. Endpoint failures fall through silently — no exception bubbles to the storage path. 18 new tests in `tests/test_openai_compat_quality.py`. (PR #790)

### Fixed

- **[#783] Soft-delete UPDATE guards — 7 remaining UPDATE statements in `sqlite_vec.py`**: Seven `UPDATE memories SET ...` statements were missing the `AND deleted_at IS NULL` guard, meaning they could operate on soft-deleted (tombstoned) rows. All seven have been patched. No behavioral change for live rows. Continues the series from PRs #557, #558, #562. Follow-up testing tracked in #791. Thanks to @filhocf for the contribution. (PR #783)

## [10.44.0] - 2026-04-29

### Added

- **[#786] Mistake Notes — structured error replay for learning from failures**: Two new MCP tools (`mistake_note_add`, `mistake_note_search`) that store mistake patterns as regular memories with `memory_type='mistake'`. Reuses the existing memory store — no new tables, works on all backends. `mistake_note_add` auto-deduplicates: if a similar pattern exists above the configurable similarity threshold (`MCP_MISTAKE_NOTE_DEDUP_THRESHOLD`, default 0.85), it increments `failure_count` in metadata instead of creating a duplicate. `mistake_note_search` retrieves mistake notes by semantic similarity, filtered to `memory_type='mistake'`. Inspired by [Mistake Notebook Learning](https://arxiv.org/abs/2512.11485). 5 new tests in `tests/services/test_mistake_notes.py`. `models/ontology.py` updated to register `mistake` as subtype of `error`. Thanks to @filhocf for the contribution. (PR #786)

### Changed

- **[#789] CI: ignore glama.ai in markdown link-check** — glama.ai was causing intermittent link-check failures. Added to the ignore list in `.github/workflows/docs-link-check.yml`. (PR #789)

## [10.43.0] - 2026-04-29

### Added

- **[#773] Reciprocal Rank Fusion (RRF) for SQLite-vec hybrid search**: The SQLite-vec backend now supports RRF as an alternative fusion method for hybrid search (vector + keyword). Set `MCP_HYBRID_FUSION_METHOD=rrf` to activate; the default remains `weighted_average` for full backward compatibility. Two additional env vars control RRF behaviour: `MCP_HYBRID_RRF_K` (smoothing constant, default `60` per Cormack, Clarke & Buettcher 2009) and `MCP_HYBRID_RRF_CONSENSUS_BOOST` (score bonus when both retrieval paths rank the same document, default `0.1`). 10 new tests in `tests/storage/test_rrf_fusion.py`. Thanks to @filhocf for the contribution. (PR #773)

### Changed

- **Dependency bumps (Dependabot)**: `actions/checkout` 3 → 6 (PR #777), `docker/login-action` 3 → 4 (PR #778), `actions/upload-artifact` 4 → 7 (PR #779), uv group bump (PR #780): `authlib` 1.6.11 → 1.7.0, `cryptography` 46.0.7 → 47.0.0, `fastapi` 0.135.3 → 0.136.1, `uvicorn` 0.44.0 → 0.46.0, `sse-starlette` 3.3.4 → 3.4.1, `setuptools` 80.10.2 → 82.0.1 (constraint bumped to `<83`), plus `click`, `python-multipart`, `ruff`, `wandb` patches.

## [10.42.1] - 2026-04-29

### Fixed

- **[#775] Milvus: missing `anns_field` in `_check_semantic_duplicate` and `_run_search` causes silent failures on BM25-enabled collections**: Milvus collections with BM25 full-text search (pymilvus ≥ 2.5) contain two vector fields (`vector` dense + `sparse_vector` BM25-generated). Milvus rejects `search()` calls without an explicit `anns_field` when multiple vector fields exist. Two call sites swallowed the error in `except` blocks, causing completely silent failures: semantic deduplication was bypassed (duplicate memories stored silently), and pure vector-search fallback returned empty results on collections where `_has_bm25=False`, `_HYBRID_SEARCH_AVAILABLE=False`, or the hybrid search error-fallback path was taken. The hybrid search happy path (which already specified `anns_field` per `AnnSearchRequest`) was not affected. Does not manifest with Milvus Lite or pre-BM25 collections. Thanks to @henry201605 for the report and fix. (PR #775)

## [10.42.0] - 2026-04-26

### Added

- **[#762] MilvusGraphStorage — knowledge graph for Milvus backend**: New `MilvusGraphStorage` class (~760 lines) stored in a dedicated `{collection}_graph` Milvus scalar collection. Implements the full graph interface: `add_association`, `remove_association`, `find_connected` (application-layer BFS), `shortest_path`, and `get_subgraph`. Edge IDs use `sha256(f"{src}:{tgt}")` — 64-char fixed length, deterministic, and Zilliz Cloud-compatible. The graph collection includes a `_dummy_vec` field (dim=2, `[0.0, 0.0]`) to satisfy Zilliz Cloud's requirement of at least one vector field per collection. (PR #762, @henry201605, verification by @zc277584121)
- **[#762] BM25 hybrid search for Milvus 2.5+**: Milvus storage backend now creates a BM25 function index on the `content` field with `enable_analyzer=True` (required for Zilliz Cloud) and uses `RRFRanker` for combined vector + keyword search. Pre-existing collections without a `sparse_vector` field automatically fall back to vector-only search, so the upgrade is backward-compatible. Schema-level regression test (`test_bm25_content_field_has_enable_analyzer`) guards the `enable_analyzer` flag going forward. (PR #762, @henry201605)
- **[#762] Consolidation integration for Milvus**: `DreamInspiredConsolidator` now detects a Milvus storage backend at consolidation time and initializes a `MilvusGraphStorage` instance via lazy async init guarded by `asyncio.Lock`, preventing races when multiple consolidation cycles overlap. Relationship inference during consolidation cycles now works end-to-end for Milvus deployments. (PR #762, @henry201605)
- **[#762] Zilliz Cloud remote-compatibility test suite**: `TestRemoteMilvusCompat` (env-gated via `MILVUS_TEST_URI`) validates schema correctness against a real remote Milvus / Zilliz Cloud instance. `TestRealContentHashes` (5 tests) covers store/retrieve/delete with 64-char SHA-256 content hashes as used by the graph edge-ID scheme. 25 unit tests in `tests/test_milvus_graph.py` cover `MilvusGraphStorage` in isolation. (PR #762, @henry201605, @zc277584121)

## [10.41.0] - 2026-04-28

### Added

- **[#766] OAuth 2.1 `refresh_token` grant with rotation (MCP SEP-2207)**: Clients that include the `offline_access` scope in their authorization request now receive a refresh token alongside the access token (RFC 6749 §6, OAuth 2.1 §4.3.1). Every successful refresh issues a new access token AND a rotated refresh token while atomically revoking the presented one, preventing replay attacks. Replay detection walks the full `parent_token` chain to the root and bulk-revokes all descendant tokens in a single `UPDATE`, ensuring a stolen token cannot be reused even after the legitimate client has already rotated past it. Discovery (`/.well-known/oauth-authorization-server`) now advertises `refresh_token` in `grant_types_supported` and `offline_access` in `scopes_supported`. Both the Memory and SQLite OAuth storage backends implement the new contract; the SQLite backend uses additive schema changes only (no destructive `ALTER TABLE`). New env vars: `MCP_OAUTH_REFRESH_TOKEN_EXPIRE_DAYS` (default 30, range 1–365). Clients that do not request `offline_access` receive the same response shape as before — zero breaking changes. 17 new unit tests in `tests/unit/test_oauth_refresh.py`; storage parity tests extended in `tests/unit/test_oauth_storage_backends.py`. Documentation updated: `docs/oauth-setup.md`, `README.md`. Thanks to @netizen1119 for the contribution. (PR #766)
- **[#759] `memory_graph` tool for streamable-http MCP server**: Knowledge graph operations (find connected memories, shortest path, subgraph extraction) are now available in the FastMCP streamable-http server, matching the capabilities already present in stdio mode. Introduces a shared `GraphService` business-logic layer under `src/mcp_memory_service/services/graph_service.py` so both server variants reuse the same traversal + error-handling code paths. Graph operations require `sqlite_vec` or `hybrid` storage backends; `milvus` and `cloudflare` backends return a structured unavailability error instead of crashing. 14 unit tests for `GraphService`. Thanks to @henry201605 for the contribution. (PR #759)

### Fixed

- **[#759] Test isolation: `test_graph_service.py` no longer pollutes `sys.modules`**: The lightweight stub used to import `GraphService` without heavy dependencies previously replaced `mcp_memory_service.storage.graph` unconditionally at module-import time. This caused cascading `TypeError: _StubGraphStorage() takes no arguments` failures in `tests/test_graph_traversal.py` and `tests/web/api/test_analytics_graph.py` whenever `test_graph_service.py` was collected first. The stub is now only installed if the real module fails to import, preserving isolation in CI where dependencies are available.
- **[#759] Removed unused `List` import in `graph_service.py`**: CodeQL alert #391 (unused import).

## [10.40.4] - 2026-04-28

### Fixed

- **[#764] quality: ONNX cross-encoder scalar logits no longer silently return 0.5 placeholder score**: The cross-encoder scoring path in `ONNXRankerModel.rerank()` assumed logits always had shape `(N,)`, but the ONNX model can output shape `(1, 1)` for a single-pair input, causing a `TypeError` when indexing with `[i]`. The outer `except Exception` handler swallowed the error and fell back to a neutral 0.5, making quality-boosted search silently rank all results equal. The fix squeezes the logit tensor to 1-D before indexing, making the scorer shape-agnostic. Thanks to @thewusman2025 for the root-cause analysis and patch. (PR #765)

## [10.40.3] - 2026-04-24

### Fixed

- **claude-hooks: socket hang-up on multi-phase retrieval eliminated** (`memory-client.js`): Node.js HTTPS agent defaults to `keepAlive: true`, which causes Uvicorn to close idle sockets after ~5 s. The hook is a one-shot CLI process — keepAlive provides zero benefit and caused subsequent phase requests to reuse dead sockets, producing `ECONNRESET` ("socket hang up"). Added `agent: false` and `Connection: close` header to `_attemptHealthCheck`, `storeMemoryHTTP`, and `_performApiPost`. Also added a 10 s request timeout + timeout handler to `_performApiPost` (previously unset) for consistency with the other two paths and to ensure slow semantic-search queries fail fast rather than starving the overall HOOK_TIMEOUT. Intermittent silent partial-injection failures are resolved.
- **claude-hooks: HOOK_TIMEOUT raised from 9.5 s to 28 s** (`session-start.js`): Phase 0 (git query) + Phase 1 (recent memories) + Phase 2 (tagged memories) with a cold Python cache takes 12–15 s total. The 9.5 s budget expired before `formatMemoriesForContext()` ran, so memories were fetched but the injection block was never written — the hook appeared to "not work" in the Claude Code VSCode extension. Internal constant raised to 28 000 ms.
- **claude-hooks installer: outer process timeout raised from 10 s to 30 s** (`install_hooks.py`): The `timeout` field written into `~/.claude/settings.json` is Claude Code's hard kill limit for the hook process. Must be ≥ internal HOOK_TIMEOUT plus cleanup buffer; was 10 s (less than the old internal limit of 9.5 s leaving no headroom). Updated to 30 s.

## [10.40.2] - 2026-04-23

### Fixed

- **[#756] Docker: ONNX model pre-download now actually executes at build time**: The `python -c "..."` one-liner in `tools/docker/Dockerfile.slim` used `try/except` compound statements with backslash continuations — a construct Python rejects with `SyntaxError`. The shell `|| echo` fallback was silently swallowing the error, so the model cache was never populated. Replaced with a simple expression chain (`import; call; print`) and let the shell `||` fallback handle genuine download failures as originally intended. Cold-start time on `Dockerfile.slim` drops from ~30s to ~3s; prevents Fly.io 40s health-check grace-period timeouts. `Dockerfile` (non-slim) gets the same fix for its `onnxruntime` availability check. Thanks to @netizen1119 for the report, root-cause analysis, and verified fix. (PR #757)

## [10.40.1] - 2026-04-21

### Fixed

- **[#750] CF hybrid sync: `POST /api/sync/force` now reliably completes**: Deduplication logic in the force-sync path now compares against secondary-store hashes before embedding, so already-synced memories are skipped cheaply rather than consuming Cloudflare Workers AI quota. This eliminates the "0 synced / N failed" result that was caused by exhausting the embed rate limit on redundant re-submissions. (PR #753)
- **[#750] CF hybrid sync: sync status flag reflects current health, not lifetime-cumulative failures**: `status.sync_ok` was latching `False` on any historical error and never recovering. It now reflects whether the most-recent sync attempt succeeded, so dashboards and health probes show accurate state after a transient failure is resolved. (PR #751)
- **[#750] CF stats: totals no longer inflated by soft-deleted tombstones**: The Cloudflare statistics endpoint was counting soft-deleted (tombstoned) records in memory totals, making the remote count appear larger than the live dataset. Tombstones are now excluded from count queries. (PR #751)
- **[#750] Reduced timezone-mismatch log noise**: Spurious drift warnings caused by comparing UTC timestamps from Cloudflare against local naive datetimes have been suppressed. (PR #751)

### Changed

- **Dependency bumps (Dependabot)**: `python-semantic-release/python-semantic-release` (PR #748), `actions/setup-python` 5 → 6 (PR #749), `actions/setup-node` 4 → 6 (PR #747).

## [10.40.0] - 2026-04-22

### Added

- **[#721] Milvus storage backend (Lite / self-hosted / Zilliz Cloud)**: New fourth storage backend implementing the full `MemoryStorage` interface against Milvus. Supports three deployment modes from the same code path — Milvus Lite (zero-dep local `.db` file, ideal for scripts and tests), self-hosted Milvus via Docker (recommended for MCP servers and single-tenant deployments), and Zilliz Cloud (managed service for team/production use). ~1,750 lines of new code, 39 Milvus-specific tests. Activate with `MCP_MEMORY_STORAGE_BACKEND=milvus`. See `docs/milvus-backend.md` for full deployment guide. (PR #721, @zc277584121)
- **[#721] `backend:milvus` label + `.github/CODEOWNERS` + `test-milvus-docker` CI job**: Issue tracker label for routing Milvus bug reports; `@zc277584121` added to CODEOWNERS for `src/mcp_memory_service/storage/milvus.py` with a 6-month SLA commitment; dedicated Docker-based Milvus smoke-test job in Main CI/CD Pipeline. (PR #721)
- **[#740] Claude Code plugin manifest shape validation**: CI smoke test now validates `plugin.json` against the full Claude Code plugin spec (author object, tools array, schema fields) using structured JSON shape checks — catches regressions that `JSON.parse` alone misses. (PR #740)

### Security

- **[#745] oauth**: Harden the authorization-code redirect response against CodeQL
  alerts `py/reflective-xss` (#385) and `py/url-redirection` (#382).
  `_build_redirect_url` now rejects `javascript:`, `data:`, `vbscript:`,
  `file:`, `about:`, and `blob:` schemes (RFC 8252 custom schemes like
  `myapp://callback` remain supported). The meta-refresh URL is
  HTML-attribute-escaped and the JS redirect string has `</` escaped to
  `<\/` so it cannot break out of the `<script>` element.
  `validate_redirect_uri` already allowlists the URI against the registered
  client; these are defense-in-depth guards for the code-scanning findings. (PR #745)

### CI

- **[#741] Docs link-check: ignore milvus.io and docs.zilliz.com**: Unblocks the link-checker on all Milvus documentation. (PR #741)
- **[#721] Milvus CI hardening**: Docker image tag pinned for reproducibility, `docker-compose` standalone manifest added for older Docker versions, segment-sealing wait added to smoke test to prevent intermittent failures. (PR #721)

## [10.39.1] - 2026-04-19

### Fixed

- **plugin**: `plugin.json` `author` field now uses the Claude Code plugin spec's required object format (`{"name": "..."}`) instead of the pre-spec string form. Unblocks `/plugin install mcp-memory-service` — thanks @yingzhi0808 for the report (#738) and the fix (#739).


## [10.39.0] - 2026-04-19

### Added
- **plugin**: Claude Code plugin packaging for the claude-hooks suite. Install via `/plugin marketplace add doobidoo/mcp-memory-service` + `/plugin install mcp-memory-service`. Ships with `.mcp.json`, hook wiring, and self-healing `ensure-server.js`. Coexists with the legacy `install_hooks.py` installer — see [claude-hooks/PLUGIN.md](claude-hooks/PLUGIN.md). Closes #530 (plugin packaging track). (PR #736)

### Changed
- **hooks**: Route memory writes through `MemoryClient.storeMemory()` — enables HTTP-primary + MCP-fallback for `session-end` and `auto-capture` hooks. Closes silent write-failure path documented in #530 (Option B). (PR #735)

## [10.38.4] - 2026-04-19

### Fixed

- **[#733] MCP: return HTTP 202 for JSON-RPC notifications on `/mcp`**: JSON-RPC 2.0 §4.1 forbids servers from replying to notifications (messages without `id`), and MCP Streamable HTTP requires HTTP 202 Accepted with an empty body in that case. The `/mcp` handler previously fell through to method dispatch and returned a `-32601 Method not found` error for `notifications/initialized`. Tolerant clients (Claude Code) ignored it; strict clients (Codex's `rmcp`) treated the response as a handshake failure and refused to start the MCP server. Fixed by short-circuiting to `Response(status_code=202)` at the top of `mcp_endpoint` whenever `request.id is None`. Added regression tests for the 202/empty-body path and the `initialize` happy path. (PR #733)

## [10.38.3] - 2026-04-17

### Fixed

- **[#728] Dashboard: auto-check updates on Server tab open + accurate initial label**: The Server tab now automatically triggers an update check when opened, and displays an accurate initial label before the first check completes, eliminating stale/misleading status on first render. (PR #728)
- **[#731] API: add `total_pages` to `list_memories` return**: The `list_memories` REST API response now includes a `total_pages` field alongside `total_count` and `page`, enabling correct client-side pagination without extra requests. (PR #731)
- **[#730] Dashboard: render knowledge-graph edges for non-canonical relationship types**: Edges whose `type` had no matching CSS custom property were rendered invisible. Added fallback color resolution so all relationship types display correctly in the graph view. (PR #730)

### Changed

- **[#725] Dependency bump**: `pypdf` 6.10.1 → 6.10.2 (Dependabot)
- **[#726] Dependency bump**: `authlib` 1.6.10 → 1.6.11 (Dependabot)
- **[#727] CI: skip full test suite on docs-only changes**: Added `paths-ignore` for `docs/**`, `*.md`, `.claude/**`, `LICENSE`, `.gitignore` to `main.yml`. Docs-only PRs no longer trigger the 1587-test pytest suite, Docker build, or CodeQL scan.

## [10.38.2] - 2026-04-16

### Fixed

- **[#723] Windows PS7+: replace removed `ICertificatePolicy` with `ServerCertificateValidationCallback`**: `lib/server-config.ps1` used `Add-Type` to implement the `System.Net.ICertificatePolicy` interface, which was removed in .NET Core / .NET 5+. On PowerShell 7+ this caused "Cannot add type. Compilation errors occurred" at script load time, breaking all Windows update/service scripts. Replaced with a `[System.Net.ServicePointManager]::ServerCertificateValidationCallback` assignment, scoped to PS 5.1 only (`$PSVersionTable.PSVersion.Major -lt 6`) to avoid a global process-wide callback leak on PS 7+. (PR #723)
- **[#723] Windows PS7+: add `Get-McpWebRequestExtraParams` helper for HTTPS cert bypass**: PS 7+ `Invoke-WebRequest` / `Invoke-RestMethod` use `HttpClient` internally and ignore `ServicePointManager` entirely. Added `Get-McpWebRequestExtraParams` to `lib/server-config.ps1` that returns `@{ SkipCertificateCheck = $true }` on PS 7+ HTTPS targets. All 7 web-request call sites across `update_and_restart.ps1`, `manage_service.ps1`, and `run_http_server_background.ps1` now splat these extra params. (PR #723)
- **[#723] Windows: defer `lib/server-config.ps1` sourcing in `update_and_restart.ps1` until after `git pull` + `pip install`**: Previously the lib was sourced at script load time, so a buggy checked-out version of the lib would fail immediately, preventing the pull from delivering the fix. The script now sources the lib after the update steps complete, enabling self-healing on the next run. (PR #723)

### Changed

- **`scripts/service/mcp-memory.service` portability cleanup**: Replaced hardcoded `/home/hkr/` paths with the `%h` systemd specifier across `WorkingDirectory`, `PATH`, `PYTHONPATH`, and `ExecStart`, and removed the `User=hkr` / `Group=hkr` directives (user services run as the invoking user by default). Matches the convention already used in `scripts/service/mcp-memory-http.service`. Closes the follow-up flagged in PR #706 / #719.

### Documentation

- **[#662] Dead-reference cleanup across active docs**: Removed stale references to port 8443 (current default is 8000), the removed `python install.py` bootstrap, and the retired ChromaDB backend from 15 active documentation files. Rewrote the Homebrew and multi-client integration guides around the current `memory server --http` CLI entry point and `MCP_HTTP_ENABLED=true` + `MCP_MEMORY_USE_HOMEBREW_PYTORCH=1` env patterns (old installer flags no longer exist). Switched `scripts/ci/check_dead_refs.sh` from warning-only to `exit 1` on findings. (PR #702)
- **[#703] Rewrote `docs/guides/STORAGE_BACKENDS.md` for the current 3-backend model**: Previous guide compared SQLite-vec vs ChromaDB throughout — actively misleading since ChromaDB was removed from `SUPPORTED_BACKENDS` in v7.x. New guide covers SQLite-vec / Cloudflare / Hybrid with a 3-column comparison, backend-specific "When to Choose X" sections, a deployment matrix reframed around connectivity/privacy/scale, performance numbers sourced from CLAUDE.md, and per-backend configuration blocks sourced from `.env.example`. Net −80 lines. Migration section now points to the real scripts in `scripts/migration/` (with correct subcommand/argument syntax) and flags Cloudflare → SQLite-vec as the one direction without a dedicated script (hybrid-mode workaround documented). (PR #712)
- **[#713] Eliminated all current-tense ChromaDB references from active docs**: Swept 31 files to remove ChromaDB as a current backend option — config examples (`MCP_MEMORY_STORAGE_BACKEND=chromadb`), docker compose/run templates (`chromadb` → `sqlite_vec`, `chroma_db` → `sqlite_data`), `.[chromadb]` pip extras, `--with-chromadb` installer flag, comparison tables, architecture diagrams, and visible SVG text. Historical references preserved where they link users to `docs/guides/chromadb-migration.md`. (PR #714, net −159 lines)
- **[#713] CI hardening against ChromaDB regressions**: `scripts/ci/check_dead_refs.sh` now also blocks `MCP_MEMORY_CHROMA_PATH` and `MCP_MEMORY_CHROMADB_{HOST,PORT,SSL,API_KEY}` env vars as hard dead refs, plus `chromadb` as a soft dead ref with an explicit `SOFT_REF_ALLOWLIST` for the 13 files that legitimately carry historical/migration pointers or external-project (MemPalace) benchmark context. Script refactored to support per-ref exclusions. (PR #714)
- **[#706] Hardened `docs/deployment/systemd-service.md` for LAN/network exposure**: Added a "Network exposure hardening" subsection with five concrete recommendations — bind to a specific LAN interface instead of `0.0.0.0`, apply per-source-IP firewall rules (`ufw allow from <IP>`), restrict the database parent directory with `chmod 700` to cover SQLite sidecar files (`*-wal`, `*-shm`), guidance on TLS termination (reverse proxy) or WireGuard/Tailscale overlays for untrusted networks, and a warning about shared client config files (e.g. `~/.claude.json` symlinked across hosts) that cause every reader to hit the same service URL. Also swapped the hardcoded `/home/hkr/` path in the in-guide "Service File Structure" and LAN examples for the portable `%h` systemd specifier (matches the shipped `scripts/service/mcp-memory-http.service` template). The corresponding `scripts/service/mcp-memory.service` template cleanup is tracked separately — see the `### Changed` entry above. (PR #706)

## [10.38.1] - 2026-04-15

### Fixed

- **[#697] OAuth: accept native loopback redirect ports (RFC 8252)**: Native apps like OpenCode register a loopback redirect URI (e.g. `http://127.0.0.1`) without a port, then listen on an ephemeral port chosen at runtime. The authorization server now matches loopback URIs by scheme and host only, ignoring the port, in conformance with RFC 8252 §7.3. Previously, the port mismatch caused authorization to fail for native app clients. (PR #697, +109 test lines)
- **[#704] CLI: import missing `generate_content_hash` in ingestion**: `memory ingest-document` silently stored 0 chunks due to a `NameError` on `generate_content_hash` which was used but never imported in `src/mcp_memory_service/cli/ingestion.py`. (PR #704)
- **[#705] Server: `--sse-host` / `--sse-port` CLI flags now take effect**: Config module constants were frozen at import time, so the CLI flags had no effect on the transport's bind address. The transport now re-reads the environment at startup instead of using the cached constants. (PR #705)

### Changed

- **[#707] CI: bump `docker/metadata-action` 5 → 6** (PR #707)
- **[#708] CI: bump `docker/build-push-action` 5 → 7** (PR #708)
- **[#709] CI: bump `docker/setup-buildx-action` 3 → 4** (PR #709)

## [10.38.0] - 2026-04-14

### Added

- **[#631] Claude Code SessionEnd auto-harvest hook**: New opt-in hook `claude-hooks/core/session-end-harvest.js` that automatically calls `POST /api/harvest` at the end of every Claude Code session. Safe-by-default design: disabled by default (`sessionHarvest.enabled: false`), forces `dry_run: true` on first run (sentinel file `~/.claude/mcp-memory-harvest-first-run.done`), and enforces a minimum session message threshold (`minSessionMessages`, default 10) to skip trivially short sessions. (PR #711, issue #631)
- **[#631] Graceful failure guarantees**: The hook enforces a 5-second timeout and catches all exceptions — it never throws and never blocks session end. HTTP failures and timeouts are logged to stderr and silently ignored. (PR #711)
- **[#631] Security: TLS certificate validation opt-in only**: Self-signed certificate acceptance (`allowSelfSignedCerts`) is disabled by default and logs a warning when enabled, preventing silent MITM exposure for users who copy config templates. (PR #711)
- **[#631] Standalone CLI entry point**: The hook reads `transcript_path` and `cwd` from Claude Code's stdin JSON, making it usable as a direct `command:` entry in `.claude/settings.json` without any wrapper script. (PR #711)
- **[#631] Supporting files**: `claude-hooks/tests/session-end-harvest.test.js` (9 tests), `claude-hooks/README-SESSION-HARVEST.md` (user documentation), `claude-hooks/config.template.json` (`sessionHarvest` + `hooks.sessionEndHarvest` config sections). (PR #711)

### Tests

- **[#631] 9 new Node.js hook tests** in `claude-hooks/tests/session-end-harvest.test.js` covering: disabled-by-default, short-session skip, first-run dry-run force, subsequent runs honor config, timeout non-fatal, HTTP failure non-fatal, API key precedence, TLS opt-in, and transcript message counting. (PR #711)

## [10.37.0] - 2026-04-14

### Added

- **[#630] `POST /api/harvest` HTTP endpoint**: New REST endpoint that exposes the existing `memory_harvest` MCP tool over HTTP, enabling Session Harvest to be triggered from scripts, cron jobs, CI pipelines, or the dashboard without an active MCP session. Request fields mirror the MCP tool: `sessions`, `session_ids`, `use_llm`, `dry_run`, `min_confidence`, `types`, `project_path`. Auth via existing `require_write_access` dependency. New router: `src/mcp_memory_service/web/api/harvest.py` with Pydantic request/response models. (PR #710)
- **[#630] Security hardening for `project_path`**: The `project_path` parameter in `/api/harvest` accepts only relative names under `~/.claude/projects/`. Absolute paths, `..` path-traversal components, and symlink escapes all return HTTP 400. Addresses CodeQL path-injection findings #383 and #384. (PR #710)
- **[#630] Async hygiene in `harvester.py`**: `harvest_and_store` now offloads synchronous `_harvest_file` reads via `asyncio.to_thread`, keeping the event loop unblocked during file I/O. Benefits both MCP and HTTP callers. (PR #710)

### Tests

- **[#630] 10 new tests** in `tests/web/api/test_harvest_api.py` covering endpoint authentication, dry-run mode, path-traversal rejection, and symlink escape prevention. (PR #710)

## [10.36.8] - 2026-04-14

### Fixed

- **[#664] Event-loop blocking paths in `SqliteVecMemoryStorage.initialize()`**: Pragma application in `_connect_and_load_extension` now runs in a worker thread under `_conn_lock` via `_run_in_thread` instead of executing synchronously on the event loop. `_initialize_hash_embedding_fallback` is now async and wraps `_get_existing_db_embedding_dimension` in `_run_in_thread`. The sqlite-vec extension is not thread-safe so `asyncio.to_thread` (used in an earlier iteration) was replaced with `_run_in_thread` to ensure proper `_conn_lock` protection. (PR #700)

## [10.36.7] - 2026-04-14

### Security

- **[#698] Bumped pygments to 2.20.0**: Resolves CVE-2026-4539 (GHSA-5239-wwwm-4pmq, ReDoS via inefficient regex for GUID matching). Transitive dependency via rich. (PR #698)

## [10.36.6] - 2026-04-14

### Security

- **[#690] Bumped cryptography to 46.0.7**: Resolves CVE-2026-39892 (buffer overflow in non-contiguous buffer handling). (PR #690)

## [10.36.5] - 2026-04-14

### Fixed

- **[#689] Cloudflare Vectorize API v1→v2**: Updated `scripts/installation/setup_cloudflare_resources.py` to use the v2 Vectorize API endpoint, fixing error 1010 "incorrect_api_version" during Cloudflare resource setup. (PR #689, @mychaelgo)
- **[#689] `test_cloudflare_backend.py` test script fixes**: Added required `content_hash` argument to `Memory()` constructor and fixed `sys.path` to correctly locate the `src/` package directory. (PR #689, @mychaelgo)

## [10.36.4] - 2026-04-10

### Fixed

- **[#687] `Get-McpApiKey` returned first character of API key instead of full key**: A Gemini-suggested refactor in v10.36.3 replaced a working implementation with `($matches[1], $matches[2], $matches[3] | Where-Object { $_ -ne $null })[0]`. Unmatched regex capture groups are absent from `$matches` (not `$null`), so when only one group matched the comma expression produced a single-element string, which PowerShell enumerated to its `Char` array — making `[0]` return `'b'` instead of `bxvWZwrI...`. This broke `manage_service.ps1 status` for all Windows users: Version and Backend showed `(unavailable - set MCP_API_KEY in .env for details)` even when the key was correctly configured. Fixed by replacing the comma expression with an explicit `if/elseif` chain using `$matches.ContainsKey(N)` and `[string]` casts. Verified live: returns full 43-character key string, `manage_service.ps1 status` correctly displays Version and Backend.
