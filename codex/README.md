# Codex Memory Hooks

Project memory retrieval and opt-in automatic capture and session write-back for
Codex, using the MCP Memory Service HTTP API. The adapter reuses the Claude Code
integration's pattern classifier and understands Codex rollout messages.

## Requirements

- A current local Codex runtime with native lifecycle hooks and `/hooks`.
- Node.js 18 or newer and Python 3.11 or newer for installation.
- A running MCP Memory Service HTTP endpoint.
- A checkout of this repository; these scripts are not installed by the Python package.

For a local service:

```bash
pip install mcp-memory-service
MCP_ALLOW_ANONYMOUS_ACCESS=true memory server --http
```

An existing authenticated local or remote deployment also works. The hooks use
HTTP directly and do not require an MCP connection in Codex.

## Install

From the repository root:

```bash
python3 codex/install_hooks.py --dry-run
python3 codex/install_hooks.py
```

The default destination is `$CODEX_HOME`, falling back to `~/.codex`. The installer:

- Copies the adapter and shared pattern classifier to `memory-service/`.
- Adds hooks to `hooks.json`, retaining other events, matchers, and handlers.
- Backs up an existing `hooks.json` before changing it.
- Creates `memory-service/config.json` only when it does not already exist, starting in retrieval-only mode (`"autoCapture": false`, `"sessionSummary": false`).

Running it again updates the scripts without duplicating hooks or replacing your
existing `memory-service/config.json`, so any `autoCapture` or `sessionSummary`
settings you already enabled are preserved. It does not modify `config.toml`. If that file also defines
hooks, Codex loads both sources; review them for overlapping memory integrations.

Restart Codex and use **`/hooks` to review and trust the new or changed hooks**.
Installation does not bypass Codex's hook trust requirements.

For project-local installation:

```bash
python3 codex/install_hooks.py --project /absolute/path/to/project
```

This uses `<project>/.codex/`. The project configuration layer must be trusted in
Codex. The installed adapter reads its own configuration, including when Codex
starts in a subdirectory. State still lives under `$CODEX_HOME/memory-service/state`.

## Configuration

New user and project installations start in **retrieval-only mode**
(`"autoCapture": false` and `"sessionSummary": false` in
[config.example.json](config.example.json)): `SessionStart` retrieves tagged
project memories into `additionalContext`, while `Stop`, `PreCompact`, and
`SessionEnd` make no memory writes—even for pattern-matching turns or
`#remember`.

To opt into automatic writes, edit the installed `memory-service/config.json`
and enable `"autoCapture"`, `"sessionSummary"`, or both:

```json
{
  "endpoint": "https://memory.example.com",
  "apiKey": "",
  "projectName": "my-project",
  "autoCapture": true,
  "contextualCapture": false,
  "sessionSummary": true
}
```

### Opting in and what text gets stored

`autoCapture` and `sessionSummary` work independently—enable either one on its
own or both together:

- **`"autoCapture": true` (individual memories):** On `Stop`, `PreCompact`, and
  `SessionEnd`, sends up to `maxCapturesPerRun` (default `3`) new user or final
  assistant messages per checkpoint that either match a capture pattern
  (decisions, errors, learnings, implementations, and other configured signals
  at or above `minCaptureLength`, default `300` characters, after stripping
  fenced code blocks) or include `#remember` in a user message. Each stored
  memory contains `Project: <project>` followed by the message text truncated to
  `maxCaptureLength` (default `4000` characters), tagged with `[project, "codex",
  "auto-captured", <pattern>]`. When `"contextualCapture": true` is also set, a
  short user reply paired with the preceding final assistant message stores
  `Project: <project>`, a `session=...; assistant_turn_index=...;
  user_turn_index=...` locator line, and the bounded `Assistant: ...\nUser: ...`
  exchange.
- **`"sessionSummary": true` (incremental session summaries):** Independently of
  `autoCapture`, sends one `session`-typed memory per checkpoint when new
  `decision`, `error`, `learning`, or `implementation` matches—or `#remember`
  user notes—were observed. The stored text is `Session outcomes - <project>`
  followed by up to eight `- <excerpt>` bullets (each truncated to `1000`
  characters), tagged with `[project, "codex", "session-consolidation"]`.
  Turning off `autoCapture` alone still sends these summary excerpts when
  `sessionSummary` is `true`; enabling both can store a qualifying turn as an
  individual memory and as a bullet in the session summary.

### Older and custom configurations

- **Existing installations:** Rerunning `codex/install_hooks.py` never overwrites
  an existing `memory-service/config.json`. Installations created before this
  default change keep whatever explicit `"autoCapture"` and `"sessionSummary"`
  booleans are already in their `config.json`.
- **Missing keys or custom configs:** If `"autoCapture"` or `"sessionSummary"`
  is omitted from an older or hand-written `config.json` (or if `config.json` is
  absent), the adapter falls back to its built-in defaults (`false` for both,
  plus `contextualCapture: false`), so omitted write flags stay retrieval-only
  rather than implicitly enabling uploads. All three flags must be JSON booleans
  when present; non-boolean values (for example `"false"`) fail configuration
  validation.

Environment overrides:

| Variable | Purpose |
| --- | --- |
| `CODEX_MEMORY_CONFIG` | Absolute path to an alternative JSON configuration |
| `CODEX_MEMORY_ENDPOINT` | HTTP API base URL |
| `CODEX_MEMORY_API_KEY` | Client API key, sent as `X-API-Key` |

Store partitions: `writeStore` is where auto-capture and session summaries
are stored (default `"default"`). `readStores` lists the stores searched for
session-start context; when omitted it defaults to `["default", writeStore]`.
With a store-scoped API key, set `writeStore` to a store the key may write
(for example `"codex"`) so captures do not land in the shared `default`
store. An invalid `writeStore` (including `"all"`, which is not a supported store)
skips capture with a warning instead of falling back to `"default"`, so a
typo cannot write private captures into the shared store. Invalid
`readStores` fall back to the default list, also with a warning.

Environment overrides win over file configuration. The server-side `MCP_API_KEY`
is not read automatically. TLS certificates are verified normally.

Project names default to the Git root directory name, lowercased, with the local
`--wt-...` worktree suffix removed. Outside Git, the working directory name is
used. Set `projectName` to match the project tag already used by your memories.
Retrieval filters search results by that tag on the client because the semantic
search endpoint does not enforce tag filters. It returns at most eight memories
and 6,000 characters by default.

## Lifecycle

| Event | Behavior |
| --- | --- |
| `SessionStart` | Retrieves project memories and returns Codex `additionalContext`. Also runs for `source: compact` after context compaction. |
| `Stop` | When `autoCapture` and/or `sessionSummary` is enabled, captures new decisions, errors, learnings, and other configured patterns after each response and/or saves an incremental outcome summary. |
| `PreCompact` | Saves pending captures and/or outcomes before compaction when writes are enabled. |
| `SessionEnd` | Attempts a final checkpoint within the short session-end deadline when writes are enabled. |

Capture runs at response boundaries when `autoCapture` or `sessionSummary` is
enabled, rather than on every tool call. It ignores
developer/system messages, reasoning, tool output, assistant commentary phases,
workspace instruction envelopes, and fenced code blocks. Both Codex
`response_item` messages and older `event_msg` message records are supported;
when both exist, only the response messages are used.

- **`#skip`** in a user message excludes that turn, including the assistant's reply.
- **`#remember`** forces capture of that user message even below the length threshold when `autoCapture` and/or `sessionSummary` is enabled (it does not override retrieval-only mode when both are `false`).
- `contextualCapture: true` opts in to pairing a short user reply with the immediately
  preceding assistant final response when their combined text matches a capture pattern (always requires `autoCapture: true`; also enabling `sessionSummary: true` lets pairs enter summaries when deferred by `maxCapturesPerRun`).
  The stored content includes the session ID, both turn indices, and available timestamps.
  This makes one bounded capture without an LLM call; the setting is off by default.
- `autoCapture: true` opts in to individual captures (`false` by default).
- `sessionSummary: true` opts in to incremental summaries (`false` by default). Leave both `false` for retrieval-only mode.

### Status messages

Successful hooks report a one-line status through Codex's top-level
`systemMessage`, which Codex shows as a warning in the UI or event stream:

| Event | Message |
| --- | --- |
| `SessionStart` | `Memory: loaded 8 project memories.` |
| `SessionStart`, retrieval failed | `Memory: retrieval failed, using 8 cached project memories.` |
| `Stop`, `PreCompact` | `Memory: saved 2 memories and a session summary.`, `Memory: saved 2 memories.` or `Memory: saved a session summary.` |

The loaded count includes only memories that fit in the context budget. A
startup without project memories, a checkpoint with nothing new to save, a
confirmed exact duplicate, and a failed write produce no status message.
`SessionEnd` never reports one. Messages contain counts only, never memory
contents, credentials or the endpoint.

Summaries contain newly observed substantive outcomes, not another copy of the
entire conversation. They use the ontology's `session` subtype. Successful writes
are checkpointed immediately so subsequent `Stop`, compaction, and session-end
events do not duplicate them. An exact-duplicate rejection is checkpointed only
after reading the existing memory by its normalized content hash and confirming
the content in the same store. Other storage failures remain retryable. Repeated
pending outcomes occupy one summary slot. There are no server-side memory deletions.

## State and failure behavior

State contains deduplication hashes and the last retrieved context, stored in
private files under `$CODEX_HOME/memory-service/state`. Session IDs are hashed
before use in filenames. A per-session lock prevents concurrent callbacks from
duplicating writes. The adapter atomically publishes a non-empty lock directory
with a unique owner file. A lock left by a killed process expires after one minute.
Recovery removes only the observed stale owner and an empty directory, so it
cannot remove a competing callback's replacement owner. The same callback retries
exclusive acquisition and continues its work if it acquires the lock. Fresh locks
are left in place; expired regular-file locks from earlier versions are also supported.

Requests have an absolute timeout. `SessionEnd` has a 1.8-second internal budget
inside Codex's three-second limit; the other hooks have a 7.5-second budget.
Errors are advisory and do not block Codex. Failed writes remain eligible for a
later checkpoint. A cached context can be reused when retrieval fails.

Codex documents its transcript format as unstable. Unknown records are ignored,
and malformed or unfinished JSONL lines are skipped. Transcripts above 32 MiB
are skipped. A killed hook or permanent server outage can leave outcomes unsaved;
there is no detached background worker. This integration targets local Codex
execution, not hosted cloud hook execution.

## Verify and disable

1. Use `/hooks` to check that all four memory hooks are trusted.
2. Start Codex in a project with memories tagged with its project name.
3. Confirm the `Memory: loaded ...` status and that prior context is available.
   To verify write-back, enable `autoCapture` and/or `sessionSummary` in
   `memory-service/config.json`, make a substantive decision, and check for a
   `Memory: saved ...` status and `codex` memories in the Memory Service dashboard.
4. Repeat a checkpoint without new messages and confirm no additional writes or status.

Disable the entries in `/hooks` to stop the integration. The installer does not
automatically enable hooks disabled globally with `[features].hooks = false`.

Run the offline tests from the repository root:

```bash
node codex/tests/memory-hook.test.js
node codex/tests/install-hooks.test.js
bash scripts/ci/run_hooks_tests.sh
```

The tests use temporary installations and a local mock HTTP server. They do not
read your real transcripts or write to your memory database.

Codex event, input, output, and trust contracts:
[OpenAI Hooks documentation](https://learn.chatgpt.com/docs/hooks).
