# Preparing for v14 tool discovery

Versions 13.5 and 13.6 advertise `full` by default. Starting with v14 the
default is `core`. An explicit profile takes precedence. This changes
the tool list clients see at startup. Stored memories need no migration.

## Test a client before upgrading

1. Set `MCP_MEMORY_TOOL_PROFILE=core` in the environment of the server process.
2. Restart the server and reconnect the client to refresh its tool cache.
3. Check `tools/list` for 12 local tools or 11 remote tools. Try
   `memory_health` with `{"action":"stats"}` and check for cache statistics.
4. If the client requires individual tools, set `MCP_MEMORY_TOOL_PROFILE=full`
   and repeat step 2. This restores 29 local or 27 remote tools.
   You can pin this setting before upgrading.

Existing calls by name still work subject to the same permissions, rate
limits and transport restrictions. Some clients only allow tools listed
by the server. Use `full` for those clients if they need mistake notes,
quarantine listing or release, or the onboarding guide. These operations
have no grouped equivalent. The optional `minimal` profile still advertises
five tools. Profiles do not restrict access.

## Choose a retrieval tool

| Starting point | Call in core | Result |
| --- | --- | --- |
| Text, time window or one known memory hash | `memory_search` with `query`, `time_expr` or `content_hash` | Individual memories |
| Page number and optional filters | `memory_list` with `page` and `page_size` | A page of memories |
| Topic to group by entity | `memory_graph` with `action=explore` and `query` | Entity IDs and supporting chunks |
| One entity ID | `memory_detail` with `entity_id` | Ranked chunks for that entity |
| One or two memory hashes | `memory_graph` with `action=connected` and `hash`, or `action=path` and `hash1`, `hash2` | Neighbors or a path |

## Convert a call to a grouped action

Keep the original arguments and add the action shown below. For instance,
`memory_store_session({"turns":[{"role":"user","content":"Use blue."}]})`
becomes `memory_store({"action":"session","turns":[{"role":"user","content":"Use blue."}]})`.

| Individual tool | Core tool | Action |
| --- | --- | --- |
| `memory_store_session` | `memory_store` | `session` for raw turns |
| `memory_bootstrap_profile` | `memory_session` | `bootstrap` |
| `memory_commit_session` | `memory_session` | `commit` for a summary |
| `memory_harvest` | `memory_session` | `harvest` on local stdio only |
| `memory_explore` | `memory_graph` | `explore` |
| `memory_ontology` | `memory_graph` | Prefix the old action with `ontology_`, such as `ontology_get` |
| `memory_conflicts` | `memory_quality` | `conflicts` |
| `memory_resolve` | `memory_quality` | `resolve` |
| `memory_consolidate` | `memory_maintain` | Keep the existing action |
| `memory_cleanup` | `memory_maintain` | `cleanup` |
| `memory_distill` | `memory_maintain` | `distill` |
| `memory_stats` | `memory_health` | `stats` |

For one note use `memory_store` with `content`. For local files keep using
`memory_ingest`. For a conflict and staleness check use `memory_quality`
with `{"action":"maintain","dry_run":true}`. Use `memory_maintain` with
`{"action":"distill","dry_run":true}` to preview new insights.
**Cleanup removes duplicates immediately and merge deletes source records.**
Review [maintenance effects](../mastery/configuration-guide.md#choosing-a-maintenance-operation)
before running either operation.
