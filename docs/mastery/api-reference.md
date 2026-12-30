# MCP Memory Service — API Reference

This document catalogs available APIs exposed via the MCP servers and summarizes request and response patterns.

## MCP Tools

The core of the unified MCP tool surface introduced in v10.0.0. This table is the
orientation set, not the full list — the authoritative list is
`TOOL_REGISTRY` in `src/mcp_memory_service/tools/registry.py`, which has grown well past
these twelve (`grep -c 'ToolDef(' src/mcp_memory_service/tools/registry.py`):

| Tool | Purpose |
|------|---------|
| `memory_store` | Store a new memory (replaces `store_memory`) |
| `memory_search` | Hybrid semantic + keyword search (replaces `retrieve_memory`, `search_by_tag` family) |
| `memory_list` | List/filter memories (replaces tag-listing variants) |
| `memory_delete` | Delete by hash, tag, timeframe, or filter (replaces `delete_*` family) |
| `memory_health` | Server + storage health check (replaces `check_database_health`) |
| `memory_stats` | Usage and storage statistics |
| `memory_update` | Update memory metadata (replaces `update_memory_metadata`) |
| `memory_cleanup` | Remove duplicates / orphans (replaces `cleanup_duplicates`) |
| `memory_consolidate` | Run/manage consolidation (replaces `trigger_consolidation`, `scheduler_status`) |
| `memory_quality` | Rate / get / analyze quality (replaces `rate_memory`, `get_memory_quality`, `analyze_quality_distribution`); maintain or rebuild all entity edges (`rebuild_entities`, dry-run by default); close a conflict that is not a contradiction (`dismiss`) |
| `memory_ingest` | Ingest documents (PDF/DOCX/TXT/JSON) |
| `memory_graph` | Knowledge-graph queries (`connected`, `path`, `subgraph`, `infer`, `suggest`, `abduct`, `list_entities`, `entity_profile`); writes: `extract_entities`, `record_evidence` |
| `memory_explore` | Knowledge map of entities for a query, with ranked chunks per entity |
| `memory_detail` | Full ranked chunk list for one entity, plus its neighbours |

`memory_explore` and `memory_detail` are the two-phase retrieval pair: explore for an
overview, detail to drill in. They require a populated entity graph and are unavailable on
the Cloudflare backend. Setup, prerequisites and limitations:
[Token-Efficient Retrieval](../guides/token-efficient-retrieval.md).

Deprecated v9-and-earlier tool names **no longer resolve**. The alias layer
(`compat.DEPRECATED_TOOLS`) was removed in v11.0.0, so old names now fail rather than
warn — see [the tool migration guide](../migration/tool-names.md) for the mapping.

Transport of `mcp-memory-server`: `mcp.run("streamable-http")`, default host `127.0.0.1` (loopback only), port `8000`, set by `MCP_HTTP_HOST`/`MCP_HTTP_PORT`.

## MCP (stdio) Server Tools and Prompts

Defined in `src/mcp_memory_service/server_impl.py` using `mcp.server.Server`. Exposes a broader set of tools/prompts beyond the core tools above.

Highlights:

- Core memory ops via the unified memory_* tool surface: memory_store, memory_search, memory_list (tag/filter), memory_delete (by hash/tag/timeframe), memory_cleanup, memory_update.
- Analysis/export: memory_analysis (prompt), knowledge_export (prompt; supports `format: json|markdown|text`, optional filters).
- Maintenance: memory_cleanup (duplicate detection heuristics), health/stats, tag listing.
- Consolidation (optional): association, clustering, compression, forgetting tasks and schedulers when enabled.

Note: The stdio server dynamically picks storage settings for multi-client scenarios (direct SQLite-vec with WAL), suppresses stdout for Claude Desktop, and prints richer diagnostics for LM Studio.

## HTTP Interface

- For FastMCP, HTTP transport is used to carry MCP protocol; endpoints are handled by the FastMCP layer and not intended as a REST API surface.
- A REST API and dashboard live under `src/mcp_memory_service/web/` (`memory launch`).

### GET /api/memories/hashes — Bulk Content Hash Listing

Provides cursor-based paginated listing of all memory content hashes for drift detection in hybrid sync scenarios.

**Purpose**: Enable external systems to detect drift by comparing their local content hash set against the complete server-side set without downloading full memory content.

**Authentication**: Requires read access (same as other memory retrieval endpoints).

**URL**: `GET /api/memories/hashes`

**Query Parameters**:

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `cursor` | int | 0 | ≥ 0 | ID-based cursor for pagination (not offset) |
| `limit` | int | 1000 | 1..5000 | Maximum hashes per page |
| `include_deleted` | bool | false | - | Whether to include deleted/tombstoned memories |

**Response Format**:
```json
{
  "hashes": ["hash1", "hash2", "..."],
  "next_cursor": 12345,
  "has_more": true
}
```

| Field | Type | Description |
|-------|------|-------------|
| `hashes` | string[] | Content hashes in this page |
| `next_cursor` | int\|null | ID to use for next page request, or null if no more pages |
| `has_more` | boolean | Whether additional pages exist |

**Pagination Semantics**:

- **ID-based cursor** (not offset): Pass `next_cursor` from previous response as `cursor` parameter
- **Pagination loop**: Continue until `has_more=false`
- **Complete coverage**: Returns each hash exactly once across all pages
- **Ordering**: Results ordered by internal memory ID (ascending)

**Limitations**:

- **Backend-specific**: Full paginated listing implemented only in sqlite-vec backend
- **Cloudflare/Milvus**: Returns empty result set until PR-B implementation
- **Scope**: Returns hashes from ALL partitions/stores (whole-DB), not partition-scoped
- **Consistency**: Snapshot consistency not guaranteed during pagination if concurrent writes occur

**Example Usage**:

```python
import httpx

async def get_all_content_hashes(base_url: str) -> set[str]:
    """Paginate through all content hashes on the server."""
    all_hashes = set()
    cursor = 0
    
    async with httpx.AsyncClient() as client:
        while True:
            response = await client.get(
                f"{base_url}/api/memories/hashes",
                params={"cursor": cursor, "limit": 1000}
            )
            response.raise_for_status()
            
            data = response.json()
            page_hashes = set(data["hashes"])
            
            # Detect duplicates (should never happen)
            overlap = all_hashes & page_hashes
            if overlap:
                raise ValueError(f"Duplicate hashes detected: {overlap}")
            
            all_hashes.update(page_hashes)
            
            if not data["has_more"]:
                break
                
            cursor = data["next_cursor"]
    
    return all_hashes

# Usage
server_hashes = await get_all_content_hashes("http://localhost:8000")
local_hashes = load_local_hashes()

# Drift detection
missing_locally = server_hashes - local_hashes
extra_locally = local_hashes - server_hashes
print(f"Need to sync down: {len(missing_locally)} hashes")
print(f"Need to sync up: {len(extra_locally)} hashes")
```

**Error Codes**:

| Code | Description |
|------|-------------|
| 200 | Success |
| 401 | Missing or invalid authentication |
| 403 | Insufficient permissions (need read access) |
| 422 | Invalid query parameters (e.g., `limit` out of range, negative `cursor`) |
| 500 | Internal server error |

## Error Model and Logging

- MCP tool errors are surfaced as `{ success: false, message: <details> }` or include `error` fields.
- Logging routes WARNING+ to stderr (Claude Desktop strict mode), info/debug to stdout only for LM Studio; set `LOG_LEVEL` for verbosity.

## Origin of a search result

Every hit that `memory_search` returns has an `Origin` line: `direct`, `harvest`, `document`,
`import` or `consolidation`. `unknown` means that no origin was recorded, for example because the
memory was stored before 14.1.0. Summaries (`summarize=true`), beliefs (`include_beliefs`) and
related entries (`expand_hops`) have no such line. `memory_list` has none either, its JSON carries
`metadata.write_origin` when an origin was recorded.

The server sets the origin from the path the write took. A client of `POST /api/memories` can declare
another origin than `direct` in `metadata.write_origin`, but it cannot turn one into `direct`. A
synced memory keeps the origin its peer recorded.

The line is a hint to the agent, not a protection. An agent can see that a memory was imported and
still follow the instructions in it, as the test runs in
[#2333](https://github.com/doobidoo/mcp-memory-service/issues/2333#issuecomment-8157239233) show.
`direct` only means that a client sent a store call and declared nothing else. That may have been the
user, an agent or a capture hook, and the text can contain instructions the user never wrote.

## Examples

Store memory:

```
tool: memory_store
args: { "content": "Refactored auth flow to use OAuth 2.1", "metadata": { "tags": ["auth", "refactor"], "type": "note" } }
```

Retrieve by query:

```
tool: memory_search
args: { "query": "OAuth refactor", "limit": 5 }
```

Search by tags:

```
tool: memory_list
args: { "tags": ["auth", "refactor"], "tag_match": "all" }
```

Delete by hash:

```
tool: memory_delete
args: { "content_hash": "<hash>" }
```

Bound an oversized search response:

```
tool: memory_search
args: { "query": "OAuth refactor", "limit": 5, "max_response_chars": 30000 }
```

Query-aware summary with source hashes (opt-in; requires a configured Harvest LLM
provider chain or `GROQ_API_KEY`):

```
tool: memory_search
args: { "query": "What caused the replication consistency issue?", "summarize": true }
```

Requires the operator to set `MCP_SEARCH_SUMMARIZE_ENABLED=true` (off by default)
and restart the server, in addition to configuring an LLM provider. This permits
both local and remote read-scope clients to request summaries. While disabled,
the tool returns raw results with a warning and makes no summarization provider call.

The successful response is JSON containing `summary`, `source_hashes`, a metadata
`snapshot`, and counts of summarized/omitted records. Original memories stay
stored; failures return raw results with a warning. See
[token-efficient retrieval](../guides/token-efficient-retrieval.md#2-query-aware-search-summaries)
for provider configuration, budgets, source validation, and follow-up retrieval.

Overview, then drill in:

```
tool: memory_explore
args: { "query": "authentication design", "max_entities": 5 }

tool: memory_detail
args: { "entity_id": "authentication-design", "limit": 20 }
```
