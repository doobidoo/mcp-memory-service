# MCP Memory Service Architecture

## Overview

MCP Memory Service is a Model Context Protocol server that provides semantic memory and persistent storage capabilities for AI assistants. It enables long-term memory storage with semantic search, time-based recall, and tag-based organization across conversations.

## System Architecture

Two views. The [interactive diagram](https://mcpmemory.services/architecture/) shows how
clients reach the service, with links to the source lines. The module view below shows
which part of the code calls which.

### Module view

```mermaid
flowchart TB
    MCPC["MCP clients"]
    HOOKS["Hooks and plugins<br/>claude-hooks/, opencode/"]
    DASH["Dashboard<br/>web/static/"]
    CLI["CLI<br/>cli/"]

    SRV["MemoryServer<br/>server_impl.py, server/handlers/"]
    REST["REST API and events<br/>web/api/, web/sse.py"]
    PYAPI["Python interface<br/>api/"]

    subgraph features["Features, called by MemoryServer and REST"]
        HARV["Harvest<br/>harvest/"]
        ING["Document loaders<br/>ingestion/"]
        QUAL["Quality scoring<br/>quality/"]
        CONS["Consolidation, scheduler<br/>consolidation/"]
    end

    SVC["MemoryService<br/>services/memory_service.py"]
    KG["Knowledge graph<br/>reasoning/, storage/graph.py,<br/>storage/milvus_graph.py"]
    SYNC["Delta sync<br/>storage/sync/"]
    STORE["MemoryStorage, storage/<br/>SQLite-vec, Cloudflare, Hybrid, Milvus"]
    PEER["Another Memory Service"]

    MCPC -->|"stdio, SSE, Streamable HTTP,<br/>/mcp in the HTTP app"| SRV
    HOOKS -->|HTTP| REST
    HOOKS -->|"session start"| PYAPI
    DASH -->|HTTP| REST
    CLI -->|ingest| ING
    CLI -->|status| STORE

    SRV --> features
    REST --> features
    SRV -->|"store, list"| SVC
    REST -->|"store, list"| SVC
    SRV -->|"search, other tools"| STORE
    REST -->|"search, other endpoints"| STORE
    SRV -->|"graph tools"| KG
    PYAPI --> STORE

    HARV --> SVC
    SVC --> QUAL
    SVC -->|"entities, contradictions"| KG
    SVC --> STORE
    CONS --> KG
    CONS --> STORE
    CONS -->|opt-in| SYNC

    SYNC --> STORE
    SYNC <-->|"pull, push"| PEER
    STORE -->|"hybrid secondary"| PEER
```

What the arrows leave out:

- **Scheduler.** The HTTP app and `MemoryServer` can both start it, `MemoryServer` only
  with consolidation enabled. When `/mcp` runs inside the HTTP app, it uses the app's
  scheduler. The scheduler can also run a harvest.
- **Search.** `MemoryService` only runs the retrieval plugins on the results of the
  `memory_search` tool and the `/api/search` endpoints.
- **Ingestion.** The loaders only split documents into chunks. The caller (MCP tool, REST
  endpoint or CLI) writes the chunks to the storage backend itself, without `MemoryService`.
- **Embeddings.** The storage backend makes them for storing and searching, not
  `MemoryService`. The bootstrap profile also loads the ONNX model itself to drop duplicates.
- **Hooks.** For semantic queries, the session-start hook of Claude Code tries the Python
  interface first and falls back to its HTTP or MCP client. Its tag searches always use that
  client. The OpenCode plugin uses HTTP.
- **Delta sync.** It needs a SQLite database, so it works with the SQLite-vec and Hybrid
  backends. Only an instance with peers configured starts a sync. It pulls from and pushes
  to the REST API of the other instance (`web/api/sync_events.py`). Setup:
  [self-hosted sync hub](guides/self-hosted-sync-hub.md).
- **Remote MCP.** `memory_harvest` and `memory_ingest` read local files, so they are not
  offered over SSE, Streamable HTTP or `/mcp`.
- **`sync/` is not delta sync.** That package holds JSON export and import, a mem0 converter
  and the Litestream setup. Sync between instances lives in `storage/sync/`.
- **`mcp_server.py`** is a separate FastMCP server behind the `mcp-memory-server` command.
  `memory server` does not use it.

## Core components

### MCP server (`server_impl.py`, `tools/`, `server/`)

`MemoryServer` speaks MCP over stdio, SSE and Streamable HTTP. Tools are declared in
`tools/registry.py`, mapped to handlers in `tools/routing.py` and implemented in
`server/handlers/`. Which of them a client sees depends on the
[tool profile](mastery/configuration-guide.md#mcp-tool-profiles). The
[API reference](mastery/api-reference.md#mcp-tools) describes the core ones,
`tools/registry.py` has the full list.

### Service layer (`services/memory_service.py`)

`MemoryService` holds the shared rules for writing a memory. The MCP tool, the REST endpoint
and harvest store through it. Document ingestion does not: it writes to the storage backend
directly. See [Storing a memory](#storing-a-memory).

### Storage (`storage/`)

`MemoryStorage` in `storage/base.py` is the abstract class behind every backend. A backend
has to implement `initialize`, `store`, `retrieve`, `search_by_tag`, `search_by_tags`,
`delete`, `delete_by_tag`, `get_by_hash`, `get_by_exact_content`, `cleanup_duplicates`,
`update_memory_metadata` and the properties `max_content_length` and `supports_chunking`.
`search_memories`, which serves the `memory_search` tool, is written in the base class. Only
Milvus has its own version.

`MCP_MEMORY_STORAGE_BACKEND` selects the backend. The HTTP app creates it through
`storage/factory.py`. `MemoryServer` (`server_impl.py`) and the CLI (`cli/utils.py`) have
their own selection code.

| Value | Code | Where the data lives |
|---|---|---|
| `sqlite_vec` | `storage/sqlite_vec.py` | One SQLite file, vectors through the sqlite-vec extension |
| `hybrid` | `storage/hybrid.py` | The same local file, copied in the background to Cloudflare or to another Memory Service over HTTP (`storage/remote_http.py`) |
| `cloudflare` | `storage/cloudflare.py` | Rows in D1, vectors in Vectorize, large content in R2 if configured |
| `milvus` | `storage/milvus.py` | A local Milvus Lite file, a Milvus server or Zilliz Cloud |

Which one to choose, with limits and setup: [storage backends](guides/STORAGE_BACKENDS.md).

#### Multi-client access

There is no separate client backend. Several MCP clients on one machine share a
SQLite-vec database through WAL mode plus `busy_timeout` (see `MCP_MEMORY_SQLITE_PRAGMAS`),
and remote or many-client setups run one HTTP server that everyone talks to
(`memory launch`, then the REST API or the MCP-over-HTTP shim in `web/api/mcp.py`).
Details: [integrations/multi-client.md](integrations/multi-client.md). A proxy backend
(`storage/http_client.py`) that auto-detected a running HTTP server existed until v11.11;
it had been unable to start since v7.5.0 and was removed.

> **Historical note:** Earlier releases supported a ChromaDB backend. It was removed in v8.0.0. See [guides/chromadb-migration.md](guides/chromadb-migration.md) if you still have legacy data to migrate.

### Embeddings (`storage/mixins/embeddings.py`, `embeddings/`)

The SQLite-vec backend, also as the local part of Hybrid, chooses in this order:

1. An external API, if `MCP_EXTERNAL_EMBEDDING_URL` is set. Hybrid ignores the setting.
   If the API cannot be reached, there is no fallback: the HTTP app does not start, and
   `memory server` starts but its storage tools return errors.
2. ONNX Runtime, unless `MCP_MEMORY_USE_ONNX` turns it off. It uses CUDA or CoreML when
   available, otherwise the CPU. `MCP_MEMORY_ONNX_PROVIDERS` selects other providers.
3. sentence-transformers, if installed.
4. Hash vectors, which carry no meaning. By default they are refused on a database that
   already holds data, unless it is marked as using them.

Milvus always uses sentence-transformers, and Cloudflare uses Workers AI. Models and
settings: [embedding model](mastery/configuration-guide.md#embedding-model).

Loaded models and recent embeddings are cached per process, and
`server/cache_manager.py` keeps storage and service instances between tool calls.

### Models (`models/`)

`Memory` in `models/memory.py` has the content, its hash, tags, a memory type, free-form
metadata, the embedding, and the creation and update times. Tags and type are fields of
their own, not metadata. The allowed types are in the [memory ontology](memory-ontology.md).

### Web (`web/`)

One FastAPI app serves the dashboard, the REST API, server-sent events, MCP over HTTP at
`/mcp`, and the OAuth endpoints when OAuth is enabled. Start it with `memory launch`.

### Configuration (`config/`)

One module per topic for the shared settings, read from environment variables. Many features
read their own variables directly. The
[configuration guide](mastery/configuration-guide.md) lists the settings with their defaults.

## Data flow

### Storing a memory

1. `memory_store` or `POST /api/memories` calls `MemoryService.store_memory`.
2. It normalizes the tags, turns an unknown memory type into `observation`, and records
   the author and the origin if they are known.
3. Content above the length limit of the backend is split into chunks, unless
   `MCP_ENABLE_AUTO_SPLIT=false`. Each memory gets a hash of its content.
4. The storage backend checks for duplicates, creates the embedding and writes the memory.
5. Quality scoring and `on_store` plugins follow, as far as they are enabled. Entity linking,
   if enabled, runs only for memories that were not split.

### Searching

1. `memory_search` and the `/api/search` endpoints query the storage backend directly.
2. `memory_search` has four modes: `semantic` (the default) compares embeddings, `hybrid`
   adds keyword ranking, `exact` looks for the literal text, and `ranked` also weighs
   quality and, except on Milvus, how often a memory was retrieved. On Cloudflare `hybrid`
   works like `semantic`. Milvus uses keyword ranking in both, if the collection supports it.
   Tags and time ranges narrow the result. In `semantic` and `hybrid` they also work without
   a query.
3. Retrieval plugins run on the results before they are returned.

### Time expressions

Calendar expressions such as `today`, `last week`, and a bare date resolve against the
**host's local calendar day**, and the date-based deletion paths use the same boundaries, so
recalling and deleting "2026-09-04" cover the same memories. Timestamps themselves are stored
as UTC epochs; only the calendar boundary is local. An explicit ISO datetime passed to the
`after`/`before` search filters is still read as UTC when it carries no offset.

## Security

- **Authentication.** The HTTP app accepts an API key or, when OAuth is enabled, an OAuth
  access token. Without either it refuses access to memories, unless
  `MCP_ALLOW_ANONYMOUS_ACCESS=true`. The dashboard page itself and the basic health check are
  open. Scopes separate read, write and admin access. Setup: [OAuth](oauth-setup.md).
- **Network.** Started with `memory launch`, the HTTP app listens on the loopback address
  only by default. In the Docker image it listens on all interfaces. HTTPS and the allowed
  CORS origins are [settings](mastery/configuration-guide.md#httphttps-interface).
- **Local files.** MCP tools that read file paths are not offered to remote clients. The REST
  harvest endpoint reads only below `~/.claude/projects`.
- **Rate limits.** MCP tool calls can be limited per caller. That keeps cooperating agents
  from crowding each other out. It is not protection against abuse, because the client
  chooses its own name.

Reporting a vulnerability: [SECURITY.md](../SECURITY.md).

## Deployment

| Setup | How |
|---|---|
| One machine, one or more MCP clients | Each client starts `memory server`. They share the SQLite-vec file. |
| Dashboard, REST API or several machines | One HTTP server, started with `memory launch`: [multi-client setup](integrations/multi-client.md) |
| A local copy on every device | Hybrid, or SQLite-vec with delta sync to your own server: [self-hosted sync hub](guides/self-hosted-sync-hub.md) |
| Container | [Docker](deployment/docker.md) |
| Always-on server | [Production guide](deployment/production-guide.md) |

## Extending

New MCP tools, storage backends and document loaders each have a fixed place in the code.
The steps are in [extension points](../.claude/directives/extending.md).

## Planned work

See the roadmap in the wiki, linked from [ROADMAP.md](ROADMAP.md), and the
[open issues](https://github.com/doobidoo/mcp-memory-service/issues).

## References

- [MCP Protocol Specification](https://modelcontextprotocol.io/docs)
- [SQLite Vec Extension](https://github.com/asg017/sqlite-vec)
- [Cloudflare Vectorize](https://developers.cloudflare.com/vectorize/)
- [Cloudflare D1](https://developers.cloudflare.com/d1/)
- [Milvus](https://milvus.io/docs)
- [Sentence Transformers](https://www.sbert.net/)
