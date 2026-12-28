# Storage Backend Comparison and Selection Guide

**MCP Memory Service** supports four storage backends, each optimized for different deployment patterns — single-user development, cloud-only edge deployments, production use with local reads and cloud durability, and dedicated vector-database deployments that scale from a local file up to a managed cloud service.

> **Looking for the legacy backend?** The previous vector-database backend was removed in v7.x. See the historical migration guide under `docs/guides/` for the upgrade path.

## Quick Comparison

| Feature | SQLite-vec | Cloudflare | Hybrid | Milvus |
|---------|------------|------------|--------|--------|
| **Read latency** | ~5ms (local) | Network-dependent | ~5ms (local reads) | ~5ms (Milvus Lite local) / network (server, cloud) |
| **Write latency** | Local disk | Network round-trip | Local disk + async cloud sync | Milvus Lite file / server round-trip |
| **Persistence** | Single file on disk | D1 + Vectorize + optional R2 | Local SQLite + Cloudflare mirror | Single file (Lite) or external Milvus / Zilliz Cloud |
| **Setup complexity** | Minimal — no credentials | Requires Cloudflare account + API token | Requires Cloudflare credentials | Minimal for Lite; token required for Zilliz Cloud |
| **Best for** | Development, single-user | Edge / cloud-only deployments | **Production (recommended default)** | Dedicated vector DB deployments, scaling to millions+ |
| **Offline operation** | Yes | No | Yes (syncs when online) | Yes (Lite) / depends on server location |
| **Multi-device sync** | Via [delta-sync](self-hosted-sync-hub.md#delta-sync-between-clients-optional) to your own hub | Yes (via Cloudflare) | Yes (via Cloudflare background sync) | Yes (Milvus server / Zilliz Cloud shared) |
| **Scale ceiling** | ~100K+ memories | Vectorize-limited (millions) | Same as Cloudflare | ~1M (Lite) / billions (server, Zilliz Cloud) |
| **External embedding APIs** | Supported (Ollama, vLLM, TEI, OpenAI-compatible) | Not supported | Not supported | Not supported (uses local sentence-transformers) |

All four backends implement the same `MemoryStorage` interface and expose identical MCP tools and REST endpoints. The choice is about where data lives, not what you can do with it.

## When to Choose SQLite-vec

### Ideal For:
- **Local development** and rapid iteration
- **Single-user deployments** where cloud sync isn't needed
- **Air-gapped or offline** environments
- **External embedding APIs** — the only backend compatible with `MCP_EXTERNAL_EMBEDDING_URL` (Ollama, vLLM, TEI, OpenAI-compatible endpoints)
- **Portable deployments** — the entire store is a single `.db` file you can copy, back up, or move

### Technical Characteristics:
- Uses the `sqlite-vec` extension for KNN semantic search
- ONNX embeddings (sentence-transformers/all-MiniLM-L6-v2) by default — no PyTorch required
- ACID transactions via SQLite
- ~5ms read latency on typical hardware
- Supports WAL mode for concurrent HTTP + MCP server access

### Example:
```bash
export MCP_MEMORY_STORAGE_BACKEND=sqlite_vec
pip install -e ".[sqlite]"
```

## When to Choose Cloudflare

### Ideal For:
- **Cloud-only deployments** where no local storage is available (Workers, serverless runtimes)
- **Edge-deployed agents** running close to Cloudflare infrastructure
- **Shared team stores** where multiple clients read/write the same source of truth without a local cache

### Technical Characteristics:
- **D1** (Cloudflare's managed SQLite) stores memory rows and metadata
- **Vectorize** stores and queries embeddings (KNN)
- **R2** (optional) for large content payloads above the configured threshold
- Cloudflare-hosted embedding models (e.g. `@cf/baai/bge-base-en-v1.5`)
- Performance is network-dependent — every read is a round-trip

### Example:
```bash
export MCP_MEMORY_STORAGE_BACKEND=cloudflare
pip install -e ".[full]"
```

## When to Choose Hybrid (Recommended)

### Ideal For:
- **Production deployments** — this is the recommended default
- **Multi-device setups** — Claude Desktop on laptop, HTTP dashboard on a server, all reading consistent state
- **Any use case that wants local-read speed + cloud durability**

### Technical Characteristics:
- Local SQLite-vec handles all reads → ~5ms latency, same as pure SQLite-vec
- Background worker syncs writes to Cloudflare (D1 + Vectorize) on a configurable interval
- Survives Cloudflare outages (keeps serving local reads) and local disk loss (can restore from Cloudflare)
- Default configuration: sync every 5 minutes, batch size 100

### Recommended Configuration:
By default, each process uploads only the memories it writes itself. For the MCP server a client starts with `memory server`, there are two ways to run it next to the HTTP server:

- **`hybrid` with the Cloudflare credentials** in its environment: it syncs its own writes. Without the credentials it exits at startup.
- **`sqlite_vec` on the same database**: it needs no credentials, and its writes stay local until the HTTP server pushes them. Either call `POST /api/sync/force` there, or let it forward new writes on a schedule: set `MCP_SYNC_EVENTLOG=on` for both processes and `MCP_SYNC_SCHEDULE=15m` for the HTTP server. The schedule covers what is written after its first cycle.

`MCP_HYBRID_SYNC_OWNER=http` switches `mcp-memory-server` to the local database, but it still needs the credentials to start. `memory server` ignores the setting.

### HTTP Secondary Backend (Alternative to Cloudflare):
For self-hosted or on-premise deployments, the Hybrid backend can sync to a remote HTTP MCP Memory Service instead of Cloudflare:

- Set `MCP_HYBRID_SECONDARY_BACKEND=http` to use HTTP backend
- Configure `MCP_HYBRID_SECONDARY_URL` with the remote service's base URL
- Optionally set `MCP_HYBRID_SECONDARY_API_KEY` for authentication
- Use `MCP_HYBRID_SECONDARY_AUTH_STYLE=x-api-key` for services behind nginx with basic auth
- Set `MCP_HYBRID_SECONDARY_BASIC_USER` and `MCP_HYBRID_SECONDARY_BASIC_PASS` for nginx layer authentication

This provides the same local SQLite-vec read performance with background sync to your own HTTP-accessible MCP Memory Service hub, avoiding the need for Cloudflare accounts. How to run the hub itself (backend, API key, sync owner, re-embedding) is in [self-hosted-sync-hub.md](self-hosted-sync-hub.md).

> **Embedding model must match.** The client and the hub must use the same
> `MCP_EMBEDDING_MODEL`. On startup the client verifies the hub's model via
> `GET /api/health/model` and refuses to start (fail-closed) on a mismatch or an
> unreachable model, since divergent models produce incomparable vectors and
> degrade recall. See the configuration guide, "Embedding model match", for details
> and the re-embed requirement when changing models.

```bash
export MCP_MEMORY_STORAGE_BACKEND=hybrid
export MCP_HYBRID_SECONDARY_BACKEND=http
export MCP_HYBRID_SECONDARY_URL=https://hub.example.com:8443
export MCP_HYBRID_SECONDARY_API_KEY=your-api-key-here
# For service behind nginx with basic auth:
export MCP_HYBRID_SECONDARY_AUTH_STYLE=x-api-key
export MCP_HYBRID_SECONDARY_BASIC_USER=nginx-user
export MCP_HYBRID_SECONDARY_BASIC_PASS=nginx-password
```

### Example:
```bash
export MCP_MEMORY_STORAGE_BACKEND=hybrid
export MCP_HYBRID_SYNC_OWNER=http
pip install -e ".[full]"
```

## When to Choose Milvus

### Ideal For:
- **Dedicated vector-database deployments** — you already run Milvus (self-hosted or Zilliz Cloud) for other workloads and want memories in the same store
- **Scaling beyond SQLite-vec** — collections that grow past the ~100K–1M comfort zone of SQLite-vec
- **Shared team stores without Cloudflare** — a self-hosted Milvus or Zilliz Cloud endpoint as the source of truth
- **Quick local iteration** — Milvus Lite is a single local file with zero external dependencies, like SQLite-vec

### Technical Characteristics:
- One codebase, three deployment modes — all use the same `pymilvus` MilvusClient API:
  - **Milvus Lite**: single file on disk (`milvus.db`), no daemon required
  - **Self-hosted Milvus**: HTTP/gRPC endpoint (e.g. Docker)
  - **Zilliz Cloud**: managed endpoint with a token
- AUTOINDEX + COSINE metric — works identically across all three modes
- Embeddings generated locally via sentence-transformers (same model used by SQLite-vec)
- Hard delete semantics — no tombstone overhead during vector search

### Example:
```bash
export MCP_MEMORY_STORAGE_BACKEND=milvus
# Milvus Lite (default) — just works:
export MCP_MILVUS_URI=./milvus.db

# Or point at a Milvus server / Zilliz Cloud:
# export MCP_MILVUS_URI=http://localhost:19530
# export MCP_MILVUS_URI=https://xxx.zillizcloud.com
# export MCP_MILVUS_TOKEN=your-zilliz-token

pip install -e ".[milvus]"
```

Deep dive: [Milvus Backend Guide](../milvus-backend.md).

## Deployment Compatibility Matrix

The right backend is driven by connectivity, privacy, and scale — not by hardware. Use this matrix to pick based on deployment pattern:

### Single-user laptop, offline-capable
```
Recommended: sqlite_vec (or hybrid if you also want cloud backup)
Why:         No network dependency; single-file portability.
Config:
  MCP_MEMORY_STORAGE_BACKEND=sqlite_vec
```

If the laptop should share memories with a server of your own, keep `sqlite_vec` and add
delta-sync: it works offline and catches up once the server is reachable again. See
[A laptop that is often offline](self-hosted-sync-hub.md#a-laptop-that-is-often-offline).
Hybrid with an HTTP secondary does not fit here, because it refuses to start while the
server is unreachable.

### Production workstation with cloud backup
```
Recommended: hybrid
Why:         Local 5ms reads + Cloudflare durability. Best of both.
Config:
  MCP_MEMORY_STORAGE_BACKEND=hybrid
  MCP_HYBRID_SYNC_OWNER=http
```

### Team collaboration (multiple clients, shared state)
```
Recommended: hybrid (on each client) OR cloudflare (if no local disk)
Why:         Hybrid keeps each client fast; Cloudflare is the shared ground truth.

Alternative: hybrid with HTTP secondary backend (self-hosted)
Why:         Same performance but syncs to your own MCP Memory Service hub instead of Cloudflare.
Config:
  MCP_MEMORY_STORAGE_BACKEND=hybrid
  MCP_HYBRID_SECONDARY_BACKEND=http
  MCP_HYBRID_SECONDARY_URL=https://hub.example.com
```

### Serverless / edge (Cloudflare Workers, no local FS)
```
Recommended: cloudflare
Why:         Only backend that doesn't require persistent local storage.
Config:
  MCP_MEMORY_STORAGE_BACKEND=cloudflare
```

### Air-gapped / high-privacy environment
```
Recommended: sqlite_vec
Why:         No network egress; all data stays on-host.
Config:
  MCP_MEMORY_STORAGE_BACKEND=sqlite_vec
```

### Using an external embedding server (Ollama, vLLM, TEI)
```
Recommended: sqlite_vec (required)
Why:         External embedding APIs are only supported with the sqlite_vec backend.
Config:
  MCP_MEMORY_STORAGE_BACKEND=sqlite_vec
  MCP_EXTERNAL_EMBEDDING_URL=http://localhost:8890/v1/embeddings
  MCP_EXTERNAL_EMBEDDING_MODEL=nomic-embed-text
```

### Using Milvus as your vector database
```
Recommended: milvus
Why:         Scale to millions+ of memories on a dedicated Milvus server or
             Zilliz Cloud endpoint; or run Milvus Lite locally as a single file.
Config (Milvus Lite — local file):
  MCP_MEMORY_STORAGE_BACKEND=milvus
  MCP_MILVUS_URI=./milvus.db

Config (self-hosted Milvus server):
  MCP_MEMORY_STORAGE_BACKEND=milvus
  MCP_MILVUS_URI=http://localhost:19530

Config (Zilliz Cloud):
  MCP_MEMORY_STORAGE_BACKEND=milvus
  MCP_MILVUS_URI=https://xxx.zillizcloud.com
  MCP_MILVUS_TOKEN=your-zilliz-token
```

## Performance Notes

**Concrete numbers** (from production and CLAUDE.md):
- **~5ms reads** on SQLite-vec local storage
- **~600MB** resident memory for a warmed service with embedding model loaded
- **534,628× speedup** from global singleton caching introduced in v8.26.0 — prevents redundant storage re-initialization across MCP tool calls

**Qualitative characteristics:**
- **SQLite-vec**: disk-bound; performance scales with SSD speed and memory-mapped cache size (`cache_size` pragma)
- **Cloudflare**: network-bound; latency tracks your connection RTT to the nearest Cloudflare PoP. Expect 10× higher read latency than local
- **Hybrid**: reads match SQLite-vec; writes return as soon as the local commit lands (cloud sync is asynchronous and batched)

**Storage footprint:**
- SQLite-vec: single `.db` file (memories + embeddings + FTS5 + graph tables in one database)
- Cloudflare: D1 rows + Vectorize index + optional R2 for large payloads
- Hybrid: local `.db` file **plus** Cloudflare footprint

## Feature Parity

All four backends expose identical capabilities via the `MemoryStorage` interface:
- Semantic search (KNN over embeddings)
- Tag-based filtering
- Natural-language time queries ("yesterday", "last week")
- Full-text search (SQLite-vec and Hybrid use FTS5; Cloudflare uses D1's SQL LIKE with indexes)
- Duplicate detection via content hashes
- Memory consolidation and quality scoring
- Knowledge graph associations (v9.0.0+)

## Migration Between Backends

Migration scripts live in `scripts/migration/`. Not every direction has a dedicated script — the supported paths are below.

### SQLite-vec → Cloudflare
```bash
python scripts/migration/migrate_to_cloudflare.py migrate \
  --source sqlite_vec \
  --source-path /path/to/your/sqlite_vec.db
```
Reads from your local `.db`, writes to D1 + Vectorize. Preserves content, embeddings, tags, timestamps, and metadata. Use the `export` / `import` subcommands instead of `migrate` if you want an intermediate JSON file (useful for backup before cutting over).

### Cloudflare → SQLite-vec
**No dedicated script exists.** The workaround is to run the service in `hybrid` mode temporarily: set `MCP_MEMORY_STORAGE_BACKEND=hybrid` and let the background sync populate a local SQLite-vec database from Cloudflare. Then switch `MCP_MEMORY_STORAGE_BACKEND=sqlite_vec` once the local file is populated.

If you need a fully offline migration, export memories via the REST API (`GET /api/memories`) and re-import them with a small custom script. Open an issue if this is a blocker — a dedicated Cloudflare → SQLite-vec script is a reasonable feature request.

### SQLite-vec → Hybrid / Cloudflare → Hybrid
Hybrid startup pulls Cloudflare memories that are missing from the local SQLite-vec store; it does not upload a local database that already exists. For a clean cutover from SQLite-vec, run the SQLite-vec → Cloudflare migration above first, then set `MCP_MEMORY_STORAGE_BACKEND=hybrid` and restart. From Cloudflare, just switching to `hybrid` is enough — the local database is repopulated from the cloud.

### ChromaDB → SQLite-vec (historical)
ChromaDB is no longer a supported backend and no current release ships a conversion script. Convert the old database with the v7.6.0 release on the [`chromadb-legacy-final`](https://github.com/doobidoo/mcp-memory-service/tree/chromadb-legacy-final) tag, then upgrade:
```bash
git clone https://github.com/doobidoo/mcp-memory-service.git mcp-memory-service-legacy
cd mcp-memory-service-legacy
git checkout chromadb-legacy-final
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[chromadb]"
python scripts/migration/migrate_chroma_to_sqlite.py \
  --chroma-path /path/to/chroma_db --sqlite-path ~/chroma_export.db
```
See [`chromadb-migration.md`](chromadb-migration.md) for the full legacy migration guide.

See [`docs/guides/migration.md`](migration.md) for operational details and [`docs/troubleshooting/database-transfer-migration.md`](../troubleshooting/database-transfer-migration.md) for recovery scenarios.

## Configuration Reference

Full environment variable list: see [`.env.example`](../../.env.example).

### SQLite-vec
```bash
export MCP_MEMORY_STORAGE_BACKEND=sqlite_vec
export MCP_MEMORY_SQLITE_PATH="$HOME/.mcp-memory/memory.db"

# Recommended when running HTTP + MCP servers concurrently (WAL is already the default)
export MCP_MEMORY_SQLITE_PRAGMAS="busy_timeout=15000,cache_size=20000"

# Optional: use an external embedding API (sqlite_vec only)
# export MCP_EXTERNAL_EMBEDDING_URL=http://localhost:8890/v1/embeddings
# export MCP_EXTERNAL_EMBEDDING_MODEL=nomic-embed-text
```

**Claude Desktop config:**
```json
{
  "mcpServers": {
    "memory": {
      "command": "python",
      "args": ["-m", "mcp_memory_service.server"],
      "env": {
        "MCP_MEMORY_STORAGE_BACKEND": "sqlite_vec",
        "MCP_MEMORY_SQLITE_PATH": "/path/to/memory.db"
      }
    }
  }
}
```

### Cloudflare
```bash
export MCP_MEMORY_STORAGE_BACKEND=cloudflare
export CLOUDFLARE_API_TOKEN="your-token"
export CLOUDFLARE_ACCOUNT_ID="your-account-id"
export CLOUDFLARE_D1_DATABASE_ID="your-d1-db-id"
export CLOUDFLARE_VECTORIZE_INDEX="mcp-memory-index"

# Optional: R2 for large content (>1MB)
# export CLOUDFLARE_R2_BUCKET=mcp-memory-content
# export CLOUDFLARE_LARGE_CONTENT_THRESHOLD=1048576

# Optional: override embedding model
# export CLOUDFLARE_EMBEDDING_MODEL=@cf/baai/bge-base-en-v1.5
```

Setup details: [`docs/troubleshooting/cloudflare-api-token-setup.md`](../troubleshooting/cloudflare-api-token-setup.md).

### Hybrid
```bash
export MCP_MEMORY_STORAGE_BACKEND=hybrid

# All Cloudflare vars from above are required
export CLOUDFLARE_API_TOKEN="your-token"
export CLOUDFLARE_ACCOUNT_ID="your-account-id"
export CLOUDFLARE_D1_DATABASE_ID="your-d1-db-id"
export CLOUDFLARE_VECTORIZE_INDEX="mcp-memory-index"

# mcp-memory-server then uses the local database only; memory server ignores this
export MCP_HYBRID_SYNC_OWNER=http

# Optional sync tuning
# export MCP_HYBRID_SYNC_INTERVAL=300     # seconds
# export MCP_HYBRID_BATCH_SIZE=100
# export MCP_HYBRID_SYNC_ON_STARTUP=true
```

**Claude Desktop config without Cloudflare credentials** (the HTTP server runs `hybrid` on the same database):
```json
{
  "mcpServers": {
    "memory": {
      "command": "python",
      "args": ["-m", "mcp_memory_service.server"],
      "env": {
        "MCP_MEMORY_STORAGE_BACKEND": "sqlite_vec"
      }
    }
  }
}
```
This MCP server works on the local database only. How its memories reach Cloudflare: [Recommended Configuration](#recommended-configuration). To let it sync them itself, use `hybrid` and add the four `CLOUDFLARE_*` variables to `env`.

### Milvus
```bash
export MCP_MEMORY_STORAGE_BACKEND=milvus

# Milvus Lite (default): a single local file, no external service required
export MCP_MILVUS_URI=./milvus.db

# Or self-hosted Milvus server:
# export MCP_MILVUS_URI=http://localhost:19530

# Or Zilliz Cloud (token required):
# export MCP_MILVUS_URI=https://xxx.zillizcloud.com
# export MCP_MILVUS_TOKEN=your-zilliz-token

# Optional: override the collection name (default: mcp_memory)
# export MCP_MILVUS_COLLECTION_NAME=mcp_memory
```

> **Why `MCP_MILVUS_*` instead of `MILVUS_*`?**
> pymilvus reserves the `MILVUS_URI` env var and validates it (requires `http(s)://`) at import time, so a local file path in that variable would error before our code runs. Using the `MCP_` prefix avoids that clash.

**Claude Desktop config:**
```json
{
  "mcpServers": {
    "memory": {
      "command": "python",
      "args": ["-m", "mcp_memory_service.server"],
      "env": {
        "MCP_MEMORY_STORAGE_BACKEND": "milvus",
        "MCP_MILVUS_URI": "/path/to/milvus.db"
      }
    }
  }
}
```

Deep dive: [Milvus Backend Guide](../milvus-backend.md).

## Decision Flowchart

```
Start: Choose Storage Backend
│
├── Do you have no local disk (serverless / edge)?
│   └── Yes → cloudflare
│
├── Do you need offline operation / no network egress?
│   └── Yes → sqlite_vec
│
├── Do you need external embedding APIs (Ollama, vLLM, TEI)?
│   └── Yes → sqlite_vec (the only compatible backend)
│
├── Single-user development / local prototyping?
│   └── Yes → sqlite_vec
│
├── Already run Milvus or Zilliz Cloud for other workloads?
│   └── Yes → milvus
│
├── Need to scale past ~1M memories in a dedicated vector DB?
│   └── Yes → milvus (self-hosted server or Zilliz Cloud)
│
└── Production / multi-device / want durability + local speed?
    └── hybrid (recommended default)
```

## Troubleshooting

| Issue | Backend | Fix |
|-------|---------|-----|
| `database is locked` under concurrent HTTP + MCP access | sqlite_vec, hybrid | Set `MCP_MEMORY_SQLITE_PRAGMAS=busy_timeout=15000,cache_size=20000` (WAL is already the default), restart both servers |
| Cloudflare 401 on MCP server startup | hybrid | Check the token. For a client that should not talk to Cloudflare, set `MCP_MEMORY_STORAGE_BACKEND=sqlite_vec`; `memory server` ignores `MCP_HYBRID_SYNC_OWNER` |
| Cloudflare 403 / sync stopped working | cloudflare, hybrid | IPv6 token allowlist mismatch — see [cloudflare-ipv6-issue](../troubleshooting/cloudflare-authentication.md) |
| Token rotation didn't take effect | cloudflare, hybrid | Rotating the token in the Cloudflare dashboard does **not** update local `.env` — update `CLOUDFLARE_API_TOKEN` manually and restart |
| Wrong backend reported on startup | any | Run `python scripts/validation/diagnose_backend_config.py` |
| Sync not running in hybrid mode | hybrid | Check the HTTP server logs; verify `MCP_HYBRID_SYNC_ON_STARTUP` and that the HTTP server (not just MCP) is running |

Full troubleshooting index: [`docs/troubleshooting/`](../troubleshooting/).

## Documentation Links
- [SQLite-vec Backend Deep Dive](../sqlite-vec-backend.md)
- [Migration Guide](migration.md)
- [Setup Guide](../setup-guide.md)
- [Cloudflare API Token Setup](../troubleshooting/cloudflare-api-token-setup.md)
