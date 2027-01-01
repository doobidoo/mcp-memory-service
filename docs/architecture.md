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

## Core Components

### 1. Server Layer (`src/mcp_memory_service/server_impl.py`)

The main server implementation that handles MCP protocol communication:

- **Protocol Handler**: Implements the MCP protocol specification
- **Request Router**: Routes incoming requests to appropriate handlers
- **Response Builder**: Constructs protocol-compliant responses
- **Client Detection**: Identifies and adapts to different MCP clients (Claude Desktop, LM Studio, etc.)
- **Logging System**: Client-aware logging with JSON compliance for Claude Desktop

Key responsibilities:
- Async request handling with proper error boundaries
- Global model and embedding cache management
- Lazy initialization of storage backends
- Tool registration and invocation

### 2. Storage Abstraction Layer (`src/mcp_memory_service/storage/`)

Abstract interface that allows multiple storage backend implementations:

#### Base Interface (`storage/base.py`)
```python
class MemoryStorage(ABC):
    async def initialize(self) -> None:
        """Initialize the storage backend."""
        pass

    async def store(self, memory: Memory) -> Tuple[bool, str]:
        """Store a memory object."""
        pass

    async def retrieve(self, query: str, n_results: int) -> List[MemoryQueryResult]:
        """Retrieve memories based on semantic similarity."""
        pass

    async def search_by_tag(self, tags: List[str]) -> List[Memory]:
        """Search memories by tags."""
        pass

    async def delete(self, content_hash: str) -> Tuple[bool, str]:
        """Delete a memory by content hash."""
        pass

    async def recall_memory(self, query: str, n_results: int) -> List[Memory]:
        """Recall memories using natural language time queries."""
        pass
```

#### Hybrid Backend (`storage/hybrid.py`) ⭐ **RECOMMENDED**
- **Recommended for production** - Best performance with cloud synchronization (the default backend is sqlite_vec)
- **Primary storage**: SQLite-vec for ultra-fast local reads (~5ms)
- **Secondary storage**: Cloudflare (default) or another Memory Service over HTTP (`MCP_HYBRID_SECONDARY_BACKEND=http` with `MCP_HYBRID_SECONDARY_URL`)
- **Background sync**: Zero user-facing latency with async operation queue
- **Graceful degradation**: Works offline, automatically syncs when cloud available
- **Capacity monitoring**: Tracks Cloudflare limits and provides warnings
- **Use cases**: Production deployments, multi-device users, cloud-backed local performance

#### Cloudflare Backend (`storage/cloudflare.py`)
- Cloud-native storage using Cloudflare D1 (SQL) + Vectorize (vectors)
- Global edge distribution for low-latency access worldwide
- Serverless architecture with no infrastructure management
- Automatic scaling and high availability
- **Limits**: 10GB D1 database, 5M vectors in Vectorize
- **Use cases**: Cloud-only deployments, serverless environments, no local storage

#### SQLite-vec Backend (`storage/sqlite_vec.py`)
- Lightweight, fast local storage (5ms read latency)
- Native SQLite with vec0 extension for vector similarity
- ONNX Runtime embeddings (no PyTorch dependency)
- Minimal memory footprint and dependencies
- **Use cases**: Development, single-device deployments, or as primary in Hybrid backend

#### Multi-client access
There is no separate client backend. Several MCP clients on one machine share a
SQLite-vec database through WAL mode plus `busy_timeout` (see `MCP_MEMORY_SQLITE_PRAGMAS`),
and remote or many-client setups run one HTTP server that everyone talks to
(`memory launch`, then the REST API or the MCP-over-HTTP shim in `web/api/mcp.py`).
Details: [integrations/multi-client.md](integrations/multi-client.md). A proxy backend
(`storage/http_client.py`) that auto-detected a running HTTP server existed until v11.11;
it had been unable to start since v7.5.0 and was removed.

> **Historical note:** Earlier releases supported a ChromaDB backend. It was removed in v8.0.0. See [guides/chromadb-migration.md](guides/chromadb-migration.md) if you still have legacy data to migrate.

### 3. Models Layer (`src/mcp_memory_service/models/`)

Data structures and validation:

```python
@dataclass
class Memory:
    content: str
    content_hash: str
    memory_type: Optional[str]
    tags: List[str]
    metadata: Dict[str, Any]
    created_at: Optional[float]
    updated_at: Optional[float]
```

### 4. Web Interface (`src/mcp_memory_service/web/`)

Modern web dashboard for memory management:

- **Frontend**: Static HTML/JavaScript dashboard (web/static/)
- **API Routes**: RESTful endpoints for memory operations
- **Server-Sent Events**: Real-time updates
- **Authentication**: API key-based authentication
- **Health Monitoring**: System status and metrics

### 5. Configuration Management (`src/mcp_memory_service/config/`)

Environment-based configuration with sensible defaults:

- Storage backend selection
- Model selection and caching
- Platform-specific optimizations
- Hardware acceleration detection (CUDA, MPS, DirectML, ROCm)
- Network configuration (HTTP, HTTPS, mDNS)

## Key Design Patterns

### Async/Await Pattern
All I/O operations use Python's async/await for non-blocking execution:
```python
async def store_memory(self, content: str) -> Memory:
    embedding = await self._generate_embedding(content)
    memory = await self.storage.store(content, embedding)
    return memory
```

### Lazy Initialization
Resources are initialized only when first needed:
```python
async def _ensure_storage_initialized(self):
    if self.storage is None:
        self.storage = await create_storage_backend()
    return self.storage
```

### Global Caching Strategy
Model and embedding caches are shared globally to reduce memory usage:
```python
_MODEL_CACHE = {}
_EMBEDDING_CACHE = LRUCache(maxsize=1000)
```

### Platform Detection and Optimization
Automatic detection and optimization for different platforms:
- **macOS**: MPS acceleration for Apple Silicon
- **Windows**: CUDA or DirectML
- **Linux**: CUDA, ROCm, or CPU
- **Fallback**: ONNX Runtime for compatibility

## MCP Protocol Operations

### Core Memory Operations

| Operation | Description | Parameters |
|-----------|-------------|------------|
| `memory_store` | Store new memory with tags | content, tags, metadata |
| `memory_search` | Semantic, tag, and time-based search | query, tags, time_expr, limit |
| `memory_delete` | Delete by hash or by tags | content_hash, tags[] |

### Utility Operations

| Operation | Description | Parameters |
|-----------|-------------|------------|
| `check_database_health` | Health status | - |
| `memory_stats` | Cache statistics | - |

## Data Flow

### Memory Storage Flow
```
1. Client sends memory_store request
2. Server validates and enriches metadata
3. Content is hashed for deduplication
4. Text is embedded using sentence transformers
5. Memory is stored in vector database
6. Confirmation returned to client
```

### Memory Retrieval Flow
```
1. Client sends memory_search request
2. Query is embedded to vector representation
3. Vector similarity search performed
4. Results ranked by similarity score
5. Metadata enriched results returned
```

### Time-Based Recall Flow
```
1. Client sends memory_search with time expression
2. Time parser extracts temporal boundaries
3. Semantic query combined with time filter
4. Filtered results returned chronologically
```

Calendar expressions such as `today`, `last week`, and a bare date resolve against the
**host's local calendar day**, and the date-based deletion paths use the same boundaries, so
recalling and deleting "2026-09-04" cover the same memories. Timestamps themselves are stored
as UTC epochs; only the calendar boundary is local. An explicit ISO datetime passed to the
`after`/`before` search filters is still read as UTC when it carries no offset.

## Performance Optimizations

### Model Caching
- Sentence transformer models cached globally
- Single model instance shared across requests
- Lazy loading on first use

### Embedding Cache
- LRU cache for frequently used embeddings
- Configurable cache size
- Cache hit tracking for optimization

### Query Optimization
- Batch processing for multiple operations
- Connection pooling for database access
- Async I/O for non-blocking operations

### Platform-Specific Optimizations
- Hardware acceleration auto-detection
- Optimized tensor operations per platform
- Fallback strategies for compatibility

## Security Considerations

### Authentication
- API key-based authentication for HTTP endpoints
- Bearer token support
- Per-client authentication in multi-client mode

### Data Privacy
- Content hashing for deduplication
- Client isolation in shared deployments

### Network Security
- HTTPS support with SSL/TLS
- CORS configuration for web access
- Rate limiting for API endpoints

## Deployment Architectures

### Production (Hybrid Backend) ⭐ **RECOMMENDED**
- **Local performance**: SQLite-vec for 5ms read latency
- **Cloud persistence**: Cloudflare for multi-device sync and backup
- **Background sync**: Zero user-facing latency, async operation queue
- **Offline capability**: Full functionality without internet, syncs when available
- **Multi-device**: Access same memories across desktop, laptop, mobile
- **Use cases**: Individual users, teams with personal instances, production deployments
- **Setup**: `install.py --storage-backend hybrid` or set `MCP_MEMORY_STORAGE_BACKEND=hybrid`

### Cloud-Only (Cloudflare Backend)
- **Serverless deployment**: No local storage, pure cloud architecture
- **Global edge**: Cloudflare's worldwide network for low latency
- **Automatic scaling**: Handles traffic spikes without configuration
- **Use cases**: Serverless environments, ephemeral containers, CI/CD systems
- **Limits**: 10GB D1 database, 5M vectors in Vectorize
- **Setup**: `install.py --storage-backend cloudflare` or set `MCP_MEMORY_STORAGE_BACKEND=cloudflare`

### Development (SQLite-vec Backend)
- **Lightweight**: Minimal dependencies, fast startup
- **Local-only**: No cloud connectivity required
- **Fast iteration**: 5ms read latency, no sync overhead
- **Use cases**: Development, testing, single-device prototypes
- **Setup**: `install.py --storage-backend sqlite_vec` or set `MCP_MEMORY_STORAGE_BACKEND=sqlite_vec`

### Multi-Client Shared (HTTP Server)
- **Centralized HTTP server** with shared memory pool
- **Multiple clients** connect via API (Claude Desktop, VS Code, custom apps)
- **Authentication**: API key-based access control
- **Use cases**: Team collaboration, shared organizational memory
- **Setup**: Enable HTTP server with `MCP_HTTP_ENABLED=true`, clients use the REST API or MCP-over-HTTP

## Extension Points

### Custom Storage Backends
Implement the `MemoryStorage` abstract base class:
```python
class CustomStorage(MemoryStorage):
    async def store(self, memory: Memory) -> Tuple[bool, str]:
        # Custom implementation
```

### Custom Embedding Models
Replace the default sentence transformer:
```bash
export MCP_EMBEDDING_MODEL="your-model/name"
```

### Protocol Extensions
Add new operations via tool registration:
```python
types.Tool(
    name="custom_operation",
    description="Custom memory operation",
    inputSchema={
        "type": "object",
        "properties": {
            "param1": {
                "type": "string",
                "description": "First parameter"
            },
            "param2": {
                "type": "integer",
                "description": "Second parameter",
                "default": 0
            }
        },
        "required": ["param1"],
        "additionalProperties": false
    }
)
```

## Future Enhancements

### Planned Features (See Issue #91)
- **WFGY Semantic Firewall** - Enhanced memory reliability with 16 failure mode detection/recovery
- **Ontology Foundation Layer** (Phase 0) - Controlled vocabulary, taxonomy, knowledge graph
- Automatic memory consolidation
- Semantic clustering
- Memory importance scoring
- Cross-conversation threading

### Under Consideration
- **Agentic RAG** for intelligent retrieval (see Discussion #86)
- **Graph-based memory relationships** (ontology pipeline integration)
- Memory compression strategies
- Federated learning from memories
- Real-time collaboration features
- Advanced visualization tools

## References

- [MCP Protocol Specification](https://modelcontextprotocol.io/docs)
- [SQLite Vec Extension](https://github.com/asg017/sqlite-vec)
- [Cloudflare Vectorize](https://developers.cloudflare.com/vectorize/)
- [Cloudflare D1](https://developers.cloudflare.com/d1/)
- [Sentence Transformers](https://www.sbert.net/)