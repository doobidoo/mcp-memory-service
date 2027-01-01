# MCP Memory Service — Configuration Guide

All configuration is driven via environment variables and sensible defaults resolved in `src/mcp_memory_service/config/`. This page lists every setting specific to this server, other documents link here, and `scripts/ci/check_doc_settings.py` checks the stated defaults.

## Where the `.env` file is read from

Variables set in the server's environment always win. For everything else the
server loads the first `.env` file it finds here:

1. the root of a source checkout (next to `pyproject.toml`)
2. the directory above that checkout
3. `~/.mcp-memory/.env`, the location to use for `pip` and `uvx` installs

A `.env` in the working directory is not read. MCP clients start the server in the
project you have open, so that file belongs to the project. If it contains `MCP_` or
`CLOUDFLARE_` settings, the server logs a warning and ignores it. Move your settings
to `~/.mcp-memory/.env`. For several servers with different settings, set the
variables in each client's or service's configuration.

The dashboard saves settings to the file the server reads, and creates
`~/.mcp-memory/.env` if there is none.

## MCP tool profiles

Set `MCP_MEMORY_TOOL_PROFILE` in the server environment, restart the server and
reconnect clients that cache tool lists. The server reads the setting once at
startup. An unknown value logs a warning and selects the default for the
installed version. See [migrating to v14](../migration/v14-tool-profiles.md).

| Profile | Local stdio | Remote | Advertised tools |
| --- | ---: | ---: | --- |
| `full` (v13.5 and v13.6 default) | 29 | 27 | Individual tools, including mistake notes, quarantine and onboarding |
| `core` (v14 default) | 12 | 11 | Everyday tools and grouped operations below |
| `minimal` | 5 | 5 | `memory_store`, `memory_search`, `memory_list`, `memory_update`, `memory_delete` |

Profiles control discovery. Existing names remain callable under the same
permissions and rate limits, even when omitted from `tools/list`. Use authorization
scopes to restrict access. Remote transports always exclude file ingestion and
transcript harvesting, including their grouped forms.

### Core actions

Pass `action` alongside the original operation's arguments. For example,
call `memory_store` with `{"action":"session","turns":[{"role":"user","content":"Test"}]}`
to save raw turns. To get cache statistics, call `memory_health` with
`{"action":"stats"}`.

| Tool | Operations |
| --- | --- |
| `memory_store` | Omit `action` to store `content`, or use `session` with `turns`. |
| `memory_session` | `bootstrap` with `agent_ids`, `commit` with `session_id`, `agent_id`, `task_summary` and `outcome`, or local `harvest`. |
| `memory_graph` | Native graph actions, `explore` with a query, and ontology actions prefixed with `ontology_`, such as `ontology_get`. |
| `memory_quality` | Native quality actions such as `dismiss` with `hash_a` and `hash_b` for a conflict that is not a contradiction, `conflicts`, and `resolve` with `winner_hash` and `loser_hash`. |
| `memory_maintain` | Consolidation actions (`run`, `status`, `recommend`, `scheduler`, `pause`, `resume`, `merge`), `distill` or `cleanup`. Cleanup removes duplicates without a preview. |
| `memory_health` | Omit `action` to check health, or use `stats`. |

Search, list, update and delete keep their original arguments. Use
`memory_search` with `content_hash` for one memory and `memory_detail` with
`entity_id` for one entity. Local clients also get `memory_ingest`.

### Choosing a maintenance operation

| Goal | Full | Core | Effect |
| --- | --- | --- | --- |
| Remove duplicates only | `memory_cleanup` | `memory_maintain` / `cleanup` | Removes duplicates immediately, with no preview. |
| Check for conflicts and stale records | `memory_quality` / `maintain` | Same | Defaults to a report. Setting `dry_run=false` resolves eligible conflicts. |
| Consolidate a time window | `memory_consolidate` / `run` | `memory_maintain` / `run` | Supply `time_horizon`. Use `recommend` first for advice. |
| Replace specific memories | `memory_consolidate` / `merge` | `memory_maintain` / `merge` | Stores your `merged_content`, then deletes the supplied sources. Check the result for failed deletions. |
| Extract new insights | `memory_distill` | `memory_maintain` / `distill` | Previews candidates by default. With `dry_run=false`, an LLM produces separate insights and the originals remain. |

### Moving data

For a local SQLite-vec JSON export, see [export_memories.py](../../scripts/sync/export_memories.py).
For a database backup, use the HTTP service's `POST /api/backup/now` with write
access. Check the response's `success` field. Neither operation is an MCP tool.
For independent records already in memory, call `memory_store` once per record
and check each result. A session groups turns from one conversation.

## Serve remember-session over MCP

Set `MCP_MEMORY_ENABLE_SKILLS=true` in the server environment. The default
is off. Restart the server with the command for your transport, then
reconnect the client.

| Transport | Command |
|---|---|
| stdio | `memory server` |
| Streamable HTTP | `memory server --streamable-http` |
| Server-sent events (SSE) | `memory server --sse` |
| Dashboard's `/mcp` endpoint | `memory launch` or `memory server --http` |

The separate `mcp-memory-server` command starts a FastMCP server that ignores
`MCP_MEMORY_ENABLE_SKILLS`. For skill discovery over Streamable HTTP, use
`memory server --streamable-http`.

The client must support the [Skills extension](https://github.com/modelcontextprotocol/ext-skills)
through the MCP 1.x SDK's [initialize handshake](https://modelcontextprotocol.io/extensions/overview).
The extension is in beta. This setting does not upgrade the base protocol
to the 2026-07-28 revision or add `server/discover`.

Check for `io.modelcontextprotocol/skills` under `capabilities.extensions`.
`skills/list` returns one entry. Use `skills/get` with the URI
`skill://remember-session/SKILL.md` to inspect its metadata and digest, and
`resources/read` with the same URI to fetch the Markdown. The server reads
the file from the installed package at startup. Stored and synced memories
cannot change the instructions. Tool calls still require their usual grants.

For clients without extension support, keep using the plugin or hooks
installer. Clients distinguish same-named skills by origin. If your client
shows two copies, choose the server version or leave the flag off to use
only the local installation.

## Base Paths

- `MCP_MEMORY_BASE_DIR`: Root directory for service data, created if missing. Defaults per OS:
  - Linux: `~/.local/share/mcp-memory`
  - macOS: `~/Library/Application Support/mcp-memory`
  - Windows: `%LOCALAPPDATA%\mcp-memory`
- Derived paths (auto-created):
  - SQLite database: `${BASE_DIR}/sqlite_vec.db` unless overridden.
  - Backups path: `${BASE_DIR}/backups` unless overridden.

Overrides:

- `MCP_MEMORY_SQLITE_PATH`: SQLite-vec database file path.
- `MCP_MEMORY_BACKUPS_PATH` or `mcpMemoryBackupsPath`: Backups directory path.

## Storage Backend Selection

- `MCP_MEMORY_STORAGE_BACKEND`: `sqlite_vec` (default), `cloudflare`, `hybrid`, or `milvus`.
  - `sqlite-vec` aliases to `sqlite_vec`.
  - Unknown values default to `sqlite_vec` with a warning.

SQLite-vec options:

- `MCP_MEMORY_SQLITE_PATH` or `MCP_MEMORY_SQLITEVEC_PATH`: Path to `.db` file. Default `${BASE_DIR}/sqlite_vec.db`.
- `MCP_MEMORY_SQLITE_PRAGMAS`: CSV list of custom pragmas, merged over the defaults, e.g. `busy_timeout=15000,cache_size=20000` (recommended for concurrent access). WAL is already the default.

> **Note:** The service will warn about unrecognized `MCP_MEMORY_*` environment variables that contain `PATH`, `DB`, or `DIR` in their names when falling back to the default database path. This helps catch common typos like `MCP_MEMORY_DB_PATH` instead of `MCP_MEMORY_SQLITE_PATH`.

Cloudflare options (required unless otherwise noted):

- `CLOUDFLARE_API_TOKEN` (required)
- `CLOUDFLARE_ACCOUNT_ID` (required)
- `CLOUDFLARE_VECTORIZE_INDEX` (required)
- `CLOUDFLARE_D1_DATABASE_ID` (required)
- `CLOUDFLARE_R2_BUCKET` (optional, for large content)
- `CLOUDFLARE_EMBEDDING_MODEL` (default `@cf/baai/bge-base-en-v1.5`)
- `CLOUDFLARE_LARGE_CONTENT_THRESHOLD` (bytes; default 1,048,576): larger content goes to R2 when a bucket is set. With auto-splitting on, stored memories stay far below the default.
- `CLOUDFLARE_MAX_RETRIES` (default 3)
- `CLOUDFLARE_BASE_DELAY` (seconds; default 1.0)

Further storage settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_CLOUDFLARE_MAX_CONTENT_LENGTH` | `800` | Length in characters above which a stored memory is split on the Cloudflare backend, 100-10000. Not a hard limit: nothing is split with `MCP_ENABLE_AUTO_SPLIT=false`, and document ingestion does not check it. |
| `MCP_SQLITEVEC_MAX_CONTENT_LENGTH` | unset | Same split threshold for the SQLite-vec backend, 100-10000; unset or out of range means no splitting. |
| `MCP_HYBRID_MAX_CONTENT_LENGTH` | \<value of MCP_CLOUDFLARE_MAX_CONTENT_LENGTH\> | Same split threshold for the hybrid backend, 100-10000. |
| `MCP_GRAPH_STORAGE_MODE` | `dual_write` | Where consolidation writes associations: `memories_only`, `dual_write` (memory records and graph table) or `graph_only`. |

Milvus settings are listed under [Milvus](#milvus), content splitting under [Content splitting and document ingestion](#content-splitting-and-document-ingestion).

## Embedding Model

- `MCP_EMBEDDING_MODEL`: Model name (default `all-MiniLM-L6-v2`).
- `MCP_MEMORY_USE_ONNX`: ONNX embeddings are on by default; only `0`, `false` or `no` turns them off.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_EXTERNAL_EMBEDDING_URL` | unset | URL of an OpenAI-compatible embeddings endpoint; on `sqlite_vec` it replaces the local model. Ignored with a warning on `hybrid` and `cloudflare`, and silently on `milvus`. |
| `MCP_EXTERNAL_EMBEDDING_MODEL` | `nomic-embed-text` | Model name sent to the external endpoint. |
| `MCP_EXTERNAL_EMBEDDING_API_KEY` | unset | Bearer key for the external endpoint. |
| `MCP_ONNX_MODEL_REPO` | onnx-community/\<model\>-ONNX | Hugging Face repository for a non-default ONNX embedding model. Ignored for the default `all-MiniLM-L6-v2`. |
| `MCP_MEMORY_ONNX_PROVIDERS` | unset | Comma-separated ONNX Runtime execution providers for embeddings; a provider that is not available raises an error. Unset picks an available accelerator. |
| `MCP_MEMORY_ONNX_ALLOW_DOWNLOAD` | `1` | Set `0`, `false` or `no` to forbid downloading the ONNX model when it is not cached. |
| `MCP_MEMORY_OFFLINE` | unset | `1`, `true` or `yes` blocks Hugging Face and Transformers downloads. Also set `MCP_MEMORY_ONNX_ALLOW_DOWNLOAD=0` to stop the default ONNX embedding model from downloading. |
| `MCP_MEMORY_ALLOW_HASH_EMBEDDINGS` | unset | Controls the hash-vector fallback used when no embedding backend loads. Unset allows it only on an empty database or one already marked as hash-based; `0`, `false` or `no` refuses it; `1`, `true` or `yes` forces it, which mixes non-semantic vectors into existing data and degrades search. |
| `HF_HOME` | \<user cache\>/huggingface | Hugging Face cache directory (library variable, also read by the server). |
| `TRANSFORMERS_CACHE` | \<user cache\>/huggingface/transformers | Transformers model cache directory. |
| `SENTENCE_TRANSFORMERS_HOME` | \<user cache\>/torch/sentence_transformers | Sentence-transformers cache directory. |
| `HF_HUB_OFFLINE` | unset | `1`, `true` or `yes` blocks Hugging Face downloads. |
| `TRANSFORMERS_OFFLINE` | unset | `1`, `true` or `yes` blocks Transformers downloads. |

### Choosing a model

The default works well for English-only content. For memories in other languages, switch
to a multilingual model:

| Model | Languages | Dimensions | Use case |
|-------|-----------|-----------|----------|
| `all-MiniLM-L6-v2` (default) | English only | 384 | Fastest, English-only deployments |
| `paraphrase-multilingual-MiniLM-L12-v2` | 50+ languages | 384 | Mixed-language or non-English content |

```bash
export MCP_EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
```

> **Switching models requires re-embedding existing memories.** Cross-language cosine
> similarity drops from roughly 0.95 to 0.10 otherwise. Both models above are 384-dim,
> so the switch is a straight re-embed: stop the service, run
> `python scripts/maintenance/regenerate_embeddings.py` with the new model env var, then
> restart.
>
> A model with a **different dimension** is not that. The script writes new vectors into
> the existing vector table and cannot change its width, so storage initialization fails
> with `Dimension mismatch for inserted vector` before anything is re-embedded. Moving to
> a different dimension means rebuilding the store — see
> [external embeddings](../deployment/external-embeddings.md) for the failure mode and
> the migration path.

### Pinning a non-default model

If a custom embedding model fails to load, the service can fall back to the default
MiniLM (384-dim) — and then every subsequent write fails with a dimension mismatch
against the existing store. When you pin a non-default model, pin the model path as well
and set the Hugging Face offline flags, so a load failure surfaces loudly instead of
degrading into a silent fallback.

## HTTP/HTTPS Interface

- `MCP_HTTP_ENABLED`: read but without effect. Start the HTTP interface with `memory launch` or `memory server --http`.
- `MCP_HTTP_HOST`: Bind address (default `127.0.0.1`, localhost only).
- `MCP_HTTP_PORT`: Port (default `8000`). Use 1024-65535: the CLI binds other values unchecked, while mDNS and the derived OAuth issuer fall back to 8000.
- `MCP_HTTP_ROOT_PATH`: External path prefix when a reverse proxy strips the
  prefix before forwarding (for example, `/memory`). Defaults to empty.
- `MCP_CORS_ORIGINS`: Comma-separated origins (default `http://localhost:8000,http://127.0.0.1:8000`).
- `MCP_SSE_HEARTBEAT`: SSE heartbeat interval seconds (default 30).
- `MCP_API_KEY`: Optional API key for HTTP.
- `MCP_API_KEYS`: Optional scoped keys, `name:key:scope1,scope2;name2:key2:scope`. See [One key, full access](../guides/self-hosted-sync-hub.md#one-key-full-access).

> **Binding to `0.0.0.0` exposes the API to your network.** The default is localhost
> only. Do this in trusted environments only, with authentication and firewall rules in
> place. On untrusted networks, terminate TLS in front of the service (reverse proxy with
> HTTPS) or put it behind a VPN overlay.

For a proxy that exposes the service at `https://host.example/memory/` and
forwards the request without `/memory`, set:

```bash
MCP_HTTP_ROOT_PATH=/memory
```

The dashboard, static assets, REST/SSE requests, API documentation, and
auto-detected OAuth endpoint URLs then use the same prefix. If OAuth uses a
public hostname, continue to set `MCP_OAUTH_ISSUER` to the complete external
issuer URL, including the prefix.

TLS:

- `MCP_HTTPS_ENABLED`: `true|false` (default `false`). Applied by `memory launch`, `memory server --http` and `scripts/server/run_http_server.py`. Without certificate paths they generate a self-signed certificate.
- `MCP_SSL_CERT_FILE`, `MCP_SSL_KEY_FILE`: Certificate and key paths.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_SSL_ADDITIONAL_IPS` | unset | Extra IP addresses added to the self-signed certificate that the CLI generates when no certificate is configured; applies only to a newly generated certificate. |
| `MCP_SSL_ADDITIONAL_HOSTNAMES` | unset | Extra host names added to that certificate, same condition. |
| `MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS` | unset | `1`, `true` or `yes` stops the CLI from verifying the server certificate, which removes its protection against man-in-the-middle attacks. Read from the process environment only, not from `.env`. |
| `MCP_METRICS_ENABLED` | `false` | Registers the Prometheus `/metrics` endpoint, which requires no authentication; protect it with the bind address, a firewall or a proxy. |
| `MCP_SSE_REPLAY_BUFFER_SIZE` | `1000` | Dashboard SSE events kept for replay after a reconnect, 0-100000; `0` disables replay. |
| `MCP_UPDATE_GIT_REMOTE` | `origin` | Git remote the dashboard update check and update pull from. |
| `MCP_UPDATE_GIT_BRANCH` | `main` | Git branch used with that remote. |


## Quality Scoring

- `MCP_QUALITY_SYSTEM_ENABLED`: `true|false` (default `true`).
- `MCP_QUALITY_AI_PROVIDER`: `local` (ONNX, default), `openai-compatible`, `groq` (source checkout only), `auto`, `none`. The former value `gemini` was never implemented and is treated as `none`.
- `MCP_QUALITY_LOCAL_MODEL` (default `ms-marco-MiniLM-L-6-v2`), `MCP_QUALITY_LOCAL_DEVICE` (`auto|cpu|cuda|mps|directml`, default `auto`).
- `openai-compatible` requires `MCP_QUALITY_AI_BASE_URL` and `MCP_QUALITY_AI_MODEL`; `MCP_QUALITY_AI_API_KEY` is optional. On macOS 27 this can point at Apple's built-in `fm serve`, see [Apple Foundation Models](../guides/apple-foundation-models.md).
- `groq` reads `GROQ_API_KEY`.
- `MCP_QUALITY_BOOST_ENABLED` (default `false`) turns on background AI scoring of memories. It does not rerank searches; a search request asks for that with `quality_boost`.
- `MCP_QUALITY_IMPLICIT_BLEND_ENABLED` and `MCP_QUALITY_IMPLICIT_WEIGHT` blend implicit signals into the stored score. Unset, they follow `MCP_QUALITY_BOOST_ENABLED` and `MCP_QUALITY_BOOST_WEIGHT` (default `0.3`).
- Days without access after which consolidation may archive a memory, by quality tier (low relevance, temporary tags and duplicates can flag it earlier): `MCP_QUALITY_RETENTION_HIGH` (default `365`), `MCP_QUALITY_RETENTION_MEDIUM` (default `180`), `MCP_QUALITY_RETENTION_LOW_MIN` (default `30`), `MCP_QUALITY_RETENTION_LOW_MAX` (default `90`).

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_QUALITY_ONNX_MODEL_DIR` | \<user cache\>/mcp_memory/onnx_models | Parent directory of the ONNX quality models; the model name is appended. |
| `MCP_QUALITY_BATCH_SIZE` | `32` | Maximum items the background quality scorer takes from its queue at once. |
| `MCP_QUALITY_MIN_GPU_BATCH` | `16` | CUDA and TensorRT only: smallest batch scored in one GPU call; smaller batches are scored one at a time. |
| `MCP_ORT_THREADS` | `0` | Intra-op thread count of the ONNX quality and rerank models; `0` lets ONNX Runtime decide. |
| `MCP_QUALITY_FALLBACK_ENABLED` | `false` | Lets MS-MARCO rescue items DeBERTa scored low. Requires `MCP_QUALITY_LOCAL_MODEL=nvidia-quality-classifier-deberta,ms-marco-MiniLM-L-6-v2`; with a single model the configuration is rejected. |
| `MCP_QUALITY_DEBERTA_THRESHOLD` | `0.6` | DeBERTa score, 0-1, below which the fallback model is consulted. |
| `MCP_QUALITY_MSMARCO_THRESHOLD` | `0.7` | MS-MARCO score, 0-1, at or above which its result replaces the low DeBERTa score. |

Maintenance (`memory_quality` with `action="maintain"`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_MAINTAIN_STALE_DAYS` | `30` | Days since last access (or creation, if never accessed) after which a memory counts as stale, 1-3650. Not applied on the `cloudflare` backend. |
| `MCP_MAINTAIN_AUTO_RESOLVE` | `false` | With `dry_run=false`, resolves conflicts at or above the similarity threshold without review, in favor of the newer memory, when both have the same type. To keep both memories of a pair, dismiss it first (`memory_quality` with `action="dismiss"`). |
| `MCP_MAINTAIN_AUTO_RESOLVE_THRESHOLD` | `0.95` | Similarity at or above which a conflict is eligible for automatic resolution. |
| `MCP_MAINTAIN_AUTO_RESOLVE_AGE_DAYS` | `7` | Minimum age difference in days between the two memories for automatic resolution, 0-365. |
| `MCP_MAINTAIN_SCAN_LIMIT` | `2000` | Maximum memories scanned for entity extraction and insight cards; `0` means all. |
| `MCP_INSIGHT_CARDS_ENABLED` | `false` | Generates pattern, trend and gap insight cards during maintenance. |
| `MCP_INSIGHT_EXCLUDE_TAGS` | unset | Comma-separated tags added to those left out of gap insights. |


Scoring tiers, the homelab setup against your own LLM, and what each score component
measures: [Memory Quality Guide](../guides/memory-quality-guide.md).

### Rerank (optional, second stage)

`memory_search` can re-order its results with a cross-encoder before truncating to `limit`.
It is off by default and takes **two** switches:

- `MCP_RERANK_ENABLED=true` on the server, and
- `rerank=true` on the individual `memory_search` call.

With either one missing, nothing happens: no model is downloaded or loaded, and the response
order is unchanged.

- `MCP_RERANK_CANDIDATES` (default `40`): the floor of the candidate pool. The pool the
  cross-encoder scores is `max(limit, MCP_RERANK_CANDIDATES)`, so a call that asks for more
  than 40 results scores all of them — this setting is not a cost cap on a large `limit`.
- `MCP_RERANK_MODEL` (default `Xenova/bge-reranker-base`): the cross-encoder, int8 ONNX, about
  266 MB on disk.

Cost, from the measurements in [#1661](https://github.com/doobidoo/mcp-memory-service/pull/1661):
about 6 s p50 per call at 40 candidates and about 3.9 GB peak RSS, against about 0.5 s and 1 GB
without rerank.

Gain: +9.2 p.p. recall@10 on a multilingual 120-case set. The English-only
`cross-encoder/ms-marco-MiniLM-L-6-v2` scored worse there (-8.3 p.p.), so it is not a cheap
substitute on non-English content.

Two limits worth knowing. It is fail-open: if the model cannot be loaded, search returns the
normal order and logs one warning per process. And it can only reorder what the pool holds. The
benchmark in #1661 saw recall@30 unchanged, but that is an observation, not a guarantee: with
`limit=30` the pool is still 40 by default, so a result ranked 31-40 can enter the returned 30.

On the negation pairs introduced for [#1674](https://github.com/doobidoo/mcp-memory-service/issues/1674),
this stage is the only measured answer: cosine scores 0.63 pairwise accuracy, reranking the top
40 lifts it to 0.87 (+24.0 p.p., paired 95% CI [+14.0, +34.0]; 27 of 100 queries improved, 3
regressed; 0.27 s p50 on that corpus, which is 115 short memories). Explicit negation goes
0.88 → 1.00. Implicit negation — a query about the negated fact with no "not" to match on —
moves 0.32 → 0.48 and lands at chance level (12 of 25 decisions): reranking narrows the gap that
motivated the
resonance experiment without closing it. On a multilingual index (`paraphrase-multilingual-MiniLM-L12-v2`)
the baseline is already stronger on this corpus (0.77) and the stage takes it to 0.89 (+12.0 p.p.,
95% CI [+5.0, +19.0], 13 improved / 1 regressed); implicit negation then lands at chance level
(0.28 → 0.56, 14 of 25 decisions). `scripts/benchmarks/benchmark_negation_rerank.py`
repeats the comparison and refuses to score a stage that degraded to fail-open.

## mDNS Service Discovery

- `MCP_MDNS_ENABLED`: `true|false` (default `true`).
- `MCP_MDNS_SERVICE_NAME`: Service display name (default `MCP Memory Service`).
- `MCP_MDNS_SERVICE_TYPE`: Service type (default `_mcp-memory._tcp.local.`).
- `MCP_MDNS_DISCOVERY_TIMEOUT`: Seconds to wait for discovery (default 5).

## Consolidation (Optional)

- `MCP_CONSOLIDATION_ENABLED`: `true|false` (default `false`).
- Archive location:
  - `MCP_CONSOLIDATION_ARCHIVE_PATH` or `MCP_MEMORY_ARCHIVE_PATH` (default `${BASE_DIR}/consolidation_archive`).
- Config knobs:
  - Decay: `MCP_DECAY_ENABLED` (default `true`), retention by type in days: `MCP_RETENTION_DECISION` (default `365`), `MCP_RETENTION_LEARNING` (default `180`), `MCP_RETENTION_PATTERN` (default `90`), `MCP_RETENTION_ERROR` (default `30`), `MCP_RETENTION_OBSERVATION` (default `30`); for memories stored under legacy type names, use the independently configured `MCP_RETENTION_CRITICAL` (default `365`), `MCP_RETENTION_REFERENCE` (default `180`), `MCP_RETENTION_STANDARD` (default `30`), `MCP_RETENTION_TEMPORARY` (default `7`). Subtypes inherit their base type's period (e.g. an `insight` memory decays on the `learning` period).
  - Associations: `MCP_ASSOCIATIONS_ENABLED` (default `true`), `MCP_ASSOCIATION_MIN_SIMILARITY` (default `0.3`), `MCP_ASSOCIATION_MAX_SIMILARITY` (default `0.7`), `MCP_ASSOCIATION_MAX_PAIRS` (default `1000`).
    - Inferred graph edges store `relationship_confidence` (rounded to three decimals) and `needs_review` in their metadata. Confidence ≤ 0.60 downgrades a typed label to `related`; 0.60 < confidence < 0.85 retains it with `needs_review: true`; confidence ≥ 0.85 retains it with `needs_review: false`. Band decisions use the unrounded score. Similarity, domain-overlap, and ontology guards still apply. These cutoffs are review policy, not calibrated probabilities, and do not imply that a human or model has reviewed an edge.
    - `MCP_CONSOLIDATION_AUTO_SUPERSEDE` (default `false`): keeps inferred edges without hiding either memory. Explicitly setting `true` permits only top-band `contradicts` edges to mark the older memory superseded. The current keyword-only contradiction scorer returns at most 0.75, so those edges always require review and cannot trigger supersession, even with this setting enabled. A dedicated, validated local judgment model is separate follow-up work (#1460). This setting only prevents future supersession: memories that are already superseded stay hidden until their `superseded_by` is cleared, which is a separate step.
  - Clustering: `MCP_CLUSTERING_ENABLED` (default `true`), `MCP_CLUSTERING_MIN_SIZE` (default `5`), `MCP_CLUSTERING_ALGORITHM` (default `auto`).
  - Compression: `MCP_COMPRESSION_ENABLED` (default `true`), `MCP_COMPRESSION_MAX_LENGTH` (default `500`). Originals are always kept.
  - Forgetting: `MCP_FORGETTING_ENABLED` (default `true`), `MCP_FORGETTING_RELEVANCE_THRESHOLD` (default `0.1`). How long a memory must go unused is set by `MCP_QUALITY_RETENTION_*`.
- Scheduling (APScheduler-ready):
  - `MCP_SCHEDULE_DAILY`, `MCP_SCHEDULE_WEEKLY`, `MCP_SCHEDULE_MONTHLY`, `MCP_SCHEDULE_QUARTERLY`, `MCP_SCHEDULE_YEARLY` (all default `disabled`; set a time to enable).

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_FORGETTING_MIN_AGE_DAYS` | `365` | Lower bound in days for the age window searched for forgetting candidates. |
| `MCP_CONSOLIDATION_BATCH_SIZE` | `500` | Caps the memories of a daily to yearly run (only with `MCP_CONSOLIDATION_INCREMENTAL`) and, separately, the forgetting candidates. The `incremental` horizon is not capped. |
| `MCP_CONSOLIDATION_INCREMENTAL` | `true` | Daily to yearly runs process the oldest memories of their window first, up to the batch size; `false` processes the whole window. The `incremental` horizon always takes everything since its last run. |
| `MCP_CONSOLIDATION_RUN_LOG_KEEP` | `50` | Number of run-log memories each node keeps, at least 1. |
| `MCP_CONSOLIDATION_STORE_ASSOCIATIONS` | `true` | Also writes associations as memory records; needs graph storage mode `memories_only` or `dual_write`. |
| `MCP_TYPED_EDGES_ENABLED` | `false` | Keeps inferred relationship type labels on graph edges. |
| `MCP_CONSOLIDATION_QUALITY_BOOST_ENABLED` | `true` | Boosts the relevance of well-connected memories during decay. |
| `MCP_CONSOLIDATION_MIN_CONNECTIONS_FOR_BOOST` | `5` | Connections needed for that boost, 1-100. |
| `MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR` | `1.2` | Boost multiplier, 1.0-2.0. |
| `MEMORY_DECAY_WINDOW_DAYS` | `0` | Window in days for decaying confidence, used by `min_confidence` filtering and by `mode=ranked` search; `0` or less disables it. Ordinary semantic search is not reordered. |

Belief derivation (runs with scheduled consolidation):

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_BELIEFS_ENABLED` | `false` | `true`, `1` or `yes` derives beliefs from memories. |
| `MCP_BELIEF_SIMILARITY_THRESHOLD` | `0.85` | Similarity, 0.0-1.0, at which observations are grouped into one belief. |
| `MCP_BELIEF_LAMBDA` | `3.0` | Weight of contradicting evidence relative to supporting evidence in belief confidence. |
| `MCP_BELIEF_PROVENANCE_FLOOR` | `2` | Supporting observations needed to promote a belief from candidate to active. |
| `MCP_BELIEF_CONFIDENCE_FLOOR` | `0.35` | Confidence needed to promote a belief; one that falls below it is superseded. |
| `MCP_BELIEF_DEDUP` | `false` | `true`, `1` or `yes` reports duplicate beliefs and backfills their embeddings; needs `MCP_BELIEFS_ENABLED`. |
| `MCP_BELIEF_DEDUP_APPLY` | `false` | Additionally merges the duplicates found; needs `MCP_BELIEF_DEDUP`. |
| `MCP_BELIEF_DEDUP_THRESHOLD` | `0.90` | Similarity at which two beliefs count as duplicates. |
| `MCP_BELIEF_DEDUP_CAP` | `1000` | Maximum duplicate groups handled per run and, separately, maximum embeddings backfilled. All active and candidate beliefs are still loaded; `0` skips both steps. |

## Scheduled Session Harvest (Optional)

Autonomously harvests learnings from session transcripts on a timer, in-process (via the consolidation scheduler). Backfills sessions that ended abruptly or were never harvested — the `memory_harvest` tool is local-only (not exposed over remote transports), so the scheduler is the safe place for autonomous harvest.

- `MCP_HARVEST_SCHEDULE`: interval like `6h`, `30m`, `90s`, or a bare number of hours (`6`). Unset/`disabled` → no job (default; opt-in). The HTTP server runs it on its own, the MCP server only while scheduled consolidation is active.
- `MCP_HARVEST_SESSION_DIR`: transcripts directory, shared with `memory_harvest`. Unset, scheduled harvest reads `~/.kiro/sessions/cli`; `memory_harvest` reads the Claude Code project directory of the working directory and falls back to the Kiro one.
- `MCP_HARVEST_SCHEDULE_SESSIONS`: max sessions per run (default `50`; delta only — already-harvested sessions are skipped via the harvest tracker).
- `MCP_HARVEST_SCHEDULE_USE_LLM`: `true|false` (default `true`) — use the LLM classifier during scheduled harvest.

Stored candidates carry the `session-harvest` tag and feed consolidation/beliefs on the next cycle.

Both the store path and the evolve path (`_try_evolve`, when a candidate is similar enough to an
existing memory to update it instead of duplicating) stamp `harvest:method:{llm|heuristic}`, so an
evolved memory keeps the same provenance trace as a freshly stored one.

- **Safe pre-deletion**: `SessionHarvester.verify_session_coverage(session_id, threshold=0.9)`
  re-harvests a session in-memory and checks each insight against stored memories, returning
  `{coverage, missing_insights, low_quality_matches, safe_to_delete}`. Use it before deleting
  a source transcript — a session is only `safe_to_delete` when every insight already has a
  strong stored match, so freeing disk never silently loses knowledge.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_HARVEST_SIMILARITY_THRESHOLD` | `0.85` | Similarity above which scheduled harvest and auto-capture evolve an existing memory instead of creating one; `memory_harvest` and the HTTP harvest API always use 0.85. |
| `MCP_HARVEST_MIN_CONFIDENCE_TO_EVOLVE` | `0.3` | Confidence below which scheduled harvest and auto-capture store a new copy instead of evolving; `memory_harvest` and the HTTP harvest API always use 0.3. |
| `HARVEST_META_FILTER` | `true` | `true`, `1` or `yes` drops messages that discuss the harvest system before extraction; candidates rewritten by an LLM are filtered for this in any case. |

## Contradiction Detection / NLI (Optional)

Flags contradictions between a newly stored memory and semantically similar existing ones.

- `MCP_NLI_ENABLED`: `true|false` (default `false`). Gates only the entity-based pair check, which also needs `entities` in the memory's metadata.
- `MCP_NLI_ON_STORE`: `true|false` (default `false`). Runs the contradiction checks when the `memory_store` tool saves a memory. The belief quarantine and the duplicate check run even if `MCP_NLI_ENABLED` is off.
- `MCP_NLI_CONFIDENCE_THRESHOLD`: float (default `0.4`). Minimum NLI confidence for a pair to be registered as a contradiction.
- `MCP_NLI_BACKEND`: `heuristic|transformers|cascade|llm` (default `heuristic`). `heuristic` is keyword/pattern-based with no ML deps. `transformers` runs a local ONNX model. `cascade` (alias `llm`) uses the harvest provider chain (`HARVEST_LLM_PROVIDERS`) and degrades gracefully to the heuristic on any error. When unset it resolves to `heuristic`, so no LLM is ever called by accident.
- `MCP_NLI_LLM_TIMEOUT`: seconds (default `30`). Applied once **per provider attempt** inside the harvest chain, so the worst case for a single pair is roughly `timeout × number of providers` before it falls back to the heuristic.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_NLI_ON_STORE_ASYNC` | unset | `true`, `1` or `yes` runs the on-store checks in the background; needs `MCP_NLI_ON_STORE`. |
| `MCP_NLI_BACKGROUND_CONCURRENCY` | `2` | Background checks running at once, 1-32; further ones are dropped with a warning. |
| `MCP_NLI_ON_STORE_BUDGET_S` | `2.0` | Total seconds the on-store belief check may take, 0-120; on expiry the check stops and the store succeeds. |
| `MCP_NLI_MODEL` | `cross-encoder/nli-deberta-v3-small` | Model of the ONNX NLI backend. |
| `MCP_NLI_ONNX_FILE` | `onnx/model.onnx` | ONNX file within that model repository. |
| `MCP_QUARANTINE_NLI_THRESHOLD` | `0.7` | NLI confidence, 0.0-1.0, at which a new memory contradicting a belief is quarantined. The default heuristic backend cannot reach 0.7, so use `MCP_NLI_BACKEND=cascade` or a lower value. |
| `MCP_QUARANTINE_MAX_BELIEFS` | `20` | Maximum beliefs compared per store, 0-1000. |
| `MCP_QUARANTINE_CONTRADICTION_THRESHOLD` | `3` | Quarantined contradictions after which a belief is re-evaluated; the quarantined memories do not lower its confidence, so it can stay active. |
| `MCP_CONTRADICTION_DETECTION_ENABLED` | `false` | Adds a step to `memory_quality` maintenance that treats similar memories of compatible type as contradictions, without comparing their content. With `dry_run=false` it marks the older one superseded, which hides it. |
| `MCP_CONTRADICTION_SIM_MIN` | `0.4` | Lowest similarity of a pair considered by that detection. |
| `MCP_CONTRADICTION_SIM_MAX` | `0.75` | Highest similarity of a pair considered by that detection. |
| `MCP_CONTRADICTION_KNN_K` | `10` | Neighbours retrieved per memory during detection. |
| `MCP_CONTRADICTION_ON_STORE` | `false` | Read by the server, but no store path calls the check it gates, so it currently has no effect. |

## Harvest LLM Classifier — Pacing & Backoff (Optional)

Rate-limit handling for the harvest classifier (validates candidate memories via the `HARVEST_LLM_PROVIDERS` chain). All optional. Only the legacy classifier reads these three settings. It runs when no LLM rewriter is available, so they have no effect once a provider is configured; the rewriter switches provider on a 429.

- `MCP_HARVEST_LLM_MAX_RETRIES`: int (default `0`). Retries against the **same** provider on a 429 before moving to the next. Default `0` preserves the prior behavior (switch provider immediately); set `>0` to opt into exponential backoff.
- `MCP_HARVEST_LLM_BACKOFF_BASE`: seconds (default `1.0`). Exponential backoff base — waits `base × 2**attempt` between retries (1s, 2s, 4s, …).
- `MCP_HARVEST_LLM_REQUEST_DELAY`: seconds (default `0.0` = disabled). Inter-request delay applied before each classifier call, to pace throughput regardless of provider.

Provider selection (shared by harvest, NLI `cascade` and search summaries):

| Variable | Default | Purpose |
| --- | --- | --- |
| `HARVEST_LLM_PROVIDERS` | unset | Comma-separated provider names, tried in order. Each name `<NAME>` needs `HARVEST_LLM_<NAME>_BASE_URL` and `HARVEST_LLM_<NAME>_MODEL`. |
| `HARVEST_LLM_<NAME>_BASE_URL` | unset | OpenAI-compatible base URL of the provider. |
| `HARVEST_LLM_<NAME>_MODEL` | unset | Model name of the provider. |
| `HARVEST_LLM_<NAME>_API_KEY` | unset | API key of the provider; may stay unset for self-hosted endpoints. |
| `HARVEST_LLM_PROVIDER` | `groq` | Legacy single provider for the rewriter. Only `groq` works. When `HARVEST_LLM_PROVIDERS` is unset or empty, the classifier can use `GROQ_API_KEY` directly. |
| `HARVEST_LLM_MODEL` | `llama-3.3-70b-versatile` | Model of the legacy Groq provider. |
| `GROQ_API_KEY` | unset | Key of the legacy Groq provider. A nonempty `HARVEST_LLM_PROVIDERS` disables this fallback, even if all entries are incomplete. |

## Machine Identification

- `MCP_MEMORY_INCLUDE_HOSTNAME`: `true|false` (default `false`) to tag memories with `source:<hostname>` and include `hostname` metadata. When off, MCP calls that pass `client_hostname` are still tagged.

## Agent Identity (Optional)

- `MCP_AGENT_ID`: default authoring agent id for memories created via `memory_store`. Precedence: explicit `agent_id` argument, `X-Agent-ID` request header, this variable, then `metadata.agent_id`. If none is present, no `agent_id` is written (`null` = unknown). Useful in a shared multi-agent database to attribute who wrote each memory.

## Logging and Performance

- `LOG_LEVEL`: Root logging level (default `WARNING`).
- `DEBUG_MODE`: When unset, the service raises log levels for performance-critical libs (`sentence_transformers`, `transformers`, `torch`, `numpy`). Any non-empty value, including `false`, skips this.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_INIT_TIMEOUT` | unset | Seconds allowed for eager storage initialization in the MCP server, a positive number; unset picks a value automatically. A fixed 30-second outer timeout applies as well, so larger values have no effect. |
| `MCP_STANDALONE_MODE` | unset | `1` runs the server without an attached MCP client, as in the standalone Docker setup. |
| `DOCKER_CONTAINER` | unset | Any non-empty value marks the process as running in a container. |

## Memory types, tags and entities

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_CUSTOM_MEMORY_TYPES` | unset | JSON object mapping additional base types to lists of subtypes. |
| `MCP_CUSTOM_TAG_NAMESPACES` | unset | Comma-separated tag namespaces added to the built-in ones. |
| `MCP_LOCALE` | unset | Comma-separated locales for language-dependent patterns; unset falls back to `HARVEST_LOCALE`. |
| `HARVEST_LOCALE` | `en` | Older name of `MCP_LOCALE`, used when that is unset. |
| `MCP_ENTITY_LINKING_ENABLED` | unset | `1`, `true` or `yes` creates graph edges between memories that share entities. |
| `MCP_ENTITY_EXTRACTOR_MODULES` | unset | Comma-separated `module:Class` paths of additional entity extractors. The listed code is imported and runs inside the server. |
| `MCP_ENTITY_CUSTOM_TERMS` | unset | Comma-separated terms recognized as entities in addition to the built-in patterns. |
| `MCP_ENTITY_TAG_INCLUDE` | unset | Comma-separated fnmatch patterns; a memory's tags must match one to become entities. `#hashtags` in the content are not filtered by this or the exclude list. |
| `MCP_ENTITY_TAG_EXCLUDE` | unset | Comma-separated fnmatch patterns of tags excluded from entities, applied after the include list. |

## Session bootstrap, capture and mistake notes

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_BOOTSTRAP_ENABLED` | `false` | `true`, `1` or `yes` enables the session bootstrap profile. |
| `MCP_BOOTSTRAP_MAX_TOKENS` | `2048` | Token budget of the profile when the call passes none. |
| `MCP_BOOTSTRAP_FRESH_START_INTERVAL` | `10` | Session count at which a fresh start is recommended. |
| `MCP_BOOTSTRAP_FORMATTER` | `claude` | Output formatter of the profile. |
| `MCP_BOOTSTRAP_FORMATTER_<agent_id>` | unset | Formatter for one agent, overriding the previous setting. |
| `MCP_AUTO_EXTRACT_DEFAULT` | `false` | Extracts facts on every `memory_store` call that does not set `auto_extract`. |
| `MCP_AUTO_EXTRACT_MIN_CONFIDENCE` | `0.6` | Minimum confidence, 0.0-1.0, of an extracted item when the call passes none. |
| `SESSION_CHUNK_SIZE` | `1500` | Target characters per chunk when storing a session; `0` disables chunking. |
| `MCP_MISTAKE_NOTE_DEDUP_THRESHOLD` | `0.85` | Similarity, clamped to 0-1, at which a new mistake note updates an existing one. |
| `MCP_ERROR_WEIGHT` | `3.0` | Multiplied with the learning rate to raise a repeated mistake note's confidence. |
| `MCP_LEARNING_RATE` | `0.1` | Base confidence step for a repeated mistake note. |
| `MCP_FRUSTRATION_THRESHOLD` | `5.0` | Frustration score at which a mistake note is flagged as an avoid rule. Bootstrap also lists notes with a score of 3.0 or more, or confidence above 0.7. |

## Recommended Defaults by Backend

- SQLite-vec:
  - Defaults enable WAL, busy timeout, optimized cache; customize with `MCP_MEMORY_SQLITE_PRAGMAS`.
  - For multi-client setups, run one HTTP server (`memory launch`) and point clients at it.
- Cloudflare:
  - Ensure required variables are set or the process exits with a clear error and checklist.
- Hybrid (recommended for production):
  - Uses SQLite-vec for 5 ms local reads with background Cloudflare sync. Requires all `CLOUDFLARE_*` variables. `MCP_HYBRID_SYNC_OWNER=http` keeps `mcp-memory-server` from syncing alongside the HTTP server; `memory server` ignores the setting and still syncs.
  - **HTTP Secondary Backend** (alternative to Cloudflare): Use `MCP_HYBRID_SECONDARY_BACKEND=http` with `MCP_HYBRID_SECONDARY_URL` and optional `MCP_HYBRID_SECONDARY_API_KEY` to sync to a remote MCP Memory Service instance instead of Cloudflare.

### Hybrid HTTP Secondary Backend

For self-hosted or on-premise deployments, the hybrid backend can sync to a remote HTTP MCP Memory Service instead of Cloudflare:

- `MCP_HYBRID_SECONDARY_BACKEND`: Set to `http` to use HTTP secondary backend (default `cloudflare`).
- `MCP_HYBRID_SECONDARY_URL`: Base URL of the remote MCP Memory Service (required when using HTTP backend).
- `MCP_HYBRID_SECONDARY_API_KEY`: Optional API key for authentication with the remote service.
- `MCP_HYBRID_SECONDARY_AUTH_STYLE`: Authentication style - `bearer` (default) or `x-api-key`. Use `x-api-key` when the remote service is behind nginx with basic auth.
- `MCP_HYBRID_SECONDARY_BASIC_USER`: Optional basic auth username for nginx layer authentication.
- `MCP_HYBRID_SECONDARY_BASIC_PASS`: Optional basic auth password for nginx layer authentication.

Example HTTP backend configuration:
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

This configuration provides the same local SQLite-vec performance with background sync to your own HTTP-accessible MCP Memory Service hub, avoiding the need for Cloudflare accounts and credentials.

#### Embedding model match (startup safety check)

When the HTTP secondary is active, the client verifies at startup that the hub's
configured embedding model matches its own. Both nodes **must** use the same model
(`MCP_EMBEDDING_MODEL`): memories are re-embedded on store, so a mismatch produces
vectors that are not comparable and silently degrades recall.

- The hub exposes its configured model via an authenticated endpoint,
  `GET /api/health/model` (requires read access), returning `embedding_model`,
  `embedding_dimension` and `backend`.
- On `initialize()`, the client fetches that value and compares it to its own
  `MCP_EMBEDDING_MODEL`. The check is **fail-closed**: a mismatch, a missing model
  field, or an unreachable hub all raise `EmbeddingModelMismatchError`, naming
  both models. The HTTP server then refuses to start. The MCP server starts, but
  its storage calls fail.
- The check only runs for the HTTP secondary. It is a no-op for the Cloudflare
  secondary and for a SQLite-only (non-hybrid) deployment.

If you intentionally change the embedding model, update `MCP_EMBEDDING_MODEL` on
**every** node *and* re-embed the hub's existing memories — restarting with a new
model name alone leaves the stored vectors incompatible. See the troubleshooting
guide entry "HTTP secondary refuses to start: embedding model mismatch".

### Hybrid sync tuning

These apply only to the `hybrid` backend. `MCP_HYBRID_SYNC_OWNER` accepts `http`, `mcp` or `both` (default `both`) and is honoured by the HTTP server and `mcp-memory-server`, not by `memory server`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_HYBRID_SYNC_INTERVAL` | `300` | Seconds between periodic cycles (retries, health, capacity and drift checks), at least 10. Queued writes are pushed about every 5 seconds regardless. |
| `MCP_HYBRID_BATCH_SIZE` | `100` | Operations processed per sync batch, 1-10000. |
| `MCP_HYBRID_QUEUE_SIZE` | `2000` | Capacity of the sync queue, at least 10. |
| `MCP_HYBRID_SYNC_ON_STARTUP` | `true` | Runs an initial sync from the secondary at startup. |
| `MCP_HYBRID_SYNC_UPDATES` | `true` | Enables drift detection for metadata updates (Cloudflare secondary only). |
| `MCP_HYBRID_DRIFT_CHECK_INTERVAL` | `3600` | Minimum seconds between drift checks, at least 60; they run as part of a sync cycle (Cloudflare secondary only). |
| `MCP_HYBRID_DRIFT_BATCH_SIZE` | `100` | Most recently changed memories compared per drift check, at least 1; older changes beyond it are not caught by later checks (Cloudflare secondary only). |
| `MCP_HYBRID_CAPACITY_CHECK_INTERVAL` | `3600` | Seconds between Cloudflare capacity checks, at least 60; each check is billed by D1 as a table scan. |
| `MCP_HYBRID_MAX_EMPTY_BATCHES` | `20` | Used only by the fallback scan when the Cloudflare hash list cannot be fetched: it stops after this many consecutive batches with nothing new, once something was synced. |

## OAuth

`MCP_OAUTH_ISSUER` is described under [HTTP/HTTPS Interface](#httphttps-interface); unset, it is derived from the scheme, host and port of the HTTP interface. Set it explicitly for Streamable HTTP.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_OAUTH_ENABLED` | `false` | Enables the OAuth 2.1 endpoints and token authentication. |
| `MCP_OAUTH_STORAGE_BACKEND` | `memory` | `memory` (lost on restart) or `sqlite`. |
| `MCP_OAUTH_SQLITE_PATH` | \<base dir\>/oauth.db | Database file of the `sqlite` OAuth storage. |
| `MCP_OAUTH_PRIVATE_KEY` | unset | Inline PEM private key for RS256 signing. Without both keys an RSA pair is generated at each start, which invalidates issued tokens on restart. |
| `MCP_OAUTH_PUBLIC_KEY` | unset | Inline PEM public key. |
| `MCP_OAUTH_PRIVATE_KEY_PATH` | unset | File holding the private key, used when the inline variable is unset; an unreadable file aborts startup. |
| `MCP_OAUTH_PUBLIC_KEY_PATH` | unset | File holding the public key, same rules. |
| `MCP_OAUTH_SECRET_KEY` | unset | HS256 key, used only when the `cryptography` package is missing; unset generates a random one per start. |
| `MCP_OAUTH_ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | Access token lifetime in minutes, 1-1440. |
| `MCP_OAUTH_AUTHORIZATION_CODE_EXPIRE_MINUTES` | `10` | Authorization code lifetime in minutes, 1-60. |
| `MCP_OAUTH_REFRESH_TOKEN_EXPIRE_DAYS` | `30` | Refresh token lifetime in days, 1-365. |
| `MCP_DCR_REGISTRATION_KEY` | unset | When set, `/oauth/register` requires it as a bearer value and the `admin` scope can be requested. Unset leaves client registration open to anyone who can reach the server. |
| `MCP_ALLOW_ANONYMOUS_ACCESS` | `false` | The HTTP interface accepts requests without authentication, so anyone who can reach it can use it. The SSE and Streamable HTTP transports ignore this setting. |
| `MCP_ANONYMOUS_SCOPE` | `read write` | Space-separated scopes of anonymous callers on the HTTP interface; an empty value grants nothing. Applies only with anonymous access, and not to the SSE and Streamable HTTP transports. |
| `MCP_OAUTH_TRUST_PROXY_HEADER` | unset | Request header the auth rate limiter takes the client IP from (first entry). Set it only behind a trusted proxy that sets the header; otherwise any client can spoof it and evade the limit. |

## MCP transports (SSE and Streamable HTTP)

The `--sse`, `--streamable-http`, `--sse-host` and `--sse-port` options of `memory server` set the first four variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_SSE_MODE` | unset | `1` serves MCP over Server-Sent Events. |
| `MCP_STREAMABLE_HTTP_MODE` | unset | `1` serves MCP over Streamable HTTP. |
| `MCP_SSE_HOST` | `127.0.0.1` | Bind address of both transports. |
| `MCP_SSE_PORT` | `8765` | Port of both transports, 1024-65535. |
| `MCP_TRANSPORT_TIMEOUT_KEEP_ALIVE` | `5` | Keep-alive timeout in seconds, 1-600. |
| `MCP_TRANSPORT_TIMEOUT_GRACEFUL_SHUTDOWN` | `30` | Graceful shutdown timeout in seconds, 1-300. |

## Search and duplicate detection

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_HYBRID_SEARCH_ENABLED` | `true` | SQLite-vec and hybrid backends: allows searches with `mode=hybrid` (BM25 keyword plus vector); `false` runs them as semantic. The default search mode is `semantic`. Milvus ignores this setting and combines keyword and vector results whenever its collection supports BM25. |
| `MCP_HYBRID_FUSION_METHOD` | `weighted_average` | `weighted_average` or `rrf` (reciprocal rank fusion). SQLite-vec and hybrid backends, like the weights and RRF settings below; Milvus always uses its own RRF. |
| `MCP_HYBRID_KEYWORD_WEIGHT` | `0.3` | Keyword weight for `weighted_average`, 0.0-1.0; the two weights are normalized to sum to 1. Ignored by `rrf`. |
| `MCP_HYBRID_SEMANTIC_WEIGHT` | `0.7` | Vector weight for `weighted_average`, 0.0-1.0. Ignored by `rrf`. |
| `MCP_HYBRID_RRF_K` | `60` | RRF rank constant, 1-1000; used with `rrf`. |
| `MCP_HYBRID_RRF_CONSENSUS_BOOST` | `0.1` | Extra score for results found by both searches, at least 0; used with `rrf`. |
| `MCP_SEARCH_SUMMARIZE_ENABLED` | `false` | Permits sending search results to the configured LLM providers when a call asks for a summary. |
| `MCP_MAX_RESPONSE_CHARS` | unset | Default character limit of search and list responses of the MCP tools when a call passes none; unset or `0` means no limit. Not applied by the REST API. |
| `MCP_SEMANTIC_DEDUP_ENABLED` | `true` | Checks new memories for semantically similar recent ones (SQLite-vec, hybrid and Milvus). |
| `MCP_SEMANTIC_DEDUP_THRESHOLD` | `0.85` | Cosine similarity at which a memory counts as a duplicate. |
| `MCP_SEMANTIC_DEDUP_TIME_WINDOW_HOURS` | `24` | How far back duplicates are looked for, in hours. |
| `MCP_SEMANTIC_DEDUP_MODE` | `reject` | `reject` does not store the duplicate; `supersede` stores it and marks the older one superseded. |
| `MCP_SEMANTIC_DEDUP_NEAR_IDENTICAL_THRESHOLD` | `0.97` | In `supersede` mode, similarity at which the new memory is still rejected. |

## Content splitting and document ingestion

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_ENABLE_AUTO_SPLIT` | `true` | Splits content that exceeds the backend's maximum length into several memories. |
| `MCP_CONTENT_SPLIT_OVERLAP` | `50` | Characters shared by neighbouring parts, 0-500. |
| `MCP_CONTENT_PRESERVE_BOUNDARIES` | `true` | Splits at sentence or paragraph boundaries where possible. |
| `MCP_DOCUMENT_CHUNK_SIZE` | `1000` | Target characters per document chunk, 100-10000; a chunk can exceed it by about the overlap. |
| `MCP_DOCUMENT_CHUNK_OVERLAP` | `200` | Characters shared by neighbouring chunks, 0-1000; must be smaller than the chunk size, otherwise ingestion fails. |
| `LLAMAPARSE_API_KEY` | unset | LlamaParse key used by the Semtools document loader. |

## Backups and integrity checks

The automatic backup runs in the HTTP server.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_BACKUP_ENABLED` | `true` | Enables scheduled database backups. |
| `MCP_BACKUP_INTERVAL` | `daily` | `hourly`, `daily` or `weekly`; other values fall back to `daily`. |
| `MCP_BACKUP_RETENTION` | `7` | Days a backup is kept, 1-365. |
| `MCP_BACKUP_MAX_COUNT` | `10` | Maximum number of backups kept, 1-100. |
| `MCP_MEMORY_INTEGRITY_CHECK_ENABLED` | `true` | Runs periodic SQLite integrity checks in the MCP server on the `sqlite_vec` backend; not in the HTTP server, not on `hybrid`. |
| `MCP_MEMORY_INTEGRITY_CHECK_INTERVAL` | `1800` | Seconds between checks, 60-86400. |

## Milvus

Read only when `MCP_MEMORY_STORAGE_BACKEND=milvus`. The names carry the `MCP_` prefix because pymilvus itself validates `MILVUS_URI` at import.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_MILVUS_URI` | \<base dir\>/milvus.db | Milvus Lite file path or `http(s)://` server URL. |
| `MCP_MILVUS_TOKEN` | unset | Authentication value for a Milvus server. |
| `MCP_MILVUS_COLLECTION_NAME` | `mcp_memory` | Collection name. |

## Peer sync

Delta sync between instances, and TLS settings of the discovery client library.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_SYNC_SCHEDULE` | unset | Sync interval such as `15m`, `6h`, `90s` or a number of hours; unset or `disabled` schedules nothing. Runs in the HTTP server; the MCP server runs it only while scheduled consolidation is active. |
| `MCP_SYNC_PEERS` | unset | Peer ID of the hub; needs `MCP_SYNC_PEER_URL`. Several comma-separated IDs are accepted but share that one URL and its credentials. |
| `MCP_SYNC_PEER_URL` | unset | Base URL of the hub. |
| `MCP_SYNC_PEER_API_KEY` | unset | API key of the hub, separate from this server's `MCP_API_KEY`. |
| `MCP_SYNC_BASIC_USER` | unset | Basic auth user for a proxy in front of the hub. |
| `MCP_SYNC_BASIC_PASS` | unset | Basic auth password for that proxy. |
| `MCP_SYNC_PEER_SSL_CA_FILE` | unset | CA file that verifies the hub certificate; takes precedence over the next setting. |
| `MCP_SYNC_PEER_VERIFY_SSL` | `true` | `false` disables certificate verification, so credentials and memories can be intercepted. |
| `MCP_SYNC_EVENTLOG` | unset | `on`, `true` or `1` records changes in the event log that delta sync reads. |
| `MCP_SYNC_PUSH_ALLOWED_AGENTS` | unset | Comma-separated agent IDs accepted on new pushed events (events the hub already holds pass); unset accepts any. The sender declares the ID itself, so this is not authentication. |
| `MCP_PEER_VERIFY_SSL` | `true` | TLS verification in the `DiscoveryClient` library class; the running server does not use it. `false` disables it, and so does an empty or unknown value, unless `MCP_PEER_SSL_CA_FILE` is set. |
| `MCP_PEER_SSL_CA_FILE` | unset | CA file for `DiscoveryClient`; not used by the running server. |

## Rate and size limits

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_RATE_LIMIT_PER_MINUTE` | unset | MCP tool calls per minute per caller and tool; unset or `0` means unlimited. REST routes are not limited. A caller is identified by its `X-Agent-ID` header, else by IP, so this is not abuse protection. |
| `MCP_RATE_LIMIT_<tool>` | unset | Limit for one tool, overriding the general limit. `memory server` and the `/mcp` endpoint use the full-profile name, such as `MCP_RATE_LIMIT_memory_store`; `mcp-memory-server` uses its own tool names, such as `MCP_RATE_LIMIT_store_memory`. |
| `MCP_HTTP_MAX_BODY_BYTES` | `1048576` | Maximum request body of the HTTP server in bytes, 4096 to 1 GiB. OAuth and document uploads have separate limits. The SSE and Streamable HTTP transports do not use this limit. |
| `MCP_DOCUMENT_UPLOAD_MAX_BODY_BYTES` | `67108864` | Maximum request body in bytes for POST requests to `/api/documents/upload` and `/api/documents/batch-upload`, 4096 to 1 GiB. The 64 MiB default covers the whole batch including multipart form overhead. Larger requests return HTTP 413. |
| `MCP_OAUTH_MAX_BODY_BYTES` | `65536` | Maximum body of `/oauth/` requests in bytes, from 1024 up to the general maximum. Unset or out of range gives 65536 even if the general maximum is lower. |
| `MCP_OAUTH_MAX_SCOPE_LEN` | `1024` | Maximum length of the OAuth `scope` parameter, 256-8192. |
| `MCP_OAUTH_MAX_STATE_LEN` | `4096` | Maximum length of `state`, 256-16384. |
| `MCP_OAUTH_MAX_REDIRECT_URI_LEN` | `2048` | Maximum length of `redirect_uri`, 256-8192. |
| `MCP_OAUTH_RATE_LIMIT_PER_MINUTE` | `60` | Requests per minute per client IP to the authorize, token and register endpoints, 1-100000. |
| `MCP_OAUTH_RATE_LIMIT_MAX_CONCURRENT` | `20` | Concurrent requests to those endpoints from all clients together, 1-10000; more get status 503. |
