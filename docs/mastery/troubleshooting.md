# MCP Memory Service — Troubleshooting Guide

Common issues and proven fixes when running locally or in CI.

## sqlite-vec Extension Loading Fails

Run the [SQLite extension test](../troubleshooting/general.md#macos-sqlite-extension-issues)
with the Python interpreter used by the service. The same test works on Linux
and Windows.

## `sentence-transformers`/`torch` Not Available

Check which embedding provider you configured. For local ONNX embeddings,
follow the [installation instructions](../setup-guide.md#path-1-mcp-only).
If you selected sentence-transformers, install `sentence-transformers` and
`torch` in the environment running the service.

## First-Run Model Downloads

See [First run](../first-time-setup.md) for cache warnings and connection checks.

## Cloudflare Backend Fails on Boot

Check the [required settings](../cloudflare-setup.md#step-3-configure-environment-variables).
For 401 or 403 responses, see [Cloudflare authentication](../troubleshooting/cloudflare-authentication.md).

## HTTP Secondary Refuses to Start: Embedding Model Mismatch

Symptoms:

- Startup aborts with `EmbeddingModelMismatchError`, naming a local model and a
  remote (hub) model that differ, e.g. `expected 'all-MiniLM-L6-v2' but remote has
  'paraphrase-multilingual-MiniLM-L12-v2'`.
- Or the message reports the remote model as `unknown`/`inaccessible` (the hub did
  not return a model, responded non-200, or was unreachable).

Why:

- With an HTTP secondary, both nodes must embed with the **same** model. Memories
  are re-embedded on store, so divergent models produce incomparable vectors and
  silently degrade recall. The check is fail-closed by design — it refuses to start
  rather than let the divergence happen.

Fixes:

- Make `MCP_EMBEDDING_MODEL` identical on the client and the hub. Confirm the hub's
  value with `GET /api/health/model` (authenticated).
- If the hub model is reported as unknown/inaccessible, check that the hub is up,
  reachable, and that the auth config (`MCP_HYBRID_SECONDARY_API_KEY` /
  `MCP_HYBRID_SECONDARY_AUTH_STYLE` / basic-auth creds) is correct.
- To change the model intentionally: update `MCP_EMBEDDING_MODEL` on **every** node
  AND re-embed the hub's existing memories. Changing the env and restarting alone
  leaves the stored vectors incompatible with the new model.

## Port/Coordination Conflicts

Symptoms:

- Multi-client mode cannot start HTTP server, or falls back to direct mode.

Status/Fixes:

- There is no auto-detected coordination mode any more. Each stdio MCP server opens the SQLite database directly with WAL mode; for several clients, run one HTTP server (`memory launch`) and point the clients at it (see [integrations/multi-client.md](../integrations/multi-client.md)). If you still see `http_client`/`http_server` in a log, the process is running a build older than v11.12.

## File Permission or Path Errors

Symptoms:

- Path write tests failing under `BASE_DIR` or backup directories.

Fixes:

- Ensure `MCP_MEMORY_BASE_DIR` points to a writable location; the service validates and creates directories and test-writes `.write_test` files with retries.

## Slow Queries or High CPU

Checklist:

- Ensure embeddings are available and model loaded once (warmup).
- For low RAM or Windows CUDA:
  - `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`
  - Reduce model cache sizes; see `configure_environment()` in `server/environment.py`.
- Tune SQLite pragmas via `MCP_MEMORY_SQLITE_PRAGMAS`.

