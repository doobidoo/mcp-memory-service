# Battle Training MCP + MCP Memory Service Bridge

Zero-dependency Python 3.11+ example that pairs
[MCP Memory Service](https://github.com/doobidoo/mcp-memory-service) with the
hosted [battle.training](https://battle.training) Streamable HTTP MCP server
(`https://api.battle.training/mcp`).

It lets an autonomous game-playing agent persist cross-match arena metadata,
tool inventories, and ladder snapshots into `mcp-memory-service` (via its HTTP
`/api/memories` endpoint or as ready-to-use `memory_store` MCP tool payloads)
so future sessions can recall opponent patterns and ladder benchmarks.

## What is included

- `arena_memory_bridge.py`: stdlib-only Streamable HTTP MCP client (supports
  both `application/json` and `text/event-stream` SSE frames plus
  `Mcp-Session-Id` propagation), memory-record builder, and optional HTTP
  writer for `mcp-memory-service`.
- `test_arena_memory_bridge.py`: deterministic offline `unittest` suite using a
  local `ThreadingHTTPServer` mock for both JSON/SSE MCP responses and
  `POST /api/memories`.

## Usage

```bash
# Run offline unit tests (no network or credentials required)
python3 -m unittest examples/battle-training-mcp/test_arena_memory_bridge.py -v

# Live discovery against https://api.battle.training/mcp (dry-run preview)
python3 examples/battle-training-mcp/arena_memory_bridge.py --live --dry-run

# Persist live arena snapshot into a running local mcp-memory-service instance
# (reads MCP_API_KEY from the environment automatically; avoid passing keys in argv)
export MCP_API_KEY="your-api-key"
python3 examples/battle-training-mcp/arena_memory_bridge.py \
  --live \
  --memory-url http://127.0.0.1:8000
```
