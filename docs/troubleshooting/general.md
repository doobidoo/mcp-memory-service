# MCP Memory Service Troubleshooting Guide

This guide covers common issues and their solutions when working with the MCP Memory Service.

## First-Time Setup Warnings (Normal Behavior)

For cache warnings, download progress and health checks, see
[First run](../first-time-setup.md).

## Python 3.13 sqlite-vec Issues

If pip cannot find a compatible `sqlite-vec` build, check the interpreter
and platform in the environment that runs the service.

```bash
python -c "import sys, platform; print(sys.executable, sys.version, platform.machine())"
python -m pip --version
```

If installation fails on Python 3.13, try a fresh Python 3.12 environment
alongside the existing one. On macOS, `brew install python@3.12` provides
the interpreter. On Ubuntu 24.04, install `python3.12` and `python3.12-venv`.

```bash
python3.12 -m venv .venv-memory
source .venv-memory/bin/activate
python -m pip install --upgrade pip
python -m pip install "mcp-memory-service[sqlite]"
```

Point the MCP client at the new environment's `memory` executable. If pip
still fails, include the platform, Python version and first installation
error when [reporting the problem](https://github.com/doobidoo/mcp-memory-service/issues).

## macOS SQLite Extension Issues

If startup reports `no attribute 'enable_load_extension'` or fails to load
`sqlite-vec`, test the same Python interpreter the client uses. This loads
the extension into an in-memory database.

```bash
python - <<'PYTHON'
import sqlite3
import sqlite_vec

db = sqlite3.connect(":memory:")
db.enable_load_extension(True)
sqlite_vec.load(db)
db.enable_load_extension(False)
print(db.execute("SELECT vec_version()").fetchone()[0])
db.close()
PYTHON
```

A version string confirms the extension loaded. A missing `sqlite_vec` module
points to an [installation problem](#python-313-sqlite-vec-issues).
If `enable_load_extension` is missing, the Python build lacks extension
loading support. Changing packages in that environment will not add the method.

- On macOS, try the Homebrew interpreter in a fresh environment as described
  above. If you build Python with pyenv, use a SQLite library with extension
  support and set `PYTHON_CONFIGURE_OPTS="--enable-loadable-sqlite-extensions"`
  when building Python.
- On Linux, check the SQLite development headers and the build options if
  you compiled Python yourself. On Windows, try a current python.org build.

Repeat the in-memory test before reconnecting the client.

## MCP Protocol Issues

### Method Not Found Errors

If you're seeing "Method not found" errors or JSON error popups in Claude Desktop:

#### Symptoms
- "Method not found" errors in logs
- JSON error popups in Claude Desktop
- Connection issues between Claude Desktop and the memory service

#### Solution
1. Ensure you have the latest version of the MCP Memory Service
2. Verify your server implements all required MCP protocol methods:
   - resources/list
   - resources/read
   - resource_templates/list
3. Update your Claude Desktop configuration using the provided template

## Windows-Specific Issues

### Problem: MCP client times out during handshake (Codex, strict stdio clients)

**Symptoms:**
- Client (e.g. Codex) times out after ~10 seconds during startup
- `list_mcp_resources` returns none / server never responds
- Works fine with Claude Desktop (which has a longer startup budget)

**Cause:** The server performs **eager storage initialization** during the MCP handshake — it loads the ONNX embedding model before returning control to the client. On Windows, this takes 30s+ (60s+ on first run). Strict stdio clients enforce a small handshake budget (Codex: ~10s).

**Solution:** Set `MCP_INIT_TIMEOUT` to a small value to force **lazy loading**. Storage initializes on the first actual tool call instead of during handshake:

```toml
[mcp_servers.memory.env]
MCP_MEMORY_STORAGE_BACKEND = "sqlite_vec"
MCP_INIT_TIMEOUT = "5"
```

Or as an environment variable:
```bash
MCP_INIT_TIMEOUT=5
```

The first memory operation (e.g. `memory_store`, `memory_search`) will take ~30s while the model loads. All subsequent calls will be fast.

**Related:** Issue #561

---

[Content from WINDOWS_JSON_FIX.md and windows-specific sections]

## Performance Optimization

### Memory Issues
[Content from installation.md's performance section]

### Acceleration Issues
[Content from installation.md's acceleration section]

## Server Shutdown Issues

### Problem: Fatal Python Error During Shutdown
**Error:** `Fatal Python error: _enter_buffered_busy: could not acquire lock for <_io.BufferedReader name='<stdin>'> at interpreter shutdown`

**Symptoms:**
- Server works correctly during operation
- Crash occurs when Claude Desktop closes or switches conversations
- "Server disconnected" errors appear in Claude Desktop
- Error appears in MCP server logs (`~/Library/Logs/Claude/mcp-server-memory.log`)

**Cause:** Signal handler (`SIGTERM`/`SIGINT`) calls `sys.exit(0)` while buffered I/O locks are held, causing a deadlock during Python interpreter shutdown.

**Fixed In:** Version 9.3.1+ (Issue #368)

**Solution:**
1. **Update to Latest Version (Recommended)**
   ```bash
   cd path/to/mcp-memory-service
   git pull origin main
   pip install -e .
   ```

2. **Verify Fix**
   - The signal handler now uses `os._exit(0)` instead of `sys.exit(0)`
   - This bypasses buffered I/O cleanup after resources are already cleaned up
   - Server should shut down cleanly without crashes

3. **Restart Claude Desktop**
   - Close Claude Desktop completely
   - Start it again to load the updated server

**Technical Details:**
- `sys.exit(0)` attempts to flush all buffered streams during shutdown
- When called from a signal handler, this can deadlock on I/O locks already held by interrupted code
- `os._exit(0)` terminates immediately without I/O flush (safe after `_cleanup_on_shutdown()`)

## Debugging Tools

[Content from installation.md's debugging section]

## Getting Help

[Content from installation.md's help section]
