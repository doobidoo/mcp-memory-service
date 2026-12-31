# Claude Code Plugin Installation

This directory can be installed as a Claude Code plugin via the GitHub
marketplace. Two setup paths exist: the plugin (recommended for new users)
and the legacy Python installer (`install_hooks.py`). Both work; they should
not be active simultaneously.

## Install via plugin marketplace

```
/plugin marketplace add doobidoo/mcp-memory-service-claude-plugin
/plugin install mcp-memory-service@mcp-memory-service-claude-plugin
```

Claude Code registers the MCP server (`.mcp.json`) and the hook wiring
(`.claude-plugin/hooks.json`) automatically. Updates come via `git pull`
on the marketplace entry.

## Requirements

The plugin has two halves, and they are started differently:

| Half | What starts it | What you need |
|------|----------------|---------------|
| MCP server (the memory tools) | Claude Code, via `uvx --python 3.12 --from "mcp-memory-service[sqlite]==<release>" memory server` | [uv](https://docs.astral.sh/uv/) on the PATH Claude Code runs with |
| HTTP server (used by the hooks) | `scripts/ensure-server.js` on SessionStart | `pip install mcp-memory-service`, see [Server lifecycle](#server-lifecycle) |

`uvx` fetches the package and the pinned CPython 3.12 into its own environment,
so the MCP half needs no Python setup. The version is pinned in `.mcp.json` to the release the plugin
shipped with, so the MCP server moves to a new version when the plugin updates. The two halves are installed separately and share one database:
keep them on the same version.

The first start downloads the package and the embedding model. Claude Code
gives an MCP server 30 seconds to start (`MCP_TIMEOUT`, in milliseconds), and
on a slow connection the first start can take longer than that. If the
`memory` server shows as failed in the first session, select **Reconnect** in
`/mcp`; later starts take a second or two.

### Storage backend

The MCP server uses the default local backend (`sqlite_vec`). The plugin no
longer sets `MCP_MEMORY_STORAGE_BACKEND=hybrid`: that made the server exit at
startup on every machine without Cloudflare credentials. To use the hybrid
backend, set `MCP_MEMORY_STORAGE_BACKEND=hybrid` and the `CLOUDFLARE_*`
variables in the environment Claude Code runs in, or in a `.env` file the
service finds.

## Configuration

The config file is optional: without `~/.claude/hooks/config.json` the plugin
uses the `config.json` bundled with it, which points at
`http://127.0.0.1:8000`.

If your server requires an API key, runs elsewhere, or you want to tune the
hooks, create your own copy. It takes precedence over the bundled one and
survives plugin upgrades:

```
mkdir -p ~/.claude/hooks
cp ~/.claude/plugins/marketplaces/mcp-memory-service-claude-plugin/config.template.json \
   ~/.claude/hooks/config.json
```

Then edit `~/.claude/hooks/config.json` and set
`memoryService.http.endpoint` and `memoryService.http.apiKey`.

## Server lifecycle

On SessionStart the plugin runs `scripts/ensure-server.js`, which:

1. Probes `GET /api/health` on the configured endpoint
2. If unreachable, tries (in order):
   - `memory server --http` (CLI entry point, works from any directory if `mcp-memory-service` is pip-installed)
   - `python -m mcp_memory_service.cli.main server --http` (module form), with
     `MCP_MEMORY_PYTHON` if set, then `python3`, then `python`
3. Polls for health for up to 10 seconds

The script never blocks session start — all failure paths exit 0 with a
warning on stderr. Logs go to `~/.mcp-memory-service/http.log` (fallback:
`/tmp/mcp-memory-service-http.log` if the preferred location is unwritable).

The script starts only commands installed on the machine. It no longer looks
for a `.venv` or a server script in a repository checkout around the plugin
folder; to run the server from a checkout, set `MCP_MEMORY_PYTHON` to that
checkout's Python.

Set `ENSURE_SERVER_NO_SPAWN=1` to disable the spawn path (probe-only mode).

## Saving a session on purpose

The session-end hook stores a keyword digest of every session automatically.
For the content that matters, run `/mcp-memory-service:remember-session` (or
just ask Claude to save the session to memory). The skill in
`skills/remember-session/` has the model pick out decisions, root causes,
lessons and open items, check them against what is already stored, write them
as separate memories tagged with the project name, and read them back.

The skill ships with the plugin only. With the Python installer, copy or link
`claude-hooks/skills/remember-session/` into `~/.claude/skills/`.

## Migrating from `install_hooks.py`

If you already installed via the Python installer, remove its hook entries
from `~/.claude/settings.json` before installing the plugin — otherwise
every hook runs twice.

```
grep -n "claude-hooks" ~/.claude/settings.json
```

Remove the matching entries from the `hooks` object and save.

## Uninstall

```
/plugin uninstall mcp-memory-service
```

This removes hooks and MCP server registration. It does not delete
`~/.claude/hooks/config.json` or `~/.mcp-memory-service/` logs.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Hooks run twice | Both installer and plugin active | Remove installer hook entries from `~/.claude/settings.json` |
| The `memory` MCP server fails to start | `uvx` is not on the PATH Claude Code runs with, or the first start ran into the 30-second startup timeout | Install [uv](https://docs.astral.sh/uv/); select **Reconnect** in `/mcp`; raise `MCP_TIMEOUT` if the first start keeps timing out |
| `ensure-server.js` warns "could not spawn" | `mcp-memory-service` not pip-installed, no `memory` on PATH, no Python available | `pip install mcp-memory-service`, or set `MCP_MEMORY_PYTHON` to a Python with the package installed |
| `ensure-server.js` warns "server process exited" | A Python was found, but it does not have `mcp-memory-service` installed, or the server failed on startup | Check `~/.mcp-memory-service/http.log`; `pip install mcp-memory-service`, or set `MCP_MEMORY_PYTHON` |
| Writes silently fail | API key missing | Set `memoryService.http.apiKey` in `~/.claude/hooks/config.json` |
| Server starts but never becomes healthy | Port collision | Check `~/.mcp-memory-service/http.log`, change port in `.env` |

## Status

The plugin is **experimental**. Please file issues at
https://github.com/doobidoo/mcp-memory-service/issues with the `plugin` label.
