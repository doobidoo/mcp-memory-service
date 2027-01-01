- **Session harvest over HTTP now requires the `admin` scope.** It reads the Claude Code
  transcripts of the user running the server, and any client with `write` could request
  them. **Upgrading:** the `MCP_API_KEY` keeps working. Harvest hooks that use a key or
  token limited to `write`, or no key at all, get HTTP 403 and need the `MCP_API_KEY`. The
  `memory_harvest` MCP tool is unchanged.
- **`POST /api/harvest` no longer returns the server's directory path.** A request for a
  project that does not exist answered with the absolute path, which includes the home
  directory of the user running the server.
