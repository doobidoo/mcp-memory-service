- **The server no longer reads a `.env` from the working directory.** MCP clients start
  the server in the project you have open, so a `.env` in that project could change
  this service's settings. It now reads only the `.env` of its own source checkout, the
  directory above it, or `~/.mcp-memory/.env`. The two fixed `C:/REPOSITORIES/...`
  locations are gone as well. **Upgrading:** if your settings are in a `.env` in the
  directory you start the server from, move them to `~/.mcp-memory/.env` or set them in
  the environment before you update. Otherwise the server starts with default settings:
  without your API key, and with a new, empty database in the default location. Your
  existing database is not touched. The server logs a warning when it ignores such a
  file. The dashboard now saves settings to the file the server reads.
