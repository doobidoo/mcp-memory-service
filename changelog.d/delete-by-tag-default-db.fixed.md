- **Python API `delete_by_tag()` now protects the default database on Linux and Windows (ppcvote).**
  Without `allow_production=True` it is meant to refuse the production database, but it only
  knew the macOS location. On Linux (`~/.local/share/mcp-memory`) and Windows
  (`%LOCALAPPDATA%\mcp-memory`) it deleted the memories. It now refuses there as well.
