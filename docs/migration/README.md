# Migration guides

## Updating a client

- [Tool discovery in v14](v14-tool-profiles.md) explains how to choose a tool
  profile if a client lists fewer tools after upgrading. Stored memories stay in place.
- [Tool name changes](../MIGRATION.md) maps deprecated and removed names to
  their replacements.

## Moving data

- [Storage backends](../guides/migration.md) covers moving memories between
  SQLite-vec, Cloudflare, and hybrid storage.
- [Graph database migration](graph-migration-guide.md) covers moving existing
  associations into the graph database and rolling back the migration.
