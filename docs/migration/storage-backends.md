# Storage backend migration

> **ChromaDB was removed in v8.0.0.** This page covers moving between the
> backends current releases support. Legacy ChromaDB data needs one extra step on
> the v7.6.0 release; see
> [ChromaDB Migration](../guides/chromadb-migration.md).

## Current Backends

| From | To | How |
|------|----|-----|
| SQLite-vec | Cloudflare | `scripts/migration/migrate_to_cloudflare.py` |
| SQLite-vec | Hybrid | Upload with `scripts/migration/migrate_to_cloudflare.py migrate`, then configure `MCP_MEMORY_STORAGE_BACKEND=hybrid` — startup does not upload existing local memories |
| Cloudflare | Hybrid | Configure `MCP_MEMORY_STORAGE_BACKEND=hybrid` — startup pulls missing Cloudflare memories into the local database |
| Cloudflare | SQLite-vec | No dedicated script; run Hybrid until the local file is populated, or export through the REST API |

## Before uploading to Cloudflare

**Use the migration script only for a database that uses the default store
exclusively.** It reads from every store and omits the store name from the
export. Both direct migration and JSON import write to the default Cloudflare
store. If you use named stores, these commands would lose their separation.

1. From a source checkout, install the package in a virtual environment
   with `python -m pip install -e ".[sqlite]"`. Export the
   [Cloudflare settings](../cloudflare-setup.md#step-3-configure-environment-variables)
   in the shell running the script. Check the account, database and index.
2. Stop the HTTP server and quit every client that opens the source database,
   including stdio MCP clients. Keep writers stopped during export so writes
   cannot shift rows between pages.
3. [Back up the database](#backup-before-migrating). Keep it until you have
   [verified the destination](#verify-the-result).

## Moving memories

### SQLite-vec → Cloudflare

```bash
python scripts/migration/migrate_to_cloudflare.py migrate \
  --source sqlite_vec --source-path /path/to/sqlite_vec.db
```

Use the `export` and `import` subcommands instead of `migrate` if you want an
intermediate JSON file. Keep this file private because it contains your memories.

```bash
python scripts/migration/migrate_to_cloudflare.py export \
  --source sqlite_vec --source-path /path/to/sqlite_vec.db --output memories.json
python scripts/migration/migrate_to_cloudflare.py import --input memories.json
```

### SQLite-vec → Hybrid

Switching to `hybrid` does not upload a database that already exists locally.
For a Cloudflare secondary, upload the existing memories with the
SQLite-vec to Cloudflare steps above. Then set
`MCP_MEMORY_STORAGE_BACKEND=hybrid` in the service environment and restart.
See [Storage Backends](../guides/STORAGE_BACKENDS.md#recommended-configuration)
for which processes sync subsequent writes.

### Cloudflare → Hybrid

```bash
export MCP_MEMORY_STORAGE_BACKEND=hybrid
```

Restart the service. Hybrid initialization reconciles the local SQLite-vec store
with Cloudflare by pulling remote memories that are missing locally.

### Cloudflare → SQLite-vec

There is no dedicated migration script. Either run in `hybrid` mode until the
local database is populated, or export memories through the REST API
(`GET /api/memories`) and import them with a small custom script.

## Configuration

The backend is selected with `MCP_MEMORY_STORAGE_BACKEND`. The SQLite-vec database is
`sqlite_vec.db` in the data directory unless `MCP_MEMORY_SQLITE_PATH` is set. The
[configuration guide](../mastery/configuration-guide.md#base-paths) lists the data directory
per operating system and every other setting.

Add the values to `.env` and to the `env` block of the memory server in
`claude_desktop_config.json`; a service started by Claude Desktop reads the
latter, not your shell.

## Backup Before Migrating

Take the backup with SQLite itself. `.backup` produces one consistent file even
while the database is open. The commands below use the Linux default path; the
configuration guide linked above has the paths for macOS and Windows:

```bash
sqlite3 ~/.local/share/mcp-memory/sqlite_vec.db ".backup memory_backup.db"
```

`scripts/backup/backup_sqlite_vec.sh` copies the main database, WAL and SHM in
separate `cp` calls without a SQLite lock, so a write or checkpoint between
copies can leave the files disagreeing. Stop the HTTP server and every client
that opens the database before using it.

To restore, the server is not the only writer: stdio MCP servers started by
Claude Desktop or an editor keep the database open too. Stop all of them, move
the old database and its `-wal`/`-shm` sidecars aside, then put the backup in
place:

```bash
memory stop
# Quit every client that uses the database, then:
(
  set -e
  db="$HOME/.local/share/mcp-memory/sqlite_vec.db"
  test -s memory_backup.db
  previous=$(mktemp -d "$db.before-restore.XXXXXX")
  for file in "$db" "$db-wal" "$db-shm"; do
    if [ -e "$file" ]; then
      mv "$file" "$previous/"
    fi
  done
  cp memory_backup.db "$db"
)
```

Check that the copy succeeded before restarting the service. Keeping old
sidecars with the previous database prevents an old WAL from being replayed
over the restored file.

## Verify the Result

`scripts/database/db_health_check.py` exercises store, search and embedding
checks against temporary databases, not the one you migrated. Its only check of
the configured database is an embedding invariant, and it reports PASS while
"skipping check" if the file or its `memories` table is missing, so a green run
does not prove the migration worked.

Compare the export and import counts with the number of active rows in
the source. Investigate skipped rows or failed imports before switching
clients. For a SQLite-vec source, run this against the original database.

```bash
sqlite3 -readonly /path/to/sqlite_vec.db "SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL;"
```

Start the service with the destination backend. Search for known content
and check tags, memory types and timestamps. Test a new write and retrieval
before updating other clients. Keep the original database and backup until
you have verified the new backend.

## Support

If you encounter issues, check the migration output, verify the environment
variables, and open an issue with the exact commands and error output:
[GitHub Issues](https://github.com/doobidoo/mcp-memory-service/issues).
