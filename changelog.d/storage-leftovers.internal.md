- **Removed storage helpers that nothing called, and moved the memory type counts into the storage layer.**
  `utils/db_utils.py` was reached only through `MemoryServer.validate_database_health()`,
  which had no caller, and it did not know the hybrid backend. `MemoryServer.create_backup()`
  and `optimize_db()` were called only by tests and looked for a `sqlite_storage` attribute
  that hybrid does not have. All of them are gone; dashboard and scheduled backups use
  `BackupService` and are unchanged. `GET /api/analytics/memory-types` no longer runs its own
  SQL on the SQLite connection. It calls `get_type_counts()`, which SQLite and hybrid now
  implement and which runs under the connection lock. Cloudflare still counts a sample of up
  to 1000 memories.
