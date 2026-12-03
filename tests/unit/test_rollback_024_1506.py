"""Rollback of migration 024 must deregister it (#1506 part 2, Greptile on #2148)."""

import sqlite3
from pathlib import Path

from mcp_memory_service.storage.migration_runner import MigrationRunner

MIGRATIONS = Path(__file__).parents[2] / "src" / "mcp_memory_service" / "storage" / "migrations"


def test_rollback_024_deregisters_it_so_an_upgrade_restores_the_columns():
    """Dropping the columns but leaving 024 in migration_registry made the next
    upgrade skip it, and every forward then failed in _begin."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute(
        "CREATE TABLE migration_registry "
        "(version INTEGER PRIMARY KEY, name TEXT, filename TEXT, applied_at TEXT, checksum TEXT)"
    )
    db.executescript((MIGRATIONS / "023_add_secondary_forwarded.sql").read_text(encoding="utf-8"))
    db.executescript((MIGRATIONS / "024_add_secondary_forwarded_window.sql").read_text(encoding="utf-8"))
    db.execute("INSERT INTO migration_registry (version) VALUES (24)")
    db.execute("INSERT INTO metadata VALUES ('schema_version', '24')")
    db.commit()

    down = MIGRATIONS / "rollback" / "024_add_secondary_forwarded_window.down.sql"
    db.executescript(down.read_text(encoding="utf-8"))

    cols = {r[1] for r in db.execute("PRAGMA table_info(secondary_forwarded)")}
    assert not {"acked", "started_at"} & cols
    assert 24 not in MigrationRunner(MIGRATIONS)._get_applied_versions(db)
    assert db.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone() == ("23",)
