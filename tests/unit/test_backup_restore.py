"""Restoring a backup replaces a WAL database, including one that is open or damaged."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

import mcp_memory_service.backup.scheduler as scheduler_module
from mcp_memory_service.backup.scheduler import BackupService


def _values(db_path: Path) -> list[str]:
    with closing(sqlite3.connect(db_path)) as connection:
        return [row[0] for row in connection.execute("SELECT v FROM t ORDER BY rowid")]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def live(db_path: Path) -> Iterator[sqlite3.Connection]:
    """An open WAL connection, as the running service holds one."""
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE t (v)")
        connection.execute("INSERT INTO t VALUES ('in backup')")
        connection.commit()
        yield connection


@pytest.fixture
def service(tmp_path: Path, db_path: Path) -> BackupService:
    return BackupService(backups_dir=str(tmp_path / "backups"), db_path=str(db_path))


@pytest.mark.asyncio
async def test_restore_replaces_commits_still_in_the_wal(service, db_path, live):
    backup = await service.create_backup()
    live.execute("INSERT INTO t VALUES ('after backup')")
    live.commit()

    result = await service.restore_backup(backup["filename"])

    assert result["success"], result
    assert _values(db_path) == ["in backup"]
    assert live.execute("SELECT v FROM t").fetchall() == [("in backup",)]
    # The state before the restore stays recoverable, WAL content included.
    saved = db_path.with_suffix(".db.pre_restore")
    assert _values(saved) == ["in backup", "after backup"]


@pytest.mark.asyncio
async def test_restore_replaces_a_database_sqlite_cannot_read(service, db_path, live):
    backup = await service.create_backup()
    live.close()
    db_path.write_bytes(b"not a database" * 1000)

    result = await service.restore_backup(backup["filename"])

    assert result["success"], result
    assert _values(db_path) == ["in backup"]
    saved = db_path.with_suffix(".db.pre_restore")
    assert saved.read_bytes().startswith(b"not a database")


@pytest.mark.asyncio
async def test_unreadable_backup_leaves_the_database_alone(service, db_path, live):
    broken = service.backups_dir / "memory_backup_broken.db"
    broken.write_bytes(b"not a database" * 1000)

    result = await service.restore_backup("memory_backup_broken.db")

    assert not result["success"]
    assert _values(db_path) == ["in backup"]


@pytest.mark.asyncio
async def test_backup_removed_during_the_restore_leaves_the_database_alone(
    service, db_path, live, monkeypatch
):
    backup_path = Path((await service.create_backup())["path"])
    save = scheduler_module._save_before_restore

    def save_then_lose_backup(*args: Path) -> None:
        save(*args)
        backup_path.unlink()

    monkeypatch.setattr(scheduler_module, "_save_before_restore", save_then_lose_backup)
    result = await service.restore_backup(backup_path.name)

    assert not result["success"]
    assert _values(db_path) == ["in backup"]
    assert not backup_path.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
@pytest.mark.asyncio
async def test_copies_are_no_more_readable_than_the_database(service, db_path, live):
    saved_path = db_path.with_suffix(".db.pre_restore")
    saved_path.touch()
    saved_path.chmod(0o644)  # Left by an earlier restore
    db_path.chmod(0o600)

    backup_path = Path((await service.create_backup())["path"])
    assert backup_path.stat().st_mode & 0o777 == 0o600

    backup_path.chmod(0o644)  # Made before backups kept the permissions
    result = await service.restore_backup(backup_path.name)

    assert result["success"], result
    assert saved_path.stat().st_mode & 0o777 == 0o600
    assert db_path.stat().st_mode & 0o777 == 0o600
