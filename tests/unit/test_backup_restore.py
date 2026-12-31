"""Restoring a backup replaces a WAL database, including one that is open or damaged."""

import asyncio
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import mcp_memory_service.backup.scheduler as scheduler_module
from mcp_memory_service.backup.scheduler import BackupService


NOT_A_DATABASE = b"not a database" * 1000


def _values(db_path: Path) -> list[str]:
    with closing(sqlite3.connect(db_path)) as connection:
        return [row[0] for row in connection.execute("SELECT v FROM t ORDER BY rowid")]


def _backup_files(service: BackupService) -> list[str]:
    """Everything in the backup folder, oldest first, after checking all of it is listed."""
    files = sorted(path.name for path in service.backups_dir.iterdir())
    assert files == sorted(backup["filename"] for backup in service.list_backups())
    return files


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
    db_path.write_bytes(NOT_A_DATABASE)

    result = await service.restore_backup(backup["filename"])

    assert result["success"], result
    assert _values(db_path) == ["in backup"]
    saved = db_path.with_suffix(".db.pre_restore")
    assert saved.read_bytes() == NOT_A_DATABASE


def _damage_pages(backup_path: Path) -> bytes:
    """Overwrite pages after the schema, which SQLite only notices on reading."""
    with closing(sqlite3.connect(backup_path)) as connection:
        connection.executemany("INSERT INTO t VALUES (?)", [("x" * 500,)] * 100)
        connection.commit()
    content = bytearray(backup_path.read_bytes())
    content[4096 * 3 : 4096 * 6] = b"\xff" * 4096 * 3
    return bytes(content)


@pytest.mark.parametrize("damage", ["empty", "not a database", "damaged pages"])
@pytest.mark.parametrize("damaged_saved_copy", [False, True])
@pytest.mark.asyncio
async def test_unusable_backup_leaves_the_database_alone(
    service, db_path, live, damage, damaged_saved_copy
):
    backup_path = Path((await service.create_backup())["path"])
    if damage == "damaged pages":
        backup_path.write_bytes(_damage_pages(backup_path))
    else:
        backup_path.write_bytes(b"" if damage == "empty" else NOT_A_DATABASE)
    saved = db_path.with_suffix(".db.pre_restore")
    if damaged_saved_copy:
        saved.write_bytes(NOT_A_DATABASE)

    result = await service.restore_backup(backup_path.name)

    assert not result["success"]
    assert _values(db_path) == ["in backup"]
    assert live.execute("SELECT v FROM t").fetchall() == [("in backup",)]


@pytest.mark.asyncio
async def test_damaged_saved_copy_is_replaced(service, db_path, live):
    """Damage in an old copy must not be taken for damage in the database."""
    backup = await service.create_backup()
    live.execute("INSERT INTO t VALUES ('after backup')")
    live.commit()
    saved = db_path.with_suffix(".db.pre_restore")
    saved.write_bytes(NOT_A_DATABASE)

    result = await service.restore_backup(backup["filename"])

    assert result["success"], result
    assert live.execute("SELECT v FROM t").fetchall() == [("in backup",)]
    assert _values(saved) == ["in backup", "after backup"]


@pytest.mark.asyncio
async def test_failed_restore_keeps_an_unreadable_database_in_place(
    service, db_path, live, monkeypatch
):
    backup_path = Path((await service.create_backup())["path"])
    live.close()
    db_path.write_bytes(NOT_A_DATABASE)
    save = scheduler_module._save_before_restore

    def lose_backup_then_save(*args: Path) -> None:
        backup_path.unlink()
        save(*args)

    monkeypatch.setattr(scheduler_module, "_save_before_restore", lose_backup_then_save)
    result = await service.restore_backup(backup_path.name)

    assert not result["success"]
    assert db_path.read_bytes() == NOT_A_DATABASE
    assert not list(db_path.parent.glob("*.new*"))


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


@pytest.mark.asyncio
async def test_restores_do_not_overlap(service, db_path, live, monkeypatch):
    """They share the temporary files next to the database."""
    backup = await service.create_backup()
    restore = scheduler_module._restore_database
    running = 0
    most_running = 0

    def slow_restore(*args: Path) -> None:
        nonlocal running, most_running
        running += 1
        most_running = max(most_running, running)
        time.sleep(0.05)
        try:
            restore(*args)
        finally:
            running -= 1

    monkeypatch.setattr(scheduler_module, "_restore_database", slow_restore)
    results = await asyncio.gather(
        *(service.restore_backup(backup["filename"]) for _ in range(3))
    )

    assert all(result["success"] for result in results), results
    assert most_running == 1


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


@pytest.mark.asyncio
async def test_failed_backups_do_not_push_out_a_good_one(
    service, db_path, live, monkeypatch
):
    monkeypatch.setattr(scheduler_module, "BACKUP_MAX_COUNT", 2)
    now = datetime.now(timezone.utc)
    names = iter(
        (now + timedelta(seconds=i)).strftime("memory_backup_%Y%m%d_%H%M%S.db")
        for i in range(4)
    )
    monkeypatch.setattr(service, "_generate_backup_filename", lambda: next(names))
    good = await service.create_backup()
    live.close()
    content = db_path.read_bytes()

    db_path.write_bytes(NOT_A_DATABASE)
    succeeded = [(await service.create_backup())["success"] for _ in range(2)]
    assert succeeded == [False, False]
    assert _backup_files(service) == [good["filename"]]

    db_path.write_bytes(content)
    latest = await service.create_backup()

    assert latest["success"], latest
    assert _backup_files(service) == [good["filename"], latest["filename"]]
    assert _values(Path(good["path"])) == ["in backup"]
