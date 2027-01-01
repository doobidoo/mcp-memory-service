"""delete_by_tag() must not touch the default database without allow_production."""

import tempfile

import pytest

from mcp_memory_service import config
from mcp_memory_service.api import client, delete_by_tag, health, store


@pytest.fixture
def database_at(tmp_path, monkeypatch):
    """Point the API at a real database that is not below the temp directory."""

    def _database_at(relative_dir):
        directory = tmp_path / "home" / relative_dir
        directory.mkdir(parents=True)
        db_path = str(directory / "sqlite_vec.db")
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
        monkeypatch.setattr(config, "DATABASE_PATH", db_path)
        monkeypatch.setattr(client, "DATABASE_PATH", db_path)

    client.reset_storage()
    yield _database_at
    client.reset_storage()


@pytest.mark.parametrize(
    "default_dir",
    [
        ".local/share/mcp-memory",  # Linux
        "AppData/Local/mcp-memory",  # Windows
        "Library/Application Support/mcp-memory",  # macOS
    ],
)
def test_default_database_needs_allow_production(database_at, default_dir):
    database_at(default_dir)
    store("keep this decision", tags=["work"])

    with pytest.raises(ValueError, match="production database"):
        delete_by_tag("work")
    assert health().count == 1

    assert delete_by_tag("work", allow_production=True)["deleted"] == 1


def test_custom_database_is_still_deletable(database_at):
    database_at("project/data")
    store("scratch note", tags=["work"])

    assert delete_by_tag("work")["deleted"] == 1


@pytest.mark.parametrize(
    "case",
    ["sibling-prefix", "parent-traversal"],
)
def test_temp_prefix_sibling_and_traversal_still_blocked(tmp_path, monkeypatch, case):
    """Sibling temp-prefix paths and '..' traversals must not bypass the guard."""
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))

    if case == "sibling-prefix":
        target_dir = tmp_path / "tmp_prod" / "mcp-memory"
        target_dir.mkdir(parents=True)
        candidate = str(target_dir / "sqlite_vec.db")
    else:
        target_dir = tmp_path / "home" / ".local" / "share" / "mcp-memory"
        target_dir.mkdir(parents=True)
        candidate = str(
            fake_tmp / ".." / "home" / ".local" / "share" / "mcp-memory" / "sqlite_vec.db"
        )

    client.reset_storage()
    monkeypatch.setattr(config, "DATABASE_PATH", candidate)
    monkeypatch.setattr(client, "DATABASE_PATH", candidate)
    try:
        store("keep this decision", tags=["work"])
        with pytest.raises(ValueError, match="production database"):
            delete_by_tag("work")
        assert health().count == 1
    finally:
        client.reset_storage()


def test_temp_subdirectory_database_remains_deletable(tmp_path, monkeypatch):
    fake_tmp = tmp_path / "tmp"
    temp_db_dir = fake_tmp / "mcp-memory"
    temp_db_dir.mkdir(parents=True)
    db_path = str(temp_db_dir / "sqlite_vec.db")

    client.reset_storage()
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))
    monkeypatch.setattr(config, "DATABASE_PATH", db_path)
    monkeypatch.setattr(client, "DATABASE_PATH", db_path)
    try:
        store("ephemeral note", tags=["work"])
        assert delete_by_tag("work")["deleted"] == 1
    finally:
        client.reset_storage()


def test_symlinked_production_directory_remains_blocked(tmp_path, monkeypatch):
    """A symlink at a default production path must still trigger the guard."""
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    real_data_dir = tmp_path / "mnt" / "data" / "memories"
    real_data_dir.mkdir(parents=True)

    link_parent = tmp_path / "home" / ".local" / "share"
    link_parent.mkdir(parents=True)
    symlink_dir = link_parent / "mcp-memory"
    symlink_dir.symlink_to(real_data_dir, target_is_directory=True)

    db_path = str(symlink_dir / "sqlite_vec.db")
    client.reset_storage()
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))
    monkeypatch.setattr(config, "DATABASE_PATH", db_path)
    monkeypatch.setattr(client, "DATABASE_PATH", db_path)
    try:
        store("keep this decision", tags=["work"])
        with pytest.raises(ValueError, match="production database"):
            delete_by_tag("work")
        assert health().count == 1
    finally:
        client.reset_storage()
