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
