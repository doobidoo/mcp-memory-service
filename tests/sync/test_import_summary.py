"""The import summary accounts for every record of every file."""

import json
from pathlib import Path
from typing import Any

import pytest_asyncio

from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.sync.importer import MemoryImporter
from mcp_memory_service.utils.hashing import generate_content_hash


def _record(content: str) -> dict[str, Any]:
    return {
        "content": content,
        "content_hash": generate_content_hash(content),
        "tags": ["__test__"],
        "created_at": 1700000000.0,
    }


def _export(path: Path, machine: str, records: list[dict[str, Any]]) -> Path:
    path.write_text(
        json.dumps(
            {"export_metadata": {"source_machine": machine}, "memories": records}
        ),
        encoding="utf-8",
    )
    return path


@pytest_asyncio.fixture
async def importer(temp_db_path):
    storage = SqliteVecMemoryStorage(str(Path(temp_db_path) / "target.db"))
    await storage.initialize()
    try:
        yield MemoryImporter(storage)
    finally:
        await storage.close()


async def test_files_from_one_machine_add_up(importer, tmp_path):
    first = _record("The queue worker restarts at midnight.")
    second = _record("Rotate the signing key in March.")
    other = _record("The desktop runs the nightly export.")
    monday = _export(tmp_path / "monday.json", "laptop", [first, second])
    tuesday = _export(tmp_path / "tuesday.json", "laptop", [first])
    desktop = _export(tmp_path / "desktop.json", "desktop", [other])

    stats = await importer.import_from_json([monday, tuesday, desktop])

    assert stats["sources"] == {
        "laptop": {"total": 3, "imported": 2, "duplicates": 1, "rejected": 0},
        "desktop": {"total": 1, "imported": 1, "duplicates": 0, "rejected": 0},
    }
    assert stats["errors"] == 0


async def test_records_that_cannot_be_read_count_as_errors(importer, tmp_path):
    no_timestamp = _record("This record lost its timestamp.")
    del no_timestamp["created_at"]
    no_hash = _record("This record lost its hash.")
    del no_hash["content_hash"]
    good = _record("This record is complete.")
    export = _export(tmp_path / "export.json", "laptop", [no_timestamp, no_hash, good])

    stats = await importer.import_from_json([export])

    assert stats["total_processed"] == 3
    assert stats["imported"] == 1
    assert stats["errors"] == 2
