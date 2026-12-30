"""The import summary accounts for every record of every file."""

import json
import subprocess
import sys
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


async def test_cli_preserves_export_files(importer, tmp_path):
    record = _record("A dashboard export with café metadata.")
    web = tmp_path / "dashboard.json"
    web.write_text(
        json.dumps({
            "export_date": "2026-12-29T00:00:00Z",
            "total_memories": 1,
            "exported_memories": 1,
            "memories": [record],
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    cancel_web = tmp_path / "cancel.json"
    cancel_web.write_bytes(web.read_bytes())
    second = _record("A memory from the CLI export.")
    cli = _export(tmp_path / "cli.json", "laptop", [record, second])
    originals = {path: path.read_bytes() for path in (web, cancel_web, cli)}
    script = Path(__file__).resolve().parents[2] / "scripts/sync/import_memories.py"
    command = [
        sys.executable, str(script), "--db-path", str(importer.storage.db_path)
    ]

    def run(*args, response=""):
        return subprocess.run(
            [*command, *map(str, args)], input=response, capture_output=True,
            text=True, timeout=60,
        )

    preview = run("--dry-run", web, cli)
    assert preview.returncode == 0, preview.stderr
    assert "Unique memories: 2" in preview.stderr
    assert not await importer.storage.get_all_memories()
    cancelled = run(cancel_web, cli, response="n\n")
    assert cancelled.returncode == 1
    assert "Import cancelled by user" in cancelled.stderr
    assert not await importer.storage.get_all_memories()
    assert {path: path.read_bytes() for path in originals} == originals

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    failed = run(web, cli, invalid, response="y\n")
    assert failed.returncode == 1
    assert f"Error reading {invalid}" in failed.stderr
    assert not await importer.storage.get_all_memories()
    assert {path: path.read_bytes() for path in originals} == originals
    assert invalid.read_bytes() == b"{"

    for path in originals:
        path.chmod(0o444)
    confirmed = run(web, cli, response="y\n")
    assert confirmed.returncode == 0, confirmed.stderr
    assert "Files processed: 2" in confirmed.stderr
    assert "Duplicates skipped: 1" in confirmed.stderr
    assert "web-dashboard-export: 1/1 imported" in confirmed.stderr
    assert "laptop: 1/2 imported" in confirmed.stderr
    memories = await importer.storage.get_all_memories()
    assert {
        memory.content_hash: memory.metadata["import_info"]["source_file"]
        for memory in memories
    } == {
        record["content_hash"]: str(web), second["content_hash"]: str(cli),
    }
    assert {path: path.read_bytes() for path in originals} == originals
