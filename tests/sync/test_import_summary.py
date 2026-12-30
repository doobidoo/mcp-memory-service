"""The import summary accounts for every record of every file."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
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


@pytest.fixture
def cli_exports(tmp_path):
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
    second = _record("A memory from the CLI export.")
    cli = _export(tmp_path / "cli.json", "laptop", [record, second])
    return web, cli, {
        record["content_hash"]: str(web),
        second["content_hash"]: str(cli),
    }


@pytest.fixture
def run_import_cli(importer):
    script = Path(__file__).resolve().parents[2] / "scripts/sync/import_memories.py"
    command = [
        sys.executable, str(script), "--db-path", str(importer.storage.db_path)
    ]

    def run(*args, response=""):
        return subprocess.run(
            [*command, *map(str, args)], input=response, capture_output=True,
            text=True, timeout=60,
        )

    return run


def _snapshot(*paths):
    return {path: path.read_bytes() for path in paths}


@pytest.mark.parametrize(
    "options,response,exit_code,message",
    [
        (["--dry-run"], "", 0, "Unique memories: 2"),
        ([], "n\n", 1, "Import cancelled by user"),
    ],
    ids=["preview", "cancel"],
)
async def test_cli_preserves_export_files(
    importer, cli_exports, run_import_cli, options, response, exit_code, message
):
    web, cli, _ = cli_exports
    originals = _snapshot(web, cli)

    result = run_import_cli(*options, web, cli, response=response)

    assert result.returncode == exit_code, result.stderr
    assert message in result.stderr
    assert not await importer.storage.get_all_memories()
    assert _snapshot(web, cli) == originals


async def test_cli_preserves_exports_if_later_file_is_invalid(
    importer, cli_exports, run_import_cli, tmp_path
):
    web, cli, _ = cli_exports
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    originals = _snapshot(web, cli, invalid)

    failed = run_import_cli(web, cli, invalid, response="y\n")

    assert failed.returncode == 1
    assert f"Error reading {invalid}" in failed.stderr
    assert not await importer.storage.get_all_memories()
    assert _snapshot(web, cli, invalid) == originals


async def test_cli_imports_read_only_exports(importer, cli_exports, run_import_cli):
    web, cli, expected_sources = cli_exports
    originals = _snapshot(web, cli)
    for path in originals:
        path.chmod(0o444)

    confirmed = run_import_cli(web, cli, response="y\n")

    assert confirmed.returncode == 0, confirmed.stderr
    for message in (
        "Files processed: 2",
        "Duplicates skipped: 1",
        "web-dashboard-export: 1/1 imported",
        "laptop: 1/2 imported",
    ):
        assert message in confirmed.stderr
    memories = await importer.storage.get_all_memories()
    assert {
        memory.content_hash: memory.metadata["import_info"]["source_file"]
        for memory in memories
    } == expected_sources
    assert _snapshot(web, cli) == originals


@pytest.mark.parametrize(
    "data",
    [{"memories": []}, {"export_metadata": {}}],
    ids=["missing-metadata", "missing-memories"],
)
async def test_cli_reports_expected_export_formats(importer, run_import_cli, tmp_path, data):
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(data), encoding="utf-8")
    original = invalid.read_bytes()

    result = run_import_cli(invalid, response="y\n")

    assert result.returncode == 1, result.stderr
    assert f"Invalid export format in {invalid}" in result.stderr
    assert not await importer.storage.get_all_memories()
    assert invalid.read_bytes() == original
    assert (
        "expected memories and either export_metadata (CLI) or "
        "export_date (Web Dashboard)" in result.stderr
    )
