"""Document ingestion keeps chunks that resemble each other (issue #2577)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from click.testing import CliRunner

from mcp_memory_service.cli import utils as cli_utils
from mcp_memory_service.cli.main import cli
from mcp_memory_service.server.handlers.documents import (
    handle_ingest_directory,
    handle_ingest_document,
)
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.web.api import documents

ROWS = 120


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "input" / "customers.csv"
    path.parent.mkdir()
    lines = ["id,name,email"]
    lines += [f"{i},Customer{i},customer{i}@example.com" for i in range(ROWS)]
    path.write_text("\n".join(lines) + "\n")
    return path


async def _open_storage(tmp_path, monkeypatch):
    """Storage with the default dedup settings, where all texts are alike."""
    storage = SqliteVecMemoryStorage(str(tmp_path / "ingest.db"))
    await storage.initialize()
    storage.semantic_dedup_enabled = True
    storage.semantic_dedup_mode = "reject"
    vector = [1.0] + [0.0] * (storage.embedding_dimension - 1)
    monkeypatch.setattr(storage, "_generate_embedding", lambda content: vector)
    return storage


async def _upload(storage, path, monkeypatch, batch):
    monkeypatch.setattr(
        documents, "ensure_storage_initialized", AsyncMock(return_value=storage)
    )
    upload_id = "batch" if batch else "single"
    session = documents.UploadStatus(
        upload_id=upload_id,
        status="queued",
        filename=path.name,
        file_size=path.stat().st_size,
        created_at=documents.datetime.now(),
    )
    monkeypatch.setitem(documents.upload_sessions, upload_id, session)
    copy = path.with_name("upload.csv")
    copy.write_bytes(path.read_bytes())
    if batch:
        await documents.process_batch_upload(
            upload_id,
            [(path.name, str(copy), copy.stat().st_size)],
            [],
            1000,
            200,
            "document",
        )
    else:
        await documents.process_single_file_upload(
            upload_id, str(copy), path.name, [], 1000, 200, "document"
        )


async def _mcp(storage, handler, arguments):
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)
    await handler(server, arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["upload", "batch_upload", "mcp_file", "mcp_directory"])
async def test_every_row_of_a_table_is_stored(table, tmp_path, monkeypatch, path):
    storage = await _open_storage(tmp_path, monkeypatch)
    try:
        if path in ("upload", "batch_upload"):
            await _upload(storage, table, monkeypatch, batch=path == "batch_upload")
        elif path == "mcp_file":
            await _mcp(storage, handle_ingest_document, {"file_path": str(table)})
        else:
            await _mcp(
                storage,
                handle_ingest_directory,
                {"directory_path": str(table.parent), "file_extensions": ["csv"]},
            )
        memories = await storage.get_all_memories()
    finally:
        await storage.close()

    _assert_complete(memories)


@pytest.mark.parametrize("command", ["ingest-document", "ingest-directory"])
def test_every_row_of_a_table_is_stored_by_the_cli(
    table, tmp_path, monkeypatch, command
):
    stored = []

    async def _get_storage(backend=None):
        storage = await _open_storage(tmp_path, monkeypatch)
        close = storage.close

        async def _read_and_close():
            stored.extend(await storage.get_all_memories())
            await close()

        monkeypatch.setattr(storage, "close", _read_and_close)
        return storage

    monkeypatch.setattr(cli_utils, "get_storage", _get_storage)
    target = table if command == "ingest-document" else table.parent
    result = CliRunner().invoke(cli, [command, str(target)])

    assert result.exit_code == 0, result.output
    _assert_complete(stored)


def _assert_complete(memories):
    assert len(memories) > 1
    text = "\n".join(memory.content for memory in memories)
    missing = [i for i in range(ROWS) if f"customer{i}@example.com" not in text]
    assert not missing


@pytest.mark.asyncio
async def test_ingesting_the_same_file_twice_adds_nothing(table, tmp_path, monkeypatch):
    storage = await _open_storage(tmp_path, monkeypatch)
    try:
        counts = []
        for _ in range(2):
            await _mcp(storage, handle_ingest_document, {"file_path": str(table)})
            counts.append(len(await storage.get_all_memories()))
    finally:
        await storage.close()

    assert counts[0] == counts[1] > 1
