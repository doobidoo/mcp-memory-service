"""Directory ingestion matches file extensions ignoring case (issue #2379)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_memory_service.server.handlers.documents import handle_ingest_directory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@pytest.mark.asyncio
@pytest.mark.parametrize("recursive", [True, False])
async def test_handle_ingest_directory_ignores_extension_case(
    tmp_path, temp_db_path, recursive
):
    """Files with an uppercase extension are stored like lowercase ones."""
    subdir = tmp_path / "sub"
    subdir.mkdir()
    (tmp_path / "a.md").write_text("Lowercase markdown file.")
    (tmp_path / "GUIDE.MD").write_text("Uppercase markdown file.")
    (subdir / "notes.TXT").write_text("Uppercase text file in a subfolder.")
    (tmp_path / "image.PNG").write_text("Not a requested extension.")
    expected = {"Lowercase markdown file.", "Uppercase markdown file."}
    if recursive:
        expected.add("Uppercase text file in a subfolder.")

    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        server = MagicMock()
        server._ensure_storage_initialized = AsyncMock(return_value=storage)

        result = await handle_ingest_directory(
            server, {"directory_path": str(tmp_path), "recursive": recursive}
        )

        count = len(expected)
        assert f"Files processed: {count}/{count}" in result[0].text
        memories = await storage.get_all_memories()
        assert {memory.content for memory in memories} == expected
    finally:
        await storage.close()
