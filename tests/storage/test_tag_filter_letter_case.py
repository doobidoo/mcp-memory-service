# Copyright 2026 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Search tag filters must find mixed-case tags.

The MCP tools lowercase the tags they are asked for, but document ingestion
stores tags as typed. The SQL tag filters use ``LIKE`` and ignore case; the
Python re-check in ``search_memories()`` did not, so ``memory_search`` missed
what ``memory_list`` showed.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from mcp_memory_service.ingestion.base import DocumentChunk
from mcp_memory_service.server.handlers.memory import handle_memory_search
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.document_processing import _process_and_store_chunk

CONTENT = "Atlas deploys go out on Tuesday after the smoke test"
OTHER = "Zeus is deployed by hand"


async def _ingest(storage, content, tags, file_name):
    """Store one chunk the way document ingestion does, tags as typed."""
    chunk = DocumentChunk(
        content=content, metadata={}, chunk_index=0, source_file=file_name
    )
    success, error = await _process_and_store_chunk(
        chunk, storage, file_name, base_tags=tags,
        context_tags={"source_file": file_name},
    )
    assert success, error


@pytest_asyncio.fixture
async def storage(temp_db_path):
    s = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await s.initialize()
    try:
        await _ingest(s, CONTENT, ["ProjectAtlas", "Ops"], "AtlasGuide.txt")
        await _ingest(s, OTHER, ["ProjectAtlasOld", "Ops"], "zeus.txt")
        yield s
    finally:
        await s.close()


@pytest.fixture
def server(storage):
    return SimpleNamespace(
        _ensure_storage_initialized=AsyncMock(return_value=storage),
        memory_service=None,
    )


async def _found(storage, **filters):
    result = await storage.search_memories(**filters)
    assert "error" not in result, result
    return {memory["content"] for memory in result["memories"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["semantic", "exact", "hybrid", "ranked"])
async def test_search_finds_mixed_case_tag_in_every_mode(storage, mode):
    # The lowercase spelling is what the MCP handler passes down.
    assert await _found(
        storage, query="Atlas deploys", mode=mode, tags=["projectatlas"]
    ) == {CONTENT}


@pytest.mark.asyncio
async def test_tag_only_search_ignores_case_and_still_needs_the_whole_tag(storage):
    assert await _found(storage, tags=["projectatlas"]) == {CONTENT}
    assert await _found(storage, tags=["source_file:atlasguide.txt"]) == {CONTENT}
    assert await _found(storage, tags=["ops"]) == {CONTENT, OTHER}
    assert await _found(storage, tags=["project"]) == set()


@pytest.mark.asyncio
async def test_all_tags_search_ignores_case_and_still_needs_every_tag(storage):
    assert await _found(
        storage, tags=["projectatlas", "ops"], tag_match="all"
    ) == {CONTENT}
    assert await _found(
        storage, tags=["projectatlas", "missing"], tag_match="all"
    ) == set()


@pytest.mark.asyncio
async def test_memory_search_tool_finds_the_tag_as_typed(server):
    response = await handle_memory_search(server, {"tags": ["ProjectAtlas"]})
    assert CONTENT in response[0].text
    assert OTHER not in response[0].text


@pytest.mark.asyncio
async def test_delete_with_combined_filters_stays_case_sensitive(storage):
    result = await storage.delete_memories(tags=["projectatlas"], after="2020-01-01")
    assert result["deleted_count"] == 0, result
    assert len(await storage.get_all_memories()) == 2
