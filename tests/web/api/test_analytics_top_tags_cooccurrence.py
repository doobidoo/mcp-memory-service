"""The top-tags report derives co_occurring_tags from the stored memories."""

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api.analytics import get_top_tags_report


async def _store(
    storage: SqliteVecMemoryStorage, content: str, tags: list[str]
) -> None:
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=tags,
    )
    success, message = await storage.store(memory)
    assert success, message


@pytest.mark.asyncio
async def test_co_occurring_tags_come_from_the_memories(temp_db_path: str) -> None:
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        await _store(storage, "top tags one", ["python", "testing"])
        await _store(storage, "top tags two", ["python", "testing"])
        await _store(storage, "top tags three", ["python", "docs"])

        response = await get_top_tags_report(
            period="all", limit=10, store="default", storage=storage, user=None
        )
        python = next(item for item in response.tags if item.tag == "python")

        assert python.co_occurring_tags == [
            {"tag": "testing", "count": 2, "strength": 0.67},
            {"tag": "docs", "count": 1, "strength": 0.33},
        ]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_tag_without_companions_has_no_co_occurring_tags(
    temp_db_path: str,
) -> None:
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        await _store(storage, "lonely tag", ["solo"])
        response = await get_top_tags_report(
            period="all", limit=10, store="default", storage=storage, user=None
        )
        assert response.tags[0].co_occurring_tags == []
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_duplicate_tags_count_once_per_memory(temp_db_path: str) -> None:
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        await _store(storage, "duplicate tags", ["python", "python", "testing"])
        response = await get_top_tags_report(
            period="all", limit=10, store="default", storage=storage, user=None
        )
        python = next(item for item in response.tags if item.tag == "python")
        assert python.count == 1
        assert python.co_occurring_tags == [
            {"tag": "testing", "count": 1, "strength": 1.0}
        ]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_limit_still_allows_any_tag_as_companion(temp_db_path: str) -> None:
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        await _store(storage, "limit one", ["python", "rare"])
        await _store(storage, "limit two", ["python"])
        response = await get_top_tags_report(
            period="all", limit=1, store="default", storage=storage, user=None
        )
        assert [t.tag for t in response.tags] == ["python"]
        assert response.tags[0].co_occurring_tags == [
            {"tag": "rare", "count": 1, "strength": 0.5}
        ]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_equal_count_tags_are_cut_alphabetically_at_limit(
    temp_db_path: str,
) -> None:
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        await _store(
            storage,
            "tie break",
            ["foxtrot", "echo", "delta", "charlie", "bravo", "alpha"],
        )
        response = await get_top_tags_report(
            period="all", limit=3, store="default", storage=storage, user=None
        )
        assert [item.tag for item in response.tags] == ["alpha", "bravo", "charlie"]
    finally:
        await storage.close()
