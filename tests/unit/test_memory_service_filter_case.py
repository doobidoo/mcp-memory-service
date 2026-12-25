"""Read filters ignore letter case, as writes do (#2409)."""

import pytest

from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@pytest.fixture
async def service(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", "1")
    storage = SqliteVecMemoryStorage(str(tmp_path / "memory.db"))
    await storage.initialize()
    service = MemoryService(storage)
    await service.store_memory(
        content="We chose OAuth for sign-in.", tags=["Auth"], memory_type="Decision"
    )
    yield service
    await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters", [{"tags": ["Auth"]}, {"memory_type": "Decision"}]
)
async def test_mixed_case_filters_find_the_memory(
    service: MemoryService, filters: dict
) -> None:
    hits = await service.retrieve_memories(query="OAuth sign-in", **filters)
    page = await service.list_memories(**filters)

    assert hits["count"] == 1
    assert page["total"] == 1
