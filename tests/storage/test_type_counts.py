"""get_type_counts on the SQLite, hybrid and fallback paths."""

import sqlite3
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import HTTPException

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.base import MemoryStorage
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api.analytics import get_memory_type_distribution


async def _store(storage, content, memory_type, store="default"):
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        memory_type=memory_type,
    )
    success, message = await storage.store(
        memory, skip_semantic_dedup=True, store=store
    )
    assert success, message
    return memory.content_hash


@pytest_asyncio.fixture
async def sqlite_storage(tmp_path):
    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()
    await _store(storage, "PostgreSQL runs the billing service", "note")
    await _store(storage, "The office plants need water on Monday", "note")
    await _store(storage, "We picked Rust for the parser", "decision", store="team")
    untyped = await _store(storage, "The train to Basel leaves at nine", "note")
    storage.conn.execute(
        "UPDATE memories SET memory_type = '' WHERE content_hash = ?", (untyped,)
    )
    storage.conn.commit()
    deleted = await _store(storage, "Old travel notes for the Lisbon trip", "note")
    assert await storage.delete_memory(deleted)
    yield storage
    await storage.close()


@pytest.fixture(params=["sqlite_vec", "hybrid"])
def storage(request, sqlite_storage):
    """The same database, reached directly and as the primary of a hybrid."""
    if request.param == "sqlite_vec":
        return sqlite_storage
    hybrid = HybridMemoryStorage(sqlite_storage.db_path)
    hybrid.primary = sqlite_storage
    hybrid.secondary = AsyncMock()
    return hybrid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope, expected",
    [
        (None, {"note": 2, "untyped": 1, "decision": 1}),
        ("default", {"note": 2, "untyped": 1}),
        ("team", {"decision": 1}),
        ("empty", {}),
    ],
)
async def test_counts_live_memories_per_type(storage, scope, expected):
    assert await storage.get_type_counts(store=scope) == expected


@pytest.mark.asyncio
async def test_endpoint_reports_the_storage_counts(storage):
    data = await get_memory_type_distribution(store="default", storage=storage)

    assert data.total_memories == 3
    assert [(t.memory_type, t.count) for t in data.types] == [
        ("note", 2),
        ("untyped", 1),
    ]


@pytest.mark.asyncio
async def test_failed_count_is_an_error_and_not_an_empty_store(storage, sqlite_storage):
    sqlite_storage.conn.execute("ALTER TABLE memories RENAME TO memories_gone")
    sqlite_storage.conn.commit()

    with pytest.raises(sqlite3.OperationalError):
        await storage.get_type_counts()
    with pytest.raises(HTTPException) as failure:
        await get_memory_type_distribution(store="default", storage=storage)

    assert failure.value.status_code == 500


@pytest.mark.asyncio
async def test_default_counts_a_sample_from_the_requested_store(sqlite_storage):
    """Backends without an aggregate, such as Cloudflare, use the base method."""
    counts = await MemoryStorage.get_type_counts(sqlite_storage, store="team")

    assert counts == {"decision": 1}
