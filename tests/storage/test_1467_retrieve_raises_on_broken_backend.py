"""Regression test for issue #1467.

``SqliteVecMemoryStorage.retrieve()`` returned ``[]`` both when the search ran
and matched nothing and when no search could run (closed connection, storage
not initialized, no embedding model, query embedding failed). A caller could
not tell the two apart. Now the second group raises ``StorageError``; only a
search that ran returns ``[]``.

These tests drive the real sqlite-vec storage, not a mock of ``retrieve()``.
"""

import hashlib
import os

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.base import StorageError
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@pytest_asyncio.fixture
async def storage(temp_db_path):
    s = SqliteVecMemoryStorage(os.path.join(temp_db_path, "test_1467.db"))
    await s.initialize()
    try:
        yield s
    finally:
        await s.close()


def _memory(content: str) -> Memory:
    return Memory(
        content=content,
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        tags=["t1467"],
    )


@pytest.mark.asyncio
async def test_empty_database_still_returns_empty_list(storage):
    assert await storage.retrieve("anything at all", n_results=5) == []


@pytest.mark.asyncio
async def test_search_that_runs_still_returns_results(storage):
    ok, _ = await storage.store(_memory("sqlite-vec retrieval regression for issue 1467"))
    assert ok
    results = await storage.retrieve("retrieval regression", n_results=5)
    assert len(results) == 1


@pytest.mark.asyncio
async def test_closed_connection_raises_instead_of_empty_list(storage):
    ok, _ = await storage.store(_memory("a memory that exists before the backend breaks"))
    assert ok
    storage.conn.close()  # the connection object stays set, but every query now fails
    with pytest.raises(StorageError, match="query failed") as exc:
        await storage.retrieve("a memory that exists", n_results=5)
    assert exc.value.__cause__ is not None  # chained with ``from e``


@pytest.mark.asyncio
async def test_uninitialized_storage_raises(temp_db_path):
    s = SqliteVecMemoryStorage(os.path.join(temp_db_path, "never_initialized.db"))
    with pytest.raises(StorageError, match="not initialized"):
        await s.retrieve("query", n_results=5)


@pytest.mark.asyncio
async def test_missing_embedding_model_raises(storage):
    storage.embedding_model = None
    with pytest.raises(StorageError, match="no embedding model"):
        await storage.retrieve("query", n_results=5)


@pytest.mark.asyncio
async def test_failed_query_embedding_raises(storage, monkeypatch):
    def boom(_text):
        raise RuntimeError("embedding backend unavailable")

    monkeypatch.setattr(storage, "_generate_embedding", boom)
    with pytest.raises(StorageError, match="query embedding") as exc:
        await storage.retrieve("query", n_results=5)
    assert isinstance(exc.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_hybrid_keeps_keyword_matches_when_embedding_fails(storage, monkeypatch):
    # retrieve() now raises when the query cannot be embedded; retrieve_hybrid()
    # must still return the BM25 half instead of dropping everything.
    for text in (
        "Zanzibar keyword only row for issue 1467",
        "Nightly backups run at two",
        "The cache expires after an hour",
        "Deploys go out on Tuesdays",
    ):
        ok, _ = await storage.store(_memory(text))
        assert ok

    def boom(_text):
        raise RuntimeError("embedding backend unavailable")

    monkeypatch.setattr(storage, "_generate_embedding", boom)
    results = await storage.retrieve_hybrid("Zanzibar", n_results=5)
    assert any("Zanzibar" in r.memory.content for r in results)
