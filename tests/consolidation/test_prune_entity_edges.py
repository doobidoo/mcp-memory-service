"""Orphan pruning of graph edges during consolidation (Codeberg #150)."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from mcp_memory_service.consolidation.consolidator import DreamInspiredConsolidator
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


def _add_edge(conn, source, target, relationship_type):
    conn.execute(
        "INSERT INTO memory_graph (source_hash, target_hash, similarity, "
        "connection_types, metadata, created_at, relationship_type) "
        "VALUES (?, ?, 0.9, '[]', '{}', ?, ?)",
        (source, target, time.time(), relationship_type),
    )
    conn.commit()


def _edges(conn):
    rows = conn.execute(
        "SELECT source_hash, target_hash, relationship_type FROM memory_graph"
    )
    return {tuple(row) for row in rows}


async def _store(storage, content):
    memory = Memory(content=content, content_hash=generate_content_hash(content))
    success, message = await storage.store(memory, skip_semantic_dedup=True)
    assert success, message
    return memory.content_hash


def _consolidator(storage):
    consolidator = DreamInspiredConsolidator.__new__(DreamInspiredConsolidator)
    consolidator.storage = storage
    consolidator.logger = MagicMock()
    return consolidator


@pytest_asyncio.fixture
async def sqlite_storage(tmp_path):
    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()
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
async def test_prune_removes_only_orphaned_edges(storage, sqlite_storage):
    """Edges to missing or deleted memories go, live and has_entity edges stay."""
    conn = sqlite_storage.conn
    live = await _store(sqlite_storage, "PostgreSQL runs the billing service")
    other = await _store(sqlite_storage, "The office plants need water on Monday")
    deleted = await _store(sqlite_storage, "Old travel notes for the Lisbon trip")
    assert await sqlite_storage.delete_memory(deleted)

    keep = {
        (live, other, "shares_entity"),
        # The target is an entity name, not a memory (Codeberg #150).
        (live, "PostgreSQL", "has_entity"),
    }
    orphans = {
        ("missing", live, "related"),
        (live, "missing", "related"),
        (live, deleted, "related"),
        ("missing", "MIR", "has_entity"),
    }
    for edge in keep | orphans:
        _add_edge(conn, *edge)

    pruned = await _consolidator(storage)._prune_orphaned_graph_edges()

    assert _edges(conn) == keep
    assert pruned == len(orphans)


@pytest.mark.asyncio
async def test_failed_prune_is_logged_and_does_not_raise(storage, sqlite_storage):
    """A prune that fails must not abort the consolidation run."""
    sqlite_storage.conn.execute("DROP TABLE memory_graph")
    sqlite_storage.conn.commit()
    consolidator = _consolidator(storage)

    assert await consolidator._prune_orphaned_graph_edges() == 0

    consolidator.logger.warning.assert_called_once()
    assert not sqlite_storage.conn.in_transaction


@pytest.mark.asyncio
async def test_failed_commit_leaves_no_open_transaction(sqlite_storage):
    """A commit that fails is rolled back, so no later write saves the delete."""
    live = await _store(sqlite_storage, "PostgreSQL runs the billing service")
    real = sqlite_storage.conn
    _add_edge(real, "missing", live, "related")
    failing = MagicMock(wraps=real)
    failing.in_transaction = True
    failing.commit.side_effect = RuntimeError("commit failed")
    sqlite_storage.conn = failing

    try:
        with pytest.raises(RuntimeError, match="commit failed"):
            await sqlite_storage.prune_orphaned_graph_edges()
    finally:
        sqlite_storage.conn = real

    assert not real.in_transaction
    assert _edges(real) == {("missing", live, "related")}


@pytest.mark.asyncio
async def test_prune_waits_for_a_store_in_progress(sqlite_storage):
    """store() holds this lock between its insert and its commit."""
    live = await _store(sqlite_storage, "PostgreSQL runs the billing service")
    _add_edge(sqlite_storage.conn, "missing", live, "related")

    async with sqlite_storage._savepoint_lock:
        prune = asyncio.create_task(sqlite_storage.prune_orphaned_graph_edges())
        await asyncio.sleep(0.05)
        assert not prune.done()

    assert await prune == 1


@pytest.mark.asyncio
async def test_prune_does_not_save_a_failed_batch(sqlite_storage, monkeypatch):
    """A prune that waits for the lock must not commit half of a failed batch."""
    memories = [
        Memory(content=text, content_hash=generate_content_hash(text))
        for text in ("The billing service restarts at noon", "Lisbon has two ferries")
    ]
    append_event = sqlite_storage._append_sync_event
    run_in_thread = sqlite_storage._run_in_thread

    def fail_on_second_item(conn, op, content_hash, *args, **kwargs):
        if content_hash == memories[1].content_hash:
            raise RuntimeError("event log failed")
        return append_event(conn, op, content_hash, *args, **kwargs)

    waiting = []

    async def queue_prune_on_failure(operation, *args):
        try:
            return await run_in_thread(operation, *args)
        except RuntimeError:
            monkeypatch.setattr(sqlite_storage, "_run_in_thread", run_in_thread)
            prune = sqlite_storage.prune_orphaned_graph_edges()
            waiting.append(asyncio.create_task(prune))
            await asyncio.sleep(0)
            raise

    monkeypatch.setattr(sqlite_storage, "_append_sync_event", fail_on_second_item)
    monkeypatch.setattr(sqlite_storage, "_run_in_thread", queue_prune_on_failure)

    results = await sqlite_storage.store_batch(memories)
    await asyncio.gather(*waiting)

    assert len(waiting) == 1

    assert [success for success, _ in results] == [False, False]
    rows = sqlite_storage.conn.execute("SELECT COUNT(*) FROM memories").fetchone()
    assert rows[0] == 0
