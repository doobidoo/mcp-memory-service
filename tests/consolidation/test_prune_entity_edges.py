"""Orphan pruning of graph edges during consolidation (Codeberg #150)."""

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
