"""get_relationship_type_distribution on SQLite, hybrid, base, and HTTP paths."""

import sqlite3
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import HTTPException
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.base import MemoryStorage
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api.analytics import get_relationship_type_distribution


async def _store(storage, content, store="default"):
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        memory_type="note",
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

    d1 = await _store(storage, "Default store memory alpha")
    d2 = await _store(storage, "Default store memory beta")
    d3 = await _store(storage, "Default store memory gamma")
    d_deleted = await _store(storage, "Default store deleted target")
    t1 = await _store(storage, "Team store memory alpha", store="team")
    t2 = await _store(storage, "Team store memory beta", store="team")

    graph = GraphStorage(storage.db_path)
    await graph._get_connection()
    try:
        # Default store: 2 symmetric 'related', 1 directed 'causes'.
        await graph.store_association(d1, d2, 0.8, ["semantic"], relationship_type="related")
        await graph.store_association(d2, d3, 0.9, ["causal"], relationship_type="causes")
        # Team store: 1 directed 'fixes'.
        await graph.store_association(t1, t2, 0.85, ["resolution"], relationship_type="fixes")
        # Cross-store edge (default -> team): excluded from single-store views, counted in all.
        await graph.store_association(d1, t1, 0.7, ["temporal"], relationship_type="follows")
        # Soft-deleted target: must never be counted.
        assert await storage.delete_memory(d_deleted)
        await graph.store_association(d1, d_deleted, 0.75, ["semantic"], relationship_type="supports")
    finally:
        await graph.close()

    # Raw untyped (NULL / '') and missing-endpoint edges after closing the second connection.
    storage.conn.execute(
        """
        INSERT INTO memory_graph (source_hash, target_hash, similarity, connection_types, created_at, relationship_type)
        VALUES (?, ?, 0.6, 'semantic', ?, NULL)
        """,
        (d1, d3, 1700000000.0),
    )
    storage.conn.execute(
        """
        INSERT INTO memory_graph (source_hash, target_hash, similarity, connection_types, created_at, relationship_type)
        VALUES (?, ?, 0.5, 'semantic', ?, '')
        """,
        (t2, t1, 1700000001.0),
    )
    storage.conn.execute(
        """
        INSERT INTO memory_graph (source_hash, target_hash, similarity, connection_types, created_at, relationship_type)
        VALUES (?, ?, 0.5, 'semantic', ?, 'contradicts')
        """,
        (d1, "missing_hash_0000000000000000000000000000000000000000000000000000", 1700000002.0),
    )
    storage.conn.commit()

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
        (None, {"related": 2, "untyped": 2, "causes": 1, "fixes": 1, "follows": 1}),
        ("default", {"related": 2, "causes": 1, "untyped": 1}),
        ("team", {"fixes": 1, "untyped": 1}),
        ("empty", {}),
    ],
)
async def test_storage_counts_live_edges_by_store(storage, scope, expected):
    result = await storage.get_relationship_type_distribution(store=scope)

    assert result == expected
    assert list(result.items()) == list(expected.items())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query_store, expected",
    [
        ("all", {"related": 2, "untyped": 2, "causes": 1, "fixes": 1, "follows": 1}),
        ("default", {"related": 2, "causes": 1, "untyped": 1}),
        ("team", {"fixes": 1, "untyped": 1}),
        ("empty", {}),
    ],
)
async def test_endpoint_matches_storage_for_sqlite_and_hybrid(storage, query_store, expected):
    result = await get_relationship_type_distribution(store=query_store, storage=storage)

    assert result == expected


@pytest.mark.asyncio
async def test_http_endpoint_via_testclient_for_sqlite_and_hybrid(storage, monkeypatch):
    from mcp_memory_service.web.app import app
    from mcp_memory_service.web.dependencies import get_storage
    from mcp_memory_service.web.oauth.middleware import (
        AuthenticationResult,
        get_current_user,
        require_read_access,
        require_store_read,
    )

    monkeypatch.setenv("MCP_API_KEY", "")
    monkeypatch.setenv("MCP_OAUTH_ENABLED", "false")
    monkeypatch.setenv("MCP_ALLOW_ANONYMOUS_ACCESS", "true")

    async def _mock_auth():
        return AuthenticationResult(
            authenticated=True,
            client_id="test_client",
            scope="read write admin",
            auth_method="test",
        )

    previous_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_current_user] = _mock_auth
    app.dependency_overrides[require_read_access] = _mock_auth
    app.dependency_overrides[require_store_read] = _mock_auth
    try:
        client = TestClient(app)
        res_default = client.get("/api/analytics/relationship-types")
        res_team = client.get("/api/analytics/relationship-types", params={"store": "team"})
        res_all = client.get("/api/analytics/relationship-types", params={"store": "all"})
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

    assert res_default.status_code == 200
    assert res_default.json() == {"related": 2, "causes": 1, "untyped": 1}
    assert res_team.status_code == 200
    assert res_team.json() == {"fixes": 1, "untyped": 1}
    assert res_all.status_code == 200
    assert res_all.json() == {"related": 2, "untyped": 2, "causes": 1, "fixes": 1, "follows": 1}


@pytest.mark.asyncio
async def test_failed_count_propagates_and_returns_500(storage, sqlite_storage):
    sqlite_storage.conn.execute("ALTER TABLE memory_graph RENAME TO memory_graph_gone")
    sqlite_storage.conn.commit()

    with pytest.raises(sqlite3.OperationalError):
        await storage.get_relationship_type_distribution(store="default")
    with pytest.raises(HTTPException) as failure:
        await get_relationship_type_distribution(store="default", storage=storage)

    assert failure.value.status_code == 500


@pytest.mark.asyncio
async def test_endpoint_delegates_to_storage_method_without_conn_or_primary():
    class _StubStorage:
        def __init__(self):
            self.calls = []

        async def get_relationship_type_distribution(self, store=None):
            self.calls.append(store)
            return {"causes": 3}

    stub = _StubStorage()
    result = await get_relationship_type_distribution(store="team", storage=stub)

    assert result == {"causes": 3}
    assert stub.calls == ["team"]


@pytest.mark.asyncio
async def test_hybrid_forwards_store_to_primary(tmp_path):
    mock_primary = AsyncMock()
    mock_primary.get_relationship_type_distribution = AsyncMock(return_value={"fixes": 2})

    hybrid = HybridMemoryStorage(str(tmp_path / "memory.db"))
    hybrid.primary = mock_primary
    hybrid.secondary = AsyncMock()

    result = await hybrid.get_relationship_type_distribution(store="team")

    mock_primary.get_relationship_type_distribution.assert_awaited_once_with(store="team")
    assert result == {"fixes": 2}


@pytest.mark.asyncio
async def test_base_default_accepts_store_and_returns_empty(sqlite_storage):
    assert await MemoryStorage.get_relationship_type_distribution(sqlite_storage, store="team") == {}
