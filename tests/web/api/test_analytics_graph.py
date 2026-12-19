# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Tests for Knowledge Graph Dashboard API endpoints (v9.2.0).

Tests the graph analytics endpoints in /api/analytics/:
- /api/analytics/relationship-types
- /api/analytics/graph-visualization
"""

import pytest
import pytest_asyncio
import tempfile
import os
from fastapi.testclient import TestClient

from mcp_memory_service.web.dependencies import set_storage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.utils.hashing import generate_content_hash


# Test Fixtures

@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_graph.db")
        yield db_path


@pytest_asyncio.fixture
async def initialized_storage(temp_db, monkeypatch):
    """Create and initialize a real SQLite storage backend with graph data."""
    # Disable semantic deduplication for tests to avoid "Test memory 0", "Test memory 1" being flagged as duplicates
    monkeypatch.setenv('MCP_SEMANTIC_DEDUP_ENABLED', 'false')

    storage = SqliteVecMemoryStorage(temp_db)
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.fixture
def test_app(initialized_storage, monkeypatch):
    """Create a FastAPI test application with initialized storage."""
    # Disable authentication for tests. The env vars are set on the off-chance
    # something reads them at request time, but auth is actually bypassed via
    # `app.dependency_overrides` below — so we deliberately do NOT
    # `importlib.reload` the middleware module here.
    #
    # Reloading rebinds `get_current_user` / `require_*_access` to fresh
    # function objects, while the FastAPI route graph still holds references
    # to the *original* objects captured at app-import time. Subsequent tests
    # (e.g. `test_harvest_api::test_harvest_requires_auth`) then register
    # overrides keyed by the post-reload objects, miss the route-captured
    # originals, and fall through to the live middleware — which honours the
    # CI-wide `MCP_ALLOW_ANONYMOUS_ACCESS=true` and silently returns 200
    # instead of the expected 401. See PR #844 / issue #843 follow-up.
    monkeypatch.setenv('MCP_API_KEY', '')
    monkeypatch.setenv('MCP_OAUTH_ENABLED', 'false')
    monkeypatch.setenv('MCP_ALLOW_ANONYMOUS_ACCESS', 'true')

    # Import here to avoid circular dependencies
    from mcp_memory_service.web.app import app
    from mcp_memory_service.web.oauth.middleware import (
        get_current_user, require_write_access, require_read_access,
        AuthenticationResult
    )

    # Set storage for the app
    set_storage(initialized_storage)

    # Mock authentication for test isolation
    async def mock_get_current_user():
        return AuthenticationResult(
            authenticated=True,
            client_id="test_client",
            scope="read write admin",
            auth_method="test"
        )

    app.dependency_overrides[get_current_user] = mock_get_current_user
    app.dependency_overrides[require_write_access] = mock_get_current_user
    app.dependency_overrides[require_read_access] = mock_get_current_user

    client = TestClient(app)
    yield client

    # Cleanup
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def storage_with_graph_data(initialized_storage):
    """Populate storage with memories and typed relationships."""
    # Create test memories
    memories = []
    for i in range(10):
        content = f"Test memory {i}"
        memory = Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["test"],
            memory_type=["note", "observation", "decision"][i % 3]
        )
        success, message = await initialized_storage.store(memory)
        assert success, f"Failed to store memory: {message}"
        memories.append(memory.content_hash)

    # Create typed relationships using all 6 types
    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()

    # Symmetric relationships (bidirectional)
    await graph.store_association(
        memories[0], memories[1], 0.8, ["semantic"], relationship_type="related"
    )
    await graph.store_association(
        memories[2], memories[3], 0.7, ["semantic"], relationship_type="contradicts"
    )

    # Asymmetric relationships (directed)
    await graph.store_association(
        memories[4], memories[5], 0.9, ["causal"], relationship_type="causes"
    )
    await graph.store_association(
        memories[6], memories[7], 0.85, ["resolution"], relationship_type="fixes"
    )
    await graph.store_association(
        memories[8], memories[9], 0.75, ["semantic"], relationship_type="supports"
    )
    await graph.store_association(
        memories[0], memories[9], 0.65, ["temporal"], relationship_type="follows"
    )

    # Add some untyped relationships (NULL relationship_type)
    initialized_storage.conn.execute("""
        INSERT INTO memory_graph (source_hash, target_hash, similarity, connection_types, created_at, relationship_type)
        VALUES (?, ?, 0.6, 'semantic', ?, NULL)
    """, (memories[1], memories[2], 1698765432.0))
    initialized_storage.conn.commit()

    yield initialized_storage


# Tests for /api/analytics/relationship-types

@pytest.mark.asyncio
async def test_relationship_type_distribution_empty_database(test_app):
    """Test relationship type distribution with empty database returns empty dict."""
    response = test_app.get("/api/analytics/relationship-types")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert len(data) == 0


@pytest.mark.asyncio
async def test_relationship_type_distribution_with_all_six_types(test_app, storage_with_graph_data, monkeypatch):
    """Test distribution with all 6 relationship types (v9.0.0+)."""
    # Re-setup app with populated storage
    set_storage(storage_with_graph_data)

    response = test_app.get("/api/analytics/relationship-types")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)

    # Should have 7 types: 6 typed + 1 untyped
    assert "related" in data
    assert "contradicts" in data
    assert "causes" in data
    assert "fixes" in data
    assert "supports" in data
    assert "follows" in data
    assert "untyped" in data

    # Verify counts (symmetric relationships create 2 edges each)
    assert data["related"] == 2  # Bidirectional
    assert data["contradicts"] == 2  # Bidirectional
    assert data["causes"] == 1  # Directed
    assert data["fixes"] == 1  # Directed
    assert data["supports"] == 1  # Directed
    assert data["follows"] == 1  # Directed
    assert data["untyped"] == 1

    all_stores = test_app.get(
        "/api/analytics/relationship-types", params={"store": "all"}
    )
    assert all_stores.status_code == 200
    assert all_stores.json() == data


@pytest.mark.asyncio
async def test_relationship_type_distribution_only_symmetric(test_app, initialized_storage, monkeypatch):
    """Test distribution with only symmetric relationship types."""
    # Create memories and symmetric relationships
    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()

    content1 = "Memory 1"
    memory1 = Memory(
        content=content1,
        content_hash=generate_content_hash(content1),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory1)
    assert success, f"Failed to store memory: {message}"
    mem1 = memory1.content_hash

    content2 = "Memory 2"
    memory2 = Memory(
        content=content2,
        content_hash=generate_content_hash(content2),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory2)
    assert success, f"Failed to store memory: {message}"
    mem2 = memory2.content_hash

    content3 = "Memory 3"
    memory3 = Memory(
        content=content3,
        content_hash=generate_content_hash(content3),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory3)
    assert success, f"Failed to store memory: {message}"
    mem3 = memory3.content_hash

    # Only symmetric types
    await graph.store_association(mem1, mem2, 0.8, ["semantic"], relationship_type="related")
    await graph.store_association(mem2, mem3, 0.7, ["semantic"], relationship_type="contradicts")

    set_storage(initialized_storage)

    response = test_app.get("/api/analytics/relationship-types")

    assert response.status_code == 200
    data = response.json()

    # Symmetric relationships create bidirectional edges
    assert data["related"] == 2
    assert data["contradicts"] == 2
    assert len(data) == 2


@pytest.mark.asyncio
async def test_relationship_type_distribution_only_asymmetric(test_app, initialized_storage, monkeypatch):
    """Test distribution with only asymmetric relationship types."""
    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()

    content1 = "Decision A"
    memory1 = Memory(
        content=content1,
        content_hash=generate_content_hash(content1),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory1)
    assert success, f"Failed to store memory: {message}"
    mem1 = memory1.content_hash

    content2 = "Error B"
    memory2 = Memory(
        content=content2,
        content_hash=generate_content_hash(content2),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory2)
    assert success, f"Failed to store memory: {message}"
    mem2 = memory2.content_hash

    content3 = "Fix C"
    memory3 = Memory(
        content=content3,
        content_hash=generate_content_hash(content3),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory3)
    assert success, f"Failed to store memory: {message}"
    mem3 = memory3.content_hash

    # Only asymmetric types
    await graph.store_association(mem1, mem2, 0.9, ["causal"], relationship_type="causes")
    await graph.store_association(mem3, mem2, 0.85, ["resolution"], relationship_type="fixes")

    set_storage(initialized_storage)

    response = test_app.get("/api/analytics/relationship-types")

    assert response.status_code == 200
    data = response.json()

    # Asymmetric relationships create single directed edges
    assert data["causes"] == 1
    assert data["fixes"] == 1
    assert len(data) == 2


@pytest.mark.asyncio
async def test_relationship_type_distribution_with_untyped_null(test_app, initialized_storage, monkeypatch):
    """Test that NULL relationship_type is returned as 'untyped'."""
    # Create memories
    content1 = "Memory 1"
    memory1 = Memory(
        content=content1,
        content_hash=generate_content_hash(content1),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory1)
    assert success, f"Failed to store memory: {message}"
    mem1 = memory1.content_hash

    content2 = "Memory 2"
    memory2 = Memory(
        content=content2,
        content_hash=generate_content_hash(content2),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory2)
    assert success, f"Failed to store memory: {message}"
    mem2 = memory2.content_hash

    # Insert untyped relationship directly
    initialized_storage.conn.execute("""
        INSERT INTO memory_graph (source_hash, target_hash, similarity, connection_types, created_at, relationship_type)
        VALUES (?, ?, 0.5, 'semantic', ?, NULL)
    """, (mem1, mem2, 1698765432.0))
    initialized_storage.conn.commit()

    set_storage(initialized_storage)

    response = test_app.get("/api/analytics/relationship-types")

    assert response.status_code == 200
    data = response.json()

    assert "untyped" in data
    assert data["untyped"] == 1


@pytest.mark.asyncio
async def test_relationship_type_distribution_all_excludes_deleted_targets(
    test_app, initialized_storage
):
    """The federated view must not count orphan edges to soft-deleted memories."""
    source = Memory(
        content="Relationship source",
        content_hash=generate_content_hash("Relationship source"),
        tags=["test"],
    )
    target = Memory(
        content="Deleted relationship target",
        content_hash=generate_content_hash("Deleted relationship target"),
        tags=["test"],
    )
    source_ok, source_message = await initialized_storage.store(source)
    target_ok, target_message = await initialized_storage.store(target)
    assert source_ok, source_message
    assert target_ok, target_message

    graph = GraphStorage(initialized_storage.db_path)
    await graph.store_association(
        source.content_hash,
        target.content_hash,
        0.8,
        ["semantic"],
        relationship_type="related",
    )
    await initialized_storage.delete(target.content_hash)
    # Simulate a legacy/race orphan edge after the target became a tombstone.
    await graph.store_association(
        source.content_hash,
        target.content_hash,
        0.8,
        ["semantic"],
        relationship_type="related",
    )

    set_storage(initialized_storage)
    response = test_app.get(
        "/api/analytics/relationship-types", params={"store": "all"}
    )

    assert response.status_code == 200
    assert response.json() == {}


@pytest.mark.asyncio
async def test_relationship_type_distribution_response_format(test_app, storage_with_graph_data, monkeypatch):
    """Test response format matches expected schema (Dict[str, int])."""
    set_storage(storage_with_graph_data)

    response = test_app.get("/api/analytics/relationship-types")

    assert response.status_code == 200
    data = response.json()

    # Validate response structure
    assert isinstance(data, dict)
    for rel_type, count in data.items():
        assert isinstance(rel_type, str)
        assert isinstance(count, int)
        assert count > 0


# Tests for /api/analytics/graph-visualization

@pytest.mark.asyncio
async def test_graph_visualization_empty_database(test_app):
    """Test graph visualization with empty database returns empty nodes/edges."""
    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    data = response.json()

    assert "nodes" in data
    assert "edges" in data
    assert "meta" in data
    assert len(data["nodes"]) == 0
    assert len(data["edges"]) == 0


@pytest.mark.asyncio
async def test_graph_visualization_basic_structure(test_app, storage_with_graph_data, monkeypatch):
    """Test basic graph visualization structure with populated data."""
    set_storage(storage_with_graph_data)

    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    data = response.json()

    # Validate structure
    assert "nodes" in data
    assert "edges" in data
    assert "meta" in data

    assert isinstance(data["nodes"], list)
    assert isinstance(data["edges"], list)
    assert isinstance(data["meta"], dict)

    # Should have nodes (memories with connections)
    assert len(data["nodes"]) > 0
    assert len(data["edges"]) > 0


@pytest.mark.asyncio
async def test_graph_visualization_node_format(test_app, storage_with_graph_data, monkeypatch):
    """Test that nodes have correct format for D3.js visualization."""
    set_storage(storage_with_graph_data)

    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    data = response.json()

    for node in data["nodes"]:
        # Required fields for D3.js
        assert "id" in node
        assert "type" in node
        assert "content" in node
        assert "connections" in node
        assert "created_at" in node
        assert "tags" in node

        # Validate types
        assert isinstance(node["id"], str)
        assert isinstance(node["type"], str)
        assert isinstance(node["content"], str)
        assert isinstance(node["connections"], int)
        assert isinstance(node["tags"], list)

        # Content should be truncated to 100 chars
        assert len(node["content"]) <= 100


@pytest.mark.asyncio
async def test_graph_visualization_edge_format(test_app, storage_with_graph_data, monkeypatch):
    """Test that edges have correct format with relationship types."""
    set_storage(storage_with_graph_data)

    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    data = response.json()

    for edge in data["edges"]:
        # Required fields for D3.js force-directed graph
        assert "source" in edge
        assert "target" in edge
        assert "relationship_type" in edge
        assert "similarity" in edge
        assert "connection_types" in edge

        # Validate types
        assert isinstance(edge["source"], str)
        assert isinstance(edge["target"], str)
        assert isinstance(edge["relationship_type"], str)
        assert isinstance(edge["similarity"], (int, float))
        assert isinstance(edge["connection_types"], str)

        # Relationship type should be one of the 6 types or "related" default
        assert edge["relationship_type"] in [
            "causes", "fixes", "contradicts", "supports", "follows", "related"
        ]


@pytest.mark.asyncio
async def test_graph_visualization_limit_parameter(test_app, initialized_storage, monkeypatch):
    """Test that limit parameter restricts number of nodes returned."""
    # Create many memories with connections
    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()

    memories = []
    for i in range(20):
        content = f"Memory {i}"
        memory = Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["test"]
        )
        success, message = await initialized_storage.store(memory)
        assert success, f"Failed to store memory: {message}"
        memories.append(memory.content_hash)

    # Connect all to first memory (hub topology)
    for i in range(1, 20):
        await graph.store_association(
            memories[0], memories[i], 0.7, ["semantic"], relationship_type="related"
        )

    set_storage(initialized_storage)

    # Test with limit=5
    response = test_app.get("/api/analytics/graph-visualization?limit=5")

    assert response.status_code == 200
    data = response.json()

    assert len(data["nodes"]) <= 5
    assert data["meta"]["limit"] == 5


@pytest.mark.asyncio
async def test_graph_visualization_min_connections_filter(test_app, initialized_storage, monkeypatch):
    """Test that min_connections parameter filters low-connectivity nodes."""
    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()

    # Create hub with many connections
    hub_content = "Hub memory"
    hub_memory = Memory(
        content=hub_content,
        content_hash=generate_content_hash(hub_content),
        tags=["test"]
    )
    success, message = await initialized_storage.store(hub_memory)
    assert success, f"Failed to store hub memory: {message}"
    hub = hub_memory.content_hash

    spokes = []
    for i in range(5):
        spoke_content = f"Spoke {i}"
        spoke_memory = Memory(
            content=spoke_content,
            content_hash=generate_content_hash(spoke_content),
            tags=["test"]
        )
        success, message = await initialized_storage.store(spoke_memory)
        assert success, f"Failed to store spoke memory: {message}"
        spoke = spoke_memory.content_hash
        spokes.append(spoke)
        await graph.store_association(hub, spoke, 0.7, ["semantic"], relationship_type="related")

    # Create isolated pair (only 1 connection each)
    isolated1_content = "Isolated 1"
    isolated1_memory = Memory(
        content=isolated1_content,
        content_hash=generate_content_hash(isolated1_content),
        tags=["test"]
    )
    success, message = await initialized_storage.store(isolated1_memory)
    assert success, f"Failed to store isolated1 memory: {message}"
    isolated1 = isolated1_memory.content_hash

    isolated2_content = "Isolated 2"
    isolated2_memory = Memory(
        content=isolated2_content,
        content_hash=generate_content_hash(isolated2_content),
        tags=["test"]
    )
    success, message = await initialized_storage.store(isolated2_memory)
    assert success, f"Failed to store isolated2 memory: {message}"
    isolated2 = isolated2_memory.content_hash

    await graph.store_association(isolated1, isolated2, 0.6, ["semantic"], relationship_type="related")

    set_storage(initialized_storage)

    # Filter to only nodes with 3+ connections
    response = test_app.get("/api/analytics/graph-visualization?min_connections=3")

    assert response.status_code == 200
    data = response.json()

    # Only hub should qualify (has 5 connections)
    assert len(data["nodes"]) == 1
    assert data["nodes"][0]["connections"] >= 3
    assert data["meta"]["min_connections"] == 3


@pytest.mark.asyncio
async def test_graph_visualization_meta_information(test_app, storage_with_graph_data, monkeypatch):
    """Test that meta field contains expected metadata."""
    set_storage(storage_with_graph_data)

    response = test_app.get("/api/analytics/graph-visualization?limit=50&min_connections=1")

    assert response.status_code == 200
    data = response.json()

    meta = data["meta"]
    assert "total_nodes" in meta
    assert "total_edges" in meta
    assert "min_connections" in meta
    assert "limit" in meta

    assert meta["total_nodes"] == len(data["nodes"])
    assert meta["total_edges"] == len(data["edges"])
    assert meta["min_connections"] == 1
    assert meta["limit"] == 50


@pytest.mark.asyncio
async def test_graph_visualization_node_colors_by_type(test_app, initialized_storage, monkeypatch):
    """Test that nodes include memory type for color coding."""
    # Create memories with different types
    content1 = "Note memory"
    memory1 = Memory(
        content=content1,
        content_hash=generate_content_hash(content1),
        tags=["test"],
        memory_type="note"
    )
    success, message = await initialized_storage.store(memory1)
    assert success, f"Failed to store memory: {message}"
    mem1 = memory1.content_hash

    content2 = "Decision memory"
    memory2 = Memory(
        content=content2,
        content_hash=generate_content_hash(content2),
        tags=["test"],
        memory_type="decision"
    )
    success, message = await initialized_storage.store(memory2)
    assert success, f"Failed to store memory: {message}"
    mem2 = memory2.content_hash

    content3 = "Observation memory"
    memory3 = Memory(
        content=content3,
        content_hash=generate_content_hash(content3),
        tags=["test"],
        memory_type="observation"
    )
    success, message = await initialized_storage.store(memory3)
    assert success, f"Failed to store memory: {message}"
    mem3 = memory3.content_hash

    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()

    # Connect them
    await graph.store_association(mem1, mem2, 0.8, ["semantic"], relationship_type="related")
    await graph.store_association(mem2, mem3, 0.7, ["semantic"], relationship_type="related")

    set_storage(initialized_storage)

    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    data = response.json()

    # Verify memory types are preserved for color coding
    types = [node["type"] for node in data["nodes"]]
    assert "note" in types
    assert "decision" in types
    assert "observation" in types


@pytest.mark.asyncio
async def test_graph_visualization_parameter_validation(test_app):
    """Test parameter validation for graph visualization endpoint."""
    # Test invalid limit (< 1)
    response = test_app.get("/api/analytics/graph-visualization?limit=0")
    assert response.status_code == 422  # Validation error

    # Test valid large limit (3D renderer lifted the old 500 cap to 10000)
    response = test_app.get("/api/analytics/graph-visualization?limit=1000")
    assert response.status_code == 200

    # Test invalid limit (> 10000)
    response = test_app.get("/api/analytics/graph-visualization?limit=10001")
    assert response.status_code == 422

    # Test invalid min_connections (< 1)
    response = test_app.get("/api/analytics/graph-visualization?min_connections=0")
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_graph_visualization_handles_deleted_memories(test_app, initialized_storage, monkeypatch):
    """Test that graph visualization excludes soft-deleted memories."""
    # Create memories
    content1 = "Active memory"
    memory1 = Memory(
        content=content1,
        content_hash=generate_content_hash(content1),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory1)
    assert success, f"Failed to store memory: {message}"
    mem1 = memory1.content_hash

    content2 = "Deleted memory"
    memory2 = Memory(
        content=content2,
        content_hash=generate_content_hash(content2),
        tags=["test"]
    )
    success, message = await initialized_storage.store(memory2)
    assert success, f"Failed to store memory: {message}"
    mem2 = memory2.content_hash

    graph = GraphStorage(initialized_storage.db_path)
    await graph._get_connection()
    await graph.store_association(mem1, mem2, 0.8, ["semantic"], relationship_type="related")

    # Soft delete mem2
    await initialized_storage.delete(mem2)
    # Simulate a legacy/race orphan edge: the target tombstone remains, but the
    # graph row does. A scoped graph must not count a deleted target.
    await graph.store_association(mem1, mem2, 0.8, ["semantic"], relationship_type="related")

    set_storage(initialized_storage)

    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    data = response.json()

    # Deleted memory should not appear in nodes
    node_ids = [node["id"] for node in data["nodes"]]
    assert mem2 not in node_ids
    assert mem1 not in node_ids, (
        "an edge to a soft-deleted target must not keep its source in the graph"
    )


@pytest.mark.asyncio
async def test_graph_visualization_store_scope_excludes_cross_store_edges(
    test_app, initialized_storage
):
    """A scoped graph must not count edges whose target lives in another store."""
    home = Memory(
        content="Home graph source",
        content_hash=generate_content_hash("Home graph source"),
        tags=["test"],
    )
    work = Memory(
        content="Work graph target",
        content_hash=generate_content_hash("Work graph target"),
        tags=["test"],
    )
    home_ok, home_message = await initialized_storage.store(home, store="home")
    work_ok, work_message = await initialized_storage.store(work, store="work")
    assert home_ok, home_message
    assert work_ok, work_message

    graph = GraphStorage(initialized_storage.db_path)
    await graph.store_association(
        home.content_hash,
        work.content_hash,
        0.8,
        ["semantic"],
        relationship_type="related",
    )

    set_storage(initialized_storage)
    response = test_app.get(
        "/api/analytics/graph-visualization", params={"store": "home"}
    )

    assert response.status_code == 200
    assert response.json()["nodes"] == []


@pytest.mark.asyncio
async def test_graph_visualization_meta_counts_connected_of_total(test_app, storage_with_graph_data):
    """meta says how much of the store is connected, whatever the limit.

    All ten fixture memories sit on an edge. Three of them only as the target
    of a directed one, and those count too.
    """
    isolated = Memory(content="isolated", content_hash=generate_content_hash("isolated"), tags=["test"])
    assert (await storage_with_graph_data.store(isolated))[0]

    meta = test_app.get("/api/analytics/graph-visualization?limit=2").json()["meta"]

    assert meta["total_nodes"] == 2
    assert meta["connected_memories"] == 10
    assert meta["total_memories"] == 11


@pytest.mark.asyncio
async def test_graph_visualization_skips_the_total_without_a_connected_count(
    test_app, storage_with_graph_data, monkeypatch
):
    """A backend that cannot count connected memories is not asked for the total either."""
    async def no_count(store=None):
        return None

    async def must_not_run(**kwargs):
        raise AssertionError("count_all_memories called although the total is not shown")

    monkeypatch.setattr(storage_with_graph_data, "count_connected_memories", no_count)
    monkeypatch.setattr(storage_with_graph_data, "count_all_memories", must_not_run)

    response = test_app.get("/api/analytics/graph-visualization")

    assert response.status_code == 200
    assert response.json()["meta"]["connected_memories"] is None
    assert response.json()["meta"]["total_memories"] is None
