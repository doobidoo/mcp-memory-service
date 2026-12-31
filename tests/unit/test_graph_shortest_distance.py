"""Connected memories report each hash once, at the shortest hop distance."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from mcp_memory_service.server.handlers.graph import (
    _build_knowledge_map,
    handle_memory_graph,
)
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

A, B, E, F, G = "a", "b", "e", "f", "g"


@pytest.fixture
async def graph(temp_db_path):
    db_path = f"{temp_db_path}/test.db"
    storage = SqliteVecMemoryStorage(db_path)
    await storage.initialize()
    graph = GraphStorage(db_path)
    try:
        assert await graph.store_association(A, B, 0.9, ["semantic"])
        for source, target in ((A, E), (E, F), (F, B)):
            assert await graph.store_association(
                source, target, 0.8, ["semantic"],
                relationship_type="contradicts",
            )
        assert await graph.store_association(F, G, 0.7, ["semantic"])
        yield graph
    finally:
        await graph.close()
        await storage.close()


@pytest.mark.parametrize("direction", ["both", "outgoing", "incoming"])
async def test_find_connected_returns_shortest_distance_once(graph, direction):
    assert await graph.find_connected(A, max_hops=3, direction=direction) == [
        (B, 1),
        (E, 1),
        (F, 2),
        (G, 3),
    ]


async def test_relationship_filter_excludes_short_edge(graph):
    connected = await graph.find_connected(
        A, max_hops=3, relationship_type="contradicts"
    )
    assert connected == [(E, 1), (F, 2), (B, 3)]


async def test_memory_graph_connected_counts_distinct_memories(graph):
    with patch(
        "mcp_memory_service.server.handlers.graph.get_graph_storage",
        AsyncMock(return_value=graph),
    ):
        [content] = await handle_memory_graph(
            None, {"action": "connected", "hash": A, "max_hops": 3}
        )
    result = json.loads(content.text)
    assert result["success"] is True
    assert [item["hash"] for item in result["connected"]] == [B, E, F, G]
    assert result["count"] == 4


def _pool():
    return [
        {"hash": A, "content": "a", "relevance": 0.9},
        {"hash": B, "content": "b", "relevance": 0.8},
    ]


def _components(result):
    chunks = {chunk["hash"]: chunk for chunk in result[0]["top_chunks"]}
    return chunks[B]["score_components"]


async def test_composite_ranking_uses_shortest_distance(graph):
    assert await graph.store_association(
        A, "Topic", 1.0, ["semantic"], relationship_type="has_entity"
    )
    assert await graph.store_association(
        B, "Topic", 1.0, ["semantic"], relationship_type="has_entity"
    )
    entities = [{"entity_name": "Topic", "count": 2}]
    with_detour = await _build_knowledge_map(
        graph, entities, _pool(), 3, scoring="composite"
    )
    conn = await graph._get_connection()
    conn.execute("DELETE FROM memory_graph WHERE relationship_type = 'contradicts'")
    conn.commit()
    without_detour = await _build_knowledge_map(
        graph, entities, _pool(), 3, scoring="composite"
    )
    assert _components(with_detour)["proximity"] == 0.5
    assert _components(with_detour) == _components(without_detour)


async def test_transitive_closure_one_shortest_row_per_pair(graph):
    for source, target in [
        ("s", "a"), ("a", "t"), ("s", "b"), ("b", "c"), ("c", "t"),
        ("t", "u"), ("x", "y"), ("x", "z"), ("z", "y"),
    ]:
        assert await graph.store_association(
            source, target, 0.9, ["causal"], relationship_type="causes"
        )
    # x reaches y directly and over z, so the pair is not an inferred one.
    rows = await graph.transitive_closure("causes", max_hops=3)
    assert rows == [
        ("a", "u", 2),
        ("b", "t", 2),
        ("c", "u", 2),
        ("s", "c", 2),
        ("s", "t", 2),
        ("b", "u", 3),
        ("s", "u", 3),
    ]
    assert await graph.transitive_closure("causes", max_hops=2) == rows[:5]
