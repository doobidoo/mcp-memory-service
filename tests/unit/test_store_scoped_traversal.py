"""Graph traversal stays inside the claimed store (#1880).

``find_connected``, ``shortest_path`` and ``get_subgraph`` walked every edge, so a
walk that starts and ends in one store could run through another one.
``memory_explore`` and ``memory_detail`` use the distances for composite ranking,
which let memories a caller may not read move the ones it may.
"""

import copy
import sqlite3
from unittest.mock import AsyncMock

import pytest

from mcp_memory_service.server.handlers.graph import _build_knowledge_map, get_entity_detail
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.milvus_graph import MilvusGraphStorage

A1, A2, A3 = "a1" * 32, "a2" * 32, "a3" * 32
B1, B2 = "b1" * 32, "b2" * 32
GONE = "d1" * 32

# a1 -> a2 inside alpha takes one edge over a3; b1 and b2 offer other routes.
LINKS = [(A1, A3), (A3, A2), (A1, B1), (B1, A2), (B1, B2), (B2, A2), (A1, GONE)]
FOREIGN = {B1, B2, GONE}


@pytest.fixture
async def graph(tmp_path):
    path = tmp_path / "graph.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE memories (content_hash TEXT PRIMARY KEY, store TEXT NOT NULL, deleted_at REAL);
        CREATE TABLE memory_graph (
            source_hash TEXT NOT NULL, target_hash TEXT NOT NULL, similarity REAL NOT NULL,
            connection_types TEXT NOT NULL, metadata TEXT, created_at REAL NOT NULL,
            relationship_type TEXT NOT NULL DEFAULT 'related',
            PRIMARY KEY (source_hash, target_hash));
        """
    )
    conn.executemany(
        "INSERT INTO memories VALUES (?, ?, ?)",
        [(A1, "alpha", None), (A2, "alpha", None), (A3, "alpha", None),
         (B1, "beta", None), (B2, "beta", None), (GONE, "alpha", 1.0)],
    )
    edges = [(s, t, "related") for a, b in LINKS for s, t in ((a, b), (b, a))]
    edges += [(A1, "Topic", "has_entity"), (A2, "Topic", "has_entity")]
    conn.executemany("INSERT INTO memory_graph VALUES (?, ?, 0.8, '[]', '{}', 1.0, ?)", edges)
    conn.commit()
    conn.close()
    storage = GraphStorage(str(path))
    yield storage
    await storage.close()


async def _drop_foreign_edges(graph):
    conn = await graph._get_connection()
    for foreign in FOREIGN:
        conn.execute("DELETE FROM memory_graph WHERE ? IN (source_hash, target_hash)", (foreign,))
    conn.commit()


@pytest.mark.parametrize("direction", ["both", "outgoing", "incoming"])
async def test_find_connected_stays_in_the_store(graph, direction):
    scoped = await graph.find_connected(A1, max_hops=3, direction=direction, store="alpha")
    assert {A2, A3} <= {h for h, _ in scoped}
    assert not FOREIGN & {h for h, _ in scoped}

    everything = await graph.find_connected(A1, max_hops=3, direction=direction)
    assert FOREIGN <= {h for h, _ in everything}
    assert await graph.find_connected(A1, max_hops=3, direction=direction, store="all") == everything


async def test_find_connected_combines_the_store_with_the_other_filters(graph):
    scoped = await graph.find_connected(
        A1, max_hops=1, relationship_type="related", as_of=5.0, store="alpha"
    )
    assert scoped == [(A3, 1)]


async def test_a_start_in_another_store_reaches_nothing(graph):
    assert await graph.find_connected(B1, max_hops=3, store="alpha") == []
    assert await graph.shortest_path(B1, A2, store="alpha") is None


async def test_shortest_path_does_not_run_through_another_store(graph):
    assert await graph.shortest_path(A1, A2, store="alpha") == [A1, A3, A2]
    assert await graph.shortest_path(
        A1, A2, relationship_types=["related"], store="alpha"
    ) == [A1, A3, A2]
    conn = await graph._get_connection()
    conn.execute("DELETE FROM memory_graph WHERE ? IN (source_hash, target_hash)", (A3,))
    conn.commit()
    assert await graph.shortest_path(A1, A2) == [A1, B1, A2]
    assert await graph.shortest_path(A1, A2, store="alpha") is None


async def test_subgraph_holds_only_the_store(graph):
    scoped = await graph.get_subgraph(A1, radius=2, store="alpha")
    assert set(scoped["nodes"]) == {A1, A2, A3, "Topic"}
    assert not FOREIGN & {end for e in scoped["edges"] for end in (e["source"], e["target"])}
    assert FOREIGN <= set((await graph.get_subgraph(A1, radius=2))["nodes"])


async def _detail(graph):
    class Row:
        content, quality_score = "text", 0.5

    storage = AsyncMock()
    storage.get_by_hash.return_value = Row()
    detail = await get_entity_detail(
        storage, graph, entity_id="topic", entity_name="Topic", store="alpha",
        scoring="composite", include_related=False,
    )
    return detail["chunks"]


async def _explore(graph):
    pool = [{"hash": h, "content": "text", "relevance": 0.5} for h in (A1, A2)]
    return await _build_knowledge_map(
        graph, [{"entity_name": "Topic", "count": 2}], copy.deepcopy(pool), 3,
        scoring="composite", store="alpha",
    )


@pytest.mark.parametrize("read", [_detail, _explore])
async def test_ranking_ignores_paths_through_another_store(graph, read):
    # The same call has to score the same with and without the foreign edges.
    # a3 is taken out so that the only longer routes are the foreign ones.
    conn = await graph._get_connection()
    conn.execute("DELETE FROM memory_graph WHERE ? IN (source_hash, target_hash)", (A3,))
    conn.commit()
    with_foreign = await read(graph)
    await _drop_foreign_edges(graph)
    assert with_foreign == await read(graph)


def _milvus(has_store=True):
    graph = MilvusGraphStorage.__new__(MilvusGraphStorage)
    graph._has_store = has_store
    graph._store_scope_warned = False
    graph._ensure_ready = lambda: True
    graph._drain_edges = AsyncMock(return_value=[])
    return graph


MILVUS_CALLS = [
    lambda g, s: g.find_connected(A1, store=s),
    lambda g, s: g.find_connected(A1, direction="outgoing", store=s),
    lambda g, s: g.find_connected(A1, direction="incoming", store=s),
    lambda g, s: g.shortest_path(A1, A2, store=s),
    lambda g, s: g.get_subgraph(A1, store=s),
]


@pytest.mark.parametrize("call", MILVUS_CALLS)
async def test_milvus_puts_the_store_in_every_edge_query(call):
    graph = _milvus()
    await call(graph, "alpha")
    expressions = [c.args[0] for c in graph._drain_edges.call_args_list]
    assert expressions and all('store == "alpha"' in e for e in expressions)

    graph = _milvus()
    await call(graph, None)
    assert not any("store ==" in c.args[0] for c in graph._drain_edges.call_args_list)


@pytest.mark.parametrize("call", MILVUS_CALLS)
async def test_milvus_refuses_a_named_store_it_cannot_confine(call):
    graph = _milvus(has_store=False)
    assert await call(graph, "alpha") in ([], None, {"nodes": [], "edges": []})
    graph._drain_edges.assert_not_called()
