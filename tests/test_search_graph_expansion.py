"""memory_search expand_hops: typed graph neighbours returned with each hit (#2162).

Expansion is the one stage of memory_search that returns memories the search
did not select, so every test below that hides something asserts on the whole
response text: a hidden neighbour must not appear as a hash, an excerpt or an
edge.
"""
import os
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("MCP_MEMORY_STORAGE_BACKEND", "sqlite_vec")

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server.handlers.memory import handle_memory_search
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

GRAPH_PATCH = "mcp_memory_service.server.handlers.graph.get_graph_storage"


@pytest.fixture
async def env(tmp_path):
    db_path = str(tmp_path / "expand.db")
    storage = SqliteVecMemoryStorage(db_path)
    await storage.initialize()
    graph = GraphStorage(db_path)
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)
    with patch(GRAPH_PATCH, AsyncMock(return_value=graph)):
        yield storage, graph, server
    await graph.close()
    await storage.close()


async def _put(storage, content_hash, content, tags=(), store="default"):
    memory = Memory(content=content, content_hash=content_hash, tags=list(tags))
    ok, message = await storage.store(memory, skip_semantic_dedup=True, store=store)
    assert ok, message
    return content_hash


async def _link(graph, source, target, rel="related", similarity=0.8, metadata=None):
    assert await graph.store_association(
        source, target, similarity, ["test"], metadata=metadata, relationship_type=rel
    )


async def _search(server, **arguments):
    result = await handle_memory_search(server, arguments)
    return result[0].text


@pytest.mark.asyncio
async def test_neighbour_is_returned_with_type_and_direction(env):
    storage, graph, server = env
    await _put(storage, "hash_fix", "raise the busy timeout to fifteen seconds")
    await _put(storage, "hash_bug", "database is locked under concurrent writes")
    await _link(graph, "hash_fix", "hash_bug", rel="fixes")

    from_fix = await _search(server, content_hash="hash_fix", expand_hops=1)
    assert "Related (1):" in from_fix
    assert "fixes (outgoing) hash_bug" in from_fix
    assert "database is locked under concurrent writes" in from_fix

    from_bug = await _search(server, content_hash="hash_bug", expand_hops=1)
    assert "fixes (incoming) hash_fix" in from_bug


@pytest.mark.asyncio
async def test_second_hop_needs_expand_hops_two(env):
    storage, graph, server = env
    for name in ("a", "b", "c"):
        await _put(storage, f"hash_{name}", f"memory {name} body")
    await _link(graph, "hash_a", "hash_b", rel="causes")
    await _link(graph, "hash_b", "hash_c", rel="causes")

    one = await _search(server, content_hash="hash_a", expand_hops=1)
    assert "hash_b" in one and "hash_c" not in one

    two = await _search(server, content_hash="hash_a", expand_hops=2)
    assert "causes (outgoing) hash_c, hop 2 via hash_b" in two


@pytest.mark.asyncio
async def test_without_expand_hops_the_response_is_unchanged(env):
    storage, graph, server = env
    await _put(storage, "hash_a", "alpha body")
    await _put(storage, "hash_b", "beta body")
    await _link(graph, "hash_a", "hash_b")

    plain = await _search(server, content_hash="hash_a")
    assert await _search(server, content_hash="hash_a", expand_hops=0) == plain
    assert "Related" not in plain and "hash_b" not in plain


@pytest.mark.asyncio
async def test_neighbour_in_another_store_is_invisible_and_not_walked_through(env):
    storage, graph, server = env
    await _put(storage, "hash_a", "alpha body")
    await _put(storage, "hash_foreign", "foreign secret body", store="docs")
    await _put(storage, "hash_beyond", "beyond the foreign one")
    await _link(graph, "hash_a", "hash_foreign", rel="causes")
    await _link(graph, "hash_foreign", "hash_beyond", rel="causes")

    scoped = await _search(server, content_hash="hash_a", expand_hops=2)
    assert "hash_foreign" not in scoped and "foreign secret" not in scoped
    # Reachable only through the foreign memory, so it must not be linked either.
    assert "hash_beyond" not in scoped
    assert "Related" not in scoped

    everywhere = await _search(server, content_hash="hash_a", expand_hops=2, store="all")
    assert "hash_foreign" in everywhere and "hash_beyond" in everywhere


@pytest.mark.asyncio
async def test_agent_filter_applies_to_neighbours(env):
    storage, graph, server = env
    await _put(storage, "hash_hit", "quokkaword in the hit", tags=["agent:alice"])
    await _put(storage, "hash_mine", "own neighbour", tags=["agent:alice"])
    await _put(storage, "hash_theirs", "another agent wrote this", tags=["agent:bob"])
    await _link(graph, "hash_hit", "hash_mine")
    await _link(graph, "hash_hit", "hash_theirs")

    text = await _search(
        server, query="quokkaword", mode="exact", agent_id="alice", expand_hops=1
    )
    assert "hash_mine" in text
    assert "hash_theirs" not in text and "another agent" not in text


@pytest.mark.asyncio
async def test_superseded_neighbour_follows_include_superseded(env):
    storage, graph, server = env
    await _put(storage, "hash_hit", "wombatword in the hit")
    await _put(storage, "hash_old", "the old version")
    await _put(storage, "hash_new", "the new version")
    await _link(graph, "hash_hit", "hash_old")
    assert await storage.mark_superseded_batch([("hash_new", "hash_old")]) == 1

    hidden = await _search(server, query="wombatword", mode="exact", expand_hops=1)
    assert "hash_old" not in hidden

    shown = await _search(
        server, query="wombatword", mode="exact", expand_hops=1, include_superseded=True
    )
    assert "hash_old [superseded]" in shown


@pytest.mark.asyncio
async def test_as_of_leaves_out_edges_not_yet_valid(env):
    storage, graph, server = env
    await _put(storage, "hash_hit", "numbatword in the hit")
    await _put(storage, "hash_now", "linked without bounds")
    await _put(storage, "hash_later", "linked only from next month")
    await _link(graph, "hash_hit", "hash_now")
    await _link(
        graph, "hash_hit", "hash_later",
        metadata={"valid_from": time.time() + 30 * 86400},
    )
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

    text = await _search(
        server, query="numbatword", mode="exact", expand_hops=1, as_of=tomorrow
    )
    assert "hash_now" in text and "hash_later" not in text
    assert "hash_later" in await _search(
        server, query="numbatword", mode="exact", expand_hops=1
    )


@pytest.mark.asyncio
async def test_related_survives_max_response_chars_and_counts_against_it(env):
    storage, graph, server = env
    await _put(storage, "hash_a", "alpha body")
    await _put(storage, "hash_b", "beta body")
    await _link(graph, "hash_a", "hash_b")

    roomy = await _search(server, content_hash="hash_a", expand_hops=1, max_response_chars=5000)
    assert "related (both) hash_b" in roomy

    tight = await _search(server, content_hash="hash_a", expand_hops=1, max_response_chars=60)
    assert len(tight) <= 60 and "hash_b" not in tight


@pytest.mark.asyncio
async def test_cap_per_hit_and_entity_edges_are_skipped(env):
    storage, graph, server = env
    await _put(storage, "hash_hub", "hub body")
    for index in range(8):
        await _put(storage, f"hash_n{index}", f"neighbour {index}")
        await _link(graph, "hash_hub", f"hash_n{index}", similarity=0.1 * (index + 1))
    await _put(storage, "hash_auto", "auto linked through a shared entity")
    await _link(graph, "hash_hub", "hash_auto", rel="shares_entity", similarity=0.99)
    await graph.store_entity_link("hash_hub", "sqlite", "technology")

    text = await _search(server, content_hash="hash_hub", expand_hops=1)
    assert "Related (5):" in text
    # Strongest edges first: n7..n3 are kept, n2..n0 fall off the cap.
    assert "hash_n7" in text and "hash_n3" in text and "hash_n2" not in text
    assert "hash_auto" not in text and "has_entity" not in text


@pytest.mark.asyncio
async def test_neighbour_that_is_also_a_hit_is_marked_not_repeated(env):
    storage, graph, server = env
    await _put(storage, "hash_one", "bilbyword first unique-body-one")
    await _put(storage, "hash_two", "bilbyword second unique-body-two")
    await _link(graph, "hash_one", "hash_two", rel="follows")

    text = await _search(server, query="bilbyword", mode="exact", expand_hops=1)
    assert "hash_two [also in results]" in text
    assert text.count("unique-body-two") == 1 and text.count("unique-body-one") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [3, -1, "1", True, 1.5])
async def test_invalid_expand_hops_is_an_error(env, value):
    storage, graph, server = env
    await _put(storage, "hash_a", "alpha body")
    text = await _search(server, content_hash="hash_a", expand_hops=value)
    assert text == "Error: expand_hops must be 0, 1 or 2"


@pytest.mark.asyncio
async def test_backend_without_typed_edges_is_an_error_not_an_empty_list(env):
    storage, graph, server = env
    await _put(storage, "hash_a", "alpha body")
    with patch(GRAPH_PATCH, AsyncMock(return_value=None)):
        text = await _search(server, content_hash="hash_a", expand_hops=1)
    assert text.startswith("Error: expand_hops is not available on this storage backend")


@pytest.mark.asyncio
async def test_typed_edge_beats_stronger_generic_edges_for_the_cap(env):
    storage, graph, server = env
    await _put(storage, "hash_hub", "hub body")
    for index in range(5):
        await _put(storage, f"hash_n{index}", f"neighbour {index}")
        await _link(graph, "hash_hub", f"hash_n{index}", similarity=0.9)
    await _put(storage, "hash_fix", "the fix")
    await _link(graph, "hash_fix", "hash_hub", rel="fixes", similarity=0.2)

    text = await _search(server, content_hash="hash_hub", expand_hops=1)
    assert "Related (5):" in text
    assert "fixes (incoming) hash_fix" in text


@pytest.mark.asyncio
async def test_neighbour_waiting_for_its_embedding_is_left_out(env):
    """Search surfaces hide embedding_pending rows; get_by_hash does not."""
    storage, graph, server = env
    await _put(storage, "hash_a", "alpha body")
    await _put(storage, "hash_pending", "arrived by sync without an embedding")
    await _link(graph, "hash_a", "hash_pending", rel="causes")
    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = 'hash_pending'"
    )
    storage.conn.commit()

    text = await _search(server, content_hash="hash_a", expand_hops=1)
    assert "hash_pending" not in text and "Related" not in text



@pytest.mark.asyncio
async def test_full_first_hop_does_not_read_the_second_hop(env):
    storage, graph, server = env
    await _put(storage, "hash_hub", "hub body")
    for index in range(5):
        await _put(storage, f"hash_n{index}", f"neighbour {index}")
        await _link(graph, "hash_hub", f"hash_n{index}")
    reads = []
    original = graph.get_incident_edges

    async def counted(hashes, **kwargs):
        reads.append(list(hashes))
        return await original(hashes, **kwargs)

    with patch.object(graph, "get_incident_edges", counted):
        text = await _search(server, content_hash="hash_hub", expand_hops=2)
    assert "Related (5):" in text
    assert reads == [["hash_hub"]]


@pytest.mark.asyncio
async def test_under_max_response_chars_every_entry_keeps_its_excerpt(env):
    """Truncation may drop any hit, so no entry may lean on another one being shown."""
    storage, graph, server = env
    await _put(storage, "hash_one", "dingoword first unique-body-one")
    await _put(storage, "hash_two", "dingoword second unique-body-two")
    await _put(storage, "hash_shared", "shared neighbour unique-body-shared")
    await _link(graph, "hash_one", "hash_two", rel="follows")
    await _link(graph, "hash_one", "hash_shared", rel="causes")
    await _link(graph, "hash_two", "hash_shared", rel="causes")

    text = await _search(
        server, query="dingoword", mode="exact", expand_hops=1, max_response_chars=5000
    )
    assert "[also in results]" not in text
    assert "hash_two: dingoword second unique-body-two" in text
    assert text.count("hash_shared: shared neighbour unique-body-shared") == 2
