"""Tests for cascading search fallback (issue #873)."""
import time
from datetime import date, timedelta

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from mcp import types

from mcp_memory_service.server.handlers.memory import handle_memory_search


@pytest.fixture
def mock_server():
    """Create a mock server with storage."""
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock()
    return server


@pytest.fixture
def mock_storage(mock_server):
    """Create mock storage with configurable search results."""
    storage = AsyncMock()
    mock_server._ensure_storage_initialized.return_value = storage
    return storage


@pytest.mark.asyncio
async def test_fallback_disabled_by_default(mock_server, mock_storage):
    """When fallback=False (default), no fallback is attempted."""
    mock_storage.search_memories.return_value = {
        "memories": [],
        "total": 0,
        "query": "socrates session",
        "mode": "semantic",
    }

    result = await handle_memory_search(mock_server, {
        "query": "socrates session",
    })

    # Only one call to search_memories (no fallback)
    assert mock_storage.search_memories.call_count == 1
    assert "No memories found" in result[0].text


@pytest.mark.asyncio
async def test_fallback_triggers_on_sparse_results(mock_server, mock_storage):
    """When fallback=True and results are sparse, BM25 and tag fallback are tried."""
    # First call (semantic): returns 1 low-score result
    semantic_result = {
        "memories": [
            {"content": "partial match", "content_hash": "aaa", "similarity_score": 0.2,
             "tags": [], "created_at_iso": "2026-01-01T00:00:00Z"}
        ],
        "total": 1,
        "query": "socrates session",
        "mode": "semantic",
    }
    # Second call (exact fallback): returns 1 new result
    exact_result = {
        "memories": [
            {"content": "session on socrates machine", "content_hash": "bbb",
             "tags": ["session", "socrates"], "created_at_iso": "2026-01-02T00:00:00Z"}
        ],
        "total": 1,
        "query": "socrates session",
        "mode": "exact",
    }
    # Third call (tag fallback): returns 1 more
    tag_result = {
        "memories": [
            {"content": "socrates hardware info", "content_hash": "ccc",
             "tags": ["socrates", "hardware"], "created_at_iso": "2026-01-03T00:00:00Z"}
        ],
        "total": 1,
        "mode": "semantic",
    }

    mock_storage.search_memories.side_effect = [semantic_result, exact_result, tag_result]

    result = await handle_memory_search(mock_server, {
        "query": "socrates session",
        "fallback": True,
    })

    # Three calls: semantic + exact + tag
    assert mock_storage.search_memories.call_count == 3
    assert "fallback: exact+tag" in result[0].text
    assert "3 memories" in result[0].text


@pytest.mark.asyncio
async def test_fallback_not_triggered_when_results_sufficient(mock_server, mock_storage):
    """When semantic returns enough high-score results, no fallback."""
    mock_storage.search_memories.return_value = {
        "memories": [
            {"content": f"result {i}", "content_hash": f"hash{i}", "similarity_score": 0.8,
             "tags": [], "created_at_iso": "2026-01-01T00:00:00Z"}
            for i in range(5)
        ],
        "total": 5,
        "query": "python patterns",
        "mode": "semantic",
    }

    result = await handle_memory_search(mock_server, {
        "query": "python patterns",
        "fallback": True,
    })

    # Only one call — no fallback needed
    assert mock_storage.search_memories.call_count == 1
    assert "fallback" not in result[0].text


@pytest.mark.asyncio
async def test_fallback_deduplicates_results(mock_server, mock_storage):
    """Fallback doesn't return duplicate memories."""
    shared_memory = {
        "content": "found in both", "content_hash": "same_hash",
        "similarity_score": 0.3, "tags": ["test"],
        "created_at_iso": "2026-01-01T00:00:00Z"
    }

    mock_storage.search_memories.side_effect = [
        {"memories": [shared_memory], "total": 1, "query": "test", "mode": "semantic"},
        {"memories": [shared_memory], "total": 1, "query": "test", "mode": "exact"},
        {"memories": [], "total": 0, "mode": "semantic"},
    ]

    result = await handle_memory_search(mock_server, {
        "query": "test query",
        "fallback": True,
    })

    # Should only have 1 result (deduplicated)
    assert "1 memories" in result[0].text


@pytest.mark.asyncio
async def test_fallback_marks_match_method(mock_server, mock_storage):
    """Each result is tagged with its match_method."""
    mock_storage.search_memories.side_effect = [
        {"memories": [
            {"content": "semantic hit", "content_hash": "s1", "similarity_score": 0.3,
             "tags": [], "created_at_iso": "2026-01-01T00:00:00Z"}
        ], "total": 1, "query": "test", "mode": "semantic"},
        {"memories": [
            {"content": "exact hit", "content_hash": "e1",
             "tags": [], "created_at_iso": "2026-01-02T00:00:00Z"}
        ], "total": 1, "query": "test", "mode": "exact"},
        {"memories": [], "total": 0, "mode": "semantic"},
    ]

    result = await handle_memory_search(mock_server, {
        "query": "test query",
        "fallback": True,
    })

    text = result[0].text
    assert "via semantic" in text
    assert "via exact_fallback" in text


@pytest.mark.asyncio
async def test_fallback_only_for_semantic_hybrid_modes(mock_server, mock_storage):
    """Fallback is not triggered for exact mode searches."""
    mock_storage.search_memories.return_value = {
        "memories": [],
        "total": 0,
        "query": "test",
        "mode": "exact",
    }

    result = await handle_memory_search(mock_server, {
        "query": "test",
        "mode": "exact",
        "fallback": True,
    })

    # Only one call — fallback doesn't apply to exact mode
    assert mock_storage.search_memories.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("requested, expected", [("projectA", "projectA"), ("all", None)])
async def test_fallback_searches_the_requested_store(mock_server, mock_storage, requested, expected):
    """Both fallbacks preserve the partition and version bounds."""
    mock_storage.search_memories.return_value = {"memories": [], "total": 0}

    await handle_memory_search(mock_server, {
        "query": "socrates session", "fallback": True, "store": requested,
        "include_superseded": True, "as_of": "2026-01-01",
    })

    calls = mock_storage.search_memories.call_args_list
    assert len(calls) == 3  # semantic, exact fallback, tag fallback
    assert [c.kwargs["store"] for c in calls] == [expected] * 3
    assert [c.kwargs["include_superseded"] for c in calls] == [True] * 3
    assert [c.kwargs["as_of"] for c in calls] == ["2026-01-01"] * 3


@pytest_asyncio.fixture
async def real_storage(temp_db_path):
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(f"{temp_db_path}/fallback.db")
    await storage.initialize()
    yield storage
    await storage.close()


async def store_memory(storage, content, tags, agent, created_at):
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.utils.hashing import generate_content_hash

    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=tags,
        metadata={"agent_id": agent},
        created_at=created_at,
    )
    success, message = await storage.store(memory)
    assert success, message
    return memory.content_hash


@pytest.mark.asyncio
@pytest.mark.parametrize("filters", [
    {"tags": ["production"]},
    {"agent_id": "bob"},
    {"time_expr": "today"},
    {"after": date.today().isoformat()},
])
async def test_fallback_respects_search_filters(real_storage, mock_server, filters):
    from mcp_memory_service.tools.routing import resolve_handler

    mock_server._ensure_storage_initialized.return_value = real_storage
    now = time.time()
    await store_memory(
        real_storage, "Deploy rollback", ["archived"], "andy", now - 7 * 86400,
    )
    await store_memory(
        real_storage, "Roll back in case of outage", ["deploy"], "andy", now - 6 * 86400,
    )

    search = resolve_handler("memory_search")
    for fallback in (False, True):
        result = await search(mock_server, {
            "query": "Deploy rollback", "limit": 5, "fallback": fallback, **filters,
        })
        assert "No memories found" in result[0].text, result[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("tag_match", ["any", "all"])
async def test_filtered_fallback_fills_limit(real_storage, tag_match):
    from mcp_memory_service.server.handlers.memory import (
        _collect_cascading_fallback_memories,
    )
    now = time.time()
    # Newer decoys must not consume the exact or tag candidate limit.
    for index in range(2):
        await store_memory(
            real_storage, f"Deploy rollback decoy {index}", ["deploy"],
            "bob", now - 2 * 86400 - index,
        )
    for content, agent, age in [
        ("Deploy rollback wrong author", "andy", 2),
        ("Deploy rollback too recent", "bob", 0),
        ("Deploy rollback old", "bob", 9),
        ("Unrelated production note", "bob", 3),
    ]:
        tags = ["production", "urgent"]
        if content.startswith("Deploy"):
            tags.append("deploy")
        await store_memory(real_storage, content, tags, agent, now - age * 86400)

    exact_tags = ["production", "deploy"]
    tag_tags = ["urgent", "rollback"]
    if tag_match == "all":
        exact_tags.append("urgent")
        tag_tags.append("production")
        await store_memory(
            real_storage, "Partial tag group", ["deploy", "production"],
            "bob", now - 3 * 86400,
        )
    exact_hash = await store_memory(
        real_storage, "Deploy rollback valid", exact_tags, "bob", now - 4 * 86400,
    )
    tag_hash = await store_memory(
        real_storage, "Outage instructions", tag_tags, "bob", now - 5 * 86400,
    )

    # Exercise the real fallback storage paths after a sparse semantic search.
    result = await _collect_cascading_fallback_memories(
        real_storage,
        {
            "tags": ["production", "urgent"],
            "tag_match": tag_match,
            "agent_id": "bob",
            "after": (date.today() - timedelta(days=7)).isoformat(),
            "before": (date.today() - timedelta(days=1)).isoformat(),
        },
        "Deploy rollback", [], 2, store="default",
    )
    assert [(row["content_hash"], row["match_method"]) for row in result] == [
        (exact_hash, "exact_fallback"), (tag_hash, "tag_fallback"),
    ]


@pytest.mark.asyncio
async def test_milvus_fallback_preserves_native_tag_matching(tmp_path, monkeypatch):
    pytest.importorskip("pymilvus")
    pytest.importorskip("milvus_lite")
    import numpy as np

    from mcp_memory_service.server.handlers.memory import (
        _collect_cascading_fallback_memories,
    )
    from mcp_memory_service.storage.milvus import MilvusMemoryStorage

    async def init_embedding(storage):
        storage.embedding_dimension = 4
        storage.embedding_model = MagicMock()
        storage.embedding_model.encode.side_effect = lambda texts, **kwargs: np.tile(
            [1.0, 0.0, 0.0, 0.0], (len(texts), 1)
        )

    monkeypatch.setattr(MilvusMemoryStorage, "_initialize_embedding_model", init_embedding)
    storage = MilvusMemoryStorage(
        uri=str(tmp_path / "fallback.db"), embedding_model="stub",
    )
    await storage.initialize()
    storage.semantic_dedup_enabled = False
    try:
        now = time.time()
        await store_memory(storage, "wrong case", ["Deploy", "production", "urgent"], "bob", now)
        await store_memory(storage, "wrong group", ["deploy", "production"], "bob", now - 1)
        expected = await store_memory(
            storage, "outage instructions", ["rollback", "production", "urgent"], "bob", now - 2,
        )
        result = await _collect_cascading_fallback_memories(
            storage, {"tags": ["production", "urgent"], "tag_match": "all"},
            "Deploy rollback", [], 1, store="default",
        )
        assert [(row["content_hash"], row["match_method"]) for row in result] == [
            (expected, "tag_fallback"),
        ]
    finally:
        await storage.close()
