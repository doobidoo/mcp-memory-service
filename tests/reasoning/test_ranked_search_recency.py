"""Ranked retrieval must score the recency signal before recording this access."""

import asyncio
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mcp_memory_service.models import memory as memory_module
from mcp_memory_service.models.memory import Memory, MemoryQueryResult
from mcp_memory_service.reasoning import ranked_search
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.cloudflare import CloudflareStorage
from mcp_memory_service.storage import milvus as milvus_module
from mcp_memory_service.storage.milvus import MilvusMemoryStorage
from mcp_memory_service.tools.routing import resolve_handler
from mcp_memory_service.utils.hashing import generate_content_hash


DAY = 86400
QUERY = "deploy restarts web server"
OLD = "Old deployment notes for the web server"
NEW = "New deployment notes for the web server"


@pytest.fixture
def clock(monkeypatch):
    now = [time.time()]
    frozen = SimpleNamespace(time=lambda: now[0])
    monkeypatch.setattr(memory_module, "time", frozen)
    monkeypatch.setattr(ranked_search, "time", frozen)
    return now


@pytest.fixture
async def sqlite_storage(temp_db_path, monkeypatch):
    storage = SqliteVecMemoryStorage(str(Path(temp_db_path) / "recency.db"))
    await storage.initialize()
    # Keep real sqlite-vec indexing/retrieval, with fixed comparable embeddings.
    # The old match has slightly higher semantic similarity than the new match.
    dimension = storage.embedding_dimension

    def embedding(text):
        angle = 0.1 if text == NEW else 0
        return [math.cos(angle), math.sin(angle), *([0.0] * (dimension - 2))]

    monkeypatch.setattr(storage, "_generate_embedding", embedding)
    try:
        yield storage
    finally:
        await storage.close()


async def seed_sqlite(storage, now, prior_access_days):
    for text, age in ((OLD, 300), (NEW, 0)):
        metadata = {"quality_score": 0.5, "access_count": 2}
        if text == OLD and prior_access_days is not None:
            metadata["last_accessed_at"] = now - prior_access_days * DAY
        memory = Memory(
            content=text,
            content_hash=generate_content_hash(text),
            metadata=metadata,
            created_at=now - age * DAY,
        )
        ok, message = await storage.store(memory, skip_semantic_dedup=True)
        assert ok, message


def assert_persisted_access(storage, now, count):
    rows = storage.conn.execute(
        "SELECT metadata, last_accessed FROM memories"
    ).fetchall()
    assert len(rows) == 2
    for metadata_json, last_accessed in rows:
        metadata = json.loads(metadata_json)
        assert metadata["access_count"] == count
        assert metadata["last_accessed_at"] == now
        assert last_accessed == int(now)
        assert metadata["access_queries"][-1] == {"query": QUERY, "timestamp": now}
        assert "recency_reference_at" not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_access_days", [None, 90])
async def test_sqlite_ranked_decay_uses_pre_access_timestamp(
    sqlite_storage, monkeypatch, clock, prior_access_days
):
    monkeypatch.setenv("MEMORY_DECAY_WINDOW_DAYS", "30")
    await seed_sqlite(sqlite_storage, clock[0], prior_access_days)

    result = await sqlite_storage.search_memories(
        query=QUERY, mode="ranked", include_debug=True
    )
    assert "error" not in result, result
    assert result["total"] == 2
    new, old = result["memories"]
    assert new["debug_info"]["time_decay_score"] == 1.0
    age = 300 if prior_access_days is None else prior_access_days
    by_content = {row["content"]: row for row in result["memories"]}
    assert by_content[OLD]["debug_info"]["time_decay_score"] == round(
        math.exp(-age / 30), 4
    )
    assert new["content"] == NEW
    assert old["content"] == OLD
    assert (
        old["debug_info"]["original_semantic_score"]
        > new["debug_info"]["original_semantic_score"]
    )
    assert_persisted_access(sqlite_storage, clock[0], 3)

    # A later retrieval must use the access from the first query, not creation.
    clock[0] += 15 * DAY
    second = await sqlite_storage.search_memories(
        query=QUERY, mode="ranked", include_debug=True
    )
    assert "error" not in second, second
    assert second["total"] == 2
    assert all(
        row["debug_info"]["time_decay_score"] == round(math.exp(-0.5), 4)
        for row in second["memories"]
    )
    assert second["memories"][0]["content"] == OLD
    assert_persisted_access(sqlite_storage, clock[0], 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("decay_window", [None, "0"])
async def test_sqlite_ranked_disabled_decay_unchanged(
    sqlite_storage, monkeypatch, clock, decay_window
):
    if decay_window is None:
        monkeypatch.delenv("MEMORY_DECAY_WINDOW_DAYS", raising=False)
    else:
        monkeypatch.setenv("MEMORY_DECAY_WINDOW_DAYS", decay_window)
    await seed_sqlite(sqlite_storage, clock[0], None)
    result = await sqlite_storage.search_memories(
        query=QUERY, mode="ranked", include_debug=True
    )
    assert "error" not in result, result
    assert [row["content"] for row in result["memories"]] == [OLD, NEW]
    assert all(
        row["debug_info"]["time_decay_score"] == 1.0
        for row in result["memories"]
    )
    assert_persisted_access(sqlite_storage, clock[0], 3)


@pytest.mark.asyncio
async def test_cloudflare_ranked_recency_retains_access_tracking(monkeypatch, clock):
    """Exercise real retrieval and ranking with only cloud I/O stubbed."""
    monkeypatch.setenv("MEMORY_DECAY_WINDOW_DAYS", "30")
    storage = CloudflareStorage(
        api_token="test-token", account_id="test-account",
        vectorize_index="test-index", d1_database_id="test-db", r2_bucket="test",
    )
    matches = []
    rows = {}
    for i, text in enumerate((OLD, NEW)):
        matches.append({"id": text, "score": 0.9 - i * 0.01})
        rows[text] = {
            "id": i, "content_hash": text, "content": text,
            "created_at": clock[0] - (300 * DAY if text == OLD else 0),
            "metadata_json": json.dumps({"quality_score": 0.5}),
            "search_hidden": False, "tag_match": True,
        }
    response = Mock()
    response.json.return_value = {"success": True, "result": {"matches": matches}}
    monkeypatch.setattr(storage, "_retry_request", AsyncMock(return_value=response))
    monkeypatch.setattr(storage, "_generate_embedding", AsyncMock(return_value=[1.0]))
    monkeypatch.setattr(storage, "_load_rows_by_vector_id", AsyncMock(return_value=rows))
    monkeypatch.setattr(storage, "_load_memory_tags", AsyncMock(return_value=[]))
    persist = AsyncMock()
    monkeypatch.setattr(storage, "_persist_access_metadata", persist)

    result = await storage.search_memories(query=QUERY, mode="ranked")
    assert "error" not in result, result
    assert [row["content"] for row in result["memories"]] == [NEW, OLD]
    assert result["memories"][1]["debug_info"]["time_decay_score"] == 0.0
    assert persist.await_count == 2
    for call in persist.await_args_list:
        stored = call.args[0]
        assert stored.access_count == 1
        assert stored.last_accessed_at == clock[0]


@pytest.mark.asyncio
async def test_milvus_ranked_hit_conversion_preserves_recency(monkeypatch, clock):
    """Exercise real Milvus hit conversion and ranked rerank without a server."""
    monkeypatch.setenv("MEMORY_DECAY_WINDOW_DAYS", "30")
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage._has_access_collection = False
    storage._has_bm25 = False
    monkeypatch.setattr(storage, "_embed_query", lambda query: [1.0])
    monkeypatch.setattr(storage, "_retrieve_fetch_limit", lambda limit, _: limit)
    hits = [
        {
            "id": text, "content": text, "distance": 0.9 - i * 0.01,
            "created_at": clock[0] - (300 * DAY if text == OLD else 0),
            "metadata": json.dumps({"quality_score": 0.5}),
        }
        for i, text in enumerate((OLD, NEW))
    ]
    monkeypatch.setattr(storage, "_run_search", AsyncMock(return_value=hits))

    results, count, error = await storage._search_semantic(
        query=QUERY, mode="ranked", limit=2, combined_filter="",
        quality_boost=0.0, ranking_weights=None,
    )
    assert error is None
    assert count == 2
    assert [result.memory.content for result in results] == [NEW, OLD]
    assert results[1].debug_info["time_decay_score"] == 0.0
    assert all(result.memory.access_count == 1 for result in results)
    assert all(result.memory.last_accessed_at == clock[0] for result in results)


def test_recency_snapshot_does_not_change_result_contract(clock):
    memory = Memory(content=OLD, content_hash=generate_content_hash(OLD))
    previous = MemoryQueryResult(memory, 0.8, {}, "replacement", clock[0])
    captured = MemoryQueryResult(
        memory, 0.8, {}, "replacement", clock[0],
        recency_reference_at=clock[0] - DAY,
    )
    assert captured == previous
    assert repr(captured) == repr(previous)
    assert captured.to_dict() == previous.to_dict()
    assert captured.similarity_score == 0.8
    assert set(captured.to_dict()) == {
        "memory", "relevance_score", "similarity_score", "debug_info",
    }
    assert "recency_reference_at" not in captured.to_dict()["memory"]


@pytest.mark.asyncio
async def test_memory_search_handler_uses_ranked_recency(
    sqlite_storage, monkeypatch, clock
):
    monkeypatch.setenv("MEMORY_DECAY_WINDOW_DAYS", "30")
    await seed_sqlite(sqlite_storage, clock[0], None)
    server = SimpleNamespace(
        _ensure_storage_initialized=AsyncMock(return_value=sqlite_storage),
        memory_service=MemoryService(sqlite_storage),
    )
    response = await resolve_handler("memory_search")(
        server, {"query": QUERY, "mode": "ranked", "include_debug": True}
    )
    text = response[0].text
    assert NEW in text and OLD in text, text
    assert text.index(NEW) < text.index(OLD), text
    assert_persisted_access(sqlite_storage, clock[0], 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("side_access_days,metadata_access_days", [(1, 100), (100, 1)])
async def test_milvus_ranked_reads_persisted_access_and_touches_returned_hits(
    monkeypatch, clock, side_access_days, metadata_access_days
):
    """Only Milvus RPC transport is faked; the side records are persisted by it."""
    monkeypatch.setenv("MEMORY_DECAY_WINDOW_DAYS", "30")
    monkeypatch.setattr(milvus_module, "time", SimpleNamespace(time=lambda: clock[0]))
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage.collection_name = "ranked_fixture"
    storage._access_collection = "ranked_fixture_access"
    storage._has_access_collection = True
    storage._has_bm25 = False
    storage._initialized = True
    storage._write_lock = asyncio.Lock()
    storage._is_lite = False
    storage.client = Mock()
    monkeypatch.setattr(storage, "_embed_query", lambda query: [1.0])
    now = int(clock[0])
    clock[0] = now
    excluded = "Superseded candidate"
    hits = [
        {
            "id": excluded, "content": excluded, "distance": 1.0,
            "created_at": now,
            "metadata": json.dumps({"superseded_by": "replacement"}),
        },
        {
            "id": OLD, "content": OLD, "distance": 0.9,
            "created_at": now - 300 * DAY,
            "metadata": json.dumps({
                "quality_score": 0.5,
                "last_accessed_at": now - metadata_access_days * DAY,
            }),
        },
        {
            "id": NEW, "content": NEW, "distance": 0.89,
            "created_at": now - 30 * DAY,
            "metadata": json.dumps({"quality_score": 0.5}),
        },
    ]
    storage.client.search.return_value = [hits]
    access_records = {"unrelated": now}

    def upsert(*, collection_name, data):
        assert collection_name == storage._access_collection
        access_records.update({row["id"]: row["last_accessed"] for row in data})

    def query_iterator(*, collection_name, filter, output_fields, batch_size):
        assert collection_name == storage._access_collection
        assert output_fields == ["id", "last_accessed"]
        assert filter.startswith("id in "), "access lookup must be candidate scoped"
        ids = json.loads(filter.removeprefix("id in "))
        assert set(ids) <= {OLD, NEW, excluded}
        rows = [
            {"id": item, "last_accessed": access_records[item]}
            for item in ids if item in access_records
        ]
        iterator = Mock()
        iterator.next.side_effect = [rows, []]
        return iterator

    storage.client.upsert.side_effect = upsert
    storage.client.query_iterator.side_effect = query_iterator

    # Seed the same persisted collection used by ordinary semantic retrieval.
    clock[0] = now - side_access_days * DAY
    await storage._touch_access([OLD])
    clock[0] = now
    persisted = await storage.get_access_patterns([OLD])
    assert persisted[OLD].timestamp() == access_records[OLD]
    storage.client.query_iterator.reset_mock()
    storage.client.upsert.reset_mock()

    first = await storage.search_memories(
        query=QUERY, mode="ranked", limit=1, include_debug=True
    )
    assert "error" not in first, first
    assert [row["content"] for row in first["memories"]] == [OLD]
    assert first["memories"][0]["debug_info"]["time_decay_score"] == round(
        math.exp(-1 / 30), 4
    )
    assert storage.client.query_iterator.call_count == 1
    candidate_filter = storage.client.query_iterator.call_args.kwargs["filter"]
    assert set(json.loads(candidate_filter.removeprefix("id in "))) == {
        OLD, NEW, excluded,
    }
    assert storage.client.upsert.call_count == 1
    assert access_records == {"unrelated": now, OLD: now}

    clock[0] += 15 * DAY
    second = await storage.search_memories(
        query=QUERY, mode="ranked", limit=1, include_debug=True
    )
    assert "error" not in second, second
    assert [row["content"] for row in second["memories"]] == [OLD]
    assert second["memories"][0]["debug_info"]["time_decay_score"] == round(
        math.exp(-0.5), 4
    )
    assert access_records == {"unrelated": now, OLD: clock[0]}

    # With decay disabled, neither its ranking nor an extra lookup is needed.
    monkeypatch.delenv("MEMORY_DECAY_WINDOW_DAYS")
    storage.client.query_iterator.reset_mock()
    storage.client.upsert.reset_mock()
    clock[0] += DAY
    disabled = await storage.search_memories(query=QUERY, mode="ranked", limit=1)
    assert "error" not in disabled, disabled
    assert [row["content"] for row in disabled["memories"]] == [OLD]
    assert disabled["memories"][0]["debug_info"]["time_decay_score"] == 1.0
    storage.client.query_iterator.assert_not_called()
    assert storage.client.upsert.call_count == 1
    assert access_records == {"unrelated": now, OLD: clock[0]}
