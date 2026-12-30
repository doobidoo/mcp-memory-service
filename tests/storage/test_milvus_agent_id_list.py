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

"""Milvus materializes agent authorship for exact list/count filtering (#2310)."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.milvus import MilvusMemoryStorage

_HASH = "a" * 64
_VECTOR = [0.1, 0.2, 0.3, 0.4]


def _make_storage(has_agent_id: bool = True) -> MilvusMemoryStorage:
    """A Milvus storage with network and embedding calls replaced."""
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage.uri = "./milvus.db"
    storage.collection_name = "unit_test_collection"
    storage.embedding_dimension = 4
    storage.embedding_model_name = "test-model"
    storage.embedding_model = MagicMock()
    storage._initialized = True
    storage.client = MagicMock()
    storage._has_content_lower = True
    storage._has_store = True
    storage._has_agent_id = has_agent_id
    storage._has_bm25 = False
    storage._has_access_collection = False
    storage._legacy_store_warned = False
    storage._write_lock = asyncio.Lock()
    storage.semantic_dedup_enabled = False
    storage._generate_embedding = MagicMock(return_value=list(_VECTOR))
    storage._detect_conflicts = AsyncMock(return_value=[])
    storage._delete_graph_edges = AsyncMock()
    storage._query_memories = AsyncMock(return_value=[])
    storage._drain_rows = AsyncMock(return_value=[])
    return storage


def _memory(
    *,
    agent_id: str | None = "agent-a",
    tags: list[str] | None = None,
) -> Memory:
    metadata = {} if agent_id is None else {"agent_id": agent_id}
    return Memory(
        content="body",
        content_hash=_HASH,
        tags=list(tags or ["test"]),
        memory_type="note",
        metadata=metadata,
        created_at=1766000000.0,
        updated_at=1766000001.0,
    )


def _row(
    *,
    agent_id: str | None = "agent-a",
    tags: str = ",test,",
) -> dict[str, Any]:
    metadata = "{}" if agent_id is None else f'{{"agent_id": "{agent_id}"}}'
    return {
        "id": _HASH,
        "vector": list(_VECTOR),
        "content": "body",
        "content_lower": "body",
        "store": "default",
        "agent_id": agent_id,
        "tags": tags,
        "memory_type": "note",
        "metadata": metadata,
        "created_at": 1766000000.0,
        "updated_at": 1766000001.0,
        "created_at_iso": "2025-12-17T00:00:00Z",
        "updated_at_iso": "2025-12-17T00:00:01Z",
    }


def _client(rows: list[dict[str, Any]]) -> AsyncMock:
    async def call(method: str, **kwargs):
        if method == "get":
            wanted = set(kwargs.get("ids") or [])
            return [row for row in rows if row["id"] in wanted]
        return None

    return AsyncMock(side_effect=call)


def _calls(mock: AsyncMock, method: str) -> list[dict[str, Any]]:
    return [call.kwargs for call in mock.call_args_list if call.args[0] == method]


def _describe(field_names: list[str]) -> dict[str, Any]:
    fields = [{"name": name} for name in field_names]
    fields.append({"name": "vector", "params": {"dim": 4}})
    return {"fields": fields}


# -- Schema and materialization ----------------------------------------------


def test_new_collection_gets_nullable_agent_id_field(monkeypatch):
    import mcp_memory_service.storage.milvus as milvus_module

    datatype = MagicMock()
    monkeypatch.setattr(milvus_module, "DataType", datatype, raising=False)
    monkeypatch.setattr(milvus_module, "_BM25_IMPORTS_AVAILABLE", False)
    storage = _make_storage(has_agent_id=False)
    storage.client.has_collection = MagicMock(return_value=False)
    schema = MagicMock()
    storage.client.create_schema = MagicMock(return_value=schema)

    storage._ensure_collection()

    fields = {
        call.kwargs["field_name"]: call.kwargs
        for call in schema.add_field.call_args_list
    }
    assert fields["agent_id"]["datatype"] is datatype.VARCHAR
    assert fields["agent_id"]["max_length"] == 65535
    assert fields["agent_id"]["nullable"] is True
    assert storage._has_agent_id is True


@pytest.mark.parametrize("has_field", [True, False])
def test_existing_collection_is_probed_for_agent_id(has_field):
    storage = _make_storage(has_agent_id=not has_field)
    names = ["id", "content", "content_lower", "store", "sparse_vector"]
    if has_field:
        names.append("agent_id")
    storage.client.describe_collection = MagicMock(return_value=_describe(names))

    storage._validate_existing_collection()

    assert storage._has_agent_id is has_field


def test_insert_materializes_metadata_agent_id_and_keeps_agent_tags():
    storage = _make_storage()
    memory = _memory(agent_id="metadata-agent", tags=["agent:tag-agent"])

    entity = storage._memory_to_entity(memory, list(_VECTOR))

    assert entity["agent_id"] == "metadata-agent"
    assert "agent:tag-agent" in entity["tags"]


def test_tag_only_insert_keeps_scalar_null_and_tag_visible():
    storage = _make_storage()
    memory = _memory(agent_id=None, tags=["agent:tag-only"])

    entity = storage._memory_to_entity(memory, list(_VECTOR))

    assert entity["agent_id"] is None
    assert "agent:tag-only" in entity["tags"]


def test_update_entity_rematerializes_from_merged_metadata():
    storage = _make_storage()
    existing = _memory(agent_id="old-agent")
    merged = (["agent:tag-agent"], "note", {"agent_id": "new-agent"})
    timestamps = (1766000000.0, None, 1766000002.0, "2025-12-17T00:00:02Z")

    entity = storage._build_update_entity(
        existing, merged, timestamps, list(_VECTOR), "default"
    )

    assert entity["agent_id"] == "new-agent"
    assert "agent:tag-agent" in entity["tags"]


# -- Full-row upserts preserve the materialized value ------------------------


@pytest.mark.asyncio
async def test_metadata_update_preserves_agent_id_scalar():
    storage = _make_storage()
    storage._call_client = _client([_row()])

    ok, message = await storage.update_memory_metadata(
        _HASH, {"metadata": {"note": "touched"}}
    )

    assert ok, message
    (upsert,) = _calls(storage._call_client, "upsert")
    assert upsert["data"][0]["agent_id"] == "agent-a"


@pytest.mark.asyncio
async def test_batch_update_preserves_each_agent_id_scalar():
    storage = _make_storage()
    other = "b" * 64
    other_row = {**_row(agent_id="agent-b"), "id": other}
    storage._call_client = _client([_row(), other_row])

    results = await storage.update_memories_batch([
        _memory(agent_id="agent-a"),
        Memory(
            content="body",
            content_hash=other,
            tags=["test"],
            memory_type="note",
            metadata={"agent_id": "agent-b"},
        ),
    ])

    assert results == [True, True]
    (upsert,) = _calls(storage._call_client, "upsert")
    assert {item["id"]: item["agent_id"] for item in upsert["data"]} == {
        _HASH: "agent-a",
        other: "agent-b",
    }


@pytest.mark.asyncio
async def test_supersede_update_preserves_agent_id_scalar():
    storage = _make_storage()
    storage._call_client = _client([_row()])

    marked = await storage.mark_superseded_batch([("c" * 64, _HASH)])

    assert marked == 1
    (upsert,) = _calls(storage._call_client, "upsert")
    assert upsert["data"][0]["agent_id"] == "agent-a"


@pytest.mark.asyncio
async def test_conflict_tag_cleanup_preserves_agent_id_scalar():
    storage = _make_storage()
    storage._call_client = _client([
        _row(tags=",conflict:unresolved,test,"),
    ])

    changed = await storage._upsert_without_conflict_tag(_HASH)

    assert changed is True
    (upsert,) = _calls(storage._call_client, "upsert")
    assert upsert["data"][0]["agent_id"] == "agent-a"


# -- List/count filters -------------------------------------------------------


@pytest.mark.asyncio
async def test_list_pushes_scalar_or_exact_tag_filter_before_pagination():
    storage = _make_storage()

    await storage.get_all_memories(
        limit=5,
        offset=10,
        agent_id='ki%_ro"\\',
    )

    call = storage._query_memories.await_args
    filter_expr = call.kwargs["filter_expr"]
    assert 'agent_id == "ki%_ro\\"\\\\"' in filter_expr
    assert "agent:ki\\\\%\\\\_ro" in filter_expr
    assert call.kwargs["limit"] == 5
    assert call.kwargs["offset"] == 10


@pytest.mark.asyncio
async def test_count_uses_the_same_scalar_or_exact_tag_filter():
    storage = _make_storage()

    assert await storage.count_all_memories(agent_id="agent-a") == 0

    filter_expr = storage._drain_rows.await_args.args[0]
    assert 'agent_id == "agent-a"' in filter_expr
    assert 'tags like "%,agent:agent-a,%"' in filter_expr


@pytest.mark.asyncio
async def test_list_and_count_reject_agent_filter_on_legacy_collection():
    storage = _make_storage(has_agent_id=False)

    with pytest.raises(NotImplementedError, match="recreate the collection"):
        await storage.get_all_memories(agent_id="agent-a")
    with pytest.raises(NotImplementedError, match="recreate the collection"):
        await storage.count_all_memories(agent_id="agent-a")

    storage._query_memories.assert_not_awaited()
    storage._drain_rows.assert_not_awaited()
