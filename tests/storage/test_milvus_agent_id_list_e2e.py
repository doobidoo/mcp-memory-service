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

"""Real Milvus Lite coverage for native agent-scoped listing (#2310)."""

import uuid

import numpy as np
import pytest
import pytest_asyncio

pytest.importorskip("pymilvus")
pytest.importorskip("milvus_lite")

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.milvus import MilvusMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

_DIM = 8


class _StubEncoder:
    def encode(self, texts, convert_to_numpy=True, **kwargs):
        values = []
        for text in texts:
            seed = abs(hash(text)) % (10 ** 6)
            values.append(np.random.default_rng(seed).random(_DIM, dtype=np.float32))
        return np.array(values)


@pytest.fixture(scope="module")
def milvus_db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("milvus_agent_id_list") / "milvus.db"


@pytest_asyncio.fixture
async def storage(milvus_db_path, monkeypatch):
    async def _stub_init_embedding(self):
        self.embedding_model = _StubEncoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    collection = f"mcp_agent_{uuid.uuid4().hex[:12]}"
    instance = MilvusMemoryStorage(
        uri=str(milvus_db_path),
        collection_name=collection,
        embedding_model="stub",
    )
    await instance.initialize()
    try:
        yield instance
    finally:
        if instance.client is not None:
            for name in (collection, f"{collection}_access"):
                if instance.client.has_collection(collection_name=name):
                    instance.client.drop_collection(collection_name=name)
        await instance.close()


async def _store(
    storage: MilvusMemoryStorage,
    content: str,
    *,
    agent_id: str | None = None,
    tags: list[str] | None = None,
) -> str:
    content_hash = generate_content_hash(content)
    metadata = {} if agent_id is None else {"agent_id": agent_id}
    ok, message = await storage.store(
        Memory(
            content=content,
            content_hash=content_hash,
            tags=list(tags or []),
            memory_type="note",
            metadata=metadata,
        ),
        skip_semantic_dedup=True,
    )
    assert ok, message
    return content_hash


@pytest.mark.asyncio
async def test_agent_id_field_filters_metadata_and_tags_before_paging(storage):
    first = await _store(storage, "first metadata author", agent_id="agent-a")
    second = await _store(storage, "second metadata author", agent_id="agent-a")
    tag_only = await _store(
        storage, "tag-only author", tags=["agent:tag-agent"]
    )
    conflict = await _store(
        storage,
        "metadata and tag authors",
        agent_id="metadata-agent",
        tags=["agent:tag-agent"],
    )
    other = await _store(storage, "different author", agent_id="agent-b")

    assert storage._has_agent_id is True
    described = storage.client.describe_collection(
        collection_name=storage.collection_name
    )
    fields = {field["name"]: field for field in described["fields"]}
    assert "agent_id" in fields

    all_agent_a = await storage.get_all_memories(agent_id="agent-a")
    assert {memory.content_hash for memory in all_agent_a} == {first, second}
    assert await storage.count_all_memories(agent_id="agent-a") == 2

    second_page = await storage.get_all_memories(
        agent_id="agent-a", limit=1, offset=1
    )
    assert len(second_page) == 1
    assert second_page[0].content_hash in {first, second}

    tagged = await storage.get_all_memories(agent_id="tag-agent")
    assert {memory.content_hash for memory in tagged} == {tag_only, conflict}
    assert await storage.count_all_memories(agent_id="tag-agent") == 2

    metadata_author = await storage.get_all_memories(agent_id="metadata-agent")
    assert [memory.content_hash for memory in metadata_author] == [conflict]

    assert await storage.get_all_memories(agent_id="missing") == []
    assert other not in {memory.content_hash for memory in all_agent_a}


@pytest.mark.asyncio
async def test_agent_id_search_filters_semantic_and_exact_paths(storage):
    metadata_author = await _store(
        storage, "alpha semantic author record", agent_id="agent-a"
    )
    tag_author = await _store(
        storage, "tag-only exact author record", tags=["agent:tag-agent"]
    )
    await _store(storage, "other semantic author record", agent_id="agent-b")

    semantic = await storage.search_memories(
        query="semantic author", agent_id="agent-a", limit=10
    )
    assert "error" not in semantic
    assert [memory["content_hash"] for memory in semantic["memories"]] == [
        metadata_author
    ]

    exact = await storage.search_memories(
        query="tag-only", mode="exact", agent_id="tag-agent", limit=10
    )
    assert "error" not in exact
    assert [memory["content_hash"] for memory in exact["memories"]] == [
        tag_author
    ]
