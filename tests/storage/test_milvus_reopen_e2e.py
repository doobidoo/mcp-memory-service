"""Memories and associations survive a restart, on a REAL Milvus Lite file (#2598).

A collection that already exists is not in memory when a client opens the file
again. Milvus Lite refuses every read of it until ``load_collection()``.

Run: pytest tests/storage/test_milvus_reopen_e2e.py -v
"""

import numpy as np
import pytest

pytest.importorskip("pymilvus")
pytest.importorskip("milvus_lite")

from milvus_lite.server_manager import server_manager_instance  # noqa: E402

from mcp_memory_service.models.memory import Memory  # noqa: E402
from mcp_memory_service.storage.milvus import MilvusMemoryStorage  # noqa: E402
from mcp_memory_service.storage.milvus_graph import MilvusGraphStorage  # noqa: E402
from mcp_memory_service.utils.hashing import generate_content_hash  # noqa: E402

_DIM = 8
_TEXTS = [
    "The deploy script restarts the web server.",
    "Backups run every night at two.",
]


class _StubEncoder:
    def encode(self, texts, convert_to_numpy=True, **kwargs):
        return np.array([np.full(_DIM, 0.5, dtype=np.float32) for _ in texts])


@pytest.fixture
def restart(tmp_path, monkeypatch):
    """Stop the Milvus Lite server, as a process exit does, and reopen its file."""

    async def _stub_init_embedding(self):
        self.embedding_model = _StubEncoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    uri = str(tmp_path / "milvus.db")

    async def _open():
        server_manager_instance.release_server(uri)
        storage = MilvusMemoryStorage(uri=uri, embedding_model="stub")
        graph = MilvusGraphStorage(uri=uri)
        await storage.initialize()
        await graph.initialize()
        return storage, graph

    yield _open
    server_manager_instance.release_server(uri)


async def _what_is_found(storage, graph, content_hash):
    results = await storage.retrieve("deploy script", 5)
    tagged = await storage.search_by_tag(["ops"])
    return {
        "search": sorted(result.memory.content for result in results),
        "tag": sorted(memory.content for memory in tagged),
        "all": sorted(memory.content for memory in await storage.get_all_memories()),
        "hash": (await storage.get_by_hash(content_hash)).content,
        "total": (await storage.get_stats())["total_memories"],
        "connected": [found for found, _ in await graph.find_connected(content_hash)],
    }


@pytest.mark.asyncio
async def test_memories_and_associations_are_found_after_a_restart(restart):
    storage, graph = await restart()
    hashes = [generate_content_hash(text) for text in _TEXTS]
    for text, content_hash in zip(_TEXTS, hashes):
        memory = Memory(content=text, content_hash=content_hash, tags=["ops"])
        stored, message = await storage.store(memory, skip_semantic_dedup=True)
        assert stored, message
    assert await graph.store_association(hashes[0], hashes[1], 0.9, ["semantic"])
    before = await _what_is_found(storage, graph, hashes[0])
    accessed = await storage.get_access_patterns()
    assert set(accessed) == set(hashes)
    await graph.close()
    await storage.close()

    storage, graph = await restart()
    # Read first: a search records a new access and would hide a lost one.
    assert await storage.get_access_patterns() == accessed
    after = await _what_is_found(storage, graph, hashes[0])
    await graph.close()
    await storage.close()

    everything = sorted(_TEXTS)
    assert after == before == {
        "search": everything, "tag": everything, "all": everything,
        "hash": _TEXTS[0], "total": 2, "connected": [hashes[1]],
    }
