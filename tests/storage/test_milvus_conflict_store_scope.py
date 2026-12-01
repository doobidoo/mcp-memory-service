"""Milvus conflict detection stays inside one store (#2168).

Before the fix, ``_detect_conflicts`` searched every store. A cross-store pair
was tagged ``conflict:unresolved`` on both sides, but the ``contradicts`` edge
was refused (#2119), so ``get_conflicts`` never listed the pair and the tags
could not be cleared.

Runs against a real Milvus Lite file. Only the embedding is stubbed: texts that
share a ``topic|`` prefix get near-identical vectors (cosine > 0.95), so the
conflict threshold is crossed deterministically. Semantic dedup is off, as its
0.85 threshold would otherwise reject the second memory before conflict
detection runs.

Run: pytest tests/storage/test_milvus_conflict_store_scope.py -v
"""

import hashlib
import uuid

import numpy as np
import pytest
import pytest_asyncio

pymilvus = pytest.importorskip("pymilvus")
milvus_lite = pytest.importorskip("milvus_lite")

from mcp_memory_service.models.memory import Memory  # noqa: E402
from mcp_memory_service.storage.milvus import MilvusMemoryStorage  # noqa: E402
from mcp_memory_service.utils.hashing import generate_content_hash  # noqa: E402

_DIM = 16
_TAG = "conflict:unresolved"

# Same topic, different facts: similar vectors, divergent text.
_A = "dns|DNS is served by Route53 with weighted records"
_B = "dns|Name resolution runs on self hosted CoreDNS pods"


def _seed(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


class _TopicEncoder:
    """Same ``topic|`` prefix -> same base vector plus 1% noise."""

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        out = []
        for text in texts:
            topic = text.split("|", 1)[0]
            base = np.random.default_rng(_seed(topic)).random(_DIM)
            noise = np.random.default_rng(_seed(text)).random(_DIM) * 0.01
            out.append((base + noise).astype(np.float32))
        return np.array(out)


@pytest.fixture(scope="module")
def milvus_db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("milvus_conflict_store_scope") / "milvus.db"


@pytest_asyncio.fixture
async def storage(milvus_db_path, monkeypatch):
    async def _stub_init_embedding(self):
        self.embedding_model = _TopicEncoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    instance = MilvusMemoryStorage(
        uri=str(milvus_db_path),
        collection_name=f"mcp_conflict_scope_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await instance.initialize()
    instance.semantic_dedup_enabled = False
    try:
        yield instance
    finally:
        await instance.close()


async def _store(storage, content: str, store: str = "default"):
    content_hash = generate_content_hash(content)
    ok, msg = await storage.store(
        Memory(content=content, content_hash=content_hash, tags=["t"], memory_type="note"),
        store=store,
    )
    assert ok, msg
    return content_hash, msg


async def _is_tagged(storage, content_hash: str) -> bool:
    # Raw read: get_by_hash on a store-aware collection confines to "default".
    rows = await storage._call_client(
        "get",
        collection_name=storage.collection_name,
        ids=[content_hash],
        output_fields=["tags"],
    )
    assert rows, f"memory {content_hash[:8]} is missing"
    return _TAG in (rows[0].get("tags") or "")


@pytest.mark.asyncio
async def test_no_conflict_across_stores(storage):
    a, _ = await _store(storage, _A, store="alpha")
    b, msg = await _store(storage, _B, store="beta")

    assert "conflict" not in msg.lower()
    assert not await _is_tagged(storage, a)
    assert not await _is_tagged(storage, b)
    assert await storage.get_conflicts() == []


@pytest.mark.asyncio
async def test_conflict_inside_one_store_is_still_recorded(storage):
    a, _ = await _store(storage, _A, store="alpha")
    b, msg = await _store(storage, _B, store="alpha")

    assert "1 conflict(s) detected" in msg
    assert await _is_tagged(storage, a)
    assert await _is_tagged(storage, b)
    pairs = await storage.get_conflicts()
    assert len(pairs) == 1
    assert {pairs[0]["hash_a"], pairs[0]["hash_b"]} == {a, b}


@pytest.mark.asyncio
async def test_refused_edge_tags_neither_memory(storage, monkeypatch):
    """Backstop: an edge the graph refuses must not leave tags behind."""
    a, _ = await _store(storage, _A, store="alpha")
    graph = await storage._get_graph_storage()

    async def _refuse(*args, **kwargs):
        return False

    monkeypatch.setattr(graph, "store_association", _refuse)
    b, _ = await _store(storage, _B, store="alpha")

    assert not await _is_tagged(storage, a)
    assert not await _is_tagged(storage, b)
    assert await storage.get_conflicts() == []


@pytest.mark.asyncio
async def test_legacy_collection_skips_detection_for_a_named_store(storage):
    """A collection without the store field cannot confine, so a named store
    skips detection instead of searching every store, as the other confined
    reads refuse it (#1958). An unscoped call still searches."""
    await _store(storage, _A)
    storage._has_store = False

    probe = "dns|DNS records are managed by an in-house PowerDNS service"
    vector = storage.embedding_model.encode([probe])[0].tolist()

    called = []
    original = storage._call_client

    async def _spy(op, *args, **kwargs):
        called.append(op)
        return await original(op, *args, **kwargs)

    storage._call_client = _spy
    try:
        assert await storage._detect_conflicts("0" * 64, probe, vector, store="alpha") == []
        assert "search" not in called

        found = await storage._detect_conflicts("0" * 64, probe, vector, store="default")
        assert len(found) == 1
    finally:
        storage._call_client = original
