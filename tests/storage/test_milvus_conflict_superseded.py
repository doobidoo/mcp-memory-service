"""Superseded and soft-deleted memories stay out of Milvus conflicts (#2169, part 1).

sqlite_vec filters both markers in SQL: ``_detect_conflicts`` only compares a new
memory with current rows, and ``get_conflicts`` only lists pairs whose two sides
are current. Milvus did neither, so a new memory conflicted with an old version,
and a pair stayed listed after one side was replaced. Resolving such a pair
rewrites the loser's ``superseded_by`` and breaks its version chain.

Runs against a real Milvus Lite file. Only the embedding is stubbed: texts that
share a ``topic|`` prefix get near-identical vectors (cosine > 0.95), and the
texts listed in ``_FIXED`` get an exact vector, so the ANN order is known.
Semantic dedup is off, as its 0.85 threshold would otherwise reject the later
memories before conflict detection runs.

Run: pytest tests/storage/test_milvus_conflict_superseded.py -v
"""

import hashlib
import time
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


def _seed(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


# Crowding case: five old versions sit exactly on the probe, the one live
# memory slightly off it (cosine ~0.99), so a fixed top-5 sees only old rows.
_BASE = np.random.default_rng(7).random(_DIM)
_NEAR = _BASE + np.random.default_rng(8).random(_DIM) * 0.05
_OLD = [f"crowd|Old note {i}: the gateway timeout was set to {10 + i} seconds" for i in range(5)]
_LIVE = "crowd|Deploys go through ArgoCD with automatic sync turned on"
_PROBE = "crowd|Releases are pushed by hand with a weekly change window"
_FIXED = {**{text: _BASE for text in _OLD}, _PROBE: _BASE, _LIVE: _NEAR}


class _TopicEncoder:
    """``_FIXED`` texts get their vector; otherwise same ``topic|`` -> 1% noise."""

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        out = []
        for text in texts:
            if text in _FIXED:
                out.append(np.asarray(_FIXED[text], dtype=np.float32))
                continue
            topic = text.split("|", 1)[0]
            base = np.random.default_rng(_seed(topic)).random(_DIM)
            noise = np.random.default_rng(_seed(text)).random(_DIM) * 0.01
            out.append((base + noise).astype(np.float32))
        return np.array(out)


@pytest.fixture(scope="module")
def milvus_db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("milvus_conflict_superseded") / "milvus.db"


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
        collection_name=f"mcp_conflict_sup_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await instance.initialize()
    instance.semantic_dedup_enabled = False
    try:
        yield instance
    finally:
        await instance.close()


async def _store(storage, content: str):
    content_hash = generate_content_hash(content)
    ok, msg = await storage.store(
        Memory(content=content, content_hash=content_hash, tags=["t"], memory_type="note")
    )
    assert ok, msg
    return content_hash, msg


async def _pairs(storage):
    return {frozenset((c["hash_a"], c["hash_b"])) for c in await storage.get_conflicts()}


@pytest.mark.asyncio
async def test_versioned_update_drops_the_old_version_from_conflicts(storage):
    a, _ = await _store(storage, "svc|The auth service is written in Go and deployed with Helm")
    c, _ = await _store(storage, "svc|Authentication is a Java Spring app shipped through Jenkins")
    assert await _pairs(storage) == {frozenset((a, c))}

    ok, msg, a2 = await storage.update_memory_versioned(
        a, "svc|The auth service was rewritten in Rust last quarter, Helm deploy"
    )
    assert ok, msg

    pairs = await _pairs(storage)
    assert all(a not in pair for pair in pairs)
    assert frozenset((a2, c)) in pairs


@pytest.mark.asyncio
async def test_mark_superseded_batch_drops_the_pair(storage):
    x, _ = await _store(storage, "q|Queue backend is RabbitMQ with three mirrored nodes")
    y, _ = await _store(storage, "q|Messaging runs on Kafka with a six broker cluster")
    w, _ = await _store(storage, "other|An unrelated note about the lunch menu")
    assert await _pairs(storage) == {frozenset((x, y))}

    assert await storage.mark_superseded_batch([(w, x)]) == 1

    assert await _pairs(storage) == set()


@pytest.mark.asyncio
async def test_soft_deleted_side_drops_the_pair(storage):
    a, _ = await _store(storage, "db|The main database cluster runs PostgreSQL 14 on bare metal")
    b, _ = await _store(storage, "db|Production storage is MySQL 8 hosted in the cloud region")
    assert await _pairs(storage) == {frozenset((a, b))}

    ok, msg = await storage.update_memory_metadata(b, {"metadata": {"deleted_at": time.time()}})
    assert ok, msg

    assert await _pairs(storage) == set()


@pytest.mark.asyncio
async def test_new_memory_does_not_conflict_with_a_superseded_version(storage):
    p, _ = await _store(storage, "cache|Cache layer uses Memcached with a 1GB slab")
    p2, _ = await _store(storage, "cache|Cache layer moved to Redis 7 cluster with 4GB of memory")
    assert await storage.mark_superseded_batch([(p2, p)]) == 1

    q, msg = await _store(storage, "cache|Caching is done by Varnish in front of the API gateway")

    assert "1 conflict(s) detected" in msg
    assert await _pairs(storage) == {frozenset((p2, q))}


@pytest.mark.asyncio
async def test_live_candidate_is_found_behind_superseded_rows(storage):
    """Five superseded rows rank above the live one; it is still compared."""
    old = [(await _store(storage, text))[0] for text in _OLD]
    live, _ = await _store(storage, _LIVE)
    replacement, _ = await _store(storage, "other|The replacement note for the old timeouts")
    assert await storage.mark_superseded_batch([(replacement, h) for h in old]) == len(old)

    probe, msg = await _store(storage, _PROBE)

    assert "1 conflict(s) detected" in msg
    assert frozenset((live, probe)) in await _pairs(storage)


@pytest.mark.parametrize("scope", ["partial", "full"])
async def test_store_reference_without_quality_boost(storage, scope):
    from types import SimpleNamespace

    from mcp_memory_service.server.handlers import memory as handlers
    from mcp_memory_service.services.memory_service import MemoryService

    async def ensure():
        return storage

    server = SimpleNamespace(
        storage=storage,
        memory_service=MemoryService(storage),
        _ensure_storage_initialized=ensure,
    )
    old, _ = await _store(storage, "config|Retry twice")
    content = "config|Retry once"
    new = generate_content_hash(content)
    response = await handlers.handle_store_memory(server, {
        "content": content,
        "metadata": {"quality_score": 0.3},
        "reference": {"hash": old[:8], "scope": scope},
    })
    assert "reference_status: applied" in response[0].text
    source = await storage.get_by_hash(old)
    assert (await storage.get_by_hash(new)).metadata["quality_score"] == 0.3
    if scope == "full":
        assert source.metadata["superseded_by"] == new
    else:
        assert not source.metadata.get("superseded_by")
        hits = await handlers.handle_memory_search(server, {"content_hash": old})
        assert f"partially_superseded_by: {new}" in hits[0].text
        latest, _ = await _store(storage, "config|Retry three times")
        await storage.mark_superseded_batch([(latest, new)])
        hits = await handlers.handle_memory_search(server, {"content_hash": old})
        assert "partially_superseded_by" not in hits[0].text
