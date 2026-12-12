"""Store isolation and candidate-pool floor for hybrid BM25 + vector search (#2217).

Two bugs in ``HybridMixin`` dropped in-store matches on store-scoped hybrid
queries at small limits:

1. ``_search_bm25()`` ran ``ORDER BY rank LIMIT ?`` across all stores before
   ``_only_in_store()`` post-filtered, so strong lexical matches in another store
   consumed all BM25 candidate slots.
2. ``retrieve_hybrid()`` fetched only ``n_results * 2`` candidates per leg, so
   a target with strong BM25 score sitting outside top-``2 * n_results`` vector
   candidates received ``semantic_score = 0.0`` under weighted fusion.
"""

import math
import os
import shutil
import tempfile
import time

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


class _ControlledEmbeddingStorage(SqliteVecMemoryStorage):
    """Real SqliteVecMemoryStorage whose embeddings follow explicit cosine targets."""

    def _generate_embedding(self, text: str) -> list[float]:
        # Dimension 384 (default all-MiniLM-L6-v2). Vector component [0, 1] lets tests
        # control semantic ordering deterministically while running real sqlite-vec
        # KNN and SQLite FTS5 BM25 queries end-to-end.
        dim = self.embedding_dimension or 384
        vec = [0.0] * dim
        if "SEMANTIC_CLOSE_" in text:
            # Cosine similarity ~0.82 -> semantic component ~0.574 (typical top-10 vector hits)
            idx = int(text.split("SEMANTIC_CLOSE_")[1].split()[0])
            angle = 0.61 + 0.005 * idx
            vec[0] = math.cos(angle)
            vec[1] = math.sin(angle)
        elif "LEXICAL_TARGET" in text:
            # Cosine ~0.73 -> semantic component ~0.511 (outside top-10 semantic ranks)
            vec[0] = math.cos(0.75)
            vec[1] = math.sin(0.75)
        elif "QUERY_ANCHOR" in text:
            vec[0] = 1.0
            vec[1] = 0.0
        else:
            # Unrelated background notes with low similarity so IDF stays realistic
            vec[0] = math.cos(1.2)
            vec[1] = math.sin(1.2)
        return vec


@pytest_asyncio.fixture
async def multi_store_storage():
    tmp = tempfile.mkdtemp(prefix="mcp-test-hybrid-2217-")
    db_path = os.path.join(tmp, "hybrid.db")
    storage = _ControlledEmbeddingStorage(db_path)
    await storage.initialize()
    yield storage
    await storage.close()
    shutil.rmtree(tmp, ignore_errors=True)


def _make_memory(content: str, offset: float = 0.0) -> Memory:
    now = time.time() + offset
    return Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=["hybrid-2217"],
        created_at=now,
        updated_at=now,
    )


@pytest.mark.asyncio
async def test_bm25_store_scope_prevents_cross_store_starvation(multi_store_storage):
    """Strong lexical hits in another store must not starve the queried store's BM25 leg."""
    for i in range(12):
        ok, msg = await multi_store_storage.store(
            _make_memory(
                f"zephyrtoken zephyrtoken docs calibration manual entry {i}",
                offset=i * 0.001,
            ),
            skip_semantic_dedup=True,
            store="docs",
        )
        assert ok, msg

    target = _make_memory("zephyrtoken default target note", offset=1.0)
    ok, msg = await multi_store_storage.store(
        target,
        skip_semantic_dedup=True,
        store="default",
    )
    assert ok, msg

    scoped_bm25 = await multi_store_storage._search_bm25(
        "zephyrtoken",
        n_results=5,
        store="default",
    )
    assert [ch for ch, _ in scoped_bm25] == [target.content_hash]

    # Store="all" or store=None remains unscoped across all partitions.
    all_bm25 = await multi_store_storage._search_bm25(
        "zephyrtoken",
        n_results=5,
        store="all",
    )
    assert len(all_bm25) == 5
    assert target.content_hash not in {ch for ch, _ in all_bm25}


@pytest.mark.asyncio
async def test_retrieve_hybrid_small_limit_keeps_lexical_target_with_other_store_noise(
    multi_store_storage,
    monkeypatch,
):
    """Store-scoped hybrid search surfaces an in-store lexical match outside vector top-10."""
    # Populate 12 lexical distractors in "docs" (stronger TF than default target).
    for i in range(12):
        ok, msg = await multi_store_storage.store(
            _make_memory(
                f"quasarflag quasarflag quasarflag docs reference {i}",
                offset=i * 0.001,
            ),
            skip_semantic_dedup=True,
            store="docs",
        )
        assert ok, msg

    # Populate background corpus notes so IDF reflects realistic multi-store selectivity.
    for i in range(40):
        ok, msg = await multi_store_storage.store(
            _make_memory(
                f"routine operational log item number {i}",
                offset=0.5 + i * 0.001,
            ),
            skip_semantic_dedup=True,
            store="default",
        )
        assert ok, msg

    # Populate 12 semantically closer notes in "default" (no lexical match for query).
    for i in range(12):
        ok, msg = await multi_store_storage.store(
            _make_memory(
                f"SEMANTIC_CLOSE_{i} background note in default store",
                offset=1.0 + i * 0.001,
            ),
            skip_semantic_dedup=True,
            store="default",
        )
        assert ok, msg

    # Target in "default" matches the keyword exactly and sits at semantic rank 13.
    target = _make_memory(
        "LEXICAL_TARGET quasarflag recovery procedure note",
        offset=2.0,
    )
    ok, msg = await multi_store_storage.store(
        target,
        skip_semantic_dedup=True,
        store="default",
    )
    assert ok, msg

    monkeypatch.setattr(
        "mcp_memory_service.config.MCP_HYBRID_FUSION_METHOD",
        "weighted_average",
    )
    results = await multi_store_storage.retrieve_hybrid(
        "QUERY_ANCHOR quasarflag",
        n_results=5,
        store="default",
    )
    hashes = [r.memory.content_hash for r in results]
    assert target.content_hash in hashes
    target_res = next(r for r in results if r.memory.content_hash == target.content_hash)
    assert target_res.debug_info["keyword_score"] > 0.0
    assert target_res.debug_info["semantic_score"] > 0.0


@pytest.mark.asyncio
async def test_retrieve_hybrid_rrf_store_scope_preserves_in_store_match(
    multi_store_storage,
    monkeypatch,
):
    """RRF fusion also honors SQL-level BM25 store scoping without cross-store leakage."""
    for i in range(12):
        ok, msg = await multi_store_storage.store(
            _make_memory(
                f"nebulaflux nebulaflux nebulaflux docs manual entry {i}",
                offset=i * 0.001,
            ),
            skip_semantic_dedup=True,
            store="docs",
        )
        assert ok, msg

    for i in range(12):
        ok, msg = await multi_store_storage.store(
            _make_memory(
                f"SEMANTIC_CLOSE_{i} nebula note in default store",
                offset=1.0 + i * 0.001,
            ),
            skip_semantic_dedup=True,
            store="default",
        )
        assert ok, msg

    target = _make_memory("LEXICAL_TARGET nebulaflux default procedure note", offset=2.0)
    ok, msg = await multi_store_storage.store(
        target,
        skip_semantic_dedup=True,
        store="default",
    )
    assert ok, msg

    monkeypatch.setattr("mcp_memory_service.config.MCP_HYBRID_FUSION_METHOD", "rrf")
    results = await multi_store_storage.retrieve_hybrid(
        "QUERY_ANCHOR nebulaflux",
        n_results=5,
        store="default",
    )
    hashes = [r.memory.content_hash for r in results]
    assert target.content_hash in hashes
    assert results[0].memory.content_hash == target.content_hash
    # Ensure no memories from the "docs" store leaked into the RRF top-k results.
    assert all("docs manual" not in r.memory.content for r in results)
