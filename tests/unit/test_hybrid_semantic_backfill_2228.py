"""Semantic score backfill for BM25-only hits in weighted hybrid fusion (#2228).

``retrieve_hybrid()`` used to leave ``semantic_score = 0.0`` for a memory that
BM25 found but the vector leg did not return, even when that memory was close to
the query. Its fused score then depended on ``n_results`` (the vector pool size).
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

# Target angle 0.75 rad from the query anchor: cosine ~0.7317, distance ~0.2683.
_TARGET_SEMANTIC = max(0.0, 1.0 - (1.0 - math.cos(0.75)) / 2.0)


class _ControlledEmbeddingStorage(SqliteVecMemoryStorage):
    def _generate_embedding(self, text: str) -> list[float]:
        dim = self.embedding_dimension or 384
        vec = [0.0] * dim
        if "SEMANTIC_CLOSE_" in text:
            idx = int(text.split("SEMANTIC_CLOSE_")[1].split()[0])
            angle = 0.2 + 0.005 * idx  # all closer to the query than the target
            vec[0], vec[1] = math.cos(angle), math.sin(angle)
        elif "LEXICAL_TARGET" in text:
            vec[0], vec[1] = math.cos(0.75), math.sin(0.75)
        elif "QUERY_ANCHOR" in text:
            vec[0] = 1.0
        else:
            vec[0], vec[1] = math.cos(1.2), math.sin(1.2)
        return vec


@pytest_asyncio.fixture
async def storage():
    tmp = tempfile.mkdtemp(prefix="mcp-test-hybrid-2228-")
    st = _ControlledEmbeddingStorage(os.path.join(tmp, "hybrid.db"))
    await st.initialize()
    yield st
    await st.close()
    shutil.rmtree(tmp, ignore_errors=True)


def _memory(content: str, offset: float = 0.0) -> Memory:
    now = time.time() + offset
    return Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=["hybrid-2228"],
        created_at=now,
        updated_at=now,
    )


async def _seed(storage):
    # 40 closer notes: more than the vector pool (max(2n, 30)) at small limits,
    # so the target is outside the vector leg yet rank 1 for BM25.
    for i in range(40):
        ok, msg = await storage.store(
            _memory(f"SEMANTIC_CLOSE_{i} background note", offset=i * 0.001),
            skip_semantic_dedup=True,
            store="default",
        )
        assert ok, msg
    target = _memory("LEXICAL_TARGET quasarflag recovery procedure", offset=2.0)
    ok, msg = await storage.store(target, skip_semantic_dedup=True, store="default")
    assert ok, msg
    return target


def _result_for(results, target):
    return next(r for r in results if r.memory.content_hash == target.content_hash)


@pytest.mark.asyncio
async def test_bm25_only_hit_outside_vector_pool_gets_real_semantic_score(storage):
    target = await _seed(storage)

    small = await storage.retrieve_hybrid("QUERY_ANCHOR quasarflag", n_results=5, store="default")
    # The target is outside the vector leg at this limit.
    vector = await storage.retrieve("QUERY_ANCHOR quasarflag", 30, store="default")
    assert target.content_hash not in {r.memory.content_hash for r in vector}

    res = _result_for(small, target)
    assert res.debug_info["keyword_score"] > 0.0
    assert res.debug_info["semantic_score"] == pytest.approx(_TARGET_SEMANTIC, abs=1e-4)


@pytest.mark.asyncio
async def test_score_is_consistent_across_limits(storage):
    target = await _seed(storage)

    small = _result_for(
        await storage.retrieve_hybrid("QUERY_ANCHOR quasarflag", n_results=5, store="default"),
        target,
    )
    # Pool of max(2 * 30, 30) = 60 covers the whole store: target is in the vector leg.
    large = _result_for(
        await storage.retrieve_hybrid("QUERY_ANCHOR quasarflag", n_results=30, store="default"),
        target,
    )
    assert small.debug_info["semantic_score"] == pytest.approx(
        large.debug_info["semantic_score"], abs=1e-4
    )
    assert small.relevance_score == pytest.approx(large.relevance_score, abs=1e-4)


@pytest.mark.asyncio
async def test_backfill_ignores_rows_without_embedding(storage):
    target = await _seed(storage)
    row = storage.conn.execute(
        "SELECT id FROM memories WHERE content_hash = ?", (target.content_hash,)
    ).fetchone()
    storage.conn.execute("DELETE FROM memory_embeddings WHERE rowid = ?", (row[0],))
    storage.conn.commit()

    scores = await storage._backfill_semantic_scores(
        "QUERY_ANCHOR quasarflag", [target.content_hash], "default", None
    )
    assert scores == {}

    res = _result_for(
        await storage.retrieve_hybrid("QUERY_ANCHOR quasarflag", n_results=50, store="default"),
        target,
    )
    assert res.debug_info["semantic_score"] == 0.0
