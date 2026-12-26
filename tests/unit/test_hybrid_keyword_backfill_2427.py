"""Weighted hybrid search must score keyword hits below the BM25 cutoff (#2427)."""

from pathlib import Path

import pytest
import pytest_asyncio

from mcp_memory_service import config
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


class _ControlledStorage(SqliteVecMemoryStorage):
    def _generate_embedding(self, text: str) -> list[float]:
        vector = [0.0] * (self.embedding_dimension or 384)
        if text.startswith("catalog"):
            vector[:2] = [0.7, 0.714]
        elif text.startswith("background"):
            vector[1] = 1.0
        else:
            vector[0] = 1.0
        return vector


@pytest_asyncio.fixture
async def storage(temp_db_path):
    db = _ControlledStorage(str(Path(temp_db_path) / "hybrid.db"))
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


async def _store(storage, text, tag="sky", store="default"):
    memory = Memory(content=text, content_hash=generate_content_hash(text), tags=[tag])
    ok, reason = await storage.store(memory, store=store, skip_semantic_dedup=True)
    assert ok, reason
    return memory.content_hash


@pytest.mark.asyncio
async def test_vector_hit_below_bm25_cutoff_keeps_its_keyword_score(
    storage, monkeypatch
):
    monkeypatch.setattr(config, "MCP_HYBRID_FUSION_METHOD", "weighted_average")
    monkeypatch.setattr(config, "MCP_HYBRID_KEYWORD_WEIGHT", 0.3)
    monkeypatch.setattr(config, "MCP_HYBRID_SEMANTIC_WEIGHT", 0.7)

    query = "quasar nebula"
    target = await _store(storage, "observing a distant quasar")
    # Fill the small BM25 pool with stronger lexical matches. Background
    # notes keep the query terms rare enough to have a meaningful BM25 weight.
    for i in range(30):
        await _store(storage, f"catalog quasar nebula {i}")
    for i in range(50):
        await _store(storage, f"background observation {i}")

    ranked = await storage._search_bm25(query, 31)
    assert ranked[30][0] == target
    expected = storage._normalize_bm25_score(ranked[30][1])
    assert expected > 0
    assert (await storage.retrieve(query, 1))[0].memory.content_hash == target

    # At limit 20 the target is in both pools. At 10 only the vector leg
    # supplies it, but the same keyword evidence should still put it first.
    large = await storage.retrieve_hybrid(query, 20)
    small = await storage.retrieve_hybrid(query, 10)
    assert large[0].memory.content_hash == target
    assert small[0].memory.content_hash == target
    assert small[0].debug_info["keyword_score"] == pytest.approx(expected)
    assert small[0].relevance_score == pytest.approx(large[0].relevance_score)


@pytest.mark.asyncio
async def test_keyword_backfill_respects_candidates_and_search_scope(storage):
    hashes = []
    for text, tag, store in [
        ("quasar target", "sky", "notes"),
        ("quasar wrong tag", "sea", "notes"),
        ("quasar wrong store", "sky", "default"),
        ("unrelated observation", "sky", "notes"),
        ("quasar outside batch", "sky", "notes"),
    ]:
        hashes.append(await _store(storage, text, tag, store))

    options = dict(store="notes", tags=["sky"])
    full = dict(await storage._search_bm25("quasar", **options))
    assert set(full) == {hashes[0], hashes[-1]}
    batch = await storage._search_bm25("quasar", content_hashes=hashes[:-1], **options)
    assert batch == [(hashes[0], full[hashes[0]])]
    assert await storage._search_bm25("quasar", content_hashes=[], **options) == []
