"""Compressing an old memory keeps its key sentences, its type and a stored copy."""

from datetime import datetime, timezone

import pytest

from mcp_memory_service.consolidation.consolidator import DreamInspiredConsolidator
from mcp_memory_service.consolidation.decay import RelevanceScore
from mcp_memory_service.consolidation.forgetting import ForgettingCandidate
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

DECISION = (
    "The Alpha rollout started in March. Region one uses Postgres because the team "
    "already runs it. Region two uses MySQL for licence reasons and has two replicas. "
    "The fallback database is SQLite on the edge nodes. The platform team owns it."
)


def _memory(content: str) -> Memory:
    created = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()
    return Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=["__test__"],
        memory_type="decision",
        created_at=created,
        updated_at=created,
    )


@pytest.fixture
async def storage(tmp_path):
    backend = SqliteVecMemoryStorage(str(tmp_path / "t.db"))
    await backend.initialize()
    try:
        yield backend
    finally:
        await backend.close()


async def _compress(storage, config, memory: Memory, monkeypatch) -> list[Memory]:
    assert (await storage.store(memory))[0]
    consolidator = DreamInspiredConsolidator(storage, config)
    candidate = ForgettingCandidate(
        memory=memory,
        relevance_score=RelevanceScore(
            memory_hash=memory.content_hash,
            total_score=0.5,
            base_importance=1.0,
            decay_factor=1.0,
            connection_boost=1.0,
            access_boost=1.0,
            metadata={},
        ),
        forgetting_reasons=["old_access"],
        archive_priority=3,
        can_be_deleted=False,
    )
    engine = consolidator.forgetting_engine

    async def only_candidate(*args):
        return [candidate]

    monkeypatch.setattr(engine, "_identify_forgetting_candidates", only_candidate)
    results = await engine.process([memory], [candidate.relevance_score])
    await consolidator._apply_forgetting_results(results)
    return await storage.get_all_memories()


@pytest.mark.asyncio
async def test_compressed_memory_keeps_last_sentence_and_type(
    storage, consolidation_config, monkeypatch
):
    [compressed] = await _compress(
        storage, consolidation_config, _memory(DECISION), monkeypatch
    )

    assert "compressed" in compressed.tags
    assert "The Alpha rollout started in March" in compressed.content
    assert "The platform team owns it" in compressed.content
    assert compressed.memory_type == "decision"
    assert compressed.content_hash == generate_content_hash(compressed.content)


@pytest.mark.asyncio
async def test_original_stays_when_the_compressed_version_is_not_stored(
    storage, consolidation_config, monkeypatch
):
    memory = _memory(DECISION)
    store = storage.store

    async def refuse_compressed(new: Memory, **kwargs):
        if "compressed" in new.tags:
            return False, "disk full"
        return await store(new, **kwargs)

    monkeypatch.setattr(storage, "store", refuse_compressed)
    [kept] = await _compress(storage, consolidation_config, memory, monkeypatch)

    assert kept.content == DECISION


@pytest.mark.asyncio
async def test_memory_too_short_to_compress_is_left_alone(
    storage, consolidation_config, monkeypatch
):
    memory = _memory("Region one uses Postgres and the platform team owns it")

    [kept] = await _compress(storage, consolidation_config, memory, monkeypatch)

    assert kept.content_hash == memory.content_hash
    assert kept.tags == ["__test__"]
