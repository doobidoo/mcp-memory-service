"""Consolidation summarizes clusters written in any script (#2387)."""

import pytest

from mcp_memory_service.consolidation.clustering import SemanticClusteringEngine
from mcp_memory_service.consolidation.compression import SemanticCompressionEngine
from mcp_memory_service.models.memory import Memory

ENGLISH = [
    "The backup server copies the database every night at two",
    "The backup server keeps copies of the database for a month",
    "Restore the database from the backup server before the migration",
    "The backup server failed because the disk was full",
    "Check the disk on the backup server every Monday morning",
]
RUSSIAN = [
    "Резервный сервер копирует базу данных каждую ночь в два часа",
    "Резервный сервер хранит копии базы данных в течение месяца",
    "Перед миграцией базу данных восстанавливают с резервного сервера",
    "Резервный сервер отказал, потому что диск был заполнен",
    "Каждый понедельник утром проверяйте диск на резервном сервере",
]


async def _summarize(config, texts):
    """Run the real clustering and compression engines over one cluster."""
    memories = [
        Memory(
            content=text,
            content_hash=f"any-script-{i}",
            tags=[f"t{i}"],
            embedding=[1.0, 0.01 * i, 0.0, 0.0],
            created_at=1766600000.0,
        )
        for i, text in enumerate(texts)
    ]
    clusters = await SemanticClusteringEngine(config).process(memories)
    results = await SemanticCompressionEngine(config).process(clusters, memories)
    return clusters, results


@pytest.mark.unit
@pytest.mark.parametrize(
    "texts, keyword",
    [(ENGLISH, "server"), (RUSSIAN, "сервер")],
    ids=["english", "russian"],
)
async def test_cluster_gets_a_summary(consolidation_config, texts, keyword):
    clusters, results = await _summarize(consolidation_config, texts)

    assert len(clusters) == 1
    assert keyword in clusters[0].theme_keywords
    assert len(results) == 1
    assert keyword in results[0].key_concepts
    assert any(text in results[0].compressed_memory.content for text in texts)


@pytest.mark.unit
async def test_parts_of_identifiers_are_not_words(consolidation_config):
    """The word boundaries keep server2 and memory_search from being split."""
    texts = [f"{text}, see server2 and memory_search" for text in RUSSIAN]

    clusters, results = await _summarize(consolidation_config, texts)

    assert len(results) == 1
    found = set(clusters[0].theme_keywords) | set(results[0].key_concepts)
    assert "сервер" in found
    assert found.isdisjoint({"server", "memory", "search"})


@pytest.mark.unit
async def test_compression_finds_words_without_theme_keywords(consolidation_config):
    """Compression reads the words itself, not only the cluster's keywords."""
    memories = [
        Memory(content=text, content_hash=f"any-script-{i}", tags=[], created_at=1766600000.0)
        for i, text in enumerate(RUSSIAN)
    ]

    concepts = await SemanticCompressionEngine(consolidation_config)._extract_key_concepts(memories, [])

    assert "сервер" in concepts
