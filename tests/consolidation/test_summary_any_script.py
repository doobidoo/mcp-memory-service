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
CHINESE = [
    "备份服务器每天凌晨两点复制数据库，并把结果写入日志文件",
    "备份服务器把数据库的副本保留一个月，然后自动删除旧的副本",
    "迁移之前请先从备份服务器恢复数据库，并检查所有的数据表",
    "备份服务器上次发生故障，是因为磁盘空间已经完全用满了",
    "每个星期一早上请检查备份服务器的磁盘空间和最近的日志",
]


def _memories(texts):
    """Evenly spaced embeddings, so the third of five is closest to the centroid."""
    return [
        Memory(
            content=text,
            content_hash=f"any-script-{i}",
            tags=[f"t{i}"],
            embedding=[1.0, 0.01 * i, 0.0, 0.0],
            created_at=1766600000.0,
        )
        for i, text in enumerate(texts)
    ]


async def _summarize(config, texts):
    """Run the real clustering and compression engines over one cluster."""
    memories = _memories(texts)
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


@pytest.mark.unit
async def test_cluster_without_concepts_gets_the_central_memory(consolidation_config):
    """Chinese has no spaces between words, so no concept matches any memory."""
    clusters, results = await _summarize(
        consolidation_config, [f"\n{text} " for text in CHINESE]
    )

    assert len(clusters) == 1
    assert len(results) == 1
    assert results[0].compressed_memory.content == (
        f"Cluster of 5 related memories. {CHINESE[2]}"
    )


@pytest.mark.unit
async def test_summary_without_concepts_keeps_the_time_span(consolidation_config):
    clusters, _ = await _summarize(consolidation_config, CHINESE)
    memories = _memories(CHINESE)
    memories[0].created_at -= 3 * 86400

    results = await SemanticCompressionEngine(consolidation_config).process(
        clusters, memories
    )

    assert results[0].compressed_memory.content == (
        f"Cluster of 5 related memories spanning 3 days. {CHINESE[2]}"
    )


@pytest.mark.unit
async def test_central_memory_is_not_added_when_a_concept_matches(consolidation_config):
    # The third memory is the closest to the centroid, but carries no concept.
    texts = ENGLISH[:2] + [CHINESE[2]] + ENGLISH[3:]

    _, results = await _summarize(consolidation_config, texts)

    assert len(results) == 1
    assert "server" in results[0].key_concepts
    assert CHINESE[2] not in results[0].compressed_memory.content


@pytest.mark.unit
async def test_short_memories_get_the_central_one(consolidation_config):
    """The normal selection skips memories of 20 characters or less."""
    texts = [
        "the disk is full",
        "a slow disk",
        "replace the disk",
        "disk is ok",
        "new disk",
    ]

    _, results = await _summarize(consolidation_config, texts)

    assert len(results) == 1
    assert results[0].compressed_memory.content == (
        "Cluster of 5 related memories about disk. replace the disk Key concepts: disk."
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "content, embedding",
    [
        (CHINESE[0], None),
        (CHINESE[0], [0.0, 0.0, 0.0, 0.0]),
        (" ", [1.0, 0.02, 0.0, 0.0]),
    ],
    ids=["no-embedding", "zero-embedding", "blank"],
)
async def test_unusable_memory_is_not_the_central_one(
    consolidation_config, content, embedding
):
    clusters, _ = await _summarize(consolidation_config, CHINESE)
    memories = _memories(CHINESE)
    memories[0].content = content
    memories[0].embedding = embedding

    results = await SemanticCompressionEngine(consolidation_config).process(
        clusters, memories
    )

    assert len(results) == 1
    assert CHINESE[2] in results[0].compressed_memory.content


@pytest.mark.unit
async def test_cluster_without_concepts_or_embeddings_gets_no_summary(
    consolidation_config,
):
    clusters, _ = await _summarize(consolidation_config, CHINESE)
    memories = _memories(CHINESE)
    for memory in memories:
        memory.embedding = None
    engine = SemanticCompressionEngine(consolidation_config)

    # Not process(): it logs an exception from here and returns no result either.
    assert await engine._compress_cluster(clusters[0], memories) is None
