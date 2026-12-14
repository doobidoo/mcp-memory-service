"""Milvus leaves consolidation run logs out of search and recall (#2117).

Runs against a real Milvus Lite file, so the ``memory_type not in [...]`` clause
is parsed and applied by Milvus itself. Only the embedding is stubbed: every
query and every run log share one vector and the notes sit further away, so a
search that does not leave the logs out inside its filter returns logs where
the five notes belong. Two notes are untyped (stored as ``""``), so a clause
that dropped them would also come up short.

A tag filter naming a run log tag, or ``memory_type`` on
``MemoryService.retrieve_memories``, is the explicit ask and still returns them.

Run: pytest tests/storage/test_milvus_run_log_search_exclusion.py -v
"""

import time
import uuid

import numpy as np
import pytest
import pytest_asyncio

pymilvus = pytest.importorskip("pymilvus")
milvus_lite = pytest.importorskip("milvus_lite")

from mcp_memory_service.consolidation.run_log import RUN_LOG_TYPE
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.milvus import MilvusMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

RUN_LOG_TAG = "consolidation-run"
QUERY = "consolidation schedule"
LIMIT = 5
NOTE_COUNT = 5
LOG_COUNT = 12
_DIM = 8

_LOG_VECTOR = np.eye(_DIM, dtype=np.float32)[0]
_NOTE_VECTOR = np.array([0.6, 0.8] + [0.0] * (_DIM - 2), dtype=np.float32)


class _Encoder:
    """Notes get one vector; queries and run logs share another."""

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        return np.stack(
            [_NOTE_VECTOR if text.startswith("Note ") else _LOG_VECTOR for text in texts]
        )


@pytest.fixture(scope="module")
def milvus_db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("milvus_run_log_search") / "milvus.db"


async def _store(storage, content, memory_type, tags, created_at):
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=tags,
        memory_type=memory_type,
        created_at=created_at,
    )
    ok, message = await storage.store(memory)
    assert ok, message
    return memory.content_hash


@pytest_asyncio.fixture
async def corpus(milvus_db_path, monkeypatch):
    async def _stub_init_embedding(self):
        self.embedding_model = _Encoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    storage = MilvusMemoryStorage(
        uri=str(milvus_db_path),
        collection_name=f"mcp_run_log_search_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await storage.initialize()
    # The logs share one vector; dedup would refuse all but the first.
    storage.semantic_dedup_enabled = False
    try:
        now = time.time()
        notes = set()
        for i in range(NOTE_COUNT):
            notes.add(await _store(
                storage,
                f"Note {i}: we moved the consolidation schedule to the night window",
                None if i < 2 else "note",
                ["decision-log"],
                now - 3600 - i,
            ))
        logs = set()
        for i in range(LOG_COUNT):
            logs.add(await _store(
                storage,
                f"Consolidation daily on node-a: {i} processed (run run-{i})",
                RUN_LOG_TYPE,
                [RUN_LOG_TAG, "horizon:daily", "node:node-a"],
                now - i,
            ))
        yield storage, notes, logs
    finally:
        await storage.close()


def _hashes(results):
    return {getattr(r, "memory", r).content_hash for r in results}


def _search_hashes(response):
    assert "error" not in response, response.get("error")
    return {m["content_hash"] for m in response["memories"]}


# -- hidden without a tag filter ----------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    assert _hashes(await storage.retrieve(QUERY, n_results=LIMIT)) == notes


@pytest.mark.asyncio
async def test_semantic_recall_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    assert _hashes(await storage.recall(QUERY, n_results=LIMIT)) == notes


@pytest.mark.asyncio
async def test_time_only_recall_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    assert _hashes(await storage.recall(None, n_results=LIMIT)) == notes
    start = time.time() - 86400
    windowed = await storage.recall(None, n_results=LIMIT, start_timestamp=start)
    assert _hashes(windowed) == notes


@pytest.mark.asyncio
# "recently" is a rolling window: "today" misses the notes, stored an hour
# back, for the first hour after midnight.
@pytest.mark.parametrize("query", [QUERY, f"{QUERY} recently"], ids=["plain", "time-expression"])
async def test_recall_memory_returns_the_notes(corpus, query):
    storage, notes, _logs = corpus
    assert _hashes(await storage.recall_memory(query, n_results=LIMIT)) == notes


@pytest.mark.asyncio
async def test_quality_boost_retrieve_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    results = await storage.retrieve_with_quality_boost(
        QUERY, n_results=LIMIT, quality_boost=True, quality_weight=0.3
    )
    assert _hashes(results) == notes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": QUERY, "mode": "semantic"},
        {"query": QUERY, "mode": "semantic", "quality_boost": 0.3},
        {"query": QUERY, "mode": "hybrid"},
        {"query": QUERY, "mode": "ranked"},
        {"query": "consolidation", "mode": "exact"},
        {"after": "2000-01-01"},
    ],
    ids=["semantic", "semantic-boost", "hybrid", "ranked", "exact", "after"],
)
async def test_search_memories_returns_the_notes(corpus, kwargs):
    storage, notes, _logs = corpus
    response = await storage.search_memories(limit=LIMIT, **kwargs)
    assert _search_hashes(response) == notes


@pytest.mark.asyncio
async def test_exact_search_on_a_legacy_collection_returns_the_notes(corpus):
    # A collection without content_lower cannot push the match down: the
    # exact search scans client-side and drops the run logs there.
    storage, notes, logs = corpus
    storage._has_content_lower = False
    response = await storage.search_memories(query="consolidation", mode="exact", limit=LIMIT)
    assert _search_hashes(response) == notes
    tagged = await storage.search_memories(
        query="consolidation", mode="exact", limit=LIMIT, tags=[RUN_LOG_TAG]
    )
    hashes = _search_hashes(tagged)
    assert len(hashes) == LIMIT
    assert hashes <= logs


@pytest.mark.asyncio
async def test_search_memories_without_any_filter_is_still_refused(corpus):
    # The hidden-type clause is not a caller filter: an unscoped call with
    # nothing to search by still gets the error instead of a scan of everything.
    storage, _notes, _logs = corpus
    response = await storage.search_memories(limit=LIMIT, store=None)
    assert "error" in response


# -- returned when asked for ---------------------------------------------------


@pytest.mark.asyncio
async def test_tag_filtered_retrieve_returns_the_logs(corpus):
    storage, _notes, logs = corpus
    results = await storage.retrieve(QUERY, n_results=LIMIT, tags=[RUN_LOG_TAG])
    assert len(results) == LIMIT
    assert _hashes(results) <= logs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": QUERY, "mode": "semantic"},
        {"query": QUERY, "mode": "hybrid"},
        {"query": QUERY, "mode": "ranked"},
        {"query": "consolidation", "mode": "exact"},
        {"after": "2000-01-01"},
    ],
    ids=["semantic", "hybrid", "ranked", "exact", "after"],
)
async def test_tag_filtered_search_memories_returns_the_logs(corpus, kwargs):
    storage, _notes, logs = corpus
    response = await storage.search_memories(limit=LIMIT, tags=[RUN_LOG_TAG], **kwargs)
    hashes = _search_hashes(response)
    assert len(hashes) == LIMIT
    assert hashes <= logs


@pytest.mark.asyncio
async def test_retrieve_memories_by_type_returns_the_logs(corpus):
    storage, _notes, logs = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, memory_type=RUN_LOG_TYPE
    )
    hashes = {m["content_hash"] for m in response["memories"]}
    assert len(hashes) == LIMIT
    assert hashes <= logs


@pytest.mark.asyncio
async def test_retrieve_memories_by_type_finds_a_log_whose_tags_were_replaced(corpus):
    # A tag-only edit keeps the type, so a type search must not rely on the tag.
    storage, _notes, logs = corpus
    edited = sorted(logs)[0]
    ok, message = await storage.update_memory_metadata(edited, {"tags": ["reviewed"]})
    assert ok, message

    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=len(logs), memory_type=RUN_LOG_TYPE
    )
    assert {m["content_hash"] for m in response["memories"]} == logs


class _CrowdEncoder:
    """The query and the crowd share one vector; everything else sits further away."""

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        return np.stack(
            [_LOG_VECTOR if text == QUERY or text.startswith("Crowd ") else _NOTE_VECTOR
             for text in texts]
        )


@pytest.mark.asyncio
async def test_retrieve_memories_by_type_finds_a_log_that_other_memories_outrank(
    milvus_db_path, monkeypatch
):
    # The type filter must sit in the search expression: here 60 notes are
    # nearer than the one log, whose tags were edited, which is more than
    # retrieve_memories over-fetches for n_results=1 (51 rows).
    async def _stub_init_embedding(self):
        self.embedding_model = _CrowdEncoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    storage = MilvusMemoryStorage(
        uri=str(milvus_db_path),
        collection_name=f"mcp_run_log_crowd_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await storage.initialize()
    storage.semantic_dedup_enabled = False
    try:
        now = time.time()
        for i in range(60):
            await _store(storage, f"Crowd {i}: the consolidation schedule moved",
                         "note", ["decision-log"], now - 3600 - i)
        log = await _store(storage, "Consolidation daily on node-a: 1 processed (run run-crowd)",
                           RUN_LOG_TYPE, [RUN_LOG_TAG, "horizon:daily"], now)
        ok, message = await storage.update_memory_metadata(log, {"tags": ["reviewed"]})
        assert ok, message

        response = await MemoryService(storage).retrieve_memories(
            QUERY, n_results=1, memory_type=RUN_LOG_TYPE
        )
        assert [m["content_hash"] for m in response["memories"]] == [log]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_listing_still_returns_the_logs(corpus):
    storage, notes, logs = corpus
    assert _hashes(await storage.get_all_memories(memory_type=RUN_LOG_TYPE)) == logs
    assert _hashes(await storage.get_all_memories()) == notes | logs
