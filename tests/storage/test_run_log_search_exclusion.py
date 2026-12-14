"""Consolidation run logs stay out of search and recall unless asked for (#2117).

Run logs are the newest rows and, here, the nearest to the query: a stub
embedding puts every log on the query's own vector and every note further away.
There are more logs than the limit, so a search that does not leave them out
inside its query returns logs where the five notes belong. Two of the notes
are untyped, so a ``NOT IN`` that drops NULL types would also come up short.

A tag filter naming a run log tag, or ``memory_type`` on
``MemoryService.retrieve_memories``, is the explicit ask and still returns
them. Listing paths, which ``/api/consolidation/runs`` reads, are unchanged.
"""

import os
import time
from contextlib import ExitStack
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from mcp_memory_service.consolidation.base import ConsolidationReport
from mcp_memory_service.consolidation.run_log import RUN_LOG_TYPE, build_run_log
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api import consolidation as consolidation_api
from mcp_memory_service.web.oauth.middleware import AuthenticationResult

# The tag stays "consolidation-run" whatever the type is called (#2117); it is
# what a caller filters by, so the test spells it out.
RUN_LOG_TAG = "consolidation-run"
QUERY = "consolidation schedule"
LIMIT = 5
NOTE_COUNT = 5
# More logs than any over-fetch window (quality boost's KNN k is 30), so every
# unfiltered search on main fills its results with logs.
LOG_COUNT = 40
DIM = 8

_LOG_VECTOR = np.eye(DIM, dtype=np.float32)[0]
_NOTE_VECTOR = np.array([0.6, 0.8] + [0.0] * (DIM - 2), dtype=np.float32)


def _stub_vector(text):
    """The query and every run log share one vector; notes sit further away."""
    if text == QUERY or text.startswith("Consolidation "):
        return _LOG_VECTOR
    return _NOTE_VECTOR


async def _sqlite_storage(path):
    storage = SqliteVecMemoryStorage(path)
    storage.enable_cache = False
    storage.embedding_dimension = DIM

    async def _no_model():
        return None

    storage._initialize_embedding_model = _no_model
    await storage.initialize()
    model = MagicMock()
    model.encode.side_effect = lambda texts, **kw: np.stack(
        [_stub_vector(text) for text in texts]
    )
    storage.embedding_model = model
    return storage


def _hybrid_over(primary):
    # Only the primary is exercised; no Cloudflare secondary or sync service,
    # as in test_hybrid_backend_hybrid_mode.py.
    hybrid = HybridMemoryStorage.__new__(HybridMemoryStorage)
    hybrid.primary = primary
    return hybrid


@pytest.fixture(params=["sqlite_vec", "hybrid"])
async def corpus(request, temp_db_path, monkeypatch):
    """(storage under test, note hashes, log hashes) over one sqlite-vec file."""
    monkeypatch.setenv("MCP_AGENT_ID", "node-a")
    primary = await _sqlite_storage(os.path.join(temp_db_path, "test.db"))
    try:
        notes = set()
        now = time.time()
        for i in range(NOTE_COUNT):
            content = f"Note {i}: we moved the consolidation schedule to the night window"
            note = Memory(
                content=content,
                content_hash=generate_content_hash(content),
                tags=["decision-log"],
                memory_type=None if i < 2 else "note",
                created_at=now - 3600 - i,
            )
            ok, message = await primary.store(note, skip_semantic_dedup=True)
            assert ok, message
            notes.add(note.content_hash)

        logs = set()
        for i in range(LOG_COUNT):
            report = ConsolidationReport(
                time_horizon="daily",
                start_time=datetime.now(),
                end_time=datetime.now(),
                memories_processed=i,
            )
            log = build_run_log(report, run_id=f"run-{i}", trigger="scheduled", success=True)
            ok, message = await primary.store(log, skip_semantic_dedup=True)
            assert ok, message
            logs.add(log.content_hash)

        storage = primary if request.param == "sqlite_vec" else _hybrid_over(primary)
        yield storage, notes, logs
    finally:
        await primary.close()


def _hashes(results):
    return {r.memory.content_hash for r in results}


def _search_hashes(response):
    assert "error" not in response, response.get("error")
    return {m["content_hash"] for m in response["memories"]}


def _fusion(method):
    stack = ExitStack()
    stack.enter_context(patch("mcp_memory_service.config.MCP_HYBRID_SEARCH_ENABLED", True))
    stack.enter_context(patch("mcp_memory_service.config.MCP_HYBRID_FUSION_METHOD", method))
    return stack


# -- hidden without a tag filter ----------------------------------------------


async def test_retrieve_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    assert _hashes(await storage.retrieve(QUERY, n_results=LIMIT)) == notes


async def test_search_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    assert _hashes(await storage.search(QUERY, n_results=LIMIT)) == notes


async def test_semantic_recall_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    assert _hashes(await storage.recall(QUERY, n_results=LIMIT)) == notes
    start = time.time() - 86400
    windowed = await storage.recall(QUERY, n_results=LIMIT, start_timestamp=start)
    assert _hashes(windowed) == notes


async def test_time_only_recall_returns_the_notes(corpus):
    # The logs are the newest rows: this is the session-start hook's
    # /api/search/by-time call.
    storage, notes, _logs = corpus
    start = time.time() - 86400
    assert _hashes(await storage.recall(None, n_results=LIMIT, start_timestamp=start)) == notes
    assert _hashes(await storage.recall(None, n_results=LIMIT)) == notes


async def test_recall_memory_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    memories = await storage.recall_memory(QUERY, n_results=LIMIT)
    assert {m.content_hash for m in memories} == notes


@pytest.mark.parametrize("quality_boost", [False, True])
async def test_quality_boost_retrieve_returns_the_notes(corpus, quality_boost):
    storage, notes, _logs = corpus
    results = await storage.retrieve_with_quality_boost(
        QUERY, n_results=LIMIT, quality_boost=quality_boost, quality_weight=0.3
    )
    assert _hashes(results) == notes


@pytest.mark.parametrize("fusion", ["weighted_average", "rrf"])
async def test_retrieve_hybrid_returns_the_notes(corpus, fusion):
    # The BM25 half matches "consolidation" in every log as well.
    storage, notes, _logs = corpus
    with _fusion(fusion):
        results = await storage.retrieve_hybrid(QUERY, n_results=LIMIT)
    assert _hashes(results) == notes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": QUERY, "mode": "semantic"},
        {"query": QUERY, "mode": "semantic", "quality_boost": 0.3},
        {"query": QUERY, "mode": "hybrid"},
        {"query": QUERY, "mode": "hybrid", "quality_boost": 0.3},
        {"query": QUERY, "mode": "ranked"},
        {"query": "consolidation", "mode": "exact"},
        {"after": "2000-01-01"},
        # A rolling window: "today" misses the notes, stored an hour back,
        # for the first hour after midnight.
        {"time_expr": "last 2 days"},
    ],
    ids=["semantic", "semantic-boost", "hybrid", "hybrid-boost", "ranked", "exact",
         "after", "time-expr"],
)
@pytest.mark.parametrize("fusion", ["weighted_average", "rrf"])
async def test_search_memories_returns_the_notes(corpus, kwargs, fusion):
    storage, notes, _logs = corpus
    with _fusion(fusion):
        response = await storage.search_memories(limit=LIMIT, **kwargs)
    assert _search_hashes(response) == notes


# -- returned when asked for ---------------------------------------------------


async def test_tag_filtered_retrieve_returns_the_logs(corpus):
    storage, _notes, logs = corpus
    results = await storage.retrieve(QUERY, n_results=LIMIT, tags=[RUN_LOG_TAG])
    assert len(results) == LIMIT
    assert _hashes(results) <= logs


@pytest.mark.parametrize("fusion", ["weighted_average", "rrf"])
async def test_tag_filtered_retrieve_hybrid_returns_the_logs(corpus, fusion):
    storage, _notes, logs = corpus
    with _fusion(fusion):
        results = await storage.retrieve_hybrid(QUERY, n_results=LIMIT, tags=[RUN_LOG_TAG])
    assert len(results) == LIMIT
    assert _hashes(results) <= logs


async def test_bm25_caps_tags_like_retrieve(corpus):
    # retrieve() keeps the first 100 tags. The BM25 half must keep the same
    # ones, or a tag past the cap would let run logs in through BM25 alone.
    storage, _notes, _logs = corpus
    primary = getattr(storage, "primary", storage)
    tags = [f"unused-{i}" for i in range(100)] + [RUN_LOG_TAG]
    assert await primary._search_bm25(QUERY, n_results=LIMIT, tags=tags) == []
    assert await primary.retrieve(QUERY, n_results=LIMIT, tags=tags) == []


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
    with _fusion("weighted_average"):
        response = await storage.search_memories(
            limit=LIMIT, tags=[RUN_LOG_TAG], **kwargs
        )
    hashes = _search_hashes(response)
    assert len(hashes) == LIMIT
    assert hashes <= logs


async def test_tag_only_search_memories_returns_every_log(corpus):
    storage, _notes, logs = corpus
    response = await storage.search_memories(tags=[RUN_LOG_TAG], limit=LOG_COUNT + 5)
    assert _search_hashes(response) == logs


async def test_retrieve_memories_by_type_returns_the_logs(corpus):
    storage, _notes, logs = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, memory_type=RUN_LOG_TYPE
    )
    hashes = {m["content_hash"] for m in response["memories"]}
    assert len(hashes) == LIMIT
    assert hashes <= logs


async def test_retrieve_memories_by_type_finds_a_log_whose_tags_were_replaced(corpus):
    # A tag-only edit keeps the type, so a type search must not rely on the tag.
    storage, _notes, logs = corpus
    edited = sorted(logs)[0]
    primary = getattr(storage, "primary", storage)
    ok, message = await primary.update_memory_metadata(edited, {"tags": ["reviewed"]})
    assert ok, message

    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LOG_COUNT, memory_type=RUN_LOG_TYPE
    )
    assert {m["content_hash"] for m in response["memories"]} == logs


# More than retrieve_memories' over-fetch for n_results=1 (51 rows).
CROWD_COUNT = 60


@pytest.mark.parametrize("backend", ["sqlite_vec", "hybrid"])
async def test_retrieve_memories_by_type_finds_a_log_that_other_memories_outrank(
    temp_db_path, monkeypatch, backend
):
    # The type filter must run before the limit: here every note is nearer
    # than the one log, whose tags were edited, so filtering after a
    # nearest-N fetch finds nothing.
    monkeypatch.setenv("MCP_AGENT_ID", "node-a")
    primary = await _sqlite_storage(os.path.join(temp_db_path, "crowd.db"))
    try:
        primary.embedding_model.encode.side_effect = lambda texts, **kw: np.stack(
            [_LOG_VECTOR if t == QUERY or t.startswith("Crowd ") else _NOTE_VECTOR
             for t in texts]
        )
        for i in range(CROWD_COUNT):
            content = f"Crowd {i}: the consolidation schedule moved"
            ok, message = await primary.store(
                Memory(content=content, content_hash=generate_content_hash(content),
                       tags=["decision-log"], memory_type="note"),
                skip_semantic_dedup=True,
            )
            assert ok, message
        report = ConsolidationReport(
            time_horizon="daily", start_time=datetime.now(), end_time=datetime.now(),
            memories_processed=1,
        )
        log = build_run_log(report, run_id="run-crowd", trigger="scheduled", success=True)
        ok, message = await primary.store(log, skip_semantic_dedup=True)
        assert ok, message
        ok, message = await primary.update_memory_metadata(log.content_hash, {"tags": ["reviewed"]})
        assert ok, message

        storage = primary if backend == "sqlite_vec" else _hybrid_over(primary)
        response = await MemoryService(storage).retrieve_memories(
            QUERY, n_results=1, memory_type=RUN_LOG_TYPE
        )
        assert [m["content_hash"] for m in response["memories"]] == [log.content_hash]
    finally:
        await primary.close()


@pytest.mark.parametrize("tag", [RUN_LOG_TAG, "horizon:daily"])
async def test_retrieve_memories_by_a_run_log_tag_returns_the_logs(corpus, tag):
    # Any tag the logs carry is the explicit ask, with or without memory_type.
    storage, _notes, logs = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, tags=[tag]
    )
    hashes = {m["content_hash"] for m in response["memories"]}
    assert len(hashes) == LIMIT
    assert hashes <= logs


async def test_retrieve_memories_by_a_note_tag_returns_the_notes(corpus):
    storage, notes, _logs = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, tags=["decision-log"]
    )
    assert {m["content_hash"] for m in response["memories"]} == notes


async def test_retrieve_memories_by_other_type_is_unchanged(corpus):
    storage, _notes, _logs = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, memory_type="note"
    )
    typed_notes = {m.content_hash for m in await storage.get_all_memories(memory_type="note")}
    assert len(typed_notes) == NOTE_COUNT - 2
    assert {m["content_hash"] for m in response["memories"]} == typed_notes


async def test_listing_paths_still_return_the_logs(corpus):
    storage, notes, logs = corpus
    by_type = await storage.get_all_memories(memory_type=RUN_LOG_TYPE)
    assert {m.content_hash for m in by_type} == logs
    everything = await storage.get_all_memories()
    assert {m.content_hash for m in everything} == notes | logs


async def test_consolidation_runs_endpoint_still_lists_the_logs(corpus):
    storage, _notes, _logs = corpus
    user = AuthenticationResult(
        authenticated=True, client_id="test-client", scope="read", auth_method="test"
    )
    response = await consolidation_api.list_consolidation_runs(
        limit=LOG_COUNT, node=None, horizon=None, storage=storage, user=user
    )
    assert sorted(run["run_id"] for run in response["runs"]) == sorted(
        f"run-{i}" for i in range(LOG_COUNT)
    )
