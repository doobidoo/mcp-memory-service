"""Cloudflare leaves consolidation run logs out of search and recall (#2117).

Vectorize has no metadata index here, so the run log check runs on the D1 load
and an untagged query asks for the whole 100-neighbour page. The fake Vectorize
below honours ``topK`` and ranks every run log nearer than every note, so a
query sized to ``n_results`` would hand back nothing but logs. D1 is the real
SQL on an in-memory SQLite database (``tests/storage/_cloudflare_fakes.py``).
"""

import logging
import time
from unittest.mock import AsyncMock, Mock

import pytest

from mcp_memory_service.consolidation.run_log import RUN_LOG_TYPE
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.cloudflare import _VECTORIZE_MAX_TOPK
from mcp_memory_service.utils.hashing import generate_content_hash
from tests.storage import _cloudflare_fakes

cloudflare_storage = _cloudflare_fakes.cloudflare_storage
d1 = _cloudflare_fakes.d1

RUN_LOG_TAG = "consolidation-run"
QUERY = "consolidation schedule"
LIMIT = 5
NOTE_COUNT = 5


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


async def _corpus(storage, monkeypatch, log_count):
    """Store the notes, then newer run logs; Vectorize ranks the logs nearest."""
    await storage._initialize_d1_schema()
    now = time.time()
    notes = []
    for i in range(NOTE_COUNT):
        notes.append(await _store(
            storage,
            f"Note {i}: we moved the consolidation schedule to the night window",
            None if i < 2 else "note",
            ["decision-log"],
            now - 3600 - i,
        ))
    logs = []
    for i in range(log_count):
        logs.append(await _store(
            storage,
            f"Consolidation daily on node-a: {i} processed (run run-{i})",
            RUN_LOG_TYPE,
            [RUN_LOG_TAG, "horizon:daily", "node:node-a"],
            now - i,
        ))

    ranked = logs + notes
    pages = []
    d1_request = storage._retry_request

    async def request(method, url, **kwargs):
        if url == f"{storage.vectorize_url}/query":
            top_k = kwargs["json"]["topK"]
            pages.append(top_k)
            matches = [
                {"id": h, "score": 0.99 - rank * 0.001}
                for rank, h in enumerate(ranked[:top_k])
            ]
            return Mock(json=Mock(return_value={"success": True, "result": {"matches": matches}}))
        return await d1_request(method, url, **kwargs)

    monkeypatch.setattr(storage, "_retry_request", request)
    monkeypatch.setattr(storage, "_persist_access_metadata", AsyncMock())
    return storage, set(notes), set(logs), pages


def _hashes(items):
    return {getattr(item, "memory", item).content_hash for item in items}


@pytest.fixture
async def corpus(cloudflare_storage, d1, monkeypatch):
    """(storage, note hashes, log hashes, topK of each Vectorize query)."""
    return await _corpus(cloudflare_storage, monkeypatch, log_count=12)


async def test_retrieve_returns_the_notes(corpus):
    storage, notes, _logs, pages = corpus
    results = await storage.retrieve(QUERY, n_results=LIMIT)
    assert _hashes(results) == notes
    assert pages == [_VECTORIZE_MAX_TOPK]
    # The skipped logs are reported, so a caller can tell why the page was read.
    info = results[0].debug_info["retrieval"]
    assert info["dropped_as_hidden_type"] == 12
    assert info["recall_may_be_incomplete"] is False


async def test_tag_filtered_retrieve_returns_the_logs(corpus):
    storage, _notes, logs, _pages = corpus
    results = await storage.retrieve(QUERY, n_results=LIMIT, tags=[RUN_LOG_TAG])
    assert len(results) == LIMIT
    assert _hashes(results) <= logs
    assert results[0].debug_info["retrieval"]["dropped_as_hidden_type"] == 0


async def test_semantic_recall_returns_the_notes(corpus):
    storage, notes, _logs, pages = corpus
    results = await storage.recall(QUERY, n_results=LIMIT)
    assert _hashes(results) == notes
    assert pages == [_VECTORIZE_MAX_TOPK]
    info = results[0].debug_info["retrieval"]
    assert info["dropped_as_hidden_type"] == 12
    assert info["recall_may_be_incomplete"] is False


async def test_windowed_semantic_recall_reads_the_page_in_one_query(corpus, d1):
    # The skipped rows (logs, and here also notes outside the window) must not
    # cost a D1 read each: the page is read once, then only kept rows load tags.
    storage, notes, _logs, _pages = corpus
    note_rows = d1.db.execute(
        "SELECT content_hash, created_at FROM memories WHERE memory_type IS NOT 'consolidation-run'"
    ).fetchall()
    newest_note = max(row["created_at"] for row in note_rows)
    d1.statements.clear()

    results = await storage.recall(QUERY, n_results=LIMIT, start_timestamp=newest_note)

    assert _hashes(results) == {
        row["content_hash"] for row in note_rows if row["created_at"] >= newest_note
    }
    assert _hashes(results) < notes
    info = results[0].debug_info["retrieval"]
    assert info["dropped_as_hidden_type"] == 12
    assert info["dropped_outside_time_window"] == NOTE_COUNT - 1
    page_reads = [sql for sql in d1.statements if sql.startswith("WITH page AS")]
    assert len(page_reads) == 1
    assert len(d1.statements) == 1 + len(results)


async def test_time_only_recall_returns_the_notes(corpus):
    storage, notes, _logs, _pages = corpus
    assert _hashes(await storage.recall(None, n_results=LIMIT)) == notes
    start = time.time() - 86400
    windowed = await storage.recall(None, n_results=LIMIT, start_timestamp=start)
    assert _hashes(windowed) == notes


@pytest.mark.parametrize(
    "kwargs",
    [{"query": "consolidation", "mode": "exact"}, {"after": "2000-01-01"}],
    ids=["exact", "after"],
)
async def test_search_memories_returns_the_notes(corpus, kwargs):
    storage, notes, _logs, _pages = corpus
    response = await storage.search_memories(limit=LIMIT, **kwargs)
    assert "error" not in response, response.get("error")
    assert {m["content_hash"] for m in response["memories"]} == notes


async def test_retrieve_memories_by_type_returns_the_logs(corpus):
    storage, _notes, logs, _pages = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, memory_type=RUN_LOG_TYPE
    )
    hashes = {m["content_hash"] for m in response["memories"]}
    assert len(hashes) == LIMIT
    assert hashes <= logs


async def test_retrieve_memories_by_type_finds_a_log_whose_tags_were_replaced(corpus):
    # A tag-only edit keeps the type, so a type search must not rely on the tag.
    storage, _notes, logs, _pages = corpus
    edited = sorted(logs)[0]
    ok, message = await storage.update_memory_metadata(edited, {"tags": ["reviewed"]})
    assert ok, message

    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=len(logs), memory_type=RUN_LOG_TYPE
    )
    assert {m["content_hash"] for m in response["memories"]} == logs


async def test_retrieve_memories_by_type_finds_a_log_that_other_memories_outrank(
    cloudflare_storage, d1, monkeypatch
):
    # The type filter must run on the whole Vectorize page: here 60 notes rank
    # ahead of the one log, whose tags were edited, which is more than
    # retrieve_memories over-fetches for n_results=1 (51 rows).
    storage, notes, logs, _pages = await _corpus(cloudflare_storage, monkeypatch, log_count=1)
    now = time.time()
    crowd = [
        await _store(storage, f"Crowd {i}: the consolidation schedule moved",
                     "note", ["decision-log"], now - 7200 - i)
        for i in range(60)
    ]
    (log,) = logs
    ok, message = await storage.update_memory_metadata(log, {"tags": ["reviewed"]})
    assert ok, message
    ranked = crowd + [log] + sorted(notes)
    # Wrap the corpus' request, which serves D1 and ranks its own page.
    earlier = storage._retry_request

    async def request(method, url, **kwargs):
        if url == f"{storage.vectorize_url}/query":
            top_k = kwargs["json"]["topK"]
            matches = [
                {"id": h, "score": 0.99 - rank * 0.001}
                for rank, h in enumerate(ranked[:top_k])
            ]
            return Mock(json=Mock(return_value={"success": True, "result": {"matches": matches}}))
        return await earlier(method, url, **kwargs)

    monkeypatch.setattr(storage, "_retry_request", request)
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=1, memory_type=RUN_LOG_TYPE
    )
    assert [m["content_hash"] for m in response["memories"]] == [log]


@pytest.mark.parametrize("tag", [RUN_LOG_TAG, "horizon:daily"])
async def test_retrieve_memories_by_a_run_log_tag_returns_the_logs(corpus, tag):
    storage, _notes, logs, _pages = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, tags=[tag]
    )
    hashes = {m["content_hash"] for m in response["memories"]}
    assert len(hashes) == LIMIT
    assert hashes <= logs


async def test_retrieve_memories_by_a_note_tag_returns_the_notes(corpus):
    storage, notes, _logs, _pages = corpus
    response = await MemoryService(storage).retrieve_memories(
        QUERY, n_results=LIMIT, tags=["decision-log"]
    )
    assert {m["content_hash"] for m in response["memories"]} == notes


async def test_listing_still_returns_the_logs(corpus):
    storage, _notes, logs, _pages = corpus
    by_type = await storage.get_all_memories(memory_type=RUN_LOG_TYPE)
    assert _hashes(by_type) == logs


async def test_a_full_page_of_logs_comes_back_short_and_warns(
    cloudflare_storage, d1, monkeypatch, caplog
):
    # The accepted limit: logs that fill the whole 100-neighbour page leave no
    # room for the notes behind them. The result is short and says why.
    storage, _notes, _logs, _pages = await _corpus(
        cloudflare_storage, monkeypatch, log_count=_VECTORIZE_MAX_TOPK
    )
    with caplog.at_level(logging.WARNING, logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.retrieve(QUERY, n_results=LIMIT)

    assert results == []
    assert any(
        "recall may be incomplete" in record.getMessage()
        and f"{_VECTORIZE_MAX_TOPK} hidden from search" in record.getMessage()
        for record in caplog.records
    )


async def test_a_full_page_of_logs_leaves_semantic_recall_short_and_warns(
    cloudflare_storage, d1, monkeypatch, caplog
):
    # recall() hits the same limit as retrieve() and says so the same way.
    storage, _notes, _logs, _pages = await _corpus(
        cloudflare_storage, monkeypatch, log_count=_VECTORIZE_MAX_TOPK
    )
    with caplog.at_level(logging.WARNING, logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.recall(QUERY, n_results=LIMIT)

    assert results == []
    assert any(
        "recall may be incomplete" in record.getMessage()
        and f"{_VECTORIZE_MAX_TOPK} hidden from search" in record.getMessage()
        for record in caplog.records
    )


async def test_a_full_page_of_logs_costs_retrieve_one_d1_read(
    cloudflare_storage, d1, monkeypatch
):
    # Run log retention keeps 50 per node, so two nodes can fill the page.
    # The page is one D1 read; no log costs a request of its own.
    storage, _notes, _logs, _pages = await _corpus(
        cloudflare_storage, monkeypatch, log_count=_VECTORIZE_MAX_TOPK
    )
    d1.statements.clear()

    assert await storage.retrieve(QUERY, n_results=LIMIT) == []
    assert len(d1.statements) == 1
    assert d1.statements[0].startswith("WITH page AS")


async def test_tagged_retrieve_loads_tags_only_for_the_rows_it_returns(corpus, d1):
    storage, _notes, logs, _pages = corpus
    d1.statements.clear()

    results = await storage.retrieve(QUERY, n_results=LIMIT, tags=[RUN_LOG_TAG])

    assert len(results) == LIMIT and _hashes(results) <= logs
    # One page read, then one tag load per returned row. The tag filter
    # itself runs in the page read, and the extra matches are only counted.
    assert len(d1.statements) == 1 + LIMIT
    assert results[0].debug_info["retrieval"]["truncated_to_n_results"] == 12 - LIMIT


async def test_the_page_read_leaves_hidden_rows_content_out(corpus):
    storage, notes, logs, _pages = corpus
    hidden = await storage._load_rows_by_vector_id(list(logs), hide_search_hidden=True)
    assert set(hidden) == logs
    assert all(row["search_hidden"] == 1 and row["content"] == "" for row in hidden.values())
    assert all(row["metadata_json"] is None for row in hidden.values())

    shown = await storage._load_rows_by_vector_id(list(logs | notes))
    assert all(row["search_hidden"] == 0 and row["content"] for row in shown.values())


async def test_a_failed_page_read_fails_semantic_recall_instead_of_answering_by_time(
    corpus, d1, monkeypatch, caplog
):
    # Falling through to the time-only search would answer a semantic query
    # with the newest memories, as if they matched it.
    storage, _notes, _logs, _pages = corpus
    monkeypatch.setattr(
        storage, "_load_rows_by_vector_id", AsyncMock(side_effect=ValueError("D1 down"))
    )
    d1.statements.clear()

    with caplog.at_level(logging.ERROR, logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.recall(QUERY, n_results=LIMIT)

    assert results == []
    assert d1.statements == []
    assert any("Loading the matched memories" in r.getMessage() for r in caplog.records)
