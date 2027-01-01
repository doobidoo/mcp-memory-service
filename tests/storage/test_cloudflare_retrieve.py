import logging
import time
from unittest.mock import AsyncMock

import httpx
import pytest

from mcp_memory_service.consolidation.run_log import RUN_LOG_TYPE
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.cloudflare import CloudflareStorage, _VECTORIZE_MAX_TOPK
from mcp_memory_service.utils.hashing import generate_content_hash
from tests.storage import _cloudflare_fakes

# The fake D1 fixtures, from tests/storage/_cloudflare_fakes.py.
cloudflare_storage = _cloudflare_fakes.cloudflare_storage
d1 = _cloudflare_fakes.d1


async def test_retrieve_tag_filter_overfetches_vectorize_matches():
    matches = [{"id": "near", "score": 0.9}, {"id": "wanted", "score": 0.8}]
    memories = [
        Memory(content="near", content_hash="near", tags=["other"]),
        Memory(content="wanted", content_hash="wanted", tags=["wanted"]),
    ]
    storage = _storage_with_matches(matches, memories)

    results = await storage.retrieve("query", n_results=1, tags=["wanted"])

    assert storage._retry_request.call_args.kwargs["json"]["topK"] == 3
    assert [result.memory.content for result in results] == ["wanted"]


async def test_retrieve_clamps_topk_to_vectorize_limit():
    # Vectorize rejects topK > 100 outright. Queries ask for neither values
    # nor metadata, so the 100 cap applies; with tags the over-fetch is
    # n_results * 3, so any n_results >= 34 would send topK >= 101 and the
    # query would fail with a 4xx instead of returning results.
    storage = CloudflareStorage(
        api_token="token",
        account_id="account",
        vectorize_index="index",
        d1_database_id="database",
    )
    storage._generate_embedding = AsyncMock(return_value=[0.1, 0.2])
    storage._retry_request = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"success": True, "result": {"matches": []}},
        )
    )
    storage._persist_access_metadata = AsyncMock()

    await storage.retrieve("query", n_results=40, tags=["wanted"])

    assert storage._retry_request.call_args.kwargs["json"]["returnMetadata"] == "none"
    assert storage._retry_request.call_args.kwargs["json"]["topK"] == 100


async def test_retrieve_untagged_clamps_topk_to_vectorize_limit():
    # Without tags there is no over-fetch, but topK = n_results still crosses
    # the 100-result ceiling directly once n_results > 100.

    storage = CloudflareStorage(
        api_token="token",
        account_id="account",
        vectorize_index="index",
        d1_database_id="database",
    )
    storage._generate_embedding = AsyncMock(return_value=[0.1, 0.2])
    storage._retry_request = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"success": True, "result": {"matches": []}},
        )
    )
    storage._persist_access_metadata = AsyncMock()

    await storage.retrieve("query", n_results=120)

    assert storage._retry_request.call_args.kwargs["json"]["returnMetadata"] == "none"
    assert storage._retry_request.call_args.kwargs["json"]["topK"] == 100


async def test_recall_clamps_topk_to_vectorize_limit():
    # recall() sends its own Vectorize query with topK = n_results; anything
    # above 100 would be rejected with a 4xx.

    storage = CloudflareStorage(
        api_token="token",
        account_id="account",
        vectorize_index="index",
        d1_database_id="database",
    )
    storage._generate_embedding = AsyncMock(return_value=[0.1, 0.2])
    storage._retry_request = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"success": True, "result": {"matches": []}},
        )
    )

    await storage.recall("query", n_results=150)

    assert storage._retry_request.call_args.kwargs["json"]["returnMetadata"] == "none"
    assert storage._retry_request.call_args.kwargs["json"]["topK"] == 100


async def test_recall_keeps_the_search_text_out_of_info_logs(caplog):
    # The query is the user's search text. With LOG_LEVEL=INFO honoured in strict
    # mode, an INFO line carrying it would land in the service log.
    storage = CloudflareStorage(
        api_token="token",
        account_id="account",
        vectorize_index="index",
        d1_database_id="database",
    )
    storage._generate_embedding = AsyncMock(return_value=[0.1, 0.2])
    storage._retry_request = AsyncMock(
        return_value=httpx.Response(200, json={"success": True, "result": {"matches": []}})
    )

    with caplog.at_level(logging.INFO, logger="mcp_memory_service.storage.cloudflare"):
        await storage.recall("private search text", n_results=5)

    info = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert not any("private search text" in m for m in info)


@pytest.mark.parametrize("tags", [None, ["note"]], ids=["untagged", "tagged"])
async def test_windowed_search_is_not_crowded_out_by_older_matches(
    cloudflare_storage, d1, monkeypatch, tags
):
    # Vectorize cannot filter on time. Ten old memories rank ahead of the one
    # recent memory, more than limit=2 (or its tag over-fetch of 6) lets through,
    # so the window has to apply before the results are cut to the limit.
    storage = cloudflare_storage
    await storage._initialize_d1_schema()
    now = time.time()
    ranked = []
    for i in range(11):
        content = f"Sync hub decision {i}"
        age_days = 1 if i == 10 else 60
        memory = Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["note"],
            created_at=now - age_days * 86400,
        )
        ok, message = await storage.store(memory)
        assert ok, message
        ranked.append(memory.content_hash)
    d1_request = storage._retry_request

    async def request(method, url, **kwargs):
        if url != f"{storage.vectorize_url}/query":
            return await d1_request(method, url, **kwargs)
        page = ranked[:kwargs["json"]["topK"]]
        matches = [{"id": h, "score": 0.9 - n * 0.01} for n, h in enumerate(page)]
        body = {"success": True, "result": {"matches": matches}}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(storage, "_retry_request", request)
    monkeypatch.setattr(storage, "_persist_access_metadata", AsyncMock())

    response = await storage.search_memories(
        query="sync hub", time_expr="last 7 days", tags=tags, limit=2
    )
    assert "error" not in response, response.get("error")
    assert [m["content_hash"] for m in response["memories"]] == [ranked[-1]]

    (result,) = await storage.retrieve(
        "sync hub", n_results=2, tags=tags, start_time=now - 7 * 86400
    )
    assert result.debug_info["retrieval"]["dropped_outside_time_window"] == 10


def _storage_with_matches(matches, memories):
    storage = CloudflareStorage(
        api_token="token",
        account_id="account",
        vectorize_index="index",
        d1_database_id="database",
    )
    storage._generate_embedding = AsyncMock(return_value=[0.1, 0.2])
    storage._retry_request = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"success": True, "result": {"matches": matches}},
        )
    )
    # retrieve() reads the page's D1 rows in one query (#2117). The stub
    # answers it as the SQL would: a None memory has no live row in this
    # store, and the type and tag flags are computed from the memory.
    loaded = {
        match["id"]: memory for match, memory in zip(matches, memories) if memory is not None
    }

    async def load_rows(vector_ids, store=None, hide_search_hidden=False, tags=None, memory_type=None):
        return {
            vector_id: {
                "vector_id": vector_id,
                "search_hidden": int(
                    hide_search_hidden and loaded[vector_id].memory_type == RUN_LOG_TYPE
                ),
                "tag_match": int(not tags or any(t in loaded[vector_id].tags for t in tags)),
                "type_match": int(not memory_type or loaded[vector_id].memory_type == memory_type),
            }
            for vector_id in vector_ids
            if vector_id in loaded
        }

    async def load_memory(row):
        return loaded[row["vector_id"]]

    storage._load_rows_by_vector_id = AsyncMock(side_effect=load_rows)
    storage._load_memory_from_row = AsyncMock(side_effect=load_memory)
    storage._persist_access_metadata = AsyncMock()
    return storage


async def test_retrieve_surfaces_recall_ceiling_when_tag_filter_page_is_full(caplog):
    # #1236: with tags, n_results=40 wants 120 neighbours but Vectorize caps the
    # query at 100. If the page comes back full, a tagged memory sitting beyond
    # the 100th neighbour is unreachable, and the caller must be able to tell
    # this truncated result apart from complete recall.
    matches = [{"id": f"m{i}", "score": 0.9 - i * 0.001} for i in range(100)]
    memories = [
        Memory(content=f"m{i}", content_hash=f"m{i}", tags=["wanted" if i == 7 else "other"])
        for i in range(100)
    ]
    storage = _storage_with_matches(matches, memories)

    with caplog.at_level("WARNING", logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.retrieve("query", n_results=40, tags=["wanted"])

    assert [r.memory.content for r in results] == ["m7"]
    info = results[0].debug_info["retrieval"]
    assert info == {
        "neighbour_ceiling": 100,
        "n_results": 40,
        "candidates_wanted": 120,
        "candidates_requested": 100,
        "candidates_returned": 100,
        "candidates_not_loaded": 0,
        "dropped_by_tag_filter": 99,
        "dropped_as_hidden_type": 0,
        "dropped_by_type_filter": 0,
        "truncated_to_n_results": 0,
        "results_returned": 1,
        "neighbour_ceiling_reached": True,
        "recall_may_be_incomplete": True,
    }
    assert any("recall may be incomplete" in rec.getMessage() for rec in caplog.records)


async def test_retrieve_reports_complete_recall_when_page_is_not_full():
    # A page shorter than topK means Vectorize had no more neighbours to give:
    # the tag filter saw every vector, so recall is complete and nothing warns.
    matches = [{"id": "near", "score": 0.9}, {"id": "wanted", "score": 0.8}]
    memories = [
        Memory(content="near", content_hash="near", tags=["other"]),
        Memory(content="wanted", content_hash="wanted", tags=["wanted"]),
    ]
    storage = _storage_with_matches(matches, memories)

    results = await storage.retrieve("query", n_results=1, tags=["wanted"])

    info = results[0].debug_info["retrieval"]
    assert info["candidates_wanted"] == 3
    assert info["candidates_requested"] == 3
    assert info["candidates_returned"] == 2
    assert info["dropped_by_tag_filter"] == 1
    assert info["neighbour_ceiling_reached"] is False
    assert info["recall_may_be_incomplete"] is False


async def test_retrieve_untagged_exact_page_is_complete_but_clamped_is_not():
    # Untagged, n_results=100 asks for exactly the ceiling: a full page is exactly
    # what was asked for. n_results=120 is clamped to 100, so a full page hides
    # twenty neighbours the caller asked for.
    matches = [{"id": f"m{i}", "score": 0.9} for i in range(100)]
    memories = [Memory(content=f"m{i}", content_hash=f"m{i}") for i in range(100)]

    exact = await _storage_with_matches(matches, memories).retrieve("query", n_results=100)
    assert exact[0].debug_info["retrieval"]["neighbour_ceiling_reached"] is True
    assert exact[0].debug_info["retrieval"]["recall_may_be_incomplete"] is False

    clamped = await _storage_with_matches(matches, memories).retrieve("query", n_results=120)
    assert clamped[0].debug_info["retrieval"]["candidates_wanted"] == 120
    assert clamped[0].debug_info["retrieval"]["candidates_requested"] == 100
    assert clamped[0].debug_info["retrieval"]["recall_may_be_incomplete"] is True


async def test_retrieve_warns_when_tag_filter_starves_to_zero_at_the_ceiling(caplog):
    # The worst case: every one of the 100 nearest neighbours fails the tag
    # filter. There is no result to carry debug_info, so the log is the only
    # place the truncation can be seen.
    matches = [{"id": f"m{i}", "score": 0.9} for i in range(100)]
    memories = [Memory(content=f"m{i}", content_hash=f"m{i}", tags=["other"]) for i in range(100)]
    storage = _storage_with_matches(matches, memories)

    with caplog.at_level("WARNING", logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.retrieve("query", n_results=5, tags=["wanted"])

    assert results == []
    warning = next(rec for rec in caplog.records if "recall may be incomplete" in rec.getMessage())
    assert "100-neighbour ceiling" in warning.getMessage()


async def test_retrieve_full_page_with_enough_tag_matches_is_complete(caplog):
    # A full page at the ceiling is only a problem when the tag filter leaves
    # fewer than n_results. Every neighbour beyond the 100th ranks below every
    # one of the 100 returned, so when at least n_results survive the filter the
    # first n_results are the true top matches: complete recall, and no warning.
    matches = [{"id": f"m{i}", "score": 0.9 - i * 0.001} for i in range(100)]
    memories = [Memory(content=f"m{i}", content_hash=f"m{i}", tags=["wanted"]) for i in range(100)]
    storage = _storage_with_matches(matches, memories)

    with caplog.at_level("WARNING", logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.retrieve("query", n_results=40, tags=["wanted"])

    assert len(results) == 40
    info = results[0].debug_info["retrieval"]
    assert info["candidates_requested"] == 100
    assert info["neighbour_ceiling_reached"] is True
    assert info["truncated_to_n_results"] == 60
    assert info["results_returned"] == 40
    assert info["recall_may_be_incomplete"] is False
    assert not any("recall may be incomplete" in rec.getMessage() for rec in caplog.records)


async def test_retrieve_full_page_boundary_at_exactly_n_results():
    # Exactly n_results survivors is still complete; one fewer is not.
    matches = [{"id": f"m{i}", "score": 0.9 - i * 0.001} for i in range(100)]

    def memories(survivors):
        return [
            Memory(content=f"m{i}", content_hash=f"m{i}", tags=["wanted" if i < survivors else "other"])
            for i in range(100)
        ]

    exact = await _storage_with_matches(matches, memories(40)).retrieve("query", n_results=40, tags=["wanted"])
    assert len(exact) == 40
    assert exact[0].debug_info["retrieval"]["dropped_by_tag_filter"] == 60
    assert exact[0].debug_info["retrieval"]["recall_may_be_incomplete"] is False

    short = await _storage_with_matches(matches, memories(39)).retrieve("query", n_results=40, tags=["wanted"])
    assert len(short) == 39
    assert short[0].debug_info["retrieval"]["recall_may_be_incomplete"] is True


async def test_vectorize_queries_request_no_metadata_and_keep_topk_at_100():
    # returnMetadata="all" would drop the Vectorize topK cap from 100 back to
    # 50. Nothing on the query path reads match metadata (the loader keys on
    # the match id and the D1 vector_id column), so any query asking for
    # metadata again would silently halve the ceiling: this guard fails first.
    assert _VECTORIZE_MAX_TOPK == 100

    for query in (
        lambda storage: storage.retrieve("query", n_results=5),
        lambda storage: storage.recall("query", n_results=5),
    ):
        storage = CloudflareStorage(
            api_token="token",
            account_id="account",
            vectorize_index="index",
            d1_database_id="database",
        )
        storage._generate_embedding = AsyncMock(return_value=[0.1, 0.2])
        storage._retry_request = AsyncMock(
            return_value=httpx.Response(
                200,
                json={"success": True, "result": {"matches": []}},
            )
        )
        storage._persist_access_metadata = AsyncMock()

        await query(storage)

        payload = storage._retry_request.call_args.kwargs["json"]
        assert payload["returnMetadata"] == "none"
        assert payload["returnValues"] is False
        assert payload["topK"] <= _VECTORIZE_MAX_TOPK


async def test_page_load_reads_by_vector_id_without_match_metadata():
    # Queries run with returnMetadata="none", so a match carries only an id
    # and a score. The page load must reach D1 through the indexed vector_id
    # column (store() writes memory.content_hash there and as the Vectorize
    # id) instead of the match metadata's content_hash. It also excludes
    # soft-deleted rows: every other read path does, and a survived Vectorize
    # deletion must not resurface a deleted memory.
    storage = CloudflareStorage(
        api_token="token",
        account_id="account",
        vectorize_index="index",
        d1_database_id="database",
    )
    row = {
        "id": 1,
        "vector_id": "hash-1",
        "content": "body",
        "content_hash": "hash-1",
        "memory_type": "standard",
        "created_at": 1000.0,
        "created_at_iso": "2026-01-01T00:00:00+00:00",
        "search_hidden": 0,
        "tag_match": 1,
    }
    storage._retry_request = AsyncMock(
        return_value=httpx.Response(
            200, json={"success": True, "result": [{"results": [row]}]}
        )
    )
    storage._load_memory_tags = AsyncMock(return_value=["wanted"])

    rows = await storage._load_rows_by_vector_id(["hash-1"])
    memory = await storage._load_memory_from_row(rows["hash-1"])

    assert memory.content_hash == "hash-1"
    assert memory.content == "body"
    assert memory.tags == ["wanted"]
    d1_payload = storage._retry_request.call_args.kwargs["json"]
    assert "m.vector_id IN (SELECT value FROM json_each(?))" in d1_payload["sql"]
    assert "m.deleted_at IS NULL" in d1_payload["sql"]
    assert d1_payload["params"] == ['["hash-1"]']


async def test_page_load_leaves_soft_deleted_rows_out(cloudflare_storage, d1):
    # _delete_vectorize_vector only logs a warning on failure, so delete()
    # tombstones the D1 row while the Vectorize vector survives. A later
    # match on that vector must hit the deleted_at guard and load nothing,
    # not reconstruct the deleted memory. Real SQL on the fake D1.
    await cloudflare_storage._initialize_d1_schema()
    memory = Memory(content="soon deleted", content_hash=generate_content_hash("soon deleted"))
    ok, message = await cloudflare_storage.store(memory)
    assert ok, message
    assert set(await cloudflare_storage._load_rows_by_vector_id([memory.content_hash])) == {
        memory.content_hash
    }

    ok, message = await cloudflare_storage.delete(memory.content_hash)
    assert ok, message
    assert d1.row(memory.content_hash)["deleted_at"] is not None

    assert await cloudflare_storage._load_rows_by_vector_id([memory.content_hash]) == {}


async def test_retrieve_named_store_asks_vectorize_for_the_whole_page():
    # #2061: Vectorize holds every store's vectors, so a small store's own
    # neighbours sit behind a big store's. topK = n_results would hand back
    # only the big store's vectors, each dropped by the confined D1 load.
    storage = _storage_with_matches([], [])

    await storage.retrieve("query", n_results=5, store="small")

    assert storage._retry_request.call_args.kwargs["json"]["topK"] == _VECTORIZE_MAX_TOPK


async def test_retrieve_untagged_asks_for_the_whole_page_but_loads_only_n_results():
    # Run logs are skipped on the D1 load and can be the nearest neighbours, so
    # an untagged query asks for the whole page (#2117). The loads still stop
    # once n_results survive: one page read, then tags for the five kept rows.
    for store in ("default", "all", None):
        matches = [{"id": f"m{i}", "score": 0.9 - i * 0.001} for i in range(20)]
        memories = [Memory(content=f"m{i}", content_hash=f"m{i}") for i in range(20)]
        storage = _storage_with_matches(matches, memories)

        results = await storage.retrieve("query", n_results=5, store=store)

        assert storage._retry_request.call_args.kwargs["json"]["topK"] == _VECTORIZE_MAX_TOPK
        assert [r.memory.content for r in results] == [f"m{i}" for i in range(5)]
        assert storage._load_memory_from_row.await_count == 5


async def test_retrieve_tagged_keeps_the_overfetch_query():
    # A tag filter is the explicit ask for run logs, so nothing is skipped and
    # the tagged query keeps its n_results * 3 page.
    storage = _storage_with_matches([], [])

    await storage.retrieve("query", n_results=5, tags=["wanted"])

    assert storage._retry_request.call_args.kwargs["json"]["topK"] == 15


async def test_retrieve_named_store_finds_its_memories_behind_another_stores():
    # 30 nearer vectors belong to the big store (load -> None), then the small
    # store's two. The small store must still return both.
    matches = [{"id": f"big{i}", "score": 0.9 - i * 0.001} for i in range(30)]
    matches += [{"id": f"small{i}", "score": 0.5 - i * 0.001} for i in range(2)]
    memories = [None] * 30 + [
        Memory(content=f"small{i}", content_hash=f"small{i}") for i in range(2)
    ]
    storage = _storage_with_matches(matches, memories)

    results = await storage.retrieve("query", n_results=5, store="small")

    assert [r.memory.content for r in results] == ["small0", "small1"]
    info = results[0].debug_info["retrieval"]
    assert info["candidates_not_loaded"] == 30
    assert info["recall_may_be_incomplete"] is False


async def test_retrieve_named_store_stops_loading_once_n_results_survive():
    matches = [{"id": f"m{i}", "score": 0.9 - i * 0.001} for i in range(100)]
    memories = [Memory(content=f"m{i}", content_hash=f"m{i}") for i in range(100)]
    storage = _storage_with_matches(matches, memories)

    results = await storage.retrieve("query", n_results=5, store="small")

    assert [r.memory.content for r in results] == [f"m{i}" for i in range(5)]
    assert storage._load_memory_from_row.await_count == 5
    assert results[0].debug_info["retrieval"]["recall_may_be_incomplete"] is False


async def test_retrieve_named_store_starved_at_the_ceiling_is_reported(caplog):
    # Even the whole page can be all another store's: the empty result must be
    # distinguishable from "nothing stored", in the log and in the counters.
    matches = [{"id": f"big{i}", "score": 0.9} for i in range(100)]
    storage = _storage_with_matches(matches, [None] * 100)

    with caplog.at_level("WARNING", logger="mcp_memory_service.storage.cloudflare"):
        results = await storage.retrieve("query", n_results=5, store="small")

    assert results == []
    warning = next(rec for rec in caplog.records if "recall may be incomplete" in rec.getMessage())
    assert "100 not loaded for this store" in warning.getMessage()
