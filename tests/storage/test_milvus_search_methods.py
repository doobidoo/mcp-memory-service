"""Unit tests for MilvusMemoryStorage search method overrides:
- retrieve_with_quality_boost
- recall_memory
- search_memories

Mock-based — no live Milvus server required.

Reference: https://github.com/doobidoo/mcp-memory-service/issues/888
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("pymilvus")
pytest.importorskip("sentence_transformers")

from mcp_memory_service.models.memory import Memory, MemoryQueryResult  # noqa: E402
from mcp_memory_service.storage.milvus import MilvusMemoryStorage  # noqa: E402


# -- Fixtures ----------------------------------------------------------------


def _make_storage(has_bm25: bool = True) -> MilvusMemoryStorage:
    """Return a MilvusMemoryStorage skipping __init__."""
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage.collection_name = "unit_test_collection"
    storage.embedding_dimension = 4
    storage.embedding_model_name = "test-model"
    storage.embedding_model = MagicMock()
    storage.embedding_model.encode = MagicMock(
        return_value=np.array([[0.1, 0.2, 0.3, 0.4]])
    )
    storage._initialized = True
    storage.client = MagicMock()
    storage._has_content_lower = True
    storage._has_agent_id = True
    storage._has_bm25 = has_bm25
    storage._has_access_collection = False
    storage._lock = None
    storage._call_client = AsyncMock()
    storage._generate_embedding = MagicMock(return_value=[0.1, 0.2, 0.3, 0.4])
    return storage


def _make_hit(
    content_hash: str = "h1",
    content: str = "test content",
    distance: float = 0.9,
    metadata: Optional[Dict[str, Any]] = None,
    created_at: Optional[float] = None,
    tags: str = ",test,",
) -> Dict[str, Any]:
    """Build a Milvus search hit."""
    now = time.time()
    return {
        "id": content_hash,
        "distance": distance,
        "content": content,
        "tags": tags,
        "memory_type": "note",
        "metadata": json.dumps(metadata or {}),
        "created_at": created_at or (now - 100),
        "updated_at": now - 50,
        "created_at_iso": None,
        "updated_at_iso": None,
    }


# -- retrieve_with_quality_boost ---------------------------------------------


class TestRetrieveWithQualityBoost:
    """Tests for native retrieve_with_quality_boost."""

    @pytest.mark.asyncio
    async def test_quality_boost_disabled_uses_plain_retrieve(self):
        """When quality_boost=False, delegates to retrieve directly."""
        storage = _make_storage()
        storage.retrieve = AsyncMock(return_value=[
            MemoryQueryResult(
                memory=Memory(content="c1", content_hash="h1", tags=["t"]),
                relevance_score=0.9,
                debug_info=None,
            )
        ])

        results = await storage.retrieve_with_quality_boost(
            "test query", n_results=5, quality_boost=False
        )

        assert len(results) == 1
        storage.retrieve.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("quality_boost", [False, True])
    async def test_store_accepted_positionally_and_passed_to_retrieve(self, quality_boost):
        """The override takes the base class's eighth argument, store, and forwards it."""
        storage = _make_storage()
        storage.retrieve = AsyncMock(return_value=[])

        await storage.retrieve_with_quality_boost(
            "test query", 5, None, quality_boost, 0.5, False, "work"
        )

        assert storage.retrieve.call_args.kwargs["store"] == "work"

    @pytest.mark.asyncio
    async def test_quality_boost_reranks_by_composite_score(self):
        """Results are reranked by composite (semantic + quality) score."""
        storage = _make_storage()

        # Item A: high semantic, low quality
        mem_a = Memory(content="a", content_hash="ha", tags=["t"],
                       metadata={"quality_score": 0.2})
        # Item B: low semantic, high quality
        mem_b = Memory(content="b", content_hash="hb", tags=["t"],
                       metadata={"quality_score": 0.95})

        storage.retrieve = AsyncMock(return_value=[
            MemoryQueryResult(memory=mem_a, relevance_score=0.9, debug_info=None),
            MemoryQueryResult(memory=mem_b, relevance_score=0.5, debug_info=None),
        ])

        results = await storage.retrieve_with_quality_boost(
            "test", n_results=2, quality_boost=True, quality_weight=0.7
        )

        # B should rank higher: 0.3*0.5 + 0.7*0.95 = 0.815
        # A: 0.3*0.9 + 0.7*0.2 = 0.41
        assert results[0].memory.content_hash == "hb"
        assert results[1].memory.content_hash == "ha"

    @pytest.mark.asyncio
    async def test_quality_boost_over_fetches_3x(self):
        """Retrieves 3x n_results for reranking pool."""
        storage = _make_storage()
        storage.retrieve = AsyncMock(return_value=[])

        await storage.retrieve_with_quality_boost(
            "test", n_results=5, quality_boost=True
        )

        call_args = storage.retrieve.call_args
        assert call_args[0][1] == 15  # 5 * 3

    @pytest.mark.asyncio
    async def test_invalid_quality_weight_raises(self):
        """quality_weight outside 0-1 raises ValueError."""
        storage = _make_storage()
        with pytest.raises(ValueError):
            await storage.retrieve_with_quality_boost(
                "test", quality_weight=1.5
            )


# -- recall_memory -----------------------------------------------------------


class TestRecallMemory:
    """Tests for native recall_memory with time expression parsing."""

    @pytest.mark.asyncio
    async def test_no_time_expression_uses_retrieve(self):
        """When no time expression in query, falls back to retrieve."""
        storage = _make_storage()
        storage.retrieve = AsyncMock(return_value=[
            MemoryQueryResult(
                memory=Memory(content="c1", content_hash="h1", tags=["t"]),
                relevance_score=0.8,
                debug_info=None,
            )
        ])

        results = await storage.recall_memory("python patterns", n_results=3)

        assert len(results) == 1
        assert results[0].content == "c1"

    @pytest.mark.asyncio
    async def test_with_time_expression_applies_filter(self):
        """Time expressions are parsed and used as Milvus filter."""
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", content="recent stuff", distance=0.85),
        ])

        with patch("mcp_memory_service.utils.time_parser.parse_time_expression") as mock_parse:
            mock_parse.return_value = (time.time() - 86400, time.time())
            results = await storage.recall_memory("what happened yesterday", n_results=5)

        assert len(results) == 1
        # Verify hybrid search was called with a time filter
        call_args = storage._run_hybrid_search.call_args
        filter_expr = call_args[0][2]  # third positional arg is tag_filter
        assert "created_at >=" in filter_expr

    @pytest.mark.asyncio
    async def test_not_initialized_returns_empty(self):
        """Returns empty list when not initialized."""
        storage = _make_storage()
        storage._initialized = False
        results = await storage.recall_memory("test")
        assert results == []


# -- search_memories ---------------------------------------------------------


class TestSearchMemories:
    """Tests for native search_memories with Milvus-pushed filters."""

    @pytest.mark.asyncio
    async def test_agent_id_none_searches_normally(self):
        """agent_id=None, which the MCP handler always passes, does not change the search (#1650)."""
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
        ])

        result = await storage.search_memories(query="test query", agent_id=None)

        assert "error" not in result
        assert result["total"] == 1
        storage._run_hybrid_search.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["semantic", "hybrid", "ranked"])
    async def test_agent_id_filter_is_pushed_before_vector_search(self, mode):
        """ANN and BM25 candidates are filtered by author before ranking."""
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
        ])

        result = await storage.search_memories(
            query="test query", mode=mode, agent_id="agent-a"
        )

        assert "error" not in result
        assert result["total"] == 1
        filter_expr = storage._run_hybrid_search.call_args.args[2]
        assert 'agent_id == "agent-a"' in filter_expr
        assert 'tags like "%,agent:agent-a,%"' in filter_expr

    @pytest.mark.asyncio
    async def test_agent_id_filter_escapes_scalar_and_tag_channels(self):
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[])

        from mcp_memory_service.storage.milvus_expr import escape_expr_value
        from mcp_memory_service.storage.shared import _escape_like

        author = 'ki%_ro"\\\\'
        await storage.search_memories(query="test query", agent_id=author)

        filter_expr = storage._run_hybrid_search.call_args.args[2]
        assert f'agent_id == "{escape_expr_value(author)}"' in filter_expr
        escaped_tag = escape_expr_value(_escape_like(f"agent:{author}"))
        assert f'tags like "%,{escaped_tag},%"' in filter_expr

    @pytest.mark.asyncio
    async def test_agent_id_filter_returns_rebuild_error_without_querying_legacy_collection(self):
        storage = _make_storage(has_bm25=True)
        storage._has_agent_id = False
        storage._run_hybrid_search = AsyncMock()

        result = await storage.search_memories(query="test query", agent_id="agent-a")

        assert "recreate the collection" in result["error"]
        assert result["memories"] == []
        assert result["total"] == 0
        storage._run_hybrid_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_invalid_mode_returns_error(self):
        """Invalid mode returns error dict."""
        storage = _make_storage()
        result = await storage.search_memories(query="test", mode="invalid")
        assert result["error"] is not None
        assert result["total"] == 0

    @pytest.mark.asyncio
    async def test_invalid_quality_boost_returns_error(self):
        """quality_boost outside 0-1 returns error."""
        storage = _make_storage()
        result = await storage.search_memories(query="test", quality_boost=2.0)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_semantic_mode_uses_hybrid_search(self):
        """Semantic mode with BM25 enabled uses hybrid search."""
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
        ])

        result = await storage.search_memories(query="test query", mode="semantic")

        assert result["total"] == 1
        storage._run_hybrid_search.assert_called_once()

    @pytest.mark.asyncio
    async def test_exact_mode_pushes_content_and_hidden_type_filter(self):
        """Exact mode runs one pushed-down query that also leaves hidden types out (#2117)."""
        storage = _make_storage()
        storage._query_memories = AsyncMock(return_value=[
            Memory(content="exact match", content_hash="h1", tags=["t"]),
        ])
        storage.get_by_exact_content = AsyncMock()

        result = await storage.search_memories(query="Exact_Match", mode="exact")

        assert result["total"] == 1
        filter_expr = storage._query_memories.call_args.kwargs["filter_expr"]
        assert MilvusMemoryStorage._search_visible_filter() in filter_expr
        assert 'content_lower like "%exact\\\\_match%"' in filter_expr
        storage.get_by_exact_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_exact_mode_pushes_agent_filter_with_content_filter(self):
        storage = _make_storage()
        storage._query_memories = AsyncMock(return_value=[
            Memory(content="exact match", content_hash="h1", tags=["t"]),
        ])

        result = await storage.search_memories(
            query="Exact_Match", mode="exact", agent_id="agent-a"
        )

        assert result["total"] == 1
        filter_expr = storage._query_memories.call_args.kwargs["filter_expr"]
        assert 'agent_id == "agent-a"' in filter_expr
        assert 'tags like "%,agent:agent-a,%"' in filter_expr
        assert 'content_lower like "%exact\\\\_match%"' in filter_expr

    @pytest.mark.asyncio
    async def test_exact_legacy_content_scan_forwards_agent_filter(self):
        storage = _make_storage()
        storage._has_content_lower = False
        storage.get_all_memories = AsyncMock(return_value=[
            Memory(content="exact match", content_hash="h1", tags=["t"]),
        ])

        result = await storage.search_memories(
            query="Exact", mode="exact", agent_id="agent-a"
        )

        assert result["total"] == 1
        assert storage.get_all_memories.call_args.kwargs["agent_id"] == "agent-a"

    @pytest.mark.asyncio
    async def test_time_filter_pushed_to_milvus(self):
        """Time filters are pushed as Milvus filter expressions."""
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.85),
        ])

        await storage.search_memories(
            query="test", after="2026-01-01", before="2026-06-01"
        )

        filter_expr = storage._run_hybrid_search.call_args.args[2]
        assert "created_at >=" in filter_expr
        assert "created_at <=" in filter_expr

    @pytest.mark.asyncio
    async def test_tag_filter_pushed_to_milvus(self):
        """Tag filters are pushed as Milvus like expressions."""
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.85, tags=",python,"),
        ])

        result = await storage.search_memories(
            query="test", tags=["python"]
        )

        call_args = storage._run_hybrid_search.call_args
        filter_expr = call_args[0][2]
        assert "like" in filter_expr.lower() or "tags" in filter_expr.lower()

    @pytest.mark.asyncio
    async def test_time_only_search_scans_filter_newest_first(self):
        """Time-only search (no query) scans the filter, skips vector search,
        and returns the newest matches first (#1782)."""
        storage = _make_storage()
        now = time.time()
        # Rows come back in scan order, oldest first, as Milvus returns them.
        storage._iterate_all_rows = AsyncMock(return_value=[
            {"id": f"h{age}", "content": f"c{age}", "tags": ",test,", "memory_type": "note",
             "metadata": "{}", "created_at": now - age * 60, "updated_at": now - age * 60,
             "created_at_iso": None, "updated_at_iso": None}
            for age in (30, 20, 10)
        ])

        result = await storage.search_memories(
            query=None, after="2026-01-01", limit=2
        )

        assert [m["content_hash"] for m in result["memories"]] == ["h10", "h20"]
        assert "created_at >=" in storage._iterate_all_rows.call_args[0][0]
        storage._call_client.assert_not_called()

    @pytest.mark.asyncio
    async def test_time_only_scan_pushes_agent_filter(self):
        storage = _make_storage()
        storage._query_memories = AsyncMock(return_value=[])

        result = await storage.search_memories(
            query=None, after="2026-01-01", agent_id="agent-a"
        )

        assert "error" not in result
        filter_expr = storage._query_memories.call_args.kwargs["filter_expr"]
        assert 'agent_id == "agent-a"' in filter_expr
        assert 'tags like "%,agent:agent-a,%"' in filter_expr

    @pytest.mark.asyncio
    async def test_time_only_search_pushes_as_of_into_the_scan_filter(self):
        """as_of bounds the scan itself (#1782 review).

        The result is sliced newest first. If as_of were only applied after the
        slice, a filter matching more than the slice of rows newer than as_of
        would keep only those, and the as_of post-filter would then drop them
        all, hiding the older matches that should be returned.
        """
        storage = _make_storage()
        storage._iterate_all_rows = AsyncMock(return_value=[])

        await storage.search_memories(query=None, tags=["test"], as_of="2026-01-01")

        scan_filter = storage._iterate_all_rows.call_args[0][0]
        assert "created_at <=" in scan_filter
        assert "tags like" in scan_filter

    @pytest.mark.asyncio
    async def test_time_only_search_reconnects_lite_after_channel_death(self, monkeypatch):
        """A Milvus Lite channel that died while idle gets one reconnect and the
        scan is retried, as single RPCs already do in _call_client (#1782 review).

        Before, the error escaped the iterator and search_memories returned an
        empty successful result, and every later search failed the same way.
        """
        import mcp_memory_service.storage.milvus as milvus_module  # inline import: patched per test

        storage = _make_storage()
        storage.uri = "milvus-test.db"
        storage.token = None
        storage._is_lite = True
        storage._write_lock = asyncio.Lock()

        dead_iterator = MagicMock()
        dead_iterator.next.side_effect = ValueError("Cannot invoke RPC on closed channel!")
        dead_client = MagicMock()
        dead_client.query_iterator.return_value = dead_iterator

        now = time.time()
        row = {"id": "h1", "content": "c1", "tags": ",test,", "memory_type": "note",
               "metadata": "{}", "created_at": now - 60, "updated_at": now - 60,
               "created_at_iso": None, "updated_at_iso": None}
        recovered_iterator = MagicMock()
        recovered_iterator.next.side_effect = [[row], []]
        recovered_client = MagicMock()
        recovered_client.query_iterator.return_value = recovered_iterator

        storage.client = dead_client
        client_factory = MagicMock(return_value=recovered_client)
        monkeypatch.setattr(milvus_module, "MilvusClient", client_factory)

        result = await storage.search_memories(query=None, after="2026-01-01")

        assert [m["content_hash"] for m in result["memories"]] == ["h1"]
        assert storage.client is recovered_client
        client_factory.assert_called_once_with(uri=storage.uri)

    @pytest.mark.asyncio
    async def test_iterator_scan_does_not_reconnect_on_other_errors(self, monkeypatch):
        """Only the Lite dead-channel signature triggers a reconnect."""
        import mcp_memory_service.storage.milvus as milvus_module  # inline import: patched per test

        storage = _make_storage()
        storage.uri = "milvus-test.db"
        storage.token = None
        storage._is_lite = True
        storage._write_lock = asyncio.Lock()
        iterator = MagicMock()
        iterator.next.side_effect = RuntimeError("iterator exploded")
        storage.client = MagicMock()
        storage.client.query_iterator.return_value = iterator
        client_factory = MagicMock()
        monkeypatch.setattr(milvus_module, "MilvusClient", client_factory)

        with pytest.raises(RuntimeError, match="iterator exploded"):
            await storage._iterate_all_rows("created_at >= 0")
        client_factory.assert_not_called()

    @pytest.mark.asyncio
    async def test_include_debug_adds_debug_info(self):
        """include_debug=True adds debug section to response."""
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
        ])

        result = await storage.search_memories(
            query="test", include_debug=True
        )

        assert "debug" in result
        assert "milvus_filter" in result["debug"]

    @pytest.mark.asyncio
    async def test_superseded_filtered_by_default(self):
        """Superseded memories are filtered out by default."""
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", metadata={"superseded_by": "winner"}),
            _make_hit(content_hash="h2", metadata={}),
        ])

        result = await storage.search_memories(query="test")

        assert result["total"] == 1
        assert result["memories"][0]["content_hash"] == "h2"

    @pytest.mark.asyncio
    async def test_include_superseded_true(self):
        """include_superseded=True returns superseded memories."""
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", metadata={"superseded_by": "winner"}),
            _make_hit(content_hash="h2", metadata={}),
        ])

        result = await storage.search_memories(query="test", include_superseded=True)

        assert result["total"] == 2

    @pytest.mark.asyncio
    async def test_not_initialized_returns_error(self):
        """Returns error when not initialized."""
        storage = _make_storage()
        storage._initialized = False
        result = await storage.search_memories(query="test")
        assert "error" in result

    # -- ranked mode (regression for ranking_weights kwarg, commit b4d2723a) --

    @pytest.mark.asyncio
    async def test_ranking_weights_kwarg_accepted(self):
        """Passing ranking_weights must not raise TypeError.

        Regression: base.search_memories grew a ranking_weights param in
        b4d2723a (#1028) but the Milvus override was not updated, so the
        handler's unconditional ranking_weights=... passthrough crashed every
        Milvus search with 'unexpected keyword argument'.
        """
        storage = _make_storage()
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
        ])

        # Even in semantic mode (handler always passes ranking_weights) this
        # must succeed rather than TypeError.
        result = await storage.search_memories(
            query="test", mode="semantic", ranking_weights={"semantic": 0.5}
        )

        assert result["total"] == 1
        assert "error" not in result

    @pytest.mark.asyncio
    async def test_ranked_mode_accepted(self):
        """ranked mode is a valid mode and returns results."""
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
            _make_hit(content_hash="h2", distance=0.7),
        ])

        result = await storage.search_memories(query="test query", mode="ranked")

        assert result["mode"] == "ranked"
        assert "error" not in result
        assert result["total"] == 2

    @pytest.mark.asyncio
    async def test_ranked_mode_applies_multi_signal_rerank(self):
        """ranked mode invokes apply_ranked_rerank on the candidate pool."""
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9),
        ])

        with patch(
            "mcp_memory_service.reasoning.ranked_search.apply_ranked_rerank"
        ) as mock_rerank:
            mock_rerank.side_effect = lambda results, weights=None: results
            result = await storage.search_memories(query="test", mode="ranked")

        mock_rerank.assert_called_once()
        assert result["total"] == 1

    @pytest.mark.asyncio
    async def test_ranked_mode_requires_query(self):
        """ranked mode without query returns an error."""
        storage = _make_storage()
        result = await storage.search_memories(query=None, mode="ranked")
        assert "error" in result
        assert result["total"] == 0

    @pytest.mark.asyncio
    async def test_ranked_mode_pushes_tag_filter_to_milvus(self):
        """ranked mode still pushes tag/time filters server-side.

        Milvus applies filters at search time (combined_filter), unlike the
        base class which over-fetches then post-filters. This guards that
        ranked mode does not bypass the filter expression.
        """
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[
            _make_hit(content_hash="h1", distance=0.9, tags=",python,"),
        ])

        result = await storage.search_memories(
            query="test", mode="ranked", tags=["python"]
        )

        assert result["mode"] == "ranked"
        assert "error" not in result
        # filter expression (3rd positional arg) must carry the tag clause
        call_args = storage._run_hybrid_search.call_args
        filter_expr = call_args[0][2]
        assert "like" in filter_expr.lower() or "tags" in filter_expr.lower()

    @pytest.mark.asyncio
    async def test_ranked_mode_over_fetches_3x(self):
        """ranked mode over-fetches a larger candidate pool before reranking.

        Mirrors quality_boost's 3x over-fetch so the multi-signal rerank has
        enough candidates to reorder (fetch_limit = limit * 3).
        """
        storage = _make_storage(has_bm25=True)
        storage._run_hybrid_search = AsyncMock(return_value=[])
        # capture the fetch_n passed to _retrieve_fetch_limit
        captured = {}
        orig = storage._retrieve_fetch_limit

        def _spy(fetch_limit, combined_filter):
            captured["fetch_limit"] = fetch_limit
            return orig(fetch_limit, combined_filter)

        storage._retrieve_fetch_limit = _spy

        await storage.search_memories(query="test", mode="ranked", limit=10)

        assert captured["fetch_limit"] == 30  # 10 * 3
