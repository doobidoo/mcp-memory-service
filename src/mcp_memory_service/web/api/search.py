# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Search endpoints for the HTTP interface.

Provides semantic search, tag-based search, and time-based recall functionality.
"""

import logging
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import Any, List, Literal, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import AwareDatetime, BaseModel, Field, ValidationError, model_validator

from ...models.memory import Memory, MemoryQueryResult
from ...services.memory_service import MemoryService
from ...storage.base import MemoryStorage

# OAuth config no longer needed - auth is always enabled
from ...utils.time_parser import parse_time_expression
from ..dependencies import get_memory_service, get_storage
from ..sse import create_search_completed_event, sse_manager
from .memories import MemoryResponse, memory_to_response
from .store_scope import resolve_store

# Constants
_TIME_SEARCH_CANDIDATE_POOL_SIZE = 100  # Number of candidates to retrieve for time filtering (reduced for performance)

# OAuth authentication imports
from ..oauth.middleware import (
    AuthenticationResult,
    require_store_read,
    get_current_user,
)

router = APIRouter()
logger = logging.getLogger(__name__)


from ...compat import _sanitize_log_value

# Request Models
class SemanticSearchRequest(BaseModel):
    """Request model for semantic similarity search."""
    query: str = Field(..., description="The search query for semantic similarity")
    n_results: int = Field(default=10, ge=1, le=100, description="Maximum number of results to return")
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Minimum similarity score")
    quality_boost: bool = Field(default=False, description="Enable quality-boosted reranking using AI quality scores")
    quality_weight: float = Field(default=0.3, ge=0.0, le=1.0, description="Weight for quality score in reranking (0.0-1.0)")
    store: str = Field(default="default", description="Target store partition (default: 'default'). Use 'all' for every store.")
    include_superseded: bool = Field(default=False, description="Include memories superseded by newer contradicting memories. Superseded results carry status/superseded_by/superseded_at fields.")
    as_of: Optional[str] = Field(
        None,
        description="Point-in-time query (issue #1724): return what was known at this moment. ISO date/datetime, 'YYYY', or 'YYYY-MM' (period evaluated at its last second).",
    )
    mode: Literal["semantic", "hybrid", "exact"] = Field(
        default="semantic",
        description="'semantic' (meaning), 'hybrid' (meaning plus keywords) "
        "or 'exact' (literal text)",
    )
    after: Optional[Union[AwareDatetime, date]] = Field(
        None,
        union_mode="left_to_right",  # midnight with an offset is no day
        description="Only memories created on or after this day (YYYY-MM-DD, "
        "server time zone) or this time (ISO datetime with offset)",
    )
    before: Optional[Union[AwareDatetime, date]] = Field(
        None,
        union_mode="left_to_right",  # midnight with an offset is no day
        description="Only memories created before this day (YYYY-MM-DD, "
        "server time zone) or this time (ISO datetime with offset)",
    )

    @property
    def is_plain(self) -> bool:
        """True for a search by meaning alone, with no dates."""
        return self.mode == "semantic" and self.after is None and self.before is None

    @model_validator(mode="after")
    def _needs_query_or_period(self) -> "SemanticSearchRequest":
        has_period = self.after is not None or self.before is not None
        if self.query.strip() or self.is_plain:
            return self
        if self.mode == "semantic" and has_period:
            return self
        raise ValueError("query is required for this mode")


class TagSearchRequest(BaseModel):
    """Request model for tag-based search."""
    tags: List[str] = Field(..., description="List of tags to search for (ANY match)")
    match_all: bool = Field(default=False, description="If true, memory must have ALL tags; if false, ANY tag")
    time_filter: Optional[str] = Field(None, description="Optional natural language time filter (e.g., 'last week', 'yesterday')")
    limit: Optional[int] = Field(
        None,
        ge=1,
        le=100,
        description="Maximum number of results to return, newest first. total_found still counts every match. Default: no limit",
    )
    store: str = Field(default="default", description="Target store partition (default: 'default'). Use 'all' for every store.")


class TimeSearchRequest(BaseModel):
    """Request model for time-based search."""
    query: str = Field(..., description="Natural language time query (e.g., 'last week', 'yesterday')")
    n_results: int = Field(default=10, ge=1, le=100, description="Maximum number of results to return")
    semantic_query: Optional[str] = Field(None, description="Optional semantic query for relevance filtering within time range")
    store: str = Field(default="default", description="Target store partition (default: 'default'). Use 'all' for every store.")


# Response Models
class SearchResult(BaseModel):
    """Individual search result with similarity score."""
    memory: MemoryResponse
    similarity_score: Optional[float] = Field(None, description="Similarity score (0-1, higher is more similar)")
    relevance_reason: Optional[str] = Field(None, description="Why this result was included")
    # Issue #1724: point-in-time status flags (populated when
    # include_superseded=true).
    status: Optional[str] = Field(None, description="'current' or 'superseded'")
    superseded_by: Optional[str] = Field(None, description="Content hash of the replacing memory")
    superseded_at: Optional[float] = Field(None, description="Unix timestamp when superseded")


class SearchResponse(BaseModel):
    """Response model for search operations."""
    results: List[SearchResult]
    total_found: int
    query: str
    search_type: str
    processing_time_ms: Optional[float] = None


def memory_query_result_to_search_result(
    query_result: MemoryQueryResult,
    include_status: bool = False,
    as_of_ts: Optional[float] = None,
) -> SearchResult:
    """Convert MemoryQueryResult to SearchResult format.

    include_status (issue #1724): attach the 'current'/'superseded' status
    flag plus superseded_by/superseded_at when the caller passed
    include_superseded=true. The status is evaluated at as_of when given:
    a supersede that happened after as_of still shows 'current'.
    """
    import time as _time  # inline import: keep optional dependencies lazy

    sup_by = query_result.superseded_by
    sup_at = query_result.superseded_at
    status = None
    if include_status:
        query_ts = as_of_ts if as_of_ts is not None else _time.time()
        is_superseded = bool(sup_by) and (sup_at is None or sup_at <= query_ts)
        status = "superseded" if is_superseded else "current"
    return SearchResult(
        memory=memory_to_response(query_result.memory),
        similarity_score=query_result.relevance_score,
        relevance_reason=f"Semantic similarity: {query_result.relevance_score:.3f}" if query_result.relevance_score else None,
        status=status,
        superseded_by=sup_by if include_status else None,
        superseded_at=sup_at if include_status else None,
    )


def memory_to_search_result(memory: Memory, reason: str = None) -> SearchResult:
    """Convert Memory to SearchResult format."""
    return SearchResult(
        memory=memory_to_response(memory),
        similarity_score=None,
        relevance_reason=reason
    )


def _matched_tags_reason(
    memory_tags: list[str],
    requested_tags: list[str],
    match_type: str,
    tag_key: Callable[[str], str],
) -> str:
    """Format matched tags using the active storage backend's comparison."""
    wanted = {tag_key(tag) for tag in requested_tags}
    matched = dict.fromkeys(tag for tag in memory_tags if tag_key(tag) in wanted)
    return f"Tags match ({match_type}): {', '.join(matched)}"


def _search_result_to_plugin_row(result: SearchResult) -> dict[str, Any]:
    """Flatten an HTTP result to the shared retrieval-plugin row shape."""
    row = result.memory.model_dump()
    row["similarity_score"] = result.similarity_score
    row["relevance_reason"] = result.relevance_reason
    # Issue #1724: the status flags live on SearchResult, not MemoryResponse,
    # so they must ride along explicitly or the round trip drops them.
    row["status"] = result.status
    row["superseded_by"] = result.superseded_by
    row["superseded_at"] = result.superseded_at
    return row


def _plugin_row_to_search_result(row: dict[str, Any]) -> SearchResult:
    """Restore the HTTP response shape after retrieval plugins have run."""
    return SearchResult(
        memory=MemoryResponse(**row),
        similarity_score=row.get("similarity_score"),
        relevance_reason=row.get("relevance_reason"),
        status=row.get("status"),
        superseded_by=row.get("superseded_by"),
        superseded_at=row.get("superseded_at"),
    )


async def _apply_retrieve_plugins(
    memory_service: MemoryService,
    query: str,
    results: list[SearchResult],
) -> list[SearchResult]:
    """Expose the final HTTP result rows to the shared retrieval hook."""
    rows = [_search_result_to_plugin_row(result) for result in results]
    rows = await memory_service.apply_retrieve_plugins(query, rows)
    restored = []
    for row in rows:
        try:
            restored.append(_plugin_row_to_search_result(row))
        except ValidationError:
            # PluginRegistry.fire already keeps a broken plugin from taking
            # retrieval down; a row it hands back must not do so one step later.
            logger.warning(
                "Dropping malformed retrieval-plugin row %s",
                _sanitize_log_value(row.get("content_hash")),
            )
    return restored


# Memory.to_dict() flattens the memory into one level and search_memories() adds
# to it. These keys are not metadata and must not come back as such.
_NOT_METADATA = {"tags", "similarity_score", "debug_info"}
# Added only with include_superseded; otherwise such a key is the memory's own.
_LINEAGE = {"status", "superseded_by", "superseded_at", "superseded_at_iso"}


def _row_to_query_result(row: dict[str, Any], with_lineage: bool) -> MemoryQueryResult:
    """Rebuild the result object from a search_memories() row."""
    added = _NOT_METADATA | _LINEAGE if with_lineage else _NOT_METADATA
    fields = {k: v for k, v in row.items() if k not in added}
    lineage = row if with_lineage else {}
    return MemoryQueryResult(
        memory=Memory.from_dict(fields),
        relevance_score=row["similarity_score"],
        superseded_by=lineage.get("superseded_by"),
        superseded_at=lineage.get("superseded_at"),
    )


def _last_moment_before(end: Union[date, datetime]) -> str:
    """search_memories() includes its end, so name the microsecond before it."""
    if not isinstance(end, datetime):
        end = datetime.combine(end, time.min).astimezone()
    return (end - timedelta(microseconds=1)).isoformat()


async def _find(
    storage: MemoryStorage,
    request: SemanticSearchRequest,
    limit: int,
    as_of: Optional[float],
) -> List[MemoryQueryResult]:
    """Run the search in the requested mode, limited to the requested days."""
    store = resolve_store(request.store)
    if request.is_plain:
        return await storage.retrieve(
            query=request.query,
            n_results=limit,
            store=store,
            include_superseded=request.include_superseded,
            as_of=as_of,
        )
    found = await storage.search_memories(
        query=request.query.strip() or None,
        mode=request.mode,
        after=request.after and request.after.isoformat(),
        before=request.before and _last_moment_before(request.before),
        limit=limit,
        include_superseded=request.include_superseded,
        store=store,
        as_of=request.as_of,
    )
    if found.get("error"):
        raise RuntimeError(found["error"])
    return [
        _row_to_query_result(row, request.include_superseded)
        for row in found["memories"]
    ]


@router.post("/search", response_model=SearchResponse, tags=["search"])
async def semantic_search(
    request: SemanticSearchRequest,
    storage: MemoryStorage = Depends(get_storage),
    memory_service: MemoryService = Depends(get_memory_service),
    user: AuthenticationResult = Depends(get_current_user)
):
    """
    Perform semantic similarity search on memory content.

    Uses vector embeddings to find memories with similar meaning to the query,
    even if they don't share exact keywords. ``mode`` adds keyword matches
    ('hybrid') or asks for literal text only ('exact'). ``after`` and ``before``
    limit the days; with one of them a semantic search needs no query.

    When quality_boost=True, results are reranked using a composite score:
    composite = (1 - quality_weight) * semantic_score + quality_weight * quality_score

    This surfaces high-quality memories that may have slightly lower semantic match.
    """
    import time  # inline import: keep optional dependencies lazy
    start_time = time.time()

    # Per-store read gate (store is in the request body).
    user.require_store_scope("read", resolve_store(request.store))

    # Issue #1724: point-in-time query. Invalid as_of fails the request.
    as_of_ts = None
    if request.as_of is not None:
        from ...utils.time_parser import parse_as_of
        try:
            as_of_ts = parse_as_of(request.as_of)
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid as_of value: {e}. Use YYYY, YYYY-MM, or an ISO date/datetime.",
            )

    try:
        # Over-fetch if quality boost is enabled (3x to ensure good reranking pool)
        fetch_limit = request.n_results * 3 if request.quality_boost else request.n_results

        # Perform semantic search using the storage layer
        query_results = await _find(storage, request, fetch_limit, as_of_ts)
        search_type = (
            "semantic_quality_boost" if request.quality_boost else request.mode
        )

        # Filter by similarity threshold if specified
        if request.similarity_threshold is not None:
            query_results = [
                result for result in query_results
                if result.relevance_score and result.relevance_score >= request.similarity_threshold
            ]

        # Apply quality-boosted reranking if enabled
        if request.quality_boost and query_results:
            qw = request.quality_weight
            sw = 1.0 - qw

            # Calculate composite scores and rerank
            for result in query_results:
                semantic_score = result.relevance_score or 0.5
                quality_score = result.memory.metadata.get('quality_score', 0.5)
                result._composite_score = sw * semantic_score + qw * quality_score

            # Sort by composite score (descending)
            query_results.sort(key=lambda r: getattr(r, '_composite_score', 0), reverse=True)

            # Take top N after reranking
            query_results = query_results[:request.n_results]


        # Convert to search results
        search_results = []
        for result in query_results:
            search_result = memory_query_result_to_search_result(
                result,
                include_status=request.include_superseded,
                as_of_ts=as_of_ts,
            )
            # Include composite score in reason if quality boost was used
            if request.quality_boost and hasattr(result, '_composite_score'):
                quality_score = result.memory.metadata.get('quality_score', 0.5)
                search_result.relevance_reason = (
                    f"Composite: {result._composite_score:.3f} "
                    f"(semantic: {result.relevance_score:.3f}, quality: {quality_score:.3f})"
                )
            search_results.append(search_result)

        search_results = await _apply_retrieve_plugins(
            memory_service, request.query, search_results
        )
        processing_time = (time.time() - start_time) * 1000

        # Broadcast SSE event for search completion
        try:
            event = create_search_completed_event(
                query=request.query,
                search_type=search_type,
                results_count=len(search_results),
                processing_time_ms=processing_time
            )
            await sse_manager.broadcast_event(event)
        except Exception:
            logger.warning("Failed to broadcast search_completed event")

        return SearchResponse(
            results=search_results,
            total_found=len(search_results),
            query=request.query,
            search_type=search_type,
            processing_time_ms=processing_time
        )

    except Exception:
        logger.error("Semantic search failed")
        raise HTTPException(status_code=500, detail="Search operation failed. Please try again.")


def _apply_tag_time_filter(
    memories: List[Memory], start: Optional[float], end: Optional[float]
) -> List[Memory]:
    """Keep memories since ``start``, or up to ``end`` when there is no start.

    ``time_filter`` means "since" on this route: "yesterday" includes today. Only
    "before ..." and "until ..." have no start.
    """
    if start is None and end is None:
        return memories
    low, high = (start, float("inf")) if start is not None else (0.0, end)
    return [
        m for m in memories
        if m.created_at is not None and low <= m.created_at <= high
    ]


@router.post("/search/by-tag", response_model=SearchResponse, tags=["search"])
async def tag_search(
    request: TagSearchRequest,
    storage: MemoryStorage = Depends(get_storage),
    memory_service: MemoryService = Depends(get_memory_service),
    user: AuthenticationResult = Depends(get_current_user)
):
    """
    Search memories by tags with optional time filtering.

    Finds memories that contain any of the specified tags (OR search) or
    all of the specified tags (AND search) based on the match_all parameter.

    Optionally filters by time range using natural language expressions like
    'last week', 'yesterday', 'this month', etc.
    """
    import time  # inline import: keep optional dependencies lazy
    start_time = time.time()

    # Per-store read gate (store is in the request body).
    user.require_store_scope("read", resolve_store(request.store))

    try:
        if not request.tags:
            raise HTTPException(status_code=400, detail="At least one tag must be specified")

        # Parse time filter if provided
        time_start = time_end = None
        if request.time_filter:
            time_start, time_end = parse_time_expression(request.time_filter)

        # Use the same store-scoped memory path as list/search. The legacy
        # storage.search_by_tag() query has no partition filter.
        memories = await storage.get_all_memories(
            store=resolve_store(request.store),
            tags=request.tags,
            tag_match="all" if request.match_all else "any",
            exclude_pending=True,  # search surface: hide possibly-stale vectors (ADR-0016)
            include_superseded=False,  # search surface: current versions only (#1803)
        )
        memories = _apply_tag_time_filter(memories, time_start, time_end)

        # Convert to search results
        match_type = "ALL" if request.match_all else "ANY"
        search_results = [
            memory_to_search_result(
                memory,
                reason=_matched_tags_reason(
                    memory.tags, request.tags, match_type, storage.listing_tag_key
                ),
            )
            for memory in memories
        ]

        # Build query string with time filter info if present
        query_string = f"Tags: {', '.join(request.tags)} ({match_type})"
        if request.time_filter:
            query_string += f" | Time: {request.time_filter}"
        search_results = await _apply_retrieve_plugins(
            memory_service, query_string, search_results
        )
        # total_found counts every row the plugins kept, so a client can tell when it
        # got a page. With a limit, the newest rows are kept: the plugins see every
        # match, so one that drops rows cannot leave the page short, and the rows are
        # put back in date order, so one that re-sorts by score cannot swap an older
        # memory in.
        total_found = len(search_results)
        if request.limit is not None:
            search_results = sorted(
                search_results,
                key=lambda result: result.memory.created_at or 0,
                reverse=True,
            )[:request.limit]
        processing_time = (time.time() - start_time) * 1000

        # Broadcast SSE event for search completion
        try:
            event = create_search_completed_event(
                query=query_string,
                search_type="tag",
                results_count=len(search_results),
                processing_time_ms=processing_time
            )
            await sse_manager.broadcast_event(event)
        except Exception:
            logger.warning("Failed to broadcast search_completed event")

        return SearchResponse(
            results=search_results,
            total_found=total_found,
            query=query_string,
            search_type="tag",
            processing_time_ms=processing_time
        )

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Tag search failed")


@router.post("/search/by-time", response_model=SearchResponse, tags=["search"])
async def time_search(
    request: TimeSearchRequest,
    storage: MemoryStorage = Depends(get_storage),
    memory_service: MemoryService = Depends(get_memory_service),
    user: AuthenticationResult = Depends(get_current_user)
):
    """
    Search memories by time-based queries.

    Supports natural language time expressions like 'yesterday', 'last week',
    'this month', etc. Currently implements basic time filtering - full natural
    language parsing can be enhanced later.
    """
    import time  # inline import: keep optional dependencies lazy
    start_time = time.time()

    # Per-store read gate (store is in the request body).
    user.require_store_scope("read", resolve_store(request.store))

    try:
        # Parse time query using robust time_parser
        start_ts, end_ts = parse_time_expression(request.query)

        if start_ts is None and end_ts is None:
            raise HTTPException(
                status_code=400,
                detail=f"Could not parse time query: '{request.query}'. Try 'yesterday', 'last week', 'this month', etc."
            )

        # Retrieve memories within time range (with larger candidate pool if semantic query provided)
        candidate_pool_size = _TIME_SEARCH_CANDIDATE_POOL_SIZE if request.semantic_query else request.n_results
        semantic_query = request.semantic_query.strip() if request.semantic_query else ""
        scope = resolve_store(request.store)

        # One storage call serves both shapes. ``recall()`` is the method whose
        # contract is "time-windowed retrieval, semantically ranked when a query
        # is given", and every backend applies the window inside its own query:
        # sqlite-vec filters within the KNN, Milvus adds a created_at filter,
        # Cloudflare builds a D1 WHERE clause, hybrid forwards to its primary.
        # ``retrieve()`` only honours start_time/end_time on some backends, which
        # made a semantic by-time search return nothing whenever out-of-window
        # neighbours filled the candidate pool.
        query_results = await storage.recall(
            query=semantic_query or None,
            n_results=candidate_pool_size,
            start_timestamp=start_ts,
            end_timestamp=end_ts,
            store=scope,
        )

        # Safety net: never surface a memory outside the requested window, even if
        # a backend accepts the bounds without applying them.
        query_results = [
            result for result in query_results
            if (start_ts is None or (result.memory.created_at or 0) >= start_ts)
            and (end_ts is None or (result.memory.created_at or 0) <= end_ts)
        ]

        # If semantic query was provided, results are already ranked by relevance
        # Otherwise, sort by recency (newest first)
        if not semantic_query:
            query_results.sort(key=lambda r: r.memory.created_at or 0.0, reverse=True)

        # Limit results
        filtered_memories = query_results[:request.n_results]

        # Convert to search results
        search_results = [
            memory_query_result_to_search_result(result)
            for result in filtered_memories
        ]

        # Update relevance reason for time-based results
        for result in search_results:
            result.relevance_reason = f"Time match: {request.query}"

        search_results = await _apply_retrieve_plugins(
            memory_service, semantic_query or request.query, search_results
        )
        processing_time = (time.time() - start_time) * 1000

        return SearchResponse(
            results=search_results,
            total_found=len(search_results),
            query=request.query,
            search_type="time",
            processing_time_ms=processing_time
        )

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Time search failed")


@router.get("/search/similar/{content_hash}", response_model=SearchResponse, tags=["search"])
async def find_similar(
    content_hash: str,
    n_results: int = Query(default=10, ge=1, le=100, description="Number of similar memories to find"),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    memory_service: MemoryService = Depends(get_memory_service),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Find memories similar to a specific memory identified by its content hash.

    Uses the content of the specified memory as a search query to find
    semantically similar memories.
    """
    import time  # inline import: keep optional dependencies lazy
    start_time = time.time()

    try:
        # Look up the target memory directly by its hash
        scope = resolve_store(store)
        target_memory = await storage.get_by_hash(content_hash, store=scope)
        if not target_memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        # Use the target memory's content to find similar memories
        similar_results = await storage.retrieve(
            query=target_memory.content,
            n_results=n_results + 1,  # +1 because the original will be included
            store=scope,
        )

        # Filter out the original memory
        filtered_results = [
            result for result in similar_results
            if result.memory.content_hash != content_hash
        ][:n_results]

        # Convert to search results
        search_results = [
            memory_query_result_to_search_result(result)
            for result in filtered_results
        ]
        search_results = await _apply_retrieve_plugins(
            memory_service, target_memory.content, search_results
        )

        processing_time = (time.time() - start_time) * 1000

        return SearchResponse(
            results=search_results,
            total_found=len(search_results),
            query=f"Similar to: {target_memory.content[:50]}...",
            search_type="similar",
            processing_time_ms=processing_time
        )

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Similar search failed")
