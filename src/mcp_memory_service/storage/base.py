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
MCP Memory Service
Copyright (c) 2024 Heinrich Krupp
Licensed under the MIT License. See LICENSE file in the project root for full license text.
"""
import asyncio
import logging
import string
import time
from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Optional, Dict, Any, Sequence, Tuple, Set
from datetime import datetime, timezone, timedelta, date
from ..compat import _sanitize_log_value
from ..models.memory import Memory, MemoryQueryResult
from ..models.ontology import SEARCH_HIDDEN_TYPES

logger = logging.getLogger(__name__)

_ASCII_LOWER_TABLE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def _without_search_hidden(results: list[MemoryQueryResult]) -> list[MemoryQueryResult]:
    """Drop search-hidden types (#2117) from a path that reads without a limit.

    The exact and time-only searches load every match and truncate afterwards,
    so dropping here, before the truncation, still fills the limit.
    """
    return [r for r in results if r.memory.memory_type not in SEARCH_HIDDEN_TYPES]


def _matches_tag_filter(
    memory_tags: list[str] | None, tags: list[str], tag_match: str
) -> bool:
    """Whether a memory's tags satisfy a tag filter, ignoring letter case.

    The SQL tag filters use ``LIKE``, which ignores case, and the MCP tools
    lowercase the tags they are asked for. Stored tags can still be mixed-case
    (document ingestion keeps them as typed), so a plain ``in`` here would drop
    memories the SQL filters find. ``delete_memories()`` and the backends'
    ``delete_by_tags()`` use it too, so a dry run lists what the delete removes.
    """
    present = {tag.lower() for tag in memory_tags or []}
    found = (isinstance(tag, str) and tag.strip().lower() in present for tag in tags)
    return all(found) if tag_match == "all" else any(found)


def _filter_fallback_tags(
    results: list[MemoryQueryResult],
    query: Optional[str],
    fallback_tags: Optional[list[str]],
) -> list[MemoryQueryResult]:
    """Intersect a tag-only fallback's results with any query-derived tag."""
    if not query and fallback_tags:
        return [
            result for result in results
            if _matches_tag_filter(result.memory.tags, fallback_tags, "any")
        ]
    return results


class StorageError(RuntimeError):
    """A read could not be carried out, as opposed to finding nothing.

    Raised by ``SqliteVecMemoryStorage.retrieve()`` when the backend is not
    initialized, has no embedding model, cannot embed the query, or fails
    during the query. An empty result (``[]``) means the search ran and
    matched nothing. Issue #1467.
    """


class EmbeddingModelMismatchError(RuntimeError):
    """Exception raised when embedding models between local and remote storage don't match."""

    def __init__(self, message: str, local_model: Optional[str] = None, remote_model: Optional[str] = None):
        super().__init__(message)
        self.local_model = local_model
        self.remote_model = remote_model


# What resolve_conflict(only_if_open=True) returns when the pair is no longer open.
CONFLICT_CHANGED = "The conflict was dismissed or resolved since it was listed"


class UntaggedCountChanged(RuntimeError):
    """Raised when the untagged set is no longer the size the caller confirmed.

    ``delete-untagged`` is guarded by a confirmation count, and the count and
    the delete are two awaits apart: another request can strip the last tag
    off a memory in between, which would widen the delete past what the user
    agreed to. The backends re-check the size where the rows are selected for
    deletion - inside the connection lock and the transaction on SQLite - and
    raise this before anything is written.
    """

    def __init__(self, expected: int, actual: int):
        super().__init__(
            f"Untagged memory count changed from {expected} to {actual} before the delete"
        )
        self.expected = expected
        self.actual = actual


class RecreateRefused(str):
    """The (False, message) string store()/store_batch() return when ``recreate=False``
    met a delete on record for the content_hash (#1560).

    It *is* the plain message of the ``Tuple[bool, str]`` storage contract — a direct
    caller that only logs or prints sees text — and it also carries the delete the
    caller would have overridden, so entry points that answer structurally (REST 409,
    MCP plain-text refusal) read attributes instead of parsing the text.

    Attributes:
        event_id: ``event_id`` of the dominant delete on record (what ADR-0012 v2 would
            have stamped as ``recreate_of``).
        hlc: the delete's ``[hlc_physical, hlc_logical, agent_id]`` anchor
            (``recreate_of_hlc``). ``hlc_physical`` is epoch milliseconds.
        deleted_at: ISO-8601 UTC timestamp derived from ``hlc_physical``.
    """

    event_id: str
    hlc: list
    deleted_at: str

    def __new__(cls, event_id: str, hlc, *, flag_name: str = "recreate=True"):
        anchor = list(hlc) if hlc is not None else []
        physical = int(anchor[0] or 0) if anchor else 0
        deleted_at = datetime.fromtimestamp(physical / 1000, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        text = (
            f"Not stored: this content was deleted on {deleted_at} "
            f"(delete event {event_id}); pass {flag_name} to bring it back"
        )
        obj = super().__new__(cls, text)
        obj.event_id = event_id
        obj.hlc = anchor
        obj.deleted_at = deleted_at
        return obj

    def as_dict(self) -> Dict[str, Any]:
        return {"event_id": self.event_id, "hlc": self.hlc, "deleted_at": self.deleted_at}


def recreate_kwargs(storage: Any, recreate: Optional[bool]) -> Dict[str, bool]:
    """Keyword arguments that forward ``recreate`` (#1560) to ``storage.store()``.

    The flag is forwarded only when there is something to forward (``recreate`` is
    not ``None``) **and** the backend says it can act on it
    (``supports_recreate_refusal`` is ``True``). Every other backend — a third-party
    ``MemoryStorage`` written before #1560, a test double with the previous
    signature, a backend that keeps no delete record — receives exactly the call it
    received before and is never handed a keyword it does not know.
    """
    if recreate is None or getattr(storage, "supports_recreate_refusal", False) is not True:
        return {}
    return {"recreate": recreate}


class MemoryStorage(ABC):
    """Abstract base class for memory storage implementations."""

    @property
    @abstractmethod
    def max_content_length(self) -> Optional[int]:
        """
        Maximum content length supported by this storage backend.

        Returns:
            Maximum number of characters allowed in memory content, or None for unlimited.
            This limit is based on the underlying embedding model's token limits.
        """
        pass

    @property
    @abstractmethod
    def supports_chunking(self) -> bool:
        """
        Whether this backend supports automatic content chunking.

        Returns:
            True if the backend can store chunked memories with linking metadata.
        """
        pass

    @property
    def supports_capacity_monitoring(self) -> bool:
        """Backend monitors capacity limits (e.g. Cloudflare Vectorize). Default False."""
        return False

    @property
    def supports_recreate_refusal(self) -> bool:
        """Backend can refuse to re-create deleted content (``store(recreate=False)``,
        #1560) because it keeps a delete record to refuse against. Default False: the
        flag is then never forwarded to this backend (see ``recreate_kwargs``)."""
        return False

    @property
    def requires_metadata_normalization(self) -> bool:
        """Backend needs metadata normalized/compressed before store (e.g. Cloudflare). Default False."""
        return False

    @property
    def supports_delete_operations(self) -> bool:
        """Backend supports bulk date-range delete + drift listing (e.g. Cloudflare). Default False."""
        return False

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the storage backend."""
        pass

    @abstractmethod
    async def store(self, memory: Memory, skip_semantic_dedup: bool = False, store: Optional[str] = "default",
                    recreate: Optional[bool] = None) -> Tuple[bool, str]:
        """Store a memory. Returns (success, message).

        Args:
            memory: The Memory object to store.
            skip_semantic_dedup: If True, bypass semantic similarity check.
                Exact hash deduplication is always enforced.
            store: Target store partition (multi-store, #57 Phase 1). Backends
                that are not partitioned accept it and ignore it.
            recreate: What to do when the content_hash has a delete on record
                (ADR-0012 v2, #1560). ``None`` (default) keeps today's behaviour:
                purge the tombstone and stamp the create with ``recreate_of`` —
                direct callers (consolidation, ingestion, CLI, ``api/operations.py``)
                are unchanged. ``False`` refuses the write: no tombstone purge, no
                create event, and the message is a ``RecreateRefused`` naming the
                delete's event_id and HLC. ``True`` purges and stamps as ``None``
                does, but says so explicitly. Backends that keep no delete record
                accept the flag and have nothing to refuse.

        Note: the #57 change added `store` to every concrete backend and to all
        four call sites (`services/memory_service.py`, `server/handlers/documents.py`,
        `utils/document_processing.py`) but not to this declaration, so the
        interface understated its own contract while Milvus drifted the other way
        (#133).
        """
        pass

    async def store_batch(self, memories: List[Memory], recreate: Optional[bool] = None) -> List[Tuple[bool, str]]:
        """
        Store multiple memories in a single operation.

        Default implementation calls store() for each memory concurrently using asyncio.gather.
        Override this method in concrete storage backends to provide true batch operations
        for improved performance (e.g., single database transaction, bulk network request).

        Args:
            memories: List of Memory objects to store
            recreate: Same tri-state as ``store()`` (#1560); a refusal is per item.

        Returns:
            A list of (success, message) tuples, one for each memory in the batch.
        """
        if not memories:
            return []

        results = await asyncio.gather(
            *(self.store(memory, **recreate_kwargs(self, recreate)) for memory in memories),
            return_exceptions=True
        )

        # Process results to handle potential exceptions from gather
        final_results = []
        for res in results:
            if isinstance(res, Exception):
                # If a store operation failed with an exception, record it as a failure
                final_results.append((False, f"Failed to store memory: {res}"))
            else:
                final_results.append(res)
        return final_results

    @abstractmethod
    async def retrieve(self, query: str, n_results: int = 5, tags: Optional[List[str]] = None, min_confidence: float = 0.0, include_superseded: bool = False, start_time: Optional[float] = None, end_time: Optional[float] = None, store: Optional[str] = None, as_of: Optional[float] = None, memory_type: Optional[str] = None) -> List[MemoryQueryResult]:
        """Retrieve memories by semantic search.

        Args:
            query: The search query text.
            n_results: Maximum number of results to return.
            tags: Optional list of tags to filter by (match ANY tag).
                  When provided, the implementation should over-fetch
                  vector candidates and filter by tag at the SQL level.
            min_confidence: Minimum effective confidence score (0.0-1.0).
                  When > 0, stale memories below threshold are filtered out.
                  Default 0.0 disables filtering (backward compatible).
            as_of: Optional epoch seconds for a point-in-time query (issue
                  #1724): only memories with created_at <= as_of that had not
                  yet been superseded at as_of are returned. None disables.
            memory_type: Optional type to keep, applied in the query before
                  the limit, so rarer types are not crowded out by nearer
                  memories of other types. Asking for a search-hidden type
                  (#2117) returns it, whatever its tags.
        """
        pass

    async def get_conflicts(self) -> List[Dict[str, Any]]:
        """Return unresolved conflict pairs. Default: empty (no conflict support)."""
        return []

    async def resolve_conflict(
        self, winner_hash: str, loser_hash: str, only_if_open: bool = False
    ) -> Tuple[bool, str]:
        """Resolve a conflict. Default: not supported.

        With only_if_open the pair must still be an open conflict; otherwise
        nothing changes and the message is CONFLICT_CHANGED. For callers that act
        on an earlier get_conflicts() result.
        """
        return False, "Conflict resolution not supported by this backend"

    async def dismiss_conflict(self, hash_a: str, hash_b: str) -> Tuple[bool, str]:
        """Close a conflict that is not one. Default: not supported."""
        return False, "Conflict dismissal not supported by this backend"

    async def reconcile_conflict_tags(self, dry_run: bool = True) -> Dict[str, Any]:
        """Clear conflict:unresolved from current memories with no current partner (#1840).

        Default: not supported. Reported as such, not as a clean result.
        """
        return {"supported": False}

    async def retrieve_with_quality_boost(
        self,
        query: str,
        n_results: int = 10,
        tags: Optional[List[str]] = None,
        quality_boost: Optional[bool] = None,
        quality_weight: Optional[float] = None,
        include_superseded: bool = False,
        store: Optional[str] = "default",
        as_of: Optional[float] = None,
    ) -> List[MemoryQueryResult]:
        """
        Retrieve memories with optional quality-based reranking.

        This method enables quality-aware search that prioritizes high-quality memories
        in the results. It over-fetches candidates (3x) then reranks by a composite score
        combining semantic similarity and quality scores.

        Args:
            query: Search query
            n_results: Number of results to return
            tags: Optional list of tags to filter by (match ANY tag)
            quality_boost: Enable quality reranking (default from config)
            quality_weight: Weight for quality score 0.0-1.0 (default 0.3, meaning 30% quality, 70% semantic)

        Returns:
            List of MemoryQueryResult, reranked by quality if enabled

        Example:
            # Standard search (semantic similarity only)
            results = await storage.retrieve("python async", n_results=10)

            # Quality-boosted search (70% semantic + 30% quality)
            results = await storage.retrieve_with_quality_boost(
                "python async",
                n_results=10,
                quality_boost=True,
                quality_weight=0.3
            )
        """
        from ..config import MCP_QUALITY_BOOST_ENABLED, MCP_QUALITY_BOOST_WEIGHT

        # Get config defaults if not specified
        if quality_boost is None:
            quality_boost = MCP_QUALITY_BOOST_ENABLED
        if quality_weight is None:
            quality_weight = MCP_QUALITY_BOOST_WEIGHT

        # Validate quality_weight
        if not 0.0 <= quality_weight <= 1.0:
            raise ValueError(f"quality_weight must be 0.0-1.0, got {quality_weight}")

        if not quality_boost:
            # Standard retrieval, no reranking
            return await self.retrieve(query, n_results, tags=tags, include_superseded=include_superseded, store=store, as_of=as_of)

        # Quality-boosted retrieval
        # Step 1: Over-fetch (3x) to have pool for reranking
        oversample_factor = 3
        candidates = await self.retrieve(query, n_results * oversample_factor, tags=tags, include_superseded=include_superseded, store=store, as_of=as_of)

        if not candidates:
            return []

        # Step 2: Rerank by composite score
        semantic_weight = 1.0 - quality_weight

        for result in candidates:
            semantic_score = result.relevance_score  # Original similarity
            quality_score = result.memory.quality_score

            # Composite score
            result.relevance_score = (
                semantic_weight * semantic_score +
                quality_weight * quality_score
            )

            # Store components in debug_info for transparency
            if result.debug_info is None:
                result.debug_info = {}
            result.debug_info.update({
                'original_semantic_score': semantic_score,
                'quality_score': quality_score,
                'quality_weight': quality_weight,
                'semantic_weight': semantic_weight,
                'reranked': True
            })

        # Step 3: Resort by new composite score
        candidates.sort(key=lambda r: r.relevance_score, reverse=True)

        # Step 4: Return top N
        return candidates[:n_results]

    @abstractmethod
    async def search_by_tag(self, tags: List[str], time_start: Optional[float] = None, include_superseded: bool = True) -> List[Memory]:
        """Search memories by tags with optional time filtering.

        Args:
            tags: List of tags to search for
            time_start: Optional Unix timestamp (in seconds) to filter memories created after this time
            include_superseded: If False, leave out memories replaced by a newer
                version, as ``retrieve()`` does. Default True keeps every live
                row for internal callers (#1803)

        Returns:
            List of Memory objects matching the tag criteria and time filter
        """
        pass

    @abstractmethod
    async def search_by_tags(
        self,
        tags: List[str],
        operation: str = "AND",
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        include_pending: bool = False,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """Search memories by tags with AND/OR semantics and time range filtering.

        Args:
            tags: List of tag names to search for
            operation: "AND" (all tags must match) or "OR" (any tag matches)
            time_start: Optional Unix timestamp for inclusive range start
            time_end: Optional Unix timestamp for inclusive range end
            include_superseded: Same meaning as in ``search_by_tag`` (#1803)

        Returns:
            List of Memory objects matching the criteria
        """
        pass

    async def search_by_tag_chronological(self, tags: List[str], limit: int = None, offset: int = 0) -> List[Memory]:
        """
        Search memories by tags with chronological ordering (newest first).

        Args:
            tags: List of tags to search for
            limit: Maximum number of memories to return (None for all)
            offset: Number of memories to skip (for pagination)

        Returns:
            List of Memory objects ordered by created_at DESC
        """
        # Default implementation: use search_by_tag then sort
        memories = await self.search_by_tag(tags)
        memories.sort(key=lambda m: m.created_at or 0, reverse=True)

        # Apply pagination
        if offset > 0:
            memories = memories[offset:]
        if limit is not None:
            memories = memories[:limit]

        return memories

    @abstractmethod
    async def delete(self, content_hash: str, store: Optional[str] = None) -> Tuple[bool, str]:
        """Delete a memory by its hash. If store is given, scope deletion to that partition (#1465)."""
        pass

    async def delete_memory(self, content_hash: str) -> bool:
        """Delete a memory by hash, returning only success.

        The consolidator's storage protocol calls this when applying
        forgetting results; backends that only implement delete() get it here.
        """
        success, _ = await self.delete(content_hash)
        return success

    async def is_deleted(self, content_hash: str) -> bool:
        """
        Check if a memory has been soft-deleted (tombstone exists).

        Used by hybrid sync to prevent re-syncing memories that were
        intentionally deleted on this device.

        Args:
            content_hash: The content hash of the memory to check

        Returns:
            True if the memory was soft-deleted, False otherwise

        Note:
            Default implementation returns False (no soft-delete support).
            Override in backends that support tombstones (e.g., sqlite_vec).
        """
        return False

    async def list_content_hashes(self, include_deleted: bool = False) -> "Set[str]":
        """Return the set of content hashes (RFC #1304 Phase 1). Default delegates
        to get_all_content_hashes when present; backends without it return empty."""
        getter = getattr(self, 'get_all_content_hashes', None)
        if getter is not None:
            return await getter(include_deleted=include_deleted)
        return set()

    async def list_content_hashes_page(self, after_id: int = 0, limit: int = 1000, include_deleted: bool = False) -> "List[Tuple[int, str]]":
        """Cursor-paginated (id-based) list of (id, content_hash). Default returns []
        for backends without an efficient paginated listing."""
        return []

    async def health_probe(self) -> bool:
        """
        Report whether the backend is responding.

        Args:
            None

        Returns:
            True if the backend answered, False otherwise

        Note:
            The default asks get_stats(), which is fine for a local database but
            expensive for a remote one. Backends where counting rows costs money
            or quota should override this with a cheaper probe.
        """
        try:
            stats = await self.get_stats()
        except Exception:
            return False
        return stats.get("status") != "error" if isinstance(stats, dict) else bool(stats)

    async def purge_deleted(self, older_than_days: int = 30) -> int:
        """
        Permanently delete tombstones older than specified days.

        This should be called periodically to clean up old soft-deleted records
        after they have been synced to all devices.

        Args:
            older_than_days: Delete tombstones older than this many days (default 30)

        Returns:
            Number of tombstones permanently deleted

        Note:
            Default implementation returns 0 (no soft-delete support).
            Override in backends that support tombstones (e.g., sqlite_vec).
        """
        return 0

    async def delete_by_timeframe(self, start_date: date, end_date: date, tag: Optional[str] = None) -> Tuple[int, str]:
        """
        Delete memories within a specific date range.

        Args:
            start_date: Start date (inclusive)
            end_date: End date (inclusive)
            tag: Optional tag filter

        Returns:
            Tuple of (count, message)
        """
        raise NotImplementedError("Subclasses must implement delete_by_timeframe")

    async def delete_before_date(self, before_date: date, tag: Optional[str] = None) -> Tuple[int, str]:
        """
        Delete memories created before a specific date.

        Args:
            before_date: Date threshold (exclusive - memories before this date are deleted)
            tag: Optional tag filter

        Returns:
            Tuple of (count, message)
        """
        raise NotImplementedError("Subclasses must implement delete_before_date")

    @abstractmethod
    async def get_by_exact_content(self, content: str, store: Optional[str] = None) -> List[Memory]:
        """
        Retrieve memories by exact content match.

        Args:
            content: Exact content string to match

        Returns:
            List of Memory objects with matching content
        """
        raise NotImplementedError("Subclasses must implement get_by_exact_content")

    # Whether get_by_hash, delete and update_memory_metadata confine to
    # ``store``. True on sqlite_vec, hybrid, cloudflare and milvus; remote_http
    # sets it at runtime from the peer's ``store_scoped_access`` and refuses a
    # named store until then. A per-store credential is accepted only where
    # this is True (store_grant_target, require_store_scope). The default stays
    # False so a backend that has not said it confines is not trusted to.
    get_by_hash_is_store_scoped: bool = False

    @abstractmethod
    async def get_by_hash(self, content_hash: str, store: Optional[str] = None) -> Optional[Memory]:
        """
        Get a memory by its content hash using direct O(1) lookup.

        Args:
            content_hash: The content hash of the memory to retrieve

        Returns:
            Memory object if found, None otherwise
        """
        pass

    @abstractmethod
    async def delete_by_tag(self, tag: str) -> Tuple[int, str]:
        """Delete memories by tag. Returns (count_deleted, message)."""
        pass

    async def delete_by_tags(self, tags: List[str], store: Optional[str] = None) -> Tuple[int, str, List[str]]:
        """
        Delete memories matching ANY of the given tags.

        Default implementation calls delete_by_tag for each tag sequentially.
        Override in concrete implementations for better performance (e.g., single query with OR).

        Args:
            tags: List of tags - memories matching ANY tag will be deleted

        Returns:
            Tuple of (total_count_deleted, message, deleted_hashes)
            Note: Base implementation returns empty list for deleted_hashes since
            delete_by_tag doesn't track individual hashes. Override in concrete
            implementations to provide hash tracking.
        """
        if not tags:
            return 0, "No tags provided", []

        total_count = 0
        errors = []

        for tag in tags:
            try:
                count, message = await self.delete_by_tag(tag)
                total_count += count
                if "error" in message.lower() or "failed" in message.lower():
                    errors.append(f"{tag}: {message}")
            except Exception as e:
                errors.append(f"{tag}: {str(e)}")

        if errors:
            error_summary = "; ".join(errors[:3])  # Limit error details
            if len(errors) > 3:
                error_summary += f" (+{len(errors) - 3} more errors)"
            return total_count, f"Deleted {total_count} memories with partial failures: {error_summary}", []

        return total_count, f"Deleted {total_count} memories across {len(tags)} tag(s)", []

    async def delete_memories(
        self,
        content_hash: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        before: Optional[str] = None,
        after: Optional[str] = None,
        dry_run: bool = False,
        store: Optional[str] = "default",
    ) -> Dict[str, Any]:
        """
        Unified memory deletion with flexible filtering.

        This method consolidates all delete operations into a single flexible interface.
        Combines filters with AND logic for precise targeting.

        Args:
            content_hash: Specific memory hash to delete (ignores other filters if provided)
            tags: List of tags to filter by
            tag_match: "any" to match ANY tag, "all" to match ALL tags (default: "any").
                Both ignore letter case.
            before: Delete memories created before this ISO date (YYYY-MM-DD)
            after: Delete memories created after this ISO date (YYYY-MM-DD)
            dry_run: If True, preview deletions without executing (default: False)

        Returns:
            Dictionary with:
                - success: bool
                - deleted_count: int
                - deleted_hashes: List[str] (if dry_run, shows what would be deleted)
                - dry_run: bool
                - message: str

        Filter Logic:
            - If content_hash: Delete single memory (ignores other filters)
            - If tags: Filter by tags using tag_match mode
            - If before/after: Filter by time range
            - Multiple filters combine with AND logic
            - dry_run: Preview deletions without executing

        Examples:
            # Delete single memory
            await storage.delete_memories(content_hash="abc123")

            # Delete by tags (ANY match)
            await storage.delete_memories(tags=["temporary", "draft"])

            # Delete by tags (ALL match)
            await storage.delete_memories(tags=["archived", "old"], tag_match="all")

            # Delete by time range
            await storage.delete_memories(before="2024-01-01")
            await storage.delete_memories(after="2024-06-01", before="2024-12-31")

            # Combined filters
            await storage.delete_memories(tags=["cleanup"], before="2024-01-01")

            # Dry run preview
            await storage.delete_memories(tags=["test"], dry_run=True)
        """
        try:
            # Validate tag_match parameter
            if tag_match not in ("any", "all"):
                return {
                    "success": False,
                    "deleted_count": 0,
                    "deleted_hashes": [],
                    "dry_run": dry_run,
                    "error": f"Invalid tag_match: {tag_match}. Must be 'any' or 'all'"
                }

            # Case 1: Delete single memory by hash
            if content_hash:
                if dry_run:
                    # Check if memory exists
                    memory = await self.get_by_hash(content_hash, store=store)
                    if memory:
                        return {
                            "success": True,
                            "deleted_count": 1,
                            "deleted_hashes": [content_hash],
                            "dry_run": True,
                            "message": f"Would delete 1 memory with hash: {content_hash}"
                        }
                    else:
                        return {
                            "success": False,
                            "deleted_count": 0,
                            "deleted_hashes": [],
                            "dry_run": True,
                            "error": f"Memory not found: {content_hash}"
                        }

                # Execute deletion
                success, message = await self.delete(content_hash, store=store)
                return {
                    "success": success,
                    "deleted_count": 1 if success else 0,
                    "deleted_hashes": [content_hash] if success else [],
                    "dry_run": False,
                    "message": message if success else message,
                    "error": message if not success else None
                }

            # Case 2: No filters provided - error to prevent accidental mass deletion
            if not tags and not before and not after:
                return {
                    "success": False,
                    "deleted_count": 0,
                    "deleted_hashes": [],
                    "dry_run": dry_run,
                    "error": "At least one filter required (content_hash, tags, before, or after)"
                }

            # Case 3: Filter-based deletion (tags and/or time range)
            # Try optimized SQL-level filtering first (Issue #374 optimization)
            use_optimized = False
            filtered_memories = []

            # Check for optimized backend methods - SQL filtering is 30-280x faster
            if tags and not before and not after and tag_match == "any":
                # Optimized path: tag-only deletion with ANY match
                if hasattr(self, 'delete_by_tags') and not dry_run:
                    count, message, deleted_hashes = await self.delete_by_tags(tags, store=store)
                    return {
                        "success": count > 0,
                        "deleted_count": count,
                        "deleted_hashes": deleted_hashes,
                        "dry_run": False,
                        "message": message
                    }
                elif hasattr(self, 'get_memories_by_tags'):
                    # Use optimized query for dry_run
                    use_optimized = True
                    filtered_memories = await self.get_memories_by_tags(tags, match_mode="any")

            elif (before or after) and not tags:
                # Optimized path: time-only filtering (no tags)
                if hasattr(self, 'get_memories_by_time_range'):
                    use_optimized = True
                    from ..utils.time_parser import parse_boundary  # inline import
                    try:
                        # Convert date strings to timestamps
                        if after:
                            start_time = parse_boundary(after)
                        else:
                            start_time = 0.0

                        if before:
                            end_time = parse_boundary(before)
                        else:
                            end_time = datetime.now(timezone.utc).timestamp()

                        filtered_memories = await self.get_memories_by_time_range(
                            start_time=start_time,
                            end_time=end_time,
                            store=store
                        )
                    except ValueError as e:
                        return {
                            "success": False,
                            "deleted_count": 0,
                            "deleted_hashes": [],
                            "dry_run": dry_run,
                            "error": f"Invalid date format: {e}. Use YYYY-MM-DD"
                        }

            # Fallback: Load all memories and filter in Python (slower but always works)
            # NOTE: this is the DELETE path — keep the full listing (no exclude_pending).
            # Deletion must never skip pending rows (they would silently survive and reappear
            # in search after embedding repair). Pending exclusion belongs on SEARCH paths only.
            if not use_optimized:
                    from ..utils.time_parser import parse_boundary

                    start_time = None
                    end_time = None
                    if after:
                        try:
                            start_time = parse_boundary(after)
                        except ValueError as e:
                            return {
                                "success": False,
                                "deleted_count": 0,
                                "deleted_hashes": [],
                                "dry_run": dry_run,
                                "error": f"Invalid after date format: {after}. Use YYYY-MM-DD",
                            }
                    if before:
                        try:
                            end_time = parse_boundary(before)
                        except ValueError as e:
                            return {
                                "success": False,
                                "deleted_count": 0,
                                "deleted_hashes": [],
                                "dry_run": dry_run,
                                "error": f"Invalid before date format: {before}. Use YYYY-MM-DD",
                            }

                    all_memories = await self.get_all_memories(store=store)

                    for memory in all_memories:
                        # Tag filter
                        if tags and not _matches_tag_filter(memory.tags, tags, tag_match):
                            continue

                        # Time filters
                        created_at = memory.created_at
                        if created_at is None:
                            continue
                        if start_time is not None and created_at <= start_time:
                            continue
                        if end_time is not None and created_at >= end_time:
                            continue

                        # Memory passed all filters
                        filtered_memories.append(memory)

            # Dry run: return what would be deleted
            if dry_run:
                deleted_hashes = [m.content_hash for m in filtered_memories]
                return {
                    "success": True,
                    "deleted_count": len(filtered_memories),
                    "deleted_hashes": deleted_hashes,
                    "dry_run": True,
                    "message": f"Would delete {len(filtered_memories)} memories"
                }

            # Execute deletions
            deleted_count = 0
            deleted_hashes = []
            errors = []

            for memory in filtered_memories:
                try:
                    success, msg = await self.delete(memory.content_hash, store=store)
                    if success:
                        deleted_count += 1
                        deleted_hashes.append(memory.content_hash)
                    else:
                        errors.append(f"{memory.content_hash}: {msg}")
                except Exception as e:
                    errors.append(f"{memory.content_hash}: {str(e)}")

            # Build response
            if errors:
                error_summary = "; ".join(errors[:3])
                if len(errors) > 3:
                    error_summary += f" (+{len(errors) - 3} more errors)"
                return {
                    "success": deleted_count > 0,
                    "deleted_count": deleted_count,
                    "deleted_hashes": deleted_hashes,
                    "dry_run": False,
                    "message": f"Deleted {deleted_count} memories with {len(errors)} failures",
                    "error": error_summary
                }

            return {
                "success": True,
                "deleted_count": deleted_count,
                "deleted_hashes": deleted_hashes,
                "dry_run": False,
                "message": f"Successfully deleted {deleted_count} memories"
            }

        except Exception as e:
            return {
                "success": False,
                "deleted_count": 0,
                "deleted_hashes": [],
                "dry_run": dry_run,
                "error": f"Delete operation failed: {str(e)}"
            }

    @abstractmethod
    async def cleanup_duplicates(self) -> Tuple[int, str]:
        """Remove duplicate memories. Returns (count_removed, message)."""
        pass

    @abstractmethod
    async def update_memory_metadata(
        self,
        content_hash: str,
        updates: Dict[str, Any],
        preserve_timestamps: bool = True,
        store: Optional[str] = None,
        if_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Update memory metadata without recreating the entire memory entry.

        Args:
            content_hash: Hash of the memory to update
            updates: Dictionary of metadata fields to update
            preserve_timestamps: Whether to preserve original created_at timestamp
            store: Confine the update to this store; a memory in another store
                is reported as not found. ``None`` or ``"all"`` is unscoped.
            if_metadata: Apply the update only while each of these metadata
                keys still equals the given value (``None`` means the key is
                absent). When the check fails, nothing is written and the
                message is ``preconditions.failure_message(...)``. Backends
                that cannot evaluate the check together with the write must
                refuse with ``preconditions.UNSUPPORTED_MESSAGE`` and never
                apply the update unconditionally.

        Returns:
            Tuple of (success, message)

        Note:
            - Only metadata, tags, and memory_type can be updated
            - Content and content_hash cannot be modified
            - updated_at timestamp is always refreshed
            - created_at is preserved unless preserve_timestamps=False
        """
        pass

    async def update_memory(self, memory: Memory) -> bool:
        """
        Update an existing memory with new metadata, tags, and memory_type.

        Args:
            memory: Memory object with updated fields

        Returns:
            True if update was successful, False otherwise
        """
        updates = {
            'tags': memory.tags,
            'metadata': memory.metadata,
            'memory_type': memory.memory_type
        }
        success, _ = await self.update_memory_metadata(
            memory.content_hash,
            updates,
            preserve_timestamps=True
        )
        return success

    async def update_memories_batch(self, memories: List[Memory], preserve_timestamps: bool = False) -> List[bool]:
        """
        Update multiple memories in a batch operation.

        Default implementation calls update_memory() for each memory concurrently using asyncio.gather.
        Override this method in concrete storage backends to provide true batch operations
        for improved performance (e.g., single database transaction with multiple UPDATEs).

        Args:
            memories: List of Memory objects with updated fields
            preserve_timestamps: If True, do not advance updated_at for metadata-only changes (#605)

        Returns:
            List of success booleans, one for each memory in the batch
        """
        if not memories:
            return []

        results = await asyncio.gather(
            *(self.update_memory(memory) for memory in memories),
            return_exceptions=True
        )

        # Process results to handle potential exceptions from gather
        final_results = []
        for res in results:
            if isinstance(res, Exception):
                final_results.append(False)
            else:
                final_results.append(res)
        return final_results

    async def partial_references(
        self, hashes: set[str], store: Optional[str]
    ) -> list[dict]:
        """Return outgoing partial corrections, or none without graph support."""
        return []

    async def mark_superseded_batch(self, pairs: list[tuple[str, str]]) -> int:
        """Mark memories as superseded in a single batch operation.

        Args:
            pairs: List of (winner_hash, loser_hash) tuples. Each loser
                   will have its superseded_by set to the winner.

        Returns:
            Number of memories successfully marked.
        """
        # Default: no-op. Concrete backends override with real implementation.
        return 0

    async def prune_orphaned_graph_edges(self) -> int:
        """Delete graph edges whose memory is deleted or missing.

        Returns:
            Number of edges deleted. The default is 0, for backends that do
            not prune their graph.
        """
        return 0

    async def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics. Override for specific implementations."""
        return {
            "total_memories": 0,
            "storage_backend": self.__class__.__name__,
            "status": "operational"
        }

    async def get_all_tags(self) -> List[str]:
        """Get all unique tags in the storage. Override for specific implementations."""
        return []

    async def get_all_tags_with_counts(self, store: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all tags with their usage counts, ordered by count descending.

        Returns a list of ``{"tag": str, "count": int}``. Declared here because
        web/api/memories.py::get_tags calls it without a hasattr guard: while it
        was only an informal convention, the Milvus backend shipped without it
        and the Browse tab answered HTTP 501 (issue #213). Override it.
        """
        return []

    async def get_largest_memories(self, n: int = 10) -> List[Memory]:
        """Get the n largest memories by content length. Override for specific implementations."""
        return []

    async def recall(
        self,
        query: Optional[str] = None,
        n_results: int = 5,
        start_timestamp: Optional[float] = None,
        end_timestamp: Optional[float] = None,
        store: Optional[str] = None,
    ) -> List[MemoryQueryResult]:
        """Retrieve memories by time window, optionally ranked by a semantic query.

        The default handles the semantic half only and ignores the time window,
        so backends that support time filtering must override it.
        """
        if not query:
            return []
        return await self.retrieve(query, n_results)

    async def get_recent_memories(self, n: int = 10) -> List[Memory]:
        """Get n most recent memories. Override for specific implementations."""
        return []

    async def recall_memory(self, query: str, n_results: int = 5) -> List[Memory]:
        """Recall memories based on natural language time expression. Override for specific implementations."""
        # Default implementation just uses regular search
        results = await self.retrieve(query, n_results)
        return [r.memory for r in results]

    async def search(self, query: str, n_results: int = 5) -> List[MemoryQueryResult]:
        """Search memories. Default implementation uses retrieve."""
        return await self.retrieve(query, n_results)

    def listing_tag_key(self, tag: str) -> str:
        """Return the comparison key used when get_all_memories filters tags."""
        return tag.strip().translate(_ASCII_LOWER_TABLE)

    # NOTE: ``include_embeddings`` is a new kwarg (see #881). The three
    # overriding subclasses (sqlite_vec, hybrid, cloudflare) still carry
    # their pre-#881 signatures and will be updated in the follow-up PR
    # that wires DreamInspiredConsolidator. Until then, any caller that
    # passes ``include_embeddings=True`` to a non-Milvus backend will hit
    # a TypeError from the subclass override — not the ABC default. Do
    # not opt into embedding hydration from the consolidator (or any other
    # consumer) until the subclass signatures catch up.
    async def get_all_memories(
        self,
        limit: int = None,
        offset: int = 0,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        include_embeddings: bool = False,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
        exclude_pending: bool = False,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """
        Get all memories in storage ordered by creation time (newest first).

        Args:
            limit: Maximum number of memories to return (None for all)
            offset: Number of memories to skip (for pagination)
            memory_type: Optional filter by memory type
            tags: Optional filter by tags
            tag_match: "any" to match ANY tag (OR), "all" to match ALL tags (AND)
            stale_days: Optional filter to memories not accessed in the last N days
            include_embeddings: If True and the backend stores embeddings
                locally, populate ``Memory.embedding`` on the returned
                objects. Used by the consolidation pipeline, which needs
                vectors to drive clustering and creative-association
                stages. Backends without local embeddings (e.g. Cloudflare)
                MAY ignore the flag. Default False keeps the CRUD cost
                envelope unchanged.
            include_superseded: If False, leave out memories replaced by a
                newer version (``superseded_by`` set), the way ``retrieve()``
                does by default. Default True keeps every live row for the
                sync, export and maintenance callers (#1803).

        Returns:
            List of Memory objects ordered by created_at DESC, optionally filtered by type and tags
        """
        return []

    async def get_stores(self) -> List[str]:
        """Return the name of every store that holds at least one live memory.

        Backends without named stores keep the default: the single ``default`` store.
        Callers that need every memory, such as the export, walk this list and call
        ``get_all_memories(store=...)`` for each name (#1520).
        """
        return ["default"]

    async def count_all_memories(self, memory_type: Optional[str] = None, tags: Optional[List[str]] = None, tag_match: str = "any", stale_days: Optional[int] = None, store: Optional[str] = "default", agent_id: Optional[str] = None, include_superseded: bool = True) -> int:
        """
        Get total count of memories in storage.

        Args:
            memory_type: Optional filter by memory type
            tags: Optional filter by tags (memories matching ANY of the tags)
            include_superseded: If False, do not count superseded versions;
                same meaning as in ``get_all_memories`` (#1803)

        Returns:
            Total number of memories, optionally filtered by type and/or tags
        """
        return 0

    async def count_memories_by_tag(self, tags: List[str]) -> int:
        """
        Count memories that match any of the given tags.

        Args:
            tags: List of tags to search for

        Returns:
            Number of memories matching any tag
        """
        # Default implementation: search then count
        memories = await self.search_by_tag(tags)
        return len(memories)

    async def count_memories_before_date(self, before_date: date) -> int:
        """Count what ``delete_before_date`` without a tag would delete.

        A failed read raises. Returning 0 would tell the caller nothing matches.
        """
        raise NotImplementedError(
            "count_memories_before_date not supported by this backend"
        )

    async def count_untagged_memories(self) -> int:
        """Count memories with no tags (NULL, empty string, or whitespace only)."""
        raise NotImplementedError("count_untagged_memories not supported by this backend")

    async def delete_untagged_memories(self, expected_count: Optional[int] = None) -> Tuple[int, str]:
        """Delete memories with no tags. Returns (affected_count, message)."""
        raise NotImplementedError("delete_untagged_memories not supported by this backend")

    async def get_db_embedding_dimension(self) -> Optional[int]:
        """Get the embedding dimension configured in the underlying database table/collection."""
        return None

    # NOTE: ``include_embeddings`` — see ``get_all_memories`` above.
    # Subclass signatures updated in the follow-up PR.
    async def get_memories_by_time_range(
        self,
        start_time: float,
        end_time: float,
        include_embeddings: bool = False,
        store: Optional[str] = None,
    ) -> List[Memory]:
        """Get memories within a time range. Override for specific implementations.

        Args:
            start_time: Inclusive range start (Unix timestamp, seconds).
            end_time: Inclusive range end (Unix timestamp, seconds).
            include_embeddings: If True and the backend stores embeddings
                locally, populate ``Memory.embedding`` on the returned
                objects. See ``get_all_memories`` for the full contract.
                Default False.

        Returns:
            A list of Memory objects within the specified time range.
        """
        return []

    async def get_memory_connections(self) -> Dict[str, int]:
        """Get memory connection statistics. Override for specific implementations."""
        return {}

    async def get_access_patterns(
        self, content_hashes: Optional[Sequence[str]] = None
    ) -> Dict[str, datetime]:
        """Get memory access pattern statistics. Override for specific implementations.

        Args:
            content_hashes: Optional candidate window. When provided, backends should
                return access times only for these hashes, so consolidation memory use
                and latency scale with the candidate batch instead of the whole
                ever-accessed population. When ``None`` the full set is returned
                (backwards-compatible default).
        """
        return {}

    async def get_memory_timestamps(self, days: Optional[int] = None, store: Optional[str] = None) -> List[float]:
        """
        Get memory creation timestamps only, without loading full memory objects.

        This is an optimized method for analytics that only needs timestamps,
        avoiding the overhead of loading full memory content and embeddings.

        Args:
            days: Optional filter to only get memories from last N days

        Returns:
            List of Unix timestamps (float) in descending order (newest first)
        """
        # Default implementation falls back to get_recent_memories
        # Concrete backends should override with optimized SQL queries
        n = 5000 if days is None else days * 100  # Rough estimate
        memories = await self.get_recent_memories(n=n)
        timestamps = [m.created_at for m in memories if m.created_at]

        # Filter by days if specified
        if days is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            cutoff_timestamp = cutoff.timestamp()
            timestamps = [ts for ts in timestamps if ts >= cutoff_timestamp]

        return sorted(timestamps, reverse=True)

    async def get_type_counts(self, store: Optional[str] = None) -> Dict[str, int]:
        """Count live memories per memory type.

        Memories without a type count as "untyped". This default only samples
        up to 1000 memories. Backends that can aggregate override it.

        Args:
            store: Store to count in, or None for all stores.

        Returns:
            Dictionary mapping memory type names to counts.
        """
        logger.warning("Memory type counts come from a sample of up to 1000 memories")
        memories = await self.get_all_memories(store=store, limit=1000)
        return dict(Counter(memory.memory_type or "untyped" for memory in memories))

    async def get_relationship_type_distribution(
        self, store: Optional[str] = None
    ) -> Dict[str, int]:
        """Get distribution of relationship types in the knowledge graph.

        Counts edges whose endpoints are live memories. Backends without
        graph support inherit this empty default.

        Args:
            store: Store to count in, or None for all stores.

        Returns:
            Dictionary mapping relationship type names to counts.
            Example: {"causes": 45, "fixes": 23, "related": 102, ...}
        """
        return {}

    async def count_connected_memories(self, store: Optional[str] = None) -> Optional[int]:
        """Count live memories with at least one drawable memory-to-memory edge.

        Unlike ``get_graph_visualization_data`` this ignores ``limit``, so the
        dashboard can say how much of the store the graph can show at all.
        Returns None when the backend cannot tell.
        """
        return None

    async def get_graph_visualization_data(
        self,
        limit: int = 100,
        min_connections: int = 1,
        store: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get graph data for visualization in D3.js-compatible format.

        Fetches the most connected memories and their relationships for
        interactive force-directed graph rendering.

        Args:
            limit: Maximum number of nodes to include
            min_connections: Minimum number of connections a memory must have to be included

        Returns:
            Dictionary with "nodes" and "edges" keys in D3.js format:
            {
                "nodes": [
                    {
                        "id": "hash123",
                        "type": "observation",
                        "content": "preview text",
                        "connections": 5
                    },
                    ...
                ],
                "edges": [
                    {
                        "source": "hash123",
                        "target": "hash456",
                        "relationship_type": "causes",
                        "similarity": 0.85
                    },
                    ...
                ]
            }
        """
        # Includes "meta" because the /api/analytics/graph-visualization
        # response model requires it — returning only nodes/edges made the
        # endpoint 500 on every backend that fell through to this default.
        return {
            "nodes": [],
            "edges": [],
            "meta": {
                "total_nodes": 0,
                "total_edges": 0,
                "min_connections": min_connections,
                "limit": limit,
            },
        }

    @staticmethod
    def _post_filter_as_of(
        results: List[MemoryQueryResult], as_of_ts: float
    ) -> List[MemoryQueryResult]:
        """Best-effort point-in-time post-filter (issue #1724).

        For backends without SQL-level as_of support (cloudflare, milvus,
        remote_http): drop memories created after as_of, and drop memories
        that are superseded without a known replacement moment (their
        supersede time cannot be proven to be after as_of, so they cannot be
        shown as current at as_of). Backends with native support (sqlite_vec,
        hybrid via primary) already filtered; this is a no-op for them.
        """
        filtered = []
        for r in results:
            created = r.memory.created_at
            if created is not None and created > as_of_ts:
                continue
            sup_by = r.superseded_by
            sup_at = r.superseded_at
            if sup_by and (sup_at is None or sup_at <= as_of_ts):
                continue
            filtered.append(r)
        return filtered

    async def _get_supersession_map(
        self, content_hashes: List[str], store: Optional[str] = None
    ) -> Dict[str, Tuple[Optional[str], Optional[float]]]:
        """Batch supersession-lineage lookup: content_hash -> (superseded_by, superseded_at).

        Issue #1724 follow-up: exact / time-only / tag-only search paths build
        results from raw Memory objects that never flow through retrieve(), so
        their lineage fields are empty. The base implementation returns {}
        (backend cannot provide it — those paths then get only the created_at
        bound); SQLite overrides with a single batched query.
        """
        return {}

    async def _enrich_supersession(
        self, results: List[MemoryQueryResult], store: Optional[str] = None
    ) -> List[MemoryQueryResult]:
        """Backfill supersession lineage on results that lack it. Never raises:
        on any failure the results pass through unchanged (created_at bound
        still applies via _post_filter_as_of)."""
        try:
            need = [
                r for r in results
                if r.superseded_by is None and r.superseded_at is None
            ]
            if not need:
                return results
            mapping = await self._get_supersession_map(
                [r.memory.content_hash for r in need], store=store
            )
            if not mapping:
                return results
            for r in need:
                hit = mapping.get(r.memory.content_hash)
                if hit:
                    r.superseded_by, r.superseded_at = hit
            return results
        except Exception as e:
            logger.warning(
                "Supersession enrichment failed, continuing without lineage: %s",
                _sanitize_log_value(str(e)),
            )
            return results

    async def _drop_superseded(
        self, results: List[MemoryQueryResult], store: Optional[str] = None
    ) -> List[MemoryQueryResult]:
        """Leave out superseded versions on the paths that bypass retrieve() (#1803).

        retrieve() hides superseded rows by default; the exact, tag-only and
        time-only search paths build their results from raw Memory objects, so
        they backfill the lineage first and apply the same rule here.
        """
        results = await self._enrich_supersession(results, store=store)
        return [r for r in results if not r.superseded_by]

    async def search_memories(
        self,
        query: Optional[str] = None,
        mode: str = "semantic",
        time_expr: Optional[str] = None,
        after: Optional[str] = None,
        before: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        quality_boost: float = 0.0,
        limit: int = 10,
        include_debug: bool = False,
        include_superseded: bool = False,
        ranking_weights: Optional[Dict[str, float]] = None,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
        as_of: Optional[str] = None,
        fallback_tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Unified memory search with flexible modes and filters.

        This method consolidates all search/retrieve operations into a single flexible interface.
        Supports semantic search, exact matching, time-based filtering, tag filtering, and
        quality-based reranking.

        Args:
            query: Search query string (required for semantic/exact modes, optional for time-only)
            mode: Search mode - "semantic" (default), "exact", or "hybrid"
            time_expr: Natural language time filter (e.g., "last week", "yesterday", "2 days ago")
            after: Return memories created after this ISO date (YYYY-MM-DD)
            before: Return memories created before this ISO date (YYYY-MM-DD)
            tags: Filter to memories with any of these tags
            fallback_tags: Additional any-match tag group for tag-only fallback
            quality_boost: Quality weight for reranking 0.0-1.0 (0.0=pure semantic, 1.0=pure quality)
            limit: Maximum number of results to return (default: 10)
            include_debug: Include debug information in response (default: False)

        Returns:
            Dictionary with:
                - memories: List[Memory] - Matching memories
                - total: int - Number of results
                - query: str - The query used
                - mode: str - The search mode used
                - debug: Dict (if include_debug=True) - Debug information

        Modes:
            - semantic: Vector similarity search (default) - finds conceptually similar content
            - exact: Case-insensitive substring match - finds memories where content contains the query string
            - hybrid: Semantic search with quality-based reranking
            - ranked: Semantic search with multi-signal reranking (time decay + access frequency + quality)

        Time Filters:
            - time_expr: Natural language like "yesterday", "last week", "2 days ago", "last month"
            - after/before: Explicit ISO dates (YYYY-MM-DD)
            - If both time_expr and after/before provided, time_expr takes precedence

        Quality Boost (for semantic/hybrid modes):
            - 0.0: Pure semantic ranking (default)
            - 0.3: 30% quality weight, 70% semantic (recommended for important lookups)
            - 1.0: Pure quality ranking

        Examples:
            # Semantic search
            await storage.search_memories(query="python async patterns")

            # Exact match
            await storage.search_memories(query="async def", mode="exact")

            # Time-based
            await storage.search_memories(time_expr="last week", limit=20)

            # Combined filters
            await storage.search_memories(
                query="database config",
                time_expr="yesterday",
                tags=["important"]
            )

            # Quality-boosted search
            await storage.search_memories(
                query="architecture decisions",
                tags=["important"],
                quality_boost=0.3,
                mode="hybrid"
            )

            # Time range search
            await storage.search_memories(
                after="2024-01-01",
                before="2024-06-30",
                limit=50
            )

            # Debug mode
            await storage.search_memories(
                query="error handling",
                include_debug=True
            )
        """
        try:
            # Validate mode
            if mode not in ("semantic", "exact", "hybrid", "ranked"):
                return {
                    "memories": [],
                    "total": 0,
                    "query": query,
                    "mode": mode,
                    "error": f"Invalid mode: {mode}. Must be 'semantic', 'exact', 'hybrid', or 'ranked'"
                }

            # Validate quality_boost
            if not 0.0 <= quality_boost <= 1.0:
                return {
                    "memories": [],
                    "total": 0,
                    "query": query,
                    "mode": mode,
                    "error": f"Invalid quality_boost: {quality_boost}. Must be 0.0-1.0"
                }

            pre_filter_count = 0
            start_time = None
            end_time = None

            # Parse time expression if provided
            if time_expr:
                try:
                    from ..utils.time_parser import parse_time_expression  # inline import
                    # Parse time range from natural language
                    start_timestamp, end_timestamp = parse_time_expression(time_expr)
                    if start_timestamp is not None:
                        start_time = start_timestamp
                    if end_timestamp is not None:
                        end_time = end_timestamp
                except Exception:
                    # Continue without time filter rather than failing
                    pass

            # Use explicit after/before if no time_expr
            if not time_expr:
                from ..utils.time_parser import parse_boundary  # inline import
                if after:
                    try:
                        start_time = parse_boundary(after)
                    except ValueError:
                        return {
                            "memories": [],
                            "total": 0,
                            "query": query,
                            "mode": mode,
                            "error": f"Invalid after date format: {after}. Use YYYY-MM-DD"
                        }

                if before:
                    try:
                        end_time = parse_boundary(before)
                    except ValueError:
                        return {
                            "memories": [],
                            "total": 0,
                            "query": query,
                            "mode": mode,
                            "error": f"Invalid before date format: {before}. Use YYYY-MM-DD"
                        }

            # Point-in-time query (issue #1724): knowledge-time semantics —
            # "what did the store contain at as_of". Accepts ISO dates and the
            # YYYY / YYYY-MM shorthands (last day of the period).
            as_of_ts = None
            if as_of is not None:
                from ..utils.time_parser import parse_as_of  # inline import
                try:
                    as_of_ts = parse_as_of(as_of)
                except ValueError:
                    return {
                        "memories": [],
                        "total": 0,
                        "query": query,
                        "mode": mode,
                        "error": f"Invalid as_of date format: {as_of}. Use YYYY, YYYY-MM, or an ISO date/datetime"
                    }

            # Perform search based on mode
            results = []

            if mode == "ranked":
                # Multi-signal ranked search — feeds into shared post-filter tail
                if not query:
                    return {
                        "memories": [],
                        "total": 0,
                        "query": query,
                        "mode": mode,
                        "error": "query required for ranked mode"
                    }
                from ..reasoning.ranked_search import apply_ranked_rerank, RankedSearchWeights
                # Over-fetch; the shared tail applies tag_match and time filters
                # uniformly (fixes #1028 review). Tags still go down: retrieve()
                # keeps any-tag rows, a superset of either tag_match, and a tag
                # filter is what lets search-hidden types through (#2117).
                oversample = limit * 5 if (tags or start_time or end_time or agent_id) else limit * 3
                candidates = await self.retrieve(
                    query, n_results=oversample,
                    tags=tags,
                    include_superseded=include_superseded,
                    store=store,
                    as_of=as_of_ts,
                )
                if candidates:
                    weights = RankedSearchWeights.from_dict(ranking_weights)
                    candidates = apply_ranked_rerank(candidates, weights=weights)
                results = candidates
                pre_filter_count = len(results)

            elif mode == "exact":
                # Exact string match
                if not query:
                    return {
                        "memories": [],
                        "total": 0,
                        "query": query,
                        "mode": mode,
                        "error": "query required for exact mode"
                    }

                # Get memories with exact content match
                matched_memories = await self.get_by_exact_content(query, store=store)
                # Convert to MemoryQueryResult format for consistency
                results = [
                    MemoryQueryResult(memory=m, relevance_score=1.0, debug_info=None)
                    for m in matched_memories
                ]
                # Issue #1724 follow-up: exact matches never flow through
                # retrieve(), so backfill supersession lineage (for the status
                # flags below) and apply the point-in-time bound. Without
                # either, superseded versions are hidden as retrieve() does (#1803).
                if as_of_ts is not None or include_superseded:
                    results = await self._enrich_supersession(results, store=store)
                if as_of_ts is not None:
                    results = self._post_filter_as_of(results, as_of_ts)
                elif not include_superseded:
                    results = await self._drop_superseded(results, store=store)
                if not tags:
                    results = _without_search_hidden(results)
                pre_filter_count = len(results)

            elif mode in ("semantic", "hybrid"):
                # Vector similarity search
                if not query and not start_time and not end_time and not tags:
                    return {
                        "memories": [],
                        "total": 0,
                        "query": query,
                        "mode": mode,
                        "error": "At least one filter required (query, time_expr, after, before, or tags)"
                    }

                if query:
                    # Determine fetch limit (over-fetch when post-filtering is needed)
                    fetch_limit = limit
                    if quality_boost > 0 and mode == "hybrid":
                        fetch_limit = limit * 3
                    # Over-fetch when time filters are present AND using a path that
                    # cannot pass start_time/end_time to SQL (hybrid/quality_boost).
                    # Standard semantic retrieve() already filters at SQL level.
                    if (start_time is not None or end_time is not None or tags) and (quality_boost > 0 or mode == "hybrid"):
                        fetch_limit = max(fetch_limit, limit * 5)
                    # agent_id is NOT passed down to retrieve() (it is applied as an
                    # in-memory post-filter below), so over-fetch is ALWAYS required
                    # when it is set — including in plain semantic mode. Otherwise
                    # higher-ranked memories from other agents fill the limit slots
                    # and matching memories are truncated before the filter runs.
                    if agent_id is not None:
                        fetch_limit = max(fetch_limit, limit * 5)

                    # Choose search method based on mode and available features
                    if mode == "hybrid" and hasattr(self, 'retrieve_hybrid'):
                        # Use hybrid search (BM25 + Vector)
                        from ..config import MCP_HYBRID_SEARCH_ENABLED
                        if MCP_HYBRID_SEARCH_ENABLED:
                            results = await self.retrieve_hybrid(
                                query,
                                n_results=fetch_limit,
                                include_superseded=include_superseded,
                                store=store,
                                as_of=as_of_ts,
                                tags=tags,
                            )
                        else:
                            # Fall back to semantic if hybrid disabled in config
                            logger.warning("Hybrid search requested but disabled in config, using semantic")
                            if quality_boost > 0:
                                results = await self.retrieve_with_quality_boost(
                                    query,
                                    n_results=fetch_limit,
                                    tags=tags,
                                    quality_boost=True,
                                    quality_weight=quality_boost,
                                    include_superseded=include_superseded,
                                    store=store,
                                    as_of=as_of_ts,
                                )
                            else:
                                results = await self.retrieve(query, n_results=fetch_limit, tags=tags, include_superseded=include_superseded, start_time=start_time, end_time=end_time, store=store, as_of=as_of_ts)
                    elif quality_boost > 0:
                        # Use quality-boosted retrieval
                        results = await self.retrieve_with_quality_boost(
                            query,
                            n_results=fetch_limit,
                            tags=tags,
                            quality_boost=True,
                            quality_weight=quality_boost,
                            include_superseded=include_superseded,
                            store=store,
                            as_of=as_of_ts,
                        )
                    else:
                        # Standard semantic search
                        results = await self.retrieve(query, n_results=fetch_limit, tags=tags, include_superseded=include_superseded, start_time=start_time, end_time=end_time, store=store, as_of=as_of_ts)

                    pre_filter_count = len(results)
                else:
                    # Time-only or tag-only search - try optimized path first (Issue #374)
                    use_optimized_search = False

                    # Optimized: time-range only query
                    if (start_time is not None or end_time is not None) and not tags:
                        if hasattr(self, 'get_memories_by_time_range'):
                            use_optimized_search = True
                            st = start_time if start_time is not None else 0.0
                            et = end_time if end_time is not None else datetime.now().timestamp()
                            memories = await self.get_memories_by_time_range(st, et, exclude_pending=True, store=store)
                            results = [
                                MemoryQueryResult(memory=m, relevance_score=0.5, debug_info=None)
                                for m in memories
                            ]
                            pre_filter_count = len(results)

                    # Fallback: load all memories then filter
                    if not use_optimized_search:
                        all_memories = await self.get_all_memories(exclude_pending=True, store=store)
                        results = [
                            MemoryQueryResult(memory=m, relevance_score=0.5, debug_info=None)
                            for m in all_memories
                        ]
                        pre_filter_count = len(results)

                    # Issue #1724 follow-up: time-only / tag-only paths also
                    # bypass retrieve() — same enrichment + point-in-time bound
                    # as the exact branch above.
                    if as_of_ts is not None or include_superseded:
                        results = await self._enrich_supersession(results, store=store)
                    if as_of_ts is not None:
                        results = self._post_filter_as_of(results, as_of_ts)
                        pre_filter_count = len(results)
                    elif not include_superseded:
                        # Issue #1803: hide superseded versions, as retrieve() does.
                        results = await self._drop_superseded(results, store=store)
                        pre_filter_count = len(results)
                    if not tags:
                        results = _without_search_hidden(results)
                        pre_filter_count = len(results)

            # Apply time filters
            if start_time is not None or end_time is not None:
                filtered_results = []
                for result in results:
                    memory_timestamp = result.memory.created_at

                    # Skip if no timestamp
                    if not memory_timestamp:
                        continue

                    # Check time range
                    if start_time is not None and memory_timestamp < start_time:
                        continue
                    if end_time is not None and memory_timestamp > end_time:
                        continue

                    filtered_results.append(result)

                results = filtered_results

            # Apply tag filters
            if tags:
                results = [
                    result for result in results
                    if _matches_tag_filter(result.memory.tags, tags, tag_match)
                ]

            # Apply agent_id filter (unified metadata.agent_id OR tag agent:<id>)
            if agent_id is not None:
                filtered_results = []
                for result in results:
                    # Check metadata.agent_id or agent:<id> tag
                    if (result.memory.agent_id == agent_id or
                        f"agent:{agent_id}" in (result.memory.tags or [])):
                        filtered_results.append(result)
                results = filtered_results

            results = _filter_fallback_tags(results, query, fallback_tags)

            # Limit results
            results = results[:limit]

            # Extract memories from results
            # Convert results to flat dictionary format with similarity_score
            memories = []
            for r in results:
                mem_dict = r.memory.to_dict()
                mem_dict["similarity_score"] = r.relevance_score
                if r.debug_info:
                    mem_dict["debug_info"] = r.debug_info
                # Issue #1724: status flags. The status is evaluated at the
                # query time (as_of when given, otherwise now): a memory whose
                # supersede happened after as_of was still current then.
                if include_superseded:
                    query_ts = as_of_ts if as_of_ts is not None else time.time()
                    sup_by = r.superseded_by
                    sup_at = r.superseded_at
                    is_superseded = bool(sup_by) and (sup_at is None or sup_at <= query_ts)
                    mem_dict["status"] = "superseded" if is_superseded else "current"
                    if sup_by:
                        mem_dict["superseded_by"] = sup_by
                    if sup_at is not None:
                        mem_dict["superseded_at"] = sup_at
                        mem_dict["superseded_at_iso"] = (
                            datetime.fromtimestamp(sup_at, tz=timezone.utc).isoformat()
                        )
                memories.append(mem_dict)

            # Build response
            response = {
                "memories": memories,
                "total": len(memories),
                "query": query,
                "mode": mode
            }

            # Add debug info if requested
            if include_debug:
                response["debug"] = {
                    "time_filter": {
                        "time_expr": time_expr,
                        "after": after,
                        "before": before,
                        "start_timestamp": start_time,
                        "end_timestamp": end_time
                    },
                    "tag_filter": tags,
                    "quality_boost": quality_boost,
                    "pre_filter_count": pre_filter_count,
                    "post_filter_count": len(memories),
                    "limit": limit
                }

            return response

        except Exception as e:
            logger.error("Search operation failed: %s", _sanitize_log_value(str(e)))
            return {
                "memories": [],
                "total": 0,
                "query": query,
                "mode": mode,
                "error": f"Search operation failed: {str(e)}"
            }
