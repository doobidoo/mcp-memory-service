"""
Memory Service - Shared business logic for memory operations.

This service contains the shared business logic that was previously duplicated
between mcp_server.py and server.py. It provides a single source of truth for
all memory operations, eliminating the DRY violation and ensuring consistent behavior.
"""

import json
import logging
import math
import os
import re
import sys
import traceback
from typing import Dict, List, Optional, Any, Tuple, Union

# Pydantic v2.12 requires typing_extensions.TypedDict on Python < 3.12
# See: https://errors.pydantic.dev/2.12/u/typed-dict-version
if sys.version_info < (3, 12):
    from typing_extensions import TypedDict, NotRequired
else:
    from typing import TypedDict
    try:
        from typing import NotRequired  # Python 3.11+
    except ImportError:
        from typing_extensions import NotRequired
from datetime import datetime

from ..config import (
    CONTENT_PRESERVE_BOUNDARIES,
    CONTENT_SPLIT_OVERLAP,
    ENABLE_AUTO_SPLIT,
    MCP_QUALITY_BOOST_ENABLED
)
from ..storage.base import (
    MemoryStorage,
    RecreateRefused,
    _matches_tag_filter,
    recreate_kwargs,
)
from ..storage.semantic_dedup import SemanticDedupResult
from ..models.memory import Memory
from ..models.ontology import (
    canonicalize_memory_type,
    coerce_memory_type,
    validate_memory_type,
)
from ..models.origin import DIRECT, origin_of, with_origin
from ..plugins import PluginContext, PluginRegistry
from ..utils.content_splitter import split_content
from ..utils.hashing import generate_content_hash
from ..utils.agent_context import (
    log_agent_id_resolution,
    resolve_agent_id,
)
from ..quality.async_scorer import async_scorer

logger = logging.getLogger(__name__)

from ..compat import _sanitize_log_value, env_is_true

# Module-level constants for tag processing
_MAX_JSON_LENGTH = 4096  # 4KB limit for tag JSON to prevent DoS
_MAX_TAG_LENGTH = 100    # Maximum length for individual tags
_MAX_TAGS_PER_MEMORY = 100  # Maximum number of tags per memory


def normalize_tags(tags: Union[str, List[str], None]) -> List[str]:
    """
    Normalize tags to a consistent list format.

    Applies:
    - Whitespace stripping
    - Case normalization (lowercase)
    - Deduplication
    - Empty tag removal

    Args:
        tags: Tags in any supported format (None, string, comma-separated string, or list)

    Returns:
        List of tag strings, empty list if None or empty string
    """
    if tags is None:
        return []

    # Convert to list if string
    if isinstance(tags, str):
        if not tags.strip():
            return []
        # Handle JSON-encoded arrays (e.g. '["tag1", "tag2"]' from oneOf schemas)
        stripped = tags.strip()
        if stripped.startswith('['):
            # Prevent DoS via large/deeply nested JSON strings
            if len(stripped) > _MAX_JSON_LENGTH:
                logger.warning("Tag JSON string exceeds %s bytes, treating as literal string", _MAX_JSON_LENGTH)
                tags = [stripped]
            else:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        tags = [str(t) for t in parsed]
                    else:
                        tags = [stripped]
                except (json.JSONDecodeError, ValueError, RecursionError):
                    # RecursionError from deeply nested JSON like [[[[...]]]]
                    tags = [stripped]
        # Split by comma if present, otherwise single tag
        elif ',' in tags:
            tags = [tag.strip() for tag in tags.split(',') if tag.strip()]
        else:
            tags = [tags.strip()]

    # Case-normalize, deduplicate, remove empties, sanitize
    normalized = []
    seen_lower = set()

    for tag in tags:
        if not isinstance(tag, str):
            continue

        tag_stripped = tag.strip()
        if not tag_stripped:
            continue

        # CRITICAL: Remove commas from tags to prevent LIKE-based search breakage.
        # Tags are stored comma-separated in SQLite, so commas within tags would
        # break the pattern matching logic: LIKE '%,tag,%'
        # Replace commas with hyphens to preserve semantic meaning.
        if ',' in tag_stripped:
            tag_stripped = tag_stripped.replace(',', '-')
            logger.debug(f"Removed comma from tag, replaced with hyphen: {_sanitize_log_value(tag_stripped)}")

        # Enforce maximum tag length to prevent abuse
        if len(tag_stripped) > _MAX_TAG_LENGTH:
            logger.warning(
                "Tag exceeds %s characters, truncating: %s...",
                _MAX_TAG_LENGTH, _sanitize_log_value(tag_stripped[:50]),
            )
            tag_stripped = tag_stripped[:_MAX_TAG_LENGTH]

        tag_lower = tag_stripped.lower()

        # Skip if already seen (case-insensitive deduplication)
        if tag_lower in seen_lower:
            continue

        seen_lower.add(tag_lower)
        normalized.append(tag_lower)  # Store in lowercase

    # Limit total number of tags to prevent DoS
    if len(normalized) > _MAX_TAGS_PER_MEMORY:
        logger.warning("Too many tags (%s), limiting to %s", len(normalized), _MAX_TAGS_PER_MEMORY)
        normalized = normalized[:_MAX_TAGS_PER_MEMORY]

    return normalized


class MemoryResult(TypedDict):
    """Type definition for memory operation results."""
    content: str
    content_hash: str
    tags: List[str]
    memory_type: Optional[str]
    metadata: Optional[Dict[str, Any]]
    created_at: str
    updated_at: str
    created_at_iso: str
    updated_at_iso: str


# Store Memory Return Types
class StoreMemorySingleSuccess(TypedDict):
    """Return type for successful single memory storage."""
    success: bool
    memory: MemoryResult
    # #1938: set when semantic dedup stored this memory in place of an older one.
    dedup_outcome: NotRequired[str]
    matched_hash: NotRequired[str]


class StoreMemoryChunkedSuccess(TypedDict):
    """Return type for successful chunked memory storage."""
    success: bool
    memories: List[MemoryResult]
    total_chunks: int
    original_hash: str
    failed_chunks: NotRequired[int]  # Number of chunks that failed to store
    # #1938: one entry per chunk whose semantic dedup decided something.
    dedup_outcome: NotRequired[str]
    matched_hash: NotRequired[str]
    dedup_decisions: NotRequired[List[Dict[str, Any]]]


class StoreMemoryFailure(TypedDict):
    """Return type for failed memory storage."""
    success: bool
    error: str
    # #1560: present only when the write was refused because the content has a delete
    # on record and the caller did not pass restore_deleted. Keys: event_id, hlc
    # ([hlc_physical, hlc_logical, agent_id]), deleted_at (ISO-8601 UTC).
    refused_recreate: NotRequired[Dict[str, Any]]
    # #1938: ``deduplicated`` names the existing hash that caused the refusal.
    dedup_outcome: NotRequired[str]
    matched_hash: NotRequired[str]
    dedup_decisions: NotRequired[List[Dict[str, Any]]]


def _attach_dedup_outcome(response: dict, message) -> dict:
    """Copy a semantic-dedup decision onto a store_memory response, when there is one."""
    if isinstance(message, SemanticDedupResult):
        response["dedup_outcome"] = message.outcome
        response["matched_hash"] = message.matched_hash
    return response


def _chunk_dedup_decision(index: int, message) -> Optional[Dict[str, Any]]:
    """One chunk's semantic-dedup decision, or None when dedup did not decide."""
    if not isinstance(message, SemanticDedupResult):
        return None
    return {
        "chunk_index": index,
        "dedup_outcome": message.outcome,
        "matched_hash": message.matched_hash,
    }


def _with_chunk_dedup(response: dict, decisions: List[Dict[str, Any]]) -> dict:
    """Attach per-chunk dedup decisions. A single decision also fills the top-level fields."""
    if not decisions:
        return response
    response["dedup_decisions"] = decisions
    if len(decisions) == 1:
        response["dedup_outcome"] = decisions[0]["dedup_outcome"]
        response["matched_hash"] = decisions[0]["matched_hash"]
    return response


def _chunk_metadata(
    metadata: Dict[str, Any],
    index: int,
    total: int,
    content_hash: str,
    chunk_hash: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Metadata for one chunk of a split memory."""
    chunk_metadata = dict(metadata, chunk_index=index, total_chunks=total, original_hash=content_hash)
    # source_content_hash names the text a source_time belongs to (#1858). Each
    # chunk carries the whole text's time, so it must name the chunk, or the
    # time is read as describing other text.
    if chunk_metadata.get("source_content_hash") == content_hash:
        chunk_metadata["source_content_hash"] = chunk_hash
    if extra:
        chunk_metadata.update(extra)
    return chunk_metadata


def _refused_recreate_failure(message: RecreateRefused) -> StoreMemoryFailure:
    """Turn the storage layer's refusal into the entry points' answer (#1560)."""
    return {
        "success": False,
        "error": (
            f"Not stored: this content was deleted on {message.deleted_at}; "
            f"pass restore_deleted=true to bring it back"
        ),
        "refused_recreate": message.as_dict(),
    }


def _all_chunks_failed(messages: list, dedup_decisions: List[Dict[str, Any]]) -> StoreMemoryFailure:
    """The answer when no chunk of a split memory was stored."""
    if all(isinstance(message, RecreateRefused) for message in messages):
        # #1560: every chunk met a delete on record — one refusal, not
        # a generic failure, so REST can answer 409 for the whole write.
        return _refused_recreate_failure(messages[0])
    reasons = ", ".join(set(str(message) for message in messages))
    return _with_chunk_dedup({
        "success": False,
        "error": f"Failed to store all {len(messages)} chunks: {reasons}"
    }, dedup_decisions)


# List Memories Return Types
class ListMemoriesSuccess(TypedDict):
    """Return type for successful memory listing."""
    memories: List[MemoryResult]
    page: int
    page_size: int
    total: int
    has_more: bool


class ListMemoriesError(TypedDict):
    """Return type for failed memory listing."""
    success: bool
    error: str
    memories: List[MemoryResult]
    page: int
    page_size: int


# Retrieve Memories Return Types
class RetrieveMemoriesSuccess(TypedDict):
    """Return type for successful memory retrieval."""
    memories: List[MemoryResult]
    query: str
    count: int


class RetrieveMemoriesError(TypedDict):
    """Return type for failed memory retrieval."""
    memories: List[MemoryResult]
    query: str
    error: str


# Search by Tag Return Types
class SearchByTagSuccess(TypedDict):
    """Return type for successful tag search."""
    memories: List[MemoryResult]
    tags: List[str]
    match_type: str
    count: int


class SearchByTagError(TypedDict):
    """Return type for failed tag search."""
    memories: List[MemoryResult]
    tags: List[str]
    error: str


# Delete Memory Return Types
class DeleteMemorySuccess(TypedDict):
    """Return type for successful memory deletion."""
    success: bool
    content_hash: str


class DeleteMemoryFailure(TypedDict):
    """Return type for failed memory deletion."""
    success: bool
    content_hash: str
    error: str


# Health Check Return Types
class HealthCheckSuccess(TypedDict, total=False):
    """Return type for successful health check."""
    healthy: bool
    storage_type: str
    total_memories: int
    last_updated: str
    # Additional fields from storage stats (marked as not required via total=False)


class HealthCheckFailure(TypedDict):
    """Return type for failed health check."""
    healthy: bool
    error: str


def _memory_type_filter(memory_type: Optional[str]) -> Optional[str]:
    """Spell a read filter the way ``Memory`` stores the type (#2409).

    Unknown types are stored as written, so they are left alone. Unlike
    ``coerce_memory_type``, nothing becomes ``observation``.
    """
    if memory_type and validate_memory_type(memory_type):
        return canonicalize_memory_type(memory_type)
    return memory_type


class MemoryService:
    """
    Shared service for memory operations with consistent business logic.

    This service centralizes all memory-related business logic to ensure
    consistent behavior across API endpoints and MCP tools, eliminating
    code duplication and potential inconsistencies.
    """

    def __init__(self, storage: MemoryStorage):
        self.storage = storage
        self._plugin_registry = PluginRegistry(PluginContext(storage=storage, service=self))
        self._plugin_registry.discover_and_register()

    async def apply_retrieve_plugins(
        self, query: Optional[str], results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply retrieval plugins through the shared result boundary.

        Every retrieval entry point must call this after completing its own
        filtering and fallback work so plugins observe the final result set.
        """
        modified = await self._plugin_registry.fire(
            "on_retrieve", query or "", results
        )
        return modified if isinstance(modified, list) else results

    async def list_memories(
        self,
        page: int = 1,
        page_size: int = 10,
        tag: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        memory_type: Optional[str] = None,
        stale_days: Optional[int] = None,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
        include_superseded: bool = False,
    ) -> Union[ListMemoriesSuccess, ListMemoriesError]:
        """
        List memories with pagination and optional filtering.

        This method provides database-level filtering for optimal performance,
        avoiding the common anti-pattern of loading all records into memory.

        Args:
            page: Page number (1-based)
            page_size: Number of memories per page
            tag: Filter by specific tag (legacy, use tags instead)
            tags: Filter by list of tags
            tag_match: "any" to match ANY tag (OR), "all" to match ALL tags (AND)
            memory_type: Filter by memory type
            stale_days: Filter to memories not accessed in the last N days.
                Uses COALESCE(last_accessed, created_at) for memories never read.
            include_superseded: Also list memories replaced by a newer version.
                Default False lists current versions only, like search (#1803).

        Returns:
            Dictionary with memories and pagination info
        """
        try:
            # Calculate offset for pagination
            offset = (page - 1) * page_size

            # Use database-level filtering for optimal performance
            # Support both legacy single tag and new tags list
            tags_list = tags if tags else ([tag] if tag else None)
            memory_type = _memory_type_filter(memory_type)
            memories = await self.storage.get_all_memories(
                limit=page_size,
                offset=offset,
                memory_type=memory_type,
                tags=tags_list,
                tag_match=tag_match,
                stale_days=stale_days,
                store=store,
                agent_id=agent_id,
                include_superseded=include_superseded,
            )

            # Get accurate total count for pagination
            total = await self.storage.count_all_memories(
                memory_type=memory_type,
                tags=tags_list,
                tag_match=tag_match,
                stale_days=stale_days,
                store=store,
                agent_id=agent_id,
                include_superseded=include_superseded,
            )

            # Format results for API response
            results = []
            for memory in memories:
                results.append(self._format_memory_response(memory))

            total_pages = math.ceil(total / page_size) if page_size > 0 else 0

            return {
                "memories": results,
                "page": page,
                "page_size": page_size,
                "total": total,
                "total_pages": total_pages,
                "has_more": offset + page_size < total
            }

        except Exception as e:
            logger.error(
                "Unexpected error listing memories: %s\n%s",
                _sanitize_log_value(e),
                _sanitize_log_value(traceback.format_exc()),
            )
            return {
                "success": False,
                "error": f"Failed to list memories: {str(e)}",
                "memories": [],
                "page": page,
                "page_size": page_size,
                "total": 0,
                "total_pages": 0,
                "has_more": False
            }

    def _needs_split(self, content: str) -> bool:
        """Whether auto-splitting is on and the content exceeds the backend's limit."""
        max_length = self.storage.max_content_length
        return bool(ENABLE_AUTO_SPLIT and max_length and len(content) > max_length)

    def _split_content(self, content: str) -> List[str]:
        """Use the same chunk boundaries for writing and confirming a write."""
        return split_content(
            content,
            max_length=self.storage.max_content_length,
            preserve_boundaries=CONTENT_PRESERVE_BOUNDARIES,
            overlap=CONTENT_SPLIT_OVERLAP,
        )

    async def has_stored_content(self, content: str, store: str = "default") -> bool:
        """Check whether the content, or all of its expected chunks, exists.

        Args:
            content: The complete text passed to store_memory.
            store: The store in which the write was attempted.
        """
        if await self.storage.get_by_hash(generate_content_hash(content), store=store):
            return True
        if not self._needs_split(content):
            return False
        try:
            chunks = self._split_content(content)
        except ValueError:
            return False
        for chunk in chunks:
            if not await self.storage.get_by_hash(generate_content_hash(chunk), store=store):
                return False
        return bool(chunks)

    async def _store_split_content(
        self,
        content: str,
        metadata: Dict[str, Any],
        fields: Dict[str, Any],
        write_options: Dict[str, Any],
    ) -> Union[StoreMemoryChunkedSuccess, StoreMemoryFailure]:
        """Split content that exceeds the backend's limit and store each chunk.

        ``fields`` are the Memory fields every chunk shares, ``write_options`` the
        keyword arguments for ``storage.store()``.
        """
        content_hash = generate_content_hash(content)
        chunks = self._split_content(content)
        stored_memories = []
        failures = []
        dedup_decisions = []

        for i, chunk in enumerate(chunks):
            chunk_hash = generate_content_hash(chunk)
            memory = Memory(
                content=chunk,
                content_hash=chunk_hash,
                metadata=_chunk_metadata(metadata, i, len(chunks), content_hash, chunk_hash),
                **fields,
            )
            success, message = await self.storage.store(memory, **write_options)
            decision = _chunk_dedup_decision(i, message)
            if decision is not None:
                dedup_decisions.append(decision)
            if success:
                stored_memories.append(self._format_memory_response(memory))
                await self._queue_quality_scoring(memory)
            else:
                failures.append((i, message))

        if not stored_memories:
            return _all_chunks_failed([message for _, message in failures], dedup_decisions)

        for mem_dict in stored_memories:
            await self._plugin_registry.fire('on_store', mem_dict)

        return _with_chunk_dedup({
            "success": True,
            "memories": stored_memories,
            "total_chunks": len(chunks),
            "original_hash": content_hash,
            "failed_chunks": len(failures),
            # #1560: a partial write that skipped deleted chunks must say so — the
            # stored chunks alone would read as the whole content.
            "refused_chunks": [
                {"index": i, **message.as_dict()}
                for i, message in failures if isinstance(message, RecreateRefused)
            ],
        }, dedup_decisions)

    def _prepare_tags_and_metadata(
        self,
        tags: Union[str, List[str], None],
        metadata: Optional[Dict[str, Any]],
        client_hostname: Optional[str],
        conversation_id: Optional[str],
        agent_id: Optional[str],
    ) -> Tuple[List[str], Dict[str, Any]]:
        """Build the tags and metadata store_memory() writes from what the caller sent."""
        # Normalize tags from parameter (handles all formats)
        final_tags = normalize_tags(tags)

        # Extract and normalize metadata.tags if present
        final_metadata = dict(metadata) if metadata else {}
        if metadata and "tags" in metadata:
            metadata_tags = normalize_tags(metadata.get("tags"))
            # Merge with parameter tags (normalize_tags already deduplicates)
            final_tags = normalize_tags(final_tags + metadata_tags)  # Re-normalize after merge

        # Strip keys that have dedicated Memory fields to prevent
        # them leaking through **self.metadata in to_dict()
        for key in ("tags", "type"):
            final_metadata.pop(key, None)

        # Apply hostname tagging if provided (for consistent source tracking)
        if client_hostname:
            source_tag = f"source:{client_hostname}"
            if source_tag not in final_tags:
                final_tags.append(source_tag)
            final_metadata["hostname"] = client_hostname

        # Store conversation_id in metadata for future grouping/retrieval
        if conversation_id:
            final_metadata["conversation_id"] = conversation_id

        # RFC #1100 + spec-agent-id-streamable: author identity. This is the
        # SINGLE resolution point; no tool duplicates this logic. The header
        # ATTRIBUTES authorship — it is not authentication (the ContextVar is
        # populated by the streamable-http ASGI middleware from X-Agent-ID and
        # grants no permission). Precedence lives in resolve_agent_id():
        #   explicit arg > request header (ContextVar) > MCP_AGENT_ID env >
        #   agent_id already present in the caller's metadata
        #   (harvest/bootstrap/commit_session path) > unset (null = unknown).
        resolution = resolve_agent_id(explicit=agent_id, metadata=final_metadata)
        log_agent_id_resolution(resolution, context="store_memory")
        if resolution.agent_id:
            final_metadata["agent_id"] = resolution.agent_id
        return final_tags, final_metadata

    async def _store_single_memory(
        self, memory: Memory, write_options: Dict[str, Any]
    ) -> Union[StoreMemorySingleSuccess, StoreMemoryFailure]:
        """Store one memory and run the steps that follow a successful write."""
        contradicted_hash = None
        success, message = await self.storage.store(memory, **write_options)
        # #1560: a refused re-create is not a duplicate — nothing to re-examine.
        if not success and not isinstance(message, RecreateRefused):
            # Issue #1216 (1b): a value-swap ("X is A" then "X is B") is
            # near-identical text to what it contradicts, so semantic dedup
            # rejects it before any contradiction check runs and it is
            # silently dropped. When on-store NLI is enabled, re-examine that
            # rejection: if the new content CONTRADICTS the memory it collided
            # with, it is not a duplicate — store it (bypassing dedup) and file
            # it as a contradiction, instead of dropping it.
            contradicted_hash = await self._contradiction_behind_duplicate(memory, message)
            if contradicted_hash:
                success, message = await self.storage.store(
                    memory, **{**write_options, "skip_semantic_dedup": True}
                )

        if not success:
            # #1560: semantic dedup runs before the delete-record check, so the
            # refusal can also surface only on the retry above.
            if isinstance(message, RecreateRefused):
                return _refused_recreate_failure(message)
            return _attach_dedup_outcome({"success": False, "error": message}, message)

        await self._run_post_store_steps(memory)
        response = {
            "success": True,
            "memory": self._format_memory_response(memory)
        }
        if contradicted_hash:
            filed_ok, filing = await self._file_contradiction(
                memory.content_hash, contradicted_hash
            )
            # Never report a filing that did not happen: a failed
            # quarantine leaves the memory stored *and* active.
            key = "filed_as_contradiction" if filed_ok else "contradiction_filing_failed"
            response[key] = filing
        return _attach_dedup_outcome(response, message)

    async def store_memory(
        self,
        content: str,
        tags: Union[str, List[str], None] = None,
        memory_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        client_hostname: Optional[str] = None,
        conversation_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        store: str = "default",
        restore_deleted: bool = False,
        created_at: Optional[float] = None,
        origin: Optional[str] = None,
        skip_semantic_dedup: bool = False,
    ) -> Union[StoreMemorySingleSuccess, StoreMemoryChunkedSuccess, StoreMemoryFailure]:
        """
        Store a new memory with validation and content processing.

        Accepts tags in multiple formats for maximum flexibility:
        - None → []
        - "tag1,tag2,tag3" → ["tag1", "tag2", "tag3"]
        - "single-tag" → ["single-tag"]
        - ["tag1", "tag2"] → ["tag1", "tag2"]

        Args:
            content: The memory content
            tags: Optional tags for the memory (string, comma-separated string, or list)
            memory_type: Optional memory type classification
            metadata: Optional additional metadata (can also contain tags)
            client_hostname: Optional client hostname for source tagging
            conversation_id: Optional conversation identifier. When supplied, semantic
                deduplication is skipped so all turns of the same conversation
                can be saved independently. Exact hash dedup is always preserved.
            restore_deleted: #1560. This method is the external entry point (REST,
                MCP tool, harvest, auto-capture), so by default it asks the storage
                NOT to bring back content that has a delete on record
                (``recreate=False``): a stale client re-sending what the server
                deleted gets ``{"success": False, "error": ..., "refused_recreate":
                {event_id, hlc, deleted_at}}`` and the tombstone stays. ``True``
                purges the tombstone and stamps the create as a deliberate re-create
                (ADR-0012 v2 ``recreate_of``). Direct ``storage.store()`` callers are
                untouched: they keep ``recreate=None``, today's behaviour.
            skip_semantic_dedup: An explicit reference takes precedence over
                inferred replacements. Exact duplicate checks still apply.
            created_at: #2312. Unix timestamp for a memory that carries an earlier
                memory's date, such as a distill rewrite of a source note. Every chunk
                of a split memory gets it. ``None`` (the default) means now.
                ``updated_at`` is the time of the write either way.
            origin: #2333. The path this write took, one of models/origin.py. Set it in
                code, never from what a client sent. ``None`` shows as "unknown".

        Returns:
            Dictionary with operation result
        """
        try:
            # A new write is where an unknown type becomes `observation`; Memory()
            # keeps whatever it is given so stored rows survive hydration.
            memory_type = coerce_memory_type(memory_type)

            final_tags, final_metadata = self._prepare_tags_and_metadata(
                tags, with_origin(metadata, origin), client_hostname, conversation_id, agent_id
            )
            fields = {"tags": final_tags, "memory_type": memory_type, "created_at": created_at}
            write_options = {
                "skip_semantic_dedup": (
                    skip_semantic_dedup or bool(conversation_id) or memory_type == "session"
                ),
                "store": store,
                **recreate_kwargs(self.storage, bool(restore_deleted)),
            }

            if self._needs_split(content):
                return await self._store_split_content(content, final_metadata, fields, write_options)

            memory = Memory(
                content=content,
                content_hash=generate_content_hash(content),
                metadata=final_metadata,
                **fields,
            )
            return await self._store_single_memory(memory, write_options)

        except ValueError as e:
            # Handle validation errors specifically
            logger.warning("Validation error storing memory: %s", _sanitize_log_value(str(e)))
            return {
                "success": False,
                "error": f"Invalid memory data: {str(e)}"
            }
        except ConnectionError as e:
            # Handle storage connectivity issues
            logger.error("Storage connection error: %s", _sanitize_log_value(str(e)))
            return {
                "success": False,
                "error": f"Storage connection failed: {str(e)}"
            }
        except Exception as e:
            # Handle unexpected errors
            logger.error(
                "Unexpected error storing memory: %s\n%s",
                _sanitize_log_value(e),
                _sanitize_log_value(traceback.format_exc()),
            )
            return {
                "success": False,
                "error": f"Failed to store memory: {str(e)}"
            }

    async def evolve_memory(
        self,
        existing_hash: str,
        content: str,
        tags: Optional[List[str]] = None,
        memory_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        reason: Optional[str] = None,
        store: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Versioned update that gets the same post-store steps as store_memory().

        ``storage.update_memory_versioned()`` writes the new version straight
        into storage, so a caller that uses it directly skips everything
        store_memory() does after a write: caller metadata and agent identity,
        AI quality scoring, entity linking and ``on_store`` plugins. This is
        the service-level entry point for evolving a memory.

        ``origin`` (#2333) is for a caller that supplies new text itself, such as
        harvest. Without it the new version keeps the origin of the old one, so
        editing an imported memory does not make it a direct write.

        Returns:
            ``(success, message, new_hash)``, as from update_memory_versioned().
        """
        if not hasattr(self.storage, "update_memory_versioned"):
            return False, "Storage backend does not support versioned updates", None

        store_kw: Dict[str, Any] = {}
        if store not in (None, "all"):
            store_kw = {"store": store}

        # Storage inherits omitted tags/type from the old version; keep that
        # version around so the re-read fallback below can do the same.
        previous = None
        if tags is None or memory_type is None:
            previous = await self.storage.get_by_hash(existing_hash, **store_kw)
        ok, msg, new_hash = await self.storage.update_memory_versioned(
            existing_hash,
            content,
            new_tags=tags,
            new_memory_type=memory_type,
            reason=reason,
            **store_kw,
        )
        if not ok or not new_hash:
            return ok, msg, new_hash

        final_metadata = with_origin(metadata, origin)
        for key in ("tags", "type"):
            final_metadata.pop(key, None)
        # Same RFC #1100 + spec-agent-id-streamable precedence as store_memory(),
        # via the shared resolve_agent_id() helper. evolve_memory() has no explicit
        # agent_id argument, so the chain is: request header (ContextVar) >
        # MCP_AGENT_ID env > agent_id already in the caller's metadata.
        resolution = resolve_agent_id(metadata=final_metadata)
        log_agent_id_resolution(resolution, context="evolve_memory")
        if resolution.agent_id:
            final_metadata["agent_id"] = resolution.agent_id
        # The new version is already committed from here on, so a failure below
        # is reported and worked around rather than turned into a failed evolve.
        if final_metadata:
            meta_ok, meta_msg = await self.storage.update_memory_metadata(
                new_hash, {"metadata": final_metadata}, preserve_timestamps=True, **store_kw
            )
            if not meta_ok:
                logger.warning(
                    "Evolved memory %s but could not write its metadata: %s",
                    new_hash[:8], _sanitize_log_value(str(meta_msg)),
                )
                msg = f"{msg} (metadata update failed: {meta_msg})"

        memory = await self.storage.get_by_hash(new_hash, **store_kw)
        if memory is None:
            # Re-read failed; score the version as written instead of skipping it.
            memory = self._as_written(new_hash, content, tags, memory_type, final_metadata, previous)
        await self._run_post_store_steps(memory)
        return ok, msg, new_hash

    @staticmethod
    def _as_written(new_hash, content, tags, memory_type, metadata, previous) -> Memory:
        """The evolved version as storage wrote it, for when it can't be re-read."""
        if tags is None and previous is not None:
            # Storage does not carry the conflict marker into a new version (#1840).
            tags = [t for t in (previous.tags or []) if t != "conflict:unresolved"]
        if memory_type is None and previous is not None:
            memory_type = previous.memory_type
        return Memory(
            content=content,
            content_hash=new_hash,
            tags=list(tags or []),
            memory_type=memory_type,
            metadata=metadata,
        )

    async def _queue_quality_scoring(self, memory: Memory) -> None:
        """Queue a new memory for AI quality scoring, if that is enabled."""
        if MCP_QUALITY_BOOST_ENABLED:
            try:
                await async_scorer.score_memory(memory, query="", storage=self.storage)
            except Exception as e:
                logger.debug("Background quality scoring failed silently: %s", _sanitize_log_value(str(e)))

    async def _run_post_store_steps(self, memory: Memory) -> None:
        """Quality scoring, entity linking and on_store plugins for a new memory."""
        await self._queue_quality_scoring(memory)
        await self._maybe_link_entities(memory)
        await self._plugin_registry.fire('on_store', self._format_memory_response(memory))

    async def _contradiction_behind_duplicate(self, memory, reject_message):
        """Return the hash of the near-duplicate ``memory`` contradicts, or None.

        Issue #1216 (1b): only fires when on-store NLI is enabled, the rejection
        was a *semantic* duplicate, and an NLI classifier labels the new content a
        contradiction of the memory it collided with at or above the configurable
        quarantine gate (MCP_QUARANTINE_NLI_THRESHOLD). Fully guarded — any failure
        returns None, so the caller falls back to the original duplicate rejection
        and default behaviour is unchanged when NLI-on-store is off.
        """
        if not env_is_true(os.getenv("MCP_NLI_ON_STORE", "false")):
            return None
        try:
            match = re.search(
                r"semantically similar to ([a-f0-9]+)", str(reject_message), re.IGNORECASE
            )
            if not match:
                return None
            existing_hash = match.group(1)
            existing = await self.storage.get_by_hash(existing_hash)
            if not existing or not getattr(existing, "content", None):
                return None
            from ..reasoning.nli import NLIClassifier
            from ..consolidation.quarantine import (
                _quarantine_nli_threshold,
                _warn_if_gate_unreachable,
            )
            classifier = NLIClassifier(backend="auto")
            threshold = _quarantine_nli_threshold()
            # Same reachability check as check_beliefs_on_store: with the
            # default heuristic ceiling (0.55) under the default gate (0.7)
            # this rescue can never fire, and that must not be silent here either.
            _warn_if_gate_unreachable(classifier, threshold)
            result = await classifier.classify(existing.content, memory.content)
            if result.label == "contradiction" and result.confidence >= threshold:
                return existing_hash
        except Exception as e:
            logger.debug(f"Contradiction-behind-duplicate check failed: {_sanitize_log_value(str(e))}")
        return None

    async def _file_contradiction(self, content_hash, contradicted_hash):
        """Quarantine a rescued value-swap against the *memory* it contradicts.

        Returns ``(ok, filing)``: ``filing`` always names the contradicted hash
        and carries the quarantine result; ``ok`` is True only if the memory is
        actually quarantined. ``quarantine_memory`` reports failure as
        ``{"status": "error"}`` rather than raising, so the status is checked —
        a failed quarantine leaves the dedup-bypassed memory stored and active,
        and the caller must say so instead of reporting it filed (issue #1216).
        The store that already succeeded is never unwound here.
        """
        filing = {"contradicts": contradicted_hash}
        try:
            from ..consolidation.quarantine import quarantine_memory
            q = await quarantine_memory(
                self.storage, content_hash, None,
                reason=(
                    f"Value differs from near-duplicate {contradicted_hash[:8]}; "
                    f"filed as contradiction instead of dropped as duplicate (#1216)"
                ),
                contradicted_memory_hash=contradicted_hash,
            )
        except Exception as e:
            q = {"status": "error", "message": str(e)}
        filing["quarantine"] = q
        if q.get("status") == "quarantined":
            return True, filing
        logger.warning(
            "Memory %s was stored past semantic dedup as a contradiction "
            "of %s but could not be quarantined: %s",
            _sanitize_log_value(content_hash[:8]),
            _sanitize_log_value(contradicted_hash[:8]),
            _sanitize_log_value(str(q.get("message", "unknown error"))),
        )
        return False, filing

    async def retrieve_memories(
        self,
        query: str,
        n_results: int = 10,
        tags: Optional[List[str]] = None,
        memory_type: Optional[str] = None
    ) -> Union[RetrieveMemoriesSuccess, RetrieveMemoriesError]:
        """
        Retrieve memories by semantic search with optional filtering.

        Args:
            query: Search query string
            n_results: Maximum number of results
            tags: Optional tag filtering
            memory_type: Optional memory type filtering

        Returns:
            Dictionary with search results
        """
        try:
            # The storage applies memory_type in its query, before its limit,
            # so a rare type is not crowded out by nearer memories of other
            # types (#2117). The post-filter below still checks both filters,
            # and the over-fetch keeps a tag filter from coming up short.
            memory_type = _memory_type_filter(memory_type)
            fetch_n = n_results
            if tags or memory_type:
                fetch_n = max(n_results * 10, n_results + 50)
            # Sent only when set, so a storage written before memory_type
            # still serves every other search.
            extra = {"memory_type": memory_type} if memory_type else {}
            memories = await self.storage.retrieve(
                query=query, n_results=fetch_n, tags=tags or None, **extra
            )

            # Apply optional post-filtering
            filtered_memories = memories
            if tags or memory_type:
                filtered_memories = []
                for query_result in memories:
                    # Filter by tags if specified
                    if tags:
                        memory_tags = query_result.memory.tags or []
                        if not _matches_tag_filter(memory_tags, tags, "any"):
                            continue

                    # Filter by memory_type if specified
                    if memory_type:
                        mem_type = query_result.memory.memory_type or ''
                        if mem_type != memory_type:
                            continue

                    filtered_memories.append(query_result)

            # The extra rows fetched for filtering are not part of the answer.
            filtered_memories = filtered_memories[:n_results]

            results = []
            for result in filtered_memories:
                # Extract Memory object from MemoryQueryResult and add similarity score
                memory_dict = self._format_memory_response(result.memory)
                memory_dict['similarity_score'] = result.relevance_score
                results.append(memory_dict)

                # Queue for background AI quality scoring if enabled
                if MCP_QUALITY_BOOST_ENABLED:
                    try:
                        await async_scorer.score_memory(result.memory, query=query, storage=self.storage)
                    except Exception as e:
                        logger.debug("Background quality scoring for retrieved memory failed silently: %s", _sanitize_log_value(str(e)))

            results = await self.apply_retrieve_plugins(query, results)

            return {
                "memories": results,
                "query": query,
                "count": len(results)
            }

        except Exception as e:
            logger.error("Error retrieving memories: %s", _sanitize_log_value(str(e)))
            return {
                "memories": [],
                "query": query,
                "error": f"Failed to retrieve memories: {str(e)}"
            }

    async def search_by_tag(
        self,
        tags: Union[str, List[str]],
        match_all: bool = False
    ) -> Union[SearchByTagSuccess, SearchByTagError]:
        """
        Search memories by tags with flexible matching options.

        Args:
            tags: Tag or list of tags to search for
            match_all: If True, memory must have ALL tags; if False, ANY tag

        Returns:
            Dictionary with matching memories
        """
        try:
            # Normalize tags to list (handles all formats including comma-separated)
            tags = normalize_tags(tags)

            # Preserve the existing ANY search, including its result ordering.
            # Current versions only, like memory_search (#1803).
            if match_all:
                memories = await self.storage.search_by_tags(
                    tags=tags, operation="AND", include_superseded=False
                )
            else:
                memories = await self.storage.search_by_tag(
                    tags=tags, include_superseded=False
                )

            # Format results
            results = []
            for memory in memories:
                results.append(self._format_memory_response(memory))

            # Determine match type description
            match_type = "ALL" if match_all else "ANY"

            return {
                "memories": results,
                "tags": tags,
                "match_type": match_type,
                "count": len(results)
            }

        except Exception as e:
            logger.error("Error searching by tags: %s", _sanitize_log_value(str(e)))
            return {
                "memories": [],
                "tags": tags if isinstance(tags, list) else [tags],
                "error": f"Failed to search by tags: {str(e)}"
            }

    async def get_memory_by_hash(self, content_hash: str) -> Dict[str, Any]:
        """
        Retrieve a specific memory by its content hash using O(1) direct lookup.

        Args:
            content_hash: The content hash of the memory

        Returns:
            Dictionary with memory data or error
        """
        try:
            # Use direct O(1) lookup via storage.get_by_hash()
            memory = await self.storage.get_by_hash(content_hash)

            if memory:
                return {
                    "memory": self._format_memory_response(memory),
                    "found": True
                }
            else:
                return {
                    "found": False,
                    "content_hash": content_hash
                }

        except Exception as e:
            logger.error("Error getting memory by hash: %s", _sanitize_log_value(str(e)))
            return {
                "found": False,
                "content_hash": content_hash,
                "error": f"Failed to get memory: {str(e)}"
            }

    async def delete_memory(self, content_hash: str) -> Union[DeleteMemorySuccess, DeleteMemoryFailure]:
        """
        Delete a memory by its content hash.

        Args:
            content_hash: The content hash of the memory to delete

        Returns:
            Dictionary with operation result
        """
        try:
            success, message = await self.storage.delete(content_hash)
            if success:
                await self._plugin_registry.fire('on_delete', content_hash)
                return {
                    "success": True,
                    "content_hash": content_hash
                }
            else:
                return {
                    "success": False,
                    "content_hash": content_hash,
                    "error": message
                }

        except Exception as e:
            logger.error("Error deleting memory: %s", _sanitize_log_value(str(e)))
            return {
                "success": False,
                "content_hash": content_hash,
                "error": f"Failed to delete memory: {str(e)}"
            }

    async def health_check(self) -> Union[HealthCheckSuccess, HealthCheckFailure]:
        """
        Perform a health check on the memory storage system.

        Returns:
            Dictionary with health status and statistics
        """
        try:
            stats = await self.storage.get_stats()
            return {
                "healthy": True,
                "storage_type": stats.get("backend", "unknown"),
                "total_memories": stats.get("total_memories", 0),
                "last_updated": datetime.now().isoformat(),
                **stats
            }

        except Exception as e:
            logger.error("Health check failed: %s", _sanitize_log_value(str(e)))
            return {
                "healthy": False,
                "error": f"Health check failed: {str(e)}"
            }

    async def _maybe_link_entities(self, memory: Memory) -> None:
        """Extract entities and create shares_entity edges if linking is enabled."""
        from ..reasoning.entity_linker import is_entity_linking_enabled, EntityLinker
        if not is_entity_linking_enabled():
            return

        try:
            from ..reasoning.entities import EntityExtractor
            from ..server.handlers.graph import get_graph_storage

            graph = await get_graph_storage()
            if not graph:
                return

            extractor = EntityExtractor(
                domain_extractors=EntityExtractor.get_domain_extractors()
            )
            # tags is a top-level Memory attribute, metadata is the custom-key
            # dict — merge so the extractor's metadata-tag branch fires. Same
            # fix as server/handlers/graph.py (#218); this write path was still
            # discarding every tag before the extractor saw it.
            extraction_metadata = dict(memory.metadata or {})
            merged_tags = list(dict.fromkeys([
                *extraction_metadata.get('tags', []), *(memory.tags or []),
            ]))
            if merged_tags:
                extraction_metadata['tags'] = merged_tags

            entities = extractor.extract_entities(memory.content, extraction_metadata)
            if not entities:
                return

            # Store entity links (has_entity edges)
            entity_names = []
            for ent in entities:
                await graph.store_entity_link(memory.content_hash, ent.name, ent.entity_type)
                entity_names.append(ent.name)

            # Create shares_entity edges between memories with common entities
            linker = EntityLinker()
            await linker.link_by_entities(memory.content_hash, entity_names, graph)
        except Exception as e:
            logger.debug("Entity linking failed silently: %s", _sanitize_log_value(str(e)))

    def _format_memory_response(self, memory: Memory) -> MemoryResult:
        """
        Format a memory object for API response.

        Args:
            memory: The memory object to format

        Returns:
            Formatted memory dictionary
        """
        return {
            "content": memory.content,
            "content_hash": memory.content_hash,
            "tags": memory.tags,
            "memory_type": memory.memory_type,
            "metadata": memory.metadata,
            "created_at": memory.created_at,
            "updated_at": memory.updated_at,
            "created_at_iso": memory.created_at_iso,
            "updated_at_iso": memory.updated_at_iso,
            "agent_id": memory.agent_id,  # Include agent_id as top-level field
        }

    # ─── Mistake Notes ────────────────────────────────────────────────

    async def mistake_note_add(
        self,
        error_pattern: str,
        context_signature: str,
        incorrect_action: str,
        correct_action: str,
    ) -> Dict[str, Any]:
        """
        Record a mistake pattern for error replay.

        Stores as a regular memory with memory_type='mistake'. If a similar
        pattern already exists (above dedup threshold), increments failure_count
        instead of creating a duplicate.

        Args:
            error_pattern: The error pattern or message
            context_signature: Context where the error occurred
            incorrect_action: What was done incorrectly
            correct_action: What should have been done instead

        Returns:
            Dictionary with operation result
        """
        from ..config import MCP_MISTAKE_NOTE_DEDUP_THRESHOLD

        # A mistake note's value is its remediation. Reject empty correct_action —
        # JSON-schema `required` enforces presence, not non-emptiness (issue #1055).
        if not (correct_action or "").strip():
            return {
                "status": "error",
                "message": "correct_action must not be empty — a mistake note requires a remediation, not just an error pattern",
            }

        ERROR_WEIGHT = float(os.getenv("MCP_ERROR_WEIGHT", "3.0"))
        LEARNING_RATE = float(os.getenv("MCP_LEARNING_RATE", "0.1"))
        FRUSTRATION_THRESHOLD = float(os.getenv("MCP_FRUSTRATION_THRESHOLD", "5.0"))

        content = (
            f"Pattern: {error_pattern}\n"
            f"Context: {context_signature}\n"
            f"Wrong: {incorrect_action}\n"
            f"Right: {correct_action}"
        )

        try:
            # Check for existing similar mistake note
            existing = await self.retrieve_memories(
                query=f"{error_pattern} {context_signature}",
                n_results=3,
                memory_type="mistake",
            )

            if existing.get("memories"):
                for mem in existing["memories"]:
                    score = mem.get("similarity_score", 0)
                    if score >= MCP_MISTAKE_NOTE_DEDUP_THRESHOLD:
                        # Increment failure_count on existing note
                        content_hash = mem["content_hash"]
                        old_meta = mem.get("metadata") or {}
                        if isinstance(old_meta, str):
                            old_meta = json.loads(old_meta) if old_meta else {}
                        count = old_meta.get("failure_count", 1) + 1
                        old_meta["failure_count"] = count

                        # P4: Update confidence and frustration
                        old_meta["confidence"] = min(1.0, old_meta.get("confidence", 0.5) + LEARNING_RATE * ERROR_WEIGHT)
                        old_meta["frustration_score"] = old_meta.get("frustration_score", 0.0) + 1.0
                        old_meta["is_avoid_rule"] = old_meta["frustration_score"] >= FRUSTRATION_THRESHOLD

                        await self.storage.update_memory_metadata(
                            content_hash=content_hash,
                            updates={"metadata": old_meta},
                            preserve_timestamps=False,
                        )
                        return {
                            "status": "updated",
                            "content_hash": content_hash,
                            "failure_count": count,
                            "message": f"Existing mistake note updated (seen {count} times)",
                        }

            # No match — store new mistake note with initial confidence/frustration
            initial_meta = {
                "failure_count": 1,
                "confidence": 0.5,
                "frustration_score": 1.0,
                "is_avoid_rule": False,
            }
            result = await self.store_memory(
                content=content,
                tags="mistake-note,error-replay",
                memory_type="mistake",
                metadata=initial_meta,
                origin=DIRECT,
            )

            if not result.get("success"):
                # Handle race condition: store's semantic dedup rejected, but we can
                # still increment the existing note it found (#1034)
                error_msg = str(result.get("error", ""))
                existing_hash = None
                match = re.search(r"semantically similar to ([a-f0-9]+)", error_msg, re.IGNORECASE)
                if match:
                    existing_hash = match.group(1)
                elif "exact match" in error_msg.lower():
                    # Compute hash from content for exact match case
                    from ..utils.hashing import generate_content_hash
                    existing_hash = generate_content_hash(content)

                if existing_hash:
                    existing = await self.storage.get_by_hash(existing_hash)
                    if existing:
                        old_meta = existing.metadata or {}
                        if isinstance(old_meta, str):
                            old_meta = json.loads(old_meta) if old_meta else {}
                        count = old_meta.get("failure_count", 1) + 1
                        old_meta["failure_count"] = count
                        old_meta["confidence"] = min(1.0, old_meta.get("confidence", 0.5) + LEARNING_RATE * ERROR_WEIGHT)
                        old_meta["frustration_score"] = old_meta.get("frustration_score", 0.0) + 1.0
                        old_meta["is_avoid_rule"] = old_meta["frustration_score"] >= FRUSTRATION_THRESHOLD
                        await self.storage.update_memory_metadata(
                            content_hash=existing_hash,
                            updates={"metadata": old_meta},
                            preserve_timestamps=False,
                        )
                        return {
                            "status": "updated",
                            "content_hash": existing_hash,
                            "failure_count": count,
                            "message": f"Existing mistake note updated (seen {count} times)",
                        }
                return {"status": "error", "message": f"Failed to store: {result}"}

            content_hash = ""
            if isinstance(result, dict):
                mem = result.get("memory", {})
                if isinstance(mem, dict):
                    content_hash = mem.get("content_hash", "")
                elif not content_hash:
                    content_hash = result.get("content_hash", "")
            return {
                "status": "created",
                "content_hash": content_hash,
                "failure_count": 1,
                "message": "New mistake note recorded",
            }

        except Exception as e:
            return {"status": "error", "message": str(e)}

    async def mistake_note_search(
        self,
        query: str,
        limit: int = 5,
    ) -> Dict[str, Any]:
        """
        Search mistake notes by semantic similarity.

        Args:
            query: Search query (error message, context, or task description)
            limit: Maximum number of results

        Returns:
            Dictionary with matching mistake notes
        """
        try:
            result = await self.retrieve_memories(
                query=query,
                n_results=limit,
                memory_type="mistake",
            )

            notes = []
            for mem in result.get("memories", []):
                meta = mem.get("metadata") or {}
                if isinstance(meta, str):
                    meta = json.loads(meta) if meta else {}
                notes.append({
                    "content_hash": mem["content_hash"],
                    "content": mem["content"],
                    "similarity": mem.get("similarity_score", 0),
                    "failure_count": meta.get("failure_count", 1),
                    "metadata": meta,
                    "updated_at": mem.get("updated_at"),
                })

            return {"notes": notes, "count": len(notes)}

        except Exception as e:
            return {"notes": [], "count": 0, "error": str(e)}

    async def mistake_note_update(
        self,
        content_hash: str,
        failure_count: Optional[int] = None,
        error_pattern: Optional[str] = None,
        context_signature: Optional[str] = None,
        incorrect_action: Optional[str] = None,
        correct_action: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Update fields of an existing mistake note.

        Args:
            content_hash: Hash of the mistake note to update
            failure_count: New failure count (optional)
            error_pattern: Updated error pattern (optional)
            context_signature: Updated context (optional)
            incorrect_action: Updated incorrect action (optional)
            correct_action: Updated correct action (optional)

        Returns:
            Dictionary with operation result
        """
        # Don't allow an existing note's remediation to be blanked (issue #1055).
        if correct_action is not None and not correct_action.strip():
            return {
                "status": "error",
                "message": "correct_action must not be empty — a mistake note requires a remediation, not just an error pattern",
            }

        try:
            mem = await self.storage.get_by_hash(content_hash)
            if not mem:
                return {"status": "error", "message": f"No memory found with hash {content_hash}"}

            mem_type = getattr(mem, 'memory_type', None) or (mem.metadata or {}).get("type")
            if mem_type != "mistake":
                return {"status": "error", "message": f"Memory {content_hash} is not a mistake note (type={mem_type})"}

            content_changed = any(f is not None for f in [error_pattern, context_signature, incorrect_action, correct_action])

            if content_changed:
                # Content update requires delete + re-store (hash changes with content)
                current = _parse_mistake_content(mem.content)
                new_content = (
                    f"Pattern: {error_pattern or current['error_pattern']}\n"
                    f"Context: {context_signature or current['context_signature']}\n"
                    f"Wrong: {incorrect_action or current['incorrect_action']}\n"
                    f"Right: {correct_action or current['correct_action']}"
                )
                meta = mem.metadata if isinstance(mem.metadata, dict) else {}
                if failure_count is not None:
                    meta["failure_count"] = failure_count

                # Store new version FIRST to prevent data loss if store fails
                result = await self.store_memory(
                    content=new_content,
                    tags="mistake-note,error-replay",
                    memory_type="mistake",
                    metadata=meta,
                    origin=origin_of({"metadata": meta}),
                )
                if not (isinstance(result, dict) and result.get("success")):
                    return {"status": "error", "message": f"Failed to store updated note: {result}"}

                new_hash = ""
                m = result.get("memory", {})
                new_hash = m.get("content_hash", "") if isinstance(m, dict) else ""

                # Only delete old after new is safely stored
                await self.delete_memory(content_hash)
                return {"status": "updated", "content_hash": new_hash or content_hash}

            # Metadata-only update (failure_count)
            if failure_count is not None:
                meta = mem.metadata if isinstance(mem.metadata, dict) else {}
                meta["failure_count"] = failure_count
                success, msg = await self.storage.update_memory_metadata(
                    content_hash=content_hash,
                    updates={"metadata": meta},
                    preserve_timestamps=False,
                )
                if not success:
                    return {"status": "error", "message": f"Metadata update failed: {msg}"}
                return {"status": "updated", "content_hash": content_hash}

            return {"status": "error", "message": "No fields to update"}

        except Exception as e:
            return {"status": "error", "message": str(e)}

    async def mistake_note_delete(self, content_hash: str) -> Dict[str, Any]:
        """
        Delete a mistake note by content hash.

        Args:
            content_hash: Hash of the mistake note to delete

        Returns:
            Dictionary with operation result
        """
        try:
            mem = await self.storage.get_by_hash(content_hash)
            if not mem:
                return {"status": "error", "message": f"No memory found with hash {content_hash}"}

            mem_type = getattr(mem, 'memory_type', None) or (mem.metadata or {}).get("type")
            if mem_type != "mistake":
                return {"status": "error", "message": f"Memory {content_hash} is not a mistake note (type={mem_type})"}

            result = await self.delete_memory(content_hash)
            if not (isinstance(result, dict) and result.get("success")):
                return {"status": "error", "message": f"Delete failed: {result.get('error', 'unknown')}"}
            return {"status": "deleted", "content_hash": content_hash}

        except Exception as e:
            return {"status": "error", "message": str(e)}


def _parse_mistake_content(content: str) -> Dict[str, str]:
    """Parse structured mistake note content into fields.

    A field runs until the next marker, so a traceback or a numbered list of
    steps keeps all of its lines.
    """
    pending = {
        "Pattern: ": "error_pattern",
        "Context: ": "context_signature",
        "Wrong: ": "incorrect_action",
        "Right: ": "correct_action",
    }
    fields = dict.fromkeys(pending.values(), "")
    current = None
    for line in content.split("\n"):
        prefix = line[: line.find(": ") + 2]
        if prefix in pending:
            current = pending.pop(prefix)
            fields[current] = line[len(prefix):]
        elif current:
            fields[current] += "\n" + line
    return fields
