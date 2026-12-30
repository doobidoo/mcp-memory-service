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
Management endpoints for the HTTP interface.

Provides memory maintenance, bulk operations, and system management tools.
"""

import asyncio
import logging
import weakref
from typing import Any, List, Optional
from datetime import date

from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel, Field

from ...models.memory import Memory
from ...services.memory_service import normalize_tags
from ...storage.base import MemoryStorage, UntaggedCountChanged
# OAuth config no longer needed - auth is always enabled
from ..dependencies import get_storage

# OAuth authentication imports
from ..oauth.middleware import require_write_access, AuthenticationResult

router = APIRouter()
logger = logging.getLogger(__name__)


from ...compat import _sanitize_log_value

# Request/Response Models
class BulkDeleteRequest(BaseModel):
    """Request model for bulk delete operations."""
    tag: Optional[str] = Field(None, description="Delete all memories with this tag")
    before_date: Optional[str] = Field(None, description="Delete memories before this date (YYYY-MM-DD)")
    memory_type: Optional[str] = Field(None, description="Delete memories of this type")
    confirm_count: Optional[int] = Field(None, description="Confirmation of number of memories to delete")


class TagManagementRequest(BaseModel):
    """Request model for tag management operations."""
    operation: str = Field(..., description="Operation: 'rename', 'merge', or 'delete'")
    old_tag: str = Field(..., description="Original tag name")
    new_tag: Optional[str] = Field(None, description="New tag name (for rename/merge)")
    confirm_count: Optional[int] = Field(None, description="Confirmation count for destructive operations")


class BulkOperationResponse(BaseModel):
    """Response model for bulk operations."""
    success: bool
    message: str
    affected_count: int
    operation: str


class TagStatsResponse(BaseModel):
    """Response model for tag statistics."""
    tag: str
    count: int
    last_used: Optional[float]
    memory_types: List[str]


class TagStatsListResponse(BaseModel):
    """Response model for tag statistics list."""
    tags: List[TagStatsResponse]
    total_tags: int


class SystemOperationRequest(BaseModel):
    """Request model for system operations."""
    operation: str = Field(..., description="Operation: 'cleanup_duplicates'")


async def _count_before(storage: MemoryStorage, before_date: str) -> tuple[date, int]:
    """Parse the date and count the memories created before that day."""
    try:
        day = date.fromisoformat(before_date)
    except ValueError:
        raise HTTPException(
            status_code=400, detail="Invalid date format. Use YYYY-MM-DD"
        )
    try:
        return day, await storage.count_memories_before_date(day)
    except NotImplementedError:
        raise HTTPException(
            status_code=501, detail="Delete by date not supported by storage backend"
        )


@router.get("/before-date/count", tags=["management"])
async def count_memories_before_date(
    before_date: str,
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """Count the memories that a bulk delete with this ``before_date`` removes."""
    try:
        _, count = await _count_before(storage, before_date)
        return {"count": count}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Count before date failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail="Count before date failed")


async def _delete_before(
    storage: MemoryStorage, before_date: str, confirm_count: Optional[int]
) -> BulkOperationResponse:
    """Delete by date, only with the exact count: one wrong year can empty the store."""
    day, count = await _count_before(storage, before_date)
    if confirm_count != count:
        raise HTTPException(
            status_code=400,
            detail="Confirmation count mismatch. "
            f"Expected {count}, got {confirm_count}. "
            "Use GET /api/manage/before-date/count to get the current count."
        )
    message = f"No memories before {day}"
    deleted = 0
    if count:
        deleted, message = await storage.delete_before_date(day)
    # SQLite and Cloudflare delete one by one and skip what fails.
    if deleted < count:
        message = f"Deleted only {deleted} of {count} memories before {day}"
    return BulkOperationResponse(
        success=deleted >= count,
        message=message,
        affected_count=deleted,
        operation=f"Delete memories before {day}"
    )


def _validate_bulk_delete_filters(request: BulkDeleteRequest) -> None:
    """Reject missing or combined bulk-delete filters before touching storage."""
    supplied = [
        name
        for name, value in (
            ("tag", request.tag),
            ("before_date", request.before_date),
            ("memory_type", request.memory_type),
        )
        if value
    ]
    if not supplied:
        raise HTTPException(
            status_code=400,
            detail="At least one filter (tag, before_date, or memory_type) must be specified",
        )
    if len(supplied) > 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "Only one filter (tag, before_date, or memory_type) may be specified "
                f"per request; got: {', '.join(supplied)}"
            ),
        )


@router.post("/bulk-delete", response_model=BulkOperationResponse, tags=["management"])
async def bulk_delete_memories(
    request: BulkDeleteRequest,
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Perform bulk delete operations on memories.

    Accepts exactly one filter: ``tag``, ``before_date``, or ``memory_type``;
    supplying multiple filters answers 400 before deleting anything.
    ``before_date`` needs the exact ``confirm_count`` from
    ``GET /api/manage/before-date/count``; for a tag it is optional. Deletion
    by memory type answers 501.
    """
    try:
        _validate_bulk_delete_filters(request)

        if request.before_date:
            return await _delete_before(
                storage, request.before_date, request.confirm_count
            )

        affected_count = 0
        operation_desc = ""

        # Count memories that would be affected
        if request.tag:
            # Count memories with this tag
            if hasattr(storage, 'count_memories_by_tag'):
                affected_count = await storage.count_memories_by_tag([request.tag])
            else:
                # Fallback: search and count
                tag_memories = await storage.search_by_tag([request.tag])
                affected_count = len(tag_memories)
            operation_desc = f"Delete memories with tag '{request.tag}'"

        elif request.memory_type:
            # Count memories by type
            if hasattr(storage, 'count_all_memories'):
                affected_count = await storage.count_all_memories(memory_type=request.memory_type)
            else:
                affected_count = 0  # Placeholder
            operation_desc = f"Delete memories of type '{request.memory_type}'"

        # Safety check: require confirmation count
        if request.confirm_count is not None and request.confirm_count != affected_count:
            raise HTTPException(
                status_code=400,
                detail=f"Confirmation count mismatch. Expected {affected_count}, got {request.confirm_count}"
            )

        # Perform the deletion
        success = False
        message = ""

        if request.tag:
            if hasattr(storage, 'delete_by_tag'):
                success_count, message = await storage.delete_by_tag(request.tag)
                success = success_count > 0
                affected_count = success_count
            else:
                raise HTTPException(status_code=501, detail="Tag-based deletion not supported by storage backend")

        elif request.memory_type:
            # Implement type-based deletion
            # This would need to be implemented in the storage layer
            raise HTTPException(status_code=501, detail="Type-based bulk deletion not yet implemented")

        return BulkOperationResponse(
            success=success,
            message=message or f"Successfully deleted {affected_count} memories",
            affected_count=affected_count,
            operation=operation_desc
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Bulk delete failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Bulk delete operation failed: {str(e)}")


@router.post("/cleanup-duplicates", response_model=BulkOperationResponse, tags=["management"])
async def cleanup_duplicates(
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Clean up duplicate memories in the database.

    Removes duplicate entries based on content hash and merges metadata.
    """
    try:
        if hasattr(storage, 'cleanup_duplicates'):
            count, message = await storage.cleanup_duplicates()
            return BulkOperationResponse(
                success=count > 0,
                message=message,
                affected_count=count,
                operation="cleanup_duplicates"
            )
        else:
            raise HTTPException(status_code=501, detail="Duplicate cleanup not supported by storage backend")

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Duplicate cleanup failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Duplicate cleanup failed: {str(e)}")


@router.get("/untagged/count", tags=["management"])
async def count_untagged_memories(
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Count memories without tags.

    Returns the number of memories that have no tags assigned.
    """
    try:
        try:
            count = await storage.count_untagged_memories()
        except NotImplementedError:
            raise HTTPException(status_code=501, detail="Untagged count not supported by storage backend")

        return {"count": count}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Count untagged failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Count untagged failed: {str(e)}")


@router.post("/delete-untagged", response_model=BulkOperationResponse, tags=["management"])
async def delete_untagged_memories(
    confirm_count: int,
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Delete all memories without tags.

    Removes memories that have no tags assigned (NULL, empty string, or whitespace only).
    **CRITICAL**: Requires confirm_count parameter matching the actual count for safety.
    This prevents accidental mass deletion of memories.

    Args:
        confirm_count: REQUIRED - Must match the exact count of untagged memories.
                      Use GET /api/manage/untagged/count to get this count first.

    Security:
        - confirm_count is REQUIRED (not optional)
        - Must exactly match actual untagged memory count
        - Prevents accidental deletion without explicit confirmation
    """
    try:
        # CRITICAL: confirm_count is now REQUIRED (fixed in v9.0.1)
        # Previous bug: confirm_count was optional, allowing accidental mass deletion
        try:
            actual_count = await storage.count_untagged_memories()
        except NotImplementedError:
            raise HTTPException(status_code=501, detail="Delete untagged not supported by storage backend")

        # CRITICAL Safety check - confirm_count MUST match actual_count.
        # This answers a wrong count without touching the store; it is not the
        # guarantee, because another request can change the set between this
        # await and the delete. confirm_count is passed down and re-checked
        # where the rows are selected, which is what holds the delete to it.
        if confirm_count != actual_count:
            raise HTTPException(
                status_code=400,
                detail=f"Confirmation count mismatch. Expected {actual_count}, got {confirm_count}. "
                       f"Use GET /api/manage/untagged/count to get the current count."
            )

        if actual_count == 0:
            return BulkOperationResponse(
                success=True,
                message="No untagged memories found",
                affected_count=0,
                operation="delete_untagged"
            )

        # The backend decides how: SQLite tombstones and syncs the delete,
        # Milvus has no tombstones and removes the rows outright.
        deleted_count, message = await storage.delete_untagged_memories(
            expected_count=confirm_count
        )
        logger.info("Deleted %d untagged memories", deleted_count)

        return BulkOperationResponse(
            success=deleted_count > 0,
            message=message,
            affected_count=deleted_count,
            operation="delete_untagged"
        )

    except HTTPException:
        raise
    except UntaggedCountChanged as e:
        # The set moved under the confirmation; nothing was deleted. Same 400 as
        # a stale confirm_count, because that is what it is from here.
        raise HTTPException(
            status_code=400,
            detail=f"Confirmation count mismatch. Expected {e.actual}, got {e.expected}. "
                   f"Use GET /api/manage/untagged/count to get the current count."
        )
    except Exception as e:
        logger.error("Delete untagged failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Delete untagged failed: {str(e)}")


@router.get("/tags/stats", response_model=TagStatsListResponse, tags=["management"])
async def get_tag_statistics(
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Get detailed statistics for all tags.

    Returns tag usage counts, last usage times, and associated memory types.
    """
    try:
        # Get all tags with counts
        if hasattr(storage, 'get_all_tags_with_counts'):
            tag_data = await storage.get_all_tags_with_counts()

            # For now, provide basic tag stats without additional queries
            # TODO: Implement efficient batch queries in storage layer for last_used and memory_types
            enhanced_tags = []
            for tag_item in tag_data:
                enhanced_tags.append(TagStatsResponse(
                    tag=tag_item["tag"],
                    count=tag_item["count"],
                    last_used=None,  # Would need efficient batch query
                    memory_types=[]  # Would need efficient batch query
                ))

            return TagStatsListResponse(
                tags=enhanced_tags,
                total_tags=len(enhanced_tags)
            )
        else:
            raise HTTPException(status_code=501, detail="Tag statistics not supported by storage backend")

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get tag statistics: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get tag statistics: {str(e)}")


_TAG_LOCKS: "weakref.WeakKeyDictionary[Any, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _tag_lock() -> asyncio.Lock:
    """One lock for tag changes, so two of them never undo each other.

    Per event loop, for the same reason as the split edit lock in memories.py.
    """
    # ponytail: covers this process only, a compare-and-set in the storage
    # backends if several servers ever change tags on one database
    return _TAG_LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock())


async def _memories_with_tag(storage: MemoryStorage, tag: str) -> List[Memory]:
    """Return every live memory holding ``tag``, including ``embedding_pending`` rows.

    The tag search may ignore letter case, the tag statistics do not; both
    rename/delete and tag statistics must include pending rows so counts and
    updates agree (#2509).
    """
    found = await storage.search_by_tags([tag], operation="OR", include_pending=True)
    return [m for m in found if tag in m.tags]


async def _refuse_used_tag(storage: MemoryStorage, tag: str) -> None:
    """Answer 409 with the normalized name, so the caller can ask before merging."""
    # The statistics include memories still waiting for their embedding, which the
    # tag search leaves out. Cloudflare lists names no memory has any more with 0.
    stats = await storage.get_all_tags_with_counts()
    if any(entry["tag"] == tag and entry["count"] for entry in stats):
        raise HTTPException(
            status_code=409,
            detail={
                "error": "tag_exists",
                "error_description": "The new tag is already in use",
                "tag": tag,
            }
        )


async def _replace_tag(
    storage: MemoryStorage, memories: List[Memory], old_tag: str, new_tag: Optional[str]
) -> BulkOperationResponse:
    """Replace ``old_tag`` on the given memories; ``None`` removes it."""
    changed = 0
    # ponytail: one update per memory, a storage-level batch if this gets too slow
    for found in memories:
        # The search result can be old by now, and the update writes the whole list.
        memory = await storage.get_by_hash(found.content_hash)
        if memory is None or old_tag not in memory.tags:
            continue
        tags = dict.fromkeys(new_tag if tag == old_tag else tag for tag in memory.tags)
        tags.pop(None, None)
        updated, _ = await storage.update_memory_metadata(
            memory.content_hash, {"tags": list(tags)}
        )
        changed += bool(updated)

    return BulkOperationResponse(
        success=bool(memories) and changed == len(memories),
        message=f"Changed {changed} of {len(memories)} memories with tag '{old_tag}'",
        affected_count=changed,
        operation="rename_tag" if new_tag else "delete_tag"
    )


@router.put(
    "/tags/{old_tag:path}", response_model=BulkOperationResponse, tags=["management"]
)
async def rename_tag(
    old_tag: str,
    new_tag: str,
    confirm_count: Optional[int] = Query(None, description="Confirmation count"),
    merge: bool = Query(False, description="Merge if the new tag is already in use"),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Rename a tag across all memories.

    The new name is normalized like the tags of a new memory (lower case, no
    commas). If it is already in use, the answer is 409 with the normalized name,
    unless ``merge`` is set.
    """
    normalized = normalize_tags([new_tag])
    if not normalized or normalized[0] == old_tag:
        raise HTTPException(
            status_code=400, detail="The new tag must be a different, non-empty name"
        )
    try:
        async with _tag_lock():
            memories = await _memories_with_tag(storage, old_tag)
            if confirm_count is not None and confirm_count != len(memories):
                raise HTTPException(
                    status_code=400,
                    detail="Confirmation count mismatch. "
                    f"Expected {len(memories)}, got {confirm_count}"
                )
            if not merge:
                await _refuse_used_tag(storage, normalized[0])
            return await _replace_tag(storage, memories, old_tag, normalized[0])
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Tag rename failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail="Tag rename failed")


@router.delete(
    "/tags/{tag:path}", response_model=BulkOperationResponse, tags=["management"]
)
async def delete_tag(
    tag: str,
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """Remove a tag from all memories. The memories themselves are kept."""
    try:
        async with _tag_lock():
            memories = await _memories_with_tag(storage, tag)
            return await _replace_tag(storage, memories, tag, None)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Tag removal failed: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail="Tag removal failed")


@router.post("/system/{operation}", response_model=BulkOperationResponse, tags=["management"])
async def perform_system_operation(
    operation: str,
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_write_access)
):
    """
    Perform system maintenance operations.

    Supported operations: cleanup_duplicates. Any other operation answers 400.
    """
    try:
        if operation == "cleanup_duplicates":
            return await cleanup_duplicates(storage, user)

        else:
            raise HTTPException(status_code=400, detail=f"Unknown operation: {operation}")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "System operation %s failed: %s",
            _sanitize_log_value(operation),
            _sanitize_log_value(e),
        )
        raise HTTPException(status_code=500, detail=f"System operation failed: {str(e)}")
