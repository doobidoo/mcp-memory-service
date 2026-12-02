"""/api/analytics/tag-usage counts only the memories of the requested period.

The ``period`` query parameter (week, month, all) was echoed back in the
response but never applied, so ``period=week`` returned the all-time counts.
"""

from datetime import datetime, timedelta, timezone

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api.analytics import get_tag_usage_analytics


async def _store(storage, days_ago, tag, index):
    created_at = (datetime.now(timezone.utc) - timedelta(days=days_ago)).timestamp()
    content = f"tag usage memory {tag} #{index}"
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=[tag],
        created_at=created_at,
    )
    success, message = await storage.store(memory)
    assert success, message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "period, expected_counts, expected_total",
    [
        ("week", {"recent": 2}, 2),
        ("month", {"recent": 2, "this-month": 1}, 3),
        ("all", {"recent": 2, "this-month": 1, "old": 3}, 6),
    ],
)
async def test_tag_usage_counts_only_the_requested_period(
    temp_db_path, period, expected_counts, expected_total
):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        for index in range(2):
            await _store(storage, 1, "recent", index)
        await _store(storage, 20, "this-month", 0)
        for index in range(3):
            await _store(storage, 200, "old", index)

        response = await get_tag_usage_analytics(
            period=period, limit=20, store="default", storage=storage, user=None
        )

        assert {item.tag: item.count for item in response.tags} == expected_counts
        assert response.total_memories == expected_total
        assert response.period == period
    finally:
        await storage.close()
