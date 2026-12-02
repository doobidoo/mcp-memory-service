"""Activity heatmap levels are relative to the busiest day of the window.

The level used to be computed against the running maximum while walking the
days oldest first, so a quiet day that came before the busiest one was shaded
as if it were the busiest.
"""

from datetime import datetime, time, timedelta, timezone

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api.analytics import get_activity_heatmap


async def _store_on(storage, day, index):
    # Midday UTC keeps the row on `day` whatever the local timezone is.
    created_at = datetime.combine(day, time(12), tzinfo=timezone.utc).timestamp()
    content = f"heatmap memory {day.isoformat()} #{index}"
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        created_at=created_at,
    )
    success, message = await storage.store(memory)
    assert success, message


@pytest.mark.asyncio
async def test_heatmap_levels_are_relative_to_the_busiest_day(temp_db_path):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        today = datetime.now(timezone.utc).date()
        quiet_day = today - timedelta(days=3)
        busy_day = today - timedelta(days=1)
        await _store_on(storage, quiet_day, 0)
        for index in range(8):
            await _store_on(storage, busy_day, index)

        response = await get_activity_heatmap(
            days=7, store="default", storage=storage, user=None
        )
        levels = {item.date: (item.count, item.level) for item in response.data}

        assert response.max_count == 8
        assert levels[busy_day.isoformat()] == (8, 4)
        # 1 of 8 is the lowest non-zero level, not the darkest.
        assert levels[quiet_day.isoformat()] == (1, 1)
    finally:
        await storage.close()
