"""GET /api/consolidation/status reports every scheduled horizon (#2097).

The dashboard's consolidation card says "not scheduled on this node" when the
status has no next run, and shows the next run time otherwise.
"""

import os
from datetime import datetime

import pytest

from mcp_memory_service.api import operations
from mcp_memory_service.consolidation.base import ConsolidationConfig
from mcp_memory_service.consolidation.consolidator import DreamInspiredConsolidator
from mcp_memory_service.consolidation.scheduler import ConsolidationScheduler
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.web.api import consolidation as consolidation_api
from mcp_memory_service.web.oauth.middleware import AuthenticationResult

USER = AuthenticationResult(
    authenticated=True, client_id="test-client", scope="read", auth_method="test"
)


@pytest.fixture
async def storage(temp_db_path):
    s = SqliteVecMemoryStorage(os.path.join(temp_db_path, "test.db"))
    await s.initialize()
    yield s
    await s.close()


@pytest.fixture
async def status_of(storage, monkeypatch):
    """The status route's answer for a real scheduler with *schedule*."""
    schedulers = []

    async def status(schedule, manual=()):
        consolidator = DreamInspiredConsolidator(storage, ConsolidationConfig())
        scheduler = ConsolidationScheduler(consolidator, schedule)
        schedulers.append(scheduler)
        assert await scheduler.start()
        for horizon in manual:
            assert await scheduler.trigger_consolidation(horizon, immediate=False)
        monkeypatch.setattr(operations, "get_scheduler", lambda: scheduler)
        return await consolidation_api.get_scheduler_status(user=USER)

    yield status
    for scheduler in schedulers:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_quarterly_and_yearly_schedules_are_reported(status_of):
    # Quarterly and yearly jobs were left out, so a node that schedules only
    # those read as not scheduled.
    status = await status_of({"quarterly": "01-01 05:00", "yearly": "01-01 06:00"})

    assert status["next_daily"] is None
    assert status["next_weekly"] is None
    assert status["next_monthly"] is None
    assert status["next_quarterly"] is not None
    assert status["next_yearly"] is not None


@pytest.mark.asyncio
async def test_a_pending_manual_run_is_not_the_schedule(status_of):
    # trigger_consolidation(immediate=False) adds manual_consolidation_daily_<ts>.
    # Matched by substring, it reported a daily schedule that does not exist.
    status = await status_of({"yearly": "01-01 06:00"}, manual=["daily"])

    assert status["next_daily"] is None
    assert status["next_yearly"] is not None


@pytest.mark.asyncio
async def test_next_run_times_carry_the_server_utc_offset(status_of):
    # Without an offset a browser in another timezone reads the time as its own.
    status = await status_of({"daily": "02:00"})

    assert datetime.fromisoformat(status["next_daily"]).utcoffset() is not None
