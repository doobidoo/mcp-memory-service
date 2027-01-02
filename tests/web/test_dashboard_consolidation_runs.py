"""Run the dashboard consolidation card tests (#2097) on real run logs.

The runs come from real consolidations on sqlite-vec, read back through
GET /api/consolidation/runs, and the schedule from GET /api/consolidation/status.
The Node tests render exactly those payloads.
"""

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from mcp_memory_service.api import operations
from mcp_memory_service.consolidation.base import (
    ConsolidationConfig,
    ConsolidationError,
)
from mcp_memory_service.consolidation.consolidator import DreamInspiredConsolidator
from mcp_memory_service.consolidation.scheduler import ConsolidationScheduler
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.web.api import consolidation as consolidation_api
from mcp_memory_service.web.oauth.middleware import AuthenticationResult

ROOT = Path(__file__).resolve().parents[2]
USER = AuthenticationResult(
    authenticated=True, client_id="test-client", scope="read", auth_method="test"
)


@pytest.fixture
async def storage(temp_db_path):
    s = SqliteVecMemoryStorage(os.path.join(temp_db_path, "test.db"))
    await s.initialize()
    yield s
    await s.close()


async def _runs(storage, limit=20, **filters):
    return await consolidation_api.list_consolidation_runs(
        limit=limit, node=filters.get("node"), horizon=filters.get("horizon"),
        storage=storage, user=USER,
    )


async def _status(monkeypatch, scheduler):
    monkeypatch.setattr(operations, "get_scheduler", lambda: scheduler)
    return await consolidation_api.get_scheduler_status(user=USER)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.asyncio
async def test_consolidation_card(storage, monkeypatch, tmp_path):
    consolidator = DreamInspiredConsolidator(storage, ConsolidationConfig())
    monkeypatch.setenv("MCP_AGENT_ID", "node-a")
    await consolidator.consolidate("daily", trigger="scheduled")
    await consolidator.consolidate("weekly")
    monkeypatch.setenv("MCP_AGENT_ID", "node-b")
    await consolidator.consolidate("daily", trigger="scheduled")
    with pytest.raises(ConsolidationError):
        await consolidator.consolidate("hourly")

    scheduler = ConsolidationScheduler(consolidator, {"daily": "02:00"})
    assert await scheduler.start()
    try:
        scheduled = await _status(monkeypatch, scheduler)
    finally:
        await scheduler.stop()

    fixture = {
        "runs": await _runs(storage),
        "nodeA": await _runs(storage, node="node-a"),
        "nodeADaily": await _runs(storage, node="node-a", horizon="daily"),
        "noMatch": await _runs(storage, node="node-a", horizon="yearly"),
        "newestOnly": await _runs(storage, limit=1),
        "statusNone": await _status(monkeypatch, None),
        "statusDaily": scheduled,
    }
    path = tmp_path / "consolidation_runs.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")

    result = await asyncio.to_thread(
        subprocess.run,
        ["node", "--test", "tests/web/test_dashboard_consolidation_runs.cjs"],
        cwd=ROOT,
        env={**os.environ, "CONSOLIDATION_RUNS_FIXTURE": str(path)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
