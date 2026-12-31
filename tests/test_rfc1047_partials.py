"""Tests for RFC 1047 §3 and §7 partial closures.

A. Contradiction search in scheduler
C. Resource URI for bootstrap profile

The scheduler tests call the real job method on a real sqlite-vec storage with
stubbed embeddings; they do not cover its registration. The resource URI tests
still check local copies of the logic.
"""

import logging
import os
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


# =============================================================================
# A. Contradiction Search in Scheduler (§3)
# =============================================================================


@pytest_asyncio.fixture
async def storage(temp_db_path, monkeypatch):
    s = SqliteVecMemoryStorage(os.path.join(temp_db_path, "scheduler.db"))
    await s.initialize()
    # Same vector for every text, so texts that differ enough count as a conflict.
    vector = [1.0] + [0.0] * (s.embedding_dimension - 1)
    monkeypatch.setattr(s, "_generate_embedding", lambda *a, **kw: vector)
    yield s
    await s.close()


async def _store(storage, content):
    memory = Memory(content=content, content_hash=generate_content_hash(content))
    ok, message = await storage.store(memory, skip_semantic_dedup=True)
    assert ok, message


async def _run_check(storage, caplog):
    """Run the scheduled job and return its warnings about the contradiction check."""
    server = MemoryServer(storage=storage)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await server._scheduled_contradiction_check()
    messages = [r.getMessage() for r in caplog.records]
    return [m for m in messages if "contradiction" in m.lower()]


class TestContradictionScheduler:
    """§3: Scheduler runs contradiction check alongside distill."""

    @pytest.mark.asyncio
    async def test_silent_without_conflicts(self, storage, caplog):
        """No open conflict: neither a report nor a failure is logged (#2529)."""
        await _store(storage, "The project database is PostgreSQL 15")
        assert await storage.get_conflicts() == []

        assert await _run_check(storage, caplog) == []

    @pytest.mark.asyncio
    async def test_warns_with_count_on_open_conflict(self, storage, caplog):
        """An open conflict is reported with its count (#2529)."""
        await _store(storage, "The project database is PostgreSQL 15")
        await _store(storage, "We moved everything over to MySQL last week")
        assert len(await storage.get_conflicts()) == 1

        assert await _run_check(storage, caplog) == [
            "Contradiction check: 1 unresolved conflict(s)"
        ]

    @pytest.mark.asyncio
    async def test_storage_failure_is_logged_not_raised(
        self, storage, caplog, monkeypatch
    ):
        """A failing storage must not break the scheduler job."""
        failing = AsyncMock(side_effect=RuntimeError("database is locked"))
        monkeypatch.setattr(storage, "get_conflicts", failing)

        assert await _run_check(storage, caplog) == [
            "Scheduled contradiction_check failed (non-fatal): database is locked"
        ]


# =============================================================================
# C. Resource URI Bootstrap (§7)
# =============================================================================


class TestResourceURIBootstrap:
    """§7: Bootstrap profile exposed as MCP Resource."""

    def test_bootstrap_resource_uri_format(self):
        """URI follows pattern memory://agent/{id}/bootstrap."""
        def _get_bootstrap_resource_uri(agent_id: str) -> str:
            return f"memory://agent/{agent_id}/bootstrap"

        assert _get_bootstrap_resource_uri("kiro") == "memory://agent/kiro/bootstrap"
        assert _get_bootstrap_resource_uri("claude-code") == "memory://agent/claude-code/bootstrap"

    @pytest.mark.asyncio
    async def test_resource_read_returns_profile_content(self):
        """resources/read with bootstrap URI returns formatted profile."""
        profile_handler = AsyncMock(return_value=[
            MagicMock(text="❌ NUNCA: test avoidance\n✅ SEMPRE: test convention")
        ])

        async def _read_bootstrap_resource(agent_id: str, handler):
            result = await handler({"agent_ids": [agent_id]})
            if result and hasattr(result[0], 'text'):
                return result[0].text
            return ""

        content = await _read_bootstrap_resource("kiro", profile_handler)
        assert "NUNCA" in content
        assert "SEMPRE" in content
        profile_handler.assert_called_once_with({"agent_ids": ["kiro"]})

    @pytest.mark.asyncio
    async def test_resource_read_unknown_agent_returns_content(self):
        """Unknown agent_id still returns a profile (not error)."""
        profile_handler = AsyncMock(return_value=[
            MagicMock(text="## Bootstrap Profile\nNo specific data for this agent.")
        ])

        async def _read_bootstrap_resource(agent_id: str, handler):
            result = await handler({"agent_ids": [agent_id]})
            if result and hasattr(result[0], 'text'):
                return result[0].text
            return ""

        content = await _read_bootstrap_resource("unknown_agent_xyz", profile_handler)
        assert content  # Not empty
        assert "Bootstrap" in content

    def test_bootstrap_uri_parsed_correctly(self):
        """URI parser extracts agent_id from memory://agent/{id}/bootstrap."""
        def _parse_bootstrap_uri(uri: str):
            # memory://agent/{agent_id}/bootstrap
            if uri.startswith("memory://agent/") and uri.endswith("/bootstrap"):
                agent_id = uri[len("memory://agent/"):-len("/bootstrap")]
                return agent_id
            return None

        assert _parse_bootstrap_uri("memory://agent/kiro/bootstrap") == "kiro"
        assert _parse_bootstrap_uri("memory://agent/claude-code/bootstrap") == "claude-code"
        assert _parse_bootstrap_uri("memory://stats") is None
        assert _parse_bootstrap_uri("memory://agent/kiro/other") is None
