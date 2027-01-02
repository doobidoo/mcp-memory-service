"""Exercise the public handoff example with real stdio clients."""

import pytest

from scripts.demo.agent_handoff import DECISION, run_handoff


@pytest.mark.asyncio
async def test_handoff_uses_fresh_sessions_and_an_isolated_store(tmp_path, monkeypatch):
    existing = tmp_path / "personal.db"
    existing.write_bytes(b"leave this alone")
    monkeypatch.setenv("MCP_MEMORY_SQLITE_PATH", str(existing))
    monkeypatch.setenv("MCP_MEMORY_STORAGE_BACKEND", "cloudflare")

    result = await run_handoff()

    assert DECISION not in result["before"]
    assert DECISION in result["after"]
    assert "thumbnail" not in result["after"]
    assert result["stored"] == 10
    assert existing.read_bytes() == b"leave this alone"


@pytest.mark.asyncio
async def test_handoff_rejects_failed_search():
    from unittest.mock import AsyncMock

    from mcp.types import CallToolResult, TextContent

    from scripts.demo.agent_handoff import LOOKUP, _call

    session = AsyncMock()
    session.call_tool.return_value = CallToolResult(
        isError=True, content=[TextContent(type="text", text="failed")]
    )
    with pytest.raises(RuntimeError, match="memory_search failed"):
        await _call(session, "memory_search", LOOKUP)


@pytest.mark.asyncio
@pytest.mark.parametrize("hf_home", [None, "/models/hf"])
async def test_the_server_still_finds_cached_models(tmp_path, monkeypatch, hf_home):
    """HOME is replaced, so a server with the ml extra needs the cache by name."""
    from scripts.demo import agent_handoff

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("HF_HOME", raising=False)
    if hf_home:
        monkeypatch.setenv("HF_HOME", hf_home)
    started = []

    def record(params):
        started.append(params.env)
        raise ConnectionAbortedError

    monkeypatch.setattr(agent_handoff, "stdio_client", record)
    with pytest.raises(ConnectionAbortedError):
        await agent_handoff.run_handoff()

    assert started[0]["HOME"] != str(tmp_path)
    assert started[0]["HF_HOME"] == (hf_home or str(tmp_path / ".cache/huggingface"))
