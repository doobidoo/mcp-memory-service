"""Regression test: unknown tool calls must return CallToolResult with isError=True."""

import json

import pytest
from mcp import types

from mcp_memory_service.server import MemoryServer


@pytest.mark.asyncio
async def test_unknown_tool_returns_call_tool_result_is_error() -> None:
    """Calling an unregistered tool must set MCP CallToolResult.isError=True."""
    server = MemoryServer()

    direct_result = await server.handle_call_tool("nonexistent_tool_probe", {})
    assert isinstance(direct_result, types.CallToolResult)
    assert direct_result.isError is True
    assert len(direct_result.content) == 1
    assert json.loads(direct_result.content[0].text) == {
        "error": "Unknown tool: nonexistent_tool_probe"
    }

    call_handler = server.server.request_handlers[types.CallToolRequest]
    req = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(name="nonexistent_tool_probe", arguments={}),
    )
    wire_result = (await call_handler(req)).root
    assert isinstance(wire_result, types.CallToolResult)
    assert wire_result.isError is True
    assert json.loads(wire_result.content[0].text) == {
        "error": "Unknown tool: nonexistent_tool_probe"
    }
