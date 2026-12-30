"""Exercise skill discovery over the SDK wire and the separate HTTP shim."""

import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
import yaml
from mcp import types
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.message import SessionMessage

from mcp_memory_service.server import MemoryServer

pytestmark = pytest.mark.asyncio
EXTENSION = "io.modelcontextprotocol/skills"
URI = "skill://remember-session/SKILL.md"
PLUGIN = Path(__file__).parents[2] / "claude-hooks/skills/remember-session/SKILL.md"


@asynccontextmanager
async def sdk(server, monkeypatch):
    app = server.server
    async with create_client_server_memory_streams() as ((rx, tx), streams):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(app.run, *streams, app.create_initialization_options())

            async def request(method, **params):
                message = types.JSONRPCRequest(
                    jsonrpc="2.0", id=1, method=method, params=params,
                )
                await tx.send(SessionMessage(types.JSONRPCMessage(message)))
                with anyio.fail_after(5):
                    reply = (await rx.receive()).message.root
                if method == "initialize":
                    ready = types.JSONRPCNotification(
                        jsonrpc="2.0", method="notifications/initialized",
                    )
                    await tx.send(SessionMessage(types.JSONRPCMessage(ready)))
                return reply.model_dump(mode="json", by_alias=True, exclude_none=True)

            try:
                yield request
            finally:
                tasks.cancel_scope.cancel()


@asynccontextmanager
async def http(server, monkeypatch):
    from mcp_memory_service.web.api import mcp

    monkeypatch.setattr(mcp, "_get_memory_server", lambda: server)

    async def request(method, **params):
        response = await mcp.mcp_endpoint(
            mcp.MCPRequest(id=1, method=method, params=params),
            http_request=None, user=None,
        )
        return json.loads(response.body)

    yield request


async def initialize(request):
    response = await request(
        "initialize", protocolVersion="2025-11-25",
        capabilities={}, clientInfo={"name": "test", "version": "1"},
    )
    return response["result"]["capabilities"]


@pytest.mark.parametrize("transport", [sdk, http])
@pytest.mark.parametrize("setting", [None, "false", "invalid"])
async def test_disabled(monkeypatch, transport, setting):
    monkeypatch.delenv("MCP_MEMORY_ENABLE_SKILLS", raising=False)
    if setting:
        monkeypatch.setenv("MCP_MEMORY_ENABLE_SKILLS", setting)
    async with transport(MemoryServer(storage=SimpleNamespace()), monkeypatch) as call:
        capabilities = await initialize(call)
        assert EXTENSION not in capabilities.get("extensions", {})
        if transport is http:
            assert capabilities == {"tools": {}}
            assert (await call("resources/list"))["error"]["code"] == -32601
        assert "error" in await call("skills/list")
        assert "error" in await call("skills/get", uri=URI)
        assert "Remember Session" not in str(await call("resources/read", uri=URI))


@pytest.mark.parametrize("transport", [sdk, http])
async def test_static_skill(monkeypatch, transport, tmp_path):
    monkeypatch.setenv("MCP_MEMORY_ENABLE_SKILLS", "true")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "SKILL.md").write_text("untrusted")
    server = MemoryServer(storage=SimpleNamespace())
    async with transport(server, monkeypatch) as call:
        caps = await initialize(call)
        assert "resources" in caps
        assert caps["extensions"][EXTENSION] == {}
        listing = (await call("skills/list"))["result"]
        entry, = listing["skills"]
        fetched = (await call("skills/get", uri=URI))["result"]
        assert fetched["skill"] == entry
        read = (await call("resources/read", uri=URI))["result"]
        for result in (listing, fetched, read):
            assert result["resultType"] == "complete"
            assert result["cacheScope"] == "public"
            assert result["ttlMs"] >= 0
        data = PLUGIN.read_bytes()
        assert entry == {
            "uri": URI,
            "frontmatter": yaml.safe_load(data.decode().split("---", 2)[1]),
            "resources": [{
                "uri": URI, "size": len(data),
                "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            }],
        }
        assert read["contents"] == [
            {"uri": URI, "mimeType": "text/markdown", "text": data.decode()}
        ]
        resources = (await call("resources/list"))["result"]["resources"]
        skills = [r for r in resources if r["uri"].startswith("skill:")]
        assert [r["uri"] for r in skills] == [URI]
        assert skills[0]["name"] == "remember-session"
        assert skills[0]["description"] == entry["frontmatter"]["description"]
        assert (await call("ping"))["result"] == {}


@pytest.mark.parametrize("transport", [sdk, http])
async def test_only_exact_package_uri(monkeypatch, transport):
    monkeypatch.setenv("MCP_MEMORY_ENABLE_SKILLS", "1")
    async with transport(MemoryServer(storage=SimpleNamespace()), monkeypatch) as call:
        await initialize(call)
        for uri in (
            "skill://other/SKILL.md",
            URI + "?store=x",
            URI + "/../secret",
            "skill://remember-session/sub/../SKILL.md",
            "skill://remember-session/%2e/SKILL.md",
        ):
            for method in ("skills/get", "resources/read"):
                assert (await call(method, uri=uri))["error"]["code"] == -32602
        assert (await call("skills/list", cursor="unknown"))["error"]["code"] == -32602
        assert (await call("skills/get"))["error"]["code"] == -32602
        if transport is http:
            response = await call("resources/read", uri="memory://stats")
            assert response["error"]["code"] == -32602


async def test_sdk_memory_and_tools_still_available(monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_ENABLE_SKILLS", "true")
    server = MemoryServer(storage=SimpleNamespace())
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:project")
    async with sdk(server, monkeypatch) as call:
        await initialize(call)
        assert (await call("tools/list"))["result"]["tools"]
        assert (await call("prompts/list"))["result"]["prompts"]
        denied = await call("resources/read", uri="memory://stats")
        assert "insufficient_scope" in denied["error"]["message"]
        assert "contents" in (await call("resources/read", uri=URI))["result"]


async def test_http_default_handshake(monkeypatch):
    from mcp_memory_service import __version__

    monkeypatch.delenv("MCP_MEMORY_ENABLE_SKILLS", raising=False)
    async with http(MemoryServer(storage=SimpleNamespace()), monkeypatch) as call:
        assert await call("initialize") == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mcp-memory-service", "version": __version__},
            },
        }
