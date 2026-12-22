"""Discovery profiles must preserve canonical routing and authorization."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp import types

from mcp_memory_service.server import MemoryServer
from mcp_memory_service.tools.registry import TOOL_REGISTRY

MINIMAL = {
    "memory_store", "memory_search", "memory_list", "memory_update", "memory_delete",
}
CORE = MINIMAL | {
    "memory_session", "memory_detail", "memory_graph", "memory_quality",
    "memory_maintain", "memory_health", "memory_ingest",
}
FULL = {tool.name for tool in TOOL_REGISTRY}
pytestmark = pytest.mark.asyncio


def make_server(monkeypatch, profile):
    if profile is None:
        monkeypatch.delenv("MCP_MEMORY_TOOL_PROFILE", raising=False)
    else:
        monkeypatch.setenv("MCP_MEMORY_TOOL_PROFILE", profile)
    return MemoryServer(storage=SimpleNamespace(get_by_hash_is_store_scoped=True))


@pytest.mark.parametrize("profile,expected", [
    (None, FULL), ("full", FULL), ("typo", FULL),
    ("minimal", MINIMAL), (" CORE ", CORE),
])
async def test_discovery(monkeypatch, profile, expected):
    server = make_server(monkeypatch, profile)
    tools = await server.list_tools()
    assert {t.name for t in tools} == expected
    assert len(tools) == len(expected)
    server.remote_transport = True
    remote = {t.name: t for t in await server.list_tools()}
    assert set(remote) == expected - {"memory_harvest", "memory_ingest"}
    if expected == CORE:
        assert "harvest" not in json.dumps(remote["memory_session"].inputSchema)
        assert not remote["memory_graph"].annotations.readOnlyHint
        assert remote["memory_maintain"].annotations.destructiveHint


async def sdk_call(server, name, args):
    handler = server.server.request_handlers[types.CallToolRequest]
    req = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(name=name, arguments=args),
    )
    return (await handler(req)).root


@pytest.mark.parametrize("name,action,target,args", [
    ("memory_store", None, "memory_store", {"content": "x"}),
    ("memory_store", "session", "memory_store_session",
     {"turns": [{"role": "user", "content": "hello"}]}),
    ("memory_session", "bootstrap", "memory_bootstrap_profile", {"agent_ids": ["a"]}),
    ("memory_session", "harvest", "memory_harvest", {}),
    ("memory_quality", "conflicts", "memory_conflicts", {}),
    ("memory_quality", "resolve", "memory_resolve",
     {"winner_hash": "a", "loser_hash": "b"}),
    ("memory_graph", "explore", "memory_explore", {"query": "x"}),
    ("memory_graph", "ontology_get", "memory_ontology", {"action": "get"}),
    ("memory_health", "stats", "memory_stats", {}),
    ("memory_maintain", "cleanup", "memory_cleanup", {}),
    ("memory_maintain", "distill", "memory_distill", {"dry_run": True}),
    ("memory_maintain", "status", "memory_consolidate", {"action": "status"}),
    ("memory_quarantine_list", None, "memory_quarantine_list", {}),
])
async def test_sdk_routes(monkeypatch, name, action, target, args):
    server = make_server(monkeypatch, "core")
    handler = AsyncMock(return_value=[types.TextContent(type="text", text="ok")])
    seen = []

    def resolve(tool):
        seen.append(tool)
        return handler

    monkeypatch.setattr("mcp_memory_service.tools.routing.resolve_handler", resolve)
    request = dict(args, action=action) if action else args
    result = await sdk_call(server, name, request)
    assert not result.isError, result.content
    assert seen == [target]
    handler.assert_awaited_once_with(server, args)


async def test_remote_scope_and_local_only(monkeypatch):
    server = make_server(monkeypatch, "core")
    server.remote_transport = True
    handler = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "mcp_memory_service.tools.routing.resolve_handler", lambda _: handler,
    )
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:alpha")
    await server.call_tool("memory_graph", {
        "action": "explore", "store": "alpha", "query": "x",
    })
    handler.assert_awaited_once()
    for action in ["ontology_get", "connected", "explore"]:
        with pytest.raises(PermissionError):
            await server.call_tool("memory_graph", {
                "action": action, "store": "beta", "query": "x",
            })
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read")
    await server.call_tool("memory_quality", {"action": "conflicts"})
    await server.call_tool("memory_graph", {"action": "ontology_get"})
    with pytest.raises(PermissionError):
        await server.call_tool("memory_graph", {"action": "ontology_add_type"})
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read write")
    result = await server.call_tool("memory_session", {"action": "harvest"})
    assert result.isError
    assert handler.await_count == 3


async def test_core_profile_evidence_write_and_context(monkeypatch):
    """record_evidence is a write on the grouped tool, and explore's context
    survives the union schema (#1580)."""
    server = make_server(monkeypatch, "core")
    handler = AsyncMock(return_value=[types.TextContent(type="text", text="ok")])
    seen = []

    def resolve(tool):
        seen.append(tool)
        return handler

    monkeypatch.setattr("mcp_memory_service.tools.routing.resolve_handler", resolve)
    schema = {t.name: t for t in await server.list_tools()}["memory_graph"].inputSchema
    assert "record_evidence" in schema["properties"]["action"]["enum"]
    # The union is built with setdefault, so a name an earlier target already
    # had would be shadowed in discovery. This one is explore's own.
    assert schema["properties"]["context"]["required"] == ["error_hash"]

    evidence = {
        "action": "record_evidence", "remedy_hash": "a", "error_hash": "b",
        "observation_id": "o1", "outcome": "success",
        "conditions": {"sqlite.extended_code": 5}, "evidence_ref": "logs/run-7",
        "observed_at": "2026-12-21T02:00:00Z",
    }
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read")
    with pytest.raises(PermissionError):
        await server.call_tool("memory_graph", evidence)
    handler.assert_not_awaited()

    context = {"error_hash": "e", "facts": {"sqlite.extended_code": 517}}
    await server.call_tool("memory_graph", {
        "action": "explore", "query": "x", "context": context,
    })
    assert seen == ["memory_explore"]
    handler.assert_awaited_once_with(server, {"query": "x", "context": context})

    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read write")
    await server.call_tool("memory_graph", evidence)
    assert seen == ["memory_explore", "memory_graph"]


async def test_minimal_hidden_tools_keep_scope_and_validation(monkeypatch):
    server = make_server(monkeypatch, "minimal")
    assert not await server.tool_requires_write("memory_stats")
    assert await server.tool_requires_write("unknown")
    handler = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "mcp_memory_service.tools.routing.resolve_handler", lambda _: handler,
    )
    assert (await sdk_call(server, "memory_commit_session", {})).isError
    handler.assert_not_awaited()


async def test_http_profile_and_scope(monkeypatch):
    from mcp_memory_service.web import dependencies
    from mcp_memory_service.web.api import mcp
    from mcp_memory_service.web.oauth.middleware import AuthenticationResult

    monkeypatch.setenv("MCP_MEMORY_TOOL_PROFILE", "core")
    monkeypatch.setattr(mcp, "_memory_server", None)
    monkeypatch.setattr(dependencies, "get_storage", lambda: SimpleNamespace())
    user = AuthenticationResult(
        authenticated=True, client_id="test", scope="read", auth_method="test",
    )

    async def request(method, **params):
        return await mcp.mcp_endpoint(
            mcp.MCPRequest(id=1, method=method, params=params),
            http_request=SimpleNamespace(headers={}, client=None),
            user=user,
        )

    async def call(name, action):
        return await request("tools/call", name=name, arguments={"action": action})

    tools = json.loads((await request("tools/list")).body)["result"]["tools"]
    assert {t["name"] for t in tools} == CORE - {"memory_ingest"}
    assert "harvest" not in json.dumps(tools)
    stats = await call("memory_health", "stats")
    result = json.loads(stats.body)["result"]
    assert "storage_cache" in json.loads(result["content"][0]["text"])
    denied = await call("memory_session", "commit")
    assert denied.status_code == 403
    local = await call("memory_session", "harvest")
    assert json.loads(local.body)["error"]["code"] == -32601
    invalid = await call("memory_maintain", "bad")
    assert json.loads(invalid.body)["error"]["code"] == -32602


async def test_invalid_group_arguments_never_reach_handler(monkeypatch):
    server = make_server(monkeypatch, "core")
    handler = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "mcp_memory_service.tools.routing.resolve_handler", lambda _: handler,
    )
    for name, args in [
        ("memory_session", {"action": "commit", "agent_id": "one"}),
        ("memory_store", {"action": "session", "content": "not turns"}),
        ("memory_maintain", {"action": "cleanup", "dry_run": True}),
    ]:
        assert (await sdk_call(server, name, args)).isError
    handler.assert_not_awaited()


async def test_discovery_payload_reduction(monkeypatch):
    sizes = {}
    for profile in ("full", "core", "minimal"):
        server = make_server(monkeypatch, profile)
        response = types.ListToolsResult(tools=await server.list_tools())
        sizes[profile] = len(response.model_dump_json(exclude_none=True).encode())
    print("tools/list UTF-8 bytes", sizes)
    assert sizes["minimal"] < sizes["core"] < sizes["full"]


async def test_session_round_trip_with_sqlite(monkeypatch, tmp_path):
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    monkeypatch.setenv("MCP_MEMORY_TOOL_PROFILE", "core")
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    storage = SqliteVecMemoryStorage(str(tmp_path / "profiles.db"))
    await storage.initialize()
    try:
        server = MemoryServer(storage=storage)
        result = await sdk_call(server, "memory_store", {
            "action": "session",
            "session_id": "profile-test",
            "turns": [{"role": "user", "content": "Profile round trip"}],
        })
        assert not result.isError, result.content
        rows = await storage.search_by_tag(["session:profile-test"])
        assert [row.content for row in rows] == ["[user] Profile round trip"]
    finally:
        await storage.close()


async def test_actions_and_original_names_share_rate_limit(monkeypatch):
    monkeypatch.setenv("MCP_RATE_LIMIT_memory_stats", "1")
    server = make_server(monkeypatch, "core")
    first = await server.call_tool(
        "memory_health", {"action": "stats"}, caller_identity="agent:one",
    )
    assert isinstance(first, list)
    second = await server.call_tool("memory_stats", {}, caller_identity="agent:one")
    assert second.isError
    assert "rate_limit" in second.content[0].text


@pytest.mark.parametrize("profile", ["full", "core"])
async def test_maintenance_choices_explain_side_effects(monkeypatch, profile):
    server = make_server(monkeypatch, profile)
    tools = {t.name: t for t in await server.list_tools()}
    grouped = profile == "core"
    merge = tools["memory_maintain" if grouped else "memory_consolidate"]
    cleanup = tools["memory_maintain" if grouped else "memory_cleanup"]
    distill = tools["memory_maintain" if grouped else "memory_distill"]
    assert merge.annotations.destructiveHint is True
    assert "merged_content" in merge.description
    assert "deletes" in merge.description.lower()
    assert "duplicates" in cleanup.description
    assert "no preview" in cleanup.description.lower()
    assert "keeps" in distill.description and "originals" in distill.description
    for tool in (distill, tools["memory_quality"]):
        assert "dry_run" in tool.description
    assert "conflicts" in tools["memory_quality"].description
    assert "remove duplicates" not in tools["memory_quality"].description


async def test_write_choices_identify_inputs_up_front(monkeypatch):
    server = make_server(monkeypatch, "full")
    descriptions = {t.name: t.description for t in await server.list_tools()}
    for name, source in {
        "memory_store": "content",
        "memory_store_session": "turns",
        "memory_commit_session": "task_summary",
        "memory_ingest": "file_path",
        "memory_harvest": "transcript",
    }.items():
        assert source in descriptions[name].splitlines()[0].lower()
    assert "dry_run" in descriptions["memory_harvest"]
    assert "chunks" in descriptions["memory_store_session"]


async def test_http_rejects_non_object_arguments(monkeypatch):
    from mcp_memory_service.web.api import mcp

    monkeypatch.setattr(mcp, "_memory_server", make_server(monkeypatch, "core"))
    req = mcp.MCPRequest(
        id=1, method="tools/call",
        params={"name": "memory_session", "arguments": ["harvest"]},
    )
    response = await mcp.mcp_endpoint(req, http_request=None, user=None)
    assert json.loads(response.body)["error"]["code"] == -32602


async def test_group_schemas_require_fields_for_the_selected_action(monkeypatch):
    from jsonschema import Draft202012Validator

    server = make_server(monkeypatch, "core")
    schemas = {t.name: t.inputSchema for t in await server.list_tools()}
    for name, action, required in [
        ("memory_store", None, {"content": "note"}),
        ("memory_store", "store", {"content": "note"}),
        ("memory_store", "session", {"turns": [{"role": "user", "content": "hi"}]}),
        ("memory_session", "bootstrap", {"agent_ids": ["a"]}),
        ("memory_session", "commit", {
            "session_id": "s", "agent_id": "a", "task_summary": "x", "outcome": "success",
        }),
        ("memory_session", "harvest", {}),
        ("memory_quality", "resolve", {"winner_hash": "a", "loser_hash": "b"}),
        ("memory_graph", "explore", {"query": "notes"}),
        ("memory_health", None, {}),
    ]:
        validator = Draft202012Validator(schemas[name])
        args = dict(required, action=action) if action else required
        assert validator.is_valid(args), (name, action)
        for field in required:
            incomplete = {k: v for k, v in args.items() if k != field}
            assert not validator.is_valid(incomplete), (name, action, field)
