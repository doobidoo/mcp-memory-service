"""``resources/read`` can be confined to one store (#1880).

The resource URIs carried no store, so a credential scoped to one store was
refused outright. ``?store=<name>`` names the store, and the credential has to
grant it.
"""

import json

import pytest
from mcp import types

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

SCOPED = [
    "memory://stats",
    "memory://tags",
    "memory://recent/10",
    "memory://tag/shared",
    "memory://search/notes",
]


@pytest.fixture
async def server(tmp_path):
    storage = SqliteVecMemoryStorage(str(tmp_path / "stores.db"))
    await storage.initialize()
    for store, content, tags in [
        ("alpha", "alpha notes on gardening", ["shared", "only-alpha"]),
        ("beta", "beta notes on gardening", ["shared", "only-beta"]),
        ("beta", "beta notes on cooking", ["shared"]),
    ]:
        memory = Memory(
            content=content, content_hash=generate_content_hash(content), tags=tags
        )
        ok, message = await storage.store(memory, store=store)
        assert ok, message
    server = MemoryServer()
    server.storage = storage
    server._storage_initialized = True
    yield server
    await storage.close()


async def _read(server, uri):
    handler = server.server.request_handlers[types.ReadResourceRequest]
    request = types.ReadResourceRequest(
        method="resources/read", params=types.ReadResourceRequestParams(uri=uri)
    )
    return json.loads((await handler(request)).root.contents[0].text)


@pytest.mark.parametrize("uri", SCOPED)
async def test_a_store_credential_reads_only_its_store(server, monkeypatch, uri):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:alpha")
    body = await _read(server, f"{uri}?store=alpha")

    assert "error" not in body
    assert body["store"] == "alpha"
    assert "beta" not in json.dumps(body)


@pytest.mark.parametrize("uri, expected", [
    ("memory://stats", {"total_memories": 2}),
    ("memory://tags", {"tags": ["only-beta", "shared"], "count": 2}),
    ("memory://recent/1", {"count": 1}),
    ("memory://tag/shared", {"tag": "shared", "count": 2}),
    ("memory://search/notes", {"query": "notes", "count": 2}),
])
async def test_the_selected_data_is_complete(server, monkeypatch, uri, expected):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:beta")
    body = await _read(server, f"{uri}?store=beta")
    assert {key: body[key] for key in expected} == expected


@pytest.mark.parametrize("uri", SCOPED)
@pytest.mark.parametrize("selector", ["", "?store=beta", "?store=all"])
async def test_a_store_credential_is_refused_anything_else(
    server, monkeypatch, uri, selector
):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:alpha write:beta")
    with pytest.raises(PermissionError, match="insufficient_scope"):
        await _read(server, uri + selector)


async def test_resources_that_cannot_be_confined_refuse_a_store(server, monkeypatch):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:alpha")
    body = await _read(server, "memory://agent/default/bootstrap?store=alpha")
    assert "error" in body


async def test_a_backend_that_cannot_confine_is_refused(server, monkeypatch):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:alpha")
    monkeypatch.setattr(type(server.storage), "get_by_hash_is_store_scoped", False)
    with pytest.raises(PermissionError, match="cannot confine"):
        await _read(server, "memory://tags?store=alpha")


@pytest.mark.parametrize("scope", ["read", None])
async def test_a_global_reader_may_select_a_store_or_none(server, monkeypatch, scope):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: scope)

    selected = await _read(server, "memory://tags?store=alpha")
    assert selected["tags"] == ["only-alpha", "shared"]
    everything = await _read(server, "memory://tags")
    assert everything == {"tags": ["only-alpha", "only-beta", "shared"], "count": 3}
    assert await _read(server, "memory://tags?store=all") == everything


async def test_a_question_mark_in_a_query_is_not_a_selector(server, monkeypatch):
    monkeypatch.setattr(server, "_caller_scope_str", lambda: None)
    plain = await _read(server, "memory://search/notes?")
    assert plain["query"].startswith("notes")
    escaped = await _read(server, "memory://search/which%20store%3Fstore=beta")
    assert escaped["query"] == "which store?store=beta"
