# Copyright 2026 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""sqlite-vec has to answer ``get_all_tags()``.

The MCP resource ``memory://tags`` and the ``memory://tag/<tag>`` entries of
``resources/list`` read ``storage.get_all_tags()``. Cloudflare and Milvus
implement it, hybrid delegates to its primary, but the SQLite mixins did not,
so the base-class stub answered ``[]``: on the default backend, and on hybrid,
the tags resource always reported no tags and no tag resources were listed.
"""

import hashlib
import json

import pytest
import pytest_asyncio
from mcp import types

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@pytest_asyncio.fixture
async def storage(tmp_path):
    s = SqliteVecMemoryStorage(str(tmp_path / "tags.db"))
    await s.initialize()
    try:
        yield s
    finally:
        await s.close()


def _hash(content: str) -> str:
    return hashlib.sha256(content.strip().lower().encode()).hexdigest()


async def _store(storage, content: str, tags, store: str = "default") -> str:
    memory = Memory(content=content, content_hash=_hash(content), tags=tags)
    success, message = await storage.store(memory, store=store)
    assert success, message
    return memory.content_hash


def _server_on(storage) -> MemoryServer:
    server = MemoryServer()
    server.storage = storage
    server._storage_initialized = True
    return server


async def _read_resource(server: MemoryServer, uri: str) -> str:
    handler = server.server.request_handlers[types.ReadResourceRequest]
    request = types.ReadResourceRequest(
        method="resources/read",
        params=types.ReadResourceRequestParams(uri=uri),
    )
    result = (await handler(request)).root
    return result.contents[0].text


@pytest.mark.asyncio
async def test_get_all_tags_lists_each_live_tag_once(storage):
    await _store(storage, "python decorators wrap functions", ["python", "reference"])
    await _store(storage, "pytest fixtures are injected by name", ["python", "testing"])
    await _store(storage, "a memory in another store", ["work"], store="work")
    gone = await _store(storage, "a deleted memory", ["obsolete", "python"])
    await storage.delete(gone)

    tags = await storage.get_all_tags()

    # Sorted and unique, like the Cloudflare and Milvus backends; every store
    # is covered, as get_all_tags_with_counts() does without a store.
    assert tags == ["python", "reference", "testing", "work"]


@pytest.mark.asyncio
async def test_get_all_tags_on_an_empty_database(storage):
    assert await storage.get_all_tags() == []


@pytest.mark.asyncio
async def test_tags_resource_reports_the_stored_tags(storage):
    await _store(storage, "python decorators wrap functions", ["python", "reference"])
    server = _server_on(storage)

    body = json.loads(await _read_resource(server, "memory://tags"))

    assert body == {"tags": ["python", "reference"], "count": 2}


@pytest.mark.asyncio
async def test_resources_list_offers_one_resource_per_tag(storage):
    await _store(storage, "python decorators wrap functions", ["python", "reference"])
    server = _server_on(storage)
    handler = server.server.request_handlers[types.ListResourcesRequest]

    result = (await handler(types.ListResourcesRequest(method="resources/list"))).root
    uris = {str(resource.uri) for resource in result.resources}

    assert {"memory://tag/python", "memory://tag/reference"} <= uris


async def _list_resource_uris(server: MemoryServer) -> set:
    handler = server.server.request_handlers[types.ListResourcesRequest]
    result = (await handler(types.ListResourcesRequest(method="resources/list"))).root
    return {str(resource.uri) for resource in result.resources}


@pytest.mark.asyncio
async def test_resources_list_hides_tags_from_a_store_restricted_token(
    storage, monkeypatch
):
    # Tags span every store, and resources/read already refuses a token that
    # can only read one store, so resources/list must not show it tag names
    # from other stores either.
    await _store(storage, "a memory in the work store", ["work-secret"], store="work")
    server = _server_on(storage)

    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read:default")
    uris = await _list_resource_uris(server)
    assert "memory://tags" in uris
    assert not any(uri.startswith("memory://tag/") for uri in uris)

    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read")
    assert "memory://tag/work-secret" in await _list_resource_uris(server)


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["a%2fb", "50%", "c++ notes"])
async def test_listed_tag_resource_reads_back_its_own_memories(storage, tag):
    # resources/read unquotes the tag in memory://tag/<tag>, so resources/list
    # has to quote it, or "a%2fb" would read back as "a/b". The other two tags
    # check that quoting keeps "%", "+" and spaces intact.
    await _store(storage, "the memory under the odd tag", [tag])
    await _store(storage, "a memory under a look-alike tag", ["a/b"])
    server = _server_on(storage)

    uris = await _list_resource_uris(server)
    look_alike = {"memory://tag/a/b", "memory://tag/a%2Fb"}
    [uri] = [u for u in uris if u.startswith("memory://tag/") and u not in look_alike]
    body = json.loads(await _read_resource(server, uri))

    assert body["tag"] == tag
    assert [m["content"] for m in body["memories"]] == ["the memory under the odd tag"]
