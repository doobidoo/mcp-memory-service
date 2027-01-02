"""memory_consolidate must not write when the caller asks for a dry run."""

import os

import pytest
import pytest_asyncio
from mcp import types

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

pytestmark = pytest.mark.asyncio

SOURCES = ["The blue gateway listens on port 7443.", "Keys rotate every Friday."]
MERGED = "The blue gateway listens on port 7443 and its keys rotate every Friday."
# The name of the same operation in each discovery profile.
TOOLS = [("core", "memory_maintain"), ("full", "memory_consolidate")]


@pytest_asyncio.fixture
async def storage(temp_db_path):
    backend = SqliteVecMemoryStorage(os.path.join(temp_db_path, "merge.db"))
    await backend.initialize()
    for text in SOURCES:
        ok, message = await backend.store(
            Memory(content=text, content_hash=generate_content_hash(text)),
            skip_semantic_dedup=True,
        )
        assert ok, message
    yield backend
    await backend.close()


async def call(monkeypatch, storage, profile, name, args):
    """Call through the SDK handler, so its schema validation runs as well."""
    monkeypatch.setenv("MCP_MEMORY_TOOL_PROFILE", profile)
    server = MemoryServer(storage=storage)
    handler = server.server.request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(name=name, arguments=args),
    )
    return (await handler(request)).root


async def live(storage):
    return {
        text for text in [*SOURCES, MERGED]
        if await storage.get_by_hash(generate_content_hash(text))
    }


def merge_args(**extra):
    return {
        "action": "merge",
        "content_hashes": [generate_content_hash(text) for text in SOURCES],
        "merged_content": MERGED,
        **extra,
    }


@pytest.mark.parametrize("profile,name", TOOLS)
async def test_merge_dry_run_writes_nothing(monkeypatch, storage, profile, name):
    result = await call(monkeypatch, storage, profile, name, merge_args(dry_run=True))
    assert await live(storage) == set(SOURCES)
    assert "Nothing was changed" in result.content[0].text


@pytest.mark.parametrize("profile,name", TOOLS)
async def test_merge_without_dry_run_replaces_the_sources(
    monkeypatch, storage, profile, name,
):
    result = await call(monkeypatch, storage, profile, name, merge_args())
    assert not result.isError
    assert await live(storage) == {MERGED}


@pytest.mark.parametrize("profile,name", TOOLS)
async def test_merge_accepts_dry_run_false(monkeypatch, storage, profile, name):
    await call(monkeypatch, storage, profile, name, merge_args(dry_run=False))
    assert await live(storage) == {MERGED}


@pytest.mark.parametrize("action", ["pause", "resume"])
@pytest.mark.parametrize("profile,name", TOOLS)
async def test_pause_and_resume_refuse_a_dry_run(
    monkeypatch, storage, profile, name, action,
):
    args = {"action": action, "dry_run": True}
    result = await call(monkeypatch, storage, profile, name, args)
    assert f"{action} has no dry run" in result.content[0].text
