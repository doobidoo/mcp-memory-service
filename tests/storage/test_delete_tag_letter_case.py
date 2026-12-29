# Copyright 2026 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""memory_delete by tag ignores letter case, and its dry run agrees (#2399).

The handler lowercases the requested tags, but document ingestion stores tags
as typed. The real delete used SQL ``LIKE``, the dry run a case-sensitive
Python check, so the dry run reported 0 for memories the delete removed.
"""

import sqlite3
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server.handlers.memory import handle_memory_delete
from mcp_memory_service.storage.base import _matches_tag_filter
from mcp_memory_service.storage.cloudflare import CloudflareStorage
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.mixins import delete as delete_mixin
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from tests.storage._cloudflare_fakes import _FakeD1

MEMORIES = {
    "atlas": ["ProjectAtlas", "Ops"],
    "atlas_only": ["projectatlas"],
    "atlas_old": ["ProjectAtlasOld", "ops"],
    "accent": ["Équipe", "Ops"],
    "accent_only": ["ÉQUIPE"],
    "japanese": ["計画"],
}

# (requested tags, tag_match, what goes)
CASES = [
    (["ProjectAtlas"], "any", ["atlas", "atlas_only"]),
    (["projectatlas", "équipe"], "any", ["accent", "accent_only", "atlas", "atlas_only"]),
    (["ÉQUIPE"], "any", ["accent", "accent_only"]),
    (["計画"], "any", ["japanese"]),
    (["project"], "any", []),
    (["PROJECTATLAS", "ops"], "all", ["atlas"]),
    (["équipe", "OPS"], "all", ["accent"]),
]


async def _fill(storage):
    names = {}
    for name, tags in MEMORIES.items():
        content = f"Memory {name} for the letter case delete tests."
        memory = Memory(
            content=content, content_hash=generate_content_hash(content), tags=tags
        )
        ok, message = await storage.store(memory)
        assert ok, message
        names[memory.content_hash] = name
    return names


async def _live(storage, names):
    return sorted(names[m.content_hash] for m in await storage.get_all_memories())


async def _check(storage, names, tags, tag_match, expected, **dates):
    """The dry run lists ``expected``, removes nothing, and the delete removes it."""
    filters = {"tags": tags, "tag_match": tag_match, **dates}
    preview = await storage.delete_memories(dry_run=True, **filters)
    assert sorted(names[h] for h in preview["deleted_hashes"]) == expected
    assert await _live(storage, names) == sorted(MEMORIES)

    result = await storage.delete_memories(**filters)
    assert sorted(names[h] for h in result["deleted_hashes"]) == expected
    assert result["deleted_count"] == preview["deleted_count"] == len(expected)
    assert await _live(storage, names) == sorted(set(MEMORIES) - set(expected))


@pytest_asyncio.fixture
async def sqlite(temp_db_path):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        yield storage
    finally:
        await storage.close()


@pytest_asyncio.fixture
async def cloudflare(monkeypatch):
    """Cloudflare storage whose SQL runs on the SQLite stand-in for D1."""
    storage = CloudflareStorage(
        api_token="test-token",
        account_id="test-account",
        vectorize_index="test-index",
        d1_database_id="test-db",
    )
    fake_d1 = _FakeD1(storage)
    monkeypatch.setattr(storage, "_retry_request", fake_d1)
    for name in ("_store_vectorize_vector", "_delete_vectorize_vector"):
        monkeypatch.setattr(storage, name, AsyncMock())
    monkeypatch.setattr(storage, "_generate_embedding", AsyncMock(return_value=[0.1]))
    await storage._initialize_d1_schema()
    yield storage
    fake_d1.db.close()


@pytest_asyncio.fixture
async def milvus(tmp_path, monkeypatch):
    """Milvus Lite with a stub encoder."""
    pytest.importorskip("pymilvus")
    pytest.importorskip("milvus_lite")
    from mcp_memory_service.storage.milvus import MilvusMemoryStorage

    class _Encoder:
        def encode(self, texts, convert_to_numpy=True, **kwargs):
            return np.array([
                np.random.default_rng(len(text)).random(8, dtype=np.float32)
                for text in texts
            ])

    async def _stub_model(self):
        self.embedding_model = _Encoder()
        self.embedding_dimension = 8

    monkeypatch.setattr(MilvusMemoryStorage, "_initialize_embedding_model", _stub_model)
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    storage = MilvusMemoryStorage(
        uri=str(tmp_path / "milvus.db"),
        collection_name=f"mcp_case_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await storage.initialize()
    try:
        yield storage
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("dates", [{}, {"after": "2020-01-01"}], ids=["no_date", "date"])
@pytest.mark.parametrize("tags, tag_match, expected", CASES)
async def test_sqlite_dry_run_and_delete_agree(sqlite, tags, tag_match, expected, dates):
    names = await _fill(sqlite)
    await _check(sqlite, names, tags, tag_match, expected, **dates)


@pytest.mark.asyncio
@pytest.mark.parametrize("tags, tag_match, expected", CASES)
async def test_cloudflare_dry_run_and_delete_agree(cloudflare, tags, tag_match, expected):
    names = await _fill(cloudflare)
    await _check(cloudflare, names, tags, tag_match, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("tags, tag_match, expected", CASES)
async def test_milvus_dry_run_and_delete_agree(milvus, tags, tag_match, expected):
    names = await _fill(milvus)
    await _check(milvus, names, tags, tag_match, expected)


@pytest.mark.asyncio
async def test_hybrid_queues_the_deleted_memories_for_the_cloud(sqlite):
    names = await _fill(sqlite)
    hybrid = HybridMemoryStorage.__new__(HybridMemoryStorage)
    hybrid.primary = sqlite
    hybrid.sync_service = SimpleNamespace(enqueue_operation=AsyncMock())

    await hybrid.delete_by_tags(["équipe"])

    queued = [call.args[0] for call in hybrid.sync_service.enqueue_operation.await_args_list]
    assert sorted(names[op.content_hash] for op in queued) == ["accent", "accent_only"]


@pytest.mark.asyncio
async def test_delete_stays_in_its_store(sqlite):
    names = await _fill(sqlite)
    content = "The same tag in another store."
    other = Memory(
        content=content, content_hash=generate_content_hash(content), tags=["ProjectAtlas"]
    )
    ok, message = await sqlite.store(other, store="work")
    assert ok, message

    result = await sqlite.delete_memories(tags=["projectatlas"])

    assert sorted(names[h] for h in result["deleted_hashes"]) == ["atlas", "atlas_only"]
    assert await sqlite.get_by_hash(other.content_hash, store="work") is not None


@pytest.mark.asyncio
async def test_memory_delete_tool_previews_what_it_deletes(sqlite):
    names = await _fill(sqlite)
    server = SimpleNamespace(
        _ensure_storage_initialized=AsyncMock(return_value=sqlite), memory_service=None
    )
    arguments = {"tags": ["ProjectAtlas"]}

    preview = await handle_memory_delete(server, {**arguments, "dry_run": True})
    assert "2" in preview[0].text, preview[0].text
    assert await _live(sqlite, names) == sorted(MEMORIES)

    await handle_memory_delete(server, arguments)
    assert await _live(sqlite, names) == ["accent", "accent_only", "atlas_old", "japanese"]


async def _store_one(storage, tags):
    content = "One memory for the Cloudflare tag delete tests."
    memory = Memory(content=content, content_hash=generate_content_hash(content), tags=tags)
    ok, message = await storage.store(memory)
    assert ok, message
    return memory.content_hash


async def _preview_then_delete(storage, tags):
    preview = await storage.delete_memories(tags=tags, dry_run=True)
    result = await storage.delete_memories(tags=tags)
    return preview["deleted_hashes"], result["deleted_hashes"]


@pytest.mark.asyncio
async def test_cloudflare_delete_follows_a_tag_edit(cloudflare):
    """An edit writes the tag tables only, so ``memories.tags`` keeps the old tag."""
    content_hash = await _store_one(cloudflare, ["Temp"])
    ok, message = await cloudflare.update_memory_metadata(content_hash, {"tags": ["Keep"]})
    assert ok, message

    assert await _preview_then_delete(cloudflare, ["temp"]) == ([], [])
    assert await _preview_then_delete(cloudflare, ["keep"]) == ([content_hash], [content_hash])


@pytest.mark.asyncio
@pytest.mark.parametrize("stored, asked", [
    (" ProjectAtlas ", "projectatlas"),
    ("\u212a", "\u212a"),  # KELVIN SIGN, which Python lowers to an ASCII "k"
    ("\u212a", "k"),
])
async def test_cloudflare_delete_reads_tags_as_the_dry_run_does(cloudflare, stored, asked):
    await _store_one(cloudflare, [stored])

    preview, deleted = await _preview_then_delete(cloudflare, [asked])

    assert deleted == preview


@pytest.mark.asyncio
async def test_sqlite_delete_locks_out_a_tag_edit_by_another_process(sqlite, monkeypatch):
    """Nobody can take the tag off a memory between the read and the delete."""
    content_hash = await _store_one(sqlite, ["Temp"])
    other = sqlite3.connect(sqlite.db_path, timeout=0, check_same_thread=False)
    edits = []

    def match_during_an_edit(*args):
        try:
            with other:
                other.execute("UPDATE memories SET tags = 'Keep'")
            edits.append("saved")
        except sqlite3.OperationalError as exc:
            edits.append(str(exc))
        return _matches_tag_filter(*args)

    monkeypatch.setattr(delete_mixin, "_matches_tag_filter", match_during_an_edit)
    try:
        _, message, deleted = await sqlite.delete_by_tags(["temp"])
    finally:
        other.close()

    assert edits == ["database is locked"], message
    assert deleted == [content_hash]
