"""#2312: a memory_distill rewrite keeps the source's created_at.

The rewrite used to be stored without a date, so it carried the time of the distill
run. A distilled copy of an old note then read as newer than a note that replaced the
source in the meantime. The rewrite now sits where its source sits in time, the run's
time goes into metadata as ``distilled_at``, and ``MemoryService.store_memory`` takes an
optional ``created_at`` (single and chunked path) for callers that carry a date over.
"""

import json
import time
from datetime import datetime
from types import SimpleNamespace

import pytest
from mcp import types

import mcp_memory_service.harvest.rewriter as rewriter_module
import mcp_memory_service.services.memory_service as memory_service_module
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

DAY = 86400.0


@pytest.fixture
async def memory_service(temp_db_path):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/distill-created-at.db")
    await storage.initialize()
    try:
        yield MemoryService(storage)
    finally:
        await storage.close()


async def _by_content(memory_service, content):
    match = [m for m in await memory_service.storage.get_all_memories() if m.content == content]
    assert match, "memory not stored"
    return match[0]


async def _store_dated(memory_service, content, created_at, memory_type="observation"):
    memory = Memory(content=content, content_hash=generate_content_hash(content),
                    memory_type=memory_type, created_at=created_at)
    ok, message = await memory_service.storage.store(memory, skip_semantic_dedup=True)
    assert ok, message
    return memory


# --- MemoryService.store_memory(created_at=...) ---------------------------------


@pytest.mark.asyncio
async def test_store_memory_defaults_to_now(memory_service):
    before = time.time()
    result = await memory_service.store_memory(content="dated by the write")

    assert result["success"]
    stored = await _by_content(memory_service, "dated by the write")
    assert stored.created_at >= before


@pytest.mark.asyncio
async def test_store_memory_keeps_given_created_at(memory_service):
    then = time.time() - 30 * DAY
    result = await memory_service.store_memory(content="dated by the caller", created_at=then)

    assert result["success"]
    stored = await _by_content(memory_service, "dated by the caller")
    assert stored.created_at == pytest.approx(then, abs=0.01)
    assert datetime.fromisoformat(stored.created_at_iso.replace("Z", "+00:00")).timestamp() \
        == pytest.approx(then, abs=1)
    # The write itself is still now: sync goes by updated_at.
    assert stored.updated_at > then + 29 * DAY


@pytest.mark.asyncio
async def test_store_memory_chunked_path_keeps_given_created_at(memory_service, monkeypatch):
    monkeypatch.setattr(memory_service_module, "ENABLE_AUTO_SPLIT", True)
    monkeypatch.setattr(type(memory_service.storage), "max_content_length", 120, raising=False)
    then = time.time() - 30 * DAY
    content = " ".join(f"Sentence number {i} of a note long enough to split." for i in range(12))

    result = await memory_service.store_memory(content=content, created_at=then)

    assert result["success"]
    assert result["total_chunks"] > 1
    chunks = [m for m in await memory_service.storage.get_all_memories()
              if m.metadata.get("original_hash") == result["original_hash"]]
    assert len(chunks) == result["total_chunks"]
    assert all(c.created_at == pytest.approx(then, abs=0.01) for c in chunks)


# --- handle_memory_distill ------------------------------------------------------

OLD_NOTE = ("Deploy note: the service runs on port 8000 behind the proxy, the backup job runs "
            "nightly at 02:00, and the cache must be cleared by hand after every schema change, "
            "because the migration script does not touch it.")
REPLACEMENT = "Port moved to 8080."
REWRITE = "Clear the cache by hand after a schema change; the migration script leaves it."


class _FakeRewriter:
    async def rewrite_batch(self, items):
        return [SimpleNamespace(content=REWRITE, memory_type="learning") for _ in items]


@pytest.fixture
def server(memory_service, monkeypatch):
    monkeypatch.setattr(rewriter_module, "HarvestRewriter", _FakeRewriter)
    return MemoryServer(storage=memory_service.storage)


@pytest.mark.asyncio
async def test_distill_rewrite_keeps_source_date_and_records_run(memory_service, server):
    source = await _store_dated(memory_service, OLD_NOTE, time.time() - 30 * DAY)
    # The note that replaced part of the source, written after it and before the run.
    # 'note' is not a distill candidate type, so only the source is rewritten.
    replacement = await _store_dated(memory_service, REPLACEMENT, time.time() - 10 * DAY,
                                     memory_type="note")

    before_run = time.time()
    await MemoryServer.handle_memory_distill(server, {"batch_size": 5, "dry_run": False})

    rewrite = await _by_content(memory_service, REWRITE)
    assert rewrite.metadata["source_hash"] == source.content_hash
    assert rewrite.created_at == pytest.approx(source.created_at, abs=0.01)
    # Older and newer read the right way round again.
    assert rewrite.created_at < replacement.created_at
    distilled_at = datetime.fromisoformat(rewrite.metadata["distilled_at"]).timestamp()
    assert distilled_at >= before_run - 0.001  # ISO keeps microseconds


@pytest.mark.asyncio
async def test_as_of_before_the_run_returns_the_rewrite(memory_service, server):
    """Accepted consequence: as_of filters on created_at, and the source was known then."""
    await _store_dated(memory_service, OLD_NOTE, time.time() - 30 * DAY)
    await MemoryServer.handle_memory_distill(server, {"batch_size": 5, "dry_run": False})

    rewrite = await _by_content(memory_service, REWRITE)
    point_in_time = time.time() - 29 * DAY  # after the source, before the distill run
    results = await memory_service.storage.retrieve(REWRITE, n_results=10, as_of=point_in_time)

    assert rewrite.content_hash in [r.memory.content_hash for r in results]


@pytest.fixture
def mcp_server(memory_service, monkeypatch):
    async def rewrite_batch(self, items):
        return [rewriter_module.RewriteResult(REWRITE, "insight") for _ in items]

    monkeypatch.setattr(rewriter_module.HarvestRewriter, "rewrite_batch", rewrite_batch)
    monkeypatch.setenv("MCP_MEMORY_TOOL_PROFILE", "core")
    return MemoryServer(storage=memory_service.storage)


async def _distill(server, dry_run=False):
    request = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(
            name="memory_maintain",
            arguments={"action": "distill", "dry_run": dry_run},
        ),
    )
    handler = server.server.request_handlers[types.CallToolRequest]
    result = (await handler(request)).root
    assert not result.isError, result.content
    return json.loads(result.content[0].text)


def _assert_counts(result, stored=0, existing=0, rejected=0, mark_failed=0):
    expected = {
        "processed": stored + existing + rejected,
        "stored": stored,
        "existing": existing,
        "rejected": rejected,
        "mark_failed": mark_failed,
        "skipped": 0,
    }
    assert {key: result[key] for key in expected} == expected
    assert len(result["insights"]) == stored


def _reject_source_mark(storage):
    storage.conn.execute("""
        CREATE TRIGGER reject_mark BEFORE UPDATE ON memories
        WHEN NEW.tags LIKE '%memory-distilled%' AND OLD.memory_type = 'decision'
        BEGIN SELECT RAISE(ABORT, 'mark rejected'); END
    """)


async def _assert_source_marked(storage, server, source):
    assert "memory-distilled" in (await storage.get_by_hash(source.content_hash)).tags
    assert (await _distill(server, True))["candidates_found"] == 0


@pytest.mark.asyncio
async def test_distill_retries_refused_write(memory_service, mcp_server):
    storage = memory_service.storage
    source = await _store_dated(
        memory_service, OLD_NOTE, time.time() - 30 * DAY, memory_type="decision"
    )
    storage.conn.execute("""
        CREATE TRIGGER reject_insight BEFORE INSERT ON memories
        WHEN NEW.memory_type = 'insight'
        BEGIN SELECT RAISE(ABORT, 'insight rejected'); END
    """)
    refused = await _distill(mcp_server)
    remaining = await storage.get_all_memories()
    preview = await _distill(mcp_server, True)
    assert refused["stored"] == 0, (refused, remaining[0].tags, preview)
    _assert_counts(refused, rejected=1)
    assert "insight rejected" in refused["results"][0]["error"]
    assert [m.content_hash for m in remaining] == [source.content_hash]
    assert preview["candidates_found"] == 1

    storage.conn.execute("DROP TRIGGER reject_insight")
    _assert_counts(await _distill(mcp_server), stored=1)
    assert len(await storage.get_all_memories()) == 2
    await _assert_source_marked(storage, mcp_server, source)


@pytest.mark.asyncio
async def test_distill_retries_failed_mark(memory_service, mcp_server):
    storage = memory_service.storage
    source = await _store_dated(memory_service, OLD_NOTE, time.time(), "decision")
    _reject_source_mark(storage)
    partial = await _distill(mcp_server)
    _assert_counts(partial, stored=1, mark_failed=1)
    assert not partial["results"][0]["marked"]
    assert "mark rejected" in partial["results"][0]["mark_error"]
    assert (await _distill(mcp_server, True))["candidates_found"] == 1

    storage.conn.execute("DROP TRIGGER reject_mark")
    retried = await _distill(mcp_server)
    _assert_counts(retried, existing=1)
    assert retried["results"][0]["marked"]
    assert len(await storage.get_all_memories()) == 2
    await _assert_source_marked(storage, mcp_server, source)


@pytest.mark.asyncio
async def test_distill_mixed_batch_counts(memory_service, mcp_server, monkeypatch):
    storage = memory_service.storage
    await _store_dated(memory_service, REWRITE, time.time(), "insight")
    existing = await _store_dated(
        memory_service, "Existing: " + OLD_NOTE, time.time(), "decision"
    )
    rejected = await _store_dated(
        memory_service, "Rejected: " + OLD_NOTE, time.time(), "observation"
    )
    fresh = await _store_dated(
        memory_service, "Fresh: " + OLD_NOTE, time.time(), "reference"
    )
    rewrites = {
        "decision": REWRITE,
        "observation": "Reject this insight",
        "reference": "Use a proxy for backups",
    }

    async def mixed_batch(self, items):
        return [
            rewriter_module.RewriteResult(rewrites[item["memory_type"]], "insight")
            for item in items
        ]

    monkeypatch.setattr(rewriter_module.HarvestRewriter, "rewrite_batch", mixed_batch)
    storage.conn.execute("""
        CREATE TRIGGER reject_one BEFORE INSERT ON memories
        WHEN NEW.content = 'Reject this insight'
        BEGIN SELECT RAISE(ABORT, 'insight rejected'); END
    """)
    mixed = await _distill(mcp_server)
    _assert_counts(mixed, stored=1, existing=1, rejected=1)
    assert {item["hash"]: item["status"] for item in mixed["results"]} == {
        existing.content_hash: "existing",
        rejected.content_hash: "rejected",
        fresh.content_hash: "stored",
    }
    assert (await _distill(mcp_server, True))["candidates"] == [
        {
            "hash": rejected.content_hash,
            "type": "observation",
            "preview": rejected.content[:150],
        }
    ]
    assert len(await storage.get_all_memories()) == 5


@pytest.mark.asyncio
async def test_distill_recovers_incomplete_chunk_write_and_failed_mark(
    memory_service, mcp_server, monkeypatch
):
    storage = memory_service.storage
    source = await _store_dated(memory_service, OLD_NOTE, time.time(), "decision")
    monkeypatch.setattr(memory_service_module, "ENABLE_AUTO_SPLIT", True)
    monkeypatch.setattr(type(storage), "max_content_length", 120, raising=False)
    rewrite = " ".join(f"Sentence {i} of the distilled insight." for i in range(8))

    async def rewrite_batch(self, items):
        return [rewriter_module.RewriteResult(rewrite, "insight") for _ in items]

    monkeypatch.setattr(rewriter_module.HarvestRewriter, "rewrite_batch", rewrite_batch)
    storage.conn.execute("""
        CREATE TRIGGER reject_chunk BEFORE INSERT ON memories
        WHEN NEW.memory_type = 'insight' AND json_extract(NEW.metadata, '$.chunk_index') = 1
        BEGIN SELECT RAISE(ABORT, 'chunk rejected'); END
    """)
    _assert_counts(await _distill(mcp_server), rejected=1)
    assert (await _distill(mcp_server, True))["candidates_found"] == 1
    incomplete_count = len(await storage.get_all_memories())
    assert incomplete_count > 1

    storage.conn.execute("DROP TRIGGER reject_chunk")
    _reject_source_mark(storage)
    _assert_counts(await _distill(mcp_server), stored=1, mark_failed=1)
    chunks = await storage.get_all_memories(memory_type="insight")
    assert len(chunks) == chunks[0].metadata["total_chunks"]
    assert len(chunks) + 1 > incomplete_count

    storage.conn.execute("DROP TRIGGER reject_mark")
    _assert_counts(await _distill(mcp_server), existing=1)
    assert len(await storage.get_all_memories()) == len(chunks) + 1
    await _assert_source_marked(storage, mcp_server, source)
