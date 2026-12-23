"""#2312: a memory_distill rewrite keeps the source's created_at.

The rewrite used to be stored without a date, so it carried the time of the distill
run. A distilled copy of an old note then read as newer than a note that replaced the
source in the meantime. The rewrite now sits where its source sits in time, the run's
time goes into metadata as ``distilled_at``, and ``MemoryService.store_memory`` takes an
optional ``created_at`` (single and chunked path) for callers that carry a date over.
"""

import time
from datetime import datetime
from types import SimpleNamespace

import pytest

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


async def _noop():
    return None


@pytest.fixture
def server(memory_service, monkeypatch):
    monkeypatch.setattr(rewriter_module, "HarvestRewriter", _FakeRewriter)
    return SimpleNamespace(memory_service=memory_service, _ensure_storage_initialized=_noop)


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
