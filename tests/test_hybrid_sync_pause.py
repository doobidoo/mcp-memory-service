"""Real hybrid worker and consolidation pause regressions for #2497."""

import asyncio
import logging
import time

import pytest
import pytest_asyncio

from mcp_memory_service.consolidation.base import ConsolidationConfig
from mcp_memory_service.consolidation.consolidator import (
    DreamInspiredConsolidator,
    SyncPauseContext,
)
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.hybrid import BackgroundSyncService, HybridMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

pytestmark = pytest.mark.asyncio
logger = logging.getLogger(__name__)


class Secondary:
    """Block an upload until the test releases it, without sleeping for a deadline."""

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.uploaded = []
        self.attempts = []

    async def store(self, memory):
        self.attempts.append(memory.content)
        self.started.set()
        await self.release.wait()
        self.uploaded.append(memory.content)
        return True, "stored"


@pytest_asyncio.fixture
async def hybrid(tmp_path):
    storage = HybridMemoryStorage(sqlite_db_path=str(tmp_path / "primary.db"))
    await storage.primary.initialize()
    storage.secondary = Secondary()
    worker = BackgroundSyncService(storage.primary, storage.secondary)
    # Start with a known batch instead of racing the first worker tick.
    worker.last_sync_time = worker.last_purge_time = time.time()
    storage.sync_service = worker
    try:
        yield storage
    finally:
        storage.secondary.release.set()
        await storage.close()


async def queue(storage, content):
    memory = Memory(content=content, content_hash=generate_content_hash(content))
    success, message = await storage.store(memory, skip_semantic_dedup=True)
    assert success, message


async def wait_for_uploads(secondary, count):
    async with asyncio.timeout(8):
        while len(secondary.uploaded) < count:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("trigger", ["manual", "scheduled"])
async def test_consolidation_preserves_maintenance_pause(hybrid, trigger):
    await hybrid.sync_service.start()
    assert (await hybrid.pause_sync())["success"]
    consolidator = DreamInspiredConsolidator(hybrid, ConsolidationConfig())
    report = await consolidator.consolidate("incremental", trigger=trigger)
    assert not report.errors
    assert hybrid._sync_paused
    assert not hybrid.sync_service.is_running
    assert (await hybrid.resume_sync())["success"]
    assert hybrid.sync_service.is_running


async def test_overlapping_pauses_can_exit_out_of_order(hybrid):
    worker = hybrid.sync_service
    await worker.start()
    first = SyncPauseContext(hybrid, logger)
    await first.__aenter__()
    async with SyncPauseContext(hybrid, logger):
        await first.__aexit__(None, None, None)
        assert not worker.is_running
        await hybrid.pause_sync()
    assert not worker.is_running
    await hybrid.resume_sync()
    assert worker.is_running


async def test_cancelled_entry_keeps_batch_and_next_upload(hybrid):
    worker = hybrid.sync_service
    secondary = hybrid.secondary
    await queue(hybrid, "first")
    await queue(hybrid, "second")
    await worker.start()
    await asyncio.wait_for(secondary.started.wait(), 2)
    original = worker.sync_task
    await queue(hybrid, "queued during upload")

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            async with SyncPauseContext(hybrid, logger):
                pytest.fail("entered while an upload was still in progress")

    assert worker.is_running and not hybrid._sync_paused
    assert worker.sync_task is original and not original.done()
    await queue(hybrid, "after timeout")
    secondary.release.set()
    await wait_for_uploads(secondary, 4)
    assert secondary.uploaded == [
        "first", "second", "queued during upload", "after timeout"
    ]
    assert secondary.attempts == secondary.uploaded


async def test_shutdown_during_pause_preserves_unfinished_batch(hybrid, monkeypatch):
    worker = hybrid.sync_service
    secondary = hybrid.secondary
    await queue(hybrid, "blocked")
    await queue(hybrid, "in batch")
    await worker.start()
    await asyncio.wait_for(secondary.started.wait(), 2)
    await queue(hybrid, "still queued")
    monkeypatch.setattr(worker, "_SHUTDOWN_TIMEOUT", 0.1, raising=False)

    async def consolidate():
        async with SyncPauseContext(hybrid, logger):
            pytest.fail("consolidation entered during shutdown")

    pause = asyncio.create_task(consolidate())
    await asyncio.sleep(0)
    try:
        await asyncio.wait_for(worker.stop(), 2)
        assert worker.sync_task.done()
        assert not worker.is_running
        with pytest.raises(RuntimeError, match="stopped"):
            await asyncio.wait_for(pause, 1)
        assert (await worker.get_sync_status())["pending_operations"] == 3
    finally:
        pause.cancel()
        await asyncio.gather(pause, return_exceptions=True)

    secondary.release.set()
    await worker.start()
    await wait_for_uploads(secondary, 3)
    assert secondary.uploaded == ["blocked", "in batch", "still queued"]


async def test_close_during_pause_does_not_restart_worker(hybrid):
    worker = hybrid.sync_service
    await worker.start()
    async with SyncPauseContext(hybrid, logger):
        await queue(hybrid, "waiting")
        await asyncio.wait_for(worker.stop(), 2)
    assert not worker.is_running
    assert worker.sync_task.done()
    assert not hybrid.secondary.attempts


async def test_operator_resume_reports_remaining_consolidation_pause(hybrid):
    from mcp_memory_service.web.api.sync import resume_sync

    worker = hybrid.sync_service
    await worker.start()
    await hybrid.pause_sync()
    async with SyncPauseContext(hybrid, logger):
        response = await resume_sync(storage=hybrid, user=None)
        assert response.success and response.is_paused
        assert not worker.is_running
    assert worker.is_running


async def test_queue_full_during_pause_never_bypasses_worker(hybrid):
    worker = hybrid.sync_service
    worker.operation_queue = asyncio.Queue(maxsize=1)
    hybrid.secondary.release.set()
    await worker.start()
    async with SyncPauseContext(hybrid, logger):
        await queue(hybrid, "older")
        await queue(hybrid, "newer")
        assert not hybrid.secondary.attempts
        assert (await worker.get_sync_status())["pending_operations"] == 2
    await wait_for_uploads(hybrid.secondary, 2)
    assert hybrid.secondary.uploaded == ["older", "newer"]


async def test_paused_queue_backpressure_ends_on_resume(hybrid):
    worker = hybrid.sync_service
    worker.operation_queue = asyncio.Queue(maxsize=1)
    worker.batch_size = 1
    hybrid.secondary.release.set()
    await worker.start()
    async with SyncPauseContext(hybrid, logger):
        await queue(hybrid, "first")
        await queue(hybrid, "second")
        producer = asyncio.create_task(queue(hybrid, "third"))
        await asyncio.sleep(0.1)
        assert not producer.done()
        assert (await worker.get_sync_status())["pending_operations"] == 2
    await asyncio.wait_for(producer, 2)
    await wait_for_uploads(hybrid.secondary, 3)
    assert hybrid.secondary.uploaded == ["first", "second", "third"]


@pytest.mark.parametrize("shutdown", [False, True])
async def test_pause_waits_for_full_queue_fallback(hybrid, monkeypatch, shutdown):
    class ImmediateQueue(asyncio.Queue):
        async def put(self, item):
            self.put_nowait(item)

    worker = hybrid.sync_service
    worker.operation_queue = ImmediateQueue(maxsize=1)
    monkeypatch.setattr(worker, "_SHUTDOWN_TIMEOUT", 0.1, raising=False)
    await worker.start()
    await asyncio.sleep(0)  # Finish the empty cycle before filling the queue.
    await queue(hybrid, "queued")
    overflow = asyncio.create_task(queue(hybrid, "direct"))
    try:
        await asyncio.wait_for(hybrid.secondary.started.wait(), 2)
        assert hybrid.secondary.attempts == ["direct"]
        if shutdown:
            pause = asyncio.create_task(hybrid.pause_sync())
            await asyncio.sleep(0)
            await asyncio.wait_for(worker.stop(), 2)
            with pytest.raises(RuntimeError, match="stopped"):
                await asyncio.wait_for(pause, 1)
        else:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.1):
                    async with SyncPauseContext(hybrid, logger):
                        pytest.fail("pause overlapped a direct upload")
            assert worker.is_running
    finally:
        hybrid.secondary.release.set()
        await asyncio.wait_for(overflow, 3)


async def test_saturated_pause_has_a_bounded_wait(hybrid, monkeypatch):
    worker = hybrid.sync_service
    worker.operation_queue = asyncio.Queue(maxsize=1)
    worker.batch_size = 1
    monkeypatch.setattr(worker, "_ENQUEUE_TIMEOUT", 0.05, raising=False)
    hybrid.secondary.release.set()
    await worker.start()
    async with SyncPauseContext(hybrid, logger):
        await queue(hybrid, "batch")
        await queue(hybrid, "queue")
        with pytest.raises(TimeoutError, match="Sync queue full while paused"):
            await queue(hybrid, "overflow")
        assert not hybrid.secondary.attempts
        assert worker.pending_count == 2
