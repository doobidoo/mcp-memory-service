"""A refused re-create must not reveal that another store deleted the same content.

``content_hash`` is unique across stores, and the refusal carries the delete's event
id, clock, agent and time. Before the fix a caller confined to one store got those for
content another store had deleted.
"""

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.base import RecreateRefused
from mcp_memory_service.storage.hybrid import BackgroundSyncService
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.storage.sync.apply import apply_remote_event
from mcp_memory_service.storage.sync.bootstrap import _row_to_baseline_event
from mcp_memory_service.utils.hashing import generate_content_hash

CONTENT = "the acquisition closes in march"
HASH = generate_content_hash(CONTENT)


@pytest.fixture(params=["on", "off"])
def eventlog(request, monkeypatch):
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", request.param)
    return request.param == "on"


@pytest_asyncio.fixture
async def storage(monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    with tempfile.TemporaryDirectory() as tmp:
        s = SqliteVecMemoryStorage(os.path.join(tmp, "scope.db"))
        await s.initialize()
        yield s
        await s.close()


@pytest.fixture(params=["store", "store_batch"])
def write(request, storage):
    async def _write(store, recreate=None):
        memory = Memory(content=CONTENT, content_hash=HASH, tags=["t"])
        if request.param == "store":
            return await storage.store(memory, store=store, recreate=recreate)
        return (await storage.store_batch([memory], store=store, recreate=recreate))[0]

    return _write


async def _write_and_delete(storage, write, store):
    assert (await write(store))[0]
    assert (await storage.delete(HASH))[0]


def _purge(storage):
    storage._purge_tombstone(HASH)
    # store_batch() rolls back a transaction left open.
    storage.conn.commit()


def _deletes(storage):
    return [r[0] for r in storage.conn.execute(
        "SELECT event_id FROM sync_events WHERE content_hash = ? AND op = 'delete' "
        "ORDER BY hlc_physical, hlc_logical", (HASH,),
    )]


@pytest.mark.asyncio
@pytest.mark.parametrize("recreate", [None, False, True])
@pytest.mark.parametrize("purged", [False, True])
async def test_delete_in_another_store_looks_like_no_delete(
    eventlog, storage, write, recreate, purged
):
    await _write_and_delete(storage, write, "tenant-a")
    if purged:
        _purge(storage)

    ok, message = await write("tenant-b", recreate)

    assert ok, message
    assert not isinstance(message, RecreateRefused)
    assert "tenant-a" not in message
    row = storage.conn.execute(
        "SELECT store FROM memories WHERE content_hash = ? AND deleted_at IS NULL",
        (HASH,),
    ).fetchone()
    assert row[0] == "tenant-b"


@pytest.mark.asyncio
@pytest.mark.parametrize("purged", [False, True])
async def test_own_delete_is_still_refused(monkeypatch, storage, write, purged):
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    await _write_and_delete(storage, write, "tenant-a")
    if purged:
        _purge(storage)

    ok, message = await write("tenant-a", False)

    assert not ok and isinstance(message, RecreateRefused)
    assert message.event_id == _deletes(storage)[0]


@pytest.mark.asyncio
async def test_refusal_names_the_callers_own_delete(monkeypatch, storage, write):
    """Both stores deleted it, tenant-b last: tenant-a gets only its own delete."""
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    await _write_and_delete(storage, write, "tenant-a")
    await _write_and_delete(storage, write, "tenant-b")
    first, second = _deletes(storage)

    ok, message = await write("tenant-a", False)

    assert not ok and message.event_id == first
    assert second not in str(message)


def _forget_store_in_delete_events(storage):
    """Rewrite the deletes to what older versions record."""
    storage.conn.execute(
        "UPDATE sync_events SET payload = json_remove(payload, '$.store') "
        "WHERE op = 'delete'"
    )
    storage.conn.commit()


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.parametrize("purged", [False, True])
@pytest.mark.parametrize("caller", ["tenant-a", "tenant-b", "default"])
async def test_row_older_than_the_event_log(
    monkeypatch, storage, write, caller, purged, recorded
):
    """No create event says who owned the row, only the delete or the tombstone does."""
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "off")
    other = Memory(content="other", content_hash=generate_content_hash("other"))
    await storage.store(other, store="tenant-c")
    await write("tenant-a")
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    await storage.delete(HASH)
    if not recorded:
        _forget_store_in_delete_events(storage)
    if purged:
        _purge(storage)

    ok, message = await write(caller, False)

    # An owner nobody can name refuses nobody: a wrong guess would be the leak again.
    owner_known = recorded or not purged
    refused = owner_known and caller == "tenant-a"
    assert (ok, isinstance(message, RecreateRefused)) == (not refused, refused)


@pytest.mark.asyncio
async def test_unattributed_delete_is_not_taken_for_a_default_one(
    monkeypatch, storage, write
):
    """No row of another store is left, which does not prove there never was one."""
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "off")
    assert (await write("tenant-a"))[0]
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    assert (await storage.delete(HASH))[0]
    _forget_store_in_delete_events(storage)
    _purge(storage)

    ok, message = await write("default", False)

    assert ok and not isinstance(message, RecreateRefused)


@pytest.mark.asyncio
async def test_drift_pull_respects_a_delete_from_any_store(monkeypatch, storage):
    """The pull stores into the default store, so it has to look across stores."""
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    memory = Memory(content=CONTENT, content_hash=HASH, tags=["t"], updated_at=2.0)
    assert (await storage.store(memory, store="tenant-a"))[0]
    assert (await storage.delete(HASH))[0]
    _purge(storage)
    secondary = SimpleNamespace(
        supports_delete_operations=True,
        get_memories_updated_since=AsyncMock(return_value=[memory]),
    )
    service = BackgroundSyncService(storage, secondary)
    service.drift_check_enabled = True
    service.drift_check_interval = 3600

    stats = await service._detect_and_sync_drift()

    assert stats["checked"] == 1 and stats["synced"] == 0
    assert await storage.get_by_hash(HASH) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [None, "tenant-a", "tenant-b"])
async def test_baseline_delete_is_not_guessed_from_a_local_create(
    monkeypatch, storage, write, recorded
):
    """A baseline brings the delete without the create it belongs to, so the local
    create says nothing about its owner. Peers before 15.0.0 send no store."""
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    assert (await write("tenant-a"))[0]
    physical = storage.conn.execute(
        "SELECT MAX(hlc_physical) FROM sync_events"
    ).fetchone()[0] + 1000
    row = (HASH, CONTENT, "", None, None, 1.0, 2.0, 3.0, recorded, None, None)
    event = _row_to_baseline_event(row, {HASH: (physical, 0)})
    if recorded is None:
        del event["payload"]["store"]
    assert apply_remote_event(storage, event).applied
    assert await storage.get_by_hash(HASH) is None

    ok, message = await write("tenant-a", False)

    refused = recorded == "tenant-a"
    assert (ok, isinstance(message, RecreateRefused)) == (not refused, refused)
