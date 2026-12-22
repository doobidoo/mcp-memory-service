# Copyright 2026 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tag deletes must write a delete event per memory to the sync event log.

``delete()`` and ``delete_untagged_memories()`` append one ``op='delete'`` event
per tombstoned hash in the same transaction (ADR-0008), and that event is the
durable tombstone a delta-sync peer applies (ADR-0009). ``delete_by_tag()`` and
``delete_by_tags()`` tombstoned the rows without one, so a memory deleted by tag
(``memory_delete`` with ``tags``, the dashboard's delete-by-tag, removing an
uploaded document) stayed alive on every peer. #1870 noted the gap and left it
for a separate change.
"""

import hashlib
import json

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.storage.sync.apply import apply_remote_event


@pytest_asyncio.fixture
async def storage(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    s = SqliteVecMemoryStorage(str(tmp_path / "hub.db"))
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


def _delete_events(storage):
    """content_hash -> payload of every delete event in the log.

    Fails if a hash has more than one delete event, so every caller also checks
    that a delete is logged exactly once.
    """
    rows = storage.conn.execute(
        "SELECT content_hash, payload FROM sync_events WHERE op = 'delete'"
    ).fetchall()
    hashes = [row[0] for row in rows]
    assert len(hashes) == len(set(hashes)), f"duplicate delete events: {hashes}"
    return {row[0]: json.loads(row[1]) for row in rows}


def _deleted_at(storage, content_hash):
    return storage.conn.execute(
        "SELECT deleted_at FROM memories WHERE content_hash = ?", (content_hash,)
    ).fetchone()[0]


def _events_since(storage, since_seq: int):
    """The events a peer pulls from ``storage`` (GET /api/sync/events, minus HTTP)."""
    rows = storage.conn.execute(
        "SELECT seq, event_id, op, content_hash, agent_id, hlc_physical, hlc_logical, "
        "embedding_model, embedding_dim, payload FROM sync_events WHERE seq > ? ORDER BY seq",
        (since_seq,),
    ).fetchall()
    events = [
        {
            "event_id": r[1],
            "op": r[2],
            "content_hash": r[3],
            "agent_id": r[4],
            "hlc_physical": r[5],
            "hlc_logical": r[6],
            "embedding_model": r[7],
            "embedding_dim": r[8],
            "payload": json.loads(r[9]),
        }
        for r in rows
    ]
    return events, (rows[-1][0] if rows else since_seq)


@pytest.mark.asyncio
async def test_delete_by_tags_writes_one_delete_event_per_hash(storage):
    first = await _store(storage, "scratch note one", ["temp"])
    second = await _store(storage, "scratch note two", ["temp", "draft"])
    third = await _store(storage, "draft only", ["draft"])
    kept = await _store(storage, "a note to keep", ["keep"])

    count, _message, deleted = await storage.delete_by_tags(["temp", "draft"])

    assert count == 3
    assert sorted(deleted) == sorted([first, second, third])
    events = _delete_events(storage)
    assert sorted(events) == sorted([first, second, third])
    assert kept not in events
    # The payload's deleted_at is what every peer stamps on its row, so it has
    # to be the one written locally (apply.py _stamp_tombstone).
    for content_hash, payload in events.items():
        assert payload["content_hash"] == content_hash
        assert payload["deleted_at"] == _deleted_at(storage, content_hash)


@pytest.mark.asyncio
async def test_delete_by_tags_in_one_store_writes_events_for_that_store_only(storage):
    work = await _store(storage, "work scratch", ["temp"], store="work")
    home = await _store(storage, "home scratch", ["temp"], store="default")

    count, _message, deleted = await storage.delete_by_tags(["temp"], store="work")

    assert (count, deleted) == (1, [work])
    assert list(_delete_events(storage)) == [work]
    assert _deleted_at(storage, home) is None


@pytest.mark.asyncio
async def test_delete_by_tag_writes_a_delete_event(storage):
    gone = await _store(storage, "single tag scratch", ["solo"])
    kept = await _store(storage, "untouched", ["other"])

    count, _message = await storage.delete_by_tag("solo")

    assert count == 1
    events = _delete_events(storage)
    assert list(events) == [gone]
    assert events[gone]["deleted_at"] == _deleted_at(storage, gone)
    assert _deleted_at(storage, kept) is None


@pytest.mark.asyncio
async def test_memory_delete_by_tags_writes_delete_events(storage):
    """``memory_delete`` with tags (tag_match any) goes through delete_by_tags."""
    gone = await _store(storage, "uploaded chunk", ["upload_id:abc"])

    result = await storage.delete_memories(tags=["upload_id:abc"])

    assert result["deleted_count"] == 1
    assert list(_delete_events(storage)) == [gone]


@pytest.mark.asyncio
async def test_delete_event_outlives_purge(storage):
    """ADR-0009: the delete event is the tombstone once the row is purged."""
    gone = await _store(storage, "purged scratch", ["temp"])

    await storage.delete_by_tags(["temp"])
    await storage.purge_deleted(older_than_days=0)

    assert (
        storage.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE content_hash = ?", (gone,)
        ).fetchone()[0]
        == 0
    )
    assert list(_delete_events(storage)) == [gone]


@pytest.mark.asyncio
async def test_a_failed_event_append_undoes_the_tag_delete(storage, monkeypatch):
    """ADR-0008 fail-closed: no tombstone without its event."""
    survivor = await _store(storage, "must survive", ["temp"])

    def _boom(*args, **kwargs):
        raise RuntimeError("event append failed")

    monkeypatch.setattr(SqliteVecMemoryStorage, "_append_sync_event", _boom)

    count, _message, deleted = await storage.delete_by_tags(["temp"])
    assert (count, deleted) == (0, [])
    assert _deleted_at(storage, survivor) is None

    count, _message = await storage.delete_by_tag("temp")
    assert count == 0
    assert _deleted_at(storage, survivor) is None


@pytest.mark.asyncio
async def test_no_delete_events_when_the_event_log_is_off(storage, monkeypatch):
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "off")
    gone = await _store(storage, "scratch with log off", ["temp"])

    count, _message, _deleted = await storage.delete_by_tags(["temp"])

    assert count == 1
    assert _deleted_at(storage, gone) is not None
    assert _delete_events(storage) == {}


@pytest.mark.asyncio
async def test_a_peer_pulling_the_log_sees_the_tag_delete(storage, tmp_path):
    """End to end: a peer that applies the hub's events loses the memory too."""
    peer = SqliteVecMemoryStorage(str(tmp_path / "peer.db"))
    await peer.initialize()
    try:
        gone = await _store(storage, "replicated scratch", ["temp"])
        kept = await _store(storage, "replicated keeper", ["keep"])

        events, cursor = _events_since(storage, 0)
        for event in events:
            apply_remote_event(peer, event)
        assert await peer.get_by_hash(gone) is not None

        await storage.delete_by_tags(["temp"])

        events, cursor = _events_since(storage, cursor)
        for event in events:
            apply_remote_event(peer, event)

        assert await peer.get_by_hash(gone) is None
        assert await peer.get_by_hash(kept) is not None
    finally:
        await peer.close()
