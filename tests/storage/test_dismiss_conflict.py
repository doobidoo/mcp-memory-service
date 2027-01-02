"""Dismissing a conflict that is not a contradiction.

Detection compares embeddings and text, so two entries of one log template with
different values are flagged as a contradiction. resolve_conflict() has to hide
one of them. dismiss_conflict() closes the pair and keeps both.

Conflicts come from the real store path: only the embeddings are pinned, because
the suite's hash embeddings never reach the detection threshold.
"""

import json
import os
import sqlite3
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server.handlers import quality
from mcp_memory_service.storage.base import CONFLICT_CHANGED
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.tools.registry import TOOL_REGISTRY
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api import conflicts as conflicts_api
from mcp_memory_service.web.dependencies import get_storage

TAG = "conflict:unresolved"
# HUB is within the threshold of both spokes (cosine 0.98); the spokes are not
# within it of each other (cosine 0.92).
HUB = "Upgrade log 1.48.0: image pulled, 42 migrations, health check green"
SPOKE_1 = "Release notes say 1.48.1 went live on Tuesday after a short outage"
SPOKE_2 = "The 1.49 rollout is planned for next week, backups come first"


def _vectors(dimension):
    def unit(tilt):
        vector = np.zeros(dimension)
        vector[0], vector[1] = 0.98, tilt
        return (vector / np.linalg.norm(vector)).tolist()

    return {HUB: unit(0.0), SPOKE_1: unit(0.199), SPOKE_2: unit(-0.199)}


@pytest_asyncio.fixture(params=["sqlite_vec", "hybrid"])
async def storage(request, temp_db_path, monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    path = os.path.join(temp_db_path, "dismiss.db")
    if request.param == "hybrid":
        backend = HybridMemoryStorage(path, secondary_backend="cloudflare")
        await backend.initialize()
        assert backend.secondary is None
        primary = backend.primary
    else:
        backend = primary = SqliteVecMemoryStorage(path)
        await backend.initialize()
    vectors = _vectors(primary.embedding_dimension)
    monkeypatch.setattr(primary, "_generate_embedding", vectors.__getitem__)
    backend.test_conn = primary.conn
    yield backend
    await backend.close()


async def _store(storage, content):
    memory = Memory(
        content=content, content_hash=generate_content_hash(content), tags=["log"]
    )
    ok, message = await storage.store(memory, skip_semantic_dedup=True)
    assert ok, message
    return memory.content_hash


@pytest_asyncio.fixture
async def pair(storage):
    hashes = await _store(storage, HUB), await _store(storage, SPOKE_1)
    assert _listed(await storage.get_conflicts()) == {frozenset(hashes)}
    return hashes


def _listed(conflicts):
    return {frozenset((c["hash_a"], c["hash_b"])) for c in conflicts}


def _row(storage, content_hash):
    """Everything about a memory that dismissing must not touch, and its tags."""
    row = storage.test_conn.execute(
        "SELECT content, superseded_by, deleted_at, confidence, updated_at, tags "
        "FROM memories WHERE content_hash = ?",
        (content_hash,),
    ).fetchone()
    return row[:-1], set(row[-1].split(","))


def _edges(storage):
    return {
        (source, target): (kind, json.loads(metadata))
        for source, target, kind, metadata in storage.test_conn.execute(
            "SELECT source_hash, target_hash, relationship_type, metadata "
            "FROM memory_graph"
        )
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second"), [(0, 1), (1, 0)])
async def test_dismiss_closes_the_pair_and_keeps_both(storage, pair, first, second):
    before = {h: _row(storage, h) for h in pair}

    ok, message = await storage.dismiss_conflict(pair[first], pair[second])

    assert ok, message
    assert await storage.get_conflicts() == []
    assert {h: _row(storage, h) for h in pair} == {
        h: (unchanged, tags - {TAG}) for h, (unchanged, tags) in before.items()
    }


@pytest.mark.asyncio
async def test_dismissal_is_recorded_on_both_edges(storage, pair):
    detected = _edges(storage)
    assert set(detected) == {pair, pair[::-1]}

    ok, message = await storage.dismiss_conflict(*pair)

    assert ok, message
    edges = _edges(storage)
    assert all(metadata.pop("dismissed_at") > 0 for _, metadata in edges.values())
    assert edges == {
        key: ("related", {**metadata, "dismissed_from": "contradicts"})
        for key, (_, metadata) in detected.items()
    }


@pytest.mark.asyncio
async def test_other_conflict_of_the_same_memory_stays(storage, pair):
    hub, spoke_1 = pair
    spoke_2 = await _store(storage, SPOKE_2)
    assert len(await storage.get_conflicts()) == 2

    ok, message = await storage.dismiss_conflict(hub, spoke_1)

    assert ok, message
    assert _listed(await storage.get_conflicts()) == {frozenset((hub, spoke_2))}
    assert TAG not in _row(storage, spoke_1)[1]
    assert TAG in _row(storage, hub)[1]
    assert TAG in _row(storage, spoke_2)[1]


@pytest.mark.asyncio
async def test_maintain_does_not_bring_a_dismissed_pair_back(storage, pair):
    assert (await storage.dismiss_conflict(*pair))[0]

    report = await storage.reconcile_conflict_tags(dry_run=False)

    assert report["found"] == 0
    assert await storage.get_conflicts() == []


@pytest.mark.asyncio
async def test_only_a_listed_conflict_can_be_dismissed(storage, pair):
    hub, spoke_1 = pair
    spoke_2 = await _store(storage, SPOKE_2)
    before = _edges(storage)

    # No conflict between the spokes, the same memory twice, an unknown hash.
    for a, b in ((spoke_1, spoke_2), (hub, hub), (hub, "f" * 64)):
        ok, message = await storage.dismiss_conflict(a, b)
        assert not ok
        assert message.startswith("No unresolved conflict between")

    assert _edges(storage) == before
    assert len(await storage.get_conflicts()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [0, 1])
async def test_an_edge_of_another_type_in_the_other_direction_stays(
    storage, pair, kept
):
    source, target = pair[::-1] if kept else pair
    storage.test_conn.execute(
        "UPDATE memory_graph SET relationship_type = 'causes', metadata = '{\"x\": 1}' "
        "WHERE source_hash = ? AND target_hash = ?",
        (source, target),
    )
    storage.test_conn.commit()

    ok, message = await storage.dismiss_conflict(*pair)

    assert ok, message
    edges = _edges(storage)
    assert edges[(source, target)] == ("causes", {"x": 1})
    assert edges[(target, source)][0] == "related"
    assert all(TAG not in _row(storage, h)[1] for h in pair)


@pytest.mark.asyncio
async def test_maintain_report_prints_hashes_that_can_be_dismissed(storage, pair):
    server = MagicMock(_ensure_storage_initialized=AsyncMock(return_value=storage))
    report = json.loads((await quality.handle_maintain(server, {}))[0].text)
    detail = report["steps"]["conflicts"]["details"][0]

    ok, message = await storage.dismiss_conflict(detail["hash_a"], detail["hash_b"])

    assert ok, message


@pytest.mark.asyncio
async def test_resolved_pair_keeps_its_contradicts_edge(storage, pair):
    winner, loser = pair
    assert (await storage.resolve_conflict(winner, loser))[0]
    before = _edges(storage)

    ok, _ = await storage.dismiss_conflict(winner, loser)

    assert not ok
    assert _edges(storage) == before


@pytest.mark.asyncio
async def test_failed_dismissal_changes_nothing(storage, pair, monkeypatch):
    before = _edges(storage), [_row(storage, h) for h in pair]
    primary = getattr(storage, "primary", storage)

    def fail(_hashes):
        raise RuntimeError("tag cleanup failed")

    monkeypatch.setattr(primary, "_clear_stale_conflict_tags", fail)

    ok, message = await storage.dismiss_conflict(*pair)

    assert not ok
    assert "tag cleanup failed" in message
    assert (_edges(storage), [_row(storage, h) for h in pair]) == before


@pytest.mark.asyncio
async def test_mcp_dismiss_accepts_the_hashes_the_list_prints(storage, pair):
    server = MagicMock(storage=storage, _ensure_storage_initialized=AsyncMock())
    listing = (await quality.handle_memory_conflicts(server, {}))[0].text
    entry = next(line for line in listing.splitlines() if line.startswith("- "))
    hash_a, _, hash_b = entry.removeprefix("- ").split(" ")[:3]

    arguments = {"action": "dismiss", "hash_a": hash_a, "hash_b": hash_b}
    advertised = next(t for t in TOOL_REGISTRY if t.name == "memory_quality")
    assert set(arguments) <= set(advertised.input_schema["properties"])

    result = await quality.handle_memory_quality(server, arguments)

    assert result[0].text.startswith("Conflict dismissed")
    listing = (await quality.handle_memory_conflicts(server, {}))[0].text
    assert listing == "No unresolved conflicts found."


@pytest.mark.asyncio
async def test_mcp_dismiss_needs_both_hashes(storage, pair):
    server = MagicMock(storage=storage, _ensure_storage_initialized=AsyncMock())

    result = await quality.handle_memory_quality(
        server, {"action": "dismiss", "hash_a": pair[0]}
    )

    assert result[0].text == "Error: hash_a and hash_b required"
    assert len(await storage.get_conflicts()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("dry_run", "dismissed"), [(True, False), (False, True)])
async def test_mcp_dismiss_refuses_a_dry_run(storage, pair, dry_run, dismissed):
    server = MagicMock(storage=storage, _ensure_storage_initialized=AsyncMock())
    arguments = {
        "action": "dismiss", "hash_a": pair[0], "hash_b": pair[1], "dry_run": dry_run,
    }

    result = await quality.handle_memory_quality(server, arguments)

    assert ("Nothing was changed" in result[0].text) is not dismissed
    expected = set() if dismissed else {frozenset(pair)}
    assert _listed(await storage.get_conflicts()) == expected


@pytest.mark.asyncio
async def test_rest_dismiss(storage, pair):
    app = FastAPI()
    app.include_router(conflicts_api.router, prefix="/api")
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[conflicts_api.require_read_access] = lambda: None
    app.dependency_overrides[conflicts_api.require_write_access] = lambda: None
    client = TestClient(app)
    body = {"hash_a": pair[0], "hash_b": pair[1]}

    first = client.post("/api/conflicts/dismiss", json=body)
    assert first.status_code == 200, first.text
    assert first.json()["success"] is True
    assert client.get("/api/conflicts").json()["count"] == 0

    again = client.post("/api/conflicts/dismiss", json=body)
    assert again.status_code == 400
    assert "No unresolved conflict" in again.json()["detail"]


@pytest.fixture
def auto_resolve(monkeypatch):
    """maintain resolves every listed pair. The pair's memories are equally old."""
    monkeypatch.setattr(quality, "MAINTAIN_AUTO_RESOLVE", True)
    monkeypatch.setattr(quality, "MAINTAIN_AUTO_RESOLVE_AGE_DAYS", 0)


async def _maintain(storage):
    server = MagicMock(_ensure_storage_initialized=AsyncMock(return_value=storage))
    result = await quality.handle_maintain(server, {"dry_run": False})
    return json.loads(result[0].text)["steps"]["conflicts"]


def _after_listing(storage, monkeypatch, change):
    """Run ``change`` once maintain has read the conflicts, before it acts on them."""
    read = storage.get_conflicts

    async def read_then_change():
        listed = await read()
        ok, message = await change()
        assert ok, message
        return listed

    monkeypatch.setattr(storage, "get_conflicts", read_then_change)


@pytest.mark.asyncio
async def test_maintain_still_resolves_an_open_pair(storage, pair, auto_resolve):
    report = await _maintain(storage)

    assert report["auto_resolved"] == 1
    assert report["details"][0]["action"] == "auto_resolved"
    assert report["details"][0]["winner"] in pair
    assert sum(_row(storage, h)[0][1] is not None for h in pair) == 1


@pytest.mark.asyncio
async def test_maintain_leaves_a_pair_dismissed_while_it_runs(
    storage, pair, auto_resolve, monkeypatch
):
    # Below 1.0, so that boosting the winner would show.
    storage.test_conn.execute("UPDATE memories SET confidence = 0.5")
    storage.test_conn.commit()
    before = [_row(storage, h)[0] for h in pair]
    _after_listing(storage, monkeypatch, lambda: storage.dismiss_conflict(*pair))

    report = await _maintain(storage)

    assert (report["auto_resolved"], report["skipped"]) == (0, 1)
    assert report["details"][0]["action"] == "skipped_conflict_changed"
    assert [_row(storage, h)[0] for h in pair] == before


@pytest.mark.asyncio
@pytest.mark.parametrize("winner", [0, 1])
async def test_maintain_leaves_a_pair_resolved_while_it_runs(
    storage, pair, auto_resolve, monkeypatch, winner
):
    """Its contradicts edge stays, so the edge alone does not tell. Without the check
    on both memories one of the two orders ends with each superseded by the other."""
    kept, hidden = pair[winner], pair[1 - winner]
    _after_listing(storage, monkeypatch, lambda: storage.resolve_conflict(kept, hidden))

    report = await _maintain(storage)

    assert report["details"][0]["action"] == "skipped_conflict_changed"
    assert _row(storage, kept)[0][1] is None
    assert _row(storage, hidden)[0][1] == kept


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [0, 1])
async def test_a_pair_with_a_deleted_memory_is_closed(storage, pair, deleted):
    """The edges are put back: the deletion may not get to them."""
    detected = _edges(storage)
    ok, message = await storage.delete(pair[deleted])
    assert ok, message
    storage.test_conn.execute("DELETE FROM memory_graph")
    storage.test_conn.executemany(
        "INSERT INTO memory_graph (source_hash, target_hash, similarity, "
        "connection_types, metadata, created_at, relationship_type) "
        "VALUES (?, ?, 0.98, '[]', '{}', 0, 'contradicts')",
        list(detected),
    )
    storage.test_conn.commit()

    dismissed, _ = await storage.dismiss_conflict(*pair)
    result = await storage.resolve_conflict(*pair, only_if_open=True)

    assert not dismissed
    assert result == (False, CONFLICT_CHANGED)
    assert {kind for kind, _ in _edges(storage).values()} == {"contradicts"}
    assert _row(storage, pair[1 - deleted])[0][1] is None


class _FirstCommitFails:
    """The connection, except that its first commit() finds the database locked."""

    def __init__(self, conn):
        self._conn, self.commits = conn, 0

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def commit(self):
        self.commits += 1
        if self.commits == 1:
            raise sqlite3.OperationalError("database is locked")
        self._conn.commit()


@pytest.mark.asyncio
async def test_dismissal_is_retried_when_the_commit_fails(storage, pair, monkeypatch):
    """With a transaction already open, only commit() ends it. Without the rollback
    the retry finds the edges relabelled and reports that there was no conflict."""
    primary = getattr(storage, "primary", storage)
    monkeypatch.setattr(primary, "conn", _FirstCommitFails(primary.conn))
    primary.conn.execute("BEGIN")

    ok, message = await storage.dismiss_conflict(*pair)

    assert ok, message
    assert primary.conn.commits == 2
    assert await storage.get_conflicts() == []


@pytest.mark.asyncio
async def test_resolve_without_the_check_works_on_a_dismissed_pair(storage, pair):
    winner, loser = pair
    assert (await storage.dismiss_conflict(*pair))[0]

    ok, message = await storage.resolve_conflict(winner, loser)

    assert ok, message
    assert _row(storage, loser)[0][1] == winner


@pytest.mark.asyncio
async def test_dismissal_from_another_connection_beats_a_resolve_that_has_read(
    temp_db_path, monkeypatch
):
    """Two servers on one database: the dismissal commits after the resolve has seen
    an open pair, but before its first write."""
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    path = os.path.join(temp_db_path, "two-servers.db")
    first, second = SqliteVecMemoryStorage(path), SqliteVecMemoryStorage(path)
    await first.initialize()
    await second.initialize()
    try:
        vectors = _vectors(first.embedding_dimension)
        monkeypatch.setattr(first, "_generate_embedding", vectors.__getitem__)
        first.test_conn = first.conn
        winner, loser = await _store(first, HUB), await _store(first, SPOKE_1)
        supersede, attempts = first._supersede_with_event, []

        def dismiss_first(*args):
            attempts.append(args)
            if len(attempts) == 1:
                assert second._dismiss_conflict_rows(winner, loser) == 2
            return supersede(*args)

        monkeypatch.setattr(first, "_supersede_with_event", dismiss_first)

        ok, message = await first.resolve_conflict(winner, loser, only_if_open=True)

        assert (ok, message) == (False, CONFLICT_CHANGED)
        assert len(attempts) == 1
        assert _row(first, loser)[0][1] is None
        assert await first.get_conflicts() == []
    finally:
        await first.close()
        await second.close()
