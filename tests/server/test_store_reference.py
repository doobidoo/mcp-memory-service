"""Explicit replacement references on memory_store (#2404)."""

import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from mcp_memory_service.server.handlers import memory as handlers
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from tests.storage import _cloudflare_fakes

cloudflare_storage = _cloudflare_fakes.cloudflare_storage
d1 = _cloudflare_fakes.d1

pytestmark = pytest.mark.asyncio

OLD = "The cache lives in Zurich and expires after ten days."
NEW = "The cache lives in Zurich and expires after six days."
OLD_HASH = generate_content_hash(OLD)
NEW_HASH = generate_content_hash(NEW)


@pytest_asyncio.fixture
async def server(temp_db_path):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/references.db")
    await storage.initialize()
    storage.semantic_dedup_mode = "supersede"

    async def ensure():
        return storage

    try:
        yield SimpleNamespace(
            storage=storage,
            memory_service=MemoryService(storage),
            _ensure_storage_initialized=ensure,
        )
    finally:
        await storage.close()


async def _store(server, content, **kwargs):
    response = await handlers.handle_store_memory(server, {"content": content, **kwargs})
    return response[0].text


def _row(server, content_hash):
    return server.storage.conn.execute(
        "SELECT superseded_by, superseded_at, confidence FROM memories "
        "WHERE content_hash = ?", (content_hash,)
    ).fetchone()


@pytest.mark.parametrize("length", [8, 64])
async def test_full_replacement(server, length):
    await _store(server, OLD)
    message = await _store(
        server, NEW, reference={"hash": OLD_HASH[:length], "scope": "full"}
    )
    assert "reference_status: applied" in message and OLD_HASH in message
    pointer, timestamp, _ = _row(server, OLD_HASH)
    assert pointer == NEW_HASH and timestamp
    assert _row(server, NEW_HASH)[0] is None


@pytest.mark.parametrize("prefix,status", [
    ("123", "invalid"),
    ("not-a-hash", "invalid"),
    ("12345678", "not_found"),
])
async def test_unresolved_still_stores(server, prefix, status):
    await _store(server, OLD)
    message = await _store(server, NEW, reference={"hash": prefix, "scope": "full"})
    assert f"reference_status: {status}" in message
    assert _row(server, NEW_HASH) and not _row(server, OLD_HASH)[0]


async def test_store_isolation(server):
    await _store(server, OLD, store="private")
    message = await _store(server, NEW, reference={"hash": OLD_HASH, "scope": "full"})
    assert "reference_status: not_found" in message
    assert _row(server, NEW_HASH) and not _row(server, OLD_HASH)[0]


async def test_ambiguous_prefix(server):
    await _store(server, OLD)
    await _store(server, "An unrelated meeting", conversation_id="meeting")
    other = OLD_HASH[:8] + "f" * 56
    server.storage.conn.execute(
        "UPDATE memories SET content_hash = ? WHERE content_hash != ?", (other, OLD_HASH)
    )
    server.storage.conn.commit()
    message = await _store(server, NEW, reference={"hash": OLD_HASH[:8], "scope": "full"})
    assert "reference_status: ambiguous" in message
    assert OLD_HASH in message and other in message
    assert _row(server, NEW_HASH) and not _row(server, OLD_HASH)[0]
    assert not _row(server, other)[0]


@pytest.mark.parametrize("limit", [0, 4096])
async def test_partial_is_directed_and_visible(server, limit):
    await _store(server, OLD)
    reference = {"hash": OLD_HASH[:8], "scope": "partial", "detail": "expiry"}
    message = await _store(server, NEW, reference=reference)
    assert "reference_status: applied" in message
    assert not _row(server, OLD_HASH)[0] and not _row(server, NEW_HASH)[0]
    edges = server.storage.conn.execute(
        "SELECT source_hash, target_hash, metadata FROM memory_graph "
        "WHERE relationship_type = 'partially_superseded_by'"
    ).fetchall()
    assert len(edges) == 1
    source, target, metadata = edges[0]
    assert (source, target) == (OLD_HASH, NEW_HASH)
    assert json.loads(metadata)["hash"] == OLD_HASH[:8]
    response = await handlers.handle_memory_search(
        server, {"content_hash": OLD_HASH, "max_response_chars": limit}
    )
    text = response[0].text
    assert OLD in text and f"partially_superseded_by: {NEW_HASH}" in text
    assert "expiry" in text
    await server.storage.delete(NEW_HASH)
    response = await handlers.handle_memory_search(server, {"content_hash": OLD_HASH})
    assert "partially_superseded_by" not in response[0].text


async def test_cannot_redirect_superseded_row(server):
    await _store(server, OLD)
    await _store(server, NEW, reference={"hash": OLD_HASH, "scope": "full"})
    message = await _store(
        server, "Use London", reference={"hash": OLD_HASH, "scope": "full"}
    )
    assert "reference_status: not_found" in message
    assert _row(server, OLD_HASH)[0] == NEW_HASH


async def test_link_failure_keeps_new_note(server):
    await _store(server, OLD)
    server.storage.conn.execute(
        "CREATE TRIGGER fail_link BEFORE UPDATE OF superseded_by ON memories "
        "BEGIN SELECT RAISE(ABORT, 'link failed'); END"
    )
    message = await _store(server, NEW, reference={"hash": OLD_HASH, "scope": "full"})
    assert "reference_status: failed" in message
    assert _row(server, NEW_HASH) and not _row(server, OLD_HASH)[0]


async def test_correction_respects_agent_filter(server):
    await _store(server, OLD, agent_id="alice")
    await _store(
        server, NEW, agent_id="bob",
        reference={"hash": OLD_HASH, "scope": "partial", "detail": "private"},
    )
    args = {"query": "Zurich", "mode": "exact"}
    hits = await handlers.handle_memory_search(server, args)
    assert f"partially_superseded_by: {NEW_HASH}" in hits[0].text
    filtered = await handlers.handle_memory_search(server, dict(args, agent_id="alice"))
    assert OLD in filtered[0].text
    assert NEW_HASH not in filtered[0].text and "private" not in filtered[0].text


async def test_hybrid_links_primary(temp_db_path):
    from mcp_memory_service.storage.hybrid import HybridMemoryStorage

    hybrid = HybridMemoryStorage(f"{temp_db_path}/primary.db")
    await hybrid.primary.initialize()

    async def ensure():
        return hybrid

    server = SimpleNamespace(
        storage=hybrid, memory_service=MemoryService(hybrid),
        _ensure_storage_initialized=ensure,
    )
    try:
        await _store(server, OLD)
        message = await _store(
            server, NEW, reference={"hash": OLD_HASH, "scope": "partial"}
        )
        assert "reference_status: applied" in message
        hits = await handlers.handle_memory_search(server, {"content_hash": OLD_HASH})
        assert f"partially_superseded_by: {NEW_HASH}" in hits[0].text
    finally:
        await hybrid.primary.close()


async def test_cloudflare_keeps_the_note(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()

    async def ensure():
        return cloudflare_storage

    server = SimpleNamespace(
        storage=cloudflare_storage, memory_service=MemoryService(cloudflare_storage),
        _ensure_storage_initialized=ensure,
    )
    message = await _store(server, NEW, reference={"hash": OLD_HASH, "scope": "full"})
    assert "reference_status: unsupported_backend" in message
    assert d1.row(NEW_HASH)["content"] == NEW


async def test_inferred_reverse_edge_cannot_erase_correction(server, temp_db_path):
    from datetime import datetime, timezone

    from mcp_memory_service.consolidation.base import (
        ConsolidationConfig,
        MemoryAssociation,
    )
    from mcp_memory_service.consolidation.consolidator import DreamInspiredConsolidator
    from mcp_memory_service.storage.graph import GraphStorage

    await _store(server, OLD)
    await _store(server, NEW, reference={"hash": OLD_HASH, "scope": "partial"})
    worker = DreamInspiredConsolidator(server.storage, ConsolidationConfig())
    worker.graph_storage = GraphStorage(f"{temp_db_path}/references.db")
    try:
        pair = MemoryAssociation(
            source_memory_hashes=[NEW_HASH, OLD_HASH],
            similarity_score=0.95,
            connection_type="semantic",
            discovery_method="test",
            discovery_date=datetime.now(timezone.utc),
        )
        await worker._store_associations_in_graph_table([pair])
        assert await worker.graph_storage.has_edge(
            OLD_HASH, NEW_HASH, "partially_superseded_by"
        )
    finally:
        await worker.graph_storage.close()


async def test_deleted_source_has_no_corrections(server):
    await _store(server, OLD)
    await _store(server, NEW, reference={"hash": OLD_HASH, "scope": "partial"})
    db = server.storage
    assert await db.partial_references({OLD_HASH}, "default")
    db.conn.execute(
        "UPDATE memories SET deleted_at = 1 WHERE content_hash = ?", (OLD_HASH,)
    )
    db.conn.commit()
    assert not await db.partial_references({OLD_HASH}, "default")


@pytest.mark.parametrize("check", ["nli", "maintenance", "on_store"])
async def test_partial_pair_skips_contradiction_checks(server, temp_db_path, monkeypatch, check):
    from mcp_memory_service.consolidation import contradictions
    from mcp_memory_service.reasoning.nli import detect_contradictions_nli
    from mcp_memory_service.server.handlers import graph

    monkeypatch.setattr(graph, "SQLITE_VEC_PATH", f"{temp_db_path}/references.db")
    monkeypatch.setattr(graph, "STORAGE_BACKEND", "sqlite_vec")
    monkeypatch.setenv("MCP_NLI_ENABLED", "true")
    monkeypatch.setenv("MCP_NLI_BACKEND", "heuristic")
    monkeypatch.setattr(contradictions, "CONTRADICTION_ENABLED", True)
    monkeypatch.setattr(contradictions, "CONTRADICTION_ON_STORE", True)
    await _store(server, OLD)
    await _store(
        server, NEW, metadata={"entities": ["Zurich"]},
        reference={"hash": OLD_HASH, "scope": "partial"},
    )
    db = server.storage
    # A near-orthogonal vector scores about 0.5 in both detectors.
    from sqlite_vec import serialize_float32

    query = db._generate_embedding(NEW)
    vector = [0.0] * len(query)
    vector[min(range(len(query)), key=lambda i: abs(query[i]))] = 1.0
    db.conn.execute(
        "UPDATE memory_embeddings SET content_embedding = ? WHERE rowid = "
        "(SELECT rowid FROM memories WHERE content_hash = ?)",
        (serialize_float32(vector), OLD_HASH),
    )
    db.conn.commit()
    hits = (await db.search_memories(query=NEW))["memories"]
    score = next(m["similarity_score"] for m in hits if m["content_hash"] == OLD_HASH)
    assert 0.4 <= score <= 0.75
    edges = await graph.get_graph_storage()
    try:
        assert await edges.store_entity_link(OLD_HASH, "Zurich", "location")
        if check == "nli":
            result = await detect_contradictions_nli(db, NEW_HASH, False, "default")
            assert result["nli_calls"] == 0
        elif check == "maintenance":
            result = await contradictions.detect_contradictions(db, False, edges)
            assert result["pairs_detected"] == 0 and "error" not in result
        else:
            assert not await contradictions.check_contradiction_on_store(
                db, NEW, NEW_HASH, edges
            )
        assert not _row(server, OLD_HASH)[0]
        assert await edges.has_edge(OLD_HASH, NEW_HASH, "partially_superseded_by")
    finally:
        await edges.close()
