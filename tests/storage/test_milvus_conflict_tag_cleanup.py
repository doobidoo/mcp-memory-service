"""Milvus clears conflict:unresolved once no current partner is left (#2169, part 2).

sqlite_vec does this since #1840: a delete or supersede that removes the last
current contradicts partner of a memory clears its tag, and
reconcile_conflict_tags() catches the rest. Milvus left the tag in place for
good, and reconcile_conflict_tags() reported {"supported": False}.

Runs against a real Milvus Lite file. Only the embedding is stubbed: texts that
share a ``topic|`` prefix get near-identical vectors (cosine > 0.95), and the
texts in ``_FIXED`` get exact vectors so which pairs conflict is known.
Semantic dedup is off unless a test turns it on.

Run: pytest tests/storage/test_milvus_conflict_tag_cleanup.py -v
"""

import asyncio
import hashlib
import json
import uuid

import numpy as np
import pytest
import pytest_asyncio

pymilvus = pytest.importorskip("pymilvus")
milvus_lite = pytest.importorskip("milvus_lite")

from mcp_memory_service.models.memory import Memory  # noqa: E402
from mcp_memory_service.storage.base import CONFLICT_CHANGED  # noqa: E402
from mcp_memory_service.storage.milvus import MilvusMemoryStorage  # noqa: E402
from mcp_memory_service.utils.hashing import generate_content_hash  # noqa: E402

_DIM = 16
_TAG = "conflict:unresolved"


def _unit(i: int) -> np.ndarray:
    v = np.zeros(_DIM)
    v[i] = 1.0
    return v


# Hub and spokes: HUB conflicts with both spokes (cosine 0.98), the spokes do
# not conflict with each other (cosine 0.92).
_HUB = "spoke|The scheduler runs every job on Kubernetes CronJobs"
_SPOKE_1 = "spoke|Batch work is triggered from a Jenkins pipeline at night"
_SPOKE_2 = "spoke|Jobs are kicked off by systemd timers on two VMs"
# Semantic supersede: NEW is 0.90 from OLD (inside the 0.85-0.97 supersede band)
# and 0.88 from PARTNER (no conflict); OLD and PARTNER conflict (0.98).
_OLD = "dedup|The search cluster runs Elasticsearch 7 with three nodes"
_PARTNER = "dedup|Search traffic is served by a single Solr instance"
_NEW = "dedup|The search cluster now runs OpenSearch 2 on five nodes"

_FIXED = {
    _HUB: _unit(0),
    _SPOKE_1: 0.98 * _unit(0) + 0.199 * _unit(1),
    _SPOKE_2: 0.98 * _unit(0) - 0.199 * _unit(1),
    _OLD: _unit(2),
    _PARTNER: 0.98 * _unit(2) + 0.199 * _unit(3),
    _NEW: 0.90 * _unit(2) + 0.436 * _unit(4),
}


def _seed(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


class _TopicEncoder:
    """``_FIXED`` texts get their vector; otherwise same ``topic|`` -> 1% noise."""

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        out = []
        for text in texts:
            if text in _FIXED:
                out.append(np.asarray(_FIXED[text], dtype=np.float32))
                continue
            topic = text.split("|", 1)[0]
            base = np.random.default_rng(_seed(topic)).random(_DIM)
            noise = np.random.default_rng(_seed(text)).random(_DIM) * 0.01
            out.append((base + noise).astype(np.float32))
        return np.array(out)


@pytest.fixture(scope="module")
def milvus_db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("milvus_conflict_tag_cleanup") / "milvus.db"


@pytest_asyncio.fixture
async def storage(milvus_db_path, monkeypatch):
    async def _stub_init_embedding(self):
        self.embedding_model = _TopicEncoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    instance = MilvusMemoryStorage(
        uri=str(milvus_db_path),
        collection_name=f"mcp_conflict_tags_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await instance.initialize()
    instance.semantic_dedup_enabled = False
    try:
        yield instance
    finally:
        await instance.close()


async def _store(storage, content: str, tags=None):
    content_hash = generate_content_hash(content)
    ok, msg = await storage.store(
        Memory(content=content, content_hash=content_hash, tags=tags or ["t"], memory_type="note")
    )
    assert ok, msg
    return content_hash


async def _is_tagged(storage, content_hash: str) -> bool:
    rows = await storage._call_client(
        "get",
        collection_name=storage.collection_name,
        ids=[content_hash],
        output_fields=["tags"],
    )
    assert rows, f"memory {content_hash[:8]} is missing"
    return _TAG in (rows[0].get("tags") or "")


# -- inline cleanup -------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_clears_the_survivors_tag(storage):
    a = await _store(storage, "db|The main database cluster runs PostgreSQL 14 on bare metal")
    b = await _store(storage, "db|Production storage is MySQL 8 hosted in the cloud region")
    assert await _is_tagged(storage, a)

    ok, msg = await storage.delete(b)
    assert ok, msg

    assert not await _is_tagged(storage, a)


@pytest.mark.asyncio
async def test_delete_keeps_the_tag_while_another_partner_is_current(storage):
    spoke_1 = await _store(storage, _SPOKE_1)
    spoke_2 = await _store(storage, _SPOKE_2)
    hub = await _store(storage, _HUB)

    ok, msg = await storage.delete(spoke_1)
    assert ok, msg

    assert await _is_tagged(storage, hub)
    assert await _is_tagged(storage, spoke_2)


@pytest.mark.asyncio
async def test_versioned_update_clears_the_partner_and_the_inherited_tag(storage):
    a = await _store(storage, "svc|The auth service is written in Go and deployed with Helm")
    c = await _store(storage, "svc|Authentication is a Java Spring app shipped through Jenkins")
    assert await _is_tagged(storage, a)

    # The new text is on another topic, so it does not conflict with C. It
    # inherits A's tags, conflict:unresolved included.
    ok, msg, a2 = await storage.update_memory_versioned(
        a, "other|Login moved to an external identity provider last quarter"
    )
    assert ok, msg

    assert not await _is_tagged(storage, c)
    assert not await _is_tagged(storage, a2)
    assert await _is_tagged(storage, a)  # superseded rows keep their tags


@pytest.mark.asyncio
async def test_mark_superseded_batch_clears_the_partners_tag(storage):
    x = await _store(storage, "q|Queue backend is RabbitMQ with three mirrored nodes")
    y = await _store(storage, "q|Messaging runs on Kafka with a six broker cluster")
    w = await _store(storage, "other|An unrelated note about the lunch menu")

    assert await storage.mark_superseded_batch([(w, x)]) == 1

    assert not await _is_tagged(storage, y)


@pytest.mark.asyncio
async def test_semantic_supersede_clears_the_partners_tag(storage):
    old = await _store(storage, _OLD)
    partner = await _store(storage, _PARTNER)
    assert await _is_tagged(storage, partner)

    storage.semantic_dedup_enabled = True
    storage.semantic_dedup_mode = "supersede"
    storage.semantic_dedup_threshold = 0.85
    storage.semantic_dedup_near_identical_threshold = 0.97
    new = await _store(storage, _NEW)

    rows = await storage._call_client(
        "get", collection_name=storage.collection_name, ids=[old], output_fields=["metadata"],
    )
    assert json.loads(rows[0]["metadata"]).get("superseded_by") == new
    assert not await _is_tagged(storage, partner)


@pytest.mark.asyncio
async def test_resolve_clears_the_losers_other_partners(storage):
    # The hub is the loser; both spokes lose their only partner.
    spoke_1 = await _store(storage, _SPOKE_1)
    spoke_2 = await _store(storage, _SPOKE_2)
    hub = await _store(storage, _HUB)

    ok, msg = await storage.resolve_conflict(spoke_1, hub)
    assert ok, msg

    assert not await _is_tagged(storage, spoke_1)
    assert not await _is_tagged(storage, spoke_2)
    assert await storage.get_conflicts() == []


@pytest.mark.asyncio
async def test_resolve_keeps_the_winners_tag_while_another_conflict_remains(storage):
    spoke_1 = await _store(storage, _SPOKE_1)
    spoke_2 = await _store(storage, _SPOKE_2)
    hub = await _store(storage, _HUB)

    ok, msg = await storage.resolve_conflict(hub, spoke_1)
    assert ok, msg

    assert await _is_tagged(storage, hub)
    assert await _is_tagged(storage, spoke_2)
    pairs = await storage.get_conflicts()
    assert [{p["hash_a"], p["hash_b"]} for p in pairs] == [{hub, spoke_2}]


# -- reconcile_conflict_tags ------------------------------------------------------


@pytest.mark.asyncio
async def test_reconcile_clears_what_inline_cleanup_does_not_reach(storage):
    # Bulk delete: delete_by_tag does not clear inline, as on sqlite_vec.
    a = await _store(storage, "db|The main database cluster runs PostgreSQL 14 on bare metal")
    await _store(storage, "db|Production storage is MySQL 8 hosted in the cloud region", tags=["t", "gone"])
    count, _ = await storage.delete_by_tag("gone")
    assert count == 1

    # Direct metadata supersede, not through mark_superseded_batch.
    x = await _store(storage, "q|Queue backend is RabbitMQ with three mirrored nodes")
    y = await _store(storage, "q|Messaging runs on Kafka with a six broker cluster")
    ok, msg = await storage.update_memory_metadata(x, {"metadata": {"superseded_by": "f" * 64}})
    assert ok, msg

    # A tag with no edge at all, as cross-store detection left before #2168.
    z = await _store(storage, "lone|A note that was tagged without a partner")
    ok, msg = await storage.update_memory_metadata(z, {"tags": ["t", _TAG]}, preserve_timestamps=True)
    assert ok, msg

    # A live conflict that must keep its tags.
    p = await _store(storage, "cache|Cache layer uses Memcached with a 1GB slab")
    q = await _store(storage, "cache|Caching is done by Varnish in front of the API gateway")

    report = await storage.reconcile_conflict_tags(dry_run=True)
    assert report["supported"] is True
    assert report["dry_run"] is True
    assert report["found"] == 3
    assert report["cleared"] == 0
    assert set(report["hashes"]) == {h[:12] for h in (a, y, z)}
    assert await _is_tagged(storage, a)

    report = await storage.reconcile_conflict_tags(dry_run=False)
    assert report["found"] == 3
    assert report["cleared"] == 3
    for cleared in (a, y, z):
        assert not await _is_tagged(storage, cleared)
    for kept in (p, q, x):  # live pair, and the superseded row's history
        assert await _is_tagged(storage, kept)

    report = await storage.reconcile_conflict_tags(dry_run=False)
    assert report["found"] == 0


# -- concurrent tag edits (Greptile review on #2175) ---------------------------------


async def _tags(storage, content_hash: str) -> list:
    rows = await storage._call_client(
        "get",
        collection_name=storage.collection_name,
        ids=[content_hash],
        output_fields=["tags"],
    )
    return [t for t in (rows[0].get("tags") or "").split(",") if t]


async def _edit_during_graph_reads(storage, monkeypatch, content_hash: str) -> list:
    """Add a new tag ``edited-<n>`` to ``content_hash`` on every contradicts-edge scan.

    Cleanup reads the graph between deciding a tag is stale and writing it,
    so one of these edits lands exactly in that window, wherever it is.
    Returns the list of tags added, filled in as the scans run.
    """
    graph = await storage._get_graph_storage()
    original = graph._drain_edges
    added: list = []

    async def _drain_and_edit(*args, **kwargs):
        tag = f"edited-{len(added)}"
        ok, msg = await storage.update_memory_metadata(
            content_hash, {"tags": await _tags(storage, content_hash) + [tag]},
            preserve_timestamps=True,
        )
        assert ok, msg
        added.append(tag)
        return await original(*args, **kwargs)

    monkeypatch.setattr(graph, "_drain_edges", _drain_and_edit)
    return added


@pytest.mark.asyncio
async def test_reconcile_keeps_a_tag_edit_made_during_the_scan(storage, monkeypatch):
    a = await _store(storage, "db|The main database cluster runs PostgreSQL 14 on bare metal")
    await _store(storage, "db|Production storage is MySQL 8 hosted in the cloud region", tags=["t", "gone"])
    count, _ = await storage.delete_by_tag("gone")
    assert count == 1
    edits = await _edit_during_graph_reads(storage, monkeypatch, a)

    report = await storage.reconcile_conflict_tags(dry_run=False)

    assert report["cleared"] == 1
    tags = await _tags(storage, a)
    assert _TAG not in tags
    assert edits and set(edits) <= set(tags)


@pytest.mark.asyncio
async def test_delete_cleanup_keeps_a_tag_edit_made_during_the_scan(storage, monkeypatch):
    a = await _store(storage, "db|The main database cluster runs PostgreSQL 14 on bare metal")
    b = await _store(storage, "db|Production storage is MySQL 8 hosted in the cloud region")
    edits = await _edit_during_graph_reads(storage, monkeypatch, a)

    ok, msg = await storage.delete(b)
    assert ok, msg

    tags = await _tags(storage, a)
    assert _TAG not in tags
    assert len(edits) >= 2  # one before the partner read, one inside the cleanup
    assert set(edits) <= set(tags)


@pytest.mark.asyncio
async def test_reconcile_skips_a_row_that_gained_a_partner_since_the_scan(storage, monkeypatch):
    """The stale verdict is checked again before the write."""
    a = await _store(storage, "db|The main database cluster runs PostgreSQL 14 on bare metal")
    await _store(storage, "db|Production storage is MySQL 8 hosted in the cloud region", tags=["t", "gone"])
    count, _ = await storage.delete_by_tag("gone")
    assert count == 1

    graph = await storage._get_graph_storage()
    original = graph._drain_edges
    added = []

    async def _drain_then_conflict(*args, **kwargs):
        rows = await original(*args, **kwargs)
        if not added:
            # A new contradicting memory arrives after the edge scan.
            added.append(await _store(storage, "db|Storage moved to CockroachDB across three regions"))
        return rows

    monkeypatch.setattr(graph, "_drain_edges", _drain_then_conflict)
    report = await storage.reconcile_conflict_tags(dry_run=False)

    assert report["found"] == 1
    assert report["cleared"] == 0
    assert await _is_tagged(storage, a)


# -- dismiss --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dismiss_keeps_both_memories_and_the_other_conflict(storage):
    hub = await _store(storage, _HUB)
    spoke_1 = await _store(storage, _SPOKE_1)
    spoke_2 = await _store(storage, _SPOKE_2)
    assert len(await storage.get_conflicts()) == 2

    ok, msg = await storage.dismiss_conflict(spoke_1, hub)
    assert ok, msg

    listed = await storage.get_conflicts()
    assert [{c["hash_a"], c["hash_b"]} for c in listed] == [{hub, spoke_2}]
    assert not await _is_tagged(storage, spoke_1)
    assert await _is_tagged(storage, hub)


@pytest.mark.asyncio
async def test_dismiss_supersedes_nothing_and_is_recorded_on_the_edge(storage):
    hub = await _store(storage, _HUB)
    spoke_1 = await _store(storage, _SPOKE_1)

    ok, msg = await storage.dismiss_conflict(spoke_1, hub)
    assert ok, msg

    for content_hash in (hub, spoke_1):
        memory = await storage.get_by_hash(content_hash)
        assert not memory.metadata.get("superseded_by")
    graph = await storage._get_graph_storage()
    edge = await graph.get_association(hub, spoke_1)
    assert edge["relationship_type"] == "related"
    assert edge["metadata"]["dismissed_from"] == "contradicts"
    assert "divergence" in edge["metadata"]


@pytest.mark.asyncio
async def test_dismiss_refuses_a_pair_that_is_not_listed(storage):
    hub = await _store(storage, _HUB)
    spoke_1 = await _store(storage, _SPOKE_1)
    spoke_2 = await _store(storage, _SPOKE_2)
    ok, msg = await storage.resolve_conflict(hub, spoke_2)
    assert ok, msg

    for a, b in ((spoke_1, spoke_2), (hub, spoke_2), (hub, hub), (hub, "f" * 64)):
        ok, msg = await storage.dismiss_conflict(a, b)
        assert not ok
        assert msg.startswith("No unresolved conflict between")

    listed = await storage.get_conflicts()
    assert [{c["hash_a"], c["hash_b"]} for c in listed] == [{hub, spoke_1}]


async def _edge_rows(storage, a, b):
    graph = await storage._get_graph_storage()
    rows = await graph.edges_between(a, [b])
    return {(r["source_hash"], r["target_hash"]): r for r in rows}


@pytest.mark.asyncio
async def test_dismiss_changes_only_type_and_metadata_of_both_edges(storage):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    before = await _edge_rows(storage, hub, spoke)
    assert set(before) == {(hub, spoke), (spoke, hub)}

    ok, msg = await storage.dismiss_conflict(hub, spoke)
    assert ok, msg

    after = await _edge_rows(storage, hub, spoke)
    assert set(after) == set(before)
    changed = {"relationship_type", "metadata"}
    for key, row in after.items():
        assert row["relationship_type"] == "related"
        assert {k: v for k, v in row.items() if k not in changed} == {
            k: v for k, v in before[key].items() if k not in changed
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("swap", [False, True])
async def test_dismiss_keeps_an_edge_of_another_type_in_the_other_direction(
    storage, swap
):
    pair = await _store(storage, _HUB), await _store(storage, _SPOKE_1)
    source, target = pair[::-1] if swap else pair
    graph = await storage._get_graph_storage()
    assert await graph.store_association(
        source, target, 0.9, ["derived"], {"x": 1}, relationship_type="follows"
    )
    assert len(await storage.get_conflicts()) == 1

    ok, msg = await storage.dismiss_conflict(*pair)
    assert ok, msg

    edges = await _edge_rows(storage, *pair)
    kept = edges[(source, target)]
    assert (kept["relationship_type"], json.loads(kept["metadata"])) == (
        "follows", {"x": 1}
    )
    assert edges[(target, source)]["relationship_type"] == "related"
    assert await storage.get_conflicts() == []


@pytest.mark.asyncio
async def test_dismiss_refuses_an_untagged_pair_the_list_leaves_out(storage):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    for content_hash in (hub, spoke):
        assert await storage._upsert_without_conflict_tag(content_hash)
    assert await storage.get_conflicts() == []

    ok, msg = await storage.dismiss_conflict(hub, spoke)

    assert not ok
    assert msg.startswith("No unresolved conflict between")
    rows = (await _edge_rows(storage, hub, spoke)).values()
    assert {r["relationship_type"] for r in rows} == {"contradicts"}


@pytest.mark.asyncio
async def test_dismiss_says_when_a_tag_could_not_be_cleared(storage, monkeypatch):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)

    async def fail(_content_hash):
        raise RuntimeError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_upsert_without_conflict_tag", fail)
        ok, msg = await storage.dismiss_conflict(hub, spoke)

    assert ok
    assert "could not be cleared" in msg
    report = await storage.reconcile_conflict_tags(dry_run=False)
    assert report["cleared"] == 2


@pytest.mark.asyncio
async def test_dismiss_clears_the_tags_when_the_edge_scan_lags(storage, monkeypatch):
    """A server may answer a scan from before the relabel. Lite never does."""
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    graph = await storage._get_graph_storage()
    before = await graph._drain_edges(
        'relationship_type == "contradicts"', ["source_hash", "target_hash"]
    )

    async def lagging_scan(_filter, _fields):
        return before

    monkeypatch.setattr(graph, "_drain_edges", lagging_scan)

    ok, msg = await storage.dismiss_conflict(hub, spoke)

    assert ok, msg
    assert not await _is_tagged(storage, hub)
    assert not await _is_tagged(storage, spoke)


@pytest.mark.asyncio
async def test_tag_cleanup_does_not_need_the_store_field_state(storage, monkeypatch):
    """The state is unknown when describe_collection failed at startup (#2119)."""
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    graph = await storage._get_graph_storage()
    monkeypatch.setattr(graph, "_has_store", None)

    assert await storage.mark_superseded_batch([(hub, spoke)]) == 1

    assert not await _is_tagged(storage, hub)


@pytest.mark.asyncio
async def test_the_pair_check_reads_with_strong_consistency(storage, monkeypatch):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    graph = await storage._get_graph_storage()
    levels = []

    def record(owner):
        call = owner._call_client

        async def recording(method, *args, **kwargs):
            levels.append((method, kwargs.get("consistency_level")))
            return await call(method, *args, **kwargs)

        monkeypatch.setattr(owner, "_call_client", recording)

    record(storage)
    record(graph)

    assert len(await storage._listed_conflict_edges(hub, spoke)) == 2
    assert levels == [("get", "Strong"), ("get", "Strong")]


# -- resolve_conflict(only_if_open=True), as maintain calls it -------------------


@pytest.mark.asyncio
async def test_guarded_resolve_leaves_a_dismissed_pair_alone(storage):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    assert (await storage.dismiss_conflict(hub, spoke))[0]
    before = {h: (await storage.get_by_hash(h)).metadata for h in (hub, spoke)}

    result = await storage.resolve_conflict(hub, spoke, only_if_open=True)

    assert result == (False, CONFLICT_CHANGED)
    assert {h: (await storage.get_by_hash(h)).metadata for h in before} == before
    # A manual resolve does not ask.
    ok, msg = await storage.resolve_conflict(hub, spoke)
    assert ok, msg


@pytest.mark.asyncio
async def test_guarded_resolve_of_an_open_pair(storage):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)

    ok, msg = await storage.resolve_conflict(hub, spoke, only_if_open=True)

    assert ok, msg
    assert (await storage.get_by_hash(spoke)).metadata["superseded_by"] == hub


@pytest.mark.asyncio
async def test_guarded_resolve_changes_nothing_when_the_check_fails(
    storage, monkeypatch
):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)

    async def fail(_a, _b):
        raise RuntimeError("read failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_listed_conflict_edges", fail)
        ok, msg = await storage.resolve_conflict(hub, spoke, only_if_open=True)

    assert not ok
    assert "read failed" in msg
    assert len(await storage.get_conflicts()) == 1


@pytest.mark.asyncio
async def test_dismiss_waits_for_a_resolve_that_has_checked_the_pair(
    storage, monkeypatch
):
    hub = await _store(storage, _HUB)
    spoke = await _store(storage, _SPOKE_1)
    read, dismissals = storage._listed_conflict_edges, []

    async def read_then_dismiss(a, b):
        edges = await read(a, b)
        if not dismissals:
            dismissals.append(asyncio.create_task(storage.dismiss_conflict(a, b)))
            # Without the lock the dismissal finishes here and both succeed.
            await asyncio.wait(dismissals, timeout=1)
        return edges

    monkeypatch.setattr(storage, "_listed_conflict_edges", read_then_dismiss)

    resolved, msg = await storage.resolve_conflict(hub, spoke, only_if_open=True)
    dismissed, refusal = await dismissals[0]

    assert resolved, msg
    assert not dismissed
    assert refusal.startswith("No unresolved conflict between")
