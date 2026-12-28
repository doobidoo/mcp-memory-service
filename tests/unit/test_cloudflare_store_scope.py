"""Cloudflare confines hash-addressed operations to the claimed store (#1878, part of #1683).

get_by_hash, update_memory_metadata and delete looked a memory up by
content_hash alone. D1 now keeps a ``store`` column, store() writes it, and the
three hash-addressed paths add ``AND store = ?`` when a store is named. These
tests run the real SQL against an in-memory SQLite database standing in for D1.
"""

import json
from datetime import date, timedelta
from unittest.mock import AsyncMock, Mock

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.utils.hashing import generate_content_hash
from tests.storage import _cloudflare_fakes

# The fake D1 fixtures, from tests/storage/_cloudflare_fakes.py.
cloudflare_storage = _cloudflare_fakes.cloudflare_storage
d1 = _cloudflare_fakes.d1


async def _store(storage, content, store):
    memory = Memory(content=content, content_hash=generate_content_hash(content), tags=["orig"])
    ok, msg = await storage.store(memory, store=store)
    assert ok, msg
    return memory.content_hash


@pytest.mark.asyncio
async def test_store_writes_the_named_store(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    named = await _store(cloudflare_storage, "Store B keeps the deploy calendar.", "b")
    default = await _store(cloudflare_storage, "Nobody named a store for this one.", "default")

    assert d1.row(named)["store"] == "b"
    assert d1.row(default)["store"] == "default"


@pytest.mark.asyncio
async def test_get_by_hash_from_another_store_is_not_found(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    h = await _store(cloudflare_storage, "Store B keeps the deploy calendar.", "b")

    assert await cloudflare_storage.get_by_hash(h, store="a") is None

    same = await cloudflare_storage.get_by_hash(h, store="b")
    assert same is not None and same.content_hash == h
    # None and "all" stay unscoped, as on the other backends.
    assert await cloudflare_storage.get_by_hash(h) is not None
    assert await cloudflare_storage.get_by_hash(h, store="all") is not None


@pytest.mark.asyncio
async def test_metadata_update_from_another_store_is_not_found(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    h = await _store(cloudflare_storage, "Store B keeps the deploy calendar.", "b")
    before = tuple(d1.row(h))

    ok, msg = await cloudflare_storage.update_memory_metadata(
        h, {"tags": ["hijacked"], "metadata": {"owner": "a"}}, store="a"
    )

    assert not ok
    assert "not found" in msg.lower()
    assert tuple(d1.row(h)) == before
    tag_names = [r[0] for r in d1.db.execute(
        "SELECT t.name FROM tags t JOIN memory_tags mt ON t.id = mt.tag_id"
    ).fetchall()]
    assert tag_names == ["orig"]


@pytest.mark.asyncio
async def test_metadata_update_in_the_same_store_applies(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    h = await _store(cloudflare_storage, "Store B keeps the deploy calendar.", "b")

    ok, msg = await cloudflare_storage.update_memory_metadata(
        h, {"metadata": {"owner": "b"}}, store="b"
    )

    assert ok, msg
    assert json.loads(d1.row(h)["metadata_json"])["owner"] == "b"


@pytest.mark.asyncio
async def test_tag_update_in_the_same_store_binds_store_before_tag_params(cloudflare_storage, d1):
    # With tags, the UPDATE carries tag parameters in RETURNING after the store
    # predicate, so the bind order is worth pinning.
    await cloudflare_storage._initialize_d1_schema()
    h = await _store(cloudflare_storage, "Store B keeps the deploy calendar.", "b")

    ok, msg = await cloudflare_storage.update_memory_metadata(h, {"tags": ["renamed"]}, store="b")

    assert ok, msg
    tag_names = [r[0] for r in d1.db.execute(
        "SELECT t.name FROM tags t JOIN memory_tags mt ON t.id = mt.tag_id"
    ).fetchall()]
    assert tag_names == ["renamed"]


@pytest.mark.asyncio
async def test_tombstone_restore_keeps_the_row_store(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    content = "Store B keeps the deploy calendar."
    h = await _store(cloudflare_storage, content, "b")
    assert (await cloudflare_storage.delete(h, store="b"))[0]
    deleted_at = d1.row(h)["deleted_at"]

    memory = Memory(content=content, content_hash=h, tags=["orig"])
    ok, msg = await cloudflare_storage.store_if_tombstone_matches(memory, deleted_at)

    assert ok, msg
    assert d1.row(h)["deleted_at"] is None
    assert d1.row(h)["store"] == "b"


@pytest.mark.asyncio
async def test_delete_from_another_store_is_refused(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    h = await _store(cloudflare_storage, "Store B keeps the deploy calendar.", "b")

    ok, msg = await cloudflare_storage.delete(h, store="a")

    assert not ok
    assert "not found" in msg.lower()
    assert d1.row(h)["deleted_at"] is None
    # The vector and R2 object must stay too: they are removed before D1.
    cloudflare_storage._delete_vectorize_vector.assert_not_awaited()
    cloudflare_storage._delete_r2_content.assert_not_awaited()

    ok, msg = await cloudflare_storage.delete(h, store="b")
    assert ok, msg
    assert d1.row(h)["deleted_at"] is not None


_OLD_SCHEMA = """
CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT UNIQUE NOT NULL,
    content TEXT NOT NULL,
    memory_type TEXT,
    created_at REAL NOT NULL,
    created_at_iso TEXT NOT NULL,
    updated_at REAL,
    updated_at_iso TEXT,
    metadata_json TEXT,
    vector_id TEXT UNIQUE,
    content_size INTEGER DEFAULT 0,
    r2_key TEXT,
    tags TEXT,
    deleted_at REAL DEFAULT NULL
);
INSERT INTO memories (content_hash, content, created_at, created_at_iso, vector_id)
VALUES ('pre-existing', 'written before the store column', 1, '1970-01-01T00:00:01Z', 'pre-existing');
"""


@pytest.mark.asyncio
async def test_migration_backfills_default_and_is_idempotent(cloudflare_storage, d1):
    d1.db.executescript(_OLD_SCHEMA)

    await cloudflare_storage._initialize_d1_schema()

    assert d1.row("pre-existing")["store"] == "default"
    assert await cloudflare_storage.get_by_hash("pre-existing", store="default") is not None
    assert await cloudflare_storage.get_by_hash("pre-existing", store="b") is None

    # A database that already has the column is left alone.
    d1.statements.clear()
    await cloudflare_storage._initialize_d1_schema()
    assert not [s for s in d1.statements if "ALTER TABLE" in s.upper()]
    assert d1.row("pre-existing")["store"] == "default"


# --- Read paths confined to the claimed store (#1915 point 1) -----------------
#
# retrieve and recall go through Vectorize, which holds every store's vectors,
# and then load each match from D1 by vector_id; the store predicate sits on
# that load. The other reads are plain D1 SQL.

_CONTENT_A = "Store A keeps the incident runbook."
_CONTENT_B = "Store B keeps the deploy calendar."


@pytest.fixture
async def two_stores(cloudflare_storage, d1, monkeypatch):
    """One memory in store "a", one in store "b", both tagged "shared"."""
    await cloudflare_storage._initialize_d1_schema()
    hashes = {}
    for store, content in (("a", _CONTENT_A), ("b", _CONTENT_B)):
        memory = Memory(content=content, content_hash=generate_content_hash(content),
                        tags=["shared", f"only-{store}"], memory_type="note")
        ok, msg = await cloudflare_storage.store(memory, store=store)
        assert ok, msg
        hashes[store] = memory.content_hash

    # Vectorize knows nothing about stores: every query matches both vectors.
    d1_request = cloudflare_storage._retry_request

    async def request(method, url, **kwargs):
        if url == f"{cloudflare_storage.vectorize_url}/query":
            matches = [{"id": h, "score": 0.9} for h in hashes.values()]
            return Mock(json=Mock(return_value={"success": True, "result": {"matches": matches}}))
        return await d1_request(method, url, **kwargs)

    monkeypatch.setattr(cloudflare_storage, "_retry_request", request)
    monkeypatch.setattr(cloudflare_storage, "_persist_access_metadata", AsyncMock())
    return hashes


def _hashes(items):
    return {getattr(item, "memory", item).content_hash for item in items}


@pytest.mark.asyncio
async def test_retrieve_loads_only_matches_from_the_claimed_store(cloudflare_storage, two_stores):
    a, b = two_stores["a"], two_stores["b"]

    assert _hashes(await cloudflare_storage.retrieve("runbook", n_results=5, store="a")) == {a}
    assert _hashes(await cloudflare_storage.retrieve("runbook", n_results=5, store="b")) == {b}
    assert _hashes(await cloudflare_storage.retrieve("runbook", n_results=5, store=None)) == {a, b}
    assert _hashes(await cloudflare_storage.retrieve("runbook", n_results=5, store="all")) == {a, b}


@pytest.mark.asyncio
async def test_recall_is_confined_on_both_paths(cloudflare_storage, two_stores):
    a, b = two_stores["a"], two_stores["b"]

    # Semantic path: Vectorize, then the D1 load by vector_id.
    assert _hashes(await cloudflare_storage.recall("runbook", store="a")) == {a}
    # Time-only path, with and without a window: plain D1.
    assert _hashes(await cloudflare_storage.recall(None, store="b")) == {b}
    assert _hashes(await cloudflare_storage.recall(None, start_timestamp=0, store="b")) == {b}
    assert _hashes(await cloudflare_storage.recall(None)) == {a, b}
    assert _hashes(await cloudflare_storage.recall(None, store="all")) == {a, b}


@pytest.mark.asyncio
async def test_listing_and_counting_are_confined(cloudflare_storage, two_stores):
    a, b = two_stores["a"], two_stores["b"]

    assert _hashes(await cloudflare_storage.get_all_memories(store="a")) == {a}
    assert _hashes(await cloudflare_storage.get_all_memories(tags=["shared"], store="b")) == {b}
    assert _hashes(await cloudflare_storage.get_all_memories(store=None)) == {a, b}
    assert _hashes(await cloudflare_storage.get_all_memories(store="all")) == {a, b}

    assert await cloudflare_storage.count_all_memories(store="a") == 1
    assert await cloudflare_storage.count_all_memories(tags=["shared"], store="b") == 1
    assert await cloudflare_storage.count_all_memories(store=None) == 2
    assert await cloudflare_storage.count_all_memories(store="all") == 2


@pytest.mark.asyncio
async def test_time_range_and_exact_content_are_confined(cloudflare_storage, two_stores):
    a, b = two_stores["a"], two_stores["b"]

    window = (0, 4_000_000_000)
    assert _hashes(await cloudflare_storage.get_memories_by_time_range(*window, store="a")) == {a}
    assert _hashes(await cloudflare_storage.get_memories_by_time_range(*window)) == {a, b}

    # "keeps the" is in both memories.
    assert _hashes(await cloudflare_storage.get_by_exact_content("keeps the", store="b")) == {b}
    assert _hashes(await cloudflare_storage.get_by_exact_content("keeps the", store="all")) == {a, b}


@pytest.mark.asyncio
async def test_tag_counts_and_timestamps_are_confined(cloudflare_storage, two_stores):
    counts = {row["tag"]: row["count"] for row in
              await cloudflare_storage.get_all_tags_with_counts(store="a")}
    assert counts == {"shared": 1, "only-a": 1}

    unscoped = {row["tag"]: row["count"] for row in
                await cloudflare_storage.get_all_tags_with_counts()}
    assert unscoped == {"shared": 2, "only-a": 1, "only-b": 1}

    assert len(await cloudflare_storage.get_memory_timestamps(store="a")) == 1
    assert len(await cloudflare_storage.get_memory_timestamps(days=1, store="a")) == 1
    assert len(await cloudflare_storage.get_memory_timestamps()) == 2


@pytest.mark.asyncio
async def test_count_before_date_matches_the_delete(cloudflare_storage, d1, two_stores):
    tomorrow = date.today() + timedelta(days=1)
    assert await cloudflare_storage.count_memories_before_date(date(2020, 1, 1)) == 0
    assert await cloudflare_storage.count_memories_before_date(tomorrow) == 2

    assert (await cloudflare_storage.delete_before_date(tomorrow))[0] == 2
    assert await cloudflare_storage.count_memories_before_date(tomorrow) == 0

    d1.db.execute("ALTER TABLE memories RENAME TO gone")
    with pytest.raises(RuntimeError):
        await cloudflare_storage.count_memories_before_date(tomorrow)


@pytest.mark.asyncio
async def test_tag_counts_leave_out_deleted_memories(cloudflare_storage, two_stores):
    ok, msg = await cloudflare_storage.delete(two_stores["b"])
    assert ok, msg

    counts = {row["tag"]: row["count"] for row in
              await cloudflare_storage.get_all_tags_with_counts()}
    assert counts == {"shared": 1, "only-a": 1, "only-b": 0}


@pytest.mark.asyncio
async def test_delete_by_tags_leaves_other_stores_alone(cloudflare_storage, d1, two_stores):
    a, b = two_stores["a"], two_stores["b"]

    count, _, deleted = await cloudflare_storage.delete_by_tags(["shared"], store="a")

    assert (count, deleted) == (1, [a])
    assert d1.row(a)["deleted_at"] is not None
    assert d1.row(b)["deleted_at"] is None


@pytest.mark.asyncio
async def test_omitted_store_reads_default_only(cloudflare_storage, two_stores):
    # retrieve, get_all_memories and count_all_memories default to "default",
    # as on sqlite-vec; only None and "all" read every store.
    default = await _store(cloudflare_storage, "Nobody named a store for this one.", "default")
    two_stores["default"] = default  # the fake Vectorize matches it too

    assert _hashes(await cloudflare_storage.retrieve("anything", n_results=5)) == {default}
    assert _hashes(await cloudflare_storage.get_all_memories()) == {default}
    assert await cloudflare_storage.count_all_memories() == 1


@pytest.mark.asyncio
async def test_store_binds_in_order_with_every_other_filter(cloudflare_storage, two_stores):
    a = two_stores["a"]
    filters = dict(memory_type="note", tags=["shared", "only-a"], tag_match="all")

    assert _hashes(await cloudflare_storage.get_all_memories(
        limit=5, offset=0, store="a", **filters)) == {a}
    assert await cloudflare_storage.count_all_memories(store="a", **filters) == 1
    # Store "b" holds a "note" tagged "shared" but not "only-a".
    assert await cloudflare_storage.count_all_memories(store="b", **filters) == 0

    # The store is a bound parameter, never part of the SQL text.
    hostile = "a' OR '1'='1"
    assert await cloudflare_storage.get_all_memories(store=hostile, **filters) == []
    assert await cloudflare_storage.count_all_memories(store=hostile, **filters) == 0


@pytest.mark.asyncio
async def test_get_stores_lists_every_store_with_a_live_memory(cloudflare_storage, d1, two_stores):
    await _store(cloudflare_storage, "Nobody named a store for this one.", "default")

    assert await cloudflare_storage.get_stores() == ["a", "b", "default"]


@pytest.mark.asyncio
async def test_get_stores_skips_a_store_whose_memories_are_all_deleted(cloudflare_storage, d1, two_stores):
    d1.db.execute("UPDATE memories SET deleted_at = 1.0 WHERE store = 'b'")
    d1.db.commit()

    assert await cloudflare_storage.get_stores() == ["a"]


@pytest.mark.asyncio
async def test_export_walks_every_cloudflare_store(cloudflare_storage, d1, two_stores):
    """The exporter asks get_stores() for names, so Cloudflare has to answer it (#1915)."""
    from mcp_memory_service.sync.exporter import MemoryExporter

    pairs = await MemoryExporter(storage=cloudflare_storage)._get_all_memories_by_store()

    assert {(store, memory.content_hash) for store, memory in pairs} == {
        ("a", two_stores["a"]),
        ("b", two_stores["b"]),
    }


@pytest.mark.asyncio
async def test_count_excludes_soft_deleted_memories(cloudflare_storage, d1, two_stores):
    d1.db.execute("UPDATE memories SET deleted_at = 1.0 WHERE store = 'b'")
    d1.db.commit()

    assert await cloudflare_storage.count_all_memories(store="b") == 0
    assert await cloudflare_storage.count_all_memories(store="b") == len(
        await cloudflare_storage.get_all_memories(store="b")
    )
    assert await cloudflare_storage.count_all_memories(store="all") == 1


@pytest.mark.asyncio
async def test_time_only_recall_skips_soft_deleted_memories(cloudflare_storage, d1, two_stores):
    d1.db.execute("UPDATE memories SET deleted_at = 1.0 WHERE store = 'b'")
    d1.db.commit()

    assert _hashes(await cloudflare_storage.recall(None, store="b")) == set()
    assert _hashes(await cloudflare_storage.recall(None, start_timestamp=0, store="b")) == set()
    assert _hashes(await cloudflare_storage.recall(None, store="a")) == {two_stores["a"]}


@pytest.mark.asyncio
async def test_time_range_accepts_exclude_pending_as_base_search_passes_it(cloudflare_storage, two_stores):
    # base.py's time-only search calls get_memories_by_time_range(..., exclude_pending=True, store=...)
    a = two_stores["a"]
    window = (0.0, 4102444800.0)

    assert _hashes(await cloudflare_storage.get_memories_by_time_range(*window, exclude_pending=True, store="a")) == {a}
