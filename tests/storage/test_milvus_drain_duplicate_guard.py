"""Every Milvus QueryIterator drain must drop a repeated batch (#2548).

Milvus Lite can return the last batch of a scan a second time before the
iterator reports end-of-data. The drain helpers in ``milvus.py`` and
``milvus_graph.py`` all read through ``drain_query_iterator`` so the stale
count, the stale listing, the access side-collection reads, the graph edge
scans and the paged dedup window cannot count or page a row twice.

No Milvus server: the storage objects are built with ``__new__`` and the
client returns a fake iterator that repeats its batch.
"""

import asyncio
import time

import pytest
from mcp_memory_service.storage.milvus import MilvusMemoryStorage
from mcp_memory_service.storage.milvus_graph import MilvusGraphStorage


class _RepeatingIterator:
    """Returns the same batch twice, then an empty batch."""

    def __init__(self, batch):
        self.batches = [list(batch), list(batch), []]
        self.closed = False

    def next(self):
        return self.batches.pop(0)

    def close(self):
        self.closed = True


class _FakeClient:
    """Hands every ``query_iterator`` call a fresh fake iterator.

    ``batches`` maps a collection name to the batch it returns; a plain list
    is used for every collection.
    """

    def __init__(self, batches):
        self.batches = batches
        self.iterators = []
        self.calls = []

    def query_iterator(self, **kwargs):
        self.calls.append(kwargs)
        batch = self.batches
        if isinstance(self.batches, dict):
            batch = self.batches[kwargs["collection_name"]]
        iterator = _RepeatingIterator(batch)
        self.iterators.append(iterator)
        return iterator


def _storage(batch) -> MilvusMemoryStorage:
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage._write_lock = asyncio.Lock()
    storage.collection_name = "unit"
    storage._access_collection = "unit_access"
    storage._has_access_collection = True
    storage.client = _FakeClient(batch)
    return storage


def _graph_storage(batch) -> MilvusGraphStorage:
    storage = MilvusGraphStorage.__new__(MilvusGraphStorage)
    storage._lock = asyncio.Lock()
    storage.collection_name = "unit_graph"
    storage.client = _FakeClient(batch)
    return storage


def test_drain_query_iterator_keeps_rows_but_drops_repeats_and_closes():
    from mcp_memory_service.storage.milvus_expr import drain_query_iterator

    iterator = _RepeatingIterator([{"id": "a", "v": 1}])
    rows = drain_query_iterator(iterator)
    assert rows == [{"id": "a", "v": 1}]
    assert iterator.closed is True


@pytest.mark.asyncio
async def test_drain_stale_rows_count_and_listing_do_not_repeat_a_batch():
    """The stale count and the stale listing share one deduplicated scan."""
    created_at = time.time() - 30 * 86400
    storage = _storage({
        "unit": [{"id": "old", "created_at": created_at, "metadata": "{}"}],
        "unit_access": [],
    })
    stale_days = 10

    count = await storage._count_stale_memories("", stale_days)
    stale_rows = await storage._drain_stale_rows("", stale_days, False)

    assert count == 1
    assert [row["id"] for row in stale_rows] == ["old"]
    assert all(it.closed for it in storage.client.iterators)


def test_access_and_main_drains_keep_one_copy_of_a_repeated_row():
    storage = _storage([{"id": "h1", "created_at": 1, "last_accessed": 2}])

    assert [r["id"] for r in storage._drain_access_filter("")] == ["h1"]
    assert [r["id"] for r in storage._drain_access_records(["h1"])] == ["h1"]
    assert [r["id"] for r in storage._drain_main_ids_and_created_at("")] == ["h1"]
    assert [r["id"] for r in storage._drain_active_hashes(0.0)] == ["h1"]
    assert all(it.closed for it in storage.client.iterators)


def test_drain_helpers_close_the_iterator_even_when_batch_is_empty():
    storage = _storage([])

    assert storage._drain_main_ids_and_created_at("") == []
    assert storage.client.iterators[0].closed is True


def test_drain_query_rows_requests_id_and_deduplicates():
    storage = _storage([{"id": "x"}])
    rows = storage._drain_query_rows("", ["created_at"])
    assert rows == [{"id": "x"}]
    assert "id" in storage.client.calls[0]["output_fields"]


def test_graph_drain_query_rows_keeps_one_copy_of_a_repeated_row():
    graph = _graph_storage([{"id": "e1", "source_hash": "a"}])
    rows = graph._drain_query_rows("", ["source_hash"])
    assert rows == [{"id": "e1", "source_hash": "a"}]
    assert graph.client.iterators[0].closed is True
