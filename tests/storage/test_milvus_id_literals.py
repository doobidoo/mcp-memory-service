"""A hash stays a value in every Milvus call, on a REAL Milvus Lite backend.

pymilvus puts ``ids=`` between single quotes without escaping them, so a hash
with a quote in it could add its own conditions to the filter. Only the
embedding is stubbed.

Run: pytest tests/storage/test_milvus_id_literals.py -v
"""

import time
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
import pytest_asyncio

pytest.importorskip("pymilvus")
pytest.importorskip("milvus_lite")

from mcp_memory_service.models.memory import Memory  # noqa: E402
from mcp_memory_service.storage.milvus import MilvusMemoryStorage  # noqa: E402
from mcp_memory_service.storage.milvus_expr import ids_as_filter  # noqa: E402
from mcp_memory_service.storage.milvus_graph import MilvusGraphStorage  # noqa: E402

_DIM = 8
_ODD_IDS = [
    "it's", 'say "hi"', "C:\\temp\\", "both ' and \"", "insight_2027_a", "assoc_a_b",
]


class _StubEncoder:
    def encode(self, texts, convert_to_numpy=True, **kwargs):
        return np.array([np.full(_DIM, 0.5, dtype=np.float32) for _ in texts])


@pytest.fixture(scope="module")
def milvus_uri(tmp_path_factory):
    return str(tmp_path_factory.mktemp("milvus_id_literals") / "milvus.db")


@pytest_asyncio.fixture
async def storage(milvus_uri, monkeypatch):
    async def _stub_init_embedding(self):
        self.embedding_model = _StubEncoder()
        self.embedding_dimension = _DIM

    monkeypatch.setattr(
        MilvusMemoryStorage, "_initialize_embedding_model", _stub_init_embedding
    )
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    instance = MilvusMemoryStorage(
        uri=milvus_uri,
        collection_name=f"mcp_ids_{uuid.uuid4().hex[:12]}",
        embedding_model="stub",
    )
    await instance.initialize()
    yield instance
    await instance.close()


async def _store(storage, content_hash, store=None, created_at=None):
    kwargs = {"store": store} if store else {}
    memory = Memory(
        content=f"text of {content_hash}", content_hash=content_hash,
        created_at=created_at,
    )
    ok, message = await storage.store(memory, skip_semantic_dedup=True, **kwargs)
    assert ok, message


async def _ids(storage):
    return sorted(m.content_hash for m in await storage.get_all_memories(store="all"))


def _widened(content_hash):
    """A hash that, unescaped, makes the filter match every row."""
    return f"{content_hash}'] or id not in ['absent"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [None, "all", "default"])
async def test_a_delete_never_reaches_other_rows(storage, scope):
    for name in ("one", "two", "three"):
        await _store(storage, name)

    ok, _ = await storage.delete(_widened("one"), store=scope)

    assert ok is False
    assert await _ids(storage) == ["one", "three", "two"]


@pytest.mark.asyncio
@pytest.mark.parametrize("own, other", [("a_own", "b_other"), ("b_own", "a_other")])
async def test_a_confined_read_does_not_answer_for_another_store(storage, own, other):
    await _store(storage, own, store="alpha")
    await _store(storage, other, store="beta")
    probe = f"{own}'] or id in ['{other}"

    assert await storage.get_by_hash(probe, store="alpha") is None
    assert await storage.get_by_hash(probe) is None
    assert await storage.get_by_hash(own, store="alpha") is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("content_hash", _ODD_IDS)
async def test_an_unusual_id_is_found_and_deleted_alone(storage, content_hash):
    await _store(storage, content_hash)
    await _store(storage, "neighbour")

    found = await storage.get_by_hash(content_hash)
    assert found is not None and found.content_hash == content_hash
    ok, message = await storage.delete(content_hash)

    assert ok, message
    assert await _ids(storage) == ["neighbour"]


@pytest.mark.asyncio
async def test_the_conflict_check_accepts_a_quote_in_the_hash(storage):
    await _store(storage, "neighbour")
    vector = [0.5] * _DIM

    conflicts = await storage._detect_conflicts('new"hash', "different", vector)

    assert [c["existing_hash"] for c in conflicts] == ["neighbour"]


@pytest.mark.asyncio
async def test_the_stale_listing_returns_the_hash_it_picked(storage):
    now = time.time()
    await _store(storage, "ab", created_at=now - 20 * 86400)
    await _store(storage, 'a"b', created_at=now - 10 * 86400)

    page = await storage.get_all_memories(stale_days=1, limit=2)

    assert [m.content_hash for m in page] == ['a"b', "ab"]


@pytest.mark.asyncio
async def test_the_graph_resolves_the_store_of_exactly_one_memory(storage, milvus_uri):
    await _store(storage, "mine", store="beta")
    graph = MilvusGraphStorage(uri=milvus_uri, collection_name=storage.collection_name)
    await graph.initialize()
    try:
        assert await graph._memory_store("mine") == "beta"
        assert await graph._memory_store(_widened("mine")) == "default"
    finally:
        await graph.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [MilvusMemoryStorage, MilvusGraphStorage])
@pytest.mark.parametrize("method, called", [("get", "query"), ("delete", "delete")])
async def test_no_call_hands_ids_to_pymilvus(backend, method, called):
    """New call sites are covered too: both backends call through this method."""
    instance = backend(uri="unused.db")
    instance.client = MagicMock()

    await instance._call_client(method, collection_name="c", ids=["a'b", 'c"d'])

    getattr(instance.client, called).assert_called_once_with(
        collection_name="c", filter='id in ["a\'b", "c\\"d"]'
    )


def test_ids_next_to_a_filter_are_refused():
    """The filter may confine the call to a store, so it must not get lost."""
    with pytest.raises(ValueError, match="not both"):
        ids_as_filter("delete", {"ids": ["a"], "filter": 'store == "alpha"'})


def test_calls_without_ids_are_left_alone():
    assert ids_as_filter("search", {"limit": 5}) == ("search", {"limit": 5})
    assert ids_as_filter("get", {"ids": []}) == ("get", {"ids": []})
