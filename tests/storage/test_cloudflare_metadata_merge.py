"""Cloudflare metadata updates keep the fields they do not mention."""

import json
import sqlite3
from unittest.mock import create_autospec

import httpx
import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.cloudflare import CloudflareStorage
from mcp_memory_service.storage.hybrid import BackgroundSyncService, SyncOperation
from mcp_memory_service.storage.remote_http import RemoteHTTPStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

CONTENT = "Memory that gets rated"
HASH = generate_content_hash(CONTENT)


def memory():
    return Memory(
        content=CONTENT,
        content_hash=HASH,
        tags=["original"],
        metadata={"project": "demo", "priority": 3},
    )


@pytest_asyncio.fixture
async def d1(monkeypatch):
    """Real Cloudflare storage; only D1's HTTP boundary is SQLite."""
    storage = CloudflareStorage(
        api_token="test-token",
        account_id="test-account",
        vectorize_index="test-index",
        d1_database_id="test-db",
    )
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row

    async def query_d1(method, url, **kwargs):
        payload = kwargs["json"]
        if payload["sql"].count(";") > 1:
            db.executescript(payload["sql"])
            rows, row_id = [], 0
        else:
            cursor = db.execute(payload["sql"], payload.get("params", []))
            rows = [dict(row) for row in cursor.fetchall()]
            row_id = cursor.lastrowid
        db.commit()
        result = {"results": rows, "meta": {"last_row_id": row_id, "changes": 1}}
        return httpx.Response(200, json={"success": True, "result": [result]})

    monkeypatch.setattr(storage, "_retry_request", query_d1)
    await storage._initialize_d1_schema()
    await storage._store_d1_memory(memory(), "vector", len(CONTENT), None, CONTENT)
    yield storage, db
    await storage.close()
    db.close()


@pytest_asyncio.fixture
async def sync(d1, temp_db_path):
    """The hybrid sync service between a real primary and the Cloudflare storage."""
    primary = SqliteVecMemoryStorage(f"{temp_db_path}/primary.db")
    await primary.initialize()
    ok, message = await primary.store(memory())
    assert ok, message
    yield BackgroundSyncService(primary, d1[0])
    await primary.close()


async def push(sync, updates):
    """Update the primary, then sync the update, as HybridMemoryStorage does."""
    ok, message = await sync.primary.update_memory_metadata(HASH, updates)
    assert ok, message
    await sync._process_single_operation(
        SyncOperation(operation="update", content_hash=HASH, updates=updates)
    )


async def metadata_of(storage):
    return (await storage.get_by_hash(HASH)).metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [True, False])
async def test_partial_update_keeps_other_fields(d1, wrapped):
    """Wrapped and flat fields are both merged, as on sqlite-vec."""
    storage, _ = d1
    fields = {"user_rating": 1, "priority": 4}

    ok, message = await storage.update_memory_metadata(
        HASH, {"metadata": fields} if wrapped else fields
    )

    assert ok, message
    metadata = await metadata_of(storage)
    assert metadata["project"] == "demo"
    assert (metadata["user_rating"], metadata["priority"]) == (1, 4)


@pytest.mark.asyncio
async def test_synced_updates_accumulate(d1, sync):
    """A later partial update keeps the packed quality fields of an earlier one."""
    storage, _ = d1
    await push(sync, {"quality_score": 0.9, "quality_provider": "onnx_deberta"})
    await push(sync, {"metadata": {"relevance_score": 0.7}})
    await push(sync, {"metadata": {"user_rating": 1}})

    metadata = await metadata_of(storage)
    assert metadata["project"] == "demo"
    assert metadata["quality_score"] == 0.9
    assert metadata["quality_provider"] == "onnx_deberta"
    assert metadata["relevance_score"] == 0.7
    assert metadata["user_rating"] == 1


@pytest.mark.asyncio
async def test_sync_does_not_invent_a_score(d1, sync):
    """Fields missing from a packed update stay missing."""
    storage, _ = d1
    await push(sync, {"metadata": {"relevance_score": 0.7}})

    metadata = await metadata_of(storage)
    assert metadata["relevance_score"] == 0.7
    assert "quality_score" not in metadata
    assert "quality_provider" not in metadata


@pytest.mark.asyncio
async def test_direct_update_after_a_packed_one_wins(d1, sync):
    """A client without the hybrid sync writes the same fields unpacked."""
    storage, _ = d1
    await push(sync, {"quality_score": 0.9, "quality_provider": "onnx_deberta"})
    ok, message = await storage.update_memory_metadata(
        HASH, {"metadata": {"quality_score": 0.2}}
    )
    assert ok, message
    metadata = await metadata_of(storage)
    assert metadata["quality_score"] == 0.2
    assert metadata["quality_provider"] == "onnx_deberta"

    await push(sync, {"quality_score": 0.6})
    assert (await metadata_of(storage))["quality_score"] == 0.6


@pytest.mark.asyncio
async def test_merge_keeps_types_and_unusual_keys(d1):
    """Values survive two merges unchanged; NaN, which JSON lacks, becomes null."""
    storage, _ = d1
    fields = {
        'say "hi"': "it's",
        "a.b $c": [1, {"x": None}],
        "flag": True,
        "off": False,
        "ratio": 0.25,
        "big": 1798440000,
        "external_id": 18446744073709551615,
        "fraction": 0.12345678901234567,
        "empty": None,
        "text": "true",
        "nested": {"ü": "ß"},
    }
    for update in (fields, {"later": float("nan")}):
        ok, message = await storage.update_memory_metadata(HASH, {"metadata": update})
        assert ok, message

    expected = {"project": "demo", "priority": 3, **fields, "later": None}
    metadata = await metadata_of(storage)
    assert metadata == expected
    assert metadata["flag"] is True and metadata["off"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [None, "", "[1]", "not json"])
async def test_merge_starts_over_from_unusable_metadata(d1, stored):
    storage, db = d1
    db.execute("UPDATE memories SET metadata_json = ?", (stored,))
    ok, message = await storage.update_memory_metadata(HASH, {"metadata": {"a": 1}})
    assert ok, message
    assert await metadata_of(storage) == {"a": 1}


@pytest.mark.asyncio
async def test_metadata_sqlite_cannot_parse_is_kept(d1):
    """json.dumps() writes NaN, json.loads() reads it, SQLite rejects it (#1464)."""
    storage, db = d1
    stored = json.dumps({"project": "demo", "ratio": float("nan")})
    db.execute("UPDATE memories SET metadata_json = ?", (stored,))

    ok, message = await storage.update_memory_metadata(
        HASH, {"metadata": {"user_rating": 1}, "memory_type": "decision"}
    )

    assert ok, message
    assert await metadata_of(storage) == {
        "project": "demo", "ratio": None, "user_rating": 1
    }
    assert (await storage.get_by_hash(HASH)).memory_type == "decision"


@pytest.mark.asyncio
async def test_repair_leaves_a_deleted_memory_alone(d1):
    storage, db = d1
    db.execute("UPDATE memories SET metadata_json = '{\"s\": NaN}', deleted_at = 1")

    await storage._repair_d1_metadata(HASH)

    row = db.execute("SELECT metadata_json FROM memories").fetchone()
    assert row["metadata_json"] == '{"s": NaN}'


@pytest.mark.asyncio
async def test_complete_memory_replaces_the_stored_fields(d1, sync):
    """A forwarded memory was deleted and recreated: old fields must not survive."""
    await sync._process_single_operation(
        SyncOperation(
            operation="update",
            content_hash=HASH,
            updates={"metadata": {"priority": 5}},
            replace_metadata=True,
        )
    )

    metadata = await metadata_of(d1[0])
    assert metadata["priority"] == 5
    assert "project" not in metadata


@pytest.mark.asyncio
async def test_complete_memory_reaches_an_http_secondary():
    """RemoteHTTPStorage has no replace_metadata argument."""
    secondary = create_autospec(RemoteHTTPStorage, instance=True)
    secondary.requires_metadata_normalization = False
    secondary.update_memory_metadata.return_value = (True, "ok")
    updates = {"metadata": {"priority": 5}}

    await BackgroundSyncService(None, secondary)._process_single_operation(
        SyncOperation(
            operation="update",
            content_hash=HASH,
            updates=updates,
            replace_metadata=True,
        )
    )

    secondary.update_memory_metadata.assert_awaited_once_with(
        HASH, updates, preserve_timestamps=True
    )


@pytest.mark.asyncio
async def test_unknown_memory_is_reported(d1):
    ok, message = await d1[0].update_memory_metadata(
        "0" * 64, {"metadata": {"user_rating": 1}}
    )
    assert (ok, message) == (False, "Memory not found")


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", [lambda f: f, lambda f: {"metadata": f}])
async def test_quality_data_that_packs_below_the_limit_is_sent(d1, sync, wrap):
    scores = [{"score": 0.5, "timestamp": 1700000000 + i} for i in range(400)]
    fields = {"quality_score": 0.8, "ai_scores": scores}
    assert len(json.dumps(fields)) > 9.5 * 1024

    await push(sync, wrap(fields))

    assert sync.sync_stats["operations_failed"] == 0
    assert (await metadata_of(d1[0]))["quality_score"] == 0.8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wrap",
    [lambda f: f, lambda f: {"metadata": f}, lambda f: {"metadata": {"a": 1}, **f}],
)
async def test_metadata_above_the_limit_is_not_sent(d1, sync, wrap):
    await push(sync, wrap({"note": "x" * 10_000}))

    assert sync.sync_stats["operations_failed"] == 1
    assert "note" not in await metadata_of(d1[0])
