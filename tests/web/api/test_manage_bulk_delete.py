"""Filter validation and tag confirm_count semantics for POST /api/manage/bulk-delete (#2494).

Combining filters (e.g. tag + before_date) used to silently drop the extra
filter and delete unintended memories, and tag confirmation undercounted
``embedding_pending = 1`` rows that ``delete_by_tag`` still removes.
"""

from datetime import datetime
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.app import app
from mcp_memory_service.web.dependencies import set_storage
from mcp_memory_service.web.oauth.middleware import (
    AuthenticationResult,
    get_current_user,
    require_write_access,
)

OLD_TS = datetime(2024, 1, 1).timestamp()
NEW_TS = datetime(2026, 12, 1).timestamp()
CUTOFF_DAY = "2025-01-01"


@pytest_asyncio.fixture
async def storage(temp_db_path, monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    store = SqliteVecMemoryStorage(f"{temp_db_path}/bulk_delete.db")
    await store.initialize()
    yield store
    await store.close()


@pytest.fixture
def client(storage):
    set_storage(storage)

    async def writer():
        return AuthenticationResult(
            authenticated=True, client_id="test", scope="read write", auth_method="test"
        )

    app.dependency_overrides[get_current_user] = writer
    app.dependency_overrides[require_write_access] = writer
    yield TestClient(app)
    app.dependency_overrides.clear()


async def _add_memory(
    storage: SqliteVecMemoryStorage,
    content: str,
    tags: list[str],
    *,
    created_at: float | None = None,
    memory_type: str = "note",
) -> str:
    content_hash = generate_content_hash(content)
    memory = Memory(
        content=content,
        content_hash=content_hash,
        tags=tags,
        memory_type=memory_type,
        created_at=created_at,
    )
    ok, msg = await storage.store(memory)
    assert ok, msg
    return content_hash


def _live_hashes(storage: SqliteVecMemoryStorage) -> set[str]:
    rows = storage.conn.execute(
        "SELECT content_hash FROM memories WHERE deleted_at IS NULL"
    ).fetchall()
    return {row[0] for row in rows}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"tag": "project-x", "before_date": CUTOFF_DAY},
        {"tag": "project-x", "before_date": CUTOFF_DAY, "confirm_count": 2},
        {"tag": "project-x", "memory_type": "decision"},
        {"before_date": CUTOFF_DAY, "memory_type": "decision", "confirm_count": 1},
        {"tag": "project-x", "before_date": CUTOFF_DAY, "memory_type": "decision"},
    ],
    ids=[
        "tag-and-before-date",
        "tag-and-before-date-with-confirm",
        "tag-and-memory-type",
        "before-date-and-memory-type",
        "all-three-filters",
    ],
)
async def test_multiple_filters_return_400_without_deleting_anything(
    client, storage, payload
):
    h_old = await _add_memory(
        storage,
        "old project-x note",
        ["project-x"],
        created_at=OLD_TS,
        memory_type="note",
    )
    h_new = await _add_memory(
        storage,
        "new project-x decision",
        ["project-x"],
        created_at=NEW_TS,
        memory_type="decision",
    )
    before = {h_old, h_new}
    assert _live_hashes(storage) == before

    response = client.post("/api/manage/bulk-delete", json=payload)

    assert response.status_code == 400
    assert "only one filter" in response.json()["detail"].lower()
    assert _live_hashes(storage) == before


@pytest.mark.asyncio
async def test_no_filter_returns_400_without_deleting_anything(client, storage):
    h_keep = await _add_memory(storage, "keep me", ["alpha"])

    response = client.post("/api/manage/bulk-delete", json={})

    assert response.status_code == 400
    assert _live_hashes(storage) == {h_keep}


@pytest.mark.asyncio
async def test_tag_confirm_count_includes_embedding_pending_rows(client, storage):
    h_ready = await _add_memory(storage, "ready draft memory", ["draft"])
    h_pending = await _add_memory(storage, "pending draft memory", ["draft"])
    h_other = await _add_memory(storage, "unrelated memory", ["other"])
    h_already_deleted = await _add_memory(storage, "deleted draft memory", ["draft"])
    ok, _ = await storage.delete(h_already_deleted)
    assert ok

    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (h_pending,),
    )
    storage.conn.commit()

    # Confirm the fixture genuinely has 1 search-visible row and 1 pending row.
    assert len(await storage.search_by_tag(["draft"])) == 1
    assert await storage.count_memories_by_tag(["draft"]) == 2

    # confirm_count=1 must fail with 400 and leave both live draft rows intact.
    mismatch = client.post(
        "/api/manage/bulk-delete", json={"tag": "draft", "confirm_count": 1}
    )
    assert mismatch.status_code == 400
    assert "Expected 2, got 1" in mismatch.json()["detail"]
    assert _live_hashes(storage) == {h_ready, h_pending, h_other}

    # confirm_count=2 matches both rows that delete_by_tag removes.
    confirmed = client.post(
        "/api/manage/bulk-delete", json={"tag": "draft", "confirm_count": 2}
    )
    assert confirmed.status_code == 200
    body = confirmed.json()
    assert body["success"] is True
    assert body["affected_count"] == 2
    assert _live_hashes(storage) == {h_other}


@pytest.mark.asyncio
async def test_single_filter_behaviors_preserved(client, storage):
    h_tag = await _add_memory(
        storage, "tagged memory", ["cleanup"], created_at=NEW_TS, memory_type="note"
    )
    h_old = await _add_memory(
        storage, "old memory", ["keep"], created_at=OLD_TS, memory_type="note"
    )
    h_new = await _add_memory(
        storage, "new memory", ["keep"], created_at=NEW_TS, memory_type="decision"
    )

    # Single tag filter without confirm_count keeps working.
    tag_resp = client.post("/api/manage/bulk-delete", json={"tag": "cleanup"})
    assert tag_resp.status_code == 200
    assert tag_resp.json()["affected_count"] == 1
    assert _live_hashes(storage) == {h_old, h_new}

    # Single before_date filter with matching confirm_count keeps working.
    date_resp = client.post(
        "/api/manage/bulk-delete", json={"before_date": CUTOFF_DAY, "confirm_count": 1}
    )
    assert date_resp.status_code == 200
    assert date_resp.json()["affected_count"] == 1
    assert _live_hashes(storage) == {h_new}

    # Single memory_type filter keeps returning 501 without deleting anything.
    type_resp = client.post("/api/manage/bulk-delete", json={"memory_type": "decision"})
    assert type_resp.status_code == 501
    assert _live_hashes(storage) == {h_new}
    assert h_tag not in _live_hashes(storage)


@pytest.mark.asyncio
async def test_hybrid_count_memories_by_tag_delegates_pending_count_to_primary(storage):
    h_ready = await _add_memory(storage, "hybrid ready", ["draft"])
    h_pending = await _add_memory(storage, "hybrid pending", ["draft"])
    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (h_pending,),
    )
    storage.conn.commit()

    hybrid = object.__new__(HybridMemoryStorage)
    hybrid.primary = storage
    hybrid.secondary = MagicMock()

    assert h_ready != h_pending
    assert await hybrid.count_memories_by_tag(["draft"]) == 2
