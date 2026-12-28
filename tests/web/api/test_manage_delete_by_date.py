"""Deleting by date through /api/manage/bulk-delete.

The dashboard's "Delete by Date" always ended in a 501, although every storage
backend can do it.
"""

from datetime import datetime

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.app import app
from mcp_memory_service.web.dependencies import set_storage
from mcp_memory_service.web.oauth.middleware import (
    AuthenticationResult,
    get_current_user,
    require_write_access,
)

DAY = "2026-03-01"
MIDNIGHT = datetime(2026, 3, 1).timestamp()
# content: (created_at, store)
MEMORIES = {
    "an old note about the garden": (MIDNIGHT - 86400, "default"),
    "the last second of February": (MIDNIGHT - 1, "work"),
    "written exactly at midnight": (MIDNIGHT, "default"),
    "a later note about the harbour": (MIDNIGHT + 86400, "default"),
}


@pytest_asyncio.fixture
async def storage(temp_db_path, monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    for content, (created_at, store) in MEMORIES.items():
        memory = Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["note"],
            created_at=created_at,
        )
        ok, message = await storage.store(memory, store=store)
        assert ok, message
    yield storage
    await storage.close()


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


async def _left(storage):
    return {
        content
        for content in MEMORIES
        if await storage.get_by_hash(generate_content_hash(content))
    }


def _count(client, day):
    return client.get("/api/manage/before-date/count", params={"before_date": day})


@pytest.mark.asyncio
async def test_deletes_what_was_counted_and_keeps_the_day_itself(client, storage):
    count = _count(client, DAY).json()["count"]
    assert count == 2

    response = client.post(
        "/api/manage/bulk-delete", json={"before_date": DAY, "confirm_count": count}
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["affected_count"] == 2
    assert await _left(storage) == {
        "written exactly at midnight",
        "a later note about the harbour",
    }
    assert _count(client, DAY).json()["count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm", [{}, {"confirm_count": 1}, {"confirm_count": 0}])
async def test_nothing_is_deleted_without_the_exact_count(client, storage, confirm):
    response = client.post(
        "/api/manage/bulk-delete", json={"before_date": DAY, **confirm}
    )

    assert response.status_code == 400
    assert "Expected 2" in response.json()["detail"]
    assert await _left(storage) == set(MEMORIES)


@pytest.mark.asyncio
async def test_no_match_deletes_nothing(client, storage):
    response = client.post(
        "/api/manage/bulk-delete",
        json={"before_date": "2020-01-01", "confirm_count": 0},
    )

    assert response.status_code == 200
    assert response.json()["affected_count"] == 0
    assert await _left(storage) == set(MEMORIES)


@pytest.mark.asyncio
async def test_incomplete_deletion_is_no_success(client, storage, monkeypatch):
    delete = storage.delete
    stuck = generate_content_hash("the last second of February")

    async def fail_for_one(content_hash, **kwargs):
        if content_hash == stuck:
            return False, "database is locked"
        return await delete(content_hash, **kwargs)

    monkeypatch.setattr(storage, "delete", fail_for_one)
    body = client.post(
        "/api/manage/bulk-delete", json={"before_date": DAY, "confirm_count": 2}
    ).json()

    assert body["success"] is False
    assert body["affected_count"] == 1
    assert body["message"] == f"Deleted only 1 of 2 memories before {DAY}"
    assert "the last second of February" in await _left(storage)


@pytest.mark.asyncio
async def test_failed_count_is_an_error_and_not_zero(client, storage, monkeypatch):
    async def broken(*args, **kwargs):
        raise OSError("disk I/O error")

    monkeypatch.setattr(storage, "_execute_with_retry", broken)

    assert _count(client, DAY).status_code == 500


def test_invalid_date(client):
    assert _count(client, "yesterday").status_code == 400
    response = client.post(
        "/api/manage/bulk-delete",
        json={"before_date": "01.03.2026", "confirm_count": 2},
    )
    assert response.status_code == 400
