"""PUT /api/memories/{hash} with ``if_metadata`` (#2269).

A failed precondition is a conflict (409) that names the current values and
changes nothing; a met one is an ordinary 200.
"""

import os
import tempfile

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.dependencies import set_storage

os.environ["MCP_MEMORY_ALLOW_HASH_EMBEDDINGS"] = "1"


@pytest_asyncio.fixture
async def storage(monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    with tempfile.TemporaryDirectory() as tmpdir:
        s = SqliteVecMemoryStorage(os.path.join(tmpdir, "test.db"))
        await s.initialize()
        yield s
        await s.close()


@pytest.fixture
def client(storage, monkeypatch):
    from mcp_memory_service.web.oauth import middleware

    monkeypatch.setattr(middleware, "API_KEY", None)
    monkeypatch.setattr(middleware, "OAUTH_ENABLED", False)
    monkeypatch.setattr(middleware, "ALLOW_ANONYMOUS_ACCESS", True)

    from mcp_memory_service.web.app import app
    from mcp_memory_service.web.oauth.middleware import (
        AuthenticationResult,
        get_current_user,
        require_read_access,
    )

    set_storage(storage)

    async def user():
        return AuthenticationResult(
            authenticated=True,
            client_id="test-client",
            scope="read write",
            auth_method="test",
        )

    app.dependency_overrides[get_current_user] = user
    app.dependency_overrides[require_read_access] = user
    yield TestClient(app)
    app.dependency_overrides.clear()


async def _job(storage, content="Run the weekly export.", status="pending"):
    m = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=["job"],
        metadata={"job_status": status},
    )
    ok, msg = await storage.store(m, skip_semantic_dedup=True, store="default")
    assert ok, msg
    return m.content_hash


CLAIM = {"metadata": {"job_status": "running", "job_claimed_by": "worker-a"}}


@pytest.mark.asyncio
async def test_claim_applies_once_then_conflicts(client, storage):
    h = await _job(storage)
    body = {**CLAIM, "if_metadata": {"job_status": "pending"}}

    first = client.put(f"/api/memories/{h}", json=body)
    second = client.put(f"/api/memories/{h}", json=body)

    assert first.status_code == 200, first.text
    assert first.json()["success"] is True
    assert first.json()["memory"]["metadata"]["job_claimed_by"] == "worker-a"
    assert second.status_code == 409, second.text
    assert second.json()["detail"] == {
        "applied": False,
        "reason": "precondition_failed",
        "current": {"job_status": "running"},
    }


@pytest.mark.asyncio
async def test_malformed_precondition_is_a_bad_request(client, storage):
    h = await _job(storage)

    response = client.put(
        f"/api/memories/{h}", json={**CLAIM, "if_metadata": {"job_status": ["pending"]}}
    )

    assert response.status_code == 400
    assert "if_metadata" in response.json()["detail"]
    assert (await storage.get_by_hash(h)).metadata["job_status"] == "pending"


@pytest.mark.asyncio
async def test_precondition_with_content_change_is_refused(client, storage):
    h = await _job(storage)

    response = client.put(
        f"/api/memories/{h}",
        json={
            "content": "Run the monthly export.",
            "if_metadata": {"job_status": "pending"},
        },
    )

    assert response.status_code == 400
    assert "content change" in response.json()["detail"]
    assert await storage.get_by_hash(h) is not None


@pytest.mark.asyncio
async def test_precondition_without_updates_is_refused(client, storage):
    h = await _job(storage)

    response = client.put(
        f"/api/memories/{h}", json={"if_metadata": {"job_status": "done"}}
    )

    # Reporting success here would hide that the check never ran.
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_update_without_precondition_is_unchanged(client, storage):
    h = await _job(storage)

    response = client.put(f"/api/memories/{h}", json={"metadata": {"note": "x"}})

    assert response.status_code == 200
    assert response.json()["memory"]["metadata"]["note"] == "x"
