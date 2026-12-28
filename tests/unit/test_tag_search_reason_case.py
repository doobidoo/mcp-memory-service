"""Tag-search relevance_reason matches stored and queried tags consistently."""

import pytest
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.app import app
from mcp_memory_service.web.dependencies import set_storage
from mcp_memory_service.web.oauth.middleware import (
    AuthenticationResult,
    get_current_user,
    require_read_access,
    require_write_access,
)


async def _mock_user():
    return AuthenticationResult(
        authenticated=True,
        client_id="test_client",
        scope="read write admin",
        auth_method="test",
    )


@pytest.fixture
async def tag_search_client(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", "1")
    storage = SqliteVecMemoryStorage(str(tmp_path / "memory.db"))
    await storage.initialize()
    set_storage(storage)

    app.dependency_overrides[get_current_user] = _mock_user
    app.dependency_overrides[require_read_access] = _mock_user
    app.dependency_overrides[require_write_access] = _mock_user

    client = TestClient(app)

    # Stored through the HTTP write path (normalized to lowercase: ["auth", "backend"])
    create_resp = client.post(
        "/api/memories",
        json={"content": "Use OAuth for API sign-in.", "tags": ["Auth", "Backend"]},
    )
    assert create_resp.status_code == 200
    assert create_resp.json()["success"] is True

    # Stored directly with mixed-case ASCII and non-ASCII tags
    team_content = "Notes from the Paris release review."
    await storage.store(
        Memory(
            content=team_content,
            content_hash=generate_content_hash(team_content),
            tags=["Équipe", "Release"],
        )
    )

    # Stored with sharp-s tag to verify we do not falsely expand ß -> ss
    street_content = "Notes from Berlin office."
    await storage.store(
        Memory(
            content=street_content,
            content_hash=generate_content_hash(street_content),
            tags=["straße", "berlin"],
        )
    )

    try:
        yield client
    finally:
        app.dependency_overrides.clear()
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_reason",
    [
        ({"tags": ["Auth"]}, "Tags match (ANY): auth"),
        ({"tags": [" Auth "]}, "Tags match (ANY): auth"),
        (
            {"tags": [" AUTH ", " BACKEND "], "match_all": True},
            "Tags match (ALL): auth, backend",
        ),
        ({"tags": ["release"]}, "Tags match (ANY): Release"),
        ({"tags": ["ÉQUIPE"]}, "Tags match (ANY): Équipe"),
        ({"tags": ["équipe", "release"]}, "Tags match (ANY): Release"),
        ({"tags": ["STRASSE", "berlin"]}, "Tags match (ANY): berlin"),
        ({"tags": ["auth"]}, "Tags match (ANY): auth"),
    ],
    ids=[
        "upper-query-lower-stored",
        "padded-query-tag",
        "match-all-padded-upper-query",
        "lower-query-mixed-stored",
        "non-ascii-ascii-tail-case",
        "non-ascii-mismatch-with-ascii-match",
        "sharp-s-not-overmatched",
        "exact-case",
    ],
)
async def test_tag_search_reason_reports_case_insensitive_matches(
    tag_search_client, payload, expected_reason
):
    response = tag_search_client.post("/api/search/by-tag", json=payload)

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert results[0]["relevance_reason"] == expected_reason
