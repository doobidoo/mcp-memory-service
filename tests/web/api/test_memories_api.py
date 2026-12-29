# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Tests for Memory CRUD API endpoints.

Tests the store_memory endpoint for:
- X-Agent-ID header auto-tagging (agent:<id> appended to tags)
"""

import math

import pytest
import pytest_asyncio
import tempfile
import os
from unittest.mock import AsyncMock
from fastapi.testclient import TestClient

from tests.unit.dedup_fixtures import XERJ_UPDATE_PAIRS

from mcp_memory_service.web.dependencies import set_storage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_memories.db")
        yield db_path


@pytest_asyncio.fixture
async def initialized_storage(temp_db, monkeypatch):
    """Create and initialize a real SQLite storage backend."""
    monkeypatch.setenv('MCP_SEMANTIC_DEDUP_ENABLED', 'false')

    storage = SqliteVecMemoryStorage(temp_db)
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.fixture
def test_app(initialized_storage, monkeypatch):
    """Create a FastAPI test application with initialized storage."""
    # Auth is bypassed via `app.dependency_overrides` below — we deliberately
    # do NOT `importlib.reload` the middleware module here. Reloading rebinds
    # the dependency functions to fresh objects while the FastAPI route graph
    # still holds the *original* references captured at app-import time;
    # subsequent tests (e.g. `test_harvest_api::test_harvest_requires_auth`)
    # then register overrides keyed by the post-reload objects, miss the
    # route-captured originals, and fall through to the live middleware,
    # which under the CI-wide `MCP_ALLOW_ANONYMOUS_ACCESS=true` silently
    # returns 200 instead of 401. See PR #844 / issue #843 follow-up.
    monkeypatch.setenv('MCP_API_KEY', '')
    monkeypatch.setenv('MCP_OAUTH_ENABLED', 'false')
    monkeypatch.setenv('MCP_ALLOW_ANONYMOUS_ACCESS', 'true')
    monkeypatch.setenv('INCLUDE_HOSTNAME', 'false')

    from mcp_memory_service.web.app import app
    from mcp_memory_service.web.oauth.middleware import (
        get_current_user, require_write_access, require_read_access,
        AuthenticationResult
    )

    set_storage(initialized_storage)

    async def mock_get_current_user():
        return AuthenticationResult(
            authenticated=True,
            client_id="test_client",
            scope="read write admin",
            auth_method="test"
        )

    app.dependency_overrides[get_current_user] = mock_get_current_user
    app.dependency_overrides[require_write_access] = mock_get_current_user
    app.dependency_overrides[require_read_access] = mock_get_current_user

    client = TestClient(app)
    yield client

    app.dependency_overrides.clear()


@pytest.mark.integration
def test_store_memory_with_agent_id_header_appends_agent_tag(test_app):
    """X-Agent-ID header auto-appends agent:<id> tag to stored memory."""
    response = test_app.post(
        "/api/memories",
        json={
            "content": "Researcher found that the API rate limit is 100 req/min",
            "tags": ["api", "rate-limit"],
        },
        headers={"X-Agent-ID": "researcher"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

    stored_tags = data["memory"]["tags"]
    assert "agent:researcher" in stored_tags
    assert "api" in stored_tags
    assert "rate-limit" in stored_tags


@pytest.mark.integration
def test_store_memory_coercion_warning_names_the_runtime_command(test_app):
    """#2127: an unknown memory_type is coerced; the warning says how to register it now."""
    response = test_app.post(
        "/api/memories",
        json={"content": "A lesson about retries and backoff", "memory_type": "bogus_type_2127"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["memory"]["memory_type"] == "observation"
    assert "requested memory_type 'bogus_type_2127'" in data["message"]
    assert "memory ontology add bogus_type_2127" in data["message"]
    assert "MCP_CUSTOM_MEMORY_TYPES" in data["message"]


@pytest.mark.integration
def test_store_memory_without_agent_id_header_no_agent_tag(test_app):
    """Without X-Agent-ID header, no agent: tag is added."""
    response = test_app.post(
        "/api/memories",
        json={
            "content": "Regular memory without agent context",
            "tags": ["general"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

    stored_tags = data["memory"]["tags"]
    assert not any(tag.startswith("agent:") for tag in stored_tags)


@pytest.mark.integration
def test_store_memory_agent_id_not_duplicated_if_already_in_tags(test_app):
    """X-Agent-ID header does not duplicate an agent: tag already in tags."""
    response = test_app.post(
        "/api/memories",
        json={
            "content": "Memory with pre-existing agent tag",
            "tags": ["agent:researcher", "other"],
        },
        headers={"X-Agent-ID": "researcher"},
    )

    assert response.status_code == 200
    data = response.json()
    stored_tags = data["memory"]["tags"]
    assert stored_tags.count("agent:researcher") == 1


@pytest.mark.integration
def test_list_memories_tag_match_any_returns_union(test_app):
    """tag_match=any should return memories with ANY of the specified tags (OR logic)."""
    # Store memory with tag "python"
    test_app.post("/api/memories", json={
        "content": "Python is great for scripting",
        "tags": ["python", "scripting"]
    })
    # Store memory with tag "reference"
    test_app.post("/api/memories", json={
        "content": "Reference guide for Docker commands",
        "tags": ["reference", "docker"]
    })
    # Store memory with neither tag
    test_app.post("/api/memories", json={
        "content": "Unrelated memory about lunch",
        "tags": ["personal"]
    })

    # Query with tag_match=any for "python" — should find the first
    response = test_app.get("/api/memories", params={"tag": "python", "tag_match": "any"})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    # All returned memories should have "python" tag
    for mem in data["memories"]:
        assert "python" in mem["tags"]


@pytest.mark.integration
def test_list_memories_tag_match_all_returns_intersection(test_app):
    """tag_match=all should return only memories with ALL specified tags (AND logic)."""
    # Store memory with both tags
    test_app.post("/api/memories", json={
        "content": "Python reference for async patterns",
        "tags": ["python", "reference"]
    })
    # Store memory with only "python"
    test_app.post("/api/memories", json={
        "content": "Python basics tutorial",
        "tags": ["python", "tutorial"]
    })

    # Query with tag_match=all for "python,reference" — should find only the first
    response = test_app.get("/api/memories", params={"tag": "python,reference", "tag_match": "all"})
    assert response.status_code == 200
    data = response.json()
    # Only memories with BOTH tags should be returned
    for mem in data["memories"]:
        assert "python" in mem["tags"]
        assert "reference" in mem["tags"]


@pytest.mark.integration
@pytest.mark.parametrize("bad_value", ["ALL", "and", ""])
def test_list_memories_rejects_unknown_tag_match(test_app, bad_value):
    """An unknown tag_match must be a 422, not a silent fall-back to OR matching.

    The storage layer treats anything other than "all" as "any", so
    ``tag_match=ALL`` used to return the union of the tags instead of the
    intersection.
    """
    test_app.post("/api/memories", json={
        "content": "Has both delta and epsilon tags",
        "tags": ["delta", "epsilon"]
    })
    test_app.post("/api/memories", json={
        "content": "Has only delta tag",
        "tags": ["delta", "zeta"]
    })

    response = test_app.get(
        "/api/memories", params={"tag": "delta,epsilon", "tag_match": bad_value}
    )

    assert response.status_code == 422


@pytest.mark.integration
def test_list_memories_tag_match_any_vs_all_different_results(test_app):
    """ANY and ALL modes should produce different result sets for the same tags."""
    # Store memory with both tags
    test_app.post("/api/memories", json={
        "content": "Has both alpha and beta tags",
        "tags": ["alpha", "beta"]
    })
    # Store memory with only alpha
    test_app.post("/api/memories", json={
        "content": "Has only alpha tag",
        "tags": ["alpha", "gamma"]
    })

    # ANY should return both (either alpha OR beta)
    resp_any = test_app.get("/api/memories", params={"tag": "alpha,beta", "tag_match": "any"})
    # ALL should return only the first (both alpha AND beta)
    resp_all = test_app.get("/api/memories", params={"tag": "alpha,beta", "tag_match": "all"})

    assert resp_any.status_code == 200
    assert resp_all.status_code == 200

    any_total = resp_any.json()["total"]
    all_total = resp_all.json()["total"]

    # ANY should return more results than ALL
    assert any_total > all_total
    assert all_total >= 1


@pytest.mark.integration
def test_http_store_scope_memory_search_tags_and_analytics(test_app):
    home = "Home store alpha memory about the garden"
    work = "Work store beta memory about the roadmap"
    for content, store, tag in ((home, "home", "home-only"), (work, "work", "work-only")):
        response = test_app.post(
            "/api/memories",
            json={"content": content, "tags": [tag], "store": store},
        )
        assert response.status_code == 200, response.text
        assert response.json()["success"] is True, response.text

    listed = test_app.get("/api/memories", params={"store": "home"}).json()
    assert listed["total"] == 1
    assert [memory["content"] for memory in listed["memories"]] == [home]
    assert test_app.get("/api/memories").json()["total"] == 0

    searched = test_app.post(
        "/api/search",
        json={"query": home, "n_results": 10, "store": "home"},
    )
    assert searched.status_code == 200, searched.text
    assert {result["memory"]["content"] for result in searched.json()["results"]} == {home}
    assert test_app.post("/api/search", json={"query": home}).json()["results"] == []

    tags = test_app.get("/api/tags", params={"store": "home"}).json()["tags"]
    assert tags == [{"tag": "home-only", "count": 1}]
    assert test_app.get("/api/tags").json()["tags"] == []

    home_types = test_app.get("/api/analytics/memory-types", params={"store": "home"}).json()
    assert home_types["total_memories"] == 1
    assert test_app.get("/api/analytics/memory-types").json()["total_memories"] == 0
    all_types = test_app.get("/api/analytics/memory-types", params={"store": "all"}).json()
    assert all_types["total_memories"] == 2

    stats = test_app.get("/api/analytics/storage-stats", params={"store": "home"}).json()
    previews = [item["preview"] for item in stats["largest_memories"]]
    assert previews and all("Home store" in preview for preview in previews)
    all_stats = test_app.get("/api/analytics/storage-stats", params={"store": "all"}).json()
    all_previews = [item["preview"] for item in all_stats["largest_memories"]]
    assert any("Home store" in preview for preview in all_previews)
    assert any("Work store" in preview for preview in all_previews)


@pytest.mark.integration
def test_hash_crud_respects_store_scope(test_app):
    """Hash-level CRUD must not cross store boundaries (#1106).

    Before the fix a client scoped to the default store could read, update or
    delete a memory that lived in another partition just by knowing its hash.
    """
    response = test_app.post(
        "/api/memories",
        json={"content": "Work store roadmap entry", "store": "work"},
    )
    assert response.status_code == 200, response.text
    content_hash = response.json()["memory"]["content_hash"]

    # The default scope must treat it as missing.
    assert test_app.get(f"/api/memories/{content_hash}").status_code == 404
    assert (
        test_app.put(f"/api/memories/{content_hash}", json={"tags": ["hijacked"]}).status_code
        == 404
    )
    assert test_app.delete(f"/api/memories/{content_hash}").status_code == 404

    # `all` is the explicit federated read scope.
    assert (
        test_app.get(f"/api/memories/{content_hash}", params={"store": "all"}).status_code == 200
    )

    # The owning scope still reads and deletes it.
    own = test_app.get(f"/api/memories/{content_hash}", params={"store": "work"})
    assert own.status_code == 200
    assert own.json()["content"] == "Work store roadmap entry"

    assert (
        test_app.delete(f"/api/memories/{content_hash}", params={"store": "work"}).status_code
        == 200
    )
    assert (
        test_app.get(f"/api/memories/{content_hash}", params={"store": "work"}).status_code == 404
    )


@pytest.mark.integration
def test_store_all_write_is_rejected_with_400(test_app):
    """`store='all'` is read-only: the API must answer 400, not 500 (#1106)."""
    response = test_app.post(
        "/api/memories",
        json={"content": "must not be stored", "store": "all"},
    )
    assert response.status_code == 400, response.text
    assert "read scopes" in response.json()["detail"]

    session = test_app.post(
        "/api/sessions",
        json={"turns": [{"role": "user", "content": "hi"}], "store": "all"},
    )
    assert session.status_code == 400, session.text


@pytest.mark.integration
def test_hash_write_rejects_store_all(test_app):
    """`store='all'` is a read scope, including for hash-level writes (#1106)."""
    update_target = test_app.post(
        "/api/memories", json={"content": "All-scope update target", "store": "home"}
    )
    delete_target = test_app.post(
        "/api/memories", json={"content": "All-scope delete target", "store": "work"}
    )
    assert update_target.status_code == 200, update_target.text
    assert delete_target.status_code == 200, delete_target.text

    update_hash = update_target.json()["memory"]["content_hash"]
    delete_hash = delete_target.json()["memory"]["content_hash"]

    updated = test_app.put(
        f"/api/memories/{update_hash}",
        params={"store": "all"},
        json={"tags": ["must-not-be-written"]},
    )
    deleted = test_app.delete(
        f"/api/memories/{delete_hash}", params={"store": "all"}
    )

    assert updated.status_code == 400, updated.text
    assert deleted.status_code == 400, deleted.text
    assert test_app.get(
        f"/api/memories/{update_hash}", params={"store": "home"}
    ).status_code == 200
    assert test_app.get(
        f"/api/memories/{delete_hash}", params={"store": "work"}
    ).status_code == 200


@pytest.mark.integration
def test_memory_type_distribution_excludes_soft_deleted(test_app):
    """Soft-deleted tombstones must not inflate the type breakdown (#1106)."""
    for content in ("Keep me in home", "Delete me from home"):
        stored = test_app.post(
            "/api/memories", json={"content": content, "store": "home"}
        )
        assert stored.status_code == 200, stored.text

    before = test_app.get("/api/analytics/memory-types", params={"store": "home"}).json()
    assert before["total_memories"] == 2

    memories = test_app.get("/api/memories", params={"store": "home"}).json()["memories"]
    target = next(m for m in memories if m["content"].startswith("Delete me"))
    deleted = test_app.delete(
        f"/api/memories/{target['content_hash']}", params={"store": "home"}
    )
    assert deleted.status_code == 200, deleted.text

    after = test_app.get("/api/analytics/memory-types", params={"store": "home"}).json()
    assert after["total_memories"] == 1


@pytest.mark.integration
def test_time_search_applies_store_scope(test_app):
    """Time-only search stays inside the requested partition (#1106)."""
    for content, store in (("Home timeline entry", "home"), ("Work timeline entry", "work")):
        stored = test_app.post("/api/memories", json={"content": content, "store": store})
        assert stored.status_code == 200, stored.text

    # "today" is a window that contains the rows just created; "last week" is
    # the previous calendar week and would legitimately return nothing.
    response = test_app.post(
        "/api/search/by-time",
        json={"query": "today", "n_results": 10, "store": "home"},
    )
    assert response.status_code == 200, response.text
    contents = {result["memory"]["content"] for result in response.json()["results"]}
    assert contents == {"Home timeline entry"}


@pytest.mark.integration
def test_overview_scoped_metrics_count_beyond_sample(test_app):
    """Overview counts must not be capped by an internal sample size (#1106)."""
    for index in range(5):
        stored = test_app.post(
            "/api/memories",
            json={
                "content": f"Scoped overview memory {index}",
                "store": "home",
                "tags": ["ov-scope"],
            },
        )
        assert stored.status_code == 200, stored.text
    stored = test_app.post(
        "/api/memories", json={"content": "Other store memory", "store": "work"}
    )
    assert stored.status_code == 200, stored.text

    overview = test_app.get("/api/analytics/overview", params={"store": "home"}).json()
    assert overview["total_memories"] == 5
    assert overview["memories_this_week"] == 5
    assert overview["memories_this_month"] == 5
    assert overview["unique_tags"] == 1


@pytest.mark.integration
def test_semantic_time_search_does_not_leak_out_of_window(test_app):
    """A semantic by-time search must not return memories outside the window.

    The route goes through `recall()`, the one storage method whose contract is
    "time-windowed retrieval, semantically ranked when a query is given". Using
    `retrieve()` instead let out-of-window neighbours fill the candidate pool and
    either hid in-window matches or leaked results from outside the range (#1106).
    """
    stored = test_app.post(
        "/api/memories",
        json={"content": "Window probe about rivers", "store": "home"},
    )
    assert stored.status_code == 200, stored.text

    # "yesterday" excludes the row just written.
    outside = test_app.post(
        "/api/search/by-time",
        json={
            "query": "yesterday",
            "semantic_query": "rivers",
            "n_results": 10,
            "store": "home",
        },
    )
    assert outside.status_code == 200, outside.text
    assert outside.json()["results"] == []

    # "today" includes it.
    inside = test_app.post(
        "/api/search/by-time",
        json={
            "query": "today",
            "semantic_query": "rivers",
            "n_results": 10,
            "store": "home",
        },
    )
    assert inside.status_code == 200, inside.text
    contents = {result["memory"]["content"] for result in inside.json()["results"]}
    assert contents == {"Window probe about rivers"}


@pytest.mark.integration
def test_time_search_reads_last_weekday(test_app):
    """`/memory-recall` documents "last Tuesday"; the route answered 400."""
    stored = test_app.post("/api/memories", json={"content": "Weekday probe"})
    assert stored.status_code == 200, stored.text

    for query, expected in (
        ("last Tuesday", []),  # before today, so without the row just written
        ("from last Tuesday to today", ["Weekday probe"]),
    ):
        response = test_app.post("/api/search/by-time", json={"query": query})
        assert response.status_code == 200, response.text
        contents = [r["memory"]["content"] for r in response.json()["results"]]
        assert contents == expected


@pytest.mark.integration
def test_by_time_search_selects_candidates_with_the_window(test_app, initialized_storage, monkeypatch):
    """The time window must reach storage *during* candidate selection (#1106).

    An earlier revision pushed the window into `retrieve()`, which Milvus accepts
    but never reads: the search then post-filtered a windowless top-N, so
    out-of-window neighbours could fill the pool and the window came back empty.
    The route now selects through `recall()`, which every backend applies the
    window in. This test fails if that regresses to retrieve()+post-filter.
    """
    calls = {"recall": [], "retrieve": []}
    real_recall = initialized_storage.recall

    async def spy_recall(**kwargs):
        calls["recall"].append(kwargs)
        return await real_recall(**kwargs)

    async def spy_retrieve(**kwargs):
        calls["retrieve"].append(kwargs)
        return []

    monkeypatch.setattr(initialized_storage, "recall", spy_recall)
    monkeypatch.setattr(initialized_storage, "retrieve", spy_retrieve)

    stored = test_app.post(
        "/api/memories",
        json={"content": "Candidate selection probe", "store": "home"},
    )
    assert stored.status_code == 200, stored.text

    response = test_app.post(
        "/api/search/by-time",
        json={
            "query": "today",
            "semantic_query": "candidate selection",
            "n_results": 5,
            "store": "home",
        },
    )
    assert response.status_code == 200, response.text

    assert calls["recall"], "by-time search must select candidates through recall()"
    kwargs = calls["recall"][0]
    assert kwargs["start_timestamp"] is not None
    assert kwargs["end_timestamp"] is not None
    assert kwargs["store"] == "home"
    assert calls["retrieve"] == [], (
        "the window must be applied while selecting candidates, not after a "
        "windowless retrieve()"
    )


def test_store_memory_refuses_deleted_content_with_409_until_restore_deleted(test_app, monkeypatch):
    """#1560: POST /api/memories re-sending content this server deleted answers 409 — naming
    the delete's event_id, HLC and date — instead of silently reviving it. With
    restore_deleted=true the memory comes back as a deliberate re-create."""
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    body = {"content": "REST re-create of deleted content (#1560)", "tags": ["t1560"]}

    first = test_app.post("/api/memories", json=body)
    assert first.status_code == 200, first.text
    assert first.json()["success"] is True
    content_hash = first.json()["content_hash"]

    deleted = test_app.delete(f"/api/memories/{content_hash}")
    assert deleted.status_code == 200, deleted.text

    again = test_app.post("/api/memories", json=body)
    assert again.status_code == 409, again.text
    detail = again.json()["detail"]
    assert detail["event_id"], "the 409 must name the delete it would have overridden"
    assert len(detail["hlc"]) == 3
    assert detail["deleted_at"].endswith("Z")
    assert "restore_deleted=true" in detail["message"]
    # Still gone: the tombstone was not purged.
    assert test_app.get(f"/api/memories/{content_hash}").status_code == 404

    restored = test_app.post("/api/memories", json={**body, "restore_deleted": True})
    assert restored.status_code == 200, restored.text
    assert restored.json()["success"] is True
    assert test_app.get(f"/api/memories/{content_hash}").status_code == 200


@pytest.mark.integration
@pytest.mark.parametrize("content", ["", "   ", "\n\t "])
def test_store_memory_rejects_blank_content(test_app, content):
    """Blank content must be rejected before it can become a zero-vector memory (#1791)."""
    response = test_app.post("/api/memories", json={"content": content})

    assert response.status_code == 422, response.text
    assert "content" in str(response.json()["detail"])


def _install_cosine_embeddings(storage, contents):
    """Map each content string to a vector at the given cosine from the first."""
    dimension = storage.embedding_dimension
    axis = [0.0] * dimension
    axis[0] = 1.0
    storage._cosine_vectors = {contents[0][0]: axis}

    def _at(cosine: float) -> list[float]:
        sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
        vector = [0.0] * dimension
        vector[0] = cosine
        if dimension > 1:
            vector[1] = sine
        return vector

    for content, cosine in contents[1:]:
        storage._cosine_vectors[content] = _at(cosine)

    def _embed(content: str) -> list[float]:
        return storage._cosine_vectors[content]

    storage._generate_embedding = _embed


@pytest.mark.integration
@pytest.mark.parametrize("mode,expected_success,expected_outcome", [
    ("reject", False, "deduplicated"),
    ("supersede", True, "superseded"),
])
def test_store_memory_reports_semantic_dedup_outcome(
    test_app, initialized_storage, mode, expected_success, expected_outcome
):
    """REST store responses name a dedup rejection or a supersede (#1938)."""
    old, new, cosine = XERJ_UPDATE_PAIRS[0]
    initialized_storage.semantic_dedup_enabled = True
    initialized_storage.semantic_dedup_mode = mode
    initialized_storage.semantic_dedup_threshold = 0.85
    initialized_storage.semantic_dedup_near_identical_threshold = 0.97
    _install_cosine_embeddings(
        initialized_storage, [(old, None), (new, cosine)]
    )

    first = test_app.post("/api/memories", json={"content": old})
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert first_body["success"] is True
    assert first_body["dedup_outcome"] is None

    second = test_app.post("/api/memories", json={"content": new})
    assert second.status_code == 200, second.text
    body = second.json()
    assert body["success"] is expected_success
    assert body["dedup_outcome"] == expected_outcome
    assert body["matched_hash"] == first_body["content_hash"]
    if expected_outcome == "superseded":
        assert body["content_hash"]
        assert f"superseded {first_body['content_hash']}" in body["message"]
    else:
        assert body["content_hash"] is None
        assert "semantically similar" in body["message"]


@pytest.mark.integration
def test_update_memory_content_uses_versioned_update_with_dedup_enabled(
    test_app, initialized_storage, monkeypatch
):
    """An edit must not be rejected as a semantic duplicate of its original."""
    old, new, cosine = XERJ_UPDATE_PAIRS[0]
    initialized_storage.semantic_dedup_enabled = True
    initialized_storage.semantic_dedup_mode = "reject"
    initialized_storage.semantic_dedup_threshold = 0.85
    initialized_storage.semantic_dedup_near_identical_threshold = 0.97
    _install_cosine_embeddings(initialized_storage, [(old, None), (new, cosine)])

    first = test_app.post("/api/memories", json={"content": old, "tags": ["original"]})
    assert first.status_code == 200, first.text
    old_hash = first.json()["content_hash"]
    broadcast = AsyncMock()
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.sse_manager.broadcast_event", broadcast
    )

    response = test_app.put(
        f"/api/memories/{old_hash}",
        json={"content": new, "tags": ["edited"], "memory_type": "not-a-real-type"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["content_hash"] != old_hash
    assert body["memory"]["content"] == new
    assert body["memory"]["tags"] == ["edited"]
    assert body["memory"]["memory_type"] == "observation"
    listed = test_app.get("/api/memories").json()["memories"]
    assert [memory["content"] for memory in listed] == [new]
    events = [call.args[0] for call in broadcast.await_args_list]
    assert [event.event_type for event in events] == ["memory_deleted", "memory_stored"]
    assert events[0].data["content_hash"] == old_hash
    assert events[1].data["content_hash"] == body["content_hash"]
    assert events[1].data["memory_type"] == "observation"
    assert all(event.store == "default" for event in events)


@pytest.mark.integration
@pytest.mark.parametrize("versioned", [True, False])
def test_update_memory_content_restores_earlier_text(
    test_app, initialized_storage, monkeypatch, versioned
):
    """Both update paths allow A→B→A and emit replacement events each time."""
    if not versioned:
        from mcp_memory_service.storage.mixins.metadata import MetadataMixin

        monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    original = "Dashboard historical original text"
    edited = "Dashboard historical edited text"
    stored = test_app.post("/api/memories", json={"content": original})
    original_hash = stored.json()["content_hash"]
    broadcast = AsyncMock()
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.sse_manager.broadcast_event", broadcast
    )

    changed = test_app.put(
        f"/api/memories/{original_hash}", json={"content": edited}
    )
    assert changed.status_code == 200, changed.text
    assert changed.json()["success"] is True
    edited_hash = changed.json()["content_hash"]

    restored = test_app.put(
        f"/api/memories/{edited_hash}",
        json={
            "content": original,
            "tags": ["restored"],
            "memory_type": "decision",
            "metadata": {"source": "restore-test"},
        },
    )

    assert restored.status_code == 200, restored.text
    assert restored.json()["success"] is True
    restored_hash = restored.json()["content_hash"]
    if versioned:
        assert restored_hash != original_hash
    else:
        assert restored_hash == original_hash
    assert restored.json()["memory"]["content"] == original
    assert restored.json()["memory"]["tags"] == ["restored"]
    assert restored.json()["memory"]["memory_type"] == "decision"
    assert restored.json()["memory"]["metadata"]["source"] == "restore-test"
    previous_status = 200 if versioned else 404
    assert test_app.get(f"/api/memories/{edited_hash}").status_code == previous_status
    assert test_app.get(f"/api/memories/{restored_hash}").status_code == 200
    listed = test_app.get("/api/memories").json()["memories"]
    assert [memory["content"] for memory in listed] == [original]
    events = [call.args[0] for call in broadcast.await_args_list]
    assert [event.event_type for event in events] == [
        "memory_deleted",
        "memory_stored",
        "memory_deleted",
        "memory_stored",
    ]
    assert [event.data["content_hash"] for event in events] == [
        original_hash,
        edited_hash,
        edited_hash,
        restored_hash,
    ]


@pytest.mark.integration
@pytest.mark.parametrize("versioned", [True, False])
def test_update_memory_content_saves_same_hash_text_changes(
    test_app, initialized_storage, monkeypatch, versioned
):
    """Capitalization changes are saved on versioned and fallback backends."""
    if not versioned:
        from mcp_memory_service.storage.mixins.metadata import MetadataMixin

        monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post("/api/memories", json={"content": "hello"})
    old_hash = stored.json()["content_hash"]

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": "Hello"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["content_hash"] != old_hash
    assert body["memory"]["content"] == "Hello"
    previous_status = 200 if versioned else 404
    assert test_app.get(f"/api/memories/{old_hash}").status_code == previous_status
    assert test_app.get(f"/api/memories/{body['content_hash']}").status_code == 200
    listed = test_app.get("/api/memories").json()["memories"]
    assert [memory["content"] for memory in listed] == ["Hello"]


@pytest.mark.integration
def test_update_memory_content_falls_back_without_versioned_update_support(
    test_app, initialized_storage, monkeypatch
):
    """Backends without versioned updates still replace near-duplicate content."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    old, new, cosine = XERJ_UPDATE_PAIRS[0]
    initialized_storage.semantic_dedup_enabled = True
    initialized_storage.semantic_dedup_mode = "reject"
    initialized_storage.semantic_dedup_threshold = 0.85
    initialized_storage.semantic_dedup_near_identical_threshold = 0.97
    _install_cosine_embeddings(initialized_storage, [(old, None), (new, cosine)])

    stored = test_app.post(
        "/api/memories",
        json={
            "content": old,
            "tags": ["original"],
            "memory_type": "decision",
            "metadata": {"source": "dashboard"},
        },
    )
    assert stored.status_code == 200, stored.text
    old_hash = stored.json()["content_hash"]
    broadcast = AsyncMock()
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.sse_manager.broadcast_event", broadcast
    )

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": new})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["content_hash"] != old_hash
    assert body["memory"]["content"] == new
    assert body["memory"]["tags"] == ["original"]
    assert body["memory"]["memory_type"] == "decision"
    assert body["memory"]["metadata"]["source"] == "dashboard"
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 404
    assert test_app.get(f"/api/memories/{body['content_hash']}").status_code == 200
    listed = test_app.get("/api/memories").json()["memories"]
    assert [memory["content"] for memory in listed] == [new]
    events = [call.args[0] for call in broadcast.await_args_list]
    assert [event.event_type for event in events] == ["memory_deleted", "memory_stored"]
    assert events[0].data["content_hash"] == old_hash
    assert events[1].data["content_hash"] == body["content_hash"]


@pytest.mark.integration
def test_update_memory_content_retries_after_original_delete_fails(
    test_app, initialized_storage, monkeypatch
):
    """A stored replacement does not block the next update attempt."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post("/api/memories", json={"content": "Original content"})
    old_hash = stored.json()["content_hash"]
    original_delete = initialized_storage.delete
    delete_failed = False

    async def fail_original_delete_once(content_hash, store=None):
        nonlocal delete_failed
        if content_hash == old_hash and not delete_failed:
            delete_failed = True
            return False, "Temporary delete failure"
        return await original_delete(content_hash, store=store)

    monkeypatch.setattr(initialized_storage, "delete", fail_original_delete_once)

    first = test_app.put(f"/api/memories/{old_hash}", json={"content": "Edited content"})

    assert first.status_code == 200, first.text
    assert first.json()["success"] is False
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 200
    memories = test_app.get("/api/memories").json()["memories"]
    replacement_hash = next(
        memory["content_hash"] for memory in memories if memory["content"] == "Edited content"
    )

    second = test_app.put(f"/api/memories/{old_hash}", json={"content": "Edited content"})

    assert second.status_code == 200, second.text
    assert second.json()["success"] is True
    assert second.json()["content_hash"] == replacement_hash
    assert second.json()["memory"]["content"] == "Edited content"
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 404
    memories = test_app.get("/api/memories").json()["memories"]
    assert [memory["content"] for memory in memories] == ["Edited content"]


@pytest.mark.integration
def test_update_memory_split_retries_after_original_delete_fails(
    test_app, initialized_storage, monkeypatch
):
    """A retry reuses stored chunks and retries only the original deletion."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post("/api/memories", json={"content": "short original"})
    old_hash = stored.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 80)
    )
    original_delete = initialized_storage.delete
    delete_failed = False

    async def fail_original_delete_once(content_hash, store=None):
        nonlocal delete_failed
        if content_hash == old_hash and not delete_failed:
            delete_failed = True
            return False, "Temporary delete failure"
        return await original_delete(content_hash, store=store)

    monkeypatch.setattr(initialized_storage, "delete", fail_original_delete_once)
    long_text = " ".join(f"word{index}" for index in range(30))

    first = test_app.put(f"/api/memories/{old_hash}", json={"content": long_text})

    assert first.status_code == 200, first.text
    assert first.json()["success"] is False
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 200
    first_chunks = test_app.get("/api/memories").json()["memories"]
    first_hashes = {memory["content_hash"] for memory in first_chunks}

    second = test_app.put(f"/api/memories/{old_hash}", json={"content": long_text})

    assert second.status_code == 200, second.text
    assert second.json()["success"] is True
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 404
    memories = test_app.get("/api/memories").json()["memories"]
    assert len(memories) > 1
    assert {memory["content_hash"] for memory in memories} == first_hashes - {old_hash}
    joined = " ".join(
        memory["content"]
        for memory in sorted(memories, key=lambda memory: memory["metadata"]["chunk_index"])
    )
    assert "word0" in joined and "word29" in joined


@pytest.mark.integration
def test_update_memory_content_supports_an_unscoped_backend(
    test_app, initialized_storage, monkeypatch
):
    """Backends without store partitions must not receive a forced default scope."""
    monkeypatch.setattr(initialized_storage, "get_by_hash_is_store_scoped", False)
    stored = test_app.post("/api/memories", json={"content": "Original content"})
    old_hash = stored.json()["content_hash"]

    response = test_app.put(
        f"/api/memories/{old_hash}", json={"content": "Edited content"}
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert response.json()["memory"]["content"] == "Edited content"


@pytest.mark.integration
def test_update_memory_content_splits_oversized_text_without_versioned_support(
    test_app, initialized_storage, monkeypatch
):
    """Oversized fallback edits are split the way store_memory() splits."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post("/api/memories", json={"content": "short original"})
    old_hash = stored.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length",
        property(lambda self: 80),
    )
    long_text = " ".join(f"word{index}" for index in range(30))
    broadcast = AsyncMock()
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.sse_manager.broadcast_event", broadcast
    )

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": long_text})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["content_hash"] != old_hash
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 404

    listed = test_app.get("/api/memories").json()["memories"]
    assert len(listed) > 1
    assert all(len(memory["content"]) <= 80 for memory in listed)
    joined = " ".join(memory["content"] for memory in sorted(
        listed, key=lambda memory: memory["metadata"]["chunk_index"]
    ))
    for word in ("word0", "word29"):
        assert word in joined
    for memory in listed:
        chunk_metadata = memory["metadata"]
        assert chunk_metadata["total_chunks"] == len(listed)
        assert chunk_metadata["original_hash"]
        assert chunk_metadata["chunk_index"] < len(listed)

    events = [call.args[0] for call in broadcast.await_args_list]
    assert [event.event_type for event in events] == ["memory_deleted", "memory_stored"]
    assert events[0].data["content_hash"] == old_hash
    assert events[1].data["content_hash"] == body["content_hash"]


@pytest.mark.integration
def test_update_memory_content_reuses_original_when_split_matches(
    test_app, initialized_storage, monkeypatch
):
    """Appending a paragraph keeps the original hash instead of rejecting it."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post("/api/memories", json={"content": "short original"})
    old_hash = stored.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length",
        property(lambda self: 80),
    )
    appended = "short original\n\n" + " ".join(
        f"word{index}" for index in range(30)
    )
    broadcast = AsyncMock()
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.sse_manager.broadcast_event", broadcast
    )

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": appended})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["content_hash"] == old_hash
    assert test_app.get(f"/api/memories/{old_hash}").status_code == 200

    listed = test_app.get("/api/memories").json()["memories"]
    assert len(listed) > 1
    assert any(memory["content"] == "short original" for memory in listed)
    joined = " ".join(memory["content"] for memory in listed)
    assert "word0" in joined and "word29" in joined

    events = [call.args[0] for call in broadcast.await_args_list]
    assert [event.event_type for event in events] == ["memory_stored"]
    assert events[0].data["content_hash"] == old_hash


@pytest.mark.integration
def test_update_memory_rejects_blank_content(test_app):
    stored = test_app.post("/api/memories", json={"content": "Keep this memory"})
    old_hash = stored.json()["content_hash"]

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": " \n\t "})

    assert response.status_code == 422, response.text
    current = test_app.get(f"/api/memories/{old_hash}")
    assert current.status_code == 200
    assert current.json()["content"] == "Keep this memory"


@pytest.mark.integration
def test_chunked_store_reports_semantic_dedup_outcome(test_app, initialized_storage, monkeypatch):
    """A split REST write names the memory a chunk superseded."""
    from mcp_memory_service.utils.content_splitter import split_content

    monkeypatch.setattr(
        "mcp_memory_service.services.memory_service.ENABLE_AUTO_SPLIT", True
    )
    monkeypatch.setattr(
        "mcp_memory_service.services.memory_service.CONTENT_PRESERVE_BOUNDARIES", False
    )
    monkeypatch.setattr(
        "mcp_memory_service.services.memory_service.CONTENT_SPLIT_OVERLAP", 0
    )
    initialized_storage.semantic_dedup_enabled = True
    initialized_storage.semantic_dedup_mode = "supersede"
    initialized_storage.semantic_dedup_threshold = 0.85
    initialized_storage.semantic_dedup_near_identical_threshold = 0.97
    old, _new, _cosine = XERJ_UPDATE_PAIRS[0]
    _install_cosine_embeddings(initialized_storage, [(old, None)])
    first = test_app.post("/api/memories", json={"content": old})
    assert first.status_code == 200, first.text
    old_hash = first.json()["content_hash"]

    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 40)
    )
    dimension = initialized_storage.embedding_dimension
    body = ("A" * 40) + ("B" * 40)
    chunks = split_content(body, max_length=40, preserve_boundaries=False, overlap=0)
    sine = math.sqrt(max(0.0, 1.0 - 0.90 * 0.90))
    near = [0.0] * dimension
    near[0] = 0.90
    near[1] = sine
    other = [0.0] * dimension
    other[min(2, dimension - 1)] = 1.0
    initialized_storage._cosine_vectors[chunks[0]] = near
    initialized_storage._cosine_vectors[chunks[1]] = other

    response = test_app.post("/api/memories", json={"content": body})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["success"] is True
    assert payload["dedup_outcome"] == "superseded"
    assert payload["matched_hash"] == old_hash
    assert payload["dedup_decisions"] == [{
        "chunk_index": 0,
        "dedup_outcome": "superseded",
        "matched_hash": old_hash,
    }]
    assert f"superseded {old_hash}" in payload["message"]


@pytest.mark.integration
def test_update_memory_rejects_oversized_text_with_versioned_support(
    test_app, initialized_storage, monkeypatch
):
    """An oversized versioned edit must not delete the original or its history."""
    evolve = AsyncMock(side_effect=AssertionError("oversized edit used the versioned path"))
    monkeypatch.setattr(
        "mcp_memory_service.services.memory_service.MemoryService.evolve_memory", evolve
    )
    stored = test_app.post("/api/memories", json={"content": "short original"})
    old_hash = stored.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length",
        property(lambda self: 80),
    )
    long_text = " ".join(f"word{index}" for index in range(30))

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": long_text})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["content_hash"] == old_hash
    assert "storage limit" in body["message"]
    original = test_app.get(f"/api/memories/{old_hash}")
    assert original.status_code == 200
    assert original.json()["content"] == "short original"
    listed = test_app.get("/api/memories").json()["memories"]
    assert [memory["content"] for memory in listed] == ["short original"]
    evolve.assert_not_called()


@pytest.mark.integration
def test_update_memory_split_edit_applies_case_and_field_changes(
    test_app, initialized_storage, monkeypatch
):
    """A reused chunk must match the edited text exactly and carry the edited
    fields: hashing ignores case, so 'Hello' must not reuse the 'hello' row."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length",
        property(lambda self: 80),
    )
    suffix = " ".join(f"word{index}" for index in range(30))
    original = f"hello world\n\n{suffix}"
    stored = test_app.post(
        "/api/memories", json={"content": original, "tags": ["original"]}
    )
    assert stored.status_code == 200, stored.text

    edited = f"Hello world\n\n{suffix}"
    response = test_app.put(
        f"/api/memories/{stored.json()['content_hash']}",
        json={"content": edited, "tags": ["edited"]},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    listed = test_app.get("/api/memories").json()["memories"]
    contents = [memory["content"] for memory in listed]
    assert "Hello world" in contents
    assert "hello world" not in contents
    for memory in listed:
        assert memory["tags"] == ["edited"]


@pytest.mark.integration
def test_update_memory_split_does_not_modify_unrelated_matching_chunk(
    test_app, initialized_storage, monkeypatch
):
    """A matching chunk owned by another memory must keep its original fields."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    target = test_app.post("/api/memories", json={"content": "target original"})
    target_hash = target.json()["content_hash"]
    independent = test_app.post(
        "/api/memories",
        json={
            "content": "shared paragraph",
            "tags": ["independent"],
            "metadata": {"source": "keep"},
        },
    )
    independent_hash = independent.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length",
        property(lambda self: 80),
    )
    suffix = " ".join(f"word{index}" for index in range(30))

    response = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": f"shared paragraph\n\n{suffix}", "tags": ["edited"]},
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert response.json()["content_hash"] != independent_hash
    untouched = test_app.get(f"/api/memories/{independent_hash}")
    assert untouched.status_code == 200
    assert untouched.json()["tags"] == ["independent"]
    assert untouched.json()["metadata"] == {"source": "keep", "write_origin": "direct"}


@pytest.mark.integration
def test_update_memory_split_reuses_salted_chunk_on_later_edit(
    test_app, initialized_storage, monkeypatch
):
    """A later identical split edit reuses its existing position-specific chunk."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin
    from mcp_memory_service.utils.hashing import generate_content_hash

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    target = test_app.post("/api/memories", json={"content": "target original"})
    target_hash = target.json()["content_hash"]
    independent = test_app.post(
        "/api/memories",
        json={"content": "shared paragraph", "tags": ["independent"]},
    )
    independent_hash = independent.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: ["target original", "shared paragraph", "tail"],
    )
    edited = "target original\n\nshared paragraph\n\ntail"

    first = test_app.put(
        f"/api/memories/{target_hash}", json={"content": edited, "tags": ["edited"]}
    )
    assert first.status_code == 200, first.text
    assert first.json()["success"] is True
    salted_hash = generate_content_hash(f"shared paragraph\0{target_hash}\0{1}")
    assert test_app.get(f"/api/memories/{salted_hash}").status_code == 200

    second = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": edited, "tags": ["edited again"]},
    )

    assert second.status_code == 200, second.text
    assert second.json()["success"] is True
    assert second.json()["content_hash"] == target_hash
    listed = test_app.get("/api/memories").json()["memories"]
    assert len(listed) == 4
    salted = test_app.get(f"/api/memories/{salted_hash}").json()
    assert salted["tags"] == ["edited again"]
    assert salted["metadata"]["chunk_index"] == 1
    untouched = test_app.get(f"/api/memories/{independent_hash}").json()
    assert untouched["tags"] == ["independent"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "middle, has_independent",
    [("shared paragraph", True), ("target original", False)],
    ids=["plain-hash-taken-by-other-memory", "repeated-chunk"],
)
def test_update_memory_split_reuses_salted_chunk_when_only_the_tail_changes(
    test_app, initialized_storage, monkeypatch, middle, has_independent
):
    """A later split edit with a different full text still reuses its salted chunk."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin
    from mcp_memory_service.utils.hashing import generate_content_hash

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    target = test_app.post("/api/memories", json={"content": "target original"})
    target_hash = target.json()["content_hash"]
    if has_independent:
        test_app.post(
            "/api/memories", json={"content": middle, "tags": ["independent"]}
        )
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )
    chunks = ["target original", middle, "tail"]
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: list(chunks),
    )

    first = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": "\n\n".join(chunks), "tags": ["edited"]},
    )
    assert first.status_code == 200, first.text
    assert first.json()["success"] is True
    salted_hash = generate_content_hash(f"{middle}\0{target_hash}\0{1}")
    assert test_app.get(f"/api/memories/{salted_hash}").status_code == 200

    chunks[2] = "changed tail"
    second = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": "\n\n".join(chunks), "tags": ["edited again"]},
    )

    assert second.status_code == 200, second.text
    assert second.json()["success"] is True, second.text
    assert second.json()["content_hash"] == target_hash
    new_full_hash = generate_content_hash("\n\n".join(chunks))
    salted = test_app.get(f"/api/memories/{salted_hash}").json()
    assert salted["tags"] == ["edited again"]
    assert salted["metadata"]["chunk_index"] == 1
    assert salted["metadata"]["original_hash"] == new_full_hash
    contents = [
        memory["content"] for memory in test_app.get("/api/memories").json()["memories"]
    ]
    assert contents.count(middle) == 2
    assert "changed tail" in contents


@pytest.mark.integration
def test_update_memory_fallback_merges_supplied_metadata(
    test_app, initialized_storage, monkeypatch
):
    """Content edits on fallback backends retain metadata omitted by the request."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post(
        "/api/memories",
        json={
            "content": "original",
            "metadata": {"source": "keep", "conversation_id": "old"},
        },
    )
    old_hash = stored.json()["content_hash"]

    response = test_app.put(
        f"/api/memories/{old_hash}",
        json={"content": "edited", "metadata": {"conversation_id": "new"}},
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    metadata = response.json()["memory"]["metadata"]
    assert metadata["source"] == "keep"
    assert metadata["conversation_id"] == "new"


@pytest.mark.integration
def test_update_memory_split_keeps_repeated_chunks_in_separate_rows(
    test_app, initialized_storage, monkeypatch
):
    """Repeated text at two positions must not reuse and overwrite one row."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    stored = test_app.post("/api/memories", json={"content": "short"})
    old_hash = stored.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: ["same", "same", "tail"],
    )

    response = test_app.put(f"/api/memories/{old_hash}", json={"content": "same same tail"})

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    listed = test_app.get("/api/memories").json()["memories"]
    assert len(listed) == 3
    assert [memory["content"] for memory in listed].count("same") == 2
    assert len({memory["content_hash"] for memory in listed}) == 3
    assert sorted(memory["metadata"]["chunk_index"] for memory in listed) == [0, 1, 2]


@pytest.mark.integration
def test_update_memory_content_with_milvus_forwards_the_store(
    test_app, initialized_storage, monkeypatch
):
    """The PUT route and service pass the selected store into Milvus versioning."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.storage.milvus import MilvusMemoryStorage
    from mcp_memory_service.utils.hashing import generate_content_hash

    original = Memory(
        content="Milvus original",
        content_hash=generate_content_hash("Milvus original"),
        tags=["original"],
        memory_type="note",
    )
    updated = Memory(
        content="Milvus edited",
        content_hash=generate_content_hash("Milvus edited"),
        tags=["original"],
        memory_type="note",
    )
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage._initialized = True
    storage.client = object()
    storage._generate_embedding = lambda _content: [0.1, 0.2, 0.3, 0.4]
    storage._get_for_write = AsyncMock(return_value=(original, "default"))
    storage.store = AsyncMock(return_value=(True, "Memory stored successfully"))
    storage.update_memory_metadata = AsyncMock(return_value=(True, "ok"))

    async def get_by_hash(content_hash, store=None):
        if store not in (None, "default"):
            return None
        return {original.content_hash: original, updated.content_hash: updated}.get(content_hash)

    storage.get_by_hash = get_by_hash
    set_storage(storage)
    post_store = AsyncMock()
    monkeypatch.setattr(
        "mcp_memory_service.services.memory_service.MemoryService._run_post_store_steps",
        post_store,
    )

    response = test_app.put(
        f"/api/memories/{original.content_hash}?store=default",
        json={"content": updated.content},
    )
    set_storage(initialized_storage)

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert response.json()["content_hash"] == updated.content_hash
    assert storage._get_for_write.await_args.args == (original.content_hash, "default")
    assert storage.update_memory_metadata.await_args.kwargs["store"] == "default"


@pytest.mark.integration
def test_update_memory_split_edit_replaces_the_previous_edit_chunks(
    test_app, initialized_storage, monkeypatch
):
    """A second oversized edit leaves only its own chunks in the store (#2143)."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin
    from mcp_memory_service.utils.hashing import generate_content_hash

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    target = test_app.post("/api/memories", json={"content": "target original"})
    target_hash = target.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )
    chunks = ["target original", "middle", "tail"]
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: list(chunks),
    )

    first = test_app.put(
        f"/api/memories/{target_hash}", json={"content": "\n\n".join(chunks)}
    )
    assert first.status_code == 200, first.text
    old_tail_hash = generate_content_hash("tail")
    assert test_app.get(f"/api/memories/{old_tail_hash}").status_code == 200

    chunks[2] = "changed tail"
    second = test_app.put(
        f"/api/memories/{target_hash}", json={"content": "\n\n".join(chunks)}
    )

    assert second.status_code == 200, second.text
    assert second.json()["success"] is True
    listed = test_app.get("/api/memories").json()["memories"]
    new_full_hash = generate_content_hash("\n\n".join(chunks))
    assert sorted(
        (memory["content"], memory["metadata"]["chunk_index"]) for memory in listed
    ) == [("changed tail", 2), ("middle", 1), ("target original", 0)]
    assert {memory["metadata"]["original_hash"] for memory in listed} == {new_full_hash}
    assert test_app.get(f"/api/memories/{old_tail_hash}").status_code == 404
    # Only chunk 0 carries the list: a later chunk that copied it would send its own
    # edit after the whole family (#2143).
    for memory in listed:
        if memory["metadata"]["chunk_index"] == 0:
            assert memory["metadata"]["split_chunk_hashes"]
        else:
            assert not memory["metadata"].get("split_chunk_hashes")

@pytest.mark.integration
def test_the_original_row_stops_owning_the_list_when_it_moves_back(
    test_app, initialized_storage, monkeypatch
):
    """A reused owner that becomes a later chunk must lose the list (#2143).

    update_memory_metadata() merges, so leaving the key out would keep the old one
    and that row would still look like the owner to the next edit.
    """
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin

    target = test_app.post("/api/memories", json={"content": "target original"})
    target_hash = target.json()["content_hash"]
    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )

    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: ["target original", "middle", "tail"],
    )
    first = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": "target original\nmiddle\ntail"},
    )
    assert first.status_code == 200, first.text

    owner = test_app.get(f"/api/memories/{target_hash}").json()
    assert owner["metadata"]["split_chunk_hashes"]

    # Same memory, now starting from the middle: the original row moves to index 1.
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: ["middle", "target original", "tail"],
    )
    second = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": "middle\ntarget original\ntail"},
    )
    assert second.status_code == 200, second.text

    moved = test_app.get(f"/api/memories/{target_hash}").json()
    assert moved["metadata"]["chunk_index"] == 1
    assert not moved["metadata"].get("split_chunk_hashes")


@pytest.mark.integration
def test_a_chunk_edited_on_its_own_survives_a_later_edit_of_the_owner(
    test_app, initialized_storage, monkeypatch
):
    """Membership in the old list is not enough: the marker has to match too (#2143)."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin
    from mcp_memory_service.utils.hashing import generate_content_hash

    target = test_app.post("/api/memories", json={"content": "alpha original"})
    a_hash = target.json()["content_hash"]
    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )

    def split_into(*contents):
        monkeypatch.setattr(
            "mcp_memory_service.web.api.memories.split_content",
            lambda *_args, **_kwargs: list(contents),
        )

    def row(content_hash):
        listed = test_app.get("/api/memories").json()["memories"]
        return next(m for m in listed if m["content_hash"] == content_hash)

    split_into("alpha original", "bravo original", "charlie original")
    first = test_app.put(
        f"/api/memories/{a_hash}",
        json={"content": "alpha original\nbravo original\ncharlie original"},
    )
    assert first.status_code == 200, first.text

    b_hash = generate_content_hash("bravo original")
    split_into("bravo original", "delta original")
    own = test_app.put(
        f"/api/memories/{b_hash}",
        json={"content": "bravo original\ndelta original"},
    )
    assert own.status_code == 200, own.text
    b_own_token = row(b_hash)["metadata"]["split_edit"]

    # A's list still names B, but B belongs to a group of its own now.
    split_into("alpha original", "bravo original", "echo original")
    second = test_app.put(
        f"/api/memories/{a_hash}",
        json={"content": "alpha original\nbravo original\necho original"},
    )
    assert second.status_code == 200, second.text

    assert row(b_hash)["metadata"]["split_edit"] == b_own_token


@pytest.mark.integration
async def test_a_failed_edit_touches_no_row():
    """Nothing is dropped until the edit went through, so a retry finds what it left."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.web.api.memories import (
        SPLIT_CHUNKS_KEY,
        SPLIT_EDIT_KEY,
        SPLIT_OF_KEY,
        _delete_previous_split_chunks,
    )

    rows = {
        "a": Memory(
            content="a",
            content_hash="a",
            metadata={
                SPLIT_OF_KEY: "family",
                SPLIT_CHUNKS_KEY: ["a", "b", "c"],
                SPLIT_EDIT_KEY: "token",
            },
        ),
        "b": Memory(
            content="b",
            content_hash="b",
            metadata={SPLIT_OF_KEY: "family", "chunk_index": 1},
        ),
        "c": Memory(
            content="c", content_hash="c", metadata={SPLIT_OF_KEY: "family"}
        ),
    }

    class FailingStorage:
        def __init__(self):
            self.touched = []

        async def get_by_hash(self, content_hash, store=None):
            return rows.get(content_hash)

        async def delete(self, content_hash, store=None):
            return False, "disk full"

        async def update_memory_metadata(
            self, content_hash, fields, preserve_timestamps=False, store=None
        ):
            self.touched.append(content_hash)
            return True, ""

    storage = FailingStorage()
    ok, message = await _delete_previous_split_chunks(
        storage, "default", None, ["a", "b"], ["c"], "family", "token"
    )
    assert not ok
    assert "disk full" in message
    assert storage.touched == []


@pytest.mark.integration
async def test_only_the_last_edit_owns_the_cleanup(initialized_storage):
    """Only the edit whose token is on the row may clean up (#2143).

    An older edit that keeps A and B while C waits for deletion saves the same list
    as a newer edit that keeps all three, so the list cannot tell them apart. The
    token can.
    """
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.utils.hashing import generate_content_hash
    from mcp_memory_service.web.api.memories import (
        SPLIT_CHUNKS_KEY,
        SPLIT_EDIT_KEY,
        SPLIT_OF_KEY,
        _owns_current_edit,
    )

    first = generate_content_hash("chunk one")
    second = generate_content_hash("chunk two")
    stored, message = await initialized_storage.store(
        Memory(
            content="chunk one",
            content_hash=first,
            tags=[],
            memory_type="observation",
            metadata={
                SPLIT_OF_KEY: "generation",
                SPLIT_CHUNKS_KEY: [first, second],
                SPLIT_EDIT_KEY: "newer",
            },
        )
    )
    assert stored, message

    assert await _owns_current_edit(initialized_storage, None, first, "newer") is True
    # The older edit wrote the same list, but its token is not the one on the row.
    assert await _owns_current_edit(initialized_storage, None, first, "older") is False
    assert await _owns_current_edit(initialized_storage, None, second, "newer") is False


@pytest.mark.integration
async def test_an_older_edit_does_not_delete_a_chunk_the_newer_one_kept(initialized_storage):
    """Copilot's case: both edits end with the same list, only the token differs."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.utils.hashing import generate_content_hash
    from mcp_memory_service.web.api.memories import (
        SPLIT_CHUNKS_KEY,
        SPLIT_EDIT_KEY,
        SPLIT_OF_KEY,
        _delete_previous_split_chunks,
    )

    family = "family"
    hashes = [generate_content_hash(name) for name in ("A", "B", "C")]
    for index, (name, chunk_hash) in enumerate(zip(("A", "B", "C"), hashes)):
        metadata = {SPLIT_OF_KEY: family, "chunk_index": index, "total_chunks": 3}
        if index == 0:
            metadata[SPLIT_CHUNKS_KEY] = list(hashes)
            metadata[SPLIT_EDIT_KEY] = "newer"
        stored, message = await initialized_storage.store(
            Memory(
                content=name,
                content_hash=chunk_hash,
                tags=[],
                memory_type="observation",
                metadata=metadata,
            )
        )
        assert stored, message

    # The older edit keeps A and B and wants C gone, but the newer edit kept C. Both
    # end with the same list, so the list cannot be what tells them apart.
    older_ledger, older_pending = hashes[:2], [hashes[2]]
    assert older_ledger + older_pending == list(hashes)

    ok, message = await _delete_previous_split_chunks(
        initialized_storage, None, None, older_ledger, older_pending, family, "older"
    )
    assert ok, message
    assert await initialized_storage.get_by_hash(hashes[2], store=None) is not None


def test_split_chunk_metadata_does_not_inherit_the_chunk_list():
    """A later chunk must not copy chunk 0's list out of the replacement (#2143)."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.web.api.memories import (
        SPLIT_CHUNKS_KEY,
        _split_chunk_metadata,
    )

    replacement = Memory(
        content="edited",
        content_hash="full-hash",
        metadata={SPLIT_CHUNKS_KEY: ["chunk-0", "chunk-1"], "kept": "yes"},
    )
    ledger = ["chunk-0", "chunk-1"]
    first = _split_chunk_metadata(
        replacement, 0, 2, "chunk-0", "generation", ledger, "token"
    )
    second = _split_chunk_metadata(
        replacement, 1, 2, "chunk-1", "generation", ledger, "token"
    )

    assert first[SPLIT_CHUNKS_KEY] == ledger
    assert SPLIT_CHUNKS_KEY not in second
    assert second["kept"] == "yes"

@pytest.mark.integration
def test_editing_a_later_chunk_does_not_take_over_the_family(
    test_app, initialized_storage, monkeypatch
):
    """An oversized edit that starts from a later chunk opens its own group (#2143)."""
    from mcp_memory_service.storage.mixins.metadata import MetadataMixin
    from mcp_memory_service.utils.hashing import generate_content_hash
    from mcp_memory_service.web.api.memories import SPLIT_CHUNKS_KEY

    monkeypatch.delattr(MetadataMixin, "update_memory_versioned")
    target = test_app.post("/api/memories", json={"content": "target original"})
    target_hash = target.json()["content_hash"]
    monkeypatch.setattr(
        type(initialized_storage), "max_content_length", property(lambda _self: 10)
    )
    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: ["target original", "middle", "tail"],
    )
    first = test_app.put(
        f"/api/memories/{target_hash}",
        json={"content": "target original\n\nmiddle\n\ntail"},
    )
    assert first.status_code == 200, first.text

    def listed():
        return test_app.get("/api/memories").json()["memories"]

    owner = next(
        m for m in listed()
        if (m.get("metadata") or {}).get("chunk_index") == 0
        and SPLIT_CHUNKS_KEY in (m.get("metadata") or {})
    )
    owner_hash = owner["content_hash"]
    ledger_before = list(owner["metadata"][SPLIT_CHUNKS_KEY])
    tags_before = list(owner.get("tags") or [])

    monkeypatch.setattr(
        "mcp_memory_service.web.api.memories.split_content",
        lambda *_args, **_kwargs: ["target original", "replaced"],
    )
    middle_hash = generate_content_hash("middle")
    second = test_app.put(
        f"/api/memories/{middle_hash}",
        json={"content": "target original\n\nreplaced"},
    )
    assert second.status_code == 200, second.text

    owner_after = next(m for m in listed() if m["content_hash"] == owner_hash)
    assert list(owner_after["metadata"][SPLIT_CHUNKS_KEY]) == ledger_before
    assert list(owner_after.get("tags") or []) == tags_before


def test_metadata_only_update_coerces_unknown_memory_type(test_app):
    """A type sent without content goes through the ontology like one sent on store.

    The metadata-only branch stored any string as the type, markup included,
    and the dashboard rendered it (GHSA-6wcg-fr6r-q2m5).
    """
    stored = test_app.post(
        "/api/memories", json={"content": "Type goes through the ontology", "memory_type": "decision"}
    )
    content_hash = stored.json()["content_hash"]

    response = test_app.put(
        f"/api/memories/{content_hash}", json={"memory_type": "<img src=x onerror=alert(1)>"}
    )

    assert response.status_code == 200, response.text
    assert response.json()["memory"]["memory_type"] == "observation"
    assert test_app.get(f"/api/memories/{content_hash}").json()["memory_type"] == "observation"

    test_app.put(f"/api/memories/{content_hash}", json={"memory_type": "decision"})
    assert test_app.get(f"/api/memories/{content_hash}").json()["memory_type"] == "decision"
