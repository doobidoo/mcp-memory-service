"""Renaming and removing a tag through /api/manage/tags/{tag}.

The dashboard buttons used to end in "not yet implemented", and the rename
route answered 501.
"""

import asyncio

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api import manage
from mcp_memory_service.web.app import app
from mcp_memory_service.web.dependencies import set_storage
from mcp_memory_service.web.oauth.middleware import (
    AuthenticationResult,
    get_current_user,
    require_write_access,
)

MEMORIES = {
    "first note about the garden": ["draft", "garden"],
    "second note about the budget": ["draft", "final"],
    "third note about the harbour": ["Draft", "a/b"],
}


@pytest_asyncio.fixture
async def storage(temp_db_path, monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    for content, tags in MEMORIES.items():
        ok, message = await storage.store(
            Memory(
                content=content,
                content_hash=generate_content_hash(content),
                tags=tags,
                memory_type="note",
                metadata={"kept": "yes"},
            )
        )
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


async def _tags(storage):
    result = {}
    for content in MEMORIES:
        memory = await storage.get_by_hash(generate_content_hash(content))
        assert memory.metadata["kept"] == "yes"
        result[content.split()[0]] = memory.tags
    return result


@pytest.mark.asyncio
async def test_rename_changes_only_the_exact_tag(client, storage):
    response = client.put("/api/manage/tags/draft", params={"new_tag": " Sketch "})

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["affected_count"] == 2
    assert await _tags(storage) == {
        "first": ["sketch", "garden"],
        "second": ["sketch", "final"],
        "third": ["Draft", "a/b"],
    }


@pytest.mark.asyncio
async def test_rename_to_a_used_tag_merges_without_duplicates(client, storage):
    response = client.put(
        "/api/manage/tags/draft", params={"new_tag": "final", "merge": True}
    )

    assert response.json()["affected_count"] == 2
    tags = await _tags(storage)
    assert tags["first"] == ["final", "garden"]
    assert tags["second"] == ["final"]


@pytest.mark.asyncio
@pytest.mark.parametrize("new_tag, used", [("Final", "final"), ("top,ten", "top-ten")])
async def test_rename_to_a_used_tag_needs_merge(client, storage, new_tag, used):
    content_hash = generate_content_hash("third note about the harbour")
    await storage.update_memory_metadata(content_hash, {"tags": ["Draft", "top-ten"]})
    before = await _tags(storage)

    response = client.put("/api/manage/tags/draft", params={"new_tag": new_tag})

    assert response.status_code == 409
    assert response.json()["detail"]["tag"] == used
    assert await _tags(storage) == before


@pytest.mark.asyncio
async def test_a_name_no_memory_has_any_more_is_free(client, storage, monkeypatch):
    async def cloudflare_statistics():
        return [{"tag": "draft", "count": 2}, {"tag": "sketch", "count": 0}]

    monkeypatch.setattr(storage, "get_all_tags_with_counts", cloudflare_statistics)
    response = client.put("/api/manage/tags/draft", params={"new_tag": "sketch"})

    assert response.json()["affected_count"] == 2


@pytest.mark.asyncio
async def test_a_tag_on_a_pending_memory_counts_as_used(client, storage):
    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (generate_content_hash("second note about the budget"),),
    )
    storage.conn.commit()

    response = client.put("/api/manage/tags/garden", params={"new_tag": "final"})

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_simultaneous_changes_do_not_undo_each_other(storage):
    results = await asyncio.gather(
        manage.rename_tag("draft", "sketch", None, False, storage, None),
        manage.rename_tag("garden", "plants", None, False, storage, None),
        manage.delete_tag("final", storage, None),
    )

    assert [result.success for result in results] == [True, True, True]
    tags = await _tags(storage)
    assert tags["first"] == ["sketch", "plants"]
    assert tags["second"] == ["sketch"]


@pytest.mark.asyncio
async def test_a_change_after_the_search_is_kept(storage, monkeypatch):
    content_hash = generate_content_hash("first note about the garden")
    search = manage._memories_with_tag

    async def search_then_edit(storage, tag):
        found = await search(storage, tag)
        await storage.update_memory_metadata(
            content_hash, {"tags": ["draft", "garden", "new"]}
        )
        return found

    monkeypatch.setattr(manage, "_memories_with_tag", search_then_edit)
    await manage.rename_tag("draft", "sketch", None, False, storage, None)

    assert (await _tags(storage))["first"] == ["sketch", "garden", "new"]


@pytest.mark.asyncio
async def test_delete_removes_the_tag_and_keeps_the_memories(client, storage):
    response = client.delete("/api/manage/tags/draft")

    assert response.json()["affected_count"] == 2
    tags = await _tags(storage)
    assert tags["first"] == ["garden"]
    assert tags["third"] == ["Draft", "a/b"]


@pytest.mark.asyncio
async def test_tag_with_a_slash(client, storage):
    response = client.delete("/api/manage/tags/a%2Fb")

    assert response.json()["affected_count"] == 1
    assert (await _tags(storage))["third"] == ["Draft"]


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"new_tag": "  "}, {"new_tag": "draft"},
                                    {"new_tag": "x", "confirm_count": 3}])
async def test_rejected_rename_changes_nothing(client, storage, params):
    before = await _tags(storage)

    assert client.put("/api/manage/tags/draft", params=params).status_code == 400
    assert await _tags(storage) == before


def test_unknown_tag_is_no_success(client):
    body = client.delete("/api/manage/tags/unknown").json()

    assert body["success"] is False
    assert body["affected_count"] == 0


@pytest.mark.asyncio
async def test_rename_with_pending_row_rejects_stale_confirm_count(client, storage):
    pending_hash = generate_content_hash("second note about the budget")
    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (pending_hash,),
    )
    storage.conn.commit()
    before = await _tags(storage)

    response = client.put(
        "/api/manage/tags/draft", params={"new_tag": "sketch", "confirm_count": 1}
    )

    assert response.status_code == 400
    assert await _tags(storage) == before


@pytest.mark.asyncio
async def test_rename_includes_pending_memories_and_matches_stats_count(
    client, storage
):
    pending_hash = generate_content_hash("second note about the budget")
    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (pending_hash,),
    )
    storage.conn.commit()

    stats = {
        t["tag"]: t["count"]
        for t in client.get("/api/manage/tags/stats").json()["tags"]
    }
    assert stats["draft"] == 2

    response = client.put(
        "/api/manage/tags/draft", params={"new_tag": "sketch", "confirm_count": 2}
    )

    assert response.status_code == 200
    assert response.json()["affected_count"] == 2
    assert await _tags(storage) == {
        "first": ["sketch", "garden"],
        "second": ["sketch", "final"],
        "third": ["Draft", "a/b"],
    }


@pytest.mark.asyncio
async def test_delete_removes_tag_from_pending_memories(client, storage):
    content = "first note about the garden"
    pending_hash = generate_content_hash(content)
    storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (pending_hash,),
    )
    storage.conn.commit()

    response = client.delete("/api/manage/tags/garden")

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["affected_count"] == 1
    memory = await storage.get_by_hash(pending_hash)
    assert memory is not None
    assert (memory.content, memory.tags) == (content, ["draft"])
