"""#2483: HTTP POST/PUT write_origin handling for automatic hook writes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from mcp_memory_service.server.handlers import memory as handlers
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.web.api import memories as memories_api
from mcp_memory_service.web.dependencies import get_memory_service, get_storage
from mcp_memory_service.web.oauth.middleware import (
    AuthenticationResult,
    get_current_user,
    require_store_write,
)


class _UnversionedStorageProxy:
    """Wraps SqliteVecMemoryStorage while hiding update_memory_versioned."""

    def __init__(self, inner: SqliteVecMemoryStorage) -> None:
        self._inner = inner

    def __getattr__(self, name: str):
        if name == "update_memory_versioned":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _make_app(storage) -> tuple[FastAPI, SimpleNamespace]:
    service = MemoryService(storage)
    app = FastAPI()
    app.include_router(memories_api.router, prefix="/api")
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_memory_service] = lambda: service
    auth = AuthenticationResult(
        authenticated=True,
        client_id="test-client",
        scope="read write",
        auth_method="none",
    )
    app.dependency_overrides[get_current_user] = lambda: auth
    app.dependency_overrides[require_store_write] = lambda: auth

    async def ensure():
        return storage

    server = SimpleNamespace(
        storage=storage,
        memory_service=service,
        _ensure_storage_initialized=ensure,
    )
    return app, server


async def _search_by_hash(server: SimpleNamespace, content_hash: str) -> str:
    result = await handlers.handle_memory_search(
        server, {"content_hash": content_hash}
    )
    return result[0].text


@pytest_asyncio.fixture
async def real_storage(tmp_path):
    storage = SqliteVecMemoryStorage(str(tmp_path / "origin_2483.db"))
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.mark.asyncio
async def test_post_api_memories_harvest_origin_surfaces_in_search(real_storage):
    app, server = _make_app(real_storage)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        harvest_resp = await client.post(
            "/api/memories",
            json={
                "content": "Hook captured decision for issue 2483.",
                "tags": ["auto-captured"],
                "memory_type": "decision",
                "metadata": {"source": "auto-capture", "write_origin": "harvest"},
            },
        )
        assert harvest_resp.status_code == 200, harvest_resp.text
        harvest_hash = harvest_resp.json()["content_hash"]

        direct_resp = await client.post(
            "/api/memories",
            json={
                "content": "User explicitly remembered decision for issue 2483.",
                "tags": ["remember-session"],
                "memory_type": "decision",
                "metadata": {"source": "user"},
            },
        )
        assert direct_resp.status_code == 200, direct_resp.text
        direct_hash = direct_resp.json()["content_hash"]

    assert "Origin: harvest (not a direct write)" in await _search_by_hash(
        server, harvest_hash
    )
    assert "Origin: direct\n" in await _search_by_hash(server, direct_hash)


@pytest.mark.asyncio
@pytest.mark.parametrize("versioned", [True, False])
async def test_put_api_memories_origin_rules(real_storage, versioned):
    storage = real_storage if versioned else _UnversionedStorageProxy(real_storage)
    app, server = _make_app(storage)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 1. Start with a direct summary memory.
        create_resp = await client.post(
            "/api/memories",
            json={
                "content": f"Initial direct summary ({versioned}).",
                "tags": ["session:s1"],
                "memory_type": "session",
                "metadata": {"session_id": "s1"},
            },
        )
        assert create_resp.status_code == 200, create_resp.text
        direct_hash = create_resp.json()["content_hash"]
        assert "Origin: direct\n" in await _search_by_hash(server, direct_hash)

        # 2. Metadata-only PUT with write_origin=harvest keeps stored origin=direct.
        meta_resp = await client.put(
            f"/api/memories/{direct_hash}",
            json={
                "metadata": {
                    "session_id": "s1",
                    "write_origin": "harvest",
                    "note": "meta",
                }
            },
        )
        assert meta_resp.status_code == 200, meta_resp.text
        assert "Origin: direct\n" in await _search_by_hash(server, direct_hash)

        # 3. Resumed-session content PUT with write_origin=harvest re-labels to harvest.
        upgrade_resp = await client.put(
            f"/api/memories/{direct_hash}",
            json={
                "content": f"Updated resumed session summary ({versioned}).",
                "tags": ["session:s1"],
                "memory_type": "session",
                "metadata": {"session_id": "s1", "write_origin": "harvest"},
            },
        )
        assert upgrade_resp.status_code == 200, upgrade_resp.text
        harvest_hash = upgrade_resp.json()["content_hash"]
        assert upgrade_resp.json()["success"] is True
        assert "Origin: harvest (not a direct write)" in await _search_by_hash(
            server, harvest_hash
        )

        # 4. Content PUT with write_origin=direct cannot downgrade harvest -> direct.
        downgrade_resp = await client.put(
            f"/api/memories/{harvest_hash}",
            json={
                "content": f"Later edit trying to claim direct ({versioned}).",
                "tags": ["session:s1"],
                "memory_type": "session",
                "metadata": {"session_id": "s1", "write_origin": "direct"},
            },
        )
        assert downgrade_resp.status_code == 200, downgrade_resp.text
        final_hash = downgrade_resp.json()["content_hash"]
        assert "Origin: harvest (not a direct write)" in await _search_by_hash(
            server, final_hash
        )

        # 5. Non-direct memory (document) updated via content PUT with
        #    write_origin=harvest keeps its stored origin instead of becoming harvest.
        doc_resp = await client.post(
            "/api/memories",
            json={
                "content": f"Documented reference note ({versioned}).",
                "tags": ["docs"],
                "memory_type": "reference",
                "metadata": {"write_origin": "document"},
            },
        )
        assert doc_resp.status_code == 200, doc_resp.text
        doc_hash = doc_resp.json()["content_hash"]
        assert "Origin: document (not a direct write)" in await _search_by_hash(
            server, doc_hash
        )

        doc_put_resp = await client.put(
            f"/api/memories/{doc_hash}",
            json={
                "content": f"Documented reference note updated ({versioned}).",
                "tags": ["docs"],
                "memory_type": "reference",
                "metadata": {"write_origin": "harvest"},
            },
        )
        assert doc_put_resp.status_code == 200, doc_put_resp.text
        doc_final_hash = doc_put_resp.json()["content_hash"]
        assert "Origin: document (not a direct write)" in await _search_by_hash(
            server, doc_final_hash
        )
