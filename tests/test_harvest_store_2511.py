"""Store boundaries for the two session harvest entry points (#2511)."""

import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.remote_http import RemoteHTTPStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.tools.registry import TOOL_REGISTRY
from mcp_memory_service.web.api.harvest import router
from mcp_memory_service.web.oauth.middleware import (
    AuthenticationResult,
    get_current_user,
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    path = tmp_path / ".claude" / "projects" / "example"
    path.mkdir(parents=True)
    _transcript(path, "SQLite")
    return path


def _transcript(path, engine):
    text = f"I decided to use {engine} over flat files because we need transactions."
    (path / "session-001.jsonl").write_text(
        json.dumps({"kind": "Response", "data": {"content": text}}), encoding="utf-8"
    )


@pytest.fixture
async def server(temp_db_path, monkeypatch):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/harvest.db")
    await storage.initialize()
    try:
        # Make every row a perfect similarity match, even without an ONNX model.
        vector = [1.0] + [0.0] * (storage.embedding_dimension - 1)
        monkeypatch.setattr(storage, "_generate_embedding", lambda text: vector.copy())
        monkeypatch.setattr(
            "mcp_memory_service.web.dependencies.get_storage", lambda: storage
        )
        yield MemoryServer(storage=storage)
    finally:
        await storage.close()


def _client(scope="read write admin"):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: AuthenticationResult(
        authenticated=True, client_id="test", scope=scope, auth_method="test"
    )
    return TestClient(app)


def _rows(server, store):
    return server.storage.conn.execute(
        "SELECT content, superseded_by FROM memories "
        "WHERE store=? AND deleted_at IS NULL",
        (store,),
    ).fetchall()


@pytest.mark.asyncio
async def test_http_private_harvest_inserts_and_evolves_in_target_only(server, project):
    baseline = "I decided to use MySQL over flat files because we need transactions."
    assert (await server.memory_service.store_memory(content=baseline))["success"]
    body = dict(project_path=project.name, store="claude", dry_run=False)
    with _client() as client:
        first = client.post("/api/harvest", json=body)
        assert first.json()["results"][0]["stored"] == 1
        assert _rows(server, "default") == [(baseline, None)]
        assert "SQLite" in _rows(server, "claude")[0][0]

        _transcript(project, "PostgreSQL")
        second = client.post("/api/harvest/scoped", json=body)
        assert second.json()["results"][0]["stored"] == 1
        assert _rows(server, "default") == [(baseline, None)]
        _assert_private_evolution(server)


def _assert_private_evolution(server):
    rows = _rows(server, "claude")
    assert len(rows) == 2
    versions = {bool(successor): text for text, successor in rows}
    assert "SQLite" in versions[True]
    assert "PostgreSQL" in versions[False]


@pytest.mark.asyncio
async def test_http_omitted_store_stays_in_default(server, project):
    with _client() as client:
        response = client.post(
            "/api/harvest", json=dict(project_path=project.name, dry_run=False)
        )
        assert response.json()["results"][0]["stored"] == 1
    assert "SQLite" in _rows(server, "default")[0][0]


def test_capabilities_require_admin():
    with _client() as client:
        assert client.get("/api/harvest/capabilities").json()["store"] is True
        assert client.post("/api/harvest/scoped", json={}).status_code == 422
    with _client("read write") as client:
        assert client.get("/api/harvest/capabilities").status_code == 403


@pytest.mark.parametrize("scope", ["write:claude", "write", "read write"])
@pytest.mark.parametrize("dry_run", [True, False])
def test_write_does_not_grant_transcript_access(project, dry_run, scope):
    with _client(scope) as client:
        for path in ("/api/harvest", "/api/harvest/scoped"):
            body = dict(project_path=project.name, store="claude", dry_run=dry_run)
            assert client.post(path, json=body).status_code == 403


@pytest.mark.parametrize("store", ["all", " ", "bad\nname", None])
@pytest.mark.asyncio
async def test_invalid_store_rejected_by_both_entry_points(server, project, store):
    args = dict(project_path=project.name, store=store)
    with _client() as client:
        assert client.post("/api/harvest", json=args).status_code in (400, 422)
    args["project_path"] = str(project)
    result = await server.handle_memory_harvest(args)
    assert "store" in json.loads(result[0].text)["error"]


@pytest.mark.asyncio
async def test_mcp_stores_track_the_same_session_independently(server, project):
    service = server.memory_service
    tracker = "harvested_sessions:session-001"
    result = await service.store_memory(content=tracker, tags=["harvest-tracker"])
    assert result["success"]
    args = dict(project_path=str(project), store="claude", dry_run=False)
    first = await server.handle_memory_harvest(args)
    assert json.loads(first[0].text)["results"][0]["stored"] == 1
    assert _rows(server, "default") == [(tracker, None)]
    assert any("SQLite" in text for text, _ in _rows(server, "claude"))
    repeat = await server.handle_memory_harvest(args)
    assert "already harvested" in repeat[0].text


@pytest.mark.asyncio
async def test_private_auto_commit_is_rejected_before_writes(server, project):
    result = await server.handle_memory_harvest(
        dict(project_path=str(project), store="claude", dry_run=False, auto_commit=True)
    )
    assert "auto_commit" in json.loads(result[0].text)["error"]
    assert not _rows(server, "default") and not _rows(server, "claude")


def test_harvest_tool_advertises_store():
    tool = next(tool for tool in TOOL_REGISTRY if tool.name == "memory_harvest")
    assert tool.input_schema["properties"]["store"]["default"] == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True])
async def test_http_secondary_preserves_private_store_or_refuses(scoped):
    writes = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={"store_scoped_access": scoped})
        writes.append(json.loads(request.content))
        return httpx.Response(200, json={"success": True})

    peer = RemoteHTTPStorage("https://peer.test")
    await peer.client.aclose()
    peer.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        await peer.initialize()
        memory = Memory(content="test", content_hash="a" * 64)
        ok, _ = await peer.store(memory, store="claude")
        assert ok is scoped
        assert [body["store"] for body in writes] == (["claude"] if scoped else [])
    finally:
        await peer.close()
