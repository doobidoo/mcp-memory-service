"""POST /api/search with a search mode and a date range.

The route was semantic only and had no dates, so a caller that needed keyword
matches or "last week" had to go through the MCP tool, which answers in text.
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web import dependencies
from mcp_memory_service.web.api.search import SemanticSearchRequest
from mcp_memory_service.web.app import app
from mcp_memory_service.web.oauth import middleware

MEMORIES = [
    ("Printer Kyocera jams on duplex", "2026-09-10T12:00:00", "default"),
    ("Printer Kyocera got a new drum", "2026-10-20T12:00:00", "default"),
    ("Router firmware was updated", "2026-10-21T12:00:00", "default"),
    ("Printer Kyocera secret of project B", "2026-10-20T13:00:00", "projectB"),
]


@pytest_asyncio.fixture
async def storage(monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    with tempfile.TemporaryDirectory() as tmpdir:
        s = SqliteVecMemoryStorage(os.path.join(tmpdir, "test.db"))
        await s.initialize()
        for content, created, store in MEMORIES:
            memory = Memory(
                content=content,
                content_hash=generate_content_hash(content),
                tags=["device"],
                metadata={"room": "office", "status": "active", "superseded_by": "me"},
                created_at=datetime.fromisoformat(created).timestamp(),
            )
            ok, message = await s.store(memory, store=store)
            assert ok, message
        yield s
        await s.close()


@pytest.fixture
def make_client(storage, monkeypatch):
    monkeypatch.setattr(dependencies, "_storage", storage)

    def _make(scope="read write admin"):
        async def user():
            return middleware.AuthenticationResult(
                authenticated=True, client_id="c", scope=scope, auth_method="test",
            )

        app.dependency_overrides[middleware.get_current_user] = user
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()


def _search(client, **body):
    response = client.post("/api/search", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _contents(body):
    return {r["memory"]["content"] for r in body["results"]}


def test_exact_mode_returns_only_literal_matches(make_client):
    body = _search(make_client(), query="kyocera", mode="exact")

    assert _contents(body) == {MEMORIES[0][0], MEMORIES[1][0]}
    assert body["search_type"] == "exact"


def test_hybrid_mode_reaches_the_keyword_search(make_client, storage, monkeypatch):
    asked = []
    original = storage.retrieve_hybrid

    async def spy(query, **kwargs):
        asked.append(query)
        return await original(query, **kwargs)

    monkeypatch.setattr(storage, "retrieve_hybrid", spy)
    body = _search(make_client(), query="Kyocera", mode="hybrid")

    assert asked == ["Kyocera"]
    assert MEMORIES[1][0] in _contents(body)


def test_dates_limit_exact_mode_and_before_is_exclusive(make_client):
    body = _search(
        make_client(),
        query="Kyocera", mode="exact", after="2026-10-20", before="2026-10-21",
    )

    assert _contents(body) == {MEMORIES[1][0]}


@pytest.mark.parametrize("mode", ["semantic", "hybrid", "exact"])
def test_before_leaves_out_the_boundary_itself(make_client, mode):
    noon = datetime.fromisoformat(MEMORIES[2][1]).astimezone().isoformat()
    request = {"query": "router", "mode": mode}

    assert MEMORIES[2][0] not in _contents(
        _search(make_client(), **request, before=noon)
    )
    assert MEMORIES[2][0] in _contents(_search(make_client(), **request, after=noon))


def test_an_offset_moves_the_boundary(make_client):
    # 12:00 on the server is the stored time of both printers' days
    stored = datetime.fromisoformat(MEMORIES[1][1]).astimezone()
    zone = timezone(timedelta(hours=9))
    before, after = (
        (stored + timedelta(minutes=m)).astimezone(zone).isoformat() for m in (1, -1)
    )
    body = _search(
        make_client(), query="Kyocera", mode="exact", after=after, before=before
    )

    assert _contents(body) == {MEMORIES[1][0]}


@pytest.mark.parametrize("hours", [-11, 0, 13])
def test_midnight_with_an_offset_is_an_instant_not_a_day(hours):
    # A browser in UTC sends exactly this; read as a day it would move by the
    # server's own offset.
    midnight = datetime(2026, 10, 21, tzinfo=timezone(timedelta(hours=hours)))
    request = SemanticSearchRequest.model_validate(
        {"query": "x", "before": midnight.isoformat()}
    )

    assert request.before == midnight


def test_dates_limit_the_default_mode(make_client):
    body = _search(make_client(), query="Kyocera", after="2026-10-01")

    assert _contents(body) == {MEMORIES[1][0], MEMORIES[2][0]}


def test_a_period_needs_no_query(make_client):
    body = _search(make_client(), query="", after="2026-10-01")

    assert _contents(body) == {MEMORIES[1][0], MEMORIES[2][0]}


def test_blank_query_without_a_period_finds_nothing_in_the_new_modes(make_client):
    response = make_client().post("/api/search", json={"query": " ", "mode": "hybrid"})

    assert response.status_code == 422


def test_as_of_counts_in_every_mode(make_client):
    for mode in ("semantic", "hybrid", "exact"):
        body = _search(make_client(), query="kyocera", mode=mode, as_of="2026-09")

        assert _contents(body) == {MEMORIES[0][0]}, mode


@pytest.mark.parametrize("field", [
    {"after": "31.12.2026"},
    {"after": "2026-10-20T12:00:00"},  # whose noon?
    {"mode": "fuzzy"},
])
def test_unreadable_values_are_refused_not_ignored(make_client, field):
    response = make_client().post("/api/search", json={"query": "Kyocera", **field})

    assert response.status_code == 422


def test_the_memory_keeps_its_shape(make_client):
    plain = _search(make_client(), query="Kyocera")
    exact = _search(make_client(), query="Kyocera", mode="exact")

    by_hash = {r["memory"]["content_hash"]: r["memory"] for r in plain["results"]}
    assert exact["results"]
    for row in exact["results"]:
        assert row["memory"] == by_hash[row["memory"]["content_hash"]]
        assert row["memory"]["metadata"]["status"] == "active"
        assert row["superseded_by"] is None


@pytest.mark.parametrize("mode", ["semantic", "hybrid", "exact"])
def test_other_stores_stay_out_of_reach(make_client, mode):
    client = make_client("read:default")
    request = {"query": "Kyocera", "mode": mode, "after": "2026-01-01"}

    assert MEMORIES[3][0] not in _contents(_search(client, **request))
    for store in ("projectB", "all"):
        response = client.post("/api/search", json={**request, "store": store})
        assert response.status_code == 403
