"""What memory_harvest with auto_commit=true leaves in the store.

A real transcript goes through the real harvester, the real commit handler and
real sqlite-vec storage. test_harvest_auto_commit.py mocks the commit handler,
so it cannot see what the handler does with the fields it is given.
"""

import json
from unittest.mock import AsyncMock

import pytest

from mcp_memory_service.models.origin import origin_of
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

DECISION = (
    "I decided to use argon2 instead of bcrypt for password hashing because "
    "it is more resistant to GPU attacks."
)
# Two learning phrases: one alone scores 0.7, under the 0.75 default gate.
LEARNING = (
    "Key takeaway: it turns out the login cookie stays valid after a password "
    "change until the browser is closed."
)


@pytest.fixture
async def server(temp_db_path, monkeypatch):
    # The harvester stores the same sentences first; keep dedup out of it.
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/auto_commit.db")
    await storage.initialize()
    server = MemoryServer(storage=storage)
    # Runs in the background after a commit and would outlive the storage.
    server._post_commit_learning = AsyncMock()
    try:
        yield server
    finally:
        await storage.close()


async def _committed(server, observation_type):
    """Memories the commit handler wrote, as opposed to the harvester's own."""
    return [
        memory for memory in await server.storage.get_all_memories()
        if memory.metadata.get("observation_type") == observation_type
        and "session-counter" not in memory.tags
    ]


async def _harvest(server, tmp_path):
    lines = [
        {"kind": "Response", "data": {"content": text}} for text in (DECISION, LEARNING)
    ]
    transcript = tmp_path / "session-001.jsonl"
    transcript.write_text(
        "\n".join(json.dumps(line) for line in lines), encoding="utf-8"
    )
    result = await server.handle_memory_harvest({
        "sessions": 1, "dry_run": False, "auto_commit": True,
        "agent_id": "tester", "project_path": str(tmp_path),
    })
    output = json.loads(result[0].text)
    assert output["results"][0]["by_type"] == {"decision": 1, "learning": 1}
    assert output["auto_commit_results"][0]["committed"] is True


@pytest.mark.asyncio
async def test_harvested_decision_keeps_its_text(server, tmp_path):
    await _harvest(server, tmp_path)
    [decision] = await _committed(server, "decision")
    assert "argon2" in decision.content


@pytest.mark.asyncio
async def test_harvested_learning_is_stored(server, tmp_path):
    await _harvest(server, tmp_path)
    [belief] = await _committed(server, "belief_update")
    assert "login cookie" in belief.content
    assert belief.metadata["confidence"] > 0


@pytest.mark.asyncio
async def test_harvested_text_is_not_a_direct_write(server, tmp_path):
    await _harvest(server, tmp_path)
    for observation_type in ("session_legacy", "decision", "belief_update"):
        for memory in await _committed(server, observation_type):
            origin = origin_of({"metadata": memory.metadata})
            assert origin == "harvest", observation_type


@pytest.mark.asyncio
async def test_client_commit_stores_belief_updates_as_direct(server):
    """Called as the tool: beliefs are kept, and the client can't pick the origin."""
    await server.handle_commit_session_legacy({
        "session_id": "s1", "agent_id": "tester", "task_summary": "Rotate the keys",
        "outcome": "success", "origin": "harvest",
        "belief_updates": [{"belief": "Rotation is cheap", "new_confidence": 0.8}, {}],
    })
    [belief] = await _committed(server, "belief_update")
    assert "Rotation is cheap" in belief.content
    assert belief.metadata["confidence"] == 0.8
    assert origin_of({"metadata": belief.metadata}) == "direct"


@pytest.mark.asyncio
async def test_repeated_belief_is_counted_once(server):
    """store_memory refuses the duplicate without raising; the count must follow it."""
    belief = {"belief": "Rotation is cheap", "new_confidence": 0.8}
    result = await server.handle_commit_session_legacy({
        "session_id": "s1", "agent_id": "tester", "task_summary": "Rotate the keys",
        "outcome": "success", "belief_updates": [belief, dict(belief)],
    })
    assert len(await _committed(server, "belief_update")) == 1
    # The session summary and one belief.
    assert json.loads(result[0].text)["observations_created"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("confidence", ["0.8", True, [1], 7, -0.1, float("nan")])
async def test_unusable_confidence_is_left_out(server, confidence):
    """The belief is kept, and a search with min_confidence still works."""
    await server.handle_commit_session_legacy({
        "session_id": "s1", "agent_id": "tester", "task_summary": "Rotate the keys",
        "outcome": "success",
        "belief_updates": [
            {"belief": "Rotation is cheap", "new_confidence": confidence}
        ],
    })
    [belief] = await _committed(server, "belief_update")
    assert "confidence" not in belief.metadata
    found = await server.storage.retrieve("Rotation is cheap", 5, min_confidence=0.5)
    assert belief.content_hash in [hit.memory.content_hash for hit in found]
