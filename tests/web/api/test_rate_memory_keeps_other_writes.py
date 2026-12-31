"""POST /api/quality/memories/{hash}/rate writes the rating fields and nothing else.

The route used to send back every metadata field it had read. A job claimed
between that read and the write went back to ``pending``, so a second worker
could claim it too (#2269).
"""

import pytest
import pytest_asyncio
from fastapi import HTTPException

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.web.api import quality

CONTENT = "Build the nightly report."
JOB = generate_content_hash(CONTENT)


@pytest_asyncio.fixture
async def storage(tmp_path):
    s = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await s.initialize()
    ok, msg = await s.store(
        Memory(
            content=CONTENT,
            content_hash=JOB,
            tags=["job"],
            metadata={"job_status": "pending", "quality_score": 0.7},
        ),
        skip_semantic_dedup=True,
    )
    assert ok, msg
    yield s
    await s.close()


def _after_the_read(storage, monkeypatch, action):
    """Run ``action`` once, right after the route has read the memory."""
    read = storage.get_by_hash

    async def read_then_act(*args, **kwargs):
        memory = await read(*args, **kwargs)
        monkeypatch.setattr(storage, "get_by_hash", read)
        await action()
        return memory

    monkeypatch.setattr(storage, "get_by_hash", read_then_act)


async def _rate(storage):
    return await quality.rate_memory(
        content_hash=JOB,
        request=quality.RateMemoryRequest(rating=1, feedback="useful"),
        storage=storage,
        user=None,
    )


async def _claim(storage, worker):
    return await storage.update_memory_metadata(
        JOB,
        {"metadata": {"job_status": "running", "job_claimed_by": worker}},
        if_metadata={"job_status": "pending"},
    )


@pytest.mark.asyncio
async def test_rating_does_not_undo_a_claim_made_after_its_read(storage, monkeypatch):
    async def claim():
        ok, msg = await _claim(storage, "worker-a")
        assert ok, msg

    _after_the_read(storage, monkeypatch, claim)

    assert (await _rate(storage)).success is True

    metadata = (await storage.get_by_hash(JOB)).metadata
    assert (metadata["job_status"], metadata["job_claimed_by"]) == (
        "running",
        "worker-a",
    )
    second_claim, _ = await _claim(storage, "worker-b")
    assert second_claim is False


@pytest.mark.asyncio
async def test_every_rating_field_is_stored(storage):
    await _rate(storage)

    metadata = (await storage.get_by_hash(JOB)).metadata
    expected = {
        "job_status": "pending",
        "user_rating": 1,
        "user_feedback": "useful",
        "computed_quality": 0.7,
        "quality_score": 0.9,
    }
    assert {key: metadata.get(key) for key in expected} == expected
    assert metadata["user_rating_timestamp"] > 0
    assert [r["rating"] for r in metadata["rating_history"]] == [1]


@pytest.mark.asyncio
async def test_a_rating_that_was_not_stored_is_not_reported_as_success(
    storage, monkeypatch
):
    async def delete():
        ok, msg = await storage.delete(JOB)
        assert ok, msg

    _after_the_read(storage, monkeypatch, delete)

    with pytest.raises(HTTPException) as error:
        await _rate(storage)
    assert error.value.status_code == 500
