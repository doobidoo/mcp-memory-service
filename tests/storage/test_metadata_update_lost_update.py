"""An ordinary metadata update must not write back a state it read earlier (#2269).

``update_memory_metadata`` used to read the row in one database step and write
the whole metadata JSON back in a second one. A writer that read before another
one committed, and wrote after it, undid that change: a job already claimed
went back to ``pending`` and a second worker claimed it too.
"""

import json
import sqlite3

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

PENDING = {"job_status": "pending"}
SCORE = {"quality_score": 0.7}


def _claim_by(worker):
    return {"metadata": {"job_status": "running", "job_claimed_by": worker}}


@pytest_asyncio.fixture
async def storage(tmp_path, monkeypatch):
    # The event log is what other nodes replay; the tests assert on it.
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    s = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await s.initialize()
    yield s
    await s.close()


async def _store_job(storage):
    content = "Build the nightly report."
    job = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=["job"],
        metadata=dict(PENDING),
    )
    ok, msg = await storage.store(job, skip_semantic_dedup=True)
    assert ok, msg
    return job.content_hash


def _metadata(storage, content_hash):
    row = storage.conn.execute(
        "SELECT metadata FROM memories WHERE content_hash = ?", (content_hash,)
    ).fetchone()
    return json.loads(row[0])


def _update_events(storage, content_hash):
    return storage.conn.execute(
        "SELECT COUNT(*) FROM sync_events WHERE op = 'update_metadata' AND content_hash = ?",
        (content_hash,),
    ).fetchone()[0]


async def _score_while(storage, monkeypatch, content_hash, claim):
    """Run a ``quality_score`` update and make ``claim`` after its first database step.

    That is the earliest moment another writer can get the connection lock. If
    the update reads in one step and writes in a later one, the claim lands
    between the two. If it reads and writes in one step, no such gap exists.
    """
    run_step = storage._execute_with_retry
    claims = []

    async def step_then_claim(operation, *args, **kwargs):
        result = await run_step(operation, *args, **kwargs)
        monkeypatch.setattr(storage, "_execute_with_retry", run_step)
        claims.append(await claim())
        return result

    monkeypatch.setattr(storage, "_execute_with_retry", step_then_claim)
    scored = await storage.update_memory_metadata(content_hash, dict(SCORE))
    assert scored[0], scored[1]
    assert len(claims) == 1
    return claims[0]


@pytest.mark.asyncio
async def test_ordinary_update_does_not_undo_a_claim(storage, monkeypatch):
    h = await _store_job(storage)

    async def claim():
        return await storage.update_memory_metadata(h, _claim_by("worker-a"))

    claimed, message = await _score_while(storage, monkeypatch, h, claim)

    assert claimed, message
    assert _metadata(storage, h) == {
        "job_status": "running", "job_claimed_by": "worker-a", "quality_score": 0.7,
    }


@pytest.mark.asyncio
async def test_second_claim_is_refused_after_an_overlapping_score_update(storage, monkeypatch):
    from mcp_memory_service.storage.preconditions import parse_failure

    h = await _store_job(storage)

    async def claim(worker="worker-a"):
        return await storage.update_memory_metadata(h, _claim_by(worker), if_metadata=PENDING)

    first, message = await _score_while(storage, monkeypatch, h, claim)
    second, refusal = await claim("worker-b")

    assert first, message
    assert not second
    assert parse_failure(refusal) == {"job_status": "running"}
    assert _metadata(storage, h) == {
        "job_status": "running", "job_claimed_by": "worker-a", "quality_score": 0.7,
    }


def _other_process_claims_after_the_read(storage, monkeypatch, content_hash):
    """Commit a claim through a second connection, right after the row was read.

    ``_safe_json_loads`` parses the row that was just read, before anything is
    written, so the hook sits exactly between the read and the write.
    """
    parse = storage._safe_json_loads
    reads = []

    def parse_then_claim(raw, context=""):
        reads.append(raw)
        if len(reads) == 1:
            other = sqlite3.connect(storage.db_path)
            other.execute(
                "UPDATE memories SET metadata = ? WHERE content_hash = ?",
                (json.dumps(_claim_by("worker-a")["metadata"]), content_hash),
            )
            other.commit()
            other.close()
        return parse(raw, context)

    monkeypatch.setattr(storage, "_safe_json_loads", parse_then_claim)
    return reads


@pytest.mark.asyncio
async def test_a_claim_from_another_process_makes_the_update_read_again(storage, monkeypatch):
    h = await _store_job(storage)
    events_before = _update_events(storage, h)
    reads = _other_process_claims_after_the_read(storage, monkeypatch, h)

    ok, message = await storage.update_memory_metadata(h, dict(SCORE))

    assert ok, message
    assert _metadata(storage, h) == {
        "job_status": "running", "job_claimed_by": "worker-a", "quality_score": 0.7,
    }
    # SQLite refused the stale write, and the retry merged into a fresh read.
    assert len(reads) == 2
    assert _update_events(storage, h) == events_before + 1


@pytest.mark.asyncio
async def test_a_claim_from_another_process_refuses_a_conditional_update(storage, monkeypatch):
    from mcp_memory_service.storage.preconditions import parse_failure

    h = await _store_job(storage)
    events_before = _update_events(storage, h)
    _other_process_claims_after_the_read(storage, monkeypatch, h)

    ok, message = await storage.update_memory_metadata(h, _claim_by("worker-b"), if_metadata=PENDING)

    assert not ok
    assert parse_failure(message) == {"job_status": "running"}
    assert _metadata(storage, h)["job_claimed_by"] == "worker-a"
    assert _update_events(storage, h) == events_before
    assert not storage.conn.in_transaction


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "updates, expected",
    [
        ({"tags": "job"}, "Tags must be provided as a list of strings"),
        ({"metadata": ["x"]}, "Metadata must be provided as a dictionary"),
    ],
)
async def test_refused_updates_write_nothing_and_leave_no_transaction(storage, updates, expected):
    h = await _store_job(storage)
    events_before = _update_events(storage, h)

    assert await storage.update_memory_metadata(h, {**SCORE, **updates}) == (False, expected)
    missing = await storage.update_memory_metadata("0" * 64, updates)

    assert missing == (False, f"Memory with hash {'0' * 64} not found")
    assert _metadata(storage, h) == PENDING
    assert _update_events(storage, h) == events_before
    assert not storage.conn.in_transaction
