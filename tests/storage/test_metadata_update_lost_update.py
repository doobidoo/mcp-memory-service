"""An ordinary metadata update must not write back a state it read earlier (#2269).

``update_memory_metadata`` used to read the row in one database step and write
the whole metadata JSON back in a second one. A writer that read before another
one committed, and wrote after it, undid that change: a job already claimed
went back to ``pending`` and a second worker claimed it too.
"""

import json
import sqlite3
import threading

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
        "SELECT COUNT(*) FROM sync_events "
        "WHERE op = 'update_metadata' AND content_hash = ?",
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
        "job_status": "running",
        "job_claimed_by": "worker-a",
        "quality_score": 0.7,
    }


@pytest.mark.asyncio
async def test_second_claim_is_refused_after_an_overlapping_score_update(
    storage, monkeypatch
):
    from mcp_memory_service.storage.preconditions import parse_failure

    h = await _store_job(storage)

    async def claim(worker="worker-a"):
        return await storage.update_memory_metadata(
            h, _claim_by(worker), if_metadata=PENDING
        )

    first, message = await _score_while(storage, monkeypatch, h, claim)
    second, refusal = await claim("worker-b")

    assert first, message
    assert not second
    assert parse_failure(refusal) == {"job_status": "running"}
    assert _metadata(storage, h) == {
        "job_status": "running",
        "job_claimed_by": "worker-a",
        "quality_score": 0.7,
    }


def _claim_through(connection, content_hash):
    connection.execute(
        "UPDATE memories SET metadata = ? WHERE content_hash = ?",
        (json.dumps(_claim_by("worker-a")["metadata"]), content_hash),
    )


@pytest.mark.asyncio
async def test_another_process_cannot_claim_between_the_read_and_the_write(
    storage, monkeypatch
):
    """The write lock is held from the read on, for other connections as well."""
    h = await _store_job(storage)
    other = sqlite3.connect(storage.db_path, timeout=0, check_same_thread=False)
    parse = storage._safe_json_loads
    refused = []

    def claim_after_the_read(raw, context=""):
        # Parsing the stored metadata is the first thing done with the row read.
        try:
            _claim_through(other, h)
            other.commit()
        except sqlite3.OperationalError as e:
            other.rollback()
            refused.append(str(e))
        return parse(raw, context)

    monkeypatch.setattr(storage, "_safe_json_loads", claim_after_the_read)
    ok, message = await storage.update_memory_metadata(h, dict(SCORE))
    other.close()

    assert ok, message
    assert refused == ["database is locked"]
    assert _metadata(storage, h) == {**PENDING, **SCORE}


def _claim_commits_once_the_update_is_locked_out(storage, monkeypatch, content_hash):
    """Another process claimed the job but commits once the update hit its lock."""
    storage.conn.execute("PRAGMA busy_timeout = 0")
    other = sqlite3.connect(storage.db_path, check_same_thread=False)
    _claim_through(other, content_hash)
    run = storage._run_in_thread
    locked = []

    async def commit_when_locked(operation, *args):
        try:
            return await run(operation, *args)
        except sqlite3.OperationalError as e:
            locked.append(str(e))
            assert not storage.conn.in_transaction
            other.commit()
            other.close()
            raise

    monkeypatch.setattr(storage, "_run_in_thread", commit_when_locked)
    return locked


@pytest.mark.asyncio
async def test_a_retry_after_a_locked_database_reads_the_row_again(
    storage, monkeypatch
):
    h = await _store_job(storage)
    events_before = _update_events(storage, h)
    locked = _claim_commits_once_the_update_is_locked_out(storage, monkeypatch, h)

    ok, message = await storage.update_memory_metadata(h, dict(SCORE))

    assert ok, message
    assert locked == ["database is locked"]
    assert _metadata(storage, h) == {
        "job_status": "running",
        "job_claimed_by": "worker-a",
        "quality_score": 0.7,
    }
    assert _update_events(storage, h) == events_before + 1


@pytest.mark.asyncio
async def test_a_retried_claim_is_refused_with_the_current_values(storage, monkeypatch):
    from mcp_memory_service.storage.preconditions import parse_failure

    h = await _store_job(storage)
    events_before = _update_events(storage, h)
    locked = _claim_commits_once_the_update_is_locked_out(storage, monkeypatch, h)

    ok, message = await storage.update_memory_metadata(
        h, _claim_by("worker-b"), if_metadata=PENDING
    )

    assert not ok
    assert locked == ["database is locked"]
    assert parse_failure(message) == {"job_status": "running"}
    assert _metadata(storage, h)["job_claimed_by"] == "worker-a"
    assert _update_events(storage, h) == events_before
    assert not storage.conn.in_transaction


@pytest.mark.asyncio
async def test_an_update_waits_for_the_lock_of_another_process(storage, monkeypatch):
    """``busy_timeout`` must cover the update: no failed attempt, no retry delay."""
    h = await _store_job(storage)
    storage.conn.execute("PRAGMA busy_timeout = 20000")
    other = sqlite3.connect(storage.db_path, check_same_thread=False)
    _claim_through(other, h)
    run = storage._run_in_thread
    locked = []

    async def note_lock_errors(operation, *args):
        try:
            return await run(operation, *args)
        except sqlite3.OperationalError as e:
            locked.append(str(e))
            raise

    monkeypatch.setattr(storage, "_run_in_thread", note_lock_errors)
    release = threading.Timer(0.3, other.commit)
    release.start()
    ok, message = await storage.update_memory_metadata(h, dict(SCORE))
    release.join()
    other.close()

    assert ok, message
    assert locked == []
    assert _metadata(storage, h)["job_claimed_by"] == "worker-a"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "updates, expected",
    [
        ({"tags": "job"}, "Tags must be provided as a list of strings"),
        ({"metadata": ["x"]}, "Metadata must be provided as a dictionary"),
    ],
)
async def test_refused_updates_write_nothing_and_leave_no_transaction(
    storage, updates, expected
):
    h = await _store_job(storage)
    events_before = _update_events(storage, h)

    assert await storage.update_memory_metadata(h, {**SCORE, **updates}) == (
        False,
        expected,
    )
    missing = await storage.update_memory_metadata("0" * 64, updates)

    assert missing == (False, f"Memory with hash {'0' * 64} not found")
    assert _metadata(storage, h) == PENDING
    assert _update_events(storage, h) == events_before
    assert not storage.conn.in_transaction


@pytest.mark.asyncio
async def test_a_refused_update_leaves_an_open_transaction_to_its_owner(storage):
    """``store()`` keeps a transaction open across database steps on this connection."""
    h = await _store_job(storage)
    storage.conn.execute("BEGIN")
    storage.conn.execute(
        "UPDATE memories SET tags = 'uncommitted' WHERE content_hash = ?", (h,)
    )

    ok, _ = await storage.update_memory_metadata(h, {"tags": "job"})

    assert not ok
    assert storage.conn.in_transaction
    storage.conn.rollback()
    assert storage.conn.execute("SELECT tags FROM memories").fetchone()[0] == "job"


@pytest.mark.asyncio
async def test_a_failed_event_append_releases_the_write_lock(storage, monkeypatch):
    h = await _store_job(storage)

    def fail(*args, **kwargs):
        raise RuntimeError("event log is full")

    monkeypatch.setattr(storage, "_append_sync_event", fail)

    ok, message = await storage.update_memory_metadata(h, dict(SCORE))

    assert not ok
    assert "event log is full" in message
    assert not storage.conn.in_transaction
    assert _metadata(storage, h) == PENDING
