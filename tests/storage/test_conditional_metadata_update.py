"""Conditional metadata update: ``if_metadata`` on update_memory_metadata (#2269).

The update applies only while the named metadata keys still hold the expected
values. The check and the write happen under one write lock, so two callers that
both expect ``job_status == "pending"`` cannot both claim the job.
"""

import asyncio
import json
import os
import shutil
import tempfile

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata
from mcp_memory_service.storage.hybrid import HybridMemoryStorage
from mcp_memory_service.storage.preconditions import (
    PRECONDITION_FAILED,
    UNSUPPORTED_MESSAGE,
    failure_message,
    parse_failure,
    validate_if_metadata,
)
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

os.environ["MCP_MEMORY_ALLOW_HASH_EMBEDDINGS"] = "1"


@pytest_asyncio.fixture
async def storage(monkeypatch):
    monkeypatch.setenv("MCP_SEMANTIC_DEDUP_ENABLED", "false")
    # The event log is what other nodes replay; the tests assert on it.
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    d = tempfile.mkdtemp(prefix="mcp-test-conditional-update-")
    s = SqliteVecMemoryStorage(os.path.join(d, "test.db"))
    await s.initialize()
    yield s
    await s.close()
    shutil.rmtree(d, ignore_errors=True)


async def _store(storage, content, metadata=None, store=None):
    m = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=["job"],
        metadata=dict(metadata or {}),
    )
    scope = {} if store is None else {"store": store}
    ok, msg = await storage.store(m, skip_semantic_dedup=True, **scope)
    assert ok, msg
    return m.content_hash


def _metadata(storage, content_hash):
    raw = storage.conn.execute(
        "SELECT metadata FROM memories WHERE content_hash = ?", (content_hash,)
    ).fetchone()[0]
    return json.loads(raw) if raw else {}


def _update_events(storage, content_hash):
    return storage.conn.execute(
        "SELECT COUNT(*) FROM sync_events "
        "WHERE op = 'update_metadata' AND content_hash = ?",
        (content_hash,),
    ).fetchone()[0]


CLAIM = {"metadata": {"job_status": "running", "job_claimed_by": "worker-a"}}


@pytest.mark.asyncio
async def test_applies_when_the_state_matches(storage):
    h = await _store(storage, "Build the nightly report.", {"job_status": "pending"})

    ok, msg = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": "pending"}
    )

    assert ok, msg
    assert _metadata(storage, h)["job_status"] == "running"
    assert _metadata(storage, h)["job_claimed_by"] == "worker-a"


@pytest.mark.asyncio
async def test_failed_precondition_changes_nothing_and_reports_current_values(storage):
    h = await _store(
        storage,
        "Rotate the logs.",
        {"job_status": "running", "job_claimed_by": "worker-b"},
    )
    events_before = _update_events(storage, h)

    ok, msg = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": "pending", "job_claimed_by": None}
    )

    assert not ok
    assert parse_failure(msg) == {"job_status": "running", "job_claimed_by": "worker-b"}
    assert _metadata(storage, h)["job_claimed_by"] == "worker-b"
    # Nothing happened, so nothing is replicated.
    assert _update_events(storage, h) == events_before


@pytest.mark.asyncio
async def test_an_applied_update_is_logged_once(storage):
    h = await _store(storage, "Sweep the cache.", {"job_status": "pending"})
    events_before = _update_events(storage, h)

    ok, _ = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": "pending"}
    )

    assert ok
    assert _update_events(storage, h) == events_before + 1


@pytest.mark.asyncio
async def test_two_concurrent_claims_apply_exactly_once(storage):
    h = await _store(storage, "Reindex the archive.", {"job_status": "pending"})

    async def claim(worker):
        return await storage.update_memory_metadata(
            h,
            {"metadata": {"job_status": "running", "job_claimed_by": worker}},
            if_metadata={"job_status": "pending"},
        )

    results = await asyncio.gather(*(claim(f"worker-{n}") for n in range(8)))

    refusals = [parse_failure(msg) for ok, msg in results if not ok]
    assert refusals == [{"job_status": "running"}] * 7
    winner = [ok for ok, _ in results].index(True)
    assert _metadata(storage, h)["job_claimed_by"] == f"worker-{winner}"


@pytest.mark.asyncio
async def test_null_matches_an_absent_key_only(storage):
    absent = await _store(storage, "No claim yet.", {"job_status": "pending"})
    present = await _store(
        storage,
        "Already claimed.",
        {"job_status": "pending", "job_claimed_by": "worker-b"},
    )

    ok_absent, _ = await storage.update_memory_metadata(
        absent, CLAIM, if_metadata={"job_claimed_by": None}
    )
    ok_present, msg = await storage.update_memory_metadata(
        present, CLAIM, if_metadata={"job_claimed_by": None}
    )

    assert ok_absent
    assert not ok_present
    assert parse_failure(msg) == {"job_claimed_by": "worker-b"}


@pytest.mark.asyncio
async def test_types_are_compared_strictly(storage):
    h = await _store(
        storage,
        "Typed fields.",
        {"attempts": 1, "urgent": True, "label": "1", "ratio": 0.5},
    )

    async def attempt(condition):
        ok, _ = await storage.update_memory_metadata(
            h, {"metadata": {"touched": True}}, if_metadata=condition
        )
        return ok

    assert not await attempt({"attempts": "1"})
    assert not await attempt({"attempts": True})
    assert not await attempt({"urgent": 1})
    assert not await attempt({"label": 1})
    assert not await attempt({"urgent": False})
    assert await attempt({"attempts": 1, "urgent": True, "label": "1", "ratio": 0.5})


@pytest.mark.asyncio
async def test_keys_with_dots_and_spaces_are_literal(storage):
    odd = {
        "a.b": "x",
        "two words": "y",
        "\u00e9tat": "z",
        'quo"te': "q",
        "back\\slash": "b",
        "big": 2**70,
    }
    h = await _store(storage, "Odd keys.", odd)

    ok, msg = await storage.update_memory_metadata(
        h, {"metadata": {"seen": True}}, if_metadata=odd
    )
    absent, _ = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"\u00e9tat": None}
    )

    assert ok, msg
    assert not absent


@pytest.mark.asyncio
async def test_keys_stay_visible_when_the_metadata_holds_nan(storage):
    """Python writes and reads NaN; SQLite's JSON functions reject the whole text."""
    h = await _store(
        storage, "NaN score.", {"job_claimed_by": "worker-b", "score": float("nan")}
    )

    ok, msg = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"job_claimed_by": None, "score": 1}
    )

    assert not ok
    assert parse_failure(msg) == {"job_claimed_by": "worker-b", "score": "NaN"}
    assert (
        await storage.update_memory_metadata(
            h, CLAIM, if_metadata={"job_claimed_by": "worker-b"}
        )
    )[0]


@pytest.mark.asyncio
async def test_missing_memory_is_still_not_found(storage):
    ok, msg = await storage.update_memory_metadata(
        "0" * 64, CLAIM, if_metadata={"job_status": "pending"}
    )

    assert not ok
    assert "not found" in msg
    assert parse_failure(msg) is None


@pytest.mark.asyncio
async def test_store_confinement_still_holds_with_a_precondition(storage):
    h = await _store(storage, "A job in store b.", {"job_status": "pending"}, store="b")

    ok, msg = await storage.update_memory_metadata(
        h, CLAIM, store="a", if_metadata={"job_status": "pending"}
    )

    # Another store's memory is not found; its state is not disclosed.
    assert not ok
    assert "not found" in msg
    assert parse_failure(msg) is None
    assert _metadata(storage, h)["job_status"] == "pending"


@pytest.mark.asyncio
async def test_an_update_cannot_move_a_memory_into_another_store(storage):
    """Trust in a job comes from its store, so updates must not write ``store``."""
    h = await _store(
        storage, "A note in store a.", {"job_status": "pending"}, store="a"
    )

    ok, _ = await storage.update_memory_metadata(
        h, {"store": "jobs", "metadata": {"store": "jobs"}}, store="a"
    )

    assert ok
    assert (
        storage.conn.execute(
            "SELECT store FROM memories WHERE content_hash = ?", (h,)
        ).fetchone()[0]
        == "a"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "condition",
    [
        {},
        [],
        "job_status=pending",
        {"job_status": ["pending"]},
        {"job_status": {"eq": "pending"}},
        {"": "x"},
        {"ratio": float("nan")},
        {f"k{n}": n for n in range(21)},
    ],
)
async def test_malformed_preconditions_are_refused_before_any_write(storage, condition):
    h = await _store(storage, "Guarded.", {"job_status": "pending"})

    ok, msg = await storage.update_memory_metadata(h, CLAIM, if_metadata=condition)

    assert not ok
    assert "if_metadata" in msg
    assert validate_if_metadata(condition) == msg
    assert _metadata(storage, h) == {"job_status": "pending"}


@pytest.mark.asyncio
async def test_unreadable_stored_metadata_counts_as_no_keys(storage):
    h = await _store(storage, "Damaged metadata.", {"job_status": "pending"})
    storage.conn.execute(
        "UPDATE memories SET metadata = ? WHERE content_hash = ?", ("{not json", h)
    )
    storage.conn.commit()

    ok_value, msg = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": "pending"}
    )
    assert not ok_value
    assert parse_failure(msg) == {"job_status": None}

    ok_absent, _ = await storage.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": None}
    )
    assert ok_absent


@pytest.mark.asyncio
async def test_ordinary_updates_are_unchanged(storage):
    h = await _store(storage, "Plain update.", {"job_status": "pending"})

    ok, msg = await storage.update_memory_metadata(h, {"metadata": {"note": "x"}})

    assert ok
    assert msg.startswith("Updated fields:")


def test_failure_message_round_trip():
    assert parse_failure(failure_message({"a": 1, "b": None})) == {"a": 1, "b": None}
    assert parse_failure("Memory with hash abc not found") is None
    assert parse_failure(None) is None


# ---------------------------------------------------------------- hybrid


class _SyncQueue:
    def __init__(self):
        self.operations = []

    async def enqueue_operation(self, operation):
        self.operations.append(operation)


def _hybrid(primary):
    hybrid = HybridMemoryStorage.__new__(HybridMemoryStorage)
    hybrid.primary = primary
    hybrid.sync_service = _SyncQueue()
    hybrid._sync_paused = False
    return hybrid


@pytest.mark.asyncio
async def test_hybrid_decides_in_the_primary_and_queues_only_applied_updates(storage):
    h = await _store(storage, "Hybrid job.", {"job_status": "pending"})
    hybrid = _hybrid(storage)

    won = await hybrid.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": "pending"}
    )
    lost = await hybrid.update_memory_metadata(
        h, CLAIM, if_metadata={"job_status": "pending"}
    )

    assert won[0]
    assert not lost[0]
    assert parse_failure(lost[1]) == {"job_status": "running"}
    # The secondary replays the outcome; it never re-evaluates the check.
    assert len(hybrid.sync_service.operations) == 1
    assert not hasattr(hybrid.sync_service.operations[0], "if_metadata")


# ---------------------------------------------------------------- other backends


@pytest.mark.asyncio
async def test_cloudflare_refuses_instead_of_updating_unconditionally():
    from mcp_memory_service.storage.cloudflare import CloudflareStorage

    backend = CloudflareStorage.__new__(CloudflareStorage)

    ok, msg = await backend.update_memory_metadata(
        "abc", CLAIM, if_metadata={"job_status": "pending"}
    )

    assert (ok, msg) == (False, UNSUPPORTED_MESSAGE)


@pytest.mark.asyncio
async def test_remote_http_refuses_instead_of_updating_unconditionally():
    from mcp_memory_service.storage.remote_http import RemoteHTTPStorage

    backend = RemoteHTTPStorage.__new__(RemoteHTTPStorage)
    backend._refuses_store = lambda store, operation: False

    ok, msg = await backend.update_memory_metadata(
        "abc", CLAIM, if_metadata={"job_status": "pending"}
    )

    assert (ok, msg) == (False, UNSUPPORTED_MESSAGE)


@pytest.mark.asyncio
async def test_milvus_refuses_instead_of_updating_unconditionally():
    pytest.importorskip("pymilvus")
    from mcp_memory_service.storage.milvus import MilvusMemoryStorage

    backend = MilvusMemoryStorage.__new__(MilvusMemoryStorage)

    ok, msg = await backend.update_memory_metadata(
        "abc", CLAIM, if_metadata={"job_status": "pending"}
    )

    assert (ok, msg) == (False, UNSUPPORTED_MESSAGE)


# ---------------------------------------------------------------- memory_update tool


class _Server:
    def __init__(self, storage):
        self.storage = storage

    async def _ensure_storage_initialized(self):
        return self.storage


def _outcome(result):
    """The JSON on the last line of a conditional update's result."""
    return json.loads(result[0].text.splitlines()[-1])


@pytest.mark.asyncio
async def test_tool_reports_applied_then_precondition_failed(storage):
    h = await _store(storage, "Tool job.", {"job_status": "pending"})
    arguments = {
        "content_hash": h,
        "updates": CLAIM,
        "if_metadata": {"job_status": "pending"},
    }

    first = await handle_update_memory_metadata(_Server(storage), dict(arguments))
    second = await handle_update_memory_metadata(_Server(storage), dict(arguments))

    assert _outcome(first) == {"applied": True}
    assert first[0].text.startswith("Successfully updated memory metadata.")
    # The loser of a race gets a normal result, not a tool error.
    assert _outcome(second) == {
        "applied": False,
        "reason": PRECONDITION_FAILED,
        "current": {"job_status": "running"},
    }


@pytest.mark.asyncio
async def test_tool_says_when_a_conditional_update_dropped_new_content(storage):
    h = await _store(storage, "Job with new text.", {"job_status": "pending"})

    result = await handle_update_memory_metadata(
        _Server(storage),
        {
            "content_hash": h,
            "updates": {**CLAIM, "content": "New text."},
            "if_metadata": {"job_status": "pending"},
        },
    )

    assert "content was not changed" in result[0].text
    assert _outcome(result) == {"applied": True}


@pytest.mark.asyncio
async def test_tool_rejects_precondition_with_versioned_update(storage):
    h = await _store(storage, "Versioned and conditional.", {"job_status": "pending"})

    result = await handle_update_memory_metadata(
        _Server(storage),
        {
            "content_hash": h,
            "updates": {"content": "New text."},
            "versioned": True,
            "if_metadata": {"job_status": "pending"},
        },
    )

    assert "cannot be combined with versioned=true" in result[0].text
    assert storage.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1


@pytest.mark.asyncio
async def test_tool_rejects_malformed_precondition(storage):
    h = await _store(storage, "Malformed.", {"job_status": "pending"})

    result = await handle_update_memory_metadata(
        _Server(storage),
        {
            "content_hash": h,
            "updates": CLAIM,
            "if_metadata": {"job_status": ["pending"]},
        },
    )

    assert result[0].text.startswith("Error: if_metadata value")
    assert _metadata(storage, h) == {"job_status": "pending"}


@pytest.mark.asyncio
async def test_tool_reports_unsupported_backend_without_an_outcome_line():
    class _Refusing:
        async def update_memory_metadata(self, **kwargs):
            assert kwargs["if_metadata"] == {"job_status": "pending"}
            return False, UNSUPPORTED_MESSAGE

    result = await handle_update_memory_metadata(
        _Server(_Refusing()),
        {
            "content_hash": "abc",
            "updates": CLAIM,
            "if_metadata": {"job_status": "pending"},
        },
    )

    assert result[0].text == f"Failed to update memory metadata: {UNSUPPORTED_MESSAGE}"


@pytest.mark.asyncio
async def test_tool_does_not_pass_the_argument_for_ordinary_updates():
    class _Legacy:
        """A backend written before if_metadata existed."""

        async def update_memory_metadata(
            self, content_hash, updates, preserve_timestamps=True
        ):
            return True, "updated"

    result = await handle_update_memory_metadata(
        _Server(_Legacy()), {"content_hash": "abc", "updates": {"tags": ["t"]}}
    )

    assert result[0].text == "Successfully updated memory metadata. updated"
