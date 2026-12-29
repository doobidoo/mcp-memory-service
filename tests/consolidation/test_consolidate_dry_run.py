"""memory_consolidate action=run with dry_run=true previews forgetting (#2271).

Driven through the real tool handler, the real DreamInspiredConsolidator and the
real sqlite-vec storage. A dry run must leave the database and the consolidation
archive exactly as they were, and a real run right after it must archive, compress
or delete exactly the memories the dry run named.
"""

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlite_vec

from mcp_memory_service.consolidation import consolidator as consolidator_module
from mcp_memory_service.consolidation.consolidator import DreamInspiredConsolidator
from mcp_memory_service.consolidation.run_tracker import RunTracker
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server.handlers import consolidation as handlers
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

DUPLICATE = (
    "The nightly backup job copies the database to the object store and keeps "
    "fourteen daily snapshots before the oldest one is pruned automatically."
)
# (content, days old, tags, metadata, memory type): what the forgetting engine
# decides for each is left to it; the test needs a mix that covers its three actions.
OLD_MEMORIES = [
    (DUPLICATE, 420, ["ops"], {}, "observation"),
    (DUPLICATE + " Checked again in March.", 410, ["ops"], {}, "observation"),
    ("Scratch note for the release checklist, drop after the release.", 500,
     ["temporary"], {}, "observation"),
    ("ok", 450, ["misc"], {}, "observation"),
    ("The team agreed to keep API versions for two major releases after "
     "deprecation. The architecture decision record documents it. Clients get a "
     "warning header first. The gateway team removes the old version.", 400,
     ["architecture"], {"computed_quality": 0.9}, "decision"),
    ("A memory nobody should forget, kept by its protection tag.", 800,
     ["critical"], {}, "observation"),
]
RECENT = "Today the staging cluster was upgraded to the new Postgres minor release."


def _memory(content, days_old, tags, metadata, memory_type):
    ts = (datetime.now(timezone.utc) - timedelta(days=days_old)).timestamp()
    return Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=tags,
        memory_type=memory_type,
        metadata=dict(metadata),
        created_at=ts,
        updated_at=ts,
    )


def _dump(db_file):
    """Every row of every table, as SQL: equal dumps mean an unchanged database."""
    conn = sqlite3.connect(db_file)
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        return list(conn.iterdump())
    finally:
        conn.close()


def _archive_files(archive):
    return sorted(str(p.relative_to(archive)) for p in Path(archive).rglob("*")
                  if p.is_file())


def _hashes_in_forgetting_log(archive):
    log = Path(archive) / "metadata" / "forgetting_log.jsonl"
    if not log.exists():
        return set()
    return {json.loads(line)["memory_hash"] for line in log.read_text().splitlines()}


@pytest.fixture
async def server(temp_db_path, consolidation_config, monkeypatch):
    monkeypatch.setattr(handlers, "CONSOLIDATION_ENABLED", True)
    db_file = os.path.join(temp_db_path, "dry_run.db")
    storage = SqliteVecMemoryStorage(db_file)
    await storage.initialize()
    for args in OLD_MEMORIES + [(RECENT, 1, ["infra"], {}, "observation")]:
        success, message = await storage.store(_memory(*args),
                                               skip_semantic_dedup=True)
        assert success, message
    try:
        yield SimpleNamespace(
            storage=storage,
            consolidator=DreamInspiredConsolidator(storage, consolidation_config),
            db_file=db_file,
            archive=consolidation_config.archive_location,
        )
    finally:
        await storage.close()


async def _run(server, **arguments):
    return await handlers.handle_memory_consolidate(
        server, {"action": "run", "time_horizon": "monthly", **arguments}
    )


async def _stored_hashes(storage):
    return {m.content_hash for m in await storage.get_all_memories()}


@pytest.mark.asyncio
async def test_dry_run_changes_nothing_and_names_what_a_run_then_touches(server):
    db_before = _dump(server.db_file)
    archive_before = _archive_files(server.archive)
    hashes_before = await _stored_hashes(server.storage)

    response = await _run(server, dry_run=True)
    plan = json.loads(response[0].text)

    assert plan["dry_run"] is True
    assert plan["time_horizon"] == "monthly"
    forgetting = plan["phases"]["forgetting"]
    named = {m["content_hash"]: m["action"] for m in forgetting["memories"]}
    assert forgetting["total"] == len(named) > 0
    assert {"archived", "compressed", "deleted"} == set(named.values())
    # Phases a monthly run starts that this preview does not cover yet.
    assert "compression" in plan["not_previewed"]
    assert "forgetting" not in plan["not_previewed"]

    # Nothing was written: not the store (memories, run log, sync event log,
    # relevance scores, consolidation timestamps) and not the archive.
    assert _dump(server.db_file) == db_before
    assert _archive_files(server.archive) == archive_before

    # A real run right after touches exactly the memories the preview named.
    response = await _run(server)
    assert "Consolidation completed" in response[0].text
    gone = hashes_before - await _stored_hashes(server.storage)
    touched = gone | _hashes_in_forgetting_log(server.archive)
    assert touched == set(named)
    for content_hash, action in named.items():
        assert (content_hash in gone) == (action in {"deleted", "compressed"}), (
            content_hash, action)


@pytest.mark.asyncio
async def test_memory_that_compression_would_not_change_is_skipped(server):
    memory = _memory(
        "The team agreed to keep API versions for two major releases after "
        "deprecation, documented in the architecture decision record.", 400,
        ["architecture"], {"computed_quality": 0.9}, "decision",
    )
    assert (await server.storage.store(memory, skip_semantic_dedup=True))[0]

    plan = json.loads((await _run(server, dry_run=True))[0].text)
    named = {m["content_hash"] for m in plan["phases"]["forgetting"]["memories"]}
    assert memory.content_hash not in named

    await _run(server)
    kept = await server.storage.get_by_hash(memory.content_hash)
    assert kept.content == memory.content
    assert kept.tags == ["architecture"]
    assert memory.content_hash not in _hashes_in_forgetting_log(server.archive)


@pytest.mark.asyncio
async def test_dry_run_caps_the_listed_hashes_and_keeps_the_total(server, monkeypatch):
    full = json.loads((await _run(server, dry_run=True))[0].text)
    total = full["phases"]["forgetting"]["total"]
    assert total >= 2

    monkeypatch.setattr(consolidator_module, "DRY_RUN_HASH_LIMIT", 1)
    capped = json.loads((await _run(server, dry_run=True))[0].text)
    forgetting = capped["phases"]["forgetting"]
    assert forgetting["total"] == total
    assert forgetting["memories"] == full["phases"]["forgetting"]["memories"][:1]


@pytest.mark.asyncio
async def test_dry_run_must_be_a_boolean(server):
    db_before = _dump(server.db_file)
    response = await _run(server, dry_run="yes")
    assert response[0].text == "Error: dry_run must be a boolean"
    assert _dump(server.db_file) == db_before


@pytest.mark.asyncio
async def test_dry_run_on_a_horizon_without_forgetting_previews_no_phase(server):
    db_before = _dump(server.db_file)
    response = await handlers.handle_memory_consolidate(
        server, {"action": "run", "time_horizon": "weekly", "dry_run": True}
    )
    plan = json.loads(response[0].text)
    assert plan["phases"] == {}
    assert plan["memories_processed"] == 1
    assert _dump(server.db_file) == db_before


def _tracker_rows(path):
    if not path.exists():
        return None
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT * FROM consolidation_runs").fetchall()
    except sqlite3.OperationalError:
        return "no table"
    finally:
        conn.close()


async def _incremental(server, **arguments):
    return await handlers.handle_consolidate_memories(
        server, {"time_horizon": "incremental", **arguments}
    )


@pytest.mark.asyncio
async def test_incremental_dry_run_after_a_restart_reads_the_saved_progress(
    temp_db_path, consolidation_config, monkeypatch
):
    """A fresh process has no run tracker yet; the preview must still use the
    last recorded incremental run, as the real run does, and change nothing."""
    monkeypatch.setattr(handlers, "CONSOLIDATION_ENABLED", True)
    storage = SqliteVecMemoryStorage(os.path.join(temp_db_path, "incr.db"))
    await storage.initialize()
    try:
        for i, days_old in enumerate((3, 3.5, 4)):
            success, message = await storage.store(
                _memory(f"Backlog note {i} about the deploy pipeline and its retries.",
                        days_old, ["ops"], {}, "observation"),
                skip_semantic_dedup=True,
            )
            assert success, message
        tracker_db = Path(temp_db_path) / "consolidation_runs.db"
        await RunTracker(tracker_db).record_run("incremental", 0)
        five_days_ago = datetime.now(timezone.utc) - timedelta(days=5)
        conn = sqlite3.connect(tracker_db)
        conn.execute("UPDATE consolidation_runs SET last_run_at = ?",
                     (five_days_ago.isoformat(),))
        conn.commit()
        conn.close()
        rows_before = _tracker_rows(tracker_db)

        server = SimpleNamespace(
            storage=storage,
            consolidator=DreamInspiredConsolidator(storage, consolidation_config),
        )
        plan = json.loads((await _incremental(server, dry_run=True))[0].text)
        assert _tracker_rows(tracker_db) == rows_before

        report = (await _incremental(server))[0].text
        assert "Memories Processed: 3" in report
        assert plan["memories_processed"] == 3
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tracker_state", ["no file", "no table"])
async def test_incremental_dry_run_without_saved_progress_creates_nothing(
    server, tracker_state
):
    tracker_db = Path(server.db_file).parent / "consolidation_runs.db"
    if tracker_state == "no table":
        sqlite3.connect(tracker_db).close()
    before = _tracker_rows(tracker_db)

    plan = json.loads((await _incremental(server, dry_run=True))[0].text)

    # Bootstrap window, as a first real run: the one memory from yesterday is
    # just outside 24h, so nothing is selected.
    assert plan["memories_processed"] == 0
    assert _tracker_rows(tracker_db) == before


@pytest.mark.asyncio
async def test_incremental_dry_run_in_the_same_process_after_a_run(server):
    await _incremental(server)
    plan = json.loads((await _incremental(server, dry_run=True))[0].text)
    assert plan["memories_processed"] == 0
