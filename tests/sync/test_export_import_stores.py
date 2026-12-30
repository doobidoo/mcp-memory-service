"""The export/import round trip keeps every store and counts only what the storage accepted (#1520).

Before the fix, ``MemoryExporter`` read only the ``default`` store and ``MemoryImporter``
ignored the ``(success, message)`` that ``store()`` returns, so a round trip could lose
memories while reporting success.
"""
import hashlib
import json
import logging
import os
import sqlite3
import stat
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest
import pytest_asyncio

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.sync.exporter import MemoryExporter
from mcp_memory_service.sync.importer import MemoryImporter


def _memory(content: str) -> Memory:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return Memory(content=content, content_hash=content_hash, tags=["__test__"])


@pytest_asyncio.fixture
async def source(temp_db_path):
    storage = SqliteVecMemoryStorage(str(Path(temp_db_path) / "source.db"))
    await storage.initialize()
    try:
        yield storage
    finally:
        await storage.close()


@pytest_asyncio.fixture
async def target(temp_db_path):
    storage = SqliteVecMemoryStorage(str(Path(temp_db_path) / "target.db"))
    await storage.initialize()
    # The test environment turns semantic deduplication off (tests/conftest.py). Turn it on
    # for the importing database, with a threshold that makes every memory stored inside the
    # time window a duplicate of the one before it, whatever embedding backend this
    # environment has: the point is whether the importer bypasses the check, not how close
    # two sentences are for a given model.
    storage.semantic_dedup_enabled = True
    storage.semantic_dedup_threshold = -1.0
    try:
        yield storage
    finally:
        await storage.close()


async def test_round_trip_keeps_every_store_and_bypasses_semantic_dedup(source, target, temp_db_path):
    doc = _memory("Release checklist for the sync hub, kept in the docs store.")
    first = _memory("Restart the queue worker before the nightly export runs.")
    second = _memory("Restart the queue worker before the nightly export runs, then check the log.")

    ok, message = await source.store(doc, store="docs")
    assert ok, message
    ok, message = await source.store(first)
    assert ok, message
    ok, message = await source.store(second, skip_semantic_dedup=True)
    assert ok, message

    export_file = Path(temp_db_path) / "export.json"
    result = await MemoryExporter(source).export_to_json(export_file)
    assert result["exported_count"] == 3

    with open(export_file, encoding="utf-8") as f:
        records = json.load(f)["memories"]
    assert {r["content_hash"]: r["store"] for r in records} == {
        doc.content_hash: "docs",
        first.content_hash: "default",
        second.content_hash: "default",
    }

    stats = await MemoryImporter(target).import_from_json([export_file])
    assert stats["rejected"] == 0, stats["rejections"]
    assert stats["imported"] == 3

    docs_hashes = [m.content_hash for m in await target.get_all_memories(store="docs")]
    assert docs_hashes == [doc.content_hash]
    default_hashes = {m.content_hash for m in await target.get_all_memories(store="default")}
    assert default_hashes == {first.content_hash, second.content_hash}


async def test_import_counts_only_what_the_storage_accepted(target, temp_db_path):
    already_there = _memory("A memory the target database already holds.")
    ok, message = await target.store(already_there)
    assert ok, message
    doc = _memory("A memory that belongs in the docs store.")

    now = time.time()
    export_file = Path(temp_db_path) / "export.json"
    with open(export_file, "w", encoding="utf-8") as f:
        json.dump({
            "export_metadata": {"source_machine": "laptop"},
            "memories": [
                {
                    "content": memory.content, "content_hash": memory.content_hash,
                    "tags": ["__test__"], "created_at": now, "updated_at": now,
                    "memory_type": "note", "metadata": {}, "store": store,
                }
                for memory, store in ((already_there, "default"), (doc, "docs"))
            ],
        }, f)

    # deduplicate=False skips the importer's own hash check, so the duplicate reaches store(),
    # whose exact-hash check rejects it.
    stats = await MemoryImporter(target).import_from_json([export_file], deduplicate=False)

    assert stats["imported"] == 1
    assert stats["rejected"] == 1
    assert stats["rejections"][0]["content_hash"] == already_there.content_hash
    assert "Duplicate" in stats["rejections"][0]["reason"]
    assert stats["sources"]["laptop"]["rejected"] == 1
    assert [m.content_hash for m in await target.get_all_memories(store="docs")] == [doc.content_hash]


def _assert_export_unchanged(output, previous):
    assert output.read_bytes() == previous
    assert list(output.parent.iterdir()) == [output]


async def test_export_preserves_previous_file_when_database_is_locked(source, tmp_path):
    exporter = MemoryExporter(source)
    output = tmp_path / "export.json"
    assert (await exporter.export_to_json(output))["exported_count"] == 0

    ok, message = await source.store(_memory("Keep this memory across failed exports."))
    assert ok, message
    assert source.conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
    source.conn.execute("PRAGMA busy_timeout=25")
    assert (await exporter.export_to_json(output))["exported_count"] == 1
    previous = output.read_bytes()

    with closing(sqlite3.connect(source.db_path)) as locker:
        locker.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            await exporter.export_to_json(output)
        _assert_export_unchanged(output, previous)

    assert len(await source.get_all_memories()) == 1
    assert (await exporter.export_to_json(output))["exported_count"] == 1


async def _assert_cli_export_failed(source, output, patch, caplog):
    from scripts.sync import export_memories as cli

    patch.setattr(cli, "SqliteVecMemoryStorage", lambda *a, **kw: source)
    patch.setattr(sys, "argv", [
        "export_memories.py", "--db-path", str(source.db_path),
        "--output", str(output),
    ])
    caplog.clear()
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as exc:
        await cli.main()
    assert exc.value.code == 1
    assert "Starting memory export to" in caplog.text
    assert "Export failed: injected" in caplog.text


async def _assert_read_fallback(source, failure):
    if failure == "enumerate":
        assert await source.get_stores() == []
    elif failure == "second_store":
        assert await source.get_all_memories(store="docs") == []


@pytest.mark.parametrize("failure", ["enumerate", "second_store", "write"])
async def test_failed_export_keeps_previous_file(
    source, tmp_path, monkeypatch, caplog, failure
):

    for store in ("default", "docs"):
        ok, message = await source.store(_memory(f"Memory in {store}."), store=store)
        assert ok, message

    exporter = MemoryExporter(source)
    output = tmp_path / "export.json"
    assert (await exporter.export_to_json(output))["exported_count"] == 2
    previous = output.read_bytes()
    execute = source._execute_with_retry

    async def fail_read(operation, *args, **kwargs):
        if (
            failure == "enumerate" and operation.__name__ == "_get_stores"
            or failure == "second_store" and operation.__name__ == "_get_all"
            and operation.__defaults__[1] == ["docs"]
        ):
            raise sqlite3.OperationalError("injected read failure")
        return await execute(operation, *args, **kwargs)

    def fail_write(data, file, **kwargs):
        file.write("{")
        raise OSError("injected write failure")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(json, "dump", fail_write)
        else:
            patch.setattr(source, "_execute_with_retry", fail_read)

        await _assert_cli_export_failed(source, output, patch, caplog)
        _assert_export_unchanged(output, previous)
        await _assert_read_fallback(source, failure)

    assert (await exporter.export_to_json(output))["exported_count"] == 2


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permissions")
async def test_export_preserves_existing_file_mode(source, tmp_path):
    output = tmp_path / "export.json"
    exporter = MemoryExporter(source)
    await exporter.export_to_json(output)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600

    output.chmod(0o664)
    await exporter.export_to_json(output)
    assert stat.S_IMODE(output.stat().st_mode) == 0o664


async def test_export_updates_symlink_target(source, tmp_path):
    target_dir = tmp_path / "synced"
    target_dir.mkdir()
    target = target_dir / "export.json"
    exporter = MemoryExporter(source)
    await exporter.export_to_json(target)
    link = tmp_path / "export.json"
    try:
        link.symlink_to(target.relative_to(tmp_path))
    except OSError as exc:
        if os.name != "nt":
            raise
        pytest.skip(f"Symlinks unavailable: {exc}")

    memory = _memory("Export through a symbolic link.")
    ok, message = await source.store(memory)
    assert ok, message
    result = await exporter.export_to_json(link)
    assert result["exported_count"] == 1
    assert result["output_file"] == str(link)
    assert link.is_symlink()
    records = json.loads(target.read_bytes())["memories"]
    assert [record["content_hash"] for record in records] == [memory.content_hash]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires POSIX FIFO")
async def test_export_rejects_symlink_to_fifo(source, tmp_path):
    target = tmp_path / "pipe"
    os.mkfifo(target)
    link = tmp_path / "export.json"
    link.symlink_to(target)

    with pytest.raises(OSError, match="regular file"):
        await MemoryExporter(source).export_to_json(link)

    assert link.is_symlink()
    assert stat.S_ISFIFO(target.stat().st_mode)


@pytest.mark.skipif(not hasattr(os, "chown"), reason="Requires POSIX ownership")
async def test_export_preserves_group_or_keeps_previous_file(source, tmp_path, monkeypatch):
    output = tmp_path / "export.json"
    exporter = MemoryExporter(source)
    await exporter.export_to_json(output)
    other_groups = set(os.getgroups()) - {output.stat().st_gid}
    if not other_groups:
        pytest.skip("Requires a supplementary group distinct from the file's group")

    group = min(other_groups)
    os.chown(output, -1, group)
    output.chmod(0o640)
    previous_owner = output.stat().st_uid
    chown = os.chown

    def check_private_before_chown(path, uid, gid):
        assert stat.S_IMODE(Path(path).stat().st_mode) & 0o077 == 0
        chown(path, uid, gid)

    monkeypatch.setattr(os, "chown", check_private_before_chown)
    await exporter.export_to_json(output)
    assert output.stat().st_uid == previous_owner
    assert output.stat().st_gid == group
    assert stat.S_IMODE(output.stat().st_mode) == 0o640

    previous = output.read_bytes()

    def deny_chown(*args):
        raise PermissionError("injected ownership failure")

    monkeypatch.setattr(os, "chown", deny_chown)
    with pytest.raises(PermissionError, match="ownership failure"):
        await exporter.export_to_json(output)
    _assert_export_unchanged(output, previous)
    assert output.stat().st_gid == group
