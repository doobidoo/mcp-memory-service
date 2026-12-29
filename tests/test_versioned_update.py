"""Tests for update_memory_versioned (doobidoo feedback implementation)."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.utils.hashing import generate_content_hash


@pytest.fixture
def mock_storage():
    """Create a mock storage with update_memory_versioned support."""
    storage = AsyncMock()
    storage.conn = True
    storage.store = AsyncMock(return_value=(True, "Stored"))
    storage.update_memory_metadata = AsyncMock(return_value=(True, "Updated"))
    storage._execute_with_retry = AsyncMock()
    return storage


@pytest.mark.asyncio
async def test_versioned_update_happy_path(tmp_path):
    """Creates memory, versions it, verifies chain (old has superseded_by in metadata, new exists)."""
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()

    # Store original memory
    original = Memory(
        content="original content",
        content_hash=generate_content_hash("original content"),
        tags=["test"],
        memory_type="note",
    )
    ok, msg = await storage.store(original, skip_semantic_dedup=True)
    assert ok, f"Failed to store original: {msg}"

    # Perform versioned update
    success, message, new_hash = await storage.update_memory_versioned(
        content_hash=original.content_hash,
        new_content="updated content v2",
        new_tags=["test", "v2"],
        reason="test evolution",
    )
    assert success, f"Versioned update failed: {message}"
    assert new_hash is not None
    assert new_hash == generate_content_hash("updated content v2")

    # Verify old memory has superseded_by in metadata
    import json

    def _read_old():
        cursor = storage.conn.execute(
            "SELECT metadata FROM memories WHERE content_hash = ?",
            (original.content_hash,),
        )
        return cursor.fetchone()

    row = await storage._execute_with_retry(_read_old)
    assert row is not None
    metadata = json.loads(row[0]) if row[0] else {}
    assert metadata.get("superseded_by") == new_hash
    assert metadata.get("evolution_reason") == "test evolution"

    # Verify new memory exists
    def _read_new():
        cursor = storage.conn.execute(
            "SELECT content, tags FROM memories WHERE content_hash = ?",
            (new_hash,),
        )
        return cursor.fetchone()

    new_row = await storage._execute_with_retry(_read_new)
    assert new_row is not None
    assert new_row[0] == "updated content v2"

    await storage.close()


@pytest.mark.asyncio
async def test_versioned_update_unsupported_backend():
    """Mock without update_memory_versioned method returns error in handler."""
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata

    # Create a mock server with storage that lacks update_memory_versioned
    server = MagicMock()
    storage = AsyncMock()
    # Remove the method to simulate unsupported backend
    del storage.update_memory_versioned
    server._ensure_storage_initialized = AsyncMock(return_value=storage)

    result = await handle_update_memory_metadata(server, {
        "content_hash": "abc123",
        "updates": {"content": "new content"},
        "versioned": True,
    })

    assert "not supported" in result[0].text.lower()


@pytest.mark.asyncio
async def test_versioned_update_nonexistent_memory(tmp_path):
    """Hash inválido returns error."""
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()

    success, message, new_hash = await storage.update_memory_versioned(
        content_hash="nonexistent_hash_abc123",
        new_content="some new content",
    )

    assert not success
    assert "not found" in message.lower()
    assert new_hash is None

    await storage.close()


def test_memory_update_schema_declares_versioned_fields():
    """updates schema must declare every field the versioned handler reads.

    handle_update_memory_metadata() hard-requires updates["content"] (and reads
    updates["reason"]) when versioned=true. If the schema omits them, clients
    that build arguments from the declared properties can never satisfy the
    requirement.
    """
    from mcp_memory_service.tools.registry import TOOL_REGISTRY

    tool = next(t for t in TOOL_REGISTRY if t.name == "memory_update")
    updates_props = tool.input_schema["properties"]["updates"]["properties"]

    assert "content" in updates_props
    assert "reason" in updates_props


def test_versioned_schema_names_the_backends_that_support_it():
    """The memory_update tool tells clients which backends take versioned=true.

    The handler only checks ``hasattr(storage, "update_memory_versioned")``, so
    that is the source of truth. The schema said "sqlite_vec only" after Milvus
    gained the method, steering clients away from a working call on Milvus.
    """
    from mcp_memory_service.storage.cloudflare import CloudflareStorage
    from mcp_memory_service.storage.hybrid import HybridMemoryStorage
    from mcp_memory_service.storage.milvus import MilvusMemoryStorage
    from mcp_memory_service.storage.remote_http import RemoteHTTPStorage
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
    from mcp_memory_service.tools.registry import TOOL_REGISTRY

    backends = {
        "sqlite_vec": SqliteVecMemoryStorage,
        "milvus": MilvusMemoryStorage,
        "hybrid": HybridMemoryStorage,
        "cloudflare": CloudflareStorage,
        "remote_http": RemoteHTTPStorage,
    }
    supported = {name for name, cls in backends.items() if hasattr(cls, "update_memory_versioned")}

    tool = next(t for t in TOOL_REGISTRY if t.name == "memory_update")
    description = tool.input_schema["properties"]["versioned"]["description"]
    listed = description.split("Supported backends:", 1)[1].split(".", 1)[0]
    named = {name.strip() for name in listed.split(",")}

    assert named == supported
    assert "milvus" in tool.description and "sqlite_vec only" not in tool.description


@pytest.mark.asyncio
async def test_inplace_update_strips_versioned_only_fields():
    """content/reason are versioned-only and must not reach update_memory_metadata.

    Otherwise content advances updated_at via the structural-change check and
    reason falls through into custom metadata — callers following the schema
    would change timestamps or metadata they did not intend to change.
    """
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata

    server = MagicMock()
    storage = AsyncMock()
    storage.update_memory_metadata = AsyncMock(return_value=(True, "Updated"))
    server._ensure_storage_initialized = AsyncMock(return_value=storage)

    result = await handle_update_memory_metadata(server, {
        "content_hash": "abc123",
        "updates": {
            "content": "new content",
            "reason": "some reason",
            "tags": ["keep"],
            "priority": "urgent",
        },
    })

    assert "Successfully" in result[0].text
    received = storage.update_memory_metadata.call_args.kwargs["updates"]
    assert "content" not in received
    assert "reason" not in received
    assert received["tags"] == ["keep"]
    assert received["priority"] == "urgent"


async def _stored_memory(tmp_path, content):
    """Real sqlite-vec storage holding one memory, plus a server that returns it."""
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)

    memory = Memory(content=content, content_hash=generate_content_hash(content), tags=["old"])
    ok, msg = await storage.store(memory, skip_semantic_dedup=True)
    assert ok, f"Failed to store original: {msg}"
    return server, storage, await storage.get_by_hash(memory.content_hash)


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"reason": "changed my mind"}])
async def test_content_without_versioned_is_an_error_not_a_success(tmp_path, extra):
    """Sending only new content without versioned=true must not report success.

    The content is dropped on this path, so "Successfully updated" told the
    caller that a correction was saved while search kept returning the old text.
    """
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata

    server, storage, before = await _stored_memory(tmp_path, "The deploy window is 03:00 UTC.")
    result = await handle_update_memory_metadata(server, {
        "content_hash": before.content_hash,
        "updates": {"content": "The deploy window is 04:00 UTC.", **extra},
    })

    assert result[0].text.startswith("Error:")
    assert "versioned=true" in result[0].text
    after = await storage.get_by_hash(before.content_hash)
    assert after.content == before.content
    assert after.updated_at == before.updated_at

    await storage.close()


@pytest.mark.asyncio
async def test_inplace_update_says_when_content_was_not_applied(tmp_path):
    """The other fields are still updated, and the reply says the content was not."""
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata

    server, storage, before = await _stored_memory(tmp_path, "The runbook lives in the ops wiki.")
    result = await handle_update_memory_metadata(server, {
        "content_hash": before.content_hash,
        "updates": {"content": "The runbook lives in the team wiki.", "tags": ["new"]},
    })

    assert "Successfully" in result[0].text
    assert "content was not changed" in result[0].text
    assert "versioned=true" in result[0].text
    after = await storage.get_by_hash(before.content_hash)
    assert after.tags == ["new"]
    assert after.content == before.content

    await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [None, ""])
async def test_inplace_update_with_empty_content_reports_plain_success(tmp_path, empty):
    """Clients that fill every declared field with an empty value get no warning."""
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata

    server, storage, before = await _stored_memory(tmp_path, "Backups are kept for 30 days.")
    result = await handle_update_memory_metadata(server, {
        "content_hash": before.content_hash,
        "updates": {"content": empty, "tags": ["new"]},
    })

    assert "Successfully" in result[0].text
    assert "content was not changed" not in result[0].text

    await storage.close()


@pytest.mark.asyncio
async def test_versioned_update_metadata_overrides_inherited(tmp_path):
    """updates["metadata"] wins over the inherited values on the versioned path.

    update_memory_versioned() copies the old row's custom metadata onto the new
    version, and the memory_update schema tells callers that fields they pass in
    metadata override those inherited values. The handler has to apply them
    after the write, otherwise the declared override silently does nothing.
    """
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)

    original = Memory(
        content="The backup job runs nightly at 02:00.",
        content_hash=generate_content_hash("The backup job runs nightly at 02:00."),
        tags=["backup"],
        memory_type="observation",
        metadata={"source": "runbook", "ticket": "OPS-17"},
    )
    ok, msg = await storage.store(original, skip_semantic_dedup=True)
    assert ok, f"Failed to store original: {msg}"

    new_content = "The backup job runs nightly at 03:00."
    result = await handle_update_memory_metadata(server, {
        "content_hash": original.content_hash,
        "updates": {
            "content": new_content,
            "reason": "schedule change",
            "metadata": {"source": "harvest"},
        },
        "versioned": True,
    })

    assert "Versioned update successful" in result[0].text
    new = await storage.get_by_hash(generate_content_hash(new_content))
    assert new.metadata["source"] == "harvest"
    assert new.metadata["ticket"] == "OPS-17"

    await storage.close()


@pytest.mark.asyncio
async def test_versioned_update_drops_lineage_keys_from_caller_metadata(tmp_path):
    """A caller cannot set superseded_by/evolution_reason on the version it creates.

    Both are keys the storage layer owns. Milvus hides any memory carrying
    superseded_by from normal search (storage/milvus.py:1721), so letting a
    caller write one makes the version that was just created invisible.
    evolution_reason describes the parent row, not the new one.
    """
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)

    original_content = "The deploy window is 03:00 UTC."
    original = Memory(
        content=original_content,
        content_hash=generate_content_hash(original_content),
        tags=["ops"],
        memory_type="observation",
        metadata={"source": "runbook"},
    )
    ok, msg = await storage.store(original, skip_semantic_dedup=True)
    assert ok, f"Failed to store original: {msg}"

    new_content = "The deploy window is 04:00 UTC."
    result = await handle_update_memory_metadata(server, {
        "content_hash": original.content_hash,
        "updates": {
            "content": new_content,
            "reason": "window moved",
            "metadata": {
                "source": "handbook",
                "superseded_by": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
                "evolution_reason": "not the parent of anything",
            },
        },
        "versioned": True,
    })

    assert "Versioned update successful" in result[0].text
    new = await storage.get_by_hash(generate_content_hash(new_content))
    assert new.metadata["source"] == "handbook"
    assert "superseded_by" not in new.metadata
    assert "evolution_reason" not in new.metadata

    # The lineage the storage layer wrote still points at the new version, so
    # the row a caller could have hidden stays the current one.
    old = await storage.get_by_hash(original.content_hash)
    assert old.metadata["superseded_by"] == new.content_hash
    assert old.metadata["evolution_reason"] == "window moved"

    await storage.close()


@pytest.mark.asyncio
async def test_versioned_update_rejects_non_dict_metadata_before_writing(tmp_path):
    """A truthy non-dict metadata is rejected before anything is written.

    Checked after update_memory_versioned() the value only fails at .items(),
    which leaves the old memory superseded and the handler reporting an error
    for a write that happened.
    """
    from mcp_memory_service.server.handlers.memory import handle_update_memory_metadata
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
    await storage.initialize()
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)

    original_content = "The runbook lives in the ops wiki."
    original = Memory(
        content=original_content,
        content_hash=generate_content_hash(original_content),
        tags=["ops"],
        memory_type="observation",
        metadata={"source": "runbook"},
    )
    ok, msg = await storage.store(original, skip_semantic_dedup=True)
    assert ok, f"Failed to store original: {msg}"

    new_content = "The runbook lives in the team wiki."
    result = await handle_update_memory_metadata(server, {
        "content_hash": original.content_hash,
        "updates": {
            "content": new_content,
            "metadata": ["source", "runbook"],
        },
        "versioned": True,
    })

    assert "Error: metadata must be a dictionary" in result[0].text
    # Nothing was written: the old version is still current and no new one exists.
    assert (await storage.get_by_hash(original.content_hash)) is not None
    assert (await storage.get_by_hash(generate_content_hash(new_content))) is None

    await storage.close()
