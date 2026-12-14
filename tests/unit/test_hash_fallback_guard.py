"""Guard tests for the hash-embedding fallback (upstream issue #135).

When no ML backend is available, the storage layer previously fell back to
``_HashEmbeddingModel`` and silently wrote SHA256 pseudo-vectors into the same
vec0 table as real embeddings — permanently poisoning semantic search on a
database that already held real memories.

These tests simulate "no ML backend available" on a machine where
sentence-transformers *is* installed, by patching the embeddings module's
``SentenceTransformer``/``SENTENCE_TRANSFORMERS_AVAILABLE`` and disabling ONNX
via the environment. They verify:

  (a) a fresh, empty database still falls back to hash embeddings and marks the
      backend as degraded;
  (b) a database that already contains memories refuses the fallback with an
      actionable RuntimeError;
  (c) the ``MCP_MEMORY_ALLOW_HASH_EMBEDDINGS=1`` override re-enables the fallback
      on a non-empty database (for testing).
"""

import asyncio
import os
import sqlite3
import shutil
import tempfile

import numpy as np
import pytest
import pytest_asyncio

try:
    import sqlite_vec  # inline import: availability probe, the module may be absent  # noqa: F401
    SQLITE_VEC_AVAILABLE = True
except ImportError:
    SQLITE_VEC_AVAILABLE = False

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.utils.hashing import generate_content_hash
from mcp_memory_service.storage import sqlite_vec as sqlite_vec_mod
from mcp_memory_service.storage.mixins import embeddings as embeddings_mod
from mcp_memory_service.storage.mixins.embeddings import _HashEmbeddingModel
from mcp_memory_service.storage.sync.apply import apply_remote_event

pytestmark = pytest.mark.skipif(not SQLITE_VEC_AVAILABLE, reason="sqlite-vec not available")

SqliteVecMemoryStorage = sqlite_vec_mod.SqliteVecMemoryStorage


def _disable_ml_backends(monkeypatch):
    """Simulate 'no ML backend available' regardless of what is installed."""
    # sentence-transformers: both the flag and the symbol are consulted
    # (availability == _st_flag or SentenceTransformer is not None), so patch both.
    monkeypatch.setattr(embeddings_mod, "SentenceTransformer", None)
    monkeypatch.setattr(embeddings_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", False)
    monkeypatch.setattr(sqlite_vec_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", False, raising=False)
    # Avoid cross-test contamination from a cached real model.
    monkeypatch.setattr(embeddings_mod, "_MODEL_CACHE", {})
    monkeypatch.setattr(embeddings_mod, "_DIMENSION_CACHE", {})
    # ONNX is enabled unless explicitly disabled; external API must be off too.
    monkeypatch.setenv("MCP_MEMORY_USE_ONNX", "false")
    monkeypatch.delenv("MCP_EXTERNAL_EMBEDDING_URL", raising=False)


@pytest_asyncio.fixture
async def temp_db_path():
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "test_hash_fallback.db")
    try:
        yield db_path
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


async def _write_vector(storage, path, content, *, hlc_physical=10):
    memory = Memory(content=content, content_hash=generate_content_hash(content))
    if path == "store":
        return await storage.store(memory)
    if path == "batch":
        return (await storage.store_batch([memory]))[0]

    result = apply_remote_event(storage, {
        "seq": 1,
        "agent_id": "peer",
        "event_id": memory.content_hash,
        "op": "create",
        "content_hash": memory.content_hash,
        "hlc_physical": hlc_physical,
        "hlc_logical": 0,
        "payload": {"content": content, "content_hash": memory.content_hash},
    })
    return result.applied, result.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["store", "batch", "sync"])
@pytest.mark.parametrize("hash_first", [True, False], ids=["hash-first", "model-first"])
async def test_concurrent_backends_guard_writes(monkeypatch, temp_db_path, path, hash_first):
    """Keep both connections open so startup checks alone cannot protect writes."""
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "true")
    monkeypatch.setenv("MCP_AGENT_ID", "local")
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0

    class FixedModel:
        def encode(self, texts, **kwargs):
            return np.tile(vector, (len(texts), 1))

    fallback = SqliteVecMemoryStorage(temp_db_path)
    model = SqliteVecMemoryStorage(temp_db_path)
    try:
        if hash_first:
            await fallback.initialize()
        with monkeypatch.context() as backend:
            name = model.embedding_model_name
            backend.setattr(embeddings_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
            backend.setitem(embeddings_mod._MODEL_CACHE, name, FixedModel())
            backend.setitem(embeddings_mod._DIMENSION_CACHE, name, len(vector))
            await model.initialize()
        if not hash_first:
            await fallback.initialize()
        assert isinstance(fallback.embedding_model, _HashEmbeddingModel)

        if hash_first:
            # Opening the model revoked the marker before either side wrote.
            ok, message = await _write_vector(fallback, path, "empty database")
            assert not ok
            assert "holding 0 memories and 0 embedding rows" in message

        ok, message = await _write_vector(model, path, "model vector")
        assert ok, message
        assert not fallback.conn.execute(
            "SELECT 1 FROM metadata WHERE key = 'hash_fallback'"
        ).fetchone()

        ok, message = await _write_vector(fallback, path, "stale hash writer")
        assert not ok
        assert "refusing to write hash pseudo-vectors" in message
        assert "holding 1 memories and 1 embedding rows" in message
        if path == "store":
            # A newer remote create would replace the row and remove its old vector.
            ok, message = await _write_vector(
                fallback, "sync", "model vector", hlc_physical=10**16
            )
            assert not ok
            assert "holding 1 memories and 1 embedding rows" in message
        assert model.conn.execute("SELECT content FROM memories").fetchall() == [
            ("model vector",)
        ]
        assert model.conn.execute(
            "SELECT content_embedding FROM memory_embeddings"
        ).fetchall() == [(vector.tobytes(),)]
        assert not model.conn.execute(
            "SELECT 1 FROM sync_events WHERE content_hash = ?",
            (generate_content_hash("stale hash writer"),),
        ).fetchone()

        # The explicit override may write, but must not certify a mixed database.
        monkeypatch.setenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", "1")
        ok, message = await _write_vector(fallback, path, "stale hash writer")
        assert ok, message
        assert model.conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 2
    finally:
        await fallback.close()
        await model.close()

    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS")
    reopened = SqliteVecMemoryStorage(temp_db_path)
    try:
        with pytest.raises(RuntimeError, match="refusing to write hash pseudo-vectors"):
            await reopened.initialize()
    finally:
        await reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no-model", "timeout", "insert"])
async def test_sync_without_model_vector_preserves_marker(
    monkeypatch, temp_db_path, failure
):
    """A failed sync embedding must not revoke another connection's hash marker."""
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "true")
    monkeypatch.setenv("MCP_AGENT_ID", "local")

    class Model:
        def encode(self, texts, **kwargs):
            if failure == "timeout":
                raise TimeoutError("embedding request timed out")
            return np.ones((len(texts), 384), dtype=np.float32)

    def deny_vector_insert(action, table, *args):
        if action == sqlite3.SQLITE_INSERT and table == "memory_embeddings":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    model = SqliteVecMemoryStorage(temp_db_path)
    fallback = SqliteVecMemoryStorage(temp_db_path)
    content = f"sync failure: {failure}"
    try:
        with monkeypatch.context() as backend:
            name = model.embedding_model_name
            backend.setattr(embeddings_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
            backend.setitem(embeddings_mod._MODEL_CACHE, name, Model())
            backend.setitem(embeddings_mod._DIMENSION_CACHE, name, 384)
            await model.initialize()
        await fallback.initialize()
        ok, message = await _write_vector(fallback, "store", "original hash memory")
        assert ok, message

        if failure == "no-model":
            model.embedding_model = None
        elif failure == "insert":
            model.conn.set_authorizer(deny_vector_insert)

        ok, message = await _write_vector(model, "sync", content)
        row = fallback.conn.execute(
            "SELECT embedding_pending FROM memories WHERE content = ?", (content,)
        ).fetchone()
        if failure == "insert":
            assert not ok
            assert row is None
            assert not fallback.conn.execute(
                "SELECT 1 FROM sync_events WHERE content_hash = ?",
                (generate_content_hash(content),),
            ).fetchone()
        else:
            assert ok, message
            assert row == (1,)
        assert fallback.conn.execute(
            "SELECT COUNT(*) FROM memory_embeddings"
        ).fetchone() == (1,)
        assert fallback.conn.execute(
            "SELECT value FROM metadata WHERE key = 'hash_fallback'"
        ).fetchone() == ("1",)
    finally:
        await fallback.close()
        await model.close()

    reopened = SqliteVecMemoryStorage(temp_db_path)
    try:
        await reopened.initialize()
        assert isinstance(reopened.embedding_model, _HashEmbeddingModel)
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_mixed_case_memories_table_refuses_hash_fallback(monkeypatch, temp_db_path):
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    storage = SqliteVecMemoryStorage(temp_db_path)
    try:
        await storage.initialize()
        assert storage.conn is not None
        with storage.conn:
            storage.conn.execute("DELETE FROM metadata WHERE key = 'hash_fallback'")
            # SQLite needs an intermediate name for a case-only rename.
            storage.conn.execute("ALTER TABLE memories RENAME TO intermediate")
            storage.conn.execute("ALTER TABLE intermediate RENAME TO Memories")
            storage.conn.execute(
                "INSERT INTO memories(content, content_hash) VALUES ('existing', 'existing')"
            )
    finally:
        await storage.close()

    reopened = SqliteVecMemoryStorage(temp_db_path)
    try:
        with pytest.raises(RuntimeError, match="1 memories and 0 embedding rows"):
            await reopened.initialize()
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_event_loop_can_release_writer_during_hash_guard(monkeypatch, temp_db_path):
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    storage = SqliteVecMemoryStorage(temp_db_path)
    writer = sqlite3.connect(temp_db_path)
    loop = asyncio.get_running_loop()
    try:
        await storage.initialize()
        assert storage.conn is not None
        with storage.conn:
            storage.conn.execute("DELETE FROM metadata WHERE key = 'hash_fallback'")
        storage.conn.execute("PRAGMA busy_timeout = 1500")
        writer.execute("BEGIN IMMEDIATE")

        def release_on_lock_attempt(statement):
            if statement == "BEGIN IMMEDIATE":
                loop.call_soon_threadsafe(writer.rollback)

        storage.conn.set_trace_callback(release_on_lock_attempt)
        await storage._initialize_hash_embedding_fallback()
        assert not writer.in_transaction
    finally:
        if storage.conn:
            storage.conn.set_trace_callback(None)
        await storage.close()
        writer.close()


@pytest.mark.asyncio
async def test_hash_fallback_reopens_for_tag_lookup(monkeypatch, temp_db_path):
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    content = "Use gh CLI for downloads."
    memory = Memory(
        content=content, content_hash=generate_content_hash(content), tags=["github"]
    )
    storage = SqliteVecMemoryStorage(temp_db_path)
    try:
        await storage.initialize()
        ok, message = await storage.store(memory)
        assert ok, message
    finally:
        await storage.close()

    reopened = SqliteVecMemoryStorage(temp_db_path)
    try:
        await reopened.initialize()
        results = await reopened.search_by_tags(["github"])
        assert [item.content for item in results] == [content]
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_explicit_refusal_wins_on_marked_db(monkeypatch, temp_db_path):
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    storage = SqliteVecMemoryStorage(temp_db_path)
    await storage.initialize()
    await storage.close()

    monkeypatch.setenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", "0")
    reopened = SqliteVecMemoryStorage(temp_db_path)
    try:
        with pytest.raises(RuntimeError, match="set to refuse"):
            await reopened.initialize()
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_model_backend_clears_marker_on_empty_db(monkeypatch, temp_db_path):
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    storage = SqliteVecMemoryStorage(temp_db_path)
    await storage.initialize()
    assert storage.conn.execute(
        "SELECT 1 FROM metadata WHERE key = 'hash_fallback'"
    ).fetchone()
    await storage.close()

    reopened = SqliteVecMemoryStorage(temp_db_path)
    monkeypatch.setattr(embeddings_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setitem(embeddings_mod._MODEL_CACHE, reopened.embedding_model_name, object())
    monkeypatch.setitem(embeddings_mod._DIMENSION_CACHE, reopened.embedding_model_name, 384)
    try:
        await reopened.initialize()
        assert not reopened.conn.execute(
            "SELECT 1 FROM metadata WHERE key = 'hash_fallback'"
        ).fetchone()
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_failed_model_startup_preserves_hash_fallback(monkeypatch, temp_db_path):
    """A rejected 768-dim model must leave the 384-dim hash database reopenable."""
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    content = "recover this memory after failed startup"
    first = SqliteVecMemoryStorage(temp_db_path)
    try:
        await first.initialize()
        ok, message = await first.store(
            Memory(
                content=content, content_hash=generate_content_hash(content), tags=["probe"]
            )
        )
        assert ok, message
    finally:
        await first.close()

    with monkeypatch.context() as model:
        second = SqliteVecMemoryStorage(temp_db_path)
        name = second.embedding_model_name
        model.setattr(embeddings_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
        model.setitem(embeddings_mod._MODEL_CACHE, name, object())
        model.setitem(embeddings_mod._DIMENSION_CACHE, name, 768)
        try:
            with pytest.raises(RuntimeError, match="Embedding dimension mismatch"):
                await second.initialize()
        finally:
            await second.close()

    third = SqliteVecMemoryStorage(temp_db_path)
    try:
        await third.initialize()
        assert isinstance(third.embedding_model, _HashEmbeddingModel)
        results = await third.search_by_tags(["probe"])
        assert [memory.content for memory in results] == [content]
    finally:
        await third.close()


@pytest.mark.asyncio
async def test_model_write_blocks_hash_fallback_after_restart(monkeypatch, temp_db_path):
    """Hash -> same-dimension model -> hash must refuse the last startup."""
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)

    async def store_one(storage, content):
        await storage.initialize()
        ok, message = await storage.store(
            Memory(content=content, content_hash=generate_content_hash(content))
        )
        assert ok, message

    first = SqliteVecMemoryStorage(temp_db_path)
    try:
        await store_one(first, "hash memory")
        assert isinstance(first.embedding_model, _HashEmbeddingModel)
        assert first.conn.execute(
            "SELECT 1 FROM metadata WHERE key = 'hash_fallback' AND value = '1'"
        ).fetchone()
    finally:
        await first.close()

    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0

    class FixedModel:
        def encode(self, texts, **kwargs):
            return np.tile(vector, (len(texts), 1))

    second = SqliteVecMemoryStorage(temp_db_path)
    name = second.embedding_model_name
    monkeypatch.setattr(embeddings_mod, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setitem(embeddings_mod._MODEL_CACHE, name, FixedModel())
    monkeypatch.setitem(embeddings_mod._DIMENSION_CACHE, name, len(vector))
    try:
        await store_one(second, "model memory")
        rows = second.conn.execute(
            "SELECT content_embedding FROM memory_embeddings"
        ).fetchall()
        assert len(rows) == 2
        assert vector.tobytes() in [row[0] for row in rows]
    finally:
        await second.close()

    _disable_ml_backends(monkeypatch)
    third = SqliteVecMemoryStorage(temp_db_path)
    try:
        with pytest.raises(RuntimeError, match="refusing to write hash pseudo-vectors"):
            await third.initialize()
    finally:
        await third.close()


@pytest.mark.asyncio
async def test_fresh_empty_db_allows_hash_fallback(monkeypatch, temp_db_path):
    """(a) A fresh, empty DB falls back to hash embeddings and flags degraded mode."""
    _disable_ml_backends(monkeypatch)
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)

    storage = SqliteVecMemoryStorage(temp_db_path)
    try:
        await storage.initialize()

        assert isinstance(storage.embedding_model, _HashEmbeddingModel)
        assert getattr(storage, "embedding_backend_degraded", False) is True
    finally:
        if storage.conn:
            storage.conn.close()


@pytest.mark.asyncio
async def test_non_empty_db_refuses_hash_fallback(monkeypatch, temp_db_path):
    """(b) A DB with existing memories refuses the fallback with an actionable error."""
    _disable_ml_backends(monkeypatch)

    # First, seed one memory using the override so a hash write is allowed.
    monkeypatch.setenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", "1")
    storage = SqliteVecMemoryStorage(temp_db_path)
    await storage.initialize()
    content = "seed memory that must be protected"
    ok, _ = await storage.store(
        Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["seed"],
            memory_type="note",
        )
    )
    assert ok is True
    # Simulate a database created before hash fallback provenance was recorded.
    with storage.conn:
        storage.conn.execute("DELETE FROM metadata WHERE key = 'hash_fallback'")
    storage.conn.close()

    # Now reopen with the override removed → the non-empty DB must refuse.
    monkeypatch.delenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", raising=False)
    storage2 = SqliteVecMemoryStorage(temp_db_path)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            await storage2.initialize()
        message = str(excinfo.value)
        assert "MCP_MEMORY_ALLOW_HASH_EMBEDDINGS" in message
        # Exactly one memory was seeded above, and it has one embedding row.
        # The message used to report the sum of both tables as a memory count,
        # so it said "2 existing memories" here and roughly double the truth on
        # a real database (#228). Asserting the phrasing keeps that from
        # regressing quietly.
        assert "1 memories and 1 embedding rows" in message, message
        assert "2 existing memories" not in message
    finally:
        if storage2.conn:
            storage2.conn.close()


@pytest.mark.asyncio
async def test_non_empty_db_override_allows_hash_fallback(monkeypatch, temp_db_path):
    """(c) MCP_MEMORY_ALLOW_HASH_EMBEDDINGS=1 re-enables the fallback on a non-empty DB."""
    _disable_ml_backends(monkeypatch)
    monkeypatch.setenv("MCP_MEMORY_ALLOW_HASH_EMBEDDINGS", "1")

    # Seed one memory.
    storage = SqliteVecMemoryStorage(temp_db_path)
    await storage.initialize()
    content = "seed memory for override case"
    ok, _ = await storage.store(
        Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["seed"],
            memory_type="note",
        )
    )
    assert ok is True
    with storage.conn:
        storage.conn.execute("DELETE FROM metadata WHERE key = 'hash_fallback'")
    storage.conn.close()

    # Reopen with the override still set → initialization must succeed.
    storage2 = SqliteVecMemoryStorage(temp_db_path)
    try:
        await storage2.initialize()
        # An override on an unknown, populated database cannot certify its vectors.
        assert not storage2.conn.execute(
            "SELECT 1 FROM metadata WHERE key = 'hash_fallback'"
        ).fetchone()
        assert isinstance(storage2.embedding_model, _HashEmbeddingModel)
        assert getattr(storage2, "embedding_backend_degraded", False) is True
    finally:
        if storage2.conn:
            storage2.conn.close()
