# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
CLI utilities for MCP Memory Service.
"""

import logging
import os
from typing import Optional

import click

from ..storage.base import MemoryStorage

logger = logging.getLogger(__name__)


async def get_storage(backend: Optional[str] = None, strict_dimension_check: bool = True) -> MemoryStorage:
    """
    Get storage backend for CLI operations.

    Args:
        backend: Storage backend name
            ('sqlite_vec', 'cloudflare', 'hybrid', or 'milvus').
            None takes the one in MCP_MEMORY_STORAGE_BACKEND.
        strict_dimension_check: Passed to the sqlite_vec backend's initialize().
            When False, an existing-database embedding-dimension mismatch is logged
            as a warning instead of raising, so read-only diagnostics (`memory status`)
            can open and report on a mismatched database (#143).

    Returns:
        Initialized storage backend
    """
    # Determine backend
    if backend is None:
        # The config loads the .env file, so it comes before the variable is read.
        # inline import: only needed without an explicit backend
        from ..config import SUPPORTED_BACKENDS
        backend = os.getenv('MCP_MEMORY_STORAGE_BACKEND', 'sqlite_vec').lower()
        if backend not in SUPPORTED_BACKENDS:
            # The server does the same, so both use one database.
            logger.warning(
                "Unknown storage backend in MCP_MEMORY_STORAGE_BACKEND, "
                "falling back to sqlite_vec"
            )
            backend = 'sqlite_vec'

    backend = backend.lower()

    if backend in ('sqlite_vec', 'sqlite-vec'):
        from ..storage.sqlite_vec import SqliteVecMemoryStorage
        from ..config import EMBEDDING_MODEL_NAME, SQLITE_VEC_PATH, read_sqlite_vec_path
        storage = SqliteVecMemoryStorage(
            SQLITE_VEC_PATH or read_sqlite_vec_path(),
            embedding_model=EMBEDDING_MODEL_NAME,
        )
        await storage.initialize(strict_dimension_check=strict_dimension_check)
        return storage
    elif backend == 'cloudflare':
        from ..storage.cloudflare import CloudflareStorage
        from ..config import cloudflare_config
        storage = CloudflareStorage(**cloudflare_config())
        await storage.initialize()
        return storage
    elif backend == 'hybrid':
        return await _build_hybrid_storage()
    elif backend == 'milvus':
        from ..storage.milvus import MilvusMemoryStorage
        from ..config import EMBEDDING_MODEL_NAME, read_milvus_config
        storage = MilvusMemoryStorage(
            **read_milvus_config(), embedding_model=EMBEDDING_MODEL_NAME
        )
        await storage.initialize()
        return storage
    else:
        raise ValueError(f"Unsupported storage backend: {backend}")


async def _build_hybrid_storage() -> MemoryStorage:
    """Build the hybrid backend the way server_impl.py's eager-init path does.

    Kept identical to that path on purpose: a CLI that assembled hybrid
    differently would report on a different store than the one running. This is
    now the third copy of this construction (server_impl twice, here once); a
    shared factory belongs with the launcher consolidation in #281.

    HybridMemoryStorage.initialize() takes no arguments, so
    get_storage()'s strict_dimension_check does not reach the wrapped
    SQLite-vec store on this path.
    """
    from ..storage.hybrid import HybridMemoryStorage
    from ..config import (
        SQLITE_VEC_PATH, EMBEDDING_MODEL_NAME,
        HYBRID_SYNC_INTERVAL, HYBRID_BATCH_SIZE, hybrid_cloudflare_config,
        read_sqlite_vec_path,
    )

    # HYBRID_SYNC_INTERVAL and HYBRID_BATCH_SIZE are only populated when hybrid
    # is the *configured* backend, so they are None whenever it is named on the
    # command line against a different environment. Same fallbacks as
    # server_impl.py uses for that case.
    storage = HybridMemoryStorage(
        sqlite_db_path=SQLITE_VEC_PATH or read_sqlite_vec_path(),
        embedding_model=EMBEDDING_MODEL_NAME,
        cloudflare_config=hybrid_cloudflare_config(),
        sync_interval=HYBRID_SYNC_INTERVAL or 300,
        batch_size=HYBRID_BATCH_SIZE or 100
    )
    await storage.initialize()
    return storage


async def finish_uploads(storage: MemoryStorage, stored: int) -> bool:
    """Wait until hybrid storage has uploaded the chunks an ingestion stored.

    Closing it gives the upload queue only a few seconds, and what is left in
    the queue is gone when the process ends. Other backends have nothing to
    wait for. Returns whether anything was stored and all of it arrived.
    """
    sync_service = getattr(storage, "sync_service", None)
    if sync_service is None:
        return stored > 0
    if sync_service.pending_count:
        click.echo(f"☁️  Uploading {sync_service.pending_count} memories...")
    try:
        await storage.wait_for_sync_completion()
        # Uploads that hit a temporary error wait here for a retry that this
        # process won't make.
        failed = sync_service.sync_stats.get("operations_failed", 0)
        failed += len(sync_service.failed_operations)
        problem = f"{failed} uploads failed" if failed else None
    except TimeoutError as e:
        problem = str(e)
    if problem:
        click.echo(
            "❌ The chunks above are stored locally, "
            f"but not all of them were uploaded: {problem}",
            err=True,
        )
    return stored > 0 and problem is None
