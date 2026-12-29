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
Tests that the CLI can actually build the hybrid backend.

`get_storage()` had no hybrid branch, so `memory status --storage-backend hybrid`
raised `ValueError: Unsupported storage backend: hybrid` (issue #233). Both the
`click.Choice` on three commands and the function's own docstring offered
`hybrid`, and hybrid is what CLAUDE.md recommends for production — so the
promise was made in three places and kept in none.

HybridMemoryStorage is patched throughout: a real one starts a background sync
task, which has no business running inside the unit suite.
"""

import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mcp_memory_service.cli import utils
from mcp_memory_service.storage.hybrid import HybridMemoryStorage

COMPLETE_CF = {
    "CLOUDFLARE_API_TOKEN": "token",
    "CLOUDFLARE_ACCOUNT_ID": "account",
    "CLOUDFLARE_VECTORIZE_INDEX": "index",
    "CLOUDFLARE_D1_DATABASE_ID": "d1",
}


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    """Point the config constants get_storage imports at harmless values."""
    import mcp_memory_service.config as config  # inline import: at module level this would run load_dotenv before the fixture can isolate anything

    # The CLI can select hybrid after the default SQLite config was imported.
    monkeypatch.setattr(config.storage, "MCP_HYBRID_SECONDARY_BACKEND", "cloudflare")
    for name, value in COMPLETE_CF.items():
        monkeypatch.setenv(name, value)
    defaults = {
        "SQLITE_VEC_PATH": str(tmp_path / "test.db"),
        "EMBEDDING_MODEL_NAME": "all-MiniLM-L6-v2",
        "HYBRID_SYNC_INTERVAL": None,
        "HYBRID_BATCH_SIZE": None,
    }
    for name, value in defaults.items():
        monkeypatch.setattr(config, name, value, raising=False)
    return config


@pytest.fixture
def hybrid_cls():
    instance = MagicMock()
    instance.initialize = AsyncMock()
    with patch("mcp_memory_service.storage.hybrid.HybridMemoryStorage") as cls:
        cls.return_value = instance
        yield cls


class TestHybridBranchExists:

    @pytest.mark.asyncio
    async def test_hybrid_no_longer_raises(self, cfg, hybrid_cls):
        """The regression itself: this used to raise ValueError."""
        storage = await utils.get_storage("hybrid")
        assert storage is hybrid_cls.return_value
        hybrid_cls.return_value.initialize.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_unknown_backend_still_raises(self, cfg):
        """Adding a branch must not turn the guard into a catch-all."""
        with pytest.raises(ValueError, match="Unsupported storage backend"):
            await utils.get_storage("no-such-backend")


class TestConstructionMatchesTheServer:
    """The server's eager-init path is the reference. A CLI that builds hybrid
    differently would report on a different store than the one running."""

    @pytest.mark.asyncio
    async def test_passes_the_same_kwargs(self, cfg, hybrid_cls, tmp_path):
        await utils.get_storage("hybrid")
        kwargs = hybrid_cls.call_args.kwargs
        assert kwargs["sqlite_db_path"] == str(tmp_path / "test.db")
        assert kwargs["embedding_model"] == "all-MiniLM-L6-v2"
        assert set(kwargs) == {
            "sqlite_db_path", "embedding_model", "cloudflare_config",
            "sync_interval", "batch_size",
        }

    @pytest.mark.asyncio
    async def test_none_config_values_fall_back(self, cfg, hybrid_cls):
        """HYBRID_SYNC_INTERVAL and HYBRID_BATCH_SIZE are None whenever hybrid
        is not the configured backend, which is exactly the case when it is
        named on the command line instead."""
        await utils.get_storage("hybrid")
        kwargs = hybrid_cls.call_args.kwargs
        assert kwargs["sync_interval"] == 300
        assert kwargs["batch_size"] == 100

    @pytest.mark.asyncio
    async def test_http_factory_matches_cli_defaults(
        self, cfg, hybrid_cls, monkeypatch
    ):
        """Selecting hybrid after config import leaves the sync settings unset."""
        from mcp_memory_service.storage.factory import create_storage_instance

        monkeypatch.setattr(cfg, "STORAGE_BACKEND", "hybrid")
        monkeypatch.setattr(cfg.storage, "MCP_HYBRID_SECONDARY_BACKEND", "http")
        hybrid_cls.__name__ = "HybridMemoryStorage"
        await utils.get_storage("hybrid")
        cli_args = hybrid_cls.call_args.kwargs
        hybrid_cls.reset_mock()

        await create_storage_instance(cfg.SQLITE_VEC_PATH)
        hybrid_cls.assert_called_once_with(**cli_args)


class TestHybridSecondary:
    @pytest.mark.asyncio
    async def test_missing_credentials_stop_before_initialization(
        self, cfg, hybrid_cls, monkeypatch
    ):
        for name in COMPLETE_CF:
            monkeypatch.delenv(name)
        with pytest.raises(ValueError, match="--storage-backend sqlite_vec"):
            await utils.get_storage("hybrid")
        hybrid_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_partial_credentials_are_rejected(self, cfg, hybrid_cls, monkeypatch):
        monkeypatch.delenv("CLOUDFLARE_D1_DATABASE_ID")
        with pytest.raises(ValueError, match="CLOUDFLARE_D1_DATABASE_ID"):
            await utils.get_storage("hybrid")
        hybrid_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_complete_credentials_are_passed_through(self, cfg, hybrid_cls):
        await utils.get_storage("hybrid")
        cf = hybrid_cls.call_args.kwargs["cloudflare_config"]
        assert cf["api_token"] == "token"
        assert cf["d1_database_id"] == "d1"

    @pytest.mark.asyncio
    async def test_http_skips_cloudflare(self, cfg, hybrid_cls, monkeypatch, caplog):
        monkeypatch.setattr(cfg.storage, "MCP_HYBRID_SECONDARY_BACKEND", "http")
        for name in COMPLETE_CF:
            monkeypatch.delenv(name)
        await utils.get_storage("hybrid")
        assert hybrid_cls.call_args.kwargs["cloudflare_config"] is None
        assert "SQLite-only" not in caplog.text


def test_storage_default_batch_size_matches_the_setting():
    """Callers that pass no batch size get the default of MCP_HYBRID_BATCH_SIZE."""
    default = inspect.signature(HybridMemoryStorage).parameters["batch_size"].default
    assert default == 100
