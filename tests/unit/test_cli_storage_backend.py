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

"""The CLI uses the configured storage backend and accepts every one (issue #2590)."""

import asyncio
import os
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import click
import pytest
from click.testing import CliRunner

from mcp_memory_service.cli import lifecycle, utils
from mcp_memory_service.cli.main import cli
from mcp_memory_service.config import SUPPORTED_BACKENDS
from mcp_memory_service.storage import milvus, sqlite_vec
from mcp_memory_service.storage.hybrid import BackgroundSyncService, HybridMemoryStorage


def _commands_with_option():
    """Every registered command with --storage-backend, and the lazy ones behind it."""
    context = click.Context(cli)
    commands = {
        name: cli.get_command(context, name) for name in cli.list_commands(context)
    }
    commands["lifecycle launch"] = lifecycle.launch
    commands["lifecycle restart"] = lifecycle.restart
    for name, command in commands.items():
        for option in command.params:
            if "--storage-backend" in option.opts:
                yield name, option


def test_every_command_offers_every_supported_backend_and_no_default():
    found = dict(_commands_with_option())

    assert {
        "server", "status", "launch", "restart", "ingest-document", "ingest-directory"
    } <= set(found)
    for name, option in found.items():
        assert list(option.type.choices) == SUPPORTED_BACKENDS, name
        assert option.default is None, name


@pytest.fixture
def opened(monkeypatch):
    """Replace the two local backends with fakes and record which one was opened."""
    names = []

    def fake(name):
        def build(*args, **kwargs):
            names.append(name)
            storage = MagicMock()
            storage.initialize = AsyncMock()
            storage.close = AsyncMock()
            storage.store = AsyncMock(return_value=(True, "stored"))
            storage.get_stats = AsyncMock(return_value={})
            storage.get_db_embedding_dimension = AsyncMock(return_value=None)
            storage.embedding_backend_degraded = False
            storage.sync_service = None
            return storage

        return build

    monkeypatch.setattr(sqlite_vec, "SqliteVecMemoryStorage", fake("sqlite_vec"))
    monkeypatch.setattr(milvus, "MilvusMemoryStorage", fake("milvus"))
    return names


@pytest.mark.parametrize("command", ["status", "ingest-document", "ingest-directory"])
@pytest.mark.parametrize(
    "configured, option, expected",
    [
        ("milvus", None, "milvus"),
        ("sqlite_vec", "milvus", "milvus"),
        ("milvus", "sqlite_vec", "sqlite_vec"),
        (None, None, "sqlite_vec"),
        ("", None, "sqlite_vec"),
    ],
)
def test_command_opens_the_configured_backend(
    opened, monkeypatch, tmp_path, command, configured, option, expected
):
    if configured is None:
        monkeypatch.delenv("MCP_MEMORY_STORAGE_BACKEND", raising=False)
    else:
        monkeypatch.setenv("MCP_MEMORY_STORAGE_BACKEND", configured)
    (tmp_path / "note.txt").write_text("The deploy script restarts the web server.")
    arguments = {
        "status": [],
        "ingest-document": [str(tmp_path / "note.txt")],
        "ingest-directory": [str(tmp_path)],
    }[command]
    if option:
        arguments += ["--storage-backend", option]

    result = CliRunner().invoke(cli, [command, *arguments])

    assert result.exit_code == 0, result.output
    assert opened == [expected]


def test_restart_keeps_a_running_milvus_server_on_milvus(monkeypatch):
    launched = {}
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: None)
    monkeypatch.setattr(
        lifecycle, "_probe_health", lambda url: ({"storage_backend": "milvus"}, False)
    )
    monkeypatch.setattr(lifecycle.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(lifecycle.stop, "callback", lambda **options: True)
    monkeypatch.setattr(
        lifecycle.launch, "callback", lambda **options: launched.update(options)
    )

    result = CliRunner().invoke(lifecycle.restart, [])

    assert result.exit_code == 0, result.output
    assert launched["storage_backend"] == "milvus"


_PRINT_SETTINGS = """
import asyncio, sys
from unittest.mock import AsyncMock, MagicMock
from mcp_memory_service.cli import utils
from mcp_memory_service.storage import cloudflare, milvus, sqlite_vec

def show(*args, **kwargs):
    print("SETTING", kwargs.get("uri") or kwargs.get("account_id") or args[0])
    return MagicMock(initialize=AsyncMock())

cloudflare.CloudflareStorage = milvus.MilvusMemoryStorage = show
sqlite_vec.SqliteVecMemoryStorage = show
asyncio.run(utils.get_storage(sys.argv[1]))
"""


@pytest.mark.parametrize("configured", ["sqlite_vec", "milvus"])
@pytest.mark.parametrize(
    "option, setting",
    [("sqlite_vec", "local.db"), ("milvus", "milvus.db"), ("cloudflare", "my-account")],
)
def test_option_reads_the_settings_of_its_backend(
    tmp_path, configured, option, setting
):
    """The config is read once per process, so this needs a new one."""
    environment = {
        **os.environ,
        "MCP_MEMORY_STORAGE_BACKEND": configured,
        "MCP_MEMORY_SQLITE_PATH": str(tmp_path / "local.db"),
        "MCP_MILVUS_URI": str(tmp_path / "milvus.db"),
        "CLOUDFLARE_API_TOKEN": "token",
        "CLOUDFLARE_ACCOUNT_ID": "my-account",
        "CLOUDFLARE_VECTORIZE_INDEX": "index",
        "CLOUDFLARE_D1_DATABASE_ID": "database",
    }

    result = subprocess.run(
        [sys.executable, "-c", _PRINT_SETTINGS, option],
        env=environment, capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr
    shown = [line for line in result.stdout.splitlines() if line.startswith("SETTING ")]
    assert len(shown) == 1 and shown[0].endswith(setting), result.stdout


@pytest.fixture
def open_hybrid(monkeypatch, tmp_path):
    """Let the CLI open a real hybrid storage whose remote half is a fake.

    Closing it doesn't wait for uploads.
    """
    monkeypatch.setenv("MCP_MEMORY_STORAGE_BACKEND", "hybrid")
    monkeypatch.setattr(BackgroundSyncService, "_SHUTDOWN_TIMEOUT", 0.01)

    def use(upload, degraded=None):
        async def build():
            # Without Cloudflare settings this opens no secondary at all.
            storage = HybridMemoryStorage(
                str(tmp_path / "local.db"), secondary_backend="cloudflare"
            )
            await storage.initialize()
            if degraded is not None:
                storage.primary.embedding_model = object()
                storage.primary.embedding_backend_degraded = degraded
            remote = AsyncMock(supports_capacity_monitoring=False)
            remote.get_stats.return_value = {}
            remote.purge_deleted.return_value = 0
            remote.store = upload
            storage.secondary = remote
            storage.sync_service = BackgroundSyncService(
                storage.primary, remote, sync_interval=300, batch_size=100
            )
            await storage.sync_service.start()
            return storage

        monkeypatch.setattr(utils, "_build_hybrid_storage", build)

    return use


@pytest.mark.parametrize(
    "command, target", [("ingest-document", "note.txt"), ("ingest-directory", "")]
)
def test_ingestion_waits_for_hybrid_uploads(open_hybrid, tmp_path, command, target):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("The deploy script restarts the web server.")
    uploaded = []

    async def slow_upload(memory, *args, **kwargs):
        await asyncio.sleep(0.2)
        uploaded.append(memory.content)
        return True, "stored"

    open_hybrid(slow_upload)
    result = CliRunner().invoke(cli, [command, str(docs / target)])

    assert result.exit_code == 0, result.output
    assert uploaded == ["The deploy script restarts the web server."]


def test_ingestion_reports_failed_hybrid_uploads(open_hybrid, tmp_path):
    (tmp_path / "note.txt").write_text("The deploy script restarts the web server.")
    open_hybrid(AsyncMock(side_effect=RuntimeError("quota exceeded")))

    result = CliRunner().invoke(cli, ["ingest-document", str(tmp_path / "note.txt")])

    assert result.exit_code == 1
    assert "1 uploads failed" in result.output


@pytest.mark.parametrize("degraded, exit_code", [(True, 1), (False, 0)])
def test_status_checks_the_embeddings_of_the_local_half(
    open_hybrid, degraded, exit_code
):
    open_hybrid(AsyncMock(), degraded)

    result = CliRunner().invoke(cli, ["status"])

    assert ("degraded" in result.output) == degraded, result.output
    assert result.exit_code == exit_code, result.output
