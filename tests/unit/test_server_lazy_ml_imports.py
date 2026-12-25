"""The servers must start without importing torch (#2242).

Subprocesses keep the assertions independent of what other tests have imported.
"""

import asyncio
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from mcp_memory_service.storage.mixins import embeddings
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.system_detection import get_torch_device

HEAVY = ("torch", "transformers", "sentence_transformers")


def _run(code: str, **env) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120, env={**os.environ, **env},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("module", [
    "mcp_memory_service.server",
    "mcp_memory_service.mcp_server",
    "mcp_memory_service.web.app",
    # imported by the first memory_search, whether or not reranking is on
    "mcp_memory_service.quality.search_rerank",
])
def test_import_does_not_load_torch(module):
    loaded = _run(f"import sys, {module}; print([m for m in {HEAVY!r} if m in sys.modules])")
    assert loaded == "[]"


def test_starting_the_server_does_not_load_torch():
    """The accelerator is part of the initialize response, so every start reads it."""
    loaded = _run(
        "import sys; from mcp_memory_service.server import MemoryServer; "
        "MemoryServer().system_info.accelerator; "
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    assert loaded == "[]"


def test_lm_studio_diagnostics_do_not_load_torch():
    """Printed at startup; with an NVIDIA GPU the batch size used to ask torch."""
    loaded = _run(
        "import sys, mcp_memory_service.server; from mcp_memory_service.server_impl import _print_system_diagnostics; "
        "from mcp_memory_service.utils.system_detection import get_system_info; "
        "info = get_system_info(); assert info.accelerator == 'cuda'; _print_system_diagnostics(info); "
        f"print([m for m in {HEAVY!r} if m in sys.modules])",
        CUDA_HOME="/opt/cuda",
    )
    assert loaded == "[]"


@pytest.mark.parametrize("cuda, mps, device", [
    (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_torch_device_follows_torch(monkeypatch, cuda, mps, device):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    ))
    assert get_torch_device() == device


def test_torch_device_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert get_torch_device() == "cpu"


def test_offline_mode_is_set_at_server_import():
    """It used to run as a side effect of importing onnx_ranker at startup."""
    value = _run(
        "import os, mcp_memory_service.server; print(os.environ.get('HF_HUB_OFFLINE'))",
        MCP_MEMORY_OFFLINE="1", HF_HUB_OFFLINE="", TRANSFORMERS_OFFLINE="",
    )
    assert value == "1"


def test_quality_package_still_exports_the_ranker():
    from mcp_memory_service import quality
    from mcp_memory_service.quality.onnx_ranker import ONNXRankerModel

    assert quality.ONNXRankerModel is ONNXRankerModel


def test_loader_returns_the_installed_class(monkeypatch):
    sentence_transformers = pytest.importorskip("sentence_transformers")
    monkeypatch.setattr(embeddings, "SentenceTransformer", None)

    assert embeddings._load_sentence_transformer() is sentence_transformers.SentenceTransformer


def test_loader_reports_a_broken_install_as_missing(monkeypatch):
    """Installed but not importable has to reach the hash fallback, as before."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import raise
    monkeypatch.setattr(embeddings, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(embeddings, "SentenceTransformer", None)

    assert embeddings._load_sentence_transformer() is None


def test_import_runs_off_the_event_loop(monkeypatch, tmp_path):
    """On the loop it would block requests and keep the init timeout from firing."""
    threads = []

    def load(model_name):
        threads.append(threading.current_thread())
        return None

    monkeypatch.setattr(embeddings, "_load_sentence_transformer", load)
    monkeypatch.setattr(embeddings, "_MODEL_CACHE", {})
    monkeypatch.setenv("MCP_MEMORY_USE_ONNX", "0")
    monkeypatch.delenv("MCP_EXTERNAL_EMBEDDING_URL", raising=False)

    async def initialize():
        storage = SqliteVecMemoryStorage(str(tmp_path / "test.db"))
        await storage.initialize()
        await storage.close()

    asyncio.run(initialize())
    assert threads and threads[0] is not threading.main_thread()
