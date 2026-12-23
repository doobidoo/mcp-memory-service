"""The acceptance check of applicability evidence sets what it needs (#2309)."""

import importlib.util
import os
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).parent.parent / "scripts" / "verification"
    / "verify_applicability_evidence.py"
)


def load_check():
    """The script as a module, without running it."""
    name = "verify_applicability_evidence"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_check_runs_on_sqlite_whatever_backend_the_service_is_set_to(
    monkeypatch, tmp_path
):
    # The check builds its own SQLite store. A backend selected for the
    # service would be inherited by the configuration the check imports.
    monkeypatch.setenv("MCP_MEMORY_STORAGE_BACKEND", "milvus")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path / "run")])
    check = load_check()
    seen = {}

    async def run(workdir, db_path):
        seen["backend"] = os.environ["MCP_MEMORY_STORAGE_BACKEND"]
        seen["path"] = os.environ["MCP_MEMORY_SQLITE_PATH"]

    monkeypatch.setattr(check, "run", run)
    check.main()
    assert seen == {
        "backend": "sqlite_vec",
        "path": str(tmp_path / "run" / "acceptance.db"),
    }
