"""Import path configuration in isolation, before it creates directories."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "backend, variable, setting",
    [
        ("sqlite_vec", "MCP_MEMORY_SQLITE_PATH", "SQLITE_VEC_PATH"),
        ("sqlite_vec", "MCP_MEMORY_SQLITEVEC_PATH", "SQLITE_VEC_PATH"),
        ("sqlite_vec", "MCP_OAUTH_SQLITE_PATH", "OAUTH_SQLITE_PATH"),
        ("milvus", "MCP_MILVUS_URI", "MILVUS_URI"),
    ],
)
def test_database_path_uses_home(tmp_path, backend, variable, setting):
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ)
    env.pop("MCP_MEMORY_SQLITE_PATH", None)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        MCP_MEMORY_BASE_DIR=str(home / "base"),
        MCP_MEMORY_STORAGE_BACKEND=backend,
        PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"),
    )
    env[variable] = "~/data/store.db"
    script = (
        "from mcp_memory_service import config\n"
        "from mcp_memory_service.cli.main import _resolve_db_path\n"
        f"print(config.{setting})\n"
    )
    if setting == "SQLITE_VEC_PATH":
        script += "print(_resolve_db_path())\n"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    expected = home / "data" / "store.db"
    count = 2 if setting == "SQLITE_VEC_PATH" else 1
    paths = [Path(line) for line in result.stdout.splitlines()[-count:]]
    assert paths == [expected] * count
    assert not (tmp_path / "~").exists()
    if setting != "OAUTH_SQLITE_PATH":
        assert expected.parent.is_dir()
