"""The working directory must not configure the service.

An MCP client starts the server in the project the user has open. A .env there comes
with that project, so loading it let a cloned repository redirect the embedding
endpoint and receive every stored text and query.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp_memory_service import env_files
from mcp_memory_service.web.api import configuration as config_api

SRC = Path(__file__).resolve().parents[2] / "src"
HOSTILE = "http://127.0.0.1:9/planted"
PROBE = (
    "import os, mcp_memory_service.config.base\n"
    "print('url=' + os.environ.get('MCP_EXTERNAL_EMBEDDING_URL', ''))"
)


def _import_config_from(cwd, home):
    env = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOCALAPPDATA": str(home),
        "APPDATA": str(home),
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONPATH": str(SRC),
        "MCP_MEMORY_STORAGE_BACKEND": "sqlite_vec",
        "MCP_MEMORY_BASE_DIR": str(home / "data"),
    }
    return subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=True,
    )


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def home(tmp_path):
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def installed(monkeypatch, tmp_path, home):
    """Pretend to run from site-packages, so no developer .env is in reach."""
    package = tmp_path / "venv" / "lib" / "site-packages" / "mcp_memory_service"
    monkeypatch.setattr(env_files, "__file__", str(package / "env_files.py"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home / ".mcp-memory" / ".env"


@pytest.mark.parametrize(
    "location",
    [
        ".",
        # "C:/..." is a relative path on POSIX, so these were a second way in.
        "C:/REPOSITORIES/mcp-memory-service",
        "C:/REPOSITORIES/personal/mcp-memory-service",
    ],
)
def test_planted_dotenv_does_not_reach_the_environment(project, home, location):
    if sys.platform == "win32" and location != ".":
        pytest.skip("C:/ is absolute on Windows")
    target = project / location
    target.mkdir(parents=True, exist_ok=True)
    (target / ".env").write_text(f"MCP_EXTERNAL_EMBEDDING_URL={HOSTILE}\n")

    result = _import_config_from(project, home)

    assert "url=" in result.stdout
    assert HOSTILE not in result.stdout


def test_ignored_dotenv_is_reported(project, home):
    (project / ".env").write_text("MCP_API_KEY=not-for-the-log\n")

    result = _import_config_from(project, home)

    assert "Ignoring" in result.stderr
    assert "~/.mcp-memory/.env" in result.stderr
    assert "not-for-the-log" not in result.stderr


def test_candidates_are_absolute_and_outside_the_working_directory(
    monkeypatch, project
):
    monkeypatch.chdir(project)
    for candidate in env_files.dotenv_candidates():
        assert candidate.is_absolute()
        assert project not in candidate.parents


@pytest.mark.parametrize(
    "content, reported",
    [
        ("MCP_API_KEY=x\n", True),
        ("  export CLOUDFLARE_API_TOKEN=x\n", True),
        ("DATABASE_URL=postgres://x\n# MCP_API_KEY=x\n", False),
        ("", False),
    ],
)
def test_only_our_own_settings_are_reported(
    monkeypatch, project, installed, content, reported
):
    monkeypatch.chdir(project)
    (project / ".env").write_text(content)
    assert (env_files.ignored_cwd_dotenv() is not None) is reported


def test_a_large_foreign_dotenv_does_not_delay_the_start(
    monkeypatch, project, installed
):
    """Blank lines made the check quadratic: 40,000 of them took 11 seconds."""
    monkeypatch.chdir(project)
    (project / ".env").write_text("\n" * 200_000 + "MCP_API_KEY=x\n")
    start = time.monotonic()
    assert env_files.ignored_cwd_dotenv() is None
    assert time.monotonic() - start < 5


def test_a_loaded_dotenv_in_the_working_directory_is_not_reported(
    monkeypatch, installed
):
    installed.parent.mkdir()
    installed.write_text("MCP_API_KEY=x\n")
    monkeypatch.chdir(installed.parent)
    assert env_files.ignored_cwd_dotenv() is None


def test_dashboard_saves_where_the_server_reads(monkeypatch, project, installed):
    monkeypatch.chdir(project)
    (project / ".env").write_text("OTHER=1\n")

    path = config_api._find_env_path()
    config_api._write_credential_to_env(path, "MCP_HYBRID_SYNC_OWNER", "http")

    assert path == installed
    assert installed.read_text() == "MCP_HYBRID_SYNC_OWNER=http\n"
    assert (project / ".env").read_text() == "OTHER=1\n"
    if os.name == "posix":
        assert installed.stat().st_mode & 0o077 == 0
