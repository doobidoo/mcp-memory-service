"""The platform service installers must import their shared helpers."""

import importlib.util
import os
import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTALLERS = [
    "install_macos_service.py",
    pytest.param(
        "install_linux_service.py",
        marks=pytest.mark.skipif(sys.platform == "win32", reason="needs pwd and grp"),
    ),
    "install_windows_service.py",
]


@pytest.mark.parametrize("name", INSTALLERS)
def test_installer_help_runs_from_checkout(name, tmp_path):
    """`--help` exits 0 from a source checkout, with no import error."""
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "installation" / name), "--help"],
        capture_output=True, text=True, cwd=ROOT, env=env, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No module named" not in result.stdout + result.stderr
    assert "Error importing" not in result.stdout


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_project_root_is_repo_root():
    module = _load(ROOT / "scripts" / "service" / "service_utils.py", "service_utils")
    assert module.get_project_root() == ROOT


def test_macos_plist_points_into_checkout(tmp_path, monkeypatch):
    """The generated LaunchAgent plist is valid and uses the repo as its root."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "service"))
    module = _load(
        ROOT / "scripts" / "installation" / "install_macos_service.py", "install_macos_service"
    )
    data = plistlib.loads(plistlib.dumps(module.create_plist("test-key")))
    assert data["WorkingDirectory"] == str(ROOT)
    assert data["EnvironmentVariables"]["PYTHONPATH"] == str(ROOT / "src")
    assert data["EnvironmentVariables"]["MCP_HTTP_ENABLED"] == "true"
    server = ROOT / "scripts" / "server" / "run_http_server.py"
    assert data["ProgramArguments"][-1] == str(server)
    assert server.exists()
