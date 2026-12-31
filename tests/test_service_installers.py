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


@pytest.mark.parametrize("name", INSTALLERS)
@pytest.mark.parametrize(
    "option,passed_on",
    [
        ([], []),
        (["--status"], ["--status"]),
        (["--command", "install"], []),
        (["--command", "restart"], ["--restart"]),
    ],
)
def test_wrapper_runs_the_platform_installer(name, option, passed_on, monkeypatch):
    """install_service.py finds the installer and passes options it accepts."""
    folder = ROOT / "scripts" / "installation"
    wrapper = _load(folder / "install_service.py", "install_service")
    platform = {"macos": "Darwin", "linux": "Linux", "windows": "Windows"}
    commands = []
    monkeypatch.setattr(
        wrapper.platform, "system", lambda: platform[name.split("_")[1]]
    )
    monkeypatch.setattr(sys, "argv", ["install_service.py", *option])
    monkeypatch.setattr(
        wrapper.subprocess, "run", lambda cmd, **_: commands.append(cmd)
    )

    wrapper.main()

    assert commands == [[sys.executable, str(folder / name), *passed_on]]
    assert (folder / name).is_file()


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
    assert data["EnvironmentVariables"]["MCP_HTTP_HOST"] == "127.0.0.1"
    server = ROOT / "scripts" / "server" / "run_http_server.py"
    assert data["ProgramArguments"][-1] == str(server)
    assert server.exists()


def test_dependency_check_accepts_a_base_install(monkeypatch):
    """Only packages the project installs by default may be required."""
    module = _load(ROOT / "scripts" / "service" / "service_utils.py", "service_utils")
    for optional in ("chromadb", "sentence_transformers"):
        monkeypatch.setitem(sys.modules, optional, None)
    for name in module.TLS_FILE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module.shutil, "which", lambda *a, **k: "openssl")
    ok, message = module.check_dependencies()
    assert ok, message


def test_install_needs_openssl_or_a_certificate(tmp_path, monkeypatch):
    """Without either, the installed service would exit at every start."""
    _fake_home(tmp_path, monkeypatch)
    module = _load(ROOT / "scripts" / "service" / "service_utils.py", "service_utils")
    for name in module.TLS_FILE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module.shutil, "which", lambda *a, **k: None)
    ok, message = module.check_dependencies()
    assert not ok
    assert "openssl" in message

    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert.touch()
    monkeypatch.setenv("MCP_SSL_CERT_FILE", str(cert))
    assert "both" in module.check_dependencies()[1]
    monkeypatch.setenv("MCP_SSL_KEY_FILE", str(key))
    assert "key.pem" in module.check_dependencies()[1]
    key.touch()
    ok, message = module.check_dependencies()
    assert ok, message
    env = module.get_service_environment()
    assert env["MCP_SSL_CERT_FILE"] == str(cert.resolve())
    assert env["MCP_SSL_KEY_FILE"] == str(key.resolve())


@pytest.mark.skipif(sys.platform == "win32", reason="needs pwd and grp")
def test_linux_unit_quotes_paths_with_spaces(tmp_path, monkeypatch):
    _fake_home(tmp_path, monkeypatch)
    module = _load(
        ROOT / "scripts" / "installation" / "install_linux_service.py", "install_linux_service"
    )
    root = Path("/home/alice/My Projects/100% $mine")
    command = ["/opt/my venv/bin/python", str(root / "run_http_server.py")]
    monkeypatch.setattr(module, "get_service_paths", lambda: {"project_root": root})
    monkeypatch.setattr(module, "get_service_command", lambda: command)
    monkeypatch.setattr(
        module, "get_service_environment", lambda: {"PYTHONPATH": str(root / "src")}
    )
    lines = module.create_systemd_service("test-key").splitlines()
    assert "WorkingDirectory=/home/alice/My Projects/100%% $mine" in lines
    assert (
        'ExecStart="/opt/my venv/bin/python"'
        ' "/home/alice/My Projects/100%% $$mine/run_http_server.py"'
    ) in lines
    assert 'Environment="PYTHONPATH=/home/alice/My Projects/100%% $mine/src"' in lines
    assert 'Environment="MCP_API_KEY=test-key"' in lines


needs_posix_modes = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX file modes do not apply on Windows"
)


def _mode(path):
    return path.stat().st_mode & 0o777


def _fake_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "service"))


def _widen(path):
    """Leave an older file with world-readable rights, as an old install did."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("old")
    path.chmod(0o644)


def _run_install(module, monkeypatch):
    """Run install_service() with no real launchctl, systemctl or script dir."""
    ok = subprocess.CompletedProcess([], 0, "", "")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: ok)
    monkeypatch.setattr(module, "check_dependencies", lambda: (True, "ok"))
    monkeypatch.setattr(module, "create_shell_scripts", lambda: Path("unused"))
    assert module.install_service(user_level=True)


@needs_posix_modes
@pytest.mark.parametrize("older_file", [False, True])
def test_service_config_is_owner_only(tmp_path, monkeypatch, older_file):
    _fake_home(tmp_path, monkeypatch)
    module = _load(ROOT / "scripts" / "service" / "service_utils.py", "service_utils")
    config_file = tmp_path / ".mcp_memory_service" / "service_config.json"
    if older_file:
        _widen(config_file)
    assert module.save_service_config({"api_key": "k"}) == config_file
    assert _mode(config_file) == 0o600
    assert '"api_key": "k"' in config_file.read_text()


@needs_posix_modes
@pytest.mark.parametrize("older_file", [False, True])
def test_macos_install_writes_owner_only_files(tmp_path, monkeypatch, older_file):
    _fake_home(tmp_path, monkeypatch)
    module = _load(
        ROOT / "scripts" / "installation" / "install_macos_service.py", "install_macos_service"
    )
    plist = tmp_path / "Library" / "LaunchAgents" / f"{module.SERVICE_LABEL}.plist"
    config_file = tmp_path / ".mcp_memory_service" / "service_config.json"
    if older_file:
        _widen(plist)
        _widen(config_file)
    _run_install(module, monkeypatch)
    assert _mode(plist) == 0o600
    assert _mode(config_file) == 0o600
    assert "MCP_API_KEY" in plistlib.loads(plist.read_bytes())["EnvironmentVariables"]


@needs_posix_modes
@pytest.mark.parametrize("older_file", [False, True])
def test_linux_install_writes_owner_only_files(tmp_path, monkeypatch, older_file):
    _fake_home(tmp_path, monkeypatch)
    module = _load(
        ROOT / "scripts" / "installation" / "install_linux_service.py", "install_linux_service"
    )
    _, unit, _ = module.get_systemd_paths(user_level=True)
    config_file = tmp_path / ".mcp_memory_service" / "service_config.json"
    assert tmp_path in unit.parents
    if older_file:
        _widen(unit)
        _widen(config_file)
    _run_install(module, monkeypatch)
    assert _mode(unit) == 0o600
    assert _mode(config_file) == 0o600
    assert "MCP_API_KEY=" in unit.read_text()
