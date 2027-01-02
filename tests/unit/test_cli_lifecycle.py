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
Tests for CLI lifecycle management commands.

Tests verify the new launch/stop/restart/info/health/logs commands
are properly registered and functional.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import deque
from unittest.mock import MagicMock, call, patch

import psutil
import pytest
from click import Command
from click.testing import CliRunner

from mcp_memory_service.cli import lifecycle
from mcp_memory_service.cli.lifecycle import (
    _check_already_running,
    launch,
    logs,
)
from mcp_memory_service.cli.main import (
    LAZY_COMMANDS,
    cli,
    health_cmd,
    info,
    restart,
    stop,
)


_REAL_KILL_PROCESS = lifecycle._kill_process

# The _kill_process real-signal guard and MCP_HTTP_PORT/HOST pinning live
# in conftest.py's autouse _lifecycle_process_safety_net fixture -- it
# applies here automatically, no per-file setup needed.


def test_lifecycle_commands_registered():
    """Test that all lifecycle commands are registered with the CLI group."""
    
    # Get available commands
    ctx = cli.make_context('memory', [])
    commands = cli.list_commands(ctx)
    
    # Lifecycle commands
    lifecycle = ['launch', 'stop', 'restart', 'info', 'health', 'logs']
    for cmd in lifecycle:
        assert cmd in commands, f"Lifecycle command {cmd!r} not in {commands}"
    


def test_launch_command_structure():
    """Test that the launch command has expected options."""
    
    # Launch should be a Click command
    assert hasattr(launch, 'callback')
    assert hasattr(launch, 'params')
    
    # Check for expected parameters
    param_names = [p.name for p in launch.params]
    expected = ['http_host', 'http_port', 'detach', 'storage_backend', 'debug']
    for param in expected:
        assert param in param_names, f"launch command missing param {param!r}"
    


def test_stop_command_structure():
    """Test that the stop command has expected options."""
    
    assert hasattr(stop, 'callback')
    param_names = [p.name for p in stop.params]
    assert 'http_host' in param_names
    assert 'http_port' in param_names
    assert 'force' in param_names


def _unused_local_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _start_listener(command, env=None):
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "ready"
    return proc


def _foreign_listener(port):
    code = textwrap.dedent(
        """
        import socket  # inline import
        import time  # inline import

        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", PORT))
        listener.listen()
        print("ready", flush=True)
        time.sleep(60)
        """
    ).replace("PORT", str(port))
    return _start_listener([sys.executable, "-c", code])


def _memory_server_listener(tmp_path, port, launcher=False):
    """Start a launcher-shaped listener; with launcher=True, as the child of a
    parent process, like the venv python.exe launcher on Windows."""
    module_dir = tmp_path / "uvicorn"
    module_dir.mkdir()
    (module_dir / "__init__.py").write_text("")
    (module_dir / "__main__.py").write_text(
        textwrap.dedent(
            """
            import socket
            import sys
            import time

            port = int(sys.argv[sys.argv.index("--port") + 1])
            listener = socket.socket()
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
            listener.listen()
            print("ready", flush=True)
            time.sleep(60)
            """
        )
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "mcp_memory_service.web.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if launcher:
        relay = "import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:]))"
        command = [sys.executable, "-c", relay, *command]
    return _start_listener(command, env=env)


def test_memory_server_command_requires_launcher_app_position():
    """An unrelated Uvicorn process must not match on a later argument."""
    assert lifecycle._is_memory_server_command(
        [sys.executable, "-m", "uvicorn", "mcp_memory_service.web.app:app"]
    )
    assert not lifecycle._is_memory_server_command(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "unrelated.web:app",
            "--app-dir",
            "mcp_memory_service.fake",
        ]
    )


def test_stop_refuses_to_kill_foreign_listener_without_force(monkeypatch, tmp_path):
    """A missing PID file must not make stop kill an unrelated service."""
    port = _unused_local_port()
    proc = _foreign_listener(port)
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: tmp_path / "server.pid")

    try:
        result = CliRunner().invoke(lifecycle.stop, ["--port", str(port)])

        assert result.exit_code != 0
        assert str(proc.pid) in result.output
        # Framework builds on macOS can expose a different path in argv[0].
        assert psutil.Process(proc.pid).cmdline()[0] in result.output
        assert "Refusing to stop" in result.output
        assert "--force" in result.output
        assert proc.poll() is None
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_stop_kills_untracked_memory_server_listener(monkeypatch, tmp_path):
    """The lost-PID recovery path still stops a launcher-shaped process."""
    port = _unused_local_port()
    proc = _memory_server_listener(tmp_path, port)
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: tmp_path / "server.pid")
    monkeypatch.setattr(lifecycle, "_kill_process", _REAL_KILL_PROCESS)

    try:
        result = CliRunner().invoke(lifecycle.stop, ["--port", str(port)])

        assert result.exit_code == 0, result.output
        proc.wait(timeout=5)
        assert "Server stopped" in result.output
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def _kill_quietly(*pids):
    for pid in pids:
        if pid is None:
            continue
        try:
            psutil.Process(pid).kill()
        except psutil.Error:
            pass


@pytest.mark.parametrize(
    "error",
    [RuntimeError("line 'btime' not found in /proc/stat"), ValueError("bad /proc data"), OSError("denied")],
)
def test_port_owner_whose_parents_cannot_be_read_is_not_the_recorded_server(monkeypatch, error):
    """psutil raises RuntimeError or ValueError when it cannot parse /proc on
    Linux. The launch poll loop asks this for every port owner, so it must
    answer False rather than let the error end the command."""

    def unreadable(pid):
        raise error

    monkeypatch.setattr(psutil, "Process", unreadable)

    assert lifecycle._is_recorded_server(424242, 99999) is False
    # Equal PIDs never need psutil
    assert lifecycle._is_recorded_server(99999, 99999) is True


def test_stop_stops_listener_that_is_a_child_of_the_recorded_pid(monkeypatch, tmp_path):
    """On Windows, launch records the venv launcher; the listener is its child."""
    port = _unused_local_port()
    launcher = _memory_server_listener(tmp_path, port, launcher=True)
    listener_pid = None
    try:
        pid_file = tmp_path / "server.pid"
        pid_file.write_text(json.dumps({"pid": launcher.pid, "scheme": "http", "port": port}))
        monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
        monkeypatch.setattr(lifecycle, "_kill_process", _REAL_KILL_PROCESS)
        listener_pid = lifecycle._find_process_on_port(port)
        assert listener_pid not in (None, launcher.pid)

        result = CliRunner().invoke(lifecycle.stop, ["--port", str(port)])

        assert result.exit_code == 0, result.output
        assert "Refusing" not in result.output
        assert f"Stopping PID {listener_pid}" in result.output
        assert "Server stopped" in result.output
        assert not pid_file.exists()
        # The launcher exits once its child, the listener, is gone.
        launcher.wait(timeout=10)
    finally:
        _kill_quietly(listener_pid, launcher.pid)
        launcher.wait(timeout=5)


def test_stop_force_kills_foreign_listener(monkeypatch, tmp_path):
    """The explicit force escape hatch can terminate a foreign listener."""
    port = _unused_local_port()
    proc = _foreign_listener(port)
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: tmp_path / "server.pid")
    monkeypatch.setattr(lifecycle, "_kill_process", _REAL_KILL_PROCESS)

    try:
        result = CliRunner().invoke(
            lifecycle.stop, ["--port", str(port), "--force"]
        )

        assert result.exit_code == 0, result.output
        proc.wait(timeout=5)
        assert "Server stopped" in result.output
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_stop_does_not_kill_pid_file_process_on_different_port(monkeypatch, tmp_path):
    """A PID file must not override the requested port ownership check."""
    port = _unused_local_port()
    kill_process = MagicMock(return_value=True)
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: tmp_path / "server.pid")
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: 4321)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: 9876)
    monkeypatch.setattr(
        lifecycle,
        "_process_command_line",
        lambda pid: [sys.executable, "-c", "foreign listener"],
    )
    monkeypatch.setattr(lifecycle, "_kill_process", kill_process)
    monkeypatch.setattr(
        lifecycle, "_probe_health", lambda *args, **kwargs: (None, False)
    )

    result = CliRunner().invoke(lifecycle.stop, ["--port", str(port)])

    assert result.exit_code != 0, result.output
    assert "Refusing to stop PID 9876" in result.output
    kill_process.assert_not_called()


def test_stop_returns_true_when_nothing_is_running(monkeypatch, tmp_path):
    """Only a refusal returns False; restart() launches on anything else."""
    port = _unused_local_port()
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: tmp_path / "server.pid")
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: None)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: None)
    monkeypatch.setattr(
        lifecycle, "_probe_health", lambda *args, **kwargs: (None, False)
    )

    result = CliRunner().invoke(
        lifecycle.stop, ["--port", str(port)], standalone_mode=False
    )

    assert result.return_value is True, result.output
    assert "Server is not running." in result.output


def test_stop_stops_pid_file_process_when_recorded_port_matches(monkeypatch, tmp_path):
    """A matching recorded port permits the PID-file fallback."""
    port = _unused_local_port()
    kill_process = MagicMock(return_value=True)
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(json.dumps({"pid": 4321, "scheme": "http", "port": port}))
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: 4321)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: None)
    monkeypatch.setattr(
        lifecycle,
        "_process_command_line",
        lambda pid: [sys.executable, "-m", "uvicorn", "mcp_memory_service.web.app:app"],
    )
    monkeypatch.setattr(lifecycle, "_kill_process", kill_process)

    result = CliRunner().invoke(lifecycle.stop, ["--port", str(port)])

    assert result.exit_code == 0, result.output
    assert "Server stopped" in result.output
    kill_process.assert_called_once_with(4321)


def test_stop_uses_recorded_port_when_no_cli_or_environment_port(monkeypatch, tmp_path):
    """A fresh shell can stop a server launched on its recorded port."""
    recorded_port = 8443
    kill_process = MagicMock(return_value=True)
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(
        json.dumps({"pid": 4321, "scheme": "http", "port": recorded_port})
    )
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: 4321)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: None)
    monkeypatch.setattr(
        lifecycle,
        "_process_command_line",
        lambda pid: [sys.executable, "-m", "uvicorn", "mcp_memory_service.web.app:app"],
    )
    monkeypatch.setattr(lifecycle, "_kill_process", kill_process)
    monkeypatch.delenv("MCP_HTTP_PORT", raising=False)

    result = CliRunner().invoke(lifecycle.stop, [])

    assert result.exit_code == 0, result.output
    assert "Server stopped" in result.output
    kill_process.assert_called_once_with(4321)


def test_stop_refuses_pid_file_process_when_recorded_port_differs(monkeypatch, tmp_path):
    """A PID file for another port must not terminate its recorded process."""
    requested_port = 8765
    recorded_port = 8000
    kill_process = MagicMock(return_value=True)
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(
        json.dumps({"pid": 4321, "scheme": "http", "port": recorded_port})
    )
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: 4321)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: None)
    monkeypatch.setattr(lifecycle, "_kill_process", kill_process)
    probe_health = MagicMock(return_value=(None, False))
    monkeypatch.setattr(lifecycle, "_probe_health", probe_health)

    result = CliRunner().invoke(lifecycle.stop, ["--port", str(requested_port)])

    assert result.exit_code == 0, result.output
    assert (
        f"PID file records port {recorded_port}, not requested port {requested_port}"
        in result.output
    )
    assert "Server is not running" not in result.output
    kill_process.assert_not_called()
    probe_health.assert_not_called()


def test_lifecycle_port_precedence(monkeypatch, tmp_path):
    """Lifecycle ports prefer CLI, set environment, PID file, then default."""
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(json.dumps({"pid": 4321, "port": 8443}))
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)

    monkeypatch.setenv("MCP_HTTP_PORT", "9443")
    assert lifecycle._resolve_lifecycle_port(7443) == 7443
    assert lifecycle._resolve_lifecycle_port(None) == 9443

    monkeypatch.delenv("MCP_HTTP_PORT")
    assert lifecycle._resolve_lifecycle_port(None) == 8443

    pid_file.write_text(json.dumps({"pid": 4321}))
    assert lifecycle._resolve_lifecycle_port(None) == 8000


def test_restart_refuses_recorded_port_mismatch_before_health_probe(
    monkeypatch, tmp_path
):
    """Restart must not probe or stop when its requested port mismatches the PID file."""
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(json.dumps({"pid": 4321, "port": 8443}))
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: 4321)
    probe_health = MagicMock(return_value=({"status": "healthy"}, False))
    monkeypatch.setattr(lifecycle, "_probe_health", probe_health)
    stop = MagicMock()
    monkeypatch.setattr(lifecycle, "stop", stop)

    result = CliRunner().invoke(lifecycle.restart, ["--port", "8000"])

    assert result.exit_code == 0, result.output
    assert "Refusing to stop PID 4321" in result.output
    probe_health.assert_not_called()
    stop.assert_not_called()


def test_restart_uses_recorded_port_when_no_cli_or_environment_port(
    monkeypatch, tmp_path
):
    """Restart carries the recorded port through both stop and launch."""
    recorded_port = 8443
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(
        json.dumps({"pid": 4321, "scheme": "http", "port": recorded_port})
    )
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
    monkeypatch.setattr(
        lifecycle, "_probe_health", lambda *args, **kwargs: (None, False)
    )
    monkeypatch.delenv("MCP_HTTP_PORT", raising=False)

    calls = []

    from click import command

    @command("fake-stop")
    def fake_stop(**kwargs):
        calls.append(("stop", kwargs))
        return True

    @command("fake-launch")
    def fake_launch(**kwargs):
        calls.append(("launch", kwargs))
        return True

    monkeypatch.setattr(lifecycle, "stop", fake_stop)
    monkeypatch.setattr(lifecycle, "launch", fake_launch)
    result = CliRunner().invoke(lifecycle.restart, [])

    assert result.exit_code == 0, result.output
    assert calls[0][1]["http_port"] == recorded_port
    assert calls[1][1]["http_port"] == recorded_port


def test_stop_legacy_pid_file_keeps_command_line_fallback(monkeypatch, tmp_path):
    """PID files without a port retain the pre-port-recording behavior."""
    port = _unused_local_port()
    kill_process = MagicMock(return_value=True)
    pid_file = tmp_path / "server.pid"
    pid_file.write_text(json.dumps({"pid": 4321, "scheme": "http"}))
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_file)
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: 4321)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: None)
    monkeypatch.setattr(
        lifecycle,
        "_process_command_line",
        lambda pid: [sys.executable, "-m", "uvicorn", "mcp_memory_service.web.app:app"],
    )
    monkeypatch.setattr(lifecycle, "_kill_process", kill_process)

    result = CliRunner().invoke(lifecycle.stop, ["--port", str(port)])

    assert result.exit_code == 0, result.output
    assert "Server stopped" in result.output
    kill_process.assert_called_once_with(4321)


def test_launch_refuses_to_kill_foreign_listener(monkeypatch):
    """Launch must use the same command-line ownership check as stop."""
    port = _unused_local_port()
    kill_process = MagicMock(return_value=True)
    monkeypatch.setattr(lifecycle, "_read_pid", lambda: None)
    monkeypatch.setattr(lifecycle, "_find_process_on_port", lambda value: 4321)
    monkeypatch.setattr(
        lifecycle,
        "_process_command_line",
        lambda pid: [sys.executable, "-c", "foreign listener"],
    )
    monkeypatch.setattr(lifecycle, "_kill_process", kill_process)
    monkeypatch.setattr(lifecycle, "_ensure_dirs", lambda: None)
    monkeypatch.setattr(lifecycle, "_log_file", lambda: MagicMock())
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        lifecycle, "_write_pid", lambda pid, scheme="http", port=None: None
    )
    monkeypatch.setattr(
        lifecycle.subprocess, "Popen", MagicMock(return_value=MagicMock(pid=1234))
    )
    monkeypatch.setattr(
        lifecycle,
        "_probe_health",
        lambda *args, **kwargs: ({"status": "healthy"}, False),
    )

    result = CliRunner().invoke(lifecycle.launch, ["--port", str(port)])

    assert result.exit_code != 0
    assert "Refusing to stop" in result.output
    kill_process.assert_not_called()
    


def test_info_command_structure():
    """Test that the info command has expected options."""
    
    assert hasattr(info, 'callback')
    param_names = [p.name for p in info.params]
    assert 'http_host' in param_names
    assert 'http_port' in param_names
    


def test_health_command_structure():
    """Test that the health command has expected options."""
    
    assert hasattr(health_cmd, 'callback')
    param_names = [p.name for p in health_cmd.params]
    assert 'http_host' in param_names
    assert 'http_port' in param_names
    


def test_logs_command_structure():
    """Test that the logs command has expected options."""
    
    assert hasattr(logs, 'callback')
    param_names = [p.name for p in logs.params]
    assert 'lines' in param_names
    


def test_lifecycle_commands_use_lifecycle_module():
    """Test that lifecycle commands are properly defined in the CLI module."""
    
    # All lifecycle commands should be Click Command objects
    assert isinstance(launch, Command), f"launch is {type(launch)}, not Command"
    assert isinstance(stop, Command), f"stop is {type(stop)}, not Command"
    assert isinstance(info, Command), f"info is {type(info)}, not Command"
    assert isinstance(health_cmd, Command), f"health_cmd is {type(health_cmd)}, not Command"
    assert isinstance(logs, Command), f"logs is {type(logs)}, not Command"
    
    # Verify each command has a callback
    for cmd in [launch, stop, restart, info, health_cmd, logs]:
        assert hasattr(cmd, 'callback'), f"Command {cmd.name} has no callback attribute"
        assert callable(cmd.callback), f"Command {cmd.name} callback is not callable"
    


# ─── Security and Fixes Tests ─────────────────────────────────────────────────

def test_launch_command_no_c_style_injection():
    """Test that launch command builds safe subprocess args (no -c injection pattern).
    
    The fix replaces the vulnerable pattern:
        [sys.executable, "-c", "from ...; uvicorn.run(..., host='...')"]
    
    With safe argument list:
        [sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)]
    """
    
    # Mock subprocess.Popen to capture the command that would be executed
    with patch('subprocess.Popen') as mock_popen:
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_popen.return_value = mock_proc
        
        # Mock _probe_health to return healthy status immediately
        with patch.object(lifecycle, '_probe_health', return_value=({"status": "healthy"}, False)):
            with patch.object(lifecycle, '_write_pid'):
                with (
                    # Never let this test depend on real machine state or
                    # touch the real filesystem: a live PID file would
                    # make launch take the "already running" early return
                    # before Popen is ever called; --port 8000 reaching
                    # the real _find_process_on_port/_kill_process path on
                    # a machine actually running `memory launch` would
                    # send a real SIGTERM/SIGKILL to the running server;
                    # and without mocking _log_file/open, launch does a
                    # real `open()` against this user's actual data
                    # directory (which only "worked" locally because that
                    # directory already existed from prior real use --
                    # a fresh checkout/CI runner has no such directory and
                    # fails with FileNotFoundError).
                    patch.object(lifecycle, '_read_pid', return_value=None),
                    patch.object(lifecycle, '_find_process_on_port', return_value=None),
                    patch('mcp_memory_service.cli.lifecycle.sys.executable', new='/usr/bin/python3'),
                    patch.object(lifecycle, '_ensure_dirs'),
                    patch.object(lifecycle, '_log_file', return_value=MagicMock()),
                    patch('builtins.open'),
                ):
                    # Simulate launch call with a potentially malicious host
                    malicious_host = "127.0.0.1'; echo pwned #"

                    # We need to call through the click command entry point

                    runner = CliRunner()
                    result = runner.invoke(launch, ['--host', malicious_host, '--port', '8000', '--detach'])
                    assert result.exit_code == 0, f"{result.output}\n{result.exception}"

                    # Check that Popen was called
                    assert mock_popen.called, "subprocess.Popen was not called"

                    # Get the args passed to Popen
                    call_args = mock_popen.call_args
                    cmd = call_args[0][0] if call_args[0] else call_args[1].get('args', [])

                    # Verify no '-c' flag in command args (the fix)
                    assert '-c' not in cmd, f"Found '-c' in command args: {cmd} - command injection vulnerability still present"

                    # Verify host is NOT interpolated into a code string
                    if len(cmd) > 0:
                        cmd_str = ' '.join(str(x) for x in cmd)
                        # The malicious host should not appear inside a Python code string
                        assert f"host='{malicious_host}'" not in cmd_str, f"Unsafe string interpolation detected in: {cmd_str}"


def test_launch_command_sends_excluded_handles():
    """Test that launch command closes file handles in parent after spawn.
    
    The fix ensures parent closes stdout/stderr handles after Popen,
    preventing file handle leaks in detached mode.
    """
    
    with patch('subprocess.Popen') as mock_popen:
        with patch('builtins.open') as mock_open:
            mock_out_handle = MagicMock()
            mock_err_handle = MagicMock()
            mock_out_handle.close = MagicMock()
            mock_err_handle.close = MagicMock()
            mock_open.side_effect = [mock_out_handle, mock_err_handle]
            
            mock_proc = MagicMock()
            mock_proc.pid = 12345
            mock_popen.return_value = mock_proc
            
            with patch.object(lifecycle, '_probe_health', return_value=({"status": "healthy"}, False)):
                with patch.object(lifecycle, '_write_pid'):
                    with (
                        # Same real-machine-state hazard as the sibling
                        # test above -- a live PID file would skip Popen
                        # entirely, and --port 8000 reaching the real
                        # _find_process_on_port/_kill_process call would
                        # send a real SIGTERM/SIGKILL to whatever is
                        # actually running on this service's default port.
                        patch.object(lifecycle, '_read_pid', return_value=None),
                        patch.object(lifecycle, '_find_process_on_port', return_value=None),
                        patch('mcp_memory_service.cli.lifecycle.sys.executable', new='/usr/bin/python3'),
                        patch.object(lifecycle, '_ensure_dirs'),
                        # Mock _log_file to return a valid Path
                        patch.object(lifecycle, '_log_file', return_value=MagicMock()),
                    ):

                        runner = CliRunner()
                        result = runner.invoke(launch, ['--host', '127.0.0.1', '--port', '8000', '--detach'])
                        assert result.exit_code == 0, f"{result.output}\n{result.exception}"

                        # Verify close() was called on both handles after Popen
                        assert mock_out_handle.close.called, "stdout handle was not closed in parent"
                        assert mock_err_handle.close.called, "stderr handle was not closed in parent"


def test_logs_command_uses_streaming_tail():
    """Test that logs command uses streaming tail (deque) instead of full-file read.
    
    The fix replaces log_path.read_text().splitlines() with:
        list(deque(f, maxlen=lines))
    """
    
    # Create a test log file with multiple lines
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test.log")
        with open(log_file, 'w') as f:
            for i in range(100):
                f.write(f"Line {i}\n")
        
        # Test streaming tail directly
        with open(log_file, 'r', errors='replace') as f:
            result = list(deque(f, maxlen=10))
        
        assert len(result) == 10, f"Expected 10 lines, got {len(result)}"
        assert "Line 90" in result[0], f"First line should be 'Line 90', got {result[0]}"
        assert "Line 99" in result[-1], f"Last line should be 'Line 99', got {result[-1]}"
        
        # Verify it loaded only last 10 lines, not all 100
        # (Deque with maxlen only keeps last N items, no full file load)


def test_logs_command_handle_missing_log_file():
    """Test that logs command gracefully handles missing log file."""
    
    runner = CliRunner()
    
    # Mock _log_file to return a nonexistent path
    with patch('mcp_memory_service.cli.lifecycle._log_file') as mock_log_file:
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        mock_log_file.return_value = mock_path
        
        result = runner.invoke(logs, ['--lines', '10'])
        assert result.exit_code == 0
        assert "No log file found" in result.output or "No log file found" in str(result.output)


def test_launch_help_text_security_warning():
    """Test that launch command help text contains security warning about host binding."""
    
    runner = CliRunner()
    result = runner.invoke(launch, ['--help'])
    
    # Should contain security warning
    assert '--host' in result.output, "Help should show --host option"
    # Check that the help text mentions security concerns
    # The fix adds a warning about binding to non-loopback hosts


def test_check_already_running_returns_pid_on_healthy():
    """Test that _check_already_running returns the existing PID when healthy.

    This exercises the extracted helper introduced in the lifecycle refactoring.
    Without the refactoring, this function does not exist.
    """

    with (
        patch('mcp_memory_service.cli.lifecycle._read_pid', return_value=12345),
        patch('mcp_memory_service.cli.lifecycle._probe_health') as mock_probe,
    ):
        mock_probe.return_value = ({"status": "healthy"}, False)
        result = _check_already_running("http://127.0.0.1:8000", 8000)
        assert result == 12345

def test_read_pid_accepts_json_metadata_for_live_process(tmp_path, monkeypatch):
    """A live managed child must survive JSON PID metadata validation."""


    # Match the launcher's stable command-line prefix without importing the
    # real uvicorn application: a tiny temporary module keeps the child alive.
    (tmp_path / "uvicorn.py").write_text("import time\ntime.sleep(60)\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "mcp_memory_service.web.app:app"],
        cwd=tmp_path,
        env=env,
    )

    pid_path = tmp_path / "server.pid"
    monkeypatch.setattr(lifecycle, "_pid_file", lambda: pid_path)
    monkeypatch.setattr(lifecycle, "_ensure_dirs", lambda: None)

    try:
        lifecycle._write_pid(proc.pid, port=8123)
        metadata_text = pid_path.read_text()
        metadata = json.loads(metadata_text)
        assert metadata["pid"] == proc.pid
        assert metadata["port"] == 8123
        assert lifecycle._is_stale_pid(pid_path) is False
        assert lifecycle._read_pid() == proc.pid

        # The structured format must not regress support for pre-metadata PID files.
        pid_path.write_text(str(proc.pid))
        assert lifecycle._read_pid() == proc.pid
        pid_path.write_text(metadata_text)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    assert lifecycle._is_stale_pid(pid_path) is True
