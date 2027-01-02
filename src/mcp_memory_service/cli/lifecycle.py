"""
Server lifecycle management for MCP Memory Service.

Provides cross-platform commands to launch, stop, restart, and monitor
the HTTP server as a background daemon process.

This module uses ONLY absolute imports from stdlib + click (plus the
stdlib-only mcp_memory_service.env_files), so it can
be loaded without triggering the heavy mcp_memory_service.__init__
(which loads torch/transformers and takes 20+ seconds).

⚠️  Do not add an import of mcp_memory_service.config (or any submodule,
e.g. config.transport) to this file. That import triggers load_dotenv
as a side effect, populating os.environ from the service's .env file.
_is_https_enabled() and _cli_allow_self_signed_certs() below both
deliberately read only os.environ for security-relevant decisions
(which scheme to probe, whether to disable TLS verification) -- a config
import anywhere in this file would silently reintroduce a .env fallback
both functions are designed to exclude.
"""

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

import click

# Stdlib only, unlike mcp_memory_service.config (see the module docstring).
from mcp_memory_service.env_files import dotenv_candidates as _dotenv_candidates

from .backends import STORAGE_BACKENDS

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────

def _data_dir() -> Path:
    """Return the platform-appropriate data directory for runtime files."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "mcp-memory"


def _pid_file() -> Path:
    return _data_dir() / "server.pid"


def _log_dir() -> Path:
    return _data_dir() / "logs"


def _log_file() -> Path:
    return _log_dir() / "server.log"


def _ensure_dirs() -> None:
    _data_dir().mkdir(parents=True, exist_ok=True)
    _log_dir().mkdir(parents=True, exist_ok=True)


# ─── PID management ───────────────────────────────────────────────────────────

def _read_pid() -> int | None:
    pid_path = _pid_file()
    if not pid_path.exists():
        return None
    try:
        content = pid_path.read_text().strip()
        # Support both old format (just an int) and new format (JSON with metadata)
        try:
            pid_info = json.loads(content)
        except (ValueError, TypeError):
            pid_info = content

        if isinstance(pid_info, dict):
            pid_value = pid_info.get("pid")
            if pid_value is None:
                return None
        else:
            pid_value = pid_info
        pid = int(pid_value)
    except (ValueError, TypeError, OSError):
        return None
    if _is_process_alive(pid):
        # Validate against stale PID files (PID reuse after reboot)
        if _is_stale_pid(pid_path):
            pid_path.unlink(missing_ok=True)
            return None
        return pid
    pid_path.unlink(missing_ok=True)
    return None


def _write_pid(
    pid: int, scheme: str = "http", port: int | None = None
) -> None:
    _ensure_dirs()
    # Record PID alongside the port, process creation time, and cmdline hint.
    # The port is ground truth for stop: a PID file must not make a process
    # serving a different port look like the requested server. The scheme
    # records what the server was actually launched with, so later commands
    # probe the right one instead of re-deriving it -- see _recorded_scheme().
    pid_info = {"pid": pid, "scheme": scheme}
    if port is not None:
        pid_info["port"] = port
    try:
        import psutil  # inline import: deferred so this third-party dependency doesn't load at module import time, matching this module's fast-load design
        proc = psutil.Process(pid)
        pid_info["create_time"] = proc.create_time()
        pid_info["cmdline_hint"] = " ".join(proc.cmdline()[:3]) if proc.cmdline() else ""
    except Exception:
        pass  # psutil not available — fall back to PID-only (less safe)
    _pid_file().write_text(json.dumps(pid_info))


def _remove_pid() -> None:
    _pid_file().unlink(missing_ok=True)


def _is_stale_pid(pid_path: Path) -> bool:
    """Check if the PID file points to a different process than the original.
    
    Handles PID reuse after reboot or counter rollover by comparing
    the recorded create_time and cmdline hint against the current process.
    Returns True if the PID is stale (different process).
    """
    try:
        pid_info = json.loads(pid_path.read_text().strip())
    except (ValueError, OSError):
        return True  # Can't parse — treat as stale
    
    if isinstance(pid_info, int):
        return False  # Old format (just an int) — can't validate, assume valid
    
    pid = pid_info.get("pid")
    if pid is None:
        return True
    
    recorded_create_time = pid_info.get("create_time")
    recorded_cmdline = pid_info.get("cmdline_hint", "")
    
    if recorded_create_time is not None:
        try:
            import psutil
            proc = psutil.Process(pid)
            current_create_time = proc.create_time()
            # If create times differ by more than 1 second, it's a different process
            if abs(current_create_time - recorded_create_time) > 1.0:
                return True  # Stale — PID was reused by a different process
            # Extra check: cmdline hint should match
            if recorded_cmdline:
                current_cmdline = " ".join(proc.cmdline()[:3]) if proc.cmdline() else ""
                if recorded_cmdline != current_cmdline:
                    return True  # Stale — different command
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return True  # Process doesn't exist — stale
        except Exception:
            pass  # psutil failed — can't validate, assume valid (benign)
    
    return False  # Not stale, or can't determine (psutil unavailable)


def _is_process_alive(pid: int) -> bool:
    """Check whether a process with the given PID is alive (cross-platform)."""
    if sys.platform == "win32":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return False
        except Exception:
            try:
                os.kill(pid, 0)
                return True
            except (ProcessLookupError, PermissionError):
                return False
    else:
        try:
            os.kill(pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False


# ─── Port scanning ────────────────────────────────────────────────────────────

def _find_process_on_port(port: int) -> int | None:
    """Find PID of the process listening on the given port (cross-platform)."""
    if sys.platform == "win32":
        try:
            result = subprocess.run(
                ["netstat", "-aon"],
                capture_output=True, text=True, timeout=5,
            )
            for line in result.stdout.splitlines():
                if f":{port} " in line and "LISTENING" in line:
                    parts = line.split()
                    if parts:
                        return int(parts[-1])
        except Exception:
            # netstat unavailable, timed out, or returned unparseable output —
            # treat as "no process found" so the caller can fall back to the
            # PID-file path. Logging would be noise during normal `memory info`.
            pass
    else:
        try:
            result = subprocess.run(
                # -sTCP:LISTEN: without it, lsof matches every socket
                # touching this port -- including established client
                # connections -- and splitlines()[0] (process-table
                # order, not connection role) can return a client's PID
                # instead of the actual listener's. -n -P skip DNS/service
                # name resolution, which otherwise risk blocking toward
                # the 5s timeout on a host with slow/broken DNS.
                ["lsof", "-n", "-P", "-sTCP:LISTEN", "-i", f":{port}", "-t"],
                capture_output=True, text=True, timeout=5,
            )
            if result.stdout.strip():
                return int(result.stdout.strip().splitlines()[0])
        except Exception:
            # lsof not installed, timed out, or returned no listener — treat
            # as "no process found" so the caller can fall back to the
            # PID-file path. Logging would be noise during normal `memory info`.
            pass
    return None


def _process_command_line(pid: int) -> list[str]:
    """Return a process command line, or an empty list when unavailable."""
    import psutil  # inline import: keep lifecycle module startup lightweight

    try:
        return psutil.Process(pid).cmdline()
    except (psutil.Error, OSError):
        return []


def _is_recorded_server(port_pid: int | None, pid: int | None) -> bool:
    """Return whether the port owner is the recorded process or its child.

    On Windows, a virtual environment's Scripts/python.exe is a launcher that
    runs the base interpreter as a child process. The PID that launch records
    is then the launcher, and the process listening on the port is its child.
    """
    if port_pid is None or pid is None:
        return False
    if port_pid == pid:
        return True
    import psutil  # inline import: keep lifecycle module startup lightweight

    try:
        return any(parent.pid == pid for parent in psutil.Process(port_pid).parents())
    except (psutil.Error, OSError, RuntimeError, ValueError):
        # On Linux psutil reads /proc, and raises RuntimeError or ValueError
        # when it cannot parse it (e.g. "line 'btime' not found in
        # /proc/stat"). If the parents can't be read, the port owner is not
        # known to be ours.
        return False


def _recorded_stop_target(pid: int | None, port_pid: int | None) -> int | None:
    """Return the process stop treats as the recorded server, or None.

    That is the recorded PID when nothing is found on the port, and the port
    owner when it is the recorded process or its child (the venv launcher on
    Windows). A port owned by anything else is not the recorded server.
    """
    if not pid:
        return None
    if port_pid is None:
        return pid
    return port_pid if _is_recorded_server(port_pid, pid) else None


def _is_memory_server_command(command_line: list[str]) -> bool:
    """Return whether a command line matches the detached launcher."""
    return any(
        command_line[index : index + 2] == ["-m", "uvicorn"]
        and command_line[index + 2].startswith("mcp_memory_service.")
        for index in range(len(command_line) - 2)
    )


def _stop_process_on_port(port: int, pid: int, force: bool) -> bool:
    """Stop a listener only when it is ours or the user explicitly forces it."""
    command_line = _process_command_line(pid)
    command_display = " ".join(command_line) if command_line else "<unavailable>"

    if not force and not _is_memory_server_command(command_line):
        raise click.ClickException(
            f"Refusing to stop PID {pid} on port {port}: its command line "
            f"does not match MCP Memory Service:\n  {command_display}\n"
            "Use --force only if you intend to terminate this process."
        )

    click.echo(f"Freeing port {port} (PID {pid}): {command_display}")
    if _kill_process(pid):
        click.echo("Process terminated.")
        return True

    click.echo(f"Could not terminate PID {pid}.", err=True)
    return False


def _kill_process(pid: int) -> bool:
    """Terminate a process gracefully, then forcefully if needed."""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                capture_output=True, timeout=5,
            )
        else:
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
            if _is_process_alive(pid):
                os.kill(pid, signal.SIGKILL)
        return True
    except Exception:
        return False


# ─── Health check ─────────────────────────────────────────────────────────────

def _is_https_enabled() -> bool:
    """Return True only if MCP_HTTPS_ENABLED is explicitly set in the
    environment. Deliberately reads only os.environ, not a .env file:
    this decides which scheme the health check probes with, and a
    stray .env file in whatever directory happens to be cwd shouldn't
    be able to silently redirect that probe onto HTTPS (or off it).
    Same discipline as _cli_allow_self_signed_certs() below, for the
    same reason -- previously this function had its own .env fallback,
    deliberately left untouched and out of scope when that sibling
    function was introduced; this closes that gap.

    See the module docstring for why this file must not import
    mcp_memory_service.config -- doing so would silently reintroduce
    the .env fallback removed here.

    Accepted values match config.base.safe_get_bool_env()'s truthy set
    (true/1/yes/on/enabled) -- kept in sync manually since this
    function can't import that module. See run_server.py and
    check_http_server.py for the same duplication under the same
    constraint."""
    return os.environ.get("MCP_HTTPS_ENABLED", "").strip().lower() in ("1", "true", "yes", "on", "enabled")  # sync with config.base.safe_get_bool_env


def _server_env(name: str) -> str | None:
    """Read a server-side setting the way the spawned child will see it:
    os.environ first, then the .env file config.base would load.

    Deliberately uses dotenv_values(), which returns a dict, rather than
    load_dotenv(), which writes into os.environ. Nothing here may leak .env
    into the process environment -- _is_https_enabled() and
    _cli_allow_self_signed_certs() read os.environ precisely because a stray
    .env must not be able to steer them. Precedence matches config.base's
    load_dotenv(override=False): a real environment variable wins."""
    value = os.environ.get(name)
    if value is not None:
        return value
    from dotenv import dotenv_values  # inline import: third-party, kept out of module load per this module's fast-load design
    for env_file in _dotenv_candidates():
        try:
            if env_file.exists():
                return dotenv_values(env_file).get(name)
        except (OSError, PermissionError):
            continue
    return None


class CertificateGenerationError(RuntimeError):
    """Raised when a development TLS certificate cannot be generated."""


def _existing_cert_valid(cert_file: Path, key_file: Path) -> bool:
    """Reuse a readable certificate only while it has more than a week left."""
    if not cert_file.is_file() or not key_file.is_file():
        return False
    try:
        result = subprocess.run(
            ["openssl", "x509", "-in", str(cert_file), "-noout", "-enddate"],
            capture_output=True, text=True, check=True,
        )
        expiry = datetime.strptime(result.stdout.split("=", 1)[1].strip(),
                                   "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
        return expiry > datetime.now(timezone.utc) + timedelta(days=7)
    except (IndexError, ValueError, subprocess.SubprocessError):
        return False


def _local_certificate_ip() -> str | None:
    """Best-effort local address discovery without sending a UDP payload."""
    udp_socket = None
    try:
        udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_socket.connect(("8.8.8.8", 80))
        return udp_socket.getsockname()[0]
    except OSError:
        return None
    finally:
        if udp_socket is not None:
            udp_socket.close()


def _san_entries(additional_ips: str | None, additional_hostnames: str | None) -> list[str]:
    """Build deduplicated local and explicitly configured certificate names."""
    entries = ["DNS:memory.local", "DNS:localhost", "DNS:*.local", "IP:127.0.0.1", "IP:::1"]
    local_ip = _local_certificate_ip()
    if local_ip and local_ip != "127.0.0.1":
        entries.append(f"IP:{local_ip}")
    for kind, values in (("IP", additional_ips), ("DNS", additional_hostnames)):
        for value in (values or "").split(","):
            entry = f"{kind}:{value.strip()}"
            if value.strip() and entry not in entries:
                entries.append(entry)
    return entries


def generate_self_signed_certificate(
    cert_dir: Path | None = None,
    additional_ips: str | None = None,
    additional_hostnames: str | None = None,
) -> tuple[str, str]:
    """Generate or reuse a development certificate in the user's runtime directory.

    Certificates are reused while valid for more than seven days. Additional
    names are included when generating a new certificate.
    """
    destination = cert_dir or _data_dir() / "certs"
    cert_file = destination / "cert.pem"
    key_file = destination / "key.pem"
    try:
        destination.mkdir(parents=True, exist_ok=True, mode=0o700)
        if _existing_cert_valid(cert_file, key_file):
            return str(cert_file), str(key_file)
        san_entries = _san_entries(additional_ips, additional_hostnames)
        subprocess.run(["openssl", "genrsa", "-out", str(key_file), "2048"],
                       check=True, capture_output=True)
        subprocess.run(
            ["openssl", "req", "-new", "-x509", "-key", str(key_file),
             "-out", str(cert_file), "-days", "365", "-subj",
             "/C=US/ST=Local/L=Local/O=MCP Memory Service/CN=memory.local",
             "-addext", f"subjectAltName={','.join(san_entries)}"],
            check=True, capture_output=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CertificateGenerationError(
            "Could not generate a self-signed certificate with OpenSSL"
        ) from exc
    return str(cert_file), str(key_file)


def _generate_server_certificate() -> tuple[str, str]:
    """Translate development-certificate failure into a CLI startup error."""
    try:
        return generate_self_signed_certificate(
            additional_ips=_server_env("MCP_SSL_ADDITIONAL_IPS"),
            additional_hostnames=_server_env("MCP_SSL_ADDITIONAL_HOSTNAMES"),
        )
    except CertificateGenerationError as exc:
        raise click.ClickException(
            f"{exc}. Install OpenSSL, configure MCP_SSL_CERT_FILE and "
            "MCP_SSL_KEY_FILE, or unset MCP_HTTPS_ENABLED to serve HTTP."
        ) from exc


class _ServerTls(NamedTuple):
    """What the spawned server needs in order to serve the configured scheme.

    Carries ready-to-splice arguments rather than a bare on/off flag, so the
    two spawn sites stay branch-free: the background path appends cli_args to
    the uvicorn command line, the foreground path expands uvicorn_kwargs into
    uvicorn.run(). Both are empty for plain HTTP."""
    scheme: str
    cli_args: list
    uvicorn_kwargs: dict


_NO_TLS = _ServerTls("http", [], {})


def _resolve_server_tls() -> _ServerTls:
    """Return the TLS configuration for the server to be spawned.

    `memory launch` used to build a fixed uvicorn command line with no SSL
    arguments at all, so a deployment configured for HTTPS came back up on
    plain HTTP after `memory restart` -- silently, and with `memory info`
    reporting http:// in agreement. scripts/server/run_http_server.py did
    honour the same settings, so the two entry points disagreed.

    Raises ClickException rather than falling back to HTTP: a server that
    was asked for TLS and cannot provide it must not come up unencrypted
    while looking healthy. When neither certificate path is configured, the
    shared development-certificate generator provides the same behaviour as
    scripts/server/run_http_server.py.
    """
    raw = (_server_env("MCP_HTTPS_ENABLED") or "").strip().lower()
    # sync with config.base.safe_get_bool_env
    if raw not in ("1", "true", "yes", "on", "enabled"):
        return _NO_TLS

    cert_file = _server_env("MCP_SSL_CERT_FILE")
    key_file = _server_env("MCP_SSL_KEY_FILE")
    if bool(cert_file) != bool(key_file):
        missing_name = "MCP_SSL_KEY_FILE" if cert_file else "MCP_SSL_CERT_FILE"
        raise click.ClickException(
            f"MCP_HTTPS_ENABLED is set but {missing_name} is not. Set both "
            "certificate paths, remove both to generate a development "
            "certificate, or unset MCP_HTTPS_ENABLED to serve HTTP."
        )
    if not cert_file:
        cert_file, key_file = _generate_server_certificate()

    for name, value in (("MCP_SSL_CERT_FILE", cert_file), ("MCP_SSL_KEY_FILE", key_file)):
        if not Path(value).is_file():
            raise click.ClickException(
                f"{name}={value!r} does not exist or is not a file. "
                "Refusing to start on plain HTTP with TLS requested."
            )
    return _ServerTls(
        "https",
        ["--ssl-certfile", cert_file, "--ssl-keyfile", key_file],
        {"ssl_certfile": cert_file, "ssl_keyfile": key_file},
    )


def _recorded_scheme() -> str | None:
    """Return the scheme the running server was actually launched with, as
    recorded in the PID file, or None if there is nothing to go on.

    Ground truth beats inference: _is_https_enabled() answers "should this
    CLI *probe* over HTTPS" from os.environ alone, on purpose. But the
    server's own TLS config legitimately comes from .env (see
    _resolve_server_tls), so those two can disagree -- and when they do, an
    HTTPS server gets probed over HTTP, the health check fails, and launch
    tears down a child that started perfectly well. Recording what was
    launched removes the guess without loosening _is_https_enabled()."""
    pid_path = _pid_file()
    try:
        pid_info = json.loads(pid_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(pid_info, dict):
        return None
    scheme = pid_info.get("scheme")
    return scheme if scheme in ("http", "https") else None


def _recorded_port() -> int | None:
    """Return the server port recorded in the PID file, if available.

    Older PID files do not contain a port. Returning None for those files
    preserves the legacy command-line ownership fallback in ``stop``.
    """
    pid_path = _pid_file()
    try:
        pid_info = json.loads(pid_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(pid_info, dict):
        return None
    port = pid_info.get("port")
    if isinstance(port, bool) or port is None:
        return None
    try:
        port = int(port)
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def _resolve_lifecycle_port(http_port: int | None) -> int:
    """Resolve the port for commands that operate on an existing server."""
    if http_port is not None:
        return http_port
    configured_port = os.environ.get("MCP_HTTP_PORT")
    if configured_port is not None:
        return int(configured_port)
    return _recorded_port() or 8000


def _refuse_recorded_port_mismatch(pid: int | None, port: int) -> bool:
    """Report and reject a lifecycle operation targeting the wrong port."""
    recorded_port = _recorded_port()
    if pid and recorded_port is not None and recorded_port != port:
        click.echo(
            f"Refusing to stop PID {pid}: PID file records port "
            f"{recorded_port}, not requested port {port}."
        )
        return True
    return False


def _base_url(host: str, port: int, scheme: str | None = None) -> str:
    scheme = scheme or _recorded_scheme() or ("https" if _is_https_enabled() else "http")
    return f"{scheme}://{host}:{port}"


def _cli_allow_self_signed_certs() -> bool:
    """Return True only if MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS is explicitly
    enabled in the environment. Defaults to False (verify). Deliberately
    reads only os.environ, not a .env file: a flag that disables this
    CLI's only line of MITM defense should require an explicit, visible
    environment variable, not a value read from a stray .env file in
    whatever directory happens to be the current working directory.
    Matches the name examples/http-mcp-bridge.js already uses for the
    identical opt-in. Not shared with opencode (its own
    OPENCODE_MEMORY_ALLOW_SELF_SIGNED_CERTS) or claude-hooks (a
    config-file `allowSelfSignedCerts` boolean, not an env var) -- a
    homelab deployment pointing all of these at one self-signed endpoint
    still needs to set each of the three separately."""
    return os.environ.get("MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS", "").strip().lower() in (
        "1", "true", "yes",
    )


_self_signed_warning_shown = False
_ssl_failure_warning_shown = False


def _warn_self_signed_bypass_once() -> None:
    """Print the MITM warning at most once per process -- callers like
    `launch` poll _probe_health dozens of times per invocation, and a
    security warning that scrolls by 60 times trains users to ignore it."""
    global _self_signed_warning_shown
    if not _self_signed_warning_shown:
        _self_signed_warning_shown = True
        click.echo(
            "WARNING: TLS certificate validation DISABLED "
            "(MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS). This leaves the connection "
            "vulnerable to MITM -- use only for local development with "
            "self-signed certs. To trust a real internal CA instead, set "
            "SSL_CERT_FILE to its bundle path.",
            err=True,
        )


def _warn_ssl_failure_once(url: str, err: Exception) -> None:
    """Print a TLS-failure diagnostic at most once per process -- same
    reasoning as _warn_self_signed_bypass_once. Only recommends the
    self-signed opt-in for an actual certificate-verification failure
    (ssl.SSLCertVerificationError); a plain ssl.SSLError from something
    else (protocol mismatch, e.g. MCP_HTTPS_ENABLED=true against a server
    that's actually speaking plain HTTP) gets a different message, since
    that opt-in cannot fix it and would be reached with it already on
    (CERT_NONE makes SSLCertVerificationError impossible once opted in)."""
    import ssl  # inline import: matches this module's stdlib-only, no-heavy-import-at-load-time design
    global _ssl_failure_warning_shown
    if _ssl_failure_warning_shown:
        return
    _ssl_failure_warning_shown = True
    if isinstance(err, ssl.SSLCertVerificationError):
        click.echo(
            f"WARNING: TLS certificate verification failed for {url} ({err}). "
            "If this is a local self-signed certificate, set "
            "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true -- development only, "
            "it disables MITM protection.",
            err=True,
        )
    else:
        click.echo(
            f"WARNING: TLS error talking to {url} ({err}). If the server "
            "isn't actually running HTTPS, unset MCP_HTTPS_ENABLED; "
            "otherwise this may be a network issue or an incompatible TLS "
            "configuration.",
            err=True,
        )


def _probe_health(url: str, timeout: int = 3) -> tuple[dict | None, bool]:
    """GET a JSON endpoint. Returns (parsed_body_or_None, tls_blocked),
    where tls_blocked is True only for a certificate-verification failure
    specifically (not any other TLS or connection error) -- the one case
    where a None result likely means "something is listening and probably
    healthy, just unverifiable" rather than "not running." Callers that
    decide whether to kill and restart a process based on a failed health
    check need that distinction: killing a working server because its
    self-signed cert wasn't in the trust store would be a regression, not
    a fix.

    Certificate verification stays on unless MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS
    opts out. Warns when the bypass actually fires -- this
    disables certificate validation and is this CLI's only line of MITM
    defense against its own configured HTTPS endpoint, so it should never
    be silent. A verification failure that reaches here without the opt-in
    also gets a one-line pointer to that flag, instead of the generic
    "server not responding" a caller would otherwise see.

    Note: urllib wraps every failure raised inside urlopen's connection
    handling -- including ssl.SSLError -- in a urllib.error.URLError, so
    the real exception is on `.reason`, not the caught object itself.
    Catching bare ssl.SSLError here would never match a real handshake
    failure.
    """
    import ssl  # inline import: matches this module's stdlib-only, no-heavy-import-at-load-time design
    import urllib.error  # inline import: see above
    import urllib.request  # inline import: see above
    ctx = None
    if url.startswith("https:") and _cli_allow_self_signed_certs():
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        _warn_self_signed_bypass_once()
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode()), False
    except (ssl.SSLError, urllib.error.URLError) as e:
        reason = e.reason if isinstance(e, urllib.error.URLError) else e
        if isinstance(reason, ssl.SSLError):
            _warn_ssl_failure_once(url, reason)
            return None, isinstance(reason, ssl.SSLCertVerificationError)
        return None, False
    except Exception:
        return None, False


# ─── Log reading with streaming tail (no full-file load) ──────────────────────

def _read_log_tail(lines: int = 30) -> list[str]:
    """Read the last N lines of log file using streaming tail (deque).
    
    Uses collections.deque with maxlen to efficiently read only the last N lines
    without loading the entire file into memory.
    """
    log_path = _log_file()
    if not log_path.exists():
        return []
    
    try:
        with open(log_path, 'r', errors='replace') as f:
            # Stream through file, keeping only last N lines in deque
            return list(deque(f, maxlen=lines))
    except Exception:
        return []


# ─── Click commands ───────────────────────────────────────────────────────────

@click.command()
@click.option("--host", "http_host", default=None,
              help="HTTP server host (default: 127.0.0.1)")
@click.option("--port", "http_port", default=None, type=int,
              help="HTTP server port (default: 8000 or MCP_HTTP_PORT)")
@click.option("--detach/--foreground", "detach", default=True,
              help="Run server in background (default) or foreground")
@click.option("--storage-backend", "-s", default=None,
              type=click.Choice(STORAGE_BACKENDS),
              help="Storage backend to use")
@click.option("--debug", is_flag=True, help="Enable debug logging")
@click.pass_context
def launch(ctx, http_host, http_port, detach, storage_backend, debug):
    """Start the HTTP memory server (background by default).

    ⚠️  SECURITY WARNING: Binding to non-loopback hosts (e.g., 0.0.0.0)
    exposes the API to your network. Use authentication and/or firewall
    rules in production. Intended for development or trusted networks only.

    Equivalent to 'memory server --http' but with lifecycle management:
    PID tracking, log redirection, and automatic health-check polling.

    Use --foreground to run attached (same as 'memory server --http').
    """
    host = http_host or os.environ.get("MCP_HTTP_HOST", "127.0.0.1")
    port = http_port or int(os.environ.get("MCP_HTTP_PORT", "8000"))
    tls = _resolve_server_tls()
    base_url = _base_url(host, port, scheme=tls.scheme)

    os.environ["MCP_HTTP_HOST"] = host
    os.environ["MCP_HTTP_PORT"] = str(port)
    # Pass through MCP_ALLOW_ANONYMOUS_ACCESS unchanged — do NOT force a default.
    # If the user set it explicitly (or via .env), respect that.
    # If unset, the server's own default applies (which does NOT set it at all,
    # requiring authentication). This is consistent with `memory server --http`.
    if storage_backend:
        os.environ["MCP_MEMORY_STORAGE_BACKEND"] = storage_backend
    if debug:
        logging.basicConfig(level=logging.DEBUG)

    existing_pid = _check_already_running(base_url, port)
    if existing_pid:
        return

    if not detach:
        _run_foreground(host, port, debug, tls)
        return

    _run_background(host, port, tls, base_url)


def _check_already_running(base_url: str, port: int) -> int | None:
    """Check if a server is already running. Returns PID if handled (caller
    should return), None if launch should proceed."""
    existing_pid = _read_pid()
    if not existing_pid:
        # Kill any stale process on the port
        port_pid = _find_process_on_port(port)
        if port_pid:
            # Same ownership check as stop: a listener with no PID file of ours
            # is not automatically ours to kill.
            _stop_process_on_port(port, port_pid, force=False)
            time.sleep(0.5)
        return None

    health, tls_blocked = _probe_health(f"{base_url}/api/health")
    if health and health.get("status") == "healthy":
        click.echo(f"Server already running (PID {existing_pid})")
        click.echo(f"  Dashboard: {base_url}")
        return existing_pid

    if tls_blocked:
        # _read_pid() already filters out dead PIDs, so existing_pid
        # being truthy means this process is alive. A cert-verification
        # failure then means something is listening and likely healthy
        # -- killing and relaunching it here would be a regression for
        # a self-signed-cert user who upgraded, not a helpful recovery
        # from a genuinely stopped server.
        click.echo(
            f"Process {existing_pid} appears to be running, but its "
            "certificate could not be verified, so health could not be confirmed."
        )
        click.echo(
            "If this is a known self-signed certificate, set "
            "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true and re-run, "
            f"verify manually at {base_url}/api/health, or run "
            "'memory stop' first if you want to force a restart."
        )
        click.echo(
            "Not restarting an already-running process based on an "
            "unverifiable health check."
        )
        return existing_pid

    # PID exists but server is unhealthy — kill stale process on port
    port_pid = _find_process_on_port(port)
    if port_pid and port_pid != existing_pid:
        _stop_process_on_port(port, port_pid, force=False)
        time.sleep(0.5)
    return None


def _run_foreground(host: str, port: int, debug: bool, tls: _ServerTls) -> None:
    """Run the server in the foreground (attached)."""
    click.echo(f"Starting {tls.scheme.upper()} server on {host}:{port}...")
    from mcp_memory_service.web.app import app  # heavy import
    import uvicorn  # inline import: heavy dependency, avoided at module load time
    uvicorn.run(app, host=host, port=port,
                log_level="debug" if debug else "info", **tls.uvicorn_kwargs)


def _spawn_child(host: str, port: int, tls: _ServerTls) -> subprocess.Popen:
    """Spawn the uvicorn child process and return it."""
    _ensure_dirs()
    log_out = _log_file()
    log_err = log_out.with_suffix(".err")

    cmd = [
        sys.executable, "-m", "uvicorn",
        "mcp_memory_service.web.app:app",
        "--host", host, "--port", str(port), "--log-level", "info",
    ]
    # uvicorn's CLI knows nothing about MCP_HTTPS_ENABLED -- translating the
    # config into these flags is exactly the step that was missing, and its
    # absence downgraded HTTPS deployments to plain HTTP on every restart.
    # Empty for plain HTTP, so no branch is needed here.
    cmd += tls.cli_args

    log_out_handle = open(log_out, "a")
    log_err_handle = open(log_err, "a")
    # Build child env: pass through current env with host/port overrides.
    # Do NOT force MCP_ALLOW_ANONYMOUS_ACCESS — respect user's explicit setting.
    child_env = {**os.environ, "MCP_HTTP_PORT": str(port), "MCP_HTTP_HOST": host}

    try:
        popen_kwargs = {
            "stdout": log_out_handle, "stderr": log_err_handle,
            "stdin": subprocess.DEVNULL, "env": child_env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NO_WINDOW", 0x08000000)
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kwargs)
        log_out_handle.close()
        log_err_handle.close()
    except Exception:
        log_out_handle.close()
        log_err_handle.close()
        raise
    return proc


def _poll_until_ready(proc: subprocess.Popen, base_url: str, port: int) -> None:
    """Poll the health endpoint until the server is ready or times out."""
    click.echo("Waiting for server to start...")
    saw_tls_block = False
    for _ in range(60):
        time.sleep(0.5)
        health, tls_blocked = _probe_health(f"{base_url}/api/health")
        if health and health.get("status") == "healthy":
            _report_started(proc, base_url, health)
            return
        saw_tls_block = saw_tls_block or tls_blocked
        if proc.poll() is not None:
            # Child has exited -- further polling is pointless.
            break
        if tls_blocked and _is_recorded_server(_find_process_on_port(port), proc.pid):
            # A cert-verification failure will never resolve itself by
            # polling again -- stop wasting the remaining time. Confirmed
            # via port ownership, not just "child hasn't exited": uvicorn
            # does its heavy import (config.load()) before binding the
            # socket, so during that window the child is alive but not
            # yet listening, and a probe hitting a *different* process
            # already on the port would also read as tls_blocked. Only
            # trust the message once our own child is the one that
            # actually answered. _find_process_on_port requires lsof/
            # netstat; on a host without either it always returns None,
            # so this never fires and polling continues to the timeout
            # below -- saw_tls_block still gets that case a useful hint.
            click.echo(
                f"Server process started (PID {proc.pid}), but its certificate "
                "could not be verified."
            )
            click.echo(
                "If this is a known self-signed certificate, set "
                "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true and check again with "
                "'memory health'."
            )
            return

    _report_launch_failure(proc, saw_tls_block)


def _report_started(proc: subprocess.Popen, base_url: str, health: dict) -> None:
    """Print the success banner once the child answered healthy."""
    click.echo(f"Server started (PID {proc.pid})")
    click.echo(f"  Dashboard: {base_url}")
    click.echo(f"  API docs:   {base_url}/docs")
    if health.get("version"):
        click.echo(f"  Version:    {health['version']}")
    if health.get("storage_backend"):
        click.echo(f"  Backend:    {health['storage_backend']}")


def _report_launch_failure(proc: subprocess.Popen, saw_tls_block: bool) -> None:
    """Report why the server failed to become healthy."""
    if proc.poll() is not None:
        # A dead child could have exited for any reason (e.g. EADDRINUSE
        # because a pre-existing, unrelated service already owns the
        # port) -- a cert failure seen while polling may belong to that
        # other service, not to anything of ours, so the self-signed hint
        # below is intentionally reserved for the genuine-timeout case.
        click.echo(
            f"Server process (PID {proc.pid}) exited with code {proc.returncode} "
            "before becoming healthy."
        )
    else:
        click.echo(f"Server process started (PID {proc.pid}) but health check timed out.")
        if saw_tls_block:
            click.echo(
                "A certificate-verification failure was seen while polling. If "
                "this is a known self-signed certificate, set "
                "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true and check again with "
                "'memory health'."
            )
    click.echo(f"Check logs: {_log_file()}")
    click.echo("Verify with: memory health")


def _run_background(host: str, port: int, tls: _ServerTls, base_url: str) -> None:
    """Spawn server in background and poll until ready."""
    click.echo(f"Starting memory server on port {port}...")
    proc = _spawn_child(host, port, tls)
    _write_pid(proc.pid, scheme=tls.scheme, port=port)
    _poll_until_ready(proc, base_url, port)


@click.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
@click.option(
    "--force",
    is_flag=True,
    help="Terminate a port owner even when it is not MCP Memory Service",
)
def stop(http_host, http_port, force):
    """Stop a background memory server.

    Returns False only when it refused to act (the recorded port does not
    match), which restart() treats as "do not launch"; True otherwise.
    """
    host = http_host or os.environ.get("MCP_HTTP_HOST", "127.0.0.1")
    port = _resolve_lifecycle_port(http_port)

    pid = _read_pid()
    if _refuse_recorded_port_mismatch(pid, port):
        return False

    port_pid = _find_process_on_port(port)
    stopped = False
    target = _recorded_stop_target(pid, port_pid)

    if target:
        click.echo(f"Stopping PID {target}...")
        if _stop_process_on_port(port, target, force):
            _remove_pid()
            stopped = True
    elif pid:
        click.echo(
            f"Refusing to stop PID {pid}: it does not own port {port}."
        )

    if port_pid and port_pid != target:
        stopped = _stop_process_on_port(port, port_pid, force) or stopped

    if stopped:
        time.sleep(0.5)
        click.echo("Server stopped.")
    else:
        base_url = _base_url(host, port)
        health, tls_blocked = _probe_health(f"{base_url}/api/health")
        if health:
            click.echo("Server responds but no managed PID found. Checking port owner...")
            port_pid_now = _find_process_on_port(port)
            if port_pid_now:
                if _stop_process_on_port(port, port_pid_now, force):
                    click.echo("Server stopped.")
            else:
                click.echo("Could not find process on port. Stop manually.")
        elif tls_blocked:
            click.echo(
                "Something is listening on this port, but its certificate "
                "could not be verified, so it can't be confirmed as the "
                "memory server."
            )
            click.echo(
                "If this is a known self-signed certificate, set "
                "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true and re-run, or "
                "stop it manually if it's not the memory server."
            )
        else:
            click.echo("Server is not running.")
    return True


@click.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
@click.option("--storage-backend", "-s", default=None,
              type=click.Choice(STORAGE_BACKENDS),
              help="Storage backend to use (reads from running server if omitted)")
@click.option("--debug", is_flag=True, help="Enable debug logging")
@click.pass_context
def restart(ctx, http_host, http_port, storage_backend, debug):
    """Restart the memory server (stop + launch).
    
    Preserves --storage-backend and --debug flags. If --storage-backend is
    not provided, attempts to read the current backend from the running
    server's health endpoint before restarting.
    """
    host = http_host or os.environ.get("MCP_HTTP_HOST", "127.0.0.1")
    port = _resolve_lifecycle_port(http_port)
    pid = _read_pid()
    if _refuse_recorded_port_mismatch(pid, port):
        return
    base_url = _base_url(host, port)
    
    # If storage_backend not specified, try to read it from the running server
    if storage_backend is None:
        health, tls_blocked = _probe_health(f"{base_url}/api/health")
        if health and health.get("storage_backend"):
            storage_backend = health["storage_backend"]
            # Normalize: server may return "sqlite_vec" or "sqlite-vec"
            if storage_backend not in STORAGE_BACKENDS:
                storage_backend = None  # Unknown backend, let launch use its default
        elif tls_blocked:
            click.echo(
                "Could not confirm the current storage backend because the "
                "server's certificate could not be verified. Restarting "
                "without an explicit backend -- the server will fall back "
                "to its own configuration (.env or environment), which may "
                "not be what you expect. Pass --storage-backend explicitly "
                "to be sure.",
                err=True,
            )
    
    click.echo("Restarting server...")
    stopped = ctx.invoke(stop, http_host=http_host, http_port=port)
    if stopped is False:
        return
    time.sleep(1)
    ctx.invoke(launch, http_host=http_host, http_port=port,
               detach=True, storage_backend=storage_backend, debug=debug)


@click.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
def status(http_host, http_port):
    """Show server status (running/stopped, PID, backend info)."""
    host = http_host or os.environ.get("MCP_HTTP_HOST", "127.0.0.1")
    port = http_port or int(os.environ.get("MCP_HTTP_PORT", "8000"))
    base_url = _base_url(host, port)

    pid = _read_pid()
    health, tls_blocked = _probe_health(f"{base_url}/api/health")

    click.echo()
    click.echo("  MCP Memory Service")
    click.echo("  ==========================")
    click.echo()

    if health and health.get("status") == "healthy":
        click.echo("  Status:    ACTIVE")
        click.echo(f"  Port:      {port}")
        click.echo(f"  Dashboard: {base_url}")
        if pid:
            click.echo(f"  PID:       {pid}")
        if health.get("version"):
            click.echo(f"  Version:   {health['version']}")
        if health.get("storage_backend"):
            click.echo(f"  Backend:   {health['storage_backend']}")
    elif tls_blocked:
        click.echo("  Status:    UNKNOWN (certificate unverifiable)")
        click.echo(f"  Port:      {port}")
        click.echo(f"  Dashboard: {base_url}")
        if pid:
            click.echo(f"  PID:       {pid}")
        click.echo()
        click.echo("  Something is listening on this port, but its certificate")
        click.echo("  could not be verified. If this is a known self-signed")
        click.echo("  certificate, set MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true")
        click.echo("  and check again.")
    else:
        click.echo("  Status:    INACTIVE")
        click.echo(f"  Port:      {port}")
        click.echo()
        click.echo("  Start with: memory launch")

    log_path = _log_file()
    if log_path.exists():
        size_kb = log_path.stat().st_size / 1024
        click.echo(f"  Log:       {log_path} ({size_kb:.1f} KB)")

    click.echo()


@click.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
def health_cmd(http_host, http_port):
    """Check if the memory server HTTP API is reachable (detailed)."""
    host = http_host or os.environ.get("MCP_HTTP_HOST", "127.0.0.1")
    port = http_port or int(os.environ.get("MCP_HTTP_PORT", "8000"))
    base_url = _base_url(host, port)

    health, tls_blocked = _probe_health(f"{base_url}/api/health")
    if health:
        click.echo(json.dumps(health, indent=2))
    elif tls_blocked:
        # The /health/detailed probe would fail the identical way for the
        # identical reason -- skip it rather than wait out a second doomed
        # request before showing the same diagnostic.
        click.echo("Something is listening, but its certificate could not be verified.")
        click.echo("If this is a known self-signed certificate, set "
                   "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true and check again.")
        sys.exit(1)
    else:
        detailed, detailed_tls_blocked = _probe_health(f"{base_url}/api/health/detailed")
        if detailed:
            click.echo(json.dumps(detailed, indent=2))
        elif detailed_tls_blocked:
            click.echo("Something is listening, but its certificate could not be verified.")
            click.echo("If this is a known self-signed certificate, set "
                       "MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS=true and check again.")
            sys.exit(1)
        else:
            click.echo("Server is not reachable.")
            click.echo("Start with: memory launch")
            sys.exit(1)


@click.command()
@click.option("--lines", "-n", default=30, type=int, help="Number of lines to show")
def logs(lines):
    """Show recent server log entries.
    
    Reads only the last N lines from the log file using streaming tail,
    avoiding loading the entire file into memory.
    """
    log_lines = _read_log_tail(lines)
    if not log_lines:
        click.echo("No log file found.")
        click.echo(f"Expected at: {_log_file()}")
        return
        
    for line in log_lines:
        click.echo(line.rstrip('\n\r'))
