"""TLS verification for delta-sync peers (#2153).

`_resolve_sync_peers` reads MCP_SYNC_PEER_VERIFY_SSL and MCP_SYNC_PEER_SSL_CA_FILE
and hands the result to `RemoteHTTPStorage`, which passes it to `httpx.AsyncClient`.
The first group of tests checks the value that reaches the client for each
combination; the last two run a real request against a local HTTPS server whose
certificate comes from a throwaway CA.
"""

import datetime
import http.server
import ipaddress
import logging
import ssl
import threading
from unittest.mock import MagicMock

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from mcp_memory_service.consolidation.scheduler import ConsolidationScheduler
from mcp_memory_service.storage import remote_http
from mcp_memory_service.storage.remote_http import RemoteHTTPStorage

_TLS_VARS = ("MCP_SYNC_PEER_VERIFY_SSL", "MCP_SYNC_PEER_SSL_CA_FILE")


class _FakeConsolidator:
    def __init__(self):
        self.storage = MagicMock()
        self.health_monitor = None


def _scheduler():
    return ConsolidationScheduler(_FakeConsolidator(), schedule_config={}, enabled=False)


@pytest.fixture
def sync_env(monkeypatch):
    monkeypatch.setenv("MCP_SYNC_PEERS", "hub")
    monkeypatch.setenv("MCP_SYNC_PEER_URL", "https://127.0.0.1:1")
    for var in _TLS_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


@pytest.fixture
def client_kwargs(monkeypatch):
    """Record the keyword arguments every RemoteHTTPStorage passes to httpx.AsyncClient."""
    seen = []
    real = httpx.AsyncClient

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(remote_http.httpx, "AsyncClient", recording)
    return seen


def _make_ca_and_server_cert(tmp_path):
    """A throwaway CA and a server certificate for 127.0.0.1 signed by it."""
    now = datetime.datetime.now(datetime.UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-2153-ca")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name).issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True,
                crl_sign=True, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    srv_key = ec.generate_private_key(ec.SECP256R1())
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_file = tmp_path / "server.pem"
    cert_file.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    key_file = tmp_path / "server.key"
    key_file.write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_file, cert_file, key_file


# ---- what reaches httpx.AsyncClient -------------------------------------------------

def test_default_keeps_verification_on(sync_env, client_kwargs):
    peers = _scheduler()._resolve_sync_peers()
    assert [peer_id for peer_id, _ in peers] == ["hub"]
    assert client_kwargs[-1]["verify"] is True


def test_verify_false_disables_and_warns_once_per_peer(sync_env, client_kwargs, caplog):
    sync_env.setenv("MCP_SYNC_PEER_VERIFY_SSL", "false")
    sch = _scheduler()
    with caplog.at_level(logging.WARNING, logger="mcp_memory_service.consolidation.scheduler"):
        sch._resolve_sync_peers()
        sch._resolve_sync_peers()  # every cycle resolves the peers again
    assert client_kwargs[-1]["verify"] is False
    warnings = [r for r in caplog.records if "MCP_SYNC_PEER_VERIFY_SSL=false" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]


def test_unrecognised_value_keeps_verification_on(sync_env, client_kwargs):
    sync_env.setenv("MCP_SYNC_PEER_VERIFY_SSL", "flase")
    _scheduler()._resolve_sync_peers()
    assert client_kwargs[-1]["verify"] is True


def test_ca_file_becomes_an_ssl_context(sync_env, client_kwargs, tmp_path):
    ca_file, _, _ = _make_ca_and_server_cert(tmp_path)
    sync_env.setenv("MCP_SYNC_PEER_SSL_CA_FILE", str(ca_file))
    _scheduler()._resolve_sync_peers()
    verify = client_kwargs[-1]["verify"]
    assert isinstance(verify, ssl.SSLContext)
    assert verify.verify_mode == ssl.CERT_REQUIRED and verify.check_hostname


def test_ca_file_wins_over_verify_false(sync_env, client_kwargs, tmp_path):
    ca_file, _, _ = _make_ca_and_server_cert(tmp_path)
    sync_env.setenv("MCP_SYNC_PEER_SSL_CA_FILE", str(ca_file))
    sync_env.setenv("MCP_SYNC_PEER_VERIFY_SSL", "false")
    _scheduler()._resolve_sync_peers()
    verify = client_kwargs[-1]["verify"]
    assert isinstance(verify, ssl.SSLContext)
    assert verify.verify_mode == ssl.CERT_REQUIRED


def test_unloadable_ca_file_skips_peer_and_names_the_variable(sync_env, client_kwargs, tmp_path, caplog):
    sync_env.setenv("MCP_SYNC_PEER_SSL_CA_FILE", str(tmp_path / "missing.pem"))
    sch = _scheduler()
    with caplog.at_level(logging.ERROR, logger="mcp_memory_service.consolidation.scheduler"):
        assert sch._resolve_sync_peers() == []
    assert client_kwargs == [], "no client may be built for a peer whose CA file failed"
    assert any("MCP_SYNC_PEER_SSL_CA_FILE" in r.getMessage() and "missing.pem" in r.getMessage()
               for r in caplog.records), "the log keeps the path and the error for the operator"
    status = {p["peer_id"]: p for p in sch.get_sync_peer_status()}
    assert status["hub"]["status"] == "error"
    assert "MCP_SYNC_PEER_SSL_CA_FILE" in status["hub"]["message"]
    # GET /api/sync/status serves this to read-key holders: no path, no OS error text.
    assert str(tmp_path) not in status["hub"]["message"]
    assert "Errno" not in status["hub"]["message"]


def test_remote_http_storage_accepts_a_ca_path(client_kwargs, tmp_path):
    ca_file, _, _ = _make_ca_and_server_cert(tmp_path)
    RemoteHTTPStorage(base_url="https://127.0.0.1:1", verify=str(ca_file))
    assert isinstance(client_kwargs[-1]["verify"], ssl.SSLContext), \
        "httpx 0.28 deprecates verify=<str>; the path must reach httpx as an SSLContext"


# ---- a real request against a private-CA server --------------------------------------

class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def private_ca_server(tmp_path, monkeypatch):
    # Keep httpx's default trust deterministic and keep proxies out of a loopback call.
    for var in ("SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    ca_file, cert_file, key_file = _make_ca_and_server_cert(tmp_path)
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert_file, key_file)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"https://127.0.0.1:{server.server_address[1]}", ca_file
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_private_ca_peer_fails_by_default(private_ca_server, sync_env):
    url, _ = private_ca_server
    sync_env.setenv("MCP_SYNC_PEER_URL", url)
    [(_, peer)] = _scheduler()._resolve_sync_peers()
    try:
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
            await peer._request("GET", "/api/sync/capabilities")
    finally:
        await peer.close()


@pytest.mark.asyncio
async def test_private_ca_peer_succeeds_with_ca_file(private_ca_server, sync_env):
    url, ca_file = private_ca_server
    sync_env.setenv("MCP_SYNC_PEER_URL", url)
    sync_env.setenv("MCP_SYNC_PEER_SSL_CA_FILE", str(ca_file))
    [(_, peer)] = _scheduler()._resolve_sync_peers()
    try:
        response = await peer._request("GET", "/api/sync/capabilities")
        assert response.status_code == 200
    finally:
        await peer.close()
