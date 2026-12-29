# Copyright 2026 Heinrich Krupp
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

"""Tests for multiple API keys with per-key store scopes (issue #2390).

A scoped key from MCP_API_KEYS gets exactly its listed scopes and its bound
name as client_id; the legacy MCP_API_KEY keeps full access. Store
enforcement itself is the existing require_store_scope layer.
"""

import pytest
from fastapi import HTTPException

from mcp_memory_service.config.transport import parse_api_keys
from mcp_memory_service.web.oauth import middleware


@pytest.fixture(autouse=True)
def _confining_backend(monkeypatch):
    monkeypatch.setattr(middleware, "_storage_confines_store", lambda: True)


@pytest.fixture
def scoped(monkeypatch):
    entries = parse_api_keys(
        "codex:codex-secret-key:read:shared,write:shared,read:codex,write:codex;"
        "dsh:dsh-secret-key:read:shared,read:dsh"
    )
    monkeypatch.setattr(middleware, "API_KEYS", entries)
    monkeypatch.setattr(middleware, "API_KEY", "master-secret-key")
    return entries


def test_scoped_key_gets_exact_scopes_and_bound_name(scoped):
    result = middleware.authenticate_api_key("codex-secret-key")
    assert result.authenticated
    assert result.client_id == "codex"
    assert result.scope == "read:shared write:shared read:codex write:codex"
    assert not result.has_scope("admin")


def test_scoped_key_store_isolation(scoped):
    codex = middleware.authenticate_api_key("codex-secret-key")
    codex.require_store_scope("read", "shared")
    codex.require_store_scope("write", "codex")
    with pytest.raises(HTTPException) as ei:
        codex.require_store_scope("read", "kevin")
    assert ei.value.status_code == 403
    with pytest.raises(HTTPException):
        codex.require_store_scope("read", None)  # cross-store needs global

    dsh = middleware.authenticate_api_key("dsh-secret-key")
    dsh.require_store_scope("read", "shared")
    with pytest.raises(HTTPException):
        dsh.require_store_scope("write", "shared")  # read-only on shared
    with pytest.raises(HTTPException):
        dsh.require_store_scope("read", "codex")


def test_legacy_master_key_unchanged(scoped):
    result = middleware.authenticate_api_key("master-secret-key")
    assert result.authenticated
    assert result.client_id == "api_key_client"
    assert result.scope == "read write admin"


def test_scoped_keys_work_without_master_key(monkeypatch):
    monkeypatch.setattr(middleware, "API_KEY", None)
    monkeypatch.setattr(
        middleware, "API_KEYS", parse_api_keys("codex:k1:read:shared")
    )
    assert middleware.authenticate_api_key("k1").authenticated
    assert not middleware.authenticate_api_key("nope").authenticated


def test_malformed_entries_grant_nothing():
    entries = parse_api_keys(
        "broken-entry;"
        ":nokeyname:read:shared;"
        "noname::read:shared;"
        "badkey:secret:fly:shared;"
        "emptykey:secret:;"
        "good:good-secret:read:shared"
    )
    assert entries == (("good", "good-secret", "read:shared"),)


def test_duplicate_name_or_key_skipped():
    entries = parse_api_keys(
        "codex:first-secret:read:shared;"
        "codex:second-secret:read:kevin;"
        "dsh:first-secret:read:kevin"
    )
    assert entries == (("codex", "first-secret", "read:shared"),)


def test_placeholder_key_rejected():
    assert parse_api_keys("codex:your-api-key:read:shared") == ()


# --- Maintainer review points on #2390 -------------------------------------
#
# 1. MCP_API_KEYS set but every entry malformed must refuse startup, not
#    silently run unauthenticated (loopback /sse included).
# 2. mDNS must advertise auth_required for a scoped-keys-only server.
# 3. The OAuth consent page accepts only the master key, never a scoped key.


def _set_raw_api_keys(monkeypatch, raw):
    from mcp_memory_service.config import transport

    monkeypatch.setattr(transport, "_API_KEYS_RAW", raw)
    monkeypatch.setattr(transport, "API_KEYS", parse_api_keys(raw))
    return transport


def test_all_malformed_api_keys_refused(monkeypatch):
    transport = _set_raw_api_keys(monkeypatch, "broken-entry;also:broken")
    with pytest.raises(RuntimeError, match="MCP_API_KEYS"):
        transport.reject_invalid_api_keys()


def test_one_valid_entry_among_malformed_passes(monkeypatch):
    transport = _set_raw_api_keys(
        monkeypatch, "broken-entry;codex:codex-secret:read:shared"
    )
    transport.reject_invalid_api_keys()


@pytest.mark.parametrize("raw", ["", "   "])
def test_unset_api_keys_pass(monkeypatch, raw):
    transport = _set_raw_api_keys(monkeypatch, raw)
    transport.reject_invalid_api_keys()


def test_mcp_transport_bind_refuses_all_malformed_keys_even_on_loopback(monkeypatch):
    from mcp_memory_service.utils import startup_orchestrator

    _set_raw_api_keys(monkeypatch, "broken-entry")
    with pytest.raises(RuntimeError, match="MCP_API_KEYS"):
        startup_orchestrator._assert_bind_is_authenticated("127.0.0.1", 8765)


def test_http_app_refuses_to_load_with_all_malformed_keys(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "MCP_API_KEY": "",
        "MCP_API_KEYS": "broken-entry",
        "MCP_MEMORY_STORAGE_BACKEND": "sqlite_vec",
        "MCP_MEMORY_SQLITE_PATH": str(tmp_path / "malformed-keys.db"),
        "PYTHONPATH": str(repo_root / "src"),
    }
    result = subprocess.run(
        [sys.executable, "-c", "import mcp_memory_service.web.app"],
        env=env, capture_output=True, text=True, timeout=110,
    )
    assert result.returncode != 0
    assert "MCP_API_KEYS" in result.stderr


def test_mdns_advertises_auth_for_scoped_keys_only(monkeypatch):
    from mcp_memory_service.discovery import mdns_service

    monkeypatch.setattr(mdns_service, "API_KEY", None)
    monkeypatch.setattr(
        mdns_service, "API_KEYS", parse_api_keys("codex:codex-secret:read:shared")
    )
    assert mdns_service.ServiceAdvertiser().api_key_required is True

    monkeypatch.setattr(mdns_service, "API_KEYS", ())
    assert mdns_service.ServiceAdvertiser().api_key_required is False
    # An explicit argument still wins over the configured keys.
    assert mdns_service.ServiceAdvertiser(api_key_required=True).api_key_required is True


def test_oauth_consent_page_accepts_only_master_key(monkeypatch):
    import asyncio
    import base64
    import hashlib
    import time

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mcp_memory_service.web.oauth import authorization
    from mcp_memory_service.web.oauth.models import RegisteredClient
    from mcp_memory_service.web.oauth.storage.memory import MemoryOAuthStorage

    store = MemoryOAuthStorage()
    monkeypatch.setattr(authorization, "get_oauth_storage", lambda: store)
    monkeypatch.setattr(authorization, "API_KEY", "master-secret-key")

    verifier = "v" * 64
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    asyncio.run(
        store.store_client(
            RegisteredClient(
                client_id="c1",
                client_secret="unused-secret",
                redirect_uris=["https://client.example/cb"],
                token_endpoint_auth_method="none",
                client_name="Scoped Key Test",
                created_at=time.time(),
                allowed_scope="read write",
            )
        )
    )

    app = FastAPI()
    app.include_router(authorization.router, prefix="/oauth")
    http = TestClient(app, follow_redirects=False)
    params = {
        "response_type": "code",
        "client_id": "c1",
        "redirect_uri": "https://client.example/cb",
        "scope": "read write",
        "state": "x",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }

    # A scoped key is a valid API credential elsewhere, but consent is the
    # owner's decision: only the master key may approve.
    scoped = http.post("/oauth/authorize", params=params, data={"api_key": "codex-secret-key"})
    assert scoped.status_code == 403
    assert "Invalid API key" in scoped.text

    master = http.post("/oauth/authorize", params=params, data={"api_key": "master-secret-key"})
    assert master.status_code == 200, master.text


# --- Review findings on #2422 ----------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        # The name was forgotten, so the secret sits in the name slot.
        "tops3cret:read:shared",
        "tops3cret:read:write",
        "tops3cret:read:shared,write:shared",
        # The secret in its proper slot, every other rejection path.
        "reader:tops3cret",
        ":tops3cret:read",
        "reader:tops3cret:fly",
        "reader:tops3cret:",
        "reader:other:read;reader:tops3cret:read",
        "reader:tops3cret:read;tops3cret:tops3cret:read",
    ],
)
def test_rejected_entries_never_log_key_material(caplog, raw):
    with caplog.at_level("WARNING"):
        entries = parse_api_keys(raw)
    assert len(entries) < len(raw.split(";"))
    assert "MCP_API_KEYS" in caplog.text
    assert "tops3cret" not in caplog.text


def test_scope_verb_is_not_accepted_as_a_key():
    # "secret:read:write" is an entry without a name, not a key called "read".
    assert parse_api_keys("tops3cret:read:write") == ()


def test_scoped_key_equal_to_master_key_refuses_startup(monkeypatch):
    transport = _set_raw_api_keys(monkeypatch, "reader:master-secret-key:read")
    monkeypatch.setattr(transport, "API_KEY", "master-secret-key")
    with pytest.raises(RuntimeError, match="same key as MCP_API_KEY") as ei:
        transport.reject_invalid_api_keys()
    assert "master-secret-key" not in str(ei.value)


def test_scoped_key_different_from_master_key_starts(monkeypatch):
    transport = _set_raw_api_keys(monkeypatch, "reader:reader-secret:read")
    monkeypatch.setattr(transport, "API_KEY", "master-secret-key")
    transport.reject_invalid_api_keys()
