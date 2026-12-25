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
