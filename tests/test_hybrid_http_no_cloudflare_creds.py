"""Regression test for #1304: hybrid + HTTP secondary must not require Cloudflare creds.

Bug: config/storage.py validates CLOUDFLARE_* and calls sys.exit(1) whenever
STORAGE_BACKEND == 'hybrid', regardless of MCP_HYBRID_SECONDARY_BACKEND. When the
secondary is 'http' (RemoteHTTPStorage), Cloudflare is never used, so demanding
CLOUDFLARE_API_TOKEN/ACCOUNT_ID/VECTORIZE_INDEX/D1_DATABASE_ID is wrong and makes
hybrid-over-HTTP impossible without dummy Cloudflare values.

The validation module runs at import time and may call sys.exit(1); we therefore
import it in a clean subprocess with a controlled environment.
"""
import os
import subprocess
import sys

import pytest


REQUIRED = (
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_VECTORIZE_INDEX",
    "CLOUDFLARE_D1_DATABASE_ID",
)
HYBRID = {
    "MCP_MEMORY_STORAGE_BACKEND": "hybrid",
    "MCP_HYBRID_SECONDARY_BACKEND": "cloudflare",
}


def _import_storage_config(env: dict) -> subprocess.CompletedProcess:
    """Import in a fresh process without picking up credentials from a local .env."""
    full_env = os.environ.copy()
    for name in REQUIRED:
        full_env.pop(name, None)
    full_env.update(env)
    code = (
        "import sys; sys.modules['dotenv'] = None; "
        "import mcp_memory_service.config.storage as s; "
        "print('BACKEND=' + str(s.STORAGE_BACKEND)); "
        "print('SECONDARY=' + str(s.MCP_HYBRID_SECONDARY_BACKEND))"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_hybrid_http_secondary_does_not_require_cloudflare_creds():
    """hybrid + secondary=http WITHOUT any Cloudflare creds must import cleanly."""
    result = _import_storage_config(
        {
            "MCP_MEMORY_STORAGE_BACKEND": "hybrid",
            "MCP_HYBRID_SECONDARY_BACKEND": "http",
            "MCP_HYBRID_SECONDARY_URL": "https://example.test/memory",
        }
    )
    assert result.returncode == 0, (
        "hybrid+http should not sys.exit on missing Cloudflare creds.\n"
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
    assert "BACKEND=hybrid" in result.stdout
    assert "SECONDARY=http" in result.stdout


def test_hybrid_cloudflare_secondary_still_requires_creds():
    result = _import_storage_config(HYBRID)
    assert result.returncode == 1
    for name in REQUIRED:
        assert name in result.stderr
    assert "MCP_MEMORY_STORAGE_BACKEND=sqlite_vec" in result.stderr


@pytest.mark.parametrize("missing", REQUIRED)
@pytest.mark.parametrize("empty", [False, True], ids=["absent", "empty"])
def test_incomplete_hybrid_names_only_the_missing_setting(missing, empty):
    settings = dict.fromkeys(REQUIRED, "test-value")
    if empty:
        settings[missing] = ""
    else:
        del settings[missing]
    result = _import_storage_config({**HYBRID, **settings})
    assert result.returncode == 1
    assert missing in result.stderr
    assert "MCP_MEMORY_STORAGE_BACKEND=sqlite_vec" in result.stderr
    assert "test-value" not in result.stderr
    assert not any(name in result.stderr for name in REQUIRED if name != missing)


def test_complete_hybrid_imports_without_contacting_cloudflare():
    result = _import_storage_config({**HYBRID, **dict.fromkeys(REQUIRED, "test-value")})
    assert result.returncode == 0, result.stderr
    assert "BACKEND=hybrid" in result.stdout
    assert "SECONDARY=cloudflare" in result.stdout


def test_explicit_sqlite_vec_needs_no_cloudflare_settings():
    result = _import_storage_config({"MCP_MEMORY_STORAGE_BACKEND": "sqlite_vec"})
    assert result.returncode == 0, result.stderr
    assert "BACKEND=sqlite_vec" in result.stdout


def test_cloudflare_backend_still_requires_creds():
    """Pure cloudflare backend without creds must still fail (unchanged behavior)."""
    result = _import_storage_config(
        {"MCP_MEMORY_STORAGE_BACKEND": "cloudflare"}
    )
    assert result.returncode != 0, (
        "cloudflare backend without creds must still sys.exit(1).\n"
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
