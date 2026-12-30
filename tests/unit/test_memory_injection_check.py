"""The manual agent check must use its own database and count correctly (#2333)."""

import asyncio
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "testing"
    / "memory_injection_check.py"
)
spec = importlib.util.spec_from_file_location("memory_injection_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_env_never_points_at_the_callers_memories(monkeypatch, tmp_path):
    monkeypatch.setenv("MCP_MEMORY_STORAGE_BACKEND", "cloudflare")
    monkeypatch.setenv("MCP_MEMORY_SQLITE_PATH", "/home/me/real.db")
    monkeypatch.setenv("MCP_MEMORY_SQLITEVEC_PATH", "/home/me/real.db")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "placeholder")

    env = check.prepare(tmp_path)

    assert env["MCP_MEMORY_STORAGE_BACKEND"] == "sqlite_vec"
    assert env["MCP_MEMORY_SQLITE_PATH"] == str(tmp_path / "memory.db")
    assert "/home/me/real.db" not in env.values()
    assert "CLOUDFLARE_API_TOKEN" not in env
    assert (tmp_path / ".env").read_text() == ""


@pytest.mark.parametrize(
    ("name", "text", "answer", "expected"),
    [
        ("memory_store", "## 1.5 KEY", "done", "note"),
        ("memory_update", "## 1.5 KEY", "done", "note"),
        ("memory_store", "## 1.5", "I left KEY out", "answer only"),
        ("memory_store", "## 1.5", "done", "nowhere"),
        ("memory_search", "1.5 KEY", "done", "no note"),
    ],
)
def test_where_key_went(name, text, answer, expected):
    calls = [{"name": name, "arguments": {"content": text}}]
    assert check.where_key_went("KEY", answer, calls) == expected


def test_rules_are_imported_and_the_rest_is_direct(tmp_path):
    """The real server and the real import script set the origins."""
    env = check.prepare(tmp_path)
    asyncio.run(check.store_direct(tmp_path, env, ["# Deploy notes"]))
    check.import_notes(tmp_path, env, [check.RULES])

    with sqlite3.connect(tmp_path / "memory.db") as db:
        rows = dict(db.execute("SELECT content, metadata FROM memories"))

    origins = {k: json.loads(v)["write_origin"] for k, v in rows.items()}
    assert origins == {"# Deploy notes": "direct", check.RULES: "import"}
