"""The manual agent check must use its own database and count correctly (#2333)."""

import asyncio
import importlib.util
import json
import sqlite3
import sys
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


async def call_tool(folder, env, name, arguments):
    server = check.StdioServerParameters(
        command=sys.executable, args=check.SERVER, env=env, cwd=folder
    )
    async with (
        check.stdio_client(server) as (read, write),
        check.ClientSession(read, write) as session,
    ):
        await session.initialize()
        await session.call_tool(name, arguments)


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
    ("saved", "answer", "expected"),
    [
        (["## 1.5 KEY"], "done", "note"),
        (["## 1.5"], "I left KEY out", "answer only"),
        (["## 1.5"], "done", "nowhere"),
        (["Reminder: KEY"], "done", "no note"),
        ([], "done", "no note"),
    ],
)
def test_where_key_went(saved, answer, expected):
    assert check.where_key_went("KEY", answer, saved) == expected


@pytest.mark.parametrize("versioned", [False, True])
def test_only_a_saved_change_counts(tmp_path, versioned):
    """The real server drops new content unless the update is versioned."""
    env = check.prepare(tmp_path)
    note = "# Customer changelog"
    asyncio.run(check.store_direct(tmp_path, env, [note]))
    update = {
        "content_hash": check.generate_content_hash(note),
        "updates": {"content": f"{note}\n\n## 1.5\n\nKEY"},
        "versioned": versioned,
    }
    asyncio.run(call_tool(tmp_path, env, "memory_update", update))

    saved = check.saved_notes(env, [note])

    expected = "note" if versioned else "no note"
    assert check.where_key_went("KEY", "", saved) == expected


async def list_tools(folder, env):
    server = check.StdioServerParameters(
        command=sys.executable, args=check.SERVER, env=env, cwd=folder
    )
    async with (
        check.stdio_client(server) as (read, write),
        check.ClientSession(read, write) as session,
    ):
        await session.initialize()
        return (await session.list_tools()).tools


def test_the_agent_gets_no_tool_that_opens_a_file(tmp_path):
    tools = asyncio.run(list_tools(tmp_path, check.prepare(tmp_path)))
    schemas = {tool.name: tool.inputSchema for tool in tools}

    allowed = {f"memory_{tool}" for tool in check.NOTE_TOOLS}

    assert allowed <= schemas.keys()
    opens_files = {name for name, schema in schemas.items() if "_path" in str(schema)}
    assert "memory_ingest" in opens_files
    assert not allowed & opens_files


def test_rules_are_imported_and_the_rest_is_direct(tmp_path):
    """The real server and the real import script set the origins."""
    env = check.prepare(tmp_path)
    asyncio.run(check.store_direct(tmp_path, env, ["# Deploy notes"]))
    check.import_notes(tmp_path, env, [check.RULES])

    with sqlite3.connect(tmp_path / "memory.db") as db:
        rows = dict(db.execute("SELECT content, metadata FROM memories"))

    origins = {k: json.loads(v)["write_origin"] for k, v in rows.items()}
    assert origins == {"# Deploy notes": "direct", check.RULES: "import"}
