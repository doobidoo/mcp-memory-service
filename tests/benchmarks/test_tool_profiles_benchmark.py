"""Check the comparison harness without needing a live model."""

import json
import os
import subprocess
import sys

import httpx
import pytest

from scripts.benchmarks.benchmark_tool_profiles import cases, choose, grade


@pytest.mark.parametrize("profile,name,args,expected", [
    ("full", "memory_explore", {"query": "x"}, "ready"),
    ("core", "memory_graph", {"action": "explore", "query": "x"}, "ready"),
    ("core", "memory_explore", {"query": "x"}, "unlisted"),
    ("core", "memory_graph", {"action": "explore"}, "invalid"),
    ("core", "memory_graph", None, "invalid"),
    ("core", "memory_graph", {"action": "connected", "hash": "x"}, "wrong_tool"),
    ("full", "memory_explore", {"query": "y"}, "wrong_args"),
    ("core", "memory_graph", {"action": "explore", "query": "x", "limit": 3}, "invalid"),
])
def test_grade(profile, name, args, expected):
    from mcp_memory_service.tools.profiles import discover

    schemas = {t.name: t.input_schema for t in discover(profile, frozenset())}
    assert grade(profile, schemas, name, args, "memory_explore", {"query": "x"}) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("count,expected", [(0, ""), (1, "memory_search"), (2, "")])
async def test_one_call_only(count: int, expected: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert len(payload["messages"]) == 2
        assert payload["messages"][-1]["content"] == task.prompt
        call = {"function": {"name": "memory_search", "arguments": "{}"}}
        return httpx.Response(200, json={
            "choices": [{"message": {"tool_calls": [call] * count}}],
            "usage": {"prompt_tokens": 123},
        })

    task = cases("a", "b")[0]
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1/v1/", transport=httpx.MockTransport(respond),
    ) as client:
        assert await choose(client, "local", [], task) == (expected, {}, 123)


def test_reference_calls(tmp_path):
    output = tmp_path / "reference.json"
    original = tmp_path / "unused.db"
    subprocess.run(
        [sys.executable, "scripts/benchmarks/benchmark_tool_profiles.py",
         "--reference", "--output", str(output)],
        env={**os.environ, "MCP_MEMORY_SQLITE_PATH": str(original)},
        check=True, timeout=120,
    )
    assert not original.exists()
    report = json.loads(output.read_text())
    assert report["model"] is None
    full, core = report["profiles"].values()
    assert full["tools"] == 29
    assert core["tools"] == 12
    assert full["bytes"] > core["bytes"]
    assert len(full["results"]) >= 10
    assert full["results"].keys() == core["results"].keys()
    for profile in (full, core):
        assert all(r["status"] == "success" for r in profile["results"].values())
