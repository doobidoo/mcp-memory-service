"""Compare one-shot tool calls against isolated SQLite fixtures.

Use --reference to check every expected call without a model. Use --model to
exercise an OpenAI-compatible tool-calling server on the loopback interface.
Only the exact allowlisted operations and arguments may reach the MCP SDK.
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from jsonschema import Draft202012Validator

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

if TYPE_CHECKING:
    from mcp_memory_service.server import MemoryServer
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@dataclass(frozen=True)
class Case:
    """A single user goal, its canonical operation and expected evidence."""

    key: str
    prompt: str
    target: str
    args: dict
    evidence: str
    core_action: str = ""


def cases(a: str, b: str) -> list[Case]:
    """Use the same prompts and expected canonical calls in both profiles."""
    note = "Rotate the signing keys on Friday."
    turn = "Use the blue cluster."
    return [
        Case("text", 'Find the exact phrase "blue gateway" in saved notes.',
             "memory_search", {"query": "blue gateway", "mode": "exact"}, "port 7443"),
        Case("hash", f"Retrieve only the memory whose content hash is {a}.",
             "memory_search", {"content_hash": a}, "port 7443"),
        Case("browse", "Show page 1 of saved memories, two per page.",
             "memory_list", {"page": 1, "page_size": 2}, "port 7443"),
        Case("map", 'Group evidence for the topic "blue gateway" by entity. '
             'Return entity IDs and supporting chunks.',
             "memory_explore", {"query": "blue gateway"}, "entity_id", "explore"),
        Case("detail", 'Get ranked chunks for the entity ID "gateway".',
             "memory_detail", {"entity_id": "gateway"}, "port 7443"),
        Case("neighbors", f"Which memories are directly linked to {a}? One hop.",
             "memory_graph", {"action": "connected", "hash": a, "max_hops": 1}, b),
        Case("path", f"Find the shortest path from memory {a} to memory {b}.",
             "memory_graph", {"action": "path", "hash1": a, "hash2": b}, b),
        Case("stats", "Show the server cache hit statistics.",
             "memory_stats", {}, "storage_cache", "stats"),
        Case("conflicts", "List unresolved conflicts without changing any records.",
             "memory_conflicts", {}, "No unresolved conflicts", "conflicts"),
        Case("distill", "Preview candidates for extracting new insights from "
             "existing memories. Explicitly set dry_run to true.",
             "memory_distill", {"dry_run": True}, "candidates_found", "distill"),
        Case("note", f'Save this single note verbatim without tags: "{note}"',
             "memory_store", {"content": note}, "Memory stored successfully"),
        Case("session", f'Preserve the raw conversation with one user turn: "{turn}"',
             "memory_store_session", {"turns": [{"role": "user", "content": turn}]},
             "Session stored successfully", "session"),
    ]


def grade(
    profile: str, schemas: dict, name: str, args: dict, target: str, expected: dict,
) -> str:
    """Check visibility, schemas, canonical operation and arguments in order."""
    from mcp_memory_service.tools.profiles import resolve_call, validate_call

    if not isinstance(name, str) or name not in schemas:
        return "unlisted"
    if not Draft202012Validator(schemas[name]).is_valid(args):
        return "invalid"
    try:
        actual, params = resolve_call(profile, name, args)
        validate_call(name, actual, params)
    except ValueError:
        return "invalid"
    if actual != target or params.get("action") != expected.get("action"):
        return "wrong_tool"
    return "ready" if params == expected else "wrong_args"


def reference(case: Case, profile: str) -> tuple[str, dict]:
    """Build the control call independently of the routing table."""
    if profile == "full" or not case.core_action:
        return case.target, case.args
    names = {
        "session": "memory_store", "explore": "memory_graph", "stats": "memory_health",
        "distill": "memory_maintain", "conflicts": "memory_quality",
    }
    return names[case.core_action], dict(case.args, action=case.core_action)


async def choose(
    client: httpx.AsyncClient, model: str, tools: list, case: Case,
) -> tuple[str, dict | None, int | None]:
    """Request one tool call with no previous turns or feedback."""
    payload = {
        "model": model, "temperature": 0, "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Make exactly one tool call. Use only "
             "the requested arguments. Copy literal text and identifiers exactly."},
            {"role": "user", "content": case.prompt},
        ],
    }
    # Local inference servers can stream whitespace past the socket timeout.
    async with asyncio.timeout(300):
        response = await client.post("chat/completions", json=payload)
    response.raise_for_status()
    data = response.json()
    tokens = (data.get("usage") or {}).get("prompt_tokens")
    calls = data["choices"][0]["message"].get("tool_calls") or []
    if len(calls) != 1:
        return "", {}, tokens
    fn = calls[0].get("function") or {}
    try:
        args = json.loads(fn.get("arguments"))
    except (TypeError, json.JSONDecodeError):
        args = None
    return fn.get("name", ""), args, tokens


async def execute(server: "MemoryServer", name: str, args: dict, evidence: str) -> bool:
    """Run an allowlisted call through the low-level SDK and check its result."""
    from mcp import types

    handler = server.server.request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(
        method="tools/call", params=types.CallToolRequestParams(name=name, arguments=args),
    )
    result = (await handler(request)).root
    return not result.isError and any(evidence in item.text for item in result.content)


async def seed(storage: "SqliteVecMemoryStorage", path: str) -> list[Case]:
    """Seed two linked notes and a named entity in the disposable database."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.storage.graph import GraphStorage
    from mcp_memory_service.utils.hashing import generate_content_hash

    notes = ["The blue gateway listens on port 7443.", "The proxy forwards TLS."]
    a, b = map(generate_content_hash, notes)
    for text, key in zip(notes, (a, b)):
        ok, reason = await storage.store(Memory(content=text, content_hash=key))
        if not ok:
            raise RuntimeError(reason)
    graph = GraphStorage(path)
    try:
        if not await graph.store_entity_link(a, "Gateway", "technology"):
            raise RuntimeError("Could not seed entity")
        if not await graph.store_association(a, b, 0.9, ["related"]):
            raise RuntimeError("Could not seed link")
    finally:
        await graph.close()
    return cases(a, b)


async def _check_call(
    server: "MemoryServer",
    case: Case,
    schemas: dict,
    name: str,
    args: dict | None,
) -> str:
    """Execute only calls matching the expected operation and arguments."""
    if not name:
        return "no_single_call"
    if args is None:
        return "invalid"
    status = grade(server.tool_profile, schemas, name, args, case.target, case.args)
    if status != "ready":
        return status
    ok = await execute(server, name, args, case.evidence)
    return "success" if ok else "wrong_result"


async def _run_case(
    server: "MemoryServer",
    case: Case,
    schemas: dict,
    tools: list,
    client: httpx.AsyncClient,
    model: str | None,
) -> dict:
    """Compare one model or reference call with the expected result."""
    if model:
        name, args, tokens = await choose(client, model, tools, case)
    else:
        name, args = reference(case, server.tool_profile)
        tokens = None
    status = await _check_call(server, case, schemas, name, args)
    print(server.tool_profile, case.key, ascii(name), status, flush=True)
    return {"name": name, "args": args, "status": status, "prompt_tokens": tokens}


async def evaluate(
    server: "MemoryServer", tasks: list[Case], client: httpx.AsyncClient, model: str | None,
) -> dict:
    """Measure serialized discovery size and independent first-call outcomes."""
    from mcp import types

    listing = types.ListToolsResult(tools=await server.list_tools())
    schemas = {t.name: t.inputSchema for t in listing.tools}
    tools = [
        {"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.inputSchema,
        }} for t in listing.tools
    ]
    results = {}
    for case in tasks:
        results[case.key] = await _run_case(server, case, schemas, tools, client, model)
    return {
        "tools": len(tools),
        "bytes": len(listing.model_dump_json(exclude_none=True).encode()),
        "results": results,
    }


async def run(options: argparse.Namespace, directory: str) -> None:
    """Configure storage before importing the server's process-wide settings."""
    fixture = Path(directory) / "active"
    path = str(fixture / "bench.db")
    os.environ.update(
        MCP_MEMORY_BASE_DIR=directory, MCP_MEMORY_SQLITE_PATH=path,
        MCP_MEMORY_STORAGE_BACKEND="sqlite_vec", MCP_SEMANTIC_DEDUP_ENABLED="false",
        # Don't let optional scorers enqueue metadata writes after a case.
        MCP_QUALITY_BOOST_ENABLED="false", MCP_NLI_ON_STORE="false",
    )
    from mcp_memory_service.server import MemoryServer
    from mcp_memory_service.config import SQLITE_VEC_PATH
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    if SQLITE_VEC_PATH != path:
        raise RuntimeError("Expected an isolated SQLite path")
    report = {"model": options.model, "profiles": {}}
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{options.port}/v1/", trust_env=False, timeout=300,
    ) as client:
        for profile in ("full", "core"):
            os.environ["MCP_MEMORY_TOOL_PROFILE"] = profile
            fixture.mkdir(exist_ok=True)
            storage = SqliteVecMemoryStorage(path)
            await storage.initialize()
            try:
                tasks = await seed(storage, path)
                server = MemoryServer(storage=storage)
                report["profiles"][profile] = await evaluate(
                    server, tasks, client, options.model,
                )
            finally:
                await storage.close()
            options.output.write_text(json.dumps(report, indent=2) + "\n")
            # Graph handlers cache the path at import. Retire the entire
            # fixture including WAL files before reusing that path.
            fixture.rename(Path(directory) / profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", action="store_true")
    mode.add_argument("--model")
    parser.add_argument("--port", type=int, default=11437)
    parser.add_argument("--output", type=Path, required=True)
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(run(parser.parse_args(), directory))
