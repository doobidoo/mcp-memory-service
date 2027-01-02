# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp-memory-service[sqlite]==15.0.1", "tiktoken==0.14.0"]
# ///
"""Run a controlled handoff with two MCP sessions and no language model."""

import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DECISION = "Atlas uses SQLite so field laptops can work offline."
NOTES = (
    (
        "Build the desktop client on Python 3.12. Field support maintains this "
        "version on both operating systems and runs updates in September."
    ),
    (
        "Leave the original photos on the camera card until an operator has "
        "verified the import count and completed a second backup."
    ),
    (
        "Keep the thumbnail cache under 200 MB per user. Expire the oldest "
        "entries first when importing a new survey."
    ),
    (
        "Record timestamps in UTC. Reports display the local time zone of "
        "the survey site, even when reviewed from another country."
    ),
    DECISION,
    (
        "The export needs a UTF-8 header row and decimal points. Preserve "
        "leading zeroes in station identifiers when opening spreadsheets."
    ),
    (
        "The map starts at the last selected station. If location access is "
        "disabled, allow the operator to type coordinates manually."
    ),
    (
        "Keep uploads paused on metered connections until the operator "
        "approves the estimated transfer size."
    ),
    (
        "For the pilot, distribute signed builds to the five survey leads. "
        "Collect their feedback before rolling out to every field team."
    ),
    (
        "The support bundle includes version numbers and import counts. "
        "Exclude photos, station names and precise location data."
    ),
)
LOOKUP = {"query": "Atlas", "mode": "exact"}
QUESTION = "Why did we choose this database for Atlas?"


async def _call(session: ClientSession, tool: str, args: dict) -> str:
    result = await session.call_tool(tool, args)
    text = "\n".join(item.text for item in result.content if item.type == "text")
    if result.isError or not text:
        raise RuntimeError(f"{tool} failed or returned no text")
    return text


async def run_handoff() -> dict[str, str | int]:
    """Check an empty search, save a decision and find it after a restart."""
    with TemporaryDirectory() as directory:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_memory_service.cli.main", "server"],
            cwd=directory,
            env={
                "HOME": directory,
                "USERPROFILE": directory,
                "PYTHON_DOTENV_DISABLED": "1",
                "MCP_MEMORY_BASE_DIR": directory,
                "MCP_MEMORY_SQLITE_PATH": str(Path(directory) / "demo.db"),
                "MCP_MEMORY_STORAGE_BACKEND": "sqlite_vec",
                "MCP_MEMORY_USE_ONNX": "0",
                "HF_HUB_OFFLINE": "1",
                # The ml extra loads a model; HOME above hides its cache.
                "HF_HOME": os.environ.get("HF_HOME")
                or str(Path.home() / ".cache/huggingface"),
                "MCP_MEMORY_ALLOW_HASH_EMBEDDINGS": "1",
            },
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as writer:
            await writer.initialize()
            before = await _call(writer, "memory_search", LOOKUP)
            if DECISION in before:
                raise RuntimeError("The control already contained the decision")
            for note in NOTES:
                response = await _call(writer, "memory_store", {"content": note})
                if "Memory stored successfully" not in response:
                    raise RuntimeError("Could not store a fixture note")

        async with stdio_client(params) as streams, ClientSession(*streams) as reader:
            await reader.initialize()
            after = await _call(reader, "memory_search", LOOKUP)
            if DECISION not in after:
                raise RuntimeError("The new session did not recall the decision")
        return {"before": before, "after": after, "stored": len(NOTES)}


if __name__ == "__main__":
    import tiktoken

    results = asyncio.run(run_handoff())
    encoding = tiktoken.get_encoding("cl100k_base")
    samples = {
        "question_with_all_notes": "\n".join((*NOTES, QUESTION)),
        "question_with_pasted_context": f"{DECISION}\n{QUESTION}",
        "question_alone": QUESTION,
        "search_arguments": json.dumps(LOOKUP),
        "search_response": str(results["after"]),
    }
    print(json.dumps({
        "decision_recalled": DECISION,
        "cl100k_base_tokens": {
            name: len(encoding.encode(text)) for name, text in samples.items()
        },
    }, indent=2))
