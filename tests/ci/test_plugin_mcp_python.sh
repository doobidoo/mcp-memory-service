#!/usr/bin/env bash
# Guards the interpreter pin in claude-hooks/.mcp.json.
#
# uvx otherwise selects the newest uv-managed CPython. CPython 3.15 has no
# onnxruntime wheels, so the plugin's MCP server cannot be installed and exits
# at startup. The manifest must pin a CPython minor with published wheels and
# keep the package version exact.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MCP_JSON="${MCS_PLUGIN_MCP_JSON:-$REPO_ROOT/claude-hooks/.mcp.json}"

python3 - "$MCP_JSON" <<'PY'
import json
import re
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    manifest = json.load(handle)

server = manifest["mcpServers"]["memory"]
if server["command"] != "uvx":
    raise SystemExit("FAIL: the memory server command is not uvx")

args = server["args"]
if "--python" not in args:
    raise SystemExit(
        "FAIL: uvx has no --python pin; a uv-managed CPython 3.15 "
        "cannot install onnxruntime"
    )
version = args[args.index("--python") + 1]
if not re.fullmatch(r"3\.1[1-4]", version):
    raise SystemExit(f"FAIL: {version} is not a supported CPython minor (3.11-3.14)")

if "--from" not in args:
    raise SystemExit("FAIL: uvx has no --from package pin")
spec = args[args.index("--from") + 1]
if not re.fullmatch(r"mcp-memory-service(\[[a-z,]+\])?==[0-9]+\.[0-9]+\.[0-9]+", spec):
    raise SystemExit(f"FAIL: {spec} is not an exact package pin")

print(f"PASS: uvx pins CPython {version} and {spec}")
PY
