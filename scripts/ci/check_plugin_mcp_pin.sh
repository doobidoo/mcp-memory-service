#!/bin/bash
#
# Claude Code Plugin MCP Pin Check
#
# claude-hooks/.mcp.json starts the plugin's MCP server through uvx. The Claude
# plugin directory refuses a launcher that does not name an exact package
# version, so the manifest pins one: mcp-memory-service[sqlite]==X.Y.Z.
#
# A pin nobody moves is worse than no pin: every release would leave plugin
# users one more version behind, on a server that no longer matches the hooks
# next to it. This gate fails when the pin and the service version differ, so
# the release that bumps _version.py has to bump the pin with it. That edit is
# a change under claude-hooks/, so check_plugin_version.sh then asks for the
# plugin.json bump that makes installed users fetch it.
#
# The check lives here and not in the plugin's own tests because it reads a
# file outside the plugin folder, which the directory does not allow a plugin
# script to do.
#
# Env overrides (for tests):
#   MCS_PLUGIN_MCP_JSON   plugin MCP manifest
#   MCS_VERSION_FILE      canonical service version file
#
# Exit codes:
#   0 - the pin equals the service version
#   1 - no pin, a different version, or a file could not be read

set -uo pipefail

MCP_JSON="${MCS_PLUGIN_MCP_JSON:-claude-hooks/.mcp.json}"
VERSION_FILE="${MCS_VERSION_FILE:-src/mcp_memory_service/_version.py}"

for f in "$MCP_JSON" "$VERSION_FILE"; do
  if [ ! -f "$f" ]; then
    echo "FAIL: file not found: $f"
    exit 1
  fi
done

CANONICAL=$(grep -E '^__version__[[:space:]]*=' "$VERSION_FILE" \
  | sed -E 's/.*"([0-9]+\.[0-9]+\.[0-9]+)".*/\1/')
if [ -z "$CANONICAL" ]; then
  echo "FAIL: could not parse __version__ from $VERSION_FILE"
  exit 1
fi

PINNED=$(grep -oE '"mcp-memory-service(\[[a-z,]+\])?==[^"]*"' "$MCP_JSON" \
  | sed -E 's/.*==([^"]*)"/\1/')
if [ -z "$PINNED" ]; then
  echo "FAIL: $MCP_JSON does not pin mcp-memory-service to an exact version"
  echo "Fix: use \"mcp-memory-service[sqlite]==$CANONICAL\" as the uvx --from argument."
  exit 1
fi

if [ "$PINNED" != "$CANONICAL" ]; then
  echo "FAIL: $MCP_JSON pins mcp-memory-service==$PINNED, but $VERSION_FILE says $CANONICAL"
  echo "Fix: set the pin to ==$CANONICAL in the same commit that bumps the version,"
  echo "and bump \"version\" in claude-hooks/.claude-plugin/plugin.json so installed"
  echo "users fetch the new manifest."
  exit 1
fi

echo "PASS: plugin MCP server is pinned to the service version ($CANONICAL)"
