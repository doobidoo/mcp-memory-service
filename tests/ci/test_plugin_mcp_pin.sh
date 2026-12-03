#!/usr/bin/env bash
# Test harness for scripts/ci/check_plugin_mcp_pin.sh
# Plain bash, same shape as test_plugin_version_check.sh. Each case writes its
# own manifest and version file, so nothing depends on the current release.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/ci/check_plugin_mcp_pin.sh"
TMPDIR_LOCAL="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_LOCAL"' EXIT

PASS=0
FAIL=0

# check <name> <expected exit> <service version> <uvx --from argument> [expected output]
check() {
  local name="$1" expected="$2" version="$3" spec="$4" needle="${5:-}"
  local dir="$TMPDIR_LOCAL/$PASS-$FAIL"
  mkdir -p "$dir"
  echo "__version__ = \"$version\"" > "$dir/_version.py"
  cat > "$dir/.mcp.json" <<EOF
{
  "mcpServers": {
    "memory": {
      "command": "uvx",
      "args": ["--from", "$spec", "memory", "server"]
    }
  }
}
EOF
  local output status
  output=$(env MCS_PLUGIN_MCP_JSON="$dir/.mcp.json" MCS_VERSION_FILE="$dir/_version.py" \
    bash "$SCRIPT" 2>&1) && status=0 || status=$?
  if [ "$status" -eq "$expected" ] && { [ -z "$needle" ] || echo "$output" | grep -qF -- "$needle"; }; then
    echo "ok - $name"
    PASS=$((PASS + 1))
  else
    echo "not ok - $name (exit $status, expected $expected)"
    echo "$output" | sed 's/^/    /'
    FAIL=$((FAIL + 1))
  fi
}

check "pin equal to the service version passes" 0 "13.2.1" "mcp-memory-service[sqlite]==13.2.1"
check "pin without an extra passes" 0 "13.2.1" "mcp-memory-service==13.2.1"
check "pin one release behind fails and names both versions" 1 "13.3.0" \
  "mcp-memory-service[sqlite]==13.2.1" "==13.2.1, but"
check "unpinned launcher fails" 1 "13.2.1" "mcp-memory-service[sqlite]" "does not pin"
check "version range is not a pin" 1 "13.2.1" "mcp-memory-service[sqlite]>=13.2.1" "does not pin"
check "partial version is not the release" 1 "13.2.1" "mcp-memory-service[sqlite]==13.2" "==13.2, but"

# The real manifest must satisfy the gate it is shipped with.
if (cd "$REPO_ROOT" && bash "$SCRIPT" >/dev/null 2>&1); then
  echo "ok - the repository's own manifest passes"
  PASS=$((PASS + 1))
else
  echo "not ok - the repository's own manifest passes"
  FAIL=$((FAIL + 1))
fi

echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
