#!/usr/bin/env bash
# Test harness for scripts/pr/quality_gate.sh --staged.
# Plain bash, same shape as test_pre_pr_check.sh (bats not available).
#
# The Radon budget has its own Git fixtures in test_complexity.py.
# Exercise the remaining model checks with a local stub or an unavailable endpoint.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GATE="$REPO_ROOT/scripts/pr/quality_gate.sh"
if [ -d "$REPO_ROOT/.venv/bin" ]; then export PATH="$REPO_ROOT/.venv/bin:$PATH"; fi
HELPER="$REPO_ROOT/scripts/pr/lib/llm_prompt.py"
PASS=0
FAIL=0

run_test() {
  local name="$1"
  shift
  if "$@" 2>&1; then
    echo "ok - $name"
    PASS=$((PASS + 1))
  else
    echo "not ok - $name"
    FAIL=$((FAIL + 1))
  fi
}

# --- Test: no backend reachable is reported as skipped, not passed ---
test_unreachable_backend_exits_3() {
  local work out code
  work=$(mktemp -d) || return 1
  out=$(
    cd "$work" && git init -q &&
    printf 'def example(): pass\n' > example.py && git add example.py &&
    MCP_QUALITY_LLM=local MCP_QUALITY_LLM_URL="http://127.0.0.1:1/v1" bash "$GATE" --staged 2>&1
  )
  code=$?
  rm -rf "$work"
  [ "$code" -eq 3 ] || { echo "   expected exit 3, got $code"; return 1; }
  [[ "$out" == *"Skipped, NOT passed"* ]] || { echo "   skip message missing: $out"; return 1; }
}

# --- Test: staged mode does not require forge access ---
test_staged_mode_needs_no_gh() {
  grep -q 'MODE" = "pr" \] && ! command -v gh' "$GATE" \
    || { echo "   the gh requirement is not scoped to PR mode"; return 1; }
  grep -q 'git diff --cached --name-only' "$GATE" \
    || { echo "   staged mode does not read the index"; return 1; }
}

# --- Test: the analysis loops are not piped, so their results escape ---
test_loops_use_process_substitution() {
  local piped
  piped=$(grep -c 'echo "\$changed_files" | while' "$GATE" || true)
  [ "$piped" -eq 0 ] || { echo "   $piped analysis loop(s) still read from a pipe"; return 1; }
  local substituted
  substituted=$(grep -c 'done < <(echo "\$changed_files")' "$GATE" || true)
  [ "$substituted" -eq 1 ] || { echo "   expected 1 process-substitution loop, found $substituted"; return 1; }
}

# --- Test: check 3 counts files without the "0\n0" fallback ---
test_file_counts_use_grep_exit_only() {
  grep -qF "grep -Ec '^tests/.*\.(py|sh)\$' || true" "$GATE" \
    || { echo "   test-file count is not the grep -Ec form over py and sh"; return 1; }
  ! grep -q 'grep -c .* || echo "0"' "$GATE" \
    || { echo "   an '|| echo 0' fallback remains and yields two lines"; return 1; }
}

# --- Test: the breaking-change check needs a marker, not the word "breaking" ---
test_breaking_change_needs_marker() {
  grep -q 'grep -q "\^BREAKING_CHANGE_DETECTED:"' "$GATE" \
    || { echo "   check 4 does not key off a machine marker"; return 1; }
  ! grep -q 'grep -qi "breaking\\|CRITICAL\\|HIGH"' "$GATE" \
    || { echo "   the old pattern remains and matches \"No breaking changes found\""; return 1; }
}

# --- Test: a breaking change is reported and recorded without blocking ---
# Runs the gate on a throwaway repository with a staged API change, against a stub
# model that reports every API change as breaking and the word EVIL as a vulnerability.
# An acknowledged change (#1311) is printed and recorded with its reason.
test_breaking_change_runs_in_shadow() {
  local work stub_pid port out code expected ok=0 records api=src/mcp_memory_service/web/api/health.py
  work=$(mktemp -d)
  mkdir -p "$work/repo/scripts/pr/lib" "$work/repo/src/mcp_memory_service/web/api" "$work/repo/tests"
  cp "$GATE" "$work/repo/scripts/pr/"
  cp "$REPO_ROOT"/scripts/pr/lib/*.py "$work/repo/scripts/pr/lib/"
  cat > "$work/stub.py" <<'PY'
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"data": [{"id": "stub"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = " ".join(m.get("content", "") for m in request.get("messages", []))
        if "Analyze for breaking changes" in prompt:
            answer = "BREAKING_CHANGE_DETECTED: HIGH\nRemoved a field."
        elif "Security audit" in prompt:
            answer = "VULNERABILITY_DETECTED: x" if "EVIL" in prompt else "SECURITY_CLEAN"
            if "MUTE" in prompt and "EVIL" not in prompt:
                answer = ""
        else:
            answer = "READY"
        self.reply({"choices": [{"message": {"role": "assistant", "content": answer}}]})

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
PY
  python3 "$work/stub.py" > "$work/port" &
  stub_pid=$!
  for _ in $(seq 50); do [ -s "$work/port" ] && break; sleep 0.1; done
  port=$(cat "$work/port")
  (
    cd "$work/repo" && git init -q && git config user.email t@t && git config user.name t
    printf 'def health():\n    return {"status": "ok"}\n' > src/mcp_memory_service/web/api/health.py
    printf 'def test_health():\n    pass\n' > tests/test_health.py
    git add src tests
  )

  gate() {
    out=$(cd "$work/repo" && MCP_QUALITY_LLM_URL="http://127.0.0.1:$port/v1" \
      bash scripts/pr/quality_gate.sh --staged 2>&1)
    code=$?
  }
  records="$work/repo/.git/quality-gate-shadow/breaking-change"

  (cd "$work/repo" && git checkout -q -b feat/one)
  gate
  [ "$code" -eq 0 ] || { echo "   shadow finding: expected exit 0, got $code"; ok=1; }
  [[ "$out" == *$'\nWOULD HAVE BLOCKED'*"Removed a field."* ]] \
    || { echo "   the finding is not printed"; ok=1; }
  [[ "$out" == *"- Breaking changes: would have blocked"* ]] \
    || { echo "   the summary does not report the finding"; ok=1; }
  grep -q "Removed a field." "$records/feat~one" && grep -q "^+def health" "$records/feat~one" \
    || { echo "   the record lacks the finding or the diff"; ok=1; }

  # A rerun on the same branch replaces its record; another branch adds one, even if
  # its name differs only in the slash.
  echo "# second try" >> "$work/repo/$api"
  (cd "$work/repo" && git add src)
  gate
  [ "$(ls "$records" | wc -l)" -eq 1 ] || { echo "   one branch has several records"; ok=1; }
  grep -q "^+# second try" "$records/feat~one" || { echo "   the record is stale"; ok=1; }
  (cd "$work/repo" && git checkout -q -b feat_one)
  gate
  [ "$(ls "$records" | wc -l)" -eq 2 ] || { echo "   the second branch has no record"; ok=1; }

  # The security scan still blocks, also next to a shadow finding.
  echo "# EVIL" >> "$work/repo/$api"
  (cd "$work/repo" && git add src)
  gate
  [ "$code" -eq 2 ] || { echo "   security finding: expected exit 2, got $code"; ok=1; }
  [ -z "$(find "$work/repo/.git/quality-gate-shadow" -name 'tmp.*')" ] \
    || { echo "   a temporary record is left behind"; ok=1; }

  (cd "$work/repo" && git checkout -q -b feat/three && sed -i.bak '/EVIL/d' "$api" && rm "$api.bak" && git add src)
  out=$(cd "$work/repo" && MCP_QUALITY_LLM_URL="http://127.0.0.1:$port/v1" \
    BREAKING_CHANGE_ACKNOWLEDGED="the field leaked data" \
    bash scripts/pr/quality_gate.sh --staged 2>&1)
  code=$?
  if [ "$code" -ne 0 ]; then
    echo "   with an acknowledgement: expected exit 0, got $code"; ok=1
  fi
  [[ "$out" == *"Breaking change acknowledged (the field leaked data), not blocking"* ]] \
    || { echo "   the acknowledgement and its reason are not printed"; ok=1; }
  [[ "$out" == *"- Breaking changes: acknowledged (the field leaked data)"* ]] \
    || { echo "   the summary does not report the acknowledged breaking change"; ok=1; }
  [[ "$out" != *"WOULD HAVE BLOCKED"* ]] \
    || { echo "   an acknowledged change is still called a shadow finding"; ok=1; }
  grep -q "acknowledged (the field leaked data)" "$records/feat~three" \
    || { echo "   the record does not say that the change was acknowledged"; ok=1; }

  # PR mode: the comment carries the finding whatever the other checks say.
  mkdir "$work/bin"
  cat > "$work/bin/gh" <<'GH'
#!/bin/bash
case "$*" in
  *baseRefOid*) printf '%s\t%s\n' "$(git rev-parse HEAD^)" "$(git rev-parse HEAD)" ;;
  *headRefName*) echo forker//patch-1 ;;
  *"--name-only"*) git diff --name-only HEAD^ HEAD ;;
  "pr diff"*) git diff HEAD^ HEAD ;;
  "pr comment"*) printf '%s\n' "$*" > "$GH_COMMENT" ;;
esac
GH
  chmod +x "$work/bin/gh"
  (
    cd "$work/repo" && git rm -rq --cached . && git commit -q --allow-empty -m base &&
    git add src tests && git commit -q -m change
  )
  local add want
  while read -r add expected want; do
    if [ "$add" != none ]; then
      echo "# $add" >> "$work/repo/$api"
      (cd "$work/repo" && git commit -q --amend -am change)
    fi
    out=$(cd "$work/repo" && PATH="$work/bin:$PATH" GH_COMMENT="$work/comment" \
      MCP_QUALITY_LLM_URL="http://127.0.0.1:$port/v1" bash scripts/pr/quality_gate.sh 7 2>&1)
    code=$?
    [ "$code" -eq "$expected" ] || { echo "   PR mode, $add: expected exit $expected, got $code"; ok=1; }
    grep -q "$want" "$work/comment" && grep -q "Removed a field." "$work/comment" \
      || { echo "   PR mode, $add: the comment lacks '$want' or the finding"; ok=1; }
    rm -f "$work/comment"
  done <<'CASES'
none 0 PASSED
MUTE 3 SKIPPED
EVIL 2 CRITICAL
CASES
  [ -s "$records/forker~~patch-1" ] || { echo "   PR mode does not record under the fork and its branch"; ok=1; }

  kill "$stub_pid" 2>/dev/null
  rm -rf "$work"
  return "$ok"
}

# --- Test: findings that set exit 1 are not labelled non-blocking ---
test_blocking_findings_are_labelled_blocking() {
  grep -q 'echo "FINDINGS (blocking)"' "$GATE" \
    || { echo "   the failing summary does not say it blocks"; return 1; }
  ! grep -q 'WARNINGS (non-blocking)' "$GATE" \
    || { echo "   the gate still calls its blocking findings non-blocking"; return 1; }
}

# --- Test: the helper reports an unusable endpoint as no-backend, not as a reply ---
test_helper_signals_no_backend() {
  local code
  echo "ping" | MCP_QUALITY_LLM_URL="http://127.0.0.1:1/v1" python3 "$HELPER" >/dev/null 2>&1
  code=$?
  [ "$code" -eq 3 ] || { echo "   expected exit 3 from the helper, got $code"; return 1; }
}

# --- Test: a pyscn that never ran is not summarised as OK ---
test_pyscn_skip_not_reported_as_ok() {
  grep -q 'pyscn_ran=true' "$GATE" \
    || { echo "   pyscn run is not tracked"; return 1; }
  grep -q 'pyscn analysis: SKIPPED (pyscn not installed)' "$GATE" \
    || { echo "   a skipped pyscn analysis has no distinct summary line"; return 1; }
  awk '/if \[ "\$pyscn_ran" = true \]; then/{found=1} END{exit !found}' "$GATE" \
    || { echo "   the summary still keys off RUN_PYSCN rather than pyscn_ran"; return 1; }
}

run_test "unreachable backend exits 3, not 0" test_unreachable_backend_exits_3
run_test "staged mode needs no gh" test_staged_mode_needs_no_gh
run_test "analysis loops use process substitution" test_loops_use_process_substitution
run_test "file counts rely on grep's own output" test_file_counts_use_grep_exit_only
run_test "helper exits 3 when the endpoint is unusable" test_helper_signals_no_backend
run_test "skipped pyscn is not summarised as OK" test_pyscn_skip_not_reported_as_ok
run_test "breaking-change check needs a marker" test_breaking_change_needs_marker
run_test "breaking change is reported and recorded, not blocking" test_breaking_change_runs_in_shadow
run_test "blocking findings are labelled blocking" test_blocking_findings_are_labelled_blocking

echo ""
echo "passed: $PASS, failed: $FAIL"
[ "$FAIL" -eq 0 ]
