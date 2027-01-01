#!/usr/bin/env bash
# Test harness for the reporting behaviour of scripts/pr/pre_pr_check.sh
# Plain bash, same shape as test_check_versions.sh (bats not available).
#
# The gate itself runs pytest and can take minutes, so these tests do not
# execute it. They cover the two reporting defects that made the gate unusable:
#
#   1. a failing test run aborted the script under `set -e` before its own
#      TEST_EXIT_CODE handling could report anything
#   2. a skipped quality gate (no analysis backend available) was reported as a pass
#
# Both are verified against the extracted logic rather than a full run.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GATE="$REPO_ROOT/scripts/pr/pre_pr_check.sh"
QUALITY_GATE="$REPO_ROOT/scripts/pr/quality_gate.sh"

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

# --- Test: a failing command in $(...) must not abort the surrounding script ---
# Mirrors the step 3 construct. Without `set +e` the assignment kills the shell.
test_failing_command_substitution_does_not_abort() {
  local out
  out=$(
    set -e
    set +e
    CAPTURED=$(sh -c 'echo "FAILED tests/x.py::test_y"; exit 1' 2>&1)
    CODE=$?
    set -e
    echo "code=$CODE reported=${CAPTURED}"
  ) || return 1
  [[ "$out" == *"code=1"* ]] || { echo "   exit code was lost: $out"; return 1; }
  [[ "$out" == *"FAILED tests/x.py::test_y"* ]] || { echo "   captured output lost: $out"; return 1; }
}

# --- Test: the gate uses that construct, not a bare assignment ---
test_gate_guards_the_coverage_run() {
  grep -q 'set +e' "$GATE" || { echo "   no 'set +e' guard found"; return 1; }
  # The assignment must be preceded by the guard, not run bare under set -e
  awk '/^set \+e$/{guard=NR} /^COVERAGE_OUTPUT=\$\(/{if (guard && NR-guard < 8) found=1} END{exit !found}' "$GATE" \
    || { echo "   COVERAGE_OUTPUT assignment is not guarded by set +e"; return 1; }
}

# --- Test: quality_gate.sh signals "skipped" distinctly when Gemini is absent ---
test_quality_gate_skip_uses_exit_3() {
  local work out code tool
  work=$(mktemp -d) || return 1
  mkdir "$work/bin"
  # Keep Python for Radon but hide Gemini to exercise the skip path.
  for tool in git bash dirname python3; do
    ln -s "$(command -v "$tool")" "$work/bin/$tool"
  done
  out=$(
    cd "$work" && git init -q &&
    printf 'def example(): pass\n' > example.py && git add example.py &&
    PATH="$work/bin" MCP_QUALITY_LLM=gemini bash "$QUALITY_GATE" --staged 2>&1
  )
  code=$?
  rm -rf "$work"
  [ "$code" -eq 3 ] || { echo "   expected exit 3 for a skipped gate, got $code"; return 1; }
  [[ "$out" == *"Skipped, NOT passed"* ]] || { echo "   skip message missing"; return 1; }
}

# --- Test: a shadow finding shows up in the gate summary and does not fail it ---
# Runs check 2 and the summary from the gate against a stand-in quality_gate.sh.
test_gate_summary_names_shadow_findings() {
  local work out code line status expected
  work=$(mktemp -d) || return 1
  mkdir -p "$work/scripts/pr"
  {
    echo 'set -e; RED= GREEN= YELLOW= BLUE= NC= FIX_MODE=false'
    sed -n '/^FAILED_CHECKS=0/,/^# Check 1:/p; /^# Check 2:/,/^# True when/p; /^# Summary/,$p' "$GATE"
  } > "$work/part.sh"
  while read -r status expected line; do
    printf 'echo "%s"\nexit %s\n' "$line" "$status" > "$work/scripts/pr/quality_gate.sh"
    out=$(cd "$work" && bash part.sh 2>&1)
    code=$?
    [ "$code" -eq "$expected" ] \
      || { echo "   quality gate exit $status: expected $expected, got $code"; rm -rf "$work"; return 1; }
    if [[ "$line" == WOULD* ]]; then
      [[ "$out" == *"Quality Gate Summary"*"would have blocked"* ]] \
        || { echo "   the summary hides the finding (exit $status)"; rm -rf "$work"; return 1; }
    else
      [[ "$out" != *"would have blocked"* ]] \
        || { echo "   the summary invents a finding"; rm -rf "$work"; return 1; }
    fi
  done <<'CASES'
0 0 clean
0 0 WOULD HAVE BLOCKED
3 0 WOULD HAVE BLOCKED
1 1 WOULD HAVE BLOCKED
2 1 clean
CASES
  rm -rf "$work"
}

# --- Test: the gate maps exit 3 to SKIP rather than PASS ---
test_gate_maps_exit_3_to_skip() {
  grep -q 'status -eq 3' "$GATE" || { echo "   check_status has no skip branch"; return 1; }
  grep -q 'QUALITY_GATE_EXIT -eq 3' "$GATE" || { echo "   quality gate skip not mapped"; return 1; }
  # A skipped check must not be counted as failed
  awk '/status -eq 3/{found=NR} /SKIPPED_CHECKS=\$\(\(SKIPPED_CHECKS \+ 1\)\)/{if (found && NR-found < 4) ok=1} END{exit !ok}' "$GATE" \
    || { echo "   skip branch does not increment SKIPPED_CHECKS"; return 1; }
}

# --- Test: local test selection matches CI so a green gate means what CI says ---
test_selection_matches_ci() {
  local ci="$REPO_ROOT/.github/workflows/ci.yml"
  [ -f "$ci" ] || { echo "   ci.yml not found"; return 1; }
  local ignore
  for ignore in tests/benchmarks tests/integration/test_cli_interfaces.py; do
    grep -q -- "--ignore=$ignore" "$ci" || { echo "   ci.yml no longer ignores $ignore"; return 1; }
    grep -q -- "--ignore=$ignore" "$GATE" || { echo "   gate does not ignore $ignore"; return 1; }
  done
  # #1145: consolidation and integration run everywhere now; neither side may drop them again.
  for ignore in tests/consolidation tests/integration; do
    grep -q -- "--ignore=$ignore \\\\" "$GATE" && { echo "   gate ignores $ignore, CI runs it"; return 1; }
  done
  grep -q -- '-m "not benchmark"' "$GATE" || { echo "   gate does not deselect benchmark marker"; return 1; }
}

# --- Test: docs-only detection agrees with ci.yml paths-ignore ---
# The gate skips the suite exactly when CI does. On pull_request, CI skips through
# its `changes` job, which evaluates this same is_docs_only(); on push, through
# paths-ignore. If push's list changes, this fails until is_docs_only() is updated
# to match. pull_request must carry no paths-ignore: the test jobs are required
# checks, and a workflow that never starts never reports them.
test_docs_only_matches_ci_paths_ignore() {
  local ci="$REPO_ROOT/.github/workflows/ci.yml"
  local expected="paths-ignore: ['docs/**', '*.md', 'changelog.d/**', '.github/**/*.md', 'LICENSE', 'NOTICE', '.gitignore', 'site/**', '.github/CODEOWNERS', '.claude/**/*.md', '.agents/**/*.md']"
  local n
  n=$(grep -cF -- "$expected" "$ci")
  [ "$n" -eq 1 ] || { echo "   ci.yml paths-ignore changed (push only, none on pull_request); update is_docs_only()"; return 1; }
  # Read from the base commit, so a PR cannot redefine what skips its own tests.
  grep -qF -- "git show HEAD^1:scripts/pr/pre_pr_check.sh | awk '/^is_docs_only\\(\\) \\{/,/^\\}/'" "$ci" \
    || { echo "   ci.yml changes job no longer reads is_docs_only() from the base commit"; return 1; }
  # No path filter of any kind between the pull_request trigger and jobs:.
  awk '/^  pull_request:/{pr=1} /^jobs:/{pr=0} pr && /paths/{bad=1} END{exit bad}' "$ci" \
    || { echo "   pull_request has a path filter; required test checks would never report"; return 1; }
  # Every test job waits for the classifier and skips only on an explicit 'false'.
  local job
  for job in tests-prove-fix test ml-extras-tests milvus-tests; do
    awk -v job="  $job:" '$0==job{in_job=1; next} in_job && /^  [a-z0-9_-]+:$/{in_job=0}
         in_job && /needs: changes/{needs=1}
         in_job && /needs\.changes\.outputs\.code != .false./{cond=1}
         END{exit !(needs && cond)}' "$ci" \
      || { echo "   job '$job' is not gated on the changes classifier"; return 1; }
  done

  eval "$(awk '/^is_docs_only\(\) \{/,/^\}/' "$GATE")"
  declare -F is_docs_only >/dev/null || { echo "   is_docs_only() not found in gate"; return 1; }

  local f
  for f in SPONSORS.md docs/a/b.md docs/x.png changelog.d/1.md .github/ISSUE_TEMPLATE/bug.md LICENSE NOTICE .gitignore site/index.html site/img/card.png .github/CODEOWNERS .claude/directives/extending.md .claude/skills/a/SKILL.md .agents/skills/pr-lifecycle/SKILL.md; do
    is_docs_only "$f" || { echo "   '$f' should count as docs-only"; return 1; }
  done
  for f in src/x.py claude-hooks/README.md tests/README.md .github/workflows/ci.yml pyproject.toml CODEOWNERS .github/CODEOWNERS.bak .claude/settings.json .claude/hooks/worktree_guard.sh .claude/commands/refactor-function .claude-plugin/marketplace.json; do
    is_docs_only "$f" && { echo "   '$f' must not count as docs-only"; return 1; }
  done
  is_docs_only $'README.md\nsrc/x.py' && { echo "   mixed change must not count as docs-only"; return 1; }
  is_docs_only $'README.md\ndocs/a.md' || { echo "   multi-file docs change should count as docs-only"; return 1; }
  is_docs_only "" && { echo "   an empty file list must not count as docs-only"; return 1; }
  return 0
}

# ProtectMain looks up the job names. Even on docs-only PRs the ML result
# must run, and it must reject shards skipped for any other reason.
test_required_checks_report_on_docs_prs() {
  local ci="$REPO_ROOT/.github/workflows/ci.yml"
  local ql="$REPO_ROOT/.github/workflows/codeql.yml"
  local wf step
  for wf in "$ci" "$ql"; do
    grep -qxF '  pull_request:' "$wf" || return 1
  done
  grep -qxF '    name: Tests + Coverage' "$ci" || return 1
  grep -qxF '    name: Analyze Python Code' "$ql" || return 1
  grep -qxF '    name: Tests with ML Extras (transformers paths)' "$ci" || return 1
  step=$(awk '/^  ml-extras-result:/{job=1; next}
              job && /^  [a-z0-9_-]+:/{exit}
              job && /^    if: .*always\(\)/{always=1}
              job && always && /^      run: \|$/{run=1; next}
              run && /^ {8}/{sub(/^ {8}/,""); print; next} run{exit}' "$ci")
  [ -n "$step" ] || { echo "   missing unconditional ML result step"; return 1; }
  CODE=false SHARDS=skipped bash -e -c "$step" >/dev/null || return 1
  CODE=true SHARDS=success bash -e -c "$step" >/dev/null || return 1
  CODE=true SHARDS=skipped bash -e -c "$step" >/dev/null && return 1
  CODE=false SHARDS=failure bash -e -c "$step" >/dev/null && return 1
  return 0
}

test_frozen_lock_checked_once() {
  awk '/^  [a-z0-9_-]+:$/ {job=$1}
       /^[[:space:]]+python3 -m uv lock --check$/ {checks++; checked=job}
       job=="test:" && /python3 -m uv sync --frozen/ {ready=(checked==job)}
       END {exit !(ready && checks==1)}' "$REPO_ROOT/.github/workflows/ci.yml" \
    || { echo "   check uv.lock once before Tests + Coverage installs it"; return 1; }
}

test_codeql_concurrency() {
  local wf="$REPO_ROOT/.github/workflows/codeql.yml"
  # Separate event types so even a colliding PR number and run ID cannot cancel.
  grep -qxF '  group: ${{ github.workflow }}-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}' "$wf" \
    || { echo "   group PRs by number and all other events by run ID"; return 1; }
  grep -qxF "  cancel-in-progress: \${{ github.event_name == 'pull_request' }}" "$wf" \
    || { echo "   cancel superseded PR analysis only"; return 1; }
}

# --- Test: CodeQL skips only a pull_request positively classified as docs or site ---
# `Analyze Python Code` is a required check and a skipped job reports success to it, so a
# wrong skip looks like a clean analysis and a merge to main would not correct it. The
# condition must therefore fail towards analysing. This checks the wiring, then runs the
# classify step of codeql.yml against fixture repos, including the failure paths.
test_codeql_skips_only_on_positive_classification() {
  local wf="$REPO_ROOT/.github/workflows/codeql.yml"
  [ -f "$wf" ] || { echo "   codeql.yml not found"; return 1; }
  # No path filter on any trigger: push, schedule and dispatch always analyse.
  awk '/^on:/{on=1} /^permissions:/{on=0} on && /paths/{bad=1} END{exit bad}' "$wf" \
    || { echo "   codeql.yml has a path filter; the required check would never report"; return 1; }
  grep -qF -- "git show HEAD^1:scripts/pr/pre_pr_check.sh | awk '/^is_docs_only\\(\\) \\{/,/^\\}/'" "$wf" \
    || { echo "   codeql.yml no longer reads is_docs_only() from the base commit"; return 1; }
  awk '/^  analyze:/{j=1} j && /needs: changes/{n=1} j && /if: .*!cancelled\(\)/{c=1}
       j && /github\.event_name != .pull_request. \|\|/{e=1} j && /docs_only != .true./{t=1}
       END{exit !(n && c && e && t)}' "$wf" \
    || { echo "   analyze must need changes and skip only when the event is a pull_request and docs_only is 'true'"; return 1; }

  local step
  step=$(awk '/^      id: classify$/{f=1; next} f && /^      run: \|$/{r=1; next}
              r && /^ {8}/{sub(/^ {8}/,""); print; next} r{exit}' "$wf")
  [ -n "$step" ] || { echo "   could not extract the classify step"; return 1; }

  local repo out
  repo="$(mktemp -d)"
  (
    cd "$repo" || exit 1
    git init -q -b main
    mkdir -p scripts/pr
    awk '/^is_docs_only\(\) \{/,/^\}/' "$GATE" > scripts/pr/pre_pr_check.sh
    git add -A && git -c user.name=t -c user.email=t@t commit -q -m base
  ) || { rm -rf "$repo"; echo "   could not build the fixture repo"; return 1; }

  # classify <event> <files to change...>: build the merge-shaped HEAD, run the step, print docs_only.
  classify() {
    local event="$1"; shift
    (
      cd "$repo" || exit 1
      git checkout -q -B pr main
      local f
      for f in "$@"; do mkdir -p "$(dirname "$f")"; echo "$RANDOM" > "$f"; done
      [ $# -gt 0 ] && git add -A && git -c user.name=t -c user.email=t@t commit -q -m change
      git checkout -q -B merged main
      git -c user.name=t -c user.email=t@t merge -q --no-ff -m merge pr >/dev/null 2>&1 || true
      GITHUB_EVENT_NAME="$event" GITHUB_OUTPUT=/dev/null bash -c "$step" 2>/dev/null | sed -n 's/^docs_only=//p'
    )
  }

  out=$(classify pull_request docs/a.md site/index.html)
  [ "$out" = true ] || { rm -rf "$repo"; echo "   docs and site files should classify as docs_only=true, got '$out'"; return 1; }
  out=$(classify pull_request docs/a.md src/x.py)
  [ "$out" = false ] || { rm -rf "$repo"; echo "   a mixed change must analyse, got '$out'"; return 1; }
  out=$(classify pull_request)
  [ "$out" = false ] || { rm -rf "$repo"; echo "   an empty diff must analyse, got '$out'"; return 1; }
  out=$(classify push docs/a.md)
  [ "$out" = false ] || { rm -rf "$repo"; echo "   a push must analyse, got '$out'"; return 1; }
  out=$(classify schedule docs/a.md)
  [ "$out" = false ] || { rm -rf "$repo"; echo "   a scheduled run must analyse, got '$out'"; return 1; }
  # Failure path: the classifier cannot be read from the base commit.
  (cd "$repo" && git checkout -q -B nobase main && git rm -q scripts/pr/pre_pr_check.sh \
    && git -c user.name=t -c user.email=t@t commit -q -m "drop classifier" && git checkout -q -B pr2 nobase \
    && mkdir -p docs && echo x > docs/b.md && git add -A && git -c user.name=t -c user.email=t@t commit -q -m doc \
    && git checkout -q -B merged2 nobase && git -c user.name=t -c user.email=t@t merge -q --no-ff -m merge pr2 >/dev/null 2>&1)
  out=$(cd "$repo" && GITHUB_EVENT_NAME=pull_request GITHUB_OUTPUT=/dev/null bash -c "$step" 2>/dev/null | sed -n 's/^docs_only=//p')
  rm -rf "$repo"
  [ "$out" = false ] || { echo "   a classifier that cannot be read must analyse, got '$out'"; return 1; }
}

# --- Test: committed code plus a staged doc is not a docs-only PR ---
# The gate reads the index, but CI judges the whole PR diff. A branch that already
# committed code and only stages a README must still run the suite.
test_pr_changed_files_sees_committed_code() {
  eval "$(awk '/^is_docs_only\(\) \{/,/^\}/' "$GATE")"
  eval "$(awk '/^pr_changed_files\(\) \{/,/^\}/' "$GATE")"
  declare -F pr_changed_files >/dev/null || { echo "   pr_changed_files() not found in gate"; return 1; }

  local repo files
  repo="$(mktemp -d)"
  (
    cd "$repo" || exit 1
    git init -q
    git -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
    git update-ref refs/remotes/origin/main HEAD
    mkdir src && echo "x = 1" > src/x.py && git add src/x.py
    git -c user.name=t -c user.email=t@t commit -q -m code
    echo "doc" > README.md && git add README.md
  ) || { rm -rf "$repo"; echo "   could not build the fixture repo"; return 1; }

  files=$(cd "$repo" && pr_changed_files)
  [[ "$files" == *"src/x.py"* ]] || { rm -rf "$repo"; echo "   committed src/x.py missing: '$files'"; return 1; }
  [[ "$files" == *"README.md"* ]] || { rm -rf "$repo"; echo "   staged README.md missing: '$files'"; return 1; }
  is_docs_only "$files" && { rm -rf "$repo"; echo "   committed code + staged doc counted as docs-only"; return 1; }

  # Without origin/main there is no base: nothing is printed, so the suite runs.
  files=$(cd "$repo" && git update-ref -d refs/remotes/origin/main && pr_changed_files)
  rm -rf "$repo"
  [ -z "$files" ] || { echo "   expected no files without a base, got '$files'"; return 1; }
  is_docs_only "$files" && { echo "   no base must not count as docs-only"; return 1; }
  return 0
}

# --- Test: the gate wires the classifier to the PR diff and reports SKIP ---
test_gate_wires_docs_only_skip() {
  grep -q '^if is_docs_only "\$(pr_changed_files)"; then$' "$GATE" \
    || { echo "   step 3 does not classify pr_changed_files"; return 1; }
  awk '/^if is_docs_only /{start=NR}
       start && /check_status "Test suite" 3/ && NR-start < 5 {suite=1}
       start && /check_status "Test coverage" 3/ && NR-start < 5 {cov=1}
       END{exit !(suite && cov)}' "$GATE" \
    || { echo "   docs-only branch does not report both checks as SKIP"; return 1; }
}

# --- Test: step 3 runs the selected tests, with the full suite still reachable ---
# The selection itself is covered by tests/ci/test_select_tests.sh.
test_gate_wires_test_selection() {
  grep -q 'scripts/pr/lib/select_tests.py" --repo "\$REPO_ROOT"' "$GATE" \
    || { echo "   step 3 does not ask select_tests.py what to run"; return 1; }
  grep -q 'PRE_PR_FULL_SUITE' "$GATE" \
    || { echo "   PRE_PR_FULL_SUITE no longer forces the full suite"; return 1; }
  grep -q '\[ -z "\$CHANGED_FILES" \]' "$GATE" \
    || { echo "   a change without a base must run the full suite"; return 1; }
  grep -q 'COVERAGE_OUTPUT=$("${PYTEST_CMD\[@\]}" "${TEST_ARGS\[@\]}"' "$GATE" \
    || { echo "   pytest does not run the selected targets"; return 1; }
  grep -q 'SH_OUTPUT=$(bash "$t" 2>&1)' "$GATE" \
    || { echo "   selected tests/ci harnesses are not run with bash"; return 1; }
}

# --- Test: long runs use all cores, short ones and a venv without xdist do not ---
test_gate_runs_long_suites_in_parallel() {
  local block
  block=$(awk '/^PARALLEL_ARGS=\(\)$/{p=1} p{print} p && /^fi$/{exit}' "$GATE")
  [ -n "$block" ] || { echo "   could not extract the PARALLEL_ARGS block"; return 1; }
  grep -q '^    "${PARALLEL_ARGS\[@\]}" \\$' "$GATE" \
    || { echo "   pytest does not get PARALLEL_ARGS"; return 1; }
  local targets count python expected got
  while read -r targets count python expected; do
    got=$(
      YELLOW="" NC="" TEST_TARGETS="$targets" PYTHON_BIN="$python" TEST_ARGS=()
      for ((i = 0; i < count; i++)); do TEST_ARGS+=("t$i"); done
      eval "$block" >/dev/null
      echo "${PARALLEL_ARGS[*]:-serial}"
    )
    [ "$got" = "$expected" ] \
      || { echo "   $targets, $count targets, xdist=$python: expected '$expected', got '$got'"; return 1; }
  done <<'CASES'
ALL 1 true -n auto
some 51 true -n auto
some 50 true serial
ALL 1 false serial
CASES
}

# --- Test: a failing selected harness shows why, not just its name ---
# Runs the gate's own selection loop against fake harnesses: one passing, one
# reporting "not ok" with detail, one crashing before it reports anything.
test_gate_shows_failing_harness_output() {
  local dir out
  dir="$(mktemp -d)"
  printf 'echo "ok - fine"\n' > "$dir/test_pass.sh"
  printf 'echo "ok - first"\necho "not ok - second"\necho "   expected 1, got 2"\nexit 1\n' > "$dir/test_fail.sh"
  printf 'echo "starting"\necho "boom: unbound variable"\nexit 2\n' > "$dir/test_crash.sh"
  out=$(
    RED="" NC=""
    check_status() { echo "STATUS $1 = $2"; }
    TEST_ARGS=()
    TEST_TARGETS=$(printf '%s\n' "$dir/test_pass.sh" "$dir/test_fail.sh" "$dir/test_crash.sh")
    eval "$(awk '/^    SH_FAILED=""$/{p=1} p{print} p && /^    fi$/{exit}' "$GATE")"
  )
  rm -rf "$dir"
  [[ "$out" == *"STATUS Shell tests (3 selected) = 1"* ]] || { echo "   failure not reported: $out"; return 1; }
  [[ "$out" == *"not ok - second"* && "$out" == *"expected 1, got 2"* ]] || { echo "   'not ok' detail missing: $out"; return 1; }
  [[ "$out" == *"boom: unbound variable"* ]] || { echo "   crashed harness output missing: $out"; return 1; }
  [[ "$out" == *"test_pass.sh"* ]] && { echo "   passing harness listed as failed: $out"; return 1; }
  return 0
}

# --- Test: the link check runs in the gate and on every pull request ---
# ci.yml skips docs-only PRs, which are the ones that break links, so links.yml
# must not inherit a paths filter.
test_link_check_is_wired() {
  local wf="$REPO_ROOT/.github/workflows/links.yml"
  grep -q '"\$PYTHON_BIN" scripts/ci/check_md_links.py' "$GATE" \
    || { echo "   gate does not run check_md_links.py"; return 1; }
  grep -q 'run: python3 scripts/ci/check_md_links.py$' "$wf" \
    || { echo "   links.yml does not run the internal check"; return 1; }
  grep -q 'run: python3 scripts/ci/check_md_links.py --external$' "$wf" \
    || { echo "   links.yml does not run the external check"; return 1; }
  grep -qE '^\s*(paths|paths-ignore):' "$wf" \
    && { echo "   links.yml must not filter by path"; return 1; }
  return 0
}

# --- Test: checks 5, 6 and 6.5 pass only on exit 0 of check_added_python.py ---
# The rules have their examples in test_check_added_python.py. This one runs the
# gate's own wrapper under set -e, with a fake interpreter that sets the exit code.
test_gate_maps_added_python_results() {
  local rule code expected out
  for rule in imports debug logging; do
    grep -q "^if ! check_added_python $rule " "$GATE" \
      || { echo "   gate does not run the $rule rule"; return 1; }
  done
  while read -r code expected; do
    out=$(
      set -e
      YELLOW="" NC="" PYTHON_BIN=fake_python
      fake_python() { echo "BAD src/x.py:1: from $2"; return "$code"; }
      check_status() { echo "STATUS $1 = $2"; }
      eval "$(awk '/^check_added_python\(\) \{/,/^\}/' "$GATE")"
      if ! check_added_python debug "No debug code"; then echo "hint"; fi
      echo "went on"
    )
    [[ "$out" == *"STATUS No debug code = $expected"* && "$out" == *"went on"* ]] \
      || { echo "   exit $code: expected status $expected, got: $out"; return 1; }
    if [ "$expected" -ne 0 ]; then
      [[ "$out" == *"BAD src/x.py:1: from debug"* && "$out" == *"hint"* ]] \
        || { echo "   finding or hint missing: $out"; return 1; }
    else
      [[ "$out" == *"hint"* ]] && { echo "   exit $code must not print the hint"; return 1; }
    fi
  done <<'CASES'
0 0
1 1
2 1
3 1
CASES
  return 0
}

run_test "failing command substitution does not abort the script" test_failing_command_substitution_does_not_abort
run_test "gate guards the coverage run with set +e" test_gate_guards_the_coverage_run
run_test "quality_gate.sh exits 3 when it skips" test_quality_gate_skip_uses_exit_3
run_test "gate summary names shadow findings" test_gate_summary_names_shadow_findings
run_test "gate maps exit 3 to SKIP, not PASS" test_gate_maps_exit_3_to_skip
run_test "local test selection matches CI" test_selection_matches_ci
run_test "docs-only detection matches ci.yml paths-ignore" test_docs_only_matches_ci_paths_ignore
run_test "required checks report even on docs-only PRs" test_required_checks_report_on_docs_prs
run_test "frozen lock checked once" test_frozen_lock_checked_once
run_test "CodeQL cancels only superseded PR runs" test_codeql_concurrency
run_test "CodeQL skips only a positively classified docs or site PR" test_codeql_skips_only_on_positive_classification
run_test "committed code plus a staged doc is not docs-only" test_pr_changed_files_sees_committed_code
run_test "gate wires docs-only detection to SKIP" test_gate_wires_docs_only_skip
run_test "gate runs the selected tests, full suite on request" test_gate_wires_test_selection
run_test "gate runs long suites in parallel" test_gate_runs_long_suites_in_parallel
run_test "a failing selected harness shows its output" test_gate_shows_failing_harness_output
run_test "link check runs in the gate and on every PR" test_link_check_is_wired
run_test "gate maps the results of check_added_python.py" test_gate_maps_added_python_results

echo ""
echo "passed: $PASS, failed: $FAIL"
[ "$FAIL" -eq 0 ]
