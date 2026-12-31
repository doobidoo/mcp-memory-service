#!/bin/bash
# scripts/pr/quality_gate.sh - Run all quality checks before PR review
#
# Two modes:
#   bash scripts/pr/quality_gate.sh --staged [--with-pyscn]      # staged changes (pre-PR)
#   bash scripts/pr/quality_gate.sh <PR_NUMBER> [--with-pyscn]   # a GitHub-era PR
#
# The staged mode is what pre_pr_check.sh calls; it needs no forge access.
#
# The security and breaking-change checks need a text model. By default they talk to a
# local OpenAI-compatible endpoint via scripts/pr/lib/llm_prompt.py, which keeps the
# gate off paid APIs. Set MCP_QUALITY_LLM=gemini to use the Gemini CLI instead.
# Endpoint configuration lives in that helper's docstring.
#
# The breaking-change check runs in shadow mode: it prints WOULD HAVE BLOCKED and
# records the finding, but a finding does not change the exit code.
#
# Exit codes: 0 passed, 1 warnings, 2 critical (security), 3 skipped (no backend).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_HELPER="$SCRIPT_DIR/lib/llm_prompt.py"
EXIT_SKIPPED=3

MODE=""
PR_NUMBER=""
RUN_PYSCN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --staged)
            MODE="staged"
            shift
            ;;
        --with-pyscn)
            RUN_PYSCN=true
            shift
            ;;
        [0-9]*)
            MODE="pr"
            PR_NUMBER=$1
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 (--staged | <PR_NUMBER>) [--with-pyscn]"
            exit 1
            ;;
    esac
done

if [ -z "$MODE" ]; then
    echo "Usage: $0 (--staged | <PR_NUMBER>) [--with-pyscn]"
    exit 1
fi

if [ "$MODE" = "pr" ] && ! command -v gh &> /dev/null; then
    echo "Error: PR mode needs the GitHub CLI (gh). Use --staged for local checks."
    exit 1
fi

# Run before resolving the model. A skipped security scan must never hide
# a complexity violation, including on a partially staged file.
echo "=== Check 1: Code Complexity ==="
python_bin="$SCRIPT_DIR/../../.venv/bin/python"
if [ ! -x "$python_bin" ]; then python_bin="${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/}python3"; fi
if [ "$MODE" = "staged" ]; then
    "$python_bin" "$SCRIPT_DIR/lib/check_complexity.py" --staged
else
    # Use commit IDs even for forks, where origin/<branch> need not exist.
    refs=$(gh pr view "$PR_NUMBER" --json baseRefOid,headRefOid --jq '[.baseRefOid,.headRefOid] | @tsv')
    read -r base head <<< "$refs"
    if ! git cat-file -e "$head^{commit}" 2>/dev/null || ! git cat-file -e "$base^{commit}" 2>/dev/null; then
        git fetch origin "$base" "$head"
    fi
    merge_base=$(git merge-base "$base" "$head")
    "$python_bin" "$SCRIPT_DIR/lib/check_complexity.py" --base "$merge_base" --head "$head"
fi

LLM_BACKEND="${MCP_QUALITY_LLM:-local}"

if [ "$LLM_BACKEND" = "gemini" ]; then
    if ! command -v gemini &> /dev/null; then
        echo "WARNING: MCP_QUALITY_LLM=gemini but the Gemini CLI is not installed."
        echo "   Skipped, NOT passed: model checks were not evaluated."
        exit $EXIT_SKIPPED
    fi
elif ! RESOLVED_MODEL=$(python3 "$LLM_HELPER" --resolve-model); then
    echo "WARNING: no usable local analysis model - skipping AI-based quality checks."
    echo "   Tried ${MCP_QUALITY_LLM_URL:-http://127.0.0.1:11437/v1} via $LLM_HELPER."
    echo "   Skipped, NOT passed: model checks were not evaluated."
    echo "   Check the endpoint/model error above, choose a working MCP_QUALITY_LLM_MODEL,"
    echo "   or point MCP_QUALITY_LLM_URL at a usable endpoint."
    echo "   Set MCP_QUALITY_LLM=gemini to use the Gemini CLI instead."
    # Exit 3 = skipped, distinct from 0 (passed) and 1 (failed). Callers only see
    # the status code, and pre_pr_check.sh used to report this as a green check.
    exit $EXIT_SKIPPED
else
    export MCP_QUALITY_LLM_MODEL="$RESOLVED_MODEL"
    LLM_BACKEND="local ($RESOLVED_MODEL)"
fi

# A failed call used to print nothing, and every check read nothing as clean, so
# an unreachable or overloaded model passed the gate. Failures are counted here
# and turn a clean run into SKIPPED (see the summary).
LLM_FAILURES=$(mktemp)
trap 'rm -f "$LLM_FAILURES"' EXIT
# Replies are cached by model and prompt; the prompt holds the whole file, so a
# rerun on unchanged files makes no model call. Lives in the shared git dir, so
# all worktrees of a checkout use it.
# ponytail: never pruned; entries are a few hundred bytes. Prune by age if it grows.
CACHE_DIR=""
# One file per branch (per commit on a detached HEAD) with the latest breaking-change
# finding, so reruns on a branch count once.
SHADOW_DIR=""
if git_dir=$(git rev-parse --git-common-dir 2>/dev/null); then
    CACHE_DIR="$git_dir/quality-gate-cache"
    SHADOW_DIR="$git_dir/quality-gate-shadow/breaking-change"
fi

# analyze <prompt> - one model call; prints the reply, or nothing on failure.
analyze() {
    local key="" reply=""
    if [ -n "$CACHE_DIR" ]; then
        # The reviewer is backend + endpoint + model: "local (<model>)" or "gemini",
        # plus the URL, since one model name can be served by different endpoints.
        key=$(printf '%s\n%s\n%s' "$LLM_BACKEND" "${MCP_QUALITY_LLM_URL:-}" "$1" \
            | git hash-object --stdin)
        # -s, not -f: an empty entry is not an answer.
        if [ -s "$CACHE_DIR/$key" ]; then
            cat "$CACHE_DIR/$key"
            return
        fi
    fi
    if [ "$LLM_BACKEND" = "gemini" ]; then
        reply=$(gemini "$1" 2>/dev/null) || reply=""
    else
        reply=$(printf '%s' "$1" | python3 "$LLM_HELPER") || reply=""
    fi
    if [ -z "$reply" ]; then
        echo "failed" >> "$LLM_FAILURES"
        return
    fi
    # Write aside and rename: a gate in another worktree must never read a
    # half-written entry, and an interrupted write must not leave one behind.
    if [ -n "$key" ] && mkdir -p "$CACHE_DIR"; then
        printf '%s\n' "$reply" > "$CACHE_DIR/$key.tmp.$$" \
            && mv -f "$CACHE_DIR/$key.tmp.$$" "$CACHE_DIR/$key"
    fi
    printf '%s\n' "$reply"
}

if [ "$MODE" = "staged" ]; then
    echo "=== Quality Gate for staged changes ==="
else
    echo "=== PR Quality Gate for #$PR_NUMBER ==="
fi
echo "Analysis backend: $LLM_BACKEND"
echo ""

exit_code=0
warnings=()
critical_issues=()

# Get changed files
echo "Fetching changed files..."
if [ "$MODE" = "staged" ]; then
    all_changed=$(git diff --cached --name-only --diff-filter=ACMR)
else
    all_changed=$(gh pr diff $PR_NUMBER --name-only)
fi
changed_files=$(echo "$all_changed" | grep '\.py$' || echo "")

if [ -z "$changed_files" ]; then
    echo "No Python files changed."
    exit 0
fi

echo "Changed Python files:"
echo "$changed_files"
echo ""

# Check 2: Security scan
echo "=== Check 2: Security Vulnerabilities ==="
while IFS= read -r file; do
    if [ -z "$file" ]; then
        continue
    fi

    if [ ! -f "$file" ]; then
        continue
    fi

    echo "Scanning: $file"
    # Request machine-parseable output (similar to pre-commit hook)
    result=$(analyze "Security audit. Check for: SQL injection (raw SQL), XSS (unescaped HTML), command injection (os.system, subprocess with shell=True), path traversal, hardcoded secrets.

IMPORTANT: Output format:
- If ANY vulnerability found, start response with: VULNERABILITY_DETECTED: [type]
- If NO vulnerabilities found, start response with: SECURITY_CLEAN
- Then provide details

File content:
$(cat "$file")")

    # Check for machine-parseable vulnerability marker (more reliable than grep)
    if echo "$result" | grep -q "^VULNERABILITY_DETECTED:"; then
        critical_issues+=("Security issue in $file: $result")
        exit_code=2
    fi
done < <(echo "$changed_files")
echo ""

# Check 3: Test coverage
echo "=== Check 3: Test Coverage ==="
# `grep -c` prints 0 and exits 1 on no match, so an `|| echo 0` fallback yielded
# "0\n0" and the arithmetic test below died on it. `|| true` keeps grep's own count.
# .sh too: the gate scripts themselves are covered by tests/ci/*.sh, and counting
# only .py made every shell-tested change look untested.
test_files=$(echo "$all_changed" | grep -Ec '^tests/.*\.(py|sh)$' || true)
# Count code files directly from changed_files
code_files=$(echo "$changed_files" | grep -c '\.py$' || true)

# Dead-code removal has no new behavior to cover, so demanding a test file for it
# made the gate unpassable for exactly the cleanup it keeps asking for. Anything
# that adds real behavior still needs a test -- see lib/is_cleanup_only.py.
if [ "$MODE" = "staged" ]; then
    py_diff=$(git diff --cached -- '*.py')
    full_diff=$(git diff --cached)
else
    py_diff=$(gh pr diff $PR_NUMBER)
    full_diff=$(gh pr diff "$PR_NUMBER")
fi
cleanup_only=false
if [ -n "$py_diff" ] && printf '%s' "$py_diff" | python3 "$SCRIPT_DIR/lib/is_cleanup_only.py"; then
    cleanup_only=true
fi

release_bump=false
if [ -n "$py_diff" ] && printf '%s' "$full_diff" | python3 "$SCRIPT_DIR/lib/is_release_bump.py"; then
    release_bump=true
fi

if [ $code_files -gt 0 ] && [ $test_files -eq 0 ] && [ "$cleanup_only" = false ] && [ "$release_bump" = false ]; then
    warnings+=("No test files added/modified despite $code_files code file(s) changed")
    if [ $exit_code -eq 0 ]; then
        exit_code=1
    fi
fi
echo "Code files changed: $code_files"
echo "Test files changed: $test_files"
if [ $code_files -gt 0 ] && [ "$cleanup_only" = true ]; then
    echo "Cleanup-only change (no added behavior) - test requirement not applied"
fi
if [ $code_files -gt 0 ] && [ "$release_bump" = true ]; then
    echo "Release version bump - test requirement not applied"
fi
echo ""

# Check 4: Breaking changes
echo "=== Check 4: Breaking Changes ==="
breaking_summary="none detected"
shadow_md=""
api_paths=(src/mcp_memory_service/tools src/mcp_memory_service/web/api)

if [ "$MODE" = "staged" ]; then
    api_changes=$(git diff --cached -- "${api_paths[@]}" 2>/dev/null || echo "")
else
    api_changes=$(git diff "$merge_base" "$head" -- "${api_paths[@]}" 2>/dev/null || echo "")
fi

if [ ! -z "$api_changes" ]; then
    echo "Analyzing API changes..."
    # Truncate to 200 lines to bound the prompt. Large diffs still lose context,
    # which is an accepted trade-off here.
    # The marker is required for the same reason the security check has one: the
    # old pattern grepped for the word "breaking", which matches the model's own
    # "No breaking changes found." Every API change reported a finding whose text
    # said there was none.
    breaking_result=$(analyze "Analyze for breaking changes. Breaking changes include: removed functions/endpoints, changed signatures (parameters removed/reordered), changed return types, renamed public APIs, changed HTTP paths/methods.

IMPORTANT: Output format:
- If ANY breaking change is found, start the response with: BREAKING_CHANGE_DETECTED: [severity CRITICAL/HIGH/MEDIUM]
- If there are none, start the response with: NO_BREAKING_CHANGES
- Then provide details

Changes:

$(echo "$api_changes" | head -200)")

    if echo "$breaking_result" | grep -q "^BREAKING_CHANGE_DETECTED:"; then
        # A deliberate breaking change, such as removing a field that an advisory says
        # leaks data, can be acknowledged (#1311). The finding is still printed, but not
        # as WOULD HAVE BLOCKED. For a PR, a "Breaking-Change-Acknowledged: <reason>"
        # line in the PR body or a commit message covers the diff checked here, which is
        # the whole PR. A staged diff belongs to no commit yet, so an older commit's line
        # could not say which change it meant: a staged run takes the reason from
        # BREAKING_CHANGE_ACKNOWLEDGED instead. See lib/breaking_change_ack.py.
        if [ "$MODE" = "staged" ]; then
            ack_text=""
            if [ -n "${BREAKING_CHANGE_ACKNOWLEDGED:-}" ]; then
                ack_text="Breaking-Change-Acknowledged: $BREAKING_CHANGE_ACKNOWLEDGED"
            fi
        else
            ack_text=$(gh pr view "$PR_NUMBER" --json body,commits \
                --jq '.body, (.commits[] | .messageHeadline, .messageBody)' 2>/dev/null || echo "")
        fi
        if ack_reason=$(printf '%s' "$ack_text" | python3 "$SCRIPT_DIR/lib/breaking_change_ack.py"); then
            echo "Breaking change acknowledged ($ack_reason), not blocking:"
            echo "$breaking_result"
            breaking_summary="acknowledged ($ack_reason)"
        else
            # Shadow mode: too many of these findings were wrong to block on them.
            # pre_pr_check.sh looks for this first line, so the reply is indented.
            echo "WOULD HAVE BLOCKED - breaking change, shadow mode:"
            printf '%s\n' "$breaking_result" | sed 's/^/  /'
            echo "Read it before you open or merge the PR. It does not fail the gate."
            breaking_summary="would have blocked (shadow mode)"
            shadow_md="

**Would have blocked (shadow mode, breaking change):**

$breaking_result"
        fi
        # Acknowledged findings are recorded too, so they can be judged as well.
        if [ "$MODE" = "pr" ]; then
            # Forks reuse branch names, so theirs become "owner//branch".
            change=$(gh pr view "$PR_NUMBER" --json headRefName,headRepositoryOwner,isCrossRepository \
                --jq '(if .isCrossRepository then .headRepositoryOwner.login + "//" else "" end) + .headRefName' \
                2>/dev/null) || change="pr-$PR_NUMBER"
        else
            change=$(git branch --show-current)
            change="${change:-detached-$(git rev-parse --short HEAD)}"
        fi
        seen="$LLM_BACKEND saw at most 200 of $(echo "$api_changes" | wc -l | tr -d ' ') diff lines"
        # No branch name can contain "~", so two branches never share a file. Write aside
        # and rename, as for the cache: an interrupted write must not damage a record.
        record="$SHADOW_DIR/$(printf '%s' "$change" | tr / '~')"
        aside="$SHADOW_DIR/../tmp.$$"
        if mkdir -p "$SHADOW_DIR" && printf '%s %s: %s\n%s\n\n%s\n\n%s\n' "$(date +%F)" "$change" \
            "$breaking_summary" "$seen" "$breaking_result" "$api_changes" > "$aside" \
            && mv -f "$aside" "$record"; then
            echo "Recorded in $record ($(find "$SHADOW_DIR" -type f | wc -l | tr -d ' ') so far)"
        else
            echo "WARNING: finding not recorded in $record"
        fi
    fi
else
    echo "No API changes detected"
fi
echo ""

# Check 5: pyscn comprehensive analysis (optional)
pyscn_ran=false
if [ "$RUN_PYSCN" = true ]; then
    echo "=== Check 5: pyscn Comprehensive Analysis ==="

    if command -v pyscn &> /dev/null; then
        pyscn_ran=true
        echo "Running pyscn static analysis..."

        pyscn_args=(--threshold 50)
        if [ "$MODE" = "pr" ]; then
            pyscn_args+=(--pr "$PR_NUMBER")
        fi

        if bash "$SCRIPT_DIR/run_pyscn_analysis.sh" "${pyscn_args[@]}"; then
            echo "pyscn analysis passed"
        else
            echo "pyscn analysis found quality issues (health score <50)"
            warnings+=("pyscn found quality issues (health score <50)")
            # Block on pyscn failures when health score below threshold
            if [ $exit_code -eq 0 ]; then
                exit_code=1
            fi
        fi
    else
        echo "pyscn not installed, skipping comprehensive analysis"
        echo "Install with: pip install pyscn"
    fi
    echo ""
fi

# Report results
echo "=== Quality Gate Summary ==="
echo ""

llm_failed=$(wc -l < "$LLM_FAILURES" | tr -d ' ')
if [ "$llm_failed" -gt 0 ] && [ $exit_code -eq 0 ]; then
    echo "WARNING: $llm_failed model call(s) got no usable reply (error above, or no reply"
    echo "   within MCP_QUALITY_LLM_TIMEOUT=${MCP_QUALITY_LLM_TIMEOUT:-600}s)."
    echo "   Skipped, NOT passed: model checks were not fully evaluated."
    echo "   Rerun when the endpoint is less busy; answered calls are cached."
    if [ "$MODE" = "pr" ] && [ -n "$shadow_md" ]; then
        gh pr comment "$PR_NUMBER" --body "**Quality Gate SKIPPED**

Some model checks were not evaluated.${shadow_md}"
    fi
    exit $EXIT_SKIPPED
fi

if [ $exit_code -eq 0 ]; then
    echo "ALL CHECKS PASSED"
    echo ""
    echo "Quality Gate Results:"
    echo "- Code complexity: OK"
    echo "- Security scan: OK"
    echo "- Test coverage: OK"
    echo "- Breaking changes: $breaking_summary"
    # Only claim pyscn passed when it actually ran; --with-pyscn without the tool
    # installed used to print OK for an analysis that never happened.
    if [ "$pyscn_ran" = true ]; then
        echo "- pyscn analysis: OK"
    elif [ "$RUN_PYSCN" = true ]; then
        echo "- pyscn analysis: SKIPPED (pyscn not installed)"
    fi
    echo ""

    if [ "$MODE" = "pr" ]; then
        pyscn_note=""
        if [ "$pyscn_ran" = true ]; then
            pyscn_note="
- pyscn comprehensive analysis: see detailed report comment"
        fi

        gh pr comment $PR_NUMBER --body "**Quality Gate PASSED**

All automated checks completed successfully:
- Code complexity: OK
- Security scan: OK
- Test coverage: OK
- Breaking changes: ${breaking_summary}${pyscn_note}${shadow_md}"
    fi

elif [ $exit_code -eq 2 ]; then
    echo "CRITICAL FAILURES"
    echo ""
    for issue in "${critical_issues[@]}"; do
        echo "$issue"
    done
    echo ""

    if [ "$MODE" = "pr" ]; then
        issues_md=$(printf '%s\n' "${critical_issues[@]}" | sed 's/^/- /')

        gh pr comment $PR_NUMBER --body "**Quality Gate FAILED - CRITICAL**

Security vulnerabilities detected. PR is blocked until issues are resolved.

$issues_md

**Action required:**
Run \`bash scripts/security/scan_vulnerabilities.sh\` locally and fix all security issues before proceeding.${shadow_md}"
    fi

else
    # These block: exit 1 is what pre_pr_check.sh reads to fail check 2. The
    # heading used to say "non-blocking", so the gate contradicted itself in the
    # same breath (#1118).
    echo "FINDINGS (blocking)"
    echo ""
    for warning in "${warnings[@]}"; do
        echo "- $warning"
    done
    echo ""

    if [ "$MODE" = "pr" ]; then
        warnings_md=$(printf '%s\n' "${warnings[@]}" | sed 's/^/- /')

        gh pr comment $PR_NUMBER --body "**Quality Gate FAILED**

These findings block the gate:

$warnings_md

Complexity findings cover only functions this change touched.${shadow_md}"
    fi

fi

exit $exit_code
