#!/bin/bash
#
# Pre-PR Quality Gate Script
#
# Runs comprehensive quality checks BEFORE creating a pull request.
# This prevents the multi-iteration review nightmare by catching issues early.
#
# Usage:
#   bash scripts/pr/pre_pr_check.sh [--fix]
#
# Options:
#   --fix    Attempt to auto-fix issues (black formatting, isort, etc.)
#
# Exit codes:
#   0 - All checks passed, safe to create PR
#   1 - Quality checks failed, DO NOT create PR yet
#   2 - Script error or missing dependencies
#

set -e

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

FIX_MODE=false
if [ "$1" = "--fix" ]; then
    FIX_MODE=true
fi

# Resolve Python: prefer project .venv (where the editable install lives),
# then $VIRTUAL_ENV, then bare `python3`/`python`. Without this, system Python
# misses the editable mcp_memory_service package and checks fail with
# "Package not installed" / "ModuleNotFoundError" errors.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
    PIP_BIN="$REPO_ROOT/.venv/bin/pip"
    PYTEST_BIN="$REPO_ROOT/.venv/bin/pytest"
elif [ -n "$VIRTUAL_ENV" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    PYTHON_BIN="$VIRTUAL_ENV/bin/python"
    PIP_BIN="$VIRTUAL_ENV/bin/pip"
    PYTEST_BIN="$VIRTUAL_ENV/bin/pytest"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
    PIP_BIN="$(command -v pip3 || command -v pip)"
    PYTEST_BIN="$(command -v pytest)"
fi
# An array, so a path with spaces survives and the fallback needs no word splitting.
if [ -x "$PYTEST_BIN" ]; then PYTEST_CMD=("$PYTEST_BIN"); else PYTEST_CMD=("$PYTHON_BIN" -m pytest); fi

echo -e "${BLUE}╔═══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║         Pre-PR Quality Gate - MCP Memory Service             ║${NC}"
echo -e "${BLUE}╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""

FAILED_CHECKS=0
SKIPPED_CHECKS=0
TOTAL_CHECKS=0

# Helper function for check status
# status: 0 = pass, 3 = skipped (tool missing — neither pass nor fail), else fail
check_status() {
    local name="$1"
    local status=$2
    TOTAL_CHECKS=$((TOTAL_CHECKS + 1))

    if [ $status -eq 0 ]; then
        echo -e "${GREEN}✅ PASS${NC} - $name"
    elif [ $status -eq 3 ]; then
        echo -e "${YELLOW}SKIP${NC} - $name (not enforced — see note below)"
        SKIPPED_CHECKS=$((SKIPPED_CHECKS + 1))
    else
        echo -e "${RED}❌ FAIL${NC} - $name"
        FAILED_CHECKS=$((FAILED_CHECKS + 1))
    fi
}

# Check 1: Staged files exist
echo -e "\n${YELLOW}[1/9]${NC} Checking for staged files..."
STAGED_FILES=$(git diff --cached --name-only)
if [ -z "$STAGED_FILES" ]; then
    echo -e "${RED}❌ No staged files found. Stage your changes first: git add .${NC}"
    exit 2
fi
echo -e "${GREEN}✅${NC} Found $(echo "$STAGED_FILES" | wc -l) staged files"

# Check 2: Run full quality gate
echo -e "\n${YELLOW}[2/9]${NC} Running quality_gate.sh (complexity, security, test coverage, breaking changes)..."
set +e
bash scripts/pr/quality_gate.sh --staged --with-pyscn
QUALITY_GATE_EXIT=$?
set -e
if [ $QUALITY_GATE_EXIT -eq 0 ]; then
    check_status "Quality gate (complexity, security, test coverage, breaking changes)" 0
elif [ $QUALITY_GATE_EXIT -eq 3 ]; then
    check_status "Model-dependent checks" 3
    echo -e "${YELLOW}   Radon passed. Security and breaking-change checks were skipped or incomplete.${NC}"
else
    check_status "Quality gate (complexity, security, test coverage, breaking changes)" 1
    echo -e "${RED}   See the quality gate output above for details${NC}"
fi

# True when every given file matches the push paths-ignore list in
# .github/workflows/ci.yml, i.e. CI would not run the test matrix for this change
# either. ci.yml's `changes` job evaluates this very function on pull requests. In `case`, `*` also matches `/`, so `.github/*.md` covers
# `.github/**/*.md`; the `*/*` arm keeps `*.md` to the repository root, as in CI.
# An empty list is not docs-only. tests/ci/test_pre_pr_check.sh pins this to ci.yml.
is_docs_only() {
    [ -n "$1" ] || return 1
    local f
    while IFS= read -r f; do
        case "$f" in
            docs/*|changelog.d/*|.github/*.md|.github/CODEOWNERS|LICENSE|NOTICE|.gitignore|site/*) ;;
            */*) return 1 ;;
            *.md) ;;
            *) return 1 ;;
        esac
    done <<< "$1"
}

# Every file the PR changes against origin/main: committed on the branch, staged,
# and unstaged. CI judges the whole PR diff and the suite runs on the working
# tree, so the staged files alone are not enough. Prints nothing without a base,
# which makes is_docs_only fail and the suite run.
pr_changed_files() {
    local base
    base=$(git merge-base HEAD origin/main 2>/dev/null) || return 0
    { git diff --name-only "$base"; git diff --cached --name-only "$base"; } | sort -u
}

# Check 3: Run test suite with coverage
echo -e "\n${YELLOW}[3/9]${NC} Running test suite with coverage..."

if is_docs_only "$(pr_changed_files)"; then
    # Same files CI skips; running the suite here would only re-test main.
    check_status "Test suite" 3
    check_status "Test coverage" 3
    echo -e "${YELLOW}   Docs-only change (CI skips its tests too) - tests not run${NC}"
else
# Only the tests this change can reach (scripts/pr/lib/select_tests.py). The full
# suite is CI's required `Tests + Coverage` job on the same PR, and repeating it
# here took minutes. PRE_PR_FULL_SUITE=1 runs it locally anyway; so does a change
# without a base to diff against, or one the selector maps to ALL.
CHANGED_FILES=$(pr_changed_files)
if [ -n "${PRE_PR_FULL_SUITE:-}" ] || [ -z "$CHANGED_FILES" ]; then
    TEST_TARGETS=ALL
else
    TEST_TARGETS=$(echo "$CHANGED_FILES" | "$PYTHON_BIN" "$REPO_ROOT/scripts/pr/lib/select_tests.py" --repo "$REPO_ROOT")
fi
TEST_ARGS=()
COV_ARGS=()
if [ "$TEST_TARGETS" = ALL ]; then
    TEST_ARGS=(tests/)
    COV_ARGS=(--cov=src/mcp_memory_service --cov-report=term-missing)
    echo -e "${YELLOW}   Full suite${NC}"
    # Check if pytest-cov is installed
    if ! "$PYTHON_BIN" -c "import pytest_cov" 2>/dev/null; then
        echo -e "${YELLOW}   Installing pytest-cov...${NC}"
        "$PIP_BIN" install pytest-cov > /dev/null 2>&1
    fi
elif [ -n "$TEST_TARGETS" ]; then
    echo -e "${YELLOW}   Test targets reached by this change (PRE_PR_FULL_SUITE=1 for all):${NC}"
    printf '%s\n' "$TEST_TARGETS" | sed 's/^/     /'
    # tests/ci/*.sh harnesses run with bash, the rest with pytest. The full suite
    # (ALL) stays pytest-only; CI's shell-tests job runs every harness.
    SH_FAILED=""
    SH_COUNT=0
    while IFS= read -r t; do
        case "$t" in
            *.sh)
                SH_COUNT=$((SH_COUNT + 1))
                if ! SH_OUTPUT=$(bash "$t" 2>&1); then
                    # Harnesses print "not ok - <name>" plus indented detail; keep
                    # that, as the pytest branch keeps FAILED lines. A harness that
                    # crashed before reporting gets its last lines instead.
                    SH_DETAIL=$(echo "$SH_OUTPUT" | grep -A3 '^not ok' | head -20)
                    [ -n "$SH_DETAIL" ] || SH_DETAIL=$(echo "$SH_OUTPUT" | tail -5)
                    SH_FAILED="$SH_FAILED$t"$'\n'"$(echo "$SH_DETAIL" | sed 's/^/  /')"$'\n'
                fi
                ;;
            *) TEST_ARGS+=("$t") ;;
        esac
    done <<< "$TEST_TARGETS"
    if [ "$SH_COUNT" -gt 0 ]; then
        if [ -z "$SH_FAILED" ]; then
            check_status "Shell tests ($SH_COUNT selected)" 0
        else
            check_status "Shell tests ($SH_COUNT selected)" 1
            echo -e "${RED}   Failed:${NC}"
            printf '%s' "$SH_FAILED" | sed 's/^/     /'
        fi
    fi
fi

# Spread a long run over the CPU cores, as CI does. Every worker first has to import
# the package, so a small selection is faster in one process (measured: 2 s against
# 7 s for 3 files, 163 s against 103 s for 184). PYTEST_XDIST_AUTO_NUM_WORKERS=N
# sets the number of workers.
PARALLEL_ARGS=()
if [ "$TEST_TARGETS" = ALL ] || [ ${#TEST_ARGS[@]} -gt 50 ]; then
    if "$PYTHON_BIN" -c "import xdist" 2>/dev/null; then
        PARALLEL_ARGS=(-n auto)
    else
        echo -e "${YELLOW}   pytest-xdist is not installed; running in one process (slower)${NC}"
    fi
fi

if [ ${#TEST_ARGS[@]} -eq 0 ]; then
    check_status "Test suite" 3
    check_status "Test coverage" 3
    echo -e "${YELLOW}   No Python test reached by this change - pytest not run (CI runs the full suite)${NC}"
else
# `set +e` around the assignment is load-bearing: under `set -e` a failing
# pytest inside $(...) aborts this script immediately, so the TEST_EXIT_CODE
# handling below never ran and a failing suite looked like the gate itself
# crashing with no message.
# The flags mirror .github/workflows/ci.yml (tests/ci/test_pre_pr_check.sh pins
# the two together). Benchmarks stay out; test_cli_interfaces.py shells to `uv run`.
set +e
COVERAGE_OUTPUT=$("${PYTEST_CMD[@]}" "${TEST_ARGS[@]}" -q --tb=short \
    --ignore=tests/benchmarks \
    --ignore=tests/integration/test_cli_interfaces.py \
    -m "not benchmark" \
    --timeout=120 \
    "${PARALLEL_ARGS[@]}" \
    "${COV_ARGS[@]}" 2>&1)
TEST_EXIT_CODE=$?
set -e
COVERAGE_PERCENT=$(echo "$COVERAGE_OUTPUT" | grep "TOTAL" | awk '{print $4}' | sed 's/%//')
echo "$COVERAGE_OUTPUT" | tail -1 | sed 's/^/     /'

if [ $TEST_EXIT_CODE -eq 0 ] || [ $TEST_EXIT_CODE -eq 5 ]; then
    # 5: pytest collected nothing, e.g. a selected file holds only benchmarks.
    check_status "Test suite" 0
else
    check_status "Test suite" 1
    echo -e "${RED}   Fix failing tests before creating PR${NC}"
    # Show what actually failed — the output was captured, so without this the
    # user is told to fix failing tests without being told which ones.
    echo "$COVERAGE_OUTPUT" | grep -E "^(FAILED|ERROR)" | head -20 | sed 's/^/     /'
fi

# Coverage threshold check.
#
# Advisory, not blocking — same stance as .github/workflows/ci.yml, which runs
# coverage without --cov-fail-under and says so: "coverage is report-only for
# now, re-introduce a gate once the deterministic-subset baseline is known and
# stable". The deterministic subset currently sits near 60%, so a hard 80% here
# meant this gate could not be passed by anyone, on any branch.
COVERAGE_TARGET=80
if [ "$TEST_TARGETS" != ALL ]; then
    # A selected run covers a slice of the package; its total says nothing.
    check_status "Test coverage (target ${COVERAGE_TARGET}%)" 3
    echo -e "${YELLOW}   Not measured for a selected run; CI reports it${NC}"
elif [ -n "$COVERAGE_PERCENT" ] && [ "$COVERAGE_PERCENT" -ge "$COVERAGE_TARGET" ]; then
    check_status "Test coverage (target ${COVERAGE_TARGET}%)" 0
    echo -e "${GREEN}   Current coverage: ${COVERAGE_PERCENT}%${NC}"
else
    check_status "Test coverage (target ${COVERAGE_TARGET}%)" 3
    echo -e "${YELLOW}   Current coverage: ${COVERAGE_PERCENT}% (target: ${COVERAGE_TARGET}%, advisory)${NC}"
    echo -e "${YELLOW}   Add tests for the code this PR touches; the target is not enforced yet${NC}"
fi
fi  # no test targets
fi  # is_docs_only (body left unindented: tests/ci/test_pre_pr_check.sh anchors on column 0)

# Check 3.5: Handler coverage check
echo -e "\n${YELLOW}[3.5/9]${NC} Checking handler test coverage..."
if "$PYTHON_BIN" scripts/validation/check_handler_coverage.py; then
    check_status "Handler coverage (all 17 handlers tested)" 0
else
    check_status "Handler coverage (all 17 handlers tested)" 1
    echo -e "${RED}   Add integration tests for untested handlers${NC}"
    echo -e "${YELLOW}   See: tests/integration/test_all_memory_handlers.py for examples${NC}"
fi

# Check 4: Import validation
echo -e "\n${YELLOW}[4/9]${NC} Validating imports (regression check for Issue #299)..."
if bash scripts/ci/validate_imports.sh > /dev/null 2>&1; then
    check_status "Import validation (no ModuleNotFoundError)" 0
else
    check_status "Import validation (no ModuleNotFoundError)" 1
    echo -e "${RED}   Fix import errors:${NC}"
    bash scripts/ci/validate_imports.sh
fi

# Check 5: PEP 8 compliance (imports)
echo -e "\n${YELLOW}[5/9]${NC} Checking import ordering (PEP 8)..."
IMPORT_ISSUES=0
for file in $(echo "$STAGED_FILES" | grep '\.py$' | grep -v '^claude-hooks/' || true); do
    if [ -f "$file" ]; then
        # Check for inline imports (not at top of file). The trailing space is
        # load-bearing: without it the pattern also matches any indented line
        # starting with `importlib`, e.g. `    importlib.util.find_spec(...)`,
        # and reports it as a misplaced import.
        if grep -n "^    import \|^        import " "$file" | grep -v "# inline import" > /dev/null; then
            echo -e "${RED}   Found inline imports in $file (should be at top)${NC}"
            IMPORT_ISSUES=$((IMPORT_ISSUES + 1))
        fi
    fi
done

if [ $IMPORT_ISSUES -eq 0 ]; then
    check_status "Import ordering (PEP 8)" 0
else
    check_status "Import ordering (PEP 8)" 1
    if [ "$FIX_MODE" = true ]; then
        echo -e "${BLUE}   Running isort to fix imports...${NC}"
        isort $(echo "$STAGED_FILES" | grep '\.py$') 2>/dev/null || true
    fi
fi

# Check 6: No debug code
echo -e "\n${YELLOW}[6/9]${NC} Checking for debug code..."
DEBUG_ISSUES=0
for file in $(echo "$STAGED_FILES" | grep '\.py$' | grep -v '^claude-hooks/' || true); do
    if [ -f "$file" ]; then
        # A debugger left behind is always wrong, wherever it sits.
        DEBUG_PATTERN="import pdb\|breakpoint()"

        # print() only counts as debug code in the library. CLI scripts and
        # tests print as their normal output, so flagging it there made the
        # gate unpassable for any change under scripts/ (#188).
        case "$file" in
            src/*) DEBUG_PATTERN="$DEBUG_PATTERN\|print(" ;;
        esac

        if grep -n "$DEBUG_PATTERN" "$file" | grep -v "logger.debug\|# debug\|\"print" > /dev/null 2>&1; then
            echo -e "${YELLOW}   Found potential debug code in $file${NC}"
            DEBUG_ISSUES=$((DEBUG_ISSUES + 1))
        fi
    fi
done

if [ $DEBUG_ISSUES -eq 0 ]; then
    check_status "No debug code" 0
else
    check_status "No debug code" 1
    echo -e "${YELLOW}   Review and remove debug statements (or add '# debug' comment if intentional)${NC}"
fi

# Check 6.5: Log injection guard
echo -e "\n${YELLOW}[6.5/9]${NC} Checking for unsanitized log calls (log-injection guard)..."
LOG_INJECT_ISSUES=0
for file in $(echo "$STAGED_FILES" | grep '\.py$' | grep -v '^claude-hooks/' || true); do
    if [ -f "$file" ]; then
        # Flag f-string logger calls without _sanitize_log_value — potential log injection
        HITS=$(grep -En 'logger\.(info|warning|error|debug|critical)\(f"' "$file" \
               | grep -v '_sanitize_log_value' || true)
        if [ -n "$HITS" ]; then
            echo -e "${YELLOW}   Potential log injection in $file:${NC}"
            echo "$HITS" | head -5 | sed 's/^/     /'
            LOG_INJECT_ISSUES=$((LOG_INJECT_ISSUES + 1))
        fi
    fi
done

if [ $LOG_INJECT_ISSUES -eq 0 ]; then
    check_status "Log injection guard (f-string logger calls sanitized)" 0
else
    check_status "Log injection guard (f-string logger calls sanitized)" 1
    echo -e "${RED}   Wrap user-provided values with _sanitize_log_value() from compat.py${NC}"
    echo -e "${YELLOW}   Example: logger.info(f\"Stored: {_sanitize_log_value(content)}\")${NC}"
    echo -e "${YELLOW}   See: src/mcp_memory_service/compat.py for the utility function${NC}"
fi

# Check 6.6: Bundled hooks config carries no credentials
echo -e "\n${YELLOW}[6.6/9]${NC} Checking bundled hooks config for credentials..."
if bash scripts/ci/check_hooks_config_secrets.sh > /dev/null 2>&1; then
    check_status "Bundled hooks config free of credentials/local paths" 0
else
    check_status "Bundled hooks config free of credentials/local paths" 1
    echo -e "${RED}   claude-hooks/config.json ships to users - replace personal values:${NC}"
    bash scripts/ci/check_hooks_config_secrets.sh || true
fi

# Check 6.7: Bundled hooks config and its template have not drifted apart
echo -e "\n${YELLOW}[6.7/9]${NC} Checking bundled hooks config against its template..."
if bash scripts/ci/check_hooks_config_drift.sh > /dev/null 2>&1; then
    check_status "Hooks config and template share one key structure" 0
else
    check_status "Hooks config and template share one key structure" 1
    echo -e "${RED}   Add the same keys to whichever file is missing them:${NC}"
    bash scripts/ci/check_hooks_config_drift.sh || true
fi

# Check 6.8: Dead references in active docs
# scripts/ci/check_dead_refs.sh existed since #702 but was invoked by nothing —
# no CI workflow, no hook, not this gate — while CLAUDE.md told contributors
# it ran in CI on docs changes. Running it here is the cheap half of the fix
# (0.5s, whole-tree scan of docs/ and README.md); the CI trigger is the
# shell-tests job in ci.yml, added in #1162.
echo -e "\n${YELLOW}[6.8/9]${NC} Checking active docs for dead references..."
if bash scripts/ci/check_dead_refs.sh > /dev/null 2>&1; then
    check_status "No dead references in active docs" 0
else
    check_status "No dead references in active docs" 1
    echo -e "${RED}   Removed features/ports/commands are still referenced in docs:${NC}"
    bash scripts/ci/check_dead_refs.sh || true
fi

# Check 6.9: Internal Markdown links
# Relative links and own-repo blob/tree links in every tracked .md file, the
# archive included, must resolve. Whole-tree and offline, so it runs for docs-only changes too; CI runs
# the same script in links.yml, which has no paths-ignore.
echo -e "\n${YELLOW}[6.9/9]${NC} Checking internal Markdown links..."
set +e
LINK_OUTPUT=$("$PYTHON_BIN" scripts/ci/check_md_links.py 2>&1)
LINK_EXIT=$?
set -e
if [ $LINK_EXIT -eq 0 ]; then
    check_status "Internal Markdown links resolve" 0
else
    check_status "Internal Markdown links resolve" 1
    # No BROKEN lines means the script itself failed; show its traceback instead.
    { echo "$LINK_OUTPUT" | grep '^BROKEN' || echo "$LINK_OUTPUT" | tail -15; } | sed 's/^/     /'
fi

# Check 6.10: path literals in the wrong letter case (#1571). macOS resolves them
# case-insensitively, so the test passes here and fails on the Linux runner.
echo -e "\n${YELLOW}[6.10/9]${NC} Checking path literals against tracked file names (case)..."
# An array, so a file name with spaces stays one argument (bash 3.2 has no mapfile).
CASE_FILES=()
while IFS= read -r f; do
    if [ -f "$f" ]; then CASE_FILES+=("$f"); fi
done < <(echo "$STAGED_FILES" | grep -E '\.(py|sh|ya?ml)$' || true)
if [ "${#CASE_FILES[@]}" -eq 0 ]; then
    check_status "Path literals match tracked case" 0
else
    set +e
    CASE_OUTPUT=$("$PYTHON_BIN" scripts/ci/check_path_case.py "${CASE_FILES[@]}" 2>&1)
    CASE_EXIT=$?
    set -e
    check_status "Path literals match tracked case" "$CASE_EXIT"
    if [ "$CASE_EXIT" -ne 0 ]; then
        echo "$CASE_OUTPUT" | sed 's/^/     /'
    fi
fi

# Check 6.11: changelog fragment. The same script as changelog.yml, run against the
# index because the commit does not exist yet. It failed #1884 and #1885 in CI on a
# fragment without a "- " list item, which nothing here caught. Exit 2 means no
# origin/main to diff against: skipped, CI still runs it. A maintainer exemption by
# the skip-changelog label is only visible to CI, so a FAIL here can be one.
echo -e "\n${YELLOW}[6.11/9]${NC} Checking changelog fragment..."
set +e
CL_OUTPUT=$(PYTHON="$PYTHON_BIN" bash scripts/ci/check_changelog_entry.sh --staged origin/main 2>&1)
CL_EXIT=$?
set -e
if [ $CL_EXIT -eq 2 ]; then
    check_status "Changelog fragment" 3
    echo -e "${YELLOW}   Could not diff against origin/main - CI still checks it${NC}"
else
    check_status "Changelog fragment" "$CL_EXIT"
    if [ "$CL_EXIT" -ne 0 ]; then
        echo "$CL_OUTPUT" | sed 's/^/     /'
    fi
fi

# Check 6.12: settings documented in Markdown. Unknown variable names and defaults
# that differ from src/ both fail. Whole-tree and offline like check 6.9, because a
# changed default breaks documents the pull request does not touch.
echo -e "\n${YELLOW}[6.12/9]${NC} Checking documented settings against the code..."
set +e
SETTINGS_OUTPUT=$("$PYTHON_BIN" scripts/ci/check_doc_settings.py 2>&1)
SETTINGS_EXIT=$?
set -e
check_status "Documented settings match the code" "$SETTINGS_EXIT"
if [ "$SETTINGS_EXIT" -ne 0 ]; then
    { echo "$SETTINGS_OUTPUT" | grep '^WRONG' || echo "$SETTINGS_OUTPUT" | tail -15; } | sed 's/^/     /'
fi

# Check 6.13: line length of added Python lines. AGENTS.md asks for 88 characters;
# nothing enforced it, so review found it instead (#2448).
echo -e "\n${YELLOW}[6.13/9]${NC} Checking the length of added Python lines..."
set +e
LENGTH_OUTPUT=$("$PYTHON_BIN" scripts/ci/check_line_length.py 2>&1)
LENGTH_EXIT=$?
set -e
if [ $LENGTH_EXIT -eq 2 ]; then
    check_status "Added Python lines within 88 characters" 3
    echo -e "${YELLOW}   Could not diff against origin/main${NC}"
else
    check_status "Added Python lines within 88 characters" "$LENGTH_EXIT"
    if [ "$LENGTH_EXIT" -ne 0 ]; then
        { echo "$LENGTH_OUTPUT" | grep '^LONG' || echo "$LENGTH_OUTPUT" | tail -15; } | sed 's/^/     /'
    fi
fi

# Check 7: Docstring coverage
echo -e "\n${YELLOW}[7/9]${NC} Checking docstring coverage..."
MISSING_DOCSTRINGS=0
for file in $(echo "$STAGED_FILES" | grep '\.py$' | grep -v '^claude-hooks/' || true); do
    if [ -f "$file" ]; then
        # Simple heuristic: Check for functions without docstrings
        FUNC_COUNT=$(grep -c "^def \|^    def " "$file" 2>/dev/null || echo "0")
        DOCSTRING_COUNT=$(grep -c "\"\"\"" "$file" 2>/dev/null || echo "0")

        if [ "$FUNC_COUNT" -gt 0 ] && [ "$DOCSTRING_COUNT" -eq 0 ]; then
            echo -e "${YELLOW}   $file has functions but no docstrings${NC}"
            MISSING_DOCSTRINGS=$((MISSING_DOCSTRINGS + 1))
        fi
    fi
done

if [ $MISSING_DOCSTRINGS -eq 0 ]; then
    check_status "Docstring coverage" 0
else
    check_status "Docstring coverage" 1
    echo -e "${YELLOW}   Add docstrings to new functions (Args, Returns, Raises)${NC}"
fi

# Check 8: Final validation summary
echo -e "\n${YELLOW}[8/9]${NC} Final validation summary..."
check_status "All automated checks completed" 0

# Check 9: Code-quality-guard agent recommendation
echo -e "\n${YELLOW}[9/9]${NC} Code-quality-guard agent check..."
echo -e "${BLUE}   RECOMMENDATION: Run code-quality-guard agent for deep analysis${NC}"
echo -e "${BLUE}   Command: @agent code-quality-guard \"Analyze staged files\"${NC}"
echo -e "${YELLOW}   ⚠️  This PR template requires agent usage - mark checkbox when done${NC}"

# Summary
echo -e "\n${BLUE}╔═══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║                      Quality Gate Summary                      ║${NC}"
echo -e "${BLUE}╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""

if [ $FAILED_CHECKS -eq 0 ]; then
    PASSED_CHECKS=$((TOTAL_CHECKS - SKIPPED_CHECKS))
    echo -e "${GREEN}✅ ALL CHECKS PASSED${NC} ($PASSED_CHECKS/$TOTAL_CHECKS)"
    if [ $SKIPPED_CHECKS -gt 0 ]; then
        echo -e "${YELLOW}   $SKIPPED_CHECKS check(s) skipped — see SKIP above; those were not evaluated${NC}"
    fi
    echo ""
    echo -e "${GREEN}Safe to create PR!${NC}"
    echo ""
    echo -e "Next steps:"
    echo -e "  1. Run code-quality-guard agent for final review"
    echo -e "  2. Create PR: ${BLUE}gh pr create --title '<title>' --body '<body>'${NC}"
    echo ""
    exit 0
else
    echo -e "${RED}❌ FAILED${NC} ($FAILED_CHECKS/$TOTAL_CHECKS checks failed)"
    echo ""
    echo -e "${RED}DO NOT create PR yet!${NC}"
    echo ""
    echo -e "Fix the issues above, then re-run:"
    echo -e "  ${BLUE}bash scripts/pr/pre_pr_check.sh${NC}"
    echo ""

    if [ "$FIX_MODE" = false ]; then
        echo -e "Or try auto-fix mode:"
        echo -e "  ${BLUE}bash scripts/pr/pre_pr_check.sh --fix${NC}"
        echo ""
    fi

    exit 1
fi
