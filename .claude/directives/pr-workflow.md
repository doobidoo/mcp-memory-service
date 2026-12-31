# PR Workflow - Mandatory Quality Checks

> Issue and PR numbers in the incident notes below are from the project's GitHub era
> (before June 2026). They are kept because the lessons are still the point; do not try
> to look them up against current numbering.

## Before Creating a PR

**Mandatory**: run the quality checks BEFORE opening the PR. Every multi-iteration
review cycle in this project's history started with skipping this.

```bash
# Step 1: stage your changes — the check reads the index, not the working tree
git add .

# Step 2: run the pre-PR gate (mandatory)
bash scripts/pr/pre_pr_check.sh

# Step 3: only open the PR if it passes
```

Open the PR through the forge web UI or its REST API. `pre_pr_check.sh` prints a
ready-made `gh pr create` line at the end if the GitHub CLI is configured.

### Traps in pre_pr_check.sh that cost real time

- **It needs staged files.** Run it *staged* and *before* committing. With an empty index
  it stops with exit 2. The quality gate (check 2) and the path-case check (6.10) read
  only what is staged, so they miss work you already committed.
- **Check 5 wants `# inline import` as a trailing comment** on the import line. A block
  comment above it does not satisfy the check. Checks 5, 6 and 6.5 count only findings
  with a line added since `origin/main`, committed or staged. Old ones in a touched file
  do not block, but code you move or indent counts as added.
- A `PASS` summary can hide `SKIP`ped checks that were never evaluated (missing optional
  tooling). Read the per-check lines, not just the total.

### What pre_pr_check.sh covers

1. `quality_gate.sh --staged --with-pyscn` — Radon budget, security scan, PEP 8
2. Test suite
3. Inline imports — an added `import x` inside a function needs `# inline import`
4. Debug code — added `breakpoint()`, `pdb` imports, and `print()` or `pprint()` in `src/`
5. Log-injection check — values in added f-string `logger.*` calls must be
   wrapped with `_sanitize_log_value()`
6. Line length — Python lines added since `origin/main` stay within 88 characters

Blocking conditions of the quality gate: a function over the complexity budget, any
security finding, changed code without a changed test, or a health score below 50.

`WOULD HAVE BLOCKED` marks a finding of the breaking-change check, which runs in shadow
mode, so a finding does not fail the gate. Read it yourself before you open the PR: a real break
passes otherwise. Findings are kept per branch; see
[code-quality-workflow](../../docs/development/code-quality-workflow.md#standard-checks).

The Radon check runs before model selection. Security and breaking-change checks
use the local endpoint through `scripts/pr/lib/llm_prompt.py` (default
`http://127.0.0.1:11437/v1`). Configure it with `MCP_QUALITY_LLM_URL`,
`MCP_QUALITY_LLM_MODEL` and `MCP_QUALITY_LLM_API_KEY`. If the endpoint is
unavailable after Radon passes, the gate exits 3 and reports skipped model
checks. `MCP_QUALITY_LLM=gemini` uses the Gemini CLI instead.

### Manual fallback (if the script is unavailable)

```bash
bash scripts/pr/quality_gate.sh --staged --with-pyscn
.venv/bin/pytest tests/
```

## Merging Contributor PRs — Pre-Merge Checklist (mandatory)

Before approving and merging any contributor PR, verify all of the following:

1. **CI green** — every required check passes on the PR head, checked on the forge, not
   assumed from a local run.
2. **Automated review read.** A reviewer bot comments on PRs. Read its findings before
   approving, including non-blocking comments — they surface real bugs. Retrieve them
   from the forge API:
   ```
   GET /api/v1/repos/{owner}/{repo}/issues/{n}/comments
   GET /api/v1/repos/{owner}/{repo}/pulls/{n}/reviews
   ```
   Verify each claim against the actual diff before acting on it; review bots do report
   findings that do not hold.
3. **Own review complete** — diff read, security paths checked, findings addressed.
4. **No unresolved change requests.**

> **Why**: PR #1025 (2026-05-27) was approved and merged before the bot review was read.
> It had flagged a real bug (`_Path(env_override)` never calling `.expanduser()`), which
> then needed a follow-up commit. "CI green plus small diff" is not sufficient.

### Fork PRs wait for a CI approval

GitHub Actions runs CI for a fork PR, but the runs of a first-time contributor stay at
`action_required` until a maintainer approves them. #2424 (2026-12-26) had no CI result
for three days because of this. Every new push needs the approval again. Check the runs of
the head commit before you read missing checks as green.

### 2026-12-29: organisation forks refuse maintainer pushes

- GitHub reports `maintainer_can_modify: true` for a PR from a fork that an organisation
  owns, but the push fails with 403 "Permission denied" (#2422, #2423, #2424).
- Check first: `gh api repos/<owner>/<fork> --jq '.owner.type, .permissions.push'`.
- Fix: push a branch with the unchanged original commits and the fixes to `origin`, open a
  new PR and merge it with a merge commit, not a squash. GitHub then marks the original PR
  as merged and the authorship stays.
- Verified: #2503, #2504 and #2505 closed #2423, #2422 and #2424 this way.

## Community PR Review Policy (mandatory)

A submitted PR is a commitment to a complete, reviewable piece of work. Incomplete PRs
slow the project and have caused real incidents (v10.59.0 merged a partial OAuth fix
that needed two follow-up patch releases).

| Situation | Action |
|-----------|--------|
| PR description is empty or placeholder | Request changes — ask the author to fill in Description and Motivation before any review |
| PR is in Draft status | Do not review or merge. Ask them to mark it ready when complete. |
| PR has TODOs, "coming in a follow-up", or half-wired code | Request changes — no dead code, no deferred wiring |
| We decide to implement it ourselves | Trace the **full call path end-to-end**, not just the diff. Every validation layer must be covered. |

### When to redirect to an Issue

If the author cannot complete the implementation, ask them to open an Issue instead:

> "This looks like it needs more work before it's ready to merge. Would you mind opening
> an Issue describing the problem and your proposed approach? That way the community can
> help shape the solution."

### Why this exists

- **v10.59.0 incident**: PR #942 (cursor/vscode OAuth schemes) was merged with an empty
  description. The `ALLOWED_SCHEMES` whitelist change was correct, but
  `AuthorizationRequest` and `TokenRequest` still used Pydantic `HttpUrl`, silently
  rejecting `cursor://` before the whitelist was ever reached. Two follow-up patch
  releases (v10.59.1, v10.59.2) were needed to actually deliver working Cursor OAuth.
- Root cause: "CI green and it looks small" is not sufficient. Full call-path analysis is.

## Merging Multiple PRs That Touch the Same Files

When batch-merging several PRs, conflicts arise if they modify the same file.

1. **Order first**: identify which PRs share files, merge the base or largest change
   first, dependents after.
2. **Verify each merge before proceeding.** Do not trust the PR's reported state —
   confirm the commit actually landed on `main`:
   ```bash
   git fetch origin main
   git merge-base --is-ancestor <pr-head-sha> FETCH_HEAD && echo landed
   ```
3. **A PR whose base is not `main` can report "merged" while nothing reaches `main`.**
   Check `base.ref` before believing a merged status.
4. **Stacked PRs look like conflicts.** The forge shows both as mergeable against `main`;
   use the ancestor check above rather than the UI's verdict, and re-list open PRs before
   filing anything as a duplicate.
5. **If a PR conflicts after earlier merges**: fetch the head, rebase onto current main,
   push to a new branch, open a substitute PR, merge that, then close the original with
   an explanatory comment.

**Incident (v10.25.0)**: PRs #557, #558, #560 all touched `sqlite_vec.py`. #557 was
reported merged but stayed open; #558 and #562 merged next, so #557 conflicted. Required
a manual rebase and two substitute PRs (#562, #563).

**Incident**: a merge conflict prediction was run against a nearby branch instead of the
current tip, and reported "no conflict" for a change that did conflict. Predict conflicts
against what will actually land — every release commit rewrites the same lines in
`CLAUDE.md`.

### Why This Matters

- **PR #280 lesson**: 7 review iterations, 20 issues found across 7 cycles
- **Root cause**: quality checks not run before PR creation
- **Prevention**: the mandatory pre-PR gate catches these early
- **Time saved**: roughly 30-60 min per PR against multi-day review cycles

### PR Checklist

- [ ] Pre-PR gate passed (Radon budget, no security findings, health ≥50)
- [ ] Tests pass locally, with the command output to show for it
- [ ] `Memory` fields accessed by attribute, never via `metadata.get(...)`
- [ ] User-provided values in `logger.*` wrapped with `_sanitize_log_value()`
- [ ] Removed a feature, port, or command? References in `docs/` and `README.md` cleaned
      up in the same change
- [ ] Dashboard change? Verified in a browser, with a note or screenshot of what was
      exercised
- [ ] Diff self-reviewed

## What the Reference and Dashboard Checks Cover

- **Dashboard (`web/static/`)**: the JS is covered only where someone wrote a node test for
  it (`tests/web/*.cjs`, run through their pytest wrappers) plus static guards for text,
  style and CSP. Layout and behaviour in a real browser are not, so attach manual testing
  evidence or screenshots to the PR.
- **Dead references**: `scripts/ci/check_dead_refs.sh` catches new dead refs as check 6.8 of
  `pre_pr_check.sh` and as a step in the `shell-tests` job of `ci.yml`. It scans only
  `docs/` and `README.md`, so `CONTRIBUTING.md` and `SECURITY.md` are outside its reach.
  Widening the scan targets is still open.
- **Links**: `scripts/ci/check_md_links.py` checks that every relative and own-repo
  `blob/main` link in every tracked `.md` file, the archive included, still resolves
  (check 6.9 of `pre_pr_check.sh`, and `links.yml` on every PR, docs-only ones included). External links
  are checked only weekly by the same workflow; there, only 404, 410 and connection
  failures count, and archived documents and the frozen Codeberg archive are skipped.
- **Added Python code**: `scripts/ci/check_added_python.py` runs checks 5, 6 and 6.5 of
  `pre_pr_check.sh` (not in CI). It does not report `from x import y` inside a function,
  which this code uses to defer imports. `tests/ci/test_check_added_python.py` holds good
  and bad examples for every rule: add both before you add or change one.
- **Line length**: `scripts/ci/check_line_length.py` reports added Python lines over 88
  characters (check 6.13 of `pre_pr_check.sh`, not in CI). Older long lines, moved ones
  and lines ending in `# noqa: E501` do not count.
- **Settings**: `scripts/ci/check_doc_settings.py` fails when a document names an
  `MCP_*` or `CLOUDFLARE_*` variable that no code reads, or states a default that
  differs from `src/` (check 6.12 of `pre_pr_check.sh`, and `links.yml` on every PR).
  It does not see defaults the code computes, defaults written as free text without
  backticks, or anything a document claims about behaviour. Names mentioned on purpose
  go into `ALLOWED_UNKNOWN` with a reason.
