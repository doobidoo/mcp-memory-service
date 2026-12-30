# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this MCP Memory Service repository. It holds the rules most tasks need. Detail lives in `.claude/directives/`: read the linked file when the task touches its topic, do not fill gaps from prior knowledge.

> **Personal Customizations**: You can create `CLAUDE.local.md` (gitignored) for personal notes, custom workflows, or environment-specific instructions. This file contains shared project conventions.

> **Information Lookup**: Files first, memory second, user last. See [`.claude/directives/memory-first.md`](.claude/directives/memory-first.md) for strategy. Comprehensive project context is stored in the MCP Memory Server with tag `claude-code-reference`.

## Non-Negotiables (hard rules)

Quick reference; each rule is expanded in the sections below. Violations cause real incidents.

1. **Development happens on GitHub.** `origin` is `github.com:doobidoo/mcp-memory-service`; CI is GitHub Actions (`.github/workflows/`); issues, PRs, releases and the tag push that starts a release all live there, and `gh` is the CLI for all of it. GitLab is a push mirror that receives fast-forwards of `main` and **never tags** (see "Source Control & Hosting").
2. **Never manually bump versions.** Follow the documented release workflow for every version bump and release.
3. **Run `bash scripts/pr/pre_pr_check.sh` before every PR.** It is the mandatory pre-PR gate and must pass.
4. **Use the project venv.** Run `.venv/bin/python` and `.venv/bin/pytest` (Python 3.12) — the system interpreters are not the project environment.
5. **Store context in the MCP Memory Server first, tagged `mcp-memory-service`.** Claude Code's file-based memory (`~/.claude/projects/<project>/memory/`) may run alongside it as a local cache — it is a supplement, not a substitute, and it lives outside the repo. Never commit memory files into the working tree.
6. **Access `Memory` fields by attribute** (`memory.tags`), never via `memory.metadata.get('tags')`. This has caused 3 production bugs.
7. **Sanitize user-provided values in logs** with `_sanitize_log_value()` (from `mcp_memory_service.compat`).
8. **MCP server configs go in `.mcp.json`**, not `settings.json`.
9. **Update `site/index.html` version strings on every MINOR/MAJOR release** (a CI gate enforces this).
10. **Never click "Always allow" on heredoc commands** — it corrupts `.claude/settings.local.json`.
11. **Before any SSH/network task, verify `hostname` and connection direction** (source → target).
12. **Report outcomes faithfully.** "Tests pass" means you ran them and saw them pass; if a step was skipped or failed, say so with the output.
13. **Write in the maintainer's or contributor's own voice.** Commit messages, PR descriptions, CHANGELOG entries, issue/PR comments, and release notes read as authored by the maintainer or contributor.
14. **CONTRIBUTING.md binds maintainers and agents too.** Before starting work on issue #N, check for existing work three ways: `gh issue view N --json comments,assignees,closedByPullRequestsReferences` (claims, assignee, linked PRs), `gh pr list --search "N" --state all`, and a `gh pr list --search "<topic keywords>" --state open`, since a PR can cover an issue without naming its number. If someone else claimed it or an open PR covers it, stop and report that. Otherwise claim it the way CONTRIBUTING.md asks: comment on the issue, and also run `gh issue edit N --add-assignee @me` so other sessions can see the claim. Henry asking for the work is the maintainer confirmation. An agent never claims an issue it was not asked to take. Reply in every review thread, including Greptile's, and verify the reply before resolving it.

## Answering vs Acting

- A question is a question, not a work order. Answer first; only act when asked.
- Don't ask what you can determine yourself — read the code, run the command, check the API, then report.
- Never omit or soften factual personal/professional details in CV/portfolio work unless explicitly told to; include everything verifiable.

## Verification Standards

- Never treat an HTTP 200 as proof of deployment. Verify by fetching the specific artifact/content and diffing against expected output (Cloudflare falls back to index.html on 404).
- Before filing an issue or PR, search existing open/closed issues for duplicates and read-back the created item to confirm content.
- After posting a comment, release note, or wiki edit, re-fetch it and quote the live text as evidence.

## Memory Discipline

At the end of any session that produces a decision, root cause, or reusable lesson, persist it to MCP Memory without being asked. MEMORY.md stays pointer-only — store the content in the memory service and reference it by sub-doc pointer.

## Shell & Git Safety

- Always run git operations with an explicit `-C <path>` or confirm `pwd` first; never assume the current tree is the intended worktree.
- Quote all shell variables and prefer `bash -c` over zsh for loops; word-splitting has produced false PASS results in verification loops.

## Critical Directives

**IMPORTANT**: Before working with this project, read:
- **`.claude/directives/memory-tagging.md`** - MANDATORY: Always tag memories with `mcp-memory-service` as first tag
- **`.claude/directives/README.md`** - Additional topic-specific directives

## Operational Rules

### Source Control & Hosting

Full detail (workflow list, rulesets, PyPI auth, mirror recipe, Codeberg numbering): [`.claude/directives/forge-topology.md`](.claude/directives/forge-topology.md). The rules that bite:

- **Only GitHub-owned actions, SHA-pinned.** A third-party `uses:` fails at run time, not at review.
- **A push may update at most two refs.** Batch tag pushes in pairs.
- **`ResolveThreads` has no bypass.** An open review thread blocks merge by every route, `--admin` included. Do not add a bypass.
- **One publisher.** `release.yml` alone publishes to PyPI, Docker Hub and the MCP Registry; disarm it before wiring any second publisher.
- **GitLab mirror: fast-forwards of `main` only, never tags.** Prove the fast-forward first (recipe in the directive); never force.
- **Codeberg is frozen: no pushes, no mirroring.** Issue/PR numbers below #341 are Codeberg numbers; cite them as "Codeberg #N" ([`docs/codeberg-issue-map.md`](docs/codeberg-issue-map.md)).

### Release Workflow Checklist

Steps and rationale: [`.claude/directives/version-management.md`](.claude/directives/version-management.md). In short: CI green on the target branch; `site/index.html` version strings on every MINOR/MAJOR; `claude-hooks/.claude-plugin/plugin.json` bump if `claude-hooks/` changed; `bash scripts/release/verify_artifacts.sh X.Y.Z` exits 0 before the release object; clean up merged branches. CI gates enforce the first three.

## Essential Commands

### Python Environment

This repo uses a project virtualenv at `.venv` (Python 3.12). The system `python`/`pytest` are **not** the project interpreter. Always use the venv binaries:

```bash
.venv/bin/python -m mcp_memory_service.server   # run a module
.venv/bin/pytest                                # run the test suite
.venv/bin/python -m pip install -e .            # editable install
```

- A bare `FAIL - Test suite` at step `[3/9]` of `pre_pr_check.sh` with no test names under it means the venv lacks the dev tooling, not that the change is broken. Repair command: [`development-setup`](.claude/directives/development-setup.md).
- `git commit` needs no `PATH` prefix: the pre-commit hook picks `.venv/bin/python` itself. Do not reintroduce `PATH=".venv/bin:$PATH" git commit`: lean-ctx blocks inline `PATH` overrides. If the hook reports "Package not installed", see Troubleshooting.

### Development Server

Manage the server with `memory launch|stop|restart|info|logs` (see `memory --help`). The older entry points (`python -m mcp_memory_service.server`, `scripts/server/run_http_server.py`, `scripts/update_and_restart.sh`) still work but may be deprecated; the two scripts are not the path for new deployments.

### Testing

Pytest markers are declared in `pytest.ini`.

**Full command reference:** [scripts/README.md](scripts/README.md). Validation and diagnostics live in `scripts/validation/`; the HTTP health endpoint is `/api/health` on the configured port (default 8000).

## Code Architecture

Package layout: `ls src/mcp_memory_service/`. Non-obvious entry points:

- MCP tools are declared in `tools/registry.py`, dispatched through `tools/routing.py` and implemented in `server/handlers/*.py`; `server_impl.py` holds the `MemoryServer` class. How the pieces fit: [`extending`](.claude/directives/extending.md).
- `compat.py` - compatibility shims and `_sanitize_log_value()`.
- `consolidation/` - dream-inspired memory maintenance, not a data-consolidation layer.

Global singleton caching in `server/cache_manager.py` prevents redundant storage
initialization across MCP tool calls. Do not instantiate storage per call.

### Web layer (`web/`)

- `api/mcp.py` is a thin MCP-over-HTTP shim over the shared `MemoryServer`. Do not define tools twice.
- `local_only_tools()` in `server_impl.py` keeps tools that read caller-supplied filesystem paths off the remote transport. This is the confused-deputy guard, not an optimization.

## Test Architecture

### Test safety (critical, PR #438)

On Feb 8, 2026 a test cleanup deleted 8,663 production memories. Recovery ran off an
emergency backup. Three guards now stand between the suite and a production database,
all in `conftest.py`:

1. An isolated temp directory with prefix `mcp-test-` is created at module import time.
2. `pytest_sessionstart` aborts the run if a production path is detected.
3. `pytest_sessionfinish` validates temp location, absence of production indicators,
   and presence of test markers before deleting anything.

Tests force `MCP_MEMORY_STORAGE_BACKEND=sqlite_vec` unless
`MCP_TEST_ALLOW_CLOUD_BACKEND=true`. Do not weaken any of this to make a test pass.

### Test data tag

`test_store` auto-tags everything with `TEST_MEMORY_TAG = "__test__"`, which is reserved
for automatic cleanup. Never use that tag for real data.

## Configuration

Every setting with its default: [configuration guide](docs/mastery/configuration-guide.md). Document a default there and link to it from elsewhere; `scripts/ci/check_doc_settings.py` checks it. Template: `.env.example`. Precedence: environment variables, then `.env` (source checkout or `~/.mcp-memory/`, never the working directory), then global Claude config, then defaults. After changing `.env`, run `memory restart`.

Settings that cause real incidents when wrong (values and reasons: [`storage-backends`](.claude/directives/storage-backends.md)):

- `MCP_MEMORY_SQLITE_PRAGMAS`: WAL is the default, never override `journal_mode` with anything else. When the HTTP and MCP servers share a database, set `busy_timeout=15000` to avoid "database is locked".
- Hybrid mode: `memory server` ignores `MCP_HYBRID_SYNC_OWNER`. With `hybrid` it needs the Cloudflare credentials and exits without them; with `sqlite_vec` on the same database its writes stay local until the HTTP server is told to push them.
- `MCP_INIT_TIMEOUT` needs raising on slow Windows machines.
- External embedding APIs work only on the `sqlite_vec` backend. Changing the embedding dimensions means re-embedding every memory.

Claude Desktop wiring: see README.

## Development Guidelines

Where the rules below are silent, PEP 20 (`python -c "import this"`) breaks the
tie; the lines this project already applies as rules are listed in
[CONTRIBUTING.md](CONTRIBUTING.md#design-principles-the-zen-of-python).

### Quality gates

Cyclomatic complexity stays at 8 or lower per function (Radon, in pre-commit, PR gate and CI). The check blocks new violations and any increase of an inherited score; there is no "warning" tier. A health score below 50 blocks a release. Layers and thresholds: [`code-quality-workflow`](.claude/directives/code-quality-workflow.md).

### Log injection guard

Rule 7 in practice: `_sanitize_log_value()` prevents log forging and ANSI injection (CodeQL GHSA-84hp-mqvj-3p8h). Check 6.5 of `pre_pr_check.sh` flags unwrapped f-string logger calls. Never use `logger.exception()` or `exc_info=True`: they write the traceback unescaped. Pass `_sanitize_log_value(traceback.format_exc())` as an argument instead. For paths, validate with `Path(user_input).resolve()` and verify the result is under the expected base directory.

### Memory field access (cause of three production bugs)

Rule 6 in practice: `tags`, `memory_type`, `content_hash` and `created_at` are top-level attributes of the `Memory` dataclass; `metadata` holds custom key-value pairs only. `memory.metadata.get('tags', [])` silently returns `[]` and `memory['tags']` raises (PRs #466, #467, #469). Flag any `metadata.get('tags')` or `metadata.get('memory_type')` in review.

### External data parsers

Download and inspect a real sample before writing a parser or its tests. API docs and
project pages misdescribe structures often enough to matter, for example LoCoMo
observations are nested dicts rather than newline-separated strings.

### Directives to read before working

- [`development-setup`](.claude/directives/development-setup.md) - editable install
- [`pr-workflow`](.claude/directives/pr-workflow.md) - pre-PR checks
- [`refactoring-checklist`](.claude/directives/refactoring-checklist.md) - refactoring safety
- [`version-management`](.claude/directives/version-management.md) - release workflow (how)
- [`release-cadence`](.claude/directives/release-cadence.md) - release batching (when)
- [`extending`](.claude/directives/extending.md) - new MCP tool, storage backend, document loader
- [`troubleshooting`](.claude/directives/troubleshooting.md) - symptom-to-fix table
- [`forge-topology`](.claude/directives/forge-topology.md) - forge, rulesets, mirrors
- [`storage-backends`](.claude/directives/storage-backends.md) - backend details
- [`hooks-configuration`](.claude/directives/hooks-configuration.md) - hooks
- [`quality-system-details`](.claude/directives/quality-system-details.md) - quality tiers
- [`consolidation-details`](.claude/directives/consolidation-details.md) - consolidation, retention
- [`code-quality-workflow`](.claude/directives/code-quality-workflow.md) - code quality

### Gotchas when changing things

What the CI checks behind these cover and miss: [`pr-workflow`](.claude/directives/pr-workflow.md).

- Dashboard (`web/static/`): verify in a real browser and attach evidence to the PR. The node tests do not cover layout or behaviour.
- Removing a feature, port or command: run `grep -r "<term>" docs/ README.md CONTRIBUTING.md SECURITY.md` and clean up references in the same PR.
- Moving, renaming or deleting a file: every relative link in every tracked `.md` file must still resolve (`scripts/ci/check_md_links.py`).

### Extension points

Before adding an MCP tool, a storage backend or a document loader, or renaming a tool (a breaking change), read [`extending`](.claude/directives/extending.md). It covers the `readOnlyHint` OAuth-scope trap.

## Definition of Done

Work is not "done" until the relevant checks below have been run and pass. Report results plainly — paste the command output; if a check was skipped or failed, say so rather than claiming success.

**Every code change:**
- [ ] Relevant tests pass: `.venv/bin/pytest tests/<area>` (or `.venv/bin/pytest -k <pattern>`); run the full suite before a release.
- [ ] `bash scripts/pr/pre_pr_check.sh` passes (Non-Negotiable 3).
- [ ] Non-Negotiables 6 and 7 hold for new code, and it stays within the complexity budget (A-B grade, complexity ≤8).
- [ ] If a feature/port/command was removed: references cleaned up in the same change (see Gotchas).

**Dashboard changes:** verified in a browser (see Gotchas).

**Before a release / version bump:** the Release Workflow Checklist above.

**After finishing a task:** save key learnings/decisions to the MCP Memory Server, tagged `mcp-memory-service` first (per Memory Discipline).

## Troubleshooting

Symptom-to-fix table (database locks, Cloudflare 401/403, MCP init timeouts, the venv
pre-commit trap) plus the heredoc permission-corruption warning:
[`.claude/directives/troubleshooting.md`](.claude/directives/troubleshooting.md).

## Documentation

The wiki is the comprehensive reference: https://github.com/doobidoo/mcp-memory-service/wiki. Which document to update when: [`version-management`](.claude/directives/version-management.md). Never put version strings or content in `docs/index.html`; `site/index.html` is canonical.

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool. When in doubt, invoke the skill.

Key routing rules:
- Pull request work at any stage → read and follow the repository [PR lifecycle skill](.agents/skills/pr-lifecycle/SKILL.md).
- Codebase / architecture question → invoke /graphify (see the graphify section below)
- Contributor issue, PR comment, feature proposal, off-platform message → invoke /contributor-triage
- Reviewing an incoming PR diff → invoke /pr-review
- Merge round over open PRs ("merge what is cheap to merge") → invoke /merge-sweep
- Release or version bump → invoke /release, never bump by hand
- Server won't start, MCP tools hang, sync or backend trouble → invoke /memory-service-doctor
- Evaluating an external repo, tool, or MCP server for adoption → invoke /repo-adoption-eval
- Drafting prose (posts, comments, emails, release notes) → invoke /human-writing; for LinkedIn specifically, /linkedin-draft
- Bugs and unexpected behavior → invoke superpowers:systematic-debugging before proposing a fix
- New feature or behavior change → invoke superpowers:brainstorming before writing code

Skills named here must exist and be enabled. If a route does not resolve, check
`~/.claude/skills` and the `skillOverrides` block in `~/.claude/settings.json` before
assuming the skill is missing.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).