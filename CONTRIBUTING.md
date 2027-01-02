# Contributing to MCP Memory Service

Thank you for your interest in contributing to MCP Memory Service! 🎉

This project provides semantic memory and persistent storage for AI assistants through the Model Context Protocol. We welcome contributions of all kinds - from bug fixes and features to documentation and testing.

## Where development happens

All development happens on **GitHub**: https://github.com/doobidoo/mcp-memory-service

That is where issues, pull requests, CI, and releases live. Open your issue or PR there.

From June to September 2026 the project was hosted on Codeberg. That repository at
https://codeberg.org/doobidoo/mcp-memory-service stays readable so older links, issue
numbers, and pull request references still resolve, but it is an archive: it receives
no further pushes and runs no CI.

Vulnerabilities are the one thing that does not belong in a public issue - see
[Handling a security vulnerability](#handling-a-security-vulnerability).

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Ways to Contribute](#ways-to-contribute)
- [Getting Started](#getting-started)
- [Development Process](#development-process)
- [Coding Standards](#coding-standards)
- [Testing Requirements](#testing-requirements)
- [Documentation](#documentation)
- [Submitting Changes](#submitting-changes)
- [Security-Sensitive Changes](#security-sensitive-changes)
- [Autonomous Agents & AI-Generated PRs](#autonomous-agents--ai-generated-prs)
- [Reporting Issues](#reporting-issues)
- [Community & Support](#community--support)
- [Recognition](#recognition)

## Code of Conduct

We are committed to providing a welcoming and inclusive environment for all contributors. Please:

- Be respectful and considerate in all interactions
- Welcome newcomers and help them get started
- Focus on constructive criticism and collaborative problem-solving
- Respect differing viewpoints and experiences
- Avoid harassment, discrimination, or inappropriate behavior

## Ways to Contribute

### 🐛 Bug Reports
Help us identify and fix issues by reporting bugs with detailed information.

### ✨ Feature Requests
Suggest new features or improvements to existing functionality.

### 📝 Documentation
Improve README, Wiki pages, code comments, or API documentation.

### 🧪 Testing
Write tests, improve test coverage, or help with manual testing.

### 💻 Code Contributions
Fix bugs, implement features, or improve performance.

### 🌍 Translations
Help make the project accessible to more users (future goal).

### 💬 Community Support
Answer questions in Issues or help other users.

## Getting Started

### Prerequisites

- Python 3.11 or higher
- Git
- Platform-specific requirements:
  - **macOS**: Homebrew Python recommended for SQLite extension support
  - **Windows**: Visual Studio Build Tools for some dependencies
  - **Linux**: Build essentials package

### Setting Up Your Development Environment

1. **Fork the repository** on GitHub

2. **Clone your fork**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/mcp-memory-service.git
   cd mcp-memory-service
   ```

3. **Install dependencies**:
   ```bash
   python install.py
   ```
   This will automatically detect your platform and install appropriate dependencies.

4. **Verify your development installation**:
   ```bash
   python scripts/validation/check_dev_setup.py
   ```
   This checks that the package is installed in editable mode and that its version
   matches the source checkout.

5. **Run the service**:
   ```bash
   # HTTP server (background, dashboard + REST API, recommended)
   memory launch

   # OR MCP stdio server (for Claude Desktop integration)
   memory server
   ```

6. **Test with MCP Inspector** (optional, stdio child process):
   ```bash
   npx @modelcontextprotocol/inspector memory server
   ```

### Alternative: Docker Setup

For a containerized environment:
```bash
docker-compose up -d  # For MCP mode
echo "MCP_API_KEY=$(openssl rand -hex 32)" > .env  # HTTP API mode refuses to start without a key
docker-compose -f docker-compose.http.yml up -d  # For HTTP API mode
```

## Development Process

### Before You Start: Claim the Issue

Check for existing work before you write any code. It is your job to make sure you are
not duplicating someone else's effort:

- Search open **and** closed issues and PRs for the same problem. A fix may already be
  in review, merged, or rejected with a reason.
- If you want to work on an existing issue, leave a comment on it saying you are taking
  it on, and wait for confirmation before you start (see the automatic option below).
  Issues that already
  have someone working on them, per a comment or an open PR, are taken.
- If there is no issue yet for a non-trivial change, open one first so the approach
  can be agreed before you invest time in it. To request the work yourself, check
  **Contribution** when you submit the form. Wait for assignment and confirmation
  before starting. Offering to test a feature is separate from offering to build it.
- If you stop working on an issue you claimed, say so on the issue so someone else can
  pick it up.

A PR for an issue someone else has already claimed, or one that duplicates an open
PR, will usually be closed.

#### How unclaimed PRs and stale claims are decided

Maintainers decide these cases by the table below, based on the state of the issue
when the PR is reviewed. The same situation gets the same answer, whoever is involved.

| Situation at review time | Decision |
|---|---|
| The issue is assigned to someone else, or someone else claimed it earlier | The unclaimed PR is closed |
| The issue is free: no assignee, no earlier claim, no other open PR | The PR author is assigned, gets a pointer to this section, and the PR is reviewed normally |
| The issue is free and several unclaimed PRs exist | The earliest PR that passes review gets the issue; the others are closed |
| The author was warned on an earlier unclaimed PR that the next one would be closed | The unclaimed PR is closed without review, whatever the state of the issue. The author may claim the issue and open a new PR |
| The author had a PR closed under the row above and opens another unclaimed PR | The PR is closed and the account is blocked from the repository |
| A claim is 3 days old with no PR, no draft and no update on the issue | A maintainer asks once on the issue |
| No answer 2 days after that question | The claim expires, the assignment is removed, and the issue is free again |
| A PR changes more than docs or tests without an issue | Small and clearly scoped: `skip-issue`. Otherwise it waits until an issue is opened and agreed |

A warning is given in writing on the PR, links to this section, and comes on the
second unclaimed PR at the earliest; the first one only gets the pointer. A block
therefore comes on the fourth unclaimed PR at the earliest, after a pointer, a warning
and a close that names this table. If GitHub cannot assign you, a maintainer
may ask you to comment on the issue first.

A claim is a commitment to start, not a reservation. If you need more time, say so
on the issue; an update resets the clock.

#### Automatic claims for prepared issues

An issue labelled `auto-assign` has already had its scope approved by a maintainer.
That can be a good first issue, a bug with `help wanted`, or anything else with a
settled scope. Comment `/claim` on a line of its own to request
assignment to yourself. Wait for the assignment and the confirmation comment
before starting. That automatic confirmation counts as maintainer approval for
the scope described in the issue; it does not approve a broader change or a merge.

Checking **Contribution** on a new report puts your request in `claim-pending`.
When a maintainer adds `auto-assign`, the workflow checks requests already on
the issue, including earlier `/claim` comments. You do not need to repeat your
request. Competing requests awaiting approval and claims from edited issue
forms need manual review. To volunteer after submitting a report, add a comment.

On prepared issues, the earliest eligible claim wins unless competing requests
are pending. Existing assignments stand. Later `/claim` commands receive a reply
that the issue is taken. Your `/claim` can confirm your
own earlier prose claim if no other contributor claimed it in between. An earlier
prose claim by someone else, an edited claim, a withdrawal, an earlier removed
assignment or an open PR requires manual confirmation instead. Do not edit an old
comment to claim an issue. The
command is ignored inside quotes and code examples; `/claim @someone` cannot
assign another person. Collaborators can use the same command.

If you claim such an issue in ordinary prose, a bot replies once and names the
command; the prose alone does not assign you. For all other issues, wait for a
maintainer to assign you. If you stop working on an issue,
leave a comment; a maintainer will handle reassignment.

Maintainers should add `auto-assign` only after settling the scope and acceptance
criteria. Adding the label can immediately assign a waiting contributor, post
confirmation and clear `claim-pending`. Remove it to disable automatic claims.
In Discord, link the GitHub issue and tell contributors to comment `/claim`
there. Do not enable automatic claims on tasks that still need a design
discussion. Automated-agent disclosure requirements below still apply.

CI checks the maintainer's confirmation. The author must be a current assignee of
every issue a pull request closes (`Fixes #N`); a comment alone does not count.
Otherwise, the `Claim Check` workflow labels the PR `unclaimed` and links back
here. Comment on the issue and wait for confirmation before starting; once you
are assigned manually or through the automatic flow above, the check runs again
and passes. Removing an
assignment also refreshes the check against the current assignees.

If a pull request links no issue, the check adds the `no-issue` label and
comments once, but still passes. This applies to hooks, installers, scripts,
configuration and workflows as well as `src/`. Changes limited to documentation
and tests are exempt from this notice.

Link an open issue from this repository in the pull request description.
Use `Fixes #N` when the PR closes the issue or `Refs #N` for a partial fix. A closed
issue, another pull request or an issue number in the title alone does not link
anything. A maintainer can mark a small
or otherwise approved contribution `skip-issue`: this bypasses both checks and
clears stale `unclaimed` and `no-issue` labels. Removing the exception restores
the normal checks. Owners, members, collaborators and bots remain exempt. The
claim check stays informational, not a required merge check.

### 1. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/issue-description
```

Use descriptive branch names:
- `feature/` for new features
- `fix/` for bug fixes
- `docs/` for documentation
- `test/` for test improvements
- `refactor/` for code refactoring

### 2. Make Your Changes

- Write clean, readable code
- Follow the coding standards (see below)
- Add/update tests as needed
- Update documentation if applicable
- Keep commits focused and atomic
- Add a changelog fragment if you changed anything under `src/`

#### Changelog fragments

A change under `src/` needs a one-line entry in a file of its own:

```
changelog.d/<number>.<category>.md
```

`<number>` is your PR or issue number, `<category>` is `added`, `fixed`, `removed` or
`internal` — pick the exact word from the list, common abbreviations such as `fix`
or `feat` are rejected by CI. As a rule of thumb: bugs → `fixed`, new behaviour →
`added`, deletions → `removed`, everything without user-visible effect (CI,
tooling, docs, dependency bumps, performance/refactor) → `internal`. The file holds
a single markdown list item describing the change — the symptom and what it does
now, not the patch. `changelog.d/README.md` has the format and an example, and the
`Changelog fragment for src/ changes` CI job checks it.

It is a separate file per pull request on purpose: entries used to go straight into
`CHANGELOG.md`, where every open branch edited the same lines and conflicted. Yours will
never conflict with anyone else's. They are merged into `CHANGELOG.md` at release time.

### 3. Test Your Changes

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_server.py

# Run with coverage
pytest --cov=mcp_memory_service tests/
```

### 4. Commit Your Changes

Use semantic commit messages:
```bash
git commit -m "feat: add memory export functionality"
git commit -m "fix: resolve timezone handling in memory search"
git commit -m "docs: update installation guide for Windows"
git commit -m "test: add coverage for storage backends"
```

Format: `<type>: <description>`

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions or changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `chore`: Maintenance tasks

### 5. Push to Your Fork

```bash
git push origin your-branch-name
```

### 6. Create a Pull Request

Open a PR from your fork to the main repository with:
- Clear title describing the change
- Description of what and why
- Reference to any related issues
- Screenshots/examples if applicable

## Coding Standards

### Python Style Guide

- Follow PEP 8 with these modifications:
  - Line length: 88 characters (Black formatter default)
  - Use double quotes for strings
- Use type hints for all function signatures (test functions, fixtures and test helpers are exempt)
- Write descriptive variable and function names
- Add docstrings to all public functions/classes (Google style)

#### Cyclomatic complexity

Keep each new Python function or method at **8 or below** as measured by
Radon. If a function already exceeds 8, you can change it as long as its
score does not increase. For example, 10 to 9 passes and 10 to 11 fails.
An unchanged function never blocks a change elsewhere in its file.

With the development dependencies installed, check staged changes or inspect
individual scores with:

```bash
.venv/bin/python scripts/pr/lib/check_complexity.py --staged
.venv/bin/python -m radon cc -s path/to/file.py
```

The pre-commit hook and PR gate check the index against HEAD. CI checks the
whole PR against its base. All three use the same script without a model.

### Design Principles: The Zen of Python

The style guide says how code should look. Where it is silent,
[PEP 20](https://peps.python.org/pep-0020/) breaks the tie
(`python -c "import this"`). It is not an extra gate: CI does not check it,
reviewers cite it. Several rules in this project are one of its lines applied:

- **Errors should never pass silently.** `memory.metadata.get('tags', [])`
  returns `[]` instead of failing, and that reached production three times.
  Read `Memory` fields by attribute (`memory.tags`). See also
  [Error Handling](#error-handling).
- **Explicit is better than implicit.** Type hints on every function signature,
  and specific exception types.
- **Simple is better than complex. Flat is better than nested.** See the
  [cyclomatic complexity budget](#cyclomatic-complexity).
- **In the face of ambiguity, refuse the temptation to guess.** Download and
  inspect a real sample before writing a parser for external data.

### Code Organization

```python
# Import order
import standard_library
import third_party_libraries
from mcp_memory_service import local_modules

# Type hints
from typing import Optional, List, Dict, Any

# Async functions
async def process_memory(content: str) -> Dict[str, Any]:
    """Process and store memory content.

    Args:
        content: The memory content to process

    Returns:
        Dictionary containing memory metadata
    """
    # Implementation
```

### Error Handling

- Use specific exception types
- Provide helpful error messages
- Log errors appropriately
- Never silently fail

```python
try:
    result = await storage.store(memory)
except StorageError as e:
    logger.error(f"Failed to store memory: {e}")
    raise MemoryServiceError(f"Storage operation failed: {e}") from e
```

## Testing Requirements

### Writing Tests

- Place tests in `tests/` directory (it mirrors `src/`), name the file `test_*.py`
- A change under `src/` comes with a test that is **red without the change**. CI
  checks this (`tests-prove-fix` runs your added or changed tests against the base
  branch's `src/` and fails if they pass there). Run both sides yourself and paste
  them into the PR:
  ```bash
  git stash -- src/ && .venv/bin/pytest tests/<your file> -q; git stash pop   # must fail
  .venv/bin/pytest tests/<your file> -q                                        # must pass
  ```
  The check installs `pymilvus` and Milvus Lite when a changed test imports
  `pymilvus`, but no other optional extra. A test that skips itself without one
  (`pytest.importorskip("sentence_transformers")`, for example) gets a failure
  naming the missing module; paste your local runs and a maintainer sets
  `skip-prove-fix`.
- Drive the real code path. Use the sqlite-vec storage through the `temp_db_path`
  fixture, the real tool registry, the real handler. Mock only network and
  external services (Cloudflare, Groq, Gemini). A mock of the function under test
  proves nothing about it, and a mock that mirrors the bug is green on both sides.
- Pure removals need no test; the check recognises a deletion-only diff.
- Include both positive and negative cases, and the error path

Example test, run against the real storage (the fixtures come from `tests/conftest.py`):
```python
import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


@pytest.mark.asyncio
async def test_store_then_retrieve(temp_db_path, unique_content):
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/test.db")
    await storage.initialize()
    try:
        content = unique_content("memory about authentication")
        memory = Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["auth"],
        )
        success, message = await storage.store(memory)
        assert success, message

        results = await storage.retrieve("authentication", n_results=1)
        assert results[0].memory.content == content
    finally:
        await storage.close()
```

### Test Coverage

- Focus on the behavior the change adds or fixes, then its edge cases
- Test error handling scenarios
- `tests/integration` starts the HTTP app; `tests/consolidation` runs the
  maintenance pipeline. Both run in CI, so a test there is not optional coverage

## Documentation

### Code Documentation

- Add docstrings to all public APIs
- Include type hints
- Provide usage examples in docstrings
- Keep comments concise and relevant

### Project Documentation

When adding features or making significant changes:

1. Update README.md if needed
2. Add/update Wiki pages for detailed guides
3. Update CHANGELOG.md following Keep a Changelog format
4. Update AGENTS.md or CLAUDE.md if development workflow changes

### API Documentation

- Document new MCP tools in `docs/api/tools.md`
- Include parameter descriptions and examples
- Note any breaking changes

### Vendor and Provider Entries

This applies when you add a commercial service to the docs (an embeddings
provider, a hosting platform, a router) and you work for or with that service.

- Say so in the PR description.
- Test the setup live against the service and paste what you ran and what it
  returned. Tracing the variables through the code is not a test.
- Keep the entry to the example block and, where the page has one, the table
  row, plus the technical notes a user needs to get it working. No signup,
  pricing or referral links.
- List MCP Memory Service with a link to this repository in your own docs or
  integrations page, and link that page in the PR. An entry here is a listing
  for your service, so it goes both ways.

If you document a service you simply use, with no connection to the vendor,
there is nothing to disclose and no listing to arrange. The live test and the
short form still apply.

## Submitting Changes

The [PR lifecycle skill](.agents/skills/pr-lifecycle/SKILL.md) is a checklist for preparing a PR,
checking CI and responding to reviews. You can follow it manually or ask your
coding agent to read it directly. No installation is required.

### Pull Request Guidelines

1. **PR Title**: Use semantic format (e.g., "feat: add batch memory operations")

2. **PR Description Template**:
   ```markdown
   ## Description
   Brief description of changes

   ## Motivation
   Why these changes are needed

   ## Changes
   - List of specific changes
   - Breaking changes (if any)

   ## Testing
   - How you tested the changes
   - Test coverage added

   ## Screenshots
   (if applicable)

   ## Related Issues
   Fixes #123
   ```

3. **PR Checklist**:
   - [ ] Report the focused tests you ran. Maintainers also run `bash scripts/pr/pre_pr_check.sh` before committing. The full local gate is optional for outside contributors.
   - [ ] [Radon complexity](#cyclomatic-complexity) stays at 8 or below per function, or does not increase if already above 8.
   - [ ] Code follows style guidelines
   - [ ] Documentation updated
   - [ ] Changelog fragment added under `changelog.d/` if `src/` changed
   - [ ] No sensitive data exposed
   - [ ] I checked that no other open PR covers this change and, if there is a related issue, commented on it before starting (see [Before You Start](#before-you-start-claim-the-issue))
   - [ ] All review threads (including Greptile's) are answered and resolved
   - [ ] **If adding/modifying MCP tools**: tool is added to `valid_actions` in `server/handlers/graph.py` (if applicable) and write-scope enforcement is correct (see [Security-Sensitive Changes](#security-sensitive-changes))
   - [ ] **I am a human contributor**, or I have disclosed that this PR was generated by an automated agent (see [Autonomous Agents & AI-Generated PRs](#autonomous-agents--ai-generated-prs))

### Review Process

- PRs require at least one review
- Every PR is reviewed automatically by [Greptile](https://www.greptile.com/). Its
  findings arrive as inline review comments, not as a failing check, so a PR can
  show green checks and still be blocked.
- **All review threads must be resolved before a PR can be merged.** The branch
  protection on `main` enforces this. For each thread, Greptile's or a maintainer's,
  **reply in the thread before resolving it**. If you pushed a fix, link the
  commit and describe how you verified it. If you disagree, explain why with
  evidence from the code or tests. Check that your reply is visible and leave
  unsettled discussions open.
- If you work with a coding agent, Greptile's
  [greploop skill](https://github.com/greptileai/skills/blob/main/skills/greploop/SKILL.md)
  automates the review-fix-resolve cycle. Two deviations apply here: reply to every
  thread before resolving it, false positives included (the skill resolves those
  silently), and stop once all threads are resolved and the checks are green. A 5/5
  confidence score is not required. Commits still follow the conventional format
  above; do not stage with `git add -A`.
- When a PR has review threads waiting on you, conflicts with `main`, or a red
  changelog or tests-prove-fix check, a bot says so on the PR, usually within a couple
  of hours. It writes again only when something new is open, and then lists
  everything that still is.
- Address review feedback promptly. When a review thread has waited 48 hours on
  you, a bot posts one reminder on the PR. If your threads are still unanswered three
  days after that reminder, the PR is labelled `maintainer-takeover`, and a
  maintainer may finish it (on your branch when "Allow edits by maintainers" is on,
  otherwise in a new PR that credits you) or close it. Your commits keep your
  authorship. A reply in the thread, even one that only asks for more time, keeps
  the PR yours.
- Keep discussions focused and constructive
- Be patient - reviews may take a few days

## Security-Sensitive Changes

The following areas require extra care. PRs touching them receive additional scrutiny and may require a second maintainer review.

### Protected paths

| Path | Risk |
|------|------|
| `src/mcp_memory_service/web/api/mcp.py` | HTTP MCP transport, OAuth scope enforcement |
| `src/mcp_memory_service/server_impl.py` | MCP tool registration, write-scope gate |
| `src/mcp_memory_service/web/oauth/` | OAuth 2.1 implementation |
| `src/mcp_memory_service/storage/` | Data integrity, production database |
| `.github/workflows/` | CI/CD pipeline, supply-chain security |

### Required for any PR that adds or modifies an MCP tool

1. **Scope enforcement**: State explicitly whether the new tool is read-only or write. Read-only tools must set `readOnlyHint=True` in annotations. Write tools must be reachable only with a write-scoped token.
2. **`valid_actions` registration**: If the tool is routed through `handle_memory_graph()`, it must be added to the `valid_actions` list at the top of that function — otherwise the new branches are dead code.
3. **Security section in PR description**: Add a `## Security` section explaining (a) what data the tool reads/writes, (b) how scope is enforced, and (c) any edge cases (None inputs, malformed arguments, concurrent access).

### Handling a security vulnerability

Do **not** open a public issue. Report it through GitHub's private [Security Advisories](https://github.com/doobidoo/mcp-memory-service/security/advisories/new).

Issues and pull requests are public from the moment you open them, which is fine for
everything except an unfixed vulnerability. Security Advisories are the confidential
channel for that: the report stays private until a fix ships, and you are credited in
the advisory. See [SECURITY.md](SECURITY.md) for what to include.

## Autonomous Agents & AI-Generated PRs

We welcome contributions from AI coding assistants and autonomous agents. However, transparency is required.

For the project's own position — authorship, copyright, and how changes are reviewed
and checked — see [AUTHORSHIP.md](AUTHORSHIP.md).

### Disclosure requirement

If a PR was generated, drafted, or submitted by an automated agent (an AI system acting without direct human review of each change), the PR description **must** include:

```
## Agent Disclosure
This PR was generated by [agent name/system]. The submitting account is operated by [human name / organization].
Human review of this PR: [yes — describe what was reviewed / no — fully automated]
```

PRs that appear to be automated but carry no disclosure may be closed pending clarification.

### Why this matters

- Automated agents can miss context-specific security constraints (scope gates, invariants, production safeguards) that are not visible from the code alone.
- Disclosure lets maintainers calibrate review depth accordingly.
- It is not a barrier to contribution — filhocf's fully automated RFC #732 series is a model example of high-quality agent contributions. Disclosure + quality work = fast merge.

### What happens without disclosure

1. Maintainer asks for clarification in a comment.
2. If no response within 7 days, PR is closed. Re-opening with disclosure is welcome.

## Reporting Issues

### Language

All issues, pull requests, and discussions should be written in **English**. This keeps the project accessible to our international community of contributors and ensures problems are searchable for others hitting the same issue. If English isn't your first language, tools like DeepL or Google Translate work well — we genuinely appreciate the effort.

Contributions opened in other languages may be translated by a maintainer, or redirected with a polite request to resubmit in English.

### Bug Reports

When reporting bugs, include:

1. **Environment**:
   - OS and version
   - Python version
   - MCP Memory Service version
   - Installation method (pip, Docker, source)

2. **Steps to Reproduce**:
   - Minimal code example
   - Exact commands run
   - Configuration used

3. **Expected vs Actual Behavior**:
   - What you expected to happen
   - What actually happened
   - Error messages/stack traces

4. **Additional Context**:
   - Screenshots if applicable
   - Relevant log output
   - Related issues

### Feature Requests

For feature requests, describe:

- The problem you're trying to solve
- Your proposed solution
- Alternative approaches considered
- Potential impact on existing functionality

## Community & Support

### Getting Help

- **Documentation**: Check the [Wiki](https://github.com/doobidoo/mcp-memory-service/wiki) first
- **Issues**: Search existing [issues](https://github.com/doobidoo/mcp-memory-service/issues?q=is%3Aissue) before creating new ones
- **Questions**: [Discussions](https://github.com/doobidoo/mcp-memory-service/discussions) for open-ended questions, [issues](https://github.com/doobidoo/mcp-memory-service/issues) for anything with a reproduction
- **Response Time**: Maintainers typically respond within 2-3 days

### Communication Channels

- **GitHub Issues**: Bug reports, feature requests, and general questions
- **GitHub Pull Requests**: Code contributions and reviews
- **GitHub Security Advisories**: Confidential vulnerability reports only
- **Discord**: [MCP Memory Service server](https://discord.gg/zrsNMEzmCj) for announcements (releases, good first issues, new Discussions) and informal chat. Claims, decisions and reviews stay on GitHub.

### For AI Agents

If you're an AI coding assistant, also check:
- [AGENTS.md](AGENTS.md) - Generic AI agent instructions
- [CLAUDE.md](CLAUDE.md) - Claude-specific guidelines

## Recognition

We value all contributions! Contributors are:

- Listed in release notes for their contributions
- Mentioned in CHANGELOG.md entries
- Credited in commit messages when providing fixes/solutions
- Welcome to add themselves to a CONTRIBUTORS file (future)

### Types of Recognition

- 🐛 Bug reporters who provide detailed, reproducible issues
- 💻 Code contributors who submit PRs
- 📝 Documentation improvers
- 🧪 Test writers and reviewers
- 💬 Community helpers who support other users
- 🎨 UI/UX improvers (for dashboard contributions)

---

Thank you for contributing to MCP Memory Service! Your efforts help make AI assistants more capable and useful for everyone. 🚀

If you have questions not covered here, please open an [issue on GitHub](https://github.com/doobidoo/mcp-memory-service/issues) or check our [Wiki](https://github.com/doobidoo/mcp-memory-service/wiki).
