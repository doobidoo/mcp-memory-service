# Version Management - Release Workflow

## Always use the documented release workflow

**Never do manual releases** (major, minor, patch, or hotfixes). Manual workflows miss steps and are error-prone.

## Release Branch Workflow (Adopted 2026-01-27)

```
feature-branches → main (development)
                      ↓
              release/vX.Y.Z (preparation)
                      ↓
              merge back to main
                      ↓
                  tag vX.Y.Z
```

### Workflow Steps:

1. **Development**: All feature/fix branches merge to `main`
2. **Release Preparation**: Create `release/vX.Y.Z` branch from `main`
3. **Version Bump**: Update version files on release branch
4. **PR & Merge**: Create PR, wait for CI, merge it
5. **Tag**: Create the annotated tag locally and push it **with git**:
   ```bash
   git tag -a vX.Y.Z -m "<summary>" <merge-sha>
   git push origin refs/tags/vX.Y.Z     # explicit refspec, never --tags
   ```
   The **push** is what triggers `.github/workflows/release.yml` (PyPI main + lite,
   Docker Hub). Never create the tag through the forge API or the web UI — see the
   rule below.
6. Wait for **Verify published artifacts** to pass for that tag and commit.
7. **Release notes**: Publish a release object from the tag

   For a security fix, check whether the advisory is public. If disclosure is
   pending, keep private details out of the notes and track the follow-up in
   the private advisory. Leave the communication check open until publication.

   Once the advisory is public, put a **Security** section first in the GitHub
   release notes. Update the existing release if it shipped earlier. Preserve
   the other notes and the tag. Include the impact, published severity and
   score if available, affected packages and versions, fixed version, upgrade
   instructions, advisory link and any public reporter credit.

   Read back the published notes with `gh release view vX.Y.Z --json body,url`.
   Verify the link opens publicly and compare the package names and version
   ranges with the advisory before marking the security follow-up complete.

8. **Plugin mirror**: `plugin-mirror.yml` syncs it when the release object is published; check that run (see below)
9. **Sync**: Release branch deleted, main stays current

### The tag must be pushed with git

`release.yml` triggers on `push: tags: 'v*.*.*'`. A tag created inside the forge — via
the release API, or by filling in the tag field on the release form — is **not a push
event**, so nothing fires and the release publishes nothing at all.

This is not hypothetical. **v11.8.1 was tagged that way on 2026-08-22 and never
published.** Paging back through the workflow run history shows the full
Test → PyPI → Docker chain for v11.8.0 and v11.7.0 and no run whatsoever for v11.8.1.
PyPI stayed on 11.8.0 and `docker 11.8.1` returned 404 for a full day, with eight
fixes in it. It hid because a release object with notes looks exactly like a finished
release, and nothing anywhere says "no artifacts were built" — the green CI you
remember is the release PR's `ci.yml`, not `release.yml`.

### Verify the artifact, not the run

Before publishing, `release.yml` checks that the tag points at the pushed commit,
that it belongs to `main`, and that the package versions and destinations match.
The lite build takes its version from the validated tag. After both PyPI and
Docker succeed, the **Verify published artifacts** job runs the command below.
Check that job for the tag and commit before publishing the GitHub Release.
A failed or skipped verification leaves the release on hold. Track any failure
of **Publish MCP Registry entry** separately as described below.

To repeat the read-only check locally, run

```bash
bash scripts/release/verify_artifacts.sh X.Y.Z
```

It verifies both PyPI distributions by `.info.version`, all four image tags
(`X.Y.Z`, `X.Y.Z-slim`, `X.Y`, `X.Y-slim`) by tag name, and that `X.Y`, `X.Y-slim` and
`latest` resolve to the same **digests** as the exact version tags. Nothing in it treats
an HTTP status code as evidence. It is read-only, so re-running it is free and is the
intended way to confirm a `gh run rerun --failed` actually recovered the release.

Pending checks are polled until a deadline (`--timeout`, default 600s) because PyPI's
JSON endpoint lags the upload by a minute or two — a stale version there right after a
green publish job is cache, not failure. Docker Hub also rate-limits anonymous callers,
and a throttled response looks exactly like a missing tag, which is the other reason the
checks retry instead of concluding on a single probe.

Exit 0 means every artifact is present and consistent. Exit 1 prints each unmet check
with what was actually observed — do not create the release object until it is 0.

The Docker job checks merged stable tags again after acquiring its publication
slot. For a version older than the highest merged stable tag, it skips all image
pushes. Verification uses `bash scripts/release/verify_artifacts.sh X.Y.Z --historical`
to check both version-specific PyPI endpoints and the exact Docker tags
`X.Y.Z` and `X.Y.Z-slim`. Never use that flag to clear a failed current release.

### Sync the plugin mirror

The Claude plugin directory validates the whole repository a plugin is submitted from.
This repository cannot pass: its root `.gitattributes` carries Git LFS `filter` rules,
which stop that validation, and its archive is close to the 50 MiB limit. The plugin is
therefore submitted from `doobidoo/mcp-memory-service-claude-plugin`, a mirror that holds
`claude-hooks/` at its root and nothing else. It takes no pull requests; `claude-hooks/`
here stays the only place the plugin is developed.

Publishing the release object starts `.github/workflows/plugin-mirror.yml`, which runs
the sync script with `--push`. Nothing has to be run by hand; what has to be done is
look at the run:

```bash
gh run list --workflow plugin-mirror.yml --limit 1
gh workflow run plugin-mirror.yml -f version=X.Y.Z   # catch-up: failed run, or a release without one
```

The workflow pushes with a deploy key of the mirror (secret `PLUGIN_MIRROR_DEPLOY_KEY`)
and fails when the secret is missing. The script by hand is the fallback when Actions
is down, not a second step: a local push racing the workflow leaves one of the two
rejected as non-fast-forward.

```bash
bash scripts/release/sync_plugin_repo.sh X.Y.Z          # build and show, pushes nothing
bash scripts/release/sync_plugin_repo.sh X.Y.Z --push   # one commit, one tag vA.B.C (plugin version)
```

By hand, run it only after `verify_artifacts.sh` exits 0. The workflow has that order
built in on both triggers: the release object is created after the verifier, and a
dispatched run stops when the version has no published release object. A release older
than the plugin the mirror already has is refused by the script, so a catch-up run
cannot put an old plugin back on `main`. The plugin pins the service to
`==X.Y.Z`, so a mirror pushed before the PyPI upload names a version nobody can install.
The script reads the release tag, not the working tree, refuses a pin that is not the
release, a `.gitattributes`, a Git LFS pointer and a file over the directory's size
limit, and runs `claude plugin validate --profile directory --strict` on the result when
`claude` is installed. It never forces and never moves a tag: content that changed under
an already tagged plugin version stops it, and the fix is the plugin version bump the
release should have had. A second run for the same release is a no-op.

### A release can publish half of itself

v11.11.0 on 2026-09-05: `Test` and `Publish to PyPI (main + lite)` green, `Publish
Docker images` red at `docker login` with `unauthorized: incorrect username or
password`. Both secrets were set (masked as `***` in the log, so neither was empty);
the values were wrong. `DOCKER_PASSWORD` has to be a Docker Hub **access token**, not
the account password.

This looks nothing like the v11.8.1 failure above — there is a run, and two of three
jobs are green — but for Docker users the effect is the same, and worse in one respect:
`latest` kept pointing at the previous build, so the most-used tag served a version with
three open critical advisories and nothing about the tag said so.

Recover with a job re-run, never a dispatch:

```bash
gh run rerun <run-id> --failed
```

The failed jobs and their dependents run again with the original tag.
Confirm that the artifact verification job passed on the retry.

**Create the release object last**, after the artifacts are verified. A release with
notes looks finished, which is exactly what hid v11.8.1 for a day.

For **PyPI catch-up only**, when an existing release has a missing distribution
and no usable original run, select the exact merged tag by version. For example,

```bash
gh workflow run release.yml --ref main -f pypi_version=X.Y.Z
```

The recovery run tests and builds the tagged commit. It skips existing PyPI
files, Docker pushes and Registry publication. Confirm the verification job
also found the matching Docker artifacts before proceeding.

### Benefits:
- `main` = active development (current work)
- Release branches only when needed
- No permanent `develop` branch to maintain
- Clear separation of release preparation

## Version Bump Procedure

During release preparation, the `github-release-manager` agent checks
`wc -l CHANGELOG.md` and the major version headings. Above 1,000 lines or
after a major milestone, have `changelog-archival` review the cutoff on the
release branch. Defer archival within two weeks of a major release, below
800 lines or while only one major family exists. Keep `[Unreleased]` and
the current major. Move only whole older releases to the top of
`docs/archive/CHANGELOG-HISTORIC.md`, newest first. Verify that every
version and entry appears exactly once across both files before the PR.
The release workflow never rewrites either file.

Then collect the changelog fragments.

```bash
python3 scripts/release/collect_changelog.py    # --dry-run to preview
```

Every PR that touched `src/` left one in `changelog.d/` (enforced by the
`changelog-entry` CI job, #1273). The script merges them into `[Unreleased]` under the
right section and deletes them. Skipping it means shipping a release whose changelog is
missing everything since the last one — the state that made v11.13.0's changelog a
reconstruction job.

Then the version files, always bumped together, in one commit:

1. `src/mcp_memory_service/_version.py` (`__version__ = "X.Y.Z"`) — this is the canonical source
2. `pyproject.toml` (line ~7: `version = "X.Y.Z"`)
3. `CHANGELOG.md` — retitle `[Unreleased]` to `[X.Y.Z]` with the date, and leave a new
   empty `## [Unreleased]` heading above it. The entries move under the version; the
   heading stays, because the next PR adds its entry there.
4. `uv lock` to update the dependency lock file
5. `claude-hooks/.mcp.json` — the `mcp-memory-service[sqlite]==X.Y.Z` pin in the uvx
   arguments. The Claude plugin directory refuses an unpinned launcher, so the plugin
   names the exact release it starts.
6. `claude-hooks/.claude-plugin/plugin.json` — bump `version`. Step 5 is a change
   under `claude-hooks/`, so since the pin exists every service release is also a
   plugin release.

`README.md` is no longer on this list. It carried a "Latest Release" section and an
inline v11 changelog that had to be hand-edited on every release; both were removed when
the README was cut down, and it now links CHANGELOG.md instead. Do not reintroduce a
version string there.

Of the first four, **only `_version.py` and `pyproject.toml` are covered by a CI gate.**
The pin has its own (`scripts/ci/check_plugin_mcp_pin.sh`, in the `plugin-version-check`
job), and the plugin bump is the gate listed below.

Between the merge of the release PR and the PyPI upload, the pin on `main` names a
version that is not published yet, and a plugin installed in that window cannot start
its MCP server. Tag and publish right after the merge.

`CLAUDE.md` used to carry a "Current Version" line and was the one that actually got
forgotten: v11.8.2 shipped without it, nothing failed, and main announced the previous
version until someone noticed by eye. That line was removed on 2026-09-05 in favour of a
pointer to CHANGELOG.md, which is the real fix. Do not reintroduce it.

Conditional, and each one is enforced by a CI gate:

- `site/index.html` version strings — required whenever MAJOR.MINOR changes, exempt for
  PATCH (`version-drift-check`, `scripts/ci/check_versions.sh`)
- `claude-hooks/.claude-plugin/plugin.json` — required when anything under
  `claude-hooks/` changed since the last commit that moved the manifest version
  (`plugin-version-check`, `scripts/ci/check_plugin_version.sh`). With the pin in
  step 5 that is every release.

Do **not** hand-bump `pyproject-lite.toml`: the publish workflow force-syncs it from
`_version.py`, and a manual value there is what left the lite distribution stuck on an
old version once.

## MCP Registry

`server.json` is the entry for [registry.modelcontextprotocol.io](https://registry.modelcontextprotocol.io).
It is not one of the version files: the job `Publish MCP Registry entry` in `release.yml`
sets the version from the tag and publishes after the PyPI upload. It logs in with the
workflow's OIDC token, so there is no secret to keep. v14.1.0 is the first version in the
registry; it was published by hand.

`verify_artifacts.sh` does not check the registry, so an outage there does not hold up the
release object. If the job is red, run `gh run rerun <run-id> --failed`. By hand, when
Actions is down (the login opens a device code in the browser):

```bash
V=X.Y.Z   # already live on PyPI
jq --arg v "$V" '.version=$v | .packages[0].version=$v' server.json > /tmp/server.json
mcp-publisher validate /tmp/server.json
mcp-publisher login github
mcp-publisher publish /tmp/server.json
curl -s "https://registry.modelcontextprotocol.io/v0/servers?search=io.github.doobidoo/mcp-memory-service"
```

## Release Commands

```bash
# Last release, and what has accumulated since
git tag --list 'v*' --sort=-version:refname | head -1
git log <last-tag>..HEAD --oneline
```

`git describe --tags --abbrev=0` is the wrong tool here — it picks up the non-version
tag `archive/github-workflows-pre-codeberg`.

PR creation, review-comment retrieval, squash-merge, and the release object all run
against the GitHub REST API via `gh`.

## Merge Discipline

`main` carries a ruleset named `ProtectMain` (id 5097493) that requires changes to arrive
through a pull request. Read its live state rather than trusting this paragraph:

```bash
gh api repos/doobidoo/mcp-memory-service/rulesets/5097493 --jq '.rules[]|"\(.type): \(.parameters|tostring)"'
```

As of 2026-09-15 it carries two rules:

- `pull_request` with `required_approving_review_count: 1`. This paragraph previously
  said the count had been dropped to zero on 2026-09-05; it never was. The author
  cannot approve their own pull request. Greptile sometimes supplies the approval:
  #1249 (maintainer, no findings) was approved by the bot and went to `CLEAN`,
  mergeable without `--admin`; #1246 and #1248 (maintainer, findings) got inline
  comments and no approval; #1243 (contributor, no findings) got no review object at
  all and stayed `BLOCKED` until it was approved by hand. Three observations, not a
  rule — do not infer from `BLOCKED` what the reviewer did or did not say. Open the
  comments and look:

  ```bash
  gh api repos/doobidoo/mcp-memory-service/pulls/<N>/comments
  ```

  `--admin` merges past whatever is there unread. That is how five valid findings
  went in on the v11.12.0 PRs.
- `required_status_checks` with `strict_required_status_checks_policy: true` and one
  required context, `Analyze Python Code`. Strict means a branch has to be up to date
  with `main` before it can merge. Added on 2026-09-15 after three regressions in one
  week reached `main` through merges whose result CI had never run on: #1184 reverted
  the ownership guard from #1224 while refactoring on an older base, #1224's own
  commits were cherry-picked onto `main` carrying two already-red tests because
  `_run_background()` never passed the port to `_write_pid()`, and #1232 restored the
  `src.` imports #1238 had just removed. Until then the ruleset required no status
  check at all.

`Analyze Python Code` (`codeql.yml`) was for a long time the only required context,
because it was the only job that ran on every pull request. `ci.yml` sat behind
`paths-ignore`, so on a documentation-only PR it never started, and a required check
that never reports blocks the PR permanently. Auto-merge consequently waited for CodeQL
alone: #1416 merged while `Tests with ML Extras` was still running.

`ci.yml` now starts on every pull request. Its `changes` job runs `is_docs_only()` from
`scripts/pr/pre_pr_check.sh`, read from the base commit so a PR cannot redefine it, over the PR diff, and the test jobs skip when it reports
docs-only. A job skipped through `if:` reports success to a required check, so
`Tests + Coverage` and `Tests with ML Extras (transformers paths)` can be required. The
milvus matrix cannot: skipped, it reports under its unexpanded name
(`Tests with the milvus extra (${{ matrix.leg }})`), so `(pinned)` never arrives on a
docs-only PR. The ML-extras tests run as a two-shard matrix for the same reason behind
a plain job, `ml-extras-result`, which carries the required name and goes green only
when both shards passed or skipped as docs-only. Push keeps `paths-ignore`.

Strict also has a documented precondition: it takes effect only while at least one
status check is required. Setting the flag with an empty check list changes nothing.

The rest of the discipline:

- Never commit straight to `main`; branch first.
- Merge through a PR, squash.
- Verify CI is green on the PR before merging, and check `gh run list --branch main`
  after it lands — a PR that was green on its own base can still break `main`.
- Read the review comments before merging, not just the check buckets. `Greptile
  Review: pass` in `gh pr checks` means the reviewer ran, not that it found nothing;
  its findings arrive as inline review comments and are invisible to that status.
  `gh api repos/doobidoo/mcp-memory-service/pulls/<N>/comments` lists them. All five
  findings it left on the v11.12.0 release PRs were valid and were merged over,
  including a stale `og:description` and a dropped `[Unreleased]` heading. `BLOCKED`
  on a green board is worth a look for the same reason, but it is not itself evidence
  of anything — see the ruleset section above.
- Keep an empty `## [Unreleased]` heading above the new version when cutting a release
  (see the version-bump procedure above). v11.11.0 and every release before it kept
  one; v11.12.0 dropped it, which Greptile caught and the merge ignored.
- If several sessions share one checkout, isolate into a worktree first.

## Hotfix Workflow (Critical Bugs)

- **Speed target**: 8-10 minutes from bug report to release
- **Process**: Fix, test, version bump, commit, then the documented release workflow
- **Branch**: Can go directly to release branch if urgent
- **Issue management**: Post detailed root cause analysis

## Why Not By Hand

What manual releases have actually cost:

- Forgotten `README.md` update (the README no longer carries a version — this class of
  failure is gone, not fixed by discipline)
- Incomplete release notes
- Publish pipeline never verified after the tag push
- Version mismatch between files
- **Real incident (v10.8.0, Feb 8, 2026)**: `_version.py` not updated, so the dashboard
  reported the wrong version

The workflow keeps every version file, the CHANGELOG, and the release notes in step,
which is exactly what goes wrong when the bump is done by hand. That holds for "simple"
hotfixes too.

## Which Document to Update

- **CLAUDE.md** - rules most tasks need. Detail goes into `.claude/directives/`.
- **README.md** - new features, installation changes, user-facing updates.
- **CHANGELOG.md** - every version bump, via the release workflow.
- **site/index.html** - landing page, MINOR/MAJOR releases only (title, og:title, hero
  badge, "What's New" cards, test count, release link). Exact test count:
  `.venv/bin/pytest --collect-only -q | tail -1`. Merging to main deploys it; there is no
  manual publish step. Never put version strings or content in `docs/index.html`;
  `site/index.html` is canonical. Why GitHub Pages stays enabled:
  [`forge-topology.md`](forge-topology.md).
- **Wiki** - detailed guides, troubleshooting, tutorials.
