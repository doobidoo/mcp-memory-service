---
name: pr-lifecycle
description: Use for MCP Memory Service pull requests, from preparing a contribution through CI, Greptile review, merge checks and follow-up.
---

# MCP Memory Service pull requests

Start at the requested phase. Keep status checks read-only. Confirm the target
repository and branch. Use GitHub for doobidoo/mcp-memory-service. Stay within
the contributor's permissions and obtain authorization before publishing,
replying, resolving, merging or deleting branches.

## Prepare the contribution

- Follow the [contribution guide](../../../CONTRIBUTING.md) for claims and
  assignment. Check linked PRs and search for overlapping work before starting.
- Work on a topic branch. Follow [AGENTS.md](../../../AGENTS.md) for GitNexus
  impact checks before edits and change analysis before committing.
- For changes under `src/`, include a `changelog.d/<number>.<category>.md`
  fragment. Choose `added`, `fixed`, `removed` or `internal`. Except for pure
  removals, show the regression test failing on the base and passing on the
  branch. Exercise the real code path with the project virtualenv.
- Run `bash scripts/pr/pre_pr_check.sh` for maintainer PRs. Outside
  contributors can report the focused checks they ran instead.

## Check documentation claims before pushing

Do this when a change states how the software behaves: documentation, settings,
setup steps, script descriptions. Finish it before the first push, not after the
first review.

1. Have someone who did not write the text check the finished diff against the
   code, for example a fresh subagent. Ask for the wrong statements only, each
   with `file:line` evidence and replacement text:
   - Follow each value from where it is read to every place it is used. Is it
     used at all, and on which entry points and backends?
   - Test absolute words: "only", "all", "never", "maximum", "no default".
   - Read the whole function, not an excerpt, and do not trust a docstring or a
     name.
   - Walk through instructions from start to end: sign-in, proxy paths,
     credentials, and every process that has the database open.
2. Test the situation the text describes, with the real start command and the
   shipped configuration. A test with dummy credentials proves nothing about a
   setup without credentials.
3. Check each reported error in the code. When you apply a correction, keep its
   qualifiers, such as the backend or entry point it applies to.
4. Check the text you changed in response the same way before you push again.

## Open and monitor

Use the [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md). Include the
problem, solution, related issue, exact commands and results, and screenshots
for UI changes. Follow the contribution guide's disclosure requirements.
Verify the published branch and commit. Check CI again after each push.

## Respond to review

Green checks can coexist with open Greptile comments. Read each conversation
on GitHub, including outdated threads. With `gh api graphql`, paginate both
`reviewThreads` and their comments. Check the current code before acting.

1. For a valid finding, push and verify the fix. Reply in the original thread
   with the change, commit and relevant test or verification.
2. If no change is needed, explain why with concrete evidence in that thread.
   For a superseded finding, point to the change that addressed it.
3. Verify the reply is visible in the correct thread before resolving it.
   This applies to every reviewer, including Greptile. Reuse an adequate
   existing reply. If posting fails, the issue remains open or you lack
   permission, leave the thread open and report what remains.
4. Recheck conversations after each review round. Report reply links and any
   outstanding feedback. A perfect Greptile score is unnecessary.

## Finish

Check the latest commit, required reviews, CI, conflicts and unresolved threads.
Leave merging to an authorized maintainer. After merge, verify the merge commit
and check for local work before syncing or cleaning up authorized branches.
