# Repository maintenance rollout

The merge policy and ORCA changes are opt-in. The normal CI, queue reliability,
digest and publish checks take effect when their workflows reach main. The
existing auto-merge queue still processes explicit GitHub requests.

## Ready merges

Run `python3 scripts/ci/merge_ready.py` for a read-only report against
doobidoo/mcp-memory-service. The command uses the current gh identity.
The workflow uses the existing merge-train App, with no ruleset bypass.
Only enable this on the canonical repository with the main rules in place.

| Repository variable MAINTAINER_MERGE_MODE | Ready-merge step |
| --- | --- |
| Missing or any unrecognised value | Off |
| preview | Print decisions in the Actions summary |
| enabled | Attempt at most one SHA-bound squash per run |

1. Verify the App can read the main rules, statuses, checks, review threads and
   PR metadata. Keep the current App installation and existing permissions.
2. After review and deployment, set the variable to `preview`. Check the
   summary after successful PR CI and on scheduled or main pushes. A manual
   Merge Train dispatch also runs the pre-existing queue and author notices.
   For an entirely read-only run use the local command above.
3. Compare candidate decisions with the latest head on GitHub for one week.
   Enable only after the results have been checked. To stop new automatic
   decisions remove the variable and cancel outstanding ready-merge runs.

To merge a contributor PR, GitHub must report APPROVED and `doobidoo` must
have approved the current head. The job checks that approval again immediately
before writing. Greptile cannot authorize a merge, even in `enabled` mode.

Preview compares the live policy with the newest qualifying approval on the
current head. It also considers a Greptile approval if the Greptile App's
`Greptile Review` check succeeded on that same commit. Both identities are
pinned by GitHub node ID. A skipped or neutral review check does not qualify.
`Greptile preview only` identifies cases where a maintainer review is still
needed. Only `eligible (dry run)` passes the live policy.

An outstanding request for changes blocks either path. The owner explicitly
merges or requests GitHub auto-merge on their own PRs. The workflow never
approves reviews, replies to reviewers, resolves threads, lifts holds,
updates an unapproved head or overrides branch rules.

GitHub must report CLEAN and MERGEABLE on main. Drafts, held PRs, queued
PRs, missing required contexts, failed or running checks, incomplete response
pages and unresolved discussions are excluded. GitHub's skipped and neutral
job results remain acceptable, including the intentional docs-only skips.
The last Greptile question in a thread must have a visible author or owner
reply before approval. Short acknowledgements can be rejected mechanically.
If the reply came after the qualifying review, a fresh approval is needed.
The automation re-reads the PR before the conditional merge.
GitHub checks the expected SHA at write time. Label and comment changes are
not atomic with that write.

The CI completion trigger only reads main code. It does not check out a PR
or download artifacts. A maintainer approval after CI signals the unprivileged
Maintainer Approval workflow. Greptile can also signal in preview. The job verifies the
actual approval and head independently. A missed signal is retried after
the next main push, schedule or manual dispatch. Schedules can be delayed.
Use the separate normal auto-merge request for a branch that needs updating.
A transient API failure now preserves that request. Check the workflow summary
for unconfirmed updates and author-notice warnings.

## ORCA pilot

The local Maintainer and Security check bots remain separate from the CI
runner. No ORCA configuration or history belongs in Git. Use the local ORCA
host on macOS with gh signed in for this repository, Python 3.11 at
`/opt/homebrew/bin/python3.11` and the existing chat-only rules.

These commands only list metadata and prepare a local script for review.

```bash
python3 scripts/maintenance/orca/review_precheck.py preview
rollout=$(mktemp)
python3 scripts/maintenance/orca/prepare.py > "$rollout"
bash -n "$rollout"
```

The generator looks up the existing jobs locally and refuses duplicate names
or non-chat destinations. Inspect the script before authorizing it. Running
the generated script is a separate live operation. It saves a local backup,
installs the helpers, updates the existing Greptile prompt, the claims
precheck and the security instructions, and creates two **disabled** jobs.
Inspect the bot identity, chat destination and schedule in ORCA. Enable the
review reconciliation and daily health jobs together for the pilot.

- The event and half-hourly review paths share a SQLite lease keyed by PR,
  head and Greptile review ID in the fixed repository. The precheck reserves
  nothing. The bot takes work, checks the head again, reports privately and
  acknowledges only completed work. An abandoned lease expires in one hour.
  Delivery is at least once if a process stops between posting and acknowledging.
- For a Greptile filename finding, both review prompts ask the bot to run
  `/opt/homebrew/bin/python3.11 ~/.orca/bots/maintainer/scripts/fragment_review.py PR_NUMBER HEAD_SHA`
  with the reserved head. The helper recognizes the wording used in #2451
  (“Fragment lacks its PR number”). It suggests
  a rename in the private chat when a single newly added fragment matches
  the requested PR number and category. It skips numbered files, existing
  destinations and threads with follow-up comments. The helper reads GitHub
  metadata without checking out contributor code. It prints JSON or `null`
  and exits with status 2 if the lookup fails.
- The daily check detects missing starts, repeated access failures, stale scans,
  overdue reports, incomplete security coverage and failed maintenance runs.
  After delivering the private report from `health.py show`, run
  `health.py ack --report-id ID` with that report's `report_id`. A stale ID
  exits with status 2 and leaves the newer report pending for delivery.
  A stopped host can only detect its own downtime after it returns.
- Claims use the existing assignment policy. An empty query is distinct from
  failed access. The digest only suggests follow-up. Only the maintainer's
  exact unedited question including the marker on the issue starts the
  two-day clock. No automatic revocation is performed.
- Security check records only fully reviewed merges. Partial reads stay open.
  The next weekly run resumes at the oldest gap. The historical start and
  the two recorded partial reviews are documented in the bot instructions.
  If the GitHub search result exceeds its coverage limit, the ledger refuses
  to advance. Reconcile the missing interval before resetting any state.

To revert the pilot, disable the two new jobs, restore the prior prompts
and prechecks from the local backup and restore Security check's SOUL.md.
Retain the private ledger until the outstanding reviews are reconciled.
Do not replay old assignments or generate author messages during rollback.

## Checks before rollout

Use the project environment. Run `python -m pytest -q tests/ci tests/maintenance
tests/unit/test_registry_manifest.py` and `bash tests/ci/test_pre_pr_check.sh`.
Validate workflows with `actionlint`. Use the [Docker preview](../IMAGE_RETENTION_POLICY.md)
before changing retention. Follow the [release procedure](../../.claude/directives/version-management.md)
for publication and recovery. Never use an actual release as a dry run.

During the pilot track reports within an hour of qualifying reviews, duplicates,
failed starts and interventions per ten merged PRs. Compare the same contributor
mix before and after rollout. Keep a manual review of the first ready merges.
