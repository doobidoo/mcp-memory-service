# Docker Image Retention Policy

[Cleanup Docker Images](../.github/workflows/cleanup-images.yml) manages tags on
Docker Hub for `doobidoo/mcp-memory-service`. The job runs only in the canonical
GitHub repository. It deletes tags by name and leaves untagged manifests alone.

## Schedule and defaults

- Every Sunday at 02:00 UTC, the scheduled run applies the retention rules.
- Manual runs in GitHub Actions default to a preview (`dry_run=true`).
- Publishing a release does not trigger cleanup.

## Retention rules

| Tag group | Routine cleanup |
| --- | --- |
| `latest`, `slim`, `main`, `stable` | Always keep |
| Patch versions such as `14.1.10` and `14.1.10-slim` | Keep the five highest versions (`keep_versions`) |
| Floating minor versions such as `14.1` and `14.1-slim` | Keep the three highest versions (`keep_minor_floaters`) |
| All other tags, including major versions, build caches, SHA and test tags | Always keep |

Each group uses numeric version order. For example, `14.1.10` ranks above
`14.1.9`. A leading `v` and suffixes such as `-slim` and `-quality-cpu` share
the same version slot. If only `14.1.11-slim` exists, it still counts as
`14.1.11`. A version outside the retention window loses all its variants.
Tag age plays no part in selection.

## Preview a manual run

Run from the canonical repository on the default branch.

```sh
gh workflow run cleanup-images.yml -f dry_run=true -f keep_versions=5 -f keep_minor_floaters=3
```

Review each `[DRY RUN] would delete` line in the workflow log. Only set
`dry_run=false` after checking the candidates. Each run reads the current tag
list again, so a new release can change the selection.

## Explicit deletion

A nonempty `force_delete_tags` list **replaces routine cleanup** for that run.
Only the exact comma-separated tag names are candidates. This overrides every
retention rule, including protection for `latest`, `slim`, `main` and `stable`.
Duplicate names are processed once. Missing tags are skipped. To preview
removal of two test tags, run

```sh
gh workflow run cleanup-images.yml -f dry_run=true -f force_delete_tags=citest,citest-slim
```

## Failure handling

Both limits must be positive integers. Invalid limits or malformed tag lists
stop the run before deletion. Both previews and scheduled runs require the
`DOCKER_USERNAME` and `DOCKER_PASSWORD` secrets. Missing credentials,
authentication errors and failed deletions fail the job. Check the log before
retrying because earlier deletions may already have succeeded.
