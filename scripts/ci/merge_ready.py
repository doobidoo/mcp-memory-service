#!/usr/bin/env python3
"""Squash at most one ready main PR with maintainer approval on its exact head.

Read-only unless --apply is explicit. This is separate from the queue for PRs
that already have a GitHub auto-merge request. Never update branches here.
"""

import argparse
import json
import subprocess
import sys

REPO = "doobidoo/mcp-memory-service"
OWNER = "doobidoo"
# GitHub node IDs for the review author and the app that owns the check suite.
GREPTILE_BOT = "BOT_kgDOCeDqhg"
GREPTILE_APP = "A_kwHOCFqEf84ADT0_"
QUERY = """
query($number: Int!) {
  repository(owner:"doobidoo",name:"mcp-memory-service") {
    pullRequest(number:$number) {
      number state baseRefName headRefOid author {login} isDraft
      mergeStateStatus mergeable reviewDecision autoMergeRequest {enabledAt}
      labels(first:100) { totalCount nodes {name} }
      latestOpinionatedReviews(first:100) {
        totalCount nodes {author {login ... on Bot {id}} state submittedAt commit {oid}}
      }
      reviewThreads(first:100) { totalCount nodes {
        isResolved comments(first:30) {
          totalCount nodes {author {login} bodyText createdAt}
        }
      }}
      commits(last:1) {nodes {commit {oid statusCheckRollup {
        contexts(first:100) {totalCount nodes {
          ... on CheckRun {
            name status conclusion checkSuite {app {id} commit {oid}}
          }
          ... on StatusContext {context state}
        }}
      }}}}
    }
  }
}
"""


def gh(*args: str) -> dict | list:
    """Use the workflow's GitHub App identity, without any admin bypass."""
    return json.loads(subprocess.check_output(
        ["gh", "api", "--hostname", "github.com", *args], timeout=30,
        stderr=subprocess.PIPE,
    ))


def read_pr(number: int) -> dict:
    """Bind checks to the head commit, never to the temporary merge commit."""
    result = gh("graphql", "-f", f"query={QUERY}", "-F", f"number={number}")
    if result.get("errors"):
        raise ValueError("Incomplete graph response")
    pr = result["data"]["repository"]["pullRequest"]
    commit = pr.pop("commits")["nodes"][0]["commit"]
    if commit["oid"] != pr["headRefOid"]:
        raise ValueError("Head changed while reading")
    pr["statusCheckRollup"] = commit["statusCheckRollup"]
    return pr


def complete(page: dict) -> bool:
    """Conservatively leave oversized or incomplete records for manual review."""
    return len(page["nodes"]) == page["totalCount"] and all(page["nodes"])


def login(item: dict) -> str:
    """Return an account identifier, treating deleted authors as unknown."""
    return (item.get("author") or {}).get("login", "")


def _eligibility(pr: dict) -> str | None:
    if pr["state"] != "OPEN" or pr["baseRefName"] != "main" or pr["isDraft"]:
        return "not an open main PR ready for review"
    if not login(pr) or login(pr) == OWNER:
        return "explicit maintainer action required"
    if pr["autoMergeRequest"]:
        return "already queued"
    return None


def _held(labels: dict) -> bool:
    holds = {"deferred", "unclaimed", "no-issue", "do-not-merge"}
    return not complete(labels) or any(
        label["name"].lower() in holds for label in labels["nodes"]
    )


def _greptile_passed(pr: dict) -> bool:
    # A matching name, a commit status or a skipped run cannot attest a review.
    rollup = pr["statusCheckRollup"]
    if not rollup or not complete(rollup["contexts"]):
        return False
    for check in rollup["contexts"]["nodes"]:
        match check:
            case {
                "name": "Greptile Review", "status": "COMPLETED",
                "conclusion": "SUCCESS",
                "checkSuite": {"app": {"id": app}, "commit": {"oid": head}},
            } if app == GREPTILE_APP and head == pr["headRefOid"]:
                return True
    return False


def _trusted_review(
    pr: dict, approvals: list[dict], *, preview: bool
) -> dict | None:
    trusted = [review for review in approvals if login(review) == OWNER]
    if preview and _greptile_passed(pr):
        trusted.extend(
            review for review in approvals
            if (review.get("author") or {}).get("id") == GREPTILE_BOT
        )
    # GitHub returns submittedAt in UTC, independently of the review list order.
    return max(trusted, key=lambda r: r.get("submittedAt", ""), default=None)


def _approval(pr: dict, *, preview: bool) -> dict | None:
    reviews = pr["latestOpinionatedReviews"]
    if pr["reviewDecision"] != "APPROVED" or not complete(reviews):
        return None
    approvals = []
    for review in reviews["nodes"]:
        if review["state"] == "CHANGES_REQUESTED":
            return None
        if review["state"] != "APPROVED":
            continue
        if (review["commit"] or {}).get("oid") == pr["headRefOid"]:
            approvals.append(review)
    return _trusted_review(pr, approvals, preview=preview)


def _complete_comments(comments: dict) -> bool:
    return bool(comments["nodes"]) and complete(comments)


def _answered(comments: dict, author: str, approval: dict) -> bool:
    # The qualifying approval must cover the last Greptile exchange.
    if not _complete_comments(comments):
        return False
    pending = False
    for comment in comments["nodes"]:
        if login(comment) == "greptile-apps":
            pending = True
        elif pending and login(comment) in {OWNER, author}:
            text = comment["bodyText"].strip().casefold().rstrip(".!")
            if text in {"", "ok", "done", "fixed", "thanks", "resolved"}:
                continue
            if comment["createdAt"] > approval["submittedAt"]:
                return False
            pending = False
    return not pending


def _discussion(pr: dict, *, preview: bool) -> str | None:
    approval = _approval(pr, preview=preview)
    if not approval:
        return "need maintainer approval on this head"
    threads = pr["reviewThreads"]
    if not complete(threads):
        return "incomplete thread list"
    for thread in threads["nodes"]:
        if not thread["isResolved"]:
            return "open thread"
        if not _answered(thread["comments"], login(pr), approval):
            return "Greptile exchange needs maintainer review"
    return None


def _successful(check: dict) -> str | None:
    if "name" in check:
        if check["status"] == "COMPLETED" and check["conclusion"] in {
            "SUCCESS", "SKIPPED", "NEUTRAL"
        }:
            return check["name"]
    elif check["state"] == "SUCCESS":
        return check["context"]
    return None


def _checks(pr: dict, required: set[str]) -> str | None:
    rollup = pr["statusCheckRollup"]
    if not required or not rollup or not complete(rollup["contexts"]):
        return "incomplete checks or rules"
    seen = {_successful(check) for check in rollup["contexts"]["nodes"]}
    if None in seen:
        return "pending or unsuccessful check"
    return None if required <= seen else "missing required checks"


def blocker(pr: dict, required: set[str], *, preview: bool = False) -> str | None:
    """Check the live policy by default. Only previews may count a bot review."""
    if reason := _eligibility(pr):
        return reason
    if _held(pr["labels"]):
        return "claim or hold label"
    if pr["mergeable"] != "MERGEABLE" or pr["mergeStateStatus"] != "CLEAN":
        return "GitHub has not confirmed a clean merge"
    return _discussion(pr, preview=preview) or _checks(pr, required)


def _preview(pr: dict, required: set[str], reason: str | None) -> str:
    if not reason:
        return "eligible (dry run)"
    if blocker(pr, required, preview=True) is None:
        return f"Greptile preview only ({reason})"
    return reason


def process(pr: dict, required: set[str], *, apply: bool) -> bool:
    """Revalidate immediately before the conditional squash. Never queue it."""
    number, head = pr["number"], pr["headRefOid"]
    reason = blocker(pr, required)
    if not apply:
        print(f"#{number} {head[:8]}: {_preview(pr, required, reason)}")
        return False
    if reason:
        print(f"#{number} {head[:8]}: {reason}")
        return False
    fresh = read_pr(number)
    if fresh["headRefOid"] != head or blocker(fresh, required):
        print(f"#{number}: eligibility changed")
        return False
    result = gh("-X", "PUT", f"repos/{REPO}/pulls/{number}/merge",
                "-f", f"sha={head}", "-f", "merge_method=squash")
    if result.get("merged") is not True:
        raise ValueError("Merge unconfirmed")
    print(f"#{number} {head[:8]}: merged")
    return True


def main() -> None:
    """Scan main PRs. A successful merge invalidates the remaining snapshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    rules = gh(f"repos/{REPO}/rules/branches/main")
    required = {c["context"] for r in rules if r["type"] == "required_status_checks"
                for c in r["parameters"]["required_status_checks"]}
    if not required:
        raise ValueError("Required checks missing")
    pages = gh("--paginate", "--slurp", f"repos/{REPO}/pulls?base=main&state=open&per_page=100")
    for page in pages:
        for item in page:
            if process(read_pr(item["number"]), required, apply=args.apply):
                return


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Ready merge stopped ({type(exc).__name__}). Verify GitHub before retry.")
