#!/usr/bin/env python3
"""Check a reserved PR head for a possible Greptile fragment rename."""

import argparse
from dataclasses import asdict, dataclass
import json
import re
import shutil
import subprocess
import sys


REPO = "doobidoo/mcp-memory-service"
GREPTILE = "BOT_kgDOCeDqhg"
HOLD = {"no-issue", "deferred", "unclaimed", "do-not-merge", "skip-changelog"}
FRAGMENT = re.compile(
    r"changelog\.d/([a-zA-Z][a-zA-Z0-9_-]{0,100})\.(added|fixed|internal|removed)\.md"
)
QUERY = """
query($number: Int!, $tree: String!) {
  repository(owner: "doobidoo", name: "mcp-memory-service") {
    pullRequest(number: $number) {
      number state isDraft baseRefName headRefName headRefOid maintainerCanModify
      headRepository {nameWithOwner defaultBranchRef {name}}
      labels(first: 50) {totalCount nodes {name}}
      files(first: 100) {totalCount nodes {path changeType}}
      reviewThreads(first: 100) {totalCount nodes {
        id isOutdated isResolved path
        comments(first: 2) {totalCount nodes {
          author {login ... on Bot {id}} commit {oid} bodyText url
        }}
      }}
    }
    object(expression: $tree) {... on Tree {entries {name mode oid}}}
  }
}
"""


@dataclass(frozen=True)
class Rename:
    """One exact source blob on a specific PR head and review thread."""

    number: int
    head: str
    source: str
    target: str
    blob: str
    thread: str
    url: str


def _complete(page: dict) -> bool:
    return page["totalCount"] == len(page["nodes"]) and all(page["nodes"])


def _editable_branch(pr: dict) -> bool:
    repo = pr.get("headRepository") or {}
    default = (repo.get("defaultBranchRef") or {}).get("name")
    return (
        bool(default) and pr["headRefName"] not in {default, "main"}
        and (repo["nameWithOwner"] == REPO or pr["maintainerCanModify"])
    )


def _eligible(pr: dict, number: int, head: str) -> bool:
    return (
        pr["number"] == number and pr["headRefOid"] == head
        and pr["state"] == "OPEN" and pr["baseRefName"] == "main"
        and not pr["isDraft"] and _editable_branch(pr)
        and all(_complete(pr[k]) for k in ("labels", "files", "reviewThreads"))
    )


def _source(pr: dict) -> str | None:
    if any(label["name"].lower() in HOLD for label in pr["labels"]["nodes"]):
        return None
    fragments = [
        f for f in pr["files"]["nodes"] if f["path"].startswith("changelog.d/")
    ]
    if len(fragments) != 1 or fragments[0]["changeType"] != "ADDED":
        return None
    return fragments[0]["path"]


def _finding(pr: dict, source: str, target: str) -> tuple[str, str] | None:
    threads = [t for t in pr["reviewThreads"]["nodes"] if t["path"] == source]
    if len(threads) != 1:
        return None
    thread = threads[0]
    comments = thread["comments"]
    if thread["isResolved"] or thread["isOutdated"]:
        return None
    if (comments["totalCount"], len(comments["nodes"])) != (1, 1):
        return None
    comment = comments["nodes"][0]
    if _matches(comment, pr["headRefOid"], source, target):
        return thread["id"], comment["url"]
    return None


def _matches(comment: dict, head: str, source: str, target: str) -> bool:
    if (comment.get("author") or {}).get("id") != GREPTILE:
        return False
    if (comment.get("commit") or {}).get("oid") != head:
        return False
    text = comment["bodyText"].split("\nContext Used:", 1)[0].strip()
    # Restrict proposals to the filename-only finding. Leave mixed requests alone.
    return bool(re.fullmatch(
        r"Fragment lacks its PR number\s+(?:changelog\.d/)?"
        + re.escape(source.split("/")[1])
        + r" uses a descriptive name, but AGENTS\.md requires "
        r"changelog\.d/<number>\.<category>\.md, with the PR or issue number\. "
        r"Rename it to (?:changelog\.d/)?"
        + re.escape(target.split("/")[1])
        + r"(?: before merging to satisfy that requirement)?\.?",
        text,
    ))


def _blob(tree: dict, source: str, target: str) -> str | None:
    entries = {e["name"]: e for e in tree["entries"]}
    if target.split("/")[1] in entries:
        return None
    entry = entries.get(source.split("/")[1])
    if not entry or entry["mode"] != 0o100644:
        return None
    return entry["oid"]


def plan(snapshot: dict, number: int, head: str) -> Rename | None:
    """Derive both filenames from repository metadata, never from a suggestion."""
    pr = snapshot["pullRequest"]
    if not _eligible(pr, number, head):
        return None
    source = _source(pr)
    match = FRAGMENT.fullmatch(source or "")
    if not match or not snapshot.get("object"):
        return None
    target = f"changelog.d/{number}.{match[2]}.md"
    blob = _blob(snapshot["object"], source, target)
    finding = _finding(pr, source, target)
    if not blob or not finding:
        return None
    return Rename(number, head, source, target, blob, *finding)


def inspect(number: int, head: str) -> Rename | None:
    """Read the PR and its changelog tree without fetching the contributor branch."""
    if number < 1 or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Invalid PR or commit")
    result = json.loads(subprocess.check_output([
        shutil.which("gh") or "/opt/homebrew/bin/gh", "api", "--hostname", "github.com",
        "graphql", "-f", f"query={QUERY}", "-F", f"number={number}",
        "-f", f"tree={head}:changelog.d",
    ], stderr=subprocess.PIPE, timeout=30))
    if result.get("errors"):
        raise ValueError("Incomplete response")
    return plan(result["data"]["repository"], number, head)


def main() -> int:
    """Print a proposed rename or null. Return 2 if inspection fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("head")
    args = parser.parse_args()
    try:
        proposal = inspect(args.number, args.head)
    except (KeyError, ValueError, TypeError, OSError, subprocess.SubprocessError):
        print("Fragment review unavailable", file=sys.stderr)
        return 2
    print(json.dumps(asdict(proposal) if proposal else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
