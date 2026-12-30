#!/usr/bin/env python3
"""Daily maintainer triage digest against the GitHub API.

Replaces codeberg_triage_digest.py, which kept reporting on the frozen Codeberg
archive after development moved back to GitHub on 2026-09-05. The digest shape is
capped at 30 lines. Claim follow-up drafts are for manual posting on the issue.
Only an exact, unedited maintainer copy (including <!-- claim-follow-up:v1 -->)
starts the two-day reply window. No claims are assigned, removed or messaged.
In rotating mode only the digest threads are managed.

Issue numbers and logins are rendered as inline code so the daily comment neither
pings anyone nor adds a cross-reference to every listed issue. The digest always
goes to stdout. `--post` additionally comments it on the digest
issue, which is left out of every section so the digest never reports on itself.
Scheduled by .github/workflows/triage-digest.yml.

Reads the token from GITHUB_TOKEN or GH_TOKEN. Locally:
    GITHUB_TOKEN=$(gh auth token) scripts/maintenance/github_triage_digest.py

Usage:
    github_triage_digest.py                      # print, post nothing
    github_triage_digest.py --issue 1400 --post  # print and comment on #1400
    github_triage_digest.py --rotate --post     # scheduled publishing mode
    github_triage_digest.py --stale-days 21

Standard library only, so it runs on a bare runner with no install step.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
from pathlib import Path
import sys
import urllib.error
import urllib.request
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.maintenance.github_claim_followup import (
    CLAIM_QUESTION as CLAIM_QUESTION,
    MANUAL,
    claim_action,
    review_reason,
)

API = "https://api.github.com"
REPO = os.environ.get("GITHUB_REPOSITORY", "doobidoo/mcp-memory-service")
MAINTAINERS = {"doobidoo"}
MAX_LINES = 30
PER_PAGE = 100
MAX_PAGES = 5
DIGEST_LABEL = "triage-digest"
DIGEST_TITLE = "Maintainer triage digest"
DIGEST_LIMIT = 15
BOT = "github-actions[bot]"

# Cap on the per-issue comment lookups the stale filter is allowed to make, so a
# large backlog cannot turn one digest into hundreds of API calls.
STALE_LOOKUP_CAP = 20
CLAIM_LOOKUP_CAP = 10

Get = Callable[[str], Any]


def resolve_token() -> str:
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value.strip()
    sys.exit("No token in the environment. Set GITHUB_TOKEN or GH_TOKEN "
             "(locally: GITHUB_TOKEN=$(gh auth token)).")


def make_api(token: str) -> Callable[..., Any]:
    def api(path: str, method: str = "GET", body: dict | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"{API}/repos/{REPO}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            # Never echo the request headers here -- they carry the token.
            detail = exc.read().decode("utf-8", "replace")[:300]
            sys.exit(f"GitHub API {method} {path} failed: HTTP {exc.code} {detail}")
    return api


def get_all(get: Get, path: str) -> list[dict]:
    """Follow page numbers until a short page, up to MAX_PAGES."""
    items: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        batch = get(f"{path}&per_page={PER_PAGE}&page={page}")
        if not isinstance(batch, list):
            sys.exit("Incomplete GitHub listing. Cannot build a reliable digest.")
        items.extend(batch)
        if len(batch) < PER_PAGE:
            break
    return items


def parse(stamp: str) -> dt.datetime:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def maintainer_spoke_last(item: dict, get: Get) -> bool:
    """True when the maintainer wrote the most recent comment on this issue.

    The issue's `user` is the author, not the last commenter, so it answers a
    different question. GitHub returns comments oldest first, so read the last
    page. An issue with no comments has only its author's words on it, so the
    author counts as the last speaker: a maintainer's own tracker is not
    waiting on the maintainer.
    """
    count = item.get("comments", 0)
    if not count:
        return (item.get("user") or {}).get("login") in MAINTAINERS
    last_page = (count + PER_PAGE - 1) // PER_PAGE
    comments = get(f"/issues/{item['number']}/comments?per_page={PER_PAGE}&page={last_page}") or []
    if not comments:
        return False
    return (comments[-1].get("user") or {}).get("login") in MAINTAINERS


def daily_window(items: list[dict], cap: int, now: dt.datetime) -> list[dict]:
    """Walk the sorted candidates in consecutive daily blocks without a cursor."""
    if len(items) <= cap:
        return items
    start = now.date().toordinal() * cap % len(items)
    return (items[start:] + items[:start])[:cap]


def _claim_candidates(issues: list[dict]) -> list[dict]:
    def contributor(user: dict) -> bool:
        return user["login"] not in MAINTAINERS and not user["login"].endswith("[bot]")

    return sorted(
        (item for item in issues if any(map(contributor, item.get("assignees") or []))),
        key=lambda item: item["number"],
    )


def _referenced_issues(pulls: list[dict]) -> set[int]:
    # A bare #N must not be the suffix of a foreign owner/repo#N reference.
    repo = re.escape(REPO)
    local = re.compile(
        rf"(?<![\w./-])(?:#|{repo}#|https?://github\.com/{repo}/issues/)"
        r"([0-9]{1,10})\b",
        re.IGNORECASE,
    )
    return {
        int(number)
        for pr in pulls
        for number in local.findall(pr.get("body") or "")
    }


def _check_claim(
    get: Get, item: dict, now: dt.datetime, referenced: set[int], truncated: bool
) -> str | None:
    # An existing PR cannot settle who should own an issue.
    if reason := review_reason(item):
        return reason
    number = item["number"]
    if number in referenced:
        return None
    if truncated:
        return MANUAL
    try:
        events = get(f"/issues/{number}/timeline?per_page={PER_PAGE}")
        if not isinstance(events, list) or len(events) >= PER_PAGE:
            return MANUAL
        return claim_action(item, events, now, MAINTAINERS)
    except (SystemExit, OSError, KeyError, TypeError, ValueError):
        # make_api exits on HTTP errors. Do not log the response body
        # or turn unavailable history into an overdue claim.
        return MANUAL


def claim_followups(
    get: Get, issues: list[dict], pulls: list[dict], now: dt.datetime, truncated: bool
) -> tuple[list[dict], int]:
    """Check one bounded issue timeline per candidate, including PR references."""
    candidates = _claim_candidates(issues)
    selected = daily_window(candidates, CLAIM_LOOKUP_CAP, now)
    referenced = _referenced_issues(pulls)
    actions = []
    for item in selected:
        action = _check_claim(get, item, now, referenced, truncated)
        if action:
            actions.append({"number": item["number"], "action": action})
    return actions, len(candidates) - len(selected)


def _split_issues(
    raw: list[dict], digest_issue: int | None, rotate: bool
) -> tuple[list[dict], list[dict]]:
    # The issues endpoint returns pull requests too.
    issues, threads = [], []
    for item in raw:
        if "pull_request" in item or item["number"] == digest_issue:
            continue
        if rotate and is_digest_thread(item):
            threads.append(item)
        else:
            issues.append(item)
    return issues, threads


def _stale_issues(
    get: Get, issues: list[dict], claims: list[dict], now: dt.datetime, stale_days: int
) -> tuple[list[dict], int]:
    claim_numbers = {item["number"] for item in claims}
    aged = sorted(
        (i for i in issues if (now - parse(i["updated_at"])).days >= stale_days
         and i["number"] not in claim_numbers),
        key=lambda i: (i["updated_at"], i["number"]),
    )
    checked = daily_window(aged, STALE_LOOKUP_CAP, now)
    stale = [item for item in checked if not maintainer_spoke_last(item, get)]
    return stale, len(aged) - len(checked)


def _recent(items: list[dict], since: dt.datetime) -> list[dict]:
    return [i for i in items if parse(i["created_at"]) >= since]


def collect(get: Get, stale_days: int, now: dt.datetime,
            digest_issue: int | None = None, *, rotate: bool = False) -> dict[str, Any]:
    """Collect public triage items, keeping the per-issue lookups bounded."""
    day_ago = now - dt.timedelta(days=1)
    raw_issues = get_all(get, "/issues?state=open")
    pulls = get_all(get, "/pulls?state=open")
    # get_all stops at MAX_PAGES; a full last page means there may be more.
    capped = PER_PAGE * MAX_PAGES
    truncated = len(raw_issues) >= capped or len(pulls) >= capped
    issues, threads = _split_issues(raw_issues, digest_issue, rotate)
    claims, unchecked = claim_followups(get, issues, pulls, now, truncated)
    stale, stale_unchecked = _stale_issues(get, issues, claims, now, stale_days)

    return {
        "claims": claims,
        "claims_unchecked": unchecked,
        "new_issues": _recent(issues, day_ago),
        "new_pulls": _recent(pulls, day_ago),
        "stale": stale,
        "stale_unchecked": stale_unchecked,
        "unlabelled": [i for i in issues if not i.get("labels")],
        "open_pulls": pulls,
        "open_issues": issues,
        "threads": threads,
        "truncated": truncated,
    }


def ref(item: dict) -> str:
    """Issue number as inline code.

    A bare #N in a daily comment adds a "mentioned this issue" event to that
    issue's timeline every day, and a bare @login notifies the person every day.
    Inline code renders neither as a link, so the digest stays silent.
    """
    return f"`#{item['number']}`"


def title(item: dict, width: int) -> str:
    """Issue title with mentions and references defused.

    Titles quote other issues and people ("closes #1146", "reported by @x", or a
    full issue URL). A zero-width space after '@', '#' and ':' keeps the text
    readable and stops GitHub from linking or cross-referencing it.
    """
    text = item["title"][:width]
    for token in ("@", "#", ":"):
        text = text.replace(token, token + "\u200b")
    return text


def render(data: dict[str, Any], stale_days: int, now: dt.datetime) -> str:
    lines = [f"### Triage digest — {now:%Y-%m-%d %H:%M} UTC", ""]
    if data.get("truncated"):
        # Same rule as the stale cap: a silent limit reads as "that was everything".
        lines += [f"_Listing capped at {PER_PAGE * MAX_PAGES} items per endpoint; "
                  "counts and sections are partial._", ""]

    # Sections are laid out inside the line budget instead of cut afterwards: a
    # cut after the fact can strand a header without its items or drop the footer.
    # Two lines stay reserved, one for the "no room" note and one for the footer.
    budget = MAX_LINES - 2
    dropped: list[str] = []

    # The review report already applies the reminder markers. Show the most
    # specific action first. Keep omitted PRs eligible for the open PR list.
    seen: set[int] = set()

    def section(name: str, items: list[dict], cap: int, fmt) -> None:
        items = [item for item in items if item["number"] not in seen]
        if not items:
            return
        room = budget - len(lines) - 2          # minus header and trailing blank
        shown = min(cap, len(items), room)
        if shown < len(items):
            shown = min(shown, room - 1)        # keep a line for "... and N more"
        if shown < 1:
            dropped.append(name)
            return
        lines.append(f"**{name}** ({len(items)})")
        for item in items[:shown]:
            lines.append(fmt(item))
            seen.add(item["number"])
        if shown < len(items):
            lines.append(f"- ... and {len(items) - shown} more not listed")
        lines.append("")

    def note(name: str, text: str) -> None:
        if budget - len(lines) < 2:
            dropped.append(name)
            return
        lines.extend([text, ""])

    section("Ready for maintainer takeover", data.get("takeover", []), 5,
            lambda p: f"- {ref(p)} {title(p, 72)}")
    section("Review threads awaiting reviewer reply", data.get("waiting_reviewer", []), 5,
            lambda p: f"- {ref(p)} {title(p, 64)} — "
            f"[thread]({p['threads'][0]}) ({len(p['threads'])} open)")
    section("Claim follow-up", data.get("claims", []), CLAIM_LOOKUP_CAP,
            lambda i: f"- {ref(i)} {i['action']}")
    if count := data.get("claims_unchecked"):
        noun = "history" if count == 1 else "histories"
        note("claim lookup cap", f"_{count} claim {noun} unchecked (daily cap)._")
    section("New in the last 24h", data["new_issues"] + data["new_pulls"], 6,
            lambda i: f"- {ref(i)} {title(i, 72)} — `{i['user']['login']}`")
    section(f"Quiet {stale_days}+ days, awaiting my reply", data["stale"], 6,
            lambda i: f"- {ref(i)} {title(i, 72)}")
    if data["stale_unchecked"]:
        # Say what was skipped. A silent cap reads as "nothing else was stale".
        note("stale lookup cap",
             f"_{data['stale_unchecked']} further aged item(s) not checked this run "
             f"(lookup cap {STALE_LOOKUP_CAP})._")
    section("Open PRs", data["open_pulls"], 5,
            lambda p: f"- {ref(p)} {title(p, 72)} — `{p['user']['login']}`")
    section("Unlabelled", data["unlabelled"], 4,
            lambda i: f"- {ref(i)} {title(i, 64)}")

    if dropped:
        lines.append(f"_No room in {MAX_LINES} lines for: {', '.join(dropped)}._")
    lines.append(
        f"_{len(data['open_issues'])} open issues, {len(data['open_pulls'])} open PRs. "
        "No action was taken automatically._"
    )
    return "\n".join(lines)


def is_digest_thread(item: dict) -> bool:
    """Recognize labelled threads and the original maintainer-owned digest."""
    if "pull_request" in item or item["title"] != DIGEST_TITLE:
        return False
    labels = {label["name"] for label in item["labels"]}
    author = item["user"]["login"]
    if author in MAINTAINERS and {"housekeeping", "automated"} <= labels:
        return True
    return author == BOT and DIGEST_LABEL in labels


def post_rotating(api: Callable[..., Any], threads: list[dict], digest: str) -> None:
    """Publish before retiring the predecessor, resuming interrupted rotations."""
    threads = sorted(threads, key=lambda issue: issue["number"])
    old = threads[0] if threads else None
    current = threads[-1] if threads else None
    previous = f"Previous digest: #{old['number']}" if old else ""
    if len(threads) > 1 and (
        len(threads) != 2 or previous not in (current.get("body") or "").splitlines()
    ):
        sys.exit("Ambiguous digest threads. Check open issues before retrying.")

    reports = 0
    linked = False
    if old:
        # On retry the continuation link may be well past the last report.
        resuming = current != old
        link = f"Continued in #{current['number']}."
        page = 1
        while True:
            batch = api(
                f"/issues/{old['number']}/comments?sort=created"
                f"&per_page={PER_PAGE}&page={page}"
            )
            for comment in batch:
                if (comment.get("user") or {}).get("login") != BOT:
                    continue
                body = comment["body"]
                if body.startswith("### Triage digest — "):
                    reports += 1
                if resuming and body == link:
                    linked = True
            if len(batch) < PER_PAGE:
                break
            if linked or (not resuming and reports >= DIGEST_LIMIT):
                break
            page += 1
    full = reports >= DIGEST_LIMIT
    if current is None or (current == old and full):
        labels = {label["name"] for label in old["labels"]} if old else {
            "housekeeping", "automated"
        }
        labels.add(DIGEST_LABEL)
        body = (
            "Daily maintainer triage snapshots. Please discuss individual items "
            f"on their own issues. This thread rotates after {DIGEST_LIMIT} digests."
        )
        if previous:
            body += f"\n\n{previous}"
        current = api("/issues", method="POST", body={
            "title": DIGEST_TITLE, "labels": sorted(labels), "body": body,
        })
        if DIGEST_LABEL not in {label["name"] for label in current["labels"]}:
            sys.exit("Successor is missing the digest label. Check issue permissions.")

    number = current["number"]
    api(f"/issues/{number}/comments", method="POST", body={"body": digest})
    if old and old["number"] != number:
        path = f"/issues/{old['number']}"
        link = f"Continued in #{number}."
        if not linked:
            api(f"{path}/comments", method="POST", body={"body": link})
        api(path, method="PATCH", body={"state": "closed"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--rotate", action="store_true",
                        help="discover the active digest and rotate after 15 posts")
    target.add_argument("--issue", type=int, help="digest issue: excluded from the report, "
                    "and the one --post comments on")
    ap.add_argument("--stale-days", type=int, default=14)
    ap.add_argument("--post", action="store_true",
                    help="publish to --issue or --rotate; without this it only prints")
    ap.add_argument("--review-report", type=Path,
                    help="JSON output from github_review_reminders.py")
    args = ap.parse_args()
    if args.post and args.issue is None and not args.rotate:
        ap.error("--post needs --issue or --rotate")

    api = make_api(resolve_token())
    now = dt.datetime.now(dt.timezone.utc)
    data = collect(api, args.stale_days, now, args.issue, rotate=args.rotate)
    if args.review_report:
        review = json.loads(args.review_report.read_text())
        data["waiting_reviewer"] = review["waiting_reviewer"]
        data["takeover"] = review.get("takeover", [])
    digest = render(data, args.stale_days, now)
    # Print before posting, so a failed post still leaves the digest in the run log.
    print(digest, flush=True)

    if not args.post:
        print("\n[info] dry run — nothing posted. Pass --post to comment.", file=sys.stderr)
        return 0

    if args.rotate:
        if data["truncated"]:
            sys.exit("Incomplete scan. Cannot safely identify the active digest.")
        labels = get_all(api, "/labels?")
        if not any(label["name"] == DIGEST_LABEL for label in labels):
            api("/labels", method="POST", body={
                "name": DIGEST_LABEL, "color": "0E8A16",
                "description": "Maintainer triage digest threads",
            })
        post_rotating(api, data["threads"], digest)
        return 0

    api(f"/issues/{args.issue}/comments", method="POST", body={"body": digest})
    print(f"[info] posted digest to issue #{args.issue}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
