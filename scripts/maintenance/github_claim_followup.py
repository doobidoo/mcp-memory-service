"""Read-only claim decisions for the triage digest.

A maintainer can post the exact draft below on the issue to start the two-day
reply window. A digest entry, quoted text or a contributor's copy cannot do so.
"""

from __future__ import annotations

import datetime as dt
import re

from scripts.ci.mark_claim_pending import (
    WITHDRAWAL,
    is_claim,
    is_claim_command,
    prose,
)

CLAIM_QUESTION = (
    "Are you still working on this? Please share an update or link your draft PR. "
    "<!-- claim-follow-up:v1 -->"
)
MANUAL = "review manually"
QUIET = dt.timedelta(days=3)
REPLY = dt.timedelta(days=2)


def review_reason(item: dict) -> str | None:
    """Flag ambiguous scope and ownership before checking for related PRs."""
    assignees = item["assignees"]
    labels = {label["name"].casefold() for label in item["labels"]}
    if "claim-pending" in labels:
        return f"{MANUAL} (possible takeover)"
    if (
        len(assignees) != 1
        or "rfc" in labels
        or re.search(r"\brfc\b", item["title"], re.I)
    ):
        return MANUAL

    return None


def _assignment(history: list[dict], login: str) -> dt.datetime | None:
    assignments = [e for e in history if e["event"] == "assigned"]
    if len(assignments) != 1 or assignments[0]["assignee"]["login"] != login:
        return None
    if any(e["event"] in {"unassigned", "disconnected"} for e in history):
        return None
    return dt.datetime.fromisoformat(assignments[0]["created_at"])


def _linked_work(history: list[dict]) -> bool | None:
    """True for open PRs, False for no PR, None for ambiguous or partial work."""
    for event in history:
        if event["event"] == "connected":
            return None
        if event["event"] == "cross-referenced":
            source = event["source"]["issue"]
            if "pull_request" in source:
                return True if source["state"] == "open" else None
    return False


def _claimed(body: str, text: str) -> bool:
    return is_claim_command(body) or ("/claim" not in text.lower() and is_claim(text))


def _last_update(
    comments: list[dict], login: str, assigned: dt.datetime
) -> dt.datetime | None:
    """Find the latest contributor update on a confirmed, unwithdrawn claim."""
    last_update = assigned
    claimed = False
    for event in comments:
        if event["user"]["login"] != login:
            continue
        if event["updated_at"] != event["created_at"]:
            return None
        created = dt.datetime.fromisoformat(event["created_at"])
        body = event["body"]
        text = prose(body)
        if WITHDRAWAL.search(text):
            return None
        if created <= assigned and _claimed(body, text):
            claimed = True
        last_update = max(last_update, created)
    return last_update if claimed else None


def _question_action(
    comments: list[dict], last_update: dt.datetime, now: dt.datetime
) -> str | None:
    """Interpret maintainer comments since the latest contributor update."""
    question = None
    for event in comments:
        created = dt.datetime.fromisoformat(event["created_at"])
        if event["body"].strip() != CLAIM_QUESTION:
            if created >= last_update + QUIET:
                return MANUAL
            continue
        if created < last_update + QUIET or event["updated_at"] != event["created_at"]:
            return MANUAL
        question = created

    if question is None:
        return f"ask once on the issue — `{CLAIM_QUESTION}`"
    if now - question >= REPLY:
        return "decide whether to release the claim"
    return None


def _claim_deadline(
    comments: list[dict], login: str, assigned: dt.datetime,
    now: dt.datetime, maintainers: set[str],
) -> str | None:
    last_update = _last_update(comments, login, assigned)
    if last_update is None:
        return MANUAL
    if now - last_update < QUIET:
        return None
    questions = [
        c for c in comments
        if c["user"]["login"] in maintainers
        and dt.datetime.fromisoformat(c["created_at"]) > last_update
    ]
    return _question_action(questions, last_update, now)


def claim_action(
    item: dict, history: list[dict], now: dt.datetime, maintainers: set[str]
) -> str | None:
    """Check the history of a single-owner issue cleared by review_reason."""
    login = item["assignees"][0]["login"]
    assigned = _assignment(history, login)
    comments = [e for e in history if e["event"] == "commented"]
    if assigned is None or len(comments) != item["comments"]:
        return MANUAL
    linked = _linked_work(history)
    if linked is None:
        return MANUAL
    if linked:
        return None
    return _claim_deadline(comments, login, assigned, now, maintainers)
