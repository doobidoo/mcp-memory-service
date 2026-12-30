#!/usr/bin/env python3
"""Read GitHub metadata and deduplicate ORCA event and scheduled reviews.

Install in the Maintainer bot's scripts folder. Only local state is written.
'check' exits 0 for work, 1 for idle, 2 on error. 'health' exits 0 for gaps.
"""

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import time

REPO = "doobidoo/mcp-memory-service"
GREPTILE = 165735046
TTL = 3600
Key = tuple[int, str, int]
STATE = Path.home() / ".orca/bots/maintainer/maintenance-state"


def pages(path: str) -> list[dict]:
    """Read every page of a fixed repository endpoint with no mutations."""
    gh = shutil.which("gh") or "/opt/homebrew/bin/gh"
    data = subprocess.check_output(
        [gh, "api", "--hostname", "github.com", "--paginate", "--slurp",
         f"repos/{REPO}/{path}"],
        timeout=30, stderr=subprocess.PIPE,
    )
    return [item for page in json.loads(data) for item in page]


def _latest(number: int, head: str) -> int:
    return max((
            int(r["id"]) for r in pages(f"pulls/{number}/reviews?per_page=100")
            if (r.get("user") or {}).get("id") == GREPTILE
            and r.get("commit_id") == head
            and r["state"] in {"APPROVED", "COMMENTED", "CHANGES_REQUESTED"}
        ), default=0)


def scan() -> list[Key]:
    """Select the latest submitted Greptile review on each live main PR."""
    ready = []
    for pr in pages("pulls?base=main&state=open&per_page=100"):
        if pr["draft"] or any(t["name"] == "deferred" for t in pr["labels"]):
            continue
        number, head = int(pr["number"]), pr["head"]["sha"]
        if not re.fullmatch("[0-9a-f]{40}", head):
            raise ValueError("Invalid head")
        latest = _latest(number, head)
        if latest:
            ready.append((number, head, latest))
    return ready


def reserve(
    db: sqlite3.Connection, keys: list[Key], now: int, *, peek: bool = False
) -> list[tuple[int, str, int, str]]:
    """Lease each review once, retrying abandoned work after an hour."""
    work = []
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS reviews (
            number INTEGER, head TEXT, review INTEGER, token TEXT UNIQUE,
            expires INTEGER, done INTEGER, PRIMARY KEY(number, head, review))""")
        for key in keys:
            row = db.execute(
                "SELECT 1 FROM reviews WHERE number=? AND head=? AND review=? "
                "AND (done=1 OR expires>?)", (*key, now)
            ).fetchone()
            if row:
                continue
            token = secrets.token_hex(16)
            if not peek:
                db.execute(
                    "INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,0)",
                    (*key, token, now + TTL),
                )
            work.append((*key, token))
    return work


def confirm(db: sqlite3.Connection, token: str, keys: list[Key]) -> bool:
    """Acknowledge a finished report only for a still-current review."""
    with db:
        for key in keys:
            result = db.execute(
                "UPDATE reviews SET done=1 WHERE number=? AND head=? "
                "AND review=? AND token=? AND done=0", (*key, token)
            )
            if result.rowcount:
                return True
    return False


def _track_delivery(db: sqlite3.Connection, keys: list[Key], now: int, root: Path) -> None:
    # Track age independently of the expiring lease and of precheck success.
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS pending (
            number INTEGER, head TEXT, review INTEGER, since INTEGER,
            PRIMARY KEY(number, head, review))""")
        db.executemany("INSERT OR IGNORE INTO pending VALUES(?,?,?,?)",
                       [(*key, now) for key in keys])
        db.execute("""DELETE FROM pending WHERE EXISTS (
            SELECT 1 FROM reviews r WHERE r.number=pending.number AND
            r.head=pending.head AND r.review=pending.review AND r.done=1)""")
        active = set(keys)
        outstanding = list(db.execute("SELECT * FROM pending"))
        stale = [tuple(r[:3]) for r in outstanding if r[:3] not in active]
        db.executemany("DELETE FROM pending WHERE number=? AND head=? AND review=?", stale)
        marker = root / "review-overdue"
        if any(r[:3] in active and now - r[3] >= TTL for r in outstanding):
            marker.touch(mode=0o600)
        else:
            marker.unlink(missing_ok=True)


def _deliver(args: argparse.Namespace, root: Path, keys: list[Key]) -> int:
    now = int(time.time())
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with sqlite3.connect(root / "reviews.sqlite") as db:
        if args.action == "ack":
            if args.token and confirm(db, args.token, keys):
                _track_delivery(db, keys, now, root)
                return 0
            print("Stale review or invalid reservation", file=sys.stderr)
            return 1
        work = reserve(db, keys, now, peek=args.action == "check")
        _track_delivery(db, keys, now, root)
        (root / "last-success").touch(mode=0o600)
        (root / "last-error").unlink(missing_ok=True)
        if args.action == "take":
            print(json.dumps(work))
        return 0 if work else 1


def _check(args: argparse.Namespace, root: Path) -> int:
    if args.action == "claims":
        issues = pages("issues?labels=claim-pending&state=open&per_page=100")
        return 0 if any("pull_request" not in i and i["assignees"] == []
                        for i in issues) else 1
    keys = scan()
    if args.action == "preview":
        print(json.dumps(keys))
        return 0
    return _deliver(args, root, keys)


def _health(root: Path) -> int:
    stamp = root / "last-success"
    if (root / "last-error").exists() or not stamp.exists() or time.time() - stamp.stat().st_mtime > 2 * TTL:
        print("Last PR scan failed or no successful scan for two hours")
        return 0
    return int(not (root / "review-overdue").exists())


def main(argv: list[str] | None = None, root: Path = STATE) -> int:
    """Check, take or confirm work. Keep errors out of the empty-queue path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[
        "check", "take", "ack", "health", "preview", "claims"
    ])
    parser.add_argument("token", nargs="?")
    args = parser.parse_args(argv)
    if args.action == "health":
        return _health(root)
    try:
        return _check(args, root)
    except (OSError, subprocess.SubprocessError, sqlite3.Error,
            KeyError, ValueError, TypeError) as exc:
        if args.action not in {"preview", "claims"} and root.is_dir():
            (root / "last-error").touch(mode=0o600)
        print(f"Review scan failed ({type(exc).__name__})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
