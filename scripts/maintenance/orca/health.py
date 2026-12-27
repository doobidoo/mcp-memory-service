#!/usr/bin/env python3
"""ORCA daily precheck and weekly security ledger. Only local state is written."""

import argparse
import fcntl
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urlencode
from uuid import uuid4
from zoneinfo import ZoneInfo

REPO = "doobidoo/mcp-memory-service"
BOTS = Path.home() / ".orca/bots"
STATE = BOTS / "maintainer/maintenance-state"
NOTE = BOTS / "security-check/memory/nachpruefung-2026-12-25.md"
ORCA = "/Applications/Orca.app/Contents/Resources/bin/orca"


def _json(*args: str) -> dict | list:
    return json.loads(subprocess.check_output(args, timeout=20, stderr=subprocess.PIPE))


def pages(path: str, field: str, **params: str) -> list[dict]:
    """Reject truncated results, including GitHub's 1,000-result search limit."""
    query = urlencode(dict(params, per_page=100))
    data = _json(shutil.which("gh") or "/opt/homebrew/bin/gh", "api",
                 "--hostname", "github.com", "--paginate", "--slurp", f"{path}?{query}")
    if not data:
        raise ValueError("No response from GitHub")
    return _validated_rows(data, field)


def _validated_rows(data: list[dict], field: str) -> list[dict]:
    rows = [r for page in data for r in page[field]]
    if (any(p.get("incomplete_results") or p["total_count"] != len(rows) for p in data)
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("Incomplete GitHub response")
    return rows


def _historical() -> set[int]:
    # Only the two dated follow-ups enumerate the fully read PRs.
    if NOTE.exists():
        groups = re.findall(r"^- (?:Selbst|Helfer) \(\d+\): ([#0-9, ]+)$",
                            NOTE.read_text(), re.M)
        numbers = {int(n) for g in groups for n in re.findall(r"#(\d+)", g)}
        if len(numbers) == 72 and not numbers.intersection({2072, 2223}):
            return numbers
    return set()


def _merges(state: dict, confirmed: list[int]) -> list[tuple[str, int]]:
    since = state.get("since", "2026-11-16")
    rows = pages("search/issues", "items",
                 q=f"repo:{REPO} is:pr is:merged base:main merged:>={since}")
    merges = sorted((r["pull_request"]["merged_at"], int(r["number"])) for r in rows)
    if not set(confirmed) <= {n for _, n in merges}:
        raise ValueError("Unknown merge")
    if state.get("through") and tuple(state["through"]) not in merges:
        raise ValueError("Missing previous watermark")
    return merges


def security(state: dict, confirmed: list[int]) -> dict:
    """List the oldest unverified merges. Advance only a contiguous verified prefix."""
    started = time.time()
    merges = _merges(state, confirmed)
    read = state.setdefault("read", {})
    verified = set(confirmed) | _historical()
    through, pending = _coverage(merges, read, verified)
    missing = [n for n in (2072, 2223) if str(n) not in read and n not in pending]
    if missing:
        # Missing historical rows must not silently close a known gap.
        pending.extend(missing)
        through = None
    if through:
        state["since"] = through[0][:10]  # Inclusive for timestamp ties.
    state.update(through=through, remaining=len(pending))
    if not pending:
        state["finished"] = started
    return {"through": through, "pending": pending[:20], "remaining": len(pending)}


def _coverage(
    merges: list[tuple[str, int]], read: dict, verified: set[int]
) -> tuple[list | None, list[int]]:
    through = None
    pending = []
    for stamp, n in merges:
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", stamp):
            raise ValueError("Invalid merge timestamp")
        if n in verified:
            read[str(n)] = stamp
        if read.get(str(n)) != stamp:
            pending.append(n)
        elif not pending:
            through = [stamp, n]
    return through, pending


def _schedule(now: datetime) -> tuple[datetime, datetime]:
    local = now.astimezone(ZoneInfo("Europe/Zurich")) - timedelta(hours=1)
    monday = local.replace(hour=9, minute=0, second=0, microsecond=0)
    monday -= timedelta(days=local.weekday())
    if monday > local:
        monday -= timedelta(days=7)
    claim = max(local.replace(hour=h, minute=0, second=0, microsecond=0)
                - timedelta(days=int(local.hour < h)) for h in (8, 11, 14, 17, 20))
    return monday, claim


def _latest(jobs: list[dict], runs: list[dict], prefix: str, due: datetime) -> dict:
    ids = {j["id"] for j in jobs if j["enabled"] and j["name"].startswith(prefix)}
    due_ms = due.timestamp() * 1000
    for run in runs:  # ORCA returns newest first.
        stamp = run.get("scheduledFor") or run.get("startedAt", 0)
        if run["automationId"] in ids and stamp >= due_ms:
            return run
    return {}


def _launch_issue(run: dict, *, claims: bool) -> str | None:
    status = run.get("status", "missed")
    if status == "completed":
        return None
    precheck = run.get("precheckResult") or {}
    if claims and status == "skipped_precheck" and precheck.get("exitCode") == 1:
        return None
    return status if status in ("missed", "dispatch_failed") else "failed"


def launches(jobs: list[dict], runs: list[dict], now: datetime, proof: float) -> dict:
    """Check the latest expected Zürich schedules with one hour for dispatch."""
    monday, claim = _schedule(now)
    issues = {}
    if proof < monday.timestamp():
        issues["proof"] = "overdue"
        security_run = _latest(jobs, runs, "Security check:", monday)
        if problem := _launch_issue(security_run, claims=False):
            issues["security"] = problem
    claim_run = _latest(jobs, runs, "Maintainer: Claims zuweisen", claim)
    if problem := _launch_issue(claim_run, claims=True):
        issues["claims"] = problem
    return issues


def _failed_maintenance(run: dict) -> bool:
    name = run["path"].split("/")[-1]
    weekly = name in ("links.yml", "cleanup-images.yml") and run["event"] == "schedule"
    tracked = name in ("dependabot-updates", "release.yml", "plugin-mirror.yml")
    return (weekly or tracked) and run["conclusion"] in (
        "failure", "timed_out", "action_required"
    )


def failed_runs(now: datetime, previous: tuple[int, ...] = ()) -> list[int]:
    """Collect recent failures by run ID. PR link checks are independent."""
    failed = set()
    for endpoint, params in [
        ("runs", {"event": "schedule"}), ("runs", {"event": "dynamic"}),
        ("workflows/release.yml/runs", {}), ("workflows/plugin-mirror.yml/runs", {}),
    ]:
        for run in pages(f"repos/{REPO}/actions/{endpoint}", "workflow_runs",
                         created=f">={(now - timedelta(days=8)).date()}", **params):
            if _failed_maintenance(run):
                failed.add(int(run["id"]))
    # Reruns retain their original creation time. Expiry is not recovery.
    for run_id in set(previous) - failed:
        run = _json(shutil.which("gh") or "/opt/homebrew/bin/gh", "api",
                    "--hostname", "github.com",
                    f"repos/{REPO}/actions/runs/{int(run_id)}")
        if run["conclusion"] != "success":
            failed.add(run_id)
    return sorted(failed)


def _review_issues(root: Path, now: datetime) -> dict:
    issues = {}
    stamp = root / "last-success"
    if ((root / "last-error").exists() or not stamp.exists()
            or now.timestamp() - stamp.stat().st_mtime > 7200):
        issues["reviews"] = "stale"
    if (root / "review-overdue").exists():
        issues["delivery"] = "overdue"
    return issues


def inspect_health(root: Path, ledger: dict, previous: tuple[int, ...] = ()) -> dict:
    """Combine ORCA launches, local proof and GitHub checks without reading PR code."""
    now = datetime.now(timezone.utc)
    jobs, runs = [
        _json(ORCA, "automations", cmd, "--environment", "local",
              "--json")["result"][key]
        for cmd, key in (("list", "automations"), ("runs", "runs"))
    ]
    issues = launches(jobs, runs, now, ledger.get("finished", 0))
    issues.update(_review_issues(root, now))
    gaps = [n for n in (2072, 2223) if str(n) not in ledger.get("read", {})]
    if gaps:
        issues["partial"] = gaps
    if ledger.get("remaining"):
        issues["unverified"] = ledger["remaining"]
    if failed := failed_runs(now, previous):
        issues["actions"] = failed
    return issues


def _save(path: Path, state: dict) -> None:
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(state))
    temp.replace(path)


def main(argv: list[str] | None = None, root: Path = STATE) -> int:
    """Exit 0 for work, 1 for idle, 2 for an unverified check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("check", "show", "ack", "pending", "confirm")
    )
    parser.add_argument("prs", type=int, nargs="*")
    parser.add_argument("--report-id")
    args = parser.parse_args(argv)
    if (args.report_id is not None) != (args.action == "ack") or args.report_id == "":
        parser.error("Only ack requires --report-id from show")
    if bool(args.prs) != (args.action == "confirm"):
        parser.error("Only confirm takes one or more PR numbers")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.action not in ("pending", "confirm"):
        # Lock a stable sibling because _save atomically replaces the JSON inode.
        with (root / "daily.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _daily_action(root / "daily.json", args.action, args.report_id)
    path = root / "security.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    try:
        result = security(state, args.prs)
        _save(path, state)
        print(json.dumps(result))
        return 0
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
        return 2


def _daily_action(path: Path, action: str, report_id: str | None) -> int:
    state = json.loads(path.read_text()) if path.exists() else {}
    if action == "check":
        return _daily(path, state)
    report = state.get("report", {})
    if action == "show":
        print(json.dumps(report))
        return 0
    if not report_id or report.get("report_id") != report_id:
        return 2
    state["sent"] = report["open"]
    _save(path, state)
    return 0


def _daily(path: Path, state: dict) -> int:
    root = path.parent
    try:
        ledger = root / "security.json"
        proof = json.loads(ledger.read_text()) if ledger.exists() else {}
        previous = tuple(state.get("open", {}).get("actions", ()))
        issues = inspect_health(root, proof, previous)
        state["errors"] = 0
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
        state["errors"] = state.get("errors", 0) + 1
        if state["errors"] == 1:
            _save(path, state)
            return 2
        issues = dict(state.get("open", {}), access="unverified")
    sent = state.get("sent", {})
    recovered = sorted(sent.keys() - issues.keys())
    report = state.get("report", {})
    if (not report.get("report_id") or report.get("open") != issues
            or report.get("recovered") != recovered):
        report = {"report_id": uuid4().hex, "open": issues, "recovered": recovered}
    state.update(open=issues, report=report)
    _save(path, state)
    if sent == issues:
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
