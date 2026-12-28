"""Offline acceptance tests for ORCA's daily watchdog and weekly ledger."""

import json
import subprocess
from datetime import datetime, timezone

import pytest


@pytest.fixture
def health():
    from scripts.maintenance.orca import health
    return health


MONDAY = datetime(2026, 12, 28, 8, tzinfo=timezone.utc)
NOW = MONDAY.replace(hour=11)
MERGED = "2026-12-25T01:02:03Z"


def test_missed_monday_and_failed_retry_require_proof(health):
    sec = {"name": "Security check: Weekly", "id": "sec", "enabled": True}
    claims = {"name": "Maintainer: Claims zuweisen", "id": "claims", "enabled": True}
    runs = [{"automationId": "claims", "status": "skipped_precheck",
             "precheckResult": {"exitCode": 1}, "scheduledFor": NOW.timestamp()*1000}]
    assert health.launches([sec, claims], runs, NOW, 0) == {
        "security": "missed", "proof": "overdue"}
    retry = {"automationId": "sec", "status": "dispatch_failed",
             "scheduledFor": MONDAY.timestamp()*1000}
    runs.append(retry)
    assert health.launches([sec, claims], runs, NOW, 0)["security"] == "dispatch_failed"
    retry["status"] = "completed"
    assert health.launches([sec, claims], runs, NOW, 0) == {"proof": "overdue"}
    assert not health.launches([sec, claims], runs, NOW, NOW.timestamp())


def test_security_gaps_same_timestamp_and_bounded_catchup(
    health, tmp_path, monkeypatch
):
    rows = [{"number": n, "pull_request": {"merged_at": MERGED}}
            for n in [2223, 2072, 2000, *range(2300, 2340)]]
    monkeypatch.setattr(health, "pages", lambda *args, **kwargs: rows)
    monkeypatch.setattr(health, "NOTE", tmp_path / "missing")
    state = {"read": {"2000": MERGED}}
    work = health.security(state, [])
    assert work["pending"][:2] == [2072, 2223]
    assert work["through"] == [MERGED, 2000]
    assert health.security(state, [2223])["through"] == [MERGED, 2000]
    assert health.security(state, [2072])["through"] == [MERGED, 2223]
    with pytest.raises(ValueError):
        health.security(state, [404])
    assert "finished" not in state


def test_weekly_continues_with_next_batch_after_confirmation(
    health, tmp_path, monkeypatch
):
    rows = [{"number": n, "pull_request": {"merged_at": MERGED}}
            for n in [2223, 2072, *range(2300, 2384)]]
    monkeypatch.setattr(health, "pages", lambda *args, **kwargs: rows)
    monkeypatch.setattr(health, "NOTE", tmp_path / "missing")
    state = {}
    work = health.security(state, [])
    for size in (20, 20, 20, 20, 6):
        assert len(work["pending"]) == size
        assert "finished" not in state
        work = health.security(state, work["pending"])
    assert not work["pending"]
    assert state["finished"] > 0


def test_actions_include_scheduled_not_pr_and_preserve_failed_runs(health, monkeypatch):
    rows = [
        {"id": i, "event": event, "path": path, "conclusion": "failure"}
        for i, (path, event) in enumerate([
            (".github/workflows/links.yml", "pull_request"),
            (".github/workflows/links.yml", "schedule"),
            (".github/workflows/cleanup-images.yml", "schedule"),
            ("dynamic/dependabot/dependabot-updates", "dynamic"),
            (".github/workflows/release.yml", "push"),
            (".github/workflows/plugin-mirror.yml", "release"),
        ], start=1)
    ]
    monkeypatch.setattr(health, "pages", lambda *args, **kwargs: rows)
    assert sorted(health.failed_runs(NOW)) == [2, 3, 4, 5, 6]
    rows[1]["conclusion"] = "success"
    assert sorted(health.failed_runs(NOW)) == [3, 4, 5, 6]


def test_stale_ack_cannot_hide_a_new_report(health, tmp_path, monkeypatch, capsys):
    def report(action):
        assert health.main([action], tmp_path) == 0
        return json.loads(capsys.readouterr().out)

    findings = {"actions": [42]}
    monkeypatch.setattr(health, "inspect_health", lambda *_: findings)
    first = report("check")
    assert report("show") == first
    findings = {"actions": [42, 43]}
    second = report("check")
    assert first["report_id"] != second["report_id"]
    assert health.main(["ack", "--report-id", first["report_id"]], tmp_path) == 2
    assert report("check") == second
    assert health.main(["ack", "--report-id", second["report_id"]], tmp_path) == 0
    assert health.main(["check"], tmp_path) == 1


def test_ack_requires_report_id(health, tmp_path, monkeypatch):
    monkeypatch.setattr(health, "inspect_health", lambda *_: {"actions": [42]})
    assert health.main(["check"], tmp_path) == 0
    with pytest.raises(SystemExit) as error:
        health.main(["ack"], tmp_path)
    assert error.value.code == 2
    assert health.main(["check"], tmp_path) == 0


def acknowledge(health, root, capsys):
    capsys.readouterr()
    assert health.main(["show"], root) == 0
    report = json.loads(capsys.readouterr().out)
    return health.main(["ack", "--report-id", report["report_id"]], root)


def test_daily_retries_until_ack_escalates_once_then_recovers(
    health, tmp_path, monkeypatch, capsys
):
    def call(action="check"):
        return health.main([action], tmp_path)

    monkeypatch.setattr(health, "inspect_health", lambda *_: {"security": "missed"})
    assert call() == call() == 0
    assert acknowledge(health, tmp_path, capsys) == 0
    assert call() == 1
    assert call("show") == 0
    assert "missed" in capsys.readouterr().out


def test_daily_escalates_only_once_per_outage(health, tmp_path, monkeypatch, capsys):
    def call(action="check"):
        return health.main([action], tmp_path)

    def unavailable(*_):
        raise subprocess.CalledProcessError(1, "sensitive")

    monkeypatch.setattr(health, "inspect_health", unavailable)
    assert call() == 2
    assert call() == 0
    assert "sensitive" not in capsys.readouterr().out
    assert acknowledge(health, tmp_path, capsys) == 0
    assert call() == 1


def test_daily_announces_recovery_once(health, tmp_path, monkeypatch, capsys):
    def call(action="check"):
        return health.main([action], tmp_path)

    monkeypatch.setattr(health, "inspect_health", lambda *_: {"security": "missed"})
    assert call() == 0
    assert acknowledge(health, tmp_path, capsys) == 0
    monkeypatch.setattr(health, "inspect_health", lambda *_: {})
    assert call() == 0
    assert "recovered" in capsys.readouterr().out
    assert acknowledge(health, tmp_path, capsys) == 0
    assert call() == 1


def test_incomplete_search_never_counts_as_clean(health, monkeypatch):
    def fake(args, **kwargs):
        assert "--paginate" in args and "--slurp" in args
        return json.dumps([{"incomplete_results": True, "total_count": 1, "items": []}])

    monkeypatch.setattr(subprocess, "check_output", fake)
    with pytest.raises(ValueError):
        health.security({}, [])


def test_aging_out_is_not_evidence_of_success(health, monkeypatch):
    monkeypatch.setattr(health, "pages", lambda *args, **kw: [])
    result = {"id": 7, "conclusion": None}

    def run(*args):
        assert args[-1].endswith("/actions/runs/7")
        return result

    monkeypatch.setattr(health, "_json", run)
    assert health.failed_runs(NOW, [7]) == [7]
    result["conclusion"] = "success"
    assert not health.failed_runs(NOW, [7])


def test_missing_known_partial_cannot_advance_cursor(health, monkeypatch, tmp_path):
    monkeypatch.setattr(health, "NOTE", tmp_path / "missing")
    monkeypatch.setattr(health, "pages", lambda *args, **kw: [])
    state = {"through": [MERGED, 2072], "read": {"2072": MERGED}}
    with pytest.raises(ValueError):
        health.security(state, [])


def test_local_cli_and_offline_history(health, monkeypatch, tmp_path):
    def run(*args):
        assert args[1] == "automations"
        assert args[3:] == ("--environment", "local", "--json")
        return {"result": {"automations": [], "runs": []}}

    monkeypatch.setattr(health, "_json", run)
    monkeypatch.setattr(health, "failed_runs", lambda *_: [])
    issues = health.inspect_health(tmp_path, {})
    assert issues["partial"] == [2072, 2223]
    assert issues["reviews"] == "stale"
    note = tmp_path / "note.md"
    monkeypatch.setattr(health, "NOTE", note)
    note.write_text("- Selbst (72): " + ", ".join(f"#{i}" for i in range(1, 73)))
    assert len(health._historical()) == 72
    note.write_text(note.read_text().replace("#72", "#2072"))
    assert not health._historical()


def test_weekly_cli_preserves_last_valid_record_on_outage(
    health, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(health, "NOTE", tmp_path / "missing")
    pages = [
        {"total_count": 2, "items": [{"id": n, "number": n,
          "pull_request": {"merged_at": MERGED}}]} for n in [2223, 2072]
    ]
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: json.dumps(pages))
    assert health.main(["pending"], tmp_path) == 0
    assert json.loads(capsys.readouterr().out)["pending"] == [2072, 2223]
    assert health.main(["confirm", "2072"], tmp_path) == 0
    assert json.loads(capsys.readouterr().out)["pending"] == [2223]
    ledger = tmp_path / "security.json"
    before = ledger.read_bytes()
    pages.pop()
    assert health.main(["confirm", "2223"], tmp_path) == 2
    assert ledger.read_bytes() == before


def test_delivery_overdue_independent_of_scan(health, tmp_path, monkeypatch):
    monkeypatch.setattr(health, "_json", lambda *_: {
        "result": {"automations": [], "runs": []}
    })
    monkeypatch.setattr(health, "failed_runs", lambda *_: [])
    (tmp_path / "last-success").touch()
    assert "delivery" not in health.inspect_health(tmp_path, {})
    (tmp_path / "review-overdue").touch()
    issues = health.inspect_health(tmp_path, {})
    assert "reviews" not in issues
    assert issues["delivery"] == "overdue"
