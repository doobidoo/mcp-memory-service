"""Offline tests of the ORCA precheck and the shared delivery lease."""

import json
import sqlite3
import subprocess

import pytest

from scripts.maintenance.orca import review_precheck as bot

HEAD = "a" * 40
REVIEW = {"id": 41, "user": {"id": 165735046}, "commit_id": HEAD,
          "state": "APPROVED"}
PR = {"number": 7, "head": {"sha": HEAD}, "draft": False, "labels": []}


def test_scan_paginates_and_filters(monkeypatch):
    pages = [
        [[dict(PR, draft=True), dict(PR, labels=[{"name": "deferred"}])], [PR]],
        [[dict(REVIEW, commit_id="b" * 40), dict(REVIEW, user={"id": 1})],
         [REVIEW, dict(REVIEW, id=45), dict(REVIEW, id=50, state="DISMISSED")]],
    ]

    def fake(args, **kwargs):
        assert "--paginate" in args and "--slurp" in args
        return json.dumps(pages.pop(0))

    monkeypatch.setattr(subprocess, "check_output", fake)
    assert bot.scan() == [(7, HEAD, 45)]


def test_exclusive_lease_retry_and_ack(tmp_path):
    key = (7, HEAD, 41)
    with sqlite3.connect(tmp_path / "state") as db:
        first = bot.reserve(db, [key], 100)
        assert len(first) == 1
        assert not bot.reserve(db, [key], 101)
        second = bot.reserve(db, [key], 100 + bot.TTL + 1)
        assert second and second != first
        assert not bot.confirm(db, first[0][-1], [key])
        assert bot.confirm(db, second[0][-1], [key])
        assert not bot.reserve(db, [key], 99999)
        assert bot.reserve(db, [(7, HEAD, 42)], 99999)


def test_push_during_review_invalidates_ack(tmp_path):
    with sqlite3.connect(tmp_path / "state") as db:
        token = bot.reserve(db, [(7, HEAD, 41)], 1)[0][-1]
        assert not bot.confirm(db, token, [(7, "b" * 40, 42)])
        assert bot.reserve(db, [(7, "b" * 40, 42)], 2)


def test_empty_and_offline_are_distinct(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "scan", lambda: [])
    assert bot.main(["check"], tmp_path) == 1
    last = (tmp_path / "last-success").read_text()

    def offline():
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr(bot, "scan", offline)
    assert bot.main(["check"], tmp_path) == 2
    assert (tmp_path / "last-success").read_text() == last
    assert bot.main(["health"], tmp_path) == 0


def test_claim_precheck_does_not_swallow_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(bot, "pages", lambda path: [{"assignees": [{"login": "A"}]}])
    assert bot.main(["claims"], tmp_path) == 1
    monkeypatch.setattr(bot, "pages", lambda path: [{"assignees": []}])
    assert bot.main(["claims"], tmp_path) == 0

    def offline(path):
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr(bot, "pages", offline)
    assert bot.main(["claims"], tmp_path) == 2


def test_setup_creates_only_two_local_chat_jobs():
    from scripts.maintenance.orca import prepare

    jobs = [{"name": name, "id": str(n), "bot": {"resultsTo": "chat"}}
            for n, name in enumerate(prepare.EXISTING)]
    commands = prepare.commands(jobs)
    assert len(commands) == 5
    assert all("--environment" in c and "local" in c for c in commands)
    assert all("thread" not in c and "--enabled" not in c for c in commands)
    creates = [c for c in commands if "create" in c]
    assert len(creates) == 2 and all("--disabled" in c for c in creates)
    with pytest.raises(ValueError):
        prepare.commands(jobs + jobs)


def test_scanning_without_delivery_becomes_overdue(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "scan", lambda: [(7, HEAD, 41)])
    monkeypatch.setattr(bot.time, "time", lambda: 100)
    assert bot.main(["check"], tmp_path) == 0
    monkeypatch.setattr(bot.time, "time", lambda: 101 + bot.TTL)
    assert bot.main(["check"], tmp_path) == 0
    assert (tmp_path / "review-overdue").exists()
    monkeypatch.setattr(bot, "scan", lambda: [])
    assert bot.main(["check"], tmp_path) == 1
    assert not (tmp_path / "review-overdue").exists()
