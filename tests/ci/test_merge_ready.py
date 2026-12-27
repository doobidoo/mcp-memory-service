"""Decision tests for the opt-in merge of already approved heads."""

from copy import deepcopy

import pytest

from scripts.ci import merge_ready as ready

SHA = "1" * 40
REQUIRED = {"Tests"}
APPROVAL = {"author": {"login": "doobidoo"}, "state": "APPROVED",
            "commit": {"oid": SHA}}
CHECK = {"name": "Tests", "status": "COMPLETED", "conclusion": "SUCCESS"}


def connection(*items):
    return {"nodes": list(items), "totalCount": len(items)}


def candidate(**changes):
    return dict({
        "number": 42, "state": "OPEN", "author": {"login": "someone"},
        "baseRefName": "main", "headRefOid": SHA, "isDraft": False,
        "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN",
        "reviewDecision": "APPROVED", "autoMergeRequest": None,
        "labels": connection(), "latestOpinionatedReviews": connection(APPROVAL),
        "reviewThreads": connection(), "statusCheckRollup": {
            "contexts": connection(CHECK)},
    }, **changes)


def test_exact_head_approved():
    assert ready.blocker(candidate(), REQUIRED) is None


def greptile_candidate():
    review = dict(APPROVAL, author={"login": "greptile-apps", "id": "BOT_kgDOCeDqhg"})
    check = dict(CHECK, name="Greptile Review", checkSuite={
        "app": {"id": "A_kwHOCFqEf84ADT0_"}, "commit": {"oid": SHA},
    })
    return candidate(
        latestOpinionatedReviews=connection(review),
        statusCheckRollup={"contexts": connection(CHECK, check)},
    )


def test_greptile_approval_and_app_check_on_same_head(monkeypatch, capsys):
    pr = greptile_candidate()
    assert ready.blocker(pr, REQUIRED, preview=True) is None
    assert ready.blocker(pr, REQUIRED)
    monkeypatch.setattr(ready, "gh", lambda *args: pytest.fail("unexpected write"))
    assert not ready.process(pr, REQUIRED, apply=False)
    assert "Greptile preview only" in capsys.readouterr().out


@pytest.mark.parametrize("changes", [
    {"author": {"login": "greptile-apps", "id": "other"}},
    {"author": {"login": "greptile-apps"}},
    {"commit": {"oid": "previous"}}, {"state": "DISMISSED"},
])
def test_greptile_check_alone_cannot_approve(changes):
    pr = greptile_candidate()
    pr["latestOpinionatedReviews"]["nodes"][0].update(changes)
    assert ready.blocker(pr, REQUIRED, preview=True)


@pytest.mark.parametrize("changes", [
    {"name": "Other"}, {"conclusion": "SKIPPED"}, {"conclusion": "NEUTRAL"},
    {"status": "IN_PROGRESS"}, {"checkSuite": None},
    {"checkSuite": {"app": None, "commit": {"oid": SHA}}},
    {"checkSuite": {"app": {"id": "other"}, "commit": {"oid": SHA}}},
    {"checkSuite": {"app": {"id": "A_kwHOCFqEf84ADT0_"}, "commit": {"oid": "old"}}},
])
def test_greptile_needs_its_own_successful_check(changes):
    pr = greptile_candidate()
    pr["statusCheckRollup"]["contexts"]["nodes"][1].update(changes)
    assert ready.blocker(pr, REQUIRED, preview=True)


@pytest.mark.parametrize("changes", [
    {"author": {"login": "doobidoo"}}, {"reviewDecision": "REVIEW_REQUIRED"},
    {"labels": connection({"name": "do-not-merge"})},
    {"reviewThreads": connection({"isResolved": False})},
    {"reviewThreads": connection({"isResolved": True, "comments": connection(
        {"author": {"login": "greptile-apps"}})})},
])
def test_greptile_cannot_bypass_other_rules(changes):
    assert ready.blocker({**greptile_candidate(), **changes}, REQUIRED, preview=True)


def test_greptile_cannot_override_requested_changes():
    pr = greptile_candidate()
    bot = pr["latestOpinionatedReviews"]["nodes"][0]
    veto = dict(APPROVAL, state="CHANGES_REQUESTED")
    pr["latestOpinionatedReviews"] = connection(bot, veto)
    assert ready.blocker(pr, REQUIRED, preview=True)


def test_bot_alone_never_authorizes_a_write(monkeypatch):
    pr = greptile_candidate()
    monkeypatch.setattr(ready, "read_pr", lambda n: deepcopy(pr))
    monkeypatch.setattr(ready, "gh", lambda *args: pytest.fail("unexpected write"))
    assert not ready.process(pr, REQUIRED, apply=True)


def test_maintainer_approval_must_survive_final_read(monkeypatch):
    pr = greptile_candidate()
    fresh = deepcopy(pr)
    bot = pr["latestOpinionatedReviews"]["nodes"][0]
    pr["latestOpinionatedReviews"] = connection(APPROVAL, bot)
    reads = []
    monkeypatch.setattr(ready, "read_pr", lambda n: reads.append(n) or fresh)
    monkeypatch.setattr(ready, "gh", lambda *args: pytest.fail("unexpected write"))
    assert not ready.process(pr, REQUIRED, apply=True)
    assert reads == [42]


@pytest.mark.parametrize("bot_first", [True, False])
def test_newest_qualifying_review_covers_reply_in_preview(bot_first):
    pr = greptile_candidate()
    bot = pr["latestOpinionatedReviews"]["nodes"][0]
    bot["submittedAt"] = "2026-12-27T10:00:00Z"
    owner = dict(APPROVAL, submittedAt="2026-12-27T08:00:00Z")
    reviews = (bot, owner) if bot_first else (owner, bot)
    pr["latestOpinionatedReviews"] = connection(*reviews)
    comments = connection(
        {"author": {"login": "greptile-apps"}, "createdAt": "2026-12-27T08:30:00Z"},
        {"author": {"login": "someone"}, "bodyText": "Added a missing value test.",
         "createdAt": "2026-12-27T09:00:00Z"},
    )
    pr["reviewThreads"] = connection({"isResolved": True, "comments": comments})
    assert ready.blocker(pr, REQUIRED, preview=True) is None
    assert ready.blocker(pr, REQUIRED)
    pr["statusCheckRollup"]["contexts"] = connection(CHECK)
    assert ready.blocker(pr, REQUIRED, preview=True)


@pytest.mark.parametrize("changes", [
    {"author": {"login": "doobidoo"}}, {"author": None},
    {"baseRefName": "dev"}, {"state": "CLOSED"}, {"isDraft": True},
    {"mergeable": "UNKNOWN"}, {"mergeStateStatus": "BEHIND"},
    {"reviewDecision": "CHANGES_REQUESTED"}, {"autoMergeRequest": {"enabledAt": "now"}},
    {"labels": connection({"name": "unclaimed"})},
    {"labels": connection({"name": "no-issue"})},
    {"labels": connection({"name": "deferred"})},
    {"latestOpinionatedReviews": connection(dict(APPROVAL, commit={"oid": "old"}))},
    {"latestOpinionatedReviews": connection(dict(APPROVAL, state="DISMISSED"))},
    {"latestOpinionatedReviews": connection(dict(APPROVAL, author={"login": "greptile-apps"}))},
    {"reviewThreads": connection({"isResolved": False})},
    {"reviewThreads": {"nodes": [], "totalCount": 101}},
    {"reviewThreads": connection({"isResolved": True, "comments": connection(
        {"author": {"login": "greptile-apps"}})})},
    {"statusCheckRollup": None},
    {"statusCheckRollup": {"contexts": connection()}},
    {"statusCheckRollup": {"contexts": connection(CHECK, dict(CHECK, status="QUEUED"))}},
    {"statusCheckRollup": {"contexts": connection(CHECK, dict(CHECK, conclusion="FAILURE"))}},
])
def test_ineligible(changes):
    assert ready.blocker(candidate(**changes), REQUIRED)


def test_merge_is_opt_in_and_head_bound(monkeypatch):
    calls = []
    monkeypatch.setattr(ready, "gh", lambda *a: calls.append(a) or {"merged": True})
    monkeypatch.setattr(ready, "read_pr", lambda n: candidate())
    assert ready.process(candidate(), REQUIRED, apply=False) is False
    assert not calls
    assert ready.process(candidate(), REQUIRED, apply=True)
    assert len(calls) == 1
    assert "PUT" in calls[0] and f"sha={SHA}" in calls[0]
    assert "merge_method=squash" in calls[0]


def test_recheck_before_writing(monkeypatch):
    changed = deepcopy(candidate())
    changed["labels"] = connection({"name": "deferred"})
    monkeypatch.setattr(ready, "read_pr", lambda n: changed)
    monkeypatch.setattr(ready, "gh", lambda *a: pytest.fail("unexpected write"))
    assert not ready.process(candidate(), REQUIRED, apply=True)


def test_workflow_is_opt_in_and_runs_only_trusted_main():
    from pathlib import Path

    text = (Path(__file__).parents[2] / ".github/workflows/merge-train.yml").read_text()
    assert "github.ref == 'refs/heads/main'" in text
    assert "github.repository == 'doobidoo/mcp-memory-service'" in text
    assert "vars.MAINTAINER_MERGE_MODE == 'enabled'" in text
    assert 'workflow_run.head_sha' not in text
    assert "scripts/ci/merge_ready.py" in text
    assert 'steps.notices.outcome' in text


@pytest.mark.parametrize("time,reply,expected", [
    ("2026-12-27T08:00:00Z", "Fixed the missing null guard in the parser.", False),
    ("2026-12-27T10:00:00Z", "ok", False),
    ("2026-12-27T10:00:00Z", "Fixed the missing null guard in the parser.", True),
])
def test_approval_must_cover_answered_feedback(time, reply, expected):
    comments = connection(
        {"author": {"login": "greptile-apps"}, "createdAt": "2026-12-27T08:30:00Z"},
        {"author": {"login": "someone"}, "bodyText": reply,
         "createdAt": "2026-12-27T09:00:00Z"},
    )
    pr = candidate(
        latestOpinionatedReviews=connection(dict(APPROVAL, submittedAt=time)),
        reviewThreads=connection({"isResolved": True, "comments": comments}),
    )
    assert (ready.blocker(pr, REQUIRED) is None) == expected


def test_approval_after_ci_wakes_only_trusted_main():
    from pathlib import Path

    workflows = Path(__file__).parents[2] / ".github/workflows"
    signal = (workflows / "maintainer-approval.yml").read_text()
    assert "permissions: {}" in signal
    assert "github.event.review.state == 'approved'" in signal
    assert "github.event.review.user.login == 'doobidoo'" in signal
    assert "github.event.review.user.id == 165735046" in signal
    assert "uses:" not in signal and "secrets." not in signal


def test_train_accepts_approval_signal_from_both_reviewers():
    from pathlib import Path

    workflows = Path(__file__).parents[2] / ".github/workflows"
    train = (workflows / "merge-train.yml").read_text()
    assert "github.event.workflow_run.actor.id == 165735046" in train
    assert "github.event.workflow_run.actor.login == 'doobidoo'" in train
    assert "workflows: [CI, Maintainer Approval]" in train
    assert "github.event.workflow_run.event == 'pull_request_review'" in train
