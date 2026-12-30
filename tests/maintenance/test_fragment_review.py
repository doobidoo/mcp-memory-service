"""Narrow eligibility for changelog filename findings."""

import json

import pytest

from scripts.maintenance.orca import fragment_review as review
from scripts.maintenance.orca import prepare


SHA = "a" * 40
SOURCE = "changelog.d/tag-search-reason-case.fixed.md"
TARGET = "changelog.d/2451.fixed.md"


def page(*items):
    return {"totalCount": len(items), "nodes": list(items)}


@pytest.fixture
def snapshot():
    comment = {
        "author": {"id": "BOT_kgDOCeDqhg", "login": "greptile-apps"},
        "commit": {"oid": SHA},
        "bodyText": (
            "Fragment lacks its PR number\n"
            "tag-search-reason-case.fixed.md uses a descriptive name, but "
            "AGENTS.md requires changelog.d/<number>.<category>.md, with the PR "
            "or issue number. Rename it to 2451.fixed.md before merging to "
            "satisfy that requirement.\nContext Used: AGENTS.md (source)"
        ),
        "url": f"https://github.com/{review.REPO}/pull/2451#discussion_r42",
    }
    thread = {
        "id": "thread", "path": SOURCE, "isOutdated": False, "isResolved": False,
        "comments": page(comment),
    }
    pr = {
        "number": 2451, "state": "OPEN", "baseRefName": "main", "headRefOid": SHA,
        "headRefName": "fix/tags", "isDraft": False, "maintainerCanModify": True,
        "headRepository": {
            "nameWithOwner": "alice/mcp-memory-service",
            "defaultBranchRef": {"name": "main"},
        },
        "labels": page({"name": "skip-issue"}),
        "files": page({"path": SOURCE, "changeType": "ADDED"}),
        "reviewThreads": page(thread),
    }
    entry = {"name": SOURCE.split("/")[1], "mode": 0o100644, "oid": "b" * 40}
    return {"pullRequest": pr, "object": {"entries": [entry]}}


def test_exact_rename_with_unrelated_open_thread(snapshot):
    pr = snapshot["pullRequest"]
    finding = pr["reviewThreads"]["nodes"][0]
    pr["reviewThreads"] = page(finding, dict(finding, path="src/example.py"))
    plan = review.plan(snapshot, 2451, SHA)
    assert (plan.source, plan.target, plan.thread) == (SOURCE, TARGET, "thread")


def test_preview_uses_only_the_reserved_head(snapshot, monkeypatch, capsys):
    def query(args, **kwargs):
        assert args[1:5] == ["api", "--hostname", "github.com", "graphql"]
        assert "mutation" not in " ".join(args)
        assert f"tree={SHA}:changelog.d" in args
        assert "number=2451" in args
        return json.dumps({"data": {"repository": snapshot}})

    monkeypatch.setattr(review.sys, "argv", ["fragment_review.py", "2451", SHA])
    monkeypatch.setattr(review.subprocess, "check_output", query)
    assert review.main() == 0
    assert json.loads(capsys.readouterr().out)["target"] == TARGET


def test_graphql_failure_is_not_an_empty_result(monkeypatch, capsys):
    monkeypatch.setattr(review.sys, "argv", ["fragment_review.py", "2451", SHA])
    monkeypatch.setattr(
        review.subprocess, "check_output", lambda *a, **kw: '{"errors":["private"]}'
    )
    assert review.main() == 2
    result = capsys.readouterr()
    assert not result.out and "private" not in result.err


def test_both_existing_review_jobs_use_preview():
    jobs = [{"name": name, "id": str(i), "bot": {"resultsTo": "chat"}}
            for i, name in enumerate((*prepare.EXISTING, prepare.FALLBACK))]
    jobs_with_preview = [
        cmd[3] for cmd in prepare.commands(jobs)
        if any("fragment_review.py" in arg for arg in cmd)
    ]
    assert jobs_with_preview == ["0", "3"]


@pytest.mark.parametrize("change", [
    {"state": "CLOSED"}, {"isDraft": True}, {"baseRefName": "other"},
    {"headRefOid": "c" * 40}, {"maintainerCanModify": False},
    {"headRefName": "main"}, {"headRepository": None}, {"number": 42},
    {"labels": page({"name": "do-not-merge"})},
    {"files": page({"path": SOURCE, "changeType": "MODIFIED"})},
    {"files": page({"path": SOURCE, "changeType": "ADDED"},
                   {"path": "changelog.d/another.fixed.md", "changeType": "ADDED"})},
])
def test_skip_ineligible_pr(snapshot, change):
    snapshot["pullRequest"].update(change)
    assert review.plan(snapshot, 2451, SHA) is None


@pytest.mark.parametrize("field", ["labels", "files", "reviewThreads"])
def test_truncated_connections(snapshot, field):
    snapshot["pullRequest"][field]["totalCount"] += 1
    assert review.plan(snapshot, 2451, SHA) is None


@pytest.mark.parametrize("change", [
    {"isResolved": True}, {"isOutdated": True}, {"path": "src/other.py"},
])
def test_skip_ineligible_thread(snapshot, change):
    snapshot["pullRequest"]["reviewThreads"]["nodes"][0].update(change)
    assert review.plan(snapshot, 2451, SHA) is None


@pytest.mark.parametrize("replacement", [
    "2451.fixed.md.bak", "2451.fixed.md/extra", "2451.fixed.md or 42.fixed.md",
])
def test_requires_one_exact_target(snapshot, replacement):
    thread = snapshot["pullRequest"]["reviewThreads"]["nodes"][0]
    comment = thread["comments"]["nodes"][0]
    comment["bodyText"] = comment["bodyText"].replace("2451.fixed.md", replacement)
    assert review.plan(snapshot, 2451, SHA) is None


@pytest.mark.parametrize("case", [
    "another-bot", "wrong-head", "wrong-number", "follow-up", "duplicate",
    "wrong-category", "no-finding",
])
def test_skip_ambiguous_findings(snapshot, case):
    pr = snapshot["pullRequest"]
    thread = pr["reviewThreads"]["nodes"][0]
    comment = thread["comments"]["nodes"][0]
    if case == "another-bot":
        comment["author"]["id"] = "other"
    elif case == "wrong-head":
        comment["commit"]["oid"] = "c" * 40
    elif case == "wrong-number":
        comment["bodyText"] = comment["bodyText"].replace("2451", "99")
    elif case == "follow-up":
        thread["comments"] = page(comment, comment)
    elif case == "duplicate":
        pr["reviewThreads"] = page(thread, thread)
    elif case == "wrong-category":
        comment["bodyText"] = comment["bodyText"].replace("2451.fixed", "2451.added")
    else:
        comment["bodyText"] = "Please rewrite the changelog text."
    assert review.plan(snapshot, 2451, SHA) is None


@pytest.mark.parametrize("case", ["symlink", "collision", "already-numbered"])
def test_skip_unsafe_paths(snapshot, case):
    pr = snapshot["pullRequest"]
    thread = pr["reviewThreads"]["nodes"][0]
    entries = snapshot["object"]["entries"]
    if case == "symlink":
        entries[0]["mode"] = 0o120000
    elif case == "collision":
        entries.append(dict(entries[0], name="2451.fixed.md"))
    elif case == "already-numbered":
        entries[0]["name"] = "1803.fixed.md"
        thread["path"] = pr["files"]["nodes"][0]["path"] = "changelog.d/1803.fixed.md"
    assert review.plan(snapshot, 2451, SHA) is None
