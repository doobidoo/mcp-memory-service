"""Regression tests for scripts/ci/check_issue_claim.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "ci" / "check_issue_claim.py"
_spec = importlib.util.spec_from_file_location("check_issue_claim", SCRIPT)
claim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claim)

PR_OPENED = "2026-10-05T05:49:10Z"


def issue(number=1458, assignees=(), comments=()):
    return {
        "number": number,
        "assignees": {"nodes": [{"login": a} for a in assignees]},
        "comments": {"nodes": [{"author": {"login": a}, "createdAt": t} for a, t in comments]},
    }


def pr(issues, author="someone", association="CONTRIBUTOR", typename="User", files=("src/x.py",)):
    return {
        "author": {"login": author, "__typename": typename},
        "authorAssociation": association,
        "createdAt": PR_OPENED,
        "closingIssuesReferences": {"nodes": list(issues)},
        "referencedIssues": {"nodes": []},
        "files": {"nodes": [{"path": f} for f in files]},
        "labels": {"nodes": []},
        "body": "",
    }


def test_no_comment_and_not_assigned_is_unclaimed():
    """PR #1461: opened 21 minutes after the issue, no comment by the author."""
    data = pr([issue(comments=[("doobidoo", "2026-10-05T05:32:17Z")])])
    assert claim.unclaimed_issues(data) == [1458]


def test_comment_before_the_pr_without_assignment_is_unclaimed():
    data = pr([issue(comments=[("someone", "2026-10-05T05:00:00Z")])])
    assert claim.unclaimed_issues(data) == [1458]


def test_comment_after_the_pr_is_not_a_claim():
    data = pr([issue(comments=[("someone", "2026-10-05T06:00:00Z")])])
    assert claim.unclaimed_issues(data) == [1458]


def test_assignment_is_a_claim_whenever_it_happened():
    """The maintainer confirms a late claim by assigning the author."""
    data = pr([issue(assignees=["someone"], comments=[("someone", "2026-10-05T06:00:00Z")])])
    assert claim.unclaimed_issues(data) == []


def test_each_linked_issue_is_checked():
    data = pr([
        issue(1, assignees=["someone"]),
        issue(2),
    ])
    assert claim.unclaimed_issues(data) == [2]


def test_assignment_to_someone_else_does_not_confirm_the_pr_author():
    data = pr([
        issue(1, assignees=["someone"]),
        issue(2, assignees=["other"], comments=[("someone", "2026-10-05T05:00:00Z")]),
        issue(3, assignees=["other"]),
    ])
    assert claim.unclaimed_issues(data) == [2, 3]


def test_pr_without_linked_issue_is_not_flagged():
    assert claim.unclaimed_issues(pr([])) == []


@pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_maintainers_and_collaborators_are_exempt(association):
    assert claim.unclaimed_issues(pr([issue()], association=association)) == []


def test_bots_are_exempt():
    data = pr([issue()], author="dependabot", typename="Bot")
    assert claim.unclaimed_issues(data) == []


def labelled(data, *names):
    data["labels"] = {"nodes": [{"name": n} for n in names]}
    return data


def test_src_change_without_issue_needs_one():
    """PR #1569: a new web API parameter, no issue, and the check stayed green."""
    assert claim.needs_issue(pr([]))


def test_docs_only_change_without_issue_does_not_need_one():
    assert not claim.needs_issue(pr([], files=("docs/guide.md", "tests/test_x.py")))


def test_hook_installer_without_issue_gets_a_notice_but_passes(monkeypatch, capsys):
    """PR #2613 changed the installer and its tests without touching src/."""
    files = (
        "claude-hooks/install_hooks.py",
        "tests/unit/test_install_hooks_settings_merge.py",
    )
    code, fake = run_check(monkeypatch, with_state(pr([], files=files)))
    assert code == 0
    assert fake.writes() == [
        ("api", "repos/o/r/issues/7/labels", "-f", "labels[]=no-issue"),
        ("api", "repos/o/r/issues/7/comments", "-F", "body=@-"),
    ]
    assert "src/" not in fake.calls[-1][1]
    assert "no-issue" in capsys.readouterr().out


@pytest.mark.parametrize("path", [
    "install.py", "scripts/ci/check_issue_claim.py", ".github/workflows/ci.yml",
    "pyproject.toml", "opencode/plugin.js", "claude_commands/memory-store.md",
    "src/mcp_memory_service/skills/remember-session/SKILL.md",
])
def test_functional_change_alongside_docs_needs_an_issue(path):
    assert claim.needs_issue(pr([], files=("README.md", path)))


@pytest.mark.parametrize("path", ["AGENTS.md", "CLAUDE.md"])
def test_agent_instructions_alone_need_an_issue(path):
    assert claim.needs_issue(pr([], files=(path,)))
    assert not claim.needs_issue(pr([], files=(f"docs/archive/guides/{path}",)))


def test_docs_and_tests_in_multiple_components_need_no_issue():
    files = (
        "README.md", "docs/diagram.png", "changelog.d/123.fixed.md",
        "claude-hooks/README.md", "opencode/tests/hooks.test.js",
        "scripts/testing/test_installation.py", "tests/ci/test_check_issue_claim.py",
    )
    assert not claim.needs_issue(pr([], files=files))


def test_functional_change_after_first_page_needs_an_issue(monkeypatch):
    first = pr([], files=[f"docs/{n}.md" for n in range(100)])
    first["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False}
    first["files"]["pageInfo"] = {"hasNextPage": True, "endCursor": "files-2"}

    def graphql(query, repo, number, cursor=None):
        if cursor is None:
            return {"pullRequest": first}
        assert cursor == "files-2"
        return {"pullRequest": {"files": {
            "nodes": [{"path": "claude-hooks/install_hooks.py"}],
            "pageInfo": {"hasNextPage": False},
        }}}

    monkeypatch.setattr(claim, "graphql", graphql)
    assert claim.needs_issue(claim.fetch_pr("o/r", 7))


def test_linked_issue_satisfies_the_rule():
    assert not claim.needs_issue(pr([issue()]))


@pytest.mark.parametrize("body", [
    "Refs #1460 - safety phase.",  # PR #1552
    "This addresses the store-aware semantic dedup portion of #1517",  # PR #1563
    "See https://github.com/doobidoo/mcp-memory-service/issues/1517",
])
def test_open_issue_mentioned_in_the_description_counts_as_linked(monkeypatch, body):
    fetched = fetch_with_body(monkeypatch, body, gh_answering({"n1": open_issue(1460)}))
    assert not claim.needs_issue(fetched)


def fetch_with_body(monkeypatch, body, gh):
    """A src/ PR with this description, through fetch_pr against a fake reference lookup."""
    data = with_state(pr([]))
    data["body"] = body
    data["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False, "endCursor": "end"}
    monkeypatch.setattr(claim, "graphql", lambda query, repo, number, cursor=None: {"pullRequest": data})
    monkeypatch.setattr(claim, "gh", gh)
    return claim.fetch_pr("doobidoo/mcp-memory-service", 2215)


def test_issue_url_with_another_letter_case_counts_as_linked(monkeypatch):
    """GitHub serves Doobidoo/MCP-Memory-Service too, so such a URL links the issue."""
    body = "See https://GitHub.com/Doobidoo/MCP-Memory-Service/issues/1517"
    calls = []
    fetched = fetch_with_body(monkeypatch, body, gh_answering({"n1517": open_issue(1517)}, calls))
    assert not claim.needs_issue(fetched)
    assert claim.unclaimed_issues(fetched) == [1517]
    assert len(calls) == 1


def test_closed_issue_cited_in_the_description_is_not_a_link(monkeypatch):
    """PR #2215: cited the closed #1601 as precedent, in backticks, and passed with neither label."""
    body = "matching the same issue previously addressed for `memory_store` (`#1601`)."
    closed = {"n1601": {**issue(1601), "state": "CLOSED"}}
    fetched = fetch_with_body(monkeypatch, body, gh_answering(closed))
    assert claim.needs_issue(fetched)
    assert claim.unclaimed_issues(fetched) == []


def test_pull_request_named_in_the_description_is_not_a_link(monkeypatch):
    fetched = fetch_with_body(monkeypatch, "Follow-up to #2213.", gh_answering({"n2213": {}}))
    assert claim.needs_issue(fetched)


def test_issue_of_another_repository_is_not_a_link(monkeypatch):
    calls = []
    fetched = fetch_with_body(monkeypatch, "See https://github.com/other/repo/issues/9", gh_answering({}, calls))
    assert claim.needs_issue(fetched)
    assert calls == []


def test_failed_reference_lookup_falls_back_to_any_mention(monkeypatch):
    """No answer from the lookup must not end in a wrong public no-issue notice."""
    fetched = fetch_with_body(monkeypatch, "Refs #1460", lambda *args, stdin=None, check=True: "")
    assert fetched["referencedIssues"] == {"nodes": [], "resolved": False}
    assert not claim.needs_issue(fetched)


def test_template_placeholder_is_not_a_link():
    """The PR template's hidden hint says "Fixes #123"; leaving it in links nothing."""
    template = (Path(__file__).parents[2] / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text()
    data = pr([])
    data["body"] = template
    assert "#123" in template
    assert claim.needs_issue(data)


def test_skip_issue_label_exempts_a_small_fix():
    assert not claim.needs_issue(labelled(pr([]), "skip-issue"))


def test_skip_issue_exempts_all_unassigned_closing_issues():
    data = labelled(pr([issue(1), issue(2, assignees=["other"])]), "skip-issue")
    assert claim.unclaimed_issues(data) == []


@pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_maintainers_and_collaborators_need_no_issue(association):
    assert not claim.needs_issue(pr([], association=association))


def test_bots_need_no_issue():
    assert not claim.needs_issue(pr([], author="dependabot", typename="Bot"))


class FakeGh:
    """Records gh calls; answers the runs listing with the given runs."""

    def __init__(self, runs=()):
        self.calls = []
        self.runs = list(runs)

    def __call__(self, *args, stdin=None, check=True):
        self.calls.append((args, stdin))
        if args[:1] == ("api",) and "/actions/runs?" in args[-1]:
            return json.dumps({"workflow_runs": self.runs})
        return ""

    def writes(self):
        return [a for a, _ in self.calls if a[:2] != ("api", "graphql") and "/actions/runs?" not in a[-1]]


def with_state(data, labels=(), comments=()):
    data["labels"] = {"nodes": [{"name": n} for n in labels]}
    data["comments"] = {"nodes": [{"body": b} for b in comments]}
    return data


def run_check(monkeypatch, data, dry_run=False):
    fake = FakeGh()
    monkeypatch.setattr(claim, "gh", fake)
    monkeypatch.setattr(claim, "fetch_pr", lambda repo, number: data)
    code = claim.check_pr("o/r", 7, dry_run)
    return code, fake


def test_fetch_pr_checks_closing_issues_beyond_the_first_page(monkeypatch):
    first = with_state(pr([issue(n, assignees=["someone"]) for n in range(1, 101)]))
    first["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": True, "endCursor": "next"}
    last = with_state(pr([issue(101)]))
    last["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False, "endCursor": "end"}
    calls = []

    def graphql(query, repo, number, cursor=None):
        calls.append(cursor)
        return {"pullRequest": first if cursor is None else last}

    monkeypatch.setattr(claim, "graphql", graphql)
    data = claim.fetch_pr("o/r", 7)
    assert claim.unclaimed_issues(data) == [101]
    assert calls == [None, "next"]


def test_fetch_pr_does_not_refetch_a_complete_connection(monkeypatch):
    data = with_state(pr([issue(1, assignees=["someone"])]))
    data["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False, "endCursor": "end"}
    calls = []

    def graphql(query, repo, number, cursor=None):
        calls.append(cursor)
        return {"pullRequest": data}

    monkeypatch.setattr(claim, "graphql", graphql)
    assert claim.fetch_pr("o/r", 7) is data
    assert calls == [None]


def test_unclaimed_pr_is_labelled_and_commented_once(monkeypatch):
    code, fake = run_check(monkeypatch, with_state(pr([issue()])))
    assert code == 1
    assert fake.writes() == [
        ("api", "repos/o/r/issues/7/labels", "-f", "labels[]=unclaimed"),
        ("api", "repos/o/r/issues/7/comments", "-F", "body=@-"),
    ]
    body = fake.calls[-1][1]
    assert claim.MARKER in body and "#1458" in body and "@someone" in body
    assert "assignment" in body.lower() and "confirmation" in body.lower()


def test_existing_label_and_marker_are_not_repeated(monkeypatch):
    data = with_state(pr([issue()]), labels=["unclaimed"], comments=[f"{claim.MARKER}\nold notice"])
    code, fake = run_check(monkeypatch, data)
    assert code == 1
    assert fake.writes() == []


def test_claimed_pr_loses_the_label(monkeypatch):
    data = with_state(pr([issue(assignees=["someone"])]), labels=["unclaimed"])
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == [("api", "-X", "DELETE", "repos/o/r/issues/7/labels/unclaimed")]


def test_dry_run_writes_nothing(monkeypatch):
    code, fake = run_check(monkeypatch, with_state(pr([issue()])), dry_run=True)
    assert code == 1
    assert fake.writes() == []


@pytest.mark.parametrize("state", ["MERGED", "CLOSED"])
def test_closed_or_merged_pr_is_left_alone(monkeypatch, state):
    """PR #2087: merged with "Refs #N"; once #N closed, a bot edit would have labelled it no-issue."""
    data = with_state(pr([issue()]), labels=["no-issue"])
    data["state"] = state
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == []


def issue_closed_by(*prs):
    """Fake graphql answer: the PRs that close the issue, as (number, state)."""
    nodes = [{"number": n, "headRefOid": f"sha{n}", "state": state} for n, state in prs]
    return lambda query, repo, number: {"issue": {"closedByPullRequestsReferences": {"nodes": nodes}}}


CI_RUN = {"id": 99, "path": ".github/workflows/ci.yml", "conclusion": "failure"}
FAILED_CLAIM_RUN = {"id": 42, "path": claim.WORKFLOW, "conclusion": "failure"}


@pytest.mark.parametrize("conclusion", ["failure", "success"])
def test_assignment_changes_rerun_completed_checks_of_open_prs(monkeypatch, conclusion):
    fake = FakeGh(runs=[CI_RUN, {**FAILED_CLAIM_RUN, "conclusion": conclusion}])
    monkeypatch.setattr(claim, "gh", fake)
    monkeypatch.setattr(claim, "graphql", issue_closed_by((7, "OPEN"), (8, "MERGED")))
    claim.rerun_for_issue("o/r", 1458, dry_run=False)
    assert fake.writes() == [("api", "-X", "POST", "repos/o/r/actions/runs/42/rerun")]


def test_assignment_changes_do_not_rerun_an_active_check(monkeypatch):
    fake = FakeGh(runs=[{**FAILED_CLAIM_RUN, "conclusion": None}])
    monkeypatch.setattr(claim, "gh", fake)
    monkeypatch.setattr(claim, "graphql", issue_closed_by((7, "OPEN")))
    claim.rerun_for_issue("o/r", 1458, dry_run=False)
    assert fake.writes() == []


def test_auto_assignment_waits_for_an_active_check_before_rerunning(monkeypatch):
    fake = FakeGh(runs=[{**FAILED_CLAIM_RUN, "conclusion": None}])
    monkeypatch.setattr(claim, "gh", fake)
    monkeypatch.setattr(claim, "graphql", issue_closed_by((7, "OPEN")))
    monkeypatch.setattr(claim.time, "sleep", lambda seconds: fake.runs.__setitem__(
        slice(None), [FAILED_CLAIM_RUN]))
    claim.rerun_for_issue("o/r", 1458, dry_run=False, wait_seconds=30)
    assert fake.writes() == [("api", "-X", "POST", "repos/o/r/actions/runs/42/rerun")]


def test_auto_assignment_reports_a_check_that_never_completes(monkeypatch):
    fake = FakeGh(runs=[{**FAILED_CLAIM_RUN, "conclusion": None}])
    monkeypatch.setattr(claim, "gh", fake)
    monkeypatch.setattr(claim, "graphql", issue_closed_by((7, "OPEN")))
    clock = iter([0, 0, 31])
    monkeypatch.setattr(claim.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(claim.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="still active"):
        claim.rerun_for_issue("o/r", 1458, dry_run=False, wait_seconds=30)
    assert fake.writes() == []


def test_pr_without_issue_is_labelled_and_commented_once_but_passes(monkeypatch):
    code, fake = run_check(monkeypatch, with_state(pr([])))
    assert code == 0
    assert fake.writes() == [
        ("api", "repos/o/r/issues/7/labels", "-f", "labels[]=no-issue"),
        ("api", "repos/o/r/issues/7/comments", "-F", "body=@-"),
    ]
    body = fake.calls[-1][1]
    assert claim.NO_ISSUE_MARKER in body and "@someone" in body and "skip-issue" in body


def test_existing_no_issue_label_and_marker_are_not_repeated(monkeypatch):
    data = with_state(pr([]), labels=["no-issue"], comments=[f"{claim.NO_ISSUE_MARKER}\nold notice"])
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == []


def test_skip_issue_drops_the_no_issue_label(monkeypatch):
    data = with_state(pr([]), labels=["no-issue", "skip-issue"])
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == [("api", "-X", "DELETE", "repos/o/r/issues/7/labels/no-issue")]


def test_skip_issue_clears_both_stale_labels_for_closing_issues(monkeypatch):
    data = with_state(
        pr([issue(1), issue(2)]),
        labels=["skip-issue", "unclaimed", "no-issue"],
        comments=[claim.MARKER],
    )
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == [
        ("api", "-X", "DELETE", "repos/o/r/issues/7/labels/no-issue"),
        ("api", "-X", "DELETE", "repos/o/r/issues/7/labels/unclaimed"),
    ]

    # Removing the exception must evaluate the author against every issue again.
    with_state(data, comments=[claim.MARKER])
    code, fake = run_check(monkeypatch, data)
    assert code == 1
    assert fake.writes() == [("api", "repos/o/r/issues/7/labels", "-f", "labels[]=unclaimed")]

    # A later maintainer assignment accepts the work and clears the warning.
    data["closingIssuesReferences"]["nodes"] = [
        issue(1, assignees=["someone"]), issue(2, assignees=["someone"]),
    ]
    with_state(data, labels=["unclaimed"], comments=[claim.MARKER])
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == [("api", "-X", "DELETE", "repos/o/r/issues/7/labels/unclaimed")]


def test_removing_skip_issue_restores_no_issue_without_repeating_the_notice(monkeypatch):
    data = with_state(
        pr([]), labels=["skip-issue", "no-issue", "unclaimed"],
        comments=[claim.NO_ISSUE_MARKER, claim.MARKER],
    )
    code, fake = run_check(monkeypatch, data)
    assert code == 0
    assert fake.writes() == [
        ("api", "-X", "DELETE", "repos/o/r/issues/7/labels/no-issue"),
        ("api", "-X", "DELETE", "repos/o/r/issues/7/labels/unclaimed"),
    ]

    with_state(data, comments=[claim.NO_ISSUE_MARKER, claim.MARKER])
    code, fake = run_check(monkeypatch, data)
    assert code == 0  # No-issue stays informational, as before.
    assert fake.writes() == [("api", "repos/o/r/issues/7/labels", "-f", "labels[]=no-issue")]


def test_skip_issue_dry_run_does_not_remove_stale_labels(monkeypatch):
    data = with_state(pr([issue()]), labels=["skip-issue", "unclaimed", "no-issue"])
    code, fake = run_check(monkeypatch, data, dry_run=True)
    assert code == 0
    assert fake.writes() == []


def test_unclaimed_marker_does_not_hide_the_no_issue_notice(monkeypatch):
    data = with_state(pr([]), comments=[f"{claim.MARKER}\nold unclaimed notice"])
    code, fake = run_check(monkeypatch, data)
    assert ("api", "repos/o/r/issues/7/comments", "-F", "body=@-") in fake.writes()


def test_docs_only_pr_without_issue_writes_nothing(monkeypatch):
    code, fake = run_check(monkeypatch, with_state(pr([], files=("docs/a.md",))))
    assert code == 0
    assert fake.writes() == []


# --- Issues the description only mentions (#1895) ---------------------------

# PR #1895's description, as GitHub stored it: the agent wrote literal "\n"
# sequences, so "Fixes #1893" reads as "nFixes #1893" and is no closing keyword.
PR_1895_BODY = (
    "Fixes empty exception messages in delta-sync and HTTP request failure logs."
    "\\n\\nAddresses #1893.\\n\\nChanges:\\n- remote_http.py `_request` logs the class"
    "\\n\\nFixes #1893"
)


def gh_answering(repository, calls=None):
    """Fake gh for the batched reference query: returns `repository` as GraphQL data."""
    def fake(*args, stdin=None, check=True):
        if calls is not None:
            calls.append((args, check))
        return json.dumps({"data": {"repository": repository}})
    return fake


def open_issue(number, assignees=()):
    return {**issue(number, assignees=assignees), "state": "OPEN"}


def test_issue_named_only_in_the_text_is_checked_for_the_claim(monkeypatch):
    """PR #1895: no closing reference, so it passed with neither label."""
    data = with_state(pr([]))
    data["body"] = PR_1895_BODY
    data["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False, "endCursor": "end"}
    monkeypatch.setattr(claim, "graphql", lambda query, repo, number, cursor=None: {"pullRequest": data})
    calls = []
    monkeypatch.setattr(claim, "gh", gh_answering({"n1893": open_issue(1893)}, calls))

    fetched = claim.fetch_pr("doobidoo/mcp-memory-service", 1895)

    assert claim.unclaimed_issues(fetched) == [1893]
    assert not claim.needs_issue(fetched)  # still counts as linked: no-issue is unaffected
    assert len(calls) == 1 and calls[0][1] is False


def test_refs_to_an_issue_assigned_to_someone_else_is_unclaimed():
    data = pr([])
    data["body"] = "Refs #1460 - safety phase."
    data["referencedIssues"]["nodes"] = [open_issue(1460, assignees=["other"])]
    assert claim.unclaimed_issues(data) == [1460]


def test_refs_to_an_issue_assigned_to_the_author_is_claimed():
    data = pr([])
    data["referencedIssues"]["nodes"] = [open_issue(1460, assignees=["someone"])]
    assert claim.unclaimed_issues(data) == []


def test_referenced_numbers_take_own_repo_urls_and_skip_template_hints():
    body = (
        "<!-- Fixes #123 -->\nRefs #7 and #7, see "
        "https://github.com/doobidoo/mcp-memory-service/issues/8 and "
        "https://github.com/other/repo/issues/9, color &#39;"
    )
    assert claim.referenced_numbers(body, "doobidoo/mcp-memory-service") == [7, 8]


def test_referenced_numbers_are_capped():
    body = " ".join(f"#{n}" for n in range(1, 40))
    assert len(claim.referenced_numbers(body, "o/r")) == claim.MAX_TEXT_REFS


def test_only_open_issues_count_as_references(monkeypatch):
    """A PR number (empty fragment), a closed issue and an unknown number are dropped."""
    repository = {
        "n1": open_issue(1),
        "n2": {},  # a pull request: the `... on Issue` fragment selects nothing
        "n3": {**issue(3), "state": "CLOSED"},
        "n4": None,  # number does not exist
    }
    monkeypatch.setattr(claim, "gh", gh_answering(repository))
    assert [i["number"] for i in claim.fetch_referenced_issues("o/r", [1, 2, 3, 4])] == [1]


def test_unresolvable_references_do_not_fail_the_check(monkeypatch):
    monkeypatch.setattr(claim, "gh", lambda *args, stdin=None, check=True: "")
    assert claim.fetch_referenced_issues("o/r", [99999]) == []


def test_closing_reference_is_not_queried_again(monkeypatch):
    data = with_state(pr([issue(1893, assignees=["someone"])]))
    data["body"] = "Fixes #1893"
    data["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False, "endCursor": "end"}
    monkeypatch.setattr(claim, "graphql", lambda query, repo, number, cursor=None: {"pullRequest": data})
    calls = []
    monkeypatch.setattr(claim, "gh", gh_answering({}, calls))
    claim.fetch_pr("o/r", 1895)
    assert calls == []


def test_exempt_authors_skip_the_reference_query(monkeypatch):
    data = with_state(pr([], association="OWNER"))
    data["body"] = "Refs #1460"
    data["closingIssuesReferences"]["pageInfo"] = {"hasNextPage": False, "endCursor": "end"}
    monkeypatch.setattr(claim, "graphql", lambda query, repo, number, cursor=None: {"pullRequest": data})
    calls = []
    monkeypatch.setattr(claim, "gh", gh_answering({}, calls))
    claim.fetch_pr("o/r", 7)
    assert calls == []


def test_assignment_reruns_checks_of_prs_that_only_mention_the_issue(monkeypatch):
    fake = FakeGh(runs=[FAILED_CLAIM_RUN])
    monkeypatch.setattr(claim, "gh", fake)
    mention = {"source": {"number": 1895, "headRefOid": "sha1895", "state": "OPEN"}}
    monkeypatch.setattr(claim, "graphql", lambda query, repo, number: {"issue": {
        "closedByPullRequestsReferences": {"nodes": []},
        "timelineItems": {"nodes": [mention, {"source": {}}, {}]},
    }})
    claim.rerun_for_issue("o/r", 1893, dry_run=False)
    assert fake.writes() == [("api", "-X", "POST", "repos/o/r/actions/runs/42/rerun")]


def test_assignment_reruns_mentioning_prs_beyond_the_first_timeline_page(monkeypatch):
    """Greptile on #1901: a PR mentioned after the first page must still be re-run."""
    fake = FakeGh(runs=[FAILED_CLAIM_RUN])
    monkeypatch.setattr(claim, "gh", fake)
    pages = {
        None: {"pageInfo": {"hasNextPage": True, "endCursor": "p2"},
               "nodes": [{"source": {}} for _ in range(100)]},
        "p2": {"pageInfo": {"hasNextPage": False, "endCursor": "end"},
               "nodes": [{"source": {"number": 1895, "headRefOid": "sha1895", "state": "OPEN"}}]},
    }
    cursors = []

    def graphql(query, repo, number, cursor=None):
        cursors.append(cursor)
        return {"issue": {"closedByPullRequestsReferences": {"nodes": []},
                          "timelineItems": json.loads(json.dumps(pages[cursor]))}}

    monkeypatch.setattr(claim, "graphql", graphql)
    claim.rerun_for_issue("o/r", 1893, dry_run=False)
    assert cursors == [None, "p2"]
    assert fake.writes() == [("api", "-X", "POST", "repos/o/r/actions/runs/42/rerun")]
