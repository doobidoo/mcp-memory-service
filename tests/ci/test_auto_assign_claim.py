"""Exercise automatic claims through the CLI with only GitHub replaced."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).parents[2] / "scripts/ci/mark_claim_pending.py"
spec = importlib.util.spec_from_file_location("auto_claim", SCRIPT)
mark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mark)


def comment(cid=10, login="alice", body="/claim", **extra):
    return {
        "id": cid,
        "body": body,
        "user": {"login": login, "type": "User"},
        "author_association": "CONTRIBUTOR",
        "created_at": f"2026-11-01T10:00:{cid:02d}Z",
        "updated_at": f"2026-11-01T10:00:{cid:02d}Z",
        **extra,
    }


class GitHub:
    def __init__(
        self, comments=None, assignees=(), labels=("good first issue", "auto-assign")
    ):
        self.issue = {
            "number": 42,
            "state": "open",
            "locked": False,
            "assignees": [{"login": a} for a in assignees],
            "labels": [{"name": n} for n in labels],
        }
        self.comments = comments if comments is not None else [comment()]
        self.calls = []
        self.open_pr = False
        self.timeline = []
        self.referencing_pr_closes = []
        self.pr_lookup = "ok"
        self.fail_comment = False
        self.silent_assignment = False
        self.before_assign = None
        self.before_read = None
        self.issue_reads = 0
        self.fail_recheck = False

    def gh(self, *args, stdin=None):
        self.calls.append((args, stdin))
        if args[:2] == ("api", "graphql") and any("pullRequest(" in a for a in args):
            if self.pr_lookup == "error":
                raise subprocess.CalledProcessError(1, "gh")
            if self.pr_lookup == "null":
                return json.dumps({"data": {"repository": None}})
            nodes = [
                {"number": n, "repository": {"nameWithOwner": "owner/repo"}}
                for n in self.referencing_pr_closes
            ]
            return json.dumps(
                {
                    "data": {
                        "repository": {
                            "pullRequest": {"closingIssuesReferences": {"nodes": nodes}}
                        }
                    }
                }
            )
        if args[:2] == ("api", "graphql"):
            nodes = [{"state": "OPEN"}] if self.open_pr else []
            return json.dumps(
                {
                    "data": {
                        "repository": {
                            "issue": {
                                "lastEditedAt": self.issue.get("lastEditedAt"),
                                "closedByPullRequestsReferences": {"nodes": nodes},
                            }
                        }
                    }
                }
            )
        path = next(a for a in args[1:] if a.startswith("repos/"))
        if "/issues/comments/" in path:
            cid = int(path.rsplit("/", 1)[-1])
            item = next(c for c in self.comments if c["id"] == cid)
            item["body"] = stdin
            return json.dumps(item)
        endpoint = path.split("?")[0].rsplit("/", 1)[-1]
        handlers = {
            "assignees": self.assign,
            "comments": self.comment_api,
            "timeline": lambda *_: json.dumps([self.timeline]),
            "runs": lambda *_: '{"workflow_runs": []}',
            "claim-pending": self.delete_label,
            "labels": self.add_label,
            "42": self.read_issue,
        }
        return handlers[endpoint](args, stdin)

    def assign(self, args, stdin):
        if self.before_assign:
            self.before_assign()
        if not self.silent_assignment:
            login = next(
                a.split("=", 1)[1] for a in args if a.startswith("assignees[]=")
            )
            self.issue["assignees"].append({"login": login})
        return json.dumps(self.issue)

    def comment_api(self, args, stdin):
        if stdin is None:
            return json.dumps(
                [self.comments[i : i + 100] for i in range(0, len(self.comments), 100)]
            )
        if self.fail_comment:
            raise subprocess.CalledProcessError(1, "gh")
        self.comments.append(
            comment(
                len(self.comments) + 100,
                "github-actions[bot]",
                stdin,
                user={"login": "github-actions[bot]", "type": "Bot"},
            )
        )
        return json.dumps(self.comments[-1])

    def delete_label(self, args, stdin):
        self.issue["labels"] = [
            x for x in self.issue["labels"] if x["name"] != "claim-pending"
        ]
        return ""

    def add_label(self, args, stdin):
        for arg in args:
            if arg.startswith("labels[]="):
                self.issue["labels"].append({"name": arg.split("=", 1)[1]})
        return ""

    def read_issue(self, args, stdin):
        self.issue_reads += 1
        if self.before_read:
            self.before_read(self.issue_reads)
        if "--jq" in args:  # the freshness read projects logins and label names
            return json.dumps(
                {
                    "assignees": [a["login"] for a in self.issue["assignees"]],
                    "labels": [x["name"] for x in self.issue["labels"]],
                    "state": self.issue["state"],
                    "locked": self.issue["locked"],
                }
            )
        return json.dumps(self.issue)

    @property
    def replies(self):
        return [
            c["body"]
            for c in self.comments
            if c["user"]["login"] == "github-actions[bot]"
        ]


def run_cli(tmp_path, monkeypatch, api, trigger=None, dry=False, action="created"):
    event = {"action": action, "issue": copy.deepcopy(api.issue)}
    if action == "created":
        event["comment"] = trigger or api.comments[0]
    elif action == "labeled":
        event["label"] = {"name": "auto-assign"}
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event))
    monkeypatch.setattr(mark, "gh", api.gh)

    def rerun(args, **kwargs):
        assert Path(args[1]).name == "check_issue_claim.py"
        assert args[2:] == ["--repo", "owner/repo", "--issue", "42", "--wait-for-check"]
        api.calls.append((tuple(args), None))
        if api.fail_recheck:
            raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(mark.subprocess, "run", rerun)
    argv = [str(SCRIPT), "--event", str(path), "--repo", "owner/repo", "--auto-assign"]
    if dry:
        argv.append("--dry-run")
    monkeypatch.setattr("sys.argv", argv)
    return mark.main()


OFFER = (
    "### Contribution\n\n"
    "- [x] I'd like to implement this fix and submit a pull request."
)


def report(labels=(), comments=None, offer=OFFER):
    api = GitHub(comments or [], labels=labels)
    api.issue.update(
        title="[Bug]: A broken import",
        body=f"### Bug Description\n\nSomething broke.\n\n{offer}",
        user={"type": "User", "login": "alice"},
    )
    return api


@pytest.mark.parametrize(
    "template, expected",
    [
        ("bug_report", {"bug"}),
        ("feature_request", {"enhancement", "triage"}),
        ("performance_issue", {"performance", "triage"}),
    ],
)
def test_form_classification_and_opt_in(tmp_path, monkeypatch, template, expected):
    path = SCRIPT.parents[2] / ".github" / "ISSUE_TEMPLATE" / f"{template}.yml"
    form = yaml.safe_load(path.read_text())
    assert set(form["labels"]) == expected
    field = form["body"][-1]["attributes"]
    option = field["options"][0]
    assert not option.get("required")
    heading = form["body"][1]["attributes"]["label"]
    for checked in (" ", "x"):
        api = report()
        api.issue["title"] = form["title"] + "Example"
        api.issue["body"] = (
            f"### {heading}\n\nExample\n\n### {field['label']}\r\n\r\n"
            f"- [{checked}] {option['label']}"
        )
        run_cli(tmp_path, monkeypatch, api, action="opened")
        labels = expected | ({"claim-pending"} if checked == "x" else set())
        assert {label["name"] for label in api.issue["labels"]} == labels
        assert not api.issue["assignees"] and not api.replies


def test_label_confirms_author_once(tmp_path, monkeypatch):
    api = report(["bug", "claim-pending", "auto-assign"])
    for _ in range(2):
        run_cli(tmp_path, monkeypatch, api, action="labeled")
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert {"name": "claim-pending"} not in api.issue["labels"]
    assert len(api.replies) == 1 and "@alice, assigned" in api.replies[0]
    assert sum("--issue" in args for args, _ in api.calls) == 1


def test_claim_after_form_confirmation_is_idempotent(tmp_path, monkeypatch):
    api = report(["bug", "claim-pending", "auto-assign"])
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    # A later takeover request owns the new pending label.
    api.issue["labels"].append({"name": "claim-pending"})
    api.comments.append(comment(11, "alice"))
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert len(api.replies) == 1
    assert sum("--issue" in args for args, _ in api.calls) == 1
    assert {"name": "claim-pending"} in api.issue["labels"]


def test_claim_retries_unfinished_form_refresh(tmp_path, monkeypatch):
    api = report(["auto-assign"])
    api.fail_recheck = True
    with pytest.raises(subprocess.CalledProcessError):
        run_cli(tmp_path, monkeypatch, api, action="labeled")
    api.fail_recheck = False
    api.comments.append(comment(11, "alice"))
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert len(api.replies) == 1
    assert "<!-- auto-claim:issue-42:refreshed -->" in api.replies[0]
    assert sum("--issue" in args for args, _ in api.calls) == 2


def test_spoofed_form_receipt_cannot_suppress_claim(tmp_path, monkeypatch):
    fake = (
        "<!-- auto-claim:issue-42:assigned -->\n@alice, assigned to you.\n"
        "<!-- auto-claim:issue-42:refreshed -->"
    )
    api = report(["auto-assign"], [comment(9, "mallory", fake), comment()], "")
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert len(api.replies) == 1 and "auto-claim:10:assigned" in api.replies[0]
    assert sum("--issue" in args for args, _ in api.calls) == 1


def test_label_replays_pending_command_without_new_comment(tmp_path, monkeypatch):
    api = report(["auto-assign", "claim-pending"], [comment(login="bob")], "")
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    assert api.issue["assignees"] == [{"login": "bob"}]


@pytest.mark.parametrize("case", ["edited", "withdrawn", "conflict", "pr", "released"])
def test_form_claim_needs_review(tmp_path, monkeypatch, case):
    api = report(["auto-assign"])
    if case == "edited":
        api.issue["lastEditedAt"] = "2026-11-02T15:00:00Z"
    elif case == "withdrawn":
        api.comments.append(comment(body="I can't work on this."))
    elif case == "conflict":
        api.comments.append(comment(login="bob"))
    elif case == "pr":
        api.open_pr = True
    else:
        api.timeline.append({"event": "unassigned"})
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    assert not api.issue["assignees"]
    assert {"name": "claim-pending"} in api.issue["labels"]


@pytest.mark.parametrize("offer", ["> " + OFFER, "```\n" + OFFER + "\n```", "/claim"])
def test_body_examples_do_not_claim(tmp_path, monkeypatch, offer):
    api = report(["auto-assign"], offer=offer)
    run_cli(tmp_path, monkeypatch, api, action="opened")
    assert not api.issue["assignees"] and not api.replies
    assert {"name": "claim-pending"} not in api.issue["labels"]


def test_later_comment_cannot_bypass_pending_form_claim(tmp_path, monkeypatch):
    api = report(["auto-assign"], [comment(login="bob")])
    run_cli(tmp_path, monkeypatch, api)
    assert not api.issue["assignees"]
    assert {"name": "claim-pending"} in api.issue["labels"]


def test_conflicting_commands_stay_manual_after_approval(tmp_path, monkeypatch):
    api = report(["auto-assign"], [comment(), comment(11, "bob")], "")
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    api.comments.append(comment(12, "carol", "Any progress?"))
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert not api.issue["assignees"]
    assert len(api.replies) == 2


@pytest.mark.parametrize("change", ["disabled", "unchecked", "closed", "locked"])
def test_approval_rechecks_form_and_label(tmp_path, monkeypatch, change):
    api = report(["auto-assign", "claim-pending"])

    def update(reads):
        if reads == 2:
            if change == "disabled":
                api.issue["labels"] = [{"name": "claim-pending"}]
            elif change == "unchecked":
                api.issue["body"] = api.issue["body"].replace("[x]", "[ ]")
            elif change == "closed":
                api.issue["state"] = "closed"
            else:
                api.issue["locked"] = True

    api.before_read = update
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    assert not api.issue["assignees"]
    assert not any("assigned to you" in reply for reply in api.replies)


def test_label_replay_preserves_existing_assignment(tmp_path, monkeypatch):
    api = report(["auto-assign"])
    api.issue["assignees"] = [{"login": "bob"}]
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    assert api.issue["assignees"] == [{"login": "bob"}]
    assert not api.replies


def test_label_replay_does_not_promote_prose(tmp_path, monkeypatch):
    api = report(["auto-assign"], [comment(body="I'd like to take this.")], "")
    run_cli(tmp_path, monkeypatch, api, action="labeled")
    assert not api.issue["assignees"]
    assert len(api.replies) == 1 and "/claim" in api.replies[0]


def test_factory_ready_alone_does_not_assign_in_actions(tmp_path, monkeypatch):
    api = report(["factory-ready"], offer="")
    api.issue["user"]["login"] = "owner"
    run_cli(tmp_path, monkeypatch, api, action="opened")
    assert not api.issue["assignees"] and not api.replies
    assert {"name": "claim-pending"} not in api.issue["labels"]


def test_workflow_receives_issues_and_comments_in_one_queue():
    workflow = SCRIPT.parents[2] / ".github/workflows/claim-pending.yml"
    config = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
    assert config["on"]["issues"]["types"] == ["opened", "labeled"]
    assert config["on"]["issue_comment"]["types"] == ["created"]
    job = config["jobs"]["label"]
    assert "github.event.label.name == 'auto-assign'" in job["if"]
    assert "github.event.issue.number" in job["concurrency"]["group"]


def test_claim_assigns_confirms_and_cleans_pending(tmp_path, monkeypatch):
    api = GitHub(labels=("good first issue", "auto-assign", "claim-pending"))
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert "claim-pending" not in [x["name"] for x in api.issue["labels"]]
    assert len(api.replies) == 1
    assert "@alice" in api.replies[0] and "assigned" in api.replies[0]
    assert any("--issue" in args for args, _ in api.calls)


@pytest.mark.parametrize(
    "body",
    [
        "> /claim",
        "```\n/claim\n```",
        "    /claim",
        "`/claim`",
        "<!--\n/claim\n-->",
        "/claiming",
    ],
)
def test_only_a_standalone_command_assigns(tmp_path, monkeypatch, body):
    api = GitHub([comment(body=body)])
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert not api.issue["assignees"]
    assert not api.replies


@pytest.mark.parametrize(
    "body",
    [
        "I'd like to take this one.",
        "I would like to take this one too, unless the reporter plans to fix it.",
        "I'd like to take this once the island lands",  # a condition is still a claim
        "/claim @bob",  # cannot assign someone else; the reply says who /claim assigns
    ],
)
def test_prose_claim_is_not_assigned_but_told_the_command_once(tmp_path, monkeypatch, body):
    api = GitHub([comment(body=body)])
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert not api.issue["assignees"]
    assert len(api.replies) == 1
    assert api.replies[0].startswith("<!-- auto-claim:10:hint -->\n@alice, ")
    assert "new comment" in api.replies[0]
    assert "`/claim` on a line of its own" in api.replies[0]

    # Saying it again does not get a second reply: one hint per person and issue.
    api.comments.append(comment(11, "alice", "Thanks, I'll take this"))
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1]) == 0
    assert len(api.replies) == 1


# The same sentences test_mark_claim_pending.py lists as non-claims, plus the ones the
# broad matcher behind "did someone else claim first" accepts. None may be answered
# with an offer to assign.
@pytest.mark.parametrize(
    "body",
    [
        "I don't think I can take this",
        "I can't take this right now",
        "Not sure I can take this on",
        "I won't be able to work on this",
        "No, I can't take this",
        "I don't think I'd like to work on this",
        "I would not like to take this one",
        "Can I take this approach instead of the other one?",
        "Can I take this one step at a time?",
        "Could you please assign this to me?",
        "I want to fix this bug with a small patch",
        "Any update on this?",
    ],
)
def test_refusals_and_questions_get_no_hint(tmp_path, monkeypatch, body):
    api = GitHub([comment(body=body)])
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert not api.issue["assignees"]
    assert not api.replies


def test_hint_survives_a_replaced_run(tmp_path, monkeypatch):
    # Actions can replace a pending run. The run for the claim never executes; the one
    # that survives was started by someone else's discussion comment and has to find
    # the claim in the history.
    api = GitHub([
        comment(10, "alice", "I would like to take this one."),
        comment(11, "bob", "The stack trace above is from the nightly build."),
    ])
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1]) == 0
    assert not api.issue["assignees"]
    assert len(api.replies) == 1
    assert api.replies[0].startswith("<!-- auto-claim:10:hint -->\n@alice, ")


def test_hint_goes_to_the_earliest_claim_of_the_author(tmp_path, monkeypatch):
    api = GitHub([
        comment(10, "alice", "I'll take this"),
        comment(11, "alice", "Actually, I would like to take this one too."),
    ])
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1]) == 0
    assert [reply.split("\n")[0] for reply in api.replies] == ["<!-- auto-claim:10:hint -->"]


def test_command_after_the_hint_assigns(tmp_path, monkeypatch):
    api = GitHub([comment(body="I would like to take this one too.")])
    run_cli(tmp_path, monkeypatch, api)
    api.comments.append(comment(12, "alice", "/claim"))
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1]) == 0
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert any(":assigned -->" in reply for reply in api.replies)


@pytest.mark.parametrize(
    "case",
    ["no-opt-in", "assigned", "maintainer", "second-claimant", "withdrew", "discussion",
     "open-pr", "released-before", "edited-earlier-claim", "edited-this-claim"],
)
def test_no_hint_where_the_command_would_not_assign(tmp_path, monkeypatch, case):
    prose = "I'd like to take this one."
    api = GitHub([comment(body=prose)])
    trigger = api.comments[0]
    if case == "no-opt-in":
        api.issue["labels"] = [{"name": "good first issue"}]
    if case == "assigned":
        api.issue["assignees"] = [{"login": "carol"}]
    if case == "maintainer":
        trigger["author_association"] = "OWNER"
    if case == "second-claimant":
        api.comments = [comment(9, "bob", "I'll take this"), trigger]
    if case == "withdrew":
        api.comments = [comment(9, "alice", "I am no longer working on this."), trigger]
    if case == "discussion":
        trigger["body"] = "I think the fix is in parser.py."
    if case == "open-pr":
        api.open_pr = True
    if case == "released-before":
        api.timeline = [{"event": "unassigned"}]
    # An edited claim makes a later /claim a case for the maintainer (claim_ambiguity),
    # so the reply must not promise an assignment.
    if case == "edited-earlier-claim":
        earlier = comment(9, "alice", "I'll take this", updated_at="2026-11-01T11:00:00Z")
        api.comments = [earlier, trigger]
    if case == "edited-this-claim":
        trigger["updated_at"] = "2026-11-01T11:00:00Z"
    before = list(api.issue["assignees"])
    assert run_cli(tmp_path, monkeypatch, api, trigger=trigger) == 0
    assert api.issue["assignees"] == before
    assert not [reply for reply in api.replies if ":hint -->" in reply]


def test_prose_takeover_on_an_assigned_prepared_issue_is_labelled(tmp_path, monkeypatch):
    """No hint and no assignment, but the request must not vanish (#1668)."""
    api = GitHub([comment(body="I would like to take this if carol has stepped away.")],
                 assignees=["carol"])
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert api.issue["assignees"] == [{"login": "carol"}]
    assert {"name": "claim-pending"} in api.issue["labels"]
    assert not api.replies


@pytest.mark.parametrize("change", [{"state": "closed"}, {"locked": True}])
def test_takeover_on_a_prepared_issue_closed_or_locked_meanwhile_is_not_labelled(
    tmp_path, monkeypatch, change
):
    """The comment saw an open, assigned issue; it was closed or locked while the
    run was queued. The event snapshot must not carry the label past that."""
    api = GitHub([comment(body="I would like to take this if carol has stepped away.")],
                 assignees=["carol"])
    api.before_read = lambda _reads: api.issue.update(change)
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert {"name": "claim-pending"} not in api.issue["labels"]


def test_takeover_prose_with_a_command_on_an_assigned_prepared_issue_is_labelled(
    tmp_path, monkeypatch
):
    api = GitHub(
        [comment(body="I would like to take this if carol has stepped away.\n/claim")],
        assignees=["carol"],
    )
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert api.issue["assignees"] == [{"login": "carol"}]
    assert {"name": "claim-pending"} in api.issue["labels"]


def test_claim_on_a_free_prepared_issue_is_not_relabelled_after_an_assignment(
    tmp_path, monkeypatch
):
    """The comment saw a free issue; a maintainer assigned someone else while the
    run was queued. That is an answered claim, not a takeover request."""
    api = GitHub([comment(body="I'd like to take this one.")])

    def assign_meanwhile(_reads):
        api.issue["assignees"] = [{"login": "carol"}]

    api.before_read = assign_meanwhile
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert {"name": "claim-pending"} not in api.issue["labels"]


def test_prose_takeover_is_labelled_when_the_assignee_used_the_command(tmp_path, monkeypatch):
    """Most assignments on prepared issues come from /claim, so the history holds a
    command. The takeover request must be seen there too."""
    api = GitHub(
        [
            comment(9, "carol", "/claim"),
            comment(10, "alice", "I would like to take this if carol has stepped away."),
        ],
        assignees=["carol"],
    )
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1]) == 0
    assert api.issue["assignees"] == [{"login": "carol"}]
    assert {"name": "claim-pending"} in api.issue["labels"]

    # A later comment re-runs the reconciliation; the label must survive it.
    api.comments.append(comment(11, "dave", "Any update on this?"))
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1]) == 0
    assert {"name": "claim-pending"} in api.issue["labels"]


def test_prose_claim_is_still_labelled_pending(tmp_path, monkeypatch):
    api = GitHub([comment(body="I would like to take this one too, unless someone else is on it.")])
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert {"name": "claim-pending"} in api.issue["labels"]


@pytest.mark.parametrize(
    "labels",
    [("auto-assign",), ("bug", "help wanted", "auto-assign"), ("good first issue", "auto-assign")],
)
def test_auto_assign_label_alone_opts_an_issue_in(tmp_path, monkeypatch, labels):
    # #1998 was a bug with `help wanted`: scope settled, but the command did nothing
    # because the issue was not also a good first issue.
    api = GitHub(labels=labels)
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert any(":assigned -->" in reply for reply in api.replies)


@pytest.mark.parametrize(
    "change", ["closed", "locked", "no-opt-in", "bot", "pr"]
)
def test_ineligible_issue_or_comment_never_assigns(tmp_path, monkeypatch, change):
    api = GitHub()
    if change == "closed":
        api.issue["state"] = "closed"
    if change == "locked":
        api.issue["locked"] = True
    if change == "no-opt-in":
        api.issue["labels"] = [{"name": "good first issue"}]
    if change == "bot":
        api.comments[0]["user"]["type"] = "Bot"
    if change == "pr":
        api.issue["pull_request"] = {"url": "some-pr"}
    assert run_cli(tmp_path, monkeypatch, api) == 0
    assert not api.issue["assignees"] and not api.replies


def test_earliest_claim_wins_even_when_later_event_runs_first(tmp_path, monkeypatch):
    api = GitHub([comment(11, "bob"), comment(10, "alice")])
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[0]) == 0
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert any("@bob" in r and "already" in r for r in api.replies)
    count = len(api.replies)
    assert run_cli(tmp_path, monkeypatch, api, trigger=api.comments[0]) == 0
    assert len(api.replies) == count


@pytest.mark.parametrize("login", ["alice", "ALICE"])
def test_command_confirms_own_earlier_prose_claim(tmp_path, monkeypatch, login):
    api = GitHub(
        [comment(9, login, "I can take this one."), comment()],
        labels=("good first issue", "auto-assign", "claim-pending"),
    )
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1])
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1])
    assert [a["login"].lower() for a in api.issue["assignees"]] == ["alice"]
    assert len(api.replies) == 1
    assert "<!-- auto-claim:10:assigned -->" in api.replies[0]
    assert "claim-pending" not in [x["name"] for x in api.issue["labels"]]


@pytest.mark.parametrize("competing_body", ["/claim", "I'd like to take this one."])
def test_own_confirmation_cannot_bypass_an_intervening_claim(
    tmp_path, monkeypatch, competing_body
):
    api = GitHub(
        [
            comment(8, "alice", "I can take this one."),
            comment(9, "bob", competing_body),
            comment(),
        ]
    )
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert not api.issue["assignees"]
    assert any("maintainer" in r for r in api.replies)


def test_confirmed_prose_claim_wins_over_a_later_claim(tmp_path, monkeypatch):
    api = GitHub(
        [comment(9, "alice", "I can take this one."), comment(), comment(11, "bob")]
    )
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert any("<!-- auto-claim:10:assigned -->" in r for r in api.replies)
    assert any("@bob" in r and "already assigned" in r for r in api.replies)


@pytest.mark.parametrize(
    "reason", ["edited-prose", "edited-command", "withdrawal", "open-pr", "released"]
)
def test_own_confirmation_preserves_safety_checks(tmp_path, monkeypatch, reason):
    api = GitHub([comment(8, "alice", "I can take this one."), comment()])
    if reason.startswith("edited"):
        index = 1 if reason == "edited-command" else 0
        api.comments[index]["updated_at"] = "2026-11-01T11:00:00Z"
    if reason == "withdrawal":
        api.comments.insert(1, comment(9, "alice", "I'm withdrawing my claim."))
    if reason == "open-pr":
        api.open_pr = True
    if reason == "released":
        api.timeline = [{"event": "unassigned"}]
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert not api.issue["assignees"]
    assert any("maintainer" in r for r in api.replies)


def test_existing_assignment_is_preserved_and_claimant_told_once(tmp_path, monkeypatch):
    api = GitHub(assignees=("carol",))
    run_cli(tmp_path, monkeypatch, api)
    run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "carol"}]
    assert len(api.replies) == 1 and "already" in api.replies[0]


@pytest.mark.parametrize(
    "earlier",
    [
        "I'd like to take this one.",
        "I'd like to work on this issue.",
        "Could you assign this to me?",
    ],
)
def test_prior_natural_claim_requires_manual_confirmation(
    tmp_path, monkeypatch, earlier
):
    api = GitHub([comment(9, "carol", earlier), comment()])
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1])
    assert not api.issue["assignees"]
    assert any("maintainer" in r for r in api.replies)
    assert {"name": "claim-pending"} in api.issue["labels"]


def referencing_pr(**fields):
    source = {
        "state": "open",
        "pull_request": {"url": "https://api.github.com/repos/owner/repo/pulls/7"},
        **fields,
    }
    return [{"event": "cross-referenced", "source": {"issue": source}}]


PR_FIELDS = {"number": 7, "repository_url": "https://api.github.com/repos/owner/repo"}


@pytest.mark.parametrize(
    "reason",
    [
        "withdrawal",
        "edited",
        "closing-pr",
        "referencing-pr",
        "referencing-pr-closes-nothing",
        "referencing-pr-closes-this",
        "referencing-pr-lookup-error",
        "referencing-pr-lookup-null",
    ],
)
def test_ambiguous_or_existing_work_stays_manual(tmp_path, monkeypatch, reason):
    api = GitHub()
    if reason == "withdrawal":
        api.comments.append(comment(11, "alice", "I'm withdrawing my claim."))
    if reason == "edited":
        api.comments[0]["updated_at"] = "2026-11-01T11:00:00Z"
    if reason == "closing-pr":
        api.open_pr = True
    if reason == "referencing-pr":
        api.timeline = referencing_pr()  # no number/repo: cannot tell, stay manual
    if reason == "referencing-pr-closes-nothing":
        api.timeline = referencing_pr(**PR_FIELDS)
    if reason == "referencing-pr-closes-this":
        api.timeline = referencing_pr(**PR_FIELDS)
        api.referencing_pr_closes = [42, 99]
    if reason.startswith("referencing-pr-lookup-"):
        api.timeline = referencing_pr(**PR_FIELDS)
        api.referencing_pr_closes = [99]
        api.pr_lookup = reason.rsplit("-", 1)[1]
    run_cli(tmp_path, monkeypatch, api)
    assert not api.issue["assignees"]
    assert any("maintainer" in r for r in api.replies)


def test_pr_fixing_another_issue_that_only_mentions_this_one_is_no_work(
    tmp_path, monkeypatch
):
    # #1814: open PR #1830 ("Fixes #1816") named the issue in passing.
    api = GitHub()
    api.timeline = referencing_pr(**PR_FIELDS)
    api.referencing_pr_closes = [99]
    run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert not any("maintainer" in r for r in api.replies)


def test_collaborator_can_claim(tmp_path, monkeypatch):
    api = GitHub([comment(author_association="COLLABORATOR")])
    run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "alice"}]


def test_maintainer_prose_is_not_claim_history(tmp_path, monkeypatch):
    # #2068: a maintainer settling scope in prose that reads like a claim or a
    # withdrawal must not send a free issue's /claim to manual confirmation.
    api = GitHub(
        [
            comment(
                10,
                "doobidoo",
                "The content exists in another store and no longer names it",
                author_association="OWNER",
            ),
            comment(11, "alice", "/claim"),
        ]
    )
    run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert not any("maintainer" in r for r in api.replies)


def test_own_withdrawal_still_blocks_the_command(tmp_path, monkeypatch):
    # The same phrase from the claiming contributor stays a withdrawal (#2068).
    api = GitHub(
        [
            comment(10, "alice", "I am no longer working on this"),
            comment(11, "alice", "/claim"),
        ]
    )
    run_cli(tmp_path, monkeypatch, api)
    assert not api.issue["assignees"]
    assert {"name": "claim-pending"} in api.issue["labels"]


def test_retry_after_failed_confirmation_does_not_assign_twice(tmp_path, monkeypatch):
    api = GitHub()
    api.fail_comment = True
    with pytest.raises(subprocess.CalledProcessError):
        run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "alice"}]
    api.fail_comment = False
    run_cli(tmp_path, monkeypatch, api)
    run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "alice"}]
    assert len(api.replies) == 1


def test_api_silently_ignoring_assignment_is_not_success(tmp_path, monkeypatch):
    api = GitHub()
    api.silent_assignment = True
    with pytest.raises(RuntimeError, match="assignment"):
        run_cli(tmp_path, monkeypatch, api)
    assert not api.replies


def test_concurrent_manual_assignment_does_not_get_success_reply(tmp_path, monkeypatch):
    api = GitHub()
    api.before_assign = lambda: api.issue["assignees"].append({"login": "carol"})
    with pytest.raises(RuntimeError, match="assignment"):
        run_cli(tmp_path, monkeypatch, api)
    assert not api.replies


def test_spoofed_bot_marker_does_not_hide_confirmation(tmp_path, monkeypatch):
    api = GitHub([comment(), comment(11, "mallory", "<!-- auto-claim:10:assigned -->")])
    run_cli(tmp_path, monkeypatch, api)
    assert len(api.replies) == 1


def test_non_claim_event_reconciles_an_earlier_queued_claim(tmp_path, monkeypatch):
    api = GitHub([comment(), comment(11, "bob", "Looking forward to this")])
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[1])
    assert api.issue["assignees"] == [{"login": "alice"}]


def test_dry_run_is_offline_and_does_not_promise_assignment(
    tmp_path, monkeypatch, capsys
):
    api = GitHub()
    run_cli(tmp_path, monkeypatch, api, dry=True)
    assert not api.calls
    assert "skipped" in capsys.readouterr().out


def test_manual_unassignment_does_not_reactivate_an_old_claim(tmp_path, monkeypatch):
    api = GitHub()
    run_cli(tmp_path, monkeypatch, api)
    api.issue["assignees"] = []
    api.timeline = [{"event": "unassigned"}]
    run_cli(tmp_path, monkeypatch, api, trigger=comment(12, "carol", "Free again"))
    assert not api.issue["assignees"]


def test_claim_in_multiline_inline_code_is_not_a_command(tmp_path, monkeypatch):
    api = GitHub([comment(body="Example: `hello\n/claim\nworld`")])
    run_cli(tmp_path, monkeypatch, api)
    assert not api.issue["assignees"]


def test_late_page_claim_is_not_lost(tmp_path, monkeypatch):
    api = GitHub([comment(20 + i, "carol", "A discussion") for i in range(101)])
    api.comments.extend([comment(9, "carol", "I'd like to take this one."), comment()])
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert not api.issue["assignees"]
    assert any("maintainer" in r for r in api.replies)


@pytest.mark.parametrize("change", ["assigned", "closed", "locked", "disabled"])
def test_live_change_before_write_is_respected(tmp_path, monkeypatch, change):
    api = GitHub()

    def update(reads):
        if reads != 2:
            return
        if change == "assigned":
            api.issue["assignees"] = [{"login": "carol"}]
        if change == "closed":
            api.issue["state"] = "closed"
        if change == "locked":
            api.issue["locked"] = True
        if change == "disabled":
            api.issue["labels"] = []

    api.before_read = update
    run_cli(tmp_path, monkeypatch, api)
    assert not any(args[1].endswith("/assignees") for args, _ in api.calls)
    assert not any("assigned to you" in r for r in api.replies)


def test_retry_after_failed_recheck_does_not_repeat_confirmation(tmp_path, monkeypatch):
    api = GitHub()
    api.fail_recheck = True
    with pytest.raises(subprocess.CalledProcessError):
        run_cli(tmp_path, monkeypatch, api)
    assert len(api.replies) == 1
    api.fail_recheck = False
    run_cli(tmp_path, monkeypatch, api)
    assert len(api.replies) == 1


def test_deleted_comment_author_does_not_break_confirmation(tmp_path, monkeypatch):
    api = GitHub([comment(), comment(11, body="Old comment", user=None)])
    run_cli(tmp_path, monkeypatch, api)
    assert api.issue["assignees"] == [{"login": "alice"}]


@pytest.mark.parametrize(
    "body",
    [
        "I want to work on this",
        "I would like to take this issue",
        "Can I work on this?",
        "I will work on this",
        "I plan to work on this",
        "I intend to take this issue",
        "I'll fix this",
        "I can handle this",
    ],
)
def test_prior_claim_intent_prevents_automatic_assignment(tmp_path, monkeypatch, body):
    api = GitHub([comment(9, "carol", body), comment()])
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert not api.issue["assignees"]
    assert {"name": "claim-pending"} in api.issue["labels"]


def test_discussion_does_not_repeat_a_successful_check_refresh(tmp_path, monkeypatch):
    api = GitHub()
    run_cli(tmp_path, monkeypatch, api)
    before = len([args for args, _ in api.calls if "--wait-for-check" in args])
    assert before == 1
    discussion = comment(12, "carol", "How is this progressing?")
    api.comments.append(discussion)
    run_cli(tmp_path, monkeypatch, api, trigger=discussion)
    after = len([args for args, _ in api.calls if "--wait-for-check" in args])
    assert after == before


def test_successful_refresh_is_recorded_only_after_it_succeeds(tmp_path, monkeypatch):
    api = GitHub()
    api.fail_recheck = True
    with pytest.raises(subprocess.CalledProcessError):
        run_cli(tmp_path, monkeypatch, api)
    assert "<!-- auto-claim:10:refreshed -->" not in api.replies[0]
    api.fail_recheck = False
    run_cli(tmp_path, monkeypatch, api)
    assert "<!-- auto-claim:10:refreshed -->" in api.replies[0]


@pytest.mark.parametrize(
    "body",
    [
        "I will take this edge case into account",
        "I'd like to work on this approach with you",
        "Can I take this approach instead of the other one?",
        "I'll implement this approach",
        "I plan to fix this edge case",
    ],
)
def test_technical_discussion_does_not_reserve_the_issue(tmp_path, monkeypatch, body):
    api = GitHub([comment(9, "carol", body), comment()])
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert api.issue["assignees"] == [{"login": "alice"}]


@pytest.mark.parametrize(
    "body",
    [
        "I can't work on this anymore",
        "I cannot continue with this",
        "I'm unable to work on this",
        "I’m not working on this anymore",
    ],
)
def test_withdrawal_prevents_a_queued_assignment(tmp_path, monkeypatch, body):
    api = GitHub([comment(), comment(11, "alice", body)])
    run_cli(tmp_path, monkeypatch, api)
    assert not api.issue["assignees"]
    assert {"name": "claim-pending"} in api.issue["labels"]


@pytest.mark.parametrize(
    "body",
    [
        "/claim `@bob`",
        "/claim ``@bob``",
        "/claim `extra\nargument`",
        "/claim <!-- @bob -->",
    ],
)
def test_hidden_arguments_do_not_turn_into_standalone_commands(
    tmp_path, monkeypatch, body
):
    api = GitHub([comment(body=body)])
    run_cli(tmp_path, monkeypatch, api)
    assert not api.issue["assignees"]


@pytest.mark.parametrize("read_number", [1, 2])
@pytest.mark.parametrize("association", ["CONTRIBUTOR", "COLLABORATOR"])
@pytest.mark.parametrize("later_event", [False, True])
def test_disabling_automation_preserves_pending_claims(
    tmp_path, monkeypatch, read_number, association, later_event
):
    api = GitHub([comment(author_association=association)])
    if later_event:
        api.comments.append(comment(11, "bob", "A follow-up question"))

    def disable(reads):
        if reads == read_number:
            api.issue["labels"] = [{"name": "good first issue"}]

    api.before_read = disable
    run_cli(tmp_path, monkeypatch, api, trigger=api.comments[-1])
    assert not api.issue["assignees"]
    assert {"name": "claim-pending"} in api.issue["labels"]
