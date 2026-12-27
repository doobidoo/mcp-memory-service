"""Unit tests for scripts/maintenance/github_triage_digest.py, against canned API data."""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "maintenance" / "github_triage_digest.py"
NOW = dt.datetime(2026, 9, 28, 4, 0, tzinfo=dt.timezone.utc)


@pytest.fixture(scope="module")
def digest():
    spec = importlib.util.spec_from_file_location("github_triage_digest", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stamp(days_ago: float) -> str:
    return (NOW - dt.timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def issue(number, days_old=30, comments=0, labels=(), pr=False, author="someone"):
    item = {
        "number": number,
        "title": f"item {number}",
        "user": {"login": author},
        "created_at": stamp(days_old),
        "updated_at": stamp(days_old),
        "comments": comments,
        "labels": [{"name": n} for n in labels],
    }
    if pr:
        item["pull_request"] = {"url": "x"}
    return item


def fake_get(issues, pulls, comments_by_issue=None):
    """Answer the paths collect() asks for; record every path requested."""
    comments_by_issue = comments_by_issue or {}
    calls = []

    def get(path):
        calls.append(path)
        if path.startswith("/issues?"):
            return issues if "page=1" in path else []
        if path.startswith("/pulls?"):
            return pulls if "page=1" in path else []
        number = int(path.split("/")[2])
        return comments_by_issue.get(number, [])

    get.calls = calls
    return get


def test_pull_requests_are_not_counted_as_issues(digest):
    pr = issue(7, pr=True)
    get = fake_get([issue(1, labels=["bug"]), pr], [pr])
    data = digest.collect(get, 14, NOW)
    assert [i["number"] for i in data["open_issues"]] == [1]
    assert [p["number"] for p in data["open_pulls"]] == [7]


def test_review_replies_get_priority_in_the_digest(digest):
    data = digest.collect(fake_get([issue(n, days_old=0.1) for n in range(1, 9)], []), 14, NOW)
    data["waiting_reviewer"] = [dict(issue(80), threads=[
        "https://github.com/doobidoo/mcp-memory-service/pull/80#discussion_r1"])]
    text = digest.render(data, 14, NOW)
    assert text.index("Review threads awaiting reviewer reply") < text.index("New in the last 24h")
    assert "[thread](https://github.com/doobidoo/mcp-memory-service/pull/80#discussion_r1)" in text
    assert len(text.splitlines()) <= digest.MAX_LINES


def test_digest_issue_is_excluded_everywhere(digest):
    get = fake_get([issue(1400, days_old=0.1), issue(2)], [])
    data = digest.collect(get, 14, NOW, digest_issue=1400)
    for key in ("open_issues", "new_issues", "stale", "unlabelled"):
        assert 1400 not in [i["number"] for i in data[key]], key


def test_stale_uses_the_last_commenter_not_the_author(digest):
    # Opened by the maintainer, last word from someone else: needs a reply.
    waiting = issue(3, comments=2, author="doobidoo")
    # Opened by someone else, last word from the maintainer: answered.
    answered = issue(4, comments=101)
    get = fake_get(
        [waiting, answered],
        [],
        {3: [{"user": {"login": "doobidoo"}}, {"user": {"login": "reporter"}}],
         4: [{"user": {"login": "doobidoo"}}]},
    )
    data = digest.collect(get, 14, NOW)
    assert [i["number"] for i in data["stale"]] == [3]
    # 101 comments span two pages; the lookup must read the second one.
    assert "/issues/4/comments?per_page=100&page=2" in get.calls


def test_uncommented_issue_counts_the_author_as_last_speaker(digest):
    # A maintainer's own tracker with no comments is not waiting on the maintainer.
    tracker = issue(5, author="doobidoo")
    # A report nobody has answered still is.
    report = issue(6)
    data = digest.collect(fake_get([tracker, report], []), 14, NOW)
    assert [i["number"] for i in data["stale"]] == [6]


def test_lookup_cap_is_reported_not_silent(digest):
    aged = [issue(n) for n in range(1, digest.STALE_LOOKUP_CAP + 4)]
    data = digest.collect(fake_get(aged, []), 14, NOW)
    assert data["stale_unchecked"] == 3
    text = digest.render(data, 14, NOW)
    assert "3 further aged item(s) not checked" in text
    assert len(text.splitlines()) <= digest.MAX_LINES


def test_digest_neither_mentions_nor_cross_references(digest):
    item = issue(5, days_old=0.1, author="reporter")
    data = digest.collect(fake_get([item], [issue(6, days_old=0.1, pr=True)]), 14, NOW)
    text = digest.render(data, 14, NOW)
    assert "`#5`" in text and "`reporter`" in text
    for line in text.splitlines():
        stripped = line.replace("`#5`", "").replace("`#6`", "")
        assert "#5" not in stripped and "#6" not in stripped, line
        assert "@" not in line, line


def test_titles_cannot_ping_or_cross_reference(digest):
    item = issue(8, days_old=0.1)
    item["title"] = "follow-up to #1146, reported by @someone"
    text = digest.render(digest.collect(fake_get([item], []), 14, NOW), 14, NOW)
    assert "#1146" not in text and "@someone" not in text
    assert "follow-up to #\u200b1146, reported by @\u200bsomeone" in text


def test_issue_urls_in_titles_are_not_linked(digest):
    item = issue(9, days_old=0.1)
    item["title"] = "see https://github.com/doobidoo/mcp-memory-service/issues/1146"
    text = digest.render(digest.collect(fake_get([item], []), 14, NOW), 14, NOW)
    assert "https://" not in text


def test_pagination_cap_is_reported_and_survives_the_line_cap(digest):
    full = [issue(n) for n in range(1, digest.PER_PAGE + 1)]

    def get(path):
        if path.startswith("/issues?"):
            return full
        if path.startswith("/pulls?"):
            return []
        return [{"user": {"login": "doobidoo"}}]

    data = digest.collect(get, 14, NOW)
    assert data["truncated"] is True
    text = digest.render(data, 14, NOW)
    # Right under the header, so the MAX_LINES cut at the bottom cannot drop it.
    assert "counts and sections are partial" in text.splitlines()[2]
    assert digest.collect(fake_get([issue(1)], []), 14, NOW)["truncated"] is False


def test_line_cap_keeps_the_footer_and_the_cap_warning(digest):
    # Enough of every section to overflow MAX_LINES, plus a full page to trip the cap.
    new = [issue(n, days_old=0.1, author="a") for n in range(1, 8)]
    old = [issue(n) for n in range(100, 100 + digest.PER_PAGE - 7)]
    pulls = [issue(n, days_old=0.1, pr=True) for n in range(900, 906)]
    data = digest.collect(fake_get(new + old, pulls), 14, NOW)
    data["truncated"] = True
    lines = digest.render(data, 14, NOW).splitlines()
    assert len(lines) == digest.MAX_LINES
    assert "counts and sections are partial" in lines[2]
    assert lines[-1].endswith("No action was taken automatically._")


def test_no_section_header_is_left_without_items(digest):
    # Every section full, plus the cap warning and the stale-cap note, at every
    # size of the unlabelled list: no header may end up with zero items under it.
    for extra in range(0, 12):
        new = [issue(n, days_old=0.1, author="a", labels=["x"]) for n in range(1, 8)]
        old = [issue(n) for n in range(100, 100 + digest.STALE_LOOKUP_CAP + 3 + extra)]
        pulls = [issue(n, days_old=0.1, pr=True) for n in range(900, 906)]
        data = digest.collect(fake_get(new + old, pulls), 14, NOW)
        data["truncated"] = True
        lines = digest.render(data, 14, NOW).splitlines()
        assert len(lines) <= digest.MAX_LINES
        assert lines[-1].endswith("No action was taken automatically._")
        for n, line in enumerate(lines):
            if line.startswith("**"):
                assert lines[n + 1].startswith("- "), (extra, line)
        shown = [l for l in lines if l.startswith("**")]
        assert len(shown) == 4 or "No room in" in lines[-2], extra


def test_takeover_candidates_are_listed_first(digest):
    data = digest.collect(fake_get([issue(n, days_old=0.1) for n in range(1, 9)], []), 14, NOW)
    data["waiting_reviewer"] = [dict(issue(80), threads=["https://x/80#r1"])]
    data["takeover"] = [{"number": 81, "title": "stalled fix"}]
    text = digest.render(data, 14, NOW)
    assert text.index("Ready for maintainer takeover") < text.index("Review threads awaiting")
    assert "`#81` stalled fix" in text


def digest_thread(number=1359):
    thread = issue(number, author="doobidoo")
    thread.update(title="Maintainer triage digest", body="Original digest",
                  labels=[{"name": "housekeeping"}, {"name": "automated"}])
    return thread


def bot_comment(body="### Triage digest — 2026-12-18 04:00 UTC"):
    return {"user": {"login": "github-actions[bot]"}, "body": body}


@pytest.mark.parametrize("count", [14, 15, 81])
def test_rotation_counts_only_bot_digests(digest, count):
    old = digest_thread()
    comments = [bot_comment()] * count + [
        bot_comment("Other automation"),
        dict(bot_comment(), user={"login": "someone"}),
    ]
    writes = []

    def api(path, method="GET", body=None):
        if method == "GET":
            assert path.startswith("/issues/1359/comments?")
            return comments
        writes.append((method, path, body))
        if path == "/issues":
            return issue(2000, labels=body["labels"], author="github-actions[bot]")

    digest.post_rotating(api, [old], "today")
    if count == 14:
        assert writes == [("POST", "/issues/1359/comments", {"body": "today"})]
        return
    assert writes[0][:2] == ("POST", "/issues")
    assert "#1359" in writes[0][2]["body"]
    assert set(writes[0][2]["labels"]) == {"automated", "housekeeping", "triage-digest"}
    assert writes[1] == ("POST", "/issues/2000/comments", {"body": "today"})
    assert "#2000" in writes[2][2]["body"]
    assert writes[3] == ("PATCH", "/issues/1359", {"state": "closed"})


@pytest.mark.parametrize("failure", ["/issues", "/issues/2000/comments"])
def test_failed_rotation_preserves_old_issue(digest, failure):
    def api(path, method="GET", body=None):
        assert method != "PATCH"
        if path == failure:
            raise SystemExit("failed")
        if method == "GET":
            return [bot_comment()] * 15
        return issue(2000, labels=body["labels"], author="github-actions[bot]")

    with pytest.raises(SystemExit, match="failed"):
        digest.post_rotating(api, [digest_thread()], "today")


def test_resume_rotation_without_duplicate_link(digest):
    successor = digest_thread(2000)
    successor["body"] = "Previous digest: #1359"
    writes = []

    def api(path, method="GET", body=None):
        if method == "GET":
            return [bot_comment()] * 15 + [bot_comment("Continued in #2000.")]
        writes.append((method, path))

    digest.post_rotating(api, [successor, digest_thread()], "next")
    assert writes == [("POST", "/issues/2000/comments"), ("PATCH", "/issues/1359")]


def test_ambiguous_threads_do_not_write(digest):
    with pytest.raises(SystemExit, match="Ambiguous"):
        digest.post_rotating(pytest.fail, [digest_thread(), digest_thread(2000)], "x")


def test_rotation_dry_run_excludes_only_managed_threads(digest, monkeypatch, capsys):
    active = digest_thread(2000)
    active["user"]["login"] = "github-actions[bot]"
    active["labels"] = [{"name": "triage-digest"}]
    other = dict(active, number=2001, user={"login": "someone"})
    get = fake_get([digest_thread(), active, other], [])
    monkeypatch.setattr(digest, "make_api", lambda token: get)
    monkeypatch.setenv("GH_TOKEN", "test")
    monkeypatch.setattr("sys.argv", ["digest", "--rotate"])
    assert digest.main() == 0
    assert "1 open issues" in capsys.readouterr().out


def test_first_publish_creates_label_and_thread(digest, monkeypatch):
    writes = []

    def api(path, method="GET", body=None):
        if method == "GET":
            return []
        writes.append((method, path))
        if path == "/issues":
            return issue(42, labels=body["labels"], author="github-actions[bot]")

    monkeypatch.setattr(digest, "make_api", lambda token: api)
    monkeypatch.setenv("GH_TOKEN", "test")
    monkeypatch.setattr("sys.argv", ["digest", "--rotate", "--post"])
    assert digest.main() == 0
    assert writes == [
        ("POST", "/labels"),
        ("POST", "/issues"),
        ("POST", "/issues/42/comments"),
    ]


def test_partial_scan_blocks_even_known_thread(digest, monkeypatch):
    monkeypatch.setattr(digest, "MAX_PAGES", 1)
    monkeypatch.setattr(digest, "PER_PAGE", 1)
    get = fake_get([digest_thread()], [])
    monkeypatch.setattr(digest, "make_api", lambda token: get)
    monkeypatch.setenv("GH_TOKEN", "test")
    monkeypatch.setattr("sys.argv", ["digest", "--rotate", "--post"])
    with pytest.raises(SystemExit, match="Incomplete scan"):
        digest.main()


def test_rotation_counts_reports_beyond_five_pages(digest):
    writes = []

    def api(path, method="GET", body=None):
        if method == "GET":
            page = int(path.rsplit("=", 1)[1])
            assert page <= 6
            if page <= 5:
                return [bot_comment("Other automation")] * 100
            return [bot_comment()] * 15
        writes.append(path)
        if path == "/issues":
            return issue(2000, labels=body["labels"], author="github-actions[bot]")

    digest.post_rotating(api, [digest_thread()], "today")
    assert writes[:2] == ["/issues", "/issues/2000/comments"]


def test_daily_window_covers_21_issues_in_two_days(digest):
    aged = [issue(n, comments=1) for n in range(1, 22)]
    checked = set()
    for day in (0, 1):
        get = fake_get(aged, [])
        data = digest.collect(get, 14, NOW + dt.timedelta(days=day))
        assert len([path for path in get.calls if "/comments?" in path]) == 20
        assert data["stale_unchecked"] == 1
        checked.update(i["number"] for i in data["stale"])
    assert checked == set(range(1, 22))


def test_one_action_per_pr_even_if_also_new_and_open(digest):
    pr = issue(81, days_old=0.2, pr=True)
    data = digest.collect(fake_get([], [pr]), 14, NOW)
    data["waiting_reviewer"] = [dict(pr, threads=["https://x/81#r1"])]
    data["takeover"] = [pr]
    text = digest.render(data, 14, NOW)
    assert text.count("`#81`") == 1
    assert "Ready for maintainer takeover" in text
    assert "1 open PRs" in text


def comment(days, body, actor="contributor"):
    return {
        "event": "commented", "user": {"login": actor}, "body": body,
        "created_at": stamp(days), "updated_at": stamp(days),
    }


def claim_history(days=6):
    return [
        comment(days + 1, "I'd like to work on this."),
        {"event": "assigned", "assignee": {"login": "contributor"},
         "created_at": stamp(days)},
    ]


def claim_digest(digest, events, **overrides):
    item = issue(41, days_old=12, labels=["bug"])
    item.update(assignees=[{"login": "contributor"}],
                comments=sum(e["event"] == "commented" for e in events))
    item.update(overrides)
    get = fake_get([item], [], {41: events})
    data = digest.collect(get, 14, NOW)
    return digest.render(data, 14, NOW)


def test_claim_deadline_starts_at_assignment_and_draft_does_not_expire(digest):
    assert "Claim follow-up" not in claim_digest(digest, claim_history(2.99))
    for age in (3, 8):
        text = claim_digest(digest, claim_history(age))
        assert "Claim follow-up" in text
        assert text.count("Are you still working on this?") == 1
        assert "`#41`" in text and "contributor" not in text
        assert "release" not in text


def test_only_confirmed_maintainer_question_starts_two_day_clock(digest):
    for days, actor, due in ((1.99, "doobidoo", False), (2, "doobidoo", True),
                            (2, "stranger", False)):
        events = claim_history() + [comment(days, digest.CLAIM_QUESTION, actor)]
        text = claim_digest(digest, events)
        assert ("decide whether to release" in text) is due
        if actor == "doobidoo":
            assert digest.CLAIM_QUESTION not in text
    events = claim_history() + [comment(2, "Thanks!", "doobidoo")]
    assert "decide whether to release" not in claim_digest(digest, events)


@pytest.mark.parametrize("days", [1, 3])
def test_update_restarts_three_days_after_a_question(digest, days):
    events = claim_history(9) + [
        comment(5, digest.CLAIM_QUESTION, "doobidoo"), comment(days, "Private detail"),
    ]
    text = claim_digest(digest, events)
    assert "decide whether to release" not in text
    assert "Private detail" not in text
    assert (digest.CLAIM_QUESTION in text) is (days == 3)


@pytest.mark.parametrize("extra, overrides", [
    ([], {"comments": 5}),
    ([], {"title": "[RFC] proposal"}),
    ([], {"labels": [{"name": "claim-pending"}]}),
    ([], {"assignees": [{"login": "contributor"}, {"login": "other"}]}),
    ([{"event": "cross-referenced", "source": {"issue": {
        "state": "closed", "pull_request": {"merged_at": stamp(3)}}}}], {}),
    ([{"event": "unassigned"}], {}),
    ([comment(4, "I withdraw.")], {}),
    ([{"event": "labeled"}] * 98, {}),
])
def test_uncertain_claims_require_manual_review(digest, extra, overrides):
    text = claim_digest(digest, claim_history() + extra, **overrides)
    assert "review manually" in text
    assert digest.CLAIM_QUESTION not in text
    assert "decide whether to release" not in text


def test_assignment_without_claim_and_open_draft_are_not_overdue(digest):
    events = claim_history()
    for history in (events[1:], [comment(7, "> /claim"), events[1]],
                    events + [{"event": "cross-referenced", "source": {"issue": {
                        "state": "open", "draft": True, "pull_request": {}}}}]):
        assert digest.CLAIM_QUESTION not in claim_digest(digest, history)


def timeline_numbers(paths):
    return [int(p.split("/")[2]) for p in paths if "/timeline?" in p]


def test_claim_lookup_budget_rotates_and_excludes_unassigned(digest):
    assigned = [dict(issue(n, days_old=12), assignees=[{"login": "dev"}])
                for n in range(1, 12)]
    checked = set()
    for day in (0, 1):
        get = fake_get(assigned + [issue(12, days_old=9)], [])
        data = digest.collect(get, 14, NOW + dt.timedelta(days=day))
        numbers = timeline_numbers(get.calls)
        assert len(numbers) == 10
        assert "1 claim history unchecked" in digest.render(data, 14, NOW)
        checked.update(numbers)
    assert checked == set(range(1, 12))


def test_exclude_edited_questions_and_commands_with_arguments(digest):
    events = claim_history() + [
        dict(comment(2, digest.CLAIM_QUESTION, "doobidoo"), updated_at=stamp(1)),
    ]
    assert "review manually" in claim_digest(digest, events)
    assert "review manually" in claim_digest(
        digest, [comment(7, "/claim @someone"), claim_history()[1]]
    )


def test_missing_pull_listing_cannot_be_treated_as_no_pr(digest):
    item = dict(issue(41, comments=1), assignees=[{"login": "contributor"}])

    def get(path):
        if path.startswith("/pulls?"):
            return None
        return [item] if path.startswith("/issues?") else claim_history()

    with pytest.raises(SystemExit, match="Incomplete"):
        digest.collect(get, 14, NOW)


def test_no_draft_on_open_pr_before_timeline_is_updated(digest):
    item = dict(issue(41, days_old=12, comments=1), assignees=[{"login": "contributor"}])
    pr = dict(issue(42, pr=True), body="Fixes #41", draft=True)
    get = fake_get([item], [pr], {41: claim_history()})
    assert not digest.collect(get, 14, NOW)["claims"]


def test_dry_run_handles_failed_timeline_without_disclosing_details(
    digest, monkeypatch, capsys
):
    item = dict(issue(41, days_old=12, comments=1), assignees=[{"login": "contributor"}])

    def get(path):
        if "/timeline?" in path:
            raise SystemExit("private API details")
        return [item] if path.startswith("/issues?") else []

    monkeypatch.setattr(digest, "make_api", lambda token: get)
    monkeypatch.setattr(digest, "resolve_token", lambda: "unused")
    monkeypatch.setattr("sys.argv", ["github_triage_digest.py", "--rotate"])
    assert digest.main() == 0
    out, err = capsys.readouterr()
    assert "review manually" in out and "nothing posted" in err
    assert "private API details" not in out + err


def test_early_question_never_triggers_a_second_draft_or_release(digest):
    events = claim_history() + [comment(4, digest.CLAIM_QUESTION, "doobidoo")]
    text = claim_digest(digest, events)
    assert "review manually" in text
    assert digest.CLAIM_QUESTION not in text


def test_update_after_free_form_discussion_restarts_deadline(digest):
    events = claim_history() + [comment(3, "Checking in", "doobidoo"),
                                comment(1, "Working on the fix now.")]
    assert "Claim follow-up" not in claim_digest(digest, events)


@pytest.mark.parametrize("reference", [
    "someone/else#7",
    "https://github.com/other/repo/issues/7",
    "https://github.com/other/repo/issues/7#issuecomment-42",
])
def test_foreign_references_do_not_suppress_claim_follow_up(digest, reference):
    item = dict(issue(7, days_old=12, comments=1), assignees=[{"login": "contributor"}])
    pr = dict(issue(8, pr=True), body=f"Fixes {reference}")
    get = fake_get([item], [pr], {7: claim_history()})
    text = digest.render(digest.collect(get, 14, NOW), 14, NOW)
    assert digest.CLAIM_QUESTION in text


@pytest.mark.parametrize("reference", [
    "someone/else#7", "https://github.com/other/repo/issues/7", "#7",
])
def test_takeover_review_precedes_pr_references(digest, reference):
    item = dict(issue(7, days_old=12, labels=["claim-pending"]),
                assignees=[{"login": "contributor"}])
    pr = dict(issue(8, pr=True), body=f"Fixes {reference}")
    get = fake_get([item], [pr])
    text = digest.render(digest.collect(get, 14, NOW), 14, NOW)
    assert "`#7` review manually (possible takeover)" in text


def test_qualified_local_references_also_suppress_drafts(digest):
    item = dict(issue(7, days_old=12, comments=1), assignees=[{"login": "contributor"}])
    for reference in (f"{digest.REPO.upper()}#7", f"https://github.com/{digest.REPO}/issues/7"):
        pr = dict(issue(8, pr=True), body=f"Fixes {reference}")
        get = fake_get([item], [pr], {7: claim_history()})
        assert not digest.collect(get, 14, NOW)["claims"]
