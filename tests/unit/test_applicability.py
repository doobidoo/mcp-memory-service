"""The applicability contract for remedy edges (#1580).

A ``fixes`` edge that inference drew is a claim. The observations kept on it
say under which conditions the remedy was tried and what happened. These
tests hold the matcher to the RFC's table and to its own definitions, and
the validation to its vocabulary. The storage is covered in
tests/storage/test_graph_evidence.py and the handlers in
tests/test_graph_evidence.py.
"""

import pytest

from mcp_memory_service.models.applicability import (
    CONTEXT_MISSING,
    FACT_VOCABULARY,
    MATCHES,
    MISMATCHES,
    OUTCOMES,
    UNKNOWN,
    ApplicabilityError,
    build_observation,
    evaluate,
    new_namespace,
    validate_facts,
)

HELD = {
    "sqlite.extended_code": "5",
    "sqlite.transaction_phase": "writer_held_at_begin",
}
STALE = {
    "sqlite.extended_code": "517",
    "sqlite.transaction_phase": "stale_read_snapshot",
}


def namespace(*observations):
    """A record on the edge wait → snapshot with the given observations."""
    record = new_namespace("wait", "snapshot")
    for index, (conditions, outcome) in enumerate(observations, start=1):
        key = f"o{index}"
        record["observations"][key] = {
            "id": key,
            "outcome": outcome,
            "conditions": conditions,
        }
    return record


def test_bare_error_message_reports_context_missing():
    # No facts that tell the conditions apart: the verdict is unknown, no
    # observation is offered, and the note says why.
    result = evaluate(namespace((STALE, "success")), {})
    assert result == {
        "verdict": UNKNOWN,
        "observations": [],
        "note": CONTEXT_MISSING,
    }


@pytest.mark.parametrize(
    "observations, facts, verdict",
    [
        # The RFC's table. Bounded wait under a held writer and under a
        # stale snapshot; rollback + reread under a stale snapshot. The
        # fourth cell, rollback + reread under a held writer, was never
        # run: nothing is recorded for it and it reads as unknown.
        ([(HELD, "success")], HELD, MATCHES),
        ([(HELD, "success")], STALE, UNKNOWN),
        ([(STALE, "failure")], STALE, MISMATCHES),
        ([(STALE, "failure")], HELD, UNKNOWN),
        ([], STALE, UNKNOWN),
        ([], {}, UNKNOWN),
        # Both conditionally valid learnings stay readable.
        ([(HELD, "success"), (STALE, "failure")], HELD, MATCHES),
        ([(HELD, "success"), (STALE, "failure")], STALE, MISMATCHES),
        ([(STALE, "partial")], STALE, MATCHES),
        ([(STALE, "uncertain")], STALE, UNKNOWN),
        ([(STALE, "not attempted")], STALE, UNKNOWN),
        # Conflicting reports are both shown, under the verdict that keeps
        # the remedy available.
        ([(STALE, "success"), (STALE, "failure")], STALE, MATCHES),
        # A report with no result does not rescue a failure.
        ([(STALE, "failure"), (STALE, "uncertain")], STALE, MISMATCHES),
    ],
)
def test_verdicts(observations, facts, verdict):
    assert evaluate(namespace(*observations), facts)["verdict"] == verdict


def test_a_match_names_the_observations_it_rests_on():
    record = namespace((STALE, "failure"), (STALE, "success"))
    result = evaluate(record, STALE)
    assert result["verdict"] == MATCHES
    assert result["observations"] == [
        {"id": "o1", "outcome": "failure"},
        {"id": "o2", "outcome": "success"},
    ]
    assert result["note"] == "outcomes conflict"


def test_a_mismatch_carries_what_was_recorded_under_these_conditions():
    record = namespace((STALE, "failure"), (STALE, "uncertain"))
    result = evaluate(record, STALE)
    assert result["verdict"] == MISMATCHES
    assert result["observations"] == [
        {"id": "o1", "outcome": "failure"},
        {"id": "o2", "outcome": "uncertain"},
    ]
    assert result["note"] == "recorded as failing under these conditions"


def test_a_record_under_other_conditions_is_not_a_failure():
    result = evaluate(namespace((HELD, "failure")), STALE)
    assert result["verdict"] == UNKNOWN
    assert result["observations"] == []


CODE_ONLY = {"sqlite.extended_code": "517"}


def test_a_fact_the_caller_lacks_leaves_the_record_unevaluated():
    result = evaluate(namespace((STALE, "success")), CODE_ONLY)
    assert result["verdict"] == UNKNOWN
    assert result["note"] == "a recorded condition is missing from the context"


def test_a_report_under_fewer_facts_does_not_stand_for_a_narrower_context():
    # A success recorded with only the code says nothing about a context
    # that also names the phase: that attempt may have been in the other one.
    result = evaluate(namespace((CODE_ONLY, "success")), STALE)
    assert result == {
        "verdict": UNKNOWN,
        "observations": [],
        "note": "no observation under these conditions",
    }


def test_a_broad_report_does_not_stand_against_one_under_the_callers_conditions():
    # The reports under exactly these conditions are the ones that count,
    # whichever way the broad one went.
    assert evaluate(namespace((CODE_ONLY, "success"), (STALE, "failure")), STALE) == {
        "verdict": MISMATCHES,
        "observations": [{"id": "o2", "outcome": "failure"}],
        "note": "recorded as failing under these conditions",
    }
    assert evaluate(namespace((CODE_ONLY, "failure"), (STALE, "success")), STALE) == {
        "verdict": MATCHES,
        "observations": [{"id": "o2", "outcome": "success"}],
        "note": "",
    }


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "applicability_v1",
        [],
        {},
        {"version": 1},
        {"version": 1, "observations": []},
        {"version": "1", "observations": {}},
        {
            "version": 2,
            "observations": {"o1": {"conditions": STALE, "outcome": "success"}},
        },
    ],
)
def test_a_record_this_version_cannot_read_is_unknown(raw):
    # Absent, malformed and later-version records are never a match.
    result = evaluate(raw, STALE)
    assert result["verdict"] == UNKNOWN
    assert result["observations"] == []


def test_a_malformed_observation_is_skipped():
    record = namespace((STALE, "failure"))
    record["observations"]["bad"] = {"outcome": "success"}
    record["observations"]["worse"] = "not an object"
    assert evaluate(record, STALE)["verdict"] == MISMATCHES


def test_the_reverse_edge_does_not_inherit_the_observations():
    # The record on wait → snapshot says nothing about an edge that runs
    # snapshot → wait: the reverse remedy was never attempted.
    record = namespace((STALE, "success"))
    assert evaluate(record, STALE, "snapshot", "wait")["verdict"] == UNKNOWN
    assert evaluate(record, STALE, "wait", "snapshot")["verdict"] == MATCHES


def test_observations_are_listed_by_id_whatever_the_insertion_order():
    forward = namespace((STALE, "success"), (STALE, "failure"))
    backward = new_namespace("wait", "snapshot")
    backward["observations"] = dict(reversed(list(forward["observations"].items())))
    assert evaluate(forward, STALE) == evaluate(backward, STALE)


def test_the_vocabulary_is_the_rfc_case():
    assert set(FACT_VOCABULARY) == {
        "sqlite.extended_code",
        "sqlite.transaction_phase",
    }
    assert FACT_VOCABULARY["sqlite.extended_code"] == frozenset({"5", "517"})


@pytest.mark.parametrize(
    "facts",
    [
        {},
        {"sqlite.extended_code": 517},
        {"sqlite.extended_code": "517"},
        {"sqlite.transaction_phase": "writer_held_at_begin"},
        HELD,
    ],
)
def test_known_facts_pass_in_their_stored_spelling(facts):
    checked = validate_facts(facts)
    assert all(isinstance(value, str) for value in checked.values())
    assert checked == {name: str(value) for name, value in facts.items()}


@pytest.mark.parametrize(
    "facts, message",
    [
        (None, "must be an object"),
        ([], "must be an object"),
        ({"sqlite.busy": True}, "unknown fact 'sqlite.busy'"),
        ({"sqlite.extended_code": 261}, "is not a value of 'sqlite.extended_code'"),
        (
            {"sqlite.transaction_phase": "commit"},
            "is not a value of 'sqlite.transaction_phase'",
        ),
        ({"sqlite.extended_code": True}, "not a string or an integer"),
        ({"sqlite.extended_code": 5.0}, "not a string or an integer"),
        ({"sqlite.extended_code": None}, "not a string or an integer"),
    ],
)
def test_facts_outside_the_vocabulary_are_refused(facts, message):
    with pytest.raises(ApplicabilityError, match=message):
        validate_facts(facts, what="conditions")


def report(**overrides):
    """One valid report and the changes a test wants to make to it."""
    arguments = {
        "observation_id": "run-7-attempt-1",
        "outcome": "success",
        "conditions": HELD,
        "evidence_ref": "logs/run-7.txt#L12",
        "observed_at": "2026-12-21T02:00:00Z",
        "environment": "Python 3.12 / SQLite 3.46.1 / Linux",
    }
    arguments.update(overrides)
    return build_observation(**arguments)


def test_a_report_is_stored_in_its_normalized_form():
    given = {
        "sqlite.extended_code": 5,
        "sqlite.transaction_phase": " writer_held_at_begin ",
    }
    assert report(conditions=given) == {
        "id": "run-7-attempt-1",
        "outcome": "success",
        "conditions": HELD,
        "evidence_ref": "logs/run-7.txt#L12",
        "observed_at": "2026-12-21T02:00:00Z",
        "environment": "Python 3.12 / SQLite 3.46.1 / Linux",
    }


def test_the_same_report_is_the_same_content():
    # The time is the caller's, normalized to UTC: a repeat sent from
    # another timezone is still the same report.
    assert report() == report(observed_at="2026-12-21T04:00:00+02:00")
    assert report() != report(observed_at="2026-12-21T02:00:01Z")
    assert report(environment=None)["environment"] == ""


def test_two_attempts_in_one_second_are_two_reports():
    # The time keeps them apart. With the fraction dropped, the second would
    # read as the first sent again.
    assert report(observed_at="2026-12-21T02:00:00.100Z")["observed_at"] == (
        "2026-12-21T02:00:00.100000Z"
    )
    assert report(observed_at="2026-12-21T02:00:00.900Z") != report(
        observed_at="2026-12-21T02:00:00.100Z"
    )
    assert report(observed_at="2026-12-21T04:00:00.100+02:00") == report(
        observed_at="2026-12-21T02:00:00.100Z"
    )


@pytest.mark.parametrize(
    "observed_at",
    [
        "2026-12-21T02:00:00.1000001Z",
        "2026-12-21T02:00:00.1000000Z",
        "2026-12-21T02:00:00,1000000Z",
    ],
)
def test_a_time_finer_than_a_microsecond_is_refused(observed_at):
    # datetime keeps microseconds. A seventh digit would be dropped on the
    # way in, and two different times would be stored as one.
    with pytest.raises(ApplicabilityError, match="six fractional digits"):
        report(observed_at=observed_at)


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_each_outcome_the_rfc_names_is_accepted(outcome):
    assert report(outcome=outcome)["outcome"] == outcome


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"outcome": "worked"}, "outcome must be one of"),
        ({"outcome": None}, "outcome must be one of"),
        ({"conditions": {}}, "at least one fact"),
        ({"conditions": None}, "must be an object"),
        ({"conditions": {"sqlite.locked": "yes"}}, "unknown fact 'sqlite.locked'"),
        ({"observation_id": None}, "observation_id must be a string"),
        ({"observation_id": ""}, "observation_id must start with a letter or digit"),
        (
            {"observation_id": "attempt 1"},
            "observation_id must start with a letter or digit",
        ),
        ({"observation_id": "a" * 129}, "at most 128 characters"),
        (
            {"observation_id": "line\nbreak"},
            "observation_id must start with a letter or digit",
        ),
        ({"evidence_ref": ""}, "evidence_ref is required"),
        ({"evidence_ref": "two\nlines"}, "evidence_ref must be one line"),
        ({"evidence_ref": "x" * 1025}, "evidence_ref must be one line"),
        ({"observed_at": None}, "observed_at must be an ISO 8601 time"),
        ({"observed_at": "yesterday"}, "observed_at must be an ISO 8601 time"),
        ({"observed_at": 1737040800}, "observed_at must be an ISO 8601 time"),
        ({"environment": ["a", "b"]}, "environment must be a string"),
    ],
)
def test_an_invalid_report_is_refused_before_anything_is_stored(overrides, message):
    with pytest.raises(ApplicabilityError, match=message):
        report(**overrides)
