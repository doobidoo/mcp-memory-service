import json

import pytest

from scripts.benchmarks.benchmark_adaptive_retrieval import (
    DEV,
    TEN_NOTES,
    fuse,
    metrics,
    paired_cases,
    parse_hits,
    reserve_first_hits,
)


def test_fusion_votes_once_per_list_and_breaks_ties_by_hash():
    assert fuse([["b", "b", "c"], ["a", "c"]]) == ["c", "a", "b"]
    assert fuse([[]]) == []


def test_duplicate_preserves_later_positions() -> None:
    """A rank-two hit beats a rank-three hit even after a duplicate."""
    assert fuse([["x", "x", "a"], ["y", "b"]]) == ["x", "y", "b", "a"]


def test_coverage_requires_all_facts():
    gold = [["a", "b"], ["c"]]
    assert metrics(["b", "c"], gold)[:2] == (1, 2 / 3)
    assert metrics(["a", "b"], gold)[0] == 0
    assert metrics(["a", "b", "c"], gold)[2] == 1


def test_handler_errors_and_unknown_ids_are_not_misses():
    assert parse_hits("No memories found", {}) == []
    for text in ("Error searching memories", "Found 1 memories\n   Hash: dead"):
        with pytest.raises(ValueError):
            parse_hits(text, {})


def test_devbench_pairs_resolve_to_existing_memories():
    data = paired_cases(json.loads(DEV.read_bytes()))
    assert len(data["cases"]) == 8
    for case in data["cases"]:
        assert len(case["plan"]) == len(case["gold"]) == 2
        assert all(set(group) <= data["memories"].keys() for group in case["gold"])


def _ten_note_lists() -> list[list[str]]:
    rankings = json.loads(TEN_NOTES.read_text())["replay_rankings"]
    return [
        rankings["reworded"],
        rankings["focused_cause"],
        rankings["focused_test_plan"],
    ]


def test_ten_note_fixture_shape() -> None:
    data = json.loads(TEN_NOTES.read_text())
    assert sorted(data["notes"], key=int) == [str(i) for i in range(1, 11)]
    assert data["expected"] == {"cause": "3", "test_plan": "8"}
    assert data["questions"] == {
        "focused": [
            "Was the sender's change to retry_count committed?",
            "What check is in test-plan.txt?",
        ],
        "original": (
            "Why is retry_count still zero in the reviewer checkout, "
            "and what test should I run?"
        ),
        "reworded": (
            "Why is retry_count still zero in the reviewer checkout, "
            "and how do I verify the fix?"
        ),
    }
    for hits in _ten_note_lists():
        assert sorted(hits, key=int) == [str(i) for i in range(1, 11)]


def test_ten_note_rrf_replay_positions() -> None:
    lists = _ten_note_lists()
    assert fuse([hits[:10] for hits in lists]).index("8") == 4
    assert fuse([hits[:5] for hits in lists]).index("8") == 6


def test_ten_note_reserve_first_hits_replay() -> None:
    for depth in (5, 10):
        assert reserve_first_hits(_ten_note_lists(), depth)[:5] == [
            "6",
            "3",
            "8",
            "4",
            "1",
        ]


def test_ten_note_coverage_scoring() -> None:
    data = json.loads(TEN_NOTES.read_text())
    gold = [[data["expected"]["cause"]], [data["expected"]["test_plan"]]]
    lists = _ten_note_lists()
    assert metrics(reserve_first_hits(lists, 10), gold)[0] == 1
    assert metrics(lists[0], gold)[0] == 0
