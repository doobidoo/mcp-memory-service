import json

import pytest

from scripts.benchmarks.benchmark_adaptive_retrieval import (
    DEV,
    fuse,
    metrics,
    paired_cases,
    parse_hits,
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
