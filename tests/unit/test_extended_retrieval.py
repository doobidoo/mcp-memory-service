import pytest

from scripts.benchmarks.extended_retrieval import build, select


def test_reserve_preserves_second_rank_and_deduplicates():
    lists = [["a", "b", "c"], ["d", "e", "c"]]
    assert select(lists, 0)[0] == "c"
    assert select(lists, 2) == ["a", "d", "b", "e", "c"]
    assert select([[], ["a", "b"]], 2) == ["a", "b"]


def test_missing_topics_fail_before_benchmark():
    with pytest.raises(ValueError):
        build([])


def test_ties_use_hash_order_instead_of_dataset_order():
    from scripts.benchmarks.report_extended_retrieval import interval, replay

    row = {"first": {"ranks": [["1"], ["2"]]}}
    assert replay(row, {"1": "b", "2": "a"}, 0) == ["2", "1"]
    assert replay(row, {"1": "b", "2": "a"}, 1) == ["1", "2"]
    assert interval([1, 1]) == (100, 100)


def test_split_keeps_gold_passages_disjoint():
    from scripts.benchmarks.extended_retrieval import TOPICS

    rows = [
        {"question": f"how is {topic} used in case {i}",
         "passage": f"{topic} {i} " + "example " * 12}
        for topic in TOPICS for i in range(18)
    ]
    corpus, cases = build(rows)
    assert len(corpus) == 500
    assert len(cases) == 90
    gold = [k for c in cases for group in c["gold"] for k in group]
    assert len(set(gold)) == len(gold) == 120
    assert sum(c["split"] == "test" for c in cases) == 60
