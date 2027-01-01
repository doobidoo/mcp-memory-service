"""Offline metric checks for the optional Mem0 adapter."""

import asyncio
import math
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


def test_mem0_counts_distinct_sessions_at_their_original_ranks(monkeypatch):
    benchmarks = Path(__file__).resolve().parents[2] / "scripts" / "benchmarks"
    monkeypatch.syspath_prepend(str(benchmarks))
    with patch.dict(sys.modules, {"mem0": Mock()}):
        from adapters.run_longmemeval_mem0 import evaluate_item
        from longmemeval_dataset import LongMemEvalItem

    item = LongMemEvalItem(
        question_id="q1",
        question="Where did I travel?",
        answer="Paris and Rome",
        question_type="multi-session",
        answer_session_ids=["paris", "rome"],
    )
    client = Mock()
    client.search.return_value = {
        "results": [
            {"metadata": {"session_id": sid}} for sid in ["paris", "paris", "rome"]
        ]
    }

    scores = asyncio.run(evaluate_item(client, item, [2, 3]))
    assert scores["recall_at_2"] == 0.5
    assert scores["recall_at_3"] == 1.0
    assert scores["ndcg_at_10"] == pytest.approx(1.5 / (1 + 1 / math.log2(3)))
    assert scores["mrr"] == 1.0
