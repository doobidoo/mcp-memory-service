"""
A query-relevance cross-encoder must not score a memory that has no query (#2155).

The default local model, ms-marco-MiniLM-L-6-v2, is a cross-encoder: it scores how
well a document answers a query, and ONNXRankerModel.score_quality returns 0.0 for
it when the query is empty (the CPU batch path scores " " instead and returns a
near-zero relevance). Two callers evaluate a memory on its own and pass "":
POST /api/quality/memories/{hash}/evaluate without a body (since #797) and
store-time async scoring. With the [ml] extra installed the model loads, so every
such memory was stored with a quality at or near 0.0. Without it the model fails to
load and the evaluator falls back to implicit signals, which is what an empty query
should get.

The ranker is replaced by a stand-in: its model_config comes from SUPPORTED_MODELS,
and as a cross-encoder it scores 0.0 on an empty query, single or batch (the real
batch path's near-zero score is simplified to 0.0). No model is downloaded or
exported. Everything above it, the evaluator's tier chain and QualityScorer, is the
real code.
"""

from unittest.mock import patch

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.quality.ai_evaluator import QualityEvaluator
from mcp_memory_service.quality.config import SUPPORTED_MODELS, QualityConfig
from mcp_memory_service.quality.implicit_signals import ImplicitSignalsEvaluator
from mcp_memory_service.quality.scorer import QualityScorer

LOADER = "mcp_memory_service.quality.ai_evaluator.get_onnx_ranker_model"
CROSS_ENCODER = "ms-marco-MiniLM-L-6-v2"
CLASSIFIER = "nvidia-quality-classifier-deberta"
MODEL_SCORE = 0.83


class _StubRanker:
    """ONNXRankerModel's scoring contract without the model behind it."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.model_config = SUPPORTED_MODELS[model_name]
        self.calls = []

    def _score(self, query, content):
        self.calls.append((query, content))
        if self.model_config["type"] == "cross-encoder" and not query:
            return 0.0  # what the real ranker returns for a missing query
        return MODEL_SCORE

    def score_quality(self, query, memory_content):
        return self._score(query, memory_content)

    def score_quality_batch(self, pairs):
        return [self._score(q, c) for q, c in pairs]


def _memory(content="Session summary: fixed the flaky sync test", content_hash="h1"):
    return Memory(content=content, content_hash=content_hash, metadata={})


def _evaluator(ranker):
    config = QualityConfig(enabled=True, ai_provider="local", local_model=ranker.model_name)
    return QualityEvaluator(config)


@pytest.mark.parametrize("query", ["", "   "])
async def test_cross_encoder_without_query_falls_back_to_implicit_signals(query):
    ranker = _StubRanker(CROSS_ENCODER)
    memory = _memory()

    with patch(LOADER, return_value=ranker):
        score = await _evaluator(ranker).evaluate_quality(query, memory)

    assert ranker.calls == []
    assert memory.metadata["quality_provider"] == "implicit_signals"
    assert score == ImplicitSignalsEvaluator().evaluate_quality(memory, query)
    assert score > 0.0


async def test_cross_encoder_with_query_still_uses_the_model():
    ranker = _StubRanker(CROSS_ENCODER)
    memory = _memory()

    with patch(LOADER, return_value=ranker):
        score = await _evaluator(ranker).evaluate_quality("flaky sync test", memory)

    assert score == MODEL_SCORE
    assert ranker.calls == [("flaky sync test", memory.content)]
    assert memory.metadata["quality_provider"] == "onnx_local"


async def test_classifier_without_query_still_uses_the_model():
    ranker = _StubRanker(CLASSIFIER)
    memory = _memory()

    with patch(LOADER, return_value=ranker):
        score = await _evaluator(ranker).evaluate_quality("", memory)

    assert score == MODEL_SCORE
    assert ranker.calls == [("", memory.content)]
    assert memory.metadata["quality_provider"] == "onnx_local"


async def test_batch_cross_encoder_without_query_falls_back_to_implicit_signals():
    """Store-time async scoring goes through evaluate_quality_batch."""
    ranker = _StubRanker(CROSS_ENCODER)
    memories = [_memory(content=f"Memory number {i} about sync", content_hash=f"h{i}") for i in range(3)]

    with patch(LOADER, return_value=ranker):
        scores = await _evaluator(ranker).evaluate_quality_batch("", memories)

    assert ranker.calls == []
    assert all(m.metadata["quality_provider"] == "implicit_signals" for m in memories)
    assert all(s > 0.0 for s in scores)


async def test_batch_cross_encoder_with_query_still_uses_the_model():
    ranker = _StubRanker(CROSS_ENCODER)
    memories = [_memory(content=f"Memory number {i}", content_hash=f"h{i}") for i in range(2)]

    with patch(LOADER, return_value=ranker):
        scores = await _evaluator(ranker).evaluate_quality_batch("sync", memories)

    assert scores == [MODEL_SCORE, MODEL_SCORE]
    assert all(m.metadata["quality_provider"] == "onnx_local" for m in memories)


async def test_scorer_does_not_store_zero_for_a_memory_evaluated_without_query():
    """The /evaluate endpoint path: QualityScorer.calculate_quality_score(memory, "")."""
    ranker = _StubRanker(CROSS_ENCODER)
    memory = _memory()
    config = QualityConfig(enabled=True, ai_provider="local", local_model=CROSS_ENCODER)

    with patch(LOADER, return_value=ranker):
        score = await QualityScorer(config).calculate_quality_score(memory, "")

    assert score > 0.0
    assert ranker.calls == []
