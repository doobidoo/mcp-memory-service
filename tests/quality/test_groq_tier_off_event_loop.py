"""
The Groq tier must not block the event loop (#2155 review).

GroqAgentBridge.call_model is synchronous (the sync ``groq`` client), and
_score_with_groq called it straight from a coroutine, so while Groq answered the
server served nothing else, and a batch's asyncio.gather ran its calls one after
another anyway. Under ``auto`` with a Groq key, that is where a memory scored
without a query goes once the cross-encoder is skipped, and where any memory goes
when the local model fails to load.

The bridge is replaced through sys.modules with a stand-in whose call_model blocks
like a network call; the evaluator's own initialization imports it, so the real
tier chain runs. A heartbeat coroutine measures whether the loop stays free.
Needs a source checkout: _ensure_initialized imports the bridge only when
scripts/utils exists next to the package.
"""

import asyncio
import sys
import threading
import time
import types
from typing import ClassVar
from unittest.mock import patch

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.quality import ai_evaluator
from mcp_memory_service.quality.ai_evaluator import QualityEvaluator
from mcp_memory_service.quality.config import SUPPORTED_MODELS, QualityConfig

LOADER = "mcp_memory_service.quality.ai_evaluator.get_onnx_ranker_model"
CROSS_ENCODER = "ms-marco-MiniLM-L-6-v2"
HEARTBEAT_S = 0.01


class _BlockingBridge:
    """GroqAgentBridge with a call_model that blocks its thread for ``delay`` seconds."""

    delay = 0.2
    instances: ClassVar[list] = []

    def __init__(self, api_key=None):
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        _BlockingBridge.instances.append(self)

    def call_model(self, prompt, model, max_tokens, temperature, system_message=None):
        with self._lock:
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        time.sleep(self.delay)
        with self._lock:
            self.in_flight -= 1
        return {"status": "success", "response": "0.7", "model": model}


class _CrossEncoder:
    model_name = CROSS_ENCODER
    model_config = SUPPORTED_MODELS[CROSS_ENCODER]

    def score_quality(self, query, content):
        raise AssertionError("a cross-encoder must not score without a query")

    score_quality_batch = score_quality


def _evaluator():
    config = QualityConfig(
        enabled=True, ai_provider="auto", local_model=CROSS_ENCODER, groq_api_key="test-key"
    )
    return QualityEvaluator(config)


def _memory(i=0):
    return Memory(content=f"Session summary {i}: fixed the sync test", content_hash=f"h{i}", metadata={})


async def _with_heartbeat(coro):
    """Await ``coro`` while counting how often the event loop got to run another task."""
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            ticks += 1

    task = asyncio.create_task(heartbeat())
    try:
        result = await coro
    finally:
        task.cancel()
    return result, ticks


def _fake_bridge_module():
    module = types.ModuleType("groq_agent_bridge")
    module.GroqAgentBridge = _BlockingBridge
    return module


async def test_groq_call_does_not_block_the_event_loop():
    _BlockingBridge.instances.clear()
    _BlockingBridge.delay = 0.2
    memory = _memory()

    with patch.dict(sys.modules, {"groq_agent_bridge": _fake_bridge_module()}), \
            patch(LOADER, return_value=_CrossEncoder()):
        score, ticks = await _with_heartbeat(_evaluator().evaluate_quality("", memory))

    assert score == 0.7
    assert memory.metadata["quality_provider"] == "groq"
    # 0.2 s of blocking at a 10 ms heartbeat is ~20 ticks when the loop is free,
    # and none when the call holds it.
    assert ticks >= 5


async def test_groq_batch_keeps_the_loop_free_and_bounds_concurrency():
    _BlockingBridge.instances.clear()
    _BlockingBridge.delay = 0.05
    memories = [_memory(i) for i in range(4)]

    with patch.dict(sys.modules, {"groq_agent_bridge": _fake_bridge_module()}), \
            patch(LOADER, return_value=_CrossEncoder()):
        scores, ticks = await _with_heartbeat(_evaluator().evaluate_quality_batch("", memories))

    bridge = _BlockingBridge.instances[-1]
    assert scores == [0.7] * 4
    assert bridge.calls == 4
    assert ticks >= 5
    assert bridge.max_in_flight <= ai_evaluator.GROQ_MAX_CONCURRENT_CALLS
