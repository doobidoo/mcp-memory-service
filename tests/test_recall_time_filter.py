"""handle_recall_memory sets a date filter only for a real time expression.

After extract_time_expression found nothing, the handler used to re-parse the whole
query with parse_time_expression, which has no word boundaries: "Spring Boot config"
became a spring window and "fallback config" a fall window.
"""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mcp_memory_service.server.handlers.memory import handle_recall_memory
from mcp_memory_service.utils.time_parser import parse_time_expression


class _RecordingStorage:
    """Records the arguments handle_recall_memory passes to recall()."""

    def __init__(self):
        self.calls = []

    async def recall(self, **kwargs):
        self.calls.append(kwargs)
        return []


async def _recall_call(query):
    storage = _RecordingStorage()

    async def ensure_storage():
        return storage

    server = SimpleNamespace(_ensure_storage_initialized=ensure_storage)
    await handle_recall_memory(server, {"query": query})
    assert len(storage.calls) == 1
    return storage.calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Spring Boot config",
        "fallback config",
        "maybe config",
        "in Spring Boot",
        "after fall detection",
    ],
)
async def test_query_without_time_context_has_no_date_filter(query):
    call = await _recall_call(query)
    assert call["query"] == query
    assert call["start_timestamp"] is None
    assert call["end_timestamp"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, semantic_query, period",
    [
        ("in spring", None, "spring"),
        ("last march", None, "march"),
        ("config in spring", "config", "spring"),
        ("notes in march about docker", "notes about docker", "march"),
        ("in march we chose sqlite", "we chose sqlite", "march"),
        ("what did we decide last Tuesday", "what did we decide", "last tuesday"),
        ("notes from this morning", "notes from", "this morning"),
        ("what did we decide last night", "what did we decide", "last night"),
    ],
)
async def test_time_context_still_filters(query, semantic_query, period):
    call = await _recall_call(query)
    assert call["query"] == semantic_query
    window = parse_time_expression(period)
    assert window[0] is not None
    assert (call["start_timestamp"], call["end_timestamp"]) == window


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["january", "spring"])
async def test_query_that_is_only_a_month_or_season_still_filters(query):
    call = await _recall_call(query)
    assert call["query"] is None
    window = parse_time_expression(query)
    assert window[0] is not None
    assert (call["start_timestamp"], call["end_timestamp"]) == window
