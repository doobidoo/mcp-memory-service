"""Regression tests: JSON literals and empty containers in JSONLoader."""

import json

import pytest

from mcp_memory_service.ingestion.json_loader import JSONLoader
from tests.unit.conftest import extract_chunks_from_temp_file


async def _content(payload, **kwargs):
    loader = JSONLoader(chunk_size=1000, chunk_overlap=200)
    chunks = await extract_chunks_from_temp_file(
        loader, "data.json", json.dumps(payload), **kwargs
    )
    return "".join(chunk.content for chunk in chunks)


@pytest.mark.asyncio
async def test_boolean_and_null_keep_json_spelling():
    content = await _content(
        {"enabled": True, "disabled": False, "missing": None, "name": "svc"}
    )
    assert "enabled: true" in content
    assert "disabled: false" in content
    assert "missing: null" in content
    assert "True" not in content
    assert "False" not in content
    assert "None" not in content


@pytest.mark.asyncio
async def test_boolean_and_null_inside_arrays_keep_json_spelling():
    content = await _content({"flags": [True, False, None], "name": "svc"})
    assert "flags[0]: true" in content
    assert "flags[1]: false" in content
    assert "flags[2]: null" in content


@pytest.mark.asyncio
async def test_expanded_array_items_respect_max_depth():
    payload = {"name": "svc", "items": [False, None, {"value": 42}]}
    content = await _content(payload, max_depth=2, include_types=True)
    assert content.splitlines() == [
        "name: svc (str)",
        "items[0]: [nested structure truncated at depth 2]",
        "items[1]: [nested structure truncated at depth 2]",
        "items[2]: [nested structure truncated at depth 2]",
    ]

    deeper = await _content(payload, max_depth=3, include_types=True)
    assert "items[0]: false (bool)" in deeper
    assert "items[1]: null (NoneType)" in deeper
    assert "items[2].value: [nested structure truncated at depth 3]" in deeper


@pytest.mark.asyncio
async def test_empty_containers_are_not_dropped():
    content = await _content(
        {"config": {}, "tags": [], "nested": {"items": []}, "name": "svc"}
    )
    assert "config: {}" in content
    assert "tags: []" in content
    assert "nested.items: []" in content


@pytest.mark.asyncio
async def test_empty_containers_inside_arrays_are_not_dropped():
    content = await _content({"entries": [{}, []], "name": "svc"})
    assert "entries[0]: {}" in content
    assert "entries[1]: []" in content


@pytest.mark.asyncio
async def test_empty_list_with_flatten_array_handling():
    content = await _content(
        {"tags": [], "name": "svc"}, array_handling="flatten"
    )
    assert "tags: []" in content


@pytest.mark.asyncio
async def test_top_level_empty_container_is_stored():
    assert "{}" in await _content({})
    assert "[]" in await _content([])


@pytest.mark.asyncio
async def test_empty_containers_inside_flattened_arrays():
    content = await _content(
        {"entries": [{}, []], "name": "svc"}, array_handling="flatten"
    )
    assert "entries.0: {}" in content
    assert "entries.1: []" in content
