"""Names that mix ASCII with another script must not share an entity id.

``normalize_entity_id`` kept only the ASCII part of such names, so "Проект 2"
and "Задача 2" both became "2": memory_explore listed one of them, and
memory_detail answered for whichever entity it found first.
"""
import json
from types import SimpleNamespace

import pytest

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server.handlers import graph as graph_handlers
from mcp_memory_service.storage.graph import GraphStorage, normalize_entity_id
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


@pytest.mark.parametrize("first, second", [
    ("Проект 2", "Задача 2"),
    ("Команда API", "API"),
    ("東京 2026", "大阪 2026"),
    ("ガス 2", "カス 2"),
])
def test_mixed_script_names_get_their_own_id(first, second):
    assert normalize_entity_id(first) != normalize_entity_id(second)


def test_mixed_script_id_ignores_case_spacing_and_composition():
    entity_id = normalize_entity_id("Новый API")
    assert entity_id.startswith("api-")
    assert normalize_entity_id("новый   api") == entity_id
    assert normalize_entity_id("Новы\u0438\u0306 API") == entity_id


def test_symbols_do_not_change_the_slug():
    assert normalize_entity_id("API → v2 ⚡") == "api-v2"


@pytest.mark.asyncio
async def test_explore_and_detail_keep_both_entities(temp_db_path, monkeypatch):
    db_path = f"{temp_db_path}/test.db"
    storage = SqliteVecMemoryStorage(db_path)
    await storage.initialize()
    graph = GraphStorage(db_path)

    async def get_graph():
        return graph

    monkeypatch.setattr(graph_handlers, "get_graph_storage", get_graph)
    server = SimpleNamespace(storage=storage)
    try:
        contents = {
            "Проект 2": "Release is planned for March",
            "Задача 2": "Release notes need a review",
        }
        for name, content in contents.items():
            memory = Memory(content=content, content_hash=generate_content_hash(content))
            success, message = await storage.store(memory)
            assert success, message
            await graph.store_entity_link(memory.content_hash, name, "tag")

        response = await graph_handlers.handle_memory_explore(server, {"query": "release"})
        entities = json.loads(response[0].text)["entities"]
        assert {e["name"] for e in entities} == set(contents)

        for entity in entities:
            response = await graph_handlers.handle_memory_detail(
                server, {"entity_id": entity["entity_id"]}
            )
            detail = json.loads(response[0].text)
            assert detail["name"] == entity["name"]
            assert [c["content"] for c in detail["chunks"]] == [contents[entity["name"]]]
    finally:
        await graph.close()
        await storage.close()
