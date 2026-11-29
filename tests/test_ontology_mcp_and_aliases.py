"""Tests for Phase 2: memory_ontology MCP tool and entity alias/synonym layer."""

import json
import asyncio
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mcp_memory_service.models import ontology
from mcp_memory_service.reasoning.entities import EntityExtractor
from mcp_memory_service.reasoning.entity_linker import EntityLinker
from mcp_memory_service.server.handlers.ontology import (
    ONTOLOGY_ACTIONS,
    ONTOLOGY_READ_ACTIONS,
    handle_memory_ontology,
)
from mcp_memory_service.server_impl import MemoryServer
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.tools.registry import TOOL_REGISTRY


@pytest.fixture
async def storage(temp_db_path, monkeypatch):
    monkeypatch.setenv("MCP_SYNC_EVENTLOG", "on")
    monkeypatch.delenv("MCP_CUSTOM_MEMORY_TYPES", raising=False)
    monkeypatch.setattr(ontology, "_OVERLAY_POLL_SECONDS", 0)
    db_file = f"{temp_db_path}/test_phase2_ontology.db"
    s = SqliteVecMemoryStorage(db_file)
    await s.initialize()
    yield s
    await s.close()
    ontology.clear_ontology_caches()


@pytest.fixture
async def graph(storage):
    g = GraphStorage(storage.db_path)
    yield g
    await g.close()


class TestEntityAliases:
    @pytest.mark.parametrize("targets, expected", [
        ({"a": "b", "b": "c", "c": "b"}, "b"),
        ({"c": "b", "b": "c", "a": "b"}, "b"),
        ({"a": "B", "b": "C", "c": "B"}, "b"),
        ({"a": "b", "b": "b"}, "b"),
    ])
    def test_synced_cycle_ignores_incoming_chain_and_row_order(self, targets, expected):
        for alias, target in targets.items():
            assert ontology.resolve_alias_target(alias, target, targets, break_cycles=True) == expected
            with pytest.raises(ValueError, match="Circular"):
                ontology.resolve_alias_target(alias, target, targets)

    async def test_long_chain_resolves_to_terminal_name(self, storage):
        names = list("abcdefghij")
        for alias, target in zip(names, names[1:]):
            await storage.add_entity_alias(alias, target)
        assert {ontology.resolve_entity_alias(name) for name in names} == {"j"}
        with pytest.raises(ValueError, match="Circular"):
            await storage.add_entity_alias("j", "a")

    @pytest.mark.parametrize("separate_connection", [False, True])
    async def test_concurrent_aliases_cannot_form_cycle(self, storage, separate_connection):
        other = SqliteVecMemoryStorage(storage.db_path) if separate_connection else storage
        if separate_connection:
            await other.initialize()
        try:
            results = await asyncio.gather(
                storage.add_entity_alias("a", "b"),
                other.add_entity_alias("b", "a"),
                return_exceptions=True,
            )
            aliases = ontology.get_entity_aliases()
        finally:
            if separate_connection:
                await other.close()
        assert sum(isinstance(result, dict) for result in results) == 1
        assert sum(isinstance(result, ValueError) for result in results) == 1
        assert len(aliases) == 1

    @pytest.mark.parametrize("legacy_alias, alias", [("PG", "pg"), ("pg", "pg"), ("Älias", "älias")])
    async def test_legacy_alias_case_and_distinct_counts(self, storage, graph, legacy_alias, alias):
        await graph.store_entity_link("old", legacy_alias, "service")
        await graph.store_entity_link("old", "PostgreSQL", "service")
        await graph.store_entity_link("new", alias, "service")
        await storage.add_entity_alias(alias, "PostgreSQL")
        assert await graph.get_entities_for_memory("old") == ["PostgreSQL"]
        assert set(await graph.find_memories_by_entity("PostgreSQL")) == {"old", "new"}
        assert (await graph.get_entity_profile(alias))["memory_count"] == 2
        listed = await graph.list_entities()
        assert len(listed) == 1
        assert listed[0]["count"] == 2
        for index in range(3):
            await graph.store_entity_link(f"other_{index}", "Other", "service")
        assert (await graph.list_entities(limit=1))[0]["entity_name"] == "Other"

    async def test_filtered_shortest_path_uses_actual_sql(self, graph):
        await graph.store_association("a", "b", 0.9, ["causal"], relationship_type="causes")
        await graph.store_association("b", "c", 0.9, ["causal"], relationship_type="causes")
        assert await graph.shortest_path("a", "c", relationship_types=["causes"]) == ["a", "b", "c"]
        assert await graph.shortest_path("a", "c", relationship_types=["supports"]) is None

    @pytest.mark.asyncio
    async def test_alias_round_trip_and_validation(self, storage):
        res = await storage.add_entity_alias("pg", "PostgreSQL")
        assert res == {"alias": "pg", "canonical": "PostgreSQL"}
        assert ontology.resolve_entity_alias("pg") == "PostgreSQL"
        assert ontology.resolve_entity_alias("PG") == "PostgreSQL"
        assert ontology.resolve_entity_alias("unknown") == "unknown"

        # Validation guards
        with pytest.raises(ValueError, match="cannot be the same"):
            await storage.add_entity_alias("PostgreSQL", "postgresql")
        with pytest.raises(ValueError, match="non-empty"):
            await storage.add_entity_alias("", "PostgreSQL")
        with pytest.raises(ValueError, match="Circular"):
            await storage.add_entity_alias("postgresql", "pg")

        # Removal restores identity resolution
        assert await storage.remove_entity_alias("pg") is True
        assert await storage.remove_entity_alias("pg") is False
        assert ontology.resolve_entity_alias("pg") == "pg"

    @pytest.mark.asyncio
    async def test_extractor_linker_and_graph_fold_aliases(self, storage, graph):
        # Legacy memory stored under alias before alias rule existed
        await graph.store_entity_link("hash_legacy", "postgres", "service")

        await storage.add_entity_alias("postgres", "PostgreSQL")
        await storage.add_entity_alias("pg", "PostgreSQL")

        # EntityExtractor canonicalizes extracted tags/custom terms
        extractor = EntityExtractor()
        entities = extractor.extract_entities(
            "Using #pg for storage",
            {"tags": ["postgres", "PostgreSQL"]},
        )
        names = [e.name for e in entities]
        assert names == ["PostgreSQL"]

        # store_entity_link writes under canonical name
        assert await graph.store_entity_link("hash_new", "pg", "service") is True
        assert await graph.get_entities_for_memory("hash_new") == ["PostgreSQL"]

        # find_memories_by_entity and get_entity_profile unify both legacy + new links
        found_via_alias = await graph.find_memories_by_entity("pg")
        assert set(found_via_alias) == {"hash_legacy", "hash_new"}

        profile = await graph.get_entity_profile("postgres")
        assert profile["entity_name"] == "PostgreSQL"
        assert profile["memory_count"] == 2

        listed = await graph.list_entities(limit=10)
        assert listed[0]["entity_name"] == "PostgreSQL"
        assert listed[0]["count"] == 2

        # EntityLinker resolves alias before linking
        linker = EntityLinker()
        edges = await linker.link_by_entities("hash_third", ["pg"], graph)
        assert edges == 2


class TestMemoryOntologyMCPTool:
    @pytest.mark.parametrize("action", ["get", "resolve_alias", "add_alias"])
    async def test_first_call_initializes_storage(self, storage, monkeypatch, action):
        server = MemoryServer()
        assert server.storage is None
        async def initialize():
            server.storage = storage
        initializer = AsyncMock(side_effect=initialize)
        monkeypatch.setattr(server, "_ensure_storage_initialized", initializer)
        result = await handle_memory_ontology(server, {
            "action": action, "name": "pg", "alias": "pg", "canonical": "PostgreSQL",
        })
        assert json.loads(result[0].text)["success"] is True
        initializer.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_and_section_filter(self, storage):
        server = SimpleNamespace(storage=storage, _ensure_storage_initialized=AsyncMock())
        res = await handle_memory_ontology(server, {"action": "get"})
        data = json.loads(res[0].text)
        assert data["success"] is True
        assert "observation" in data["memory_types"]
        assert "causes" in data["relationships"]
        assert isinstance(data["type_patterns"], list)
        assert "tag_namespaces" in data
        assert data["entity_aliases"] == {}
        assert data["writable"] is True

        sec = await handle_memory_ontology(server, {"action": "get", "section": "tag_namespaces"})
        sec_data = json.loads(sec[0].text)
        assert sec_data["success"] is True
        assert "q:" in sec_data["tag_namespaces"]
        assert "memory_types" not in sec_data

    @pytest.mark.asyncio
    async def test_mcp_mutations_and_resolve_alias(self, storage):
        server = SimpleNamespace(storage=storage, _ensure_storage_initialized=AsyncMock())

        # Add custom subtype, relationship, type_pattern, retention, and entity alias
        assert json.loads((await handle_memory_ontology(server, {
            "action": "add_type", "name": "runbook", "parent": "pattern",
        }))[0].text)["success"] is True

        assert json.loads((await handle_memory_ontology(server, {
            "action": "add_relationship",
            "name": "mitigates",
            "valid_patterns": ["pattern -> error"],
            "description": "A mitigates B",
        }))[0].text)["success"] is True

        assert json.loads((await handle_memory_ontology(server, {
            "action": "set_type_pattern",
            "source": "pattern",
            "target": "decision",
            "relationship": "supports",
            "confidence": 0.8,
        }))[0].text)["success"] is True

        assert json.loads((await handle_memory_ontology(server, {
            "action": "set_retention", "memory_type": "runbook", "days": 180,
        }))[0].text)["success"] is True

        assert json.loads((await handle_memory_ontology(server, {
            "action": "add_alias", "alias": "k8s", "canonical": "Kubernetes",
        }))[0].text)["success"] is True

        resolved = json.loads((await handle_memory_ontology(server, {
            "action": "resolve_alias", "name": "k8s",
        }))[0].text)
        assert resolved["canonical"] == "Kubernetes"
        assert "Kubernetes" in resolved["forms"]

        # Remove alias & type
        assert json.loads((await handle_memory_ontology(server, {
            "action": "remove_alias", "alias": "k8s",
        }))[0].text)["success"] is True
        assert json.loads((await handle_memory_ontology(server, {
            "action": "remove_type", "name": "runbook",
        }))[0].text)["success"] is True

    @pytest.mark.asyncio
    async def test_non_writable_storage_returns_clear_error(self):
        server = SimpleNamespace(storage=SimpleNamespace(), _ensure_storage_initialized=AsyncMock())
        res = await handle_memory_ontology(server, {
            "action": "add_alias", "alias": "k8s", "canonical": "Kubernetes",
        })
        data = json.loads(res[0].text)
        assert data["success"] is False
        assert "sqlite_vec" in data["error"]

    @pytest.mark.asyncio
    async def test_write_scope_and_registry_consistency(self, storage):
        td = next(t for t in TOOL_REGISTRY if t.name == "memory_ontology")
        assert td.input_schema["properties"]["action"]["enum"] == ONTOLOGY_ACTIONS
        assert td.annotations.get("readOnlyHint") is False
        for action in ONTOLOGY_ACTIONS:
            assert action in td.description

        server = MemoryServer(storage=storage, consolidator=None, consolidation_scheduler=None)
        for action in ONTOLOGY_READ_ACTIONS:
            assert await server.tool_requires_write("memory_ontology", {"action": action}) is False
        for action in set(ONTOLOGY_ACTIONS) - set(ONTOLOGY_READ_ACTIONS):
            assert await server.tool_requires_write("memory_ontology", {"action": action}) is True
        assert await server.tool_requires_write("memory_ontology", {"action": "bogus"}) is True
        assert await server.tool_requires_write("memory_ontology", None) is True
