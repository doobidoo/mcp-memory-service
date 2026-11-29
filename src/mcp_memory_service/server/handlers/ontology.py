"""MCP handler for inspecting and extending the memory & entity ontology."""

import json
import logging
from typing import Any, Dict, List

from mcp import types

from ...compat import _sanitize_log_value
from ...config.consolidation import CONSOLIDATION_CONFIG
from ...models import ontology
from ...models.tag_taxonomy import TagTaxonomy, ensure_env_namespaces

logger = logging.getLogger(__name__)

ONTOLOGY_ACTIONS = [
    "get",
    "resolve_alias",
    "add_type",
    "remove_type",
    "add_relationship",
    "remove_relationship",
    "set_type_pattern",
    "clear_type_pattern",
    "set_retention",
    "clear_retention",
    "add_alias",
    "remove_alias",
]

ONTOLOGY_READ_ACTIONS = ("get", "resolve_alias")


def _json_response(payload: Dict[str, Any]) -> List[types.TextContent]:
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2))]


def _error(message: str) -> List[types.TextContent]:
    return _json_response({"success": False, "error": message})


def _require_writable_storage(server) -> Any:
    storage = getattr(server, "storage", None)
    if storage is None or not hasattr(storage, "add_memory_type"):
        raise NotImplementedError(
            "Ontology overlay writes require the sqlite_vec backend; "
            "use MCP_CUSTOM_MEMORY_TYPES for static custom types."
        )
    return storage


def _memory_type_taxonomy() -> Dict[str, List[str]]:
    taxonomy: Dict[str, List[str]] = {}
    for base in sorted(ontology.get_base_types()):
        taxonomy[base] = []
    for t in ontology.get_all_types():
        parent = ontology.get_parent_type(t)
        if parent and parent != t:
            taxonomy.setdefault(parent, []).append(t)
    return taxonomy


def _build_ontology_snapshot(storage: Any, section: str = "all") -> Dict[str, Any]:
    ensure_env_namespaces()
    sections: Dict[str, Any] = {
        "memory_types": _memory_type_taxonomy(),
        "relationships": ontology.get_relationship_types(),
        "type_patterns": [
            {"source": s, "target": t, "relationship": rel, "confidence": conf}
            for (s, t), (rel, conf) in sorted(ontology.get_type_patterns().items())
        ],
        "retention": {
            **ontology.get_retention_overlay(),
            **CONSOLIDATION_CONFIG["retention_periods"],
        },
        "tag_namespaces": sorted(TagTaxonomy.VALID_NAMESPACES),
        "entity_aliases": ontology.get_entity_aliases(),
    }

    writable = bool(storage is not None and hasattr(storage, "add_memory_type"))
    if section and section != "all":
        if section not in sections:
            raise ValueError(
                f"Invalid section '{section}'. Must be one of: all, {', '.join(sections)}"
            )
        return {"success": True, "section": section, section: sections[section], "writable": writable}

    return {"success": True, **sections, "writable": writable}



async def _get(server, arguments):
    section = arguments.get("section", "all")
    storage = getattr(server, "storage", None)
    return _json_response(_build_ontology_snapshot(storage, section=section))


async def _resolve_alias(server, arguments):
    name = arguments.get("name") or arguments.get("entity_name") or arguments.get("alias")
    if not isinstance(name, str) or not name.strip():
        return _error("name (or entity_name) is required for 'resolve_alias'")
    canonical = ontology.resolve_entity_alias(name)
    return _json_response({
        "success": True,
        "input": name,
        "canonical": canonical,
        "forms": ontology.get_aliases_for_entity(canonical),
    })


async def _add_type(server, arguments):
    storage = _require_writable_storage(server)
    name = arguments.get("name")
    if not name:
        return _error("name is required for 'add_type'")
    created = await storage.add_memory_type(name, arguments.get("parent"))
    logger.info("MCP ontology: added memory type %s", _sanitize_log_value(created))
    return _json_response({"success": True, "name": created, "parent": arguments.get("parent")})


async def _remove_type(server, arguments):
    storage = _require_writable_storage(server)
    name = arguments.get("name")
    if not name:
        return _error("name is required for 'remove_type'")
    removed = await storage.remove_memory_type(name)
    return _json_response({"success": bool(removed), "removed": name if removed else None})


async def _add_relationship(server, arguments):
    storage = _require_writable_storage(server)
    name = arguments.get("name")
    valid_patterns = arguments.get("valid_patterns")
    if not name or not valid_patterns:
        return _error("name and valid_patterns are required for 'add_relationship'")
    created = await storage.add_relationship_type(
        name,
        valid_patterns,
        arguments.get("description", ""),
        bool(arguments.get("symmetric", False)),
    )
    logger.info("MCP ontology: added relationship %s", _sanitize_log_value(created))
    return _json_response({"success": True, "name": created})


async def _remove_relationship(server, arguments):
    storage = _require_writable_storage(server)
    name = arguments.get("name")
    if not name:
        return _error("name is required for 'remove_relationship'")
    removed = await storage.remove_relationship_type(name)
    return _json_response({"success": bool(removed), "removed": name if removed else None})


async def _set_type_pattern(server, arguments):
    storage = _require_writable_storage(server)
    source = arguments.get("source")
    target = arguments.get("target")
    relationship = arguments.get("relationship")
    confidence = arguments.get("confidence")
    if not source or not target or not relationship or confidence is None:
        return _error("source, target, relationship, and confidence are required for 'set_type_pattern'")
    key = await storage.set_type_pattern(source, target, relationship, confidence)
    return _json_response({
        "success": True,
        "key": key,
        "relationship": relationship,
        "confidence": confidence,
    })


async def _clear_type_pattern(server, arguments):
    storage = _require_writable_storage(server)
    source = arguments.get("source")
    target = arguments.get("target")
    if not source or not target:
        return _error("source and target are required for 'clear_type_pattern'")
    removed = await storage.clear_type_pattern(source, target)
    return _json_response({"success": bool(removed), "removed": f"{source} → {target}" if removed else None})


async def _set_retention(server, arguments):
    storage = _require_writable_storage(server)
    memory_type = arguments.get("memory_type") or arguments.get("name")
    days = arguments.get("days")
    if not memory_type or days is None:
        return _error("memory_type and days are required for 'set_retention'")
    resolved = await storage.set_retention(memory_type, days)
    return _json_response({"success": True, "memory_type": resolved, "days": days})


async def _clear_retention(server, arguments):
    storage = _require_writable_storage(server)
    memory_type = arguments.get("memory_type") or arguments.get("name")
    if not memory_type:
        return _error("memory_type is required for 'clear_retention'")
    removed = await storage.clear_retention(memory_type)
    return _json_response({"success": bool(removed), "removed": memory_type if removed else None})


async def _add_alias(server, arguments):
    storage = _require_writable_storage(server)
    alias = arguments.get("alias")
    canonical = arguments.get("canonical")
    if not alias or not canonical:
        return _error("alias and canonical are required for 'add_alias'")
    res = await storage.add_entity_alias(alias, canonical)
    logger.info("MCP ontology: added entity alias %s", _sanitize_log_value(res["alias"]))
    return _json_response({"success": True, **res})


async def _remove_alias(server, arguments):
    storage = _require_writable_storage(server)
    alias = arguments.get("alias") or arguments.get("name")
    if not alias:
        return _error("alias is required for 'remove_alias'")
    removed = await storage.remove_entity_alias(alias)
    return _json_response({"success": bool(removed), "removed": alias if removed else None})


_ACTION_HANDLERS = {
    "get": _get,
    "resolve_alias": _resolve_alias,
    "add_type": _add_type,
    "remove_type": _remove_type,
    "add_relationship": _add_relationship,
    "remove_relationship": _remove_relationship,
    "set_type_pattern": _set_type_pattern,
    "clear_type_pattern": _clear_type_pattern,
    "set_retention": _set_retention,
    "clear_retention": _clear_retention,
    "add_alias": _add_alias,
    "remove_alias": _remove_alias,
}


async def handle_memory_ontology(server, arguments: dict) -> List[types.TextContent]:
    """Initialize storage and dispatch a validated ontology action."""
    arguments = arguments or {}
    action = arguments.get("action", "get")
    if action not in ONTOLOGY_ACTIONS:
        return _error(f"Invalid action '{action}'. Must be one of: {', '.join(ONTOLOGY_ACTIONS)}")
    try:
        await server._ensure_storage_initialized()
        return await _ACTION_HANDLERS[action](server, arguments)
    except (ValueError, NotImplementedError) as e:
        return _error(str(e))
    except Exception as e:
        logger.error("Error in memory_ontology action '%s': %s", _sanitize_log_value(action), _sanitize_log_value(e))
        return _error(str(e))
