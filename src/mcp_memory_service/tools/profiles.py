"""Project canonical tools into smaller discovery lists and route grouped actions."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from jsonschema import Draft202012Validator

from .registry import TOOL_REGISTRY, ToolDef

_BY_NAME = {tool.name: tool for tool in TOOL_REGISTRY}
_MINIMAL = {
    "memory_store", "memory_search", "memory_list", "memory_update", "memory_delete",
}
_CORE = _MINIMAL | {
    "memory_session", "memory_graph", "memory_detail", "memory_quality",
    "memory_maintain", "memory_health", "memory_ingest",
}

# A target with its own action enum contributes every declared action. Prefix
# ontology operations so they cannot collide with native graph operations.
_GROUPS = {
    "memory_store": {"store": "memory_store", "session": "memory_store_session"},
    "memory_session": {
        "bootstrap": "memory_bootstrap_profile",
        "commit": "memory_commit_session",
        "harvest": "memory_harvest",
    },
    "memory_graph": {
        "": "memory_graph", "explore": "memory_explore", "ontology_": "memory_ontology",
    },
    "memory_quality": {
        "": "memory_quality", "conflicts": "memory_conflicts",
        "resolve": "memory_resolve",
    },
    "memory_maintain": {
        "": "memory_consolidate", "cleanup": "memory_cleanup",
        "distill": "memory_distill",
    },
    "memory_health": {"health": "memory_health", "stats": "memory_stats"},
}
_DEFAULTS = {"memory_store": "store", "memory_health": "health"}
_DESCRIPTIONS = {
    "memory_store": (
        "Store content with optional metadata.tags. For raw conversation turns "
        "use action=session with turns."
    ),
    "memory_session": (
        "Bootstrap with agent_ids (requires write) or commit session_id, agent_id, "
        "task_summary and outcome at session end."
    ),
    "memory_graph": (
        "Follow links by hash, explore entities by query, or manage ontology "
        "with ontology_* actions. extract_entities writes links."
    ),
    "memory_quality": (
        "Rate or inspect memories by content_hash, maintain entities, list "
        "conflicts or resolve with winner_hash and loser_hash. Before running "
        "rebuild_entities with dry_run=false, back up and pause other writers."
    ),
    "memory_maintain": (
        "Manage consolidation (run, status, recommend, scheduler, pause, resume, "
        "merge), remove duplicates (cleanup, no preview) or distill (dry_run "
        "defaults to true)."
    ),
    "memory_health": "Check database health or get cache statistics (stats).",
    "memory_search": (
        "Search by query, tags, time or exact content_hash. "
        "Use memory_list to browse without a query."
    ),
    "memory_detail": "Inspect one entity by entity_id, including related memories.",
    "memory_delete": (
        "Delete by content_hash, tags or date range. Filters combine with AND. "
        "Preview bulk deletions with dry_run=true before deleting."
    ),
    "memory_list": "Browse a page of memories, optionally filtered by type or tags.",
    "memory_update": (
        "Update metadata by content_hash. To change content, set versioned=true "
        "and provide updates.content."
    ),
    "memory_ingest": "Import a local file or directory in searchable chunks.",
}


def _routes(name: str) -> dict[str, tuple[str, str | None]]:
    routes = {}
    for prefix, target in _GROUPS[name].items():
        props = _BY_NAME[target].input_schema["properties"]
        if "action" in props:
            for action in props["action"]["enum"]:
                routes[prefix + action] = (target, action)
        else:
            routes[prefix] = (target, None)
    return routes


_ROUTES = {name: _routes(name) for name in _GROUPS}


def resolve_call(
    profile: str, name: str, arguments: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Resolve before local-only checks, scope checks and rate limiting."""
    if profile != "core" or name not in _ROUTES:
        return name, arguments
    action = arguments.get("action", _DEFAULTS.get(name))
    if not isinstance(action, str) or action not in _ROUTES[name]:
        raise ValueError(f"Invalid or missing action for {name}")
    target, native_action = _ROUTES[name][action]
    params = arguments.copy()
    if native_action is None:
        params.pop("action", None)
    else:
        params["action"] = native_action
    return target, params


def validate_call(
    original: str, name: str, arguments: dict[str, Any],
) -> None:
    """Restore SDK validation for hidden tools and action-specific arguments."""
    tool = _BY_NAME.get(name)
    if not tool:
        return
    schema = tool.input_schema
    if original != name:
        # Reject fields from other operations, e.g. distill's dry_run on
        # destructive cleanup. Keep legacy calls as permissive as before.
        schema = {**schema, "additionalProperties": False}
    error = next(Draft202012Validator(schema).iter_errors(arguments), None)
    if error:
        raise ValueError(f"Invalid arguments for {name}: {error.message}")


def requires_write(name: str) -> bool:
    """Use canonical annotations even when discovery hides this tool."""
    tool = _BY_NAME.get(name)
    return tool is None or tool.annotations.get("readOnlyHint") is not True


def _group(name: str, excluded: frozenset[str]) -> ToolDef:
    actions = [
        action for action, (target, _) in _ROUTES[name].items()
        if target not in excluded
    ]
    selector: dict[str, Any] = {"type": "string", "enum": actions}
    schema: dict[str, Any] = {"type": "object", "properties": {"action": selector}}
    if name in _DEFAULTS:
        selector["default"] = _DEFAULTS[name]
    else:
        schema["required"] = ["action"]

    targets = [_BY_NAME[t] for t in _GROUPS[name].values() if t not in excluded]
    for target in targets:
        for key, prop in target.input_schema["properties"].items():
            schema["properties"].setdefault(key, prop)

    description = _DESCRIPTIONS[name]
    if "harvest" in actions:
        description += " Harvest extracts learnings from local transcripts."
    read_only = all(t.annotations.get("readOnlyHint") for t in targets)
    destructive = any(t.annotations.get("destructiveHint", True) for t in targets)
    return ToolDef(
        name, description, schema,
        {"readOnlyHint": read_only, "destructiveHint": not read_only and destructive},
    )


def discover(profile: str, excluded: frozenset[str]) -> list[ToolDef]:
    """Build a transport-specific list without mutating the shared registry."""
    if profile == "full":
        return [t for t in TOOL_REGISTRY if t.name not in excluded]
    names = _CORE if profile == "core" else _MINIMAL
    tools = []
    for name in sorted(names - excluded):
        if profile == "core" and name in _GROUPS:
            tools.append(_group(name, excluded))
        else:
            tool = _BY_NAME[name]
            description = _DESCRIPTIONS.get(name, tool.description)
            if name == "memory_store":
                description = "Store content with optional metadata.tags."
            tools.append(replace(tool, description=description))
    return tools
