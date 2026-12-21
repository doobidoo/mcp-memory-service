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
        "Save one note as content with optional metadata.tags. To preserve raw "
        "turns use action=session. For a summary use memory_session action=commit."
    ),
    "memory_session": (
        "Load rules at session start with bootstrap and agent_ids (requires write). "
        "Use commit for your end-of-session summary with session_id, agent_id, "
        "task_summary and outcome. For raw turns use memory_store action=session."
    ),
    "memory_graph": (
        "Follow links by hash, explore entities by query, or manage ontology "
        "with ontology_* actions. extract_entities writes links and "
        "record_evidence records an outcome on a fixes edge."
    ),
    "memory_quality": (
        "Rate or inspect by content_hash, analyze scores, list conflicts or "
        "resolve with winner_hash and loser_hash. maintain checks for conflicts "
        "and stale records. dry_run=false can remove duplicates and resolve "
        "conflicts. Back up and pause writers before applying rebuild_entities."
    ),
    "memory_maintain": (
        "cleanup removes duplicates immediately (no preview). distill extracts "
        "new insights and keeps originals (dry_run=true by default). merge stores "
        "merged_content then deletes sources in content_hashes. Use run or "
        "recommend with time_horizon for consolidation. For conflicts and stale "
        "records use memory_quality action=maintain."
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
    "memory_ingest": "Import chunks from a local file_path or directory_path.",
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


def _action_requirements(name: str, actions: list[str]) -> dict[str, Any]:
    """Keep the root an object and advertise required inputs per action."""
    rules: dict[str, Any] = {}
    for action in actions:
        target, _ = _ROUTES[name][action]
        required = _BY_NAME[target].input_schema.get("required", [])
        fields = [key for key in required if key != "action"]
        if not fields:
            continue
        # JSON Schema's properties also matches an absent selector. Allow
        # that only for the default operation, e.g. memory_store(content=...).
        condition: dict[str, Any] = {"properties": {"action": {"const": action}}}
        if action != _DEFAULTS.get(name):
            condition["required"] = ["action"]
        branch = {"if": condition, "then": {"required": fields}}
        if rules:
            branch["else"] = rules
        rules = branch
    return rules


def _group_schema(
    name: str, actions: list[str], targets: list[ToolDef],
) -> dict[str, Any]:
    """Expose the union of inputs. Dispatch validates the selected operation."""
    selector: dict[str, Any] = {"type": "string", "enum": actions}
    schema: dict[str, Any] = {"type": "object", "properties": {"action": selector}}
    if name in _DEFAULTS:
        selector["default"] = _DEFAULTS[name]
    else:
        schema["required"] = ["action"]

    for target in targets:
        for key, prop in target.input_schema["properties"].items():
            schema["properties"].setdefault(key, prop)
    schema.update(_action_requirements(name, actions))
    return schema


def _group_annotations(targets: list[ToolDef]) -> dict[str, bool]:
    """Advertise the most restrictive hints across the available operations."""
    read_only = all(t.annotations.get("readOnlyHint") for t in targets)
    destructive = any(t.annotations.get("destructiveHint", True) for t in targets)
    return {"readOnlyHint": read_only, "destructiveHint": not read_only and destructive}


def _group(name: str, excluded: frozenset[str]) -> ToolDef:
    actions = [
        action for action, (target, _) in _ROUTES[name].items()
        if target not in excluded
    ]
    targets = [_BY_NAME[t] for t in _GROUPS[name].values() if t not in excluded]
    description = _DESCRIPTIONS[name]
    if "harvest" in actions:
        description += (
            " Use harvest to extract lessons from local transcripts "
            "(dry_run=true by default)."
        )
    return ToolDef(
        name, description, _group_schema(name, actions, targets),
        _group_annotations(targets),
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
