"""Project canonical tools into smaller discovery lists and route grouped actions."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from jsonschema import Draft202012Validator

from .registry import ORIGIN_NOTE, TOOL_REGISTRY, ToolDef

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
# Inputs that grouped actions share under one name but read differently. The
# union below would advertise only the first action's text and default.
_SHARED_INPUTS: dict[str, dict[str, Any]] = {
    "memory_maintain": {
        "dry_run": {
            "type": "boolean",
            "description": (
                "For run and distill: preview, write nothing. The preview of run "
                "covers only forgetting, see not_previewed in its result. If "
                "omitted, run writes and distill previews."
            ),
        },
    },
    "memory_session": {
        "task_summary": {
            "type": "string",
            "description": (
                "For commit: what was attempted (required). For bootstrap: "
                "optional task context."
            ),
        },
    },
}
_DESCRIPTIONS = {
    "memory_store": (
        "Save one note as content with optional metadata.tags. This is action=store, "
        "the default. Duplicates are refused; conversation_id allows similar "
        "follow-up notes. To archive a raw conversation use action=session with "
        "ordered turns (role and content). For your own summary use memory_session "
        "action=commit."
    ),
    "memory_session": (
        "Load rules at session start with action=bootstrap and agent_ids "
        "(requires write access and MCP_BOOTSTRAP_ENABLED=true). Submit your "
        "summary at session end with action=commit, "
        "session_id, agent_id, task_summary and outcome. For raw turns use "
        "memory_store action=session."
    ),
    "memory_graph": (
        "Explore what stored memories are about and how they connect: entities, "
        "links between memories, and the ontology of allowed types. Returns JSON. "
        "For matching memories use memory_search.\n"
        "Entities: explore groups a topic query by entity; pass its entity_id to "
        "memory_detail for more evidence. list_entities lists known entities. "
        "entity_profile shows the memories linked to entity_name.\n"
        "Links: connected finds neighbors of hash. path finds the shortest route "
        "from hash1 to hash2. subgraph returns the nodes and edges around hash. "
        "infer derives indirect links of one rel_type. suggest proposes links for "
        "hash and abduct proposes common causes; neither saves anything.\n"
        "Writes: extract_entities links hash to the entities in its text. "
        "record_evidence adds the outcome of a remedy to an existing fixes edge.\n"
        "Ontology: ontology_get and ontology_resolve_alias only read. All other "
        "ontology_ actions change it for every client, e.g. ontology_add_type "
        "registers a memory type by name.\n"
        "Only changes need write access. Entities and links do not work on the "
        "Cloudflare backend, ontology changes only on sqlite_vec."
    ),
    "memory_quality": (
        "Score memories and settle conflicts between them. For duplicate cleanup "
        "or consolidation use memory_maintain.\n"
        "Scores: get returns score, rating and access count for content_hash. rate "
        "saves your rating for it. analyze reports the distribution of scores.\n"
        "Conflicts: conflicts lists the open ones. resolve keeps winner_hash and "
        "marks loser_hash superseded. dismiss closes a false conflict between "
        "hash_a and hash_b; both stay current.\n"
        "Checks: action=maintain looks for conflicts and stale records (dry_run=true "
        "by default); dry_run=false can resolve eligible conflicts. maintain_status "
        "returns the last result since the server started. rebuild_entities "
        "rebuilds all entity links: first pause writers and back up the database "
        "(local files: HTTP POST /api/backup/now and check success=true)."
    ),
    "memory_maintain": (
        "Merge, compress, archive or distill stored memories. For conflicts and "
        "stale records use memory_quality action=maintain.\n"
        "- recommend: reports whether a time_horizon needs consolidation.\n"
        "- run: consolidates a time_horizon. dry_run=true previews only the "
        "forgetting phase; not_previewed lists the phases it skipped.\n"
        "- status, scheduler: report health and jobs.\n"
        "- pause, resume: control all jobs or one time_horizon.\n"
        "- merge: stores merged_content, then deletes the sources in content_hashes.\n"
        "- cleanup: removes exact duplicates immediately (no preview).\n"
        "- distill: extracts new insights, keeps the originals (dry_run=true by "
        "default).\n"
        "All but merge, cleanup and distill need MCP_CONSOLIDATION_ENABLED=true."
    ),
    "memory_health": (
        "Check whether the memory database works, or inspect server caches. Use "
        "it when storing or searching fails or feels slow. action=health "
        "(default) tests the storage backend and returns healthy or unhealthy "
        "with backend statistics and query timings. If storage cannot start it "
        "reports unhealthy instead of failing. action=stats returns cache hit "
        "rates and initialization times. To rate or audit memories use "
        "memory_quality."
    ),
    "memory_search": (
        "Find individual memories by query, time window or exact content_hash. "
        "Use memory_list for pages. Supply content_hash without query.\n\n"
        + ORIGIN_NOTE
    ),
    "memory_detail": (
        "Read the evidence for one entity: ranked memory chunks plus related "
        "entities. Takes the entity_id from memory_graph action=explore. To find "
        "entities use memory_graph. For one memory by content_hash use memory_search."
    ),
    "memory_delete": (
        "Destructive. Use only for explicit deletion requests. To retrieve a memory "
        "by content_hash use memory_search. Hash, tags and dates combine with AND. "
        "Preview bulk deletions with dry_run=true before deleting."
    ),
    "memory_list": (
        "Browse stored memories by page and page_size, newest first, optionally "
        "filtered by tags, type or stale_days. Use it to review what exists "
        "without a search term. For text, a time window or a hash use "
        "memory_search."
    ),
    "memory_update": (
        "Change tags, type or metadata of one memory by content_hash; its content "
        "stays as it is. New tags replace the old list, metadata is merged. To "
        "change content, set versioned=true and provide updates.content, which "
        "saves a new version and marks the old one superseded. For a new note "
        "use memory_store."
    ),
    "memory_ingest": (
        "Split a local file (file_path) or folder (directory_path, not both) into "
        "chunks and save each chunk as its own memory. Source files stay "
        "unchanged. A chunk that cannot be stored, such as an exact duplicate, is "
        "reported and skipped; the rest are kept. Returns processed and stored "
        "chunk counts plus the first errors. For text already in hand use "
        "memory_store; for lessons from session transcripts use memory_session "
        "action=harvest."
    ),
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
        # Native graph actions have per-action permissions. Unknown actions
        # must pass the write gate before canonical schema validation rejects
        # them, just as in full mode (including direct SDK dispatch).
        if name == "memory_graph":
            return name, arguments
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
        field = f"{error.json_path}: " if error.path else ""
        raise ValueError(f"Invalid arguments for {name}: {field}{error.message}")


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
    selector: dict[str, Any] = {
        "type": "string", "enum": actions,
        "description": "What to do. The tool description explains each action.",
    }
    schema: dict[str, Any] = {"type": "object", "properties": {"action": selector}}
    if name in _DEFAULTS:
        selector["default"] = _DEFAULTS[name]
    else:
        schema["required"] = ["action"]

    for target in targets:
        for key, prop in target.input_schema["properties"].items():
            schema["properties"].setdefault(key, prop)
    schema["properties"].update(_SHARED_INPUTS.get(name, {}))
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
    # Both search and delete accept content_hash. Present lookup first so a
    # client scanning for a hash argument doesn't encounter deletion first.
    priority = {"memory_search": -1, "memory_delete": 1}
    for name in sorted(names - excluded, key=lambda n: (priority.get(n, 0), n)):
        if profile == "core" and name in _GROUPS:
            tools.append(_group(name, excluded))
        else:
            tool = _BY_NAME[name]
            description = _DESCRIPTIONS.get(name, tool.description)
            if name == "memory_store":
                description = "Store content with optional metadata.tags."
            tools.append(replace(tool, description=description))
    return tools
