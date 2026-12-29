"""
Formal Memory Type Ontology for Knowledge Graph

Provides controlled vocabulary and type hierarchy for semantic memory classification.
Part of Phase 0: Ontology Foundation (Knowledge Graph Evolution).

Usage:
    from mcp_memory_service.models.ontology import MemoryTypeOntology

    # Validate memory type
    is_valid = MemoryTypeOntology.validate_memory_type("observation")

    # Get parent type
    parent = MemoryTypeOntology.get_parent_type("code_edit")  # Returns "observation"
"""

import json
import logging
import os
import re
import time
from enum import Enum
from typing import Dict, List, Optional, Final, Tuple


try:
    from ..compat import _sanitize_log_value
except (ImportError, ValueError):
    try:
        from mcp_memory_service.compat import _sanitize_log_value
    except ImportError:
        def _sanitize_log_value(value: object) -> str:
            """Sanitize a user-provided value for safe inclusion in log messages."""
            return str(value).replace("\n", "\\n").replace("\r", "\\r").replace("\x1b", "\\x1b")

# Module-level caches for performance optimization
_ALL_TYPES_CACHE: Optional[List[str]] = None
_PARENT_TYPE_MAP_CACHE: Optional[Dict[str, str]] = None
_REDIRECTED_PARENTS: Dict[str, str] = {}
_BASE_TYPES_CACHE: Optional[set] = None
_MERGED_TAXONOMY_CACHE: Optional[Dict[str, List[str]]] = None
_ALLOWED_PAIRS_CACHE: Optional[Dict[str, set]] = None
_MERGED_RELATIONSHIPS_CACHE: Optional[Dict[str, dict]] = None
_TYPE_PATTERNS_CACHE: Optional[Dict[Tuple[str, str], Tuple[str, float]]] = None
_ENTITY_ALIASES_CACHE: Optional[Dict[str, str]] = None


def clear_ontology_caches():
    """Clear all ontology caches. Useful for testing and dynamic configuration changes."""
    global _ALL_TYPES_CACHE, _PARENT_TYPE_MAP_CACHE, _BASE_TYPES_CACHE, _MERGED_TAXONOMY_CACHE
    global _ALLOWED_PAIRS_CACHE, _MERGED_RELATIONSHIPS_CACHE, _TYPE_PATTERNS_CACHE, _ENTITY_ALIASES_CACHE
    _ALL_TYPES_CACHE = None
    _PARENT_TYPE_MAP_CACHE = None
    _REDIRECTED_PARENTS.clear()
    _BASE_TYPES_CACHE = None
    _MERGED_TAXONOMY_CACHE = None
    _ALLOWED_PAIRS_CACHE = None
    _MERGED_RELATIONSHIPS_CACHE = None
    _TYPE_PATTERNS_CACHE = None
    _ENTITY_ALIASES_CACHE = None


# DB overlay (#1897). The sqlite_vec storage registers a source with four
# methods, read_ontology_version(), read_memory_type_overlay(),
# read_retention_overlay() and read_payload_overlay(kind). Readers poll
# the version and reload the overlay when it moved, so a write by the HTTP
# server reaches the MCP server sharing the same database file.
_OVERLAY_SOURCE = None
_OVERLAY_ENTRIES: List[Tuple[str, Optional[str]]] = []
_OVERLAY_RETENTION: Dict[str, int] = {}
# Parent of every overlay subtype ever stored, removed ones included (retention only).
_OVERLAY_STORED_PARENTS: Dict[str, str] = {}
_OVERLAY_RELATIONSHIPS: Dict[str, dict] = {}
_OVERLAY_TYPE_PATTERNS: Dict[str, dict] = {}
_OVERLAY_ENTITY_ALIASES: Dict[str, dict] = {}
_OVERLAY_VERSION: Optional[int] = None
_OVERLAY_CHECKED_AT = float("-inf")
# ponytail: polled at most once per second, so a write in another process can
# take that long to show here. Lower it, or push a notification, if that matters.
_OVERLAY_POLL_SECONDS = 1.0


def set_overlay_source(source) -> None:
    """Register the DB overlay source. The last storage to register wins."""
    global _OVERLAY_SOURCE, _OVERLAY_ENTRIES, _OVERLAY_RETENTION, _OVERLAY_VERSION
    global _OVERLAY_STORED_PARENTS, _OVERLAY_RELATIONSHIPS, _OVERLAY_TYPE_PATTERNS, _OVERLAY_ENTITY_ALIASES
    _OVERLAY_SOURCE = source
    _OVERLAY_ENTRIES = []
    _OVERLAY_RETENTION = {}
    _OVERLAY_STORED_PARENTS = {}
    _OVERLAY_RELATIONSHIPS = {}
    _OVERLAY_TYPE_PATTERNS = {}
    _OVERLAY_ENTITY_ALIASES = {}
    _OVERLAY_VERSION = None
    invalidate_overlay()


def clear_overlay_source(source) -> None:
    """Unregister ``source`` if it is still the registered one."""
    if source is not None and source is _OVERLAY_SOURCE:
        set_overlay_source(None)


def invalidate_overlay() -> None:
    """Make the next read check the overlay version (after a write in this process)."""
    global _OVERLAY_CHECKED_AT
    _OVERLAY_CHECKED_AT = float("-inf")
    clear_ontology_caches()


def _refresh_overlay() -> None:
    """Reload the overlay when the stored ontology_version has moved."""
    global _OVERLAY_ENTRIES, _OVERLAY_RETENTION, _OVERLAY_VERSION, _OVERLAY_CHECKED_AT
    global _OVERLAY_STORED_PARENTS, _OVERLAY_RELATIONSHIPS, _OVERLAY_TYPE_PATTERNS, _OVERLAY_ENTITY_ALIASES
    source = _OVERLAY_SOURCE
    now = time.monotonic()
    if source is None or now - _OVERLAY_CHECKED_AT < _OVERLAY_POLL_SECONDS:
        return
    _OVERLAY_CHECKED_AT = now
    try:
        version = source.read_ontology_version()
        if version == _OVERLAY_VERSION:
            return
        rows = list(source.read_memory_type_overlay())
        retention = dict(source.read_retention_overlay())
        relationships = dict(source.read_payload_overlay("relationship"))
        type_patterns = dict(source.read_payload_overlay("type_pattern"))
        entity_aliases = dict(source.read_payload_overlay("entity_alias"))
    except Exception as e:  # keep the last overlay we had; retry on the next poll
        logging.getLogger(__name__).warning(
            "Could not read the ontology overlay: %s", _sanitize_log_value(e)
        )
        return
    _OVERLAY_ENTRIES = [(key, parent) for key, parent, live in rows if live]
    _OVERLAY_STORED_PARENTS = {key: parent for key, parent, _ in rows if parent}
    _OVERLAY_RETENTION = retention
    _OVERLAY_RELATIONSHIPS = relationships
    _OVERLAY_TYPE_PATTERNS = type_patterns
    _OVERLAY_ENTITY_ALIASES = entity_aliases
    _OVERLAY_VERSION = version
    clear_ontology_caches()


def _former_base_parents() -> Dict[str, str]:
    """Redirect children only when a live DB base became a built-in subtype."""
    bases = {key for key, parent in _OVERLAY_ENTRIES if parent is None}
    return {
        subtype: base
        for base, subtypes in TAXONOMY.items()
        for subtype in subtypes
        if subtype in bases
    }


def _merge_overlay(merged: Dict[str, List[str]]) -> None:
    """Add the DB overlay to ``merged`` in place. Additive only.

    A name that already exists is skipped, so the overlay can neither shadow
    nor re-parent a built-in or env type. Children of former DB bases follow
    the built-in parent after an upgrade. Other dangling children are skipped.
    """
    known = set(merged).union(*merged.values())
    redirects = _former_base_parents()
    # Base types first, so a subtype can hang off a base type from the overlay.
    for key, parent in sorted(_OVERLAY_ENTRIES, key=lambda entry: entry[1] is not None):
        if key in known or not _is_valid_custom_type_name(key):
            continue
        if parent is None:
            merged[key] = []
        elif (base := redirects.get(parent, parent)) in merged:
            merged[base].append(key)
            if base != parent:
                _REDIRECTED_PARENTS[key] = parent
        else:
            continue
        known.add(key)


def get_retention_parent(memory_type: str, periods: Dict[str, int]) -> Optional[str]:
    """Prefer a configured former base only for children redirected during merge."""
    parent = get_parent_type(memory_type)
    former = _REDIRECTED_PARENTS.get(memory_type)
    if former and former in periods:
        return former
    return parent or get_stored_parent(memory_type)


def get_retention_overlay() -> Dict[str, int]:
    """Retention days per memory type from the DB overlay (#1897, phase 4).

    These only fill gaps: the consolidation config (built-in defaults and
    ``MCP_RETENTION_*``) wins for any type it names.
    """
    _refresh_overlay()
    return dict(_OVERLAY_RETENTION)


def get_stored_parent(memory_type: str) -> Optional[str]:
    """The parent an overlay subtype was stored with, even after it or its parent was removed.

    For retention only: stored memories keep a removed type, and should keep
    decaying on their base type's period instead of the 30-day fallback.
    """
    _refresh_overlay()
    return _OVERLAY_STORED_PARENTS.get(memory_type)


class BaseMemoryType(str, Enum):
    """
    Base memory types forming the top-level ontology.

    These are the fundamental categories that all memories belong to.
    Each base type can have multiple subtypes for finer-grained classification.
    """
    # Software Development (original 5 types)
    OBSERVATION = "observation"
    DECISION = "decision"
    LEARNING = "learning"
    ERROR = "error"
    PATTERN = "pattern"

    # Project Management - Agile (2 new types)
    PLANNING = "planning"
    CEREMONY = "ceremony"

    # Project Management - Traditional (2 new types)
    MILESTONE = "milestone"
    STAKEHOLDER = "stakeholder"

    # General Knowledge Work (3 new types)
    MEETING = "meeting"
    RESEARCH = "research"
    COMMUNICATION = "communication"


# One memory per consolidation run (#2097). The type and the tag are separate
# constants so either can change on its own; they live here because storage
# imports the ontology and consolidation imports storage.
RUN_LOG_TYPE: Final[str] = "consolidation-run"
RUN_LOG_TAG: Final[str] = "consolidation-run"

# Types that search and recall leave out unless the caller filters by tag or
# asks for the type (#2117). Listing paths still return them. Widening this
# changes search results for existing data.
SEARCH_HIDDEN_TYPES: Final[frozenset[str]] = frozenset({RUN_LOG_TYPE})


# Taxonomy hierarchy: base types → subtypes
TAXONOMY: Final[Dict[str, List[str]]] = {
    # Software Development (40 types: 5 base + 35 subtypes)
    "observation": [
        "code_edit",
        "file_access",
        "search",
        "command",
        "conversation",
        "conversation_turn",
        "session",
        "document",
        "note",
        "reference",
        "user_correction",
        "tool_outcome",
        "preference_signal",
        RUN_LOG_TYPE,
        "context",
        "test",
    ],
    "decision": [
        "architecture",
        "tool_choice",
        "approach",
        "configuration",
        "resolution"
    ],
    "learning": [
        "insight",
        "best_practice",
        "anti_pattern",
        "gotcha",
        "discovery"
    ],
    "error": [
        "bug",
        "failure",
        "exception",
        "timeout",
        "mistake"
    ],
    "pattern": [
        "recurring_issue",
        "code_smell",
        "design_pattern",
        "workflow"
    ],

    # Project Management - Agile (16 types: 2 base + 14 subtypes)
    "planning": [
        "sprint_goal",
        "backlog_item",
        "story_point_estimate",
        "velocity",
        "retrospective",
        "standup_note",
        "acceptance_criteria",
        "task",
        "project"
    ],
    "ceremony": [
        "sprint_review",
        "sprint_planning",
        "daily_standup",
        "retrospective_action",
        "demo_feedback"
    ],

    # Project Management - Traditional (14 types: 2 base + 12 subtypes)
    "milestone": [
        "deliverable",
        "dependency",
        "risk",
        "constraint",
        "assumption",
        "deadline"
    ],
    "stakeholder": [
        "requirement",
        "feedback",
        "escalation",
        "approval",
        "change_request",
        "status_update"
    ],

    # General Knowledge Work (18 types: 3 base + 15 subtypes)
    "meeting": [
        "action_item",
        "attendee_note",
        "agenda_item",
        "follow_up",
        "minutes"
    ],
    "research": [
        "finding",
        "comparison",
        "recommendation",
        "source",
        "hypothesis"
    ],
    "communication": [
        "email_summary",
        "chat_summary",
        "announcement",
        "request",
        "response"
    ]
}


# Relationship types with valid source → target patterns
RELATIONSHIPS: Final[Dict[str, Dict[str, List[str]]]] = {
    "causes": {
        "description": "A causes B (causal relationship)",
        "valid_patterns": ["observation → error", "decision → observation", "error → error"]
    },
    "fixes": {
        "description": "A fixes B (remediation relationship)",
        "valid_patterns": ["decision → error", "learning → error", "pattern → error"]
    },
    "contradicts": {
        "description": "A contradicts B (conflict relationship)",
        "valid_patterns": ["decision → decision", "learning → learning", "observation → observation"]
    },
    "supports": {
        "description": "A supports B (reinforcement relationship)",
        "valid_patterns": [
            "learning → decision",
            "observation → learning",
            "pattern → learning",
            "pattern → decision",
            "research → decision",
            "research → learning",
            "meeting → decision",
            "stakeholder → decision",
            "planning → milestone",
        ]
    },
    "partially_superseded_by": {
        "description": "B corrects part of A. Both remain current.",
        "valid_patterns": ["any → any"],
    },
    "follows": {
        "description": "A follows B (temporal/sequential relationship)",
        "valid_patterns": ["observation → observation", "decision → decision", "any → any"]
    },
    "related": {
        "description": "A is related to B (generic association)",
        "valid_patterns": ["any → any"]
    },
    "derived_from": {
        "description": "Target was extracted or synthesized from source",
        "valid_patterns": ["any → any"]
    },
    "shares_entity": {
        "description": "A and B share a common entity (auto-linked)",
        "valid_patterns": ["any → any"]
    },
    "has_entity": {
        "description": "Memory A mentions entity B (auto-linked; the target is an entity key, not a memory)",
        "valid_patterns": ["any → any"]
    }
}

# Symmetric relationships (bidirectional semantics)
SYMMETRIC_RELATIONSHIPS: Final[set] = {"related", "contradicts", "shares_entity"}

# Relationships inference must never emit. has_entity points a memory at an
# entity key, not at another memory, so an inferred one would link two memory
# hashes under a label the entity graph reads as an entity link.
NON_INFERABLE_RELATIONSHIPS: Final[frozenset] = frozenset(
    {"has_entity", "partially_superseded_by"}
)

# Relationship inference by base-type pair: (source, target) -> (relationship,
# confidence). Each pair must be allowed by that relationship's valid_patterns
# (issue #1458). Below 0.75 the typed-label gate falls back to "related" (#541).
TYPE_PATTERNS: Final[Dict[Tuple[str, str], Tuple[str, float]]] = {
    ("learning", "error"): ("fixes", 0.8),
    ("pattern", "error"): ("fixes", 0.75),
    ("learning", "decision"): ("supports", 0.6),
    ("pattern", "learning"): ("supports", 0.6),
    ("error", "error"): ("causes", 0.6),
    ("observation", "learning"): ("supports", 0.6),
    ("observation", "error"): ("causes", 0.55),
    ("observation", "observation"): ("follows", 0.5),
    # Knowledge work & project management patterns
    ("research", "decision"): ("supports", 0.65),
    ("research", "learning"): ("supports", 0.65),
    ("meeting", "decision"): ("supports", 0.6),
    ("stakeholder", "decision"): ("supports", 0.6),
    ("planning", "milestone"): ("supports", 0.6),
    ("ceremony", "planning"): ("follows", 0.55),
    ("communication", "stakeholder"): ("follows", 0.55),
    ("milestone", "decision"): ("derived_from", 0.55),
}


def parse_pattern(pattern) -> Optional[Tuple[str, str]]:
    """Split ``"source → target"`` (``->`` also accepted) into a canonical pair, or None."""
    if not isinstance(pattern, str):
        return None
    parts = pattern.replace("->", "→").split("→")
    if len(parts) != 2:
        return None
    pair = tuple(canonicalize_memory_type(part) for part in parts)
    return pair if all(pair) else None


def _valid_relationship_spec(name: str, spec: dict) -> bool:
    patterns = spec.get("valid_patterns")
    return (
        _is_valid_custom_type_name(name)
        and isinstance(spec.get("description", ""), str)
        and isinstance(spec.get("symmetric", False), bool)
        and isinstance(patterns, list)
        and bool(patterns)
        and all(parse_pattern(p) for p in patterns)
    )


def _get_merged_relationships() -> Dict[str, dict]:
    """Built-in relationships plus the DB overlay. Additive only, like memory types."""
    global _MERGED_RELATIONSHIPS_CACHE
    _refresh_overlay()
    if _MERGED_RELATIONSHIPS_CACHE is None:
        merged = {
            name: {**spec, "symmetric": name in SYMMETRIC_RELATIONSHIPS}
            for name, spec in RELATIONSHIPS.items()
        }
        for name, spec in _OVERLAY_RELATIONSHIPS.items():
            if name not in merged and _valid_relationship_spec(name, spec):
                merged[name] = spec
        _MERGED_RELATIONSHIPS_CACHE = merged
    return _MERGED_RELATIONSHIPS_CACHE


def get_relationship_types() -> Dict[str, dict]:
    """All relationship types (built-in and DB overlay) with their specs."""
    return {name: dict(spec) for name, spec in _get_merged_relationships().items()}


def _valid_confidence(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value <= 1


def _overlay_type_pattern(
    key: str, spec: dict, relationships: Dict[str, dict]
) -> Optional[Tuple[Tuple[str, str], Tuple[str, float]]]:
    """An overlay type_pattern row as (pair, (relationship, confidence)), or None if unusable.

    Rows come from other processes and, later, other nodes: a field of the wrong
    type must be skipped, never raise, or one row would break every inference call.
    """
    pair = parse_pattern(key)
    relationship = spec.get("relationship")
    confidence = spec.get("confidence")
    if (
        pair is None
        or not isinstance(relationship, str)
        or relationship in NON_INFERABLE_RELATIONSHIPS
        or relationship not in relationships
        or not _valid_confidence(confidence)
    ):
        return None
    return pair, (relationship, float(confidence))


def get_type_patterns() -> Dict[Tuple[str, str], Tuple[str, float]]:
    """Built-in TYPE_PATTERNS plus the DB overlay. An overlay row cannot replace a built-in pair."""
    global _TYPE_PATTERNS_CACHE
    relationships = _get_merged_relationships()  # refreshes the overlay first
    if _TYPE_PATTERNS_CACHE is None:
        merged = dict(TYPE_PATTERNS)
        for key, spec in _OVERLAY_TYPE_PATTERNS.items():
            entry = _overlay_type_pattern(key, spec, relationships)
            if entry is not None and entry[0] not in merged:
                merged[entry[0]] = entry[1]
        _TYPE_PATTERNS_CACHE = merged
    return dict(_TYPE_PATTERNS_CACHE)


def canonicalize_memory_type(memory_type: str) -> str:
    """Return the canonical form of a memory type: stripped and lowercased.

    Type names are labels, not Python identifiers, and callers disagree on
    capitalization — the bundled hooks send ``Decision`` while the REST and MCP
    examples use ``decision``. Registration already lowercased custom base
    types while validation compared the raw string, so a capitalized type could
    never be registered at all (issue #176). Canonicalizing on both sides keeps
    them the same type.
    """
    if not isinstance(memory_type, str):
        return memory_type
    return memory_type.strip().lower()


# Custom base type and subtype names: lowercase letters, digits, underscore and
# hyphen, starting with a letter. `str.isidentifier()` used to guard this, which
# rejected every hyphenated name (`session-summary`) even though nothing here
# needs a valid Python identifier.
_CUSTOM_TYPE_NAME_RE = re.compile(r'^[a-z][a-z0-9_-]*$')


def _is_valid_custom_type_name(name: str) -> bool:
    """Check a canonicalized custom type name against the allowed character set."""
    return isinstance(name, str) and bool(_CUSTOM_TYPE_NAME_RE.match(name))


def _load_custom_types_from_config() -> Dict[str, List[str]]:
    """Load custom memory types from MCP_CUSTOM_MEMORY_TYPES environment variable.

    Expected format: JSON dict mapping base types to list of subtypes
    Example: {"planning": ["sprint_goal", "backlog_item"], "meeting": ["action_item"]}

    Returns:
        Dict mapping base type names to lists of subtype names
    """
    # Try to import project logger, fall back to standard logging if not available
    try:
        from mcp_memory_service.logger import logger
    except ImportError:
        logger = logging.getLogger(__name__)


    custom_types_json = os.getenv('MCP_CUSTOM_MEMORY_TYPES')
    if not custom_types_json:
        return {}

    try:
        custom_types = json.loads(custom_types_json)

        # Validation
        if not isinstance(custom_types, dict):
            logger.error("MCP_CUSTOM_MEMORY_TYPES must be a JSON object/dict")
            return {}

        validated_types = {}
        for raw_base_type, subtypes in custom_types.items():
            # Validate base type name (canonicalized, so `Decision` and
            # `decision` register as the same type — issue #176)
            base_type = canonicalize_memory_type(raw_base_type)
            safe_name = _sanitize_log_value(raw_base_type)
            if not _is_valid_custom_type_name(base_type):
                logger.warning(
                    "Invalid base type name '%s', skipping. Names may "
                    "contain lowercase letters, digits, underscore and hyphen, "
                    "and must start with a letter.",
                    safe_name,
                )
                continue

            # Validate subtypes
            if not isinstance(subtypes, list):
                logger.warning("Subtypes for '%s' must be a list, skipping", safe_name)
                continue

            valid_subtypes = [
                canonicalize_memory_type(st) for st in subtypes
                if _is_valid_custom_type_name(canonicalize_memory_type(st))
            ]

            if base_type in TAXONOMY:
                logger.warning(
                    "Custom memory type '%s' matches the built-in type "
                    "'%s'; its subtypes are merged into the built-in type. "
                    "Registering it is not needed — validation is case-insensitive.",
                    safe_name,
                    base_type,
                )

            # Register the base type even when no (valid) subtypes were provided
            # so that callers can use `{"foo": []}` to add a bare custom type.
            # Issue #842: empty subtype lists were silently dropped.
            if subtypes and not valid_subtypes:
                logger.warning(
                    "All subtypes for custom memory type '%s' were invalid; "
                    "registering base type with no subtypes",
                    base_type,
                )
            validated_types[base_type] = valid_subtypes
            logger.info(
                "Loaded custom memory type '%s' with %d subtypes",
                base_type,
                len(valid_subtypes),
            )

        return validated_types

    except json.JSONDecodeError as e:
        logger.error("Failed to parse MCP_CUSTOM_MEMORY_TYPES: %s", _sanitize_log_value(e))
        return {}


def _get_merged_taxonomy() -> Dict[str, List[str]]:
    """Get merged taxonomy combining built-in and custom types.

    Returns:
        Dict mapping all base types to their subtypes
    """
    global _MERGED_TAXONOMY_CACHE

    # Return cached version if available
    if _MERGED_TAXONOMY_CACHE is not None:
        return _MERGED_TAXONOMY_CACHE

    # Try to import project logger, fall back to standard logging if not available
    try:
        from mcp_memory_service.logger import logger
    except ImportError:
        logger = logging.getLogger(__name__)

    # Start with built-in taxonomy. Copy the subtype lists too: extending them in
    # place below would otherwise write custom subtypes into TAXONOMY itself.
    merged = {base: list(subtypes) for base, subtypes in TAXONOMY.items()}

    # Load and merge custom types. A name the built-in taxonomy already places keeps
    # its built-in parent, whether the custom entry extends a base or adds a new one.
    builtin_names = {name for subtypes in TAXONOMY.values() for name in subtypes}
    custom_types = _load_custom_types_from_config()
    for base_type, subtypes in custom_types.items():
        subtypes = [st for st in subtypes if st not in builtin_names]
        merged.setdefault(base_type, []).extend(subtypes)
        logger.info("Merged %d custom subtypes", len(subtypes))

    # Then the DB overlay (#1897): built-in, then env, then DB.
    _merge_overlay(merged)

    # Cache the merged taxonomy
    _MERGED_TAXONOMY_CACHE = merged

    return _MERGED_TAXONOMY_CACHE


def get_base_types() -> set:
    """
    Get the set of all base (top-level) memory types.

    Returns:
        Set of base type strings (keys of the merged taxonomy)

    Examples:
        >>> base = get_base_types()
        >>> "observation" in base
        True
        >>> "code_edit" in base  # subtype, not a base type
        False
    """
    global _BASE_TYPES_CACHE

    _refresh_overlay()
    if _BASE_TYPES_CACHE is not None:
        return _BASE_TYPES_CACHE.copy()

    taxonomy = _get_merged_taxonomy()
    _BASE_TYPES_CACHE = set(taxonomy.keys())
    return _BASE_TYPES_CACHE.copy()


def validate_memory_type(memory_type: str) -> bool:
    """
    Validate if a memory type is in the ontology (base type or subtype).

    Args:
        memory_type: The type string to validate

    Returns:
        True if the type is valid (exists in base types or subtypes), False otherwise

    Examples:
        >>> validate_memory_type("observation")  # Base type
        True
        >>> validate_memory_type("code_edit")    # Subtype
        True
        >>> validate_memory_type("invalid")
        False
    """
    # Use get_all_types which includes both built-in and custom types.
    # Compare canonicalized, so `Decision` and `decision` are the same type
    # (issue #176) — the taxonomy itself is stored canonicalized.
    all_types = get_all_types()
    return canonicalize_memory_type(memory_type) in all_types


def coerce_memory_type(memory_type: Optional[str]) -> Optional[str]:
    """Return the canonical type for a new write, or ``observation`` if unknown.

    Call this where a caller-supplied type enters a NEW memory (store paths).
    ``Memory`` itself no longer coerces: hydrating a stored row on a node that
    lacks a custom type must keep the type, or the next update writes
    ``observation`` back over it.
    """
    if memory_type is None:
        return None
    if validate_memory_type(memory_type):
        return canonicalize_memory_type(memory_type)
    # Inline replace() barriers: CodeQL does not follow the try-import/fallback
    # sanitizer used elsewhere in this module (alert 641).
    safe_type = str(memory_type).replace('\r', '').replace('\n', '').replace('\x1b', '')
    logging.getLogger(__name__).warning(
        "Invalid memory_type '%s'. Valid types: %s... Defaulting to 'observation'.",
        safe_type,
        ', '.join(get_all_types()[:5]),
    )
    return "observation"


def get_parent_type(subtype: str) -> Optional[str]:
    """
    Get the parent base type for a subtype. Returns itself if already a base type.

    Args:
        subtype: The subtype (or base type) to look up

    Returns:
        Parent base type string, or None if subtype is invalid

    Examples:
        >>> get_parent_type("code_edit")  # Subtype
        'observation'
        >>> get_parent_type("observation")  # Base type returns itself
        'observation'
        >>> get_parent_type("invalid")
        None
    """
    global _PARENT_TYPE_MAP_CACHE

    _refresh_overlay()
    if _PARENT_TYPE_MAP_CACHE is None:
        # Build reverse lookup map: subtype → parent
        _PARENT_TYPE_MAP_CACHE = {}

        # Use merged taxonomy instead of TAXONOMY
        taxonomy = _get_merged_taxonomy()

        # Base types (both built-in and custom) map to themselves
        for base_type in taxonomy.keys():
            _PARENT_TYPE_MAP_CACHE[base_type] = base_type

        # Subtypes map to their parent
        for base_type, subtypes in taxonomy.items():
            for st in subtypes:
                _PARENT_TYPE_MAP_CACHE[st] = base_type

    # Return cached lookup result
    return _PARENT_TYPE_MAP_CACHE.get(canonicalize_memory_type(subtype))


def get_all_types() -> List[str]:
    """
    Get flattened list of all valid memory types (base + subtypes).

    Returns:
        List of all type strings in the ontology

    Examples:
        >>> types = get_all_types()
        >>> "observation" in types
        True
        >>> "code_edit" in types
        True
        >>> len(types)  # 12 base + 76 subtypes (88 built-in, more with custom types)
        88
    """
    global _ALL_TYPES_CACHE

    _refresh_overlay()
    # Initialize cache on first access
    if _ALL_TYPES_CACHE is None:
        # Use merged taxonomy instead of TAXONOMY
        taxonomy = _get_merged_taxonomy()

        # Get all base types from merged taxonomy (includes custom base types)
        all_types = list(taxonomy.keys())

        # Add all subtypes
        for subtypes in taxonomy.values():
            all_types.extend(subtypes)

        _ALL_TYPES_CACHE = all_types

    # Return copy to prevent mutation of cached list
    return _ALL_TYPES_CACHE.copy()


def validate_relationship(rel_type: str) -> bool:
    """
    Validate if a relationship type is in the allowed list.

    Args:
        rel_type: The relationship type string to validate

    Returns:
        True if relationship type is valid, False otherwise

    Examples:
        >>> validate_relationship("causes")
        True
        >>> validate_relationship("fixes")
        True
        >>> validate_relationship("invalid_rel")
        False
    """
    return isinstance(rel_type, str) and rel_type in _get_merged_relationships()


def is_allowed_pair(rel_type: str, source_parent: Optional[str], target_parent: Optional[str]) -> bool:
    """
    Check a relationship against the source → target pairs in its valid_patterns.

    Parents are base types (resolve subtypes first). "any" matches every parent,
    including an unknown one (None); a named type never matches None.

    Examples:
        >>> is_allowed_pair("fixes", "learning", "error")
        True
        >>> is_allowed_pair("fixes", "observation", "error")
        False
        >>> is_allowed_pair("related", None, None)
        True
    """
    global _ALLOWED_PAIRS_CACHE

    relationships = _get_merged_relationships()  # refreshes the overlay first
    if _ALLOWED_PAIRS_CACHE is None:
        _ALLOWED_PAIRS_CACHE = {
            name: {parse_pattern(pattern) for pattern in spec["valid_patterns"]}
            for name, spec in relationships.items()
        }

    pairs = _ALLOWED_PAIRS_CACHE.get(rel_type, set())
    return any(
        src in ("any", source_parent) and tgt in ("any", target_parent)
        for src, tgt in pairs
    )


def is_symmetric_relationship(rel_type: str) -> bool:
    """
    Determine if a relationship type is symmetric (bidirectional).

    Symmetric relationships work the same in both directions:
    - related: A related to B implies B related to A
    - contradicts: A contradicts B implies B contradicts A

    Asymmetric relationships have directionality:
    - causes: A causes B does NOT imply B causes A
    - fixes: A fixes B does NOT imply B fixes A
    - supports: A supports B does NOT imply B supports A
    - follows: A follows B does NOT imply B follows A

    Args:
        rel_type: The relationship type string to check

    Returns:
        True if symmetric (bidirectional storage correct), False if asymmetric

    Examples:
        >>> is_symmetric_relationship("related")
        True
        >>> is_symmetric_relationship("causes")
        False
        >>> is_symmetric_relationship("contradicts")
        True

    Raises:
        ValueError: If rel_type is not a valid relationship type
    """
    # Validate input first
    if not validate_relationship(rel_type):
        raise ValueError(f"Invalid relationship type: '{rel_type}'")

    return _get_merged_relationships()[rel_type].get("symmetric", False)


def canonicalize_entity_name(name: str) -> str:
    """Normalize whitespace on an entity display/canonical name while preserving case."""
    if not isinstance(name, str):
        return ""
    return name.strip()


def canonicalize_entity_alias_key(alias: str) -> str:
    """Return the canonical lookup key for an entity alias (stripped and lowercased)."""
    if not isinstance(alias, str):
        return ""
    return alias.strip().lower()


def is_valid_entity_name(name: str) -> bool:
    """Check whether an entity name or alias is a valid non-empty single-line string."""
    if not isinstance(name, str):
        return False
    stripped = name.strip()
    if not stripped or len(stripped) > 200:
        return False
    return not any(ch in stripped for ch in ("\r", "\n", "\x1b", "\x00"))


def entity_alias_targets(entries: dict) -> Dict[str, str]:
    """Validate overlay rows and return their immediate alias targets."""
    targets = {}
    for key, spec in entries.items():
        if not isinstance(key, str) or not isinstance(spec, dict):
            continue
        alias = canonicalize_entity_alias_key(key)
        target = canonicalize_entity_name(spec.get("canonical", ""))
        if is_valid_entity_name(alias) and is_valid_entity_name(target):
            targets[alias] = target
    return targets


def resolve_alias_target(
    alias: str, target: str, targets: Dict[str, str], *, break_cycles: bool = False
) -> str:
    """Reject local cycles; resolve synced cycles to their smallest lowercase key."""
    path = [alias.lower()]
    seen = {path[0]: 0}
    while target.lower() not in seen:
        key = target.lower()
        if key not in targets:
            return target
        seen[key] = len(path)
        path.append(key)
        target = targets[key]
    if break_cycles:
        return min(path[seen[target.lower()]:])
    raise ValueError(f"Circular entity alias: '{alias}'")


def get_entity_aliases() -> Dict[str, str]:
    """Return alias -> terminal name, deterministically collapsing synced cycles."""
    global _ENTITY_ALIASES_CACHE
    _refresh_overlay()
    if _ENTITY_ALIASES_CACHE is None:
        targets = entity_alias_targets(_OVERLAY_ENTITY_ALIASES)
        resolved = {}
        for alias, target in targets.items():
            resolved[alias] = resolve_alias_target(alias, target, targets, break_cycles=True)
        _ENTITY_ALIASES_CACHE = resolved
    return dict(_ENTITY_ALIASES_CACHE)


def resolve_entity_alias(name: str) -> str:
    """Resolve an entity name through registered aliases, returning canonical name or original."""
    if not isinstance(name, str):
        return name
    stripped = name.strip()
    if not stripped:
        return name
    return get_entity_aliases().get(stripped.lower(), stripped)


def _alias_surface_forms(alias: str) -> List[str]:
    spec = _OVERLAY_ENTITY_ALIASES.get(alias, {})
    display = spec.get("display_alias") if isinstance(spec, dict) else None
    if isinstance(display, str) and display.strip():
        return [display.strip(), alias]
    return [alias]


def get_aliases_for_entity(name: str) -> List[str]:
    """Return distinct surface forms: terminal name, input, and registered aliases."""
    if not isinstance(name, str) or not name.strip():
        return []
    aliases = get_entity_aliases()
    canonical = resolve_entity_alias(name)
    forms = [canonical]
    if name.strip().lower() != canonical.lower():
        forms.append(name.strip())
    for alias, target in aliases.items():
        if target.lower() == canonical.lower():
            forms.extend(_alias_surface_forms(alias))
    return list(dict.fromkeys(forms))


class MemoryTypeOntology:
    """
    Memory Type Ontology - Formal type system for knowledge graph classification.

    Provides controlled vocabulary, validation, and type hierarchy management
    for semantic memory classification. Binds directly to the module-level ontology
    functions for zero-overhead, backwards-compatible functional access.
    """

    validate_memory_type = staticmethod(validate_memory_type)
    get_parent_type = staticmethod(get_parent_type)
    get_all_types = staticmethod(get_all_types)
    get_base_types = staticmethod(get_base_types)
    validate_relationship = staticmethod(validate_relationship)
    is_symmetric_relationship = staticmethod(is_symmetric_relationship)
