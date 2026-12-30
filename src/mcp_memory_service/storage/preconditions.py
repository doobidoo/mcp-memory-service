"""Preconditions for conditional metadata updates (``if_metadata``).

A conditional update applies only if named metadata fields still hold the
values the caller expects. The comparison is by equality, on top-level keys
of the memory's custom metadata, and it is evaluated inside the UPDATE
statement so the check and the write are one step on this node.
"""

import json
import math
from typing import Any, Dict, List, Optional, Tuple

PRECONDITION_FAILED = "precondition_failed"

UNSUPPORTED_MESSAGE = (
    "Conditional update (if_metadata) is not supported on this storage backend"
)

MAX_KEYS = 20

_FAILURE_PREFIX = "Precondition failed: "


def _invalid_key(key: Any) -> Optional[str]:
    if not isinstance(key, str) or not key:
        return "if_metadata keys must be non-empty strings"
    if '"' in key or "\\" in key:
        return f"if_metadata key {key!r} must not contain quotes or backslashes"
    return None


def _invalid_value(key: str, value: Any) -> Optional[str]:
    if value is not None and not isinstance(value, (bool, str, int, float)):
        return (
            f"if_metadata value for {key!r} must be a string, number, boolean or null "
            "(null means the key is absent)"
        )
    if isinstance(value, float) and not math.isfinite(value):
        return f"if_metadata value for {key!r} must be a finite number"
    return None


def validate_if_metadata(if_metadata: Any) -> Optional[str]:
    """Return an error message for a malformed precondition, or None if it is usable."""
    if not isinstance(if_metadata, dict):
        return "if_metadata must be an object of metadata keys and expected values"
    if not if_metadata:
        return "if_metadata must name at least one metadata key"
    if len(if_metadata) > MAX_KEYS:
        return f"if_metadata accepts at most {MAX_KEYS} keys"
    for key, value in if_metadata.items():
        invalid = _invalid_key(key) or _invalid_value(key, value)
        if invalid:
            return invalid
    return None


def precondition_sql(if_metadata: Dict[str, Any], column: str = "metadata") -> Tuple[str, List[Any]]:
    """SQLite ``AND ...`` clauses, and their parameters, for a validated precondition.

    Types are compared strictly: ``True`` does not match a stored ``1`` and
    ``"1"`` does not match ``1``. ``None`` matches a key that is absent or JSON
    null. Metadata that is empty or not valid JSON has no keys.
    """
    json_type = f"CASE WHEN json_valid({column}) THEN json_type({column}, ?) END"
    json_value = f"CASE WHEN json_valid({column}) THEN json_extract({column}, ?) END"
    clauses: List[str] = []
    params: List[Any] = []
    for key, expected in if_metadata.items():
        path = f'$."{key}"'
        if expected is None:
            clauses.append(f" AND (({json_type}) IS NULL OR ({json_type}) = 'null')")
            params.extend([path, path])
        elif isinstance(expected, bool):
            clauses.append(f" AND ({json_type}) = ?")
            params.extend([path, "true" if expected else "false"])
        elif isinstance(expected, (int, float)):
            clauses.append(f" AND ({json_type}) IN ('integer', 'real') AND ({json_value}) = ?")
            params.extend([path, path, expected])
        else:
            clauses.append(f" AND ({json_type}) = 'text' AND ({json_value}) = ?")
            params.extend([path, path, expected])
    return "".join(clauses), params


def current_values(if_metadata: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """The stored values of the compared keys (``None`` for an absent key)."""
    return {key: metadata.get(key) for key in if_metadata}


def failure_message(current: Dict[str, Any]) -> str:
    """Storage-level message for a failed precondition, carrying the current values."""
    return _FAILURE_PREFIX + json.dumps({"current": current}, sort_keys=True, default=str)


def parse_failure(message: Any) -> Optional[Dict[str, Any]]:
    """The current values from a :func:`failure_message`, or None for any other message."""
    if not isinstance(message, str) or not message.startswith(_FAILURE_PREFIX):
        return None
    try:
        payload = json.loads(message[len(_FAILURE_PREFIX):])
    except ValueError:
        return None
    current = payload.get("current") if isinstance(payload, dict) else None
    return current if isinstance(current, dict) else None
