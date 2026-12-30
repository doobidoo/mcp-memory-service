"""Preconditions for conditional metadata updates (``if_metadata``).

A conditional update applies only if named metadata fields still hold the
values the caller expects. The comparison is by equality, on top-level keys
of the memory's custom metadata. The storage evaluates it under the write lock
it holds for the update, so the check and the write are one step on this node.
"""

import json
import math
from typing import Any, Dict, Optional

PRECONDITION_FAILED = "precondition_failed"

UNSUPPORTED_MESSAGE = (
    "Conditional update (if_metadata) is not supported on this storage backend"
)

MAX_KEYS = 20

_FAILURE_PREFIX = "Precondition failed: "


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
        if not isinstance(key, str) or not key:
            return "if_metadata keys must be non-empty strings"
        invalid = _invalid_value(key, value)
        if invalid:
            return invalid
    return None


def _matches(stored: Any, expected: Any) -> bool:
    """Equality without Python's ``True == 1``; ``None`` equals only ``None``."""
    return stored == expected and isinstance(stored, bool) == isinstance(expected, bool)


def precondition_holds(if_metadata: Dict[str, Any], metadata: Dict[str, Any]) -> bool:
    """Whether the stored metadata satisfies a validated precondition.

    Types are compared strictly: ``True`` does not match a stored ``1`` and
    ``"1"`` does not match ``1``. ``None`` matches a key that is absent or JSON
    null. The caller must hold the write lock from reading ``metadata`` until
    the update is written.
    """
    return all(
        _matches(metadata.get(key), expected) for key, expected in if_metadata.items()
    )


def current_values(
    if_metadata: Dict[str, Any], metadata: Dict[str, Any]
) -> Dict[str, Any]:
    """The stored values of the compared keys (``None`` for an absent key).

    NaN and infinities, which are not valid JSON, are reported as strings.
    """
    stored = json.dumps({key: metadata.get(key) for key in if_metadata})
    return json.loads(stored, parse_constant=str)


def failure_message(current: Dict[str, Any]) -> str:
    """Storage-level message for a failed precondition, carrying the current values."""
    return _FAILURE_PREFIX + json.dumps(
        {"current": current}, sort_keys=True, default=str
    )


def parse_failure(message: Any) -> Optional[Dict[str, Any]]:
    """The values from a :func:`failure_message`, or None for any other message."""
    if not isinstance(message, str) or not message.startswith(_FAILURE_PREFIX):
        return None
    try:
        payload = json.loads(message[len(_FAILURE_PREFIX) :])
    except ValueError:
        return None
    current = payload.get("current") if isinstance(payload, dict) else None
    return current if isinstance(current, dict) else None
