"""Where a memory came from, recorded by the server (#2333).

The origin is kept in the memory's metadata under a reserved key, so it travels
through every backend and through sync. It says which path a write took, not
who wrote the text: ``direct`` is any store call by a client, and the server
cannot tell whether a person or an agent was behind it.
"""

import re
from typing import Any, Dict, Mapping, Optional

ORIGIN_KEY = "write_origin"

DIRECT = "direct"
HARVEST = "harvest"
DOCUMENT = "document"
IMPORT = "import"
CONSOLIDATION = "consolidation"
UNKNOWN = "unknown"

_RECORDED = frozenset({DIRECT, HARVEST, DOCUMENT, IMPORT, CONSOLIDATION})
# metadata.source values that extraction wrote before the origin was recorded.
_EXTRACTED_SOURCES = frozenset({"harvest", "auto_capture"})

# A line that would read as an origin line. Every character that shows
# as a line break counts, and so does decoration such as "**Origin:**" or "2. Origin:".
_BREAKS = r"\r\v\f\x1c-\x1e\x85\u2028\u2029"
_FILLER = rf"(?:(?![\n{_BREAKS}])[\W_])"
_ORIGIN_LINE = re.compile(
    rf"(^|[{_BREAKS}])({_FILLER}*(?:\d+{_FILLER}+)?origin{_FILLER}*:)",
    re.IGNORECASE | re.MULTILINE,
)


def without_origin(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Copy of metadata a client sent, without the key only the server sets."""
    return {k: v for k, v in (metadata or {}).items() if k != ORIGIN_KEY}


def with_origin(metadata: Optional[Mapping[str, Any]], origin: Optional[str]) -> Dict[str, Any]:
    """Copy of ``metadata`` that records ``origin`` and no other claim."""
    stamped = without_origin(metadata)
    if origin in _RECORDED:
        stamped[ORIGIN_KEY] = origin
    return stamped


def client_origin(metadata: Optional[Mapping[str, Any]]) -> str:
    """Origin of a REST store call.

    A node that uses this server as its storage harvests and imports through
    the same call, so it may say that a write was not direct. Nothing it sends
    can turn another origin into ``direct``.
    """
    claimed = (metadata or {}).get(ORIGIN_KEY)
    return claimed if isinstance(claimed, str) and claimed in _RECORDED else DIRECT


def origin_of(memory: Mapping[str, Any]) -> str:
    """Origin of a memory dict, whether its metadata is nested or flattened.

    Memory.to_dict() flattens and always sets ``tags_str`` itself. There a
    "metadata" key is one the client nested inside its own metadata, so it must
    not be read. MemoryService returns the metadata nested.
    """
    fields = memory if "tags_str" in memory else memory.get("metadata")
    if not isinstance(fields, Mapping):
        return UNKNOWN
    origin = fields.get(ORIGIN_KEY)
    if isinstance(origin, str) and origin in _RECORDED:
        return origin
    source = fields.get("source")
    if isinstance(source, str) and source in _EXTRACTED_SOURCES:
        return HARVEST
    return UNKNOWN


def origin_label(memory: Mapping[str, Any]) -> str:
    """The origin as shown to an agent."""
    origin = origin_of(memory)
    if origin == DIRECT:
        return origin
    return f"{origin} ({'not recorded' if origin == UNKNOWN else 'not a direct write'})"


def neutralize_origin_lines(text: str) -> str:
    """Mark lines of client text that would pass for the server's origin line."""
    return _ORIGIN_LINE.sub(r"\1| \2", text or "")
