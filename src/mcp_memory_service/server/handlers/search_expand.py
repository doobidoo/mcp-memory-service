"""Graph expansion for memory_search: typed neighbours with each hit (#2162).

Every other stage of memory_search narrows what retrieval selected. This one
adds memories the search did not select, so a neighbour is shown only if the
search itself would have been allowed to return it: same store, same agent
filter, same supersession and as_of rules, and no memory that is still waiting
for its embedding. The walk goes hop by hop and
continues only from neighbours that passed, so nothing is reached through a
memory the caller may not see.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from ...models.ontology import is_symmetric_relationship
from ...utils.time_parser import parse_as_of

if TYPE_CHECKING:
    from ...models.memory import Memory
    from ...storage.base import MemoryStorage

MAX_RELATED_PER_HIT = 5
# ponytail: fixed cap on neighbours looked up per hit, so a hub whose edges are
# mostly filtered out cannot turn one search into thousands of lookups. Make it
# a parameter if a real graph needs more.
MAX_CANDIDATES_PER_HIT = 50
EXCERPT_CHARS = 160

# shares_entity is auto-linked for every pair of memories mentioning the same
# entity and would drown the typed edges. (has_entity is never returned: its
# target is an entity name, not a memory.)
_SKIPPED_RELATIONSHIPS = ("shares_entity",)


@dataclass
class _Scope:
    """What the calling search was allowed to see."""

    storage: "MemoryStorage"
    graph: Any
    store: Optional[str]
    agent_id: Optional[str]
    as_of: Optional[float]
    include_superseded: bool
    cache: Dict[str, Optional[dict]] = field(default_factory=dict)


def parse_expand_hops(arguments: dict) -> int:
    value = arguments.get("expand_hops", 0)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2:
        raise ValueError("expand_hops must be 0, 1 or 2")
    return value


async def _build_scope(
    storage: "MemoryStorage", arguments: dict
) -> Tuple[Optional[_Scope], Optional[str]]:
    from .graph import get_graph_storage  # inline import

    graph = await get_graph_storage()
    if graph is None or not hasattr(graph, "get_incident_edges"):
        return None, (
            "Error: expand_hops is not available on this storage backend "
            "(it needs the SQLite graph: sqlite_vec or hybrid)."
        )
    # Same resolution as the search itself: no store means "default". Every
    # backend confines get_by_hash to the store (#2120), so a neighbour from
    # another store comes back missing.
    store = arguments.get("store", "default")
    if store == "all":
        store = None
    as_of = arguments.get("as_of")
    return _Scope(
        storage=storage,
        graph=graph,
        store=store,
        agent_id=arguments.get("agent_id") or None,
        as_of=parse_as_of(as_of) if as_of is not None else None,
        include_superseded=bool(arguments.get("include_superseded", False)),
    ), None


def _agent_may_read(agent_id: Optional[str], memory: "Memory") -> bool:
    if agent_id is None:
        return True
    return memory.agent_id == agent_id or f"agent:{agent_id}" in (memory.tags or [])


async def _is_superseded(scope: _Scope, memory: "Memory") -> bool:
    """Superseded at the moment the search looks at (now, or as_of)."""
    content_hash = memory.content_hash
    mapping = await scope.storage._get_supersession_map([content_hash], store=scope.store)
    # Milvus stores the pointer in metadata without a replacement timestamp.
    superseded_by, superseded_at = mapping.get(
        content_hash, ((memory.metadata or {}).get("superseded_by"), None)
    )
    if not superseded_by:
        return False
    return scope.as_of is None or superseded_at is None or superseded_at <= scope.as_of


async def _load_visible(scope: _Scope, content_hash: str) -> Optional[dict]:
    memory = await scope.storage.get_by_hash(content_hash, store=scope.store)
    if memory is None or not _agent_may_read(scope.agent_id, memory):
        return None
    created_at = memory.created_at
    if scope.as_of is not None and created_at is not None and created_at > scope.as_of:
        return None
    superseded = await _is_superseded(scope, memory)
    if superseded and not scope.include_superseded:
        return None
    return {"content": memory.content, "superseded": superseded}


async def _visible(scope: _Scope, content_hash: str) -> Optional[dict]:
    """The neighbour as the search could have returned it, or None."""
    if content_hash not in scope.cache:
        scope.cache[content_hash] = await _load_visible(scope, content_hash)
    return scope.cache[content_hash]


def _candidates(
    edges: List[dict], frontier: set, seen: set
) -> Iterator[Tuple[str, str, str, str]]:
    """(via, neighbour, relationship, direction) for each unseen far end.

    Typed edges (fixes, causes, contradicts, ...) come before the generic
    ``related``, then the stronger edge first. With five slots per hit a hub's
    similarity links must not push out the edges that say something.
    """
    ranked = sorted(
        edges,
        key=lambda e: (e["relationship_type"] != "related", e.get("similarity") or 0.0),
        reverse=True,
    )
    for edge in ranked:
        relationship = edge["relationship_type"]
        outgoing = edge["source"] in frontier
        via, other = (
            (edge["source"], edge["target"]) if outgoing
            else (edge["target"], edge["source"])
        )
        if other in seen:
            continue
        direction = "outgoing" if outgoing else "incoming"
        if is_symmetric_relationship(relationship):
            direction = "both"
        yield via, other, relationship, direction


async def _related_for(scope: _Scope, hit_hash: str, hops: int) -> List[dict]:
    related: List[dict] = []
    seen = {hit_hash}
    frontier = [hit_hash]
    budget = MAX_CANDIDATES_PER_HIT
    for hop in range(1, hops + 1):
        # Nothing left to fill or to spend: do not read the next hop's edges.
        if len(related) >= MAX_RELATED_PER_HIT or budget <= 0:
            return related
        edges = await scope.graph.get_incident_edges(
            frontier, as_of=scope.as_of, exclude_types=_SKIPPED_RELATIONSHIPS
        )
        reached = []
        for via, other, relationship, direction in _candidates(edges, set(frontier), seen):
            if len(related) >= MAX_RELATED_PER_HIT or budget <= 0:
                return related
            budget -= 1
            seen.add(other)
            visible = await _visible(scope, other)
            if visible is None:
                continue
            related.append({
                "hash": other,
                "relationship": relationship,
                "direction": direction,
                "hop": hop,
                "via": via if hop > 1 else None,
                "superseded": visible["superseded"],
                "content": visible["content"],
            })
            reached.append(other)
        frontier = reached
        if not frontier:
            break
    return related


def _excerpt(content: str) -> str:
    text = " ".join((content or "").split())
    return text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS].rstrip() + "..."


async def attach_related(
    storage: "MemoryStorage", arguments: dict, memories: List[dict], may_truncate: bool = False
) -> Optional[str]:
    """Add a ``related`` list to each hit when expand_hops asks for it.

    Returns a user-facing error string, or None. With expand_hops absent or 0
    the memories are left untouched.

    ``may_truncate``: the response is cut to max_response_chars afterwards and
    may drop any hit. Then every entry carries its own excerpt and none is
    marked as also in the results, because the hit or the earlier entry it
    would point to may not be shown.
    """
    try:
        hops = parse_expand_hops(arguments)
    except ValueError as e:
        return f"Error: {e}"
    if hops == 0 or not memories:
        return None
    scope, error = await _build_scope(storage, arguments)
    if error:
        return error

    hit_hashes = set() if may_truncate else {m.get("content_hash") for m in memories}
    excerpted = set(hit_hashes)
    for memory in memories:
        if not memory.get("content_hash"):
            continue
        entries = await _related_for(scope, memory["content_hash"], hops)
        for entry in entries:
            content = entry.pop("content")
            entry["in_results"] = entry["hash"] in hit_hashes
            # One excerpt per neighbour per response; a hit already shows its content.
            if may_truncate or entry["hash"] not in excerpted:
                entry["excerpt"] = _excerpt(content)
                excerpted.add(entry["hash"])
        memory["related"] = entries
    return None


def _format_entry(entry: dict) -> str:
    line = f"{entry['relationship']} ({entry['direction']}) {entry['hash']}"
    if entry.get("superseded"):
        line += " [superseded]"
    if entry.get("in_results"):
        line += " [also in results]"
    if entry.get("via"):
        line += f", hop {entry['hop']} via {entry['via']}"
    if entry.get("excerpt"):
        line += f": {entry['excerpt']}"
    return line


def format_related(memory: dict) -> str:
    """Text block for a hit's neighbours; empty when there are none."""
    related = memory.get("related")
    if not related:
        return ""
    lines = [f"   Related ({len(related)}):"]
    lines.extend(f"   - {_format_entry(entry)}" for entry in related)
    return "\n" + "\n".join(lines)
