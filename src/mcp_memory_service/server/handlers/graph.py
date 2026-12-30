# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Graph traversal handler functions for MCP server.

Provides graph database operations including:
- find_connected_memories: Multi-hop connection discovery
- find_shortest_path: Path finding between memories
- get_memory_subgraph: Subgraph extraction for visualization
"""

import json
import logging
import traceback
from typing import Any, Dict, List, Optional, Set, Tuple

from mcp import types
from ...models.ontology import SEARCH_HIDDEN_TYPES
from ...scoring import composite_score, score_components
from ...storage.graph import GraphStorage, normalize_entity_id
from ...storage.mixins.retrieve import _MAX_TAGS_FOR_SEARCH
from ...models.applicability import (
    CONTEXT_MISSING,
    MATCHES,
    MISMATCHES,
    NAMESPACE,
    UNKNOWN,
    ApplicabilityError,
    build_observation,
    evaluate,
    validate_facts,
)
from ...config import SQLITE_VEC_PATH, STORAGE_BACKEND

logger = logging.getLogger(__name__)


from ...compat import _sanitize_log_value

async def get_graph_storage() -> Optional[GraphStorage]:
    """
    Get graph storage instance if available.

    Graph operations are available for SQLite-based backends
    (sqlite_vec and hybrid) and Milvus backend. Cloudflare backend
    does not support graph traversal unless MCP_GRAPH_BACKEND=hydradb,
    which stores the association graph in HydraDB for any memory backend.

    Returns:
        GraphStorage, MilvusGraphStorage, or HydraDBGraphStorage, or None
    """
    from ...config import GRAPH_BACKEND

    if GRAPH_BACKEND == "hydradb":
        try:
            from ...storage.hydradb_graph import open_hydradb_graph
            return await open_hydradb_graph()
        except Exception as exc:
            logger.error(
                "Failed to initialize HydraDBGraphStorage: %s",
                _sanitize_log_value(exc),
            )
            return None

    if STORAGE_BACKEND in ['sqlite_vec', 'hybrid']:
        try:
            return GraphStorage(SQLITE_VEC_PATH)
        except Exception as e:
            logger.error("Failed to initialize GraphStorage: %s", _sanitize_log_value(str(e)))
            return None
    elif STORAGE_BACKEND == 'milvus':
        try:
            from ...storage.milvus_graph import MilvusGraphStorage
            from ...config import MILVUS_URI, MILVUS_TOKEN, MILVUS_COLLECTION_NAME
            gs = MilvusGraphStorage(
                uri=MILVUS_URI,
                token=MILVUS_TOKEN,
                collection_name=MILVUS_COLLECTION_NAME,
            )
            # Async init to avoid blocking the event loop.
            await gs.initialize()
            return gs
        except Exception as e:
            logger.error("Failed to initialize MilvusGraphStorage: %s", _sanitize_log_value(str(e)))
            return None
    return None


# Every action handle_memory_graph accepts. The tool schema enum in
# tools/registry.py and the write-scope gate in server_impl.py both derive
# from these lists — tests/web/api/test_transport_consistency.py pins the
# three against each other so they cannot drift again.
GRAPH_ACTIONS = [
    "connected", "path", "subgraph", "extract_entities", "record_evidence",
    "infer", "suggest", "abduct", "list_entities", "entity_profile",
]

# Actions that write. extract_entities stores entity links
# (GHSA-2mw6-h564-86wv); record_evidence stores an observation on an edge.
# Both this set and GRAPH_READ_ACTIONS are spelled out in full. The read set
# used to be "every action except extract_entities", which took each new
# action by default, so a write action landed in it by itself.
GRAPH_WRITE_ACTIONS = frozenset({"extract_entities", "record_evidence"})

# Actions that only read the graph.
GRAPH_READ_ACTIONS = (
    "connected", "path", "subgraph", "infer", "suggest", "abduct",
    "list_entities", "entity_profile",
)


async def handle_memory_graph(server, arguments: dict) -> List[types.TextContent]:
    """Unified handler for graph operations."""
    action = arguments.get("action")

    if not action:
        return [types.TextContent(type="text", text="Error: action parameter is required")]

    # Validate action
    valid_actions = GRAPH_ACTIONS
    if action not in valid_actions:
        return [types.TextContent(
            type="text",
            text=f"Error: Invalid action '{action}'. Must be one of: {', '.join(valid_actions)}"
        )]

    try:
        # Route to appropriate handler based on action
        if action == "connected":
            # Find connected memories
            hash_val = arguments.get("hash")
            if not hash_val:
                return [types.TextContent(type="text", text="Error: hash is required for 'connected' action")]

            return await handle_find_connected_memories(server, {
                "hash": hash_val,
                "max_hops": arguments.get("max_hops", 2),
                "rel_type": arguments.get("rel_type"),
                "direction": arguments.get("direction", "both"),
                # Issue #1724: forward the point-in-time bound — dropping it
                # here silently disabled as_of for the memory_graph tool.
                "as_of": arguments.get("as_of"),
            })

        elif action == "path":
            # Find shortest path
            hash1 = arguments.get("hash1")
            hash2 = arguments.get("hash2")
            if not hash1 or not hash2:
                return [types.TextContent(type="text", text="Error: hash1 and hash2 are required for 'path' action")]

            return await handle_find_shortest_path(server, {
                "hash1": hash1,
                "hash2": hash2,
                "max_depth": arguments.get("max_depth", 5),
                "rel_type": arguments.get("rel_type"),
            })

        elif action == "subgraph":
            # Get memory subgraph
            hash_val = arguments.get("hash")
            if not hash_val:
                return [types.TextContent(type="text", text="Error: hash is required for 'subgraph' action")]

            return await handle_get_memory_subgraph(server, {
                "hash": hash_val,
                "radius": arguments.get("radius", 2),
                "rel_type": arguments.get("rel_type"),
            })

        elif action == "extract_entities":
            # Manual entity extraction for a specific memory
            hash_val = arguments.get("hash")
            if not hash_val:
                return [types.TextContent(type="text", text="Error: hash is required for 'extract_entities' action")]

            from mcp_memory_service.reasoning.entities import EntityExtractor

            storage = server.storage
            # Resolve graph storage the way every other action in this module
            # does. The previous `storage.graph` check could never pass: no
            # storage class assigns that attribute (Issue #219).
            graph = await get_graph_storage()
            if not graph:
                return [types.TextContent(type="text", text="Error: graph storage required for entity extraction")]
            # get_by_hash is the O(1) hash lookup; retrieve() is semantic search
            # over a query string and returns a list of MemoryQueryResult.
            mem = await storage.get_by_hash(hash_val)
            if not mem:
                return [types.TextContent(type="text", text=f"Memory {hash_val} not found")]

            extractor = EntityExtractor(
                domain_extractors=EntityExtractor.get_domain_extractors()
            )
            content = mem.content or ""
            metadata = dict(mem.metadata or {})
            # tags is a top-level Memory attribute, metadata is the custom-key
            # dict — merge so the extractor's metadata-tag branch fires (#218).
            merged_tags = list(dict.fromkeys([*metadata.get('tags', []), *(mem.tags or [])]))
            if merged_tags:
                metadata['tags'] = merged_tags
            entities = extractor.extract_entities(content, metadata)

            stored = 0
            for ent in entities:
                ok = await graph.store_entity_link(hash_val, ent.name, ent.entity_type)
                if ok:
                    stored += 1

            result = {
                "hash": hash_val,
                "entities_found": len(entities),
                "entities_stored": stored,
                "entities": [{"name": e.name, "type": e.entity_type, "source": e.source} for e in entities]
            }
            return [types.TextContent(type="text", text=json.dumps(result, indent=2))]

        elif action == "record_evidence":
            return await handle_record_evidence(server, arguments)

        elif action == "infer":
            return await handle_infer(arguments)

        elif action == "suggest":
            return await handle_suggest(arguments)

        elif action == "abduct":
            return await handle_abduct(arguments)

        elif action == "list_entities":
            try:
                limit = int(arguments.get("limit", 50))
            except (ValueError, TypeError):
                limit = 50
            graph = await get_graph_storage()
            if not graph:
                return [types.TextContent(type="text", text=json.dumps({"error": "graph storage not available"}))]
            entities = await graph.list_entities(limit=limit)
            return [types.TextContent(type="text", text=json.dumps({"entities": entities, "total": len(entities)}))]

        elif action == "entity_profile":
            entity_name = arguments.get("entity_name", "")
            if not entity_name:
                return [types.TextContent(type="text", text=json.dumps({"error": "entity_name required"}))]
            graph = await get_graph_storage()
            if not graph:
                return [types.TextContent(type="text", text=json.dumps({"error": "graph storage not available"}))]
            profile = await graph.get_entity_profile(entity_name)
            if not profile:
                return [types.TextContent(type="text", text=json.dumps({"error": f"entity '{entity_name}' not found"}))]
            memory_hashes = await graph.find_memories_by_entity(entity_name, limit=20)
            profile["memory_hashes"] = memory_hashes
            return [types.TextContent(type="text", text=json.dumps(profile))]

        else:
            # Should never reach here due to validation above
            return [types.TextContent(type="text", text=f"Error: Unknown action '{action}'")]

    except Exception as e:
        error_msg = f"Error in memory_graph action '{_sanitize_log_value(action)}': {str(e)}"
        logger.error("%s\n%s", _sanitize_log_value(error_msg), _sanitize_log_value(traceback.format_exc()))
        return [types.TextContent(type="text", text=error_msg)]


async def handle_infer(arguments: dict) -> List[types.TextContent]:
    """Handle infer action: find transitive relationships."""
    graph = await get_graph_storage()
    if graph is None:
        return [types.TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
            "inferred": []
        }, indent=2))]

    from ...reasoning.inference import SemanticReasoner
    reasoner = SemanticReasoner(graph)

    rel_type = arguments.get("rel_type", "related")
    max_hops = arguments.get("max_hops", 2)
    decay_factor = arguments.get("decay_factor", 1.0)

    try:
        results = await reasoner.infer_transitive(rel_type, max_hops, decay_factor)
    except ValueError as e:
        return [types.TextContent(type="text", text=json.dumps({
            "success": False,
            "error": str(e),
            "inferred": []
        }, indent=2))]

    return [types.TextContent(type="text", text=json.dumps({
        "success": True,
        "inferred": [
            {"source": src, "target": tgt, "distance": dist, "weight": weight}
            for src, tgt, dist, weight in results
        ],
        "count": len(results)
    }, indent=2))]


async def handle_suggest(arguments: dict) -> List[types.TextContent]:
    """Handle suggest action: suggest potential relationships."""
    graph = await get_graph_storage()
    if graph is None:
        return [types.TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
            "suggestions": []
        }, indent=2))]

    hash_val = arguments.get("hash")
    if not hash_val:
        return [types.TextContent(type="text", text=json.dumps({
            "success": False,
            "error": "Missing required parameter: hash",
            "suggestions": []
        }, indent=2))]

    from ...reasoning.inference import SemanticReasoner
    reasoner = SemanticReasoner(graph)

    suggestions = await reasoner.suggest_relationships(hash_val)
    return [types.TextContent(type="text", text=json.dumps({
        "success": True,
        "suggestions": suggestions,
        "count": len(suggestions)
    }, indent=2))]


async def handle_abduct(arguments: dict) -> List[types.TextContent]:
    """Handle abduct action: find probable causes for an effect."""
    graph = await get_graph_storage()
    if graph is None:
        return [types.TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
            "causes": []
        }, indent=2))]

    hash_val = arguments.get("hash")
    if not hash_val:
        return [types.TextContent(type="text", text=json.dumps({
            "success": False,
            "error": "Missing required parameter: hash",
            "causes": []
        }, indent=2))]

    from ...reasoning.inference import SemanticReasoner
    reasoner = SemanticReasoner(graph)

    max_depth = arguments.get("max_depth", 2)
    causes = await reasoner.abduct(hash_val, max_depth=max_depth)
    return [types.TextContent(type="text", text=json.dumps({
        "success": True,
        "causes": causes,
        "count": len(causes)
    }, indent=2))]


async def handle_find_connected_memories(
    server,
    arguments: dict
) -> List[types.TextContent]:
    """
    Find memories connected to a given memory via associations.

    Performs breadth-first traversal of the association graph up to
    max_hops distance, returning all connected memories with their
    distance from the source.

    Args:
        server: MCP server instance (unused, for handler pattern consistency)
        arguments: Dict with:
            - hash: Content hash of the starting memory
            - max_hops: Maximum number of hops to traverse (default: 2)

    Returns:
        List with single TextContent containing JSON result:
        {
            "success": true,
            "connected": [
                {"hash": "abc123", "distance": 1},
                {"hash": "def456", "distance": 2}
            ],
            "count": 2
        }
        Or error result if graph unavailable or operation fails.
    """
    logger.info("=== EXECUTING FIND_CONNECTED_MEMORIES ===")

    # Get graph storage
    graph = await get_graph_storage()
    if graph is None:
        result = {
            "success": False,
            "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
            "connected": [],
            "count": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    # Validate required parameters
    memory_hash = arguments.get("hash")
    if not memory_hash:
        result = {
            "success": False,
            "error": "Missing required parameter: hash",
            "connected": [],
            "count": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    # Get optional parameters
    max_hops = arguments.get("max_hops", 2)
    rel_type = arguments.get("rel_type")
    direction = arguments.get("direction") or "both"
    as_of = arguments.get("as_of")

    if direction not in ("outgoing", "incoming", "both"):
        result = {
            "success": False,
            "error": f"Invalid direction '{direction}', must be 'outgoing', 'incoming', or 'both'",
            "connected": [],
            "count": 0,
        }
        return [types.TextContent(type="text", text=json.dumps(result, indent=2))]

    try:
        # Parse as_of (issue #1724): point-in-time traversal. Invalid values
        # fail the call rather than silently ignoring the bound.
        as_of_ts = None
        if as_of is not None:
            from ...utils.time_parser import parse_as_of
            try:
                as_of_ts = parse_as_of(as_of)
            except ValueError as e:
                result = {
                    "success": False,
                    "error": f"Invalid as_of value: {e}",
                    "connected": [],
                    "count": 0,
                }
                return [types.TextContent(
                    type="text",
                    text=json.dumps(result, indent=2)
                )]

        # Perform graph traversal
        connected = await graph.find_connected(
            memory_hash,
            max_hops=max_hops,
            relationship_type=rel_type,
            direction=direction,
            as_of=as_of_ts,
        )

        # Format results
        result = {
            "success": True,
            "connected": [
                {"hash": hash_val, "distance": distance}
                for hash_val, distance in connected
            ],
            "count": len(connected)
        }

        logger.info("Found %d connected memories within %s hops", len(connected), _sanitize_log_value(max_hops))

        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    except Exception as e:
        logger.error("Error finding connected memories: %s", _sanitize_log_value(str(e)))
        result = {
            "success": False,
            "error": str(e),
            "connected": [],
            "count": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]


async def handle_find_shortest_path(
    server,
    arguments: dict
) -> List[types.TextContent]:
    """
    Find shortest path between two memories in the association graph.

    Uses breadth-first search to find the shortest sequence of associations
    connecting two memories. Returns null if no path exists.

    Args:
        server: MCP server instance (unused, for handler pattern consistency)
        arguments: Dict with:
            - hash1: Starting memory hash
            - hash2: Target memory hash
            - max_depth: Maximum path length (default: 5)

    Returns:
        List with single TextContent containing JSON result:
        {
            "success": true,
            "path": ["hash1", "intermediate_hash", "hash2"],
            "length": 3
        }
        Or null path if no connection exists.
    """
    logger.info("=== EXECUTING FIND_SHORTEST_PATH ===")

    # Get graph storage
    graph = await get_graph_storage()
    if graph is None:
        result = {
            "success": False,
            "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
            "path": None,
            "length": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    # Validate required parameters
    hash1 = arguments.get("hash1")
    hash2 = arguments.get("hash2")

    if not hash1 or not hash2:
        result = {
            "success": False,
            "error": "Missing required parameters: hash1 and hash2",
            "path": None,
            "length": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    # Get optional parameters
    max_depth = arguments.get("max_depth", 5)
    rel_type = arguments.get("rel_type")
    relationship_types = (
        [rel_type] if isinstance(rel_type, str) and rel_type else (list(rel_type) if rel_type else None)
    )

    try:
        # Find shortest path
        path = await graph.shortest_path(
            hash1, hash2, max_depth=max_depth, relationship_types=relationship_types
        )

        # Format results
        if path is not None:
            path_length = len(path)
            result = {
                "success": True,
                "path": path,
                "length": path_length
            }
            logger.info("Found path of length %s between memories", path_length)
        else:
            result = {
                "success": True,
                "path": None,
                "length": 0,
                "message": "No path found within depth limit"
            }
            logger.info("No path found between %s and %s", _sanitize_log_value(hash1), _sanitize_log_value(hash2))

        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    except Exception as e:
        logger.error("Error finding shortest path: %s", _sanitize_log_value(str(e)))
        result = {
            "success": False,
            "error": str(e),
            "path": None,
            "length": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]


async def handle_get_memory_subgraph(
    server,
    arguments: dict
) -> List[types.TextContent]:
    """
    Get subgraph around a memory for visualization.

    Extracts all nodes and edges within the specified radius for
    graph visualization. Returns nodes (memory hashes) and edges
    (associations with metadata).

    Args:
        server: MCP server instance (unused, for handler pattern consistency)
        arguments: Dict with:
            - hash: Center memory hash
            - radius: Number of hops to include (default: 2)

    Returns:
        List with single TextContent containing JSON result:
        {
            "success": true,
            "nodes": ["hash1", "hash2", "hash3"],
            "edges": [
                {
                    "source": "hash1",
                    "target": "hash2",
                    "similarity": 0.65,
                    "connection_types": ["semantic", "temporal"],
                    "metadata": {}
                }
            ],
            "node_count": 3,
            "edge_count": 2
        }
    """
    logger.info("=== EXECUTING GET_MEMORY_SUBGRAPH ===")

    # Get graph storage
    graph = await get_graph_storage()
    if graph is None:
        result = {
            "success": False,
            "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
            "nodes": [],
            "edges": [],
            "node_count": 0,
            "edge_count": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    # Validate required parameters
    memory_hash = arguments.get("hash")
    if not memory_hash:
        result = {
            "success": False,
            "error": "Missing required parameter: hash",
            "nodes": [],
            "edges": [],
            "node_count": 0,
            "edge_count": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    # Get optional parameters
    radius = arguments.get("radius", 2)
    rel_type = arguments.get("rel_type")

    try:
        # Extract subgraph
        subgraph = await graph.get_subgraph(
            memory_hash, radius=radius, relationship_type=rel_type
        )

        # Format results
        node_count = len(subgraph["nodes"])
        edge_count = len(subgraph["edges"])
        result = {
            "success": True,
            "nodes": subgraph["nodes"],
            "edges": subgraph["edges"],
            "node_count": node_count,
            "edge_count": edge_count
        }

        logger.info("Extracted subgraph: %d nodes, %d edges", node_count, edge_count)

        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]

    except Exception as e:
        logger.error("Error extracting subgraph: %s", _sanitize_log_value(str(e)))
        result = {
            "success": False,
            "error": str(e),
            "nodes": [],
            "edges": [],
            "node_count": 0,
            "edge_count": 0
        }
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]


async def _retrieve_candidates(storage, query: str, n_results: int, tags, store):
    """Thin, forward-compatible wrapper around storage.retrieve().

    Passes ``store`` only if the active backend's ``retrieve`` accepts it, so
    this composes the moment multi-store scoping reaches the retrieve path
    (#62) without breaking on backends that do not yet support it.
    """
    import inspect  # inline import: keep optional dependencies lazy

    kwargs = {"n_results": n_results, "tags": tags}
    try:
        params = inspect.signature(storage.retrieve).parameters
        if store is not None and "store" in params:
            kwargs["store"] = store
    except (TypeError, ValueError):
        pass
    return await storage.retrieve(query, **kwargs)


async def _select_explore_entities(
    graph: Any,
    chunk_pool: List[Dict[str, Any]],
    max_entities: int,
    store: Optional[str] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, set]]:
    """Select entities linked to the highest-relevance retrieved chunks.

    Keep the historical global list as a fallback for stores whose retrieved
    memories have no entity links yet. The knowledge-map builder still leaves
    those fallback entities' chunks empty instead of implying a false link.

    Also return the entity-to-memory links discovered on the way, keyed by
    normalized entity id. Selecting an entity means one of the retrieved chunks
    is linked to it, so the builder needs those links to guarantee that chunk
    ends up among the entity's chunks. Empty for the fallback path, which has
    no retrieved-chunk link to report.
    """
    if not graph or max_entities <= 0:
        return [], {}

    entities = []
    seen = set()
    hashes_by_entity: Dict[str, set] = {}
    ranked_chunks = sorted(
        chunk_pool,
        key=lambda chunk: chunk.get("relevance") or 0.0,
        reverse=True,
    )
    for chunk in ranked_chunks:
        memory_hash = chunk.get("hash")
        if not memory_hash:
            continue
        for name in await graph.get_entities_for_memory(memory_hash, store=store):
            if not name:
                continue
            entity_id = normalize_entity_id(name)
            hashes_by_entity.setdefault(entity_id, set()).add(memory_hash)
            if entity_id in seen:
                continue
            seen.add(entity_id)
            entities.append({"entity_name": name})
            if len(entities) >= max_entities:
                return entities, hashes_by_entity

    if entities:
        return entities, hashes_by_entity
    return await graph.list_entities(limit=max_entities, store=store), {}


def extract_extractive_summary(
    chunks: List[Dict[str, Any]],
    max_sentences: int = 3,
    max_len: int = 150,
) -> str:
    """Extract a deterministic summary from top chunks (first sentence of up to max_sentences chunks)."""
    sentences = []
    for c in chunks[:max_sentences]:
        text = (c.get("content") or "").strip()
        # Take first sentence (split on period)
        first_sent = text.split(". ")[0] if text else ""
        if first_sent and not first_sent.endswith("."):
            first_sent += "."
        sentences.append(first_sent[:max_len])
    return " ".join(s for s in sentences if s)


async def _build_knowledge_map(
    graph, entities_raw, chunk_pool, chunks_per_entity, scoring=None,
    hashes_by_entity=None, store=None
):
    """Assemble the memory_explore response shape from discovered entities.

    Phase-1 aggregation (standalone, no composite scoring):
      - Entity-specific chunk filtering via graph.find_memories_by_entity
      - Extractive (LLM-free) summary from top chunks
      - Per-entity top_chunks ranking by relevance score

    When scoring="composite": enrich chunks with composite_score + score_components
    and re-rank by composite score (opt-in, Issue #55).
    """
    chunk_by_hash = {c["hash"]: c for c in chunk_pool}
    knowledge_map = []
    for ent in entities_raw:
        name = ent.get("entity_name", "")
        profile = await graph.get_entity_profile(name, store=store) if graph else {}
        entity_types = profile.get("entity_types") or []

        # Entity-specific chunk filtering
        entity_chunks = []
        if graph:
            # find_memories_by_entity is capped (limit=20) and ordered oldest
            # first, so an entity with more links than that can come back
            # without the very chunk that caused it to be selected -- leaving
            # top_chunks empty and summary blank. Union in the links found
            # while selecting, which are retrieved chunks by construction.
            entity_hashes = set(await graph.find_memories_by_entity(name, store=store))
            entity_hashes |= (hashes_by_entity or {}).get(normalize_entity_id(name), set())
            entity_chunks = [chunk_by_hash[h] for h in entity_hashes if h in chunk_by_hash]

        # Rank by relevance descending, take top N
        ranked = sorted(entity_chunks, key=lambda c: c.get("relevance") or 0.0, reverse=True)
        top_chunks = ranked[:chunks_per_entity]

        # Opt-in composite scoring (Issue #55)
        if scoring == "composite":
            entity_degree = ent.get("count", profile.get("memory_count", 0))
            # Batch proximity: one find_connected per entity (not per chunk)
            proximity_map = {}
            if graph and top_chunks:
                first_hash = top_chunks[0].get("hash")
                if first_hash:
                    try:
                        connected = await graph.find_connected(first_hash, max_hops=3, store=store)
                        proximity_map = {h: d for h, d in connected}
                    except Exception as e:
                        # Proximity is the opt-in composite term; hop=None is
                        # handled below, so only the term is lost (#1154).
                        logger.debug("find_connected failed for entity %s: %s",
                                     _sanitize_log_value(name), _sanitize_log_value(e))
            for c in top_chunks:
                rel = c.get("relevance") or 0.0
                hop = proximity_map.get(c.get("hash"))
                c["composite_score"] = composite_score(rel, hop, entity_degree)
                c["score_components"] = score_components(rel, hop, entity_degree)
            top_chunks.sort(key=lambda c: c.get("composite_score", 0), reverse=True)

        # Extractive summary: first sentence of top chunks (max 150 chars each, join 3)
        summary = extract_extractive_summary(top_chunks)

        knowledge_map.append({
            "entity_id": normalize_entity_id(name),
            "name": name,
            "entity_type": entity_types[0] if entity_types else "",
            "summary": summary,
            "relation_count": ent.get("count", profile.get("memory_count", 0)),
            "top_chunks": top_chunks,
        })
    return knowledge_map


def _refused(message: str) -> List[types.TextContent]:
    return [types.TextContent(
        type="text", text=json.dumps({"success": False, "error": message}, indent=2)
    )]


async def handle_record_evidence(
    server: Any, arguments: Dict[str, Any]
) -> List[types.TextContent]:
    """Record on a ``fixes`` edge that its remedy was tried against its error.

    ``server`` is the ``MemoryServer`` the dispatcher runs on. This handler
    does not use it, and its type is not named here: ``server_impl`` imports
    this module, so the import would close a cycle.

    A write action. The edge has to be there already and run
    remedy_hash → error_hash; this never creates one. The report is keyed by
    ``observation_id``: the same id with the same content writes nothing,
    the same id with different content is refused, and so is an outcome or
    a fact outside the vocabulary.

    Response: {"success": True, "status": "recorded" | "already recorded",
    "remedy_hash", "error_hash", "observation_id", "outcome"}.
    """
    try:
        observation = build_observation(
            observation_id=arguments.get("observation_id"),
            outcome=arguments.get("outcome"),
            conditions=arguments.get("conditions"),
            evidence_ref=arguments.get("evidence_ref"),
            observed_at=arguments.get("observed_at"),
            environment=arguments.get("environment"),
        )
        for field in ("remedy_hash", "error_hash"):
            value = arguments.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ApplicabilityError(f"{field} is required")
        remedy_hash = arguments["remedy_hash"].strip()
        error_hash = arguments["error_hash"].strip()
    except ApplicabilityError as e:
        return _refused(str(e))

    graph = await get_graph_storage()
    if graph is None:
        return _refused(
            f"Graph operations not available for backend: {STORAGE_BACKEND}"
        )
    if not isinstance(graph, GraphStorage):
        return _refused(
            f"record_evidence is not available on the {STORAGE_BACKEND} backend: it "
            "replaces an edge by upsert, so it cannot refuse an observation id "
            "that is already there with different content"
        )

    try:
        status = await graph.record_evidence(remedy_hash, error_hash, observation)
    except ValueError as e:
        return _refused(str(e))

    return [types.TextContent(type="text", text=json.dumps({
        "success": True,
        "status": status,
        "remedy_hash": remedy_hash,
        "error_hash": error_hash,
        "observation_id": observation["id"],
        "outcome": observation["outcome"],
    }, indent=2))]


# Where a marked chunk goes in its entity's list: matching remedies first,
# mismatching ones last, everything else where retrieval put it.
_APPLICABILITY_ORDER = {MATCHES: 0, UNKNOWN: 1, MISMATCHES: 2}
_NOT_READ = "applicability evidence is not read on this backend"
_NOT_JOINED = "remedies that retrieval did not return are not read on this backend"

# Fixes edges into the error to look at per call. Each costs three reads, and
# an error many notes claim to fix must not turn one call into thousands of them.
_MAX_JOINED_CANDIDATES = 50


async def _context_facts(
    storage: Any, context: Any, store: Optional[str]
) -> Tuple[str, Dict[str, str]]:
    """Check ``context`` and return the error's hash with the caller's facts.

    The error has to be a memory this caller can read. The graph keeps no
    store of its own, so without this a store-scoped caller could ask about
    an edge that ends in another partition.
    """
    if not isinstance(context, dict):
        raise ApplicabilityError("context must be an object with error_hash")
    error_hash = context.get("error_hash")
    if not isinstance(error_hash, str) or not error_hash.strip():
        raise ApplicabilityError("context.error_hash is required")
    facts = validate_facts(context.get("facts", {}), what="context.facts")
    scoped = None if store == "all" else store
    memory = await storage.get_by_hash(error_hash.strip(), store=scoped)
    if memory is None:
        raise ApplicabilityError("context.error_hash is not a memory in this store")
    return error_hash.strip(), facts


async def _remedy_verdict(
    graph: Any, chunk_hash: str, error_hash: str, facts: Dict[str, str]
) -> Optional[Dict[str, Any]]:
    """The applicability of one chunk as a remedy of the error.

    None where the chunk is not a remedy of that error by a ``fixes`` edge
    running chunk → error. On a backend that cannot read the record the
    verdict is unknown, with a note saying so.
    """
    if isinstance(graph, GraphStorage):
        edge = await graph.get_directed_edge(chunk_hash, error_hash, "fixes")
        if edge is None:
            return None
        record = edge["metadata"].get(NAMESPACE)
        return evaluate(record, facts, chunk_hash, error_hash)
    if await graph.has_edge(chunk_hash, error_hash, "fixes"):
        return {"verdict": UNKNOWN, "observations": [], "note": _NOT_READ}
    return None


async def _mark_remedies(
    entity: Dict[str, Any],
    graph: Any,
    error_hash: str,
    facts: Dict[str, str],
    report: Dict[str, Any],
) -> None:
    """Mark the remedies among one entity's chunks and count them.

    Matching chunks come first and mismatching ones last; everything else
    stays where retrieval put it.
    """
    order = []
    for position, chunk in enumerate(entity["top_chunks"]):
        chunk_hash = chunk.get("hash")
        verdict = None
        if chunk_hash and chunk_hash != error_hash:
            verdict = await _remedy_verdict(graph, chunk_hash, error_hash, facts)
        if verdict is None:
            order.append((1, position, chunk))
            continue
        chunk["applicability"] = verdict
        report["remedies"] += 1
        report[verdict["verdict"]] += 1
        order.append((_APPLICABILITY_ORDER[verdict["verdict"]], position, chunk))
    entity["top_chunks"] = [
        chunk for _, _, chunk in sorted(order, key=lambda item: item[:2])
    ]


def _in_view(knowledge_map: List[Dict[str, Any]]) -> Set[str]:
    """The hashes the entities' lists hold."""
    return {
        chunk["hash"]
        for entity in knowledge_map
        for chunk in entity["top_chunks"]
        if chunk.get("hash")
    }


def _like_key(tag: str) -> bytes:
    """The tag as SQLite's LIKE compares it: bytes.lower() folds ASCII only."""
    return tag.encode("utf-8", "surrogatepass").lower()


def _asked_tags(tags: Optional[List[str]]) -> Optional[Set[bytes]]:
    """The tags the call asked for, read as retrieve() reads them: the first
    100, stripped, and compared without regard to ASCII letter case.

    None where there is no filter. An empty set is a filter nothing can match.
    """
    if not tags:
        return None
    return {
        _like_key(tag.strip())
        for tag in tags[:_MAX_TAGS_FOR_SEARCH]
        if isinstance(tag, str) and tag.strip()
    }


def _store_read(storage: Any, store: Optional[str]) -> Optional[str]:
    """The store retrieval reads for this call, None for every store.

    With no store given that is the default of the backend's own retrieve():
    ``default`` on sqlite_vec and hybrid, every store on milvus.
    """
    import inspect  # inline import: keep optional dependencies lazy

    if store is None:
        parameter = inspect.signature(storage.retrieve).parameters.get("store")
        store = parameter.default if parameter else None
    return None if store == "all" else store


async def _visible_remedy(
    storage: Any, remedy_hash: str, wanted: Optional[Set[bytes]], store: Optional[str]
) -> Any:
    """The remedy as retrieval could have returned it, or None.

    Same store, carrying one of the asked tags when there are any, not a type
    the search hides when there are none, and not superseded. These are the
    rules retrieve() applies, and a remedy is joined only where they let it
    through (#2162 reads the neighbours of a search the same way).
    """
    memory = await storage.get_by_hash(remedy_hash, store=store)
    if memory is None:
        return None
    # A tag filter is the ask for the types the search hides, as in retrieve().
    if wanted is None and memory.memory_type in SEARCH_HIDDEN_TYPES:
        return None
    if wanted is not None and wanted.isdisjoint(map(_like_key, memory.tags)):
        return None
    lineage = await storage._get_supersession_map([remedy_hash], store=store)
    return None if lineage.get(remedy_hash, (None, None))[0] else memory


def _joined_first(entry: Dict[str, Any]) -> Tuple[int, str]:
    """Matching remedies first and mismatching ones last, then by hash: the
    list has no retrieval order to keep."""
    applicability = entry["applicability"]["verdict"]
    return _APPLICABILITY_ORDER[applicability], entry["hash"]


async def _join_remedies(
    storage: Any,
    graph: Any,
    knowledge_map: List[Dict[str, Any]],
    error_hash: str,
    facts: Dict[str, str],
    report: Dict[str, Any],
    limit: int,
    tags: Optional[List[str]],
    store: Optional[str],
) -> None:
    """List under ``joined`` the remedies of the error that no entity returned.

    Retrieval ranks and ``chunks_per_entity`` cuts, so a remedy of the named
    error can be left out of the view. Each one no entity's list holds is
    listed with its applicability, marked as a returned one is. The list is
    as long as an entity's; the eligible remedies that did not fit are
    counted under ``held_back``. The ``fixes`` edges not looked at, because
    there are more of them than the call reads, are counted under
    ``unexamined``: whether they hold a remedy the caller may see is not known.
    """
    if not hasattr(graph, "get_incoming_sources"):
        report["note"] = _NOT_JOINED
        return
    looked_at, candidates = await graph.get_incoming_sources(
        error_hash, "fixes", exclude=_in_view(knowledge_map) | {error_hash},
        limit=_MAX_JOINED_CANDIDATES, store=store,
    )
    wanted = _asked_tags(tags)
    joined = []
    for remedy_hash in looked_at:
        memory = await _visible_remedy(storage, remedy_hash, wanted, store)
        verdict = (
            None if memory is None
            else await _remedy_verdict(graph, remedy_hash, error_hash, facts)
        )
        if verdict is None:
            continue
        joined.append({
            "hash": remedy_hash,
            "content": (memory.content or "")[:500],
            "applicability": verdict,
        })
    joined.sort(key=_joined_first)
    shown = joined[:limit]
    report["joined"] = shown
    report["held_back"] = len(joined) - len(shown)
    report["unexamined"] = candidates - len(looked_at)
    for entry in shown:
        report["remedies"] += 1
        report[entry["applicability"]["verdict"]] += 1


async def _annotate_applicability(
    storage: Any,
    graph: Any,
    knowledge_map: List[Dict[str, Any]],
    context: Any,
    store: Optional[str] = None,
    tags: Optional[List[str]] = None,
    chunks_per_entity: int = 3,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Mark the returned chunks that are remedies of one error (#1580).

    ``context`` names the error by content hash and gives the facts the
    caller can see. A chunk that is a remedy of that error, by a ``fixes``
    edge running chunk → error, gains an ``applicability`` field. No chunk
    is added to an entity's list or dropped from it, and with no facts the
    order is the retrieval order. A remedy that no entity's list holds is
    listed in the report under ``joined`` instead.

    Returns the knowledge map and the ``context`` report.
    """
    # The error and the remedies are read under the store retrieval reads.
    scoped = _store_read(storage, store)
    error_hash, facts = await _context_facts(storage, context, scoped)
    report: Dict[str, Any] = {
        "error_hash": error_hash,
        "status": "evaluated" if facts else CONTEXT_MISSING,
        "remedies": 0,
        "matches": 0,
        "mismatches": 0,
        "unknown": 0,
        "joined": [],
        "held_back": 0,
        "unexamined": 0,
    }
    if graph is None:
        report["note"] = (
            f"Graph operations not available for backend: {STORAGE_BACKEND}"
        )
        return knowledge_map, report

    for entity in knowledge_map:
        await _mark_remedies(entity, graph, error_hash, facts, report)
    await _join_remedies(
        storage, graph, knowledge_map, error_hash, facts, report,
        chunks_per_entity, tags, scoped,
    )
    return knowledge_map, report


async def handle_memory_explore(server, arguments: dict) -> List[types.TextContent]:
    """Explore a knowledge map of entities related to a query (read-only, LLM-free).

    Performs real candidate retrieval + real graph entity discovery with
    entity-specific chunk filtering, extractive summary, and per-entity
    top_chunks ranking by relevance.

    Response: {"entities": [{entity_id, name, entity_type, summary,
    relation_count, top_chunks[]}], "count": N}.

    With the opt-in ``context`` argument (#1580) each returned chunk that is
    a remedy of the named error gains an ``applicability`` field, and the
    response gains a ``context`` report. A remedy of that error that no
    entity returned is listed in the report under ``joined``. Without the
    argument nothing changes.
    """
    query = arguments.get("query", "")
    if not query:
        return [types.TextContent(
            type="text",
            text=json.dumps({"success": False, "error": "Missing required parameter: query",
                             "entities": [], "count": 0}, indent=2)
        )]

    max_entities = arguments.get("max_entities", 10)
    chunks_per_entity = arguments.get("chunks_per_entity", 3)
    tags = arguments.get("tags")
    min_score = arguments.get("min_score", 0.0)
    store = arguments.get("store")  # forwarded to retrieve() when supported (now wired via #62)
    scoring = arguments.get("scoring")  # opt-in: "composite" enables graph-aware scoring (#55)
    context = arguments.get("context")  # opt-in: evaluate remedies of one error (#1580)

    try:
        # 1. Candidate retrieval (real) — semantic search scoped by tags/store.
        candidates = await _retrieve_candidates(
            server.storage, query,
            n_results=max(max_entities * chunks_per_entity, max_entities),
            tags=tags, store=store,
        )
        chunk_pool = [
            {
                "hash": r.memory.content_hash,
                "content": r.memory.content[:500],
                "relevance": r.relevance_score,
            }
            for r in candidates
            if r.relevance_score >= min_score
        ]

        # 2. Entity discovery — scoped to entities linked from retrieved chunks.
        graph = await get_graph_storage()
        entities_raw, hashes_by_entity = await _select_explore_entities(
            graph, chunk_pool, max_entities, store=store
        )

        knowledge_map = await _build_knowledge_map(
            graph,
            entities_raw,
            chunk_pool,
            chunks_per_entity,
            scoring=scoring,
            hashes_by_entity=hashes_by_entity,
            store=store,
        )
        knowledge_map = knowledge_map[:max_entities]

        payload = {"entities": knowledge_map, "count": len(knowledge_map)}
        if context is not None:
            knowledge_map, payload["context"] = await _annotate_applicability(
                server.storage, graph, knowledge_map, context, store=store,
                tags=tags, chunks_per_entity=chunks_per_entity,
            )

        logger.info(
            "memory_explore: query=%s entities=%d candidates=%d",
            _sanitize_log_value(query), len(knowledge_map), len(chunk_pool)
        )
        return [types.TextContent(
            type="text",
            text=json.dumps(payload, indent=2)
        )]

    except Exception as e:
        # Not passing exc_info and wrapping both str(e) and the traceback: an
        # unwrapped arg or the exc_info traceback carries raw str(e), which lets
        # a newline in the message forge a standalone log record (#1146 follow-up).
        logger.error("Error in memory_explore: %s\n%s",
                     _sanitize_log_value(str(e)),
                     _sanitize_log_value(traceback.format_exc()))
        return [types.TextContent(
            type="text",
            text=json.dumps({"success": False, "error": str(e), "entities": [], "count": 0}, indent=2)
        )]


async def _resolve_entity_name(graph, entity_id: str, store=None):
    """Resolve a canonical slug (or alias slug) back to its stored entity name (or None)."""
    from ...models.ontology import get_entity_aliases

    entities = await graph.list_entities(limit=500, store=store)
    direct = next(
        (e.get("entity_name", "") for e in entities
         if normalize_entity_id(e.get("entity_name", "")) == entity_id),
        None,
    )
    if direct is not None:
        return direct

    for alias_key, canonical in get_entity_aliases().items():
        if normalize_entity_id(alias_key) == entity_id and any(
            e.get("entity_name") == canonical for e in entities
        ):
            return canonical
    return None


async def _hydrate_chunks(
    storage, memory_hashes, scoring=None, graph=None, entity_degree=0, store=None
):
    """Fetch real chunk content for an entity's linked memories.

    Ranks by quality_score when available (simple sort, no composite scoring).
    Returns shape: {hash, content, relevance} where relevance = quality_score or None.
    ``store`` confines each row read to the caller's partition (``None`` or
    ``"all"`` is unscoped).

    When scoring="composite": enrich with composite_score + score_components,
    re-rank by composite (opt-in, Issue #55).
    """
    chunks = []
    for h in memory_hashes:
        # ``all`` is the tools' unscoped sentinel; the storage API spells it None.
        mem = await storage.get_by_hash(h, store=None if store == "all" else store)
        content = (mem.content or "")[:500] if mem else None
        quality = getattr(mem, "quality_score", None) if mem else None
        chunks.append({
            "hash": h,
            "content": content,
            "relevance": quality,
        })
    # Rank by quality_score descending (None sorted last)
    chunks.sort(key=lambda c: c["relevance"] if c["relevance"] is not None else -1, reverse=True)

    if scoring == "composite" and chunks:
        # Batch proximity from first chunk
        proximity_map = {}
        if graph:
            try:
                connected = await graph.find_connected(
                    chunks[0]["hash"], max_hops=3, store=store
                )
                proximity_map = {h: d for h, d in connected}
            except Exception as e:
                # No entity name in scope here; the seed hash identifies the
                # batch. Only the proximity term is lost (#1154).
                logger.debug("find_connected failed from %s: %s",
                             _sanitize_log_value(chunks[0]["hash"]), _sanitize_log_value(e))
        for c in chunks:
            rel = c["relevance"] if c["relevance"] is not None else 0.0
            hop = proximity_map.get(c["hash"])
            c["composite_score"] = composite_score(rel, hop, entity_degree)
            c["score_components"] = score_components(rel, hop, entity_degree)
        chunks.sort(key=lambda c: c.get("composite_score", 0), reverse=True)

    return chunks


async def _discover_related_entities(graph, memory_hashes, max_hops: int, store=None):
    """Discover related entities via shared neighbours with dedup and ranking.

    Resolves memory hashes to linked entity names via graph.get_entities_for_memory.
    Deduplicates by entity_id, merging shared_count for same entity.
    Returns top 10 sorted by shared_count descending.

    ``store`` confines both the neighbour walk and the entity resolution, so a
    store-scoped caller never sees entities reachable only through another
    partition (#2118).
    """
    entity_map: dict = {}  # entity_id -> {name, shared_count}
    for h in memory_hashes[:max_hops + 1]:
        for cand_hash, shared, _deg in await graph.common_neighbors(h, store=store):
            # Resolve candidate memory hash -> linked entity names
            entity_names = await graph.get_entities_for_memory(cand_hash, store=store)
            for entity_name in entity_names:
                eid = normalize_entity_id(entity_name)
                if eid in entity_map:
                    entity_map[eid]["shared_count"] = max(entity_map[eid]["shared_count"], shared)
                else:
                    entity_map[eid] = {
                        "entity_id": eid,
                        "name": entity_name,
                        "shared_count": shared,
                    }

    # Sort by shared_count descending, limit to 10
    related = sorted(entity_map.values(), key=lambda x: x["shared_count"], reverse=True)
    return related[:10]


async def get_entity_detail(
    storage,
    graph,
    entity_id: str,
    limit: int = 50,
    include_related: bool = True,
    max_hops: int = 1,
    store: Optional[str] = None,
    scoring: Optional[str] = None,
    entity_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch full ranked detail for a single entity (read-only, core logic).

    Resolves entity_id -> entity name (or uses entity_name if directly supplied),
    filters by store when scoped, hydrates memory chunks, and discovers related entities.

    Returns:
        Dict with "entity_id", "name", "chunks", "related_entities"
    Raises:
        ValueError: if entity_id is unknown or store scoping is unsupported
    """
    name = entity_name or await _resolve_entity_name(graph, entity_id, store=store)
    if name is None:
        raise ValueError(f"Unknown entity_id: {entity_id}")

    # Per-store confinement (read). The entity graph carries no store of its
    # own, so the graph layer confines every entity lookup through the store of
    # the memory behind each link (#2118), and the chunk rows are read with the
    # same ``store`` (#2120).
    memory_hashes = await graph.find_memories_by_entity(name, limit=limit, store=store)

    entity_degree = len(memory_hashes)  # proxy for centrality
    chunks = await _hydrate_chunks(
        storage, memory_hashes, scoring=scoring, graph=graph,
        entity_degree=entity_degree, store=store,
    )
    related_entities = (
        await _discover_related_entities(graph, memory_hashes, max_hops, store=store)
        if include_related else []
    )

    return {
        "entity_id": entity_id,
        "name": name,
        "chunks": chunks,
        "related_entities": related_entities,
    }


async def handle_memory_detail(server, arguments: dict) -> List[types.TextContent]:
    """Full ranked detail for a single entity (read-only).

    Resolves entity_id -> entity name (slug scan over real graph entities),
    fetches the entity's real memory chunks with quality-based ranking, and
    returns the locked response shape with related-entity discovery.

    Response: {"entity_id", "name", "chunks": [{hash, content, relevance}],
    "related_entities": [...]}.
    """
    entity_id = arguments.get("entity_id")
    if not entity_id:
        return [types.TextContent(
            type="text",
            text=json.dumps({"success": False, "error": "Missing required parameter: entity_id",
                             "chunks": [], "related_entities": []}, indent=2)
        )]

    limit = arguments.get("limit", 50)
    include_related = arguments.get("include_related", True)
    max_hops = arguments.get("max_hops", 1)
    scoring = arguments.get("scoring")  # opt-in: "composite" (#55)
    detail_store = arguments.get("store")

    graph = await get_graph_storage()
    if graph is None:
        return [types.TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Graph operations not available for backend: {STORAGE_BACKEND}",
                "entity_id": entity_id, "chunks": [], "related_entities": [],
            }, indent=2)
        )]

    try:
        detail = await get_entity_detail(
            server.storage,
            graph,
            entity_id=entity_id,
            limit=limit,
            include_related=include_related,
            max_hops=max_hops,
            store=detail_store,
            scoring=scoring,
        )

        logger.info(
            "memory_detail: entity_id=%s name=%s chunks=%d related=%d",
            _sanitize_log_value(entity_id), _sanitize_log_value(detail["name"]),
            len(detail["chunks"]), len(detail["related_entities"])
        )
        return [types.TextContent(
            type="text",
            text=json.dumps(detail, indent=2)
        )]

    except ValueError as e:
        return [types.TextContent(
            type="text",
            text=json.dumps({
                "success": False, "error": str(e),
                "entity_id": entity_id, "chunks": [], "related_entities": [],
            }, indent=2)
        )]
    except Exception as e:
        # See the memory_explore path above: wrap both str(e) and the traceback
        # and drop exc_info so a newline in the message cannot forge a log record.
        logger.error("Error in memory_detail: %s\n%s",
                     _sanitize_log_value(str(e)),
                     _sanitize_log_value(traceback.format_exc()))
        return [types.TextContent(
            type="text",
            text=json.dumps({"success": False, "error": str(e),
                             "entity_id": entity_id, "chunks": [], "related_entities": []}, indent=2)
        )]
