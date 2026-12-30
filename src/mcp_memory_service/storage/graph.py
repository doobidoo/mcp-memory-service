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
Graph storage layer for memory associations.

Provides recursive CTE-based graph traversal operations including:
- Multi-hop connection discovery (find all connected memories)
- Shortest path finding between memories
- Subgraph extraction for visualization
- Association CRUD operations

Uses SQLite recursive CTEs for efficient graph queries with cycle prevention.
"""

import sqlite3
import json
import logging
import asyncio
import re
import hashlib
import unicodedata
from typing import Collection, List, Dict, Any, Tuple, Optional
from datetime import datetime, timezone

from mcp_memory_service.models.applicability import (
    NAMESPACE,
    new_namespace,
    readable_namespace,
)
from mcp_memory_service.models.ontology import (
    get_aliases_for_entity,
    get_entity_aliases,
    is_symmetric_relationship,
    resolve_entity_alias,
    validate_relationship,
)
from mcp_memory_service.compat import _sanitize_log_value

logger = logging.getLogger(__name__)


def normalize_entity_id(name: str) -> str:
    """Canonical, deterministic, consolidation-stable entity_id slug.

    NFKD-decomposes the surface form, strips combining marks, then slugifies to
    ``[a-z0-9-]``. Scripts with no ASCII decomposition (CJK, Cyrillic, Greek,
    Arabic, ...) fall back to a stable ``e-<sha1[:8]>`` hash so every entity
    still gets a usable id. A name that only partly survives ("Проект 2") keeps
    its ASCII part plus a hash suffix for the letters the slug lost, so it does
    not share an id with "Задача 2" or "2". Two distinct surface forms that
    slugify identically are disambiguated by callers appending the same short
    hash suffix.

    This is the single source of truth shared by the graph layer and the
    explore/detail handlers — do not duplicate the logic elsewhere.
    """
    nfkd = unicodedata.normalize('NFKD', name or '')
    ascii_ish = ''.join(c for c in nfkd if not unicodedata.combining(c))
    slug = re.sub(r'[^a-z0-9]+', '-', ascii_ish.lower().strip()).strip('-')
    if not slug:
        return 'e-' + hashlib.sha1((name or '').encode('utf-8')).hexdigest()[:8]
    if any(c.isalnum() and not c.isascii() for c in ascii_ish):
        # Hash the case- and space-folded form: those differences never change a slug.
        folded = ' '.join(nfkd.lower().split())
        return f"{slug}-{hashlib.sha1(folded.encode('utf-8')).hexdigest()[:8]}"
    return slug


def _merge_entity_alias_rows(rows, limit):
    """Rank canonical entities by distinct linked memories, merging legacy aliases."""
    merged = {}
    memories = {}
    for row in rows:
        canonical = resolve_entity_alias(row["entity_name"])
        entry = merged.setdefault(canonical, {
            "entity_name": canonical, "count": 0, "last_activity": row["last_activity"],
        })
        memories.setdefault(canonical, set()).add(row["source_hash"])
        entry["count"] = len(memories[canonical])
        entry["last_activity"] = max(entry["last_activity"], row["last_activity"])
    return sorted(merged.values(), key=lambda e: e["count"], reverse=True)[:limit]


def _entity_types(rows):
    types = set()
    for row in rows:
        try:
            metadata = json.loads(row['metadata']) if row['metadata'] else {}
            if 'entity_type' in metadata:
                types.add(metadata['entity_type'])
        except (json.JSONDecodeError, TypeError):
            # Skip malformed metadata so one damaged link cannot break the entity profile.
            pass
    return list(types)


def _compare_entity_names(left, right):
    """Use the alias resolver's Unicode lowercase semantics in SQLite too."""
    left, right = left.lower(), right.lower()
    return (left > right) - (left < right)


def _stored_applicability(metadata_json: Optional[str]) -> Optional[Dict[str, Any]]:
    """The applicability namespace of a stored metadata column, or None.

    Carried as it is, whatever its version: a record this version cannot
    read is still not this version's to drop.
    """
    if not metadata_json:
        return None
    try:
        metadata = json.loads(metadata_json)
    except (TypeError, ValueError):
        return None
    namespace = metadata.get(NAMESPACE) if isinstance(metadata, dict) else None
    return namespace if isinstance(namespace, dict) else None


def _replaced_metadata_json(
    cursor: sqlite3.Cursor,
    source_hash: str,
    target_hash: str,
    metadata: Optional[Dict[str, Any]],
) -> str:
    """The metadata a row of an edge is replaced with.

    INSERT OR REPLACE drops the stored metadata with the row. Applicability
    observations belong to the row, not to the inference run, and not to
    the type the row carries now: they are read from a ``fixes`` row only,
    so they wait on the row while it is something else and count again
    when it is ``fixes`` once more (#1580). The row is asked for its own;
    the reverse row of a symmetric type does not get the forward row's. A
    caller that brings a namespace of its own is not overruled.

    Call it in a write transaction, between BEGIN IMMEDIATE and the
    REPLACE: the row is read here and replaced by the caller, and a record
    another process writes in between would be lost.
    """
    written = dict(metadata or {})
    if not metadata or NAMESPACE not in metadata:
        cursor.execute(
            "SELECT metadata FROM memory_graph "
            "WHERE source_hash = ? AND target_hash = ?",
            (source_hash, target_hash),
        )
        row = cursor.fetchone()
        kept = _stored_applicability(row["metadata"] if row else None)
        if kept is not None:
            written[NAMESPACE] = kept
    return json.dumps(written)


def _replace_edge_rows(
    conn: sqlite3.Connection,
    source_hash: str,
    target_hash: str,
    similarity: float,
    connection_types_json: str,
    metadata: Optional[Dict[str, Any]],
    created_at: float,
    relationship_type: str,
) -> None:
    """Replace the row of an edge and, for a symmetric type, its reverse row.

    Both are read and replaced under one BEGIN IMMEDIATE. record_evidence
    writes the same column from another process; the lock of this instance
    does not reach it, and without the file's lock its commit could fall
    between the read here and the REPLACE, and be replaced.
    """
    cursor = conn.cursor()
    # A transaction this call opened itself is its own to roll back.
    began = not conn.in_transaction
    try:
        if began:
            cursor.execute("BEGIN IMMEDIATE")
        forward_json = _replaced_metadata_json(
            cursor, source_hash, target_hash, metadata
        )

        # Always store the forward edge (source → target)
        cursor.execute("""
            INSERT OR REPLACE INTO memory_graph
            (source_hash, target_hash, similarity, connection_types, metadata, created_at, relationship_type)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (source_hash, target_hash, similarity, connection_types_json,
              forward_json, created_at, relationship_type))

        # Only store reverse edge for symmetric relationships. It keeps the
        # observations that name it, not the ones of the forward row.
        if is_symmetric_relationship(relationship_type):
            reverse_json = _replaced_metadata_json(
                cursor, target_hash, source_hash, metadata
            )
            cursor.execute("""
                INSERT OR REPLACE INTO memory_graph
                (source_hash, target_hash, similarity, connection_types, metadata, created_at, relationship_type)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (target_hash, source_hash, similarity, connection_types_json,
                  reverse_json, created_at, relationship_type))
            logger.debug(f"Stored bidirectional association: {_sanitize_log_value(source_hash)} ↔ {_sanitize_log_value(target_hash)} (type: {_sanitize_log_value(relationship_type)})")
        else:
            logger.debug(f"Stored directed association: {_sanitize_log_value(source_hash)} → {_sanitize_log_value(target_hash)} (type: {_sanitize_log_value(relationship_type)})")

        conn.commit()
    except Exception:
        if began:
            conn.rollback()
        raise
    finally:
        cursor.close()


def _edge_metadata(metadata_json: Optional[str]) -> Dict[str, Any]:
    """An edge's metadata as a dict. A column that is not a JSON object
    reads as empty, as an edge without metadata would."""
    try:
        metadata = json.loads(metadata_json) if metadata_json else {}
    except ValueError:
        metadata = {}
    return metadata if isinstance(metadata, dict) else {}


def _namespace_to_extend(
    metadata: Dict[str, Any], source_hash: str, target_hash: str
) -> Dict[str, Any]:
    """The edge's applicability namespace that a new observation goes into.

    A record this version cannot read stays as it is and is not extended.
    """
    existing = metadata.get(NAMESPACE)
    if existing is None:
        return new_namespace(source_hash, target_hash)
    namespace = readable_namespace(existing, source_hash, target_hash)
    if namespace is None:
        raise ValueError(
            "the edge carries an applicability record this version cannot extend"
        )
    return namespace


def _check_observation_id(
    namespace: Dict[str, Any], observation: Dict[str, Any]
) -> None:
    """Refuse an id that is already recorded with different content."""
    previous = namespace["observations"].get(observation["id"])
    if previous is not None and previous != observation:
        raise ValueError(
            f"observation '{observation['id']}' is already recorded "
            "with different content"
        )


def _fixes_edge_row(
    cursor: sqlite3.Cursor, source_hash: str, target_hash: str
) -> sqlite3.Row:
    """The row of the ``fixes`` edge source → target, or ValueError.

    An edge that runs the other way is a different claim, and the error
    says so.
    """
    cursor.execute(
        """SELECT metadata, relationship_type FROM memory_graph
           WHERE source_hash = ? AND target_hash = ?""",
        (source_hash, target_hash),
    )
    row = cursor.fetchone()
    if row is not None and row["relationship_type"] == "fixes":
        return row
    cursor.execute(
        """SELECT relationship_type FROM memory_graph
           WHERE source_hash = ? AND target_hash = ?""",
        (target_hash, source_hash),
    )
    reverse = cursor.fetchone()
    if reverse is not None and reverse["relationship_type"] == "fixes":
        raise ValueError(
            "no fixes edge runs from the remedy to the error; one runs "
            "the other way, which is a different claim"
        )
    raise ValueError("no fixes edge runs from the remedy to the error")


# SQL query templates for graph traversal
# These templates use .format() for safe variable substitution (not user input)
_QUERY_TEMPLATE_FIND_CONNECTED = """
WITH RECURSIVE connected_memories(hash, distance, path) AS (
    -- Base case: Start with the given memory
    SELECT ?, 0, ?

    UNION ALL

    -- Recursive case: Find neighbors of connected memories
    SELECT
        {selected_hash},
        cm.distance + 1,
        cm.path || {selected_hash} || ','
    FROM connected_memories cm
    {join_condition}
    WHERE
        cm.distance < ?  -- Limit recursion depth
        AND instr(cm.path, ',' || {selected_hash} || ',') = 0  -- Prevent cycles (exact match)
        {relationship_filter}
        {store_filter}
        {temporal_filter}
)
SELECT hash, MIN(distance) AS distance
FROM connected_memories
WHERE distance > 0  -- Exclude starting node
GROUP BY hash
ORDER BY distance, hash
"""

_QUERY_TEMPLATE_SHORTEST_PATH = """
WITH RECURSIVE path_finder(current_hash, path, depth) AS (
    -- Base case: Start from hash1
    SELECT ?, ?, 1

    UNION ALL

    -- Recursive case: Expand path
    SELECT
        mg.target_hash,
        pf.path || mg.target_hash || ',',
        pf.depth + 1
    FROM path_finder pf
    JOIN memory_graph mg ON pf.current_hash = mg.source_hash
    WHERE
        pf.depth < ?  -- Limit search depth
        AND instr(pf.path, ',' || mg.target_hash || ',') = 0  -- Prevent cycles (exact match)
        AND pf.current_hash != ?  -- Stop if target found (handled in outer query)
        {relationship_filter}
        {store_filter}
)
SELECT path
FROM path_finder
WHERE current_hash = ?  -- Found target
ORDER BY depth
LIMIT 1  -- Return shortest path only
"""

_QUERY_TEMPLATE_SUBGRAPH = """
SELECT
    source_hash,
    target_hash,
    similarity,
    connection_types,
    metadata,
    relationship_type
FROM memory_graph
WHERE source_hash IN ({placeholders})
  AND target_hash IN ({placeholders})
  {relationship_filter}
"""


class GraphStorage:
    """
    Graph-based storage for memory associations with recursive CTE queries.

    Supports bidirectional traversal, multi-hop discovery, and subgraph extraction
    for knowledge graph operations on memory associations.
    """

    def __init__(self, db_path: str):
        """
        Initialize graph storage with SQLite database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._connection = None
        self._lock = asyncio.Lock()  # Instance-level lock for thread safety
        logger.info(f"Initialized GraphStorage with database: {_sanitize_log_value(db_path)}")

    @staticmethod
    def _store_predicate(
        store: Optional[str],
        alias: str = "memory_graph",
        both_endpoints: bool = False,
    ) -> Tuple[str, List[Any]]:
        """SQL fragment confining edges to one store, plus its parameters.

        Entity links and associations live in ``memory_graph``, which has no
        store column of its own. It is opened from the same SQLite file as
        ``memories`` (both callers pass the memory database path), so an edge is
        confined through the store of the memory behind it (#2118). Soft-deleted
        memories are excluded, the same rule ``get_by_hash`` applies.

        An edge "lives in" a store when every endpoint that is a memory lives
        there. ``source_hash`` is always a memory, so it is always checked.
        ``target_hash`` is an entity name on ``has_entity`` rows and a memory on
        every association, so ``both_endpoints`` adds the target check for the
        associations only — an association whose far end sits in another store
        must not be traversed, or two in-store memories would be linked through
        a foreign one (Greptile, #2121).

        ``None`` and ``"all"`` are unscoped and produce nothing, which leaves
        every pre-#2118 query path byte-identical.
        """
        if store in (None, "all"):
            return "", []
        in_store = (
            "IN (SELECT content_hash FROM memories "
            "WHERE store = ? AND deleted_at IS NULL)"
        )
        fragment = f"AND {alias}.source_hash {in_store}"
        params: List[Any] = [store]
        if both_endpoints:
            fragment += (
                f" AND ({alias}.relationship_type = 'has_entity'"
                f" OR {alias}.target_hash {in_store})"
            )
            params.append(store)
        return fragment, params

    @classmethod
    def _common_neighbors_sql(cls, store: Optional[str]) -> Tuple[str, List[Any]]:
        """Self-join query for ``common_neighbors``, plus its store parameters.

        Both the seed edges and the expansion edges are confined on both
        endpoints, so a named store never reaches a candidate through another
        partition's memory (#2118). Returns the SQL with ``(memory_hash, memory_hash, memory_hash,
        *store_params, memory_hash, min_shared)`` as its parameters.
        """
        seed_filter, seed_params = cls._store_predicate(store, both_endpoints=True)
        join_filter, join_params = cls._store_predicate(
            store, alias="mg", both_endpoints=True
        )
        sql = f"""
                    WITH my_neighbors AS (
                        -- All direct neighbors of the source (both directions)
                        SELECT CASE WHEN source_hash = ? THEN target_hash ELSE source_hash END as neighbor
                        FROM memory_graph
                        WHERE (source_hash = ? OR target_hash = ?) {seed_filter}
                    ),
                    my_degree AS (
                        SELECT COUNT(*) as deg FROM my_neighbors
                    ),
                    candidates AS (
                        -- For each of my neighbors, find THEIR neighbors (2-hop from me)
                        SELECT CASE WHEN mg.source_hash = mn.neighbor THEN mg.target_hash ELSE mg.source_hash END as candidate
                        FROM my_neighbors mn
                        JOIN memory_graph mg ON (mg.source_hash = mn.neighbor OR mg.target_hash = mn.neighbor) {join_filter}
                        WHERE CASE WHEN mg.source_hash = mn.neighbor THEN mg.target_hash ELSE mg.source_hash END != ?
                    )
                    SELECT c.candidate, COUNT(*) as shared_count, (SELECT deg FROM my_degree) as source_degree
                    FROM candidates c
                    -- Exclude already-connected nodes
                    WHERE c.candidate NOT IN (SELECT neighbor FROM my_neighbors)
                    GROUP BY c.candidate
                    HAVING COUNT(*) >= ?
                    ORDER BY shared_count DESC
                    LIMIT 10
                """
        return sql, [*seed_params, *join_params]

    async def _get_connection(self) -> sqlite3.Connection:
        """Get or create database connection with optimizations."""
        if self._connection is None:
            # Run connection setup in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self._connection = await loop.run_in_executor(
                None, self._create_connection
            )
        return self._connection

    def _create_connection(self) -> sqlite3.Connection:
        """Create database connection with performance optimizations."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        conn.create_collation("ENTITY_NOCASE", _compare_entity_names)

        # Performance optimizations
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
        conn.execute("PRAGMA temp_store=MEMORY")

        return conn

    async def store_association(
        self,
        source_hash: str,
        target_hash: str,
        similarity: float,
        connection_types: List[str],
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
        relationship_type: str = "related"
    ) -> bool:
        """
        Store a memory association with relationship-aware edge directionality.

        For symmetric relationships (related, contradicts), stores bidirectional edges (A→B and B→A).
        For asymmetric relationships (causes, fixes, supports, follows), stores only directed edge (A→B).

        Args:
            source_hash: Source memory content hash
            target_hash: Target memory content hash
            similarity: Similarity score (0.0-1.0)
            connection_types: List of connection types (e.g., ["semantic", "temporal"])
            metadata: Optional metadata dict with discovery context
            created_at: Optional timestamp (Unix epoch). If None, uses current time.
            relationship_type: Type of relationship (default: "related")
                Symmetric types (bidirectional): related, contradicts
                Asymmetric types (directed): causes, fixes, supports, follows

        Returns:
            True if stored successfully, False otherwise

        Raises:
            ValueError: If relationship_type is invalid
        """
        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return False

        if source_hash == target_hash:
            logger.warning(f"Cannot create self-loop: {_sanitize_log_value(source_hash)}")
            return False

        # Validate similarity score bounds
        if not (0.0 <= similarity <= 1.0):
            logger.error(f"Invalid similarity score {_sanitize_log_value(similarity)}, must be in range [0.0, 1.0]")
            return False

        # Validate relationship type
        if not validate_relationship(relationship_type):
            logger.error(f"Invalid relationship type: {_sanitize_log_value(relationship_type)}")
            return False

        try:
            conn = await self._get_connection()
            if created_at is None:
                created_at = datetime.now(timezone.utc).timestamp()
            connection_types_json = json.dumps(connection_types)

            # Store edges based on relationship symmetry
            async with self._lock:  # Use instance lock for thread safety
                _replace_edge_rows(
                    conn, source_hash, target_hash, similarity,
                    connection_types_json, metadata, created_at,
                    relationship_type,
                )

            return True

        except sqlite3.Error as e:
            logger.error(f"Failed to store association: {_sanitize_log_value(e)}")
            return False

    async def record_evidence(
        self,
        source_hash: str,
        target_hash: str,
        observation: Dict[str, Any],
    ) -> str:
        """Attach one observation to the directed ``fixes`` edge source → target.

        The observation is already in its stored form (``build_observation``).
        Observations are keyed by their id and merged into the edge's
        ``applicability_v1`` namespace; every other metadata field stays as
        it is (#1580).

        Args:
            source_hash: The remedy memory's content hash
            target_hash: The error memory's content hash
            observation: One validated observation

        Returns:
            "recorded", or "already recorded" when the same id arrived with
            the same content and nothing was written.

        Raises:
            ValueError: If no ``fixes`` edge runs source → target, if the
                namespace on the edge cannot be extended, or if the id is
                already there with different content. Nothing is written then.
        """
        conn = await self._get_connection()
        async with self._lock:
            cursor = conn.cursor()
            # A transaction this call opened itself is its own to roll back.
            began = not conn.in_transaction
            try:
                # The check and the write read, then replace, one JSON column.
                # BEGIN IMMEDIATE holds the file's write lock across both, so
                # a second process cannot write this column in between: not
                # another record, and not store_association, which takes the
                # same lock around its own read and replace (_replace_edge_rows).
                if began:
                    cursor.execute("BEGIN IMMEDIATE")
                row = _fixes_edge_row(cursor, source_hash, target_hash)
                metadata = _edge_metadata(row["metadata"])
                namespace = _namespace_to_extend(metadata, source_hash, target_hash)
                observation_id = observation["id"]
                if namespace["observations"].get(observation_id) == observation:
                    if began:
                        conn.rollback()
                    return "already recorded"
                _check_observation_id(namespace, observation)

                namespace["observations"][observation_id] = observation
                metadata[NAMESPACE] = namespace
                cursor.execute(
                    """UPDATE memory_graph SET metadata = ?
                       WHERE source_hash = ? AND target_hash = ?""",
                    (json.dumps(metadata), source_hash, target_hash),
                )
                conn.commit()
                return "recorded"
            except Exception:
                if began:
                    conn.rollback()
                raise
            finally:
                cursor.close()

    async def find_connected(
        self,
        memory_hash: str,
        max_hops: int = 2,
        relationship_type: Optional[str] = None,
        direction: str = "both",
        as_of: Optional[float] = None,
        store: Optional[str] = None,
    ) -> List[Tuple[str, int]]:
        """
        Find all memories connected within N hops using recursive CTE.

        This performs a breadth-first traversal of the association graph,
        tracking distance (hop count) and preventing cycles.

        Args:
            memory_hash: Starting memory content hash
            max_hops: Maximum number of hops to traverse (default: 2)
            relationship_type: Optional filter for specific relationship type
            direction: Direction to traverse ("outgoing", "incoming", "both")
            as_of: Optional point-in-time filter (Unix epoch, issue #1724).
                Edges whose metadata carries valid_from/valid_until
                (see reasoning.temporal.store_temporal_association) are only
                traversed when valid at as_of; edges without temporal bounds
                are always traversed.
            store: Optional store to confine the traversal to (#1880). An edge is
                walked only when every memory on it lives in that store.
                ``None`` and ``"all"`` stay global.

        Returns:
            List of (memory_hash, distance) tuples, sorted by distance; each
            memory appears once, with its shortest distance

        Example:
            [(hash1, 1), (hash2, 1), (hash3, 2), ...]
        """
        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return []

        # Validate direction parameter
        if direction not in ("outgoing", "incoming", "both"):
            logger.error(f"Invalid direction '{_sanitize_log_value(direction)}', must be 'outgoing', 'incoming', or 'both'")
            return []

        try:
            conn = await self._get_connection()

            # Recursive CTE query for multi-hop traversal
            # Base case: Direct neighbors (distance = 1)
            # Recursive case: Neighbors of neighbors (distance + 1)
            # Cycle prevention: Wrap hashes with delimiters to avoid substring matches

            # Build WHERE clause for relationship_type filter
            relationship_filter = ""
            params = [memory_hash, f',{memory_hash},', max_hops]

            if relationship_type is not None:
                relationship_filter = "AND mg.relationship_type = ?"
                params.append(relationship_type)

            store_filter, store_params = self._store_predicate(
                store, alias="mg", both_endpoints=True
            )
            params.extend(store_params)

            # Issue #1724: point-in-time traversal. Temporal edges carry
            # valid_from/valid_until in metadata JSON; untimed edges pass.
            temporal_filter = ""
            if as_of is not None:
                temporal_filter = (
                    "AND (json_extract(mg.metadata, '$.valid_from') IS NULL "
                    "OR json_extract(mg.metadata, '$.valid_from') <= ?) "
                    "AND (json_extract(mg.metadata, '$.valid_until') IS NULL "
                    "OR json_extract(mg.metadata, '$.valid_until') >= ?)"
                )
                params.extend([as_of, as_of])

            # Build join condition and selected hash based on direction
            if direction == "outgoing":
                join_condition = "JOIN memory_graph mg ON cm.hash = mg.source_hash"
                selected_hash = "mg.target_hash"
            elif direction == "incoming":
                join_condition = "JOIN memory_graph mg ON cm.hash = mg.target_hash"
                selected_hash = "mg.source_hash"
            else:  # both
                # For direction="both", check BOTH source and target columns
                # This handles both symmetric (bidirectional edges) and asymmetric (single edge) correctly
                join_condition = "JOIN memory_graph mg ON (cm.hash = mg.source_hash OR cm.hash = mg.target_hash)"
                selected_hash = "CASE WHEN cm.hash = mg.source_hash THEN mg.target_hash ELSE mg.source_hash END"

            query = _QUERY_TEMPLATE_FIND_CONNECTED.format(
                selected_hash=selected_hash,
                join_condition=join_condition,
                relationship_filter=relationship_filter,
                store_filter=store_filter,
                temporal_filter=temporal_filter,
            )

            cursor = conn.cursor()
            try:
                cursor.execute(query, params)
                results = cursor.fetchall()

                connected = [(row['hash'], row['distance']) for row in results]
                logger.debug("Found %d connected memories within %s hops", len(connected), _sanitize_log_value(max_hops))

                return connected
            finally:
                cursor.close()

        except sqlite3.Error as e:
            logger.error(f"Failed to find connected memories: {_sanitize_log_value(e)}")
            return []

    async def get_incident_edges(
        self,
        memory_hashes: List[str],
        as_of: Optional[float] = None,
        exclude_types: Tuple[str, ...] = (),
    ) -> List[Dict[str, Any]]:
        """Memory-to-memory edges touching any of the given memories, with their type.

        find_connected returns hashes and distances only; a caller that has to
        say how two memories are related needs the edge itself (#2162).
        ``has_entity`` rows are left out, their target is an entity name and
        not a memory. ``as_of`` follows find_connected: an edge that carries
        valid_from/valid_until in its metadata counts only when valid then.
        ``exclude_types`` drops further relationship types in SQL, so a hub's
        auto-linked edges are never fetched.

        An edge with an endpoint still waiting for its embedding is left out,
        the rule every search surface applies to embedding_pending rows. The
        memories table is in the same file (see _store_predicate).

        Unlike the traversal methods this lets sqlite3.Error propagate. An
        empty list would read as "no relationships".
        """
        hashes = list(dict.fromkeys(memory_hashes))
        excluded = ["has_entity", *exclude_types]
        excluded_marks = ",".join("?" * len(excluded))
        edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        conn = await self._get_connection()
        # 400 per batch: each hash is bound twice, SQLite allows 999 parameters.
        for start in range(0, len(hashes), 400):
            batch = hashes[start:start + 400]
            # Safety: the IN lists are "?" repeated, never caller text.
            placeholders = ",".join("?" * len(batch))
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT source_hash, target_hash, relationship_type, similarity, metadata "
                    "FROM memory_graph "
                    f"WHERE (source_hash IN ({placeholders}) OR target_hash IN ({placeholders})) "
                    f"AND COALESCE(relationship_type, 'related') NOT IN ({excluded_marks}) "
                    "AND NOT EXISTS (SELECT 1 FROM memories p "
                    "WHERE p.content_hash IN (memory_graph.source_hash, memory_graph.target_hash) "
                    "AND p.embedding_pending = 1 AND p.deleted_at IS NULL)",
                    batch + batch + excluded,
                )
                rows = cursor.fetchall()
            finally:
                cursor.close()
            for row in rows:
                edge = self._incident_edge(row, as_of)
                if edge:
                    edges[(edge["source"], edge["target"], edge["relationship_type"])] = edge
        return list(edges.values())

    @staticmethod
    def _incident_edge(row: sqlite3.Row, as_of: Optional[float]) -> Optional[Dict[str, Any]]:
        if as_of is not None:
            try:
                meta = json.loads(row["metadata"]) if row["metadata"] else {}
            except (json.JSONDecodeError, TypeError):
                meta = {}
            valid_from, valid_until = meta.get("valid_from"), meta.get("valid_until")
            if (valid_from is not None and valid_from > as_of) or (
                valid_until is not None and valid_until < as_of
            ):
                return None
        return {
            "source": row["source_hash"],
            "target": row["target_hash"],
            "relationship_type": row["relationship_type"] or "related",
            "similarity": row["similarity"],
        }

    async def get_incoming_sources(
        self,
        target_hash: str,
        relationship_type: str,
        exclude: Collection[str] = (),
        limit: Optional[int] = None,
        store: Optional[str] = None,
    ) -> Tuple[List[str], int]:
        """Sources of the ``relationship_type`` edges that end at one memory.

        Returns the first ``limit`` of them and how many there are, so a caller
        can say how much it left out without reading it all (#1580). Edges with
        recorded evidence come first, then hash order, so a full page does not
        hide a remedy that was tried (#2405). ``exclude`` drops hashes the
        caller already holds. An edge with a memory still waiting for its
        embedding is left out, as get_incident_edges leaves it out, and so is
        a superseded source. ``store`` confines the page and the
        count to one store, so another store's edges neither fill the page nor
        show up in the count (see _store_predicate).

        Lets sqlite3.Error propagate, for the same reason.
        """
        store_filter, store_params = self._store_predicate(store, both_endpoints=True)
        where = (
            "FROM memory_graph "
            "WHERE target_hash = ? AND COALESCE(relationship_type, 'related') = ? "
            "AND source_hash NOT IN (SELECT value FROM json_each(?)) "
            "AND NOT EXISTS (SELECT 1 FROM memories p "
            "WHERE p.content_hash IN "
            "(memory_graph.source_hash, memory_graph.target_hash)"
            " AND p.embedding_pending = 1 AND p.deleted_at IS NULL) "
            "AND NOT EXISTS (SELECT 1 FROM memories s "
            "WHERE s.content_hash = memory_graph.source_hash "
            f"AND s.superseded_by != '' AND s.deleted_at IS NULL) {store_filter}"
        )
        params: List[Any] = [
            target_hash, relationship_type, json.dumps(sorted(set(exclude))),
            *store_params,
        ]
        conn = await self._get_connection()
        cursor = conn.cursor()
        try:
            page = (
                f"SELECT source_hash {where} GROUP BY source_hash "
                "ORDER BY MAX(CASE WHEN json_valid(metadata) "
                f"THEN json_type(metadata, '$.{NAMESPACE}') IS 'object' ELSE 0 END) DESC, "
                "source_hash"
            )
            if limit is None:
                cursor.execute(page, params)
            else:
                cursor.execute(page + " LIMIT ?", [*params, limit])
            sources = [row[0] for row in cursor.fetchall()]
            # A full page says nothing about what is behind it.
            total = len(sources)
            if limit is not None and len(sources) == limit:
                cursor.execute(f"SELECT COUNT(DISTINCT source_hash) {where}", params)
                total = cursor.fetchone()[0]
        finally:
            cursor.close()
        return sources, total

    async def get_temporal_edges(
        self,
        memory_hash: str,
        as_of: Optional[float] = None,
    ) -> List["TemporalEdge"]:
        """Return temporal edges incident to a memory, filtered by as_of.

        Issue #1724: this wires up reasoning/temporal.py (previously dead
        code). Edges are built from memory_graph rows — valid_from/valid_until
        come from the metadata JSON written by
        reasoning.temporal.store_temporal_association — and passed through
        filter_temporal_edges.
        """
        from ..reasoning.temporal import TemporalEdge, filter_temporal_edges

        edges: List[TemporalEdge] = []
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT source_hash, target_hash, metadata FROM memory_graph "
                    "WHERE source_hash = ? OR target_hash = ?",
                    (memory_hash, memory_hash),
                )
                for row in cursor.fetchall():
                    try:
                        meta = json.loads(row["metadata"]) if row["metadata"] else {}
                    except (json.JSONDecodeError, TypeError):
                        meta = {}
                    edges.append(
                        TemporalEdge(
                            source=row["source_hash"],
                            target=row["target_hash"],
                            valid_from=meta.get("valid_from"),
                            valid_until=meta.get("valid_until"),
                        )
                    )
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Failed to get temporal edges: {_sanitize_log_value(e)}")
            return []
        return filter_temporal_edges(edges, as_of)

    async def get_relationship_types(self, memory_hash: str) -> Dict[str, int]:
        """
        Get count of each relationship type for a given memory.

        Args:
            memory_hash: Memory content hash

        Returns:
            Dict mapping relationship types to counts
            Example: {"causes": 3, "fixes": 1, "related": 5}
        """
        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return {}

        try:
            conn = await self._get_connection()

            query = """
            SELECT relationship_type, COUNT(*) as count
            FROM memory_graph
            WHERE source_hash = ?
            GROUP BY relationship_type
            """

            cursor = conn.cursor()
            try:
                cursor.execute(query, (memory_hash,))
                results = cursor.fetchall()

                relationship_counts = {row['relationship_type']: row['count'] for row in results}
                logger.debug("Found %d relationship types for %s", len(relationship_counts), _sanitize_log_value(memory_hash))

                return relationship_counts
            finally:
                cursor.close()

        except sqlite3.Error as e:
            logger.error(f"Failed to get relationship types: {_sanitize_log_value(e)}")
            return {}

    async def shortest_path(
        self,
        hash1: str,
        hash2: str,
        max_depth: int = 5,
        relationship_types: Optional[List[str]] = None,
        store: Optional[str] = None,
    ) -> Optional[List[str]]:
        """
        Find shortest path between two memories using recursive CTE (BFS).

        Uses unidirectional breadth-first search from source to target.
        BFS guarantees the shortest path is found first due to level-order traversal.

        Note: Bidirectional BFS could improve performance for deep searches but adds
        complexity. Current performance (15ms typical) is excellent for our use case.

        Args:
            hash1: Source memory content hash
            hash2: Target memory content hash
            max_depth: Maximum path length to search (default: 5)
            relationship_types: Optional list of relationship types to filter by
            store: Optional store to confine the traversal to (#1880). An edge is
                walked only when every memory on it lives in that store.
                ``None`` and ``"all"`` stay global.

        Returns:
            Ordered list of memory hashes representing path, or None if no path exists
            Example: [hash1, intermediate_hash, hash2]
        """
        if not hash1 or not hash2:
            logger.error("Invalid hash provided (empty string)")
            return None

        if hash1 == hash2:
            return [hash1]  # Trivial path

        try:
            conn = await self._get_connection()

            # Recursive CTE for BFS pathfinding
            # Stops at first path found (BFS guarantees shortest)
            # Cycle prevention: Wrap hashes with delimiters to avoid substring matches

            # Build WHERE clause for relationship_types filter
            relationship_filter = ""
            params = [hash1, f',{hash1},', max_depth, hash2]

            if relationship_types:
                # Create IN clause for relationship types
                placeholders = ','.join('?' * len(relationship_types))
                relationship_filter = f"AND mg.relationship_type IN ({placeholders})"
                params.extend(relationship_types)

            store_filter, store_params = self._store_predicate(
                store, alias="mg", both_endpoints=True
            )
            params.extend(store_params)
            params.append(hash2)
            query = _QUERY_TEMPLATE_SHORTEST_PATH.format(
                relationship_filter=relationship_filter,
                store_filter=store_filter,
            )

            cursor = conn.cursor()
            try:
                cursor.execute(query, params)
                result = cursor.fetchone()

                if result:
                    # Path format: ",hash1,,hash2,,hash3," - filter empty strings
                    path = list(filter(None, result['path'].split(',')))
                    logger.debug(f"Found path of length {_sanitize_log_value(len(path))}: {_sanitize_log_value(hash1)} → {_sanitize_log_value(hash2)}")
                    return path
                else:
                    logger.debug(f"No path found between {_sanitize_log_value(hash1)} and {_sanitize_log_value(hash2)}")
                    return None
            finally:
                cursor.close()

        except sqlite3.Error as e:
            logger.error(f"Failed to find shortest path: {_sanitize_log_value(e)}")
            return None

    async def get_subgraph(
        self,
        memory_hash: str,
        radius: int = 2,
        relationship_type: Optional[str] = None,
        store: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Extract subgraph centered on given memory for visualization.

        Returns all nodes (memories) and edges (associations) within
        the specified radius, formatted for graph visualization libraries.

        Args:
            memory_hash: Center node memory hash
            radius: Number of hops to include (default: 2)
            relationship_type: Optional filter for specific relationship type
            store: Optional store to confine the traversal to (#1880). An edge is
                walked only when every memory on it lives in that store.
                ``None`` and ``"all"`` stay global.

        Returns:
            Dict with "nodes" (list of hashes) and "edges" (list of edge objects)
            Example:
            {
                "nodes": ["hash1", "hash2", "hash3"],
                "edges": [
                    {
                        "source": "hash1",
                        "target": "hash2",
                        "similarity": 0.65,
                        "connection_types": ["semantic", "temporal"],
                        "metadata": {...},
                        "relationship_type": "causes"
                    },
                    ...
                ]
            }
        """
        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return {"nodes": [], "edges": []}

        try:
            # Get all connected nodes within radius (with optional relationship_type filter)
            connected = await self.find_connected(
                memory_hash,
                max_hops=radius,
                relationship_type=relationship_type,
                store=store,
            )

            # Build node set (include center node)
            nodes = {memory_hash}
            nodes.update(hash for hash, _ in connected)

            # Check SQLite parameter limit (999 max, we use 2*len(nodes) + maybe 1 for relationship_type)
            if len(nodes) > 499:
                logger.warning(
                    "Subgraph too large (%d nodes > 499 limit). "
                    "Truncating to prevent SQLite parameter overflow.",
                    len(nodes),
                )
                # Keep center node + first 498 connected nodes
                nodes = {memory_hash}
                nodes.update(h for h, _ in list(connected)[:498])

            # Fetch all edges between nodes in subgraph
            conn = await self._get_connection()

            # Use parameterized query with IN clause
            # Safety: placeholders are constructed from validated node set, not user input
            placeholders = ','.join('?' * len(nodes))

            # Add relationship_type filter if specified
            relationship_filter = ""
            params = list(nodes) + list(nodes)

            if relationship_type is not None:
                relationship_filter = "AND relationship_type = ?"
                params.append(relationship_type)

            query = _QUERY_TEMPLATE_SUBGRAPH.format(
                placeholders=placeholders,
                relationship_filter=relationship_filter
            )

            cursor = conn.cursor()
            try:
                cursor.execute(query, params)
                results = cursor.fetchall()

                # Format edges for visualization
                edges = []
                seen_edges = set()  # Avoid duplicates from bidirectional storage

                for row in results:
                    source = row['source_hash']
                    target = row['target_hash']

                    # Use canonical edge representation (sorted tuple) to deduplicate
                    edge_key = tuple(sorted([source, target]))
                    if edge_key in seen_edges:
                        continue
                    seen_edges.add(edge_key)

                    # connection_types should be a JSON-encoded list, but legacy
                    # rows may contain a bare string (e.g. "semantic") — fall back
                    # to wrapping it as a single-element list instead of crashing.
                    raw_ct = row['connection_types']
                    try:
                        connection_types = json.loads(raw_ct) if raw_ct else []
                    except (json.JSONDecodeError, TypeError):
                        connection_types = [raw_ct] if raw_ct else []

                    raw_meta = row['metadata']
                    try:
                        edge_metadata = json.loads(raw_meta) if raw_meta else {}
                    except (json.JSONDecodeError, TypeError):
                        edge_metadata = {}

                    edges.append({
                        "source": source,
                        "target": target,
                        "similarity": row['similarity'],
                        "connection_types": connection_types,
                        "metadata": edge_metadata,
                        "relationship_type": row['relationship_type']
                    })

                subgraph = {
                    "nodes": list(nodes),
                    "edges": edges
                }

                logger.debug("Extracted subgraph: %d nodes, %d edges", len(nodes), len(edges))
                return subgraph
            finally:
                cursor.close()

        except sqlite3.Error as e:
            logger.error(f"Failed to extract subgraph: {_sanitize_log_value(e)}")
            return {"nodes": [], "edges": []}

    async def get_association(
        self,
        source_hash: str,
        target_hash: str
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve specific association between two memories.

        Args:
            source_hash: Source memory content hash
            target_hash: Target memory content hash

        Returns:
            Dict with association data, or None if not found
            Example:
            {
                "source_hash": "abc123",
                "target_hash": "def456",
                "similarity": 0.65,
                "connection_types": ["semantic"],
                "metadata": {...},
                "created_at": 1234567890.0
            }
        """
        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return None

        try:
            conn = await self._get_connection()

            # Query for either direction (bidirectional storage)
            query = """
            SELECT
                source_hash,
                target_hash,
                similarity,
                connection_types,
                relationship_type,
                metadata,
                created_at
            FROM memory_graph
            WHERE (source_hash = ? AND target_hash = ?)
               OR (source_hash = ? AND target_hash = ?)
            LIMIT 1
            """

            cursor = conn.cursor()
            cursor.execute(query, (source_hash, target_hash, target_hash, source_hash))
            result = cursor.fetchone()

            if result:
                return {
                    "source_hash": result['source_hash'],
                    "target_hash": result['target_hash'],
                    "similarity": result['similarity'],
                    "connection_types": json.loads(result['connection_types']),
                    "relationship_type": result['relationship_type'],
                    "metadata": json.loads(result['metadata']) if result['metadata'] else {},
                    "created_at": result['created_at']
                }
            else:
                logger.debug(f"No association found: {_sanitize_log_value(source_hash)} ↔ {_sanitize_log_value(target_hash)}")
                return None

        except sqlite3.Error as e:
            logger.error(f"Failed to retrieve association: {_sanitize_log_value(e)}")
            return None
    async def has_edge(
        self,
        source_hash: str,
        target_hash: str,
        relationship_type: str,
    ) -> bool:
        """Whether the exact directed, typed edge exists.

        get_association() matches either direction and returns a single row
        with no ordering, so it cannot tell whether the forward derived_from
        link already exists when a reverse or differently-typed edge is also
        present. Callers that must avoid rewriting an edge they already wrote
        need this exact query.
        """
        if not source_hash or not target_hash:
            return False

        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                """SELECT 1 FROM memory_graph
                    WHERE source_hash = ? AND target_hash = ? AND relationship_type = ?
                    LIMIT 1""",
                (source_hash, target_hash, relationship_type),
            )
            return cursor.fetchone() is not None
        except (sqlite3.Error, OSError) as e:
            logger.error(f"Failed to check association: {_sanitize_log_value(e)}")
            return False

    async def get_directed_edge(
        self,
        source_hash: str,
        target_hash: str,
        relationship_type: str,
    ) -> Optional[Dict[str, Any]]:
        """The exact directed, typed edge with its metadata, or None.

        The query of has_edge() for callers that need the row and not only
        whether it is there. Applicability is read from the metadata of the
        edge that runs remedy → error (#1580); get_association() would answer
        with the reverse row just as soon.
        """
        if not source_hash or not target_hash:
            return None

        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                """SELECT source_hash, target_hash, relationship_type, metadata
                   FROM memory_graph
                   WHERE source_hash = ? AND target_hash = ? AND relationship_type = ?
                   LIMIT 1""",
                (source_hash, target_hash, relationship_type),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            try:
                metadata = json.loads(row["metadata"]) if row["metadata"] else {}
            except ValueError:
                metadata = {}
            return {
                "source_hash": row["source_hash"],
                "target_hash": row["target_hash"],
                "relationship_type": row["relationship_type"],
                "metadata": metadata if isinstance(metadata, dict) else {},
            }
        except (sqlite3.Error, OSError) as e:
            logger.error(f"Failed to read association: {_sanitize_log_value(e)}")
            return None




    async def delete_association(
        self,
        source_hash: str,
        target_hash: str
    ) -> bool:
        """
        Delete association between two memories (both directions).

        Args:
            source_hash: Source memory content hash
            target_hash: Target memory content hash

        Returns:
            True if deleted successfully, False otherwise
        """
        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return False

        try:
            conn = await self._get_connection()

            async with self._lock:  # Ensure thread safety
                cursor = conn.cursor()

                # Delete both directions (bidirectional storage)
                cursor.execute("""
                    DELETE FROM memory_graph
                    WHERE (source_hash = ? AND target_hash = ?)
                       OR (source_hash = ? AND target_hash = ?)
                """, (source_hash, target_hash, target_hash, source_hash))

                conn.commit()

                deleted_count = cursor.rowcount
                if deleted_count > 0:
                    logger.debug(f"Deleted association: {_sanitize_log_value(source_hash)} ↔ {_sanitize_log_value(target_hash)}")
                    return True
                else:
                    logger.warning(f"No association found to delete: {_sanitize_log_value(source_hash)} ↔ {_sanitize_log_value(target_hash)}")
                    return False

        except sqlite3.Error as e:
            logger.error(f"Failed to delete association: {_sanitize_log_value(e)}")
            return False

    async def get_edge_snapshot(self) -> List[Dict[str, str]]:
        """Read every edge identity and type. Errors propagate to maintenance."""
        conn = await self._get_connection()
        async with self._lock:
            cursor = conn.execute(
                "SELECT source_hash, target_hash, relationship_type FROM memory_graph"
            )
            try:
                return [dict(row) for row in cursor.fetchall()]
            finally:
                cursor.close()

    async def delete_edges_by_relationship_types(
        self, relationship_types: List[str]
    ) -> int:
        """Delete only the requested edge types, returning the number of rows.

        Empty input is a no-op. Database errors propagate rather than presenting
        a failed deletion as an empty graph.
        """
        if not relationship_types:
            return 0
        conn = await self._get_connection()
        placeholders = ",".join("?" for _ in relationship_types)
        async with self._lock:
            with conn:
                cursor = conn.execute(
                    f"DELETE FROM memory_graph WHERE relationship_type IN ({placeholders})",
                    relationship_types,
                )
                try:
                    return cursor.rowcount
                finally:
                    cursor.close()

    async def get_association_count(self, memory_hash: str) -> int:
        """
        Get count of direct associations for a memory.

        Args:
            memory_hash: Memory content hash

        Returns:
            Number of direct associations (1-hop connections)
        """
        if not memory_hash:
            return 0

        try:
            conn = await self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                SELECT COUNT(*) as count
                FROM memory_graph
                WHERE source_hash = ?
            """, (memory_hash,))

            result = cursor.fetchone()
            return result['count'] if result else 0

        except sqlite3.Error as e:
            logger.error(f"Failed to count associations: {_sanitize_log_value(e)}")
            return 0

    async def store_entity_link(self, memory_hash: str, entity_name: str, entity_type: str) -> bool:
        """Store an entity link using memory_graph with relationship_type='has_entity'."""
        if not memory_hash or not entity_name:
            return False
        entity_name = resolve_entity_alias(entity_name)
        try:
            conn = await self._get_connection()
            metadata_json = json.dumps({"entity_type": entity_type})
            created_at = datetime.now(timezone.utc).timestamp()
            async with self._lock:
                conn.execute("""
                    INSERT OR IGNORE INTO memory_graph
                    (source_hash, target_hash, similarity, connection_types, metadata, created_at, relationship_type)
                    VALUES (?, ?, 1.0, '["entity"]', ?, ?, 'has_entity')
                """, (memory_hash, entity_name, metadata_json, created_at))
                conn.commit()
            return True
        except sqlite3.Error as e:
            logger.error(f"Failed to store entity link: {_sanitize_log_value(e)}")
            return False

    async def list_entities(
        self, limit: int = 50, store: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List known entities with count and types.

        ``store`` counts only the links that store's memories made, so an entity
        that also appears elsewhere is reported at this store's size (#2118).
        """
        store_filter, store_params = self._store_predicate(store)
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            aliases = get_entity_aliases()
            try:
                if not aliases:
                    cursor.execute(f"""
                        SELECT target_hash as entity_name, COUNT(*) as count, MAX(created_at) as last_activity
                        FROM memory_graph WHERE relationship_type = 'has_entity'
                        {store_filter}
                        GROUP BY target_hash ORDER BY count DESC LIMIT ?
                    """, (*store_params, limit))
                    return [{"entity_name": row['entity_name'], "count": row['count'],
                             "last_activity": row['last_activity']} for row in cursor.fetchall()]

                cursor.execute(f"""
                    SELECT target_hash as entity_name, source_hash, created_at as last_activity
                    FROM memory_graph WHERE relationship_type = 'has_entity'
                    {store_filter}
                """, store_params)
                return _merge_entity_alias_rows(cursor.fetchall(), limit)
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Failed to list entities: {_sanitize_log_value(e)}")
            return []

    async def find_memories_by_entity(
        self, entity_name: str, limit: int = 20, store: Optional[str] = None
    ) -> List[str]:
        """Find memory hashes linked to an entity name, including registered aliases.

        Args:
            entity_name: Entity surface form the links point at.
            limit: Maximum hashes to return.
            store: Optional store to confine the lookup to (#2118). A named
                store returns only links made by that store's memories; ``None``
                and ``"all"`` keep the historical global lookup.
        """
        if not entity_name:
            return []
        store_filter, store_params = self._store_predicate(store)
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            forms = get_aliases_for_entity(entity_name) or [entity_name]
            try:
                if len(forms) == 1:
                    cursor.execute(f"""
                        SELECT source_hash FROM memory_graph
                        WHERE target_hash = ? AND relationship_type = 'has_entity'
                        {store_filter}
                        ORDER BY created_at DESC LIMIT ?
                    """, (forms[0], *store_params, limit))
                else:
                    placeholders = ",".join("?" for _ in forms)
                    cursor.execute(f"""
                        SELECT source_hash FROM memory_graph
                        WHERE target_hash COLLATE ENTITY_NOCASE IN ({placeholders}) AND relationship_type = 'has_entity'
                        {store_filter}
                        GROUP BY source_hash
                        ORDER BY MAX(created_at) DESC LIMIT ?
                    """, (*forms, *store_params, limit))
                return [row['source_hash'] for row in cursor.fetchall()]
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Failed to find memories by entity: {_sanitize_log_value(e)}")
            return []

    async def get_entities_for_memory(
        self, memory_hash: str, store: Optional[str] = None
    ) -> List[str]:
        """Get entity names linked to a memory hash.

        ``store`` confines the answer to links the memory's own store carries,
        so a hash from another partition reports no entities instead of the
        global set (#2118).
        """
        if not memory_hash:
            return []
        store_filter, store_params = self._store_predicate(store)
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT target_hash FROM memory_graph WHERE source_hash = ? "
                    f"AND relationship_type = 'has_entity' {store_filter}",
                    (memory_hash, *store_params)
                )
                return list(dict.fromkeys(
                    resolve_entity_alias(row['target_hash']) for row in cursor.fetchall()
                ))
            finally:
                cursor.close()
        except Exception:
            return []

    async def get_entity_profile(
        self, entity_name: str, store: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get entity profile: memory count, entity types, last activity.

        ``store`` reports this store's view of the entity; a name that only
        exists in another partition comes back empty (#2118).
        """
        if not entity_name:
            return {}
        store_filter, store_params = self._store_predicate(store)
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            canonical = resolve_entity_alias(entity_name)
            forms = get_aliases_for_entity(canonical) or [canonical]
            placeholders = ",".join("?" for _ in forms)
            try:
                cursor.execute(f"""
                    SELECT COUNT(DISTINCT source_hash) as count, MAX(created_at) as last_activity
                    FROM memory_graph
                    WHERE target_hash COLLATE ENTITY_NOCASE IN ({placeholders}) AND relationship_type = 'has_entity'
                    {store_filter}
                """, (*forms, *store_params))
                row = cursor.fetchone()
                if not row or row['count'] == 0:
                    return {}
                # Gather distinct entity_types
                cursor.execute(f"""
                    SELECT DISTINCT metadata FROM memory_graph
                    WHERE target_hash COLLATE ENTITY_NOCASE IN ({placeholders}) AND relationship_type = 'has_entity'
                    {store_filter}
                """, (*forms, *store_params))
                return {
                    "entity_name": canonical,
                    "memory_count": row['count'],
                    "entity_types": _entity_types(cursor.fetchall()),
                    "last_activity": row['last_activity'],
                }
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Failed to get entity profile: {_sanitize_log_value(e)}")
            return {}

    async def close(self):
        """Close database connection."""
        if self._connection:
            self._connection.close()
            self._connection = None
            logger.info("Closed GraphStorage connection")

    async def transitive_closure(
        self,
        relationship_type: str,
        max_hops: int = 2
    ) -> List[Tuple[str, str, int]]:
        """
        Find transitive relationships using recursive CTE.

        Returns (source, target, distance) for inferred edges where no direct
        edge exists. E.g., A→B→C at distance 2 when no A→C edge exists.

        Args:
            relationship_type: Edge type to traverse
            max_hops: Maximum path length (2-4)

        Returns:
            List of (source, target, distance) tuples, sorted by distance; each
            pair appears once, with its shortest distance
        """
        max_hops = min(max(max_hops, 2), 4)
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            try:
                # Recursive CTE: find all reachable pairs via BFS in SQL
                cursor.execute("""
                    WITH RECURSIVE paths(source, current, depth, visited) AS (
                        -- Base: all direct edges of this type
                        SELECT source_hash, target_hash, 1, ',' || source_hash || ',' || target_hash || ','
                        FROM memory_graph
                        WHERE relationship_type = ?

                        UNION ALL

                        -- Recursive: extend by one hop
                        SELECT p.source, mg.target_hash, p.depth + 1,
                               p.visited || mg.target_hash || ','
                        FROM paths p
                        JOIN memory_graph mg ON p.current = mg.source_hash
                            AND mg.relationship_type = ?
                        WHERE p.depth < ?
                            AND p.visited NOT LIKE '%,' || mg.target_hash || ',%'
                    )
                    -- Select only transitive (distance >= 2) pairs that have no direct edge
                    SELECT p.source, p.current as target, MIN(p.depth) as distance
                    FROM paths p
                    WHERE p.depth >= 2
                        AND NOT EXISTS (
                            SELECT 1 FROM memory_graph d
                            WHERE d.source_hash = p.source
                                AND d.target_hash = p.current
                                AND d.relationship_type = ?
                        )
                    GROUP BY p.source, p.current
                    ORDER BY distance, p.source, p.current
                """, (relationship_type, relationship_type, max_hops, relationship_type))

                return [(row['source'], row['target'], row['distance'])
                        for row in cursor.fetchall()]
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Failed transitive closure query: {_sanitize_log_value(e)}")
            return []

    async def common_neighbors(
        self,
        memory_hash: str,
        min_shared: int = 1,
        store: Optional[str] = None
    ) -> List[Tuple[str, int, int]]:
        """
        Find memories that share neighbors with the given memory.

        Uses a self-join on memory_graph to find 2-hop candidates
        and count shared connections in a single query.

        Args:
            memory_hash: Source memory hash
            min_shared: Minimum shared neighbors to include
            store: Optional store to confine the traversal to (#2118). Both the
                seed edges and the expansion edges are filtered, so a named
                store never reaches a candidate through another partition's
                memory. ``None`` and ``"all"`` stay global.

        Returns:
            List of (candidate_hash, shared_count, source_degree) tuples
        """
        sql, store_params = self._common_neighbors_sql(store)
        try:
            conn = await self._get_connection()
            cursor = conn.cursor()
            try:
                cursor.execute(sql, (memory_hash, memory_hash, memory_hash,
                                     *store_params, memory_hash, min_shared))

                return [(row['candidate'], row['shared_count'], row['source_degree'])
                        for row in cursor.fetchall()]
            finally:
                cursor.close()
        except sqlite3.Error as e:
            logger.error(f"Failed common neighbors query: {_sanitize_log_value(e)}")
            return []
