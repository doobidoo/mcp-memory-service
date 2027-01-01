"""RetrieveMixin: retrieve, search_by_tag, get_all_memories, and related queries."""

import sqlite3
import json
import logging
import os
import time
import traceback
import asyncio
from collections import Counter
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional, Sequence, Set, Tuple

try:
    from sqlite_vec import serialize_float32
except ImportError:
    # Optional at import time only: initialize() calls _check_dependencies(),
    # which raises when sqlite-vec is missing, so serialize_float32 is never
    # reached unbound.
    pass

from ...models.memory import Memory, MemoryQueryResult, get_recency_reference_at
from ..base import StorageError
from ..read_policy import should_raise_read_error
from ..shared import _search_visible_predicate

logger = logging.getLogger(__name__)

# SQLite caps host parameters per statement (SQLITE_MAX_VARIABLE_NUMBER, historically 999).
# The other IN-clause call sites in this package chunk at the same width.
_IN_CLAUSE_CHUNK = 999

# Module-level constants
_SQLITE_VEC_MAX_KNN_K = 4096
_MAX_TAG_SEARCH_CANDIDATES = _SQLITE_VEC_MAX_KNN_K
_MAX_TAGS_FOR_SEARCH = 100


from ...compat import _sanitize_log_value

# Memory-to-memory links read from both ends. A directed edge (causes, fixes,
# follows, supports) is stored once, so selecting nodes by source_hash alone
# never drew a memory that is only the target of such edges.
#
# has_entity rows point at an entity NAME, not a memory hash, so they can never
# render; counting them filled the view with isolated dots (Issue #256).
# COALESCE, not a bare !=: relationship_type has no NOT NULL constraint, and
# `NULL != 'has_entity'` is NULL in SQL, which would silently drop those rows.
_MEMORY_LINKS_CTE = """
    WITH links AS (
        SELECT source_hash, target_hash FROM memory_graph
        WHERE COALESCE(relationship_type, 'related') != 'has_entity'
        UNION
        SELECT target_hash, source_hash FROM memory_graph
        WHERE COALESCE(relationship_type, 'related') != 'has_entity'
    )
"""


def _empty_graph_visualization(limit: int, min_connections: int) -> Dict[str, Any]:
    """Empty graph payload including the "meta" key the API response requires.

    The /api/analytics/graph-visualization response model has meta as a
    required field, so an error path returning only nodes/edges surfaces as a
    500 rather than an empty graph.
    """
    return {
        "nodes": [],
        "edges": [],
        "meta": {
            "total_nodes": 0,
            "total_edges": 0,
            "min_connections": min_connections,
            "limit": limit,
        },
    }


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _any_tag_condition(tags: Sequence[str], column: str = "m.tags") -> tuple[str, list]:
    """``" AND (<column> holds any of tags)"`` and its parameters.

    Non-string tags are skipped with a warning. Returns ``("", [])`` when no
    tag is usable; callers treat that as "nothing can match".
    """
    clauses = []
    params: list = []
    for tag in tags:
        if not isinstance(tag, str):
            tag_type = type(tag).__name__
            logger.warning("Skipping non-string tag in search: %s", tag_type)
            continue
        clauses.append(f"(',' || {column} || ',') LIKE ? ESCAPE '\\'")
        params.append(f"%,{_escape_like(tag.strip())},%")
    if not clauses:
        return "", []
    return " AND (" + " OR ".join(clauses) + ")", params


class RetrieveMixin:
    """Mixin providing memory retrieval and search operations."""

    async def retrieve(self, query: str, n_results: int = 5, tags: Optional[List[str]] = None, min_confidence: float = 0.0, include_superseded: bool = False, start_time: Optional[float] = None, end_time: Optional[float] = None, store: Optional[str] = 'default', as_of: Optional[float] = None, memory_type: Optional[str] = None) -> List[MemoryQueryResult]:
        """Retrieve memories using semantic search.

        as_of (epoch seconds, issue #1724): point-in-time query with
        knowledge-time semantics — return memories with created_at <= as_of
        that had not yet been superseded at as_of. Rows superseded before
        migration 021 have no superseded_at; their replacement moment is
        approximated with the successor's created_at.
        """
        # Issue #1467: "could not search" raises StorageError; only a search
        # that ran and matched nothing returns [].
        try:
            if not self.conn:
                logger.error("Database not initialized")
                raise StorageError("retrieve(): database not initialized")

            if not self.embedding_model:
                logger.warning("No embedding model available, cannot perform semantic search")
                raise StorageError("retrieve(): no embedding model available")

            try:
                query_embedding = self._generate_embedding(query)
            except Exception as e:
                logger.error("Failed to generate query embedding: %s", _sanitize_log_value(e))
                raise StorageError("retrieve(): failed to generate query embedding") from e

            def _count_embeddings():
                cursor = self.conn.execute('SELECT COUNT(*) FROM memory_embeddings')
                return cursor.fetchone()[0]
            embedding_count = await self._execute_with_retry(_count_embeddings)

            if embedding_count == 0:
                logger.warning("No embeddings found in database. Memories may have been stored without embeddings.")
                return []

            if tags:
                tags_given = len(tags)
                if tags_given > _MAX_TAGS_FOR_SEARCH:
                    logger.warning("Too many tags provided for search (%s), limiting to %s", tags_given, _MAX_TAGS_FOR_SEARCH)
                    tags = tags[:_MAX_TAGS_FOR_SEARCH]
                k_value = min(embedding_count, _MAX_TAG_SEARCH_CANDIDATES)
            elif memory_type or start_time is not None or end_time is not None:
                # A type filter, like tags, sits inside the KNN subquery, so
                # k is the candidate pool it fills, not the final count.
                k_value = min(embedding_count, _MAX_TAG_SEARCH_CANDIDATES)
            else:
                fetch_n = max(n_results * 3, 20) if min_confidence > 0.0 else n_results
                k_value = min(fetch_n, _MAX_TAG_SEARCH_CANDIDATES)

            def search_memories():
                tag_conditions = ""
                tag_params: list = []
                params = [serialize_float32(query_embedding), k_value]

                # Add store filter to vec0 query
                store_condition = ""
                if store is not None:
                    store_condition = " AND store = ?"
                    params.append(store)

                if tags:
                    tag_conditions, tag_params = _any_tag_condition(tags)
                    if not tag_conditions:
                        logger.warning("Tag filter provided but contained no valid tags. Returning empty results.")
                        return []
                    visible_condition, visible_params = "", []
                elif memory_type:
                    # Asking for a type is the ask for it, hidden or not (#2117).
                    visible_condition, visible_params = "", []
                else:
                    # A tag filter is the explicit ask for hidden types (#2117).
                    # Inside the KNN subquery, so hidden rows do not use up k.
                    visible_predicate, visible_params = _search_visible_predicate()
                    visible_condition = f" AND {visible_predicate}"

                # Issue #1724: point-in-time predicate. A memory is visible at
                # as_of when it already existed (created_at <= as_of) and its
                # supersede — if any — happened strictly after as_of. The
                # supersede moment is superseded_at when known (migration 021),
                # otherwise approximated by the successor's created_at. When
                # as_of is given it subsumes the plain superseded_filter: rows
                # superseded after as_of were still current then.
                as_of_params: list = []
                as_of_filter = ""
                if as_of is not None:
                    as_of_filter = (
                        " AND m.created_at <= ?"
                        " AND (m.superseded_by IS NULL OR m.superseded_by = ''"
                        " OR COALESCE(m.superseded_at,"
                        " (SELECT s.created_at FROM memories s WHERE s.content_hash = m.superseded_by AND s.deleted_at IS NULL)) > ?)"
                    )
                    as_of_params = [as_of, as_of]

                superseded_filter = ""
                if as_of is None and not include_superseded:
                    superseded_filter = " AND (m.superseded_by IS NULL OR m.superseded_by = '')"

                time_conditions = ""
                time_params: list = []
                if start_time is not None:
                    time_conditions += " AND m.created_at >= ?"
                    time_params.append(start_time)
                if end_time is not None:
                    time_conditions += " AND m.created_at <= ?"
                    time_params.append(end_time)

                # Params must follow the placeholder order in the SQL below:
                # MATCH, k, store, as_of..., tags..., type, time..., visible...
                type_condition = " AND m.memory_type = ?" if memory_type else ""
                params.extend(as_of_params)
                params.extend(tag_params)
                if memory_type:
                    params.append(memory_type)
                params.extend(time_params)
                params.extend(visible_params)

                sql = f'''
                    SELECT m.content_hash, m.content, m.tags, m.memory_type, m.metadata,
                           m.created_at, m.updated_at, m.created_at_iso, m.updated_at_iso,
                           e.distance, m.superseded_by, m.superseded_at,
                           COALESCE(m.superseded_at,
                                    (SELECT s.created_at FROM memories s WHERE s.content_hash = m.superseded_by AND s.deleted_at IS NULL)
                           ) AS eff_superseded_at
                    FROM memories m
                    INNER JOIN (
                        SELECT rowid, distance
                        FROM memory_embeddings
                        WHERE content_embedding MATCH ? AND k = ?{store_condition}
                          AND rowid IN (
                              SELECT m.id FROM memories m
                              WHERE m.deleted_at IS NULL AND (m.embedding_pending IS NULL OR m.embedding_pending = 0){superseded_filter}{as_of_filter}{tag_conditions}{type_condition}{time_conditions}{visible_condition}
                          )
                    ) e ON m.id = e.rowid
                    ORDER BY e.distance
                    LIMIT ?
                '''
                params.append(n_results)

                cursor = self.conn.execute(sql, params)
                results = cursor.fetchall()
                if not results:
                    logger.debug("No results from vector search. Checking database state...")
                    mem_count = self.conn.execute('SELECT COUNT(*) FROM memories').fetchone()[0]
                    logger.debug("Memories table has %s rows, embeddings table has %s rows", mem_count, embedding_count)

                return results

            search_results = await self._execute_with_retry(search_memories)

            results = []
            for row in search_results:
                try:
                    content_hash, content, tags_str, memory_type, metadata_str = row[:5]
                    created_at, updated_at, created_at_iso, updated_at_iso, distance = row[5:10]
                    # Issue #1724: supersession lineage for status flags. The
                    # effective replacement moment is exact for rows superseded
                    # after migration 021, approximated via the successor's
                    # created_at for older rows.
                    superseded_by, _superseded_at_raw, eff_superseded_at = row[10:13]
                    superseded_by = superseded_by or None

                    tags_list = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
                    metadata = self._safe_json_loads(metadata_str, "memory_metadata")

                    memory = Memory(
                        content=content,
                        content_hash=content_hash,
                        tags=tags_list,
                        memory_type=memory_type,
                        metadata=metadata,
                        created_at=created_at,
                        updated_at=updated_at,
                        created_at_iso=created_at_iso,
                        updated_at_iso=updated_at_iso
                    )

                    relevance_score = max(0.0, 1.0 - (float(distance) / 2.0)) if distance is not None else 0.0

                    effective_confidence = self._effective_confidence(
                        memory.metadata.get("confidence"),
                        memory.metadata.get("last_accessed_at"),
                        created_at,
                    )

                    recency_reference_at = get_recency_reference_at(memory)
                    memory.record_access(query)
                    results.append(MemoryQueryResult(
                        memory=memory,
                        relevance_score=relevance_score,
                        recency_reference_at=recency_reference_at,
                        superseded_by=superseded_by,
                        superseded_at=eff_superseded_at,
                        debug_info={
                            "distance": distance,
                            "backend": "sqlite-vec",
                            "effective_confidence": effective_confidence,
                        }
                    ))

                except Exception as parse_error:
                    logger.warning("Failed to parse memory result: %s", _sanitize_log_value(parse_error))
                    continue

            try:
                await self._persist_access_metadata_batch([r.memory for r in results])
            except Exception as e:
                logger.warning("Failed to persist access metadata: %s", _sanitize_log_value(e))

            if min_confidence > 0.0:
                before = len(results)
                results = [
                    r for r in results
                    if r.debug_info.get("effective_confidence", 1.0) >= min_confidence
                ][:n_results]
                logger.debug("min_confidence=%s filtered %s stale memories", _sanitize_log_value(min_confidence), before - len(results))

            # DEBUG: the query is the user's prompt text, and this runs on every recall
            logger.debug("Retrieved %d memories for query: %s", len(results), _sanitize_log_value(query))
            return results

        except StorageError:
            raise
        except Exception as e:
            logger.error("Failed to retrieve memories: %s", _sanitize_log_value(e))
            logger.error("%s", _sanitize_log_value(traceback.format_exc()))
            raise StorageError("retrieve(): query failed") from e

    async def search_by_tag(self, tags: List[str], time_start: Optional[float] = None, include_superseded: bool = True) -> List[Memory]:
        """Search memories by tags with optional time filtering.

        include_superseded=False hides rows replaced by a newer version, as
        retrieve() does (#1803); default True keeps them for internal callers.
        """
        try:
            if not self.conn:
                logger.error("Database not initialized")
                return []

            if not tags:
                return []

            stripped_tags = [tag.strip() for tag in tags]
            tag_conditions = " OR ".join(["(',' || tags || ',') LIKE ? ESCAPE '\\'" for _ in stripped_tags])
            tag_params = [f"%,{_escape_like(tag)},%" for tag in stripped_tags]

            where_clause = f"WHERE ({tag_conditions}) AND deleted_at IS NULL AND (embedding_pending IS NULL OR embedding_pending = 0)"
            if not include_superseded:
                where_clause += " AND (superseded_by IS NULL OR superseded_by = '')"
            if time_start is not None:
                where_clause += " AND created_at >= ?"
                tag_params.append(time_start)

            def _search_by_tag(wc=where_clause, tp=tag_params):
                cursor = self.conn.execute(f'''
                    SELECT content_hash, content, tags, memory_type, metadata,
                           created_at, updated_at, created_at_iso, updated_at_iso
                    FROM memories
                    {wc}
                    ORDER BY created_at DESC
                ''', tp)
                return cursor.fetchall()

            rows = await self._execute_with_retry(_search_by_tag)

            results = []
            for row in rows:
                try:
                    content_hash, content, tags_str, memory_type, metadata_str = row[:5]
                    created_at, updated_at, created_at_iso, updated_at_iso = row[5:]

                    memory_tags = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
                    metadata = self._safe_json_loads(metadata_str, "memory_metadata")

                    memory = Memory(
                        content=content,
                        content_hash=content_hash,
                        tags=memory_tags,
                        memory_type=memory_type,
                        metadata=metadata,
                        created_at=created_at,
                        updated_at=updated_at,
                        created_at_iso=created_at_iso,
                        updated_at_iso=updated_at_iso
                    )

                    results.append(memory)

                except Exception as parse_error:
                    logger.warning("Failed to parse memory result: %s", _sanitize_log_value(parse_error))
                    continue

            logger.info("Found %d memories with tags: %s", len(results), _sanitize_log_value(tags))
            return results

        except Exception as e:
            logger.error("Failed to search by tags: %s", _sanitize_log_value(e))
            logger.error("%s", _sanitize_log_value(traceback.format_exc()))
            return []

    async def search_by_tags(
        self,
        tags: List[str],
        operation: str = "AND",
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        include_pending: bool = False,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """Search memories by tags with AND/OR operation and optional time filtering.

        include_pending=True keeps embedding_pending rows — used by hybrid DELETE paths that
        collect hashes to queue for the secondary backend (a pending row deleted on the primary
        must still be queued for deletion remotely, or other devices keep the copy — Greptile P1).
        Default False excludes pending (this is a SEARCH surface for users).
        include_superseded=False hides rows replaced by a newer version (#1803);
        default True keeps them for the delete and maintenance callers.
        """
        try:
            if not self.conn:
                logger.error("Database not initialized")
                return []

            if not tags:
                return []

            normalized_operation = operation.strip().upper() if isinstance(operation, str) else "AND"
            if normalized_operation not in {"AND", "OR"}:
                logger.warning("Unsupported tag operation %s; defaulting to AND", operation)
                normalized_operation = "AND"

            stripped_tags = [tag.strip() for tag in tags]
            comparator = " AND " if normalized_operation == "AND" else " OR "
            tag_conditions = comparator.join(["(',' || tags || ',') LIKE ? ESCAPE '\\'" for _ in stripped_tags])
            tag_params = [f"%,{_escape_like(tag)},%" for tag in stripped_tags]

            where_conditions = [f"({tag_conditions})"] if tag_conditions else []
            pending_pred = "" if include_pending else " AND (embedding_pending IS NULL OR embedding_pending = 0)"
            where_conditions.append(f"deleted_at IS NULL{pending_pred}")
            if not include_superseded:
                where_conditions.append("(superseded_by IS NULL OR superseded_by = '')")
            if time_start is not None:
                where_conditions.append("created_at >= ?")
                tag_params.append(time_start)
            if time_end is not None:
                where_conditions.append("created_at <= ?")
                tag_params.append(time_end)

            where_clause = f"WHERE {' AND '.join(where_conditions)}" if where_conditions else ""

            def _search_by_tags(wc=where_clause, tp=tag_params):
                cursor = self.conn.execute(f'''
                    SELECT content_hash, content, tags, memory_type, metadata,
                           created_at, updated_at, created_at_iso, updated_at_iso
                    FROM memories
                    {wc}
                    ORDER BY updated_at DESC
                ''', tp)
                return cursor.fetchall()

            rows = await self._execute_with_retry(_search_by_tags)

            results = []
            for row in rows:
                try:
                    content_hash, content, tags_str, memory_type, metadata_str, created_at, updated_at, created_at_iso, updated_at_iso = row

                    memory_tags = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
                    metadata = self._safe_json_loads(metadata_str, "memory_metadata")

                    memory = Memory(
                        content=content,
                        content_hash=content_hash,
                        tags=memory_tags,
                        memory_type=memory_type,
                        metadata=metadata,
                        created_at=created_at,
                        updated_at=updated_at,
                        created_at_iso=created_at_iso,
                        updated_at_iso=updated_at_iso
                    )

                    results.append(memory)

                except Exception as parse_error:
                    logger.warning("Failed to parse memory result: %s", _sanitize_log_value(parse_error))
                    continue

            logger.info("Found %s memories with tags: %s (operation: %s)", len(results), _sanitize_log_value(tags), _sanitize_log_value(operation))
            return results

        except Exception as e:
            logger.error("Failed to search by tags with operation %s: %s", _sanitize_log_value(operation), _sanitize_log_value(e))
            logger.error("%s", _sanitize_log_value(traceback.format_exc()))
            return []

    async def search_by_tag_chronological(self, tags: List[str], limit: int = None, offset: int = 0) -> List[Memory]:
        """Search memories by tags with chronological ordering and database-level pagination."""
        try:
            if not self.conn:
                logger.error("Database not initialized")
                return []

            if not tags:
                return []

            stripped_tags = [tag.strip() for tag in tags]
            tag_conditions = " OR ".join(["(',' || tags || ',') LIKE ? ESCAPE '\\'" for _ in stripped_tags])
            tag_params = [f"%,{_escape_like(tag)},%" for tag in stripped_tags]

            query = f"""
                SELECT content_hash, content, tags, memory_type, metadata,
                       created_at, updated_at, created_at_iso, updated_at_iso
                FROM memories
                WHERE ({tag_conditions})
                AND deleted_at IS NULL AND (embedding_pending IS NULL OR embedding_pending = 0)
                ORDER BY created_at DESC
            """

            if limit is not None:
                query += " LIMIT ?"
                tag_params.append(int(limit))
            if offset > 0:
                query += " OFFSET ?"
                tag_params.append(int(offset))

            def _search_chronological(q=query, tp=tag_params):
                cursor = self.conn.execute(q, tp)
                return cursor.fetchall()

            rows = await self._execute_with_retry(_search_chronological)
            results = []

            for row in rows:
                try:
                    content_hash, content, tags_str, memory_type, metadata_str, created_at, updated_at, created_at_iso, updated_at_iso = row

                    memory_tags = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
                    metadata = self._safe_json_loads(metadata_str, "memory_metadata")

                    memory = Memory(
                        content=content,
                        content_hash=content_hash,
                        tags=memory_tags,
                        memory_type=memory_type,
                        metadata=metadata,
                        created_at=created_at,
                        updated_at=updated_at,
                        created_at_iso=created_at_iso,
                        updated_at_iso=updated_at_iso
                    )

                    results.append(memory)

                except Exception as parse_error:
                    logger.warning("Failed to parse memory result: %s", _sanitize_log_value(parse_error))
                    continue

            logger.info("Found %s memories with tags: %s using database-level pagination (limit=%s, offset=%s)", len(results), _sanitize_log_value(tags), limit, offset)
            return results

        except Exception as e:
            logger.error("Failed to search by tags chronologically: %s", _sanitize_log_value(e))
            logger.error("%s", _sanitize_log_value(traceback.format_exc()))
            return []

    async def get_by_hash(self, content_hash: str, store: Optional[str] = None) -> Optional[Memory]:
        """Get a memory by its content hash.

        When ``store`` is provided the lookup is scoped to that partition, so a
        hash belonging to another store is reported as missing. ``None`` keeps
        the historical unscoped lookup.
        """
        try:
            if not self.conn:
                return None

            def _get_by_hash():
                # Direct lookup by exact hash is NOT a discovery/search surface, so it does
                # NOT apply the embedding_pending guardrail (§8.3 excludes pending from
                # SEARCH, not from a caller that already knows the hash). Internal sync/
                # metadata-repair paths rely on this seeing pending rows; filtering here made
                # them treat a pending memory as missing and skip the repair (Greptile P1).
                sql = '''
                    SELECT content_hash, content, tags, memory_type, metadata,
                           created_at, updated_at, created_at_iso, updated_at_iso
                    FROM memories WHERE content_hash = ? AND deleted_at IS NULL
                '''
                lookup_params = [content_hash]
                if store is not None:
                    sql += " AND store = ?"
                    lookup_params.append(store)
                cursor = self.conn.execute(sql, tuple(lookup_params))
                return cursor.fetchone()

            row = await self._execute_with_retry(_get_by_hash)
            if not row:
                return None

            content_hash_val, content, tags_str, memory_type, metadata_str = row[:5]
            created_at, updated_at, created_at_iso, updated_at_iso = row[5:]

            tags_list = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
            metadata = self._safe_json_loads(metadata_str, "memory_retrieval")

            memory = Memory(
                content=content,
                content_hash=content_hash_val,
                tags=tags_list,
                memory_type=memory_type,
                metadata=metadata,
                created_at=created_at,
                updated_at=updated_at,
                created_at_iso=created_at_iso,
                updated_at_iso=updated_at_iso
            )

            return memory

        except Exception as e:
            logger.error("Failed to get memory by hash %s: %s", _sanitize_log_value(content_hash), _sanitize_log_value(e))
            return None

    async def get_all_content_hashes(self, include_deleted: bool = False) -> Set[str]:
        """Get all content hashes in database for bulk existence checking."""
        try:
            if not self.conn:
                return set()

            def _get_hashes():
                if include_deleted:
                    cursor = self.conn.execute('SELECT content_hash FROM memories')
                else:
                    cursor = self.conn.execute('SELECT content_hash FROM memories WHERE deleted_at IS NULL')
                return cursor.fetchall()

            rows = await self._execute_with_retry(_get_hashes)
            return {row[0] for row in rows}

        except Exception as e:
            logger.error("Failed to get all content hashes: %s", _sanitize_log_value(e))
            return set()

    async def list_content_hashes_page(self, after_id: int = 0, limit: int = 1000, include_deleted: bool = False) -> "List[Tuple[int, str]]":
        """Cursor-paginated (id ASC, id > after_id) list of (id, content_hash)."""
        try:
            if not self.conn:
                return []
            def _page():
                if include_deleted:
                    sql = 'SELECT id, content_hash FROM memories WHERE id > ? ORDER BY id ASC LIMIT ?'
                else:
                    sql = 'SELECT id, content_hash FROM memories WHERE deleted_at IS NULL AND id > ? ORDER BY id ASC LIMIT ?'
                return self.conn.execute(sql, (after_id, limit)).fetchall()
            rows = await self._execute_with_retry(_page)
            return [(row[0], row[1]) for row in rows]
        except Exception as e:
            logger.error('list_content_hashes_page failed: %s', _sanitize_log_value(e))
            raise

    async def get_by_exact_content(self, content: str, store: Optional[str] = None) -> List[Memory]:
        """Retrieve memories by exact content match. Scoped to store partition when given (#1466)."""
        try:
            if not self.conn:
                return []

            def _get_by_exact_content():
                sql = '''
                    SELECT content, tags, memory_type, metadata, content_hash,
                           created_at, created_at_iso, updated_at, updated_at_iso
                    FROM memories
                    WHERE content LIKE '%' || ? || '%' ESCAPE '\\' COLLATE NOCASE
                    AND deleted_at IS NULL AND (embedding_pending IS NULL OR embedding_pending = 0)
                '''
                params = [_escape_like(content)]
                if store is not None:
                    sql += ' AND store = ?'
                    params.append(store)
                sql += ' ORDER BY created_at DESC'
                cursor = self.conn.execute(sql, tuple(params))
                return cursor.fetchall()

            memories = []
            for row in await self._execute_with_retry(_get_by_exact_content):
                content_str, tags_str, memory_type, metadata_str, content_hash, \
                    created_at, created_at_iso, updated_at, updated_at_iso = row

                metadata = self._safe_json_loads(metadata_str, "get_by_exact_content")
                tags_list = [tag.strip() for tag in tags_str.split(',')] if tags_str else []

                memory = Memory(
                    content=content_str,
                    content_hash=content_hash,
                    tags=tags_list,
                    memory_type=memory_type,
                    metadata=metadata,
                    created_at=created_at,
                    created_at_iso=created_at_iso,
                    updated_at=updated_at,
                    updated_at_iso=updated_at_iso
                )
                memories.append(memory)

            return memories

        except Exception as e:
            logger.error("Error in exact content match: %s", _sanitize_log_value(e))
            return []

    async def _get_supersession_map(
        self, content_hashes: list, store: Optional[str] = None
    ) -> Dict[str, Tuple[Optional[str], Optional[float]]]:
        """SQLite implementation of the batched supersession-lineage lookup (issue #1724).

        Returns content_hash -> (superseded_by, effective superseded_at), where
        the effective time is superseded_at when known (migration 021), else
        the successor's created_at. Deleted rows and deleted successors are
        excluded (repository rule: successor lookups must be live-row only).
        """
        mapping: Dict[str, Tuple[Optional[str], Optional[float]]] = {}
        if not content_hashes or not self.conn:
            return mapping
        try:
            for batch_start in range(0, len(content_hashes), 999):
                batch = content_hashes[batch_start:batch_start + 999]
                placeholders = ",".join("?" for _ in batch)
                store_pred = " AND m.store = ?" if store is not None else ""
                params = list(batch) + ([store] if store is not None else [])

                def _lookup(ph=placeholders, sp=store_pred, p=tuple(params)):
                    return self.conn.execute(
                        "SELECT m.content_hash, m.superseded_by, "
                        "COALESCE(m.superseded_at, (SELECT s.created_at FROM memories s "
                        "WHERE s.content_hash = m.superseded_by AND s.deleted_at IS NULL)) "
                        f"FROM memories m WHERE m.content_hash IN ({ph}) "
                        f"AND m.deleted_at IS NULL{sp}",
                        p,
                    ).fetchall()

                for h, sup_by, sup_at in await self._execute_with_retry(_lookup):
                    mapping[h] = (sup_by or None, sup_at)
        except Exception as e:
            logger.warning(
                "Supersession lineage lookup failed, continuing without: %s",
                _sanitize_log_value(str(e)),
            )
        return mapping

    async def get_all_memories(
        self,
        limit: int = None,
        offset: int = 0,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        include_embeddings: bool = False,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
        exclude_pending: bool = False,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """Get all memories in storage ordered by creation time (newest first).

        exclude_pending=True hides embedding_pending rows — use it when this method
        backs a SEARCH surface (e.g. the /search/by-tag endpoint). Default False keeps
        the full listing for sync/reconciliation/export paths (they must see pending).
        include_superseded=False hides rows replaced by a newer version, as
        retrieve() does (#1803); default True keeps them for the same paths.
        """
        try:
            await self.initialize()

            query = '''
                SELECT m.content_hash, m.content, m.tags, m.memory_type, m.metadata,
                       m.created_at, m.updated_at, m.created_at_iso, m.updated_at_iso,
                       e.content_embedding
                FROM memories m
                LEFT JOIN memory_embeddings e ON m.id = e.rowid
            '''

            params = []
            where_conditions = []

            where_conditions.append('m.deleted_at IS NULL')

            if exclude_pending:
                where_conditions.append('(m.embedding_pending IS NULL OR m.embedding_pending = 0)')

            if not include_superseded:
                where_conditions.append("(m.superseded_by IS NULL OR m.superseded_by = '')")

            if store is not None:
                where_conditions.append('m.store = ?')
                params.append(store)

            if memory_type is not None:
                where_conditions.append('m.memory_type = ?')
                params.append(memory_type)

            if tags and len(tags) > 0:
                stripped_tags = [tag.strip() for tag in tags]
                joiner = " AND " if tag_match == "all" else " OR "
                tag_conditions = joiner.join(
                    [
                        "(',' || m.tags || ',') LIKE ? ESCAPE '\\'"
                        for _ in stripped_tags
                    ]
                )
                where_conditions.append(f"({tag_conditions})")
                params.extend([f"%,{_escape_like(tag)},%" for tag in stripped_tags])

            if agent_id is not None:
                where_conditions.append(
                    "(json_extract(m.metadata,'$.agent_id') = ? OR (',' || m.tags || ',') LIKE ? ESCAPE '\\')"
                )
                params.extend([agent_id, f"%,agent:{_escape_like(agent_id.strip())},%"])

            self._apply_stale_days_filter(where_conditions, params, stale_days, table_alias="m")

            query += ' WHERE ' + ' AND '.join(where_conditions)
            query += ' ORDER BY m.created_at DESC, m.content_hash DESC'

            if limit is not None:
                query += ' LIMIT ?'
                params.append(limit)

            if offset > 0:
                query += ' OFFSET ?'
                params.append(offset)

            def _get_all(q=query, p=params):
                cursor = self.conn.execute(q, p)
                return cursor.fetchall()

            memories = []
            for row in await self._execute_with_retry(_get_all):
                memory = self._row_to_memory(row)
                if memory:
                    memories.append(memory)

            return memories

        except Exception as e:
            logger.error("Error getting all memories: %s", _sanitize_log_value(e))
            if should_raise_read_error():
                raise
            return []

    async def get_stores(self) -> List[str]:
        """Name of every store with at least one live memory, in name order."""
        try:
            await self.initialize()

            def _get_stores():
                cursor = self.conn.execute(
                    "SELECT DISTINCT COALESCE(store, 'default') FROM memories "
                    "WHERE deleted_at IS NULL ORDER BY 1"
                )
                return [row[0] for row in cursor.fetchall()]

            return await self._execute_with_retry(_get_stores)

        except Exception as e:
            logger.error("Error listing stores: %s", _sanitize_log_value(e))
            if should_raise_read_error():
                raise
            return []

    async def get_recent_memories(self, n: int = 10) -> List[Memory]:
        """Get n most recent memories."""
        return await self.get_all_memories(limit=n, offset=0)

    async def get_largest_memories(self, n: int = 10) -> List[Memory]:
        """Get n largest memories by content length."""
        try:
            await self.initialize()

            query = """
                SELECT content_hash, content, tags, memory_type, metadata, created_at, updated_at
                FROM memories
                WHERE deleted_at IS NULL
                ORDER BY LENGTH(content) DESC
                LIMIT ?
            """

            def _get_largest(q=query, _n=n):
                cursor = self.conn.execute(q, (_n,))
                return cursor.fetchall()

            rows = await self._execute_with_retry(_get_largest)
            memories = []
            for row in rows:
                try:
                    memory = Memory(
                        content_hash=row[0],
                        content=row[1],
                        tags=[t.strip() for t in row[2].split(",") if t.strip()] if row[2] else [],
                        memory_type=row[3],
                        metadata=self._safe_json_loads(row[4], "get_largest_memories"),
                        created_at=row[5],
                        updated_at=row[6]
                    )
                    memories.append(memory)
                except Exception as parse_error:
                    logger.warning("Failed to parse memory %s: %s", row[0], _sanitize_log_value(parse_error))
                    continue

            return memories

        except Exception as e:
            logger.error("Error getting largest memories: %s", _sanitize_log_value(e))
            return []

    async def get_memory_timestamps(self, days: Optional[int] = None, store: Optional[str] = None) -> List[float]:
        """Get memory creation timestamps only, without loading full memory objects.

        When ``store`` is provided, timestamps are limited to that partition.
        """
        try:
            await self.initialize()

            def _get_timestamps():
                conditions = ["deleted_at IS NULL"]
                ts_params: List[Any] = []
                if days is not None:
                    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
                    conditions.append("created_at >= ?")
                    ts_params.append(cutoff.timestamp())
                if store is not None:
                    conditions.append("store = ?")
                    ts_params.append(store)
                cursor = self.conn.execute(
                    """
                    SELECT created_at
                    FROM memories
                    WHERE """ + " AND ".join(conditions) + """
                    ORDER BY created_at DESC
                    """,
                    tuple(ts_params),
                )
                return cursor.fetchall()

            rows = await self._execute_with_retry(_get_timestamps)
            timestamps = [row[0] for row in rows if row[0] is not None]

            return timestamps

        except Exception as e:
            logger.error("Error getting memory timestamps: %s", _sanitize_log_value(e))
            return []

    async def count_all_memories(
        self,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
        include_superseded: bool = True,
    ) -> int:
        """Count memories, preserving read errors during destructive maintenance."""
        try:
            await self.initialize()

            conditions = []
            params = []

            if store is not None:
                conditions.append('store = ?')
                params.append(store)

            if memory_type is not None:
                conditions.append('memory_type = ?')
                params.append(memory_type)

            if tags:
                stripped_tags = [tag.strip() for tag in tags]
                joiner = " AND " if tag_match == "all" else " OR "
                tag_conditions = joiner.join(
                    [
                        "(',' || tags || ',') LIKE ? ESCAPE '\\'"
                        for _ in stripped_tags
                    ]
                )
                conditions.append(f"({tag_conditions})")
                params.extend([f"%,{_escape_like(tag)},%" for tag in stripped_tags])

            if agent_id is not None:
                conditions.append(
                    "(json_extract(metadata,'$.agent_id') = ? OR (',' || tags || ',') LIKE ? ESCAPE '\\')"
                )
                params.extend([agent_id, f"%,agent:{_escape_like(agent_id.strip())},%"])

            self._apply_stale_days_filter(conditions, params, stale_days)

            if not include_superseded:
                conditions.append("(superseded_by IS NULL OR superseded_by = '')")

            conditions.append('deleted_at IS NULL')
            count_query = 'SELECT COUNT(*) FROM memories WHERE ' + ' AND '.join(conditions)
            count_params = tuple(params)

            def _count():
                cursor = self.conn.execute(count_query, count_params)
                result = cursor.fetchone()
                return result[0] if result else 0

            return await self._execute_with_retry(_count)

        except Exception as e:
            logger.error("Error counting memories: %s", _sanitize_log_value(e))
            if should_raise_read_error():
                raise
            return 0

    async def get_all_tags(self) -> List[str]:
        """Every tag on a live memory, once each, sorted.

        The MCP resources ``memory://tags`` and ``memory://tag/<tag>`` read
        this. Without it the base-class stub answered ``[]`` on sqlite-vec and
        hybrid, so those resources never showed a tag.
        """
        return sorted(entry["tag"] for entry in await self.get_all_tags_with_counts())

    async def get_all_tags_with_counts(self, store: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all tags with their usage counts.

        When ``store`` is provided, counts are limited to that partition.
        """
        try:
            await self.initialize()

            def _get_tags():
                sql = '''
                    SELECT tags
                    FROM memories
                    WHERE tags IS NOT NULL AND tags != '' AND deleted_at IS NULL
                '''
                if store is not None:
                    sql += " AND store = ?"
                    cursor = self.conn.execute(sql, (store,))
                else:
                    cursor = self.conn.execute(sql)
                return cursor.fetchall()

            rows = await self._execute_with_retry(_get_tags)

            await asyncio.sleep(0)

            tag_counter = Counter(
                tag.strip()
                for (tag_string,) in rows
                if tag_string
                for tag in tag_string.split(",")
                if tag.strip()
            )

            return [{"tag": tag, "count": count} for tag, count in tag_counter.most_common()]

        except sqlite3.Error as e:
            logger.error("Database error getting tags with counts: %s", _sanitize_log_value(e))
            return []
        except Exception as e:
            logger.error("Unexpected error getting tags with counts: %s", _sanitize_log_value(e))
            raise

    async def get_type_counts(self, store: Optional[str] = None) -> Dict[str, int]:
        """Count live memories per memory type.

        Errors propagate, so a failed count is not shown as an empty store.

        Args:
            store: Store to count in, or None for all stores.

        Returns:
            Dictionary mapping memory type names to counts.
        """
        if not self.conn:
            return {}
        scope = "" if store is None else " AND store = ?"
        params = () if store is None else (store,)

        def _count():
            return self.conn.execute(
                "SELECT COALESCE(NULLIF(memory_type, ''), 'untyped') AS mem_type, "
                "COUNT(*) FROM memories "
                f"WHERE deleted_at IS NULL{scope} GROUP BY mem_type",
                params,
            ).fetchall()

        rows = await self._execute_with_retry(_count)
        return {row[0]: row[1] for row in rows}

    async def get_relationship_type_distribution(
        self, store: Optional[str] = None
    ) -> Dict[str, int]:
        """Get distribution of relationship types for live memory edges.

        Excludes edges whose source or target memory is deleted or missing.
        Errors propagate, so a failed count is not shown as an empty chart.

        Args:
            store: Store to count in, or None for all stores.

        Returns:
            Dictionary mapping relationship type names to counts, ordered by
            count descending and type name ascending.
        """
        if not self.conn:
            return {}

        store_clause = ""
        params: tuple = ()
        if store is not None:
            store_clause = " AND source.store = ? AND target.store = ?"
            params = (store, store)

        def _get_rel_distribution():
            cursor = self.conn.execute(
                f"""
                SELECT
                    CASE
                        WHEN mg.relationship_type IS NULL OR mg.relationship_type = '' THEN 'untyped'
                        ELSE mg.relationship_type
                    END AS rel_type,
                    COUNT(*) AS count
                FROM memory_graph mg
                JOIN memories source ON source.content_hash = mg.source_hash
                 AND source.deleted_at IS NULL
                JOIN memories target ON target.content_hash = mg.target_hash
                 AND target.deleted_at IS NULL
                WHERE 1 = 1{store_clause}
                GROUP BY rel_type
                ORDER BY count DESC, rel_type ASC
                """,
                params,
            )
            return cursor.fetchall()

        rows = await self._execute_with_retry(_get_rel_distribution)
        return {row[0]: row[1] for row in rows}

    async def count_connected_memories(self, store: Optional[str] = None) -> Optional[int]:
        """Count live memories with at least one drawable memory-to-memory edge.

        Same selection as ``get_graph_visualization_data`` with
        ``min_connections=1`` and no limit: both endpoints live and in scope,
        either end of the edge counts, has_entity rows excluded.
        """
        try:
            if not self.conn:
                return None
            scope = "" if store is None else " AND m.store = ? AND target.store = ?"
            params = () if store is None else (store, store)

            def _count():
                return self.conn.execute(_MEMORY_LINKS_CTE + """
                    SELECT COUNT(DISTINCT m.content_hash)
                    FROM memories m
                    INNER JOIN links mg ON m.content_hash = mg.source_hash
                    INNER JOIN memories target
                      ON target.content_hash = mg.target_hash
                     AND target.deleted_at IS NULL
                    WHERE m.deleted_at IS NULL
                """ + scope, params).fetchone()[0]

            return await self._execute_with_retry(_count)
        except sqlite3.Error as e:
            logger.error("Database error counting connected memories: %s", _sanitize_log_value(e))
            return None

    async def get_graph_visualization_data(
        self,
        limit: int = 100,
        min_connections: int = 1,
        store: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get graph data for visualization in D3.js-compatible format.

        When ``store`` is provided the node selection (including ``limit``) is
        restricted to that partition, so another store's densely connected
        nodes cannot crowd out the requested scope.
        """
        try:
            if not self.conn:
                logger.error("Database not initialized")
                return _empty_graph_visualization(limit, min_connections)

            def _get_graph_nodes():
                node_params = []
                target_join = """
                    INNER JOIN memories target
                      ON target.content_hash = mg.target_hash
                     AND target.deleted_at IS NULL
                """
                if store is not None:
                    target_join += " AND target.store = ?"
                    node_params.append(store)

                store_filter = ""
                if store is not None:
                    store_filter = " AND m.store = ?"
                    node_params.append(store)
                node_params.extend([min_connections, limit])
                cursor = self.conn.execute(_MEMORY_LINKS_CTE + """
                    SELECT
                        m.content_hash,
                        m.content,
                        m.memory_type,
                        m.created_at,
                        m.updated_at,
                        m.tags,
                        m.metadata,
                        COUNT(DISTINCT mg.target_hash) as connection_count
                    FROM memories m
                    INNER JOIN links mg ON m.content_hash = mg.source_hash
                """ + target_join + """
                    WHERE m.deleted_at IS NULL
                """ + store_filter + """
                    GROUP BY m.content_hash
                    HAVING connection_count >= ?
                    ORDER BY connection_count DESC
                    LIMIT ?
                """, tuple(node_params))
                return cursor.fetchall()

            nodes = []
            node_hashes = set()

            for row in await self._execute_with_retry(_get_graph_nodes):
                content_hash, content, memory_type, created_at, updated_at, tags_str, metadata_str, connection_count = row

                tags_list = []
                if tags_str:
                    tags_list = [tag.strip() for tag in tags_str.split(",") if tag.strip()]

                metadata = self._safe_json_loads(metadata_str, "get_graph_visualization_data")

                nodes.append({
                    "id": content_hash,
                    "type": memory_type or "untyped",
                    "content": content[:100] if content else "",
                    "connections": connection_count,
                    "created_at": created_at,
                    "updated_at": updated_at,
                    "quality_score": metadata.get("quality_score", 0.5),
                    "tags": tags_list
                })
                node_hashes.add(content_hash)

            if node_hashes:
                # Bind only the source side (one placeholder per node) and filter
                # the target in Python. This keeps the bound-variable count at N
                # instead of 2*N, so large node limits stay well under SQLite's
                # variable cap; the source_hash index still drives the lookup.
                placeholders = ",".join("?" * len(node_hashes))
                query = f"""
                    SELECT
                        source_hash,
                        target_hash,
                        relationship_type,
                        similarity,
                        connection_types
                    FROM memory_graph
                    WHERE source_hash IN ({placeholders})
                """

                def _get_graph_edges(q=query, nh=node_hashes):
                    cursor = self.conn.execute(q, list(nh))
                    return cursor.fetchall()

                edges = []
                for row in await self._execute_with_retry(_get_graph_edges):
                    source, target, rel_type, similarity, conn_types = row

                    # Keep only edges whose target is also in the rendered node set
                    if target not in node_hashes:
                        continue

                    edges.append({
                        "source": source,
                        "target": target,
                        "relationship_type": rel_type or "related",
                        "similarity": similarity if similarity is not None else 0.5,
                        "connection_types": conn_types or ""
                    })

            else:
                edges = []

            return {
                "nodes": nodes,
                "edges": edges,
                "meta": {
                    "total_nodes": len(nodes),
                    "total_edges": len(edges),
                    "min_connections": min_connections,
                    "limit": limit
                }
            }

        except sqlite3.Error as e:
            logger.error("Database error getting graph visualization data: %s", _sanitize_log_value(e))
            return _empty_graph_visualization(limit, min_connections)
        except Exception as e:
            logger.error("Unexpected error getting graph visualization data: %s", _sanitize_log_value(e))
            return _empty_graph_visualization(limit, min_connections)

    async def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        try:
            if not self.conn:
                return {"error": "Database not initialized"}

            def _get_stats():
                week_ago = time.time() - (7 * 24 * 60 * 60)
                total = self.conn.execute(
                    'SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL'
                ).fetchone()[0]
                tag_rows = self.conn.execute(
                    'SELECT tags FROM memories WHERE tags IS NOT NULL AND tags != "" AND deleted_at IS NULL'
                ).fetchall()
                this_week = self.conn.execute(
                    'SELECT COUNT(*) FROM memories WHERE created_at >= ? AND deleted_at IS NULL',
                    (week_ago,)
                ).fetchone()[0]
                return total, tag_rows, this_week

            total_memories, tag_rows, memories_this_week = await self._execute_with_retry(_get_stats)

            unique_tags = len(set(
                tag.strip()
                for (tag_string,) in tag_rows
                if tag_string
                for tag in tag_string.split(",")
                if tag.strip()
            ))

            file_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0

            return {
                "backend": "sqlite-vec",
                "total_memories": total_memories,
                "unique_tags": unique_tags,
                "memories_this_week": memories_this_week,
                "database_size_bytes": file_size,
                "database_size_mb": round(file_size / (1024 * 1024), 2),
                "embedding_model": self.embedding_model_name,
                "embedding_dimension": self.embedding_dimension
            }

        except sqlite3.Error as e:
            logger.error("Database error getting stats: %s", _sanitize_log_value(e))
            return {"error": f"Database error: {str(e)}"}
        except OSError as e:
            logger.error("File system error getting stats: %s", _sanitize_log_value(e))
            return {"error": f"File system error: {str(e)}"}
        except Exception as e:
            logger.error("Unexpected error getting stats: %s", _sanitize_log_value(e))
            return {"error": f"Unexpected error: {str(e)}"}

    def sanitized(self, tags):
        """Sanitize and normalize tags to a JSON string."""
        if tags is None:
            return json.dumps([])

        if isinstance(tags, str):
            tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
        elif isinstance(tags, list):
            tags = [str(tag).strip() for tag in tags if str(tag).strip()]
        else:
            return json.dumps([])

        return json.dumps(tags)

    async def recall(self, query: Optional[str] = None, n_results: int = 5, start_timestamp: Optional[float] = None, end_timestamp: Optional[float] = None, store: Optional[str] = None) -> List[MemoryQueryResult]:
        """Retrieve memories with combined time filtering and optional semantic search."""
        try:
            if not self.conn:
                logger.error("Database not initialized, cannot retrieve memories")
                return []

            time_conditions = []
            params = []

            if start_timestamp is not None:
                time_conditions.append("created_at >= ?")
                params.append(float(start_timestamp))

            if end_timestamp is not None:
                time_conditions.append("created_at <= ?")
                params.append(float(end_timestamp))

            time_where = " AND ".join(time_conditions) if time_conditions else ""

            logger.info("Time filtering conditions: %s, params: %s", _sanitize_log_value(time_where), _sanitize_log_value(params))

            if query and self.embedding_model:
                try:
                    query_embedding = self._generate_embedding(query)

                    # Filter eligible rows inside KNN so excluded neighbors do not consume k.
                    memory_filter = "deleted_at IS NULL AND (embedding_pending IS NULL OR embedding_pending = 0)"
                    if time_where:
                        memory_filter += f" AND {time_where}"
                    # recall() is a retrieval path, so it must hide superseded
                    # rows exactly like retrieve() does. mark_superseded_batch()
                    # only writes the column, so this cannot be filtered later.
                    memory_filter += " AND (superseded_by IS NULL OR superseded_by = '')"
                    filter_params = list(params)
                    if store is not None:
                        # Scope the KNN candidates to the requested partition so
                        # another store's hits cannot consume the k budget.
                        memory_filter += " AND store = ?"
                        filter_params.append(store)
                    # recall() takes no tags, so search-hidden types are always
                    # left out, inside the KNN like the filters above (#2117).
                    visible_predicate, visible_params = _search_visible_predicate("memory_type")
                    memory_filter += f" AND {visible_predicate}"
                    filter_params.extend(visible_params)

                    base_query = f'''
                        SELECT m.content_hash, m.content, m.tags, m.memory_type, m.metadata,
                               m.created_at, m.updated_at, m.created_at_iso, m.updated_at_iso,
                               e.distance
                        FROM memories m
                        JOIN (
                            SELECT rowid, distance
                            FROM memory_embeddings
                            WHERE content_embedding MATCH ? AND k = ?
                              AND rowid IN (SELECT id FROM memories WHERE {memory_filter})
                        ) e ON m.id = e.rowid
                    '''

                    base_query += " ORDER BY e.distance"

                    query_params = [serialize_float32(query_embedding), n_results] + filter_params

                    def _recall_semantic(bq=base_query, qp=query_params):
                        cursor = self.conn.execute(bq, qp)
                        return cursor.fetchall()

                    rows = await self._execute_with_retry(_recall_semantic)
                    results = []
                    for row in rows:
                        try:
                            content_hash, content, tags_str, memory_type, metadata_str = row[:5]
                            created_at, updated_at, created_at_iso, updated_at_iso, distance = row[5:]

                            tags_list = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
                            metadata = self._safe_json_loads(metadata_str, "memory_metadata")

                            memory = Memory(
                                content=content,
                                content_hash=content_hash,
                                tags=tags_list,
                                memory_type=memory_type,
                                metadata=metadata,
                                created_at=created_at,
                                updated_at=updated_at,
                                created_at_iso=created_at_iso,
                                updated_at_iso=updated_at_iso
                            )

                            relevance_score = (
                                max(0.0, 1.0 - (float(distance) / 2.0))
                                if distance is not None
                                else 0.0
                            )

                            results.append(MemoryQueryResult(
                                memory=memory,
                                relevance_score=relevance_score,
                                debug_info={
                                    "distance": distance,
                                    "backend": "sqlite-vec",
                                    "time_filtered": bool(time_where),
                                }
                            ))

                        except Exception as parse_error:
                            logger.warning("Failed to parse memory result: %s", _sanitize_log_value(parse_error))
                            continue

                    logger.info("Retrieved %s memories for semantic query with time filter", len(results))
                    return results

                except Exception as query_error:
                    logger.error("Error in semantic search with time filter: %s", _sanitize_log_value(query_error))
                    logger.info("Falling back to time-based retrieval")

            where_parts = ["deleted_at IS NULL", "(embedding_pending IS NULL OR embedding_pending = 0)"]
            if time_where:
                where_parts.append(time_where)
            # Keep the time-only branch consistent with the semantic one: a
            # superseded memory is not a current answer either way.
            where_parts.append("(superseded_by IS NULL OR superseded_by = '')")
            tail_params = list(params)
            if store is not None:
                where_parts.append("store = ?")
                tail_params.append(store)
            # The newest rows are often run logs; leave them out before the
            # LIMIT, as the semantic branch does (#2117).
            visible_predicate, visible_params = _search_visible_predicate("memory_type")
            where_parts.append(visible_predicate)
            tail_params.extend(visible_params)

            base_query = '''
                SELECT content_hash, content, tags, memory_type, metadata,
                       created_at, updated_at, created_at_iso, updated_at_iso
                FROM memories
                WHERE ''' + " AND ".join(where_parts) + '''
                ORDER BY created_at DESC LIMIT ?
            '''
            tail_params.append(n_results)

            def _recall_timebased(bq=base_query, p=tuple(tail_params)):
                cursor = self.conn.execute(bq, p)
                return cursor.fetchall()

            time_rows = await self._execute_with_retry(_recall_timebased)

            results = []
            for row in time_rows:
                try:
                    content_hash, content, tags_str, memory_type, metadata_str = row[:5]
                    created_at, updated_at, created_at_iso, updated_at_iso = row[5:]

                    tags_list = [tag.strip() for tag in tags_str.split(",") if tag.strip()] if tags_str else []
                    metadata = self._safe_json_loads(metadata_str, "memory_metadata")

                    memory = Memory(
                        content=content,
                        content_hash=content_hash,
                        tags=tags_list,
                        memory_type=memory_type,
                        metadata=metadata,
                        created_at=created_at,
                        updated_at=updated_at,
                        created_at_iso=created_at_iso,
                        updated_at_iso=updated_at_iso
                    )

                    results.append(MemoryQueryResult(
                        memory=memory,
                        relevance_score=None,
                        debug_info={"backend": "sqlite-vec", "time_filtered": bool(time_where), "query_type": "time_based"}
                    ))

                except Exception as parse_error:
                    logger.warning("Failed to parse memory result: %s", _sanitize_log_value(parse_error))
                    continue

            logger.info("Retrieved %s memories for time-based query", len(results))
            return results

        except Exception as e:
            logger.error("Error in recall: %s", _sanitize_log_value(e))
            logger.error("%s", _sanitize_log_value(traceback.format_exc()))
            return []

    async def get_memories_by_time_range(
        self,
        start_time: float,
        end_time: float,
        include_embeddings: bool = False,
        exclude_pending: bool = False,
        store: Optional[str] = None,
    ) -> List[Memory]:
        """Get memories within a specific time range. Scoped to store partition when given (#1466).

        exclude_pending=True drops rows with embedding_pending=1, so a possibly-stale
        vector is never served as consistent (ADR-0016). Default False preserves the full
        set for internal callers that must see every row (delete, consolidation). The
        public search path (search_memories, time-only) passes True.
        """
        try:
            await self.initialize()

            pending_pred = " AND (m.embedding_pending IS NULL OR m.embedding_pending = 0)" if exclude_pending else ""
            pending_pred_nojoin = " AND (embedding_pending IS NULL OR embedding_pending = 0)" if exclude_pending else ""

            store_pred = " AND m.store = ?" if store is not None else ""
            store_pred_nojoin = " AND store = ?" if store is not None else ""

            if include_embeddings:
                sql = f'''
                    SELECT m.content_hash, m.content, m.tags, m.memory_type, m.metadata,
                           m.created_at, m.updated_at, m.created_at_iso, m.updated_at_iso,
                           e.content_embedding
                    FROM memories m
                    LEFT JOIN memory_embeddings e ON m.id = e.rowid
                    WHERE m.created_at BETWEEN ? AND ? AND m.deleted_at IS NULL{pending_pred}{store_pred}
                    ORDER BY m.created_at DESC
                '''
            else:
                sql = f'''
                    SELECT content_hash, content, tags, memory_type, metadata,
                           created_at, updated_at, created_at_iso, updated_at_iso
                    FROM memories
                    WHERE created_at BETWEEN ? AND ? AND deleted_at IS NULL{pending_pred_nojoin}{store_pred_nojoin}
                    ORDER BY created_at DESC
                '''

            def _get_by_time_range():
                params = [start_time, end_time]
                if store is not None:
                    params.append(store)
                cursor = self.conn.execute(sql, tuple(params))
                return cursor.fetchall()

            results = []
            for row in await self._execute_with_retry(_get_by_time_range):
                memory = self._row_to_memory(row)
                if memory is not None:
                    results.append(memory)

            logger.info("Retrieved %s memories in time range %s-%s", len(results), _sanitize_log_value(start_time), _sanitize_log_value(end_time))
            return results

        except Exception as e:
            logger.error("Error getting memories by time range: %s", _sanitize_log_value(e))
            return []

    async def get_memory_connections(self) -> Dict[str, int]:
        """Count graph neighbours per memory, keyed by content hash.

        Decay looks connections up by ``memory.content_hash``, so the keys
        must be hashes. Each neighbour counts once: symmetric relationships
        (``related``, ``contradicts``) are stored as two rows and would
        otherwise count twice. ``has_entity`` rows point at entity keys, not
        memories, and both ends must be live (not soft-deleted) memories.
        """
        try:
            await self.initialize()

            def _get_connections():
                cursor = self.conn.execute("""
                    WITH edges AS (
                        SELECT source_hash AS node, target_hash AS neighbour
                        FROM memory_graph
                        WHERE relationship_type IS NULL OR relationship_type != 'has_entity'
                        UNION
                        SELECT target_hash, source_hash
                        FROM memory_graph
                        WHERE relationship_type IS NULL OR relationship_type != 'has_entity'
                    )
                    SELECT e.node, COUNT(DISTINCT e.neighbour)
                    FROM edges e
                    JOIN memories a ON a.content_hash = e.node AND a.deleted_at IS NULL
                    JOIN memories b ON b.content_hash = e.neighbour AND b.deleted_at IS NULL
                    WHERE e.node != e.neighbour
                    GROUP BY e.node
                """)
                return cursor.fetchall()

            return dict(await self._execute_with_retry(_get_connections))

        except Exception as e:
            logger.error("Error getting memory connections: %s", _sanitize_log_value(e))
            return {}

    async def get_access_patterns(
        self, content_hashes: Optional[Sequence[str]] = None
    ) -> Dict[str, datetime]:
        """Get memory access pattern statistics.

        Args:
            content_hashes: Optional candidate window. When given, only these hashes are
                queried, so a consolidation run loads access times for the current batch
                instead of every ever-accessed memory in the store. An empty sequence
                means "no candidates" and returns ``{}`` without touching the database.
                ``None`` keeps the previous unbounded behaviour.
        """
        try:
            if content_hashes is not None:
                hashes = list(dict.fromkeys(content_hashes))
                if not hashes:
                    return {}
            else:
                hashes = None

            await self.initialize()

            def _get_access_patterns_all():
                cursor = self.conn.execute("""
                    SELECT content_hash, last_accessed
                    FROM memories
                    WHERE last_accessed IS NOT NULL AND deleted_at IS NULL
                    ORDER BY last_accessed DESC
                """)
                return cursor.fetchall()

            rows = []
            if hashes is None:
                rows = await self._execute_with_retry(_get_access_patterns_all)
            else:
                # SQLite caps host parameters per statement; chunk like the other
                # IN-clause call sites in this package do.
                for i in range(0, len(hashes), _IN_CLAUSE_CHUNK):
                    chunk = hashes[i:i + _IN_CLAUSE_CHUNK]
                    placeholders = ",".join("?" for _ in chunk)

                    def _get_access_patterns_scoped(ph=placeholders, c=chunk):
                        cursor = self.conn.execute(
                            f"SELECT content_hash, last_accessed "
                            f"FROM memories "
                            f"WHERE content_hash IN ({ph}) "
                            f"AND last_accessed IS NOT NULL AND deleted_at IS NULL "
                            f"ORDER BY last_accessed DESC",
                            c,
                        )
                        return cursor.fetchall()

                    rows.extend(await self._execute_with_retry(_get_access_patterns_scoped))

            patterns = {}
            for row in rows:
                content_hash, last_accessed = row
                try:
                    patterns[content_hash] = datetime.fromtimestamp(last_accessed, tz=timezone.utc)
                except Exception:
                    patterns[content_hash] = datetime.now(tz=timezone.utc)

            return patterns

        except Exception as e:
            logger.error("Error getting access patterns: %s", _sanitize_log_value(e))
            return {}
