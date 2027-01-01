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
Cloudflare storage backend for MCP Memory Service.
Provides cloud-native storage using Vectorize, D1, and R2.
"""

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..compat import _sanitize_log_value
from ..config import CLOUDFLARE_MAX_CONTENT_LENGTH
from ..models.memory import Memory, MemoryQueryResult, get_recency_reference_at
from ..quality.metadata_codec import PACKED_FIELDS
from .base import _ASCII_LOWER_TABLE, MemoryStorage, _matches_tag_filter
from .preconditions import UNSUPPORTED_MESSAGE
from .shared import (
    _access_metadata_merge_sql,
    _safe_json_loads,
    _search_visible_predicate,
)

logger = logging.getLogger(__name__)

# Vectorize caps topK at 50 when a query returns values or metadata
# (100 otherwise). Nothing on the query path reads match metadata: the
# memory is loaded from D1 by the match id, which store() writes as both
# the Vectorize id and the indexed memories.vector_id column. So every
# query here sets returnMetadata="none" and topK must be clamped to this
# ceiling or the API rejects the request with a 4xx and the retrieval
# raises instead of returning results.
# https://developers.cloudflare.com/vectorize/platform/limits/
_VECTORIZE_MAX_TOPK = 100


class _D1TombstoneRestoreIncomplete(RuntimeError):
    """A D1 restore batch failed before its active-row guard could pass."""


def _store_shares_vector_index(store: Optional[str]) -> bool:
    """True when ``store`` names a store that other stores' vectors surround.

    Vectorize holds every store's vectors in one index with no store filter, so
    a query for a named store competes with all of them for its topK slots
    (#2061). ``None``/``"all"`` are unscoped and the legacy ``"default"`` store
    is the single-store case, so a tagged query there keeps its
    ``n_results * 3`` page. An untagged query always asks for the whole
    100-neighbour page, whatever the store, because run logs are skipped on
    the D1 read and may be the nearest neighbours (#2117).
    """
    return store not in (None, "all", "default")


def _matches_in_window(
    matches: List[Dict[str, Any]],
    rows_by_vector_id: Dict[str, Dict[str, Any]],
    start_time: Optional[float],
    end_time: Optional[float],
) -> List[Dict[str, Any]]:
    """Leave out the matches whose D1 row was created outside the window.

    A match without a loaded row or a creation time is kept, as in ``recall()``.
    """
    start = float("-inf") if start_time is None else start_time
    end = float("inf") if end_time is None else end_time

    def in_window(match: Dict[str, Any]) -> bool:
        created_at = rows_by_vector_id.get(match.get("id"), {}).get("created_at")
        return not created_at or start <= created_at <= end

    return [match for match in matches if in_window(match)]


def _recall_ceiling_info(
    *,
    n_results: int,
    candidates_wanted: int,
    candidates_requested: int,
    candidates_returned: int,
    candidates_not_loaded: int,
    dropped_by_tag_filter: int,
    truncated_to_n_results: int,
    results_returned: int,
    dropped_as_hidden_type: int,
    dropped_by_type_filter: int = 0,
) -> Dict[str, Any]:
    """Describe how much of a retrieve() query the Vectorize ceiling cut off.

    Attached to every result's ``debug_info["retrieval"]`` so a caller can
    tell a clipped recall from a complete one (#1236). The page is treated as
    complete when Vectorize returned fewer neighbours than asked for — it had
    no more to give. When the page came back full at the ceiling, recall may
    be incomplete only if fewer than ``n_results`` results survived: every
    neighbour beyond the ceiling ranks below every neighbour on the page, so
    once ``n_results`` of them pass the tag filter (or the untagged page was
    as long as the caller asked) the first ``n_results`` are the true top
    matches and nothing beyond the cut could have displaced them.
    ``dropped_as_hidden_type`` counts search-hidden rows (run logs, #2117)
    that an untagged query skipped, ``dropped_by_type_filter`` the rows of
    another type when the caller asked for one.
    """
    ceiling = _VECTORIZE_MAX_TOPK
    ceiling_reached = candidates_returned >= ceiling
    return {
        "neighbour_ceiling": ceiling,
        "n_results": n_results,
        "candidates_wanted": candidates_wanted,
        "candidates_requested": candidates_requested,
        "candidates_returned": candidates_returned,
        "candidates_not_loaded": candidates_not_loaded,
        "dropped_by_tag_filter": dropped_by_tag_filter,
        "dropped_as_hidden_type": dropped_as_hidden_type,
        "dropped_by_type_filter": dropped_by_type_filter,
        "truncated_to_n_results": truncated_to_n_results,
        "results_returned": results_returned,
        "neighbour_ceiling_reached": ceiling_reached,
        "recall_may_be_incomplete": ceiling_reached and results_returned < n_results,
    }


def _warn_recall_may_be_incomplete(info: Dict[str, Any]) -> None:
    """Log a clipped recall described by ``_recall_ceiling_info``.

    Logged as well as attached to ``debug_info`` because an empty result list
    has nowhere to carry debug_info, and that is the worst case of #1236.
    """
    logger.warning(
        "Vectorize recall may be incomplete: the query page came back full at the "
        "%s-neighbour ceiling (wanted %s, requested %s, returned %s; %s dropped by the "
        "tag filter, %s not loaded for this store, %s hidden from search, %s outside "
        "the time window, %s results returned). A memory matching the query beyond "
        "the ceiling is unreachable from this call.",
        info["neighbour_ceiling"], _sanitize_log_value(info["candidates_wanted"]),
        _sanitize_log_value(info["candidates_requested"]), info["candidates_returned"],
        info["dropped_by_tag_filter"], info["candidates_not_loaded"],
        info["dropped_as_hidden_type"], info.get("dropped_outside_time_window", 0),
        info["results_returned"],
    )


def normalize_tags_for_search(tags: List[str]) -> List[str]:
    """Deduplicate and filter empty tag strings.

    Args:
        tags: List of tag strings (may contain duplicates or empty strings)

    Returns:
        Deduplicated list of non-empty tags
    """
    return list(dict.fromkeys([tag for tag in tags if tag]))


def normalize_operation(operation: Optional[str]) -> str:
    """Normalize tag search operation to AND or OR.

    Args:
        operation: Raw operation string (case-insensitive)

    Returns:
        Normalized operation: "AND" or "OR"
    """
    if isinstance(operation, str):
        normalized = operation.strip().upper() or "AND"
    else:
        normalized = "AND"

    if normalized not in {"AND", "OR"}:
        logger.warning("Unsupported operation '%s'; defaulting to AND", _sanitize_log_value(operation))
        normalized = "AND"

    return normalized


def _normalize_tags_ascii_lower(tags: List[str]) -> List[str]:
    """Lowercase ASCII letters (matching SQLite/D1 LOWER()) and deduplicate."""
    return list(dict.fromkeys(tag.translate(_ASCII_LOWER_TABLE) for tag in tags))


def build_tag_search_query(tags: List[str], operation: str,
                          time_start: Optional[float] = None,
                          time_end: Optional[float] = None) -> Tuple[str, List[Any]]:
    """Build SQL query for tag-based search with time filtering.

    Args:
        tags: List of deduplicated tags
        operation: Search operation ("AND" or "OR")
        time_start: Optional start timestamp filter
        time_end: Optional end timestamp filter

    Returns:
        Tuple of (sql_query, parameters_list)
    """
    normalized_tags = _normalize_tags_ascii_lower(tags)
    placeholders = ",".join(["?"] * len(normalized_tags))
    params: List[Any] = list(normalized_tags)

    sql = (
        "SELECT m.* FROM memories m "
        "JOIN memory_tags mt ON m.id = mt.memory_id "
        "JOIN tags t ON mt.tag_id = t.id "
        f"WHERE LOWER(t.name) IN ({placeholders}) AND m.deleted_at IS NULL"
    )

    if time_start is not None:
        sql += " AND m.created_at >= ?"
        params.append(time_start)

    if time_end is not None:
        sql += " AND m.created_at <= ?"
        params.append(time_end)

    sql += " GROUP BY m.id"

    if operation == "AND":
        sql += " HAVING COUNT(DISTINCT LOWER(t.name)) = ?"
        params.append(len(normalized_tags))

    sql += " ORDER BY m.created_at DESC"

    return sql, params


def _store_clause(store: Optional[str], column: str = "store") -> Tuple[str, List[str]]:
    """SQL suffix confining a D1 statement to one store (#1878, #1915).

    ``None`` and ``"all"`` mean unscoped, as on the sqlite-vec backend.
    ``column`` names the store column when the statement aliases ``memories``.
    """
    if store is None or store == "all":
        return "", []
    return f" AND {column} = ?", [store]


# Update keys with a D1 column of their own. Any other top-level key is a metadata
# field, as on the sqlite-vec backend.
_COLUMN_UPDATE_KEYS = frozenset(
    {
        "content", "content_hash", "tags", "memory_type", "metadata", "embedding",
        "created_at", "created_at_iso", "updated_at", "updated_at_iso",
    }
)

# False for a row whose metadata text SQLite's JSON functions reject
_METADATA_MERGED_SQL = "(metadata_json IS NULL OR json_valid(metadata_json))"

# Read numbers from the source JSON. SQLite rounds large integers and precise
# fractions when they pass through a REAL and json_quote().
_JSON_EACH_TEXT = (
    "CASE WHEN type IN ('object', 'array') THEN value "
    "WHEN type IN ('integer', 'real') THEN json -> fullkey "
    "WHEN type IN ('true', 'false', 'null') THEN type ELSE json_quote(value) END"
)


def _incoming_metadata(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Collect the metadata fields of an update, wrapped or at the top level."""
    wrapped = updates.get("metadata") or {}
    if not isinstance(wrapped, dict):
        raise ValueError("Metadata must be provided as a dictionary")
    flat = {k: v for k, v in updates.items() if k not in _COLUMN_UPDATE_KEYS}
    return {**wrapped, **flat}


def _finite_json(text: str) -> str:
    """Rewrite JSON text without NaN and Infinity, which SQLite rejects, as null.

    ``json.dumps`` writes them and ``json.loads`` reads them back. Text that is not
    JSON at all becomes ``{}``, as on read.
    """
    metadata = _safe_json_loads(text, "metadata_json")
    return json.dumps(
        json.loads(json.dumps(metadata), parse_constant=lambda _: None)
    )


def _metadata_merge_sql(incoming: Dict[str, Any]) -> Tuple[str, List[str]]:
    """SQL expression that merges fields into ``metadata_json``.

    One statement, so a field another writer commits is kept and the update costs
    one request. A packed ``_q`` value also replaces the fields it stands for.
    Text that SQLite cannot parse stays as it is; ``_METADATA_MERGED_SQL`` reports it.

    Returns:
        ``(expression, params)``; ``params`` binds its placeholders in order.
    """
    replaced = [*incoming, *(PACKED_FIELDS if "_q" in incoming else ())]
    sql = (
        f"CASE WHEN {_METADATA_MERGED_SQL} OR metadata_json = '' THEN "
        "(SELECT json_group_object(key, json(text)) FROM ("
        f"SELECT key, {_JSON_EACH_TEXT} AS text FROM json_each("
        "CASE WHEN json_valid(metadata_json) THEN "
        "CASE WHEN json_type(metadata_json) = 'object' THEN metadata_json "
        "ELSE '{}' END ELSE '{}' END) "
        "WHERE key NOT IN (SELECT value FROM json_each(?)) "
        f"UNION ALL SELECT key, {_JSON_EACH_TEXT} FROM json_each(?))) "
        "ELSE metadata_json END"
    )
    return sql, [json.dumps(replaced), _finite_json(json.dumps(incoming))]


def _metadata_assignment(
    updates: Dict[str, Any], replace: bool
) -> Tuple[List[str], List[Any]]:
    """SET clause for an update's metadata, as lists; empty without metadata."""
    incoming = _incoming_metadata(updates)
    if replace:
        return ["metadata_json = ?"], [_finite_json(json.dumps(incoming))]
    if not incoming:
        return [], []
    merge_sql, params = _metadata_merge_sql(incoming)
    return [f"metadata_json = {merge_sql}"], [*params]


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards so ``value`` matches literally under ``ESCAPE '\\'``."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# Matches one tag in a comma-separated ``tags`` column: first, middle, last or only.
_TAG_MATCH_SQL = (
    "(tags LIKE ? ESCAPE '\\' OR tags LIKE ? ESCAPE '\\' "
    "OR tags LIKE ? ESCAPE '\\' OR tags = ?)"
)


def _tag_match_params(tag: str) -> List[str]:
    escaped = _escape_like(tag)
    return [f"{escaped},%", f"%,{escaped},%", f"%,{escaped}", tag]


class CloudflareStorage(MemoryStorage):
    """Cloudflare-based storage backend using Vectorize, D1, and R2."""

    # Hash-addressed operations (#1878), the read paths and the hybrid sync
    # queue (#1915) honor ``store``, so per-store credentials can be granted the
    # store-confined tools here as on sqlite-vec.
    get_by_hash_is_store_scoped = True

    # Content length limit from configuration
    _MAX_CONTENT_LENGTH = CLOUDFLARE_MAX_CONTENT_LENGTH

    @property
    def max_content_length(self) -> Optional[int]:
        """Maximum content length: 800 chars (BGE model 512 token limit)."""
        return self._MAX_CONTENT_LENGTH

    @property
    def supports_chunking(self) -> bool:
        """Cloudflare backend supports content chunking with metadata linking."""
        return True

    @property
    def supports_capacity_monitoring(self) -> bool:
        return True

    @property
    def requires_metadata_normalization(self) -> bool:
        return True

    @property
    def supports_delete_operations(self) -> bool:
        return True

    def __init__(self,
                 api_token: str,
                 account_id: str,
                 vectorize_index: str,
                 d1_database_id: str,
                 r2_bucket: Optional[str] = None,
                 embedding_model: str = "@cf/baai/bge-base-en-v1.5",
                 large_content_threshold: int = 1024 * 1024,  # 1MB
                 max_retries: int = 3,
                 base_delay: float = 1.0):
        """
        Initialize Cloudflare storage backend.

        Args:
            api_token: Cloudflare API token
            account_id: Cloudflare account ID
            vectorize_index: Vectorize index name
            d1_database_id: D1 database ID
            r2_bucket: Optional R2 bucket for large content
            embedding_model: Workers AI embedding model
            large_content_threshold: Size threshold for R2 storage
            max_retries: Maximum retry attempts for API calls
            base_delay: Base delay for exponential backoff
        """
        self.api_token = api_token
        self.account_id = account_id
        self.vectorize_index = vectorize_index
        self.d1_database_id = d1_database_id
        self.r2_bucket = r2_bucket
        self.embedding_model = embedding_model
        self.large_content_threshold = large_content_threshold
        self.max_retries = max_retries
        self.base_delay = base_delay

        # API endpoints
        self.base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        self.vectorize_url = f"{self.base_url}/vectorize/v2/indexes/{vectorize_index}"
        self.d1_url = f"{self.base_url}/d1/database/{d1_database_id}"
        self.ai_url = f"{self.base_url}/ai/run/{embedding_model}"

        if r2_bucket:
            self.r2_url = f"{self.base_url}/r2/buckets/{r2_bucket}/objects"

        # HTTP client with connection pooling
        self.client = None
        self._initialized = False

        # Embedding cache for performance
        self._embedding_cache = {}
        self._cache_max_size = 1000
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client with connection pooling."""
        if self.client is None:
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json"
            }
            self.client = httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(30.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)
            )
        return self.client
    
    async def _retry_request(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Make HTTP request with exponential backoff retry logic."""
        client = await self._get_client()
        
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.request(method, url, **kwargs)
                
                # Handle rate limiting
                if response.status_code == 429:
                    if attempt < self.max_retries:
                        delay = self.base_delay * (2 ** attempt)
                        logger.warning("Rate limited, retrying in %ss (attempt %s/%s)", delay, attempt + 1, self.max_retries + 1)
                        await asyncio.sleep(delay)
                        continue
                    else:
                        raise httpx.HTTPError(f"Rate limited after {self.max_retries} retries")
                
                # Handle server errors
                if response.status_code >= 500:
                    if attempt < self.max_retries:
                        delay = self.base_delay * (2 ** attempt)
                        logger.warning("Server error %s, retrying in %ss", response.status_code, delay)
                        await asyncio.sleep(delay)
                        continue
                
                response.raise_for_status()
                return response
                
            except (httpx.NetworkError, httpx.TimeoutException) as e:
                if attempt < self.max_retries:
                    delay = self.base_delay * (2 ** attempt)
                    logger.warning("Network error: %s, retrying in %ss", _sanitize_log_value(e), delay)
                    await asyncio.sleep(delay)
                    continue
                raise
        
        raise httpx.HTTPError(f"Failed after {self.max_retries} retries")
    
    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding using Workers AI or cache."""
        # Check cache first
        text_hash = hashlib.sha256(text.encode()).hexdigest()
        if text_hash in self._embedding_cache:
            return self._embedding_cache[text_hash]
        
        try:
            # Use Workers AI to generate embedding
            payload = {"text": [text]}
            response = await self._retry_request("POST", self.ai_url, json=payload)
            result = response.json()
            
            if result.get("success") and "result" in result:
                embedding = result["result"]["data"][0]
                
                # Cache the embedding (with size limit)
                if len(self._embedding_cache) >= self._cache_max_size:
                    # Remove oldest entry (simple FIFO)
                    oldest_key = next(iter(self._embedding_cache))
                    del self._embedding_cache[oldest_key]
                
                self._embedding_cache[text_hash] = embedding
                return embedding
            else:
                raise ValueError(f"Workers AI embedding failed: {result}")
                
        except Exception as e:
            logger.error("Failed to generate embedding with Workers AI: %s", _sanitize_log_value(e))
            # TODO: Implement fallback to local sentence-transformers
            raise ValueError(f"Embedding generation failed: {e}")
    
    async def initialize(self) -> None:
        """Initialize the Cloudflare storage backend."""
        if self._initialized:
            return
        
        logger.info("Initializing Cloudflare storage backend...")
        
        try:
            # Initialize D1 database schema
            await self._initialize_d1_schema()
            
            # Verify Vectorize index exists
            await self._verify_vectorize_index()
            
            # Verify R2 bucket if configured
            if self.r2_bucket:
                await self._verify_r2_bucket()
            
            self._initialized = True
            logger.info("Cloudflare storage backend initialized successfully")
            
        except Exception as e:
            logger.error("Failed to initialize Cloudflare storage: %s", _sanitize_log_value(e))
            raise
    
    async def _migrate_d1_schema(self) -> None:
        """
        Migrate D1 schema for existing databases (v8.72.0+ compatibility).

        Adds missing columns to databases created before v8.72.0:
        - tags TEXT (added in v8.72.0)
        - deleted_at REAL (added in v8.72.0)
        - store TEXT (#1878); existing rows are backfilled with 'default'

        This fixes the reboot loop issue for users upgrading from v8.69.0.
        """
        try:
            # Check existing schema using PRAGMA table_info
            check_sql = "PRAGMA table_info(memories)"
            payload = {"sql": check_sql}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                logger.warning("Schema check failed (table may not exist yet): %s", _sanitize_log_value(result))
                return  # Table doesn't exist yet, will be created by _initialize_d1_schema

            # Parse column names from PRAGMA response
            columns = set()
            if result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    # PRAGMA table_info returns: (cid, name, type, notnull, dflt_value, pk)
                    if "name" in row:
                        columns.add(row["name"])

            # On a fresh D1 database, PRAGMA table_info returns success with
            # empty results when the table doesn't exist. In this case, skip
            # migration — the table will be created by _initialize_d1_schema.
            if not columns:
                logger.debug(
                    "Schema migration check: No columns found (table does not exist yet), "
                    "skipping migration"
                )
                return

            migrations_needed = []

            # Check if 'tags' column exists
            if "tags" not in columns:
                migrations_needed.append("tags")
                logger.info("Migration needed: Adding 'tags' column to memories table")

            # Check if 'deleted_at' column exists
            if "deleted_at" not in columns:
                migrations_needed.append("deleted_at")
                logger.info("Migration needed: Adding 'deleted_at' column to memories table")

            if "store" not in columns:
                migrations_needed.append("store")
                logger.info("Migration needed: Adding 'store' column to memories table")

            if not migrations_needed:
                logger.debug("Schema migration check: All columns present, no migration needed")
                return

            # Run migrations with retry logic for D1 metadata sync issues
            for column in migrations_needed:
                await self._add_column_with_retry(column)

            # Create index for deleted_at if it was added
            if "deleted_at" in migrations_needed:
                logger.info("Creating index for deleted_at column...")
                index_sql = "CREATE INDEX IF NOT EXISTS idx_memories_deleted_at ON memories(deleted_at)"
                payload = {"sql": index_sql}
                response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
                result = response.json()

                if not result.get("success"):
                    logger.warning("Failed to create deleted_at index (non-fatal): %s", _sanitize_log_value(result))
                else:
                    logger.info("Successfully created deleted_at index")

            logger.info("Schema migration completed successfully. Added columns: %s", _sanitize_log_value(', '.join(migrations_needed)))

        except Exception as e:
            logger.error("Schema migration failed: %s", _sanitize_log_value(e))
            # Don't raise - let initialization continue, error will surface later if needed

    async def _add_column_with_retry(self, column: str, max_attempts: int = 3) -> None:
        """
        Add a column to the memories table with retry logic for D1 metadata sync issues.

        D1 occasionally has metadata sync issues where ALTER TABLE appears to succeed
        but the column isn't actually usable. We retry with verification to ensure
        the column is truly added.

        Args:
            column: Column name to add ('tags', 'deleted_at' or 'store')
            max_attempts: Maximum number of retry attempts

        Raises:
            ValueError: If migration fails after all retry attempts
        """
        column_spec = {
            "tags": "ALTER TABLE memories ADD COLUMN tags TEXT",
            "deleted_at": "ALTER TABLE memories ADD COLUMN deleted_at REAL DEFAULT NULL",
            # NOT NULL DEFAULT fills every existing row with 'default' in the same statement.
            "store": "ALTER TABLE memories ADD COLUMN store TEXT NOT NULL DEFAULT 'default'",
        }

        if column not in column_spec:
            raise ValueError(f"Unknown column for migration: {column}")

        alter_sql = column_spec[column]

        for attempt in range(1, max_attempts + 1):
            try:
                logger.info("Adding '%s' column (attempt %s/%s)...", column, attempt, max_attempts)

                # Execute ALTER TABLE
                payload = {"sql": alter_sql}
                response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
                result = response.json()

                if not result.get("success"):
                    error_msg = result.get("errors", [{}])[0].get("message", "Unknown error")

                    # Check if column already exists error
                    if "duplicate column name" in error_msg.lower() or "already exists" in error_msg.lower():
                        logger.info("Column '%s' already exists (migration already applied)", column)
                        return

                    raise ValueError(f"ALTER TABLE failed: {error_msg}")

                # Wait for D1 metadata sync (known D1 limitation)
                if attempt < max_attempts:
                    logger.info("Waiting for D1 metadata sync...")
                    await asyncio.sleep(2)  # Give D1 time to sync metadata

                # Verify column is actually usable by checking schema again
                check_sql = "PRAGMA table_info(memories)"
                payload = {"sql": check_sql}
                response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
                result = response.json()

                if result.get("success") and result.get("result", [{}])[0].get("results"):
                    columns = [row["name"] for row in result["result"][0]["results"] if "name" in row]

                    if column in columns:
                        logger.info("Successfully added '%s' column and verified it's usable", column)
                        return
                    else:
                        logger.warning("Column '%s' not found in schema after ALTER TABLE (attempt %s)", column, attempt)
                        if attempt < max_attempts:
                            logger.info("Retrying column addition due to D1 metadata sync issue...")
                            await asyncio.sleep(2 ** attempt)  # Exponential backoff
                            continue

            except Exception as e:
                logger.warning("Column addition attempt %s failed: %s", attempt, _sanitize_log_value(e))
                if attempt < max_attempts:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
                    continue
                raise

        # If we get here, all retry attempts failed
        error_msg = (
            f"Failed to add '{column}' column after {max_attempts} attempts. "
            f"This is likely due to D1 metadata sync issues. "
            f"\n\nManual workaround: Run this SQL in your Cloudflare D1 dashboard:\n"
            f"{alter_sql};\n"
            f"Then wait 5-10 minutes and restart the container."
        )
        raise ValueError(error_msg)

    async def _initialize_d1_schema(self) -> None:
        """Initialize D1 database schema."""
        # Run migrations BEFORE creating tables (for existing databases)
        await self._migrate_d1_schema()

        schema_sql = """
        -- Memory metadata table
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content_hash TEXT UNIQUE NOT NULL,
            content TEXT NOT NULL,
            memory_type TEXT,
            created_at REAL NOT NULL,
            created_at_iso TEXT NOT NULL,
            updated_at REAL,
            updated_at_iso TEXT,
            metadata_json TEXT,
            vector_id TEXT UNIQUE,
            content_size INTEGER DEFAULT 0,
            r2_key TEXT,
            tags TEXT,
            deleted_at REAL DEFAULT NULL,
            store TEXT NOT NULL DEFAULT 'default'
        );

        -- Tags table
        CREATE TABLE IF NOT EXISTS tags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL
        );

        -- Memory-tag relationships
        CREATE TABLE IF NOT EXISTS memory_tags (
            memory_id INTEGER,
            tag_id INTEGER,
            PRIMARY KEY (memory_id, tag_id),
            FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE,
            FOREIGN KEY (tag_id) REFERENCES tags(id) ON DELETE CASCADE
        );

        -- Indexes for performance
        CREATE INDEX IF NOT EXISTS idx_memories_content_hash ON memories(content_hash);
        CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at);
        CREATE INDEX IF NOT EXISTS idx_memories_vector_id ON memories(vector_id);
        CREATE INDEX IF NOT EXISTS idx_memories_deleted_at ON memories(deleted_at);
        CREATE INDEX IF NOT EXISTS idx_tags_name ON tags(name);
        """

        payload = {"sql": schema_sql}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()

        if not result.get("success"):
            raise ValueError(f"Failed to initialize D1 schema: {result}")
    
    async def _verify_vectorize_index(self) -> None:
        """Verify Vectorize index exists and is accessible."""
        try:
            response = await self._retry_request("GET", f"{self.vectorize_url}")
            result = response.json()
            
            if not result.get("success"):
                raise ValueError(f"Vectorize index not accessible: {result}")
                
            logger.info("Vectorize index verified: %s", _sanitize_log_value(self.vectorize_index))
            
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ValueError(f"Vectorize index '{self.vectorize_index}' not found")
            raise
    
    async def _verify_r2_bucket(self) -> None:
        """Verify R2 bucket exists and is accessible."""
        try:
            # Try to list objects (empty list is fine)
            await self._retry_request("GET", f"{self.r2_url}?max-keys=1")
            logger.info("R2 bucket verified: %s", _sanitize_log_value(self.r2_bucket))
            
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ValueError(f"R2 bucket '{self.r2_bucket}' not found")
            raise
    
    async def store(self, memory: Memory, skip_semantic_dedup: bool = False, store: str = "default",
                    recreate: Optional[bool] = None) -> Tuple[bool, str]:
        """Store a memory in Cloudflare storage.

        ``recreate`` is accepted for ``MemoryStorage`` parity (#1560) and intentionally
        unused: the refusal is keyed to the sync event log (``sync_events``), which this
        backend does not keep. D1 does soft-delete (``deleted_at``) and a normal store
        clears that tombstone before inserting again — that is unchanged here.
        ``supports_recreate_refusal`` stays False, so the flag is never forwarded.

        Args:
            memory: The Memory object to store.
            skip_semantic_dedup: Accepted for interface compatibility; Cloudflare
                storage does not implement semantic deduplication, so this flag
                has no effect.
        """
        success, message = await self._store_memory(memory, store=store or "default")
        return success is True, message

    async def store_if_tombstone_matches(
        self, memory: Memory, expected_deleted_at: float
    ) -> Tuple[Optional[bool], str]:
        """Store only if the D1 tombstone still matches the observed timestamp."""
        return await self._store_memory(
            memory, expected_deleted_at=expected_deleted_at
        )

    def _memory_r2_key(
        self, memory: Memory, restore_id: Optional[str], content_size: int
    ) -> Optional[str]:
        """Return the content key when this memory belongs in R2."""
        if not self.r2_bucket or content_size <= self.large_content_threshold:
            return None
        if restore_id is not None:
            return f"content/{memory.content_hash}/restore-{restore_id}.txt"
        return f"content/{memory.content_hash}.txt"

    def _memory_vector_metadata(self, memory: Memory) -> Dict[str, Any]:
        """Build the metadata stored alongside a memory's vector."""
        return {
            "content_hash": memory.content_hash,
            "memory_type": memory.memory_type or "standard",
            "tags": ",".join(memory.tags) if memory.tags else "",
            "created_at": memory.created_at_iso or datetime.now(timezone.utc).isoformat(),
        }

    async def _stage_memory_artifacts(
        self, memory: Memory, vector_id: str, restore_id: Optional[str]
    ) -> Tuple[int, Optional[str], str]:
        """Write the vector and optional R2 body before committing D1 metadata."""
        content_size = len(memory.content.encode("utf-8"))
        r2_key = self._memory_r2_key(memory, restore_id, content_size)
        stored_content = memory.content
        r2_write_attempted = False
        vector_write_attempted = False
        try:
            embedding = await self._generate_embedding(memory.content)
            if r2_key:
                r2_write_attempted = True
                await self._store_r2_content(r2_key, memory.content)
                stored_content = f"[R2 Content: {r2_key}]"

            vector_write_attempted = True
            await self._store_vectorize_vector(
                vector_id, embedding, self._memory_vector_metadata(memory)
            )
        except Exception:
            if restore_id is not None:
                await self._cleanup_staged_restore_artifacts(
                    vector_id if vector_write_attempted else None,
                    r2_key if r2_write_attempted else None,
                )
            raise
        return content_size, r2_key, stored_content

    def _memory_storage_ids(
        self, memory: Memory, expected_deleted_at: Optional[float]
    ) -> Tuple[Optional[str], str]:
        """Give a restore attempt isolated remote keys before staging any writes."""
        restore_id = uuid.uuid4().hex if expected_deleted_at is not None else None
        vector_id = f"restore-{restore_id}" if restore_id else memory.content_hash
        return restore_id, vector_id

    async def _store_memory(
        self,
        memory: Memory,
        expected_deleted_at: Optional[float] = None,
        store: str = "default",
    ) -> Tuple[Optional[bool], str]:
        restore_id, vector_id = self._memory_storage_ids(
            memory, expected_deleted_at
        )
        r2_key = None
        try:
            refusal = await self._live_duplicate_refusal(memory, store, restore_id)
            if refusal:
                return False, refusal
            content_size, r2_key, stored_content = await self._stage_memory_artifacts(
                memory, vector_id, restore_id
            )
            stored = await self._store_d1_memory(
                memory,
                vector_id,
                content_size,
                r2_key,
                stored_content,
                expected_deleted_at=expected_deleted_at,
                store=store,
            )
            if not stored:
                if expected_deleted_at is not None:
                    await self._cleanup_staged_restore_artifacts(
                        vector_id,
                        r2_key,
                    )
                    return None, "tombstone_changed"
                return False, "Cloudflare tombstone changed before the memory was stored."
            
            logger.info("Successfully stored memory: %s", _sanitize_log_value(memory.content_hash))
            return True, f"Memory stored successfully (vector_id: {vector_id})"

        except _D1TombstoneRestoreIncomplete as e:
            await self._cleanup_staged_restore_artifacts(
                vector_id if restore_id is not None else None,
                r2_key if restore_id is not None else None,
            )
            logger.error(
                "Tombstone restore did not complete for %s: %s",
                _sanitize_log_value(memory.content_hash),
                _sanitize_log_value(e),
            )
            return False, f"Storage failed: {str(e)}"

        except Exception as e:
            # Staging failures clean up inside _stage_memory_artifacts. After
            # D1 is called, preserve staged artifacts on an ambiguous response:
            # the server may have committed the row before the response was lost.
            logger.error("Failed to store memory %s: %s", _sanitize_log_value(memory.content_hash), _sanitize_log_value(e))
            return False, f"Storage failed: {str(e)}"

    @staticmethod
    def _exact_duplicate_message(existing_store: str, requested_store: str) -> str:
        """Describe an exact-hash conflict the way sqlite-vec does.

        The message does not name the other store, so a store-scoped credential
        cannot learn store names.
        """
        message = "Duplicate content detected (exact match)"
        if existing_store != requested_store:
            return f"{message}; already exists in another store"
        return message

    async def _live_duplicate_refusal(
        self, memory: Memory, store: str, restore_id: Optional[str]
    ) -> Optional[str]:
        """Refuse an exact duplicate before staging anything.

        The vector id and R2 key of a normal store are the content hash, so
        staging first would overwrite the live memory's vector metadata, in
        whichever store it lives, before D1 rejected the row. A restore stages
        under its own keys and is checked against the tombstone instead.
        """
        if restore_id is not None:
            return None
        existing = await self._existing_row_of(memory.content_hash)
        if existing is None:
            return None
        existing_store, deleted = existing
        if deleted and existing_store == store:
            return None  # re-storing content deleted from this store
        # A tombstone in another store is refused too: re-storing would purge
        # it and move the hash into this store. Same message as a live
        # duplicate, so the caller does not learn whether it was deleted.
        return self._exact_duplicate_message(existing_store, store)

    async def _existing_row_of(self, content_hash: str) -> Optional[Tuple[str, bool]]:
        """Return ``(store, is_tombstone)`` of the D1 row for ``content_hash``, if any.

        ``content_hash`` is unique across stores in D1, as in sqlite-vec.
        """
        response = await self._retry_request(
            "POST", f"{self.d1_url}/query",
            json={
                "sql": "SELECT store, deleted_at FROM memories WHERE content_hash = ? LIMIT 1",
                "params": [content_hash],
            },
        )
        result = response.json()
        if not result.get("success"):
            raise ValueError(f"Failed to check for an existing memory in D1: {result}")
        rows = result.get("result", [{}])[0].get("results") or []
        if not rows:
            return None
        return rows[0].get("store") or "default", rows[0].get("deleted_at") is not None

    async def _cleanup_staged_restore_artifacts(
        self, vector_id: Optional[str], r2_key: Optional[str]
    ) -> None:
        """Remove unique artifacts from a restore that D1 did not accept."""
        if vector_id:
            try:
                await self._delete_vectorize_vector(vector_id)
            except Exception as exc:
                logger.warning(
                    "Failed to clean staged Vectorize restore %s: %s",
                    _sanitize_log_value(vector_id),
                    _sanitize_log_value(exc),
                )
        if r2_key:
            await self._delete_r2_content(r2_key)
    
    async def _store_vectorize_vector(self, vector_id: str, embedding: List[float], metadata: Dict[str, Any]) -> None:
        """Store vector in Vectorize."""
        # Try without namespace first to isolate the issue
        vector_data = {
            "id": vector_id,
            "values": embedding,
            "metadata": metadata
        }
        
        # Convert to NDJSON format as required by the HTTP API
        ndjson_content = json.dumps(vector_data) + "\n"
        
        try:
            # Send as raw NDJSON data with correct Content-Type header
            client = await self._get_client()
            
            # Override headers for this specific request
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/x-ndjson"
            }
            
            response = await client.post(
                f"{self.vectorize_url}/upsert",
                content=ndjson_content.encode("utf-8"),
                headers=headers
            )
            
            # Log response status for debugging (avoid logging headers/body for security)
            logger.info("Vectorize response status: %s", response.status_code)
            response_text = response.text
            if response.status_code != 200:
                # Only log response body on errors, and truncate to avoid credential exposure
                truncated_response = response_text[:200] + "..." if len(response_text) > 200 else response_text
                logger.warning("Vectorize error response (truncated): %s", _sanitize_log_value(truncated_response))
            
            if response.status_code != 200:
                raise ValueError(f"HTTP {response.status_code}: {response_text}")
            
            result = response.json()
            if not result.get("success"):
                raise ValueError(f"Failed to store vector: {result}")
                
        except Exception as e:
            # Add more detailed error logging
            logger.error("Vectorize insert failed: %s", _sanitize_log_value(e))
            logger.error("Vector data was: %s", _sanitize_log_value(vector_data))
            logger.error("NDJSON content: %s", _sanitize_log_value(ndjson_content.strip()))
            logger.error("URL was: %s/upsert", _sanitize_log_value(self.vectorize_url))
            raise ValueError(f"Failed to store vector: {e}")
    
    async def _store_d1_memory(
        self,
        memory: Memory,
        vector_id: str,
        content_size: int,
        r2_key: Optional[str],
        stored_content: str,
        expected_deleted_at: Optional[float] = None,
        store: str = "default",
    ) -> bool:
        """Store memory metadata in D1, replacing only a matching tombstone."""
        values = self._d1_memory_values(
            memory, vector_id, content_size, r2_key, stored_content
        )
        if expected_deleted_at is None:
            memory_id = await self._insert_d1_memory_row(values, store)
            if memory.tags:
                await self._store_d1_tags(memory_id, memory.tags)
        else:
            restored, memory_id = await self._restore_d1_tombstone(
                values, expected_deleted_at, memory.tags
            )
            if not restored:
                return False
        return True

    @staticmethod
    def _d1_memory_values(
        memory: Memory,
        vector_id: str,
        content_size: int,
        r2_key: Optional[str],
        stored_content: str,
    ) -> list[Any]:
        """Build a stable parameter list for inserting or restoring a D1 row."""
        tags_str = ",".join(filter(None, memory.tags)) if memory.tags else None
        now = time.time()
        # Keep the ISO timestamp aligned with the UTC epoch float values.
        now_iso = datetime.now(timezone.utc).isoformat()
        return [
            memory.content_hash,
            stored_content,
            memory.memory_type,
            memory.created_at or now,
            memory.created_at_iso or now_iso,
            memory.updated_at or now,
            memory.updated_at_iso or now_iso,
            json.dumps(memory.metadata) if memory.metadata else None,
            vector_id,
            content_size,
            r2_key,
            tags_str,
        ]

    async def _insert_d1_memory_row(self, values: list[Any], store: str = "default") -> int:
        """Replace stale soft-deleted rows, then insert a new D1 memory row."""
        # Soft deletion retains unique keys. Release them before re-inserting the
        # same content; the foreign key cascade also removes obsolete tag links.
        # Active memories and tombstones for other content must remain untouched.
        delete_sql = (
            "DELETE FROM memories WHERE content_hash = ? AND deleted_at IS NOT NULL"
        )
        response = await self._retry_request(
            "POST", f"{self.d1_url}/query",
            json={"sql": delete_sql, "params": [values[0]]},
        )
        result = response.json()
        if not result.get("success"):
            raise ValueError(f"Failed to remove memory tombstone in D1: {result}")

        # The `tags` TEXT column is a denormalized cache required by `delete_by_tags`
        # and `delete_by_timeframe`, both of which query it with LIKE patterns.
        # Tags are also stored relationally via `_store_d1_tags` (join table) for reads.
        insert_sql = """
        INSERT INTO memories (
            content_hash, content, memory_type, created_at, created_at_iso,
            updated_at, updated_at_iso, metadata_json, vector_id, content_size, r2_key, tags,
            store
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        payload = {"sql": insert_sql, "params": values + [store]}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()
        if not result.get("success"):
            raise ValueError(f"Failed to store memory in D1: {result}")

        return result["result"][0]["meta"]["last_row_id"]

    async def _restore_d1_tombstone(
        self,
        values: list[Any],
        expected_deleted_at: float,
        tags: List[str],
    ) -> Tuple[bool, Optional[int]]:
        """Restore one matching tombstone after its exact tag set is linked."""
        update_sql = """
        UPDATE memories SET
            content = ?, memory_type = ?, created_at = ?, created_at_iso = ?,
            updated_at = ?, updated_at_iso = ?, metadata_json = ?, vector_id = ?,
            content_size = ?, r2_key = ?, tags = ?, deleted_at = NULL
        WHERE content_hash = ? AND deleted_at = ?
          AND NOT EXISTS (
            SELECT 1 FROM json_each(?) AS expected_tag
            WHERE NOT EXISTS (
                SELECT 1 FROM memory_tags
                JOIN tags ON tags.id = memory_tags.tag_id
                WHERE memory_tags.memory_id = memories.id
                  AND tags.name = expected_tag.value
            )
          )
          AND NOT EXISTS (
            SELECT 1 FROM memory_tags
            JOIN tags ON tags.id = memory_tags.tag_id
            WHERE memory_tags.memory_id = memories.id
              AND tags.name NOT IN (SELECT value FROM json_each(?))
          )
        """
        identity = self._d1_memory_identity()
        delete_tags_sql = """
        DELETE FROM memory_tags WHERE memory_id = (
            SELECT id FROM memories WHERE content_hash = ? AND deleted_at = ?
        )
        """
        insert_tags_sql = """
        INSERT OR IGNORE INTO tags (name)
        SELECT value FROM json_each(?)
        WHERE EXISTS (
            SELECT 1 FROM memories WHERE content_hash = ? AND deleted_at = ?
        )
        """
        link_tags_sql = """
        INSERT OR IGNORE INTO memory_tags (memory_id, tag_id)
        SELECT memories.id, tags.id
        FROM memories JOIN tags
          ON tags.name IN (SELECT value FROM json_each(?))
        WHERE memories.content_hash = ? AND memories.deleted_at = ?
        """
        select_id_sql = f"SELECT id FROM memories WHERE {identity} LIMIT 1"
        tag_names_json = json.dumps([tag for tag in tags if tag])
        payload = {
            "batch": [
                {
                    "sql": delete_tags_sql,
                    "params": [values[0], expected_deleted_at],
                },
                {
                    "sql": insert_tags_sql,
                    "params": [tag_names_json, values[0], expected_deleted_at],
                },
                {
                    "sql": link_tags_sql,
                    "params": [tag_names_json, values[0], expected_deleted_at],
                },
                {
                    "sql": update_sql,
                    "params": values[1:]
                    + [values[0], expected_deleted_at, tag_names_json, tag_names_json],
                },
                {"sql": select_id_sql, "params": [values[0], values[8], values[10]]},
            ]
        }
        response = await self._retry_request(
            "POST", f"{self.d1_url}/query", json=payload
        )
        return self._restored_d1_memory_id(response.json())

    @staticmethod
    def _d1_memory_identity() -> str:
        """Match a committed restore by its unique staged resources on retry."""
        return (
            "content_hash IS ? AND vector_id IS ? AND r2_key IS ? "
            "AND deleted_at IS NULL"
        )

    @staticmethod
    def _d1_batch_result_sets(result: Any) -> list[Dict[str, Any]]:
        """Validate the outer D1 batch response and return its ordered results."""
        if not isinstance(result, dict) or not result.get("success"):
            raise ValueError(f"Failed to restore memory tombstone in D1: {result}")
        result_sets = result.get("result")
        if not isinstance(result_sets, list) or len(result_sets) != 5:
            raise ValueError(f"D1 returned an invalid tombstone batch result: {result}")
        return result_sets

    @staticmethod
    def _d1_result_succeeded(result_set: Any) -> bool:
        """Return whether one D1 query result reports success."""
        return isinstance(result_set, dict) and bool(result_set.get("success"))

    @staticmethod
    def _d1_result_rows(result_set: Any) -> list[Dict[str, Any]]:
        """Validate and return rows from a D1 query result."""
        rows = result_set.get("results") if isinstance(result_set, dict) else None
        if not isinstance(rows, list):
            raise RuntimeError("Cloudflare D1 omitted the restored memory lookup result")
        return rows

    def _restored_d1_memory_id(self, result: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
        """Validate a batched restore result and return its matching row ID."""
        result_sets = self._d1_batch_result_sets(result)
        rows = self._d1_result_rows(result_sets[-1])
        if not rows:
            if not all(map(self._d1_result_succeeded, result_sets)):
                raise _D1TombstoneRestoreIncomplete(
                    "Cloudflare D1 did not complete the guarded tombstone restore."
                )
            return False, None
        memory_id = rows[0].get("id") if isinstance(rows[0], dict) else None
        if not isinstance(memory_id, int):
            raise RuntimeError("Cloudflare D1 returned an invalid restored memory ID")
        return True, memory_id
    
    async def _store_d1_tags(self, memory_id: int, tags: List[str]) -> None:
        """Store tags for a memory in D1."""
        for tag in tags:
            # Insert tag if not exists
            tag_sql = "INSERT OR IGNORE INTO tags (name) VALUES (?)"
            payload = {"sql": tag_sql, "params": [tag]}
            await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            
            # Link tag to memory
            link_sql = """
            INSERT OR IGNORE INTO memory_tags (memory_id, tag_id)
            SELECT ?, id FROM tags WHERE name = ?
            """
            payload = {"sql": link_sql, "params": [memory_id, tag]}
            await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
    
    async def _store_r2_content(self, key: str, content: str) -> None:
        """Store content in R2."""
        response = await self._retry_request(
            "PUT", 
            f"{self.r2_url}/{key}",
            content=content.encode('utf-8'),
            headers={"Content-Type": "text/plain"}
        )
        
        if response.status_code not in [200, 201]:
            raise ValueError(f"Failed to store content in R2: {response.status_code}")
    
    async def retrieve(self, query: str, n_results: int = 5, tags: Optional[List[str]] = None, min_confidence: float = 0.0, include_superseded: bool = False, start_time: Optional[float] = None, end_time: Optional[float] = None, store: str = "default", as_of: Optional[float] = None, memory_type: Optional[str] = None) -> List[MemoryQueryResult]:
        """Retrieve memories by semantic search."""
        try:
            # Generate query embedding
            query_embedding = await self._generate_embedding(query)
            
            # Search Vectorize (without namespace for now). With tags the
            # query over-fetches (n_results * 3) and filters on the D1 load, but
            # the topK ceiling clamps what Vectorize will hand back, so
            # both numbers are kept to report the truncation below (#1236).
            candidates_wanted = n_results * 3 if tags else n_results
            # A named store shares the index with every other store, and the
            # confinement happens on the D1 load below, so ask for the whole
            # page: the nearest neighbours may all belong to a bigger store (#2061).
            # Without tags, search-hidden types are skipped on that load too
            # (#2117), and run logs can be the nearest neighbours, so an
            # untagged query asks for the whole page as well. Vectorize has no
            # metadata index here to filter them out in the query itself.
            # A type filter is applied on that load as well, and a time window
            # right after it, so they ask for the whole page too.
            windowed = start_time is not None or end_time is not None
            full_page = any(
                (not tags, memory_type, windowed, _store_shares_vector_index(store))
            )
            top_k = _VECTORIZE_MAX_TOPK if full_page else min(candidates_wanted, _VECTORIZE_MAX_TOPK)
            search_payload = {
                "vector": query_embedding,
                "topK": top_k,
                "returnMetadata": "none",
                "returnValues": False
            }
            
            response = await self._retry_request("POST", f"{self.vectorize_url}/query", json=search_payload)
            result = response.json()
            
            if not result.get("success"):
                raise ValueError(f"Vectorize query failed: {result}")
            
            matches = result.get("result", {}).get("matches", [])
            
            # One D1 read for the whole page: store, type and tag checks run
            # in that query, so a skipped row costs no request of its own
            # (#2117). Only the rows kept load their tags.
            rows_by_vector_id = await self._load_rows_by_vector_id(
                [match.get("id") for match in matches],
                store=store,
                hide_search_hidden=not tags and not memory_type,
                tags=tags,
                memory_type=memory_type,
            )

            in_window = _matches_in_window(
                matches, rows_by_vector_id, start_time, end_time
            )
            results = []
            candidates_not_loaded = 0
            dropped_by_tag_filter = 0
            dropped_as_hidden_type = 0
            dropped_by_type_filter = 0
            truncated_to_n_results = 0
            for match in in_window:
                # Matches are ranked, so once n_results survive nothing below
                # can displace them. Only the untagged path may stop here: the
                # tagged path reports how many it truncated (#1236).
                if not tags and len(results) >= n_results:
                    break

                row = rows_by_vector_id.get(match.get("id"))
                if row is None:
                    candidates_not_loaded += 1
                    continue
                if row["search_hidden"]:
                    dropped_as_hidden_type += 1
                    continue
                if not row["tag_match"]:
                    dropped_by_tag_filter += 1
                    continue
                if not row.get("type_match", 1):
                    dropped_by_type_filter += 1
                    continue
                if len(results) >= n_results:
                    truncated_to_n_results += 1
                    continue

                memory = await self._load_memory_from_row(row)
                if not memory:
                    candidates_not_loaded += 1
                    continue

                # Record access for quality scoring (implicit signals)
                recency_reference_at = get_recency_reference_at(memory)
                memory.record_access(query)

                query_result = MemoryQueryResult(
                    memory=memory,
                    relevance_score=match.get("score", 0.0),
                    recency_reference_at=recency_reference_at,
                )
                results.append(query_result)

            retrieval_info = _recall_ceiling_info(
                n_results=n_results,
                candidates_wanted=candidates_wanted,
                candidates_requested=top_k,
                candidates_returned=len(matches),
                candidates_not_loaded=candidates_not_loaded,
                dropped_by_tag_filter=dropped_by_tag_filter,
                truncated_to_n_results=truncated_to_n_results,
                results_returned=len(results),
                dropped_as_hidden_type=dropped_as_hidden_type,
                dropped_by_type_filter=dropped_by_type_filter,
            )
            if windowed:
                retrieval_info["dropped_outside_time_window"] = (
                    len(matches) - len(in_window)
                )
            for result in results:
                result.debug_info["retrieval"] = dict(retrieval_info)
            if retrieval_info["recall_may_be_incomplete"]:
                _warn_recall_may_be_incomplete(retrieval_info)

            # Persist updated metadata for accessed memories
            for result in results:
                try:
                    await self._persist_access_metadata(result.memory)
                except Exception as e:
                    logger.warning("Failed to persist access metadata: %s", _sanitize_log_value(e))

            # Issue #1724 follow-up: always load the replacement lineage, not
            # only when as_of is set — include_superseded status flags need it
            # too. Cloudflare tracks superseded_by in metadata_json but not
            # the replacement moment, so superseded_at stays None
            # (conservative in as_of queries).
            results = self._copy_supersession_from_metadata(results)

            # Issue #1724: best-effort point-in-time filter. The Cloudflare
            # backend has no superseded_at; superseded rows are conservatively
            # excluded from as_of queries.
            if as_of is not None:
                results = self._post_filter_as_of(results, as_of)

            logger.info("Retrieved %s memories for query", len(results))
            return results

        except Exception as e:
            logger.error("Failed to retrieve memories: %s", _sanitize_log_value(e))
            return []

    @staticmethod
    def _copy_supersession_from_metadata(
        results: List[MemoryQueryResult],
    ) -> List[MemoryQueryResult]:
        """Copy the superseded_by pointer from each result's loaded metadata.

        Issue #1724 follow-up: Cloudflare's D1 schema has no superseded_by /
        superseded_at columns, so MemoryQueryResult lineage is never populated
        by the query itself. The replacement pointer, when present, lives in
        the memory's metadata_json (same convention as the SQLite metadata
        mirror and the Milvus backend). superseded_at is not tracked, so it
        stays None and _post_filter_as_of conservatively excludes such rows
        from as_of queries instead of silently returning them as current.
        """
        for r in results:
            if r.superseded_by is None:
                r.superseded_by = (r.memory.metadata or {}).get("superseded_by") or None
        return results

    async def _enrich_supersession(
        self, results: List[MemoryQueryResult], store: Optional[str] = None
    ) -> List[MemoryQueryResult]:
        """Backfill supersession lineage from loaded metadata (issue #1724).

        The exact / tag-only / time-only paths in search_memories() never flow
        through retrieve(), so they rely on this hook. The base implementation
        does a batched DB lookup that this backend cannot provide; copy the
        pointer from the already-loaded metadata instead. Never raises.
        """
        try:
            return self._copy_supersession_from_metadata(results)
        except Exception as e:
            logger.warning(
                "Supersession enrichment failed, continuing without lineage: %s",
                _sanitize_log_value(str(e)),
            )
            return results

    async def _load_rows_by_vector_id(
        self,
        vector_ids: List[Optional[str]],
        store: Optional[str] = None,
        hide_search_hidden: bool = False,
        tags: Optional[List[str]] = None,
        memory_type: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Load the live D1 rows for a page of Vectorize matches in one query.

        Matches carry only an id (queries use returnMetadata="none", which
        keeps the topK ceiling at 100), so rows are found by the indexed
        ``vector_id`` column: normal stores use content_hash, conditional
        restores may use a staged id. Soft-deleted rows are left out, because
        _delete_vectorize_vector only warns on failure and a surviving vector
        must not resurface a deleted memory. A named ``store`` is applied here,
        since Vectorize holds every store's vectors (#1915).

        Each row carries two flags so the caller can count what it skips:
        ``search_hidden`` (with ``hide_search_hidden``, a type search leaves
        out, #2117; such rows come back without content, metadata or R2 key)
        and ``tag_match`` (with ``tags``, whether the row has any of them).
        With ``memory_type``, rows of another type load without content,
        metadata or R2 key, as hidden rows do, since the caller skips them.
        The ids and tags go in as JSON parameters, so a full page stays under
        D1's bound-parameter limit. Returns the rows keyed by ``vector_id``.
        """
        ids = [vector_id for vector_id in vector_ids if vector_id]
        if not ids:
            return {}
        params: List[Any] = []
        hidden_sql = "0"
        if hide_search_hidden:
            visible_sql, visible_params = _search_visible_predicate("m.memory_type")
            hidden_sql = f"NOT {visible_sql}"
            params.extend(visible_params)
        # Params follow the SQL below: hidden, type, ids, store, tags.
        type_match_sql = "1"
        if memory_type:
            type_match_sql = "m.memory_type IS ?"
            params.append(memory_type)
        store_sql, store_params = _store_clause(store, column="m.store")
        params.extend([json.dumps(ids), *store_params])
        tag_match_sql = "1"
        if tags:
            normalized_tags = _normalize_tags_ascii_lower(tags)
            tag_match_sql = (
                "EXISTS (SELECT 1 FROM memory_tags mt JOIN tags t ON t.id = mt.tag_id "
                "WHERE mt.memory_id = page.id AND LOWER(t.name) IN (SELECT value FROM json_each(?)))"
            )
            params.append(json.dumps(normalized_tags))
        sql = (
            f"WITH page AS (SELECT m.*, CASE WHEN {hidden_sql} THEN 1 ELSE 0 END AS search_hidden, "
            f"CASE WHEN {type_match_sql} THEN 1 ELSE 0 END AS type_match "
            "FROM memories m WHERE m.vector_id IN (SELECT value FROM json_each(?)) "
            f"AND m.deleted_at IS NULL{store_sql}) "
            "SELECT id, content_hash, memory_type, created_at, created_at_iso, updated_at, "
            "updated_at_iso, vector_id, store, search_hidden, type_match, "
            "CASE WHEN search_hidden = 1 OR type_match = 0 THEN '' ELSE content END AS content, "
            "CASE WHEN search_hidden = 1 OR type_match = 0 THEN NULL ELSE metadata_json END AS metadata_json, "
            "CASE WHEN search_hidden = 1 OR type_match = 0 THEN NULL ELSE r2_key END AS r2_key, "
            f"{tag_match_sql} AS tag_match FROM page"
        )
        payload = {"sql": sql, "params": params}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()
        if not result.get("success"):
            raise ValueError(f"D1 query failed: {result}")
        rows = result.get("result", [{}])[0].get("results") or []
        return {row["vector_id"]: row for row in rows}

    async def _load_r2_content(self, r2_key: str) -> str:
        """Load content from R2."""
        response = await self._retry_request("GET", f"{self.r2_url}/{r2_key}")
        return response.text
    
    async def _load_memory_tags(self, memory_id: int) -> List[str]:
        """Load tags for a memory from D1."""
        sql = """
        SELECT t.name FROM tags t
        JOIN memory_tags mt ON t.id = mt.tag_id
        WHERE mt.memory_id = ?
        """
        payload = {"sql": sql, "params": [memory_id]}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()
        
        if result.get("success") and result.get("result", [{}])[0].get("results"):
            return [row["name"] for row in result["result"][0]["results"]]
        
        return []
    
    async def search_by_tags(
        self,
        tags: List[str],
        operation: str = "AND",
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        include_pending: bool = False,
        include_superseded: bool = True,  # interface parity (#1803); not filtered here
    ) -> List[Memory]:
        """Search memories by tags with AND/OR semantics and optional time filtering."""
        return await self._search_by_tags_internal(
            tags=tags,
            operation=operation,
            time_start=time_start,
            time_end=time_end
        )

    async def search_by_tag(self, tags: List[str], time_start: Optional[float] = None, include_superseded: bool = True) -> List[Memory]:  # include_superseded: interface parity (#1803); not filtered here
        """Search memories by tags with optional time filtering (legacy OR behavior)."""
        return await self._search_by_tags_internal(
            tags=tags,
            operation="OR",
            time_start=time_start,
            time_end=None
        )

    async def _search_by_tags_internal(
        self,
        tags: List[str],
        operation: Optional[str] = None,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None
    ) -> List[Memory]:
        """Shared implementation for tag-based queries with optional time filtering."""
        try:
            if not tags:
                return []

            deduped_tags = normalize_tags_for_search(tags)
            if not deduped_tags:
                return []

            normalized_operation = normalize_operation(operation)
            sql, params = build_tag_search_query(deduped_tags, normalized_operation,
                                                time_start, time_end)

            payload = {"sql": sql, "params": params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                raise ValueError(f"D1 tag search failed: {result}")

            rows = result.get("result", [{}])[0].get("results") or []
            memories: List[Memory] = []

            for row in rows:
                memory = await self._load_memory_from_row(row)
                if memory:
                    memories.append(memory)

            logger.info(
                "Found %d memories with tags: %s (operation: %s)",
                len(memories),
                deduped_tags,
                normalized_operation
            )
            return memories

        except Exception as e:
            logger.error(
                "Failed to search memories by tags %s with operation %s: %s",
                [_sanitize_log_value(t) for t in tags],
                _sanitize_log_value(operation),
                _sanitize_log_value(e)
            )
            return []
    
    async def _load_memory_from_row(self, row: Dict[str, Any]) -> Optional[Memory]:
        """Load memory from D1 row data."""
        try:
            # Load content from R2 if needed
            content = row["content"]
            if row.get("r2_key") and content.startswith("[R2 Content:"):
                content = await self._load_r2_content(row["r2_key"])
            
            # Load tags
            tags = await self._load_memory_tags(row["id"])

            # Parse and decompress metadata
            metadata = {}
            if row.get("metadata_json"):
                metadata = json.loads(row["metadata_json"])
                # Decompress CSV-encoded quality metadata if present
                from ..quality.metadata_codec import decompress_metadata_from_sync
                metadata = decompress_metadata_from_sync(metadata)

            memory = Memory(
                content=content,
                content_hash=row["content_hash"],
                tags=tags,
                memory_type=row.get("memory_type"),
                metadata=metadata,
                created_at=row.get("created_at"),
                created_at_iso=row.get("created_at_iso"),
                updated_at=row.get("updated_at"),
                updated_at_iso=row.get("updated_at_iso")
            )
            
            return memory
            
        except Exception as e:
            logger.error("Failed to load memory from row: %s", _sanitize_log_value(e))
            return None
    
    async def delete(self, content_hash: str, store: Optional[str] = None) -> Tuple[bool, str]:
        """Delete a memory by its hash."""
        try:
            # Find memory in D1
            # Confined to the claimed store before Vectorize or R2 is touched (#1878).
            store_sql, store_params = _store_clause(store)
            sql = f"SELECT * FROM memories WHERE content_hash = ?{store_sql}"
            payload = {"sql": sql, "params": [content_hash, *store_params]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()
            
            if not result.get("success") or not result.get("result", [{}])[0].get("results"):
                return False, f"Memory not found: {content_hash}"
            
            row = result["result"][0]["results"][0]
            memory_id = row["id"]
            vector_id = row.get("vector_id")
            r2_key = row.get("r2_key")
            
            # Delete from Vectorize
            if vector_id:
                await self._delete_vectorize_vector(vector_id)
            
            # Delete from R2 if present
            if r2_key:
                await self._delete_r2_content(r2_key)
            
            # Soft-delete from D1: set deleted_at timestamp instead of DELETE
            delete_sql = "UPDATE memories SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL"
            payload = {"sql": delete_sql, "params": [time.time(), memory_id]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()
            
            if not result.get("success"):
                raise ValueError(f"Failed to delete from D1: {result}")
            
            logger.info("Successfully deleted memory: %s", _sanitize_log_value(content_hash))
            return True, "Memory deleted successfully"

        except Exception as e:
            logger.error("Failed to delete memory %s: %s", _sanitize_log_value(content_hash), _sanitize_log_value(e))
            return False, f"Deletion failed: {str(e)}"

    async def get_by_exact_content(self, content: str, store: Optional[str] = None) -> List[Memory]:
        """Retrieve memories by case-insensitive substring match."""
        try:
            # Use LIKE for substring matching (D1 SQL is case-insensitive by default)
            store_sql, store_params = _store_clause(store)
            sql = f"""
                SELECT * FROM memories
                WHERE content LIKE '%' || ? || '%' ESCAPE '\\'
                AND deleted_at IS NULL{store_sql}
                ORDER BY created_at DESC
            """
            # Escape LIKE wildcards so the query is matched literally.
            escaped = content.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            payload = {"sql": sql, "params": [escaped, *store_params]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success") or not result.get("result", [{}])[0].get("results"):
                return []

            memories = []
            for row in result["result"][0]["results"]:
                memory = await self._load_memory_from_row(row)
                if memory:
                    memories.append(memory)

            return memories

        except Exception as e:
            logger.error("Error in exact content match (Cloudflare): %s", _sanitize_log_value(str(e)))
            return []

    async def get_tombstone_for_hash(self, content_hash: str) -> Optional[float]:
        """Return the current D1 deletion timestamp for a content hash.

        ``None`` means that the hash has no current tombstone (it is either live
        or absent). Read failures are raised so callers cannot mistake an
        unavailable D1 state for a cleared conflict.
        """
        response = await self._retry_request(
            "POST",
            f"{self.d1_url}/query",
            json={
                "sql": (
                    "SELECT deleted_at FROM memories "
                    "WHERE content_hash = ? LIMIT 1"
                ),
                "params": [content_hash],
            },
        )
        result = response.json()
        return self._parse_tombstone_response(result)

    @staticmethod
    def _parse_tombstone_response(result: Dict[str, Any]) -> Optional[float]:
        """Validate a D1 query result and return its finite deletion time."""
        if not result.get("success"):
            raise RuntimeError("Failed to read tombstone state from Cloudflare D1")

        result_sets = result.get("result")
        if not isinstance(result_sets, list) or not result_sets:
            raise RuntimeError("Cloudflare D1 returned an invalid tombstone response")
        rows = result_sets[0].get("results")
        if not isinstance(rows, list):
            raise RuntimeError("Cloudflare D1 returned an invalid tombstone response")
        if not rows:
            return None

        if not isinstance(rows[0], dict) or "deleted_at" not in rows[0]:
            raise RuntimeError("Cloudflare D1 returned an invalid tombstone response")
        return CloudflareStorage._parse_tombstone_timestamp(rows[0]["deleted_at"])

    @staticmethod
    def _parse_tombstone_timestamp(deleted_at: Any) -> Optional[float]:
        if deleted_at is None:
            return None

        try:
            timestamp = float(deleted_at)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Cloudflare D1 returned an invalid tombstone timestamp"
            ) from exc
        if not math.isfinite(timestamp):
            raise RuntimeError(
                "Cloudflare D1 returned an invalid tombstone timestamp"
            )
        return timestamp

    async def get_by_hash(self, content_hash: str, store: Optional[str] = None) -> Optional[Memory]:
        """Get a memory by its content hash using direct O(1) D1 lookup."""
        try:
            # Query D1 for the memory. Soft-deleted rows must not resurface here:
            # the Memory model carries no deleted_at field, so callers cannot tell
            # a deleted row from a live one after construction.
            store_sql, store_params = _store_clause(store)
            sql = f"SELECT * FROM memories WHERE content_hash = ? AND deleted_at IS NULL{store_sql}"
            payload = {"sql": sql, "params": [content_hash, *store_params]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success") or not result.get("result", [{}])[0].get("results"):
                return None

            row = result["result"][0]["results"][0]

            # Load content from R2 if needed
            content = row["content"]
            if row.get("r2_key") and content.startswith("[R2 Content:"):
                content = await self._load_r2_content(row["r2_key"])

            # Load tags
            tags = await self._load_memory_tags(row["id"])

            # Parse and decompress metadata
            metadata = {}
            if row.get("metadata_json"):
                metadata = json.loads(row["metadata_json"])
                # Decompress CSV-encoded quality metadata if present
                from ..quality.metadata_codec import decompress_metadata_from_sync
                metadata = decompress_metadata_from_sync(metadata)

            # Construct Memory object
            memory = Memory(
                content=content,
                content_hash=content_hash,
                tags=tags,
                memory_type=row.get("memory_type"),
                metadata=metadata,
                created_at=row.get("created_at"),
                created_at_iso=row.get("created_at_iso"),
                updated_at=row.get("updated_at"),
                updated_at_iso=row.get("updated_at_iso")
            )

            return memory

        except Exception as e:
            logger.error("Failed to get memory by hash %s: %s", _sanitize_log_value(content_hash), _sanitize_log_value(e))
            return None

    async def _delete_vectorize_vector(self, vector_id: str) -> None:
        """Delete vector from Vectorize."""
        # Correct endpoint uses underscores, not hyphens
        payload = {"ids": [vector_id]}

        response = await self._retry_request("POST", f"{self.vectorize_url}/delete_by_ids", json=payload)
        result = response.json()

        if not result.get("success"):
            logger.warning("Failed to delete vector from Vectorize: %s", _sanitize_log_value(result))

    async def delete_vectors_by_ids(self, vector_ids: List[str]) -> Dict[str, Any]:
        """Delete multiple vectors from Vectorize by their IDs."""
        payload = {"ids": vector_ids}
        response = await self._retry_request(
            "POST",
            f"{self.vectorize_url}/delete_by_ids",
            json=payload
        )
        return response.json()

    async def _delete_r2_content(self, r2_key: str) -> None:
        """Delete content from R2."""
        try:
            response = await self._retry_request("DELETE", f"{self.r2_url}/{r2_key}")
            if response.status_code not in [200, 204, 404]:  # 404 is fine if already deleted
                logger.warning("Failed to delete R2 content: %s", response.status_code)
        except Exception as e:
            logger.warning("Failed to delete R2 content %s: %s", _sanitize_log_value(r2_key), _sanitize_log_value(e))
    
    async def delete_by_tag(self, tag: str) -> Tuple[int, str]:
        """Delete memories by tag, ignoring letter case like the count and the reads."""
        try:
            # Find memories with the tag
            memories = await self.search_by_tag([tag])
            
            deleted_count = 0
            for memory in memories:
                success, _ = await self.delete(memory.content_hash)
                if success:
                    deleted_count += 1
            
            logger.info("Deleted %s memories with tag: %s", deleted_count, _sanitize_log_value(tag))
            return deleted_count, f"Deleted {deleted_count} memories"

        except Exception as e:
            logger.error("Failed to delete by tag %s: %s", _sanitize_log_value(tag), _sanitize_log_value(e))
            return 0, f"Deletion failed: {str(e)}"

    async def _d1_rows(self, sql: str, params: List[Any]) -> List[Dict[str, Any]]:
        """Run one D1 query and return its rows; raise if D1 reports a failure."""
        response = await self._retry_request(
            "POST", f"{self.d1_url}/query", json={"sql": sql, "params": params}
        )
        result = response.json()
        if not result.get("success"):
            raise ValueError(f"D1 query failed: {result.get('errors')}")
        return (result.get("result") or [{}])[0].get("results") or []

    async def _matching_tag_names(self, tags: List[str]) -> List[str]:
        """Return the stored tag names that match ANY of the given tags.

        Python compares them (#2399), as the dry run of ``delete_memories()`` does:
        D1 folds the case of ASCII letters only. The tag tables hold the current
        tags; an edit does not reach the ``memories.tags`` column.
        """
        rows = await self._d1_rows("SELECT name FROM tags", [])
        return [row["name"] for row in rows if _matches_tag_filter([row["name"]], tags, "any")]

    async def delete_by_tags(self, tags: List[str], store: Optional[str] = None) -> Tuple[int, str, List[str]]:
        """
        Delete memories matching ANY of the given tags (optimized for Issue #374).

        Letter case is ignored.

        Returns:
            Tuple of (count, message, deleted_hashes)
        """
        try:
            if not tags:
                return 0, "No tags provided", []

            names = await self._matching_tag_names(tags)
            store_sql, store_params = _store_clause(store)
            sql = f'''
                SELECT content_hash FROM memories
                WHERE id IN (
                    SELECT mt.memory_id FROM memory_tags mt JOIN tags t ON t.id = mt.tag_id
                    WHERE t.name IN (SELECT value FROM json_each(?))
                )
                AND deleted_at IS NULL{store_sql}
            '''
            rows = await self._d1_rows(sql, [json.dumps(names), *store_params]) if names else []
            hashes = [row["content_hash"] for row in rows]
            if not hashes:
                return 0, f"No memories found matching tags: {tags}", []

            # Delete each matching memory
            deleted_count = 0
            deleted_hashes = []
            for content_hash in hashes:
                success, _ = await self.delete(content_hash, store=store)
                if success:
                    deleted_count += 1
                    deleted_hashes.append(content_hash)

            logger.info("Deleted %s memories matching tags: %s", deleted_count, _sanitize_log_value(tags))
            return deleted_count, f"Successfully deleted {deleted_count} memories matching {len(tags)} tag(s)", deleted_hashes

        except Exception as e:
            logger.error("Failed to delete by tags %s: %s", _sanitize_log_value(tags), _sanitize_log_value(e))
            return 0, f"Deletion failed: {str(e)}", []

    async def delete_by_timeframe(self, start_date: date, end_date: date, tag: Optional[str] = None) -> Tuple[int, str]:
        """Delete memories within a specific date range."""
        try:
            # Convert dates to timestamps
            start_ts = datetime.combine(start_date, datetime.min.time()).timestamp()
            end_ts = datetime.combine(end_date, datetime.max.time()).timestamp()

            if tag:
                # Delete with tag filter
                sql = f'''
                    SELECT content_hash FROM memories
                    WHERE created_at >= ? AND created_at <= ?
                    AND {_TAG_MATCH_SQL}
                    AND deleted_at IS NULL
                '''
                params = (start_ts, end_ts, *_tag_match_params(tag))
            else:
                # Delete all in timeframe
                sql = '''
                    SELECT content_hash FROM memories
                    WHERE created_at >= ? AND created_at <= ?
                    AND deleted_at IS NULL
                '''
                params = (start_ts, end_ts)

            # CORRECT PATTERN: Use _retry_request instead of non-existent _execute_d1_query
            payload = {"sql": sql, "params": params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success") or not result.get("result", [{}])[0].get("results"):
                return 0, "No memories found in timeframe"

            hashes = [row["content_hash"] for row in result["result"][0]["results"]]

            # Delete each memory
            deleted_count = 0
            for content_hash in hashes:
                success, _ = await self.delete(content_hash)
                if success:
                    deleted_count += 1

            return deleted_count, f"Deleted {deleted_count} memories from {start_date} to {end_date}" + (f" with tag '{tag}'" if tag else "")

        except Exception as e:
            logger.error("Error deleting by timeframe in Cloudflare: %s", _sanitize_log_value(str(e)))
            return 0, f"Error: {str(e)}"

    async def count_memories_before_date(self, before_date: date) -> int:
        """Count what ``delete_before_date`` without a tag would delete."""
        before_ts = datetime.combine(before_date, datetime.min.time()).timestamp()
        payload = {
            "sql": "SELECT COUNT(*) AS count FROM memories "
                   "WHERE created_at < ? AND deleted_at IS NULL",
            "params": [before_ts],
        }
        url = f"{self.d1_url}/query"
        result = (await self._retry_request("POST", url, json=payload)).json()
        if not result.get("success"):
            raise RuntimeError("D1 could not count the memories before the date")
        return result["result"][0]["results"][0]["count"]

    async def delete_before_date(self, before_date: date, tag: Optional[str] = None) -> Tuple[int, str]:
        """Delete memories created before a specific date."""
        try:
            # Convert date to timestamp
            before_ts = datetime.combine(before_date, datetime.min.time()).timestamp()

            if tag:
                # Delete with tag filter
                sql = f'''
                    SELECT content_hash FROM memories
                    WHERE created_at < ?
                    AND {_TAG_MATCH_SQL}
                    AND deleted_at IS NULL
                '''
                params = (before_ts, *_tag_match_params(tag))
            else:
                # Delete all before date
                sql = '''
                    SELECT content_hash FROM memories
                    WHERE created_at < ?
                    AND deleted_at IS NULL
                '''
                params = (before_ts,)

            # CORRECT PATTERN: Use _retry_request instead of non-existent _execute_d1_query
            payload = {"sql": sql, "params": params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success") or not result.get("result", [{}])[0].get("results"):
                return 0, "No memories found before date"

            hashes = [row["content_hash"] for row in result["result"][0]["results"]]

            # Delete each memory
            deleted_count = 0
            for content_hash in hashes:
                success, _ = await self.delete(content_hash)
                if success:
                    deleted_count += 1

            return deleted_count, f"Deleted {deleted_count} memories before {before_date}" + (f" with tag '{tag}'" if tag else "")

        except Exception as e:
            logger.error("Error deleting before date in Cloudflare: %s", _sanitize_log_value(str(e)))
            return 0, f"Error: {str(e)}"

    async def cleanup_duplicates(self) -> Tuple[int, str]:
        """Remove duplicate memories based on content hash."""
        try:
            # Find duplicates in D1
            sql = """
            SELECT content_hash, COUNT(*) as count, MIN(id) as keep_id
            FROM memories
            GROUP BY content_hash
            HAVING COUNT(*) > 1
            """
            
            payload = {"sql": sql}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()
            
            if not result.get("success"):
                raise ValueError(f"Failed to find duplicates: {result}")
            
            duplicate_groups = result.get("result", [{}])[0].get("results", [])
            
            total_deleted = 0
            for group in duplicate_groups:
                content_hash = group["content_hash"]
                keep_id = group["keep_id"]
                
                # Soft delete all except the first one
                delete_sql = "UPDATE memories SET deleted_at = ? WHERE content_hash = ? AND id != ? AND deleted_at IS NULL"
                payload = {"sql": delete_sql, "params": [time.time(), content_hash, keep_id]}
                response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
                result = response.json()
                
                if result.get("success") and result.get("result", [{}])[0].get("meta"):
                    deleted = result["result"][0]["meta"].get("changes", 0)
                    total_deleted += deleted
            
            logger.info("Cleaned up %s duplicate memories", total_deleted)
            return total_deleted, f"Removed {total_deleted} duplicates"
            
        except Exception as e:
            logger.error("Failed to cleanup duplicates: %s", _sanitize_log_value(e))
            return 0, f"Cleanup failed: {str(e)}"

    async def _persist_access_metadata(self, memory: Memory):
        """
        Persist access tracking metadata (access_count, last_accessed_at) to storage.

        Args:
            memory: Memory object with updated access metadata
        """
        # Update metadata in D1. #1464: merge only the access keys into the
        # stored JSON instead of replacing it with this snapshot, so a metadata
        # update committed after the read is kept. D1 is SQLite: json_set works.
        # Metadata text SQLite's JSON functions reject (Python writes NaN and
        # Infinity) is left unchanged rather than reset to {}.
        merged_sql, merged_params = _access_metadata_merge_sql("metadata_json", memory.metadata)
        payload = {
            "sql": f"UPDATE memories SET metadata_json = {merged_sql} WHERE content_hash = ?",
            "params": [*merged_params, memory.content_hash],
        }
        await self._retry_request("POST", f"{self.d1_url}/query", json=payload)

    async def update_memory_metadata(
        self,
        content_hash: str,
        updates: Dict[str, Any],
        preserve_timestamps: bool = True,
        store: Optional[str] = None,
        replace_metadata: bool = False,
        if_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Update memory metadata without recreating the entry.

        Metadata fields are merged into the stored ones, as on sqlite-vec.
        ``replace_metadata`` stores them instead: the sync forwarder sends the
        complete memory, and a deleted copy's fields must not survive in it.

        ``store`` confines the UPDATE to that store; a memory in another store
        is reported as not found and left unchanged (#1878).
        """
        if if_metadata is not None:
            # Never apply a conditional update unconditionally (#2269).
            return False, UNSUPPORTED_MESSAGE
        try:
            # Build update SQL
            update_fields, params = _metadata_assignment(updates, replace_metadata)
            
            if "memory_type" in updates:
                update_fields.append("memory_type = ?")
                params.append(updates["memory_type"])
            
            # Handle timestamp updates based on preserve_timestamps flag
            now = time.time()
            now_iso = datetime.now(timezone.utc).isoformat()  # match float UTC epoch

            tag_change_sql = (
                "EXISTS (SELECT t.name FROM memory_tags mt JOIN tags t ON t.id = mt.tag_id "
                "WHERE mt.memory_id = memories.id EXCEPT SELECT value FROM json_each(?)) "
                "OR EXISTS (SELECT value FROM json_each(?) EXCEPT SELECT t.name "
                "FROM memory_tags mt JOIN tags t ON t.id = mt.tag_id WHERE mt.memory_id = memories.id)"
            )
            tag_params = [json.dumps(updates["tags"])] * 2 if "tags" in updates else []

            if not preserve_timestamps:
                # When preserve_timestamps=False, use timestamps from updates dict if provided
                # This allows syncing timestamps from source (e.g., SQLite → Cloudflare)
                # Always preserve created_at (never reset to current time!)
                if "created_at" in updates:
                    update_fields.append("created_at = ?")
                    params.append(updates["created_at"])
                if "created_at_iso" in updates:
                    update_fields.append("created_at_iso = ?")
                    params.append(updates["created_at_iso"])
                # Use updated_at from updates or current time
                update_fields.append("updated_at = ?")
                params.append(updates.get("updated_at", now))
                if "updated_at_iso" in updates:
                    update_fields.append("updated_at_iso = ?")
                    params.append(updates["updated_at_iso"])
                else:
                    update_fields.append("updated_at_iso = ?")
                    params.append(now_iso)
            elif any(key in updates for key in ("tags", "memory_type", "content")):
                # Hybrid batches include tags/type even for metadata-only changes.
                # Classify changes inside the UPDATE, without a read/write gap.
                conditions = []
                condition_params = []
                if "content" in updates:
                    conditions.append("1")
                if "memory_type" in updates:
                    conditions.append("memory_type IS NOT ?")
                    condition_params.append(updates["memory_type"])
                if "tags" in updates:
                    conditions.append(f"({tag_change_sql})")
                    condition_params.extend(tag_params)
                condition = " OR ".join(conditions)
                for column, value in (("updated_at", now), ("updated_at_iso", now_iso)):
                    update_fields.append(f"{column} = CASE WHEN {condition} THEN ? ELSE {column} END")
                    params.extend(condition_params + [value])
            
            if not update_fields:
                return True, "No updates needed"
            
            # Update memory record
            store_sql, store_params = _store_clause(store)
            sql = (
                f"UPDATE memories SET {', '.join(update_fields)} "
                f"WHERE content_hash = ? AND deleted_at IS NULL{store_sql} "
                f"RETURNING id, {_METADATA_MERGED_SQL} AS metadata_merged"
            )
            params.append(content_hash)
            params.extend(store_params)
            if "tags" in updates:
                sql += f", ({tag_change_sql}) AS tags_changed"
                params.extend(tag_params)
            
            payload = {"sql": sql, "params": params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()
            
            if not result.get("success"):
                raise ValueError(f"Failed to update memory: {result}")

            update_result = result.get("result", [{}])[0]
            rows = update_result.get("results", [])
            if not rows:
                return False, "Memory not found"
            if not rows[0].get("metadata_merged", True):
                await self._repair_d1_metadata(content_hash)
                return await self.update_memory_metadata(
                    content_hash, updates, preserve_timestamps, store, replace_metadata
                )
            
            # Handle tag updates if provided
            if "tags" in updates and rows[0]["tags_changed"]:
                await self._update_memory_tags(content_hash, updates["tags"])
            
            logger.info("Successfully updated memory metadata: %s", _sanitize_log_value(content_hash))
            return True, "Memory metadata updated successfully"
            
        except Exception as e:
            logger.error("Failed to update memory metadata %s: %s", _sanitize_log_value(content_hash), _sanitize_log_value(e))
            return False, f"Update failed: {str(e)}"
    
    async def _repair_d1_metadata(self, content_hash: str) -> None:
        """Rewrite metadata text that SQLite cannot parse, so that it can be merged."""
        url = f"{self.d1_url}/query"
        sql = (
            "SELECT metadata_json FROM memories "
            "WHERE content_hash = ? AND deleted_at IS NULL"
        )
        payload = {"sql": sql, "params": [content_hash]}
        response = await self._retry_request("POST", url, json=payload)
        rows = response.json()["result"][0]["results"]
        if not rows:
            return  # deleted meanwhile; the repeated update reports it
        stored = rows[0]["metadata_json"]
        sql = (
            "UPDATE memories SET metadata_json = ? "
            "WHERE content_hash = ? AND metadata_json IS ? AND deleted_at IS NULL"
        )
        payload = {"sql": sql, "params": [_finite_json(stored), content_hash, stored]}
        await self._retry_request("POST", url, json=payload)

    async def _update_memory_tags(self, content_hash: str, new_tags: List[str]) -> None:
        """Update tags for a memory."""
        # Get memory ID
        sql = "SELECT id FROM memories WHERE content_hash = ?"
        payload = {"sql": sql, "params": [content_hash]}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()
        
        if not result.get("success") or not result.get("result", [{}])[0].get("results"):
            raise ValueError(f"Memory not found: {content_hash}")
        
        memory_id = result["result"][0]["results"][0]["id"]
        
        # Delete existing tag relationships
        delete_sql = "DELETE FROM memory_tags WHERE memory_id = ?"
        payload = {"sql": delete_sql, "params": [memory_id]}
        await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        
        # Add new tags
        if new_tags:
            await self._store_d1_tags(memory_id, new_tags)
    
    async def health_probe(self) -> bool:
        """
        Cheap liveness check for D1 that reads no table rows.

        `get_stats()` scans the whole `memories` table, so using it as the
        background sync health check cost tens of thousands of D1 row reads
        every cycle — on its own enough to exhaust the D1 free tier's daily
        read allowance. This answers the only question the health check
        actually asks, namely whether D1 is responding.
        """
        payload = {"sql": "SELECT 1"}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        return bool(response.json().get("success"))

    async def purge_deleted(self, older_than_days: int = 30) -> int:
        """
        Permanently remove D1 tombstones past the retention window.

        `delete()` already drops the Vectorize entry and any R2 object at
        soft-delete time, so a tombstone is nothing but a D1 row by the time it
        gets here. Leaving them costs more than tidiness: every stats query
        scans them, and they had grown to more than half the table.

        Batches are bounded by id rather than by a bound-parameter list, which
        keeps each statement to two parameters regardless of batch size.

        Note: a re-store of the same content bypasses the `older_than_days` window —
        the tombstone either is dropped before insert (`_insert_d1_memory_row`) or is
        restored in place (`_restore_d1_tombstone`). In both cases the D1 row stops
        being a tombstone immediately. The durable tombstone for sync is the
        `sync_events` row with `op='delete'` (ADR-0009), so this does not affect
        conflict resolution.
        """
        cutoff = time.time() - (older_than_days * 86400)
        batch_size = 1000
        total_purged = 0

        while True:
            select_sql = (
                "SELECT id FROM memories WHERE deleted_at IS NOT NULL AND deleted_at < ? "
                "ORDER BY id ASC LIMIT ?"
            )
            response = await self._retry_request(
                "POST", f"{self.d1_url}/query",
                json={"sql": select_sql, "params": [cutoff, batch_size]}
            )
            result = response.json()
            if not result.get("success"):
                logger.error("Tombstone purge lookup failed: %s", _sanitize_log_value(result.get('errors')))
                break

            rows = result["result"][0].get("results", [])
            if not rows:
                break
            max_id = rows[-1]["id"]

            # Join rows first. D1 enforces foreign keys the way `PRAGMA foreign_keys = on`
            # does, so the schema's ON DELETE CASCADE would take these rows with the
            # memories below; deleting them explicitly keeps the purge from depending on
            # that, and bounds the work each batch does.
            tags_sql = (
                "DELETE FROM memory_tags WHERE memory_id IN "
                "(SELECT id FROM memories WHERE deleted_at IS NOT NULL AND deleted_at < ? AND id <= ?)"
            )
            response = await self._retry_request(
                "POST", f"{self.d1_url}/query",
                json={"sql": tags_sql, "params": [cutoff, max_id]}
            )
            result = response.json()
            if not result.get("success"):
                # Stop here rather than delete the memories anyway: a D1 that just
                # failed a write is no state in which to keep purging.
                logger.error("Tombstone tag purge failed: %s", _sanitize_log_value(result.get('errors')))
                break

            delete_sql = "DELETE FROM memories WHERE deleted_at IS NOT NULL AND deleted_at < ? AND id <= ?"
            response = await self._retry_request(
                "POST", f"{self.d1_url}/query",
                json={"sql": delete_sql, "params": [cutoff, max_id]}
            )
            result = response.json()
            if not result.get("success"):
                logger.error("Tombstone purge failed: %s", _sanitize_log_value(result.get('errors')))
                break

            total_purged += len(rows)
            if len(rows) < batch_size:
                break

        if total_purged:
            logger.info("Purged %d D1 tombstones older than %d days", total_purged, older_than_days)
        return total_purged

    async def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        try:
            # Calculate timestamp for memories from last 7 days
            week_ago = time.time() - (7 * 24 * 60 * 60)

            # Filter tombstones (deleted_at IS NOT NULL) so `total_memories` is
            # consistent with SqliteVecMemoryStorage — otherwise hybrid health reports
            # show CF counts inflated by soft-deleted rows, which looks like sync drift
            # but is just an unfiltered stats query (see issue #750 follow-up).
            # COALESCE guards against NULL when the filtered set is empty.
            # One pass over `memories` instead of four. The previous version put the
            # week and tombstone counts in subqueries, so D1 scanned the table again
            # for each of them — measurable as roughly a third of this query's
            # rows_read. Conditional aggregates give the same numbers for one scan.
            sql = """
            SELECT
                COUNT(*) FILTER (WHERE deleted_at IS NULL) as total_memories,
                COALESCE(SUM(content_size) FILTER (WHERE deleted_at IS NULL), 0) as total_content_size,
                COUNT(DISTINCT CASE WHEN deleted_at IS NULL THEN vector_id END) as total_vectors,
                COUNT(r2_key) FILTER (WHERE deleted_at IS NULL) as r2_stored_count,
                (SELECT COUNT(*) FROM tags) as unique_tags,
                COUNT(*) FILTER (WHERE created_at >= ? AND deleted_at IS NULL) as memories_this_week,
                COUNT(*) FILTER (WHERE deleted_at IS NOT NULL) as tombstone_count
            FROM memories
            """

            payload = {"sql": sql, "params": [week_ago]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if result.get("success") and result.get("result", [{}])[0].get("results"):
                stats = result["result"][0]["results"][0]

                return {
                    "total_memories": stats.get("total_memories", 0),
                    "unique_tags": stats.get("unique_tags", 0),
                    "memories_this_week": stats.get("memories_this_week", 0),
                    "total_content_size_bytes": stats.get("total_content_size", 0),
                    "total_vectors": stats.get("total_vectors", 0),
                    "tombstone_count": stats.get("tombstone_count", 0),
                    "r2_stored_count": stats.get("r2_stored_count", 0),
                    "storage_backend": "cloudflare",
                    "vectorize_index": self.vectorize_index,
                    "d1_database": self.d1_database_id,
                    "r2_bucket": self.r2_bucket,
                    "status": "operational"
                }

            return {
                "total_memories": 0,
                "unique_tags": 0,
                "memories_this_week": 0,
                "storage_backend": "cloudflare",
                "status": "operational"
            }

        except Exception as e:
            logger.error("Failed to get stats: %s", _sanitize_log_value(e))
            return {
                "total_memories": 0,
                "unique_tags": 0,
                "memories_this_week": 0,
                "storage_backend": "cloudflare",
                "status": "error",
                "error": str(e)
            }
    
    async def get_all_tags(self) -> List[str]:
        """Get all unique tags in the storage."""
        try:
            sql = "SELECT name FROM tags ORDER BY name"
            payload = {"sql": sql}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if result.get("success") and result.get("result", [{}])[0].get("results"):
                return [row["name"] for row in result["result"][0]["results"]]

            return []

        except Exception as e:
            logger.error("Failed to get all tags: %s", _sanitize_log_value(e))
            return []

    async def get_all_tags_with_counts(self, store: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all tags with the number of live memories that use them.

        When ``store`` is named, only that store's live memories are counted
        and tags without one are left out (#1915).
        """
        try:
            store_sql, store_params = _store_clause(store, column="m.store")
            if store_params:
                sql = f"""
                    SELECT t.name as tag, COUNT(mt.memory_id) as count
                    FROM tags t
                    JOIN memory_tags mt ON t.id = mt.tag_id
                    JOIN memories m ON m.id = mt.memory_id
                    WHERE m.deleted_at IS NULL{store_sql}
                    GROUP BY t.id
                    ORDER BY count DESC, t.name ASC
                """
            else:
                sql = """
                    SELECT t.name as tag, COUNT(m.id) as count
                    FROM tags t
                    LEFT JOIN memory_tags mt ON t.id = mt.tag_id
                    LEFT JOIN memories m
                        ON m.id = mt.memory_id AND m.deleted_at IS NULL
                    GROUP BY t.id
                    ORDER BY count DESC, t.name ASC
                """
            payload = {"sql": sql, "params": store_params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if result.get("success") and result.get("result", [{}])[0].get("results"):
                return [row for row in result["result"][0]["results"]]

            return []

        except Exception as e:
            logger.error("Failed to get tags with counts: %s", _sanitize_log_value(e))
            return []
    
    async def get_recent_memories(self, n: int = 10) -> List[Memory]:
        """Get n most recent memories."""
        try:
            sql = "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?"
            payload = {"sql": sql, "params": [n]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            memories = []
            if result.get("success") and result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        memories.append(memory)

            logger.info("Retrieved %s recent memories", len(memories))
            return memories

        except Exception as e:
            logger.error("Failed to get recent memories: %s", _sanitize_log_value(e))
            return []

    async def get_largest_memories(self, n: int = 10) -> List[Memory]:
        """Get n largest memories by content length."""
        try:
            sql = "SELECT * FROM memories ORDER BY LENGTH(content) DESC LIMIT ?"
            payload = {"sql": sql, "params": [n]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            memories = []
            if result.get("success") and result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        memories.append(memory)

            logger.info("Retrieved %s largest memories", len(memories))
            return memories

        except Exception as e:
            logger.error("Failed to get largest memories: %s", _sanitize_log_value(e))
            return []

    async def _fetch_d1_timestamps(
        self, cutoff_timestamp: Optional[float] = None, store: Optional[str] = None
    ) -> List[float]:
        """Fetch timestamps from D1 database with optional time filter.

        Args:
            cutoff_timestamp: Optional Unix timestamp to filter memories (>=)

        Returns:
            List of Unix timestamps (float) in descending order

        Raises:
            Exception: If D1 query fails
        """
        store_sql, store_params = _store_clause(store)
        if cutoff_timestamp is not None:
            sql = f"SELECT created_at FROM memories WHERE deleted_at IS NULL AND created_at >= ?{store_sql} ORDER BY created_at DESC"
            payload = {"sql": sql, "params": [cutoff_timestamp, *store_params]}
        else:
            sql = f"SELECT created_at FROM memories WHERE deleted_at IS NULL{store_sql} ORDER BY created_at DESC"
            payload = {"sql": sql, "params": store_params}

        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()

        timestamps = []
        if result.get("success") and result.get("result", [{}])[0].get("results"):
            for row in result["result"][0]["results"]:
                if row.get("created_at") is not None:
                    timestamps.append(float(row["created_at"]))

        return timestamps

    async def get_memory_timestamps(self, days: Optional[int] = None, store: Optional[str] = None) -> List[float]:
        """
        Get memory creation timestamps only, without loading full memory objects.

        This is an optimized method for analytics that only needs timestamps,
        avoiding the overhead of loading full memory content and embeddings.

        Args:
            days: Optional filter to only get memories from last N days

        Returns:
            List of Unix timestamps (float) in descending order (newest first)
        """
        try:
            cutoff_timestamp = None
            if days is not None:
                cutoff = datetime.now(timezone.utc) - timedelta(days=days)
                cutoff_timestamp = cutoff.timestamp()

            timestamps = await self._fetch_d1_timestamps(cutoff_timestamp, store=store)
            logger.info("Retrieved %s memory timestamps", len(timestamps))
            return timestamps

        except Exception as e:
            logger.error("Failed to get memory timestamps: %s", _sanitize_log_value(e))
            return []

    def sanitized(self, tags):
        """Sanitize and normalize tags to a JSON string.

        This method provides compatibility with the storage backend interface.
        """
        if tags is None:
            return json.dumps([])
        
        # If we get a string, split it into an array
        if isinstance(tags, str):
            tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
        # If we get an array, use it directly
        elif isinstance(tags, list):
            tags = [str(tag).strip() for tag in tags if str(tag).strip()]
        else:
            return json.dumps([])
                
        # Return JSON string representation of the array
        return json.dumps(tags)
    
    async def recall(self, query: Optional[str] = None, n_results: int = 5, start_timestamp: Optional[float] = None, end_timestamp: Optional[float] = None, store: Optional[str] = None) -> List[MemoryQueryResult]:
        """
        Retrieve memories with combined time filtering and optional semantic search.

        Args:
            query: Optional semantic search query. If None, only time filtering is applied.
            n_results: Maximum number of results to return.
            start_timestamp: Optional start time for filtering.
            end_timestamp: Optional end time for filtering.

        Returns:
            List of MemoryQueryResult objects.
        """
        try:
            # Build time filtering WHERE clause for D1
            time_conditions = []
            params = []

            if start_timestamp is not None:
                time_conditions.append("created_at >= ?")
                params.append(float(start_timestamp))

            if end_timestamp is not None:
                time_conditions.append("created_at <= ?")
                params.append(float(end_timestamp))

            time_where = " AND ".join(time_conditions) if time_conditions else ""
            store_sql, store_params = _store_clause(store)

            logger.info("Recall - Time filtering conditions: %s, params: %s", _sanitize_log_value(time_where), _sanitize_log_value(params))

            # Determine search strategy
            if query and query.strip():
                # Combined semantic search with time filtering
                # DEBUG: the query is the user's search text
                logger.debug("Recall - Using semantic search with query: '%s'", _sanitize_log_value(query))

                try:
                    # Generate query embedding
                    query_embedding = await self._generate_embedding(query)

                    # Search Vectorize with semantic query. recall() takes no
                    # tags, so search-hidden types are skipped (#2117), and
                    # Vectorize cannot filter on time; ask for the whole page
                    # so neither can use up the slots.
                    search_payload = {
                        "vector": query_embedding,
                        "topK": _VECTORIZE_MAX_TOPK,
                        "returnMetadata": "none",
                        "returnValues": False
                    }

                    # Add time filtering to vectorize metadata if specified
                    if time_conditions:
                        # Note: Vectorize metadata filtering capabilities may be limited
                        # We'll filter after retrieval for now
                        logger.info("Recall - Time filtering will be applied post-retrieval from Vectorize")

                    response = await self._retry_request("POST", f"{self.vectorize_url}/query", json=search_payload)
                    result = response.json()

                    if not result.get("success"):
                        raise ValueError(f"Vectorize query failed: {result}")

                    matches = result.get("result", {}).get("matches", [])

                    # One D1 read for the whole page, so the rows that are
                    # skipped (hidden type, outside the window) cost nothing
                    # more; only the n_results kept load their tags.
                    try:
                        rows_by_vector_id = await self._load_rows_by_vector_id(
                            [match.get("id") for match in matches],
                            store=store,
                            hide_search_hidden=True,
                        )
                    except Exception as e:
                        # The page was found; only reading it failed. Falling
                        # through to the time-only search below would answer a
                        # semantic query with the newest rows, so fail as a
                        # failed load of every match did before: no results.
                        logger.error(
                            "Recall - Loading the matched memories from D1 failed: %s",
                            _sanitize_log_value(e),
                        )
                        return []
                    results = []
                    candidates_not_loaded = 0
                    dropped_as_hidden_type = 0
                    dropped_outside_time_window = 0
                    for match in matches:
                        if len(results) >= n_results:
                            break
                        row = rows_by_vector_id.get(match.get("id"))
                        if row is None:
                            candidates_not_loaded += 1
                            continue
                        if row["search_hidden"]:
                            dropped_as_hidden_type += 1
                            continue
                        created_at = row.get("created_at")
                        if created_at and (
                            (start_timestamp is not None and created_at < start_timestamp)
                            or (end_timestamp is not None and created_at > end_timestamp)
                        ):
                            dropped_outside_time_window += 1
                            continue
                        memory = await self._load_memory_from_row(row)
                        if not memory:
                            candidates_not_loaded += 1
                            continue
                        results.append(MemoryQueryResult(
                            memory=memory,
                            relevance_score=match.get("score", 0.0)
                        ))

                    retrieval_info = _recall_ceiling_info(
                        n_results=n_results,
                        candidates_wanted=n_results,
                        candidates_requested=_VECTORIZE_MAX_TOPK,
                        candidates_returned=len(matches),
                        candidates_not_loaded=candidates_not_loaded,
                        dropped_by_tag_filter=0,
                        truncated_to_n_results=0,
                        results_returned=len(results),
                        dropped_as_hidden_type=dropped_as_hidden_type,
                    )
                    retrieval_info["dropped_outside_time_window"] = dropped_outside_time_window
                    for query_result in results:
                        query_result.debug_info["retrieval"] = dict(retrieval_info)
                    if retrieval_info["recall_may_be_incomplete"]:
                        _warn_recall_may_be_incomplete(retrieval_info)

                    logger.info("Recall - Retrieved %s memories with semantic search and time filtering", len(results))
                    return results

                except Exception as e:
                    logger.error("Recall - Semantic search failed, falling back to time-based search: %s", _sanitize_log_value(e))
                    # Fall through to time-based search

            # Time-based search only (or fallback)
            logger.info("Recall - Using time-based search only")

            # Build D1 query for time-based retrieval. The newest rows are
            # often run logs; leave search-hidden types out before the LIMIT (#2117).
            visible_predicate, visible_params = _search_visible_predicate("memory_type")
            if time_where:
                sql = f"SELECT * FROM memories WHERE deleted_at IS NULL AND {time_where}{store_sql} AND {visible_predicate} ORDER BY created_at DESC LIMIT ?"
                params.extend(store_params)
                params.extend(visible_params)
                params.append(n_results)
            else:
                # No time filters, get most recent
                sql = f"SELECT * FROM memories WHERE deleted_at IS NULL{store_sql} AND {visible_predicate} ORDER BY created_at DESC LIMIT ?"
                params = [*store_params, *visible_params, n_results]

            payload = {"sql": sql, "params": params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                raise ValueError(f"D1 query failed: {result}")

            # Convert D1 results to MemoryQueryResult objects
            results = []
            if result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        # For time-based search without semantic query, use timestamp as relevance
                        relevance_score = memory.created_at or 0.0
                        query_result = MemoryQueryResult(
                            memory=memory,
                            relevance_score=relevance_score
                        )
                        results.append(query_result)

            logger.info("Recall - Retrieved %s memories with time-based search", len(results))
            return results

        except Exception as e:
            logger.error("Recall failed: %s", _sanitize_log_value(e))
            return []

    def listing_tag_key(self, tag: str) -> str:
        """Use the same ASCII case handling as the D1 equality filter."""
        return tag.translate(_ASCII_LOWER_TABLE)

    async def get_all_memories(
        self,
        limit: int = None,
        offset: int = 0,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        include_embeddings: bool = False,
        store: str = "default",
        agent_id: Optional[str] = None,
        exclude_pending: bool = False,
        include_superseded: bool = True,  # interface parity (#1803); not filtered here
    ) -> List[Memory]:
        """
        Get all memories in storage ordered by creation time (newest first).

        Args:
            limit: Maximum number of memories to return (None for all)
            offset: Number of memories to skip (for pagination)
            memory_type: Optional filter by memory type
            tags: Optional filter by tags (matches ANY of the provided tags)

        Returns:
            List of Memory objects ordered by created_at DESC, optionally filtered by type and tags
        """
        if agent_id is not None:
            raise NotImplementedError(
                "agent_id filtering is not implemented for the Cloudflare backend "
                "(sqlite-vec only in this phase). See PR #1297."
            )
        try:
            # Build SQL query with optional memory_type and tags filters
            sql = "SELECT m.* FROM memories m"
            joins = ""
            where_conditions = []
            params: List[Any] = []

            # Always filter out soft-deleted records
            where_conditions.append("m.deleted_at IS NULL")

            # None and "all" stay unscoped, as in _store_clause (#1915).
            if store is not None and store != "all":
                where_conditions.append("m.store = ?")
                params.append(store)

            if memory_type is not None:
                where_conditions.append("m.memory_type = ?")
                params.append(memory_type)

            if stale_days is not None and stale_days > 0:
                where_conditions.append(
                    "COALESCE(CAST(json_extract(m.metadata_json, "
                    "'$.last_accessed_at') AS REAL), m.created_at) < ?"
                )
                params.append(time.time() - stale_days * 86400)

            tag_count = 0
            if tags:
                normalized_tags = _normalize_tags_ascii_lower(tags)
                tag_count = len(normalized_tags)
                placeholders = ",".join(["?"] * tag_count)
                joins += " " + """
                    INNER JOIN memory_tags mt ON m.id = mt.memory_id
                    INNER JOIN tags t ON mt.tag_id = t.id
                """.strip().replace("\n", " ")
                where_conditions.append(f"LOWER(t.name) IN ({placeholders})")
                params.extend(normalized_tags)

            if joins:
                sql += joins

            if where_conditions:
                sql += " WHERE " + " AND ".join(where_conditions)

            query_params = params.copy()

            if tags:
                if tag_match == "all":
                    sql += " GROUP BY m.id HAVING COUNT(DISTINCT LOWER(t.name)) = ?"
                    query_params.append(tag_count)
                else:
                    sql += " GROUP BY m.id"

            sql += " ORDER BY m.created_at DESC, m.id DESC"

            if limit is not None:
                sql += " LIMIT ?"
                query_params.append(limit)

            if offset > 0:
                sql += " OFFSET ?"
                query_params.append(offset)

            payload = {"sql": sql, "params": query_params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                raise ValueError(f"D1 query failed: {result}")

            memories = []
            if result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        memories.append(memory)

            logger.debug("Retrieved %s memories from D1", len(memories))
            return memories

        except Exception as e:
            logger.error("Error getting all memories: %s", _sanitize_log_value(str(e)))
            return []

    async def get_stores(self) -> List[str]:
        """Name of every store with at least one live memory, in name order.

        Mirrors the sqlite-vec version. Unlike the read paths above it lets a D1
        failure propagate: an empty list here would make the exporter skip every
        store without a warning.
        """
        payload = {
            "sql": (
                "SELECT DISTINCT COALESCE(store, 'default') AS store FROM memories "
                "WHERE deleted_at IS NULL ORDER BY 1"
            ),
            "params": [],
        }
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()

        if not result.get("success"):
            raise ValueError(f"D1 query failed: {result}")

        rows = (result.get("result") or [{}])[0].get("results") or []
        return [row["store"] for row in rows]

    def _row_to_memory(self, row: Dict[str, Any]) -> Memory:
        """Convert D1 row to Memory object without loading tags (for bulk operations)."""
        # Load content from R2 if needed
        content = row["content"]
        if row.get("r2_key") and content.startswith("[R2 Content:"):
            # For bulk operations, we don't load R2 content to avoid additional requests
            # Just keep the placeholder
            pass

        # Parse and decompress metadata
        metadata = {}
        if row.get("metadata_json"):
            metadata = json.loads(row["metadata_json"])
            # Decompress CSV-encoded quality metadata if present
            from ..quality.metadata_codec import decompress_metadata_from_sync
            metadata = decompress_metadata_from_sync(metadata)

        return Memory(
            content=content,
            content_hash=row["content_hash"],
            tags=[],  # Skip tag loading for bulk operations
            memory_type=row.get("memory_type"),
            metadata=metadata,
            created_at=row.get("created_at"),
            created_at_iso=row.get("created_at_iso"),
            updated_at=row.get("updated_at"),
            updated_at_iso=row.get("updated_at_iso")
        )

    async def get_all_memories_bulk(
        self,
        include_tags: bool = False
    ) -> List[Memory]:
        """
        Efficiently load all memories from D1.

        If include_tags=False, skips N+1 tag queries for better performance.
        Useful for maintenance scripts that don't need tag information.

        Args:
            include_tags: Whether to load tags for each memory (slower but complete)

        Returns:
            List of Memory objects ordered by created_at DESC
        """
        query = "SELECT * FROM memories WHERE deleted_at IS NULL ORDER BY created_at DESC"
        payload = {"sql": query}
        response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
        result = response.json()

        if not result.get("success"):
            raise ValueError(f"D1 query failed: {result}")

        memories = []
        if result.get("result", [{}])[0].get("results"):
            for row in result["result"][0]["results"]:
                if include_tags:
                    memory = await self._load_memory_from_row(row)
                else:
                    memory = self._row_to_memory(row)
                if memory:
                    memories.append(memory)

        logger.debug("Bulk loaded %s memories from D1", len(memories))
        return memories

    async def get_all_memories_cursor(self, limit: int = None, cursor: float = None, memory_type: Optional[str] = None, tags: Optional[List[str]] = None) -> List[Memory]:
        """
        Get all memories using cursor-based pagination to avoid D1 OFFSET limitations.

        This method uses timestamp-based cursors instead of OFFSET, which is more efficient
        and avoids Cloudflare D1's OFFSET limitations that cause 400 Bad Request errors.

        Args:
            limit: Maximum number of memories to return (None for all)
            cursor: Timestamp cursor for pagination (created_at value from last result)
            memory_type: Optional filter by memory type
            tags: Optional filter by tags (matches ANY of the provided tags)

        Returns:
            List of Memory objects ordered by created_at DESC, starting after cursor
        """
        try:
            # Build SQL query with cursor-based pagination
            sql = "SELECT * FROM memories"
            params = []
            where_conditions = []

            # Always filter out soft-deleted records
            where_conditions.append("deleted_at IS NULL")

            # Add cursor condition (timestamp-based pagination)
            if cursor is not None:
                where_conditions.append("created_at < ?")
                params.append(cursor)

            # Add memory_type filter if specified
            if memory_type is not None:
                where_conditions.append("memory_type = ?")
                params.append(memory_type)

            # Add tags filter with GLOB for case-sensitive exact tag matching
            # Pattern: (',' || tags || ',') GLOB '*,tag,*' matches exact tag in comma-separated list
            if tags and len(tags) > 0:
                stripped_tags = [tag.strip() for tag in tags]
                tag_conditions = " OR ".join(["(',' || REPLACE(tags, ' ', '') || ',') GLOB ?" for _ in stripped_tags])
                where_conditions.append(f"({tag_conditions})")
                params.extend([f"*,{tag},*" for tag in stripped_tags])

            # Apply WHERE clause if we have any conditions
            if where_conditions:
                sql += " WHERE " + " AND ".join(where_conditions)

            sql += " ORDER BY created_at DESC"

            if limit is not None:
                sql += " LIMIT ?"
                params.append(limit)

            payload = {"sql": sql, "params": params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                raise ValueError(f"D1 query failed: {result}")

            memories = []
            if result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        memories.append(memory)

            logger.debug("Retrieved %s memories from D1 with cursor-based pagination", len(memories))
            return memories

        except Exception as e:
            logger.error("Error getting memories with cursor: %s", _sanitize_log_value(str(e)))
            return []

    async def get_memories_updated_since(self, timestamp: float, limit: int = 100) -> List[Memory]:
        """
        Get memories updated since a specific timestamp (v8.25.0+).

        Used by hybrid backend drift detection to find memories with metadata
        changes that need to be synchronized.

        Args:
            timestamp: Unix timestamp (seconds since epoch)
            limit: Maximum number of memories to return (default: 100)

        Returns:
            List of Memory objects updated after the timestamp, ordered by updated_at DESC
        """
        try:
            # Use numeric updated_at column for efficient D1 query (fixes #264)
            # Numeric comparison is 10-100x faster than ISO string comparison
            # and leverages the indexed updated_at column
            query = """
            SELECT *
            FROM memories
            WHERE updated_at > ?
              AND deleted_at IS NULL
            ORDER BY updated_at DESC
            LIMIT ?
            """

            payload = {"sql": query, "params": [timestamp, limit]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                logger.warning("Failed to get updated memories: %s", _sanitize_log_value(result.get('error')))
                return []

            memories = []
            if result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        memories.append(memory)

            logger.debug("Retrieved %s memories updated since timestamp %s", len(memories), timestamp)
            return memories

        except Exception as e:
            logger.error("Error getting updated memories: %s", _sanitize_log_value(e))
            return []

    async def get_memories_by_time_range(
        self,
        start_time: float,
        end_time: float,
        include_embeddings: bool = False,
        store: Optional[str] = None,
        exclude_pending: bool = False,  # interface parity with get_all_memories; D1 has no pending rows
    ) -> List[Memory]:
        """
        Get memories within a specific time range (v8.31.0+).

        Pushes date-range filtering to D1 database layer for better performance.
        This optimization reduces network transfer and enables efficient queries
        on databases with >10,000 memories.

        Benefits:
        - Reduces network transfer (only relevant memories)
        - Leverages D1 indexes on created_at
        - Scales to databases with >10,000 memories
        - 10x performance improvement over application-layer filtering

        Args:
            start_time: Start timestamp (Unix seconds, inclusive)
            end_time: End timestamp (Unix seconds, inclusive)

        Returns:
            List of Memory objects within the time range, ordered by created_at DESC
        """
        try:
            # Build SQL query with BETWEEN clause for efficient filtering
            # Use SELECT m.* to get all columns (tags are loaded separately via _load_memory_tags)
            store_sql, store_params = _store_clause(store, column="m.store")
            sql = f"""
                SELECT m.*
                FROM memories m
                WHERE m.created_at BETWEEN ? AND ?
                  AND m.deleted_at IS NULL{store_sql}
                ORDER BY m.created_at DESC
            """

            payload = {"sql": sql, "params": [start_time, end_time, *store_params]}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                logger.error("D1 query failed: %s", _sanitize_log_value(result))
                return []

            memories = []
            if result.get("result", [{}])[0].get("results"):
                for row in result["result"][0]["results"]:
                    memory = await self._load_memory_from_row(row)
                    if memory:
                        memories.append(memory)

            logger.info("Retrieved %s memories in time range %s-%s", len(memories), start_time, end_time)
            return memories

        except Exception as e:
            logger.error("Error getting memories by time range: %s", _sanitize_log_value(str(e)))
            return []

    async def count_all_memories(self, memory_type: Optional[str] = None, tags: Optional[List[str]] = None, tag_match: str = "any", stale_days: Optional[int] = None, store: str = "default", agent_id: Optional[str] = None, include_superseded: bool = True) -> int:
        """
        Get total count of memories in storage.

        Args:
            memory_type: Optional filter by memory type
            tags: Optional filter by tags (tag_match controls AND/OR logic)
            include_superseded: Interface parity (#1803); not filtered here

        Returns:
            Total number of memories, optionally filtered by type and/or tags
        """
        if agent_id is not None:
            raise NotImplementedError(
                "agent_id filtering is not implemented for the Cloudflare backend "
                "(sqlite-vec only in this phase). See PR #1297."
            )
        try:
            # Build query with filters
            base_sql = "SELECT m.id FROM memories m"
            joins = ""
            # Soft-deleted rows never count, as in get_all_memories().
            conditions = ['m.deleted_at IS NULL']
            params: List[Any] = []

            # None and "all" stay unscoped, as in _store_clause (#1915).
            if store is not None and store != "all":
                conditions.append('m.store = ?')
                params.append(store)

            if memory_type is not None:
                conditions.append('m.memory_type = ?')
                params.append(memory_type)

            tag_count = 0
            if tags:
                normalized_tags = _normalize_tags_ascii_lower(tags)
                tag_count = len(normalized_tags)
                placeholders = ','.join(['?'] * tag_count)
                joins += " " + """
                    INNER JOIN memory_tags mt ON m.id = mt.memory_id
                    INNER JOIN tags t ON mt.tag_id = t.id
                """.strip().replace("\n", " ")
                conditions.append(f'LOWER(t.name) IN ({placeholders})')
                params.extend(normalized_tags)

            sql = base_sql + joins
            if conditions:
                sql += ' WHERE ' + ' AND '.join(conditions)

            if tags:
                if tag_match == "all":
                    sql += ' GROUP BY m.id HAVING COUNT(DISTINCT LOWER(t.name)) = ?'
                else:
                    sql += ' GROUP BY m.id'

            count_sql = f'SELECT COUNT(*) as count FROM ({sql}) AS subquery'

            count_params = params.copy()
            if tags and tag_match == "all":
                count_params.append(tag_count)

            payload = {"sql": count_sql, "params": count_params}
            response = await self._retry_request("POST", f"{self.d1_url}/query", json=payload)
            result = response.json()

            if not result.get("success"):
                raise ValueError(f"D1 query failed: {result}")

            if result.get("result", [{}])[0].get("results"):
                count = result["result"][0]["results"][0].get("count", 0)
                return int(count)

            return 0

        except Exception as e:
            logger.error("Error counting memories: %s", _sanitize_log_value(str(e)))
            return 0

    async def close(self) -> None:
        """Close the storage backend and cleanup resources."""
        if self.client:
            await self.client.aclose()
            self.client = None

        # Clear embedding cache
        self._embedding_cache.clear()

        logger.info("Cloudflare storage backend closed")
