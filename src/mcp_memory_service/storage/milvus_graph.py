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
Milvus-backed graph storage for memory associations.

Provides the same public async interface as ``GraphStorage`` (storage/graph.py)
but stores edges in a dedicated Milvus scalar collection and uses
application-layer BFS instead of SQLite recursive CTEs.

Design notes:
  * The association collection uses a deterministic primary key derived
    from ``sha256(f"{source_hash}:{target_hash}")`` so that re-storing
    the same edge pair overwrites the previous record (upsert semantics).
    The SHA-256 hex digest is always 64 characters, avoiding VARCHAR
    max_length issues on Zilliz Cloud.
  * Symmetric relationships (related, contradicts) store two records
    (A:B and B:A); asymmetric relationships store only the forward edge.
  * Graph traversal (find_connected, shortest_path, get_subgraph) is
    implemented as application-layer BFS with per-level Milvus queries.
"""

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from pymilvus import MilvusClient, DataType
    PYMILVUS_AVAILABLE = True
except ImportError:
    PYMILVUS_AVAILABLE = False
    MilvusClient = None  # type: ignore
    DataType = None  # type: ignore

from .milvus_expr import escape_expr_value
from .shared import _safe_json_loads
from ..compat import _sanitize_log_value
from ..models.ontology import is_symmetric_relationship, validate_relationship

logger = logging.getLogger(__name__)


def _row_is_deleted(row: Dict[str, Any]) -> bool:
    """Whether a memory row carries the soft-delete tombstone (#1255).

    Milvus keeps ``deleted_at`` inside the ``metadata`` JSON string, the same
    place ``MilvusMemoryStorage._fetch_live_row`` reads it from. An unreadable
    metadata value is treated as live, matching that method.
    """
    raw = row.get("metadata")
    if not raw:
        return False
    if isinstance(raw, dict):
        return raw.get("deleted_at") is not None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(parsed, dict) and parsed.get("deleted_at") is not None


def _named_store_refused(storage, store: Optional[str], method: str) -> bool:
    """Whether a named-store read must be refused on the Milvus graph.

    A collection created before #2119 carries no ``store`` field and cannot
    confine, so a named store is refused rather than served globally — falling
    through would hand a store-scoped caller another store's entities. A
    collection that has the field is filtered instead, see
    ``MilvusGraphStorage._store_filter``.

    ``None`` and ``"all"`` are unscoped, as everywhere else. Warns once per
    instance rather than once per call.
    """
    if store in (None, "all"):
        return False
    if getattr(storage, "_has_store", None) is True:
        return False
    if not getattr(storage, "_store_scope_warned", False):
        try:
            storage._store_scope_warned = True
        except AttributeError:
            # A slotted or foreign storage cannot carry the flag; the warning
            # then repeats, which is louder than silence but still honest.
            pass
        logger.warning(
            "Milvus graph storage cannot confine %s to store %s yet (#2119); "
            "returning no results for a named store",
            _sanitize_log_value(method),
            _sanitize_log_value(store),
        )
    return True

# Milvus per-call result limit ceiling.
_MILVUS_MAX_LIMIT = 16384

# Hashes per delete_edges_for_memories() filter; each hash appears in it twice.
_DELETE_EDGES_CHUNK = 200

# Dimension for the dummy vector field required by Zilliz Cloud / remote Milvus.
# Zilliz Cloud rejects collections without at least one vector field.
_DUMMY_VEC_DIM = 2
_DUMMY_VEC_VALUE = [0.0, 0.0]


def _edge_id(source_hash: str, target_hash: str) -> str:
    """Derive a fixed-length (64-char) deterministic edge ID via SHA-256.

    Using ``sha256(f"{source}:{target}")`` instead of raw concatenation
    avoids the VARCHAR max_length issue on Zilliz Cloud where real 64-char
    SHA-256 content hashes would produce 129-char IDs (64 + ':' + 64).
    """
    return hashlib.sha256(f"{source_hash}:{target_hash}".encode()).hexdigest()


# Relationship type used for memory -> entity edges. Deliberately not part of
# the ontology in models/ontology.py: entity links are an internal index, not a
# semantic relationship between two memories, so store_entity_link() writes
# them directly rather than going through store_association()'s validation.
# This mirrors GraphStorage, which writes has_entity rows with raw SQL.
_ENTITY_REL_TYPE = "has_entity"

# Prefix marking a target_hash as an entity key rather than a content hash.
_ENTITY_KEY_PREFIX = "ent:"


def _entity_key(entity_name: str) -> str:
    """Derive a fixed-length target_hash for an entity name.

    ``target_hash`` is VARCHAR(64), but entity names are free text and
    routinely exceed that. GraphStorage can store the raw name because SQLite
    has no column width; here the name is hashed into a 60-char key and the
    surface form is preserved in the edge's ``metadata`` JSON (65535 chars),
    which is what list_entities/get_entities_for_memory read back.

    The ``ent:`` prefix keeps entity keys in a disjoint namespace from real
    64-char content hashes, so an entity edge can never collide with a
    memory-to-memory edge on the derived primary key.
    """
    digest = hashlib.sha256((entity_name or "").strip().lower().encode()).hexdigest()
    return f"{_ENTITY_KEY_PREFIX}{digest[:56]}"


class MilvusGraphStorage:
    """Graph storage backed by a Milvus scalar collection for edges.

    Implements the same duck-typed interface as ``GraphStorage`` so that
    ``GraphService`` can accept either implementation without type-checking.
    """

    def __init__(
        self,
        uri: str = "./milvus.db",
        token: Optional[str] = None,
        collection_name: str = "mcp_memory",
    ) -> None:
        if not PYMILVUS_AVAILABLE:
            raise ImportError(
                "pymilvus is required for MilvusGraphStorage. "
                "Install with: pip install 'mcp-memory-service[milvus]'"
            )

        self.uri = uri
        self.token = token
        # The memory collection this graph belongs to. Edges are confined to a
        # store through it (#2119), the way GraphStorage joins ``memories``.
        self._memory_collection = collection_name
        self.collection_name = f"{collection_name}_graph"
        self.client: Optional[MilvusClient] = None
        self._lock = asyncio.Lock()
        # Whether the association collection carries the ``store`` field: True,
        # False once confirmed absent, None while detection has not succeeded.
        # Only a confirmed False may skip the field. None refuses writes and
        # named-store reads, because a collection that does carry it would
        # otherwise default every row to "default" and expose named-store links
        # there (Greptile on #2119).
        self._has_store: Optional[bool] = None
        # Cached field names of the paired memory collection, and the lock-free
        # guard that makes the probe run once.
        self._memory_fields: Optional[Set[str]] = None

        logger.info(
            "Initialized MilvusGraphStorage (uri=%s, collection=%s)",
            self.uri, self.collection_name,
        )

    # -- Initialization ------------------------------------------------------

    async def initialize(self, create_if_missing: bool = True) -> None:
        """Connect, optionally leaving an absent collection untouched for previews.

        A preview still reads the schema of a collection that exists, so its
        store-field state is the one a real run would act on (#2123).
        """
        await asyncio.to_thread(self._connect_client)
        if create_if_missing:
            await asyncio.to_thread(self._ensure_collection)
        else:
            await asyncio.to_thread(self._detect_existing_store_field)

    def _detect_existing_store_field(self) -> None:
        """Read the store-field state without creating a missing collection."""
        assert self.client is not None
        if self.client.has_collection(collection_name=self.collection_name):
            self._detect_store_field()

    def _connect_client(self) -> None:
        kwargs: Dict[str, Any] = {"uri": self.uri}
        if self.token:
            kwargs["token"] = self.token
        self.client = MilvusClient(**kwargs)

    def _ensure_collection(self) -> None:
        """Create the association collection if it does not already exist."""
        assert self.client is not None

        if self.client.has_collection(collection_name=self.collection_name):
            self._detect_store_field()
            logger.info(
                "Reusing existing association collection '%s'",
                self.collection_name,
            )
            return

        schema = self.client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=64,
        )
        schema.add_field(
            field_name="source_hash",
            datatype=DataType.VARCHAR,
            max_length=64,
        )
        schema.add_field(
            field_name="target_hash",
            datatype=DataType.VARCHAR,
            max_length=64,
        )
        schema.add_field(
            field_name="similarity",
            datatype=DataType.FLOAT,
        )
        schema.add_field(
            field_name="connection_types",
            datatype=DataType.VARCHAR,
            max_length=65535,
        )
        schema.add_field(
            field_name="metadata",
            datatype=DataType.VARCHAR,
            max_length=65535,
        )
        schema.add_field(
            field_name="relationship_type",
            datatype=DataType.VARCHAR,
            max_length=32,
        )
        schema.add_field(
            field_name="created_at",
            datatype=DataType.DOUBLE,
        )
        # The store an edge belongs to (#2119). Unlike SQLite, this collection is
        # separate from the memories, so the store has to travel with the edge. A
        # row written without the key lands in "default", like an unnamed store
        # on the other backends.
        schema.add_field(
            field_name="store",
            datatype=DataType.VARCHAR,
            max_length=64,
            default_value="default",
        )
        # Zilliz Cloud / remote Milvus requires at least one vector field.
        # We add a 1-dim dummy vector that is never searched — only the
        # scalar indexes on source_hash / target_hash are used for queries.
        schema.add_field(
            field_name="_dummy_vec",
            datatype=DataType.FLOAT_VECTOR,
            dim=_DUMMY_VEC_DIM,
        )

        index_params = self.client.prepare_index_params()
        # INVERTED is the scalar index supported by Milvus Lite 3.x; Trie was
        # removed there and rejects collection creation outright.
        index_params.add_index(field_name="source_hash", index_type="INVERTED")
        index_params.add_index(field_name="target_hash", index_type="INVERTED")
        index_params.add_index(field_name="store", index_type="INVERTED")
        index_params.add_index(
            field_name="_dummy_vec",
            index_type="AUTOINDEX",
            metric_type="L2",
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        self._has_store = True
        logger.info(
            "Created association collection '%s' with scalar indexes",
            self.collection_name,
        )

    # -- Helper --------------------------------------------------------------

    def _detect_store_field(self) -> None:
        """Record whether the existing collection carries the ``store`` field.

        Collections created before #2119 have none. There is no in-place
        migration on Milvus Lite (``add_collection_field`` answers
        ``UNIMPLEMENTED``, the same finding as #1962 on the memory collection),
        so a named-store read fails closed until the collection is recreated.
        """
        assert self.client is not None
        try:
            described = self.client.describe_collection(
                collection_name=self.collection_name
            )
            fields = {field.get("name") for field in described.get("fields", [])}
        except Exception as exc:  # noqa: BLE001
            # Unknown, not "no field": a collection that does carry ``store``
            # must not be treated as legacy, or its writers would omit the key
            # and land every named-store edge in the default partition.
            self._has_store = None
            logger.error(
                "Could not describe association collection '%s': %s; "
                "store-scoped graph writes and reads are refused until the "
                "schema can be read",
                self.collection_name,
                _sanitize_log_value(exc),
            )
            return

        self._has_store = "store" in fields
        if not self._has_store:
            logger.warning(
                "Association collection '%s' has no 'store' field (#2119); "
                "named-store graph reads are refused until it is recreated",
                self.collection_name,
            )

    def _store_filter(self, store: Optional[str]) -> Optional[str]:
        """Milvus expression confining edges to ``store``, or None when unscoped."""
        if store in (None, "all"):
            return None
        return f'store == "{escape_expr_value(store)}"'

    def _scope_filter(
        self, base: Optional[str], store: Optional[str]
    ) -> Optional[str]:
        """Combine a base expression with the store filter."""
        store_filter = self._store_filter(store)
        if not store_filter:
            return base
        return f"{base} and {store_filter}" if base else store_filter

    async def _memory_fields_cached(self) -> Optional[Set[str]]:
        """Field names of the paired memory collection, or None if unreadable.

        Probed once. The schema decides how the store and the tombstone are
        read, so a failed probe must not be mistaken for "no store field" — the
        old retry-on-exception path returned ``"default"`` for a memory that
        merely timed out on its first call (Greptile on #2119).
        """
        if self._memory_fields is not None:
            return self._memory_fields
        if not self._memory_collection:
            return None
        try:
            described = await self._call_client(
                "describe_collection", collection_name=self._memory_collection
            )
            self._memory_fields = {
                field.get("name") for field in described.get("fields", [])
            }
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Could not describe memory collection '%s': %s",
                _sanitize_log_value(self._memory_collection),
                _sanitize_log_value(exc),
            )
            return None
        return self._memory_fields

    async def _memory_store(self, memory_hash: str) -> Optional[str]:
        """Store of ``memory_hash`` in the paired memory collection, or None.

        Edges are confirmed through the memory that owns them, the same rule
        ``GraphStorage`` applies by joining ``memories`` (#2118).

        A memory the collection does not hold has no store to belong to, so it
        reports ``"default"`` — the same partition a row written without the key
        lands in. ``None`` means the lookup could not answer (unreadable schema,
        failed call, or a soft-deleted memory), and the callers refuse the write
        rather than stamping a real memory's edge into another partition.
        """
        fields = await self._memory_fields_cached()
        if fields is None:
            return None

        wants = [name for name in ("store", "metadata") if name in fields]
        kwargs: Dict[str, Any] = {"collection_name": self._memory_collection,
                                  "ids": [memory_hash]}
        if wants:
            kwargs["output_fields"] = wants
        try:
            rows = await self._call_client("get", **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to resolve the store of memory %s: %s",
                _sanitize_log_value(memory_hash),
                _sanitize_log_value(exc),
            )
            return None

        if not rows:
            return "default"
        if _row_is_deleted(rows[0]):
            return None
        return rows[0].get("store") or "default"

    async def _association_store(
        self, source_hash: str, target_hash: str
    ) -> Optional[str]:
        """Store an association may be written to, or None to refuse it.

        Both ends have to be memories of the same store: an edge bridging two
        partitions would be reachable from either one, which is the read-side
        rule #2121 enforces for SQLite. Only called when the collection carries
        the field, so a legacy collection keeps writing edges as before.
        """
        source_store = await self._memory_store(source_hash)
        target_store = await self._memory_store(target_hash)
        if source_store is None or target_store is None:
            logger.warning(
                "Refusing association %s -> %s: a memory is unknown, so the "
                "edge cannot be placed in a store (#2119)",
                _sanitize_log_value(source_hash),
                _sanitize_log_value(target_hash),
            )
            return None
        if source_store != target_store:
            logger.warning(
                "Refusing cross-store association %s (%s) -> %s (%s) (#2119)",
                _sanitize_log_value(source_hash),
                _sanitize_log_value(source_store),
                _sanitize_log_value(target_hash),
                _sanitize_log_value(target_store),
            )
            return None
        return source_store

    def _ensure_ready(self) -> bool:
        """Return True if the client is connected, False otherwise."""
        if self.client is None:
            logger.error("MilvusGraphStorage used before initialize()")
            return False
        return True

    async def _call_client(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        """Thread-safe Milvus client call."""
        async with self._lock:
            fn = getattr(self.client, method_name)
            return await asyncio.to_thread(fn, *args, **kwargs)

    def _drain_query_rows(
        self,
        filter_expr: str,
        output_fields: List[str],
    ) -> List[Dict[str, Any]]:
        """Drain every row matching ``filter_expr`` via QueryIterator."""
        assert self.client is not None
        fields = list(output_fields)
        if "id" not in fields:
            fields.append("id")
        iterator = self.client.query_iterator(
            collection_name=self.collection_name,
            filter=filter_expr,
            output_fields=fields,
            batch_size=1000,
        )
        rows: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                for row in batch:
                    row_id = row.get("id")
                    if row_id is not None:
                        if row_id in seen_ids:
                            continue
                        seen_ids.add(row_id)
                    rows.append(row)
        finally:
            try:
                iterator.close()
            except Exception:  # noqa: BLE001
                pass
        return rows

    async def _drain_edges(
        self,
        filter_expr: str,
        output_fields: List[str],
    ) -> List[Dict[str, Any]]:
        """Run a full graph scan while holding the Milvus client lock."""
        async with self._lock:
            if self.client is None:
                return []
            return await asyncio.to_thread(
                self._drain_query_rows, filter_expr, output_fields,
            )

    # -- CRUD ----------------------------------------------------------------

    async def store_association(
        self,
        source_hash: str,
        target_hash: str,
        similarity: float,
        connection_types: List[str],
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
        relationship_type: str = "related",
    ) -> bool:
        """Store a memory association edge (or bidirectional pair for symmetric types)."""
        if not self._ensure_ready():
            return False

        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return False

        if source_hash == target_hash:
            logger.warning("Cannot create self-loop: %s", source_hash)
            return False

        if not (0.0 <= similarity <= 1.0):
            logger.error(
                "Invalid similarity score %s, must be in range [0.0, 1.0]",
                similarity,
            )
            return False

        if not validate_relationship(relationship_type):
            logger.error("Invalid relationship type: %s", _sanitize_log_value(relationship_type))
            return False

        try:
            store: Optional[str] = None
            if self._has_store is None:
                logger.error(
                    "Refusing association: the association collection's store "
                    "field state is unknown (#2119)"
                )
                return False
            if self._has_store:
                store = await self._association_store(source_hash, target_hash)
                if store is None:
                    return False

            if created_at is None:
                created_at = datetime.now(timezone.utc).timestamp()
            ct_json = json.dumps(connection_types)
            meta_json = json.dumps(metadata or {})

            rows = [
                {
                    "id": _edge_id(source_hash, target_hash),
                    "source_hash": source_hash,
                    "target_hash": target_hash,
                    "similarity": float(similarity),
                    "connection_types": ct_json,
                    "metadata": meta_json,
                    "relationship_type": relationship_type,
                    "created_at": float(created_at),
                    "_dummy_vec": _DUMMY_VEC_VALUE,
                }
            ]
            if store is not None:
                rows[0]["store"] = store

            if is_symmetric_relationship(relationship_type):
                rows.append(
                    {
                        "id": _edge_id(target_hash, source_hash),
                        "source_hash": target_hash,
                        "target_hash": source_hash,
                        "similarity": float(similarity),
                        "connection_types": ct_json,
                        "metadata": meta_json,
                        "relationship_type": relationship_type,
                        "created_at": float(created_at),
                        "_dummy_vec": _DUMMY_VEC_VALUE,
                    }
                )
                if store is not None:
                    rows[1]["store"] = store
                logger.debug(
                    "Storing bidirectional association: %s ↔ %s (type: %s)",
                    source_hash, target_hash, relationship_type,
                )
            else:
                logger.debug(
                    "Storing directed association: %s → %s (type: %s)",
                    source_hash, target_hash, relationship_type,
                )

            await self._call_client(
                "upsert",
                collection_name=self.collection_name,
                data=rows,
            )
            return True

        except Exception as exc:
            logger.error("Failed to store association: %s", _sanitize_log_value(exc))
            return False

    def _row_fields(self) -> List[str]:
        """Every stored edge field except the dummy vector."""
        if self._has_store is None:
            raise RuntimeError(
                "the association collection's store field state is unknown (#2119)"
            )
        fields = [
            "id", "source_hash", "target_hash", "similarity", "connection_types",
            "metadata", "relationship_type", "created_at",
        ]
        return [*fields, "store"] if self._has_store else fields

    async def edges_between(
        self, hash_a: str, others: List[str], fields: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """The edges between ``hash_a`` and ``others``, both ways.

        Complete rows, as relabel_edges() needs them, unless ``fields`` names some.
        Reads by id with Strong consistency. By default a server may answer from
        a state before the latest write, and a QueryIterator ignores the level.
        Raises on failure.
        """
        ids = [
            edge_id for other in others
            for edge_id in (_edge_id(hash_a, other), _edge_id(other, hash_a))
        ]
        fields = fields or self._row_fields()
        rows: List[Dict[str, Any]] = []
        for start in range(0, len(ids), 1000):
            rows.extend(await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=ids[start:start + 1000],
                output_fields=fields,
                consistency_level="Strong",
            ) or [])
        return rows

    async def relabel_edges(
        self,
        rows: List[Dict[str, Any]],
        relationship_type: str,
        extra_metadata: Dict[str, Any],
    ) -> None:
        """Change the type of edges_between() rows and add ``extra_metadata``.

        Every other field keeps its value.
        store_association() writes both directions of a symmetric type, so it
        would replace a different edge that runs the other way. Raises on failure.
        """
        updated = [
            {
                **{field: row[field] for field in self._row_fields()},
                "metadata": json.dumps({
                    **_safe_json_loads(row["metadata"] or "", "relabel_edges"),
                    **extra_metadata,
                }),
                "relationship_type": relationship_type,
                "_dummy_vec": _DUMMY_VEC_VALUE,
            }
            for row in rows
        ]
        await self._call_client(
            "upsert", collection_name=self.collection_name, data=updated
        )

    # -- BFS traversal -------------------------------------------------------

    async def _query_edges(
        self,
        field: str,
        hashes: Set[str],
        relationship_types: Optional[List[str]] = None,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query edges where ``field`` IN ``hashes``, with optional relationship filter."""
        if not hashes:
            return []

        escaped = [escape_expr_value(h) for h in hashes]
        in_clause = ", ".join(f'"{h}"' for h in escaped)
        expr = f'{field} in [{in_clause}]'
        if relationship_types is not None:
            if len(relationship_types) == 1:
                safe_rt = escape_expr_value(relationship_types[0])
                expr += f' and relationship_type == "{safe_rt}"'
            else:
                safe_rts = ", ".join(
                    f'"{escape_expr_value(rt)}"'
                    for rt in relationship_types
                )
                expr += f' and relationship_type in [{safe_rts}]'
        expr = self._scope_filter(expr, store) or expr

        try:
            return await self._drain_edges(
                expr,
                [
                    "source_hash", "target_hash", "similarity",
                    "connection_types", "metadata", "relationship_type",
                    "created_at",
                ],
            )
        except Exception as exc:
            logger.error("Edge query failed (%s IN ...): %s", field, _sanitize_log_value(exc))
            return []

    async def _query_edges_both(
        self,
        hashes: Set[str],
        relationship_types: Optional[List[str]] = None,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query edges where source OR target IN ``hashes`` (single round-trip)."""
        if not hashes:
            return []

        escaped = [escape_expr_value(h) for h in hashes]
        in_clause = ", ".join(f'"{h}"' for h in escaped)
        expr = (
            f'(source_hash in [{in_clause}]) or '
            f'(target_hash in [{in_clause}])'
        )
        if relationship_types is not None:
            if len(relationship_types) == 1:
                safe_rt = escape_expr_value(relationship_types[0])
                rt_filter = f'relationship_type == "{safe_rt}"'
            else:
                safe_rts = ", ".join(
                    f'"{escape_expr_value(rt)}"'
                    for rt in relationship_types
                )
                rt_filter = f'relationship_type in [{safe_rts}]'
            expr = f'({expr}) and {rt_filter}'
        scope = self._scope_filter(None, store)
        if scope:
            expr = f'({expr}) and {scope}'

        try:
            return await self._drain_edges(
                expr,
                [
                    "source_hash", "target_hash", "similarity",
                    "connection_types", "metadata", "relationship_type",
                    "created_at",
                ],
            )
        except Exception as exc:
            logger.error("Edge query (both directions) failed: %s", _sanitize_log_value(exc))
            return []

    @staticmethod
    def _edge_valid_at_as_of(row: Dict[str, Any], as_of: float) -> bool:
        """Issue #1724: point-in-time edge validity, mirroring the temporal
        predicate in GraphStorage.find_connected. An edge is traversable at
        as_of when its valid_from/valid_until window (stored in metadata by
        store_temporal_association) contains as_of; edges without temporal
        bounds always pass. Unparseable metadata fails open (pass)."""
        meta = row.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                return True
        if not isinstance(meta, dict):
            return True
        try:
            vf = meta.get("valid_from")
            vu = meta.get("valid_until")
            if vf is not None and float(vf) > as_of:
                return False
            if vu is not None and float(vu) < as_of:
                return False
        except (TypeError, ValueError):
            return True
        return True

    async def _bfs(
        self,
        start_hash: str,
        max_hops: int,
        direction: str = "both",
        relationship_types: Optional[List[str]] = None,
        stop_at: Optional[str] = None,
        as_of: Optional[float] = None,
        store: Optional[str] = None,
    ) -> Tuple[List[Tuple[str, int]], Optional[Dict[str, str]]]:
        """Application-layer BFS over the association collection.

        Returns:
            (reachable, parents) where reachable is a list of (hash, distance)
            and parents is a dict mapping each hash to its predecessor (used
            for path reconstruction when stop_at is set). If stop_at is None,
            parents is None.

        Issue #1724: as_of filters edges by their temporal window
        (valid_from/valid_until in metadata), mirroring GraphStorage.
        """
        visited: Set[str] = {start_hash}
        frontier: Set[str] = {start_hash}
        result: List[Tuple[str, int]] = []
        parents: Optional[Dict[str, str]] = {} if stop_at else None

        for depth in range(1, max_hops + 1):
            next_frontier: Set[str] = set()

            if direction == "both":
                # Single query for both directions — halves network round-trips
                rows = await self._query_edges_both(frontier, relationship_types, store=store)
                for row in rows:
                    # Issue #1724: skip edges outside the point-in-time window.
                    if as_of is not None and not self._edge_valid_at_as_of(row, as_of):
                        continue
                    source = row["source_hash"]
                    target = row["target_hash"]
                    # Determine which end is the new neighbor
                    if source in frontier and target not in visited:
                        visited.add(target)
                        next_frontier.add(target)
                        if parents is not None:
                            parents[target] = source
                    elif target in frontier and source not in visited:
                        visited.add(source)
                        next_frontier.add(source)
                        if parents is not None:
                            parents[source] = target
            else:
                if direction == "outgoing":
                    rows = await self._query_edges("source_hash", frontier, relationship_types, store=store)
                    for row in rows:
                        if as_of is not None and not self._edge_valid_at_as_of(row, as_of):
                            continue
                        target = row["target_hash"]
                        if target not in visited:
                            visited.add(target)
                            next_frontier.add(target)
                            if parents is not None:
                                parents[target] = row["source_hash"]

                elif direction == "incoming":
                    rows = await self._query_edges("target_hash", frontier, relationship_types, store=store)
                    for row in rows:
                        if as_of is not None and not self._edge_valid_at_as_of(row, as_of):
                            continue
                        source = row["source_hash"]
                        if source not in visited:
                            visited.add(source)
                            next_frontier.add(source)
                            if parents is not None:
                                parents[source] = row["target_hash"]

            for h in next_frontier:
                result.append((h, depth))

            if stop_at and stop_at in next_frontier:
                break  # early termination for shortest_path

            frontier = next_frontier
            if not frontier:
                break

        return result, parents

    async def find_connected(
        self,
        memory_hash: str,
        max_hops: int = 2,
        relationship_type: Optional[str] = None,
        direction: str = "both",
        as_of: Optional[float] = None,
        store: Optional[str] = None,
    ) -> List[Tuple[str, int]]:
        """Find all memories connected within N hops using BFS.

        Issue #1724: as_of is a point-in-time bound (Unix epoch). Edges whose
        metadata carries valid_from/valid_until are only traversed when the
        window contains as_of; untimed edges always pass. Mirrors
        GraphStorage.find_connected. ``store`` confines every hop (#1880).
        """
        if _named_store_refused(self, store, "find_connected"):
            return []

        if not self._ensure_ready():
            return []

        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return []

        if direction not in ("outgoing", "incoming", "both"):
            logger.error(
                "Invalid direction '%s', must be 'outgoing', 'incoming', or 'both'",
                direction,
            )
            return []

        try:
            rt_list = [relationship_type] if relationship_type else None
            result, _ = await self._bfs(
                memory_hash,
                max_hops,
                direction=direction,
                relationship_types=rt_list,
                as_of=as_of,
                store=store,
            )
            result.sort(key=lambda x: (x[1], x[0]))
            return result
        except Exception as exc:
            logger.error("Failed to find connected memories: %s", _sanitize_log_value(exc))
            return []

    async def shortest_path(
        self,
        hash1: str,
        hash2: str,
        max_depth: int = 5,
        relationship_types: Optional[List[str]] = None,
        store: Optional[str] = None,
    ) -> Optional[List[str]]:
        """Find shortest path between two memories using BFS, inside ``store`` if named."""
        if _named_store_refused(self, store, "shortest_path"):
            return None

        if not self._ensure_ready():
            return None

        if not hash1 or not hash2:
            logger.error("Invalid hash provided (empty string)")
            return None

        if hash1 == hash2:
            return [hash1]

        try:
            result, parents = await self._bfs(
                hash1,
                max_depth,
                direction="both",
                relationship_types=relationship_types,
                stop_at=hash2,
                store=store,
            )

            # Check if hash2 was reached
            reached = {h for h, _ in result}
            if hash2 not in reached or parents is None:
                logger.debug(
                    "No path found between %s and %s",
                    _sanitize_log_value(hash1), _sanitize_log_value(hash2),
                )
                return None

            # Reconstruct path from parents dict
            hops = [hash2]
            current = hash2
            while current != hash1:
                parent = parents.get(current)
                if parent is None:
                    logger.debug("Path reconstruction failed")
                    return None
                hops.append(parent)
                current = parent
            hops.reverse()

            logger.debug(
                "Found path of length %d: %s → %s", len(hops),
                _sanitize_log_value(hash1), _sanitize_log_value(hash2),
            )
            return hops

        except Exception as exc:
            logger.error("Failed to find shortest path: %s", _sanitize_log_value(exc))
            return None

    async def get_subgraph(
        self,
        memory_hash: str,
        radius: int = 2,
        relationship_type: Optional[str] = None,
        store: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extract subgraph centered on a memory, inside ``store`` if named."""
        if _named_store_refused(self, store, "get_subgraph"):
            return {"nodes": [], "edges": []}

        if not self._ensure_ready():
            return {"nodes": [], "edges": []}

        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return {"nodes": [], "edges": []}

        try:
            connected = await self.find_connected(
                memory_hash,
                max_hops=radius,
                relationship_type=relationship_type,
                store=store,
            )

            nodes: Set[str] = {memory_hash}
            nodes.update(h for h, _ in connected)

            # Fetch all edges between nodes in the subgraph
            rt_list = [relationship_type] if relationship_type else None
            rows = await self._query_edges(
                "source_hash", nodes, rt_list, store=store,
            )

            edges: List[Dict[str, Any]] = []
            seen_edges: Set[Tuple[str, str]] = set()

            for row in rows:
                source = row["source_hash"]
                target = row["target_hash"]

                # Only include edges where both endpoints are in the node set
                if target not in nodes:
                    continue

                # Canonical edge key for deduplication
                edge_key = tuple(sorted([source, target]))
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)

                # Parse JSON fields with fallback
                raw_ct = row.get("connection_types", "[]")
                try:
                    ct = json.loads(raw_ct) if raw_ct else []
                except (json.JSONDecodeError, TypeError):
                    ct = [raw_ct] if raw_ct else []

                raw_meta = row.get("metadata", "{}")
                try:
                    meta = json.loads(raw_meta) if raw_meta else {}
                except (json.JSONDecodeError, TypeError):
                    meta = {}

                edges.append({
                    "source": source,
                    "target": target,
                    "similarity": row.get("similarity", 0.0),
                    "connection_types": ct,
                    "metadata": meta,
                    "relationship_type": row.get("relationship_type", "related"),
                })

            subgraph = {"nodes": list(nodes), "edges": edges}
            logger.debug(
                "Extracted subgraph: %d nodes, %d edges",
                len(nodes), len(edges),
            )
            return subgraph

        except Exception as exc:
            logger.error("Failed to extract subgraph: %s", _sanitize_log_value(exc))
            return {"nodes": [], "edges": []}

    async def get_association(
        self,
        source_hash: str,
        target_hash: str,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a specific association between two memories."""
        if not self._ensure_ready():
            return None

        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return None

        try:
            # Query for either direction
            sh_esc = escape_expr_value(source_hash)
            th_esc = escape_expr_value(target_hash)
            expr = (
                f'(source_hash == "{sh_esc}" and target_hash == "{th_esc}") or '
                f'(source_hash == "{th_esc}" and target_hash == "{sh_esc}")'
            )
            results = await self._call_client(
                "query",
                collection_name=self.collection_name,
                filter=expr,
                output_fields=[
                    "source_hash", "target_hash", "similarity",
                    "connection_types", "relationship_type", "metadata", "created_at",
                ],
                limit=1,
            )
            if not results:
                logger.debug(
                    "No association found: %s ↔ %s", source_hash, target_hash,
                )
                return None

            row = results[0]
            raw_ct = row.get("connection_types", "[]")
            try:
                ct = json.loads(raw_ct) if raw_ct else []
            except (json.JSONDecodeError, TypeError):
                ct = [raw_ct] if raw_ct else []

            raw_meta = row.get("metadata", "{}")
            try:
                meta = json.loads(raw_meta) if raw_meta else {}
            except (json.JSONDecodeError, TypeError):
                meta = {}

            return {
                "source_hash": row["source_hash"],
                "target_hash": row["target_hash"],
                "similarity": row.get("similarity", 0.0),
                "connection_types": ct,
                "relationship_type": row.get("relationship_type", "related"),
                "metadata": meta,
                "created_at": row.get("created_at", 0.0),
            }

        except Exception as exc:
            logger.error("Failed to retrieve association: %s", _sanitize_log_value(exc))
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
        present. This query is exact (direction + type), so callers that must
        avoid rewriting an edge they already wrote use it.
        """
        if not self._ensure_ready() or not source_hash or not target_hash:
            return False

        try:
            sh_esc = escape_expr_value(source_hash)
            th_esc = escape_expr_value(target_hash)
            rt_esc = escape_expr_value(relationship_type)
            expr = (
                f'(source_hash == "{sh_esc}" and target_hash == "{th_esc}") '
                f'and relationship_type == "{rt_esc}"'
            )
            results = await self._call_client(
                "query",
                collection_name=self.collection_name,
                filter=expr,
                output_fields=["source_hash"],
                limit=1,
            )
            return bool(results)
        except Exception as exc:
            logger.error("Failed to check association: %s", _sanitize_log_value(exc))
            return False


    async def delete_association(
        self,
        source_hash: str,
        target_hash: str,
    ) -> bool:
        """Delete association between two memories (both directions for safety)."""
        if not self._ensure_ready():
            return False

        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return False

        try:
            # Delete both directions (matches GraphStorage behavior)
            ids_to_delete = [
                _edge_id(source_hash, target_hash),
                _edge_id(target_hash, source_hash),
            ]
            await self._call_client(
                "delete",
                collection_name=self.collection_name,
                ids=ids_to_delete,
            )
            logger.debug(
                "Deleted association: %s ↔ %s", source_hash, target_hash,
            )
            return True

        except Exception as exc:
            logger.error("Failed to delete association: %s", _sanitize_log_value(exc))
            return False

    async def delete_edges_for_memories(self, memory_hashes: List[str]) -> None:
        """Delete every edge from or to ``memory_hashes``. Errors propagate."""
        if not self._ensure_ready():
            return

        hashes = [h for h in memory_hashes if h]
        for start in range(0, len(hashes), _DELETE_EDGES_CHUNK):
            quoted = ", ".join(
                f'"{escape_expr_value(h)}"'
                for h in hashes[start:start + _DELETE_EDGES_CHUNK]
            )
            await self._call_client(
                "delete",
                collection_name=self.collection_name,
                filter=f"source_hash in [{quoted}] or target_hash in [{quoted}]",
            )

    async def get_edge_snapshot(self) -> List[Dict[str, str]]:
        """Read every edge identity and type without a per-query row cap."""
        if not self._ensure_ready():
            raise RuntimeError("Milvus graph storage is not initialized")
        if not await self._call_client(
            "has_collection", collection_name=self.collection_name
        ):
            return []
        return await self._drain_edges(
            "", ["source_hash", "target_hash", "relationship_type"]
        )

    async def delete_edges_by_relationship_types(
        self, relationship_types: List[str]
    ) -> int:
        """Delete only the requested edge types. RPC failures propagate."""
        if not relationship_types:
            return 0
        if not self._ensure_ready():
            raise RuntimeError("Milvus graph storage is not initialized")
        quoted = ", ".join(
            f'"{escape_expr_value(value)}"' for value in relationship_types
        )
        result = await self._call_client(
            "delete",
            collection_name=self.collection_name,
            filter=f"relationship_type in [{quoted}]",
        )
        # Milvus Lite / older servers return the deleted primary keys instead.
        if isinstance(result, list):
            return len(result)
        return int(result.get("delete_count", 0))

    async def get_association_count(self, memory_hash: str) -> int:
        """Get count of direct associations for a memory."""
        if not self._ensure_ready():
            return 0

        if not memory_hash:
            return 0

        try:
            h_esc = escape_expr_value(memory_hash)
            expr = f'source_hash == "{h_esc}"'
            results = await self._call_client(
                "query",
                collection_name=self.collection_name,
                filter=expr,
                output_fields=["id"],
                limit=_MILVUS_MAX_LIMIT,
            )
            return len(results) if results else 0

        except Exception as exc:
            logger.error("Failed to count associations: %s", _sanitize_log_value(exc))
            return 0

    async def get_relationship_types(self, memory_hash: str) -> Dict[str, int]:
        """Get count of each relationship type for a given memory."""
        if not self._ensure_ready():
            return {}

        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return {}

        try:
            h_esc = escape_expr_value(memory_hash)
            expr = f'source_hash == "{h_esc}"'
            results = await self._call_client(
                "query",
                collection_name=self.collection_name,
                filter=expr,
                output_fields=["relationship_type"],
                limit=_MILVUS_MAX_LIMIT,
            )
            if not results:
                return {}

            counts: Dict[str, int] = {}
            for row in results:
                rt = row.get("relationship_type", "related")
                counts[rt] = counts.get(rt, 0) + 1
            return counts

        except Exception as exc:
            logger.error("Failed to get relationship types: %s", _sanitize_log_value(exc))
            return {}

    # -- Entity links --------------------------------------------------------

    @staticmethod
    def _entity_name_from_row(row: Dict[str, Any]) -> str:
        """Read the entity surface form out of an edge's metadata JSON."""
        raw = row.get("metadata")
        if not raw:
            return ""
        try:
            meta = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return ""
        return meta.get("entity_name", "") if isinstance(meta, dict) else ""

    async def _query_entity_edges(
        self,
        extra_filter: Optional[str] = None,
        output_fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Query has_entity edges, optionally narrowed by ``extra_filter``."""
        expr = f'relationship_type == "{_ENTITY_REL_TYPE}"'
        if extra_filter:
            expr = f'{expr} and {extra_filter}'
        try:
            return await self._drain_edges(
                expr,
                output_fields or [
                    "source_hash", "target_hash", "metadata", "created_at",
                ],
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Entity edge query failed: %s", _sanitize_log_value(exc))
            return []

    async def store_entity_link(
        self, memory_hash: str, entity_name: str, entity_type: str
    ) -> bool:
        """Store a memory -> entity edge with relationship_type='has_entity'.

        Upserting on the derived primary key makes re-linking the same
        (memory, entity) pair idempotent, matching GraphStorage's
        ``INSERT OR IGNORE``.
        """
        if not self._ensure_ready():
            return False

        if not memory_hash or not entity_name:
            return False

        store: Optional[str] = None
        if self._has_store is None:
            logger.error(
                "Refusing entity link: the association collection's store field "
                "state is unknown (#2119)"
            )
            return False
        if self._has_store:
            store = await self._memory_store(memory_hash)
            if store is None:
                logger.warning(
                    "Refusing entity link for unknown memory %s: the edge "
                    "cannot be placed in a store (#2119)",
                    _sanitize_log_value(memory_hash),
                )
                return False

        try:
            target = _entity_key(entity_name)
            row = {
                "id": _edge_id(memory_hash, target),
                "source_hash": memory_hash,
                "target_hash": target,
                "similarity": 1.0,
                "connection_types": json.dumps(["entity"]),
                "metadata": json.dumps(
                    {"entity_type": entity_type, "entity_name": entity_name}
                ),
                "relationship_type": _ENTITY_REL_TYPE,
                "created_at": datetime.now(timezone.utc).timestamp(),
                "_dummy_vec": _DUMMY_VEC_VALUE,
            }
            if store is not None:
                row["store"] = store
            await self._call_client(
                "upsert",
                collection_name=self.collection_name,
                data=[row],
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to store entity link: %s", _sanitize_log_value(exc))
            return False

    async def list_entities(
        self, limit: int = 50, store: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List all known entities with link count and last activity.

        Milvus has no GROUP BY, so the has_entity edges are drained and
        aggregated in Python — the same shape GraphStorage returns via SQL.

        ``store`` counts only the links that store's memories made (#2119).
        """
        if _named_store_refused(self, store, "list_entities"):
            return []

        if not self._ensure_ready():
            return []

        rows = await self._query_entity_edges(
            extra_filter=self._scope_filter(None, store)
        )
        if not rows:
            return []

        grouped: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            key = row.get("target_hash", "")
            if not key:
                continue
            created = float(row.get("created_at") or 0.0)
            entry = grouped.get(key)
            if entry is None:
                grouped[key] = {
                    "entity_name": self._entity_name_from_row(row) or key,
                    "count": 1,
                    "last_activity": created,
                }
            else:
                entry["count"] += 1
                if created > entry["last_activity"]:
                    entry["last_activity"] = created

        ordered = sorted(
            grouped.values(), key=lambda e: e["count"], reverse=True,
        )
        return ordered[:limit]

    async def find_memories_by_entity(
        self, entity_name: str, limit: int = 20, store: Optional[str] = None
    ) -> List[str]:
        """Find memory hashes linked to a given entity name, newest first.

        ``store`` confines the lookup to links that store's memories made
        (#2119); ``None`` and ``"all"`` stay global.
        """
        if _named_store_refused(self, store, "find_memories_by_entity"):
            return []

        if not self._ensure_ready():
            return []

        if not entity_name:
            return []

        key = _entity_key(entity_name)
        rows = await self._query_entity_edges(
            extra_filter=self._scope_filter(f'target_hash == "{key}"', store),
            output_fields=["source_hash", "created_at"],
        )
        rows.sort(key=lambda r: float(r.get("created_at") or 0.0), reverse=True)
        return [r["source_hash"] for r in rows[:limit] if r.get("source_hash")]

    async def get_entities_for_memory(
        self, memory_hash: str, store: Optional[str] = None
    ) -> List[str]:
        """Get entity names linked to a memory hash.

        ``store`` confines the answer to links the memory's own store carries
        (#2119), so a hash from another partition reports no entities.
        """
        if _named_store_refused(self, store, "get_entities_for_memory"):
            return []

        if not self._ensure_ready():
            return []

        if not memory_hash:
            return []

        h_esc = escape_expr_value(memory_hash)
        rows = await self._query_entity_edges(
            extra_filter=self._scope_filter(f'source_hash == "{h_esc}"', store),
            output_fields=["metadata"],
        )
        names = [self._entity_name_from_row(r) for r in rows]
        return [n for n in names if n]

    async def get_entity_profile(
        self, entity_name: str, store: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get entity profile: memory count, entity types, last activity.

        ``store`` reports this store's view of the entity (#2119); a name that
        only exists in another partition comes back empty.
        """
        if _named_store_refused(self, store, "get_entity_profile"):
            return {}

        if not self._ensure_ready():
            return {}

        if not entity_name:
            return {}

        key = _entity_key(entity_name)
        rows = await self._query_entity_edges(
            extra_filter=self._scope_filter(f'target_hash == "{key}"', store),
            output_fields=["metadata", "created_at"],
        )
        if not rows:
            return {}

        types: Set[str] = set()
        last_activity = 0.0
        for row in rows:
            created = float(row.get("created_at") or 0.0)
            last_activity = max(last_activity, created)
            raw = row.get("metadata")
            if not raw:
                continue
            try:
                meta = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(meta, dict) and meta.get("entity_type"):
                types.add(meta["entity_type"])

        return {
            "entity_name": entity_name,
            "memory_count": len(rows),
            "entity_types": list(types),
            "last_activity": last_activity,
        }

    # -- Reasoning helpers ---------------------------------------------------

    async def transitive_closure(
        self,
        relationship_type: str,
        max_hops: int = 2,
    ) -> List[Tuple[str, str, int]]:
        """Find transitive relationships of one type via application-layer BFS.

        Returns ``(source, target, distance)`` for inferred pairs at distance
        >= 2 that have no direct edge — the same contract as GraphStorage's
        recursive CTE, which Milvus cannot express server-side.
        """
        if not self._ensure_ready():
            return []

        max_hops = min(max(max_hops, 2), 4)

        edges = await self._drain_by_relationship(relationship_type)
        if not edges:
            return []

        adjacency = self._build_adjacency(edges)
        direct = {
            (e["source_hash"], e["target_hash"])
            for e in edges
            if e.get("source_hash") and e.get("target_hash")
        }

        results: List[Tuple[str, str, int]] = []
        for start in adjacency:
            for target, depth in self._reachable_from(start, adjacency, max_hops):
                if (start, target) not in direct:
                    results.append((start, target, depth))

        results.sort(key=lambda r: r[2])
        return results

    @staticmethod
    def _build_adjacency(edges: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
        """Collapse edge rows into a source -> targets map."""
        adjacency: Dict[str, Set[str]] = {}
        for edge in edges:
            src = edge.get("source_hash")
            tgt = edge.get("target_hash")
            if src and tgt:
                adjacency.setdefault(src, set()).add(tgt)
        return adjacency

    @staticmethod
    def _reachable_from(
        start: str,
        adjacency: Dict[str, Set[str]],
        max_hops: int,
    ) -> List[Tuple[str, int]]:
        """BFS from ``start``, returning (node, first-reach depth) for depth >= 2."""
        found: List[Tuple[str, int]] = []
        frontier = {start}
        visited = {start}
        for depth in range(1, max_hops + 1):
            nxt: Set[str] = set()
            for node in frontier:
                nxt |= adjacency.get(node, set())
            nxt -= visited
            if not nxt:
                break
            visited |= nxt
            if depth >= 2:
                found.extend((node, depth) for node in nxt)
            frontier = nxt
        return found

    async def _drain_by_relationship(
        self, relationship_type: str
    ) -> List[Dict[str, Any]]:
        """Fetch every edge of a single relationship type."""
        safe_rt = escape_expr_value(relationship_type)
        try:
            return await self._drain_edges(
                f'relationship_type == "{safe_rt}"',
                ["source_hash", "target_hash"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to drain edges for %s: %s",
                _sanitize_log_value(relationship_type),
                _sanitize_log_value(exc),
            )
            return []

    async def common_neighbors(
        self,
        memory_hash: str,
        min_shared: int = 1,
        store: Optional[str] = None,
    ) -> List[Tuple[str, int, int]]:
        """Find memories sharing neighbours with ``memory_hash``.

        Returns ``(candidate_hash, shared_count, source_degree)`` for the top
        10 candidates, excluding the source itself and anything already
        directly connected — matching GraphStorage's self-join query.

        ``store`` confines both hops, so a named store never reaches a candidate
        through another partition's memory (#2119).
        """
        if _named_store_refused(self, store, "common_neighbors"):
            return []

        if not self._ensure_ready():
            return []

        if not memory_hash:
            return []

        # 1-hop: every direct neighbour, in either direction.
        own_edges = await self._query_edges_both({memory_hash}, store=store)
        neighbors = self._neighbors_of(own_edges, memory_hash)

        source_degree = len(neighbors)
        neighbor_counts: Dict[str, int] = {}
        for neighbor in neighbors:
            neighbor_counts[neighbor] = neighbor_counts.get(neighbor, 0) + 1
        neighbor_set = set(neighbor_counts)
        if not neighbor_set:
            return []

        # 2-hop: neighbours of neighbours, counted with multiplicity so the
        # shared_count matches the SQL COUNT(*) over the join.
        second = await self._query_edges_both(neighbor_set, store=store)
        counts = self._count_second_hop(second, neighbor_counts, memory_hash)

        candidates = [
            (h, c, source_degree)
            for h, c in counts.items()
            if h not in neighbor_set and c >= min_shared
        ]
        candidates.sort(key=lambda r: r[1], reverse=True)
        return candidates[:10]

    @staticmethod
    def _neighbors_of(edges: List[Dict[str, Any]], memory_hash: str) -> List[str]:
        """Direct neighbours of ``memory_hash``, one entry per edge row.

        Multiplicity is preserved so the caller's degree matches the SQL
        COUNT(*) over the same rows.
        """
        neighbors: List[str] = []
        for edge in edges:
            src = edge.get("source_hash")
            tgt = edge.get("target_hash")
            if src == memory_hash and tgt:
                neighbors.append(tgt)
            elif tgt == memory_hash and src:
                neighbors.append(src)
        return neighbors

    @staticmethod
    def _count_second_hop(
        edges: List[Dict[str, Any]],
        neighbor_counts: Dict[str, int],
        memory_hash: str,
    ) -> Dict[str, int]:
        """Count SQL self-join matches for each 2-hop node.

        Symmetric edges are stored in both directions, so each direct edge to a
        shared neighbour contributes twice to the source's ``my_neighbors`` CTE
        and each incident edge is counted once per such row. Multiplying by the
        neighbour multiplicity preserves that SQL COUNT(*) semantics.
        """
        counts: Dict[str, int] = {}
        for edge in edges:
            src = edge.get("source_hash")
            tgt = edge.get("target_hash")
            for near, far in ((src, tgt), (tgt, src)):
                if near in neighbor_counts and far and far != memory_hash:
                    counts[far] = counts.get(far, 0) + neighbor_counts[near]
        return counts

    async def close(self) -> None:
        """Close the Milvus client connection."""
        if self.client is not None:
            try:
                self.client.close()
            except Exception:  # noqa: BLE001 — best-effort cleanup
                logger.debug("Ignoring error during MilvusGraphStorage close")
            self.client = None
            logger.info("Closed MilvusGraphStorage connection")
