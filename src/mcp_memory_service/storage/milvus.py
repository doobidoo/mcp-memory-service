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
Milvus storage backend for MCP Memory Service.

Uses the pymilvus MilvusClient API. Supports three deployment targets that
share the same code path:

  * Milvus Lite (default):       uri="./milvus.db"
  * Self-hosted Milvus server:    uri="http://localhost:19530"
  * Zilliz Cloud:                 uri="https://xxx.zillizcloud.com", token="..."

Design notes:
  * AUTOINDEX + COSINE metric, so the same schema works on Lite, server and Cloud.
  * Primary key is the memory's content_hash. This gives O(1) lookup and makes
    cleanup_duplicates a no-op (the PK itself enforces uniqueness).
  * Tags are stored as a comma-delimited string with leading and trailing
    commas (",python,web,"). Exact tag match is done with
    ``tags like "%,<tag>,%"`` which is supported by Milvus 2.4+ and Milvus Lite.
  * Metadata is stored as a JSON string in a VARCHAR field.
  * Deletion is a hard delete — Milvus does not provide efficient filtering of
    tombstones during ANN search, so there is no tombstone/soft-delete here.
"""

import asyncio
from contextlib import aclosing
import heapq
import json
import logging
import math
import os
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime, timezone, timedelta, date
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

# Disable wandb BEFORE importing sentence-transformers — same rationale as
# sqlite_vec.py (Issue #311). Safe to set even when transformers is unused.
os.environ.setdefault('WANDB_DISABLED', 'true')
os.environ.setdefault('WANDB_MODE', 'disabled')

try:
    from pymilvus import MilvusClient, DataType
    PYMILVUS_AVAILABLE = True
except ImportError:
    PYMILVUS_AVAILABLE = False
    MilvusClient = None  # type: ignore
    DataType = None  # type: ignore
    # No warning here: MilvusMemoryStorage.__init__ raises with install
    # instructions, which is the only point where a missing pymilvus matters.

# BM25 full-text search support (Milvus 2.5+).
# Function / FunctionType were added in pymilvus ≥ 2.5; older versions lack them.
try:
    from pymilvus import Function, FunctionType  # type: ignore[attr-defined]
    _BM25_IMPORTS_AVAILABLE = True
except ImportError:
    _BM25_IMPORTS_AVAILABLE = False
    Function = None  # type: ignore
    FunctionType = None  # type: ignore

# Hybrid search helpers (also Milvus 2.5+).
try:
    from pymilvus import AnnSearchRequest, RRFRanker  # type: ignore[attr-defined]
    _HYBRID_SEARCH_AVAILABLE = True
except ImportError:
    _HYBRID_SEARCH_AVAILABLE = False
    AnnSearchRequest = None  # type: ignore
    RRFRanker = None  # type: ignore

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None  # type: ignore

from .base import (
    CONFLICT_CHANGED,
    MemoryStorage,
    UntaggedCountChanged,
    _matches_tag_filter,
)
from .semantic_dedup import (
    NEAR_IDENTICAL_DEFAULT,
    SUPERSEDE_REASON,
    SemanticMatch,
    annotate_store_message,
    chunk_family_hash,
    apply_semantic_dedup_config,
    supersede_rollback_result,
    verdict_for_match,
)
from .milvus_expr import escape_expr_value
from .read_policy import should_raise_read_error
from .shared import (
    _embedding_cache_get, _embedding_cache_put,
    _exclude_versioned_parent,
    _escape_like, _tags_to_string, _string_to_tags,
    _safe_json_loads, _versioned_conflict_exclusion,
    _precomputed_store_vector, _store_with_vector,
)
from ..compat import _sanitize_log_value
from ..models.memory import Memory, MemoryQueryResult
from ..models.ontology import SEARCH_HIDDEN_TYPES, coerce_memory_type
from ..utils.hashing import generate_content_hash
from .preconditions import UNSUPPORTED_MESSAGE

logger = logging.getLogger(__name__)


# -- Module-level caches / constants -----------------------------------------

# Embedding model cache, keyed by model name. Shared across MilvusMemoryStorage
# instances in the same process so that repeated factory creations (e.g., tests)
# don't reload a multi-hundred-MB model.
_MODEL_CACHE: Dict[str, Any] = {}
_DIMENSION_CACHE: Dict[str, int] = {}

# Milvus VARCHAR hard cap. We leave a small safety margin so overhead fields
# (metadata JSON keys etc.) don't push past the Milvus-side limit.
_MILVUS_VARCHAR_MAX = 65535
_CONTENT_MAX_LEN = _MILVUS_VARCHAR_MAX - 256
_TAGS_MAX_LEN = 8192
_ISO_MAX_LEN = 64
_MEMORY_TYPE_MAX_LEN = 128
_ID_MAX_LEN = 128

# Milvus per-call limit ceiling.
_MILVUS_MAX_LIMIT = 16384

# Structurally empty tag encodings used by the storage schema.
_UNTAGGED_FILTER = 'tags == "" or tags == ","'


class MilvusDeleteError(RuntimeError):
    """A chunked delete failed, possibly after earlier chunks were removed."""

    def __init__(
        self,
        message: str,
        deleted_count: int = 0,
        deleted_hashes: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.deleted_count = deleted_count
        self.deleted_hashes = list(deleted_hashes or [])

# Reciprocal Rank Fusion smoothing constant for hybrid search.
# k=60 is the standard default from the RRF paper (Cormack et al., 2009).
RRF_RANKER_K = 60

# Defensive caps — mirror sqlite_vec semantics to prevent DoS-style large requests.
_MAX_TAGS_FOR_SEARCH = 100


# -- Storage implementation --------------------------------------------------


def _deleted_rows(result: Any) -> Optional[int]:
    """How many rows a ``MilvusClient.delete`` call removed, if it says.

    pymilvus returns ``{"delete_count": n, "cost": c}`` (an ``OmitZeroDict``,
    whose zeros are still readable), or a list of primary keys from servers
    before 2.3.2. Anything else is ``None``: unknown, treated as a delete that
    went through, which is what every caller assumed before this check.
    """
    if isinstance(result, dict):
        count = result.get("delete_count")
        return int(count) if isinstance(count, int) else None
    if isinstance(result, (list, tuple)):
        return len(result)
    return None


class MilvusMemoryStorage(MemoryStorage):
    """Milvus-backed storage implementation.

    Parameters
    ----------
    uri : str
        Milvus endpoint. ``./milvus.db`` (default) uses Milvus Lite (single
        local file, no external dependencies). An HTTP(S) URL points at a
        self-hosted Milvus or a Zilliz Cloud endpoint.
    token : Optional[str]
        Authentication token. Required for Zilliz Cloud; optional for
        self-hosted Milvus with auth enabled; ignored by Milvus Lite.
    collection_name : str
        Name of the Milvus collection that holds the memories. A new
        collection is created on ``initialize()`` if it does not already exist.
    embedding_model : str
        SentenceTransformer model name. ``all-MiniLM-L6-v2`` (384-dim) by
        default — matches the rest of the project.
    """

    # Whether the live collection has a ``store`` field (#1879). Class-level
    # defaults so instances built without ``__init__`` read as a legacy
    # collection; ``_ensure_collection`` sets the instance value.
    _has_store = False
    # Whether author identity is materialized as a scalar field (#2310).
    # Legacy collections have only the metadata/tag representations.
    _has_agent_id = False
    # A named-store call against a legacy collection is refused with one
    # warning per instance, not one per call.
    _legacy_store_warned = False
    # Whether the paired graph collection carries ``store`` (#2119). None until
    # probed. Every read path confines now, and a legacy collection refuses a
    # named store, so the flag can be claimed (#1958).
    _graph_has_store: Optional[bool] = None
    get_by_hash_is_store_scoped = True

    @property
    def max_content_length(self) -> Optional[int]:
        return _CONTENT_MAX_LEN

    @property
    def supports_chunking(self) -> bool:
        return True

    @property
    def lite_db_path(self) -> Optional[str]:
        """Local Milvus Lite file backing this store, or None if remote.

        Deliberately NOT named ``db_path``: a large amount of code duck-types
        SQLite backends with ``hasattr(storage, 'db_path')`` and would then
        treat this store as SQLite (opening it with sqlite3, or building a
        SQLite GraphStorage against it). Callers that genuinely want the
        Milvus Lite file ask for it by this name.
        """
        uri = self.uri or ""
        if "://" in uri:
            # http://, https://, grpc:// … are server / Zilliz Cloud endpoints.
            return None
        return os.path.abspath(os.path.expanduser(uri)) if uri else None

    def __init__(
        self,
        uri: str = "./milvus.db",
        token: Optional[str] = None,
        collection_name: str = "mcp_memory",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        if not PYMILVUS_AVAILABLE:
            raise ImportError(
                "pymilvus is required for MilvusMemoryStorage. "
                "Install with: pip install 'mcp-memory-service[milvus]'"
            )

        self.uri = uri
        self.token = token
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model

        self.client: Optional[MilvusClient] = None
        self.embedding_model = None
        self.embedding_dimension = 384  # default for all-MiniLM-L6-v2
        self._initialized = False

        # Whether the live collection has a ``content_lower`` field. New
        # collections always do; pre-existing collections from older versions
        # may not. ``get_by_exact_content`` falls back to a client-side scan
        # when this is False. Set in ``_ensure_collection``.
        self._has_content_lower = False

        # Whether the live collection has a ``store`` field. New collections
        # do; older ones have no column to confine on, so a named-store
        # hash-addressed call fails closed there (#1879).
        self._has_store = False

        # Whether author identity has its scalar materialization (#2310).
        # Older collections keep metadata/tags but cannot filter them exactly
        # before paging, so agent-scoped list/count calls fail closed there.
        self._has_agent_id = False

        # Whether the collection has a BM25 function index on ``content``.
        # New collections get one automatically; pre-existing collections
        # without the ``sparse_vector`` field fall back to vector-only search.
        self._has_bm25 = False

        # Whether the access-tracking side-collection exists. Set during
        # initialize() by _ensure_access_collection().
        self._has_access_collection = False
        self._access_collection: str = f"{self.collection_name}_access"

        # Whether this storage is backed by Milvus Lite (embedded daemon) as
        # opposed to a remote Milvus server or Zilliz Cloud endpoint. We
        # mirror pymilvus's own heuristic (``uri.endswith('.db')``) — see
        # pymilvus/client/connection_manager.py. Only the Lite code path
        # reconnects on a dead channel, because Milvus Lite's daemon
        # subprocess becomes unreachable after roughly 60s of idle
        # (upstream issue https://github.com/milvus-io/milvus-lite/issues/334).
        # Remote backends don't have that problem and must fail fast instead.
        self._is_lite = bool(self.uri and self.uri.endswith(".db"))

        # Single lock per storage instance. Every CRUD call acquires this
        # once in :meth:`_call_client`. pymilvus's sync gRPC channel is not
        # safe under concurrent access from multiple worker threads against
        # Milvus Lite, and every write_lock holder also holds the sole right
        # to invoke the client — one lock is both enough and necessary.
        self._write_lock = asyncio.Lock()

        # Semantic deduplication — same MCP_SEMANTIC_DEDUP_* knobs as sqlite_vec,
        # including the supersede mode (#1938).
        apply_semantic_dedup_config(self)

        # For a Lite-style file URI, make sure the parent directory exists.
        # For HTTP(S) URIs we skip this — the path component is not a filesystem path.
        if not self.uri.startswith(("http://", "https://")):
            parent = os.path.dirname(self.uri)
            if parent:
                os.makedirs(parent, exist_ok=True)

        logger.info("Initialized MilvusMemoryStorage (uri=%s, collection=%s)",
                    self.uri, self.collection_name)

    # -- Initialization ------------------------------------------------------

    async def initialize(self, strict_dimension_check: bool = True) -> None:
        """Connect to Milvus, load the embedding model, and ensure the collection exists.

        Args:
            strict_dimension_check: Accepted for parity with sqlite_vec, whose
                callers (e.g. read-only diagnostics) pass False to open a
                dimension-mismatched database instead of crashing. Milvus never
                fails initialization on a mismatch — ``_ensure_collection``
                logs and continues — so this backend has nothing to relax.
        """
        if self._initialized:
            return

        await self._initialize_embedding_model()
        await asyncio.to_thread(self._connect_client)
        await asyncio.to_thread(self._ensure_collection)
        await asyncio.to_thread(self._ensure_access_collection)

        self._initialized = True
        logger.info(
            "MilvusMemoryStorage ready (collection=%s, dim=%s)",
            self.collection_name, self.embedding_dimension,
        )

    def _connect_client(self) -> None:
        kwargs: Dict[str, Any] = {"uri": self.uri}
        if self.token:
            kwargs["token"] = self.token
        self.client = MilvusClient(**kwargs)

    def _ensure_collection(self) -> None:
        """Create the collection if it does not already exist.

        If a collection with the same name exists but has a different vector
        dimension, we log a warning rather than mutating it — the caller must
        decide whether to drop and rebuild.
        """
        assert self.client is not None

        if self.client.has_collection(collection_name=self.collection_name):
            self._validate_existing_collection()
            return

        schema = self.client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )
        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=_ID_MAX_LEN,
        )
        schema.add_field(
            field_name="vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.embedding_dimension,
        )
        schema.add_field(
            field_name="content",
            datatype=DataType.VARCHAR,
            max_length=_MILVUS_VARCHAR_MAX,
            enable_analyzer=True,
        )
        # Lower-cased mirror of ``content``. Populated on every insert/upsert
        # so that ``get_by_exact_content`` can push a case-insensitive
        # substring filter down to Milvus (its ``like`` operator is
        # case-sensitive, so we match against the pre-lowered mirror instead
        # of scanning rows in Python).
        schema.add_field(
            field_name="content_lower",
            datatype=DataType.VARCHAR,
            max_length=_MILVUS_VARCHAR_MAX,
        )
        # The store a memory belongs to (#1879). A row written without the
        # key lands in "default", like an unnamed store on the other backends.
        schema.add_field(
            field_name="store",
            datatype=DataType.VARCHAR,
            max_length=_ID_MAX_LEN,
            default_value="default",
        )
        # Materialized from metadata.agent_id so Milvus can filter before
        # pagination. Tags remain an independent compatibility channel (#2310).
        schema.add_field(
            field_name="agent_id",
            datatype=DataType.VARCHAR,
            max_length=_MILVUS_VARCHAR_MAX,
            nullable=True,
        )
        schema.add_field(
            field_name="tags",
            datatype=DataType.VARCHAR,
            max_length=_TAGS_MAX_LEN,
        )
        schema.add_field(
            field_name="memory_type",
            datatype=DataType.VARCHAR,
            max_length=_MEMORY_TYPE_MAX_LEN,
        )
        schema.add_field(
            field_name="metadata",
            datatype=DataType.VARCHAR,
            max_length=_MILVUS_VARCHAR_MAX,
        )
        schema.add_field(field_name="created_at", datatype=DataType.DOUBLE)
        schema.add_field(field_name="updated_at", datatype=DataType.DOUBLE)
        schema.add_field(
            field_name="created_at_iso",
            datatype=DataType.VARCHAR,
            max_length=_ISO_MAX_LEN,
        )
        schema.add_field(
            field_name="updated_at_iso",
            datatype=DataType.VARCHAR,
            max_length=_ISO_MAX_LEN,
        )

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )

        # BM25 full-text search: add sparse vector field + BM25 function
        # for new collections when pymilvus supports it (≥ 2.5).
        if _BM25_IMPORTS_AVAILABLE:
            try:
                schema.add_field(
                    field_name="sparse_vector",
                    datatype=DataType.SPARSE_FLOAT_VECTOR,
                )
                bm25_function = Function(
                    name="bm25_fn",
                    input_field_names=["content"],
                    output_field_names=["sparse_vector"],
                    function_type=FunctionType.BM25,
                )
                schema.add_function(bm25_function)
                index_params.add_index(
                    field_name="sparse_vector",
                    index_type="SPARSE_INVERTED_INDEX",
                    metric_type="BM25",
                )
                self._has_bm25 = True
                logger.info("BM25 full-text search enabled for new collection '%s'", self.collection_name)
            except Exception as exc:
                logger.warning(
                    "Failed to add BM25 function to collection '%s' — "
                    "using vector-only search: %s",
                    self.collection_name, _sanitize_log_value(exc),
                )
                self._has_bm25 = False

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        self._has_content_lower = True
        self._has_store = True
        self._has_agent_id = True
        logger.info(
            "Created Milvus collection '%s' (dim=%s)",
            self.collection_name, self.embedding_dimension,
        )

    @staticmethod
    def _extract_vector_dim(info: Dict[str, Any]) -> Optional[int]:
        """Return the vector field dimension from a ``describe_collection`` payload."""
        for field in info.get("fields", []):
            if field.get("name") != "vector":
                continue
            params = field.get("params") or {}
            raw = params.get("dim") if params.get("dim") is not None else field.get("dim")
            try:
                return int(raw) if raw is not None else None
            except (TypeError, ValueError):
                return None
        return None

    def _get_existing_db_embedding_dimension(self) -> Optional[int]:
        """Return the vector dimension recorded in the live collection.

        Named to match the sqlite_vec probe so ``memory status`` reports the
        stored dimension on this backend too, instead of printing "n/a" and
        hiding a model/collection dimension mismatch.
        """
        if self.client is None:
            return None
        try:
            info = self.client.describe_collection(collection_name=self.collection_name)
        except Exception as exc:  # noqa: BLE001
            logger.debug("describe_collection failed during dimension probe: %s", _sanitize_log_value(exc))
            return None
        return self._extract_vector_dim(info)

    async def get_db_embedding_dimension(self) -> Optional[int]:
        """Return the vector dimension recorded in the live collection."""
        return self._get_existing_db_embedding_dimension()

    def _validate_existing_collection(self) -> None:
        """Warn if the on-disk collection's vector dim disagrees with our model.

        Also detects whether the collection has the ``content_lower`` field
        that ``get_by_exact_content`` relies on for server-side filtering.
        Collections created before this field was introduced fall back to a
        client-side scan; a warning is logged once on connection.
        """
        assert self.client is not None
        try:
            info = self.client.describe_collection(collection_name=self.collection_name)
        except Exception as exc:  # describe may fail on very old servers
            logger.debug("describe_collection failed (ignored): %s", _sanitize_log_value(exc))
            return

        dim = self._extract_vector_dim(info)
        if dim is not None and dim != self.embedding_dimension:
            logger.warning(
                "Existing Milvus collection '%s' uses dim=%s but the current "
                "embedding model produces dim=%s. Retrieval will fail until the "
                "dimensions match. Drop the collection or switch embedding models.",
                self.collection_name, dim, self.embedding_dimension,
            )

        field_names = {f.get("name") for f in info.get("fields", [])}
        self._has_content_lower = "content_lower" in field_names
        if not self._has_content_lower:
            logger.warning(
                "Collection '%s' lacks the 'content_lower' field — "
                "get_by_exact_content will fall back to a slower client-side "
                "scan. Recreate the collection to pick up server-side filtering.",
                self.collection_name,
            )

        self._has_store = "store" in field_names
        if not self._has_store:
            logger.warning(
                "Collection '%s' lacks the 'store' field — a get, update or "
                "delete by hash confined to a named store is refused. Recreate "
                "the collection to pick up store confinement.",
                self.collection_name,
            )

        self._has_agent_id = "agent_id" in field_names
        if not self._has_agent_id:
            logger.warning(
                "Collection '%s' lacks the 'agent_id' field — agent-scoped "
                "list and count calls are refused. Recreate the collection "
                "to enable agent_id filtering.",
                self.collection_name,
            )

        # Detect BM25 capability by checking for sparse_vector field
        self._has_bm25 = "sparse_vector" in field_names
        if not self._has_bm25:
            logger.warning(
                "BM25 full-text search unavailable for collection '%s' — "
                "using vector-only search",
                self.collection_name,
            )

    def _ensure_access_collection(self) -> None:
        """Create the access-tracking side-collection if it does not exist.

        Schema mirrors the ``_graph`` collection pattern: a lightweight
        scalar collection with a dummy vector field for Zilliz Cloud
        compatibility.
        """
        assert self.client is not None

        if self.client.has_collection(collection_name=self._access_collection):
            self._has_access_collection = True
            logger.info(
                "Reusing existing access collection '%s'",
                self._access_collection,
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
            max_length=_ID_MAX_LEN,
        )
        schema.add_field(
            field_name="last_accessed",
            datatype=DataType.DOUBLE,
        )
        schema.add_field(
            field_name="_dummy_vec",
            datatype=DataType.FLOAT_VECTOR,
            dim=2,
        )

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="_dummy_vec",
            index_type="AUTOINDEX",
            metric_type="L2",
        )

        self.client.create_collection(
            collection_name=self._access_collection,
            schema=schema,
            index_params=index_params,
        )
        self._has_access_collection = True
        logger.info(
            "Created access-tracking collection '%s'",
            self._access_collection,
        )

    async def _initialize_embedding_model(self) -> None:
        """Load the sentence-transformers model (or cached instance)."""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "sentence-transformers is required for MilvusMemoryStorage. "
                "Install with: pip install 'mcp-memory-service[milvus]'"
            )

        cache_key = f"st_{self.embedding_model_name}"
        if cache_key in _MODEL_CACHE:
            self.embedding_model = _MODEL_CACHE[cache_key]
            self.embedding_dimension = _DIMENSION_CACHE.get(cache_key, self.embedding_dimension)
            return

        def _load_model():
            device = self._resolve_device()
            # If the model is already cached locally, load from the concrete
            # snapshot path and turn on offline mode. That avoids the HEAD
            # request huggingface_hub makes when you pass a model name, which
            # retries for ~30s on networks that can't reach huggingface.co
            # even though the model is fully present on disk. Mirrors the
            # approach used in sqlite_vec._initialize_embedding_model.
            hf_home = os.environ.get('HF_HOME', os.path.expanduser("~/.cache/huggingface"))
            safe_name = self.embedding_model_name.replace('/', '--')
            cache_path = os.path.join(
                hf_home, "hub", f"models--sentence-transformers--{safe_name}"
            )
            local_snapshot = None
            if os.path.isdir(cache_path):
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                snapshots_dir = os.path.join(cache_path, "snapshots")
                if os.path.isdir(snapshots_dir):
                    children = [
                        os.path.join(snapshots_dir, d)
                        for d in os.listdir(snapshots_dir)
                        if os.path.isdir(os.path.join(snapshots_dir, d))
                    ]
                    if children:
                        local_snapshot = children[0]

            if local_snapshot:
                logger.info("Loading cached model from %s on device=%s", local_snapshot, device)
                return SentenceTransformer(local_snapshot, device=device)

            logger.info(
                "Loading embedding model '%s' on device=%s (may download)",
                self.embedding_model_name, device,
            )
            return SentenceTransformer(self.embedding_model_name, device=device)

        self.embedding_model = await asyncio.to_thread(_load_model)

        probe = await asyncio.to_thread(
            self.embedding_model.encode, ["__dimension_probe__"]
        )
        try:
            self.embedding_dimension = int(probe.shape[1])
        except AttributeError:
            self.embedding_dimension = len(probe[0])

        _MODEL_CACHE[cache_key] = self.embedding_model
        _DIMENSION_CACHE[cache_key] = self.embedding_dimension
        logger.info("Embedding model loaded (dim=%s)", self.embedding_dimension)

    def _resolve_device(self) -> str:
        """Pick the best available torch device without forcing torch as a hard dep."""
        try:
            from ..utils.system_detection import get_torch_device
            return get_torch_device()
        except Exception:  # noqa: BLE001 — fall back silently
            return "cpu"

    def _validate_embedding(self, embedding: List[float]) -> None:
        """Raise ValueError if ``embedding`` has wrong dim or contains bad values."""
        if len(embedding) != self.embedding_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dimension}, "
                f"got {len(embedding)}"
            )
        if not all(
            isinstance(x, (int, float)) and not math.isnan(x) and not math.isinf(x)
            for x in embedding
        ):
            raise ValueError("Embedding contains NaN or infinity")

    def _generate_embedding(self, text: str) -> List[float]:
        """Generate an embedding for a single piece of text (sync).

        Results are memoized in a bounded LRU keyed by ``(model_name, text)``
        — keying by the full string avoids the silent-wrong-embedding risk of
        ``hash(text)`` collisions.
        """
        if not self.embedding_model:
            raise RuntimeError("Embedding model not loaded. Call initialize() first.")

        cache_key = f"{self.embedding_model_name}::{text}"
        cached = _embedding_cache_get(cache_key)
        if cached is not None:
            return cached

        raw = self.embedding_model.encode([text], convert_to_numpy=True)[0]
        embedding = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        self._validate_embedding(embedding)
        _embedding_cache_put(cache_key, embedding)
        return embedding

    # -- Helpers -------------------------------------------------------------

    def _ensure_initialized(self) -> bool:
        if not self._initialized or self.client is None:
            logger.error("MilvusMemoryStorage used before initialize()")
            return False
        return True

    # Error substrings that indicate the underlying gRPC channel to the
    # local Milvus Lite daemon is gone (upstream milvus-lite issue #334 —
    # the daemon subprocess becomes unreachable after ~60s of idle). We
    # intentionally match on substrings rather than exception types because
    # grpc raises a plain ``ValueError`` for the closed-channel case while
    # pymilvus raises ``MilvusException`` for the server-unavailable case.
    _LITE_DEAD_CHANNEL_MARKERS = (
        "Cannot invoke RPC on closed channel",
        "server unavailable",
        "Fail connecting to server",
        "illegal connection params",
    )

    @classmethod
    def _is_lite_dead_channel_error(cls, exc: BaseException) -> bool:
        """Match the exact two error signatures from upstream issue #334."""
        text = str(exc)
        return any(m in text for m in cls._LITE_DEAD_CHANNEL_MARKERS)

    def _reconnect_lite_client(self) -> None:
        """Replace ``self.client`` with a fresh ``MilvusClient`` for the same
        Lite database file.

        Must be called while ``self._write_lock`` is held so concurrent
        coroutines can't both observe the dead client and start reconnecting
        at the same time. Does NOT call ``close()`` on the old client — that
        call would block or raise on a dead Lite daemon. We just drop the
        reference and let GC collect it.
        """
        kwargs: Dict[str, Any] = {"uri": self.uri}
        if self.token:
            kwargs["token"] = self.token
        self.client = MilvusClient(**kwargs)

    async def _call_client(self, method_name: str, *args, **kwargs):
        """Invoke ``self.client.<method_name>(*args, **kwargs)`` safely.

        * Every invocation holds ``self._write_lock`` (one lock per storage
          instance) — pymilvus's sync gRPC channel is not safe under
          concurrent access from multiple worker threads against Milvus Lite.
        * The sync pymilvus method runs via ``asyncio.to_thread`` so it
          doesn't block the event loop.
        * **Remote Milvus / Zilliz Cloud:** any RPC failure is logged with
          full traceback and re-raised. No reconnect. The caller translates
          the exception into its contract return value ``(False, <message>)``.
        * **Milvus Lite only:** if the RPC fails with one of the two exact
          error signatures from upstream issue #334 (closed channel /
          server unavailable), we replace ``self.client`` with a fresh one
          (still holding the same lock) and retry the call exactly once.
          A failure on the retry propagates unchanged.
        """
        async with self._write_lock:
            if self.client is None:
                raise RuntimeError("MilvusMemoryStorage was not initialized")
            return await self._invoke_locked(method_name, args, kwargs)

    async def _invoke_locked(
        self, method_name: str, args: tuple, kwargs: dict,
    ):
        """Run the RPC under the already-acquired write lock.

        Separated from :meth:`_call_client` so both halves stay well under
        the complexity-≤8 budget.
        """
        try:
            return await asyncio.to_thread(
                getattr(self.client, method_name), *args, **kwargs
            )
        except Exception as exc:  # noqa: BLE001 — always log + re-raise
            if self._is_lite and self._is_lite_dead_channel_error(exc):
                logger.warning(
                    "Milvus Lite channel died on %s (%s) — reconnecting and retrying once "
                    "(upstream milvus-lite issue #334)",
                    method_name, _sanitize_log_value(exc),
                )
                self._reconnect_lite_client()
                result = await asyncio.to_thread(
                    getattr(self.client, method_name), *args, **kwargs
                )
                logger.info(
                    "Milvus Lite reconnect succeeded; %s retried OK", method_name,
                )
                return result
            logger.error(
                "Milvus RPC failed on %s: %s\n%s",
                method_name,
                _sanitize_log_value(exc),
                _sanitize_log_value(traceback.format_exc()),
            )
            raise

    @staticmethod
    def _iso_from_epoch(epoch: float) -> str:
        """Render an epoch second value as an ISO-8601 UTC string."""
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()

    def _resolve_timestamps(
        self, memory: Memory
    ) -> Tuple[float, str, float, str]:
        """Return ``(created_at, created_at_iso, updated_at, updated_at_iso)``.

        Derives both epoch and ISO values from the same ``now`` when a field
        is missing, guaranteeing the two representations refer to the same
        moment (previously ``created_at`` and ``created_at_iso`` could be
        produced from different clock reads).
        """
        now = time.time()
        created_at = float(memory.created_at) if memory.created_at is not None else now
        created_iso = memory.created_at_iso or self._iso_from_epoch(created_at)
        updated_at = float(memory.updated_at) if memory.updated_at is not None else now
        updated_iso = memory.updated_at_iso or self._iso_from_epoch(updated_at)
        return created_at, created_iso, updated_at, updated_iso

    @staticmethod
    def _materialized_agent_id(metadata: Dict[str, Any]) -> Optional[str]:
        """Return the canonical scalar author value for a Milvus row.

        ``Memory.agent_id`` is metadata-backed. Keep exact string semantics;
        tag-only authorship remains queryable through the independent
        ``agent:<id>`` predicate rather than being collapsed into one scalar.
        """
        value = (metadata or {}).get("agent_id")
        return value if isinstance(value, str) and value else None

    def _memory_to_entity(
        self, memory: Memory, embedding: List[float], store: Optional[str] = "default"
    ) -> Dict[str, Any]:
        created_at, created_iso, updated_at, updated_iso = self._resolve_timestamps(memory)
        content = memory.content or ""
        entity: Dict[str, Any] = {
            "id": memory.content_hash,
            "vector": embedding,
            "content": content,
            "tags": _tags_to_string(memory.tags),
            "memory_type": memory.memory_type or "",
            "metadata": json.dumps(memory.metadata) if memory.metadata else "{}",
            "created_at": created_at,
            "updated_at": updated_at,
            "created_at_iso": created_iso,
            "updated_at_iso": updated_iso,
        }
        if self._has_content_lower:
            entity["content_lower"] = content.lower()
        if self._has_store:
            entity["store"] = store or "default"
        if self._has_agent_id:
            entity["agent_id"] = self._materialized_agent_id(memory.metadata)
        return entity

    # -- Store confinement (#1879) --------------------------------------------

    def _store_scope(self, store: Optional[str]) -> Tuple[bool, Optional[str]]:
        """Resolve ``store`` for a hash-addressed call to ``(refused, confine_to)``.

        ``None`` and ``"all"`` are unscoped. On a collection with the ``store``
        field every other value confines, ``"default"`` included. A legacy
        collection has nothing to confine on: ``"default"`` stays unscoped
        there, as it does in ``remote_http`` against an older hub, and a named
        store is refused rather than served from every store.
        """
        if store is None or store == "all":
            return False, None
        if self._has_store:
            return False, store
        if store == "default":
            return False, None
        if not self._legacy_store_warned:
            self._legacy_store_warned = True
            logger.warning(
                "Collection '%s' has no 'store' field; refusing a call confined "
                "to store %s and every later one. Recreate the collection.",
                self.collection_name, _sanitize_log_value(store),
            )
        return True, None

    async def _graph_collection_has_store(self) -> bool:
        """Whether ``{collection}_graph`` carries the ``store`` field (#2119).

        Probed once. A graph collection created before #2119 has none, so an
        edge cannot be attributed to a partition and a named-store graph view
        fails closed rather than showing every one.
        """
        if self._graph_has_store is not None:
            return self._graph_has_store
        graph_collection = f"{self.collection_name}_graph"
        try:
            described = await self._call_client(
                "describe_collection", collection_name=graph_collection
            )
            fields = {field.get("name") for field in described.get("fields", [])}
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not describe graph collection '%s': %s",
                _sanitize_log_value(graph_collection),
                _sanitize_log_value(exc),
            )
            return False
        self._graph_has_store = "store" in fields
        if not self._graph_has_store:
            logger.warning(
                "Graph collection '%s' has no 'store' field; a store-scoped "
                "graph view is refused until it is recreated (#2123).",
                _sanitize_log_value(graph_collection),
            )
        return self._graph_has_store

    @staticmethod
    def _store_filter(confine_to: Optional[str]) -> Optional[str]:
        """``store == "<name>"`` for a confined read, or None when unscoped (#1958)."""
        if confine_to is None:
            return None
        return f'store == "{escape_expr_value(confine_to)}"'

    def _agent_id_filter(self, agent_id: Optional[str]) -> Optional[str]:
        """Exact scalar-or-tag predicate, or None when no author was requested."""
        if agent_id is None:
            return None
        if not self._has_agent_id:
            raise NotImplementedError(
                "This Milvus collection has no 'agent_id' field; recreate the "
                "collection to enable agent_id filtering."
            )
        safe_agent_id = escape_expr_value(agent_id)
        tag_filter, matched = self._tag_like_clauses(
            [f"agent:{agent_id}"], joiner="or"
        )
        scalar_filter = f'agent_id == "{safe_agent_id}"'
        if not matched:
            return scalar_filter
        return f"({scalar_filter} or {tag_filter})"

    def _row_fields(self, base: Tuple[str, ...]) -> List[str]:
        """``base`` plus ``store`` when the collection has it."""
        fields = list(base)
        if self._has_store:
            fields.append("store")
        return fields

    @staticmethod
    def _row_store(row: Dict[str, Any]) -> str:
        return row.get("store") or "default"

    async def _fetch_live_row(
        self, content_hash: str, include_embedding: bool = False
    ) -> Optional[Tuple[Memory, str]]:
        """Return the live memory under ``content_hash`` and the store it is in.

        With ``include_embedding`` the stored vector comes back on
        ``Memory.embedding``, so a write that keeps the content can write it
        back instead of embedding the content again (#1966).
        """
        fields = self._OUTPUT_FIELDS
        if include_embedding:
            fields = self._OUTPUT_FIELDS_WITH_VECTOR
        try:
            rows = await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=[content_hash],
                output_fields=self._row_fields(fields),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to get memory %s: %s",
                _sanitize_log_value(content_hash), _sanitize_log_value(exc),
            )
            return None

        if not rows:
            return None
        memory = self._entity_to_memory(rows[0], include_embedding=include_embedding)
        # Soft-deleted rows carry ``metadata.deleted_at``. Milvus can't filter a
        # JSON sub-field in the ``get`` expression, so drop the tombstone here to
        # match the other backends (sqlite_vec at mixins/retrieve.py, cloudflare
        # since #1255): get_by_hash returns only live memories. is_deleted() has
        # its own lookup that still sees the tombstone.
        if memory is None or memory.metadata.get("deleted_at") is not None:
            return None
        return memory, self._row_store(rows[0])

    async def _stored_vector(
        self, content_hash: str
    ) -> Tuple[bool, Optional[List[float]]]:
        """Read the vector stored under ``content_hash`` on a legacy collection.

        Returns ``(live, vector)``. ``live`` is False when the row is gone or
        carries a soft-delete tombstone, as every other read of a memory
        here treats it (``_fetch_live_row``). A failed read is reported as
        live with no vector, so the caller embeds the content again, as it
        did before #1966. Never raises.
        """
        try:
            rows = await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=[content_hash],
                output_fields=["vector", "metadata"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to read the vector of %s: %s",
                _sanitize_log_value(content_hash), _sanitize_log_value(exc),
            )
            return True, None
        if not rows or not self._row_is_live(rows[0]):
            return False, None
        return True, self._coerce_vector(rows[0])

    async def _get_for_write(
        self, content_hash: str, store: Optional[str], include_embedding: bool = False
    ) -> Tuple[Optional[Memory], str]:
        """Read the row a hash-addressed write will replace, with its store.

        Milvus ``upsert`` replaces the whole row, so the row's own store is
        written back with it and an update never moves a memory between
        stores. A legacy collection has no store to carry.

        With ``include_embedding`` the row's vector is read too (on a legacy
        collection with a second ``get``, since ``get_by_hash`` does not
        carry it; a row tombstoned by then reads as not found), so the
        caller can write it back without an embedding call between the read
        and the upsert (#1966).
        """
        if not self._has_store:
            memory = await self.get_by_hash(content_hash, store)
            if memory is not None and include_embedding and not memory.embedding:
                live, vector = await self._stored_vector(content_hash)
                if not live:
                    return None, "default"
                memory.embedding = vector
            return memory, "default"
        refused, confine = self._store_scope(store)
        found = None if refused else await self._fetch_live_row(
            content_hash, include_embedding=include_embedding
        )
        if found is None:
            return None, "default"
        memory, row_store = found
        if confine is not None and row_store != confine:
            return None, "default"
        return memory, row_store

    def _entity_to_memory(
        self,
        row: Dict[str, Any],
        include_embedding: bool = False,
    ) -> Optional[Memory]:
        """Convert a Milvus row dict into a :class:`Memory`.

        Args:
            row: The row dict as returned by pymilvus ``query`` or
                ``query_iterator``.
            include_embedding: If True **and** the row carries a usable
                ``vector`` value, populate ``Memory.embedding`` as a
                ``list[float]``. If False, ``Memory.embedding`` is always
                ``None``. If True but the vector is missing / empty /
                malformed, ``Memory.embedding`` is ``None`` — hydration
                never raises.

        Returns:
            A :class:`Memory` instance, or ``None`` if the row cannot be
            parsed at all (e.g. missing mandatory scalar fields).
        """
        try:
            embedding = self._coerce_vector(row) if include_embedding else None
            return Memory(
                content=row.get("content", "") or "",
                content_hash=row.get("id", "") or "",
                tags=_string_to_tags(row.get("tags")),
                memory_type=row.get("memory_type") or None,
                metadata=_safe_json_loads(row.get("metadata", ""), "milvus_entity"),
                embedding=embedding,
                created_at=row.get("created_at"),
                updated_at=row.get("updated_at"),
                created_at_iso=row.get("created_at_iso") or None,
                updated_at_iso=row.get("updated_at_iso") or None,
            )
        except Exception as exc:  # noqa: BLE001 — never kill a batch on one bad row
            logger.warning("Failed to convert Milvus entity to Memory: %s", _sanitize_log_value(exc))
            return None

    def _coerce_vector(self, row: Dict[str, Any]) -> Optional[List[float]]:
        """Convert ``row['vector']`` into a ``list[float]`` or return ``None``.

        Never raises. The five non-happy paths all map to ``None``:

        * ``vector`` key absent
        * ``vector is None``
        * ``vector`` is an empty sequence
        * ``vector`` is a string or mapping (iterable but semantically wrong)
        * ``vector`` is a type we cannot safely convert to a list

        Numpy arrays are converted via ``.tolist()``; other sequences go
        through ``list(...)``. A successful conversion is **not** validated
        against ``self.embedding_dimension`` — dimension validation belongs
        to ``_validate_existing_collection`` at connect time, not the hot
        loop. Downstream consumers (clustering / associations) already
        handle mismatched-length embeddings defensively.
        """
        if "vector" not in row:
            return None
        raw = row["vector"]
        if raw is None:
            return None
        # Fast path: already a list of numbers.
        if isinstance(raw, list):
            return raw if raw else None
        # Reject str / bytes / mapping early — they are iterable but would
        # produce nonsense when fed into list(). This catches e.g. a stray
        # JSON string being stored in the vector column.
        if isinstance(raw, (str, bytes, bytearray, dict)):
            row_id = row.get("id", "<unknown>")
            logger.warning(
                "Unexpected vector type %s for row id=%s; leaving embedding=None",
                type(raw).__name__, _sanitize_log_value(row_id),
            )
            return None
        # Numpy array path.
        to_list = getattr(raw, "tolist", None)
        if callable(to_list):
            try:
                converted = to_list()
            except Exception:  # noqa: BLE001 — tolist() contract is loose
                converted = None
            if isinstance(converted, list):
                return converted if converted else None
        # Generic sequence fallback.
        try:
            converted = list(raw)
            return converted if converted else None
        except TypeError:
            row_id = row.get("id", "<unknown>")
            logger.warning(
                "Unexpected vector type %s for row id=%s; leaving embedding=None",
                type(raw).__name__, _sanitize_log_value(row_id),
            )
            return None

    @staticmethod
    def _tag_like_clauses(tags: List[str], joiner: str) -> Tuple[str, bool]:
        """Build a ``tags like "%,...,%"`` clause for the given tags.

        Returns ``(clause, matched_any)``. ``matched_any`` is False iff every
        input tag was rejected (e.g. non-string); callers use this to decide
        whether to return empty results rather than ignore the filter.
        """
        tag_clauses = []
        for tag in tags:
            if not isinstance(tag, str):
                logger.warning("Skipping non-string tag of type %s", _sanitize_log_value(type(tag).__name__))
                continue
            stripped = _escape_like(tag.strip())
            if not stripped:
                continue
            safe = escape_expr_value(stripped)
            tag_clauses.append(f'tags like "%,{safe},%"')

        if not tag_clauses:
            return "", False
        if len(tag_clauses) == 1:
            return tag_clauses[0], True
        return "(" + f" {joiner} ".join(tag_clauses) + ")", True

    @staticmethod
    def _search_visible_filter() -> str:
        """``memory_type not in [...]`` over the search-hidden types (#2117).

        Search and recall add it when the caller gives no tags. An untyped row
        is stored with ``memory_type == ""``, so it stays visible.
        """
        hidden = ", ".join(
            f'"{escape_expr_value(memory_type)}"'
            for memory_type in sorted(SEARCH_HIDDEN_TYPES)
        )
        return f"memory_type not in [{hidden}]"

    @staticmethod
    def _combine_filter(*parts: Optional[str]) -> str:
        """AND-combine non-empty filter fragments into a single filter string."""
        keep = [p for p in parts if p]
        if not keep:
            return ""
        if len(keep) == 1:
            return keep[0]
        return " and ".join(f"({p})" for p in keep)

    # Base output fields for CRUD read paths. Intentionally excludes ``vector``
    # (roughly ``embedding_dimension * 4`` bytes, ≈ 2 KB per row at 512-dim) so
    # that high-frequency tool calls like ``retrieve`` / ``search_by_tag`` /
    # ``get_by_hash`` don't transfer vectors the caller doesn't consume.
    _OUTPUT_FIELDS_BASE = (
        "id", "content", "tags", "memory_type", "metadata",
        "created_at", "updated_at", "created_at_iso", "updated_at_iso",
    )

    # Extended output fields used by the consolidation read path, which needs
    # the stored vector to drive DBSCAN clustering and cosine-similarity
    # associations. Callers opt in via ``include_embeddings=True`` on
    # ``get_all_memories`` / ``get_memories_by_time_range``.
    _OUTPUT_FIELDS_WITH_VECTOR = _OUTPUT_FIELDS_BASE + ("vector",)

    # Backward-compat alias. All existing references keep working; new code
    # should pick one of the two tuples above explicitly.
    _OUTPUT_FIELDS = _OUTPUT_FIELDS_BASE

    # -- Conflict detection --------------------------------------------------

    # Thresholds matching sqlite_vec behavior:
    # Conflict = cosine similarity > 0.95 AND Levenshtein divergence > 0.20
    _CONFLICT_SIMILARITY_THRESHOLD = 0.95
    _CONFLICT_DIVERGENCE_THRESHOLD = 0.20
    # Live nearest neighbours compared per new memory, as sqlite_vec's LIMIT 5.
    _CONFLICT_CANDIDATES = 5

    @staticmethod
    def _hit_is_live(hit: Dict[str, Any]) -> bool:
        """Whether a search hit is neither superseded nor soft-deleted.

        Same rule as ``_is_recallable_memory``, read from the hit's serialized
        metadata, which the ANN filter cannot reach (#2169).
        """
        entity = hit.get("entity") or {}
        raw = entity.get("metadata", "")
        metadata = raw if isinstance(raw, dict) else _safe_json_loads(raw, "milvus_conflict_hit")
        return (
            metadata.get("superseded_by") in (None, "")
            and metadata.get("deleted_at") is None
        )

    # Cached graph storage instance for conflict operations. Avoids creating
    # a new MilvusClient + gRPC connection on every store() call.
    # Stored as an instance attribute (_graph_storage) via _get_graph_storage().

    async def _get_graph_storage(self):
        """Get or create a cached MilvusGraphStorage instance (thread-safe)."""
        from .milvus_graph import MilvusGraphStorage

        # Fast path: already initialized
        if getattr(self, "_graph_storage", None) is not None:
            return self._graph_storage

        # Slow path: initialize under lock to prevent concurrent creation
        async with self._write_lock:
            # Double-check after acquiring lock
            if getattr(self, "_graph_storage", None) is not None:
                return self._graph_storage

            graph = MilvusGraphStorage(
                uri=self.uri,
                token=self.token,
                collection_name=self.collection_name,
            )
            await graph.initialize()
            self._graph_storage = graph
            return graph

    async def _delete_graph_edges(self, content_hashes: List[str]) -> None:
        """Best-effort removal of graph edges touching deleted memories (#1703).

        SQLite cascades these on delete; here the edges live in a separate
        collection and would otherwise survive, so entity linking kept
        linking new memories to deleted ones. A failure is logged and does
        not fail the delete, which has already happened.
        """
        if not content_hashes:
            return
        try:
            graph = await self._get_graph_storage()
            await graph.delete_edges_for_memories(content_hashes)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to delete graph edges for %d deleted memories (non-fatal): %s",
                len(content_hashes), _sanitize_log_value(exc),
            )

    async def _detect_conflicts(
        self,
        new_hash: str,
        new_content: str,
        embedding: List[float],
        exclude_hash: Optional[str] = None,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Detect conflicting active memories for a newly stored memory.

        Mirrors sqlite_vec's _detect_conflicts logic:
        Conflict = cosine similarity > 0.95 AND text divergence > 0.20.
        Returns list of conflict info dicts.

        ``store`` confines the search to one partition, as sqlite_vec does, so a
        conflict is never raised across stores. The graph edge for a cross-store
        pair is refused anyway (#2119/#2122), which would otherwise leave a
        ``conflict:unresolved`` tag with no partner and no way to clear it.
        """
        from difflib import SequenceMatcher

        if not self._ensure_initialized():
            return []

        # Find the top-5 live nearest memories (excluding self), confined to the
        # store. sqlite_vec drops superseded and deleted rows in SQL before its
        # LIMIT 5. Here both markers live in the serialized metadata column,
        # which the ANN filter cannot read, so stale hits are dropped after the
        # search and the window grows until five live candidates are found, as
        # _search_live_hits does for recall (#2169). Hits come back most similar
        # first, so once one falls below the threshold no later one can pass.
        try:
            refused, confine = self._store_scope(store)
            if refused:
                return []
            filters = [f'id != "{new_hash}"']
            if exclude_hash is not None:
                filters.append(f'id != "{exclude_hash}"')
            store_clause = self._store_filter(confine)
            if store_clause is not None:
                filters.append(store_clause)
            filter_expr = " and ".join(filters)

            wanted = self._CONFLICT_CANDIDATES
            fetch_n = wanted
            live_hits: List[Dict[str, Any]] = []
            while True:
                results = await self._call_client(
                    "search",
                    collection_name=self.collection_name,
                    data=[embedding],
                    anns_field="vector",
                    filter=filter_expr,
                    limit=fetch_n,
                    output_fields=["id", "content", "metadata"],
                    search_params={"metric_type": "COSINE"},
                )
                hits = results[0] if results else []
                live_hits = [hit for hit in hits if self._hit_is_live(hit)]
                if len(live_hits) >= wanted or len(hits) < fetch_n:
                    break
                if float(hits[-1].get("distance", 0.0)) < self._CONFLICT_SIMILARITY_THRESHOLD:
                    break
                if fetch_n >= _MILVUS_MAX_LIMIT:
                    break
                fetch_n = min(fetch_n * 2, _MILVUS_MAX_LIMIT)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Conflict detection search failed: %s", _sanitize_log_value(exc))
            return []

        if not live_hits:
            return []

        conflicts = []
        for hit in live_hits[:wanted]:
            # Milvus COSINE metric returns similarity directly as distance
            similarity = float(hit.get("distance", 0.0))
            if similarity < self._CONFLICT_SIMILARITY_THRESHOLD:
                continue

            # Extract candidate content
            entity = hit.get("entity", {})
            cand_hash = entity.get("id") or hit.get("id", "")
            cand_content = entity.get("content") or ""

            if not cand_content:
                continue

            # Compute text divergence (1 - SequenceMatcher ratio)
            ratio = SequenceMatcher(
                None, new_content.lower(), cand_content.lower()
            ).ratio()
            divergence = 1.0 - ratio
            if divergence < self._CONFLICT_DIVERGENCE_THRESHOLD:
                continue

            conflicts.append({
                "existing_hash": cand_hash,
                "existing_content": cand_content,
                "similarity": round(similarity, 4),
                "divergence": round(divergence, 4),
            })

        return conflicts

    async def _record_conflicts(
        self, new_hash: str, conflicts: List[Dict[str, Any]]
    ) -> None:
        """Record conflict edges in the graph collection and tag memories.

        Stores bidirectional 'contradicts' edges in MilvusGraphStorage and
        adds 'conflict:unresolved' tag to both memories.
        """
        try:
            graph = await self._get_graph_storage()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cannot init graph storage for conflicts: %s", _sanitize_log_value(exc))
            return

        now = time.time()

        # Fetch new_hash memory once (constant across all conflicts)
        try:
            new_mem = await self.get_by_hash(new_hash)
        except Exception:  # noqa: BLE001
            new_mem = None

        # Batch-fetch all existing_hash memories to avoid N+1 queries
        existing_hashes = [c["existing_hash"] for c in conflicts]
        mem_map: Dict[str, Any] = {}
        if existing_hashes:
            try:
                fetched = await self._call_client(
                    "get",
                    collection_name=self.collection_name,
                    ids=existing_hashes,
                    output_fields=list(self._OUTPUT_FIELDS),
                )
                for row in (fetched or []):
                    m = self._entity_to_memory(row)
                    if m:
                        mem_map[m.content_hash] = m
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batch fetch for conflict tagging failed: %s", _sanitize_log_value(exc))

        recorded = 0
        for c in conflicts:
            existing_hash = c["existing_hash"]
            metadata = {
                "divergence": c["divergence"],
                "detected_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            }

            # Store bidirectional contradicts edge
            try:
                written = await graph.store_association(
                    source_hash=new_hash,
                    target_hash=existing_hash,
                    similarity=c["similarity"],
                    connection_types=["semantic"],
                    metadata=metadata,
                    created_at=now,
                    relationship_type="contradicts",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to store conflict edge %s↔%s: %s",
                    new_hash[:8], existing_hash[:8], _sanitize_log_value(exc),
                )
                continue

            # A refused edge writes nothing (store_association returns False,
            # e.g. a cross-store pair, #2119). A tag without an edge is never
            # listed by get_conflicts, so nothing could clear it (#2168).
            if not written:
                logger.warning(
                    "Conflict edge %s↔%s was not written; not tagging the pair",
                    new_hash[:8], existing_hash[:8],
                )
                continue
            recorded += 1

            # Tag existing memory with conflict:unresolved
            existing_mem = mem_map.get(existing_hash)
            if existing_mem and "conflict:unresolved" not in existing_mem.tags:
                try:
                    new_tags = list(existing_mem.tags) + ["conflict:unresolved"]
                    await self.update_memory_metadata(
                        content_hash=existing_hash,
                        updates={"tags": new_tags},
                        preserve_timestamps=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to tag conflict on %s: %s", existing_hash[:8], _sanitize_log_value(exc))

        # Tag new_hash once, and only when at least one edge was written.
        if recorded and new_mem and "conflict:unresolved" not in new_mem.tags:
            try:
                new_tags = list(new_mem.tags) + ["conflict:unresolved"]
                await self.update_memory_metadata(
                    content_hash=new_hash,
                    updates={"tags": new_tags},
                    preserve_timestamps=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to tag conflict on %s: %s", new_hash[:8], _sanitize_log_value(exc))

        logger.info(
            "Recorded %d of %d conflict(s) for %s", recorded, len(conflicts), new_hash[:8]
        )

    # -- conflict:unresolved cleanup (#1840 on sqlite_vec, #2169 here) --------
    #
    # A current memory keeps conflict:unresolved only while one of its
    # contradicts partners is current too. The tag is cleared right after a
    # delete or supersede that removed the last current partner, and
    # reconcile_conflict_tags() catches what that does not reach (bulk
    # deletes, direct metadata supersedes, tags written before this fix).
    # Superseded and deleted rows keep their own tags as history. Milvus has
    # no transactions, so the inline clearing is best effort, after the write.

    async def _contradicts_partners(self, content_hash: str) -> List[str]:
        """Hashes linked to ``content_hash`` by a contradicts edge, either direction.

        Raises on a failed scan, so a caller never mistakes an unreadable graph
        for "no partner left" and clears a tag that is still valid.
        """
        graph = await self._get_graph_storage()
        h = escape_expr_value(content_hash)
        rows = await graph._drain_edges(
            f'relationship_type == "contradicts" and '
            f'(source_hash == "{h}" or target_hash == "{h}")',
            ["source_hash", "target_hash"],
        )
        partners: Dict[str, None] = {}
        for row in rows:
            for key in ("source_hash", "target_hash"):
                other = row.get(key)
                if other and other != content_hash:
                    partners[other] = None
        return list(partners)

    async def _fetch_memories(self, hashes: List[str]) -> Dict[str, Memory]:
        """Read rows by id, tombstoned ones included; callers decide liveness.

        Strong consistency, because the conflict checks run right after writes.
        """
        found: Dict[str, Memory] = {}
        ids = list(dict.fromkeys(h for h in hashes if h))
        for start in range(0, len(ids), 1000):
            rows = await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=ids[start:start + 1000],
                output_fields=list(self._OUTPUT_FIELDS),
                consistency_level="Strong",
            )
            for row in rows or []:
                memory = self._entity_to_memory(row)
                if memory:
                    found[memory.content_hash] = memory
        return found

    async def _clear_stale_conflict_tags(self, hashes: List[str]) -> int:
        """Drop conflict:unresolved from current ``hashes`` with no current partner.

        Clear-only: it never adds the tag. Leaves updated_at alone, as
        _record_conflicts does. Best effort: a failed read clears nothing and a
        failed write is logged; reconcile_conflict_tags() picks either up.
        """
        cleared = 0
        for content_hash in dict.fromkeys(h for h in hashes if h):
            try:
                if await self._drop_conflict_tag(content_hash):
                    cleared += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to clear conflict tag on %s: %s",
                    _sanitize_log_value(content_hash[:8]), _sanitize_log_value(exc),
                )
        return cleared

    async def _drop_conflict_tag(self, content_hash: str) -> bool:
        """Remove conflict:unresolved from one memory if it is still stale.

        Every check is made again here, right before the write, so a decision
        taken earlier (a reconcile scan, a partner list read before a delete)
        cannot clear a tag that became valid in between. The tag list written
        back is the row's latest one minus the conflict tag, read in the same
        step as the upsert, so a tag edit made while the caller was scanning is
        kept. What remains is the read-upsert gap every Milvus metadata write
        has; there is no transaction to close it.
        """
        if not await self._conflict_tag_is_stale(content_hash):
            return False
        return await self._upsert_without_conflict_tag(content_hash)

    def _carries_live_conflict_tag(self, memory: Optional[Memory]) -> bool:
        """A current (not superseded, not deleted) memory tagged conflict:unresolved."""
        return (
            memory is not None
            and self._is_recallable_memory(memory)
            and "conflict:unresolved" in memory.tags
        )

    async def _has_current_partner(self, content_hash: str) -> bool:
        """Whether any contradicts partner of ``content_hash`` is current. Raises on a failed read."""
        partners = await self._contradicts_partners(content_hash)
        if not partners:
            return False
        # The scan can still show an edge that was just relabelled or deleted.
        graph = await self._get_graph_storage()
        edges = await graph.edges_between(
            content_hash, partners, ["source_hash", "target_hash", "relationship_type"]
        )
        linked = {
            h for edge in edges
            if edge["relationship_type"] == "contradicts"
            for h in (edge["source_hash"], edge["target_hash"])
        }
        memories = await self._fetch_memories([p for p in partners if p in linked])
        return any(self._is_recallable_memory(p) for p in memories.values())

    async def _conflict_tag_is_stale(self, content_hash: str) -> bool:
        """The memory is current, tagged, and has no current partner left."""
        memory = (await self._fetch_memories([content_hash])).get(content_hash)
        if not self._carries_live_conflict_tag(memory):
            return False
        return not await self._has_current_partner(content_hash)

    async def _upsert_without_conflict_tag(self, content_hash: str) -> bool:
        """Read the latest row and write it back without conflict:unresolved."""
        existing, row_store = await self._get_for_write(
            content_hash, None, include_embedding=True
        )
        if not self._carries_live_conflict_tag(existing):
            return False
        updates = {"tags": [t for t in existing.tags if t != "conflict:unresolved"]}
        merged, err = self._merge_updates(existing, updates)
        if merged is None:
            raise ValueError(err)
        embedding = existing.embedding or self._generate_embedding(existing.content)
        timestamps = self._compute_update_timestamps(
            existing, updates, preserve_timestamps=True
        )
        entity = self._build_update_entity(existing, merged, timestamps, embedding, row_store)
        await self._call_client("upsert", collection_name=self.collection_name, data=[entity])
        return True

    async def _clear_partner_conflict_tags(
        self, replaced: List[str], also: Tuple[str, ...] = ()
    ) -> int:
        """After ``replaced`` stopped being current, clear their partners' stale tags.

        ``also`` names rows to check as well, such as a new version that
        inherited the tag from the row it replaces.
        """
        candidates: List[str] = list(also)
        for content_hash in replaced:
            candidates.extend(await self._conflict_partners_or_none(content_hash))
        return await self._clear_stale_conflict_tags(candidates)

    async def _conflict_partners_or_none(self, content_hash: str) -> List[str]:
        """``_contradicts_partners``, or [] with a warning when the graph is unreadable.

        For cleanup callers: an unreadable graph clears nothing and leaves the
        tags to reconcile_conflict_tags().
        """
        try:
            return await self._contradicts_partners(content_hash)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Conflict partners of %s unreadable; tags left for reconcile: %s",
                _sanitize_log_value(content_hash[:8]), _sanitize_log_value(exc),
            )
            return []

    async def reconcile_conflict_tags(self, dry_run: bool = True) -> Dict[str, Any]:
        """Clear conflict:unresolved from current memories with no current partner.

        Catches what the inline cleanup does not reach: tags written before
        #2169, bulk deletes, direct metadata supersedes, and partners whose
        cleanup failed. Reads the tagged rows and every contradicts edge with
        QueryIterator, so neither stops at the 16384-row query cap (#1785).
        dry_run=True (default) only reports. Same result shape as sqlite_vec.
        """
        if not self._ensure_initialized():
            return {"supported": False}
        tagged = await self._tagged_current_memories()
        partners = await self._contradicts_map() if tagged else {}
        stale = await self._stale_conflict_hashes(tagged, partners)
        # Each row is checked again and written from its latest tags, so a row
        # edited or newly conflicting since the scan is not overwritten.
        cleared = 0 if dry_run else await self._clear_stale_conflict_tags(stale)
        return {
            "supported": True,
            "dry_run": dry_run,
            "found": len(stale),
            "cleared": cleared,
            "hashes": [content_hash[:12] for content_hash in stale[:20]],
        }

    async def _tagged_current_memories(self) -> List[Memory]:
        """Every current memory tagged conflict:unresolved, read with QueryIterator."""
        tag_filter, _ = self._tag_like_clauses(["conflict:unresolved"], joiner="or")
        rows = await self._drain_rows(tag_filter, list(self._OUTPUT_FIELDS))
        memories = (self._entity_to_memory(row) for row in rows)
        return [memory for memory in memories if self._carries_live_conflict_tag(memory)]

    async def _contradicts_map(self) -> Dict[str, set]:
        """Partners of every memory, from all contradicts edges in either direction."""
        graph = await self._get_graph_storage()
        edges = await graph._drain_edges(
            'relationship_type == "contradicts"', ["source_hash", "target_hash"],
        )
        partners: Dict[str, set] = {}
        for edge in edges:
            src, tgt = edge.get("source_hash"), edge.get("target_hash")
            if src and tgt and src != tgt:
                partners.setdefault(src, set()).add(tgt)
                partners.setdefault(tgt, set()).add(src)
        return partners

    async def _stale_conflict_hashes(
        self, tagged: List[Memory], partners: Dict[str, set]
    ) -> List[str]:
        """Hashes among ``tagged`` with no current partner in ``partners``."""
        wanted = set().union(*(partners.get(m.content_hash, set()) for m in tagged))
        fetched = await self._fetch_memories(list(wanted))
        live = {h for h, m in fetched.items() if self._is_recallable_memory(m)}
        return [
            m.content_hash for m in tagged
            if not (partners.get(m.content_hash, set()) & live)
        ]

    async def get_conflicts(self) -> List[Dict[str, Any]]:
        """Return unresolved conflict pairs from the graph collection.

        Queries the graph collection for edges with relationship_type='contradicts',
        then batch-fetches all referenced memories to avoid N+1 queries.
        """
        if not self._ensure_initialized():
            return []

        try:
            graph = await self._get_graph_storage()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cannot init graph storage for get_conflicts: %s", _sanitize_log_value(exc))
            return []

        try:
            # Query all contradicts edges. A full scan: one query() stops at
            # 16384 rows without saying so (#1785).
            rows = await graph._drain_edges(
                'relationship_type == "contradicts"',
                ["source_hash", "target_hash", "similarity", "metadata"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to query conflict edges: %s", _sanitize_log_value(exc))
            return []

        if not rows:
            return []

        # Deduplicate and collect all unique hashes
        pair_rows: List[Dict[str, Any]] = []
        all_hashes: set = set()
        seen: set = set()

        for row in rows:
            src = row.get("source_hash", "")
            tgt = row.get("target_hash", "")
            pair_key = tuple(sorted([src, tgt]))
            if pair_key in seen:
                continue
            seen.add(pair_key)
            pair_rows.append(row)
            if src:
                all_hashes.add(src)
            if tgt:
                all_hashes.add(tgt)

        # Batch-fetch all memories in one call to avoid N+1 queries
        mem_map: Dict[str, Any] = {}
        if all_hashes:
            try:
                fetched = await self._call_client(
                    "get",
                    collection_name=self.collection_name,
                    ids=list(all_hashes),
                    output_fields=list(self._OUTPUT_FIELDS),
                )
                for r in (fetched or []):
                    m = self._entity_to_memory(r)
                    if m:
                        mem_map[m.content_hash] = m
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batch fetch for get_conflicts failed: %s", _sanitize_log_value(exc))
                return []

        results: List[Dict[str, Any]] = []
        for row in pair_rows:
            src = row.get("source_hash", "")
            tgt = row.get("target_hash", "")
            mem_a = mem_map.get(src)
            mem_b = mem_map.get(tgt)
            if not mem_a or not mem_b:
                continue
            # A superseded or soft-deleted side is no longer a current fact, as
            # sqlite_vec's query requires of both sides. Listing the pair would
            # invite a resolve that rewrites the loser's superseded_by and so
            # breaks its version chain (#2169).
            if not (self._is_recallable_memory(mem_a) and self._is_recallable_memory(mem_b)):
                continue
            if (
                "conflict:unresolved" not in mem_a.tags
                and "conflict:unresolved" not in mem_b.tags
            ):
                continue

            meta_raw = row.get("metadata", "{}")
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw

            results.append({
                "hash_a": src,
                "hash_b": tgt,
                "content_a": mem_a.content,
                "content_b": mem_b.content,
                "similarity": row.get("similarity", 0.0),
                "divergence": meta.get("divergence"),
                "detected_at": meta.get("detected_at"),
            })

        return results

    async def reference_candidates(self, prefix: str, store: str) -> list[str]:
        """Resolve a hex prefix among live, current rows in the requested store."""
        refused, confine = self._store_scope(store)
        if refused:
            return []
        expr = self._combine_filter(
            f'id like "{escape_expr_value(prefix)}%"', self._store_filter(confine)
        )
        rows = await self._drain_live_rows(expr, ["id"])
        return [row["id"] for row in rows if not self._row_is_superseded(row)][:2]

    async def apply_reference(
        self, old: str, new: str, store: str, reference: dict
    ) -> bool:
        """Serialize explicit replacements with versioned and semantic writes."""
        async with self._versioned_lineage_lock():
            for key in (old, new):
                memory = await self.get_by_hash(key, store=store)
                if not memory or (memory.metadata or {}).get("superseded_by"):
                    return False
            if reference["scope"] == "partial":
                graph = await self._get_graph_storage()
                return await graph.store_association(
                    old, new, 1.0, ["explicit"], metadata=reference,
                    relationship_type="partially_superseded_by",
                )
            linked, _ = await self.update_memory_metadata(
                old, {"metadata": {"superseded_by": new}},
                preserve_timestamps=True, store=store,
            )
            if linked:
                await self._clear_partner_conflict_tags([old], also=(new,))
            return linked

    async def partial_references(
        self, hashes: set[str], store: Optional[str]
    ) -> list[dict]:
        """Batch outgoing corrections for a search page."""
        graph = await self._get_graph_storage()
        return await graph._query_edges(
            "source_hash", hashes, ["partially_superseded_by"], store
        )

    async def dismiss_conflict(self, hash_a: str, hash_b: str) -> Tuple[bool, str]:
        """Dismiss a conflict that is not one: keep both memories, close the pair.

        Same outcome as on sqlite_vec: the contradicts edges become ``related``
        ones that record the dismissal, and each memory loses
        conflict:unresolved unless it still contradicts another current memory.
        """
        if not self._ensure_initialized():
            return False, "Milvus storage not initialized"
        async with self._versioned_lineage_lock():
            return await self._dismiss_listed_pair(hash_a, hash_b)

    async def _dismiss_listed_pair(self, hash_a: str, hash_b: str) -> Tuple[bool, str]:
        """The body of dismiss_conflict(). The caller holds the lineage lock."""
        try:
            edges = await self._listed_conflict_edges(hash_a, hash_b)
            if not edges:
                return False, f"No unresolved conflict between {hash_a} and {hash_b}"
            graph = await self._get_graph_storage()
            await graph.relabel_edges(
                edges,
                "related",
                {"dismissed_from": "contradicts", "dismissed_at": time.time()},
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("dismiss_conflict error: %s", _sanitize_log_value(exc))
            return False, f"Failed to dismiss conflict: {exc}"
        message = f"Conflict dismissed: {hash_a[:8]} and {hash_b[:8]} both stay current"
        await self._clear_stale_conflict_tags([hash_a, hash_b])
        if await self._any_stale_conflict_tag([hash_a, hash_b]):
            message += (
                ". A conflict:unresolved tag could not be cleared; "
                "memory_quality maintain with dry_run=false clears it"
            )
        logger.info("%s", _sanitize_log_value(message))
        return True, message

    async def _any_stale_conflict_tag(self, hashes: List[str]) -> bool:
        """Whether a tag survived the cleanup. A failed read counts as yes."""
        try:
            for content_hash in hashes:
                if await self._conflict_tag_is_stale(content_hash):
                    return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cannot check conflict tags: %s", _sanitize_log_value(exc))
            return True
        return False

    async def _listed_conflict_edges(
        self, hash_a: str, hash_b: str
    ) -> List[Dict[str, Any]]:
        """The contradicts edges of a listed pair, else []. Raises on a failed read."""
        memories = await self._fetch_memories([hash_a, hash_b])
        current = [m for m in memories.values() if self._is_recallable_memory(m)]
        tagged = any("conflict:unresolved" in m.tags for m in current)
        if len(current) != 2 or not tagged:
            return []
        graph = await self._get_graph_storage()
        edges = await graph.edges_between(hash_a, [hash_b])
        return [e for e in edges if e["relationship_type"] == "contradicts"]

    async def resolve_conflict(
        self, winner_hash: str, loser_hash: str, only_if_open: bool = False
    ) -> Tuple[bool, str]:
        """Resolve a conflict: mark loser as superseded, boost winner.

        - Loser gets metadata 'superseded_by' = winner_hash
        - Winner gets quality_score boosted to max(current, 0.8)
        - The loser's 'conflict:unresolved' tag is removed. The winner keeps
          it while it still contradicts another current memory, and the
          loser's other partners lose it once they have none left, as on
          sqlite_vec (#1840, #2169)
        - The contradicts edge is deleted from the graph

        With only_if_open a pair that is no longer listed is left alone and the
        message is CONFLICT_CHANGED. The lineage lock keeps a dismissal in this
        process out between the check and the writes. Milvus has no transaction,
        so another process on the same server can still get in between.
        """
        if not self._ensure_initialized():
            return False, "Milvus storage not initialized"
        async with self._versioned_lineage_lock():
            if only_if_open:
                try:
                    if not await self._listed_conflict_edges(winner_hash, loser_hash):
                        return False, CONFLICT_CHANGED
                except Exception as exc:  # noqa: BLE001
                    return False, f"Failed to check the conflict: {exc}"
            return await self._supersede_loser(winner_hash, loser_hash)

    async def _supersede_loser(
        self, winner_hash: str, loser_hash: str
    ) -> Tuple[bool, str]:
        """The writes of resolve_conflict(). The caller holds the lineage lock."""
        # Verify both exist
        winner = await self.get_by_hash(winner_hash)
        loser = await self.get_by_hash(loser_hash)
        if not winner:
            return False, f"Winner memory {winner_hash} not found"
        if not loser:
            return False, f"Loser memory {loser_hash} not found"

        # Mark loser as superseded
        loser_tags = [t for t in loser.tags if t != "conflict:unresolved"]
        error = await self._write_resolved(
            "loser", loser, {"superseded_by": winner_hash}, tags=loser_tags
        )
        if error:
            return False, error

        # Boost winner confidence / quality
        quality = max((winner.metadata or {}).get("quality_score", 0.5), 0.8)
        error = await self._write_resolved(
            "winner", winner, {"quality_score": quality}
        )
        if error:
            return False, error

        await self._delete_conflict_edge(winner_hash, loser_hash)

        # With the edge gone, the winner keeps the tag only for another current
        # partner; the loser's other partners are checked the same way.
        await self._clear_partner_conflict_tags([loser_hash], also=(winner_hash,))

        logger.info(
            "Conflict resolved: %s wins over %s", winner_hash[:8], loser_hash[:8]
        )
        return True, f"Conflict resolved: {winner_hash[:8]} supersedes {loser_hash[:8]}"

    async def _write_resolved(
        self, role: str, memory: Memory, metadata: Dict[str, Any], **updates: Any
    ) -> Optional[str]:
        """Write one side of a resolve. Returns the failure text, or None."""
        updates["metadata"] = {**(memory.metadata or {}), **metadata}
        try:
            ok, msg = await self.update_memory_metadata(
                content_hash=memory.content_hash,
                updates=updates,
                preserve_timestamps=True,
            )
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, str(exc)
        return None if ok else f"Failed to update {role}: {msg}"

    async def _delete_conflict_edge(self, winner_hash: str, loser_hash: str) -> None:
        """Remove the pair's edges after a resolve. A failure is only logged."""
        try:
            graph = await self._get_graph_storage()
            await graph.delete_association(winner_hash, loser_hash)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to delete conflict edge (non-fatal): %s",
                _sanitize_log_value(exc),
            )

    # -- Semantic dedup ------------------------------------------------------

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors (pure Python)."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _semantic_dedup_filter(self, cutoff: float, store: str) -> Optional[str]:
        """Recent-memory dedup filter, or ``None`` when the store is refused."""
        refused, confine = self._store_scope(store)
        if refused:
            return None
        filter_expr = f"created_at >= {cutoff}"
        if confine is not None:
            filter_expr += f' and store == "{escape_expr_value(confine)}"'
        return filter_expr

    def _row_outside_dedup_store(self, row: Dict[str, Any], store: Optional[str]) -> bool:
        """True when a candidate belongs to a different store than the write."""
        if not store:
            return False
        refused, confine = self._store_scope(store)
        if refused:
            return True
        if confine is None:
            return False
        return self._row_store(row) != confine

    async def _check_semantic_duplicate(
        self,
        content: str,
        time_window_hours: int,
        similarity_threshold: float,
        current_only: bool = False,
        exclude_original_hash: Optional[str] = None,
        store: str = "default",
    ) -> Tuple[bool, Optional[str]]:
        """Look for a recently stored memory that is semantically similar.

        Returns ``(is_duplicate, existing_hash)``. A ``SemanticMatch`` also
        carries the cosine and the matched text. ``current_only`` skips rows
        that are already superseded and keeps the closest remaining hit, so a
        supersede does not re-point history. The default leaves the first hit
        at or above the threshold, which is the reject-mode behaviour.

        Uses ``query()`` (brute-force scan) instead of ``search()`` (ANN) to
        guarantee visibility of data in growing segments on Milvus Lite.  ANN
        search may not find freshly inserted records whose segment has not yet
        been sealed/indexed — see GitHub issue #938.

        The query fetches recent memories with their vectors, then computes
        cosine similarity on the client side.
        """
        if not self._ensure_initialized():
            return False, None

        cutoff = time.time() - time_window_hours * 3600
        try:
            embedding = self._generate_embedding(content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic dedup skipped — embedding failed: %s", _sanitize_log_value(exc))
            return False, None

        try:
            filter_expr = self._semantic_dedup_filter(cutoff, store)
            if filter_expr is None:
                return SemanticMatch(False, None)
            rows = await self._dedup_candidate_rows(filter_expr, exhaustive=current_only)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic dedup query failed: %s", _sanitize_log_value(exc))
            return False, None

        if not rows:
            return False, None

        # Pre-compute query embedding norm once — it is constant across all candidates.
        norm_embedding = math.sqrt(sum(x * x for x in embedding))
        if norm_embedding == 0:
            return False, None

        return self._choose_semantic_hit(
            rows, embedding, norm_embedding, similarity_threshold, current_only,
            exclude_original_hash=exclude_original_hash,
            store=store,
        )

    _DEDUP_SAMPLE_LIMIT = 50

    async def _dedup_candidate_rows(self, filter_expr: str, exhaustive: bool) -> List[Dict[str, Any]]:
        """Rows inside the dedup window that may match the new write.

        Reject mode keeps the historical 50-row sample: any hit over the
        threshold refuses the write. Supersede mode must pick the closest
        live memory, and the query neither ranks by similarity nor skips
        deleted or superseded rows, so it reads every row in the window.
        """
        fields = self._row_fields(("id", "vector", "created_at", "content", "metadata"))
        if not exhaustive:
            return await self._call_client(
                "query",
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=fields,
                limit=self._DEDUP_SAMPLE_LIMIT,
                consistency_level="Strong",
            )
        return await self._scan_dedup_rows(filter_expr, fields)

    async def _scan_dedup_rows(self, filter_expr: str, fields: List[str]) -> List[Dict[str, Any]]:
        """Every row matching ``filter_expr`` via ``QueryIterator``."""
        async with self._write_lock:
            if self.client is None:
                raise RuntimeError("MilvusMemoryStorage was not initialized")
            return await self._scan_with_lite_retry(
                self._drain_dedup_rows, filter_expr, fields,
            )

    def _drain_dedup_rows(self, filter_expr: str, fields: List[str]) -> List[Dict[str, Any]]:
        """Sync drain of the dedup window, deduplicated by ``id``."""
        assert self.client is not None
        iterator = self.client.query_iterator(
            collection_name=self.collection_name,
            filter=filter_expr,
            output_fields=list(fields),
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        seen_ids: set = set()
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
            except Exception:  # noqa: BLE001 — teardown must not raise
                pass
        return rows

    @staticmethod
    def _row_cosine(row: Dict[str, Any], embedding: List[float], norm_embedding: float) -> Optional[float]:
        """Cosine similarity of one query row, or None when either vector is empty."""
        row_vec = row.get("vector")
        if not row_vec or norm_embedding == 0:
            return None
        norm_row = math.sqrt(sum(x * x for x in row_vec))
        if norm_row == 0:
            return None
        dot = sum(x * y for x, y in zip(embedding, row_vec))
        return dot / (norm_embedding * norm_row)

    def _supersede_target_excluded(self, row: Dict[str, Any], exclude_original_hash: Optional[str]) -> bool:
        """True when this row must not be the memory a supersede replaces.

        Already-superseded rows stay history. Chunks that share
        ``original_hash`` are siblings of the write in progress.
        """
        if self._row_is_superseded(row):
            return True
        if not exclude_original_hash:
            return False
        raw = row.get("metadata", "")
        metadata = raw if isinstance(raw, dict) else _safe_json_loads(raw or "", "milvus_dedup_sibling")
        return metadata.get("original_hash") == exclude_original_hash

    def _scored_dedup_rows(
        self,
        rows: List[Dict[str, Any]],
        embedding: List[float],
        norm_embedding: float,
        similarity_threshold: float,
        current_only: bool,
        exclude_original_hash: Optional[str] = None,
        store: Optional[str] = None,
    ):
        """Rows at or above the dedup threshold.

        Soft-deleted rows are never a match: sqlite-vec already excludes
        ``deleted_at``, and ``get_by_hash`` hides them here. A deleted hit
        would reject a new write, or supersede it and then roll the new row
        back when the link recheck cannot see the tombstone. Superseded rows
        are skipped only in supersede mode, which replaces the live fact.
        Chunks of the same split write share ``original_hash`` and are not
        supersede targets for each other.
        """
        scored = []
        for row in rows:
            if not self._row_is_live(row):
                continue
            if self._row_outside_dedup_store(row, store):
                continue
            if current_only and self._supersede_target_excluded(row, exclude_original_hash):
                continue
            similarity = self._row_cosine(row, embedding, norm_embedding)
            if similarity is None or similarity < similarity_threshold:
                continue
            scored.append((similarity, row))
        return scored

    def _choose_semantic_hit(
        self,
        rows: List[Dict[str, Any]],
        embedding: List[float],
        norm_embedding: float,
        similarity_threshold: float,
        current_only: bool,
        exclude_original_hash: Optional[str] = None,
        store: Optional[str] = None,
    ) -> SemanticMatch:
        """Pick the dedup hit. Reject mode keeps the first row over the threshold."""
        scored = self._scored_dedup_rows(
            rows, embedding, norm_embedding, similarity_threshold, current_only,
            exclude_original_hash=exclude_original_hash,
            store=store,
        )
        if not scored:
            return SemanticMatch(False, None)
        if not current_only:
            similarity, row = scored[0]
            return SemanticMatch(True, row.get("id"), similarity, row.get("content"))
        similarity, row = max(scored, key=lambda item: item[0])
        return SemanticMatch(True, row.get("id"), similarity, row.get("content"))

    async def _semantic_dedup_verdict(self, memory: Memory, store: str = "default"):
        """Reject, supersede, or proceed for one Milvus ``store()``."""
        mode = getattr(self, "semantic_dedup_mode", "reject")
        cutoff = getattr(self, "semantic_dedup_near_identical_threshold", NEAR_IDENTICAL_DEFAULT)
        exclude_original_hash = chunk_family_hash(memory.metadata, mode)
        result = await self._check_semantic_duplicate(
            memory.content,
            time_window_hours=self.semantic_dedup_time_window,
            similarity_threshold=self.semantic_dedup_threshold,
            current_only=(mode == "supersede"),
            exclude_original_hash=exclude_original_hash,
            store=store,
        )
        is_duplicate, existing_hash = result[0], result[1]
        matched = getattr(result, "matched_content", None)
        if is_duplicate and existing_hash and matched is None:
            existing = await self.get_by_hash(existing_hash, store=store)
            matched = existing.content if existing is not None else None
        return verdict_for_match(
            mode=mode,
            near_identical_threshold=cutoff,
            is_duplicate=bool(is_duplicate),
            existing_hash=existing_hash,
            similarity=getattr(result, "similarity", None),
            matched_content=matched,
            new_content=memory.content,
        )

    def _versioned_lineage_lock(self) -> asyncio.Lock:
        """The in-process lock ``update_memory_versioned`` already uses.

        Semantic supersede shares it so a versioned update and a dedup
        supersede cannot both claim the same current row.
        """
        lock = getattr(self, "_versioned_update_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._versioned_update_lock = lock
        return lock

    async def _link_semantic_supersede(
        self, old_hash: str, new_hash: str, store: str = "default"
    ) -> bool:
        """Mark ``old_hash`` superseded by ``new_hash`` if it is still current.

        ``update_memory_metadata`` upserts ``superseded_by`` with no
        compare-and-swap. Two stores can both match the same row and both
        insert before either links. The versioned-update lock plus a recheck
        makes the second link fail closed: it does not overwrite
        ``superseded_by``, and the caller drops the new row.
        """
        async with self._versioned_lineage_lock():
            return await self._link_semantic_supersede_locked(old_hash, new_hash, store)

    async def _link_semantic_supersede_locked(
        self, old_hash: str, new_hash: str, store: str = "default"
    ) -> bool:
        """``_link_semantic_supersede`` body. Caller holds the versioned-update lock.

        A row already superseded by ``new_hash`` counts as linked. Two saves
        of the same updated text insert the same hash, so the second one
        finds its own replacement already in place. Reporting that as a
        failure would make the caller delete the row the old memory now
        points to.
        """
        existing = await self.get_by_hash(old_hash, store=store)
        if existing is None:
            logger.debug(
                "semantic supersede skipped for %s: no longer current",
                _sanitize_log_value(old_hash[:8]),
            )
            return False
        superseded_by = (existing.metadata or {}).get("superseded_by")
        if superseded_by == new_hash:
            logger.debug(
                "semantic supersede of %s already points at %s",
                _sanitize_log_value(old_hash[:8]),
                _sanitize_log_value(new_hash[:8]),
            )
            return True
        if superseded_by is not None:
            logger.debug(
                "semantic supersede skipped for %s: no longer current",
                _sanitize_log_value(old_hash[:8]),
            )
            return False
        return await self._write_semantic_supersede(old_hash, new_hash, store)

    async def _is_superseded_by(
        self, old_hash: str, new_hash: str, store: str = "default"
    ) -> Optional[bool]:
        """Whether ``old_hash`` names ``new_hash`` as its replacement; None if unknown."""
        try:
            existing = await self.get_by_hash(old_hash, store=store)
        except Exception as exc:  # noqa: BLE001 — an unknown link keeps the row
            logger.warning(
                "semantic supersede recheck failed for %s: %s",
                _sanitize_log_value(old_hash[:8]),
                _sanitize_log_value(exc),
            )
            return None
        return (
            existing is not None
            and (existing.metadata or {}).get("superseded_by") == new_hash
        )

    async def _write_semantic_supersede(
        self, old_hash: str, new_hash: str, store: str = "default"
    ) -> bool:
        """Upsert the lineage keys. Caller holds the versioned-update lock."""
        updates = {
            "metadata": {
                "superseded_by": new_hash,
                "evolution_reason": SUPERSEDE_REASON,
            }
        }
        try:
            linked, link_message = await self.update_memory_metadata(
                old_hash, updates, preserve_timestamps=True, store=store,
            )
        except Exception as exc:  # noqa: BLE001 — caller rolls the new row back
            logger.error(
                "semantic supersede link failed for %s: %s",
                _sanitize_log_value(old_hash[:8]),
                _sanitize_log_value(exc),
            )
            return False
        if not linked:
            logger.error(
                "semantic supersede link failed for %s: %s",
                _sanitize_log_value(old_hash[:8]),
                _sanitize_log_value(link_message),
            )
            return False
        # Same cleanup as a versioned update (#2169, as #1840).
        await self._clear_partner_conflict_tags([old_hash], also=(new_hash,))
        return True

    async def _semantic_dedup_gate(
        self, memory: Memory, store: str, skip_semantic_dedup: bool
    ):
        """Return ``(reject_message, supersede_hash)``. Either value may be None."""
        if not self.semantic_dedup_enabled or skip_semantic_dedup:
            return None, None
        verdict = await self._semantic_dedup_verdict(memory, store)
        if verdict.reject_message is not None:
            return verdict.reject_message, None
        return None, verdict.supersede_hash

    async def _commit_semantic_supersede(
        self, old_hash: Optional[str], new_hash: str, store: str = "default"
    ):
        """Link the lineage, or return the ``(False, message)`` store() should use."""
        if not old_hash:
            return None
        async with self._versioned_lineage_lock():
            return await self._commit_semantic_supersede_locked(old_hash, new_hash, store)

    async def _commit_semantic_supersede_locked(
        self, old_hash: str, new_hash: str, store: str = "default"
    ):
        """``_commit_semantic_supersede`` body. Caller holds the versioned-update lock.

        The row is only deleted when the old memory does not point at it.
        Another process can link the same hash between the failed link and
        the delete, so the link is read again first.
        """
        linked = await self._link_semantic_supersede_locked(old_hash, new_hash, store)
        if linked:
            return None
        relinked = await self._is_superseded_by(old_hash, new_hash, store)
        if relinked:
            return None
        if relinked is None:
            return supersede_rollback_result(old_hash, False)
        removed = await self._cleanup_unlinked_version(new_hash)
        return supersede_rollback_result(old_hash, removed)

    async def _insert_and_supersede(
        self, entity: Dict[str, Any], old_hash: str, new_hash: str, store: str
    ):
        """Insert a superseding row and link it, one save at a time.

        Two saves of the same updated text in this process would otherwise
        both pass the exact-hash check and insert the same id twice. Under
        the lock the second save sees the first row and is an exact duplicate.
        Returns ``(False, message)`` on failure, else None.
        """
        async with self._versioned_lineage_lock():
            if await self.get_by_hash(new_hash) is not None:
                return False, "Duplicate content detected (exact match)"
            await self._call_client(
                "insert",
                collection_name=self.collection_name,
                data=[entity],
            )
            logger.info("Stored memory %s", _sanitize_log_value(new_hash))
            return await self._commit_semantic_supersede_locked(old_hash, new_hash, store)

    # -- Store ---------------------------------------------------------------

    async def store(self, memory: Memory, skip_semantic_dedup: bool = False, store: str = "default",
                    recreate: Optional[bool] = None) -> Tuple[bool, str]:
        # `recreate` accepted for BaseStorage parity (#1560) and intentionally unused:
        # Milvus keeps no tombstones / sync event log, so there is no delete to refuse.
        # `store` is written to the row's scalar field when the collection
        # has one (#1879); a legacy collection has nowhere to keep it. Scoped
        # read paths either filter on that field or fail closed (#1958).
        # Explicit invariant log: if this ever reports True, something
        # outside ``close()`` has nulled out the client and that is a bug.
        logger.debug("store() entry — self.client is None: %r", self.client is None)
        if not self._ensure_initialized():
            return False, "Milvus storage not initialized"

        try:
            existing = await self.get_by_hash(memory.content_hash)
            if existing is not None:
                return False, "Duplicate content detected (exact match)"

            rejection, supersede_hash = await self._semantic_dedup_gate(
                memory, store, skip_semantic_dedup
            )
            if rejection is not None:
                return False, rejection

            # ``update_memory_versioned`` embeds the new content before it
            # reads the old row, so the call does not sit between that read
            # and the write (#1966).
            embedding = _precomputed_store_vector.get()
            if embedding is None:
                try:
                    embedding = self._generate_embedding(memory.content)
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "Failed to embed memory %s: %s",
                        _sanitize_log_value(memory.content_hash), _sanitize_log_value(exc),
                    )
                    return False, f"Failed to generate embedding: {exc}"

            entity = self._memory_to_entity(memory, embedding, store)

            if supersede_hash:
                failed = await self._insert_and_supersede(
                    entity, supersede_hash, memory.content_hash, store
                )
                if failed is not None:
                    return failed
            else:
                await self._call_client(
                    "insert",
                    collection_name=self.collection_name,
                    data=[entity],
                )
                logger.info("Stored memory %s", _sanitize_log_value(memory.content_hash))

            # --- Conflict detection (post-commit) ---
            try:
                conflict_infos = await self._detect_conflicts(
                    memory.content_hash,
                    memory.content,
                    embedding,
                    supersede_hash or _versioned_conflict_exclusion.get(),
                    store=store,
                )
                if conflict_infos:
                    await self._record_conflicts(memory.content_hash, conflict_infos)
                    conflict_msg = f" {len(conflict_infos)} conflict(s) detected."
                else:
                    conflict_msg = ""
            except Exception as e:  # noqa: BLE001 — conflict detection is best-effort
                logger.warning("Conflict detection failed (non-fatal): %s", _sanitize_log_value(e))
                conflict_msg = ""

            message = f"Memory stored successfully{conflict_msg}"
            return True, annotate_store_message(message, supersede_hash)

        except Exception as exc:  # noqa: BLE001 — contract requires (bool, str) not a raise
            logger.error(
                "Failed to store memory: %s\n%s",
                _sanitize_log_value(exc),
                _sanitize_log_value(traceback.format_exc()),
            )
            return False, f"Failed to store memory: {exc}"

    async def _prepare_batch_entity(
        self, memory: Memory, store: Optional[str] = "default"
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Build a single batch entity or return a failure message for it."""
        try:
            existing = await self.get_by_hash(memory.content_hash)
            if existing is not None:
                return None, "Duplicate content detected (exact match)"
            embedding = self._generate_embedding(memory.content)
        except Exception as exc:  # noqa: BLE001 — report per-item, don't abort the batch
            return None, f"Failed to prepare memory: {exc}"
        return self._memory_to_entity(memory, embedding, store), None

    async def _flush_batch_insert(
        self,
        results: List[Tuple[bool, str]],
        to_insert: List[Dict[str, Any]],
        insert_indices: List[int],
    ) -> None:
        """Commit a prepared batch and update ``results`` in place."""
        if not to_insert:
            return
        try:
            await self._call_client(
                "insert",
                collection_name=self.collection_name,
                data=to_insert,
            )
            outcome = (True, "Memory stored successfully")
        except Exception as exc:  # noqa: BLE001 — whole batch failed
            logger.error("Milvus batch insert failed: %s", _sanitize_log_value(exc))
            outcome = (False, f"Failed to store memory: {exc}")
        for idx in insert_indices:
            results[idx] = outcome

    async def store_batch(
        self, memories: List[Memory], store: str = "default", recreate: Optional[bool] = None
    ) -> List[Tuple[bool, str]]:
        # `recreate` accepted for BaseStorage parity (#1560), unused — see store().
        # `store` is written as in store().
        if not memories:
            return []
        if not self._ensure_initialized():
            return [(False, "Milvus storage not initialized")] * len(memories)

        results: List[Tuple[bool, str]] = [(False, "not processed")] * len(memories)
        to_insert: List[Dict[str, Any]] = []
        insert_indices: List[int] = []

        for idx, memory in enumerate(memories):
            entity, err = await self._prepare_batch_entity(memory, store)
            if entity is None:
                results[idx] = (False, err or "Failed to prepare memory")
            else:
                to_insert.append(entity)
                insert_indices.append(idx)

        await self._flush_batch_insert(results, to_insert, insert_indices)
        return results

    # -- Retrieve ------------------------------------------------------------

    def _build_tag_filter(
        self, tags: Optional[List[str]]
    ) -> Tuple[str, bool]:
        """Prepare a tag-based filter for ``retrieve``.

        Returns ``(filter_expression, ok)``. ``ok=False`` means the caller
        must short-circuit to an empty result list (tags were supplied but
        all rejected).
        """
        if not tags:
            return "", True
        if len(tags) > _MAX_TAGS_FOR_SEARCH:
            logger.warning(
                "Too many tags (%s), truncating to %s",
                _sanitize_log_value(len(tags)), _MAX_TAGS_FOR_SEARCH,
            )
            tags = tags[:_MAX_TAGS_FOR_SEARCH]
        tag_filter, matched = self._tag_like_clauses(tags, joiner="or")
        if not matched:
            logger.warning("Tag filter had no valid tags; returning empty.")
            return "", False
        return tag_filter, True

    def _hit_to_row(self, hit: Any) -> Dict[str, Any]:
        """Flatten a MilvusClient search hit into a plain row dict.

        Different pymilvus versions return output_fields inlined on the hit,
        or nested under an ``entity`` key. Handle both consistently. Hits are
        plain dicts on some versions and ``pymilvus.client.search_result.Hit``
        objects on others (2.5+), so duck-type the mapping access — an
        isinstance(dict) check silently drops every field except ``id``.
        """
        get = getattr(hit, "get", None)
        if get is None:
            return {}
        entity = get("entity")
        row = dict(entity) if entity else {}
        for field in self._OUTPUT_FIELDS:
            if field not in row:
                value = get(field)
                if value is not None:
                    row[field] = value
        return row

    def _hit_to_result(
        self, hit: Dict[str, Any], query: str
    ) -> Optional[MemoryQueryResult]:
        row = self._hit_to_row(hit)
        memory = self._entity_to_memory(row)
        if memory is None:
            return None
        similarity = float(hit.get("distance", 0.0))
        relevance = max(0.0, min(1.0, similarity))
        memory.record_access(query)
        return MemoryQueryResult(
            memory=memory,
            relevance_score=relevance,
            debug_info={"distance": similarity, "backend": "milvus"},
        )

    async def _run_search(
        self, query_embedding: List[float], tag_filter: str, fetch_n: int
    ) -> List[Dict[str, Any]]:
        """Execute a vector search with a tag filter, returning the raw hit list."""
        try:
            search_results = await self._call_client(
                "search",
                collection_name=self.collection_name,
                data=[query_embedding],
                anns_field="vector",
                filter=tag_filter,
                limit=fetch_n,
                output_fields=list(self._OUTPUT_FIELDS),
                search_params={"metric_type": "COSINE"},
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Milvus search failed: %s", _sanitize_log_value(exc))
            return []
        if not search_results or not search_results[0]:
            return []
        return list(search_results[0])

    async def _run_hybrid_search(
        self,
        query: str,
        query_embedding: List[float],
        tag_filter: str,
        fetch_n: int,
    ) -> List[Dict[str, Any]]:
        """Execute hybrid vector + BM25 search with RRF merging.

        Falls back to vector-only search if hybrid_search fails.
        """
        if not _HYBRID_SEARCH_AVAILABLE:
            return await self._run_search(query_embedding, tag_filter, fetch_n)

        try:
            # Dense vector ANN request
            vector_req = AnnSearchRequest(
                data=[query_embedding],
                anns_field="vector",
                param={"metric_type": "COSINE"},
                limit=fetch_n,
                expr=tag_filter if tag_filter else None,
            )

            # BM25 sparse vector request
            bm25_req = AnnSearchRequest(
                data=[query],
                anns_field="sparse_vector",
                param={"metric_type": "BM25"},
                limit=fetch_n,
                expr=tag_filter if tag_filter else None,
            )

            search_results = await self._call_client(
                "hybrid_search",
                collection_name=self.collection_name,
                reqs=[vector_req, bm25_req],
                ranker=RRFRanker(k=RRF_RANKER_K),
                limit=fetch_n,
                output_fields=list(self._OUTPUT_FIELDS),
            )

            if not search_results or not search_results[0]:
                return []

            # Deduplicate by content_hash (id field), keeping higher-ranked entry
            seen: set = set()
            deduped: List[Dict[str, Any]] = []
            for hit in search_results[0]:
                hit_id = hit.get("id") or hit.get("entity", {}).get("id")
                if hit_id and hit_id in seen:
                    continue
                if hit_id:
                    seen.add(hit_id)
                deduped.append(hit)
            return deduped

        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Hybrid search failed, falling back to vector-only: %s", _sanitize_log_value(exc),
            )
            return await self._run_search(query_embedding, tag_filter, fetch_n)

    def _embed_query(self, query: str) -> Optional[List[float]]:
        """Return an embedding for ``query`` or ``None`` on failure (logged)."""
        try:
            return self._generate_embedding(query)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to generate query embedding: %s", _sanitize_log_value(exc))
            return None

    @staticmethod
    def _retrieve_fetch_limit(n_results: int, tag_filter: str) -> int:
        # Filtered ANN under HNSW can return fewer than `limit` results when
        # the selectivity filter eliminates candidates; over-fetch 3× to
        # compensate so the caller still gets the requested number of hits.
        base = n_results * 3 if tag_filter else n_results
        return max(1, min(base, _MILVUS_MAX_LIMIT))

    def _rank_and_trim(
        self,
        hits: List[Dict[str, Any]],
        query: str,
        n_results: int,
        min_confidence: float,
    ) -> List[MemoryQueryResult]:
        results: List[MemoryQueryResult] = []
        for hit in hits:
            result = self._hit_to_result(hit, query)
            if result is not None:
                results.append(result)
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        results = results[:n_results]
        if min_confidence > 0.0:
            results = [r for r in results if r.relevance_score >= min_confidence]
        return results

    async def retrieve(
        self,
        query: str,
        n_results: int = 5,
        tags: Optional[List[str]] = None,
        min_confidence: float = 0.0,
        include_superseded: bool = False,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        store: Optional[str] = None,
        as_of: Optional[float] = None,
        memory_type: Optional[str] = None,
    ) -> List[MemoryQueryResult]:
        # `store` accepted for BaseStorage parity (multi-store, issue #133).
        # Single-collection backend — see store() for the full rationale.
        # MemoryStorage.search_memories/retrieve_with_quality_boost pass this
        # through; this backend overrides both today, but the signature has to
        # match so it stays substitutable if either override is ever dropped.
        logger.debug("retrieve() entry — self.client is None: %r", self.client is None)
        if not self._ensure_initialized():
            return []

        query_embedding = self._embed_query(query)
        if query_embedding is None:
            return []

        refused, confine_to = self._store_scope(store)
        if refused:
            return []

        tag_filter, ok = self._build_tag_filter(tags)
        if not ok:
            return []
        tag_filter = self._combine_filter(tag_filter, self._store_filter(confine_to))
        if memory_type:
            # In the search expression, so the limit counts only this type.
            tag_filter = self._combine_filter(
                tag_filter, f'memory_type == "{escape_expr_value(memory_type)}"'
            )

        fetch_n = self._retrieve_fetch_limit(n_results, tag_filter)
        if not tags and not memory_type:
            # A tag or type filter is the explicit ask for hidden types
            # (#2117). This clause removes few rows, so it does not raise the
            # over-fetch.
            tag_filter = self._combine_filter(tag_filter, self._search_visible_filter())
        if self._has_bm25:
            hits = await self._run_hybrid_search(query, query_embedding, tag_filter, fetch_n)
        else:
            hits = await self._run_search(query_embedding, tag_filter, fetch_n)

        # Rank all hits, filter superseded before trimming to preserve result count
        results = self._rank_and_trim(hits, query, len(hits), min_confidence)
        if not include_superseded:
            results = [
                r for r in results
                if not r.memory.metadata.get("superseded_by")
            ]
        # Issue #1724 follow-up: always load the replacement lineage, not only
        # when as_of is set — include_superseded status flags need it too.
        # Milvus tracks superseded_by in metadata but not the replacement
        # moment, so superseded_at stays None (conservative in as_of queries).
        for r in results:
            r.superseded_by = r.memory.metadata.get("superseded_by") or None
        # Issue #1724: best-effort point-in-time filter. Milvus tracks
        # superseded_by in metadata but not the replacement moment, so
        # superseded rows are conservatively excluded from as_of queries.
        if as_of is not None:
            results = self._post_filter_as_of(results, as_of)
        results = results[:n_results]

        # Async update last_accessed for hit memories (non-blocking)
        if results:
            hit_hashes = [r.memory.content_hash for r in results]
            asyncio.create_task(self._touch_access(hit_hashes))

        return results

    # -- Tag-based search ----------------------------------------------------

    async def search_by_tag(
        self,
        tags: List[str],
        time_start: Optional[float] = None,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """Memories carrying any of ``tags``, newest first.

        ``include_superseded=False`` hides versions replaced by a newer one,
        as the tag-search surfaces ask for (#1803, #1824). The default keeps
        every live row for maintenance callers.
        """
        if not tags or not self._ensure_initialized():
            return []

        tag_filter, matched = self._tag_like_clauses(tags, joiner="or")
        if not matched:
            return []
        time_filter = f"created_at >= {time_start}" if time_start is not None else None
        filter_expr = self._combine_filter(tag_filter, time_filter)

        return await self._query_memories(
            filter_expr=filter_expr,
            limit=None,
            sort_desc_key="created_at",
            drop_superseded=not include_superseded,
        )

    @staticmethod
    def _normalize_tag_operation(operation: str) -> str:
        op = (operation or "AND").strip().upper()
        if op not in ("AND", "OR"):
            logger.warning("Unsupported tag operation '%s'; defaulting to AND", operation)
            return "AND"
        return op

    @staticmethod
    def _time_range_filters(
        time_start: Optional[float], time_end: Optional[float]
    ) -> List[str]:
        parts: List[str] = []
        if time_start is not None:
            parts.append(f"created_at >= {time_start}")
        if time_end is not None:
            parts.append(f"created_at <= {time_end}")
        return parts

    async def search_by_tags(
        self,
        tags: List[str],
        operation: str = "AND",
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        include_pending: bool = False,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """Memories matching ``tags`` with AND/OR semantics, newest update first.

        ``include_superseded=False`` hides versions replaced by a newer one
        (#1803, #1824); the default keeps every live row.
        """
        if not tags or not self._ensure_initialized():
            return []

        op = self._normalize_tag_operation(operation)
        tag_filter, matched = self._tag_like_clauses(
            tags, joiner="and" if op == "AND" else "or"
        )
        if not matched:
            return []

        time_parts = self._time_range_filters(time_start, time_end)
        filter_expr = self._combine_filter(tag_filter, *time_parts)

        return await self._query_memories(
            filter_expr=filter_expr,
            limit=None,
            sort_desc_key="updated_at",
            drop_superseded=not include_superseded,
        )

    # -- Delete --------------------------------------------------------------

    async def delete(self, content_hash: str, store: Optional[str] = None) -> Tuple[bool, str]:
        if not self._ensure_initialized():
            return False, "Milvus storage not initialized"

        existing, row_store = await self._get_for_write(content_hash, store)
        if existing is None:
            return False, f"Memory with hash {content_hash} not found"

        # Confined, the store is part of the delete itself (#1879), so the
        # check above and the removal agree on which row goes.
        _, confine = self._store_scope(store)
        if confine is not None:
            target: Dict[str, Any] = {
                "filter": (
                    f'id == "{escape_expr_value(content_hash)}" '
                    f'and store == "{escape_expr_value(row_store)}"'
                )
            }
        else:
            target = {"ids": [content_hash]}

        try:
            result = await self._call_client(
                "delete",
                collection_name=self.collection_name,
                **target,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to delete memory %s: %s", _sanitize_log_value(content_hash), _sanitize_log_value(exc))
            return False, f"Failed to delete memory: {exc}"

        # The delete can match nothing: between the read above and this call
        # another client may have removed the row, or removed it and stored
        # the same content in a different store, which the confined filter
        # rightly leaves alone. Then nothing went, and the access record and
        # graph edges belong to the row that is there now, so they stay.
        if _deleted_rows(result) == 0:
            where = f" in store '{row_store}'" if confine is not None else ""
            logger.info(
                "Memory %s was not deleted: no row%s at delete time",
                _sanitize_log_value(content_hash), _sanitize_log_value(where),
            )
            return False, f"Memory with hash {content_hash} not found{where}"

        logger.info("Deleted memory %s", _sanitize_log_value(content_hash))
        # Clean up access tracking record
        if self._has_access_collection:
            try:
                await self._call_client(
                    "delete",
                    collection_name=self._access_collection,
                    ids=[content_hash],
                )
            except Exception:  # noqa: BLE001
                pass  # non-fatal
        # Read the conflict partners before the edges go (#2169, as #1840).
        conflict_partners = await self._conflict_partners_or_none(content_hash)
        await self._delete_graph_edges([content_hash])
        await self._clear_stale_conflict_tags(conflict_partners)
        return True, f"Successfully deleted memory {content_hash}"

    async def delete_memory(self, content_hash: str) -> bool:
        """Delete a memory by content hash (consolidation protocol).

        DreamInspiredConsolidator expects a ``delete_memory(hash) -> bool``
        method during the Compression (replace-with-summary) and Controlled
        Forgetting stages. Milvus's native ``delete()`` returns
        ``Tuple[bool, str]``; this thin proxy adapts the signature so
        consolidation does not fail with ``AttributeError``.
        """
        success, _ = await self.delete(content_hash)
        return success

    async def delete_by_tag(self, tag: str) -> Tuple[int, str]:
        if not self._ensure_initialized():
            return 0, "Milvus storage not initialized"

        tag_filter, matched = self._tag_like_clauses([tag], joiner="or")
        if not matched:
            return 0, f"No memories found with tag '{tag}'"
        return await self._delete_matching(
            tag_filter,
            f"Successfully deleted {{count}} memories with tag '{tag}'",
            any_of_tags=[tag],
        )

    async def delete_by_tags(self, tags: List[str], store: Optional[str] = None) -> Tuple[int, str, List[str]]:
        if not self._ensure_initialized():
            return 0, "Milvus storage not initialized", []
        if not tags:
            return 0, "No tags provided", []

        refused, confine_to = self._store_scope(store)
        if refused:
            return 0, f"Store-scoped delete is not supported by this collection", []

        # ``like`` is case-sensitive, so _collect_hashes compares the tags (#2399).
        hashes = await self._collect_hashes(
            self._combine_filter('tags != ""', self._store_filter(confine_to)),
            any_of_tags=tags,
        )
        if not hashes:
            return 0, f"No memories found matching any of the {len(tags)} tags", []

        deleted_hashes: List[str] = []
        try:
            for start in range(0, len(hashes), self._GET_BY_ID_CHUNK):
                chunk = hashes[start:start + self._GET_BY_ID_CHUNK]
                try:
                    await self._call_client(
                        "delete",
                        collection_name=self.collection_name,
                        ids=chunk,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "delete_by_tags failed after %d/%d memories: %s",
                        len(deleted_hashes),
                        len(hashes),
                        _sanitize_log_value(exc),
                    )
                    if deleted_hashes:
                        raise MilvusDeleteError(
                            f"Deleted {len(deleted_hashes)} of {len(hashes)} memories "
                            f"before deletion failed: {_sanitize_log_value(exc)}",
                            deleted_count=len(deleted_hashes),
                            deleted_hashes=deleted_hashes,
                        ) from exc
                    raise MilvusDeleteError(
                        f"Deletion failed: {_sanitize_log_value(exc)}",
                    ) from exc
                deleted_hashes.extend(chunk)
        finally:
            await self._delete_graph_edges(deleted_hashes)

        return (
            len(deleted_hashes),
            f"Successfully deleted {len(deleted_hashes)} memories matching {len(tags)} tag(s)",
            deleted_hashes,
        )

    async def delete_by_timeframe(
        self,
        start_date: date,
        end_date: date,
        tag: Optional[str] = None,
    ) -> Tuple[int, str]:
        if not self._ensure_initialized():
            return 0, "Milvus storage not initialized"

        start_ts = datetime.combine(start_date, datetime.min.time()).timestamp()
        end_ts = datetime.combine(end_date, datetime.max.time()).timestamp()
        time_filter = f"created_at >= {start_ts} and created_at <= {end_ts}"

        tag_filter = ""
        if tag:
            tag_filter, matched = self._tag_like_clauses([tag], joiner="or")
            if not matched:
                return 0, f"Deleted 0 memories from {start_date} to {end_date}" + (
                    f" with tag '{tag}'" if tag else ""
                )

        filter_expr = self._combine_filter(tag_filter, time_filter)
        suffix = f" with tag '{tag}'" if tag else ""
        count, _ = await self._delete_matching_parts(
            filter_expr,
            f"Deleted {{count}} memories from {start_date} to {end_date}{suffix}",
            any_of_tags=[tag] if tag else None,
        )
        return count, f"Deleted {count} memories from {start_date} to {end_date}{suffix}"

    async def count_memories_before_date(self, before_date: date) -> int:
        """Count what ``delete_before_date`` without a tag would delete."""
        if not self._ensure_initialized():
            raise RuntimeError("Milvus storage not initialized")
        before_ts = datetime.combine(before_date, datetime.min.time()).timestamp()
        return len(await self._collect_hashes(
            f"created_at < {before_ts}", require_live=True,
        ))

    async def delete_before_date(
        self,
        before_date: date,
        tag: Optional[str] = None,
    ) -> Tuple[int, str]:
        if not self._ensure_initialized():
            return 0, "Milvus storage not initialized"

        before_ts = datetime.combine(before_date, datetime.min.time()).timestamp()
        time_filter = f"created_at < {before_ts}"

        tag_filter = ""
        if tag:
            tag_filter, matched = self._tag_like_clauses([tag], joiner="or")
            if not matched:
                return 0, f"Deleted 0 memories before {before_date}" + (
                    f" with tag '{tag}'" if tag else ""
                )

        filter_expr = self._combine_filter(tag_filter, time_filter)
        suffix = f" with tag '{tag}'" if tag else ""
        count, _ = await self._delete_matching_parts(
            filter_expr,
            f"Deleted {{count}} memories before {before_date}{suffix}",
            require_live=True,
            any_of_tags=[tag] if tag else None,
        )
        return count, f"Deleted {count} memories before {before_date}{suffix}"

    async def _delete_matching(
        self,
        filter_expr: str,
        success_template: str,
        require_live: bool = False,
        any_of_tags: Optional[List[str]] = None,
        expected_count: Optional[int] = None,
    ) -> Tuple[int, str]:
        count, hashes = await self._delete_matching_parts(
            filter_expr, success_template, require_live=require_live,
            any_of_tags=any_of_tags, expected_count=expected_count,
        )
        if count > 0:
            return count, success_template.format(count=count)
        return 0, "No memories found"

    async def _delete_matching_parts(
        self,
        filter_expr: str,
        _success_template: str,
        require_live: bool = False,
        any_of_tags: Optional[List[str]] = None,
        expected_count: Optional[int] = None,
    ) -> Tuple[int, List[str]]:
        hashes = await self._collect_hashes(
            filter_expr, require_live=require_live, any_of_tags=any_of_tags,
        )
        # Checked on the ids that are about to go, before the first delete.
        if expected_count is not None and len(hashes) != expected_count:
            raise UntaggedCountChanged(expected_count, len(hashes))
        if not hashes:
            return 0, []
        deleted: List[str] = []
        try:
            for start in range(0, len(hashes), self._GET_BY_ID_CHUNK):
                chunk = hashes[start:start + self._GET_BY_ID_CHUNK]
                await self._call_client(
                    "delete",
                    collection_name=self.collection_name,
                    ids=chunk,
                )
                deleted.extend(chunk)
        finally:
            await self._delete_graph_edges(deleted)
        return len(hashes), hashes

    async def _collect_hashes(
        self,
        filter_expr: str,
        require_live: bool = False,
        any_of_tags: Optional[List[str]] = None,
    ) -> List[str]:
        """Return the ids of rows matching ``filter_expr``.

        ``any_of_tags`` re-checks, in Python, that each row really carries one
        of those tags before its id is returned for deletion. The tag filter is
        a ``like`` pattern, and Milvus has not handled escaped wildcards the
        same way in every server version (milvus-io/milvus#43864). On a read an
        over-match shows one extra row; on a delete it removes one, so the
        delete paths do not rely on the server alone (#1684). The re-check
        ignores letter case, as ``delete_memories()`` does (#2399).
        """
        output_fields = ["id"]
        if require_live:
            output_fields.append("metadata")
        if any_of_tags is not None:
            output_fields.append("tags")
        rows = await self._drain_rows(filter_expr, output_fields)
        return [
            row["id"]
            for row in rows
            if row.get("id")
            and (not require_live or self._row_is_live(row))
            and (
                any_of_tags is None
                or _matches_tag_filter(_string_to_tags(row.get("tags")), any_of_tags, "any")
            )
        ]

    # -- Reads ---------------------------------------------------------------

    async def get_by_hash(self, content_hash: str, store: Optional[str] = None) -> Optional[Memory]:
        if not self._ensure_initialized():
            return None

        refused, confine = self._store_scope(store)
        if refused:
            return None
        found = await self._fetch_live_row(content_hash)
        if found is None:
            return None
        memory, row_store = found
        # A memory in another store reads as not found, as on sqlite_vec and
        # cloudflare (#1879).
        if confine is not None and row_store != confine:
            return None
        return memory

    async def get_by_exact_content(self, content: str, store: Optional[str] = None) -> List[Memory]:
        """Case-insensitive substring match on content.

        Matches sqlite_vec's semantics (``LIKE '%...%' COLLATE NOCASE``
        ordered by ``created_at DESC``). The filter is pushed down to Milvus
        via the mirrored ``content_lower`` field so we don't fetch every row
        into Python. On legacy collections that predate ``content_lower``,
        falls back to a bounded client-side scan.
        """
        if not self._ensure_initialized():
            return []

        refused, _ = self._store_scope(store)
        if refused:
            return []

        if not self._has_content_lower:
            return await self._get_by_exact_content_fallback(content, store=store)

        needle = _escape_like(content.lower())
        if not needle:
            return []
        safe = escape_expr_value(needle)
        refused, confine_to = self._store_scope(store)
        if refused:
            return []
        filter_expr = self._combine_filter(
            f'content_lower like "%{safe}%"', self._store_filter(confine_to)
        )
        return await self._query_memories(
            filter_expr=filter_expr,
            limit=None,
            sort_desc_key="created_at",
        )

    async def _get_by_exact_content_fallback(
        self,
        content: str,
        store: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> List[Memory]:
        """Client-side scan for collections without ``content_lower`` field.

        ``store`` and ``agent_id`` are forwarded so the scan stays within the
        caller's partition and author scope (#1958, #2310).
        """
        memories = await self.get_all_memories(store=store, agent_id=agent_id)
        needle = content.lower()
        return [m for m in memories if needle in (m.content or "").lower()]

    async def get_stores(self) -> List[str]:
        """Every store that currently holds a live row (#1958 review).

        The base implementation returns ``["default"]``, which was harmless while
        ``get_all_memories(store="default")`` meant "everything". Now that it
        confines, an export walking that list would silently skip every named
        store, so the distinct ``store`` values are read from the collection.
        """
        if not self._ensure_initialized():
            return ["default"]
        if not self._has_store:
            return ["default"]
        try:
            rows = await self._drain_rows("", self._row_fields(("id", "metadata")))
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_stores failed: %s", _sanitize_log_value(exc))
            return ["default"]
        # Tombstoned rows carry no live memory, so their store is not populated
        # (review on #2133). _row_is_live reads the metadata tombstone.
        stores = {self._row_store(row) for row in rows if self._row_is_live(row)}
        return sorted(stores) if stores else ["default"]

    async def cleanup_duplicates(self) -> Tuple[int, str]:
        # With content_hash as the primary key, Milvus rejects duplicate PKs
        # at insert time (upsert replaces in place), so there is nothing to
        # clean up. Keep the method for contract compliance.
        return 0, "No duplicate memories found"

    _PROTECTED_UPDATE_KEYS = frozenset({
        "content", "content_hash", "tags", "memory_type", "metadata",
        "embedding", "created_at", "created_at_iso", "updated_at", "updated_at_iso",
    })

    def _resolve_updated_tags(
        self, existing: Memory, updates: Dict[str, Any]
    ) -> Tuple[Optional[List[str]], Optional[str]]:
        if "tags" not in updates:
            return list(existing.tags), None
        if not isinstance(updates["tags"], list):
            return None, "Tags must be provided as a list of strings"
        return list(updates["tags"]), None

    def _resolve_updated_metadata(
        self, existing: Memory, updates: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        new_metadata = dict(existing.metadata or {})
        if "metadata" in updates:
            if not isinstance(updates["metadata"], dict):
                return None, "Metadata must be provided as a dictionary"
            new_metadata.update(updates["metadata"])
        for key, value in updates.items():
            if key not in self._PROTECTED_UPDATE_KEYS:
                new_metadata[key] = value
        return new_metadata, None

    def _merge_updates(
        self, existing: Memory, updates: Dict[str, Any]
    ) -> Tuple[Optional[Tuple[List[str], Optional[str], Dict[str, Any]]], Optional[str]]:
        """Validate ``updates`` and merge them into a (tags, type, metadata) tuple.

        Returns ``(merged, None)`` on success, or ``(None, error_message)`` on
        a validation failure.
        """
        new_tags, err = self._resolve_updated_tags(existing, updates)
        if err is not None:
            return None, err
        new_type = updates.get("memory_type", existing.memory_type)
        new_metadata, err = self._resolve_updated_metadata(existing, updates)
        if err is not None:
            return None, err
        return (new_tags, new_type, new_metadata), None

    def _compute_update_timestamps(
        self, existing: Memory, updates: Dict[str, Any], preserve_timestamps: bool
    ) -> Tuple[Optional[float], Optional[str], float, str]:
        """Pick the (created_at, created_at_iso, updated_at, updated_at_iso) tuple for an upsert.

        Both ``now`` and its ISO rendering come from the same ``time.time()``
        reading, so the two representations never refer to different moments.
        """
        now = time.time()
        now_iso = self._iso_from_epoch(now)

        # Detect structural changes by comparing actual values, not just key
        # presence. This prevents consolidation's metadata-only updates (which
        # pass tags/memory_type unchanged) from incorrectly bumping updated_at.
        structural = False
        if "content" in updates and updates["content"] != existing.content:
            structural = True
        elif "tags" in updates and sorted(updates["tags"] or []) != sorted(existing.tags or []):
            structural = True
        elif "memory_type" in updates and updates["memory_type"] != existing.memory_type:
            structural = True

        if preserve_timestamps and not structural:
            updated_at = existing.updated_at if existing.updated_at is not None else now
            updated_at_iso = existing.updated_at_iso or now_iso
            return existing.created_at, existing.created_at_iso, updated_at, updated_at_iso

        if not preserve_timestamps:
            created_at = updates.get("created_at", existing.created_at)
            created_at_iso = updates.get("created_at_iso", existing.created_at_iso)
            return (
                created_at, created_at_iso,
                updates.get("updated_at", now), updates.get("updated_at_iso", now_iso),
            )

        # preserve_timestamps=True with a structural change — bump updated_at.
        return existing.created_at, existing.created_at_iso, now, now_iso

    @staticmethod
    def _summarize_updated_fields(
        updates: Dict[str, Any], protected: frozenset
    ) -> List[str]:
        summary: List[str] = []
        for key in ("tags", "memory_type"):
            if key in updates:
                summary.append(key)
        if "metadata" in updates:
            summary.append("custom_metadata")
        for key in updates:
            if key not in protected and key not in ("tags", "memory_type", "metadata"):
                summary.append(key)
        summary.append("updated_at")
        return summary

    def _build_update_entity(
        self,
        existing: Memory,
        merged: Tuple[List[str], Optional[str], Dict[str, Any]],
        timestamps: Tuple[Optional[float], Optional[str], float, str],
        embedding: List[float],
        store: str = "default",
    ) -> Dict[str, Any]:
        new_tags, new_type, new_metadata = merged
        created_at, created_at_iso, updated_at, updated_at_iso = timestamps
        # Derive a single fallback instant so missing created_at and missing
        # created_at_iso both reference the same moment.
        now = time.time()
        if created_at is None:
            created_at = now
            created_at_iso = created_at_iso or self._iso_from_epoch(now)
        else:
            created_at = float(created_at)
            created_at_iso = created_at_iso or self._iso_from_epoch(created_at)
        content = existing.content or ""
        entity: Dict[str, Any] = {
            "id": existing.content_hash,
            "vector": embedding,
            "content": content,
            "tags": _tags_to_string(new_tags),
            "memory_type": new_type or "",
            "metadata": json.dumps(new_metadata),
            "created_at": created_at,
            "updated_at": float(updated_at),
            "created_at_iso": created_at_iso,
            "updated_at_iso": updated_at_iso,
        }
        if self._has_content_lower:
            entity["content_lower"] = content.lower()
        if self._has_store:
            # ``upsert`` replaces the whole row: without the row's own store
            # the field would fall back to "default" (#1879).
            entity["store"] = store
        if self._has_agent_id:
            # Keep the scalar in step with the merged metadata on every
            # full-row upsert; tag-only attribution stays in ``tags`` (#2310).
            entity["agent_id"] = self._materialized_agent_id(new_metadata)
        return entity

    async def update_memory_metadata(
        self,
        content_hash: str,
        updates: Dict[str, Any],
        preserve_timestamps: bool = True,
        store: Optional[str] = None,
        if_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        if if_metadata is not None:
            # Never apply a conditional update unconditionally (#2269).
            return False, UNSUPPORTED_MESSAGE
        if not self._ensure_initialized():
            return False, "Milvus storage not initialized"

        existing, row_store = await self._get_for_write(
            content_hash, store, include_embedding=True
        )
        if existing is None:
            return False, f"Memory with hash {content_hash} not found"

        merged, err = self._merge_updates(existing, updates)
        if merged is None:
            return False, err  # type: ignore[return-value]

        timestamps = self._compute_update_timestamps(existing, updates, preserve_timestamps)

        # The content does not change here, so neither does its vector: write
        # the stored one back, as mark_superseded_batch does, and keep the
        # embedding call out of the read-upsert window (#1966). A row whose
        # vector did not come back is re-embedded.
        embedding = existing.embedding
        if not embedding:
            try:
                embedding = self._generate_embedding(existing.content)
            except Exception as exc:  # noqa: BLE001
                return False, f"Failed to generate embedding for upsert: {exc}"

        entity = self._build_update_entity(existing, merged, timestamps, embedding, row_store)

        try:
            await self._call_client(
                "upsert",
                collection_name=self.collection_name,
                data=[entity],
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"Error updating memory metadata: {exc}"

        summary = self._summarize_updated_fields(updates, self._PROTECTED_UPDATE_KEYS)
        return True, f"Updated fields: {', '.join(summary)}"

    # -- update_memory / update_memories_batch --------------------------------

    async def update_memory(self, memory: Memory) -> bool:
        """Update an existing memory using Milvus native upsert.

        Delegates to ``update_memory_metadata`` to reuse validation
        (via ``_merge_updates``), timestamp handling, and entity construction.
        Passes ``preserve_timestamps=False`` so ``updated_at`` is refreshed.
        """
        if not self._ensure_initialized():
            return False

        updates = {
            "tags": memory.tags,
            "memory_type": memory.memory_type,
            "metadata": memory.metadata,
        }
        success, _ = await self.update_memory_metadata(
            memory.content_hash, updates, preserve_timestamps=False
        )
        return success

    async def _is_current_or_versioned_ancestor(
        self, candidate_hash: str, current_hash: str, store: str
    ) -> bool:
        """Return whether a row is the current version or one of its ancestors."""
        visited = set()
        while candidate_hash not in visited:
            if candidate_hash == current_hash:
                return True
            visited.add(candidate_hash)
            candidate = await self.get_by_hash(candidate_hash, store=store)
            if candidate is None:
                return False
            successor = (candidate.metadata or {}).get("superseded_by")
            if successor == current_hash:
                return True
            if not isinstance(successor, str):
                return False
            candidate_hash = successor
        return False

    async def update_memory_versioned(
        self,
        content_hash: str,
        new_content: str,
        new_tags: Optional[List[str]] = None,
        new_memory_type: Optional[str] = None,
        reason: Optional[str] = None,
        store: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Non-destructive versioned update: store a new revision, supersede the old.

        Matches the sqlite_vec contract — the original memory is kept and
        annotated with ``superseded_by`` rather than overwritten, so
        ``memory_update`` with a versioned update works on this backend.
        """
        if not self._ensure_initialized():
            return False, "Milvus storage not initialized", None

        try:
            lock = getattr(self, "_versioned_update_lock", None)
            if lock is None:
                lock = asyncio.Lock()
                self._versioned_update_lock = lock

            async with lock:
                # The new content is known before the old row is read, so its
                # vector is computed here and not between the read and the
                # writes below (#1966).
                try:
                    new_embedding = self._generate_embedding(new_content)
                except Exception as exc:  # noqa: BLE001
                    return False, f"Failed to generate embedding: {exc}", None

                existing, row_store = await self._get_for_write(content_hash, store)
                if existing is None:
                    return False, f"Memory {content_hash} not found", None
                if (existing.metadata or {}).get("superseded_by") is not None:
                    return False, f"Memory {content_hash} is no longer current", None

                resolved_tags = (
                    list(new_tags) if new_tags is not None else list(existing.tags or [])
                )
                # Caller-supplied type is coerced, inherited type kept as stored.
                resolved_type = (
                    coerce_memory_type(new_memory_type) if new_memory_type is not None
                    else existing.memory_type
                )

                # The new version inherits the old row's custom metadata; lineage
                # keys stay on the old row only (#1408, same rule as sqlite_vec).
                inherited_metadata = dict(existing.metadata or {})
                inherited_metadata.pop("superseded_by", None)
                inherited_metadata.pop("evolution_reason", None)

                new_hash = generate_content_hash(new_content)
                salt = 0
                while True:
                    new_memory = Memory(
                        content=new_content,
                        content_hash=new_hash,
                        tags=resolved_tags,
                        memory_type=resolved_type,
                        metadata=inherited_metadata,
                    )
                    with (
                        _exclude_versioned_parent(content_hash),
                        _store_with_vector(new_embedding),
                    ):
                        # The new version stays in the old row's store, as on
                        # sqlite_vec (mixins/metadata.py).
                        store_ok, store_msg = await self.store(
                            new_memory, skip_semantic_dedup=True, store=row_store
                        )
                    if store_ok or store_msg != "Duplicate content detected (exact match)":
                        break
                    # Only an earlier row in this version chain may be bypassed.
                    # An independent memory with the same text stays untouched.
                    if not await self._is_current_or_versioned_ancestor(
                        new_hash, content_hash, row_store
                    ):
                        break
                    salt += 1
                    new_hash = generate_content_hash(f"{new_content}\0{content_hash}\0{salt}")
                if not store_ok:
                    return False, f"Failed to store new version: {store_msg}", None

                meta_updates: Dict[str, Any] = {"metadata": {"superseded_by": new_hash}}
                if reason:
                    meta_updates["metadata"]["evolution_reason"] = reason
                try:
                    linked, link_message = await self.update_memory_metadata(
                        content_hash, meta_updates, preserve_timestamps=True,
                        store=row_store,
                    )
                except Exception as link_exc:  # noqa: BLE001
                    cleaned = await self._cleanup_unlinked_version(new_hash)
                    message = f"Failed to link new version: {link_exc}"
                    if not cleaned:
                        message += "; rollback may have left an orphan"
                    return False, message, None
                if not linked:
                    cleaned = await self._cleanup_unlinked_version(new_hash)
                    message = f"Failed to link new version: {link_message}"
                    if not cleaned:
                        message += "; rollback may have left an orphan"
                    return False, message, None

                # The old version no longer keeps its conflicts alive, and the
                # new one may have inherited the tag with it (#2169, as #1840).
                await self._clear_partner_conflict_tags([content_hash], also=(new_hash,))
                logger.info(
                    "Memory evolved: %s → %s",
                    _sanitize_log_value(content_hash[:8]),
                    _sanitize_log_value(new_hash[:8]),
                )
                versioned_message = "Memory versioned successfully"
                store_note = store_msg.removeprefix("Memory stored successfully").strip()
                if store_note:
                    versioned_message += f" {store_note}"
                elif not store_msg.startswith("Memory stored successfully"):
                    versioned_message += f" ({store_msg})"
                return True, versioned_message, new_hash

        except Exception as exc:  # noqa: BLE001
            logger.error("update_memory_versioned error: %s", _sanitize_log_value(exc))
            return False, str(exc), None

    async def _cleanup_unlinked_version(self, content_hash: str) -> bool:
        """Delete a just-stored version without waiting for read visibility."""
        try:
            await self._call_client(
                "delete",
                collection_name=self.collection_name,
                ids=[content_hash],
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to clean up unlinked version %s: %s",
                _sanitize_log_value(content_hash[:8]),
                _sanitize_log_value(exc),
            )
            return False

    async def update_memories_batch(
        self, memories: List[Memory], preserve_timestamps: bool = False
    ) -> List[bool]:
        """Batch-update memories using a single Milvus upsert call.

        Optimizations over the base-class fallback (``asyncio.gather`` of N
        individual updates):

        1. **Batch fetch**: Single ``client.get(ids=...)`` call instead of
           N ``get_by_hash`` round-trips.
        2. **Batch embedding**: Single ``SentenceTransformer.encode(texts)``
           call instead of N sequential encodes.
        3. **Batch upsert**: Single Milvus upsert with all entities.

        Metadata is merged via ``_merge_updates`` for consistency with
        ``update_memory_metadata``.

        Args:
            memories: List of Memory objects with updated fields.
            preserve_timestamps: If True, do not advance ``updated_at``.

        Returns:
            List of booleans indicating success for each memory.
        """
        if not memories:
            return []
        if not self._ensure_initialized():
            return [False] * len(memories)

        results: List[bool] = [False] * len(memories)

        # -- Step 1: Batch fetch all existing records in one call --
        hashes = [m.content_hash for m in memories]
        existing_map: Dict[str, Memory] = {}
        store_map: Dict[str, str] = {}
        try:
            fetched = await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=hashes,
                output_fields=self._row_fields(self._OUTPUT_FIELDS_WITH_VECTOR),
            )
            for row in (fetched or []):
                mem = self._entity_to_memory(row, include_embedding=True)
                # Skip tombstones, as _fetch_live_row does: a soft-deleted
                # memory is "not found" here, not written back and counted.
                if mem and mem.metadata.get("deleted_at") is None:
                    existing_map[mem.content_hash] = mem
                    store_map[mem.content_hash] = self._row_store(row)
        except Exception as exc:  # noqa: BLE001
            logger.error("update_memories_batch: batch fetch failed: %s", _sanitize_log_value(exc))
            return results

        # -- Step 2: Merge updates and collect content for batch embedding --
        # Track which indices have valid existing records and merged data.
        valid_items: List[tuple] = []  # (idx, existing, merged, updates_dict)
        for idx, memory in enumerate(memories):
            existing = existing_map.get(memory.content_hash)
            if existing is None:
                logger.warning(
                    "update_memories_batch: hash %s not found, skipping",
                    _sanitize_log_value(memory.content_hash),
                )
                continue

            updates = {
                "tags": memory.tags,
                "memory_type": memory.memory_type,
                "metadata": memory.metadata,
            }
            merged, err = self._merge_updates(existing, updates)
            if merged is None:
                logger.warning(
                    "update_memories_batch: merge failed for %s: %s",
                    _sanitize_log_value(memory.content_hash), _sanitize_log_value(err),
                )
                continue

            valid_items.append((idx, existing, merged, updates))

        if not valid_items:
            return results

        # -- Step 3: Vectors --
        # The content does not change, so the stored vectors are written back
        # (#1966); only rows whose vector did not come back are embedded, in
        # one batch call.
        embeddings: List[Optional[List[float]]] = [
            existing.embedding or None for (_, existing, _, _) in valid_items
        ]
        missing = [i for i, e in enumerate(embeddings) if e is None]
        if missing:
            contents = [valid_items[i][1].content or "" for i in missing]
            try:
                if not self.embedding_model:
                    raise RuntimeError("Embedding model not loaded")
                raw_embeddings = self.embedding_model.encode(
                    contents, convert_to_numpy=True
                )
                for i, e in zip(missing, raw_embeddings):
                    embeddings[i] = e.tolist() if hasattr(e, "tolist") else list(e)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "update_memories_batch: batch embedding failed: %s",
                    _sanitize_log_value(exc),
                )
                return results

        # -- Step 4: Build entities --
        entities: List[Dict[str, Any]] = []
        entity_indices: List[int] = []

        for i, (idx, existing, merged, updates) in enumerate(valid_items):
            timestamps = self._compute_update_timestamps(
                existing, updates, preserve_timestamps
            )
            embedding = embeddings[i]
            entity = self._build_update_entity(
                existing, merged, timestamps, embedding,
                store_map.get(existing.content_hash, "default"),
            )
            entities.append(entity)
            entity_indices.append(idx)

        # -- Step 5: Single batch upsert --
        if not entities:
            return results

        try:
            await self._call_client(
                "upsert",
                collection_name=self.collection_name,
                data=entities,
            )
            for idx in entity_indices:
                results[idx] = True
        except Exception as exc:  # noqa: BLE001
            logger.error("update_memories_batch: batch upsert failed: %s", _sanitize_log_value(exc))

        return results

    async def mark_superseded_batch(self, pairs: list[tuple[str, str]]) -> int:
        """Mark memories as superseded in a single batch operation.

        For each (winner_hash, loser_hash) pair, sets the loser's metadata
        ``superseded_by`` field to the winner_hash. Uses batch fetch + batch
        upsert for efficiency.

        Args:
            pairs: List of (winner_hash, loser_hash) tuples.

        Returns:
            Number of memories successfully marked.
        """
        if not pairs:
            return 0
        if not self._ensure_initialized():
            return 0

        # Collect all loser hashes for batch fetch
        loser_hashes = list({loser for _, loser in pairs})

        # Build a mapping: loser_hash -> winner_hash
        # (if a loser appears multiple times, last winner wins)
        loser_to_winner: Dict[str, str] = {loser: winner for winner, loser in pairs}

        # -- Batch fetch all losers (including vectors to avoid re-encoding) --
        existing_map: Dict[str, Memory] = {}
        store_map: Dict[str, str] = {}
        try:
            fetched = await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=loser_hashes,
                output_fields=self._row_fields(self._OUTPUT_FIELDS_WITH_VECTOR),
            )
            for row in (fetched or []):
                mem = self._entity_to_memory(row, include_embedding=True)
                # Skip tombstones, as _fetch_live_row does (sqlite-vec's
                # _supersede_with_event matches ``deleted_at IS NULL``).
                if mem and mem.metadata.get("deleted_at") is None:
                    existing_map[mem.content_hash] = mem
                    store_map[mem.content_hash] = self._row_store(row)
        except Exception as exc:  # noqa: BLE001
            logger.error("mark_superseded_batch: batch fetch failed: %s", _sanitize_log_value(exc))
            return 0

        if not existing_map:
            return 0

        # -- Build update entities (reuse existing vectors, no re-encoding) --
        valid_losers: List[tuple] = []  # (loser_hash, existing, winner_hash)
        for loser_hash, winner_hash in loser_to_winner.items():
            existing = existing_map.get(loser_hash)
            if existing is None:
                logger.warning(
                    "mark_superseded_batch: loser %s not found, skipping",
                    loser_hash,
                )
                continue
            valid_losers.append((loser_hash, existing, winner_hash))

        if not valid_losers:
            return 0

        # Build entities with superseded_by in metadata, reusing existing vectors
        entities: List[Dict[str, Any]] = []
        marked_hashes: List[str] = []
        for loser_hash, existing, winner_hash in valid_losers:
            # Only pass the new field — _merge_updates handles merging internally
            updates: Dict[str, Any] = {"metadata": {"superseded_by": winner_hash}}
            merged, err = self._merge_updates(existing, updates)
            if merged is None:
                logger.warning(
                    "mark_superseded_batch: merge failed for %s: %s",
                    loser_hash, _sanitize_log_value(err),
                )
                continue

            timestamps = self._compute_update_timestamps(
                existing, updates, preserve_timestamps=True
            )

            # Reuse existing vector — content hasn't changed
            embedding = existing.embedding
            if not embedding:
                # Fallback: generate embedding if vector wasn't fetched
                try:
                    embedding = self._generate_embedding(existing.content or "")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "mark_superseded_batch: embedding fallback failed for %s: %s",
                        loser_hash, _sanitize_log_value(exc),
                    )
                    continue

            entity = self._build_update_entity(
                existing, merged, timestamps, embedding,
                store_map.get(loser_hash, "default"),
            )
            entities.append(entity)
            marked_hashes.append(loser_hash)

        if not entities:
            return 0

        # -- Single batch upsert --
        try:
            await self._call_client(
                "upsert",
                collection_name=self.collection_name,
                data=entities,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("mark_superseded_batch: batch upsert failed: %s", _sanitize_log_value(exc))
            return 0

        marked = len(entities)
        logger.info("mark_superseded_batch: marked %d memories as superseded", marked)
        # The losers no longer keep their conflicts alive (#2169, as #1840).
        await self._clear_partner_conflict_tags(marked_hashes)
        return marked

    # -- search_memories / retrieve_with_quality_boost / recall_memory --------

    async def retrieve_with_quality_boost(
        self,
        query: str,
        n_results: int = 10,
        tags: Optional[List[str]] = None,
        quality_boost: Optional[bool] = None,
        quality_weight: Optional[float] = None,
        include_superseded: bool = False,
        store: Optional[str] = "default",
        as_of: Optional[float] = None,
    ) -> List["MemoryQueryResult"]:
        """Quality-boosted retrieval using Milvus native hybrid search.

        Over-fetches 3x via the native Milvus retrieve (which already uses
        hybrid BM25+vector when available), then reranks by a composite
        score combining semantic similarity and quality_score from metadata.
        """
        from ..config import MCP_QUALITY_BOOST_ENABLED, MCP_QUALITY_BOOST_WEIGHT

        if quality_boost is None:
            quality_boost = MCP_QUALITY_BOOST_ENABLED
        if quality_weight is None:
            quality_weight = MCP_QUALITY_BOOST_WEIGHT

        if not 0.0 <= quality_weight <= 1.0:
            raise ValueError(f"quality_weight must be 0.0-1.0, got {quality_weight}")

        if not quality_boost:
            return await self.retrieve(
                query, n_results, tags=tags, include_superseded=include_superseded,
                store=store, as_of=as_of,
            )

        # Over-fetch for reranking pool
        oversample = 3
        candidates = await self.retrieve(
            query, n_results * oversample, tags=tags,
            include_superseded=include_superseded, store=store, as_of=as_of,
        )
        if not candidates:
            return []

        # Rerank by composite score
        semantic_weight = 1.0 - quality_weight
        for result in candidates:
            semantic_score = result.relevance_score
            q_score = result.memory.quality_score

            result.relevance_score = (
                semantic_weight * semantic_score + quality_weight * q_score
            )
            if result.debug_info is None:
                result.debug_info = {}
            result.debug_info.update({
                "original_semantic_score": semantic_score,
                "quality_score": q_score,
                "quality_weight": quality_weight,
                "semantic_weight": semantic_weight,
                "reranked": True,
            })

        candidates.sort(key=lambda r: r.relevance_score, reverse=True)
        return candidates[:n_results]

    async def recall_memory(self, query: str, n_results: int = 5) -> List[Memory]:
        """Recall memories with time-expression awareness.

        Parses natural language time expressions from the query (e.g.,
        "last week", "yesterday") and applies a Milvus time-range filter
        on ``created_at``. Falls back to plain semantic retrieve if no
        time expression is detected.
        """
        if not self._ensure_initialized():
            return []

        # Try to parse time expression from query
        start_time = None
        end_time = None
        try:
            from ..utils.time_parser import parse_time_expression
            start_time, end_time = parse_time_expression(query)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse time expression from query, falling back to standard retrieve: %s", _sanitize_log_value(exc))

        if start_time is not None or end_time is not None:
            # Build time filter for Milvus
            filters: List[str] = []
            if start_time is not None:
                filters.append(f"created_at >= {start_time}")
            if end_time is not None:
                filters.append(f"created_at <= {end_time}")
            time_filter = " and ".join(filters)

            # Use vector search with time filter
            query_embedding = self._embed_query(query)
            if query_embedding is None:
                return []

            fetch_n = self._retrieve_fetch_limit(n_results, time_filter)
            # recall_memory() takes no tags: hidden types stay out (#2117).
            time_filter = self._combine_filter(time_filter, self._search_visible_filter())
            if self._has_bm25:
                hits = await self._run_hybrid_search(
                    query, query_embedding, time_filter, fetch_n
                )
            else:
                hits = await self._run_search(query_embedding, time_filter, fetch_n)

            results = self._rank_and_trim(hits, query, n_results, 0.0)
            return [r.memory for r in results[:n_results]]

        # No time expression — fall back to standard retrieve
        results = await self.retrieve(query, n_results)
        return [r.memory for r in results]

    # -- search_memories building blocks (#1958 split) -----------------------
    #
    # The search entry point used to hold validation, time parsing, filter
    # building, three execution modes and the response construction in one
    # 277-line body. It exceeded the complexity budget, which blocked the store
    # confinement (#1958) that had to be added inside it. Each block below is
    # one of those steps; behaviour is unchanged.

    @staticmethod
    def _validate_search_call(mode: str, quality_boost: float) -> Optional[str]:
        """Validate mode and ranking inputs before touching storage."""
        if mode not in ("semantic", "exact", "hybrid", "ranked"):
            return (
                f"Invalid mode: {mode}. Must be 'semantic', 'exact', 'hybrid', "
                f"or 'ranked'"
            )
        if not 0.0 <= quality_boost <= 1.0:
            return f"Invalid quality_boost: {quality_boost}"
        return None

    @staticmethod
    def _search_time_window(
        time_expr: Optional[str],
        after: Optional[str],
        before: Optional[str],
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """Resolve ``time_expr`` or the ``after``/``before`` bounds.

        Returns ``(start, end, error)``. An unparseable ``time_expr`` is ignored
        with a warning, as before; a bad ``after``/``before`` fails the call.
        """
        start_time: Optional[float] = None
        end_time: Optional[float] = None

        if time_expr:
            try:
                from ..utils.time_parser import parse_time_expression
                start_time, end_time = parse_time_expression(time_expr)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to parse time_expr '%s', ignoring time filter: %s",
                    _sanitize_log_value(time_expr), _sanitize_log_value(exc),
                )
            return start_time, end_time, None

        if after:
            try:
                from ..utils.time_parser import parse_boundary  # inline import
                start_time = parse_boundary(after)
            except ValueError:
                return None, None, f"Invalid after date: {after}"
        if before:
            try:
                from ..utils.time_parser import parse_boundary  # inline import
                end_time = parse_boundary(before)
            except ValueError:
                return None, None, f"Invalid before date: {before}"
        return start_time, end_time, None

    @staticmethod
    def _search_as_of(as_of: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """Point-in-time bound (#1724). An invalid value fails the call."""
        if as_of is None:
            return None, None
        try:
            from ..utils.time_parser import parse_as_of  # inline import
            return parse_as_of(as_of), None
        except ValueError:
            return None, (
                f"Invalid as_of date format: {as_of}. Use YYYY, YYYY-MM, or an "
                f"ISO date/datetime"
            )

    def _search_filter(
        self,
        start_time: Optional[float],
        end_time: Optional[float],
        tags: Optional[List[str]],
        tag_match: str,
        store: Optional[str],
        agent_id: Optional[str],
    ) -> Tuple[str, Optional[str]]:
        """Build the server-side filter, including the store confinement.

        Returns ``(combined_filter, error)``. The store clause goes last so the
        partition narrows whatever the caller asked for (#1958).
        """
        filter_parts: List[str] = []
        if start_time is not None:
            filter_parts.append(f"created_at >= {start_time}")
        if end_time is not None:
            filter_parts.append(f"created_at <= {end_time}")
        if tags:
            tag_expr, matched = self._tag_like_clauses(
                tags, joiner="and" if tag_match == "all" else "or"
            )
            if matched:
                filter_parts.append(tag_expr)

        try:
            agent_filter = self._agent_id_filter(agent_id)
        except NotImplementedError as exc:
            return "", str(exc)
        if agent_filter:
            filter_parts.append(agent_filter)

        refused, confine_to = self._store_scope(store)
        if refused:
            return "", "Store-scoped search is not supported by this collection"
        store_clause = self._store_filter(confine_to)
        if store_clause:
            filter_parts.append(store_clause)

        return " and ".join(filter_parts) if filter_parts else "", None

    async def _search_exact(
        self,
        query: Optional[str],
        combined_filter: str,
        start_time: Optional[float],
        end_time: Optional[float],
        tags: Optional[List[str]],
        tag_match: str,
        store: Optional[str],
        agent_id: Optional[str],
    ) -> Tuple[List[MemoryQueryResult], int, Optional[str]]:
        """``mode="exact"``: one pushed-down content query, or a post-filtered fallback.

        ``combined_filter`` carries the search-hidden clause when there are no
        tags (#2117); the fallback scan cannot push it down and drops them here.
        """
        if not query:
            return [], 0, "query required for exact mode"

        if self._has_content_lower and combined_filter:
            # Push all filters (content + time + tags + store) to Milvus in one
            # query. Escape like wildcards first, as get_by_exact_content does,
            # so "_" and "%" in the query match literally (#1684).
            needle = escape_expr_value(_escape_like(query.lower()))
            content_filter = f'content_lower like "%{needle}%"'
            final_filter = (
                f"({combined_filter}) and ({content_filter})"
                if combined_filter else content_filter
            )
            matched_memories = await self._query_memories(
                filter_expr=final_filter,
                limit=None,
                sort_desc_key="created_at",
            )
        else:
            matched_memories = await self._get_by_exact_content_fallback(
                query, store=store, agent_id=agent_id
            )
            if start_time is not None:
                matched_memories = [
                    m for m in matched_memories
                    if m.created_at and m.created_at >= start_time
                ]
            if end_time is not None:
                matched_memories = [
                    m for m in matched_memories
                    if m.created_at and m.created_at <= end_time
                ]
            if tags:
                if tag_match == "all":
                    matched_memories = [
                        m for m in matched_memories if all(t in m.tags for t in tags)
                    ]
                else:
                    matched_memories = [
                        m for m in matched_memories if any(t in m.tags for t in tags)
                    ]
            else:
                matched_memories = [
                    m for m in matched_memories
                    if m.memory_type not in SEARCH_HIDDEN_TYPES
                ]

        results = [
            MemoryQueryResult(memory=m, relevance_score=1.0, debug_info=None)
            for m in matched_memories
        ]
        return results, len(results), None

    async def _search_semantic(
        self,
        query: str,
        mode: str,
        limit: int,
        combined_filter: str,
        quality_boost: float,
        ranking_weights: Optional[dict],
        visible_filter: str = "",
    ) -> Tuple[List[MemoryQueryResult], int, Optional[str]]:
        """The query path: vector (or hybrid) search, then optional reranking.

        ``visible_filter`` (#2117) joins the search filter but, unlike the
        caller's own filters, does not raise the over-fetch.
        """
        # ranked over-fetches like quality_boost, then multi-signal reranks
        fetch_limit = limit * 3 if (quality_boost > 0 or mode == "ranked") else limit
        query_embedding = self._embed_query(query)
        if query_embedding is None:
            return [], 0, "Failed to generate query embedding"

        fetch_n = self._retrieve_fetch_limit(fetch_limit, combined_filter)
        combined_filter = self._combine_filter(combined_filter, visible_filter)
        if self._has_bm25:
            hits = await self._run_hybrid_search(
                query, query_embedding, combined_filter, fetch_n
            )
        else:
            hits = await self._run_search(query_embedding, combined_filter, fetch_n)

        results = self._rank_and_trim(hits, query, len(hits), 0.0)
        pre_filter_count = len(results)

        if quality_boost > 0:
            semantic_weight = 1.0 - quality_boost
            for r in results:
                orig = r.relevance_score
                r.relevance_score = (
                    semantic_weight * orig + quality_boost * r.memory.quality_score
                )
            results.sort(key=lambda r: r.relevance_score, reverse=True)

        if mode == "ranked" and results:
            from ..reasoning.ranked_search import apply_ranked_rerank, RankedSearchWeights
            weights = RankedSearchWeights.from_dict(ranking_weights)
            results = apply_ranked_rerank(results, weights=weights)

        return results, pre_filter_count, None

    async def _search_scan(
        self, combined_filter: str, as_of_ts: Optional[float]
    ) -> Tuple[List[MemoryQueryResult], int]:
        """Time/tag only: read the matching set newest first.

        Milvus has no server-side ``ORDER BY``, so a single ``query(limit=...)``
        returned whichever rows the server scanned first, which in practice are
        the oldest (#1782). ``as_of`` is bound server-side too, because the
        newest-first slice would otherwise keep only rows newer than ``as_of``
        and ``_post_filter_as_of`` would then drop them all.
        """
        scan_filter = combined_filter
        if as_of_ts is not None:
            scan_filter = self._combine_filter(
                combined_filter, f"created_at <= {as_of_ts}"
            )
        try:
            matched_memories = await self._query_memories(
                filter_expr=scan_filter,
                limit=None,
                sort_desc_key="created_at",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("search_memories: query failed: %s", _sanitize_log_value(exc))
            return [], 0
        results = [
            MemoryQueryResult(memory=mem, relevance_score=0.5, debug_info=None)
            for mem in matched_memories
        ]
        return results, len(results)

    def _search_response(
        self,
        results: List[MemoryQueryResult],
        pre_filter_count: int,
        query: Optional[str],
        mode: str,
        as_of_ts: Optional[float],
        include_superseded: bool,
        limit: int,
        include_debug: bool,
        *,
        debug_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply the lineage/as_of/superseded filters, trim, and build the response."""
        # Issue #1724: always load the replacement lineage (needed for the status
        # flags below, independently of as_of), then the point-in-time bound,
        # then the plain superseded filter.
        for r in results:
            r.superseded_by = r.memory.metadata.get("superseded_by") or None
        if as_of_ts is not None:
            results = self._post_filter_as_of(results, as_of_ts)
        if not include_superseded:
            results = [r for r in results if not r.memory.metadata.get("superseded_by")]
        results = results[:limit]

        memories = []
        for r in results:
            mem_dict = r.memory.to_dict()
            mem_dict["similarity_score"] = r.relevance_score
            if r.debug_info:
                mem_dict["debug_info"] = r.debug_info
            # Issue #1724: status flags, mirroring the base class.
            if include_superseded:
                sup_by = r.superseded_by
                mem_dict["status"] = "superseded" if sup_by else "current"
                if sup_by:
                    mem_dict["superseded_by"] = sup_by
            memories.append(mem_dict)

        response: Dict[str, Any] = {
            "memories": memories,
            "total": len(memories),
            "query": query,
            "mode": mode,
        }
        if include_debug:
            response["debug"] = {
                **debug_context,
                "pre_filter_count": pre_filter_count,
                "post_filter_count": len(memories),
                "limit": limit,
            }
        return response

    def _search_request_filter(
        self,
        request: Dict[str, Any],
        start_time: Optional[float],
        end_time: Optional[float],
    ) -> Tuple[str, Optional[str]]:
        """Build the caller's filter and the optional tag fallback intersection."""
        combined_filter, error = self._search_filter(
            start_time,
            end_time,
            request["tags"],
            request["tag_match"],
            request["store"],
            request["agent_id"],
        )
        if error:
            return combined_filter, error

        if not request["query"] and request["fallback_tags"]:
            fallback_filter, matched = self._tag_like_clauses(
                request["fallback_tags"], joiner="or"
            )
            if not matched:
                return "", "No valid fallback tags"
            combined_filter = self._combine_filter(combined_filter, fallback_filter)
        return combined_filter, None

    async def _search_impl(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run one search call. The public method only adapts its signature."""
        def _error(message: str) -> Dict[str, Any]:
            return {"memories": [], "total": 0, "query": request["query"],
                    "mode": request["mode"], "error": message}

        error = self._validate_search_call(
            request["mode"], request["quality_boost"]
        )
        if error:
            return _error(error)
        if not self._ensure_initialized():
            return _error("Milvus storage not initialized")

        start_time, end_time, error = self._search_time_window(
            request["time_expr"], request["after"], request["before"]
        )
        if error:
            return _error(error)
        as_of_ts, error = self._search_as_of(request["as_of"])
        if error:
            return _error(error)
        combined_filter, error = self._search_request_filter(request, start_time, end_time)
        if error:
            return _error(error)

        # A tag filter is the explicit ask for search-hidden types (#2117).
        visible_filter = "" if request["tags"] else self._search_visible_filter()
        results, pre_filter_count, error = await self._dispatch_search(
            request, combined_filter, visible_filter, start_time, end_time, as_of_ts
        )
        if error:
            return _error(error)

        return self._search_response(
            results, pre_filter_count, request["query"], request["mode"], as_of_ts,
            request["include_superseded"], request["limit"], request["include_debug"],
            debug_context={
                "time_filter": {
                    "time_expr": request["time_expr"], "after": request["after"],
                    "before": request["before"], "start_timestamp": start_time,
                    "end_timestamp": end_time,
                },
                "tag_filter": request["tags"],
                "quality_boost": request["quality_boost"],
                "milvus_filter": self._combine_filter(combined_filter, visible_filter),
            },
        )

    async def _dispatch_search(
        self,
        request: Dict[str, Any],
        combined_filter: str,
        visible_filter: str,
        start_time: Optional[float],
        end_time: Optional[float],
        as_of_ts: Optional[float],
    ) -> Tuple[List[MemoryQueryResult], int, Optional[str]]:
        """Pick the execution path for ``mode`` and run it.

        ``combined_filter`` is what the caller asked for; ``visible_filter``
        leaves search-hidden types out (#2117) and joins it on every path.
        """
        mode = request["mode"]
        query = request["query"]

        if mode == "exact":
            return await self._search_exact(
                query,
                self._combine_filter(combined_filter, visible_filter),
                start_time,
                end_time,
                request["tags"],
                request["tag_match"],
                request["store"],
                request["agent_id"],
            )
        if mode == "ranked" and not query:
            return [], 0, "query required for ranked mode"
        if not query and not combined_filter:
            return [], 0, "At least one filter required (query, time, or tags)"
        if query:
            return await self._search_semantic(
                query, mode, request["limit"], combined_filter,
                request["quality_boost"], request["ranking_weights"],
                visible_filter=visible_filter,
            )
        results, pre_filter_count = await self._search_scan(
            self._combine_filter(combined_filter, visible_filter), as_of_ts
        )
        return results, pre_filter_count, None

    async def search_memories(
        self,
        query: Optional[str] = None,
        mode: str = "semantic",
        time_expr: Optional[str] = None,
        after: Optional[str] = None,
        before: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        quality_boost: float = 0.0,
        limit: int = 10,
        include_debug: bool = False,
        include_superseded: bool = False,
        ranking_weights: Optional[Dict[str, float]] = None,
        store: str = "default",
        agent_id: Optional[str] = None,
        as_of: Optional[str] = None,
        fallback_tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Unified memory search with Milvus-native filtering.

        Pushes time and tag filters into Milvus filter expressions for
        server-side filtering instead of Python-side post-filtering.
        Supports all modes: semantic, exact, hybrid, ranked.
        ``fallback_tags`` adds an any-match group to a tag-only fallback.

        ``agent_id`` is pushed into the Milvus filter before candidate
        selection, matching native list/count filtering. Collections created
        before the scalar field fail closed with an explanatory error.

        Issue #1724: as_of is a point-in-time bound (same format as the base
        class). It is applied as a best-effort post-filter: Milvus tracks
        superseded_by in metadata but not the replacement moment, so
        superseded rows are conservatively excluded from as_of queries.
        """
        return await self._search_impl({
            "agent_id": agent_id,
            "query": query,
            "mode": mode,
            "limit": limit,
            "tags": tags,
            "tag_match": tag_match,
            "fallback_tags": fallback_tags,
            "time_expr": time_expr,
            "after": after,
            "before": before,
            "as_of": as_of,
            "quality_boost": quality_boost,
            "ranking_weights": ranking_weights,
            "include_superseded": include_superseded,
            "include_debug": include_debug,
            "store": store,
        })

    # -- Low-priority optional overrides -------------------------------------

    async def search_by_tag_chronological(
        self, tags: List[str], limit: int = None, offset: int = 0
    ) -> List[Memory]:
        """Search memories by tags with chronological ordering (newest first).

        Pushes tag filter + sort to Milvus instead of fetching all then
        sorting in Python (base-class fallback).
        """
        if not tags or not self._ensure_initialized():
            return []

        tag_filter, matched = self._tag_like_clauses(tags, joiner="or")
        if not matched:
            return []

        effective_limit = limit
        return await self._query_memories(
            filter_expr=tag_filter,
            limit=effective_limit,
            offset=offset,
            sort_desc_key="created_at",
        )

    async def count_memories_by_tag(self, tags: List[str]) -> int:
        """Count memories matching any of the given tags.

        Uses Milvus count query instead of fetching all rows and counting
        in Python (base-class fallback).
        """
        if not tags or not self._ensure_initialized():
            return 0

        tag_filter, matched = self._tag_like_clauses(tags, joiner="or")
        if not matched:
            return 0

        try:
            # The paged tag listing drops tombstones, so its total does too.
            return len(await self._drain_live_rows(tag_filter, ["id"]))
        except Exception as exc:  # noqa: BLE001
            logger.error("count_memories_by_tag failed: %s", _sanitize_log_value(exc))
            return 0

    async def count_untagged_memories(self) -> int:
        """Count memories with no tags.

        Tags are stored as a comma-delimited string with sentinel commas, so an
        untagged memory holds either ``""`` or ``","``. Both are matched here;
        the equivalent SQLite check is
        ``tags IS NULL OR tags = '' OR length(trim(tags)) = 0``.
        """
        if not self._ensure_initialized():
            return 0

        try:
            rows = await self._drain_rows(_UNTAGGED_FILTER, ["id", "metadata"])
            return sum(
                1
                for row in rows
                if row.get("id") and self._row_is_live(row)
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("count_untagged_memories failed: %s", _sanitize_log_value(exc))
            return 0

    async def delete_untagged_memories(
        self, expected_count: Optional[int] = None
    ) -> Tuple[int, str]:
        """Delete every memory that has no tags.

        Deletion is hard here (see the module docstring), so unlike SQLite
        there is no tombstone to sync — the rows are removed outright.

        ``expected_count`` is re-checked against the ids collected for this
        delete, before the first ``delete`` call goes out, so a concurrent
        write that strips the last tag off another memory cannot widen the
        delete past the count the caller confirmed. There is no transaction
        to hold it in here, but the window closes to the gap between the
        collect and the first chunk.
        """
        if not self._ensure_initialized():
            return 0, "Milvus storage not initialized"

        return await self._delete_matching(
            _UNTAGGED_FILTER,
            "Successfully deleted {count} memories without tags",
            require_live=True,
            expected_count=expected_count,
        )

    async def get_type_counts(self, store: Optional[str] = None) -> Dict[str, int]:
        """Return memory counts grouped by memory_type within the requested store.

        Mirrors the SQLite aggregate the analytics endpoint prefers, including
        its mapping of NULL/empty types to ``"untyped"``. Without this the
        endpoint falls back to sampling the 1000 most recent memories, which
        misreports the distribution on any store larger than that.
        """
        if not self._ensure_initialized():
            return {}

        refused, confine_to = self._store_scope(store)
        if refused:
            return {}
        try:
            rows = await self._drain_rows(
                self._store_filter(confine_to) or "", ["id", "memory_type", "metadata"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_type_counts failed: %s", _sanitize_log_value(exc))
            return {}

        counts: Dict[str, int] = {}
        for row in rows:
            if not self._row_is_live(row):
                continue
            mem_type = row.get("memory_type") or "untyped"
            counts[mem_type] = counts.get(mem_type, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))

    @staticmethod
    def _row_is_live(row: Dict[str, Any]) -> bool:
        """Return False for rows carrying an explicit soft-delete tombstone."""
        metadata = _safe_json_loads(row.get("metadata", ""), "milvus_live_row")
        return metadata.get("deleted_at") is None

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
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        seen_ids: set = set()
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

    async def _drain_rows(
        self,
        filter_expr: str,
        output_fields: List[str],
    ) -> List[Dict[str, Any]]:
        """Hold the client lock for a full QueryIterator scan."""
        lock = getattr(self, "_write_lock", None) or asyncio.Lock()
        async with lock:
            if self.client is None:
                return []
            return await self._scan_with_lite_retry(
                self._drain_query_rows, filter_expr, output_fields,
            )

    async def is_deleted(self, content_hash: str) -> bool:
        """Check if a memory carries a soft-delete tombstone.

        ``delete()`` on this backend is a hard delete (see the module
        docstring), so it never produces a tombstone and a deleted memory is
        simply absent. This still reports True for a memory explicitly marked
        via ``update_memory_metadata(..., {"deleted_at": ...})``, which is the
        only way a tombstone arises here.
        """
        if not self._ensure_initialized():
            return False

        try:
            rows = await self._call_client(
                "get",
                collection_name=self.collection_name,
                ids=[content_hash],
                output_fields=["metadata"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "is_deleted lookup failed for %s: %s",
                _sanitize_log_value(content_hash), _sanitize_log_value(exc),
            )
            return False

        if not rows:
            return False

        metadata = _safe_json_loads(rows[0].get("metadata", ""), "milvus_is_deleted")
        return metadata.get("deleted_at") is not None

    async def purge_deleted(self, older_than_days: int = 30) -> int:
        """Permanently remove tombstoned memories older than the threshold.

        ``delete()`` here is a hard delete, so tombstones only exist when
        something explicitly set ``metadata.deleted_at`` — in practice this
        returns 0. Kept for contract parity with sqlite_vec, which the hybrid
        backend drives through this method.
        """
        if not self._ensure_initialized():
            return 0

        cutoff = time.time() - (older_than_days * 86400)

        # Milvus can't filter on JSON sub-fields easily, so we need to
        # scan for memories with deleted_at in metadata
        try:
            # Get all memories created before cutoff (full scan, #1785)
            rows = await self._drain_rows(
                f"created_at <= {cutoff}", ["id", "metadata"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("purge_deleted: query failed: %s", _sanitize_log_value(exc))
            return 0

        if not rows:
            return 0

        # Filter for those with deleted_at in metadata
        to_purge: List[str] = []
        for row in rows:
            meta = _safe_json_loads(row.get("metadata", "{}"), "purge_deleted")
            if meta.get("deleted_at") is not None:
                to_purge.append(row["id"])

        if not to_purge:
            return 0

        try:
            await self._call_client(
                "delete",
                collection_name=self.collection_name,
                ids=to_purge,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("purge_deleted: delete failed: %s", _sanitize_log_value(exc))
            return 0

        await self._delete_graph_edges(to_purge)
        logger.info("purge_deleted: permanently removed %d tombstones", len(to_purge))
        return len(to_purge)

    # -- Stats / misc --------------------------------------------------------

    async def get_stats(self) -> Dict[str, Any]:
        if not self._ensure_initialized():
            return {"error": "Milvus storage not initialized"}

        week_ago = time.time() - 7 * 24 * 60 * 60

        try:
            # Live rows only, like the listings these totals are shown with.
            # Both figures come from the same scan, so they agree with each other.
            rows = await self._drain_live_rows("", ["id", "created_at"])
            total = len(rows)
            recent = sum(1 for row in rows if row.get("created_at", 0) >= week_ago)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Milvus stats query failed: %s", _sanitize_log_value(exc))
            total = recent = 0

        unique_tags = len(await self.get_all_tags())

        stats: Dict[str, Any] = {
            "backend": "milvus",
            # Consumers (analytics overview, health) read "storage_backend";
            # without it the dashboard reports the backend as "unknown".
            "storage_backend": "milvus",
            "uri": self.uri,
            "collection": self.collection_name,
            "total_memories": total,
            "unique_tags": unique_tags,
            "memories_this_week": recent,
            "embedding_model": self.embedding_model_name,
            "embedding_dimension": self.embedding_dimension,
        }

        # Milvus Lite is a local file, so its on-disk size is knowable and the
        # dashboard's size widgets work. Server/Zilliz deployments have no
        # local file — omit the keys there rather than reporting a bogus 0.
        db_file = self.lite_db_path
        if db_file is not None:
            try:
                size_bytes = os.path.getsize(db_file)
            except OSError:
                size_bytes = None
            if size_bytes is not None:
                stats["database_size_bytes"] = size_bytes
                stats["database_size_mb"] = round(size_bytes / (1024 * 1024), 2)

        return stats

    @staticmethod
    def _extract_count(rows: Any) -> int:
        if not rows:
            return 0
        first = rows[0]
        # Different client versions have used 'count(*)' or 'count'.
        for key in ("count(*)", "count", "total"):
            if isinstance(first, dict) and key in first:
                try:
                    return int(first[key])
                except (TypeError, ValueError):
                    return 0
        return 0

    async def _scan_tags(self, store_filter: Optional[str] = None) -> List[List[str]]:
        """Return the tag list of every stored memory, one entry per memory.

        Shared by get_all_tags and get_all_tags_with_counts so the two readers
        cannot disagree about which tags exist (issue #213). ``store_filter``
        confines the scan to one partition (#1958).
        """
        if not self._ensure_initialized():
            return []

        try:
            # Full scan: one query() stops at 16384 rows without saying so (#1785).
            rows = await self._drain_rows(
                store_filter or "", self._row_fields(("tags",))
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("tag scan failed: %s", _sanitize_log_value(exc))
            return []

        return [
            _string_to_tags(row.get("tags"))
            for row in rows
            if self._row_is_live(row)
        ]

    async def get_all_tags(self) -> List[str]:
        seen: set[str] = set()
        for tags in await self._scan_tags():
            seen.update(tags)
        return sorted(seen)

    async def get_all_tags_with_counts(self, store: Optional[str] = None) -> List[Dict[str, Any]]:
        """Tags with usage counts, ordered by count descending then tag ascending.

        web/api/memories.py::get_tags calls this without a hasattr guard, so its
        absence surfaced as HTTP 501 on the dashboard Browse tab (issue #213).
        """
        refused, confine_to = self._store_scope(store)
        if refused:
            return []

        counts: Counter = Counter()
        for tags in await self._scan_tags(self._store_filter(confine_to)):
            counts.update(tags)
        return [
            {"tag": tag, "count": count}
            for tag, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ]

    async def get_largest_memories(self, n: int = 10) -> List[Memory]:
        """The n largest memories by content length (web/api/analytics.py).

        Milvus has no server-side ORDER BY, so unlike the SQL backends this
        sorts client-side over the scanned rows.
        """
        if not self._ensure_initialized():
            return []
        memories = await self._query_memories(filter_expr="", limit=None)
        memories.sort(key=lambda m: len(m.content or ""), reverse=True)
        return memories[:n]

    @staticmethod
    def _is_recallable_memory(memory: Memory) -> bool:
        """Return whether a Milvus row is live enough for recall()."""
        metadata = memory.metadata or {}
        return (
            metadata.get("superseded_by") in (None, "")
            and metadata.get("deleted_at") is None
        )

    def _time_window_filter(
        self,
        start_timestamp: Optional[float] = None,
        end_timestamp: Optional[float] = None,
    ) -> str:
        """Build the ``created_at`` bounds fragment for a recall time window."""
        parts = []
        if start_timestamp is not None:
            parts.append(f"created_at >= {float(start_timestamp)}")
        if end_timestamp is not None:
            parts.append(f"created_at <= {float(end_timestamp)}")
        return self._combine_filter(*parts)

    async def recall(
        self,
        query: Optional[str] = None,
        n_results: int = 5,
        start_timestamp: Optional[float] = None,
        end_timestamp: Optional[float] = None,
        store: Optional[str] = None,
    ) -> List[MemoryQueryResult]:
        """Time-windowed retrieval, semantically ranked when a query is given.

        Called unguarded from web/api/search.py, so a missing override fails the
        endpoint the same way #213 failed /api/tags.
        """
        if not self._ensure_initialized():
            return []

        refused, confine_to = self._store_scope(store)
        if refused:
            return []

        # recall() takes no tags, so search-hidden types are always left out
        # (#2117). Both paths below, fallbacks included, filter on this.
        store_filter = self._combine_filter(
            self._store_filter(confine_to), self._search_visible_filter()
        )
        time_filter = self._combine_filter(
            self._time_window_filter(start_timestamp, end_timestamp), store_filter
        )

        if query:
            query_embedding = self._embed_query(query)
            if query_embedding is None:
                return []
            return await self._recall_active_semantic(
                query=query,
                query_embedding=query_embedding,
                time_filter=time_filter,
                n_results=n_results,
            )

        memories = await self._recall_active_time_window(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            n_results=n_results,
            store_filter=store_filter,
        )
        return [
            MemoryQueryResult(
                memory=memory,
                relevance_score=0.0,
                debug_info={"backend": "milvus", "query_type": "time_based"},
            )
            for memory in memories
        ]

    async def _recall_active_semantic(
        self,
        query: str,
        query_embedding: List[float],
        time_filter: str,
        n_results: int,
    ) -> List[MemoryQueryResult]:
        """Return the top live semantic hits without starving behind tombstones.

        ANN search applies the time window but cannot filter supersession because
        ``superseded_by`` lives inside the serialized metadata column. Grow the
        ANN window until we have enough live hits, the collection is exhausted,
        or Milvus' per-query cap is reached. In the final pathological case,
        scan matching rows once and rank the live subset client-side.
        """
        if n_results <= 0:
            return []

        fetch_n = max(1, min(n_results, _MILVUS_MAX_LIMIT))
        while True:
            hits = await self._run_search(query_embedding, time_filter, fetch_n)
            ranked = self._rank_and_trim(hits, query, len(hits), min_confidence=0.0)
            live = [
                result
                for result in ranked
                if self._is_recallable_memory(result.memory)
            ]

            if len(live) >= n_results:
                return live[:n_results]
            if len(hits) < fetch_n:
                return live[:n_results]
            if fetch_n >= _MILVUS_MAX_LIMIT:
                break
            fetch_n = min(fetch_n * 2, _MILVUS_MAX_LIMIT)

        # The fixed cap can still hide live rows behind a longer tombstone
        # backlog. QueryIterator has no ANN limit, so use a bounded fallback
        # scan and rank only live rows client-side.
        rows = await self._iterate_all_rows(time_filter, include_embeddings=True)
        hits: List[Dict[str, Any]] = []
        for row in rows:
            memory = self._entity_to_memory(row, include_embedding=True)
            if memory is None or not self._is_recallable_memory(memory):
                continue
            if not memory.embedding:
                continue
            similarity = self._cosine_similarity(query_embedding, memory.embedding)
            hits.append({
                "id": memory.content_hash,
                "distance": max(0.0, min(1.0, similarity)),
                **row,
            })
        ranked = self._rank_and_trim(hits, query, len(hits), min_confidence=0.0)
        return ranked[:n_results]

    async def _recall_active_time_window(
        self,
        start_timestamp: Optional[float],
        end_timestamp: Optional[float],
        n_results: int,
        store_filter: Optional[str] = None,
    ) -> List[Memory]:
        """Return newest live memories with bounded, newest-first range queries.

        Milvus has no server-side ``order_by``. Query the original time window,
        splitting a saturated range until each piece fits in one bounded RPC.
        Ranges are explored newest-first so a full scan is unnecessary unless a
        single timestamp contains a pathologically long superseded backlog.
        """
        if n_results <= 0:
            return []

        lower = 0.0 if start_timestamp is None else float(start_timestamp)
        upper = 1e18 if end_timestamp is None else float(end_timestamp)
        if upper < lower:
            return []

        batch_size = max(100, min(n_results * 4, _MILVUS_MAX_LIMIT))
        intervals = [(-upper, lower, upper)]
        candidates: Dict[str, Memory] = {}

        while intervals:
            _, range_start, range_end = heapq.heappop(intervals)
            if self._window_is_saturated(candidates, n_results, range_end):
                continue

            range_filter = self._combine_filter(
                self._time_window_filter(range_start, range_end), store_filter
            )
            memories, raw_count = await self._query_time_window(range_filter, batch_size)
            self._remember_live(candidates, memories, n_results, batch_size)

            if raw_count < batch_size:
                continue

            timestamps = {memory.created_at or 0.0 for memory in memories}
            if len(timestamps) == 1:
                await self._split_single_timestamp(
                    intervals, timestamps.pop(), range_start, range_end,
                    batch_size, store_filter, candidates, n_results,
                )
                continue

            if range_end - range_start <= 1e-6:
                await self._dense_range_fallback(
                    candidates, range_filter, n_results, batch_size,
                )
                continue

            midpoint = (range_start + range_end) / 2
            heapq.heappush(intervals, (-midpoint, range_start, midpoint))
            heapq.heappush(intervals, (-range_end, midpoint, range_end))

        newest = sorted(
            candidates.values(),
            key=lambda memory: memory.created_at or 0.0,
            reverse=True,
        )
        return newest[:n_results]

    @staticmethod
    def _window_is_saturated(
        candidates: Dict[str, Memory], n_results: int, range_end: float
    ) -> bool:
        """Whether this range is older than the nth-newest candidate already found."""
        if len(candidates) < n_results:
            return False
        nth_newest = min(memory.created_at or 0.0 for memory in candidates.values())
        return range_end <= nth_newest

    def _remember_live(
        self,
        candidates: Dict[str, Memory],
        memories: List[Memory],
        n_results: int,
        batch_size: int,
    ) -> None:
        """Keep the recallable ones, trimming the pool to the newest ``n_results``."""
        for memory in memories:
            if self._is_recallable_memory(memory):
                candidates[memory.content_hash] = memory
        if len(candidates) > max(batch_size, n_results * 4):
            newest = sorted(
                candidates.values(),
                key=lambda memory: memory.created_at or 0.0,
                reverse=True,
            )[:n_results]
            candidates.clear()
            candidates.update({memory.content_hash: memory for memory in newest})

    async def _split_single_timestamp(
        self,
        intervals: List[Tuple[float, float, float]],
        timestamp: float,
        range_start: float,
        range_end: float,
        batch_size: int,
        store_filter: Optional[str],
        candidates: Dict[str, Memory],
        n_results: int,
    ) -> None:
        """A saturated range that holds one timestamp: split it and drain that value.

        The range halves cannot shrink further (they bound the same instant), so
        the iteration over the exact filter is what makes progress.
        """
        older_end = math.nextafter(timestamp, float("-inf"))
        newer_start = math.nextafter(timestamp, float("inf"))
        if range_start <= older_end:
            heapq.heappush(intervals, (-older_end, range_start, older_end))
        if newer_start <= range_end:
            heapq.heappush(intervals, (-range_end, newer_start, range_end))

        exact_filter = self._combine_filter(
            self._time_window_filter(timestamp, timestamp), store_filter
        )
        async with aclosing(
            self._iter_time_window_batches(exact_filter, batch_size)
        ) as batches:
            async for exact, raw_count in batches:
                self._remember_live(candidates, exact, n_results, batch_size)
                if len(candidates) >= n_results or raw_count < batch_size:
                    break

    async def _dense_range_fallback(
        self,
        candidates: Dict[str, Memory],
        range_filter: str,
        n_results: int,
        batch_size: int,
    ) -> None:
        """Last resort for an interval too dense to split: read it row by row."""
        if len(candidates) >= n_results:
            return
        rows = await self._iterate_all_rows(range_filter)
        fallback_memories = []
        for row in rows:
            memory = self._entity_to_memory(row)
            if memory is not None:
                fallback_memories.append(memory)
        self._remember_live(candidates, fallback_memories, n_results, batch_size)

    async def _iter_time_window_batches(
        self,
        time_filter: str,
        batch_size: int,
    ) -> AsyncIterator[Tuple[List[Memory], int]]:
        """Yield bounded recall pages and their raw Milvus row counts.

        ``QueryIterator`` owns the official PK-cursor + snapshot protocol. If
        Milvus Lite's channel dies, recreate the iterator from the same
        checkpoint file so the reconnect resumes that snapshot and cursor
        instead of calling ``next()`` on the stale object.
        """
        batch_size = max(1, min(batch_size, _MILVUS_MAX_LIMIT))
        checkpoint_dir = tempfile.mkdtemp(prefix="mcp-milvus-recall-")
        checkpoint_path = os.path.join(checkpoint_dir, "iterator.cp")
        iterator = None
        reconnect_attempts = 0
        try:
            while True:
                if iterator is None:
                    iterator = await self._call_client(
                        "query_iterator",
                        collection_name=self.collection_name,
                        filter=time_filter or "",
                        output_fields=list(self._OUTPUT_FIELDS_BASE),
                        batch_size=batch_size,
                        iterator_cp_file=checkpoint_path,
                    )

                try:
                    async with self._write_lock:
                        batch = await asyncio.to_thread(iterator.next)
                except Exception as exc:  # noqa: BLE001
                    if (
                        self._is_lite
                        and self._is_lite_dead_channel_error(exc)
                        and reconnect_attempts < 2
                    ):
                        reconnect_attempts += 1
                        logger.warning(
                            "Milvus Lite channel died while paging recall; "
                            "resuming iterator from checkpoint: %s",
                            _sanitize_log_value(exc),
                        )
                        old_handler = getattr(iterator, "_cp_file_handler", None)
                        if old_handler is not None:
                            try:
                                old_handler.close()
                            except Exception:  # noqa: BLE001 — best effort
                                pass
                        async with self._write_lock:
                            self._reconnect_lite_client()
                        iterator = None
                        continue
                    raise

                if not batch:
                    break
                memories: List[Memory] = []
                for row in batch:
                    memory = self._entity_to_memory(row)
                    if memory is not None:
                        memories.append(memory)
                yield memories, len(batch)
        finally:
            if iterator is not None:
                try:
                    async with self._write_lock:
                        await asyncio.to_thread(iterator.close)
                except Exception as exc:  # noqa: BLE001 — teardown must not raise
                    logger.debug(
                        "Milvus query iterator close failed (ignored): %s",
                        _sanitize_log_value(exc),
                    )
            try:
                os.unlink(checkpoint_path)
            except OSError as exc:
                logger.debug(
                    "Milvus iterator checkpoint cleanup skipped for %s: %s",
                    _sanitize_log_value(checkpoint_path),
                    _sanitize_log_value(exc),
                )
            try:
                os.rmdir(checkpoint_dir)
            except OSError as exc:
                logger.debug(
                    "Milvus iterator checkpoint directory cleanup skipped for %s: %s",
                    _sanitize_log_value(checkpoint_dir),
                    _sanitize_log_value(exc),
                )

    async def _query_time_window(
        self,
        time_filter: str,
        limit: int,
    ) -> Tuple[List[Memory], int]:
        """Return a bounded page and its raw scalar-query row count."""
        try:
            rows = await self._call_client(
                "query",
                collection_name=self.collection_name,
                filter=time_filter or "",
                output_fields=list(self._OUTPUT_FIELDS_BASE),
                limit=limit,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Milvus time-window query failed: %s",
                _sanitize_log_value(exc),
            )
            raise

        memories: List[Memory] = []
        for row in rows:
            memory = self._entity_to_memory(row)
            if memory is not None:
                memories.append(memory)
        return memories, len(rows)

    async def get_recent_memories(self, n: int = 10) -> List[Memory]:
        return await self.get_all_memories(limit=n, offset=0)

    def listing_tag_key(self, tag: str) -> str:
        """Use the same case-sensitive comparison as the Milvus tag filter."""
        return tag.strip()

    async def get_all_memories(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        include_embeddings: bool = False,
        store: str = "default",
        agent_id: Optional[str] = None,
        exclude_pending: bool = False,
        include_superseded: bool = True,
    ) -> List[Memory]:
        """List memories newest first, optionally filtered and paged.

        ``include_superseded=False`` hides versions replaced by a newer one
        before paging, so ``memory_list`` pages hold current versions only
        (#1803, #1824). The default keeps every live row for export, sync and
        consolidation.
        """
        if not self._ensure_initialized():
            return []

        filters: List[Optional[str]] = []
        filters.append(self._agent_id_filter(agent_id))
        if memory_type is not None:
            safe_type = escape_expr_value(memory_type)
            filters.append(f'memory_type == "{safe_type}"')
        if tags:
            joiner = "and" if tag_match == "all" else "or"
            tag_filter, matched = self._tag_like_clauses(tags, joiner=joiner)
            if matched:
                filters.append(tag_filter)
            else:
                return []

        refused, confine_to = self._store_scope(store)
        if refused:
            return []
        filters.append(self._store_filter(confine_to))

        filter_expr = self._combine_filter(*filters)

        # When stale_days is set, perform cross-collection filtering.
        # Fetch all matching memories first, filter for staleness, then
        # apply pagination manually — mirrors count_all_memories logic.
        if stale_days is not None and stale_days > 0:
            return await self._get_stale_memories(
                filter_expr, stale_days, limit=limit, offset=offset,
                include_embeddings=include_embeddings,
                drop_superseded=not include_superseded,
            )

        return await self._query_memories(
            filter_expr=filter_expr,
            limit=limit,
            offset=offset,
            sort_desc_key="created_at",
            include_embeddings=include_embeddings,
            drop_superseded=not include_superseded,
        )

    async def get_all_memories_with_store(self) -> List[Tuple[Memory, str]]:
        """Every row, newest first, paired with the store it belongs to.

        The same scan as ``get_all_memories(limit=None, store=None)``, with
        ``store`` added to the requested fields, so the entity rebuild checks one
        list against ``count_all_memories`` and attributes every pair from that
        same list (#2123). Rows of a collection without the field, and rows
        written without the key, report ``"default"``, as :meth:`_row_store`
        does everywhere else. Tombstoned rows are left out, as they are from
        that count.
        """
        if not self._ensure_initialized():
            return []
        rows = await self._iterate_all_rows("", with_store=True)
        pairs: List[Tuple[Memory, str]] = []
        for row in rows:
            if not self._row_is_live(row):
                continue
            mem = self._entity_to_memory(row)
            if mem is not None:
                pairs.append((mem, self._row_store(row)))
        pairs.sort(key=lambda pair: pair[0].created_at or 0.0, reverse=True)
        return pairs

    async def count_all_memories(
        self,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        store: str = "default",
        agent_id: Optional[str] = None,
        include_superseded: bool = True,
    ) -> int:
        """Count memories matching the filters.

        ``include_superseded=False`` leaves out versions replaced by a newer
        one, matching ``get_all_memories`` so ``memory_list`` totals and
        ``has_more`` agree with its pages (#1803, #1824). Tombstoned rows are
        left out for the same reason: the listings drop them.
        Destructive maintenance propagates count errors via its read policy.
        """
        if not self._ensure_initialized():
            if should_raise_read_error():
                raise RuntimeError("Milvus memory storage is not initialized")
            return 0

        filters: List[Optional[str]] = []
        filters.append(self._agent_id_filter(agent_id))
        if memory_type is not None:
            safe_type = escape_expr_value(memory_type)
            filters.append(f'memory_type == "{safe_type}"')
        if tags:
            joiner = "and" if tag_match == "all" else "or"
            tag_filter, matched = self._tag_like_clauses(tags, joiner=joiner)
            if matched:
                filters.append(tag_filter)
            else:
                return 0

        refused, confine_to = self._store_scope(store)
        if refused:
            return 0
        filters.append(self._store_filter(confine_to))

        filter_expr = self._combine_filter(*filters)

        # When stale_days is set, perform cross-collection filtering
        if stale_days is not None and stale_days > 0:
            return await self._count_stale_memories(
                filter_expr, stale_days, drop_superseded=not include_superseded,
            )

        # Tombstones and superseded_by both live in the metadata JSON, which
        # Milvus cannot filter on, so the rows are scanned and counted here.
        try:
            rows = await self._drain_live_rows(filter_expr, ["id"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("count_all_memories failed: %s", _sanitize_log_value(exc))
            if should_raise_read_error():
                raise
            return 0
        if include_superseded:
            return len(rows)
        return sum(1 for row in rows if not self._row_is_superseded(row))

    @staticmethod
    def _row_is_superseded(row: Dict[str, Any]) -> bool:
        """True for a raw row whose metadata names a replacing version."""
        metadata = _safe_json_loads(row.get("metadata", ""), "milvus_superseded_row")
        return bool(metadata.get("superseded_by"))

    async def _drain_live_rows(
        self, filter_expr: str, output_fields: List[str],
    ) -> List[Dict[str, Any]]:
        """Rows under ``filter_expr`` that carry no soft-delete tombstone.

        The live totals are counted from this one scan. ``count(*)`` cannot look
        inside the metadata JSON, and pairing it with a second read for the
        tombstones lets a write between the two reads count a deleted row as
        live or a live row twice (#2136).
        """
        # A full scan per count. A scalar ``deleted`` field would let count(*)
        # answer this again, should the scan show up on large collections.
        fields = list(dict.fromkeys([*output_fields, "metadata"]))
        rows = await self._drain_rows(filter_expr, fields)
        return [row for row in rows if self._row_is_live(row)]

    async def _drain_stale_rows(
        self, base_filter: str, stale_days: int, drop_superseded: bool,
    ) -> List[Dict[str, Any]]:
        """Live rows under ``base_filter`` not accessed in ``stale_days`` days.

        Cross-references the ``_access`` side-collection; a memory without an
        access record falls back to ``created_at``. Both scans use QueryIterator,
        so neither is cut at the single-query limit cap.

        The stale count and the stale listing both read through here, so a total
        and its pages share one definition. Tombstoned and, when asked,
        superseded rows are dropped before a caller slices, so neither can take
        a page slot (#2133 review).
        """
        threshold = time.time() - stale_days * 86400

        # Drain both collections under a single lock acquisition to avoid deadlock
        async with self._write_lock:
            if self.client is None:
                return []
            all_rows = await asyncio.to_thread(
                self._drain_main_ids_and_created_at, base_filter, True,
            )
            active_rows: List[Dict[str, Any]] = []
            if self._has_access_collection:
                active_rows = await asyncio.to_thread(
                    self._drain_active_hashes, threshold,
                )

        active_hashes = {row.get("id") for row in active_rows if row.get("id")}
        return [
            row for row in all_rows
            if row.get("id")
            and row["id"] not in active_hashes
            and row.get("created_at", 0) < threshold
            and self._row_is_live(row)
            and not (drop_superseded and self._row_is_superseded(row))
        ]

    async def _count_stale_memories(
        self, base_filter: str, stale_days: int, drop_superseded: bool = False,
    ) -> int:
        """Count memories not accessed in the last ``stale_days`` days."""
        try:
            return len(await self._drain_stale_rows(base_filter, stale_days, drop_superseded))
        except Exception as exc:  # noqa: BLE001
            logger.warning("_count_stale_memories failed: %s", _sanitize_log_value(exc))
            return 0

    async def _get_stale_memories(
        self,
        base_filter: str,
        stale_days: int,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
        include_embeddings: bool = False,
        drop_superseded: bool = False,
    ) -> List[Memory]:
        """Return memories not accessed in the last ``stale_days`` days.

        Reads the same rows as ``_count_stale_memories`` but returns full
        Memory objects instead of a count.  Pagination (limit/offset) is
        applied *after* the staleness and live-row filtering.
        """
        try:
            stale_rows = await self._drain_stale_rows(base_filter, stale_days, drop_superseded)
        except Exception as exc:  # noqa: BLE001
            logger.warning("_get_stale_memories failed: %s", _sanitize_log_value(exc))
            return []

        if not stale_rows:
            return []

        stale_rows.sort(
            key=lambda row: (row.get("created_at", 0), row.get("id", "")),
            reverse=True,
        )
        stale_hashes = [row["id"] for row in stale_rows]

        # Apply pagination to the stale set
        # Pagination follows the explicit deterministic stale ordering above.
        paginated = stale_hashes[offset:]
        if limit is not None:
            paginated = paginated[:limit]

        if not paginated:
            return []

        # Fetch full Memory objects for the paginated stale hashes
        hash_filter_parts = [
            f'id == "{h.replace(chr(34), "")}"' for h in paginated
        ]
        hash_filter = " or ".join(hash_filter_parts)

        return await self._query_memories(
            filter_expr=hash_filter,
            limit=len(paginated),
            sort_desc_key="created_at",
            include_embeddings=include_embeddings,
        )

    async def get_memories_by_time_range(
        self, start_time: float, end_time: float,
        include_embeddings: bool = False, store: Optional[str] = None,
    ) -> List[Memory]:
        if not self._ensure_initialized():
            return []
        refused, confine_to = self._store_scope(store)
        if refused:
            return []
        filter_expr = self._combine_filter(
            f"created_at >= {start_time} and created_at <= {end_time}",
            self._store_filter(confine_to),
        )
        return await self._query_memories(
            filter_expr=filter_expr,
            limit=None,
            sort_desc_key="created_at",
            include_embeddings=include_embeddings,
        )

    async def get_memory_timestamps(self, days: Optional[int] = None, store: Optional[str] = None) -> List[float]:
        if not self._ensure_initialized():
            return []

        refused, confine_to = self._store_scope(store)
        if refused:
            return []

        filter_expr = ""
        if days is not None:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
            filter_expr = f"created_at >= {cutoff}"

        filter_expr = self._combine_filter(filter_expr, self._store_filter(confine_to))
        if not filter_expr:
            filter_expr = ""

        try:
            # Full scan: one query() stops at 16384 rows without saying so (#1785).
            rows = await self._drain_rows(
                filter_expr, self._row_fields(("created_at",))
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_memory_timestamps failed: %s", _sanitize_log_value(exc))
            return []

        timestamps = [
            row["created_at"] for row in rows
            if row.get("created_at") is not None and self._row_is_live(row)
        ]
        return sorted(timestamps, reverse=True)

    # ------------------------------------------------------------------
    # Connection tracking (graph-based)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Access tracking (_access side-collection)
    # ------------------------------------------------------------------

    async def _touch_access(self, hashes: List[str]) -> None:
        """Batch-upsert last_accessed timestamps for retrieved memories.

        Called asynchronously after retrieve() returns results. Failures are
        logged but never propagate — access tracking is best-effort.
        """
        if not self._has_access_collection or not hashes:
            return

        now = time.time()
        rows = [
            {"id": h, "last_accessed": now, "_dummy_vec": [0.0, 0.0]}
            for h in hashes
        ]

        try:
            await self._call_client(
                "upsert",
                collection_name=self._access_collection,
                data=rows,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("_touch_access failed (non-fatal): %s", _sanitize_log_value(exc))

    async def get_access_patterns(
        self, content_hashes: Optional[Sequence[str]] = None
    ) -> Dict[str, datetime]:
        """Return last-accessed timestamps from the _access side-collection.

        Used by the Forgetting engine's decay calculator to compute
        access_boost. Returns ``{content_hash: datetime}`` for memories
        that have been accessed at least once.

        Args:
            content_hashes: Optional candidate window. When given, only these ids are
                drained, so a consolidation run does not pull the whole access
                collection into memory. An empty sequence returns ``{}`` without a
                round trip. ``None`` keeps the previous full-drain behaviour.
        """
        if not self._has_access_collection:
            return {}

        ids: Optional[List[str]] = None
        if content_hashes is not None:
            ids = list(dict.fromkeys(content_hashes))
            if not ids:
                return {}

        try:
            async with self._write_lock:
                if self.client is None:
                    return {}
                rows = await asyncio.to_thread(
                    self._drain_access_records,
                    ids,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_access_patterns failed: %s", _sanitize_log_value(exc))
            return {}

        patterns: Dict[str, datetime] = {}
        for row in rows:
            ts = row.get("last_accessed")
            rid = row.get("id")
            if rid and ts:
                patterns[rid] = datetime.fromtimestamp(ts, tz=timezone.utc)
        return patterns

    def _drain_access_records(
        self, ids: Optional[Sequence[str]] = None
    ) -> List[Dict[str, Any]]:
        """Sync helper that drains rows from the _access collection.

        With ``ids`` the drain is scoped to that candidate window, in chunks so a
        large batch does not build one oversized filter expression.
        """
        assert self.client is not None
        if ids is None:
            return self._drain_access_filter("")
        rows: List[Dict[str, Any]] = []
        ids = list(ids)
        for i in range(0, len(ids), self._ACCESS_ID_CHUNK):
            chunk = ids[i:i + self._ACCESS_ID_CHUNK]
            rows.extend(self._drain_access_filter("id in %s" % json.dumps(list(chunk))))
        return rows

    def _drain_access_filter(self, filter_expr: str) -> List[Dict[str, Any]]:
        """Drain id + last_accessed from the _access collection under a filter."""
        assert self.client is not None
        iterator = self.client.query_iterator(
            collection_name=self._access_collection,
            filter=filter_expr or "",
            output_fields=["id", "last_accessed"],
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            try:
                iterator.close()
            except Exception:  # noqa: BLE001
                pass
        return rows

    def _drain_main_ids_and_created_at(
        self, filter_expr: str, include_metadata: bool = False,
    ) -> List[Dict[str, Any]]:
        """Sync helper that drains id + created_at (and optionally metadata)
        from the main collection."""
        assert self.client is not None
        fields = ["id", "created_at", "metadata"] if include_metadata else ["id", "created_at"]
        iterator = self.client.query_iterator(
            collection_name=self.collection_name,
            filter=filter_expr or "",
            output_fields=fields,
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            try:
                iterator.close()
            except Exception:  # noqa: BLE001
                pass
        return rows

    def _drain_active_hashes(self, threshold: float) -> List[Dict[str, Any]]:
        """Sync helper that drains active (recently accessed) hashes from _access collection."""
        assert self.client is not None
        iterator = self.client.query_iterator(
            collection_name=self._access_collection,
            filter=f"last_accessed >= {threshold}",
            output_fields=["id"],
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            try:
                iterator.close()
            except Exception:  # noqa: BLE001
                pass
        return rows

    async def get_memory_connections(self) -> Dict[str, int]:
        """Return connection counts per memory hash from the graph collection.

        Queries ``{collection_name}_graph`` for all edges and counts how many
        times each hash appears as either ``source_hash`` or ``target_hash``.
        This enables the Forgetting engine to protect highly-connected
        "hub" memories from premature archival.

        Uses ``query_iterator`` to handle arbitrarily large graph collections
        without hitting the single-query limit cap.
        """
        rows = await self._drain_all_graph_edges(
            "get_memory_connections",
            output_fields=[
                "id", "source_hash", "target_hash", "relationship_type",
            ],
        )

        # Count occurrences of each hash (as source or target)
        connections: Dict[str, int] = {}
        for row in rows:
            # Entity links are an index, not memory associations. Their target
            # is an entity key rather than a memory hash, and counting the
            # source row would inflate the memory's retention/relevance score.
            if row.get("relationship_type") == "has_entity":
                continue
            src = row.get("source_hash")
            tgt = row.get("target_hash")
            if src:
                connections[src] = connections.get(src, 0) + 1
            if tgt:
                connections[tgt] = connections.get(tgt, 0) + 1

        return connections

    async def _drain_all_graph_edges(
        self,
        caller: str,
        output_fields: Optional[List[str]] = None,
        filter_expr: str = "",
    ) -> List[Dict[str, Any]]:
        """Drain every edge from ``{collection_name}_graph``.

        Returns an empty list when storage is uninitialized, when the graph
        collection has never been created, or when the scan fails — graph data
        is advisory for every caller here, so a missing graph degrades to "no
        edges" rather than raising.
        """
        graph_collection = f"{self.collection_name}_graph"

        if not self._ensure_initialized():
            return []

        try:
            has_graph = await self._call_client(
                "has_collection",
                collection_name=graph_collection,
            )
            if not has_graph:
                return []
        except Exception:  # noqa: BLE001
            return []

        try:
            async with self._write_lock:
                if self.client is None:
                    return []
                return await asyncio.to_thread(
                    self._drain_graph_edges, graph_collection, output_fields,
                    filter_expr,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "%s: failed to query graph collection: %s",
                _sanitize_log_value(caller),
                _sanitize_log_value(exc),
            )
            return []

    async def _graph_edge_store_scope(
        self, store: Optional[str]
    ) -> Optional[Tuple[Optional[str], str]]:
        """Resolve ``store`` for a graph-collection scan, or None if refused."""
        refused, confine_to = self._store_scope(store)
        if refused:
            return None
        if confine_to is None:
            return (None, "")
        if not await self._graph_collection_has_store():
            return None
        return (confine_to, self._store_filter(confine_to) or "")

    @staticmethod
    def _collect_edge_endpoints(rows: List[Dict[str, Any]]) -> List[str]:
        """Collect sorted distinct non-empty source/target hashes from graph rows."""
        endpoints: set[str] = set()
        for row in rows:
            for key in ("source_hash", "target_hash"):
                value = row.get(key)
                if value:
                    endpoints.add(value)
        return sorted(endpoints)

    @staticmethod
    def _count_live_edge_types(
        rows: List[Dict[str, Any]], live_hashes: set[str]
    ) -> Dict[str, int]:
        """Count edge relationship types whose endpoints are both in ``live_hashes``."""
        distribution: Dict[str, int] = {}
        for row in rows:
            if (
                row.get("source_hash") in live_hashes
                and row.get("target_hash") in live_hashes
            ):
                rel_type = row.get("relationship_type") or "untyped"
                distribution[rel_type] = distribution.get(rel_type, 0) + 1
        return dict(
            sorted(distribution.items(), key=lambda kv: (-kv[1], kv[0]))
        )

    async def get_relationship_type_distribution(
        self, store: Optional[str] = None
    ) -> Dict[str, int]:
        """Return edge counts per relationship type from the graph collection.

        Mirrors the SQLite ``GROUP BY relationship_type`` aggregate over live
        memory endpoints, including its mapping of NULL/empty types to
        ``"untyped"``. Milvus has no GROUP BY, so the edges are drained and
        counted in Python.

        Args:
            store: Store to count in, or None for all stores.

        Returns:
            Dictionary mapping relationship type names to counts, ordered by
            count descending and type name ascending.
        """
        resolved = await self._graph_edge_store_scope(store)
        if resolved is None:
            return {}
        confine_to, edge_filter = resolved

        rows = await self._drain_all_graph_edges(
            "get_relationship_type_distribution",
            filter_expr=edge_filter,
            output_fields=["id", "source_hash", "target_hash", "relationship_type"],
        )
        if not rows:
            return {}

        endpoints = self._collect_edge_endpoints(rows)
        live_hashes = (
            await self._fetch_live_hashes(endpoints, store=confine_to)
            if endpoints
            else set()
        )
        return self._count_live_edge_types(rows, live_hashes)

    _GET_BY_ID_CHUNK = 500

    async def _fetch_memories_by_hashes(
        self, hashes: List[str], store: Optional[str] = None
    ) -> List[Memory]:
        """Fetch memories by primary key, chunked to bound each RPC's size.

        Hashes with no surviving row are silently skipped — callers here treat
        a missing memory as "not renderable", not as an error.
        """
        if not hashes or not self._ensure_initialized():
            return []

        memories: List[Memory] = []
        for start in range(0, len(hashes), self._GET_BY_ID_CHUNK):
            chunk = hashes[start:start + self._GET_BY_ID_CHUNK]
            try:
                rows = await self._call_client(
                    "get",
                    collection_name=self.collection_name,
                    ids=chunk,
                    output_fields=self._row_fields(self._OUTPUT_FIELDS),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batch hash fetch failed: %s", _sanitize_log_value(exc))
                continue
            for row in rows or []:
                memory = self._entity_to_memory(row)
                if memory is None or memory.metadata.get("deleted_at") is not None:
                    continue
                if store is not None and self._row_store(row) != store:
                    continue
                memories.append(memory)
        return memories

    async def _fetch_live_hashes(
        self, hashes: List[str], store: Optional[str] = None
    ) -> set[str]:
        """Return the subset of ``hashes`` with a live memory row.

        Graph ranking only needs primary keys and tombstone status, so this uses
        bounded scalar queries instead of loading full memory records for every
        endpoint in a potentially large graph.

        ``store`` also drops rows whose memory currently lives elsewhere. An edge
        outlives its memory when ``_delete_graph_edges()`` fails, and the hash can
        be re-stored in another store, so the edge's own store cannot be trusted
        (#1958 review).
        """
        if not hashes or not self._ensure_initialized():
            return set()

        live: set[str] = set()
        for start in range(0, len(hashes), self._GET_BY_ID_CHUNK):
            chunk = hashes[start:start + self._GET_BY_ID_CHUNK]
            id_list = ", ".join(f'"{escape_expr_value(value)}"' for value in chunk)
            try:
                rows = await self._call_client(
                    "query",
                    collection_name=self.collection_name,
                    filter=f"id in [{id_list}]",
                    output_fields=self._row_fields(("id", "metadata")),
                    limit=len(chunk),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Batch live-hash query failed: %s",
                    _sanitize_log_value(exc),
                )
                continue
            for row in rows or []:
                row_id = row.get("id")
                if not row_id or not self._row_is_live(row):
                    continue
                if store is not None and self._row_store(row) != store:
                    continue
                live.add(row_id)
        return live

    async def get_graph_visualization_data(
        self,
        limit: int = 100,
        min_connections: int = 1,
        store: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return D3-compatible graph data for the analytics dashboard.

        ``store`` is accepted for BaseStorage parity; this single-collection
        backend has no partition key to apply.

        Node connection counts use DISTINCT targets per source, matching
        SQLite's ``COUNT(DISTINCT mg.target_hash)``. Edges are restricted to
        pairs where both endpoints made the node cut, so the rendered graph has
        no dangling edges.
        """
        empty: Dict[str, Any] = {
            "nodes": [],
            "edges": [],
            "meta": {
                "total_nodes": 0,
                "total_edges": 0,
                "min_connections": min_connections,
                "limit": limit,
            },
        }

        if limit <= 0:
            return empty

        refused, confine_to = self._store_scope(store)
        if refused:
            return empty
        edge_filter = ""
        if confine_to is not None:
            # Edges carry the store since #2119. A graph collection created
            # before that has none, so a named store fails closed here instead
            # of rendering every partition (#1958).
            if not await self._graph_collection_has_store():
                return empty
            edge_filter = self._store_filter(confine_to) or ""

        rows = await self._drain_all_graph_edges(
            "get_graph_visualization_data",
            filter_expr=edge_filter,
            output_fields=[
                "id", "source_hash", "target_hash",
                "relationship_type", "similarity", "connection_types",
            ],
        )
        if not rows:
            return empty

        # Build raw source candidates first, then resolve liveness in bounded
        # batches. SQLite's node query joins both endpoint memories with
        # ``deleted_at IS NULL``; if Milvus ranks first, a dead target can fill
        # the requested node limit and crowd out live memories.
        targets_by_source: Dict[str, set] = {}
        for row in rows:
            # has_entity targets are entity keys, not memory hashes. They are
            # never renderable nodes, so counting them makes isolated memories
            # appear connected and can incorrectly pass min_connections.
            if row.get("relationship_type") == "has_entity":
                continue
            src = row.get("source_hash")
            tgt = row.get("target_hash")
            if src and tgt:
                targets_by_source.setdefault(src, set()).add(tgt)
                # A directed edge is stored once; without the reverse entry its
                # target is never a candidate node (same rule as SQLite).
                targets_by_source.setdefault(tgt, set()).add(src)

        candidates = sorted(
            targets_by_source.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        )
        if not candidates:
            return empty

        selected_counts: Dict[str, int] = {}
        batch_size = max(10, min(limit * 2, 100))
        index = 0
        while index < len(candidates):
            if len(selected_counts) >= limit:
                cutoff = min(selected_counts.values())
                if len(candidates[index][1]) <= cutoff:
                    break

            batch = candidates[index:index + batch_size]
            lookup_hashes = {src for src, _targets in batch}
            for _src, targets in batch:
                lookup_hashes.update(targets)
            live_hashes = await self._fetch_live_hashes(
                sorted(lookup_hashes), store=confine_to
            )

            for src, targets in batch:
                if src not in live_hashes:
                    continue
                connection_count = len(targets & live_hashes)
                if connection_count >= min_connections:
                    selected_counts[src] = connection_count

            if len(selected_counts) > limit:
                selected_counts = dict(sorted(
                    selected_counts.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:limit])
            index += len(batch)

        ranked = sorted(
            selected_counts.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]
        if not ranked:
            return empty

        connection_counts = dict(ranked)
        node_hashes = set(connection_counts)

        memories = await self._fetch_memories_by_hashes(
            sorted(node_hashes), store=confine_to
        )
        memories = [
            memory for memory in memories
            if memory.content_hash in node_hashes
        ]
        nodes = []
        for memory in memories:
            metadata = memory.metadata or {}
            nodes.append({
                "id": memory.content_hash,
                "type": memory.memory_type or "untyped",
                "content": (memory.content or "")[:100],
                "connections": connection_counts.get(memory.content_hash, 0),
                "created_at": memory.created_at,
                "updated_at": memory.updated_at,
                "quality_score": metadata.get("quality_score", 0.5),
                "tags": list(memory.tags or []),
            })

        # A hash can carry edges without a surviving memory row (Milvus deletes
        # are hard, and edge cleanup is best-effort). Drop those from the edge
        # set too so nodes and edges stay consistent.
        rendered = {node["id"] for node in nodes}
        edges = [
            {
                "source": row["source_hash"],
                "target": row["target_hash"],
                "relationship_type": row.get("relationship_type") or "related",
                "similarity": (
                    row["similarity"] if row.get("similarity") is not None else 0.5
                ),
                "connection_types": row.get("connection_types") or "",
            }
            for row in rows
            if row.get("source_hash") in rendered and row.get("target_hash") in rendered
        ]

        nodes.sort(key=lambda n: n["connections"], reverse=True)
        return {
            "nodes": nodes,
            "edges": edges,
            "meta": {
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "min_connections": min_connections,
                "limit": limit,
            },
        }

    def _drain_graph_edges(
        self,
        graph_collection: str,
        output_fields: Optional[List[str]] = None,
        filter_expr: str = "",
    ) -> List[Dict[str, Any]]:
        """Sync helper that drains all edges from the graph collection.

        Deduplicates by primary-key ``id`` to defend against the same Milvus
        Lite double-batch bug handled in :meth:`_drain_query_iterator`.
        """
        assert self.client is not None
        iterator = self.client.query_iterator(
            collection_name=graph_collection,
            filter=filter_expr,
            output_fields=output_fields or ["id", "source_hash", "target_hash"],
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        seen_ids: set = set()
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

    _QUERY_ITER_BATCH = 1000
    # Milvus filter expressions are strings; chunk candidate-id drains so a large
    # consolidation batch does not build one oversized `id in [...]` expression.
    _ACCESS_ID_CHUNK = 500

    async def _query_memories(
        self,
        filter_expr: str,
        limit: Optional[int],
        offset: int = 0,
        sort_desc_key: Optional[str] = None,
        include_embeddings: bool = False,
        drop_superseded: bool = False,
    ) -> List[Memory]:
        """Stream rows via ``QueryIterator`` and return sorted, sliced ``Memory``
        objects.

        Iterating avoids the silent 16384-row truncation that a plain
        ``client.query(limit=...)`` imposes: the cap only applies per RPC, not
        per scan, so a filter that selects more than 16384 matching rows used
        to return an arbitrary window. Sorting is still done client-side
        (Milvus Lite has no server-side ``order_by``), but it is now applied
        to the full matching set rather than to a random subset.

        Args:
            limit: Maximum number of memories to return after sorting and
                ``offset``. ``None`` returns every match. Callers that mean
                "all" must pass ``None``: passing ``_MILVUS_MAX_LIMIT`` threw
                away everything past 16384 rows after draining it (#1785).
            include_embeddings: If True, request the ``vector`` field from
                Milvus and populate ``Memory.embedding`` on the returned
                objects. Used by the consolidation pipeline. Default False
                keeps the CRUD cost envelope unchanged.
            drop_superseded: If True, leave out memories replaced by a newer
                version (``metadata.superseded_by`` set). Applied before
                ``offset`` and ``limit`` so a page is filled with current
                versions, like the SQL predicate on sqlite-vec (#1824).
        """
        if limit is not None and limit <= 0:
            return []
        rows = await self._iterate_all_rows(
            filter_expr, include_embeddings=include_embeddings,
        )
        memories: List[Memory] = []
        hydrated = 0
        for row in rows:
            # Milvus keeps the tombstone inside metadata, so a listing has to
            # drop it here; every other backend does it in SQL (#2133 review).
            if not self._row_is_live(row):
                continue
            mem = self._entity_to_memory(row, include_embedding=include_embeddings)
            if mem is not None:
                memories.append(mem)
                if mem.embedding:
                    hydrated += 1

        if include_embeddings:
            self._log_hydration_stats(memories, hydrated)

        if drop_superseded:
            memories = [m for m in memories if not m.metadata.get("superseded_by")]

        if sort_desc_key:
            memories.sort(key=lambda m: getattr(m, sort_desc_key) or 0.0, reverse=True)

        if offset:
            memories = memories[offset:]
        return memories if limit is None else memories[:limit]

    def _log_hydration_stats(
        self,
        memories: List[Memory],
        hydrated: int,
    ) -> None:
        """Emit a DEBUG counter and, at most, one WARNING when no row hydrated.

        Called only when a consolidation read path ran with
        ``include_embeddings=True``. The caller passes a pre-computed
        ``hydrated`` count to avoid a second O(n) scan of the already-built
        ``memories`` list (see PR #885 review feedback). Never logs raw
        vector values — only integer counts and the collection name.
        """
        total = len(memories)
        logger.debug(
            "Milvus hydration: %d/%d memories returned with embeddings",
            hydrated, total,
        )
        if total > 0 and hydrated == 0:
            logger.warning(
                "Milvus collection '%s' returned %d rows but none carried a "
                "usable vector — the collection may be missing vector data.",
                self.collection_name, total,
            )

    async def _iterate_all_rows(
        self,
        filter_expr: str,
        include_embeddings: bool = False,
        with_store: bool = False,
    ) -> List[Dict[str, Any]]:
        """Collect every row matching ``filter_expr`` using ``QueryIterator``.

        One lock-acquisition covers the full iteration so other coroutines
        can't interleave RPCs on the shared pymilvus channel.

        Args:
            include_embeddings: If True, request the ``vector`` field in
                ``output_fields`` so :meth:`_entity_to_memory` can hydrate
                ``Memory.embedding``.
            with_store: If True, also request ``store`` when the collection
                has it, for :meth:`_row_store`.
        """
        async with self._write_lock:
            if self.client is None:
                raise RuntimeError("MilvusMemoryStorage was not initialized")
            return await self._scan_with_lite_retry(
                self._drain_query_iterator, filter_expr, include_embeddings,
                with_store,
            )

    async def _scan_with_lite_retry(self, drain, *args):
        """Run a sync ``QueryIterator`` drain in a worker thread, recovering a
        dead Milvus Lite channel once.

        Gives full scans the recovery ``_call_client`` gives single RPCs: on
        Milvus Lite a channel that died while idle (milvus-lite #334) gets one
        reconnect and the scan starts over (#1782). Any other error, and any
        error on a remote server, propagates. The caller must hold
        ``self._write_lock``.
        """
        try:
            return await asyncio.to_thread(drain, *args)
        except Exception as exc:
            if not (getattr(self, "_is_lite", False) and self._is_lite_dead_channel_error(exc)):
                raise
            logger.warning(
                "Milvus Lite channel died during query_iterator (%s) — "
                "reconnecting and rescanning once (upstream milvus-lite issue #334)",
                _sanitize_log_value(exc),
            )
            self._reconnect_lite_client()
            return await asyncio.to_thread(drain, *args)

    def _drain_query_iterator(
        self,
        filter_expr: str,
        include_embeddings: bool = False,
        with_store: bool = False,
    ) -> List[Dict[str, Any]]:
        """Sync helper that drains a ``QueryIterator`` into a plain list.

        Deduplicates by primary-key ``id`` to defend against a Milvus Lite bug
        where the last batch of records is returned a second time before the
        iterator signals end-of-data with an empty batch.
        """
        assert self.client is not None
        fields = (
            self._OUTPUT_FIELDS_WITH_VECTOR
            if include_embeddings
            else self._OUTPUT_FIELDS_BASE
        )
        if with_store:
            fields = tuple(self._row_fields(fields))
        iterator = self.client.query_iterator(
            collection_name=self.collection_name,
            filter=filter_expr or "",
            output_fields=list(fields),
            batch_size=self._QUERY_ITER_BATCH,
        )
        rows: List[Dict[str, Any]] = []
        seen_ids: set = set()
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
            except Exception:  # noqa: BLE001 — teardown must not raise
                pass
        return rows

    # -- Teardown ------------------------------------------------------------

    async def close(self) -> None:
        if self.client is None:
            return
        try:
            close = getattr(self.client, "close", None)
            if callable(close):
                await asyncio.to_thread(close)
        except Exception as exc:  # noqa: BLE001 — teardown must never raise
            logger.debug("MilvusClient.close failed (ignored): %s", _sanitize_log_value(exc))
        finally:
            self.client = None
            self._initialized = False
