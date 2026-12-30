"""Graph database configuration — storage mode, typed edges."""
import os
import logging

from ..compat import _sanitize_log_value, env_is_true

logger = logging.getLogger(__name__)

# =============================================================================
# Graph Database Configuration (v8.51.0+)
# =============================================================================

# Graph storage mode controls how memory associations are stored
# Options:
#   - 'memories_only': Store associations in memories.metadata.associations (backward compatible, v8.48.0 behavior)
#   - 'dual_write': Write to both memories.metadata.associations AND memory_graph table (migration mode, default)
#   - 'graph_only': Write to memory_graph table only (future mode, requires migration complete)
GRAPH_STORAGE_MODE = os.getenv('MCP_GRAPH_STORAGE_MODE', 'dual_write').lower()

# Validate graph storage mode
VALID_GRAPH_MODES = ['memories_only', 'dual_write', 'graph_only']
if GRAPH_STORAGE_MODE not in VALID_GRAPH_MODES:
    logger.warning(
        "Invalid graph storage mode: %s, must be one of %s. Using default 'dual_write'",
        _sanitize_log_value(GRAPH_STORAGE_MODE),
        VALID_GRAPH_MODES,
    )
    GRAPH_STORAGE_MODE = 'dual_write'

logger.info("Graph Storage Mode: %s", GRAPH_STORAGE_MODE)

# Whether consolidation should write association entries to the memories table.
# Associations are already stored in memory_graph (the structured store).
# Set to false to avoid search-result pollution and wasted embedding computation.
# Default: true for backward compatibility.
CONSOLIDATION_STORE_ASSOCIATIONS = env_is_true(
    os.getenv('MCP_CONSOLIDATION_STORE_ASSOCIATIONS', 'true')
)
logger.info("Consolidation store associations in memories table: %s", CONSOLIDATION_STORE_ASSOCIATIONS)

# Whether consolidation supersedes the older memory of a pair that relationship
# inference labels "contradicts" in the top confidence band, which hides it
# from default retrieval. Review-band edges never trigger supersession.
# Default: false until a dedicated contradiction judge is selected and validated
# (#1460). Keyword evidence alone must not hide memories.
CONSOLIDATION_AUTO_SUPERSEDE = env_is_true(
    os.getenv('MCP_CONSOLIDATION_AUTO_SUPERSEDE', 'false')
)
logger.info("Consolidation auto-supersede on contradicts edges: %s", CONSOLIDATION_AUTO_SUPERSEDE)

# Whether the RelationshipInferenceEngine assigns typed edges (fixes, causes,
# contradicts, etc.) during consolidation. When false, inferred edges are kept
# as "related".
# Default: false (#1883). Today's typed labels come from the pair of memory
# types, not from what the two memories say: hand-checked samples from three
# stores found 0 of 139 typed edges correct. Set MCP_TYPED_EDGES_ENABLED=true
# to keep typed labels (the #1457 gates still apply).
TYPED_EDGES_ENABLED = env_is_true(os.getenv('MCP_TYPED_EDGES_ENABLED', 'false'))
logger.info("Typed edge inference enabled: %s", TYPED_EDGES_ENABLED)

# Which database answers graph traversal. ``default`` keeps the backend that
# matches the memory store (SQLite for sqlite_vec/hybrid, Milvus for milvus,
# none for cloudflare). ``hydradb`` sends the association and entity graph to
# a HydraDB Bolt server instead, for any memory backend.
GRAPH_BACKEND = os.getenv("MCP_GRAPH_BACKEND", "default").lower()
_VALID_GRAPH_BACKENDS = ("default", "hydradb")
if GRAPH_BACKEND not in _VALID_GRAPH_BACKENDS:
    logger.warning(
        "Invalid graph backend: %s, must be one of %s. Using default 'default'",
        _sanitize_log_value(GRAPH_BACKEND),
        _VALID_GRAPH_BACKENDS,
    )
    GRAPH_BACKEND = "default"
logger.info("Graph backend: %s", GRAPH_BACKEND)

# Bolt endpoint for MCP_GRAPH_BACKEND=hydradb. The token is a secret: nothing
# in this module logs it. An empty token means the server expects no auth.
HYDRADB_URI = os.getenv("MCP_HYDRADB_URI", "bolt://localhost:7687")
HYDRADB_TOKEN = os.getenv("MCP_HYDRADB_TOKEN", "")
HYDRADB_DATABASE = os.getenv("MCP_HYDRADB_DATABASE", "default")

# =============================================================================
# End Graph Database Configuration
# =============================================================================
