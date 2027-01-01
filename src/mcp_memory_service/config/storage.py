"""Storage backend configuration — content limits, SQLite-vec, Cloudflare, Milvus, Hybrid."""
import os
import sys
import logging

from .base import (
    BASE_DIR,
    STORAGE_BACKEND,
    safe_get_int_env,
    safe_get_float_env,
    safe_get_optional_int_env,
    safe_get_bool_env,
)
from ..compat import _sanitize_log_value

logger = logging.getLogger(__name__)


def warn_unrecognized_path_var(environ: dict) -> str | None:
    """Check for unrecognized MCP_MEMORY_* environment variables that look like path settings.
    
    Args:
        environ: Environment dictionary (typically os.environ)
        
    Returns:
        Warning message string if unrecognized path-like vars found and no correct path vars set,
        None otherwise.
        
    The function warns when:
    1. An unrecognized MCP_MEMORY_* variable exists that contains PATH/DB/DIR (case-insensitive)
    2. AND neither MCP_MEMORY_SQLITE_PATH nor MCP_MEMORY_SQLITEVEC_PATH is set
    
    This helps users catch common typos like MCP_MEMORY_DB_PATH instead of MCP_MEMORY_SQLITE_PATH.
    """
    # Set of recognized MCP_MEMORY_* environment variables (16 total from spec)
    recognized_vars = {
        'MCP_MEMORY_ALLOW_HASH_EMBEDDINGS',
        'MCP_MEMORY_ALLOW_SELF_SIGNED_CERTS',
        'MCP_MEMORY_ARCHIVE_PATH',
        'MCP_MEMORY_BACKUPS_PATH',
        'MCP_MEMORY_BASE_DIR',
        'MCP_MEMORY_INCLUDE_HOSTNAME',
        'MCP_MEMORY_INTEGRITY_CHECK_ENABLED',
        'MCP_MEMORY_INTEGRITY_CHECK_INTERVAL',
        'MCP_MEMORY_OFFLINE',
        'MCP_MEMORY_ONNX_ALLOW_DOWNLOAD',
        'MCP_MEMORY_ONNX_PROVIDERS',
        'MCP_MEMORY_SQLITE_PATH',
        'MCP_MEMORY_SQLITE_PRAGMAS',
        'MCP_MEMORY_SQLITEVEC_PATH',
        'MCP_MEMORY_STORAGE_BACKEND',
        'MCP_MEMORY_USE_ONNX'
    }
    
    # Known correct path variables
    correct_path_vars = {'MCP_MEMORY_SQLITE_PATH', 'MCP_MEMORY_SQLITEVEC_PATH'}
    
    # Check if any correct path var is already set
    if any(environ.get(var) for var in correct_path_vars):
        return None
    
    # Find unrecognized MCP_MEMORY_* vars that look like path settings
    path_like_keywords = {'path', 'db', 'dir'}
    unrecognized_path_vars = []
    
    for key in environ:
        if key.startswith('MCP_MEMORY_') and key not in recognized_vars:
            # Check if variable name contains path-like keywords (case-insensitive)
            key_lower = key.lower()
            if any(keyword in key_lower for keyword in path_like_keywords):
                unrecognized_path_vars.append(key)
    
    if unrecognized_path_vars:
        # Return warning for the first unrecognized path-like var found.
        # Sanitize the raw env-var name (user-controlled) at the source to prevent
        # log injection via newline/escape characters reaching the logger.
        var_name = _sanitize_log_value(unrecognized_path_vars[0])
        return (f"Unrecognized env var '{var_name}' looks like a database path setting "
                f"but is not read by the service. Did you mean MCP_MEMORY_SQLITE_PATH? "
                f"Falling back to default.")
    
    return None

# =============================================================================
# Content Length Limits Configuration (v7.5.0+)
# =============================================================================

# Backend-specific content length limits based on embedding model constraints
# These limits prevent embedding failures and enable automatic content splitting

# Cloudflare: BGE-base-en-v1.5 model has 512 token limit
# Using 800 characters as safe limit (~400 tokens with overhead)
CLOUDFLARE_MAX_CONTENT_LENGTH = safe_get_int_env(
    'MCP_CLOUDFLARE_MAX_CONTENT_LENGTH',
    default=800,
    min_value=100,
    max_value=10000
)

# SQLite-vec: No inherent limit (local storage)
# Set to None for unlimited, or configure via environment variable
SQLITEVEC_MAX_CONTENT_LENGTH = safe_get_optional_int_env(
    'MCP_SQLITEVEC_MAX_CONTENT_LENGTH',
    default=None,
    min_value=100,
    max_value=10000
)

# Hybrid: Constrained by Cloudflare secondary storage (configurable)
HYBRID_MAX_CONTENT_LENGTH = safe_get_int_env(
    'MCP_HYBRID_MAX_CONTENT_LENGTH',
    default=CLOUDFLARE_MAX_CONTENT_LENGTH,
    min_value=100,
    max_value=10000
)

# Enable automatic content splitting when limits are exceeded
ENABLE_AUTO_SPLIT = safe_get_bool_env('MCP_ENABLE_AUTO_SPLIT', default=True)

# Content splitting configuration
CONTENT_SPLIT_OVERLAP = safe_get_int_env(
    'MCP_CONTENT_SPLIT_OVERLAP',
    default=50,
    min_value=0,
    max_value=500
)
CONTENT_PRESERVE_BOUNDARIES = safe_get_bool_env('MCP_CONTENT_PRESERVE_BOUNDARIES', default=True)

logger.info("Content length limits - Cloudflare: %s, SQLite-vec: %s, Auto-split: %s", CLOUDFLARE_MAX_CONTENT_LENGTH, 'unlimited' if SQLITEVEC_MAX_CONTENT_LENGTH is None else SQLITEVEC_MAX_CONTENT_LENGTH, ENABLE_AUTO_SPLIT)

# =============================================================================
# End Content Length Limits Configuration
# =============================================================================

def read_sqlite_vec_path() -> str:
    """Return the SQLite-vec path from the environment and create its directory.

    SQLITE_VEC_PATH is only set when the configured backend needs it. The CLI calls this
    when --storage-backend names SQLite-vec next to another configured backend.
    """
    # Try multiple environment variable names for SQLite-vec path
    sqlite_vec_path = None
    for env_var in ['MCP_MEMORY_SQLITE_PATH', 'MCP_MEMORY_SQLITEVEC_PATH']:
        if path := os.getenv(env_var):
            sqlite_vec_path = os.path.expanduser(path)
            logger.info("Using %s=%s for SQLite-vec database path", _sanitize_log_value(env_var), _sanitize_log_value(path))
            break
    
    # If no environment variable is set, use the default path
    if not sqlite_vec_path:
        sqlite_vec_path = os.path.join(BASE_DIR, 'sqlite_vec.db')
        logger.info("No SQLite-vec path environment variable found, using default: %s", _sanitize_log_value(sqlite_vec_path))
        
        # Check for unrecognized path-like environment variables
        if warning_msg := warn_unrecognized_path_var(os.environ):
            logger.warning(warning_msg)
    
    # Ensure directory exists for SQLite database
    sqlite_dir = os.path.dirname(sqlite_vec_path)
    if sqlite_dir:
        os.makedirs(sqlite_dir, exist_ok=True)
    
    logger.info(
        "Using SQLite-vec database path: %s", _sanitize_log_value(sqlite_vec_path)
    )
    return sqlite_vec_path


# SQLite-vec specific configuration (also needed for hybrid backend)
SQLITE_VEC_PATH = (
    read_sqlite_vec_path() if STORAGE_BACKEND in ('sqlite_vec', 'hybrid') else None
)


MCP_HYBRID_SECONDARY_BACKEND = os.getenv(
    "MCP_HYBRID_SECONDARY_BACKEND", "cloudflare"
).lower()


def _read_cloudflare_config() -> dict:
    """Load the Cloudflare constructor arguments, reporting only missing names."""
    required = {
        "api_token": os.getenv("CLOUDFLARE_API_TOKEN"),
        "account_id": os.getenv("CLOUDFLARE_ACCOUNT_ID"),
        "vectorize_index": os.getenv("CLOUDFLARE_VECTORIZE_INDEX"),
        "d1_database_id": os.getenv("CLOUDFLARE_D1_DATABASE_ID"),
    }
    missing = [
        f"CLOUDFLARE_{key.upper()}" for key, value in required.items() if not value
    ]
    if missing:
        raise ValueError(
            "Missing required environment variables for Cloudflare backend: "
            + ", ".join(missing)
            + ". For local-only storage, set MCP_MEMORY_STORAGE_BACKEND=sqlite_vec"
            " and change any explicit CLI override to --storage-backend sqlite_vec."
        )
    return {
        **required,
        "r2_bucket": os.getenv("CLOUDFLARE_R2_BUCKET"),
        "embedding_model": os.getenv(
            "CLOUDFLARE_EMBEDDING_MODEL", "@cf/baai/bge-base-en-v1.5"
        ),
        "large_content_threshold": safe_get_int_env(
            "CLOUDFLARE_LARGE_CONTENT_THRESHOLD", 1048576
        ),
        "max_retries": safe_get_int_env("CLOUDFLARE_MAX_RETRIES", 3),
        "base_delay": safe_get_float_env("CLOUDFLARE_BASE_DELAY", 1.0),
    }


_cloudflare_config = {}
if STORAGE_BACKEND == "cloudflare" or (
    STORAGE_BACKEND == "hybrid" and MCP_HYBRID_SECONDARY_BACKEND != "http"
):
    try:
        _cloudflare_config = _read_cloudflare_config()
    except ValueError as exc:
        logger.error("%s", _sanitize_log_value(exc))
        sys.exit(1)

# Keep the existing config exports, including None for backends without Cloudflare.
CLOUDFLARE_API_TOKEN = _cloudflare_config.get("api_token")
CLOUDFLARE_ACCOUNT_ID = _cloudflare_config.get("account_id")
CLOUDFLARE_VECTORIZE_INDEX = _cloudflare_config.get("vectorize_index")
CLOUDFLARE_D1_DATABASE_ID = _cloudflare_config.get("d1_database_id")
CLOUDFLARE_R2_BUCKET = _cloudflare_config.get("r2_bucket")
CLOUDFLARE_EMBEDDING_MODEL = _cloudflare_config.get("embedding_model")
CLOUDFLARE_LARGE_CONTENT_THRESHOLD = _cloudflare_config.get("large_content_threshold")
CLOUDFLARE_MAX_RETRIES = _cloudflare_config.get("max_retries")
CLOUDFLARE_BASE_DELAY = _cloudflare_config.get("base_delay")


def cloudflare_config() -> dict:
    """Return validated Cloudflare settings."""
    # The CLI can select --storage-backend cloudflare or hybrid after importing
    # a SQLite config.
    if not _cloudflare_config:
        return _read_cloudflare_config()
    return _cloudflare_config.copy()


def hybrid_cloudflare_config() -> dict | None:
    """Return validated settings for hybrid storage, or None for an HTTP secondary."""
    if MCP_HYBRID_SECONDARY_BACKEND == "http":
        return None
    return cloudflare_config()


if _cloudflare_config:
    logger.info("Using Cloudflare backend with:")
    logger.info("  Vectorize Index: %s", _sanitize_log_value(CLOUDFLARE_VECTORIZE_INDEX))
    logger.info("  D1 Database: %s", _sanitize_log_value(CLOUDFLARE_D1_DATABASE_ID))
    logger.info("  R2 Bucket: %s", _sanitize_log_value(CLOUDFLARE_R2_BUCKET or 'Not configured'))
    logger.info("  Embedding Model: %s", _sanitize_log_value(CLOUDFLARE_EMBEDDING_MODEL))
    logger.info("  Large Content Threshold: %s bytes", CLOUDFLARE_LARGE_CONTENT_THRESHOLD)

# HTTP secondary settings are also used by programmatic hybrid instances.
MCP_HYBRID_SECONDARY_URL = os.getenv('MCP_HYBRID_SECONDARY_URL')
MCP_HYBRID_SECONDARY_API_KEY = os.getenv('MCP_HYBRID_SECONDARY_API_KEY')

# HTTP Secondary backend authentication configuration (R9b) - Available regardless of global backend
MCP_HYBRID_SECONDARY_AUTH_STYLE = os.getenv('MCP_HYBRID_SECONDARY_AUTH_STYLE', 'bearer').lower()
if MCP_HYBRID_SECONDARY_AUTH_STYLE not in ('bearer', 'x-api-key'):
    logger.warning("Invalid MCP_HYBRID_SECONDARY_AUTH_STYLE '%s', falling back to 'bearer'", MCP_HYBRID_SECONDARY_AUTH_STYLE)
    MCP_HYBRID_SECONDARY_AUTH_STYLE = 'bearer'

MCP_HYBRID_SECONDARY_BASIC_USER = os.getenv('MCP_HYBRID_SECONDARY_BASIC_USER')
MCP_HYBRID_SECONDARY_BASIC_PASS = os.getenv('MCP_HYBRID_SECONDARY_BASIC_PASS')

# Hybrid backend specific configuration
if STORAGE_BACKEND == 'hybrid':
    # Sync service configuration
    HYBRID_SYNC_INTERVAL = safe_get_int_env('MCP_HYBRID_SYNC_INTERVAL', 300, min_value=10)  # 5 minutes default
    HYBRID_BATCH_SIZE = safe_get_int_env('MCP_HYBRID_BATCH_SIZE', 100, min_value=1, max_value=10000)  # Increased from 50 for bulk operations
    HYBRID_QUEUE_SIZE = safe_get_int_env('MCP_HYBRID_QUEUE_SIZE', 2000, min_value=10)  # Increased from 1000 for bulk operations

    # Sync ownership control (v8.27.0+) - Prevents duplicate sync queues
    # Values: "http" (HTTP server only), "mcp" (MCP server only), "both" (both servers sync)
    # Recommended: "http" to avoid duplicate sync work
    HYBRID_SYNC_OWNER = os.getenv('MCP_HYBRID_SYNC_OWNER', 'both').lower()

    # Startup behavior
    HYBRID_SYNC_ON_STARTUP = safe_get_bool_env('MCP_HYBRID_SYNC_ON_STARTUP', True)

    # Drift detection and metadata sync (v8.25.0+)
    HYBRID_SYNC_UPDATES = safe_get_bool_env('MCP_HYBRID_SYNC_UPDATES', True)
    HYBRID_DRIFT_CHECK_INTERVAL = safe_get_int_env('MCP_HYBRID_DRIFT_CHECK_INTERVAL', 3600, min_value=60)  # 1 hour default
    HYBRID_DRIFT_BATCH_SIZE = safe_get_int_env('MCP_HYBRID_DRIFT_BATCH_SIZE', 100, min_value=1)

    # Capacity monitoring cadence. Each check counts rows on Cloudflare, which D1
    # bills as a full table scan, so this runs hourly rather than every sync cycle.
    HYBRID_CAPACITY_CHECK_INTERVAL = safe_get_int_env('MCP_HYBRID_CAPACITY_CHECK_INTERVAL', 3600, min_value=60)

    # Initial sync behavior tuning (v7.5.4+)
    HYBRID_MAX_EMPTY_BATCHES = safe_get_int_env('MCP_HYBRID_MAX_EMPTY_BATCHES', 20, min_value=1)  # Stop after N batches without new syncs

    logger.info("Hybrid storage configuration: sync_interval=%ss, batch_size=%s", HYBRID_SYNC_INTERVAL, HYBRID_BATCH_SIZE)

    # Cloudflare Service Limits (for validation and monitoring)
    CLOUDFLARE_D1_MAX_SIZE_GB = 10  # D1 database hard limit
    CLOUDFLARE_VECTORIZE_MAX_VECTORS = 5_000_000  # Maximum vectors per index
    CLOUDFLARE_MAX_METADATA_SIZE_KB = 10  # Maximum metadata size per vector
    CLOUDFLARE_MAX_FILTER_SIZE_BYTES = 2048  # Maximum filter query size
    CLOUDFLARE_MAX_STRING_INDEX_SIZE_BYTES = 64  # Maximum indexed string size
    CLOUDFLARE_BATCH_INSERT_LIMIT = 200_000  # Maximum batch insert size

    # Limit warning thresholds (percentage)
    CLOUDFLARE_WARNING_THRESHOLD_PERCENT = 80  # Warn at 80% capacity
    CLOUDFLARE_CRITICAL_THRESHOLD_PERCENT = 95  # Critical at 95% capacity
else:
    # Set hybrid-specific variables to None when not using hybrid backend
    HYBRID_SYNC_INTERVAL = None
    HYBRID_BATCH_SIZE = None
    HYBRID_QUEUE_SIZE = None
    HYBRID_SYNC_OWNER = None
    HYBRID_SYNC_ON_STARTUP = None
    HYBRID_SYNC_UPDATES = None
    HYBRID_DRIFT_CHECK_INTERVAL = None
    HYBRID_DRIFT_BATCH_SIZE = None
    HYBRID_CAPACITY_CHECK_INTERVAL = None
    HYBRID_MAX_EMPTY_BATCHES = None

    # HTTP Secondary backend variables (kept for backward compatibility, but main values are always available above)
    # Only the core HTTP secondary backend variables are set to None here, not the auth-specific ones
    # since auth variables should be available even when not using hybrid backend globally

    # Also set limit constants to None
    CLOUDFLARE_D1_MAX_SIZE_GB = None
    CLOUDFLARE_VECTORIZE_MAX_VECTORS = None
    CLOUDFLARE_MAX_METADATA_SIZE_KB = None
    CLOUDFLARE_MAX_FILTER_SIZE_BYTES = None
    CLOUDFLARE_MAX_STRING_INDEX_SIZE_BYTES = None
    CLOUDFLARE_BATCH_INSERT_LIMIT = None
    CLOUDFLARE_WARNING_THRESHOLD_PERCENT = None
    CLOUDFLARE_CRITICAL_THRESHOLD_PERCENT = None

# Milvus backend configuration
# Supports three deployment modes with the same settings:
#   * Milvus Lite (default):    MCP_MILVUS_URI=./milvus.db  (single local file)
#   * Self-hosted Milvus:       MCP_MILVUS_URI=http://localhost:19530
#   * Zilliz Cloud:             MCP_MILVUS_URI=https://xxx.zillizcloud.com + MCP_MILVUS_TOKEN=...
# NOTE: We use MCP_MILVUS_* rather than MILVUS_* because pymilvus's ORM layer
# reserves MILVUS_URI and validates it at import time — a local file path
# in that env var would raise ConnectionConfigException before our code runs.
def read_milvus_config() -> dict:
    """Return the Milvus settings from the environment.

    Creates the directory of a local file.

    Like read_sqlite_vec_path(), for --storage-backend milvus next to another
    configured backend.
    """
    uri = os.getenv('MCP_MILVUS_URI', os.path.join(BASE_DIR, 'milvus.db'))
    token = os.getenv('MCP_MILVUS_TOKEN') or None
    collection_name = os.getenv('MCP_MILVUS_COLLECTION_NAME', 'mcp_memory')

    # Ensure the parent directory exists for Milvus Lite file URIs.
    if not uri.startswith(('http://', 'https://')):
        uri = os.path.expanduser(uri)
        parent = os.path.dirname(uri)
        if parent:
            os.makedirs(parent, exist_ok=True)

    logger.info(
        "Using Milvus backend (uri=%s, collection=%s, auth=%s)",
        _sanitize_log_value(uri),
        _sanitize_log_value(collection_name),
        'yes' if token else 'no',
    )
    return {"uri": uri, "token": token, "collection_name": collection_name}


_milvus_config = read_milvus_config() if STORAGE_BACKEND == 'milvus' else {}
MILVUS_URI = _milvus_config.get("uri")
MILVUS_TOKEN = _milvus_config.get("token")
MILVUS_COLLECTION_NAME = _milvus_config.get("collection_name")

# Database path for HTTP interface (use SQLite-vec by default)
if (STORAGE_BACKEND in ['sqlite_vec', 'hybrid']) and SQLITE_VEC_PATH:
    DATABASE_PATH = SQLITE_VEC_PATH
else:
    # Fallback to a default SQLite-vec path for HTTP interface
    DATABASE_PATH = os.path.join(BASE_DIR, 'memory_http.db')
