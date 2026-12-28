"""Transport configuration — SSE, HTTP, HTTPS, mDNS, peers, timeouts."""
import os
import logging

from .base import safe_get_bool_env, safe_get_int_env
from ..compat import env_is_true

logger = logging.getLogger(__name__)


def normalize_http_root_path(value: str) -> str:
    """Normalize an optional reverse-proxy path prefix for ASGI and browser URLs."""
    value = value.strip()
    if not value or value == "/":
        return ""
    if any(ord(char) < 32 or char in "?#\\" for char in value):
        raise ValueError("MCP_HTTP_ROOT_PATH must be a URL path without query, fragment, or backslash")
    segments = value.strip("/").split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        raise ValueError("MCP_HTTP_ROOT_PATH must contain non-empty path segments")
    return "/" + "/".join(segments)

# =============================================================================
# MCP SSE Transport Configuration
# =============================================================================
MCP_SSE_HOST = os.getenv('MCP_SSE_HOST', '127.0.0.1')
MCP_SSE_PORT = safe_get_int_env('MCP_SSE_PORT', 8765, min_value=1024, max_value=65535)

# HTTP Server Configuration
HTTP_ENABLED = os.getenv('MCP_HTTP_ENABLED', 'false').lower() == 'true'
HTTP_PORT = safe_get_int_env('MCP_HTTP_PORT', 8000, min_value=1024, max_value=65535)  # Non-privileged ports only
HTTP_HOST = os.getenv('MCP_HTTP_HOST', '127.0.0.1')
HTTP_ROOT_PATH = normalize_http_root_path(os.getenv('MCP_HTTP_ROOT_PATH', ''))
CORS_ORIGINS = os.getenv('MCP_CORS_ORIGINS', 'http://localhost:8000,http://127.0.0.1:8000').split(',')
SSE_HEARTBEAT_INTERVAL = safe_get_int_env('MCP_SSE_HEARTBEAT', 30, min_value=5, max_value=300)  # 5 seconds to 5 minutes
# Bounded ring buffer of broadcast SSE events kept for Last-Event-ID replay
# on client reconnect. Defaults to 1000 events (~ a few minutes at typical
# memory_stored rates). Set to 0 to disable replay entirely.
SSE_EVENT_REPLAY_BUFFER_SIZE = safe_get_int_env('MCP_SSE_REPLAY_BUFFER_SIZE', 1000, min_value=0, max_value=100000)
API_KEY = os.getenv('MCP_API_KEY', None)  # Optional authentication

# Example values this repository has printed in its docs, compose files and
# scripts. A key anyone can read there is not a credential, so the HTTP server
# refuses to start with one. Exact matches only: this is a list of strings we
# published, not a strength check.
PLACEHOLDER_API_KEYS = frozenset({
    'your-secure-api-key-here',
    'your-secure-api-key',
    'your-secure-key-here',
    'your-secure-key',
    'your-secret-key-here',
    'your-secret-key',
    'your-api-key-here',
    'your-api-key',
    'your-generated-key',
    'your-key-here',
    'your-key',
    'your_key',
})


def reject_placeholder_api_key() -> None:
    """Abort HTTP startup when MCP_API_KEY is a documented example value."""
    if API_KEY and API_KEY.strip().lower() in PLACEHOLDER_API_KEYS:
        raise RuntimeError(
            "MCP_API_KEY is set to an example value from the documentation, which is "
            "public. Generate a real key (openssl rand -hex 32) and set MCP_API_KEY to it."
        )

# Request body size limits (mitigate disk/memory exhaustion and buffer-overflow
# attempts). The global cap applies to every request except large-upload routes
# (document ingestion); the auth cap is a tighter bound for /oauth/* endpoints.
HTTP_MAX_BODY_BYTES = safe_get_int_env(
    'MCP_HTTP_MAX_BODY_BYTES', 1024 * 1024, min_value=4096, max_value=1024 * 1024 * 1024
)  # 1 MiB default
OAUTH_MAX_BODY_BYTES = safe_get_int_env(
    'MCP_OAUTH_MAX_BODY_BYTES', 64 * 1024, min_value=1024, max_value=HTTP_MAX_BODY_BYTES
)  # 64 KiB default

# HTTPS Configuration
HTTPS_ENABLED = safe_get_bool_env('MCP_HTTPS_ENABLED', False)
SSL_CERT_FILE = os.getenv('MCP_SSL_CERT_FILE', None)
SSL_KEY_FILE = os.getenv('MCP_SSL_KEY_FILE', None)

# mDNS Service Discovery Configuration
MDNS_ENABLED = env_is_true(os.getenv('MCP_MDNS_ENABLED', 'true'))
MDNS_SERVICE_NAME = os.getenv('MCP_MDNS_SERVICE_NAME', 'MCP Memory Service')
MDNS_SERVICE_TYPE = os.getenv('MCP_MDNS_SERVICE_TYPE', '_mcp-memory._tcp.local.')
MDNS_DISCOVERY_TIMEOUT = safe_get_int_env('MCP_MDNS_DISCOVERY_TIMEOUT', 5, min_value=1, max_value=60)

# Peer Discovery TLS Configuration
PEER_VERIFY_SSL = env_is_true(os.getenv('MCP_PEER_VERIFY_SSL', 'true'))
PEER_SSL_CA_FILE = os.getenv('MCP_PEER_SSL_CA_FILE', None)

# MCP Transport (SSE / Streamable HTTP) Timeout Configuration
MCP_TRANSPORT_TIMEOUT_KEEP_ALIVE = safe_get_int_env('MCP_TRANSPORT_TIMEOUT_KEEP_ALIVE', 5, min_value=1, max_value=600)
MCP_TRANSPORT_TIMEOUT_GRACEFUL_SHUTDOWN = safe_get_int_env('MCP_TRANSPORT_TIMEOUT_GRACEFUL_SHUTDOWN', 30, min_value=1, max_value=300)
