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


import re as _re

_SCOPE_TOKEN = _re.compile(r"^(read|write|admin)(:[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_KEY_NAME = _re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _parse_api_key_entry(chunk: str) -> tuple:
    """Parse one ``name:key:scopes`` entry, or raise ValueError with the reason.

    The reason never quotes the entry. When the name is forgotten
    (``secret:read:shared``) the secret sits in the name slot, so even the
    name is not safe to log.
    """
    parts = tuple(map(str.strip, chunk.split(":", 2)))
    if len(parts) != 3:
        raise ValueError("expected name:key:scopes")
    name, key, scope_raw = parts
    scopes = tuple(filter(None, map(str.strip, scope_raw.split(","))))
    if _SCOPE_TOKEN.match(key):
        raise ValueError("a scope is in the key position, is the name missing?")
    if key.lower() in PLACEHOLDER_API_KEYS:
        raise ValueError("placeholder key")
    scopes_ok = scopes and all(map(_SCOPE_TOKEN.match, scopes))
    if not (_KEY_NAME.match(name) and key and scopes_ok):
        raise ValueError("invalid name, key or scope")
    return name, key, " ".join(scopes)


def parse_api_keys(raw: str) -> tuple:
    """Parse MCP_API_KEYS into (name, key, scope) entries.

    Format: ``name:key:scope1,scope2;name2:key2:scope...`` where a scope is
    ``read``, ``write`` or ``admin``, optionally store-qualified
    (``read:shared``). A key must not contain ``:`` or ``;`` — both are
    separators here, so such a key makes its entry malformed. Malformed
    entries are skipped with a warning that gives their position, never
    their content; a skipped entry grants nothing. Duplicate names or keys
    keep the first entry only.
    """
    entries = []
    position = 0
    for chunk in filter(str.strip, (raw or "").split(";")):
        position += 1
        try:
            entry = _parse_api_key_entry(chunk)
            if any(entry[0] == name or entry[1] == key for name, key, _ in entries):
                raise ValueError("duplicate name or key")
        except ValueError as exc:
            logger.warning("MCP_API_KEYS: skipping entry %d: %s", position, exc)
            continue
        entries.append(entry)
    return tuple(entries)


# Additional scoped API keys (issue #2390). Each entry binds a name and a
# scope set to one key; unlike MCP_API_KEY they get no implicit admin.
# The raw value is kept (private: it contains key material) so startup can
# tell "not set" apart from "set, but nothing in it parsed".
_API_KEYS_RAW = os.getenv('MCP_API_KEYS', '')
API_KEYS = parse_api_keys(_API_KEYS_RAW)


def reject_invalid_api_keys() -> None:
    """Abort startup when MCP_API_KEYS is unusable or contradicts MCP_API_KEY.

    Skipping one malformed entry is fine. Skipping all of them is not:
    with no master key and no OAuth the transports would then run with no
    authentication at all, loopback included, while the operator believes
    scoped keys are in force. Refuse to start instead.

    A scoped key equal to MCP_API_KEY is refused too: the same secret would
    mean both full access and restricted access, and either choice would
    silently surprise the operator.
    """
    if _API_KEYS_RAW.strip() and not API_KEYS:
        raise RuntimeError(
            "MCP_API_KEYS is set, but none of its entries parsed, so no scoped "
            "key would be in force. Entries look like name:key:scope1,scope2 "
            "separated by ';', and a key must not contain ':' or ';'. Fix "
            "MCP_API_KEYS, or unset it."
        )
    if API_KEY and any(key == API_KEY.strip() for _, key, _ in API_KEYS):
        raise RuntimeError(
            "MCP_API_KEYS contains an entry with the same key as MCP_API_KEY. "
            "MCP_API_KEY grants full access, so the listed scopes could not "
            "apply. Give the scoped entry its own key."
        )


def reject_placeholder_api_key() -> None:
    """Abort HTTP startup when MCP_API_KEY is a documented example value."""
    if API_KEY and API_KEY.strip().lower() in PLACEHOLDER_API_KEYS:
        raise RuntimeError(
            "MCP_API_KEY is set to an example value from the documentation, which is "
            "public. Generate a real key (openssl rand -hex 32) and set MCP_API_KEY to it."
        )

# Document uploads have a separate cap that includes multipart form overhead.
HTTP_MAX_BODY_BYTES = safe_get_int_env(
    'MCP_HTTP_MAX_BODY_BYTES', 1024 * 1024, min_value=4096, max_value=1024 * 1024 * 1024
)  # 1 MiB default
DOCUMENT_UPLOAD_MAX_BODY_BYTES = safe_get_int_env(
    "MCP_DOCUMENT_UPLOAD_MAX_BODY_BYTES", 64 * 1024 * 1024,
    min_value=4096, max_value=1024 * 1024 * 1024,
)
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
