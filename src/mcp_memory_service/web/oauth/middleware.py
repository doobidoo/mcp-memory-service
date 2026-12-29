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
OAuth 2.1 authentication middleware for MCP Memory Service.

Provides Bearer token validation with fallback to API key authentication.
"""

import logging
import secrets
from typing import Optional, Dict, Any
from fastapi import HTTPException, status, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from jwt.exceptions import PyJWTError as JWTError, ExpiredSignatureError, InvalidTokenError as JWTClaimsError

from ...config import (
    OAUTH_ISSUER,
    API_KEY,
    API_KEYS,
    ALLOW_ANONYMOUS_ACCESS,
    ANONYMOUS_ACCESS_SCOPE,
    OAUTH_ENABLED,
    get_jwt_algorithm,
    get_jwt_verification_key
)
from ...compat import _sanitize_log_value
from .limits import MAX_JWT_LEN, MAX_API_KEY_LEN

def _www_authenticate_header() -> str:
    """Build WWW-Authenticate header with resource_metadata for RFC 9728 compliance."""
    resource_metadata = f"{OAUTH_ISSUER.rstrip('/')}/.well-known/oauth-protected-resource"
    return f'Bearer resource_metadata="{resource_metadata}"'


from .storage import get_oauth_storage

logger = logging.getLogger(__name__)

# Optional Bearer token security scheme
bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticationResult:
    """Result of authentication attempt."""

    def __init__(
        self,
        authenticated: bool,
        client_id: Optional[str] = None,
        scope: Optional[str] = None,
        auth_method: Optional[str] = None,
        error: Optional[str] = None
    ):
        self.authenticated = authenticated
        self.client_id = client_id
        self.scope = scope
        self.auth_method = auth_method  # "oauth", "api_key", or "none"
        self.error = error

    def has_scope(self, required_scope: str) -> bool:
        """Check if the authenticated user has the required scope."""
        if not self.authenticated or not self.scope:
            return False

        # Split scopes and check if required scope is present
        scopes = self.scope.split()
        return required_scope in scopes

    def require_scope(self, required_scope: str) -> None:
        """Raise an exception if the required scope is not present."""
        if not self.has_scope(required_scope):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "insufficient_scope",
                    "error_description": f"Required scope '{required_scope}' not granted"
                }
            )

    def has_store_scope(self, operation: str, store: Optional[str]) -> bool:
        """Check access to a store partition for ``operation`` ("read"/"write").

        A global ``operation`` scope ("read"/"write") grants every store, which
        is the pre-existing behaviour (all tokens were global). Otherwise a
        parameterized ``operation:<store>`` scope grants exactly that store.
        ``store`` is ``None`` for a cross-partition request (the ``all``
        sentinel, resolved by ``resolve_store``); that spans every partition and
        so requires the global scope — a store-restricted token cannot use it.
        """
        if not self.authenticated or not self.scope:
            return False
        scopes = self.scope.split()
        if operation in scopes:
            return True
        if store is None:
            return False
        return f"{operation}:{store}" in scopes

    def require_store_scope(self, operation: str, store: Optional[str]) -> None:
        """Raise 403 if ``operation`` on ``store`` is not permitted.

        A grant that holds only through ``operation:<store>`` additionally needs
        a backend that confines hash-addressed operations to the store.
        sqlite_vec, hybrid, cloudflare and milvus do; remote_http does only
        against a peer that advertises ``store_scoped_access``, and against an
        older peer a store-restricted credential is refused here rather than
        handed to a backend that would answer for every partition. Global
        grants are unaffected.
        """
        if self.has_store_scope(operation, store) and not self.has_scope(operation):
            if not _storage_confines_store():
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "error": "insufficient_scope",
                        "error_description": (
                            "Store-restricted credentials are not supported on this "
                            f"storage backend; use a global '{operation}' scope"
                        ),
                    }
                )
        if not self.has_store_scope(operation, store):
            if store is None:
                needed = f"'{operation}' (global, for cross-store access)"
            else:
                needed = f"'{operation}' or '{operation}:{store}'"
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "insufficient_scope",
                    "error_description": f"Access to store requires scope {needed}",
                }
            )


def _storage_confines_store() -> bool:
    """Whether the active backend confines hash-addressed operations to ``store``.

    Read on the live storage object, so it answers per backend: remote_http
    sets it from the peer's capabilities at runtime. Fails closed: no
    initialized storage counts as not confining.
    """
    from ..dependencies import get_storage  # inline import: keeps the storage stack out of OAuth module import
    try:
        storage = get_storage()
    except HTTPException:
        return False
    return bool(getattr(storage, "get_by_hash_is_store_scoped", False))


def scope_within_ceiling(requested: Optional[str], ceiling: Optional[str]) -> bool:
    """Return True if every token in ``requested`` is permitted by ``ceiling``.

    ``ceiling`` is a client's declared ``allowed_scope``. ``None`` means no
    ceiling (unlimited — the pre-ceiling behaviour, and any client registered
    before ceilings existed), so anything is permitted. An empty ``requested``
    is trivially within any ceiling.

    Coverage follows the same store grant hierarchy as ``has_store_scope``: a
    global ``read``/``write`` in the ceiling covers the matching
    ``read:<store>``/``write:<store>`` request, but a bare ``read``/``write``
    request requires the bare scope in the ceiling (a store-scoped ceiling does
    not grant global).
    """
    if ceiling is None:
        return True
    allowed = set(ceiling.split())
    for token in (requested or "").split():
        if token in allowed:
            continue
        if ":" in token and token.split(":", 1)[0] in allowed:
            continue
        return False
    return True


def validate_jwt_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Validate a JWT access token with comprehensive error handling.

    Supports both RS256 and HS256 algorithms based on available keys.
    Provides detailed error logging for debugging purposes.

    Returns:
        JWT payload if valid, None if invalid
    """
    # Input validation
    if not token or not isinstance(token, str):
        logger.debug("Invalid token: empty or non-string token provided")
        return None

    # Basic token format validation
    token = token.strip()
    if not token:
        logger.debug("Invalid token: empty token after stripping")
        return None

    # Bound the token length before any splitting/decoding so an attacker
    # cannot push an oversized string into jwt.decode (CPU/memory).
    if len(token) > MAX_JWT_LEN:
        logger.debug("Invalid token: exceeds maximum length")
        return None

    # JWT tokens should have 3 parts separated by dots
    parts = token.split('.')
    if len(parts) != 3:
        logger.debug("Invalid token format: expected 3 parts, got %s", len(parts))
        return None

    try:
        algorithm = get_jwt_algorithm()
        verification_key = get_jwt_verification_key()

        logger.debug("Validating JWT token with algorithm: %s", algorithm)
        payload = jwt.decode(
            token,
            verification_key,
            algorithms=[algorithm],
            issuer=OAUTH_ISSUER,
            audience="mcp-memory-service"
        )

        # Additional payload validation
        required_claims = ['sub', 'iss', 'aud', 'exp', 'iat']
        missing_claims = [claim for claim in required_claims if claim not in payload]
        if missing_claims:
            logger.warning("JWT token missing required claims: %s", missing_claims)
            return None

        logger.debug("JWT validation successful for subject: %s", _sanitize_log_value(payload.get('sub')))
        return payload

    except ExpiredSignatureError:
        logger.debug("JWT validation failed: token has expired")
        return None
    except JWTClaimsError as e:
        logger.debug("JWT validation failed: invalid claims - %s", _sanitize_log_value(e))
        return None
    except ValueError as e:
        logger.debug("JWT validation failed: configuration error - %s", _sanitize_log_value(e))
        return None
    except JWTError as e:
        # Catch-all for other JWT-related errors
        error_type = type(e).__name__
        logger.debug("JWT validation failed: %s - %s", error_type, _sanitize_log_value(e))
        return None
    except Exception as e:
        # Unexpected errors should be logged but not crash the system
        error_type = type(e).__name__
        logger.error("Unexpected error during JWT validation: %s - %s", error_type, _sanitize_log_value(e))
        return None


async def authenticate_bearer_token(token: str) -> AuthenticationResult:
    """
    Authenticate using OAuth Bearer token with comprehensive error handling.

    Returns:
        AuthenticationResult with authentication status and details
    """
    # Input validation
    if not token or not isinstance(token, str):
        logger.debug("Bearer token authentication failed: invalid token input")
        return AuthenticationResult(
            authenticated=False,
            auth_method="oauth",
            error="invalid_token"
        )

    token = token.strip()
    if not token:
        logger.debug("Bearer token authentication failed: empty token")
        return AuthenticationResult(
            authenticated=False,
            auth_method="oauth",
            error="invalid_token"
        )

    try:
        # First, try JWT validation
        jwt_payload = validate_jwt_token(token)
        if jwt_payload:
            client_id = jwt_payload.get("sub")
            scope = jwt_payload.get("scope", "")

            # Validate client_id is present
            if not client_id:
                logger.warning("JWT authentication failed: missing client_id in token payload")
                return AuthenticationResult(
                    authenticated=False,
                    auth_method="oauth",
                    error="invalid_token"
                )

            logger.debug(
                "JWT authentication successful: client_id=%s, scope=%s",
                _sanitize_log_value(client_id),
                _sanitize_log_value(scope),
            )
            return AuthenticationResult(
                authenticated=True,
                client_id=client_id,
                scope=scope,
                auth_method="oauth"
            )

        # Fallback: check if token is stored in OAuth storage
        token_data = await get_oauth_storage().get_access_token(token)
        if token_data:
            client_id = token_data.get("client_id")
            if not client_id:
                logger.warning("OAuth storage authentication failed: missing client_id in stored token")
                return AuthenticationResult(
                    authenticated=False,
                    auth_method="oauth",
                    error="invalid_token"
                )

            logger.debug("OAuth storage authentication successful: client_id=%s", _sanitize_log_value(client_id))
            return AuthenticationResult(
                authenticated=True,
                client_id=client_id,
                scope=token_data.get("scope", ""),
                auth_method="oauth"
            )

    except Exception as e:
        # Catch any unexpected errors during authentication
        error_type = type(e).__name__
        logger.error("Unexpected error during bearer token authentication: %s - %s", error_type, _sanitize_log_value(e))
        return AuthenticationResult(
            authenticated=False,
            auth_method="oauth",
            error="server_error"
        )

    logger.debug("Bearer token authentication failed: token not found or invalid")
    return AuthenticationResult(
        authenticated=False,
        auth_method="oauth",
        error="invalid_token"
    )


def _api_key_configured() -> bool:
    """True when the master key or at least one scoped key is configured."""
    return bool(API_KEY or API_KEYS)


def _match_api_key(api_key: str) -> Optional[tuple]:
    """Return (client_id, scope) of the configured key that matches, or None.

    Constant-time comparison against every configured key, with no early exit
    on a match, so timing does not reveal which entry matched.
    """
    matched = None
    for name, key, scope in API_KEYS:
        if secrets.compare_digest(api_key.encode(), key.encode()):
            matched = (name, scope)
    if API_KEY and secrets.compare_digest(api_key.encode(), API_KEY.encode()):
        matched = ("api_key_client", "read write admin")  # master key: full access
    return matched


def authenticate_api_key(api_key: str) -> AuthenticationResult:
    """
    Authenticate using legacy API key with enhanced validation.

    Returns:
        AuthenticationResult with authentication status
    """
    # Input validation
    if not api_key or not isinstance(api_key, str):
        logger.debug("API key authentication failed: invalid input")
        return AuthenticationResult(
            authenticated=False,
            auth_method="api_key",
            error="invalid_api_key"
        )

    api_key = api_key.strip()
    if not api_key:
        logger.debug("API key authentication failed: empty key")
        return AuthenticationResult(
            authenticated=False,
            auth_method="api_key",
            error="invalid_api_key"
        )

    # Bound the key length before constant-time comparison so a caller cannot
    # submit an oversized value via header/query string.
    if len(api_key) > MAX_API_KEY_LEN:
        logger.debug("API key authentication failed: exceeds maximum length")
        return AuthenticationResult(
            authenticated=False,
            auth_method="api_key",
            error="invalid_api_key"
        )

    # Check if any API key is configured
    if not _api_key_configured():
        logger.debug("API key authentication failed: no API key configured")
        return AuthenticationResult(
            authenticated=False,
            auth_method="api_key",
            error="api_key_not_configured"
        )

    matched = _match_api_key(api_key)
    if matched is not None:
        logger.debug("API key authentication successful")
        return AuthenticationResult(
            authenticated=True,
            client_id=matched[0],
            scope=matched[1],
            auth_method="api_key"
        )

    logger.debug("API key authentication failed: key mismatch")
    return AuthenticationResult(
        authenticated=False,
        auth_method="api_key",
        error="invalid_api_key"
    )


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme)
) -> AuthenticationResult:
    """
    Get current authenticated user with fallback authentication methods.

    Tries in order:
    1. OAuth Bearer token (JWT or stored token) - only if OAuth is enabled
    2. Legacy API key authentication
    3. Anonymous access (if explicitly enabled)

    Returns:
        AuthenticationResult with authentication details
    """
    # Try OAuth Bearer token authentication first (only if OAuth is enabled)
    if credentials and credentials.scheme.lower() == "bearer":
        # OAuth Bearer token validation only if OAuth is enabled
        if OAUTH_ENABLED:
            auth_result = await authenticate_bearer_token(credentials.credentials)
            if auth_result.authenticated:
                return auth_result

            # OAuth token provided but invalid - log the attempt
            logger.debug("OAuth Bearer token validation failed for enabled OAuth system")

        # Try API key authentication as fallback (works regardless of OAuth state)
        if _api_key_configured():
            # Some clients might send API key as Bearer token
            api_key_result = authenticate_api_key(credentials.credentials)
            if api_key_result.authenticated:
                return api_key_result

        # Determine appropriate error message based on OAuth state
        if OAUTH_ENABLED:
            error_msg = "The access token provided is expired, revoked, malformed, or invalid"
            logger.warning("Invalid Bearer token provided and API key fallback failed")
        else:
            error_msg = "OAuth is disabled. Use API key authentication or enable anonymous access."
            logger.debug("Bearer token provided but OAuth is disabled, API key fallback failed")

        # All Bearer token authentication methods failed
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "invalid_token",
                "error_description": error_msg
            },
            headers={"WWW-Authenticate": _www_authenticate_header()}
        )

    # Check for API key authentication without Bearer token
    # Try X-API-Key header first (recommended for security)
    if _api_key_configured():
        api_key_header = request.headers.get("X-API-Key")
        if api_key_header:
            api_key_result = authenticate_api_key(api_key_header)
            if api_key_result.authenticated:
                logger.debug("Authenticated via X-API-Key header")
                return api_key_result

        # `api_key` as a query parameter used to be accepted here for the same
        # reason `token` still is below: EventSource cannot set headers. It is
        # gone deliberately (issue #1117). uvicorn logs the whole request line,
        # so `?api_key=...` wrote the long-lived key in cleartext into
        # ~/.local/share/mcp-memory/logs/server.log on every reconnect — under
        # HTTPS too, since TLS protects the wire and not the log. That file
        # outlives the session and gets pasted into bug reports.
        #
        # The replacement is a single-use, short-TTL ticket issued over POST
        # (see /api/events/ticket). Kept as a distinct check rather than folded
        # into the Bearer fallback so the failure message can name the migration.
        if request.query_params.get("api_key"):
            logger.warning(
                "api_key query parameter is no longer accepted; "
                "fetch a short-lived ticket from POST /api/events/ticket "
                "and connect with ?ticket= (issue #1117)"
            )

    # Ticket redemption sits OUTSIDE the `if API_KEY` block on purpose.
    # Greptile caught it: issuance accepts OAuth credentials, so in an
    # OAuth-only deployment a client could get a ticket and then 401 on
    # redemption. The ticket path must work whenever a ticket can be issued.
    ticket_param = request.query_params.get("ticket")
    if ticket_param:
        from ..sse_ticket import sse_tickets

        # hmac.compare_digest raises TypeError on non-ASCII strings, which
        # would surface as 500 instead of 401. Refuse before comparing.
        try:
            ticket_param.encode("ascii")
        except UnicodeEncodeError:
            logger.warning("Rejected an SSE ticket: non-ASCII")
        else:
            granted = sse_tickets.redeem_scope(ticket_param)
            if granted is not None:
                logger.debug("Authenticated via single-use SSE ticket")
                return AuthenticationResult(
                    authenticated=True,
                    client_id="sse-ticket",
                    # The ticket carries the read scope of the credential that
                    # minted it (e.g. 'read:projectA'), so a store-restricted
                    # caller's SSE connection stays confined — enforced by
                    # /events via require_store_scope, same as a Bearer token.
                    scope=granted,
                    auth_method="ticket",
                )
            logger.warning("Rejected an SSE ticket: expired, used, or unknown")

    # Try OAuth token as query parameter (EventSource API doesn't support headers)
    if OAUTH_ENABLED:
        oauth_token_param = request.query_params.get("token")
        if oauth_token_param:
            auth_result = await authenticate_bearer_token(oauth_token_param)
            if auth_result.authenticated:
                logger.debug("Authenticated via token query parameter (SSE workaround)")
                return auth_result

    # Allow anonymous access only if explicitly enabled. The granted scope is
    # MCP_ANONYMOUS_SCOPE (default "read write" = full, so existing anonymous
    # deployments are unchanged); operators may narrow it (e.g. "read:default")
    # to confine un-authenticated callers to a shared store while authenticated
    # agents carry per-store OAuth scopes.
    if ALLOW_ANONYMOUS_ACCESS:
        logger.debug(
            "Anonymous access explicitly enabled, granting scope=%s",
            _sanitize_log_value(ANONYMOUS_ACCESS_SCOPE),
        )
        return AuthenticationResult(
            authenticated=True,
            client_id="anonymous",
            scope=ANONYMOUS_ACCESS_SCOPE,
            auth_method="none"
        )

    # No credentials provided and anonymous access not allowed
    if _api_key_configured() or OAUTH_ENABLED:
        logger.debug("No valid authentication provided")
        if OAUTH_ENABLED and _api_key_configured():
            error_msg = "Authorization required. Provide valid OAuth Bearer token or API key (via X-API-Key header or api_key query parameter)."
        elif OAUTH_ENABLED:
            error_msg = "Authorization required. Provide valid OAuth Bearer token."
        else:
            error_msg = "Authorization required. Provide valid API key via X-API-Key header or api_key query parameter."
    else:
        logger.debug("No authentication configured and anonymous access disabled")
        error_msg = "Authentication is required. Set MCP_ALLOW_ANONYMOUS_ACCESS=true to enable anonymous access."

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "error": "authorization_required",
            "error_description": error_msg
        },
        headers={"WWW-Authenticate": _www_authenticate_header()}
    )


# Convenience dependency for requiring specific scopes
def require_scope(scope: str):
    """
    Create a dependency that requires a specific OAuth scope.

    Usage:
        @app.get("/admin", dependencies=[Depends(require_scope("admin"))])
    """
    async def scope_dependency(user: AuthenticationResult = Depends(get_current_user)):
        user.require_scope(scope)
        return user

    return scope_dependency


# Convenience dependencies for common access patterns
async def require_real_credential(user: AuthenticationResult = Depends(get_current_user)) -> AuthenticationResult:
    """Require a real credential — Bearer token or API key, **not** an SSE ticket.

    Ticket issuance must be gated on something the ticket cannot itself supply.
    Greptile caught this: `POST /api/events/ticket` used `require_read_access`,
    which accepts a ticket, so anyone holding one unused ticket could exchange
    it for another and repeat — the 60-second TTL bounded nothing.

    A ticket is a bearer credential minted *from* a real one; letting it mint
    more turns a single leak into an indefinite one.
    """
    if user.auth_method == "ticket":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "invalid_token",
                "error_description": (
                    "An SSE ticket cannot be used to mint another ticket; "
                    "authenticate with a Bearer token or an API key."
                ),
            },
            headers={"WWW-Authenticate": _www_authenticate_header()},
        )
    # Require some read capability — global ``read`` or any ``read:<store>``.
    # The ticket is a read credential and inherits exactly the caller's read
    # scope (see events._ticket_read_scope), so a store-scoped agent (e.g.
    # ``read:projectA``) qualifies and receives a ticket confined to its
    # channel. A credential with no read grant at all is refused.
    if not any(t == "read" or t.startswith("read:") for t in (user.scope or "").split()):
        user.require_scope("read")  # no read anywhere -> standard 403 insufficient_scope
    return user


async def require_read_access(user: AuthenticationResult = Depends(get_current_user)) -> AuthenticationResult:
    """Require read access to the resource."""
    user.require_scope("read")
    return user


async def require_write_access(user: AuthenticationResult = Depends(get_current_user)) -> AuthenticationResult:
    """Require write access to the resource."""
    user.require_scope("write")
    return user


async def require_admin_access(user: AuthenticationResult = Depends(get_current_user)) -> AuthenticationResult:
    """Require admin access to the resource."""
    user.require_scope("admin")
    return user


# Store-aware access dependencies for routes that carry a `store` query param.
# A global "read"/"write" scope grants every store (backward compatible); a
# parameterized "read:<store>"/"write:<store>" scope grants just that store. The
# `store=all` sentinel is cross-partition and requires the global scope. Routes
# whose store arrives in the request body enforce in-handler via
# AuthenticationResult.require_store_scope instead (a dependency cannot read the
# body). The store is read straight off the query string (mirroring the route's
# default of "default") rather than re-declared as a Query param, so it does not
# duplicate the route's own `store` parameter in the OpenAPI schema.
def _query_store(request: Request) -> Optional[str]:
    store = request.query_params.get("store", "default")
    return None if store == "all" else store


async def require_store_read(
    request: Request,
    user: AuthenticationResult = Depends(get_current_user),
) -> AuthenticationResult:
    """Require read access to the store named by the `store` query param."""
    user.require_store_scope("read", _query_store(request))
    return user


async def require_store_write(
    request: Request,
    user: AuthenticationResult = Depends(get_current_user),
) -> AuthenticationResult:
    """Require write access to the store named by the `store` query param."""
    user.require_store_scope("write", _query_store(request))
    return user


# Optional authentication (for endpoints that work with or without auth)
async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme)
) -> Optional[AuthenticationResult]:
    """
    Get current user but don't require authentication.

    Returns:
        AuthenticationResult if authenticated, None if not
    """
    try:
        return await get_current_user(credentials)
    except HTTPException:
        return None