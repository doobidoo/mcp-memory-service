# OAuth 2.1 Dynamic Client Registration Setup

This guide explains how to configure and use OAuth 2.1 Dynamic Client Registration with MCP Memory Service to enable Claude Code HTTP transport integration.

## Overview

The MCP Memory Service now supports OAuth 2.1 Dynamic Client Registration (DCR) as specified in RFC 7591. This enables:

- **Claude Code HTTP Transport**: Direct integration with Claude Code's team collaboration features
- **Automated Client Registration**: Clients can register themselves without manual configuration
- **Secure Authentication**: JWT-based access tokens with proper scope validation
- **Backward Compatibility**: Existing API key authentication continues to work

## Quick Start

### 1. Enable OAuth

Set the OAuth environment variable:

```bash
export MCP_OAUTH_ENABLED=true
```

### 2. Start the Server

```bash
# Start with OAuth enabled
memory launch

# Or with HTTPS (recommended for production)
export MCP_HTTPS_ENABLED=true
export MCP_SSL_CERT_FILE=/path/to/cert.pem
export MCP_SSL_KEY_FILE=/path/to/key.pem
memory launch
```

### 3. Test OAuth Endpoints

```bash
# Test the OAuth implementation
python tests/integration/test_oauth_flow.py http://localhost:8000
```

## Configuration

### Environment Variables

All OAuth settings and their defaults are in the [configuration guide](mastery/configuration-guide.md#oauth). A refresh token is issued only when the client requests the `offline_access` scope.

### Example Configuration

Create a signing key pair once. Without one the server generates a new pair at each
start, and every token issued before is rejected.

```bash
mkdir -p ~/.config/mcp-memory
(umask 077 && openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out ~/.config/mcp-memory/oauth-private.pem)
openssl pkey -in ~/.config/mcp-memory/oauth-private.pem -pubout -out ~/.config/mcp-memory/oauth-public.pem
```

```bash
# Production configuration
export MCP_OAUTH_ENABLED=true
export MCP_OAUTH_PRIVATE_KEY_PATH=~/.config/mcp-memory/oauth-private.pem
export MCP_OAUTH_PUBLIC_KEY_PATH=~/.config/mcp-memory/oauth-public.pem
export MCP_OAUTH_STORAGE_BACKEND=sqlite  # keep registered clients across restarts
# Optional: only clients that send this key can register. This blocks the automatic
# registration of Claude Code and Claude.ai.
# export MCP_DCR_REGISTRATION_KEY=your-registration-key
export MCP_OAUTH_ISSUER="https://your-domain.com"
export MCP_HTTPS_ENABLED=true

# Development configuration
export MCP_OAUTH_ENABLED=true
export MCP_OAUTH_ISSUER="http://localhost:8000"  # Match server port
```

## OAuth Endpoints

### Discovery Endpoints

- `GET /.well-known/oauth-authorization-server/mcp` - OAuth server metadata
- `GET /.well-known/openid-configuration/mcp` - OpenID Connect discovery

### OAuth Flow Endpoints

- `POST /oauth/register` - Dynamic client registration
- `GET /oauth/authorize` - Authorization endpoint
- `POST /oauth/token` - Token endpoint

### Management Endpoints

- `GET /oauth/clients/{client_id}` - Client information (debugging)

On the server, `memory oauth list-clients` shows every registered client and
`memory oauth delete-client <client_id>` removes one.

## Claude Code Integration

### Automatic Setup

Claude Code will automatically discover and register with the OAuth server:

1. **Discovery**: Claude Code requests `/.well-known/oauth-authorization-server/mcp`
2. **Registration**: Automatically registers as an OAuth client
3. **Authorization**: Redirects the user to a page that requires the server API key
4. **Token Exchange**: Exchanges authorization code for access token
5. **API Access**: Uses Bearer token for all HTTP transport requests

### Manual Configuration

If needed, you can manually configure Claude Code:

```json
{
  "memoryService": {
    "protocol": "http",
    "http": {
      "endpoint": "http://localhost:8000",  # Use actual server endpoint
      "oauth": {
        "enabled": true,
        "discoveryUrl": "http://localhost:8000/.well-known/oauth-authorization-server/mcp"
      }
    }
  }
}
```

## Claude.ai Connector

Claude.ai registers itself with Dynamic Client Registration and PKCE, so registration
has to stay open. Leave `MCP_DCR_REGISTRATION_KEY` unset:

```bash
export MCP_OAUTH_ENABLED=true
export MCP_OAUTH_STORAGE_BACKEND=sqlite
export MCP_OAUTH_ISSUER=https://your-public-url.com
```

With registration open, anyone who can reach `/oauth/register` can register a client.
The page where you enter your API key therefore shows where the access will be sent, the
name the application gave itself, and the scope it gets. Check the destination
(`claude.ai` or `claude.com`) before you enter the key, and do not authorize from a link
someone sent you.

## API Authentication

### Bearer Token Authentication

All API endpoints support Bearer token authentication:

```bash
# Get access token via OAuth flow
export ACCESS_TOKEN="your-jwt-access-token"

# Use Bearer token for API requests
curl -H "Authorization: Bearer $ACCESS_TOKEN" \
     http://localhost:8000/api/memories
```

### Scope-Based Authorization

The OAuth system supports four scopes:

- **`read`**: Access to read-only endpoints
- **`write`**: Access to create/update endpoints
- **`admin`**: Access to administrative endpoints. Granted only when `MCP_DCR_REGISTRATION_KEY` is set and the client declared `admin` in its registration; openly registered clients get `read` and `write` at most
- **`offline_access`**: Opt-in signal that the client wants a `refresh_token` alongside the access token (see below). Does not grant additional permissions on its own.

### Refresh Tokens

The token endpoint supports the `refresh_token` grant so long-lived sessions can renew an access token without re-driving the authorization flow.

**To receive a `refresh_token`, include `offline_access` in the `scope` parameter of the authorization request.** Clients that don't request it keep the existing single-token response — this behavior is opt-in to stay compatible with existing integrations.

```bash
# Authorization request — note offline_access in scope
GET /oauth/authorize?response_type=code
    &client_id=...
    &redirect_uri=...
    &scope=read%20write%20offline_access
    &code_challenge=...&code_challenge_method=S256
```

The token response then includes `refresh_token`:

```json
{
  "access_token": "eyJhbGc...",
  "token_type": "Bearer",
  "expires_in": 3600,
  "refresh_token": "q8Oj...48-byte-opaque...",
  "scope": "read write offline_access"
}
```

**Renewing an access token:**

```bash
curl -X POST http://localhost:8000/oauth/token \
     -u "<client_id>:<client_secret>" \
     -d "grant_type=refresh_token" \
     -d "refresh_token=q8Oj..."
```

Public clients (registered with `token_endpoint_auth_method=none`) omit the `-u` credentials; the refresh token itself is the binding.

**Rotation (OAuth 2.1 §4.3.1):** every successful refresh issues a new `refresh_token` AND revokes the one that was presented. A stolen refresh token is therefore single-use — if both the legitimate client and an attacker try to use it, one succeeds and the other gets `invalid_grant`. Always store the latest `refresh_token` from each response.

**Scope on refresh:** the `scope` parameter is optional and may only be a subset of the originally granted scope; requesting a broader scope returns `invalid_scope`.

### API Key Authentication (OAuth-Free)

API key authentication works without OAuth enabled, perfect for single-user deployments or when you don't need team collaboration features:

```bash
# Configure API key
export MCP_API_KEY="your-secret-key"
export MCP_OAUTH_ENABLED=false  # OAuth not required
export MCP_ALLOW_ANONYMOUS_ACCESS=false  # Require authentication

# Start server
memory launch

# Option 1: X-API-Key header (recommended, more secure)
curl -H "X-API-Key: your-secret-key" \
     http://localhost:8000/api/memories

# Option 2: Bearer token (backward compatible)
curl -H "Authorization: Bearer your-secret-key" \
     http://localhost:8000/api/memories
```

> **`?api_key=` is no longer accepted.** It used to be a "convenient, less
> secure" option; it was worse than that. uvicorn logs the whole request line,
> so every request wrote the long-lived key in cleartext into the access log —
> under HTTPS too, since TLS protects the wire and not the log. Send the key in
> the `X-API-Key` header instead.
>
> `EventSource` is the one case with an excuse: it cannot set headers. For it,
> exchange a real credential for a short-lived ticket and put **that** on the URL:
>
> ```
> curl -X POST -H "X-API-Key: your-secret-key" \
>      http://localhost:8000/api/events/ticket
> # -> {"ticket": "...", "expires_in_seconds": 60, "param_name": "ticket"}
> # then connect to /api/events?ticket=<ticket>
> ```
>
> The ticket is single-use and expires in 60 seconds, so a pasted log line holds
> nothing reusable.

**When to use API Key vs OAuth:**
- **API Key**: Single-user deployments, scripts, local development
- **OAuth**: Team collaboration, Claude Code HTTP transport, multi-user access

## Security Considerations

### Production Deployment

1. **Use HTTPS**: Always enable HTTPS in production
2. **Set Signing Keys**: Provide `MCP_OAUTH_PRIVATE_KEY_PATH` and `MCP_OAUTH_PUBLIC_KEY_PATH`. `MCP_OAUTH_SECRET_KEY` is only a fallback for installations without the `cryptography` package
3. **Persistent Storage**: Set `MCP_OAUTH_STORAGE_BACKEND=sqlite` so registered clients survive a restart
4. **Rate Limiting**: The OAuth endpoints are rate limited per client IP. Adjust the limits in the [configuration guide](mastery/configuration-guide.md#rate-and-size-limits)

### OAuth 2.1 Compliance

The implementation follows OAuth 2.1 security requirements:

- HTTPS required for non-localhost URLs
- Secure client credential generation
- JWT access tokens with proper validation
- Authorization code expiration
- Proper redirect URI validation

## Troubleshooting

### Common Issues

**OAuth endpoints return 404**:
- Ensure `MCP_OAUTH_ENABLED=true`
- Restart the server after configuration changes

**Claude Code connection fails**:
- Check HTTPS configuration for production
- Verify OAuth discovery endpoint responds correctly
- Check server logs for OAuth errors

**Invalid token errors**:
- Verify that the signing key pair is configured. Without it, tokens become invalid at each restart
- Check token expiration times
- Ensure proper JWT format

### Debug Commands

```bash
# Test OAuth discovery
curl http://localhost:8000/.well-known/oauth-authorization-server/mcp

# Test client registration
curl -X POST http://localhost:8000/oauth/register \
     -H "Content-Type: application/json" \
     -d '{"client_name": "Test Client"}'

# Check server logs
tail -f logs/mcp-memory-service.log | grep -i oauth
```

## API Reference

### Client Registration Request

```json
{
  "client_name": "My Application",
  "redirect_uris": ["https://myapp.com/callback"],
  "grant_types": ["authorization_code"],
  "response_types": ["code"],
  "scope": "read write"
}
```

### Client Registration Response

```json
{
  "client_id": "mcp_client_abc123",
  "client_secret": "secret_xyz789",
  "redirect_uris": ["https://myapp.com/callback"],
  "grant_types": ["authorization_code"],
  "response_types": ["code"],
  "token_endpoint_auth_method": "client_secret_basic"
}
```

### Token Response

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "Bearer",
  "expires_in": 3600,
  "scope": "read write"
}
```

## Development

### Running Tests

```bash
# Basic OAuth functionality test
python tests/integration/test_oauth_flow.py

# Full test suite
pytest tests/ -k oauth
```

### Adding New Scopes

1. Update scope definitions in `web/oauth/models.py`
2. Add scope validation in `web/oauth/middleware.py`
3. Apply scope requirements to endpoints using `require_scope()`

For more information, see the [OAuth 2.1 specification](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-v2-1) and [RFC 7591](https://datatracker.ietf.org/doc/html/rfc7591).