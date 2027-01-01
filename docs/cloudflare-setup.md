# Cloudflare Backend Setup Guide

## Overview

The MCP Memory Service supports native Cloudflare integration using Vectorize for vector storage, D1 for metadata, and optional R2 for large content. This provides:

- **Vectorize**: Vector database for semantic search (768-dimensional embeddings)
- **D1**: SQLite database for metadata storage
- **Workers AI**: Embedding generation (@cf/baai/bge-base-en-v1.5)
- **R2** (optional): Object storage for large content

This setup provides global distribution, automatic scaling, and cost-effective pay-per-use pricing.

> **No Cloudflare account?** The hybrid backend can sync to a self-hosted MCP Memory Service
> instead (`MCP_HYBRID_SECONDARY_BACKEND=http`); see the
> [self-hosted sync hub guide](guides/self-hosted-sync-hub.md).

## Quick Start

1. [Create the resources](#step-1-create-cloudflare-resources) in one Cloudflare
   account. If you already have an index and a D1 database, check their names
   and IDs in the dashboard.
2. [Create a token](#step-2-configure-api-token) for that account and
   [configure the service](#step-3-configure-environment-variables).
3. [Install the package](#step-4-install-dependencies) and
   [test the connection](#step-5-initialize-and-test).

## Step 1: Create Cloudflare Resources

### 1.1 Create Vectorize Index

```bash
# Install Wrangler CLI
npm install -g wrangler

# Login to Cloudflare
wrangler login

# Create Vectorize index (768 dimensions for BGE embeddings)
wrangler vectorize create mcp-memory-index --dimensions=768 --metric=cosine
```

### 1.2 Create D1 Database

```bash
# Create D1 database
wrangler d1 create mcp-memory-db

# Note the database ID from the output
```

### 1.3 Create R2 Bucket (Optional)

```bash
# Create R2 bucket for large content storage
wrangler r2 bucket create mcp-memory-content
```

## Step 2: Configure API Token

### 2.1 Create API Token

Open [My Profile > API Tokens](https://dash.cloudflare.com/profile/api-tokens),
choose **Create Token**, then **Custom token**. Under **Account Resources**,
select the account that owns the index and database. Add the following
[account permissions](https://developers.cloudflare.com/fundamentals/api/reference/permissions/).

| Service | Access | Used for |
| --- | --- | --- |
| D1 | Edit | Initialize tables and read and write memory metadata |
| Vectorize | Edit | Insert, query and delete vectors |
| Workers AI | Read | [Run the embedding model](https://developers.cloudflare.com/api/resources/ai/methods/run/) |
| Workers R2 Storage | Edit | Store and delete large objects when you configure an R2 bucket |

Omit the R2 permission if you do not use R2. If you restrict client IPs,
include the outbound addresses the service uses, including IPv6 where applicable.

Review the scope and expiration, create the token and save it in a secret
manager. Cloudflare shows the secret once. A token created under My Profile
belongs to the user even when restricted to a single account. For an existing
account-owned token, use the corresponding
[verification endpoint](troubleshooting/cloudflare-authentication.md#verify-the-token).

### 2.2 Get Account ID

Copy the account ID from the Cloudflare dashboard for the account you selected.
Use the D1 database ID from step 1 separately.

### 2.3 Manual Resource Creation (Alternative)

If you prefer manual creation via the Cloudflare Dashboard or encounter authentication issues:

**Create Vectorize Index via Dashboard:**
1. Go to [Cloudflare Dashboard → Vectorize](https://dash.cloudflare.com/vectorize)
2. Click "Create Index"
3. Name: `mcp-memory-index`
4. Dimensions: `768`
5. Metric: `cosine`

**Create D1 Database via Dashboard:**
1. Go to [Cloudflare Dashboard → D1](https://dash.cloudflare.com/d1)
2. Click "Create Database"
3. Name: `mcp-memory-db`
4. Copy the Database ID from the overview page

**Create R2 Bucket via Dashboard (Optional):**
1. Go to [Cloudflare Dashboard → R2](https://dash.cloudflare.com/r2)
2. Click "Create Bucket"
3. Name: `mcp-memory-content`
4. Choose region closest to your location

**Alternative API Creation:**
```bash
# Create Vectorize index via API
curl -X POST "https://api.cloudflare.com/client/v4/accounts/YOUR_ACCOUNT_ID/vectorize/indexes" \
  -H "Authorization: Bearer YOUR_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "mcp-memory-index",
    "config": {
      "dimensions": 768,
      "metric": "cosine"
    }
  }'

# Create D1 database via API
curl -X POST "https://api.cloudflare.com/client/v4/accounts/YOUR_ACCOUNT_ID/d1/database" \
  -H "Authorization: Bearer YOUR_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "mcp-memory-db"
  }'

# Create R2 bucket via API (optional)
curl -X POST "https://api.cloudflare.com/client/v4/accounts/YOUR_ACCOUNT_ID/r2/buckets" \
  -H "Authorization: Bearer YOUR_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "mcp-memory-content"
  }'
```

## Step 3: Configure Environment Variables

Set the required values in the environment that starts the service. Keep real
tokens out of version control and shell history. For Claude Desktop, use the
memory server's `env` block in [the client configuration](#2-configure-each-machine).

```bash
# Required Configuration
export MCP_MEMORY_STORAGE_BACKEND=cloudflare
export CLOUDFLARE_API_TOKEN="your-api-token-here"
export CLOUDFLARE_ACCOUNT_ID="your-account-id-here"
export CLOUDFLARE_VECTORIZE_INDEX="mcp-memory-index"
export CLOUDFLARE_D1_DATABASE_ID="your-d1-database-id"

# Optional Configuration
# export CLOUDFLARE_R2_BUCKET="mcp-memory-content"  # When using R2
export CLOUDFLARE_EMBEDDING_MODEL="@cf/baai/bge-base-en-v1.5"  # Default
export CLOUDFLARE_LARGE_CONTENT_THRESHOLD="1048576"  # 1MB threshold
export CLOUDFLARE_MAX_RETRIES="3"  # API retry attempts
export CLOUDFLARE_BASE_DELAY="1.0"  # Retry delay in seconds
```

### Configuration File Example

Create `~/.mcp-memory/.env`, or a `.env` in the project root if you run from a source
checkout. A `.env` in any other directory you start the server from is not read:

```env
# Cloudflare Backend Configuration
MCP_MEMORY_STORAGE_BACKEND=cloudflare

# Required Cloudflare Settings
CLOUDFLARE_API_TOKEN=your-api-token-here
CLOUDFLARE_ACCOUNT_ID=your-account-id-here
CLOUDFLARE_VECTORIZE_INDEX=mcp-memory-index
CLOUDFLARE_D1_DATABASE_ID=your-d1-database-id

# Optional Settings
# CLOUDFLARE_R2_BUCKET=mcp-memory-content
CLOUDFLARE_EMBEDDING_MODEL=@cf/baai/bge-base-en-v1.5
CLOUDFLARE_LARGE_CONTENT_THRESHOLD=1048576
CLOUDFLARE_MAX_RETRIES=3
CLOUDFLARE_BASE_DELAY=1.0

# Logging
LOG_LEVEL=INFO
```

### Claude Code

Pass the same values when you register the server, then check it with `claude mcp list`:

```bash
claude mcp add memory \
  -e MCP_MEMORY_STORAGE_BACKEND=cloudflare \
  -e CLOUDFLARE_API_TOKEN=your-api-token-here \
  -e CLOUDFLARE_ACCOUNT_ID=your-account-id-here \
  -e CLOUDFLARE_D1_DATABASE_ID=your-d1-database-id \
  -e CLOUDFLARE_VECTORIZE_INDEX=mcp-memory-index \
  -- memory server
```

## Step 4: Install Dependencies

Install the service and its HTTP client together.

```bash
python -m pip install mcp-memory-service
```

## Step 5: Initialize and Test

For HTTP, start the service from the configured environment and check the
[health endpoint](first-time-setup.md#check-the-connection).

```bash
memory launch
```

For stdio, restart the client that launches `memory server`. In either case,
store a test memory and search for it to exercise the backend. If a request
fails, check [Cloudflare authentication](troubleshooting/cloudflare-authentication.md)
and the resource IDs. See [Cloudflare backend testing](testing-cloudflare-backend.md)
for additional checks.

## Architecture Details

D1 stores metadata, tags and inline content. When R2 is configured, the
backend can store large objects there and keep their references in D1.
Workers AI generates embeddings for the Vectorize index. For the differences
between remote and local storage, see [Storage Backends](guides/STORAGE_BACKENDS.md).

## Migration from Other Backends

Follow the [storage migration guide](migration/storage-backends.md) to back up
the source database, upload existing memories and verify the result. For
legacy ChromaDB data, start with [the conversion guide](guides/chromadb-migration.md).

## Troubleshooting

### Common Issues

#### 1. Authentication Errors (401 or 403)

[Check the token owner, permissions and IP filters](troubleshooting/cloudflare-authentication.md)
before replacing a token.

#### 2. Resource Not Found (404)

```
ValueError: Vectorize index 'mcp-memory-index' not found
ValueError: D1 database not found
```

**Solution**: 
- Create the Vectorize index or verify the index name is correct
- Check that resources were created in the correct account
- Confirm resource IDs/names match exactly. This lists what the account contains:

```bash
API="https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID"
curl -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$API/vectorize/v2/indexes"
curl -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$API/d1/database"
```

#### 3. Vector Storage Errors (400)

```
ValueError: Failed to store vector data
HTTP 400: Invalid vector data format
```

**Solution**: 
- Check vector dimensions (must be 768)
- Verify NDJSON format for vector data
- Ensure metadata values are properly serialized
- Validate input data types

#### 4. D1 Database Access Issues

[Run a read-only D1 query](troubleshooting/cloudflare-authentication.md#check-resource-access)
to check access to the configured database.

#### 5. API Rate Limits (429)

```
Rate limited after 3 retries
HTTP 429: Too Many Requests
```

**Solution**: 
- Increase `CLOUDFLARE_MAX_RETRIES` or `CLOUDFLARE_BASE_DELAY` for more conservative retry behavior
- Implement exponential backoff (already included)
- Monitor API usage through Cloudflare dashboard
- Consider implementing request caching for high-volume usage

### Debug Mode

For HTTP startup errors, run `memory launch --foreground --debug` with the
same settings after stopping the background instance. Redact credentials
before sharing logs.

## Using Cloudflare on multiple machines

With `MCP_MEMORY_STORAGE_BACKEND=cloudflare`, clients share the remote
database and index. For a local SQLite-vec copy with background sync, see
[the hybrid configuration](guides/STORAGE_BACKENDS.md#recommended-configuration).

### 1. Existing data

For an existing SQLite-vec database, check the
[store restrictions and backup steps](migration/storage-backends.md#before-uploading-to-cloudflare)
before uploading any memories.

### 2. Configure Each Machine

**Claude Desktop Configuration** (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "memory": {
      "command": "/path/to/memory",
      "args": ["server"],
      "env": {
        "MCP_MEMORY_STORAGE_BACKEND": "cloudflare",
        "CLOUDFLARE_API_TOKEN": "your-token",
        "CLOUDFLARE_ACCOUNT_ID": "your-account",
        "CLOUDFLARE_D1_DATABASE_ID": "your-d1-id",
        "CLOUDFLARE_VECTORIZE_INDEX": "mcp-memory-index"
      }
    }
  }
}
```

### 3. Verify shared access

Restart each client after configuring it. Store a unique test phrase on one
machine and search for it from another using the same store. Repeat in the
opposite direction and check the returned content. If the search
fails, compare the account, D1 database, Vectorize index and store selection.
Each machine can use its own [API token](#step-2-configure-api-token).

## Support

For issues and questions:

1. **Documentation**: Check this guide and API documentation
2. **GitHub Issues**: Report bugs at the project repository
3. **Cloudflare Support**: For Cloudflare service-specific issues
4. **Community**: Ask in [GitHub Discussions](https://github.com/doobidoo/mcp-memory-service/discussions)

## Performance Benchmarks

### Typical Performance

- **Storage**: ~200ms per memory (including embedding generation)
- **Search**: ~100ms for semantic search (5 results)
- **Batch Operations**: ~50ms per memory in batches of 100
- **Global Latency**: <100ms from most global locations

### Optimization Tips

1. **Batch Operations**: Use bulk operations when possible
2. **Content Strategy**: Use R2 for large content
3. **Caching**: Enable embedding caching
4. **Connection Pooling**: Reuse HTTP connections
5. **Regional Deployment**: Deploy close to your users
