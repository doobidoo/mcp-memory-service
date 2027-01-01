/**
 * Unified Memory Client
 * Supports both HTTP and MCP protocols with automatic fallback
 */

const https = require('https');
const http = require('http');
const { MCPClient } = require('./mcp-client');
const { applySelfSignedCertsOption } = require('./tls-options');

// TODO: Follow-up — extract shared HTTP helper. _attemptHealthCheck, _performApiPost,
// storeMemoryHTTP, and queryMemoriesHTTP duplicate request construction. See Gemini
// review on PR #735.

// "all" is not a store: reading every partition would need a global read
// scope, which is exactly what a store-scoped key does not have.
const validStore = (value) => typeof value === 'string' && value.trim() !== ''
    && value.trim() !== 'all' && value.length <= 128 && !/[\x00-\x1f\x7f]/.test(value);

/**
 * Store partitions (#2396): captures go to writeStore, retrieval reads
 * readStores. Unconfigured readStores defaults to the shared 'default'
 * store plus writeStore. An invalid writeStore disables capture (null)
 * instead of falling back to 'default': whoever set it wanted a private
 * partition, and a typo must not write into the shared one. Invalid
 * readStores fall back to the defaults, with a warning.
 */
function normalizeStores(config = {}) {
    let writeStore = config.writeStore;
    if (writeStore === undefined) {
        writeStore = 'default';
    } else if (!validStore(writeStore)) {
        console.warn('[Memory Client] Invalid writeStore; skipping capture.');
        writeStore = null;
    }
    const fallback = [...new Set(['default', ...(writeStore ? [writeStore] : [])])];
    let readStores;
    if (config.readStores === null || config.readStores === undefined) {
        readStores = fallback;
    } else if (Array.isArray(config.readStores) && config.readStores.length > 0
        && config.readStores.every(validStore)) {
        readStores = [...new Set(config.readStores)];
    } else {
        console.warn('[Memory Client] Invalid readStores; using default stores.');
        readStores = fallback;
    }
    return { writeStore, readStores };
}

/** True when an error is the server refusing one store partition (403). */
function isStoreForbidden(error) {
    return error?.status === 403 || /\bHTTP 403\b/.test(error?.message || '');
}

/** Creation time of a search hit in ms, 0 when unknown. */
function createdMs(item) {
    const memory = item?.memory || item;
    return Number(memory?.created_at) || Date.parse(memory?.created_at_iso ?? memory?.created_at) || 0;
}

const WINDOW_UNIT_DAYS = { day: 1, week: 7, month: 30 };

/**
 * Turn a configured window ("last-week", "last 2 weeks") into "last N days".
 * The server rejects the hyphenated form, and it reads "last week" and "last
 * month" as the previous calendar period, without anything from the current
 * one. Any other time expression is passed on unchanged.
 */
function toRollingWindow(timeQuery) {
    const match = /^last[\s-]+(?:(\d+)[\s-]+)?(day|week|month)s?$/i.exec(String(timeQuery).trim());
    if (!match) return timeQuery;
    return `last ${Number(match[1] || 1) * WINDOW_UNIT_DAYS[match[2].toLowerCase()]} days`;
}

/**
 * True when retrieval only reads the shared 'default' store. The Python
 * search path of session-start has no store parameter and is valid only then.
 */
function readsOnlyDefaultStore(readStores) {
    return readStores.length === 1 && readStores[0] === 'default';
}

class MemoryClient {
    constructor(config) {
        this.config = config;
        this.protocol = config.protocol || 'auto';
        this.preferredProtocol = config.preferredProtocol || 'mcp';
        this.fallbackEnabled = config.fallbackEnabled !== false;
        this.httpConfig = config.http || {};
        this.mcpConfig = config.mcp || {};
        this.allowSelfSignedCerts = config.allowSelfSignedCerts === true;
        const stores = normalizeStores(config);
        this.writeStore = stores.writeStore;
        this.readStores = stores.readStores;

        // Connection state
        this.activeProtocol = null;
        this.httpAvailable = null;
        this.mcpAvailable = null;
        this.mcpClient = null;

        // Cache successful connections
        this.connectionCache = new Map();
    }

    /**
     * Run fetchOne(store) for every readStore in parallel, merge, dedupe and
     * rank. A store the key cannot read (403) is skipped so it cannot hide the
     * others; any other failure (network, 5xx) and a refusal from every store
     * propagate instead of looking like an empty store.
     * Ranks by similarity, then recency, because time searches carry no score.
     * With byRank the position within each store goes before recency: the MCP
     * semantic search answers best match first, but without scores. A single
     * store keeps the server's order, which may already be reranked.
     */
    async _mergeStores(fetchOne, limit, { byRank = false } = {}) {
        const merged = [];
        const ranks = new Map();
        const seen = new Set();
        const refusals = [];
        const perStore = await Promise.all(this.readStores.map(async (store) => {
            try {
                return await fetchOne(store);
            } catch (error) {
                if (!isStoreForbidden(error)) throw error;
                refusals.push(error);
                return [];
            }
        }));
        if (refusals.length === this.readStores.length) throw refusals[0];
        for (const items of perStore) {
            for (const [rank, item] of (Array.isArray(items) ? items : []).entries()) {
                const memory = item?.memory || item;
                const key = memory?.content_hash ?? memory?.content;
                if (key !== undefined && seen.has(key)) continue;
                if (key !== undefined) seen.add(key);
                ranks.set(item, byRank ? rank : 0);
                merged.push(item);
            }
        }
        if (this.readStores.length > 1) {
            const score = (item) => item?.similarity_score ?? item?.memory?.similarity_score ?? 0;
            merged.sort((a, b) => (score(b) - score(a)) || (ranks.get(a) - ranks.get(b)) || (createdMs(b) - createdMs(a)));
        }
        return limit ? merged.slice(0, limit) : merged;
    }

    /**
     * Gate TLS verification bypass behind explicit opt-in, warning every time.
     * @private
     */
    _applySelfSignedCertsOption(requestOptions, isHttps) {
        applySelfSignedCertsOption(requestOptions, isHttps, this.allowSelfSignedCerts);
    }

    /**
     * Initialize connection using the configured protocol
     */
    async connect() {
        if (this.protocol === 'http') {
            return this.connectHTTP();
        } else if (this.protocol === 'mcp') {
            return this.connectMCP();
        } else {
            // Auto mode: try preferred first, then fallback
            return this.connectAuto();
        }
    }

    /**
     * Auto-connect: try preferred protocol first, fallback if needed
     */
    async connectAuto() {
        const protocols = this.preferredProtocol === 'mcp' ? ['mcp', 'http'] : ['http', 'mcp'];

        for (const protocol of protocols) {
            try {
                if (protocol === 'mcp') {
                    await this.connectMCP();
                    this.activeProtocol = 'mcp';
                    return { protocol: 'mcp', client: this.mcpClient };
                } else {
                    await this.connectHTTP();
                    this.activeProtocol = 'http';
                    return { protocol: 'http', client: null };
                }
            } catch (error) {
                if (!this.fallbackEnabled || protocols.length === 1) {
                    throw error;
                }
                // Continue to try next protocol
                continue;
            }
        }

        throw new Error('Failed to connect using any available protocol');
    }

    /**
     * Connect using MCP protocol
     */
    async connectMCP() {
        if (this.mcpClient) {
            return this.mcpClient;
        }

        this.mcpClient = new MCPClient(
            this.mcpConfig.serverCommand,
            {
                workingDir: this.mcpConfig.serverWorkingDir,
                connectionTimeout: this.mcpConfig.connectionTimeout || 5000,
                toolCallTimeout: this.mcpConfig.toolCallTimeout || 10000
            }
        );

        // Handle MCP client errors gracefully
        this.mcpClient.on('error', (error) => {
            this.mcpAvailable = false;
        });

        await this.mcpClient.connect();
        this.mcpAvailable = true;
        this.activeProtocol = 'mcp';
        return this.mcpClient;
    }

    /**
     * Connect using HTTP protocol
     */
    async connectHTTP() {
        // Test HTTP connection with a simple health check
        const healthResult = await this.queryHealthHTTP();
        if (!healthResult.success) {
            throw new Error(`HTTP connection failed: ${healthResult.error}`);
        }
        this.httpAvailable = true;
        this.activeProtocol = 'http';
        return true;
    }

    /**
     * Query health status using active protocol
     */
    async getHealthStatus() {
        if (this.activeProtocol === 'mcp' && this.mcpClient) {
            return this.mcpClient.getHealthStatus();
        } else if (this.activeProtocol === 'http') {
            return this.queryHealthHTTP();
        } else {
            throw new Error('No active connection available');
        }
    }

    /**
     * Query health via HTTP with automatic HTTPS → HTTP fallback
     */
    async queryHealthHTTP() {
        const healthPath = this.httpConfig.useDetailedHealthCheck ?
            '/api/health/detailed' : '/api/health';

        // Parse the configured endpoint to extract protocol, host, and port
        let endpointUrl;
        try {
            endpointUrl = new URL(this.httpConfig.endpoint);
        } catch (error) {
            return { success: false, error: `Invalid endpoint URL: ${this.httpConfig.endpoint}` };
        }

        // Try with configured protocol first
        let result = await this._attemptHealthCheck(endpointUrl, healthPath);

        // The detailed check needs the global read scope. A store-scoped key
        // gets 403 there although it can use its stores (#2396).
        if (result.error === 'HTTP 403' && healthPath !== '/api/health') {
            result = await this._attemptHealthCheck(endpointUrl, '/api/health');
        }

        // If HTTPS failed, try HTTP fallback on same host:port
        if (!result.success && endpointUrl.protocol === 'https:') {
            const httpUrl = new URL(endpointUrl);
            httpUrl.protocol = 'http:';
            return this._attemptHealthCheck(httpUrl, healthPath);
        }

        return result;
    }

    /**
     * Attempt health check with specific protocol/host/port
     * @private
     */
    async _attemptHealthCheck(baseUrl, healthPath) {
        return new Promise((resolve) => {
            try {
                const url = new URL(healthPath, baseUrl);

                const requestOptions = {
                    hostname: url.hostname,
                    port: url.port ? Number(url.port) : (url.protocol === 'https:' ? 443 : 80),
                    path: url.pathname,
                    method: 'GET',
                    headers: {
                        'X-API-Key': this.httpConfig.apiKey,
                        'Accept': 'application/json',
                        'Connection': 'close'
                    },
                    timeout: this.httpConfig.healthCheckTimeout || 3000,
                    agent: false  // Disable keepAlive — hook is one-shot, reused sockets race uvicorn close (ECONNRESET / socket hang up)
                };
                this._applySelfSignedCertsOption(requestOptions, url.protocol === 'https:');

                const protocol = url.protocol === 'https:' ? https : http;
                const req = protocol.request(requestOptions, (res) => {
                    let data = '';
                    res.on('data', (chunk) => data += chunk);
                    res.on('end', () => {
                        try {
                            if (res.statusCode === 200) {
                                const healthData = JSON.parse(data);
                                resolve({ success: true, data: healthData });
                            } else {
                                resolve({ success: false, error: `HTTP ${res.statusCode}`, fallback: true });
                            }
                        } catch (parseError) {
                            resolve({ success: false, error: 'Invalid JSON response', fallback: true });
                        }
                    });
                });

                req.on('error', (error) => {
                    resolve({ success: false, error: error.message, fallback: true });
                });

                req.on('timeout', () => {
                    req.destroy();
                    resolve({ success: false, error: 'Health check timeout', fallback: true });
                });

                req.end();

            } catch (error) {
                resolve({ success: false, error: error.message, fallback: true });
            }
        });
    }

    /**
     * Query memories using active protocol
     * @param {string} query - Search query
     * @param {number} limit - Maximum results to return
     * @param {object} options - Additional options (qualityBoost, qualityWeight)
     */
    async queryMemories(query, limit = 10, options = {}) {
        if (this.activeProtocol === 'mcp' && this.mcpClient) {
            return this._mergeStores(store => this.mcpClient.queryMemories(query, limit, store), limit, { byRank: true });
        } else if (this.activeProtocol === 'http') {
            return this._mergeStores(store => this.queryMemoriesHTTP(query, limit, { ...options, store }), limit);
        } else {
            throw new Error('No active connection available');
        }
    }

    /**
     * Query memories by time using active protocol
     */
    async queryMemoriesByTime(timeQuery, limit = 10, semanticQuery = null) {
        const timeRange = toRollingWindow(timeQuery);
        if (this.activeProtocol === 'mcp' && this.mcpClient) {
            return this._mergeStores(store => this.mcpClient.queryMemoriesByTime(timeRange, limit, semanticQuery, store), limit, { byRank: Boolean(semanticQuery) });
        } else if (this.activeProtocol === 'http') {
            return this._mergeStores(store => this.queryMemoriesByTimeHTTP(timeRange, limit, semanticQuery, store), limit);
        } else {
            throw new Error('No active connection available');
        }
    }

    /**
     * Store a memory using the active protocol.
     * @param {string} content - Memory content
     * @param {object} opts - { tags, memoryType, metadata, timeoutMs (HTTP only, default 5000) }
     * @returns {Promise<{success: boolean, contentHash?: string, error?: string, rejected?: boolean}>}
     *   Over HTTP, rejected tells a refusal by the server (true) from an
     *   unknown outcome such as a timeout (false).
     */
    async storeMemory(content, opts = {}) {
        const { tags = [], memoryType = null, metadata = {}, timeoutMs } = opts;
        // Invalid writeStore (warned about in normalizeStores): skip capture,
        // never redirect it to the shared 'default' store.
        if (!this.writeStore) {
            return { success: false, skipped: true, rejected: true, error: 'Invalid writeStore; skipping capture' };
        }
        if (this.activeProtocol === 'mcp' && this.mcpClient) {
            return this.storeMemoryMCP(content, { tags, memoryType, metadata });
        } else if (this.activeProtocol === 'http') {
            return this.storeMemoryHTTP(content, { tags, memoryType, metadata, timeoutMs });
        } else {
            throw new Error('No active connection available');
        }
    }

    /**
     * Store memory via HTTP REST API.
     * @private
     */
    storeMemoryHTTP(content, { tags, memoryType, metadata, timeoutMs }) {
        return new Promise((resolve) => {
            const url = new URL('/api/memories', this.httpConfig.endpoint);
            const isHttps = url.protocol === 'https:';
            const payload = JSON.stringify({
                content,
                tags,
                memory_type: memoryType,
                metadata,
                store: this.writeStore,
            });

            const options = {
                hostname: url.hostname,
                port: url.port ? Number(url.port) : (isHttps ? 443 : 80),
                path: url.pathname,
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Content-Length': Buffer.byteLength(payload),
                    'X-API-Key': this.httpConfig.apiKey,
                    'Connection': 'close',
                },
                timeout: timeoutMs || 5000,
                agent: false,  // Disable keepAlive — one-shot CLI, avoids ECONNRESET from reused sockets
            };
            this._applySelfSignedCertsOption(options, isHttps);

            const requestModule = isHttps ? https : http;
            const req = requestModule.request(options, (res) => {
                let data = '';
                res.on('data', (chunk) => (data += chunk));
                res.on('end', () => {
                    if (res.statusCode >= 200 && res.statusCode < 300) {
                        try {
                            const parsed = JSON.parse(data);
                            const success = parsed.success !== false;
                            resolve({
                                success,
                                contentHash: parsed.content_hash || parsed.contentHash,
                                ...(success ? {} : { rejected: true, error: parsed.message || 'Store rejected' }),
                            });
                        } catch (err) {
                            resolve({ success: false, rejected: false, error: `Parse error: ${err.message}` });
                        }
                    } else {
                        resolve({ success: false, rejected: true, error: `HTTP ${res.statusCode}: ${data}` });
                    }
                });
            });

            req.on('error', (error) => {
                resolve({ success: false, rejected: false, error: error.message });
            });

            req.on('timeout', () => {
                req.destroy();
                resolve({ success: false, rejected: false, error: 'Request timeout' });
            });

            req.write(payload);
            req.end();
        });
    }

    /**
     * Store memory via MCP protocol.
     * @private
     */
    async storeMemoryMCP(content, { tags, memoryType, metadata }) {
        try {
            const result = await this.mcpClient.storeMemory(content, {
                tags,
                memoryType,
                metadata,
                store: this.writeStore,
            });
            return {
                success: result?.success !== false,
                contentHash: result?.content_hash || result?.contentHash,
            };
        } catch (err) {
            return { success: false, error: err.message };
        }
    }

    /**
     * Send one JSON request to the HTTP API and report the outcome without
     * throwing. Unlike _performApiPost, a failure is distinguishable from an
     * empty result, which callers that fall back on failure need.
     * timeoutMs bounds the whole request, not just socket inactivity.
     * @private
     * @returns {Promise<{ok: boolean, status?: number, body?: any, error?: string}>}
     */
    _requestJson(method, apiPath, payload, timeoutMs) {
        return new Promise((resolve) => {
            let url;
            try {
                url = new URL(apiPath, this.httpConfig.endpoint);
            } catch (error) {
                resolve({ ok: false, error: `Invalid endpoint URL: ${this.httpConfig.endpoint}` });
                return;
            }
            const isHttps = url.protocol === 'https:';
            const body = payload === undefined ? null : JSON.stringify(payload);
            const headers = {
                'Accept': 'application/json',
                'Connection': 'close',
            };
            if (this.httpConfig.apiKey) headers['X-API-Key'] = this.httpConfig.apiKey;
            if (body !== null) {
                headers['Content-Type'] = 'application/json';
                headers['Content-Length'] = Buffer.byteLength(body);
            }
            const options = {
                hostname: url.hostname,
                port: url.port ? Number(url.port) : (isHttps ? 443 : 80),
                path: url.pathname + url.search,
                method,
                headers,
                agent: false,  // Disable keepAlive — one-shot CLI, avoids ECONNRESET from reused sockets
            };
            this._applySelfSignedCertsOption(options, isHttps);

            let settled = false;
            let timer = null;
            const finish = (result) => {
                if (settled) return;
                settled = true;
                clearTimeout(timer);
                resolve(result);
            };

            const requestModule = isHttps ? https : http;
            let req;
            try {
                req = requestModule.request(options, (res) => {
                    let data = '';
                    res.setEncoding('utf8');
                    res.on('data', (chunk) => (data += chunk));
                    res.on('error', (error) => finish({ ok: false, error: error.message }));
                    res.on('end', () => {
                        if (res.statusCode < 200 || res.statusCode >= 300) {
                            const detail = data.trim().slice(0, 200);
                            finish({ ok: false, status: res.statusCode, error: `HTTP ${res.statusCode}${detail ? `: ${detail}` : ''}` });
                            return;
                        }
                        try {
                            finish({ ok: true, status: res.statusCode, body: JSON.parse(data) });
                        } catch (err) {
                            finish({ ok: false, status: res.statusCode, error: `Parse error: ${err.message}` });
                        }
                    });
                });
            } catch (error) {
                // request() throws synchronously on an invalid header value,
                // e.g. an API key containing a line break.
                finish({ ok: false, error: error.message });
                return;
            }

            req.on('error', (error) => finish({ ok: false, error: error.message }));
            const limitMs = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 5000;
            timer = setTimeout(() => {
                finish({ ok: false, error: 'Request timeout' });
                req.destroy();
            }, limitMs);

            if (body !== null) req.write(body);
            req.end();
        });
    }

    /**
     * Find memories carrying tags, newest first (POST /api/search/by-tag).
     * Searches writeStore only, not readStores: the caller updates or deletes
     * what it finds, and those requests go to writeStore.
     * HTTP only: the MCP client has no tag lookup, so over MCP this reports
     * failure and the caller falls back.
     * @param {string[]} tags
     * @param {object} opts - { matchAll = true, limit = 10, timeoutMs = 3000 }
     * @returns {Promise<{success: boolean, memories: object[], error?: string}>}
     */
    async findMemoriesByTags(tags, { matchAll = true, limit = 10, timeoutMs = 3000 } = {}) {
        if (this.activeProtocol !== 'http') {
            return { success: false, memories: [], error: `tag lookup not supported over ${this.activeProtocol || 'no connection'}` };
        }
        if (!this.writeStore) {
            return { success: false, memories: [], error: 'Invalid writeStore; skipping lookup' };
        }
        const result = await this._requestJson('POST', '/api/search/by-tag', {
            tags,
            match_all: matchAll,
            limit,
            store: this.writeStore,
        }, timeoutMs);
        if (!result.ok) {
            return { success: false, memories: [], error: result.error };
        }
        const results = Array.isArray(result.body?.results) ? result.body.results : [];
        return {
            success: true,
            memories: results.map((r) => r && r.memory).filter(Boolean),
        };
    }

    /**
     * Update a memory (PUT /api/memories/{hash}). Changed content is stored by
     * the server as the memory's next version where the backend keeps version
     * history (otherwise as a replacement), re-embedded, and returned under a
     * new hash. The tag list is replaced by `tags`; `metadata` keys are merged
     * into the stored metadata.
     * HTTP only, like findMemoriesByTags.
     * @param {string} contentHash
     * @param {object} fields - { content, tags, memoryType, metadata }
     * @param {object} opts - { timeoutMs = 5000 }
     * @returns {Promise<{success: boolean, contentHash?: string, error?: string, rejected?: boolean}>}
     *   rejected is true when the server answered and refused the update (an
     *   HTTP error status or success: false), false when the outcome is unknown
     *   (timeout, network error, unreadable 2xx response).
     */
    async updateMemory(contentHash, { content, tags, memoryType, metadata } = {}, { timeoutMs = 5000 } = {}) {
        if (!this.writeStore) {
            return { success: false, skipped: true, rejected: true, error: 'Invalid writeStore; skipping capture' };
        }
        if (this.activeProtocol !== 'http') {
            return { success: false, rejected: true, error: `update not supported over ${this.activeProtocol || 'no connection'}` };
        }
        const payload = {};
        if (content !== undefined) payload.content = content;
        if (tags !== undefined) payload.tags = tags;
        if (memoryType !== undefined) payload.memory_type = memoryType;
        if (metadata !== undefined) payload.metadata = metadata;
        const result = await this._requestJson(
            'PUT',
            `/api/memories/${encodeURIComponent(contentHash)}?store=${encodeURIComponent(this.writeStore)}`,
            payload,
            timeoutMs,
        );
        if (!result.ok) {
            const answered = typeof result.status === 'number' && (result.status < 200 || result.status >= 300);
            return { success: false, rejected: answered, error: result.error };
        }
        if (result.body?.success !== true) {
            return { success: false, rejected: true, error: result.body?.message || 'Update rejected' };
        }
        return { success: true, contentHash: result.body.content_hash || contentHash };
    }

    /**
     * Delete a memory (DELETE /api/memories/{hash}). A hash the server no
     * longer has (404) counts as deleted. HTTP only, like findMemoriesByTags.
     * @param {string} contentHash
     * @param {object} opts - { timeoutMs = 3000 }
     * @returns {Promise<{success: boolean, error?: string}>}
     */
    async deleteMemory(contentHash, { timeoutMs = 3000 } = {}) {
        if (!this.writeStore) {
            return { success: false, skipped: true, error: 'Invalid writeStore; skipping capture' };
        }
        if (this.activeProtocol !== 'http') {
            return { success: false, error: `delete not supported over ${this.activeProtocol || 'no connection'}` };
        }
        const result = await this._requestJson(
            'DELETE',
            `/api/memories/${encodeURIComponent(contentHash)}?store=${encodeURIComponent(this.writeStore)}`,
            undefined,
            timeoutMs,
        );
        if (result.status === 404) return { success: true };
        if (!result.ok) return { success: false, error: result.error };
        if (result.body?.success === false) {
            return { success: false, error: result.body?.message || 'Delete rejected' };
        }
        return { success: true };
    }

    /**
     * Private helper: Perform HTTP POST request to API
     * @private
     */
    _performApiPost(path, payload) {
        return new Promise((resolve, reject) => {
            const url = new URL(path, this.httpConfig.endpoint);
            const postData = JSON.stringify(payload);

            const headers = {
                'Content-Type': 'application/json',
                'Content-Length': Buffer.byteLength(postData),
                'Connection': 'close'
            };
            if (this.httpConfig.apiKey && this.httpConfig.apiKey !== 'auto-detect') {
                headers['X-API-Key'] = this.httpConfig.apiKey;
            }

            const options = {
                hostname: url.hostname,
                port: url.port ? Number(url.port) : (url.protocol === 'https:' ? 443 : 80),
                path: url.pathname,
                method: 'POST',
                headers,
                // 10s covers cold-cache semantic search on /api/search, /api/search/by-time,
                // /api/search/by-tag. Larger than storeMemoryHTTP (5s) and _attemptHealthCheck (3s)
                // because search queries run embedding + vector scan, not a simple write/ping.
                timeout: this.httpConfig.searchTimeoutMs || 10000,
                agent: false  // Disable keepAlive — hook is one-shot, reused sockets race uvicorn close (ECONNRESET / socket hang up)
            };
            this._applySelfSignedCertsOption(options, url.protocol === 'https:');

            const protocol = url.protocol === 'https:' ? https : http;
            const req = protocol.request(options, (res) => {
                let data = '';
                res.on('data', (chunk) => data += chunk);
                res.on('end', () => {
                    if (res.statusCode < 200 || res.statusCode >= 300) {
                        const detail = data.trim().slice(0, 200);
                        const error = new Error(`HTTP ${res.statusCode} from ${path}${detail ? `: ${detail}` : ''}`);
                        error.status = res.statusCode;
                        reject(error);
                        return;
                    }
                    try {
                        const response = JSON.parse(data);
                        // REST API returns { results: [{memory: {...}, similarity_score: ...}] }
                        if (response.results && Array.isArray(response.results)) {
                            // Extract memory objects from results and preserve similarity_score
                            const memories = response.results
                                .filter(result => result && result.memory)
                                .map(result => {
                                    const memory = { ...result.memory };

                                    // FIX: API returns Unix timestamps in SECONDS, but JavaScript Date expects MILLISECONDS
                                    // Convert created_at and updated_at from seconds to milliseconds
                                    if (memory.created_at && typeof memory.created_at === 'number') {
                                        // Only convert if value looks like seconds (< year 2100 in milliseconds = 4102444800000)
                                        if (memory.created_at < 4102444800) {
                                            memory.created_at = memory.created_at * 1000;
                                        }
                                    }
                                    if (memory.updated_at && typeof memory.updated_at === 'number') {
                                        if (memory.updated_at < 4102444800) {
                                            memory.updated_at = memory.updated_at * 1000;
                                        }
                                    }

                                    return {
                                        ...memory,
                                        similarity_score: result.similarity_score
                                    };
                                });
                            resolve(memories);
                        } else {
                            resolve([]);
                        }
                    } catch (parseError) {
                        reject(new Error(`HTTP parse error: ${parseError.message}`));
                    }
                });
            });

            req.on('error', (error) => {
                reject(new Error(`HTTP network error: ${error.message}`));
            });

            req.on('timeout', () => {
                req.destroy();
                reject(new Error('HTTP request timeout'));
            });

            req.write(postData);
            req.end();
        });
    }

    /**
     * Query memories via HTTP REST API
     * @param {string} query - Search query
     * @param {number} limit - Maximum results to return
     * @param {object} options - Additional options
     * @param {boolean} options.qualityBoost - Enable quality-boosted reranking
     * @param {number} options.qualityWeight - Weight for quality in reranking (0.0-1.0)
     */
    async queryMemoriesHTTP(query, limit = 10, options = {}) {
        const payload = {
            query: query,
            n_results: limit,
            store: options.store || this.writeStore || 'default'
        };

        // Add quality boost parameters if enabled
        if (options.qualityBoost) {
            payload.quality_boost = true;
            if (typeof options.qualityWeight === 'number') {
                payload.quality_weight = options.qualityWeight;
            }
        }

        return this._performApiPost('/api/search', payload);
    }

    /**
     * Query memories by time via HTTP REST API
     */
    async queryMemoriesByTimeHTTP(timeQuery, limit = 10, semanticQuery = null, store = null) {
        const payload = {
            query: timeQuery,
            n_results: limit,
            store: store || this.writeStore || 'default'
        };

        // Add semantic query if provided for relevance filtering
        if (semanticQuery) {
            payload.semantic_query = semanticQuery;
        }

        return this._performApiPost('/api/search/by-time', payload);
    }

    /**
     * Query memories by tags and time (combined filtering)
     * @param {Array<string>} tags - Tags to filter by
     * @param {string} timeQuery - Time-based query (e.g., "last week", "yesterday")
     * @param {number} limit - Maximum results to return
     * @param {boolean} semanticQuery - Optional semantic query for relevance filtering
     */
    async queryMemoriesByTagsAndTime(tags, timeQuery, limit = 10, semanticQuery = false) {
        if (this.activeProtocol === 'mcp' && this.mcpClient) {
            // For MCP, fall back to time-based query (tag filtering not yet supported)
            return this.queryMemoriesByTime(timeQuery, limit, semanticQuery);
        } else if (this.activeProtocol === 'http') {
            try {
                // HTTP API: Query by tag FIRST to get project-specific memories, then filter by time client-side
                // This is more efficient than time-first when tags are highly selective (e.g., project names)
                const tagPayload = {
                    tags: Array.isArray(tags) ? tags : [tags],
                    limit: limit * 4  // Over-fetch to ensure we have enough after time filtering
                };

                // Add semantic query if provided
                if (semanticQuery) {
                    tagPayload.query = semanticQuery;
                }

                const memories = await this._mergeStores(async (store) => {
                    const tagResults = await this._performApiPost('/api/search/by-tag', { ...tagPayload, store });
                    return Array.isArray(tagResults) ? tagResults
                        : (tagResults.results ? tagResults.results.map(r => r.memory) : []);
                });

                // Filter by time window client-side
                const now = new Date();
                const filtered = memories.filter(memory => {
                    const createdAt = new Date(memory.created_at_iso || memory.created_at * 1000);
                    const daysDiff = (now - createdAt) / (1000 * 60 * 60 * 24);

                    // Parse time query (simplified - supports common patterns)
                    if (timeQuery.includes('last week') || timeQuery.includes('last-week')) {
                        return daysDiff <= 7;
                    } else if (timeQuery.includes('last 2 weeks') || timeQuery.includes('last-2-weeks')) {
                        return daysDiff <= 14;
                    } else if (timeQuery.includes('last month') || timeQuery.includes('last-month')) {
                        return daysDiff <= 30;
                    } else if (timeQuery.includes('yesterday')) {
                        return daysDiff <= 1;
                    } else {
                        // Default to last month if query not recognized
                        return daysDiff <= 30;
                    }
                });

                console.log(`[Memory Client] Tag-first filter: ${memories.length} tagged → ${filtered.length} within ${timeQuery}`);
                return filtered.slice(0, limit);
            } catch (error) {
                // If tag search fails, fall back to time-only search
                console.warn('[Memory Client] Tag search failed, falling back to time-only search:', error.message);
                return this.queryMemoriesByTime(timeQuery, limit, semanticQuery);
            }
        } else {
            throw new Error('No active connection available');
        }
    }

    /**
     * Get connection status and available protocols
     */
    getConnectionInfo() {
        return {
            activeProtocol: this.activeProtocol,
            httpAvailable: this.httpAvailable,
            mcpAvailable: this.mcpAvailable,
            fallbackEnabled: this.fallbackEnabled,
            preferredProtocol: this.preferredProtocol
        };
    }

    /**
     * Disconnect from active protocol
     */
    async disconnect() {
        if (this.mcpClient) {
            try {
                await this.mcpClient.disconnect();
            } catch (error) {
                // Ignore cleanup errors
            }
            this.mcpClient = null;
        }

        this.activeProtocol = null;
        this.httpAvailable = null;
        this.mcpAvailable = null;
        this.connectionCache.clear();
    }
}

/**
 * Resolve HTTP endpoint and optional API key from either nested
 * `memoryService.http` (config.json / config.template.json) or flat
 * `{ endpoint, apiKey }`. Ignores the `"auto-detect"` placeholder.
 *
 * @param {object} [memoryServiceConfig]
 * @returns {{ endpoint: string, apiKey: string }}
 */
function resolveHttpConfig(memoryServiceConfig = {}) {
    const httpConfig = (memoryServiceConfig && memoryServiceConfig.http) || {};
    const endpoint = httpConfig.endpoint || (memoryServiceConfig && memoryServiceConfig.endpoint) || 'http://127.0.0.1:8000';
    const rawKey = httpConfig.apiKey !== undefined ? httpConfig.apiKey : (memoryServiceConfig && memoryServiceConfig.apiKey);
    const apiKey = typeof rawKey === 'string' && rawKey && rawKey !== 'auto-detect' ? rawKey : '';
    return { endpoint, apiKey };
}

/**
 * Run a one-shot semantic search against an HTTP memory service endpoint.
 * Connects via MemoryClient, filters excluded hashes, and disconnects cleanly;
 * returns an empty array if the server is unreachable or errors.
 *
 * @param {string} endpoint - Base URL of the memory service HTTP endpoint
 * @param {string} apiKey - API key (empty string when none is configured)
 * @param {string} query - Semantic search query string
 * @param {object} [options] - { limit = 5, excludeHashes = [], allowSelfSignedCerts = false, logPrefix = '[Memory Hook]', timeoutMs = 10000 }
 * @returns {Promise<object[]>}
 */
async function queryHttpMemories(endpoint, apiKey, query, options = {}) {
    const {
        limit = 5,
        excludeHashes = [],
        allowSelfSignedCerts = false,
        logPrefix = '[Memory Hook]',
        timeoutMs,
        writeStore,
        readStores
    } = options;

    try {
        // Validate endpoint before sending; queryMemoriesHTTP stays on the configured
        // scheme and never retries a failed HTTPS request over plain HTTP.
        new URL('/api/search', endpoint);
    } catch (error) {
        console.warn(`${logPrefix} Invalid memory service endpoint:`, error.message);
        return [];
    }

    const client = new MemoryClient({
        protocol: 'http',
        http: { endpoint, apiKey, searchTimeoutMs: timeoutMs },
        allowSelfSignedCerts: allowSelfSignedCerts === true,
        writeStore,
        readStores,
    });
    client.activeProtocol = 'http';

    try {
        const memories = await client.queryMemories(query, limit);
        if (!Array.isArray(memories)) {
            return [];
        }
        return excludeHashes.length > 0
            ? memories.filter(memory => !excludeHashes.includes(memory.content_hash))
            : memories;
    } catch (error) {
        console.warn(`${logPrefix} Memory service request failed:`, error.message);
        return [];
    } finally {
        await client.disconnect();
    }
}

module.exports = { MemoryClient, queryHttpMemories, resolveHttpConfig, normalizeStores, readsOnlyDefaultStore };