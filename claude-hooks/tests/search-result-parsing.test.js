#!/usr/bin/env node
/**
 * Search helpers must query the current HTTP API through MemoryClient, parse
 * JSON safely (never executing replies), stay on HTTPS when TLS fails, and
 * preserve tags lists and apostrophes. MCPClient.queryMemories must also parse
 * the text response produced by the v11 memory_search handler.
 *
 * Run: node --test claude-hooks/tests/search-result-parsing.test.js
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const http = require('http');
const https = require('https');
const os = require('os');
const path = require('path');
const { test } = require('node:test');

function startSearchServer(searchHandler) {
    const requests = [];
    const server = http.createServer((req, res) => {
        let data = '';
        req.setEncoding('utf8');
        req.on('data', (chunk) => {
            data += chunk;
        });
        req.on('end', () => {
            const parsedBody = data ? JSON.parse(data) : null;
            requests.push({ method: req.method, url: req.url, headers: req.headers, body: parsedBody });

            if (req.url === '/api/search') {
                searchHandler(parsedBody, res);
                return;
            }

            res.writeHead(404, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ detail: 'not found' }));
        });
    });

    return new Promise((resolve) => {
        server.listen(0, '127.0.0.1', () => {
            resolve({
                server,
                requests,
                endpoint: `http://127.0.0.1:${server.address().port}`,
            });
        });
    });
}

async function withSearchServer(searchHandler, fn) {
    const { server, requests, endpoint } = await startSearchServer(searchHandler);
    try {
        return await fn(endpoint, requests);
    } finally {
        server.closeAllConnections();
        await new Promise((resolve) => server.close(resolve));
    }
}

const callers = {
    'core/memory-retrieval.js': (endpoint, options = {}) =>
        require('../core/memory-retrieval')._internal.queryMemoryService(endpoint, '', {
            semanticQuery: 'q',
            limit: options.limit || 5,
        }),
    'core/topic-change.js': (endpoint, options = {}) =>
        require('../core/topic-change')._internal.queryMemoryService(endpoint, '', 'q', options),
    'utilities/dynamic-context-updater.js': (endpoint, options = {}) => {
        const { DynamicContextUpdater } = require('../utilities/dynamic-context-updater');
        return new DynamicContextUpdater().queryMemoryService(endpoint, '', 'q', options);
    },
};

const samplePayload = {
    results: [
        {
            memory: {
                content: "Architecture decision: it's SQLite-vec first",
                content_hash: 'hash-tags-apostrophe',
                tags: ['architecture', 'storage', 'decision'],
                memory_type: 'decision',
                created_at: 1700000000,
            },
            similarity_score: 0.92,
        },
        {
            memory: {
                content: 'Plain note without apostrophe',
                content_hash: 'hash-plain',
                tags: ['note'],
                memory_type: 'note',
                created_at: 1700000001,
            },
            similarity_score: 0.85,
        },
    ],
    total_found: 2,
    query: 'q',
    search_type: 'semantic',
};

for (const [file, call] of Object.entries(callers)) {
    test(`${file} does not execute a search reply`, async () => {
        delete globalThis.__searchReplyRan;
        const memories = await withSearchServer((_body, res) => {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end("{'results': [globalThis.__searchReplyRan = 1]}");
        }, (endpoint) => call(endpoint));

        assert.strictEqual(globalThis.__searchReplyRan, undefined, 'the reply was executed');
        assert.deepStrictEqual(memories, []);
    });

    test(`${file} parses current HTTP search results with tags and apostrophes`, async () => {
        await withSearchServer((_body, res) => {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify(samplePayload));
        }, async (endpoint, requests) => {
            const memories = await call(endpoint);
            assert.strictEqual(requests.length, 1);
            assert.strictEqual(requests[0].url, '/api/search');
            assert.strictEqual(requests[0].body.query, 'q');
            assert.strictEqual(memories.length, 2);
            assert.strictEqual(memories[0].content, "Architecture decision: it's SQLite-vec first");
            assert.strictEqual(memories[0].content_hash, 'hash-tags-apostrophe');
            assert.deepStrictEqual(memories[0].tags, ['architecture', 'storage', 'decision']);
            assert.strictEqual(memories[0].similarity_score, 0.92);
            assert.strictEqual(memories[1].content_hash, 'hash-plain');
        });
    });
}

for (const file of ['core/topic-change.js', 'utilities/dynamic-context-updater.js']) {
    test(`${file} filters out excludeHashes`, async () => {
        await withSearchServer((_body, res) => {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify(samplePayload));
        }, async (endpoint) => {
            const memories = await callers[file](endpoint, { excludeHashes: ['hash-plain'] });
            assert.deepStrictEqual(
                memories.map((m) => m.content_hash),
                ['hash-tags-apostrophe'],
            );
        });
    });
}

test('failed HTTPS queries never fall back to unencrypted HTTP', async () => {
    const origHttpsRequest = https.request;
    const origHttpRequest = http.request;
    let httpsCalls = 0;
    let httpCalls = 0;

    https.request = function (_opts, _cb) {
        httpsCalls++;
        return {
            listeners: {},
            on(event, handler) { this.listeners[event] = handler; return this; },
            write() {},
            end() { setImmediate(() => this.listeners.error && this.listeners.error(new Error('tls failure'))); },
            destroy() {},
        };
    };
    http.request = function () {
        httpCalls++;
        throw new Error('plain HTTP must not be called for https:// endpoints');
    };

    try {
        const { queryHttpMemories } = require('../utilities/memory-client');
        const result = await queryHttpMemories('https://example.invalid', 'secret-api-key', 'q');
        assert.deepStrictEqual(result, []);
        assert.strictEqual(httpsCalls, 1);
        assert.strictEqual(httpCalls, 0);
    } finally {
        https.request = origHttpsRequest;
        http.request = origHttpRequest;
    }
});

test('utilities/mcp-client.js queryMemories calls memory_search and parses real handler text', async () => {
    const { MCPClient } = require('../utilities/mcp-client');
    const mcp = new MCPClient(['node', '--version']);
    let captured = null;
    const handlerText = [
        "Found 2 memories (mode: semantic) for query: 'sqlite'",
        '',
        "1. Architecture decision: it's SQLite-vec first",
        '   Hash: hash-tags-apostrophe',
        '   Created: 2023-11-14T22:13:20Z [architecture, storage, decision]',
        '',
        '2. Plain note without apostrophe',
        '   Hash: hash-plain',
        '   Created: 2023-11-14T22:13:21Z [note] (via exact)',
    ].join('\n');

    mcp.callTool = async (toolName, args) => {
        captured = { toolName, args };
        return { content: [{ type: 'text', text: handlerText }] };
    };

    const memories = await mcp.queryMemories('sqlite', 4);
    assert.strictEqual(captured.toolName, 'memory_search');
    assert.deepStrictEqual(captured.args, { query: 'sqlite', limit: 4, store: 'default' });
    assert.strictEqual(memories.length, 2);
    assert.strictEqual(memories[0].content, "Architecture decision: it's SQLite-vec first");
    assert.strictEqual(memories[0].content_hash, 'hash-tags-apostrophe');
    assert.deepStrictEqual(memories[0].tags, ['architecture', 'storage', 'decision']);
    assert.strictEqual(memories[0].created_at, '2023-11-14T22:13:20Z');
    assert.strictEqual(memories[1].content_hash, 'hash-plain');
    assert.deepStrictEqual(memories[1].tags, ['note']);
    assert.strictEqual(memories[1].created_at, '2023-11-14T22:13:21Z');

    mcp.callTool = async () => ({
        content: [{ type: 'text', text: "No memories found for query: 'missing'" }],
    });
    const empty = await mcp.queryMemories('missing', 4);
    assert.deepStrictEqual(empty, []);
});

test('memory-retrieval and topic-change handlers read config.template.json http.* and ignore auto-detect', async () => {
    const templatePath = path.join(__dirname, '..', 'config.template.json');
    const template = JSON.parse(fs.readFileSync(templatePath, 'utf8'));

    await withSearchServer((_body, res) => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(samplePayload));
    }, async (endpoint, requests) => {
        const fakeHome = fs.mkdtempSync(path.join(os.tmpdir(), 'mms-template-home-'));
        const userConfigPath = path.join(fakeHome, '.claude', 'hooks', 'config.json');
        fs.mkdirSync(path.dirname(userConfigPath), { recursive: true });

        const cfg = JSON.parse(JSON.stringify(template));
        cfg.memoryService.http.endpoint = endpoint;
        // Keep the shipped "auto-detect" placeholder so we verify it is stripped;
        // enable topicChange so onTopicChange exercises the same config shape.
        cfg.hooks = {
            ...cfg.hooks,
            topicChange: { enabled: true, minSignificanceScore: 0.1, maxMemoriesPerUpdate: 3 },
        };
        fs.writeFileSync(userConfigPath, JSON.stringify(cfg));

        const origHomedir = os.homedir;
        os.homedir = () => fakeHome;
        try {
            const { handler: retrieveMemories } = require('../core/memory-retrieval');
            let displayed = null;
            const res = await retrieveMemories({
                workingDirectory: path.join(__dirname, '..'),
                query: 'sqlite',
                displayResult: async (msg) => { displayed = msg; },
            });

            assert.strictEqual(res.success, true);
            assert.strictEqual(res.memoriesFound, 2);
            assert.ok(displayed && displayed.includes("SQLite-vec first"));
            assert.strictEqual(requests.length, 1);
            assert.strictEqual(requests[0].url, '/api/search');
            assert.strictEqual(requests[0].headers['x-api-key'], undefined);

            const topicChange = require('../core/topic-change');
            topicChange.resetTopicTracking();
            await topicChange.onTopicChange({
                conversationText: 'We were talking about CSS button colors and layout styling',
            });
            await topicChange.onTopicChange({
                conversationText: 'Now let us debug SQLite database architecture and authentication performance',
            });
            assert.ok(requests.length >= 2, 'topic-change should hit /api/search using memoryService.http.endpoint');
            assert.strictEqual(requests[1].headers['x-api-key'], undefined);
            topicChange.resetTopicTracking();
        } finally {
            os.homedir = origHomedir;
            fs.rmSync(fakeHome, { recursive: true, force: true });
        }
    });
});

test('queryHttpMemories logs HTTP error statuses instead of silently treating them as empty', async () => {
    for (const status of [401, 422, 500]) {
        await withSearchServer((_body, res) => {
            res.writeHead(status, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ detail: `err-${status}` }));
        }, async (endpoint) => {
            const { queryHttpMemories } = require('../utilities/memory-client');
            const origWarn = console.warn;
            const warnings = [];
            console.warn = (...args) => warnings.push(args.join(' '));
            try {
                const memories = await queryHttpMemories(endpoint, 'bad-key', 'q');
                assert.deepStrictEqual(memories, []);
            } finally {
                console.warn = origWarn;
            }
            assert.ok(
                warnings.some((w) => w.includes(`HTTP ${status}`) && w.includes(`err-${status}`)),
                `Expected warning containing HTTP ${status}, got: ${warnings.join(' | ')}`,
            );
        });
    }
});

test('utilities/mcp-client.js parses the bounded memory_search format (MCP_MAX_RESPONSE_CHARS)', async () => {
    const { MCPClient } = require('../utilities/mcp-client');
    const mcp = new MCPClient(['node', '--version']);
    // Output of response_limiter.format_bounded_response for two records.
    const handlerText = [
        "Found 2 memories (mode: semantic) for query: 'sqlite'",
        '',
        '=== Memory 1 ===',
        'Timestamp: 2023-11-14T22:13:20Z',
        "Content: Architecture decision: it's SQLite-vec first",
        'second line',
        'Hash: hash-tags-apostrophe',
        'Relevance Score: 0.91',
        'Tags: architecture, storage',
        '---',
        '=== Memory 2 ===',
        'Content: Plain note',
        'Hash: hash-plain',
        '---',
    ].join('\n');
    mcp.callTool = async () => ({ content: [{ type: 'text', text: handlerText }] });

    const memories = await mcp.queryMemories('sqlite', 4);
    assert.deepStrictEqual(memories, [
        {
            content: "Architecture decision: it's SQLite-vec first\nsecond line",
            content_hash: 'hash-tags-apostrophe',
            tags: ['architecture', 'storage'],
            created_at: '2023-11-14T22:13:20Z',
        },
        { content: 'Plain note', content_hash: 'hash-plain', tags: [] },
    ]);
});

test('utilities/mcp-client.js getHealthStatus keeps the check_database_health details', async () => {
    const { MCPClient } = require('../utilities/mcp-client');
    const mcp = new MCPClient(['node', '--version']);
    const health = { validation: { status: 'healthy' }, statistics: { total_memories: 3 } };
    mcp.callTool = async (toolName) => {
        assert.strictEqual(toolName, 'check_database_health');
        return {
            content: [{ type: 'text', text: `Database Health Check Results:\n${JSON.stringify(health, null, 2)}` }],
        };
    };

    const result = await mcp.getHealthStatus();
    assert.strictEqual(result.success, true);
    assert.deepStrictEqual(result.data, [health]);
});

test('queryHttpMemories gives up after timeoutMs when the server never answers', async () => {
    await withSearchServer(() => {}, async (endpoint) => {
        const { queryHttpMemories } = require('../utilities/memory-client');
        const origWarn = console.warn;
        console.warn = () => {};
        const started = Date.now();
        try {
            const memories = await queryHttpMemories(endpoint, '', 'q', { timeoutMs: 200 });
            assert.deepStrictEqual(memories, []);
        } finally {
            console.warn = origWarn;
        }
        const elapsed = Date.now() - started;
        assert.ok(elapsed < 3000, `expected the 200ms timeout to apply, took ${elapsed}ms`);
    });
});
