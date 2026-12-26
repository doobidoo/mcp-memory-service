#!/usr/bin/env node
/**
 * Tests for MemoryClient.storeMemory()
 * Run: node claude-hooks/tests/memory-client-store.test.js
 */
'use strict';

const assert = require('assert');
const http = require('http');
const { MemoryClient, normalizeStores } = require('../utilities/memory-client');
const { MCPClient } = require('../utilities/mcp-client');

function startMockServer(handler) {
    return new Promise((resolve) => {
        const server = http.createServer(handler);
        server.listen(0, '127.0.0.1', () => {
            const { port } = server.address();
            resolve({ server, endpoint: `http://127.0.0.1:${port}` });
        });
    });
}

function stopServer(server) {
    return new Promise((resolve) => server.close(() => resolve()));
}

async function runTest(name, fn) {
    try {
        await fn();
        console.log(`PASS: ${name}`);
        return true;
    } catch (err) {
        console.error(`FAIL: ${name}`);
        console.error(err && err.stack ? err.stack : err);
        return false;
    }
}

async function testHttpStoreSuccess() {
    let receivedBody = null;
    let receivedHeaders = null;
    const { server, endpoint } = await startMockServer((req, res) => {
        receivedHeaders = req.headers;
        let data = '';
        req.on('data', (chunk) => (data += chunk));
        req.on('end', () => {
            receivedBody = JSON.parse(data);
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ success: true, content_hash: 'abc123' }));
        });
    });

    try {
        const client = new MemoryClient({
            protocol: 'http',
            http: { endpoint, apiKey: 'test-key' },
        });
        client.activeProtocol = 'http';

        const result = await client.storeMemory('hello world', {
            tags: ['test', 'unit'],
            memoryType: 'note',
            metadata: { source: 'test' },
        });

        assert.strictEqual(result.success, true, 'should return success');
        assert.strictEqual(result.contentHash, 'abc123', 'should expose contentHash');
        assert.strictEqual(receivedBody.content, 'hello world');
        assert.deepStrictEqual(receivedBody.tags, ['test', 'unit']);
        assert.strictEqual(receivedBody.memory_type, 'note');
        assert.deepStrictEqual(receivedBody.metadata, { source: 'test' });
        assert.strictEqual(receivedHeaders['x-api-key'], 'test-key');
    } finally {
        await stopServer(server);
    }
}

async function testMcpStoreSuccess() {
    const calls = [];
    const fakeMcpClient = {
        storeMemory: async (content, opts) => {
            calls.push({ content, opts });
            return { success: true, content_hash: 'mcp-hash-xyz' };
        },
    };

    const client = new MemoryClient({ protocol: 'mcp' });
    client.activeProtocol = 'mcp';
    client.mcpClient = fakeMcpClient;

    const result = await client.storeMemory('via mcp', {
        tags: ['mcp'],
        memoryType: 'note',
        metadata: {},
    });

    assert.strictEqual(result.success, true);
    assert.strictEqual(result.contentHash, 'mcp-hash-xyz');
    assert.strictEqual(calls.length, 1);
    assert.strictEqual(calls[0].content, 'via mcp');
    assert.deepStrictEqual(calls[0].opts.tags, ['mcp']);
    assert.strictEqual(calls[0].opts.memoryType, 'note');
}

async function testStoreNoActiveProtocol() {
    const client = new MemoryClient({ protocol: 'auto' });
    // activeProtocol is null — not connected

    await assert.rejects(
        () => client.storeMemory('x', {}),
        /No active connection available/,
    );
}

async function testMcpClientMetadataPrecedence() {
    // Regression test: structured opts (tags, type) must win over caller-supplied metadata.
    const mcp = new MCPClient(['node', '--version']);
    let capturedArgs = null;
    mcp.callTool = async (toolName, args) => {
        capturedArgs = { toolName, args };
        return { content: [{ text: 'Memory stored successfully (hash: deadbeef)' }] };
    };

    const result = await mcp.storeMemory('hello', {
        tags: ['correct'],
        memoryType: 'note',
        metadata: { tags: ['should-not-win'], type: 'should-not-win', source: 'caller' },
    });

    assert.strictEqual(capturedArgs.toolName, 'store_memory');
    assert.deepStrictEqual(capturedArgs.args.metadata.tags, ['correct'], 'structured tags must win over metadata.tags');
    assert.strictEqual(capturedArgs.args.metadata.type, 'note', 'structured type must win over metadata.type');
    assert.strictEqual(capturedArgs.args.metadata.source, 'caller', 'other custom metadata keys should be preserved');
    assert.strictEqual(result.success, true);
    assert.strictEqual(result.content_hash, 'deadbeef', 'hash regex must match "(hash: ...)" format');
}

function captureWarn(fn) {
    const original = console.warn;
    const warnings = [];
    console.warn = (...args) => warnings.push(args.join(' '));
    try { return { result: fn(), warnings }; } finally { console.warn = original; }
}

async function testStoreConfigDefaults() {
    assert.deepStrictEqual(normalizeStores({}), { writeStore: 'default', readStores: ['default'] });
    assert.deepStrictEqual(normalizeStores({ writeStore: 'claude' }),
        { writeStore: 'claude', readStores: ['default', 'claude'] });
    // An invalid writeStore must not fall back to the shared default store:
    // capture is disabled (null) and a warning is logged. "all" is rejected
    // for both fields; invalid readStores fall back with a warning.
    for (const writeStore of ['', 'all']) {
        const { result, warnings } = captureWarn(() => normalizeStores({ writeStore }));
        assert.deepStrictEqual(result, { writeStore: null, readStores: ['default'] });
        assert.ok(warnings.some((w) => /Invalid writeStore.*skipping capture/.test(w)), warnings.join(' | '));
    }
    const { result, warnings } = captureWarn(
        () => normalizeStores({ writeStore: 'claude', readStores: ['all'] }));
    assert.deepStrictEqual(result, { writeStore: 'claude', readStores: ['default', 'claude'] });
    assert.ok(warnings.some((w) => /Invalid readStores/.test(w)), warnings.join(' | '));
}

async function testInvalidWriteStoreSkipsCapture() {
    let requests = 0;
    const { server, endpoint } = await startMockServer((req, res) => {
        requests += 1;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ success: true, content_hash: 'abc123' }));
    });
    try {
        const original = console.warn;
        console.warn = () => {};
        let client;
        try {
            client = new MemoryClient({
                protocol: 'http', http: { endpoint, apiKey: 'test-key' }, writeStore: 'all',
            });
        } finally { console.warn = original; }
        client.activeProtocol = 'http';
        const stored = await client.storeMemory('hello', { tags: [] });
        assert.strictEqual(stored.success, false);
        assert.strictEqual(stored.skipped, true);
        const updated = await client.updateMemory('abc123', { content: 'x' });
        assert.strictEqual(updated.success, false);
        const deleted = await client.deleteMemory('abc123');
        assert.strictEqual(deleted.success, false);
        assert.strictEqual(requests, 0, 'no write may reach the server, least of all the default store');
    } finally {
        await stopServer(server);
    }
}

async function testMergeStoresSkipsOnly403() {
    let defaultStatus = 403;
    const { server, endpoint } = await startMockServer((req, res) => {
        let data = '';
        req.on('data', (chunk) => (data += chunk));
        req.on('end', () => {
            const body = JSON.parse(data || '{}');
            if (body.store === 'default' && defaultStatus) {
                res.writeHead(defaultStatus, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ detail: 'nope' }));
                return;
            }
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ results: [
                { memory: { content: 'private fact', content_hash: 'h1' }, similarity_score: 0.9 },
            ] }));
        });
    });
    try {
        const client = new MemoryClient({
            protocol: 'http', http: { endpoint, apiKey: 'test-key' }, writeStore: 'claude',
        });
        client.activeProtocol = 'http';
        // A store the key cannot read (403) is skipped, the other still answers.
        const memories = await client.queryMemories('fact', 5);
        assert.strictEqual(memories.length, 1);
        // A server error must surface instead of looking like an empty store.
        defaultStatus = 500;
        await assert.rejects(() => client.queryMemories('fact', 5), /HTTP 500/);
    } finally {
        await stopServer(server);
    }
}

async function testHttpStoreAndSearchUseConfiguredStores() {
    const bodies = [];
    const { server, endpoint } = await startMockServer((req, res) => {
        let data = '';
        req.on('data', (chunk) => (data += chunk));
        req.on('end', () => {
            bodies.push({ url: req.url, body: JSON.parse(data || '{}') });
            res.writeHead(200, { 'Content-Type': 'application/json' });
            if (req.url === '/api/search') {
                res.end(JSON.stringify({ results: [
                    { memory: { content: 'shared fact', content_hash: 'h1' }, similarity_score: 0.9 },
                ] }));
            } else {
                res.end(JSON.stringify({ success: true, content_hash: 'abc123' }));
            }
        });
    });
    try {
        const client = new MemoryClient({
            protocol: 'http', http: { endpoint, apiKey: 'test-key' }, writeStore: 'claude',
        });
        client.activeProtocol = 'http';
        await client.storeMemory('hello', { tags: [] });
        const memories = await client.queryMemories('fact', 5);
        const writes = bodies.filter((b) => b.url === '/api/memories');
        assert.strictEqual(writes[0].body.store, 'claude');
        const searches = bodies.filter((b) => b.url === '/api/search');
        assert.deepStrictEqual(searches.map((b) => b.body.store), ['default', 'claude']);
        // Same hit from both stores is deduplicated.
        assert.strictEqual(memories.length, 1);
    } finally {
        await stopServer(server);
    }
}

async function run() {
    const results = [];
    results.push(await runTest('testHttpStoreSuccess', testHttpStoreSuccess));
    results.push(await runTest('testMcpStoreSuccess', testMcpStoreSuccess));
    results.push(await runTest('testStoreNoActiveProtocol', testStoreNoActiveProtocol));
    results.push(await runTest('testMcpClientMetadataPrecedence', testMcpClientMetadataPrecedence));
    results.push(await runTest('testStoreConfigDefaults', testStoreConfigDefaults));
    results.push(await runTest('testHttpStoreAndSearchUseConfiguredStores', testHttpStoreAndSearchUseConfiguredStores));
    results.push(await runTest('testInvalidWriteStoreSkipsCapture', testInvalidWriteStoreSkipsCapture));
    results.push(await runTest('testMergeStoresSkipsOnly403', testMergeStoresSkipsOnly403));

    const passed = results.filter(Boolean).length;
    const total = results.length;
    console.log(`\n${passed}/${total} tests passed`);
    if (passed !== total) process.exit(1);
}

run().catch((err) => {
    console.error(err);
    process.exit(1);
});
