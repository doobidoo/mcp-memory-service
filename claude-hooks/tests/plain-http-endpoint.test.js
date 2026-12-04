#!/usr/bin/env node
/**
 * A plain http:// endpoint must get an HTTP request.
 * Run: node claude-hooks/tests/plain-http-endpoint.test.js
 *
 * Three search helpers called https.request whatever the endpoint said. Against
 * the default http://127.0.0.1:8000 that is a TLS handshake sent to a plain
 * HTTP server: the connection fails and the search quietly returns nothing.
 */
'use strict';

const assert = require('assert');
const http = require('http');
const { test } = require('node:test');

function startServer() {
    const seen = [];
    const server = http.createServer((req, res) => {
        seen.push(req.url);
        req.resume();
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: 1, result: { content: [{ text: '{"results": []}' }] } }));
    });
    return new Promise((resolve) => {
        server.listen(0, '127.0.0.1', () => {
            resolve({ server, seen, endpoint: `http://127.0.0.1:${server.address().port}` });
        });
    });
}

const callers = {
    'core/memory-retrieval.js': (endpoint) =>
        require('../core/memory-retrieval')._internal.queryMemoryService(endpoint, '', { semanticQuery: 'q' }),
    'core/topic-change.js': (endpoint) =>
        require('../core/topic-change')._internal.queryMemoryService(endpoint, '', 'q'),
    'utilities/dynamic-context-updater.js': (endpoint) => {
        const { DynamicContextUpdater } = require('../utilities/dynamic-context-updater');
        return new DynamicContextUpdater().queryMemoryService(endpoint, '', 'q');
    },
};

for (const [file, call] of Object.entries(callers)) {
    test(`${file} reaches a plain HTTP server`, async () => {
        const { server, seen, endpoint } = await startServer();
        try {
            await call(endpoint);
            assert.deepStrictEqual(seen, ['/mcp']);
        } finally {
            server.closeAllConnections();
            await new Promise((resolve) => server.close(resolve));
        }
    });
}
