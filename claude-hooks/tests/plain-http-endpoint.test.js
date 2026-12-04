#!/usr/bin/env node
/**
 * A plain http:// endpoint must get an HTTP request.
 * Run: node claude-hooks/tests/plain-http-endpoint.test.js
 *
 * The three search helpers delegate to MemoryClient over HTTP (/api/health
 * then /api/search) so http:// endpoints receive plain HTTP requests instead
 * of failing a TLS handshake.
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
        if (req.url === '/api/health') {
            res.end(JSON.stringify({ status: 'healthy' }));
            return;
        }
        res.end(JSON.stringify({ results: [] }));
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
            assert.deepStrictEqual(seen, ['/api/health', '/api/search']);
        } finally {
            server.closeAllConnections();
            await new Promise((resolve) => server.close(resolve));
        }
    });
}
