#!/usr/bin/env node
/**
 * A search reply is data. It must never be executed.
 * Run: node claude-hooks/tests/search-result-parsing.test.js
 *
 * topic-change.js and dynamic-context-updater.js used to pass the 'results'
 * part of the server's reply to eval(). Whoever answers for the memory
 * endpoint, or sits between the hook and a plain http:// one, could run code
 * with the user's rights.
 */
'use strict';

const assert = require('assert');
const http = require('http');
const { test } = require('node:test');

function serve(text) {
    const server = http.createServer((req, res) => {
        req.resume();
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: 1, result: { content: [{ text }] } }));
    });
    return new Promise((resolve) => {
        server.listen(0, '127.0.0.1', () => {
            resolve({ server, endpoint: `http://127.0.0.1:${server.address().port}` });
        });
    });
}

async function withServer(text, fn) {
    const { server, endpoint } = await serve(text);
    try {
        return await fn(endpoint);
    } finally {
        server.closeAllConnections();
        await new Promise((resolve) => server.close(resolve));
    }
}

const callers = {
    'core/topic-change.js': (endpoint) =>
        require('../core/topic-change')._internal.queryMemoryService(endpoint, '', 'q'),
    'utilities/dynamic-context-updater.js': (endpoint) => {
        const { DynamicContextUpdater } = require('../utilities/dynamic-context-updater');
        return new DynamicContextUpdater().queryMemoryService(endpoint, '', 'q');
    },
};

for (const [file, call] of Object.entries(callers)) {
    test(`${file} does not execute a search reply`, async () => {
        delete globalThis.__searchReplyRan;
        const memories = await withServer("{'results': [globalThis.__searchReplyRan = 1]}", call);
        assert.strictEqual(globalThis.__searchReplyRan, undefined, 'the reply was executed');
        assert.deepStrictEqual(memories, []);
    });

    test(`${file} still reads a Python-style reply`, async () => {
        const reply = "{'results': [{'content': 'a decision', 'content_hash': 'abc', 'pinned': True, 'note': None}]}";
        const memories = await withServer(reply, call);
        assert.deepStrictEqual(memories, [{ content: 'a decision', content_hash: 'abc', pinned: true, note: null }]);
    });
}
