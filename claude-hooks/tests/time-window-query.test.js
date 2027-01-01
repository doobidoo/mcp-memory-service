'use strict';

/**
 * Time windows the hooks send to the memory service.
 *
 * The hooks configure windows such as "last-week" or "last 2 weeks" and document
 * them as the last N days. The server does not parse the hyphenated form at all
 * (HTTP 400), and it reads "last week" as the previous calendar week, which
 * leaves out everything from the current one. So the client has to send
 * "last N days".
 */

const test = require('node:test');
const assert = require('node:assert');
const http = require('node:http');
const { MemoryClient } = require('../utilities/memory-client');
const { MCPClient } = require('../utilities/mcp-client');
const { MidConversationHook } = require('../core/mid-conversation');

async function withRecordingServer(fn) {
    const requests = [];
    const server = http.createServer((req, res) => {
        let data = '';
        req.on('data', (chunk) => (data += chunk));
        req.on('end', () => {
            requests.push({ path: req.url, body: JSON.parse(data) });
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ results: [] }));
        });
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const client = new MemoryClient({
        protocol: 'http',
        http: { endpoint: `http://127.0.0.1:${server.address().port}` },
    });
    client.activeProtocol = 'http';
    try {
        await fn(client, requests);
    } finally {
        await new Promise((resolve) => server.close(resolve));
    }
}

const WINDOWS = {
    'last-day': 'last 1 days',
    'last-week': 'last 7 days',
    'last week': 'last 7 days',
    'last-2-weeks': 'last 14 days',
    'last 2 weeks': 'last 14 days',
    'last-month': 'last 30 days',
    'last month': 'last 30 days',
    'last-3-months': 'last 90 days',
    // Anything else is the server's business.
    yesterday: 'yesterday',
    'last friday': 'last friday',
    '2026-12-01': '2026-12-01',
};

test('configured windows reach the server as rolling day ranges', async () => {
    await withRecordingServer(async (client, requests) => {
        for (const window of Object.keys(WINDOWS)) {
            await client.queryMemoriesByTime(window, 3, 'sync hub');
        }
        assert.deepStrictEqual(requests.map((r) => r.body.query), Object.values(WINDOWS));
        assert.ok(requests.every((r) => r.path === '/api/search/by-time' && r.body.semantic_query === 'sync hub'));
    });
});

test('mid-conversation sends its topic as semantic query, not as part of the time', async () => {
    await withRecordingServer(async (client, requests) => {
        const hook = new MidConversationHook({});
        hook.memoryClient = client;
        await hook.queryMemories({ semanticQuery: 'sync hub architecture', timeFilter: 'last-month', limit: 5 });
        assert.strictEqual(requests.length, 1);
        assert.strictEqual(requests[0].body.query, 'last 30 days');
        assert.strictEqual(requests[0].body.semantic_query, 'sync hub architecture');
    });
});

test('time queries over MCP use memory_search, for both client methods', async () => {
    const calls = [];
    const mcpClient = new MCPClient(['true']);
    mcpClient.callTool = async (name, args) => {
        calls.push({ name, args });
        return { content: [{ type: 'text', text: 'No memories found' }] };
    };
    const client = new MemoryClient({ protocol: 'mcp' });
    client.activeProtocol = 'mcp';
    client.mcpClient = mcpClient;

    await client.queryMemoriesByTime('last-week', 4, 'sync hub');
    await client.queryMemoriesByTagsAndTime(['cluster'], 'last-month', 3);

    assert.deepStrictEqual(calls, [
        { name: 'memory_search', args: { query: 'sync hub', time_expr: 'last 7 days', limit: 4, store: 'default' } },
        { name: 'memory_search', args: { time_expr: 'last 30 days', limit: 3, store: 'default' } },
    ]);
});
