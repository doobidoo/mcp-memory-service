'use strict';

/**
 * Per-writer write_origin regression tests for #2483.
 *
 * Verifies every automatic Claude Code hook writer stamps
 * `metadata.write_origin = "harvest"` on outgoing HTTP payloads so
 * auto-captured content and session summaries never appear as `Origin: direct`.
 *
 * Run: node --test claude-hooks/tests/hook-write-origin-2483.test.js
 */

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');

const { _internal: sessionEnd } = require('../core/session-end');
const { storeMemory: autoCaptureStoreMemory } = require('../core/auto-capture-hook');

function contentHash(text) {
    return crypto.createHash('sha256').update(String(text).trim().toLowerCase()).digest('hex');
}

function startCaptureServer(existing = []) {
    const requests = [];
    const server = http.createServer((req, res) => {
        let raw = '';
        req.on('data', (chunk) => { raw += chunk; });
        req.on('end', () => {
            const body = raw ? JSON.parse(raw) : null;
            requests.push({ method: req.method, url: req.url, body });
            res.setHeader('Content-Type', 'application/json');
            if (req.url === '/api/health' || req.url === '/api/health/detailed') {
                res.end(JSON.stringify({ status: 'ok', storage_backend: 'sqlite_vec' }));
                return;
            }
            if (req.url === '/api/search/by-tag') {
                res.end(JSON.stringify({ results: existing.map((m) => ({ memory: m })) }));
                return;
            }
            if (req.method === 'POST' && req.url === '/api/memories') {
                res.end(JSON.stringify({
                    success: true,
                    content_hash: contentHash(body.content),
                    memory: { content_hash: contentHash(body.content), content: body.content, tags: body.tags, metadata: body.metadata },
                }));
                return;
            }
            if (req.method === 'PUT' && req.url.startsWith('/api/memories/')) {
                const hash = req.url.split('?')[0].split('/').pop();
                res.end(JSON.stringify({
                    success: true,
                    content_hash: hash,
                    memory: { content_hash: hash, content: body.content, tags: body.tags, metadata: body.metadata },
                }));
                return;
            }
            res.statusCode = 404;
            res.end(JSON.stringify({ detail: 'not found' }));
        });
    });

    return new Promise((resolve) => {
        server.listen(0, '127.0.0.1', () => {
            const addr = server.address();
            resolve({ server, requests, endpoint: `http://127.0.0.1:${addr.port}` });
        });
    });
}

test('session-end.js stamps write_origin=harvest on POST and PUT', async (t) => {
    const sessionId = '00893aaf-19fa-41d2-8238-13269b9b3ca0';
    const projectContext = { name: 'widget-repo', language: 'JavaScript', frameworks: [] };
    const analysis = (len) => ({
        topics: ['testing'],
        decisions: ['decided to use sqlite_vec'],
        insights: [],
        codeChanges: [],
        nextSteps: [],
        sessionLength: len,
        confidence: 0.4,
    });

    // POST path (no existing summary)
    const s1 = await startCaptureServer([]);
    t.after(() => s1.server.close());
    await sessionEnd.storeSessionMemory(
        s1.endpoint, '', 'First summary text', projectContext, analysis(10), false, { sessionId }
    );
    const postReq = s1.requests.find((r) => r.method === 'POST' && r.url === '/api/memories');
    assert.ok(postReq, 'expected POST /api/memories');
    assert.equal(postReq.body.metadata.write_origin, 'harvest');

    // PUT path (resumed session with an older direct summary)
    const oldHash = contentHash('First summary text');
    const existing = [{
        content_hash: oldHash,
        content: 'First summary text',
        tags: [`session:${sessionId}`, 'claude-code-session'],
        metadata: {
            session_id: sessionId,
            session_analysis: { session_length: 10 },
            write_origin: 'direct',
        },
    }];
    const s2 = await startCaptureServer(existing);
    t.after(() => s2.server.close());
    await sessionEnd.storeSessionMemory(
        s2.endpoint, '', 'Updated summary text', projectContext, analysis(25), false, { sessionId }
    );
    const putReq = s2.requests.find((r) => r.method === 'PUT' && r.url.split('?')[0] === `/api/memories/${oldHash}`);
    assert.ok(putReq, 'expected PUT /api/memories/{hash}');
    assert.equal(putReq.body.metadata.write_origin, 'harvest');

    // Replacement metadata helper overrides an old direct origin
    const merged = sessionEnd.metadataForReplacement(
        { write_origin: 'direct', custom_key: 'keep' },
        { write_origin: 'harvest', session_id: sessionId }
    );
    assert.equal(merged.write_origin, 'harvest');
    assert.equal(merged.custom_key, 'keep');
});

test('auto-capture-hook.js stamps write_origin=harvest on POST /api/memories', async (t) => {
    const s = await startCaptureServer([]);
    t.after(() => s.server.close());
    const config = {
        memoryService: {
            http: { endpoint: s.endpoint, apiKey: '' },
            allowSelfSignedCerts: false,
        },
    };
    await autoCaptureStoreMemory(
        config,
        'We decided to use SQLite for local persistence.',
        'Decision',
        ['auto-captured', 'decision']
    );
    const postReq = s.requests.find((r) => r.method === 'POST' && r.url === '/api/memories');
    assert.ok(postReq, 'expected POST /api/memories');
    assert.equal(postReq.body.metadata.write_origin, 'harvest');
    assert.equal(postReq.body.metadata.source, 'auto-capture');
});

test('auto-capture-hook.ps1 stamps write_origin=harvest on POST /api/memories', {
    skip: process.platform !== 'win32',
}, async (t) => {
    const s = await startCaptureServer([]);
    t.after(() => s.server.close());

    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mcp-ps1-origin-'));
    t.after(() => fs.rmSync(tmpRoot, { recursive: true, force: true }));
    const coreDir = path.join(tmpRoot, 'core');
    fs.mkdirSync(coreDir, { recursive: true });
    const scriptPath = path.join(coreDir, 'auto-capture-hook.ps1');
    const scriptSource = fs.readFileSync(
        path.join(__dirname, '..', 'core', 'auto-capture-hook.ps1'),
        'utf8'
    );
    const functionsOnly = scriptSource.split('#region Main Execution')[0];
    fs.writeFileSync(scriptPath, functionsOnly, 'utf8');
    const runnerPath = path.join(coreDir, 'run-send-memory.ps1');
    fs.writeFileSync(runnerPath, [
        `. '${scriptPath.replace(/'/g, "''")}'`,
        `$cfg = @{ Endpoint = '${s.endpoint}'; ApiKey = '' }`,
        `Send-Memory -Config $cfg -Content 'We decided to use SQLite for local storage.' -MemoryType 'Decision' -Tags @('auto-captured', 'decision') | Out-Null`,
    ].join('\n'), 'utf8');

    const res = await new Promise((resolve, reject) => {
        const child = spawn('powershell.exe', [
            '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', runnerPath,
        ], { stdio: ['ignore', 'pipe', 'pipe'] });
        let stdout = '';
        let stderr = '';
        child.stdout.on('data', (chunk) => { stdout += chunk; });
        child.stderr.on('data', (chunk) => { stderr += chunk; });
        child.on('error', reject);
        child.on('close', (status) => resolve({ status, stdout, stderr }));
    });
    assert.equal(res.status, 0, res.stderr || res.stdout);

    const postReq = s.requests.find((r) => r.method === 'POST' && r.url === '/api/memories');
    assert.ok(postReq, 'expected POST /api/memories from auto-capture-hook.ps1');
    assert.equal(postReq.body.metadata.write_origin, 'harvest');
    assert.equal(postReq.body.metadata.source, 'auto-capture');
});
