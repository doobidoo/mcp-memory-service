#!/usr/bin/env node
/**
 * Tests for scripts/ensure-server.js
 * Run: node claude-hooks/tests/ensure-server.test.js
 */
'use strict';

const assert = require('assert');
const http = require('http');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const SCRIPT = path.join(__dirname, '..', 'scripts', 'ensure-server.js');

function runScript(env = {}, { script = SCRIPT, cleanEnv = false } = {}) {
    return new Promise((resolve) => {
        const proc = spawn(process.execPath, [script], {
            env: cleanEnv ? env : { ...process.env, ...env },
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        let stdout = '';
        let stderr = '';
        proc.stdout.on('data', (d) => (stdout += d));
        proc.stderr.on('data', (d) => (stderr += d));
        proc.on('close', (code) => resolve({ code, stdout, stderr }));
    });
}

function startMockHealthServer(statusCode = 200) {
    return new Promise((resolve) => {
        const server = http.createServer((req, res) => {
            if (req.url === '/api/health') {
                res.writeHead(statusCode, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ status: 'ok' }));
            } else {
                res.writeHead(404);
                res.end();
            }
        });
        server.listen(0, '127.0.0.1', () => {
            const { port } = server.address();
            resolve({ server, port });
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
        console.error(err);
        return false;
    }
}

async function testHealthyServerExitsZero() {
    const { server, port } = await startMockHealthServer(200);
    try {
        const { code, stderr } = await runScript({
            MCP_MEMORY_ENDPOINT: `http://127.0.0.1:${port}`,
            ENSURE_SERVER_NO_SPAWN: '1',
        });
        assert.strictEqual(code, 0, `expected exit 0, got ${code}. stderr: ${stderr}`);
    } finally {
        await stopServer(server);
    }
}

async function testUnreachableServerExitsZeroWithWarning() {
    const { code, stderr } = await runScript({
        MCP_MEMORY_ENDPOINT: 'http://127.0.0.1:1',
        ENSURE_SERVER_NO_SPAWN: '1',
    });
    assert.strictEqual(code, 0, 'must never block session start');
    assert.ok(
        /unreach|could not|failed/i.test(stderr),
        `expected warning in stderr, got: ${stderr}`,
    );
}

/**
 * Run a copy of the script from a temp dir with a controlled PATH and HOME.
 *
 * The copy keeps the test away from the checkout it runs in, and lets a test
 * place files next to the plugin folder (see testNothingOutsideThePluginIsRun).
 *
 * @param {Object<string, string>} stubs - executable name -> shell script body
 * @param {Object<string, string>} env - extra environment for the script
 * @param {Object<string, string>} files - path relative to the temp root -> executable body
 */
async function runIsolated(stubs = {}, env = {}, files = {}) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ensure-server-'));
    try {
        const scriptDir = path.join(root, 'claude-hooks', 'scripts');
        const binDir = path.join(root, 'bin');
        const home = path.join(root, 'home');
        for (const dir of [scriptDir, binDir, home]) fs.mkdirSync(dir, { recursive: true });
        const script = path.join(scriptDir, 'ensure-server.js');
        fs.copyFileSync(SCRIPT, script);
        for (const [name, body] of Object.entries(stubs)) {
            fs.writeFileSync(path.join(binDir, name), body, { mode: 0o755 });
        }
        for (const [rel, body] of Object.entries(files)) {
            fs.mkdirSync(path.dirname(path.join(root, rel)), { recursive: true });
            fs.writeFileSync(path.join(root, rel), body, { mode: 0o755 });
        }
        const started = Date.now();
        const result = await runScript(
            { HOME: home, USERPROFILE: home, PATH: binDir, MCP_MEMORY_ENDPOINT: 'http://127.0.0.1:1', ...env },
            { script, cleanEnv: true },
        );
        return { ...result, elapsedMs: Date.now() - started };
    } finally {
        fs.rmSync(root, { recursive: true, force: true });
    }
}

// A machine with neither the 'memory' CLI nor Python: spawn() reports ENOENT
// through an 'error' event, not a throw. Unhandled, it killed the hook with
// exit 1 and the fallbacks behind it never ran.
async function testNothingInstalledExitsZeroWithHint() {
    const { code, stderr } = await runIsolated();
    assert.strictEqual(code, 0, `must never block session start. stderr: ${stderr}`);
    assert.ok(/could not spawn/.test(stderr), `expected install hint, got: ${stderr}`);
}

// Python is there, the package is not: the child starts and exits at once.
// The hook must say so instead of polling a dead process for ten seconds.
async function testServerExitingEarlyStopsPolling() {
    const { code, stderr, elapsedMs } = await runIsolated({ python3: '#!/bin/sh\nexit 1\n' });
    assert.strictEqual(code, 0, `must never block session start. stderr: ${stderr}`);
    assert.ok(/exited/.test(stderr), `expected early-exit warning, got: ${stderr}`);
    assert.ok(elapsedMs < 5000, `should stop polling once the child is gone, took ${elapsedMs}ms`);
}

// An installed plugin is only its own folder. The hook used to try a Python in
// a .venv and a server script in scripts/server, both two levels above its own
// folder, where they exist only in a repository checkout.
async function testNothingOutsideThePluginIsRun() {
    const { code, stderr } = await runIsolated({}, {}, { '.venv/bin/python': '#!/bin/sh\nexit 1\n' });
    assert.strictEqual(code, 0, `must never block session start. stderr: ${stderr}`);
    assert.ok(!/spawned HTTP server/.test(stderr), `ran a file outside the plugin folder: ${stderr}`);
    assert.ok(/could not spawn/.test(stderr), `expected install hint, got: ${stderr}`);
}

function getFreePort() {
    return new Promise((resolve) => {
        const probe = http.createServer();
        probe.listen(0, '127.0.0.1', () => {
            const { port } = probe.address();
            probe.close(() => resolve(port));
        });
    });
}

// The path that matters most: a 'memory' command exists, the hook starts it and
// waits until /api/health answers. The stub serves health for three seconds and
// then exits on its own, so nothing outlives the test.
async function testSpawnedServerBecomesHealthy() {
    const port = await getFreePort();
    const server = [
        "require('http').createServer((req, res) => {",
        "    res.writeHead(req.url === '/api/health' ? 200 : 404);",
        "    res.end();",
        "}).listen(Number(process.env.STUB_PORT), '127.0.0.1');",
        "setTimeout(() => process.exit(0), 3000);",
    ].join(' ');
    const { code, stderr } = await runIsolated(
        { memory: `#!/bin/sh\nexec "${process.execPath}" -e "${server}"\n` },
        { MCP_MEMORY_ENDPOINT: `http://127.0.0.1:${port}`, STUB_PORT: String(port) },
    );
    assert.strictEqual(code, 0, `expected exit 0. stderr: ${stderr}`);
    assert.ok(/spawned HTTP server via memory/.test(stderr), `expected spawn log, got: ${stderr}`);
    assert.ok(/server is healthy/.test(stderr), `expected healthy log, got: ${stderr}`);
}

async function run() {
    const results = [];
    results.push(await runTest('testHealthyServerExitsZero', testHealthyServerExitsZero));
    results.push(await runTest('testUnreachableServerExitsZeroWithWarning', testUnreachableServerExitsZeroWithWarning));
    results.push(await runTest('testNothingInstalledExitsZeroWithHint', testNothingInstalledExitsZeroWithHint));
    if (process.platform !== 'win32') { // the stubs are shell scripts
        results.push(await runTest('testServerExitingEarlyStopsPolling', testServerExitingEarlyStopsPolling));
        results.push(await runTest('testSpawnedServerBecomesHealthy', testSpawnedServerBecomesHealthy));
        results.push(await runTest('testNothingOutsideThePluginIsRun', testNothingOutsideThePluginIsRun));
    }
    const passed = results.filter(Boolean).length;
    console.log(`${passed}/${results.length} tests passed`);
    if (passed !== results.length) process.exit(1);
}

run().catch((err) => {
    console.error(err);
    process.exit(1);
});
