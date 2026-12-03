#!/usr/bin/env node
/**
 * Guards the MCP server entry the plugin ships in claude-hooks/.mcp.json.
 * Run: node claude-hooks/tests/plugin-mcp-config.test.js
 *
 * Both checks describe a plugin that installed cleanly and then had no memory
 * tools, on a machine that had done nothing wrong:
 *
 *   - "command": "python" does not exist on macOS (only python3 does), and
 *     where it exists it is whichever Python comes first on PATH, not the one
 *     that has the package.
 *   - MCP_MEMORY_STORAGE_BACKEND=hybrid makes the server exit 1 at import time
 *     unless four CLOUDFLARE_* variables are set. A plugin cannot assume a
 *     Cloudflare account, so the backend is the user's choice, not the
 *     manifest's.
 *
 * The third check is a rule of the Claude plugin directory: a launcher such as
 * uvx has to name an exact package version, or the submission is refused
 * ("Unpinned uvx launcher"). That the pinned version is the current release is
 * checked outside the plugin folder, by scripts/ci/check_plugin_mcp_pin.sh.
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { test } = require('node:test');

const manifest = JSON.parse(
    fs.readFileSync(path.join(__dirname, '..', '.mcp.json'), 'utf8'),
);
const server = manifest.mcpServers.memory;

test('the launch command does not depend on a bare python on PATH', () => {
    assert.ok(server, 'the plugin must register a "memory" MCP server');
    assert.ok(
        !/^python[\d.]*(\.exe)?$/.test(path.basename(server.command)),
        `command is "${server.command}"; macOS has no "python", and the first Python on PATH need not have the package`,
    );
});

test('the launcher pins the package to an exact version', () => {
    const spec = server.args[server.args.indexOf('--from') + 1];
    assert.match(
        String(spec),
        /^mcp-memory-service(\[[a-z,]+\])?==\d+\.\d+\.\d+$/,
        `"${spec}" is not pinned; the plugin directory refuses a launcher without ==X.Y.Z`,
    );
});

test('the manifest does not select a backend that needs cloud credentials', () => {
    const backend = (server.env || {}).MCP_MEMORY_STORAGE_BACKEND;
    assert.ok(
        !['hybrid', 'cloudflare'].includes(String(backend).toLowerCase()),
        `MCP_MEMORY_STORAGE_BACKEND=${backend} exits at startup without CLOUDFLARE_* credentials`,
    );
});
