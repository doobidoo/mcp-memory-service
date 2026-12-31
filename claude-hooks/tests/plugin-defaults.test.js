#!/usr/bin/env node
/**
 * Guards the defaults the plugin falls back to when nobody configured anything.
 * Run: node claude-hooks/tests/plugin-defaults.test.js
 *
 * The hooks used to carry a maintainer's own setup as fallbacks: a host on a
 * private network, a placeholder API key that was sent to the server as if it
 * were one, and an MCP fallback that started "uv run memory server -s hybrid"
 * in the user's project directory whenever the HTTP server did not answer.
 * An installed plugin talks to 127.0.0.1 unless the user says otherwise.
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { test } = require('node:test');

const ROOT = path.join(__dirname, '..');

// Every host a hook script may name. pypi.org is the version check in
// utilities/version-checker.js; plugin.json declares it under network.hosts.
const ALLOWED_HOSTS = new Set(['127.0.0.1', 'localhost', 'pypi.org']);

function sources() {
    return ['core', 'utilities', 'scripts'].flatMap((dir) =>
        fs.readdirSync(path.join(ROOT, dir))
            .filter((name) => name.endsWith('.js'))
            .map((name) => path.join(dir, name)),
    );
}

test('hook scripts name no host other than loopback and pypi.org', () => {
    const found = [];
    for (const file of sources()) {
        const text = fs.readFileSync(path.join(ROOT, file), 'utf8');
        for (const [, host] of text.matchAll(/https?:\/\/([A-Za-z0-9.-]+)/g)) {
            if (!ALLOWED_HOSTS.has(host)) found.push(`${file}: ${host}`);
        }
    }
    assert.deepStrictEqual(found, []);
});

test('hook scripts carry no placeholder API key', () => {
    const found = sources().filter((file) =>
        /test-key/.test(fs.readFileSync(path.join(ROOT, file), 'utf8')));
    assert.deepStrictEqual(found, []);
});

test('the bundled config stays on loopback', () => {
    const { memoryService } = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.json'), 'utf8'));
    assert.strictEqual(new URL(memoryService.http.endpoint).hostname, '127.0.0.1');
});

// config.template.json is what PLUGIN.md tells a user to copy.
for (const name of ['config.json', 'config.template.json']) {
    test(`${name} starts no second server`, () => {
        const { memoryService } = JSON.parse(fs.readFileSync(path.join(ROOT, name), 'utf8'));
        assert.strictEqual(
            memoryService.fallbackEnabled,
            false,
            'with the fallback on, an unreachable HTTP server makes the hooks spawn mcp.serverCommand in the project directory',
        );
    });

    // The hooks send whatever stands here as the key. "auto-detect" went out
    // as X-API-Key and as a Bearer token, and a Bearer token that matches
    // nothing is refused even by a server that asks for no key at all.
    test(`${name} ships no API key, placeholder or real`, () => {
        const { memoryService } = JSON.parse(fs.readFileSync(path.join(ROOT, name), 'utf8'));
        assert.strictEqual(memoryService.http.apiKey, '');
    });
}
