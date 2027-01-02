'use strict';

const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { parseTranscript, runHook, request, validateConfig } = require('../memory-hook');

const decision = 'We decided to use SQLite for local storage because it keeps deployment simple and supports the required transactions.';
const learning = 'We discovered that the timeout must cover the entire request, including a server that keeps sending partial responses.';
const message = (role, text, phase, timestamp) => ({
    ...(timestamp ? { timestamp } : {}),
    type: 'response_item', payload: {
        type: 'message', role, phase, content: [{ type: role === 'user' ? 'input_text' : 'output_text', text }]
    }
});

test('transcript parser reads Codex messages, excludes instructions, tools and reasoning, tolerates partial JSONL', () => {
    const rows = [message('developer', 'secret instruction'),
        message('user', '# AGENTS.md instructions for /workspace\n' + decision),
        message('user', '<environment_context>private environment</environment_context>'), message('user', 'Please fix this.'),
        message('assistant', 'Working on it.', 'commentary'), message('assistant', decision, 'final_answer'),
        { type: 'event_msg', payload: { type: 'agent_message', message: decision } },
        { type: 'response_item', payload: { type: 'reasoning', content: 'private reasoning' } }];
    const result = parseTranscript(rows.map(JSON.stringify).join('\n') + '\n{"partial":');
    assert.deepEqual(result.map(m => m.content), ['Please fix this.', decision]);
});

test('event-only transcripts are supported without capturing tool output', () => {
    const result = parseTranscript([
        { type: 'event_msg', payload: { type: 'user_message', message: 'hello' } },
        { type: 'event_msg', payload: { type: 'agent_message', message: learning } },
        { type: 'event_msg', payload: { type: 'exec_command_end', aggregated_output: 'secret' } }
    ].map(JSON.stringify).join('\n'));
    assert.deepEqual(result.map(m => m.content), ['hello', learning]);
});

test('opt-in contextual capture stores a short reply with its immediately preceding assistant turn', async t => {
    const f = await fixture(t);
    const assistantTimestamp = '2026-10-30T00:01:00.000Z';
    const userTimestamp = '2026-10-30T00:01:05.000Z';
    await f.write([
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.',
            'final_answer', assistantTimestamp),
        message('user', 'Ok go.', undefined, userTimestamp),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    const config = { ...f.config, contextualCapture: true, minCaptureLength: 100 };
    await runHook(f.event, config);
    const writes = f.requests.filter(request => request.url === '/api/memories');

    assert.equal(writes.length, 1);
    assert.match(writes[0].body.content, /Assistant: We decided to keep the index in SQLite/);
    assert.match(writes[0].body.content, /User: Ok go\./);
    assert.match(writes[0].body.content, /session="\.\.\/\.\.\/untrusted-session"/);
    assert.match(writes[0].body.content, /assistant_turn_index=1/);
    assert.match(writes[0].body.content, /user_turn_index=2/);
    assert.match(writes[0].body.content, new RegExp(assistantTimestamp));
    assert.match(writes[0].body.content, new RegExp(userTimestamp));
    assert.equal(writes[0].body.metadata.capture_mode, 'assistant_user_pair');
    assert.deepEqual(f.requests.map(request => request.url), ['/api/memories']);

    await runHook(f.event, config);
    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 1);

    await f.write([
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.',
            'final_answer', assistantTimestamp),
        message('user', 'Change it now.', undefined, userTimestamp),
        message('assistant', 'Understood.', 'final_answer')
    ]);
    await runHook(f.event, config);
    const updatedWrites = f.requests.filter(request => request.url === '/api/memories');
    assert.equal(updatedWrites.length, 2);
    assert.match(updatedWrites[1].body.content, /User: Change it now\./);
});

test('contextual capture does not duplicate an answer captured on the previous Stop', async t => {
    const f = await fixture(t);
    const config = { ...f.config, contextualCapture: true, minCaptureLength: 100 };
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await runHook(f.event, config);

    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer'),
        message('user', 'Ok go.'), message('assistant', 'Done.', 'final_answer')]);
    await runHook(f.event, config);

    const captures = f.requests.filter(request => request.url === '/api/memories'
        && request.body.memory_type !== 'session');
    assert.equal(captures.length, 1);
    assert.equal(captures[0].body.metadata.role, 'assistant');
    assert.doesNotMatch(captures[0].body.content, /User: Ok go\./);
});

test('contextual capture preserves later assistant outcomes after the capture cap', async t => {
    const f = await fixture(t);
    await f.write([
        message('user', 'Choose storage.'),
        message('assistant', decision, 'final_answer'),
        message('assistant', learning, 'final_answer'),
        message('user', 'Ok go.')
    ]);

    await runHook(f.event, {
        ...f.config,
        contextualCapture: true,
        maxCapturesPerRun: 1,
        sessionSummary: true
    });

    const captures = f.requests.filter(request => request.url === '/api/memories'
        && request.body.memory_type !== 'session');
    const summary = f.requests.find(request => request.body.memory_type === 'session').body.content;
    assert.equal(captures.length, 1);
    assert.match(captures[0].body.content, /We decided to use SQLite/);
    assert.match(summary, /the timeout must cover the entire request/);
});

test('contextual capture summarizes a valuable pair deferred by the capture cap', async t => {
    const f = await fixture(t);
    await f.write([
        message('user', decision),
        message('assistant', 'Understood.', 'final_answer'),
        message('assistant', 'The client keeps its existing configuration, and migration remains '
            + 'compatible with previously stored records.', 'final_answer'),
        message('user', 'We selected this option.')
    ]);

    await runHook(f.event, {
        ...f.config,
        contextualCapture: true,
        maxCapturesPerRun: 1,
        sessionSummary: true
    });

    const captures = f.requests.filter(request => request.url === '/api/memories'
        && request.body.memory_type !== 'session');
    const summary = f.requests.find(request => request.body.memory_type === 'session').body.content;
    assert.equal(captures.length, 1);
    assert.match(summary, /The client keeps its existing configuration/);
    assert.match(summary, /We selected this option/);
});

test('contextual capture omits malformed or oversized source timestamps', async t => {
    const f = await fixture(t);
    const oversizedTimestamp = `2026-10-30T00:01:00.000Z${'x'.repeat(4096)}`;
    await f.write([
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.',
            'final_answer', oversizedTimestamp),
        message('user', 'Ok go.', undefined, '2026-99-99T99:99:99Z'),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    await runHook(f.event, { ...f.config, contextualCapture: true, minCaptureLength: 100, sessionSummary: false });
    const write = f.requests.find(request => request.url === '/api/memories');

    assert.ok(write);
    assert.doesNotMatch(write.body.content, /x{100}/);
    assert.match(write.body.content, /assistant_timestamp=null/);
    assert.match(write.body.content, /user_timestamp=null/);
    assert.equal(write.body.metadata.source_turns.assistant.timestamp, null);
    assert.equal(write.body.metadata.source_turns.user.timestamp, null);
});

test('contextual capture skips an oversized session ID instead of expanding the locator', async t => {
    const f = await fixture(t);
    await f.write([
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.', 'final_answer'),
        message('user', 'Ok go.'),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    await runHook({ ...f.event, session_id: 's'.repeat(257) }, {
        ...f.config,
        contextualCapture: true,
        minCaptureLength: 100,
        sessionSummary: false
    });

    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 0);
});

test('contextual capture does not pair a short reply when an assistant turn is not immediately before it', async t => {
    const f = await fixture(t);
    await f.write([
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.', 'final_answer'),
        message('user', 'The display has several neutral properties and navigation was visible during an ordinary page review. This sentence only adds descriptive context and does not state a decision or ask for a change.'),
        message('user', 'Ok go.'),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    await runHook(f.event, { ...f.config, contextualCapture: true, minCaptureLength: 100, sessionSummary: false });

    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 0);
});

test('contextual capture refuses a pair when truncation removes the detected signal', async t => {
    const f = await fixture(t);
    const longAssistant = 'Neutral point. '.repeat(16)
        + 'We decided to keep the index in SQLite because it supports the required transactions.';
    await f.write([
        message('assistant', longAssistant, 'final_answer'),
        message('user', 'Ok go.'),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    await runHook(f.event, {
        ...f.config,
        contextualCapture: true,
        minCaptureLength: 330,
        maxCaptureLength: 100,
        sessionSummary: false
    });

    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 0);
});

test('contextual capture does not carry a #skip assistant turn into the next reply', async t => {
    const f = await fixture(t);
    await f.write([
        message('user', '#skip private proposal'),
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.', 'final_answer'),
        message('user', 'Ok go.'),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    await runHook(f.event, { ...f.config, contextualCapture: true, minCaptureLength: 100, sessionSummary: false });

    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 0);
});

test('short-reply context remains disabled by default', async t => {
    const f = await fixture(t);
    await f.write([
        message('assistant', 'We decided to keep the index in SQLite because it supports the required transactions.', 'final_answer'),
        message('user', 'Ok go.'),
        message('assistant', 'Understood.', 'final_answer')
    ]);

    await runHook(f.event, { ...f.config, minCaptureLength: 100, sessionSummary: false });

    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 0);
});

test('contextualCapture configuration must be explicitly boolean', async t => {
    const f = await fixture(t);

    for (const bad of [{ contextualCapture: 'true' }, { autoCapture: 'false' }, { sessionSummary: 'false' }]) {
        await assert.rejects(
            runHook(f.event, { ...f.config, ...bad }),
            /Invalid memory configuration/
        );
    }
    assert.equal(f.requests.length, 0);
});

test('default configuration starts in retrieval-only mode and covers all four write combinations', async t => {
    const exampleConfig = JSON.parse(await fs.readFile(path.resolve(__dirname, '../config.example.json'), 'utf8'));
    assert.equal(exampleConfig.autoCapture, false);
    assert.equal(exampleConfig.sessionSummary, false);

    const defaults = validateConfig({});
    assert.equal(defaults.autoCapture, false);
    assert.equal(defaults.sessionSummary, false);
    assert.equal(defaults.contextualCapture, false);

    const f = await fixture(t);
    const { autoCapture: _auto, sessionSummary: _summary, ...omittedWriteConfig } = f.config;
    await f.write([
        message('user', 'Investigating GitHub issue: HTTP 500 error in webhook handler.'),
        message('assistant', decision, 'final_answer'),
        message('user', '#remember Prefer retrieval-only mode by default.')
    ]);

    const start = await runHook({ ...f.event, hook_event_name: 'SessionStart' }, omittedWriteConfig);
    assert.equal(start.systemMessage, 'Memory: loaded 2 project memories.');
    assert.match(start.hookSpecificOutput.additionalContext, /Use transactions/);

    for (const hookEventName of ['Stop', 'PreCompact', 'SessionEnd']) {
        const out = await runHook({ ...f.event, hook_event_name: hookEventName }, omittedWriteConfig);
        assert.equal(out, null, `${hookEventName} should not report writes when defaults apply`);
    }
    assert.equal(f.requests.filter(r => r.url === '/api/memories').length, 0);

    const cases = [
        { sessionId: 'combo-off-off', autoCapture: false, sessionSummary: false, expectedTypes: [], expectedMessage: null },
        { sessionId: 'combo-on-off', autoCapture: true, sessionSummary: false, expectedTypes: ['error', 'decision', 'note'], expectedMessage: 'Memory: saved 3 memories.' },
        { sessionId: 'combo-off-on', autoCapture: false, sessionSummary: true, expectedTypes: ['session'], expectedMessage: 'Memory: saved a session summary.' },
        { sessionId: 'combo-on-on', autoCapture: true, sessionSummary: true, expectedTypes: ['error', 'decision', 'note', 'session'], expectedMessage: 'Memory: saved 3 memories and a session summary.' }
    ];

    for (const c of cases) {
        const g = await fixture(t);
        await g.write([
            message('user', 'We hit an error when parsing empty JSON payloads in the webhook handler and fixed the fallback.'),
            message('assistant', decision, 'final_answer'),
            message('user', '#remember Keep automatic writes opt-in.')
        ]);
        const result = await runHook(
            { ...g.event, session_id: c.sessionId, hook_event_name: 'Stop' },
            { ...g.config, autoCapture: c.autoCapture, sessionSummary: c.sessionSummary }
        );
        const writes = g.requests.filter(r => r.url === '/api/memories');
        assert.deepEqual(writes.map(r => r.body.memory_type), c.expectedTypes);
        assert.deepEqual(result, c.expectedMessage ? { systemMessage: c.expectedMessage } : null);
    }
});

async function fixture(t) {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'codex-memory-test-'));
    const requests = [];
    const memories = new Map();
    let rejectStores = false;
    let rejectSearch = false;
    const searchStatusByStore = {};
    const searchResultsByStore = {};
    const server = http.createServer(async (req, res) => {
        let body = '';
        for await (const chunk of req) body += chunk;
        requests.push({ url: req.url, headers: req.headers, body: JSON.parse(body || '{}') });
        res.setHeader('Content-Type', 'application/json');
        if (req.method === 'GET' && req.url.startsWith('/api/memories/')) {
            const memory = memories.get(req.url.split('/').pop().split('?')[0]);
            if (!memory) { res.statusCode = 404; res.end('{}'); return; }
            res.end(JSON.stringify(memory));
        } else if (req.url === '/api/search') {
            const storeStatus = searchStatusByStore[requests.at(-1).body.store];
            if (storeStatus) { res.statusCode = storeStatus; res.end('{}'); return; }
            if (rejectSearch) { res.statusCode = 503; res.end('{}'); return; }
            const storeResults = searchResultsByStore[requests.at(-1).body.store];
            if (storeResults) { res.end(JSON.stringify({ results: storeResults })); return; }
            res.end(JSON.stringify({ results: [
                { memory: { content: 'unrelated project', tags: ['elsewhere'] } },
                { memory: { content: 'Use transactions for writes.', tags: ['project'] } },
                { memory: { content: 'Keep the schema in migrations.', tags: ['project'] } }
            ] }));
        } else if (rejectStores === 'deleted') {
            // Content deleted on the server and sent without restore_deleted (#1560).
            res.statusCode = 409;
            res.end('{"detail":{"message":"Not stored: this content was deleted"}}');
        } else if (rejectStores && typeof rejectStores === 'object') {
            res.end(JSON.stringify(rejectStores));
        } else if (rejectStores === true || requests.length === rejectStores) {
            res.statusCode = 503;
            res.end('{"success":false}');
        } else {
            const payload = requests.at(-1).body;
            const contentHash = crypto.createHash('sha256').update(payload.content.trim().toLowerCase()).digest('hex');
            if (memories.has(contentHash)) {
                // Match the SQLite-backed HTTP API's exact-duplicate response.
                res.end(JSON.stringify({ success: false, message: 'Duplicate content detected (exact match)', content_hash: null }));
            } else {
                memories.set(contentHash, { ...payload, content_hash: contentHash });
                res.end(JSON.stringify({ success: true, content_hash: contentHash }));
            }
        }
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(async () => { await new Promise(resolve => server.close(resolve)); await fs.rm(dir, { recursive: true }); });
    const config = { endpoint: `http://127.0.0.1:${server.address().port}`, apiKey: 'test-only',
        projectName: 'project', stateDir: path.join(dir, 'state'), minCaptureLength: 40,
        autoCapture: true, sessionSummary: true };
    const transcript = path.join(dir, 'rollout.jsonl');
    const event = { session_id: '../../untrusted-session', cwd: dir, transcript_path: transcript, hook_event_name: 'Stop' };
    const write = rows => fs.writeFile(transcript, rows.map(JSON.stringify).join('\n'));
    return { dir, requests, memories, config, event, write, searchResultsByStore, searchStatusByStore, reject: value => { rejectStores = value; }, failSearch: () => { rejectSearch = true; } };
}

test('startup injects bounded project-scoped context and sends the configured API key', async t => {
    const f = await fixture(t);
    const result = await runHook({ ...f.event, hook_event_name: 'SessionStart', source: 'compact' }, f.config);
    assert.equal(result.hookSpecificOutput.hookEventName, 'SessionStart');
    assert.match(result.hookSpecificOutput.additionalContext, /Use transactions/);
    assert.doesNotMatch(result.hookSpecificOutput.additionalContext, /unrelated project/);
    assert.equal(result.systemMessage, 'Memory: loaded 2 project memories.');
    assert.equal(f.requests[0].headers['x-api-key'], 'test-only');
    assert.equal(f.requests[0].body.n_results, 32);
});

test('the loaded count excludes memories cut off by the context budget', async t => {
    const f = await fixture(t);
    const result = await runHook({ ...f.event, hook_event_name: 'SessionStart' }, { ...f.config, contextChars: 130 });
    assert.match(result.hookSpecificOutput.additionalContext, /Use transactions/);
    assert.doesNotMatch(result.hookSpecificOutput.additionalContext, /Keep the schema/);
    assert.equal(result.systemMessage, 'Memory: loaded 1 project memory.');
    const headerOnly = await runHook({ ...f.event, hook_event_name: 'SessionStart', session_id: 'tiny' }, { ...f.config, contextChars: 100 });
    assert.match(headerOnly.hookSpecificOutput.additionalContext, /^Project memories: project/);
    assert.equal(headerOnly.systemMessage, undefined);
});

test('a cached context trimmed by a smaller budget is reported without its stale count', async t => {
    const f = await fixture(t);
    const start = { ...f.event, hook_event_name: 'SessionStart' };
    await runHook(start, f.config);
    f.failSearch();
    const result = await runHook(start, { ...f.config, contextChars: 130 });
    assert.doesNotMatch(result.hookSpecificOutput.additionalContext, /Keep the schema/);
    assert.equal(result.systemMessage, 'Memory: retrieval failed, using cached project memories.');
});

test('startup with no project memories stays silent', async t => {
    const f = await fixture(t);
    const result = await runHook({ ...f.event, hook_event_name: 'SessionStart' }, { ...f.config, projectName: 'empty' });
    assert.equal(result, null);
});

test('cached context from state without a count is reported without one', async t => {
    const f = await fixture(t);
    const start = { ...f.event, hook_event_name: 'SessionStart' };
    await runHook(start, f.config);
    const stateFile = path.join(f.config.stateDir, (await fs.readdir(f.config.stateDir)).find(name => name.endsWith('.json')));
    const { contextCount, ...legacy } = JSON.parse(await fs.readFile(stateFile, 'utf8'));
    assert.equal(contextCount, 2);
    await fs.writeFile(stateFile, JSON.stringify(legacy));
    f.failSearch();
    const result = await runHook(start, f.config);
    assert.equal(result.systemMessage, 'Memory: retrieval failed, using cached project memories.');
});

test('a checkpoint reports new writes in one message and stays silent when nothing is new', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    assert.deepEqual(await runHook(f.event, f.config), { systemMessage: 'Memory: saved 1 memory and a session summary.' });
    assert.equal(await runHook(f.event, f.config), null);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer'),
        message('user', 'What did you find?'), message('assistant', learning, 'final_answer')]);
    const result = await runHook({ ...f.event, hook_event_name: 'PreCompact' }, f.config);
    assert.deepEqual(result, { systemMessage: 'Memory: saved 1 memory and a session summary.' });
});

test('captures and summaries are reported on their own when the other is disabled', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer'),
        message('user', 'What did you find?'), message('assistant', learning, 'final_answer')]);
    assert.deepEqual(await runHook(f.event, { ...f.config, sessionSummary: false }), { systemMessage: 'Memory: saved 2 memories.' });
    assert.deepEqual(await runHook({ ...f.event, session_id: 'summary-only' }, { ...f.config, autoCapture: false }),
        { systemMessage: 'Memory: saved a session summary.' });
});

test('confirmed duplicates, failures and SessionEnd never report a save', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await runHook({ ...f.event, session_id: 'previous-session' }, f.config);
    assert.equal(await runHook(f.event, f.config), null);
    assert.equal(f.requests.filter(r => r.url.startsWith('/api/memories/')).length, 2);
    await f.write([message('user', 'What did you find?'), message('assistant', learning, 'final_answer')]);
    f.reject(true);
    await assert.rejects(runHook({ ...f.event, session_id: 'failing-session' }, f.config), /HTTP 503/);
    f.reject(false);
    assert.equal(await runHook({ ...f.event, session_id: 'failing-session', hook_event_name: 'SessionEnd' }, f.config), null);
    assert.ok(f.requests.some(r => r.body.memory_type === 'learning'));
});

test('captures and summaries refused as deleted are checkpointed but never reported as saved', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    f.reject('deleted');
    assert.equal(await runHook(f.event, f.config), null);
    const sent = f.requests.length;
    assert.ok(sent >= 2);
    assert.equal(await runHook(f.event, f.config), null);
    assert.equal(f.requests.length, sent);
});

test('capture and incremental summaries survive process restarts without duplicate writes', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await runHook(f.event, f.config);
    assert.equal(f.requests.length, 2);
    assert.deepEqual(f.requests.map(r => r.body.memory_type), ['decision', 'session']);
    assert.equal(f.requests[0].body.tags[0], 'project');
    assert.equal(f.requests[0].body.metadata.session_id, f.event.session_id);
    await runHook({ ...f.event, hook_event_name: 'SessionEnd' }, f.config);
    assert.equal(f.requests.length, 2);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer'),
        message('user', 'What did you find?'), message('assistant', learning, 'final_answer')]);
    await runHook(f.event, f.config);
    assert.equal(f.requests.length, 4);
    assert.doesNotMatch(f.requests[3].body.content, /decided to use SQLite/);
    const files = await fs.readdir(f.config.stateDir);
    assert.ok(files.every(name => /^[a-f0-9]{64}\.json$/.test(name)));
});

test('#skip excludes a whole turn from capture and summaries; #remember forces a short note', async t => {
    const f = await fixture(t);
    await f.write([message('user', '#skip private discussion'), message('assistant', decision, 'final_answer'),
        message('user', '#remember My preferred editor is Vim.'), message('assistant', 'Understood.', 'final_answer')]);
    await runHook(f.event, f.config);
    assert.ok(f.requests.length > 0);
    assert.ok(f.requests.every(r => !r.body.content.includes('SQLite')));
    assert.ok(f.requests.some(r => r.body.content.includes('preferred editor is Vim')));
    assert.ok(f.requests.every(r => !r.body.content.includes('Understood.')));
});

test('failed storage is retried and never marked as captured', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    f.reject(true);
    await assert.rejects(runHook(f.event, f.config), /HTTP 503/);
    f.reject(false);
    await runHook(f.event, f.config);
    assert.ok(f.requests.some(r => r.body.memory_type === 'session'));
});

test('a failed summary retries without repeating an individual capture that already succeeded', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    f.reject(2);
    await assert.rejects(runHook(f.event, f.config), /HTTP 503/);
    f.reject(false);
    await runHook(f.event, f.config);
    assert.deepEqual(f.requests.map(r => r.body.memory_type), ['decision', 'session', 'session']);
});

test('exact duplicates from earlier sessions do not block new captures or checkpoint progress', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await runHook({ ...f.event, session_id: 'previous-session' }, f.config);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer'),
        message('user', 'What did you find?'), message('assistant', learning, 'final_answer')]);
    await runHook(f.event, f.config);
    const freshWrites = f.requests.slice(2);
    assert.ok(freshWrites.some(r => r.url.startsWith('/api/memories/')));
    assert.ok(freshWrites.some(r => r.body.memory_type === 'learning'));
    assert.ok(freshWrites.some(r => r.body.memory_type === 'session'));
    const count = f.requests.length;
    await runHook(f.event, f.config);
    assert.equal(f.requests.length, count);
});

test('an exact-duplicate session summary is confirmed and checkpointed', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await runHook({ ...f.event, session_id: 'previous-session' }, f.config);
    await runHook(f.event, f.config);
    const count = f.requests.length;
    assert.equal(f.requests.filter(r => r.url.startsWith('/api/memories/')).length, 2);
    await runHook(f.event, f.config);
    assert.equal(f.requests.length, count);
});

test('an unconfirmed exact duplicate remains retryable instead of suppressing an unsaved memory', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    f.reject({ success: false, message: 'Duplicate content detected (exact match); already exists in store \'docs\'' });
    await assert.rejects(runHook(f.event, f.config), /HTTP 404/);
    const contentHash = crypto.createHash('sha256').update(`Project: project\n\n${decision}`.toLowerCase()).digest('hex');
    f.memories.set(contentHash, { content_hash: contentHash, content: 'A different memory' });
    await assert.rejects(runHook(f.event, f.config), /Memory service rejected request/);
    f.memories.clear();
    f.reject(false);
    await runHook(f.event, f.config);
    assert.equal(f.requests.filter(r => r.body.memory_type === 'decision').length, 3);
    assert.ok(f.requests.some(r => r.body.memory_type === 'session'));
});

test('semantic duplicate and other application rejections remain failures without an exact-match lookup', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    for (const rejection of ['Storage temporarily unavailable', 'Duplicate content detected (semantically similar to abc)']) {
        f.reject({ success: false, message: rejection });
        await assert.rejects(runHook(f.event, f.config), /Memory service rejected request/);
    }
    assert.equal(f.requests.filter(r => r.url.startsWith('/api/memories/')).length, 0);
    f.reject(false);
    await runHook(f.event, f.config);
    assert.ok(f.requests.some(r => r.body.memory_type === 'session'));
});

test('repeated pending outcomes occupy one summary slot before the eight-item limit', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Choose storage.'),
        ...Array.from({ length: 9 }, () => message('assistant', decision, 'final_answer')),
        message('assistant', learning, 'final_answer')]);
    await runHook(f.event, f.config);
    const summary = f.requests.find(r => r.body.memory_type === 'session').body.content;
    assert.equal(summary.split(decision).length - 1, 1);
    assert.equal(summary.split(learning).length - 1, 1);
});

test('parallel Stop and PreCompact hooks serialize writes and cached context survives an outage', async t => {
    const f = await fixture(t);
    const start = { ...f.event, hook_event_name: 'SessionStart' };
    const first = await runHook(start, f.config);
    f.failSearch();
    const cached = await runHook({ ...start, source: 'compact' }, f.config);
    assert.deepEqual(cached.hookSpecificOutput, first.hookSpecificOutput);
    assert.equal(cached.systemMessage, 'Memory: retrieval failed, using 2 cached project memories.');
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await Promise.all([runHook(f.event, f.config), runHook({ ...f.event, hook_event_name: 'PreCompact' }, f.config)]);
    assert.equal(f.requests.filter(r => r.url === '/api/memories').length, 2);
});

async function lockSession(f, ageMs, directory = false) {
    await runHook({ ...f.event, hook_event_name: 'SessionStart' }, f.config);
    const stateFile = (await fs.readdir(f.config.stateDir)).find(name => name.endsWith('.json'));
    const lockname = path.join(f.config.stateDir, `${stateFile}.lock`);
    if (directory) await fs.mkdir(lockname);
    const ownerPath = directory ? path.join(lockname, 'owner-deadbeef') : lockname;
    await fs.writeFile(ownerPath, 'lock-owner');
    const modified = new Date(Date.now() - ageMs);
    await fs.utimes(ownerPath, modified, modified);
    f.requests.length = 0;
    return lockname;
}

test('SessionStart recovers a stale lock and loads memories in the same callback', async t => {
    const f = await fixture(t);
    const lockname = await lockSession(f, 61000);
    const result = await runHook({ ...f.event, hook_event_name: 'SessionStart', source: 'resume' }, f.config);
    assert.match(result?.hookSpecificOutput?.additionalContext || '', /Use transactions/);
    assert.equal(f.requests.length, 1);
    await assert.rejects(fs.stat(lockname), { code: 'ENOENT' });
});

test('the final SessionEnd recovers a stale lock and checkpoints pending outcomes', async t => {
    const f = await fixture(t);
    const lockname = await lockSession(f, 61000);
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await runHook({ ...f.event, hook_event_name: 'SessionEnd' }, f.config);
    assert.deepEqual(f.requests.map(r => r.body.memory_type), ['decision', 'session']);
    await assert.rejects(fs.stat(lockname), { code: 'ENOENT' });
});

test('a fresh lock is preserved and its competing callback does no work', async t => {
    const f = await fixture(t);
    const lockname = await lockSession(f, 0);
    const result = await runHook({ ...f.event, hook_event_name: 'SessionStart' }, f.config);
    assert.equal(result, null);
    assert.equal(f.requests.length, 0);
    assert.equal(await fs.readFile(lockname, 'utf8'), 'lock-owner');
});

test('two callbacks observing the same stale owner cannot delete the winner\'s replacement lock', async t => {
    const f = await fixture(t);
    const lockname = await lockSession(f, 61000, true);
    const ownerPath = path.join(lockname, 'owner-deadbeef');
    const originalStat = fs.stat;
    let observations = 0, release;
    const bothObserved = new Promise(resolve => { release = resolve; });
    t.mock.method(fs, 'stat', async (...args) => {
        const result = await originalStat(...args);
        if (args[0] === ownerPath) {
            if (++observations === 2) release();
            await bothObserved;
        }
        return result;
    });
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await Promise.all([runHook(f.event, f.config), runHook({ ...f.event, hook_event_name: 'PreCompact' }, f.config)]);
    assert.equal(observations, 2);
    assert.deepEqual(f.requests.map(r => r.body.memory_type), ['decision', 'session']);
    await assert.rejects(originalStat(lockname), { code: 'ENOENT' });
    assert.ok((await fs.readdir(f.config.stateDir)).every(name => name.endsWith('.json')));
});

test('legacy stale-lock recovery cannot unlink a replacement acquired by another callback', async t => {
    const f = await fixture(t);
    const lockname = await lockSession(f, 61000);
    const originalStat = fs.stat, originalLstat = fs.lstat;
    const originalOpen = fs.open, originalRename = fs.rename, originalUnlink = fs.unlink;
    let observations = 0, removals = 0, releaseSnapshots, acquired;
    const bothObserved = new Promise(resolve => { releaseSnapshots = resolve; });
    const winnerAcquired = new Promise(resolve => { acquired = resolve; });
    const observe = original => async (...args) => {
        const result = await original(...args);
        if (args[0] === lockname && result.isFile()) {
            if (++observations === 2) releaseSnapshots();
            await bothObserved;
        }
        return result;
    };
    t.mock.method(fs, 'stat', observe(originalStat));
    t.mock.method(fs, 'lstat', observe(originalLstat));
    t.mock.method(fs, 'open', async (...args) => {
        const result = await originalOpen(...args);
        if (args[0] === lockname && args[1] === 'wx') acquired();
        return result;
    });
    t.mock.method(fs, 'rename', async (...args) => {
        const result = await originalRename(...args);
        if (args[1] === lockname) acquired();
        return result;
    });
    t.mock.method(fs, 'unlink', async (...args) => {
        if (args[0] === lockname && ++removals === 2) await winnerAcquired;
        return originalUnlink(...args);
    });
    await f.write([message('user', 'Choose storage.'), message('assistant', decision, 'final_answer')]);
    await Promise.all([runHook(f.event, f.config), runHook({ ...f.event, hook_event_name: 'PreCompact' }, f.config)]);
    assert.equal(observations, 2);
    assert.deepEqual(f.requests.map(r => r.body.memory_type), ['decision', 'session']);
});

test('absolute request timeout stops a server that trickles response bytes', async t => {
    const server = http.createServer((req, res) => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        const timer = setInterval(() => res.write(' '), 5);
        res.on('close', () => clearInterval(timer));
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => new Promise(resolve => server.close(resolve)));
    await assert.rejects(request({ endpoint: `http://127.0.0.1:${server.address().port}`, timeoutMs: 40 },
        '/api/search', {}, Date.now() + 1000), /timed out/);
});

test('plain chatter and fenced code do not create memories', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'hello'), message('assistant', 'Hello!'),
        message('user', 'Here is sample text'), message('assistant', '```text\n' + decision + '\n```', 'final_answer')]);
    await runHook(f.event, f.config);
    assert.equal(f.requests.length, 0);
});

test('CLI errors are advisory, emit no JSON fragments or secrets, and exit successfully', async t => {
    const f = await fixture(t);
    const configPath = path.join(f.dir, 'config.json');
    await fs.writeFile(configPath, JSON.stringify({ ...f.config, endpoint: 'http://127.0.0.1:1' }));
    const child = spawn(process.execPath, [path.resolve(__dirname, '../memory-hook.js')], {
        env: { ...process.env, CODEX_MEMORY_CONFIG: configPath, CODEX_MEMORY_ENDPOINT: '', CODEX_MEMORY_API_KEY: '' }
    });
    let stdout = '', stderr = '';
    child.stdout.on('data', data => { stdout += data; });
    child.stderr.on('data', data => { stderr += data; });
    child.stdin.end(JSON.stringify({ ...f.event, hook_event_name: 'SessionStart' }));
    const code = await new Promise(resolve => child.on('close', resolve));
    assert.equal(code, 0);
    assert.equal(stdout, '');
    assert.match(stderr, /Memory hook unavailable/);
    assert.doesNotMatch(stderr, /test-only/);
});

test('auto-capture and session summary stamp write_origin=harvest (#2483)', async t => {
    const f = await fixture(t);
    await f.write([
        message('user', 'Choose storage.'),
        message('assistant', decision, 'final_answer'),
    ]);
    await runHook(f.event, { ...f.config, sessionSummary: true });

    const writes = f.requests.filter(r => r.url === '/api/memories');
    assert.ok(writes.length >= 2, 'expected both capture and session summary writes');
    for (const write of writes) {
        assert.equal(write.body.metadata.write_origin, 'harvest');
    }
});

test('store config defaults keep default-store behavior', () => {
    const config = validateConfig({});
    assert.equal(config.writeStore, 'default');
    assert.deepEqual(config.readStores, ['default']);
});

function captureStderr(fn) {
    const original = process.stderr.write;
    let text = '';
    process.stderr.write = chunk => { text += chunk; return true; };
    try { return { result: fn(), text }; } finally { process.stderr.write = original; }
}

test('readStores defaults to default plus writeStore, invalid readStores fall back with a warning', () => {
    assert.deepEqual(validateConfig({ writeStore: 'codex' }).readStores, ['default', 'codex']);
    assert.deepEqual(validateConfig({ writeStore: 'codex', readStores: ['codex', 'codex'] }).readStores, ['codex']);
    const { result: bad, text } = captureStderr(
        () => validateConfig({ writeStore: 'codex', readStores: 'codex' }));
    assert.deepEqual(bad.readStores, ['default', 'codex']);
    assert.match(text, /Invalid readStores/);
    assert.deepEqual(validateConfig({ writeStore: 'codex', readStores: [] }).readStores, ['default', 'codex']);
});

test('invalid writeStore disables capture instead of falling back to default', async t => {
    for (const writeStore of ['', 'all']) {
        const { result: config, text } = captureStderr(() => validateConfig({ writeStore }));
        assert.equal(config.writeStore, null);
        assert.deepEqual(config.readStores, ['default']);
        assert.match(text, /Invalid writeStore.*skipping capture/);
    }
    // "all" is not a supported readStore either.
    const { result: config, text } = captureStderr(
        () => validateConfig({ writeStore: 'codex', readStores: ['all'] }));
    assert.deepEqual(config.readStores, ['default', 'codex']);
    assert.match(text, /Invalid readStores/);

    const f = await fixture(t);
    await f.write([message('user', 'Please fix this.'), message('assistant', decision, 'final_answer')]);
    const original = process.stderr.write;
    let stderr = '';
    process.stderr.write = chunk => { stderr += chunk; return true; };
    try {
        await runHook(f.event, { ...f.config, writeStore: 'all' });
    } finally { process.stderr.write = original; }
    assert.equal(f.requests.filter(request => request.url === '/api/memories').length, 0);
    assert.match(stderr, /Invalid writeStore.*skipping capture/);
});

test('retrieval skips a store only on 403, other errors surface', async t => {
    const f = await fixture(t);
    f.searchStatusByStore.default = 403;
    const result = await runHook({ ...f.event, hook_event_name: 'SessionStart' },
        { ...f.config, writeStore: 'codex' });
    assert.match(result.hookSpecificOutput.additionalContext, /Use transactions/);
    assert.deepEqual(f.requests.map(request => request.body.store), ['default', 'codex']);

    const g = await fixture(t);
    g.searchStatusByStore.default = 503;
    await assert.rejects(
        runHook({ ...g.event, hook_event_name: 'SessionStart' }, { ...g.config, writeStore: 'codex' }),
        /HTTP 503/);
    assert.deepEqual(g.requests.map(request => request.body.store), ['default']);
});

test('capture writes to writeStore and retrieval searches every readStore', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'Please fix this.'), message('assistant', decision, 'final_answer')]);
    await runHook(f.event, { ...f.config, writeStore: 'codex' });
    const writes = f.requests.filter(request => request.url === '/api/memories');
    assert.ok(writes.length >= 1);
    assert.ok(writes.every(request => request.body.store === 'codex'));

    f.requests.length = 0;
    await runHook({ ...f.event, hook_event_name: 'SessionStart' }, { ...f.config, writeStore: 'codex' });
    const searches = f.requests.filter(request => request.url === '/api/search');
    assert.deepEqual(searches.map(request => request.body.store), ['default', 'codex']);
});

test('changing writeStore re-captures the session into the new store', async t => {
    const f = await fixture(t);
    await f.write([message('user', 'hello'), message('assistant', decision, 'final_answer')]);
    const writes = () => f.requests.filter(request => request.url === '/api/memories').map(request => request.body.store);
    await runHook(f.event, f.config);
    const first = writes().length;
    assert.ok(first >= 1);
    await runHook(f.event, { ...f.config, writeStore: 'default' });
    assert.equal(writes().length, first, 'the default store keeps its existing checkpoint');
    await runHook(f.event, { ...f.config, writeStore: 'codex' });
    assert.ok(writes().slice(first).length >= 1);
    assert.ok(writes().slice(first).every(store => store === 'codex'));
});

test('merged search ranks by similarity_score, a single store keeps the server order', async t => {
    const hit = (content, similarity_score) => ({ memory: { content, tags: ['project'] }, similarity_score });
    const f = await fixture(t);
    f.searchResultsByStore.default = [hit('shared low', 0.2), hit('shared mid', 0.5)];
    f.searchResultsByStore.codex = [hit('private high', 0.9)];
    const start = { ...f.event, hook_event_name: 'SessionStart' };
    const merged = await runHook(start, { ...f.config, writeStore: 'codex', maxMemories: 1 });
    assert.match(merged.hookSpecificOutput.additionalContext, /private high/);
    const single = await runHook(start, { ...f.config, maxMemories: 1 });
    assert.match(single.hookSpecificOutput.additionalContext, /shared low/);
});

test('cached context is not reused after readStores changes', async t => {
    const f = await fixture(t);
    const start = { ...f.event, hook_event_name: 'SessionStart' };
    const both = { ...f.config, writeStore: 'codex' };
    await runHook(start, both);
    f.searchStatusByStore.default = 503;
    f.searchStatusByStore.codex = 503;
    const cached = await runHook(start, both);
    assert.match(cached.hookSpecificOutput.additionalContext, /Use transactions/);
    await assert.rejects(runHook(start, { ...both, readStores: ['codex'] }), /HTTP 503/);
});
