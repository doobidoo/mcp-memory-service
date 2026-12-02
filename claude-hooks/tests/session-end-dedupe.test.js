'use strict';

/**
 * Tests for one-summary-per-session in the SessionEnd hook (#2150).
 *
 * Run: node --test claude-hooks/tests/session-end-dedupe.test.js
 *
 * Every SessionEnd re-summarizes the whole transcript, and the server does not
 * dedupe memory_type 'session' (#898), so exiting and resuming one session used
 * to add a near-identical summary each time. The hook now tags the summary with
 * the session id, skips a repeat end whose transcript has not grown, updates
 * the stored summary when it has, and stores as before when the lookup fails.
 *
 * MemoryClient's network methods are replaced by an in-memory fake. Only the
 * onSessionEnd test opens a socket, to a local server on 127.0.0.1 that
 * receives the quality-evaluation requests.
 */

const { test, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const crypto = require('crypto');
const { MemoryClient } = require('../utilities/memory-client');
const { _internal, handler: onSessionEnd } = require('../core/session-end');
const {
    storeSessionMemory,
    decideSessionWrite,
    normalizeSessionId,
    sessionTag,
    sessionEndDeadline,
    lookupTimeoutMs,
} = _internal;

const SESSION_ID = '00893aaf-19fa-41d2-8238-13269b9b3ca0';
const PATCHED = ['connect', 'disconnect', 'storeMemory', 'findMemoriesByTags', 'updateMemory', 'deleteMemory'];

const projectContext = { name: 'widget-repo', language: 'JavaScript', frameworks: [] };

function analysisOfLength(sessionLength) {
    return {
        topics: ['testing'],
        decisions: ['decided to keep one summary per session'],
        insights: [],
        codeChanges: [],
        nextSteps: [],
        sessionLength,
        confidence: 0.2,
    };
}

/** The server's content hash: sha256 of the trimmed, lowercased text. */
function contentHash(text) {
    return crypto.createHash('sha256').update(String(text).trim().toLowerCase()).digest('hex');
}

/**
 * In-memory stand-in for the HTTP API: POST /api/memories, POST
 * /api/search/by-tag (newest first), PUT /api/memories/{hash} (new hash, old
 * version no longer listed) and DELETE /api/memories/{hash}.
 *
 * With `chunkSize` set, a store longer than that is split the way a backend
 * with a content limit does it (memory_service.store_memory): consecutive
 * substrings, each its own row under the hash of its own text, with the same
 * tags and metadata plus chunk_index, total_chunks and original_hash. A chunk
 * whose hash exists already (exact duplicate) or was deleted before (delete
 * record, #1560) is not stored, and the store still succeeds when any chunk
 * was stored, answering with the first stored hash, as the HTTP API does.
 */
function installFakeServer() {
    const state = {
        memories: [], calls: [], nextId: 1, protocol: 'http', chunkSize: 0, deletedHashes: new Set(),
        lookup: null, lookupAfterStore: null, update: null, storeOverride: null, deleteOverride: null,
        failChunk: null,  // (text) => true to make that chunk fail to store, as a backend error would
    };
    const originals = Object.fromEntries(PATCHED.map((name) => [name, MemoryClient.prototype[name]]));

    MemoryClient.prototype.connect = async function () {
        state.storedThisRun = false;
        this.activeProtocol = state.protocol;
        return { protocol: state.protocol };
    };
    MemoryClient.prototype.disconnect = async function () {
        this.activeProtocol = null;
    };
    MemoryClient.prototype.storeMemory = async function (content, { tags, memoryType, metadata, timeoutMs }) {
        state.calls.push({ op: 'store', timeoutMs });
        state.storedThisRun = true;
        if (state.storeOverride) return state.storeOverride();
        if (!state.chunkSize || content.length <= state.chunkSize) {
            const hash = `hash-${state.nextId++}`;
            state.memories.unshift({ content_hash: hash, content, tags, memory_type: memoryType, metadata });
            return { success: true, contentHash: hash };
        }
        const pieces = [];
        for (let at = 0; at < content.length; at += state.chunkSize) pieces.push(content.slice(at, at + state.chunkSize));
        const originalHash = contentHash(content);
        const stored = [];
        pieces.forEach((piece, index) => {
            const hash = contentHash(piece);
            if (state.deletedHashes.has(hash) || state.memories.some((m) => m.content_hash === hash)) return;
            if (state.failChunk && state.failChunk(piece)) return;
            stored.push({
                content_hash: hash,
                content: piece,
                tags,
                memory_type: memoryType,
                metadata: { ...metadata, chunk_index: index, total_chunks: pieces.length, original_hash: originalHash },
            });
        });
        if (stored.length === 0) return { success: false, rejected: true, error: 'Failed to store all chunks' };
        state.memories.unshift(...stored.reverse());
        return { success: true, contentHash: stored[stored.length - 1].content_hash };
    };
    MemoryClient.prototype.deleteMemory = async function (hash, opts) {
        state.calls.push({ op: 'delete', hash, opts });
        if (state.deleteOverride) {
            const result = state.deleteOverride(hash);
            if (result) return result;
        }
        state.memories = state.memories.filter((m) => m.content_hash !== hash);
        state.deletedHashes.add(hash);
        return { success: true };
    };
    MemoryClient.prototype.findMemoriesByTags = async function (tags, opts) {
        state.calls.push({ op: 'lookup', tags, opts });
        if (state.lookup) {
            const answer = state.lookup();
            if (answer) return answer;  // null: answer normally
        }
        if (state.lookupAfterStore && state.storedThisRun) return state.lookupAfterStore();
        const memories = state.memories.filter((m) => tags.every((t) => m.tags.includes(t)));
        return { success: true, memories };
    };
    MemoryClient.prototype.updateMemory = async function (hash, fields, opts) {
        state.calls.push({ op: 'update', hash, opts });
        if (state.update) return state.update();
        const index = state.memories.findIndex((m) => m.content_hash === hash);
        if (index < 0) return { success: false, error: 'HTTP 404' };
        if (fields.content === undefined) {
            // Metadata-only update: merged in place, same hash.
            const memory = state.memories[index];
            state.memories[index] = { ...memory, metadata: { ...memory.metadata, ...fields.metadata } };
            return { success: true, contentHash: hash };
        }
        const memory = {
            content_hash: `hash-${state.nextId++}`,
            content: fields.content,
            tags: fields.tags,
            memory_type: fields.memoryType,
            metadata: fields.metadata,
        };
        state.memories.splice(index, 1);
        state.memories.unshift(memory);
        return { success: true, contentHash: memory.content_hash };
    };

    state.restore = () => {
        for (const [name, fn] of Object.entries(originals)) MemoryClient.prototype[name] = fn;
    };
    return state;
}

function ops(state) {
    return state.calls.map((call) => call.op);
}

function store(sessionLength, sessionId = SESSION_ID, deadline = null, content = `summary at ${sessionLength}`) {
    return storeSessionMemory(
        'http://127.0.0.1:1', 'key', content,
        projectContext, analysisOfLength(sessionLength), false, { sessionId, deadline }
    );
}

// Split-summary fixtures: with chunkSize = 20, each block is exactly one chunk.
const CHUNK = 20;
const blocks = (...names) => names.map((name) => name.padEnd(CHUNK, '.')).join('');
const summaryOf = (memories) => memories.map((m) => m.content).join('|');
// generated_at has millisecond resolution; two stores in one millisecond would share it.
const nextMillisecond = () => { const now = Date.now(); while (Date.now() === now) { /* spin */ } };

/** Whether the rows stored for the session together contain every part of `content`. */
function covers(memories, content) {
    const { complete } = _internal.planReplacement(content, memories, []);
    return complete;
}

let server;
beforeEach(() => {
    server = installFakeServer();
});
afterEach(() => {
    server.restore();
});

test('first summary of a session is stored with session_id metadata and a session tag', async () => {
    const result = await store(500);

    assert.strictEqual(result.success, true);
    assert.deepStrictEqual(ops(server), ['lookup', 'store']);
    assert.strictEqual(server.memories.length, 1);
    const [memory] = server.memories;
    assert.strictEqual(memory.metadata.session_id, SESSION_ID);
    assert.ok(memory.tags.includes(`sys:claude-session:${SESSION_ID}`), memory.tags.join(', '));
    assert.strictEqual(memory.metadata.session_analysis.session_length, 500);
    assert.deepStrictEqual(server.calls[0].tags, [sessionTag(SESSION_ID)]);
    assert.strictEqual(server.calls[0].opts.timeoutMs, 1000);
    assert.strictEqual(server.calls[0].opts.matchAll, true);
    // The endpoint's maximum, so a split summary's chunks are not cut short.
    assert.strictEqual(server.calls[0].opts.limit, 100);
});

test('repeated session ends on an unchanged transcript leave one summary', async () => {
    await store(500);
    const second = await store(500);
    const third = await store(500);

    assert.strictEqual(second.skipped, true);
    assert.strictEqual(third.skipped, true);
    assert.strictEqual(second.contentHash, 'hash-1');
    assert.strictEqual(server.memories.length, 1);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'lookup']);
});

test('a grown transcript updates the stored summary instead of adding one', async () => {
    await store(500);
    const result = await store(900);

    assert.strictEqual(result.updated, true);
    assert.strictEqual(result.previousHash, 'hash-1');
    assert.strictEqual(result.contentHash, 'hash-2');
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'update']);
    assert.strictEqual(server.calls[3].hash, 'hash-1');
    assert.strictEqual(server.memories.length, 1);
    assert.strictEqual(server.memories[0].content, 'summary at 900');
    assert.strictEqual(server.memories[0].metadata.session_analysis.session_length, 900);
    assert.strictEqual(server.memories[0].metadata.session_id, SESSION_ID);

    // The updated summary is the baseline for the next end.
    assert.strictEqual((await store(900)).skipped, true);
});

test('a failed lookup falls back to storing a new summary', async () => {
    await store(500);
    server.lookup = () => ({ success: false, memories: [], error: 'Request timeout' });

    const result = await store(500);

    assert.strictEqual(result.success, true);
    assert.ok(!result.skipped);
    assert.strictEqual(server.memories.length, 2);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'store']);
});

test('a lookup that throws falls back to storing a new summary', async () => {
    server.lookup = () => {
        throw new Error('socket hang up');
    };

    const result = await store(500);

    assert.strictEqual(result.success, true);
    assert.strictEqual(server.memories.length, 1);
});

test('a rejected update is replaced: new summary stored, then the old one deleted', async () => {
    await store(500);
    server.update = () => ({ success: false, rejected: true, error: 'HTTP 500' });

    const result = await store(900);

    assert.strictEqual(result.success, true);
    assert.strictEqual(result.replaced, true);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'update', 'store', 'lookup', 'delete']);
    assert.strictEqual(server.calls[6].hash, 'hash-1');
    assert.strictEqual(server.memories.length, 1);
    assert.strictEqual(server.memories[0].metadata.session_analysis.session_length, 900);
});

test('an update with an unknown outcome is not followed by a store', async () => {
    // The server may have applied an update whose response never arrived; a
    // store after it would leave two summaries. At worst the stored one is stale.
    await store(500);
    server.update = () => ({ success: false, rejected: false, error: 'Request timeout' });
    const timedOut = await store(900);
    assert.strictEqual(timedOut.success, false);
    assert.strictEqual(timedOut.notUpdated, true);

    server.update = () => {
        throw new Error('socket hang up');
    };
    const threw = await store(900);
    assert.strictEqual(threw.notUpdated, true);

    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'update', 'lookup', 'update']);
    assert.strictEqual(server.memories.length, 1);
});

test('an update keeps the server-added source: and agent: tags of the stored summary', async () => {
    await store(500);
    server.memories[0].tags = [...server.memories[0].tags, 'source:build-host', 'agent:reviewer-1', 'stale-topic'];

    await store(900);

    const [memory] = server.memories;
    assert.ok(memory.tags.includes('source:build-host'), memory.tags.join(', '));
    assert.ok(memory.tags.includes('agent:reviewer-1'), memory.tags.join(', '));
    assert.ok(!memory.tags.includes('stale-topic'), 'other tags are regenerated, not carried over');
    assert.ok(memory.tags.includes(sessionTag(SESSION_ID)));
});

test('a split summary is compared as one and skipped while the transcript has not grown', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro', 'body-1', 'footer-1'));
    assert.strictEqual(server.memories.length, 3);

    const result = await store(500, SESSION_ID, null, blocks('intro', 'body-1', 'footer-2'));

    assert.strictEqual(result.skipped, true);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup']);
    assert.strictEqual(server.memories.length, 3);
});

test('a grown split summary is replaced as a whole, never PUT chunk by chunk', async () => {
    // PUT on one chunk would replace that chunk only and leave its siblings.
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro-1', 'body-1', 'footer-1'));
    const oldChunks = server.memories.map((m) => m.content_hash);
    const grown = blocks('intro-2', 'body-2', 'more-2', 'footer-2');

    const result = await store(900, SESSION_ID, null, grown);

    assert.strictEqual(result.replaced, true);
    assert.strictEqual(result.keptRows, 0);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'store', 'lookup', 'delete', 'delete', 'delete']);
    assert.deepStrictEqual(server.calls.filter((c) => c.op === 'delete').map((c) => c.hash).sort(), [...oldChunks].sort());
    assert.strictEqual(server.memories.length, 4);
    assert.ok(server.memories.every((m) => m.metadata.session_analysis.session_length === 900));
    assert.ok(covers(server.memories, grown));
});

test('an old chunk whose text the new summary repeats is kept, not deleted (exact-hash dedup)', async () => {
    // The opening section is unchanged, so the new first chunk has the same
    // hash as the stored one; the server refuses it as a duplicate and still
    // reports success. Deleting the old row would leave a gap.
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro', 'body-1', 'footer-1'));
    const introHash = contentHash(blocks('intro'));
    const grown = blocks('intro', 'body-2', 'more-2', 'footer-2');

    const result = await store(900, SESSION_ID, null, grown);

    assert.strictEqual(result.replaced, true);
    assert.strictEqual(result.keptRows, 1);
    assert.ok(!server.calls.some((c) => c.op === 'delete' && c.hash === introHash), 'the shared chunk must not be deleted');
    assert.ok(server.memories.some((m) => m.content_hash === introHash));
    assert.strictEqual(server.memories.length, 4, summaryOf(server.memories));
    assert.ok(covers(server.memories, grown), summaryOf(server.memories));

    // The kept row stays part of the session's rows; the next end compares
    // with the new summary and a further replacement keeps the shared chunk again.
    assert.strictEqual((await store(900, SESSION_ID, null, grown)).skipped, true);
    const grownAgain = blocks('intro', 'body-3', 'footer-3');
    const again = await store(1300, SESSION_ID, null, grownAgain);
    assert.strictEqual(again.replaced, true);
    assert.ok(server.memories.some((m) => m.content_hash === introHash));
    assert.strictEqual(server.memories.length, 3, summaryOf(server.memories));
    assert.ok(covers(server.memories, grownAgain), summaryOf(server.memories));
});

test('a chunk refused for another reason leaves the new summary incomplete, and nothing is deleted', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro-1', 'body-1'));
    await store(900, SESSION_ID, null, blocks('intro-2', 'body-2', 'footer-2'));
    // intro-1 and body-1 were deleted by that replacement; a delete record now
    // refuses intro-1's text (#1560).
    const before = server.memories.map((m) => m.content_hash).sort();

    const result = await store(1300, SESSION_ID, null, blocks('intro-1', 'body-3', 'footer-3'));

    assert.strictEqual(result.notUpdated, true);
    assert.match(result.error, /coverage incomplete/);
    const deletesAfter = server.calls.slice(server.calls.findLastIndex((c) => c.op === 'store')).filter((c) => c.op === 'delete');
    assert.deepStrictEqual(deletesAfter, []);
    for (const hash of before) assert.ok(server.memories.some((m) => m.content_hash === hash), 'old rows stay');
});

test('a replacement that stored only part of its chunks is retried on the next end, not skipped', async () => {
    server.chunkSize = CHUNK;
    const old = blocks('intro-1', 'body-1', 'footer-1');
    await store(500, SESSION_ID, null, old);
    const grown = blocks('intro-2', 'body-2', 'footer-2');
    server.failChunk = (piece) => piece === blocks('body-2');

    const partial = await store(900, SESSION_ID, null, grown);

    assert.strictEqual(partial.notUpdated, true);
    assert.ok(!ops(server).includes('delete'), ops(server).join(', '));
    const flagged = server.memories.filter((m) => m.metadata.summary_incomplete === 1);
    assert.deepStrictEqual(flagged.map((m) => m.content).sort(), [blocks('footer-2'), blocks('intro-2')].sort());
    assert.ok(covers(server.memories, old), 'the old summary is still whole');

    // Same transcript on the next end: the partial rows are not a baseline to skip on.
    server.failChunk = null;
    const retried = await store(900, SESSION_ID, null, grown);
    assert.strictEqual(retried.replaced, true);
    assert.ok(covers(server.memories, grown), summaryOf(server.memories));
    assert.ok(!server.memories.some((m) => m.metadata.session_analysis.session_length === 500), 'old rows are gone');

    // Now complete: a further end with the same transcript skips.
    assert.strictEqual((await store(900, SESSION_ID, null, grown)).skipped, true);
});

test('a first summary that stored only part of its chunks is retried on the next end', async () => {
    // Over 100 characters, the smallest content limit a server can be set to.
    server.chunkSize = CHUNK;
    const summary = blocks('intro-1', 'body-1', 'body-1b', 'body-1c', 'more-1', 'footer-1');
    server.failChunk = (piece) => piece === blocks('body-1');

    const first = await store(500, SESSION_ID, null, summary);

    assert.strictEqual(first.success, true);
    assert.strictEqual(server.memories.length, 5);
    assert.ok(server.memories.every((m) => m.metadata.summary_incomplete === 1), 'partial first write is marked');

    // Same transcript on the next end: retried, not skipped.
    server.failChunk = null;
    const retried = await store(500, SESSION_ID, null, summary);
    assert.strictEqual(retried.replaced, true);
    assert.ok(covers(server.memories, summary), summaryOf(server.memories));
    assert.strictEqual((await store(500, SESSION_ID, null, summary)).skipped, true);
});

test('a gap that never fills stops being retried after three attempts', async () => {
    // A chunk refused on every store (an exact duplicate of another memory's
    // text, say) must not make every end add rows.
    server.chunkSize = CHUNK;
    server.failChunk = (piece) => piece === blocks('stuck');
    const summary = (n) => blocks('intro', 'stuck', 'body-a', 'body-b', 'body-c', `footer-${n}`);
    const attempts = () => server.memories.map((m) => m.metadata.summary_incomplete || 0);

    await store(500, SESSION_ID, null, summary(1));
    assert.deepStrictEqual([...new Set(attempts())], [1]);
    assert.strictEqual((await store(500, SESSION_ID, null, summary(2))).notUpdated, true);
    assert.strictEqual((await store(500, SESSION_ID, null, summary(3))).notUpdated, true);
    assert.strictEqual(Math.max(...attempts()), 3);
    const rows = server.memories.length;

    const fourth = await store(500, SESSION_ID, null, summary(4));
    assert.strictEqual(fourth.skipped, true);
    assert.strictEqual(server.memories.length, rows);

    // A grown transcript starts counting again.
    const grown = await store(900, SESSION_ID, null, summary(5));
    assert.strictEqual(grown.notUpdated, true);
    const newest = server.memories.filter((m) => m.metadata.session_analysis.session_length === 900);
    assert.ok(newest.length > 0 && newest.every((m) => m.metadata.summary_incomplete === 1));
});

test('the first-write check counts the session\'s older rows: a duplicate of one is no gap', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro', 'body-1', 'body-1b', 'body-1c', 'more-1', 'footer-1'));
    // The first lookup fails, so the hook stores as before; the check then sees
    // the older rows too. 'intro' is refused as a duplicate of the older row.
    let lookups = 0;
    server.lookup = () => (lookups++ === 0 ? { success: false, memories: [], error: 'Request timeout' } : null);
    nextMillisecond();
    const covered = await store(900, SESSION_ID, null, blocks('intro', 'body-2', 'body-2b', 'body-2c', 'more-2', 'footer-2'));
    assert.strictEqual(covered.success, true);
    assert.ok(server.memories.every((m) => !m.metadata.summary_incomplete), 'covered by the older row: no false alarm');
});

test('an incomplete first write with older rows present marks only its own rows', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro', 'body-1', 'body-1b', 'body-1c', 'more-1', 'footer-1'));
    const olderBefore = server.memories.map((m) => ({ hash: m.content_hash, metadata: structuredClone(m.metadata) }));
    let lookups = 0;
    server.lookup = () => (lookups++ === 0 ? { success: false, memories: [], error: 'Request timeout' } : null);
    server.failChunk = (piece) => piece === blocks('body-3');
    nextMillisecond();

    await store(1300, SESSION_ID, null, blocks('intro', 'body-3', 'body-3b', 'body-3c', 'more-3', 'footer-3'));

    const thisWrite = server.memories.filter((m) => m.metadata.session_analysis.session_length === 1300);
    assert.strictEqual(thisWrite.length, 4, summaryOf(thisWrite));  // intro was a duplicate, body-3 failed
    assert.ok(thisWrite.every((m) => m.metadata.summary_incomplete === 1), 'this write is marked');
    assert.strictEqual(olderBefore.length, 6);
    for (const older of olderBefore) {
        const now = server.memories.find((m) => m.content_hash === older.hash);
        assert.deepStrictEqual(now.metadata, older.metadata, 'older rows are untouched');
    }
});

test('the first-write check leaves the quality-evaluation reserve to its marks too', async () => {
    server.chunkSize = CHUNK;
    server.failChunk = (piece) => piece === blocks('body');
    await store(500, SESSION_ID, Date.now() + 1300, blocks('intro', 'body', 'body-b', 'body-c', 'more', 'footer'));
    const marks = server.calls.filter((c) => c.op === 'update');
    assert.ok(marks.length > 0, ops(server).join(', '));
    for (const mark of marks) assert.ok(mark.opts.timeoutMs <= 800, `mark timeout ${mark.opts.timeoutMs}`);
});

test('the first-write check is skipped for short content, without time left, or when its lookup fails', async () => {
    server.chunkSize = CHUNK;
    server.failChunk = (piece) => piece === blocks('body');
    // Distinct text per case: the fake, like the server, refuses duplicate chunks.
    const long = (label) => blocks(`intro-${label}`, 'body', `body-b-${label}`, `body-c-${label}`, `more-${label}`, `footer-${label}`);

    // 100 characters or fewer: no server splits it, so there is nothing to check.
    await store(500, 'short-session', null, blocks('intro', 'body', 'footer'));
    assert.deepStrictEqual(ops(server), ['lookup', 'store']);

    // Budget nearly spent: neither lookup runs.
    server.calls.length = 0;
    await store(500, 'late-session', Date.now() + 550, long('late'));
    assert.deepStrictEqual(ops(server), ['store']);

    // The check's lookup fails: the store stands unmarked.
    server.calls.length = 0;
    server.lookupAfterStore = () => ({ success: false, memories: [], error: 'Request timeout' });
    const result = await store(500, 'failing-session', null, long('failing'));
    assert.strictEqual(result.success, true);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup']);
    assert.ok(server.memories.every((m) => !m.metadata.summary_incomplete));
});

test('the first-write check leaves budget for the quality evaluation that follows', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, Date.now() + 1300, blocks('intro', 'body', 'body-b', 'body-c', 'more', 'footer'));
    const check = server.calls.filter((c) => c.op === 'lookup')[1];
    assert.ok(check, ops(server).join(', '));
    assert.ok(check.opts.timeoutMs <= 800, `check lookup timeout ${check.opts.timeoutMs}`);
});

test('a replacement keeps the stored summary\'s custom metadata, not its chunk fields', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro-1', 'body-1', 'footer-1'));
    for (const memory of server.memories) memory.metadata = { ...memory.metadata, custom_key: 'kept', summary_incomplete: true };

    await store(900, SESSION_ID, null, blocks('intro-2', 'body-2', 'more-2', 'footer-2'));

    assert.strictEqual(server.memories.length, 4);
    for (const memory of server.memories) {
        assert.strictEqual(memory.metadata.custom_key, 'kept');
        assert.strictEqual(memory.metadata.summary_incomplete, undefined);
        assert.strictEqual(memory.metadata.total_chunks, 4);
        assert.strictEqual(memory.metadata.session_analysis.session_length, 900);
    }

    // Also after a rejected PUT on an unsplit summary.
    server.chunkSize = 0;
    await store(500, 'second-session', null, 'single summary');
    server.memories[0].metadata.custom_key = 'kept too';
    server.update = () => ({ success: false, rejected: true, error: 'HTTP 500' });
    await store(900, 'second-session', null, 'single summary, grown');
    const [replaced] = server.memories.filter((m) => m.metadata.session_id === 'second-session');
    assert.strictEqual(replaced.content, 'single summary, grown');
    assert.strictEqual(replaced.metadata.custom_key, 'kept too');
});

test('metadataForReplacement drops chunk and server-managed fields', () => {
    const merged = _internal.metadataForReplacement(
        { custom: 1, chunk_index: 2, total_chunks: 3, original_hash: 'o', superseded_by: 's', summary_incomplete: true, session_id: 'old' },
        { session_id: 'new', generated_at: 'now' }
    );
    assert.deepStrictEqual(merged, { custom: 1, session_id: 'new', generated_at: 'now' });
});

test('a replacement whose store is rejected or unconfirmed, or cannot be checked, deletes nothing', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro-1', 'body-1', 'footer-1'));

    server.storeOverride = () => ({ success: false, rejected: true, error: 'HTTP 500' });
    const rejected = await store(900, SESSION_ID, null, blocks('intro-2', 'body-2', 'footer-2'));
    server.storeOverride = () => ({ success: false, rejected: false, error: 'Request timeout' });
    const unconfirmed = await store(900, SESSION_ID, null, blocks('intro-2', 'body-2', 'footer-2'));
    server.storeOverride = null;
    server.lookupAfterStore = () => ({ success: false, memories: [], error: 'Request timeout' });
    const unchecked = await store(900, SESSION_ID, null, blocks('intro-2', 'body-2', 'footer-2'));

    assert.strictEqual(rejected.notUpdated, true);
    assert.strictEqual(unconfirmed.notUpdated, true);
    assert.strictEqual(unchecked.notUpdated, true);
    assert.ok(!ops(server).includes('delete'), ops(server).join(', '));
    assert.ok(server.memories.filter((m) => m.metadata.session_analysis.session_length === 500).length === 3);
});

test('a replacement is not started with too little of the budget left', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro-1', 'body-1', 'footer-1'));

    // 700 ms left: enough for the lookup (700 - 500 reserve), not for a replacement.
    const result = await store(900, SESSION_ID, Date.now() + 700, blocks('intro-2', 'body-2', 'footer-2'));
    assert.strictEqual(result.notUpdated, true);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup']);

    // With the budget available, the store leaves room for the check and the deletes.
    await store(900, SESSION_ID, Date.now() + 5000, blocks('intro-2', 'body-2', 'footer-2'));
    const replacementStore = server.calls.filter((c) => c.op === 'store')[1];
    assert.ok(replacementStore.timeoutMs > 4000 && replacementStore.timeoutMs <= 4700, `store timeout ${replacementStore.timeoutMs}`);
});

test('rows a failed delete left behind are removed by the next replacement', async () => {
    server.chunkSize = CHUNK;
    await store(500, SESSION_ID, null, blocks('intro-1', 'body-1', 'footer-1'));
    const stuck = contentHash(blocks('body-1'));
    server.deleteOverride = (hash) => (hash === stuck ? { success: false, error: 'HTTP 500' } : null);

    const first = await store(900, SESSION_ID, null, blocks('intro-2', 'body-2', 'footer-2'));
    assert.strictEqual(first.replaced, true);
    assert.strictEqual(server.memories.length, 4);  // 3 new chunks + the stuck one

    server.deleteOverride = null;
    const last = blocks('intro-3', 'body-3', 'footer-3');
    await store(1300, SESSION_ID, null, last);
    assert.strictEqual(server.memories.length, 3, summaryOf(server.memories));
    assert.ok(server.memories.every((m) => m.metadata.session_analysis.session_length === 1300));
    assert.ok(covers(server.memories, last));
});

test('planReplacement keeps only old rows that fill a gap', () => {
    const content = 'Alpha beta. Gamma delta. Epsilon.';
    const row = (hash, text) => ({ content_hash: hash, content: text });
    const plan = _internal.planReplacement(
        content,
        [row('n1', 'Gamma delta. Epsilon.')],
        [row('o1', '  ALPHA BETA.  '), row('o2', 'Gamma delta.'), row('o3', 'Zeta.')]
    );
    assert.strictEqual(plan.complete, true);
    assert.deepStrictEqual(plan.kept.map((r) => r.content_hash), ['o1']);
    assert.deepStrictEqual(plan.doomed.map((r) => r.content_hash), ['o2', 'o3']);

    assert.strictEqual(_internal.planReplacement(content, [row('n1', 'Gamma delta.')], []).complete, false);
});

test('without a usable session id the summary is stored as before, with no lookup', async () => {
    for (const sessionId of [null, undefined, '', 'unknown', 'has spaces,commas']) {
        await storeSessionMemory(
            'http://127.0.0.1:1', 'key', 'summary', projectContext, analysisOfLength(500), false, { sessionId }
        );
    }
    // Callers that predate the options argument.
    await storeSessionMemory('http://127.0.0.1:1', 'key', 'summary', projectContext, analysisOfLength(500));

    assert.deepStrictEqual([...new Set(ops(server))], ['store']);
    assert.strictEqual(server.memories.length, 6);
    for (const memory of server.memories) {
        assert.ok(!('session_id' in memory.metadata));
        assert.ok(!memory.tags.some((tag) => tag.startsWith('sys:claude-session:')));
    }
});

test('decideSessionWrite ignores summaries of other sessions and compares with the longest', () => {
    const memory = (hash, sessionId, sessionLength) => ({
        content_hash: hash,
        metadata: { session_id: sessionId, session_analysis: { session_length: sessionLength } },
    });

    assert.deepStrictEqual(decideSessionWrite([], SESSION_ID, 10), { action: 'store' });
    // A server that ignored the tag filter must not make us skip or overwrite.
    assert.deepStrictEqual(decideSessionWrite([memory('other', 'another-session', 999)], SESSION_ID, 10), { action: 'store' });

    const existing = [memory('newest', SESSION_ID, 400), memory('longest', SESSION_ID, 600), memory('old', SESSION_ID, 600)];
    assert.strictEqual(decideSessionWrite(existing, SESSION_ID, 600).action, 'skip');
    assert.strictEqual(decideSessionWrite(existing, SESSION_ID, 600).target.content_hash, 'longest');
    assert.strictEqual(decideSessionWrite(existing, SESSION_ID, 601).action, 'update');
    assert.strictEqual(decideSessionWrite(existing, SESSION_ID, 601).target.content_hash, 'longest');

    // A stored summary without session_length is treated as length 0.
    const bare = [{ content_hash: 'bare', metadata: { session_id: SESSION_ID } }];
    assert.strictEqual(decideSessionWrite(bare, SESSION_ID, 1).action, 'update');
});

test('normalizeSessionId accepts UUIDs and rejects placeholders and unsafe values', () => {
    assert.strictEqual(normalizeSessionId(SESSION_ID.toUpperCase()), SESSION_ID);
    assert.strictEqual(normalizeSessionId(`  ${SESSION_ID}  `), SESSION_ID);
    assert.strictEqual(normalizeSessionId('unknown'), null);
    assert.strictEqual(normalizeSessionId(''), null);
    assert.strictEqual(normalizeSessionId(42), null);
    assert.strictEqual(normalizeSessionId('a,b'), null);
    assert.strictEqual(normalizeSessionId('x'.repeat(129)), null);
});

test('the lookup leaves part of the SessionEnd budget for the fallback store', async () => {
    const now = Date.now();
    assert.strictEqual(lookupTimeoutMs(null, now), 1000);
    assert.strictEqual(lookupTimeoutMs(now + 1500, now), 1000);
    assert.strictEqual(lookupTimeoutMs(now + 1200, now), 700);
    assert.ok(lookupTimeoutMs(now + 300, now) < 100);

    await store(500, SESSION_ID, Date.now() + 1200);
    const { timeoutMs } = server.calls[0].opts;
    assert.ok(timeoutMs > 0 && timeoutMs <= 700, `lookup timeout ${timeoutMs}`);

    // Too little time left: no lookup, store as before.
    await store(900, SESSION_ID, Date.now() + 300);
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'store']);

    // The update gets what is left of the budget minus the store reserve.
    await store(1200, SESSION_ID, Date.now() + 5000);
    const update = server.calls.find((call) => call.op === 'update');
    assert.ok(update.opts.timeoutMs > 3500 && update.opts.timeoutMs <= 4500, `update timeout ${update.opts.timeoutMs}`);
});

test('sessionEndDeadline honours CLAUDE_CODE_SESSIONEND_HOOKS_TIMEOUT_MS', () => {
    assert.strictEqual(sessionEndDeadline({}, 1000), 2500);
    assert.strictEqual(sessionEndDeadline({ CLAUDE_CODE_SESSIONEND_HOOKS_TIMEOUT_MS: '5000' }, 1000), 6000);
    assert.strictEqual(sessionEndDeadline({ CLAUDE_CODE_SESSIONEND_HOOKS_TIMEOUT_MS: 'soon' }, 1000), 2500);
    assert.strictEqual(sessionEndDeadline({ CLAUDE_CODE_SESSIONEND_HOOKS_TIMEOUT_MS: '0' }, 1000), 2500);
});

test('over an MCP connection the summary is stored as before, with its session id', async () => {
    server.protocol = 'mcp';
    await store(500);
    await store(500);

    assert.deepStrictEqual(ops(server), ['store', 'store']);
    assert.strictEqual(server.memories[0].metadata.session_id, SESSION_ID);
});

/** Local stand-in for POST /api/quality/memories/{hash}/evaluate. */
async function startQualityServer() {
    const hashes = [];
    const waiters = [];
    const httpServer = http.createServer((req, res) => {
        const match = req.url.match(/^\/api\/quality\/memories\/([^/]+)\/evaluate$/);
        if (match) hashes.push(match[1]);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ success: false }));
        req.resume();
        for (const waiter of waiters.splice(0)) waiter();
    });
    await new Promise((resolve) => httpServer.listen(0, '127.0.0.1', resolve));
    const waitFor = async (count) => {
        const deadline = Date.now() + 5000;
        while (hashes.length < count) {
            if (Date.now() > deadline) throw new Error(`expected ${count} quality evaluations, got ${hashes.length}`);
            await new Promise((resolve) => {
                waiters.push(resolve);
                setTimeout(resolve, 100);
            });
        }
    };
    return {
        endpoint: `http://127.0.0.1:${httpServer.address().port}`,
        hashes,
        waitFor,
        close: () => new Promise((resolve) => {
            httpServer.closeAllConnections();
            httpServer.close(resolve);
        }),
    };
}

test('onSessionEnd: second end is skipped without a quality evaluation, a grown one updates and is evaluated', async () => {
    const quality = await startQualityServer();
    const home = fs.mkdtempSync(path.join(os.tmpdir(), 'session-end-dedupe-home-'));
    const workdir = fs.mkdtempSync(path.join(os.tmpdir(), 'session-end-dedupe-proj-'));
    fs.mkdirSync(path.join(home, '.claude', 'hooks'), { recursive: true });
    fs.writeFileSync(path.join(home, '.claude', 'hooks', 'config.json'), JSON.stringify({
        memoryService: { http: { endpoint: quality.endpoint, apiKey: 'key' }, enableSessionConsolidation: true },
        sessionAnalysis: { minSessionLength: 100 },
    }));
    const saved = { HOME: process.env.HOME, USERPROFILE: process.env.USERPROFILE };
    process.env.HOME = home;
    process.env.USERPROFILE = home;

    const messages = [
        { role: 'user', content: 'How should the session end hook avoid storing the same summary twice?' },
        { role: 'assistant', content: 'We decided to look the summary up by its session tag before storing a new one.' },
    ];
    const end = (msgs) => onSessionEnd({
        workingDirectory: workdir,
        sessionId: SESSION_ID,
        deadline: Date.now() + 60000,
        conversation: { messages: msgs },
    });

    try {
        await end(messages);
        await quality.waitFor(1);
        await end(messages);
        await end([...messages, { role: 'user', content: 'Also cover the case where the lookup itself fails.' }]);
        await quality.waitFor(2);
    } finally {
        await quality.close();
        process.env.HOME = saved.HOME;
        if (saved.USERPROFILE === undefined) delete process.env.USERPROFILE;
        else process.env.USERPROFILE = saved.USERPROFILE;
        fs.rmSync(home, { recursive: true, force: true });
        fs.rmSync(workdir, { recursive: true, force: true });
    }

    // The first store is followed by a lookup that checks it was stored whole.
    assert.deepStrictEqual(ops(server), ['lookup', 'store', 'lookup', 'lookup', 'lookup', 'update']);
    assert.strictEqual(server.memories.length, 1);
    assert.strictEqual(server.memories[0].metadata.session_id, SESSION_ID);
    assert.deepStrictEqual(quality.hashes, ['hash-1', 'hash-2']);
});
