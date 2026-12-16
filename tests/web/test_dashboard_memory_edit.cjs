// Run with: node --test tests/web/test_dashboard_memory_edit.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function dashboard(fields, editingMemory, searchResults = []) {
    const keydowns = [];
    const context = vm.createContext({
        console: { log() {}, error() {} },
        document: {
            getElementById: id => fields[id] || null,
            querySelector: () => null,
            querySelectorAll: () => [],
            addEventListener(type, fn) {
                if (type === 'keydown') keydowns.push(fn);
            },
        },
        navigator: { userAgent: 'node-test' },
        window: { addEventListener() {} },
    });
    vm.runInContext(
        fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8') + '\nthis.Dashboard = MemoryDashboard;',
        context,
    );
    const app = Object.create(context.Dashboard.prototype);
    const calls = [];
    const events = [];
    app.editingMemory = editingMemory;
    app.currentView = '';
    app.apiCall = async (path, method, payload) => {
        calls.push({ path, method, payload });
        if (path.startsWith('/search')) {
            if (searchResults instanceof Error) throw searchResults;
            return { results: searchResults };
        }
        return { success: true, content_hash: 'updated-hash' };
    };
    app.t = (_key, fallback, vars) => fallback.replace('{reason}', vars?.reason ?? '');
    app.showToast = (message, kind) => events.push({ message, kind });
    app.closeModal = () => events.push({ kind: 'close' });
    app.resetAddMemoryModal = () => events.push({ kind: 'reset' });
    return { app, calls, events, keydowns };
}

function fields(content, tags = 'memory, test', type = 'note') {
    return {
        memoryContent: { value: content },
        memoryTags: { value: tags },
        memoryType: { value: type },
    };
}

test('content edits use a versioned PUT for the original memory', async () => {
    const original = {
        content: 'A copper kite hangs beside the workshop window.',
        content_hash: 'original-hash',
    };
    const { app, calls } = dashboard(fields(original.content + '!'), original);

    await app.handleSaveMemory();

    assert.equal(calls.length, 1);
    assert.equal(calls[0].method, 'PUT');
    assert.equal(calls[0].path, '/memories/original-hash');
    assert.equal(calls[0].payload.content, original.content + '!');
    assert.equal(calls[0].payload.metadata.updated_via, 'dashboard_edit');
});

test('tag-only edits ignore outer whitespace and do not create a new version', async () => {
    const original = {
        content: 'A copper kite hangs beside the workshop window.\n',
        content_hash: 'original-hash',
    };
    const { app, calls } = dashboard(fields(original.content, 'memory, edited'), original);

    await app.handleSaveMemory();

    assert.equal(calls.length, 1);
    assert.equal(calls[0].method, 'PUT');
    assert.equal(calls[0].path, '/memories/original-hash');
    assert.equal('content' in calls[0].payload, false);
    assert.equal(JSON.stringify(calls[0].payload.tags), JSON.stringify(['memory', 'edited']));
});

test('a rejected update keeps the editor open and shows the error', async () => {
    const original = { content: 'Original memory', content_hash: 'original-hash' };
    const { app, events } = dashboard(fields('Edited memory'), original);
    app.apiCall = async () => ({ success: false, message: 'Memory already exists' });

    await app.handleSaveMemory();

    assert.equal(app.editingMemory, original);
    assert.equal(events.some(event => event.kind === 'close' || event.kind === 'reset'), false);
    assert(events.some(event => event.kind === 'error' && event.message.includes('Memory already exists')));
});

test('new memories still use the create endpoint', async () => {
    const { app, calls } = dashboard(fields('A new memory'), null);

    await app.handleSaveMemory();

    assert.equal(calls.length, 1);
    assert.equal(calls[0].method, 'POST');
    assert.equal(calls[0].path, '/memories');
});

test('creating a memory refreshes a tag-only search and its count', async () => {
    const form = {
        ...fields('Projector', 'meeting'),
        quickSearch: { value: '' },
        tagFilter: { value: 'meeting' },
        searchResultsList: { querySelectorAll: () => [] },
        resultsCount: { dataset: { count: '1' } },
    };
    const { app, calls, events } = dashboard(form, null, [
        { memory: { content: 'Room B' } },
        { memory: { content: 'Projector' } },
    ]);
    app.currentView = 'search';

    await app.handleSaveMemory();

    assert.deepEqual(events.filter(e => e.message).map(e => e.kind), ['success']);
    assert.deepEqual(calls.map(c => c.path), ['/memories', '/search/by-tag']);
    assert.deepEqual([...calls[1].payload.tags], ['meeting']);
    assert.match(form.searchResultsList.innerHTML, /Projector/);
    assert.equal(form.resultsCount.dataset.count, '2');
});

test('editing a memory reuses the search query, type and tag filters', async () => {
    const original = { content: 'Room A', content_hash: 'original' };
    const form = {
        ...fields('Room B', 'meeting'),
        quickSearch: { value: 'room' },
        tagFilter: { value: 'meeting' },
        typeFilter: { value: 'note' },
        searchResultsList: { innerHTML: 'Room A', querySelectorAll: () => [] },
    };
    const { app, calls, events } = dashboard(form, original, [
        { memory: { content: 'Room B', tags: ['meeting'] } },
        { memory: { content: 'Room C', tags: ['other'] } },
    ]);
    app.currentView = 'search';

    await app.handleSaveMemory();

    assert.deepEqual(events.filter(e => e.message).map(e => e.kind), ['success']);
    assert.deepEqual(calls.map(c => c.path), ['/memories/original', '/search']);
    assert.equal(calls[1].payload.query, 'room');
    assert.equal(calls[1].payload.type, 'note');
    assert.match(form.searchResultsList.innerHTML, /Room B/);
    assert.doesNotMatch(form.searchResultsList.innerHTML, /Room [AC]/);
});

test('a failed refresh reports a search error after a successful save', async () => {
    const form = { ...fields('Room B'), tagFilter: { value: 'meeting' } };
    const { app, events } = dashboard(form, null, new Error('Search unavailable'));
    app.currentView = 'search';

    await app.handleSaveMemory();

    assert.deepEqual(events.filter(e => e.message).map(e => e.message), [
        'Memory saved successfully', 'Filter search failed',
    ]);
});

test('Ctrl+K and Cmd+K focus quick search, plain K does not', () => {
    let focused = 0;
    const quickSearch = { addEventListener() {}, focus() { focused++; } };
    const { app, keydowns } = dashboard({ quickSearch });
    app.setupEventListeners();

    for (const modifiers of [{ ctrlKey: true }, { metaKey: true }, {}]) {
        focused = 0;
        let prevented = false;
        const event = { key: 'k', ...modifiers, preventDefault() { prevented = true; } };
        for (const handler of keydowns) handler(event);
        const shortcut = Boolean(modifiers.ctrlKey || modifiers.metaKey);
        assert.equal(prevented, shortcut);
        assert.equal(focused, shortcut ? 1 : 0);
    }
});
