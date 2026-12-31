// Run with: node --test tests/web/test_dashboard_memory_edit.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function dashboard(fields, editingMemory, ...searches) {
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
            const results = await searches.shift();
            if (results instanceof Error) throw results;
            return { results };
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
    const form = searchForm('Projector');
    const room = { memory: { content: 'Room B' } };
    const { app, calls, events } = dashboard(form, null, [room], [
        room,
        { memory: { content: 'Projector' } },
    ]);
    app.currentView = 'search';
    await app.handleFilterChange();
    assert.equal(form.resultsCount.dataset.count, '1');
    calls.length = 0;

    await app.handleSaveMemory();

    assert.deepEqual(events.filter(e => e.message).map(e => e.kind), ['success']);
    assert.deepEqual(calls.map(c => c.path), ['/memories', '/search/by-tag']);
    assert.deepEqual([...calls[1].payload.tags], ['meeting']);
    assert.match(form.searchResultsList.innerHTML, /Projector/);
    assert.equal(form.resultsCount.dataset.count, '2');
});

test('editing a memory reuses the search query, type and tag filters', async () => {
    const original = { content: 'Room A', content_hash: 'original' };
    const form = searchForm();
    form.quickSearch.value = 'room';
    form.typeFilter = { value: 'note' };
    const { app, calls, events } = dashboard(form, original, [
        { memory: { ...original, tags: ['meeting'] } },
    ], [
        { memory: { content: 'Room B', tags: ['meeting'] } },
        { memory: { content: 'Room C', tags: ['other'] } },
    ]);
    app.currentView = 'search';
    await app.handleFilterChange();
    calls.length = 0;
    form.quickSearch.value = 'draft';
    form.tagFilter.value = 'other';

    await app.handleSaveMemory();

    assert.deepEqual(events.filter(e => e.message).map(e => e.kind), ['success']);
    assert.deepEqual(calls.map(c => c.path), ['/memories/original', '/search']);
    assert.equal(calls[1].payload.query, 'room');
    assert.equal(calls[1].payload.type, 'note');
    assert.equal(form.quickSearch.value, 'draft');
    assert.equal(form.tagFilter.value, 'other');
    assert.match(form.searchResultsList.innerHTML, /Room B/);
    assert.doesNotMatch(form.searchResultsList.innerHTML, /Room [AC]/);
});

test('a failed refresh reports a search error after a successful save', async () => {
    const { app, events } = dashboard(searchForm(), null, [], new Error('Search unavailable'));
    app.currentView = 'search';
    await app.handleFilterChange();

    await app.handleSaveMemory();

    assert.deepEqual(events.filter(e => e.message).map(e => e.message), [
        'Memory saved successfully', 'Filter search failed',
    ]);
});

function searchForm(content = 'Room B') {
    return {
        ...fields(content, 'meeting'),
        quickSearch: { value: '' },
        tagFilter: { value: 'meeting' },
        activeFilters: { style: {} },
        activeFiltersList: {},
        applyFiltersBtn: { classList: { add() {}, remove() {} } },
        resultsCount: { dataset: {} },
        searchResultsList: { querySelectorAll: () => [] },
    };
}

test('manual search keeps the applied tag and leaves the draft untouched', async () => {
    const form = searchForm();
    const original = { content: 'Room A', content_hash: 'original' };
    const { app, calls } = dashboard(form, original,
        [{ memory: original }], [{ memory: { content: 'Room B' } }]);
    app.currentView = 'search';
    app.liveSearchEnabled = false;
    await app.handleFilterChange();
    form.tagFilter.value = 'other';
    app.handleDebouncedFilterChange();

    await app.handleSaveMemory();

    assert.equal(calls.at(-1).path, '/search/by-tag');
    assert.deepEqual([...calls.at(-1).payload.tags], ['meeting']);
    assert.equal(form.tagFilter.value, 'other');
    assert.match(form.activeFiltersList.innerHTML, /data-filter-value="meeting"/);
    assert.match(form.searchResultsList.innerHTML, /Room B/);
});

test('saving after a header search does not apply draft filters', async () => {
    const form = searchForm();
    const invoice = { memory: { content: 'Invoice', tags: ['billing'] } };
    const { app, calls } = dashboard(form, null, [], [invoice], [invoice]);
    app.currentView = 'search';
    await app.handleFilterChange();
    await app.handleSearch('invoice');
    form.quickSearch.value = 'draft';

    await app.handleSaveMemory();

    assert.equal(calls.at(-1).payload.query, 'invoice');
    assert.match(form.searchResultsList.innerHTML, /Invoice/);
    assert.equal(form.activeFilters.style.display, 'none');
    assert.equal(form.tagFilter.value, 'meeting');
});

for (const outcome of ['results', 'error']) {
    test(`a newer header search supersedes late refresh ${outcome}`, async () => {
        const form = searchForm();
        let release;
        const pending = new Promise(resolve => { release = resolve; });
        const invoice = { memory: { content: 'Invoice' } };
        const { app, events } = dashboard(form, null, [], pending, [invoice]);
        app.currentView = 'search';
        await app.handleFilterChange();
        const save = app.handleSaveMemory();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(form.applyFiltersBtn.disabled, true);

        await app.handleSearch('invoice');
        const stillLoading = form.applyFiltersBtn.disabled;
        release(outcome === 'error' ? new Error('Too late') : []);
        await save;

        assert.equal(app.searchResults[0], invoice);
        assert.equal(stillLoading, false);
        assert.match(form.searchResultsList.innerHTML, /Invoice/);
        assert.equal(form.resultsCount.dataset.count, '1');
        assert.equal(events.some(e => e.kind === 'error'), false);
    });
}

test('a late header result cannot replace newer filters or become the next refresh', async () => {
    const form = searchForm();
    let release;
    const pending = new Promise(resolve => { release = resolve; });
    const meeting = { memory: { content: 'Meeting' } };
    const { app, calls } = dashboard(form, null, pending, [meeting], [meeting]);
    app.currentView = 'search';
    const search = app.handleSearch('invoice');
    await app.handleFilterChange();
    release([{ memory: { content: 'Invoice' } }]);
    await search;
    assert.equal(app.searchResults[0], meeting);

    await app.handleSaveMemory();
    assert.equal(calls.at(-1).path, '/search/by-tag');
});

test('Clear All cancels a pending header search and leaves nothing to replay', async () => {
    const form = searchForm();
    let release;
    const pending = new Promise(resolve => { release = resolve; });
    const { app, calls } = dashboard(form, null, [], pending);
    app.currentView = 'search';
    await app.handleFilterChange();
    form.quickSearch.value = 'invoice';
    const search = app.handleSearch('invoice');
    app.clearAllFilters();
    release([{ memory: { content: 'Invoice' } }]);
    await search;
    assert.equal(app.searchResults.length, 0);
    await app.handleSaveMemory();

    assert.equal(app.searchResults.length, 0);
    assert.equal(calls.at(-1).path, '/memories');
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
