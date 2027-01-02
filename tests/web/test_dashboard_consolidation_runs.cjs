// Run with: pytest tests/web/test_dashboard_consolidation_runs.py
// The pytest file runs real consolidations on sqlite-vec and passes what
// GET /api/consolidation/runs and GET /api/consolidation/status returned in
// CONSOLIDATION_RUNS_FIXTURE. The consolidation card (#2097) renders those
// payloads here.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const fixture = JSON.parse(fs.readFileSync(process.env.CONSOLIDATION_RUNS_FIXTURE, 'utf8'));
const catalog = lang => JSON.parse(fs.readFileSync(`src/mcp_memory_service/web/static/i18n/${lang}.json`, 'utf8'));

// Just enough DOM for the card: a tree of elements with text, attributes and ids.
// As in a browser, only an element in the document can take focus, and focus on
// a removed element falls back to the body.
class Element {
    constructor(doc, tag) {
        this.ownerDocument = doc;
        this.tagName = tag.toUpperCase();
        this.children = [];
        this.dataset = {};
        this.attributes = {};
        this.className = '';
        this.hidden = false;
        this.storedValue = '';
        this.ownText = '';
    }
    // Like a browser, a <select> only holds a value one of its options has.
    get value() { return this.storedValue; }
    set value(value) {
        const valid = this.tagName !== 'SELECT' || this.children.some(option => option.value === value);
        this.storedValue = valid ? value : (this.children[0]?.value ?? '');
    }
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
    append(...children) { children.forEach(child => this.appendChild(child)); }
    replaceChildren(...children) {
        this.children.forEach(child => { child.parentNode = null; });
        this.children = [];
        this.ownText = '';
        this.append(...children);
        if (this.tagName === 'SELECT') this.value = children[0]?.value ?? '';
    }
    get isConnected() { return this.inDocument || Boolean(this.parentNode?.isConnected); }
    get textContent() { return this.ownText + this.children.map(child => child.textContent).join(''); }
    set textContent(value) { this.ownText = String(value); this.children = []; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return this.attributes[name] ?? null; }
    focus() { if (this.isConnected) this.ownerDocument.focused = this; }
    *descendants() { for (const child of this.children) { yield child; yield* child.descendants(); } }
    hasClass(name) { return this.className.split(' ').includes(name); }
    closest(selector) {
        for (let el = this; el; el = el.parentNode) if (el.hasClass(selector.slice(1))) return el;
        return null;
    }
    querySelectorAll(selector) {
        const expanded = { 'button[aria-expanded="true"]': value => value === 'true', 'button[aria-expanded]': value => value !== null }[selector];
        assert.ok(expanded, `unsupported selector ${selector}`);
        return [...this.descendants()].filter(el => el.tagName === 'BUTTON' && expanded(el.getAttribute('aria-expanded')));
    }
    find(predicate) { return [...this.descendants()].filter(predicate); }
}

function dashboard({ apiCall } = {}) {
    const doc = {
        hidden: false,
        addEventListener() {},
        get activeElement() { return this.focused?.isConnected ? this.focused : this.body; },
    };
    doc.body = new Element(doc, 'body');
    doc.body.inDocument = true;
    const card = {};
    for (const id of ['consolidationRunsList', 'consolidationRunsSchedule', 'consolidationRunsNode', 'consolidationRunsHorizon']) {
        card[id] = new Element(doc, id.endsWith('List') ? 'div' : id.endsWith('Schedule') ? 'p' : 'select');
        doc.body.appendChild(card[id]);
    }
    for (const value of ['', 'incremental', 'daily', 'weekly', 'monthly', 'quarterly', 'yearly']) {
        const option = new Element(doc, 'option');
        option.value = value;
        card.consolidationRunsHorizon.appendChild(option);
    }
    doc.createElement = tag => new Element(doc, tag);
    doc.getElementById = id => card[id]
        || [...card.consolidationRunsList.descendants()].find(el => el.id === id)
        || null;
    const timers = [];
    const context = vm.createContext({
        console: { log() {}, warn() {}, error() {} },
        document: doc,
        window: { addEventListener() {} },
        localStorage: { getItem: () => null },
        URLSearchParams,
        setTimeout: fn => { timers.push(fn); return timers.length; },
        clearTimeout() {},
    });
    vm.runInContext(fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8') + '\nthis.Dashboard = MemoryDashboard;', context);
    const app = Object.create(context.Dashboard.prototype);
    app.translations = catalog('en');
    const requests = [];
    app.apiCall = async endpoint => {
        requests.push(endpoint);
        return apiCall(endpoint);
    };
    return { app, card, doc, requests, timers };
}

// Serve the fixture the way the real routes answered the same queries.
function server({ status = fixture.statusNone } = {}) {
    return endpoint => {
        if (endpoint === '/consolidation/status') return status;
        const params = new URL(endpoint, 'http://x').searchParams;
        const key = { '': 'runs', 'node-a': 'nodeA', 'node-a|daily': 'nodeADaily', 'node-a|yearly': 'noMatch' }[
            [params.get('node'), params.get('horizon')].filter(Boolean).join('|')];
        assert.equal(params.get('limit'), '20');
        assert.ok(key, `no fixture for ${endpoint}`);
        return fixture[key];
    };
}

const rows = list => list.find(el => el.tagName === 'TR' && el.parentNode?.tagName === 'TBODY' && !el.hasClass('consolidation-run-errors'));
const cells = row => row.children.map(cell => cell.textContent);

test('the card lists the runs of every node, newest first', async () => {
    const { app, card } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    const runRows = rows(card.consolidationRunsList);
    assert.equal(runRows.length, 4);
    assert.deepEqual(runRows.map(row => cells(row).slice(1, 4)), [
        ['node-b', 'hourly', 'Manual'],
        ['node-b', 'Daily', 'Scheduled'],
        ['node-a', 'Weekly', 'Manual'],
        ['node-a', 'Daily', 'Scheduled'],
    ]);
    const header = card.consolidationRunsList.find(el => el.tagName === 'TH').map(th => th.textContent);
    assert.deepEqual(header, ['Time', 'Node', 'Horizon', 'Trigger', 'Duration', 'Processed', 'Associations', 'Clusters', 'Compressed', 'Archived', 'Status']);
    const [, , , , duration, processed, , , , , status] = cells(runRows[1]);
    assert.match(duration, /^\d+s$/);
    assert.equal(processed, String(fixture.runs.runs[1].memories_processed));
    assert.equal(status, 'OK');
});

test('a failed run stands out and opens to show its error', async () => {
    const { app, card } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    const [failed] = rows(card.consolidationRunsList);
    assert.ok(failed.hasClass('consolidation-run-failed'));
    const [button] = failed.find(el => el.tagName === 'BUTTON');
    assert.equal(button.textContent, 'Failed · 1 error');
    const details = card.consolidationRunsList.find(el => el.hasClass('consolidation-run-errors'));
    assert.equal(details.length, 1);
    assert.equal(details[0].hidden, true);
    assert.equal(button.getAttribute('aria-expanded'), 'false');

    app.handleConsolidationRunsClick({ target: button });
    assert.equal(details[0].hidden, false);
    assert.equal(button.getAttribute('aria-expanded'), 'true');
    assert.equal(details[0].textContent, 'Unknown time horizon: hourly');
    assert.equal(details[0].children[0].colSpan, 11);

    app.handleConsolidationRunsClick({ target: button });
    assert.equal(details[0].hidden, true);
});

test('an open error row stays open, and keeps focus, across a live refresh', async () => {
    const { app, card, doc } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    const [before] = card.consolidationRunsList.find(el => el.tagName === 'BUTTON');
    app.handleConsolidationRunsClick({ target: before });
    before.focus();
    await app.loadConsolidationRuns();
    const [after] = card.consolidationRunsList.find(el => el.tagName === 'BUTTON');
    assert.ok(after !== before, 'the card was rebuilt');
    assert.equal(after.getAttribute('aria-expanded'), 'true');
    assert.equal(doc.getElementById(after.getAttribute('aria-controls')).hidden, false);
    // Identity only: a diff of two DOM trees is too large to print.
    assert.ok(doc.activeElement === after, `focus is on ${doc.activeElement.tagName}, not the rebuilt button`);
});

test('nothing scheduled on this node says so instead of showing an empty table', async () => {
    const empty = { runs: [] };
    const { app, card } = dashboard({ apiCall: endpoint => endpoint === '/consolidation/status' ? fixture.statusNone : empty });
    await app.loadConsolidationRuns();
    // MCP_SCHEDULE_* alone does nothing: web/app.py builds no scheduler without MCP_CONSOLIDATION_ENABLED.
    assert.match(card.consolidationRunsSchedule.textContent, /^Consolidation is not scheduled on this node\. Set MCP_CONSOLIDATION_ENABLED=true and MCP_SCHEDULE_DAILY/);
    assert.equal(card.consolidationRunsList.textContent, 'No consolidation runs recorded yet.');
    assert.equal(card.consolidationRunsList.find(el => el.tagName === 'TABLE').length, 0);
});

test('a scheduled node shows its next run', async () => {
    const { app, card } = dashboard({ apiCall: server({ status: fixture.statusDaily }) });
    await app.loadConsolidationRuns();
    const next = new Date(fixture.statusDaily.next_daily).toLocaleString();
    assert.equal(card.consolidationRunsSchedule.textContent, `Next run on this node: Daily, ${next}`);
});

test('the filters ask the server for one node and horizon, and keep the node list', async () => {
    const { app, card, requests } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    const options = () => card.consolidationRunsNode.children.map(option => [option.value, option.textContent]);
    assert.deepEqual(options(), [['', 'All nodes'], ['node-a', 'node-a'], ['node-b', 'node-b']]);

    card.consolidationRunsNode.value = 'node-a';
    card.consolidationRunsHorizon.value = 'daily';
    await app.loadConsolidationRuns();
    assert.equal(requests.filter(r => r.startsWith('/consolidation/runs')).at(-1), '/consolidation/runs?limit=20&node=node-a&horizon=daily');
    assert.deepEqual(rows(card.consolidationRunsList).map(row => cells(row).slice(1, 3)), [['node-a', 'Daily']]);
    assert.deepEqual(options(), [['', 'All nodes'], ['node-a', 'node-a'], ['node-b', 'node-b']], 'node-b stays selectable');
    assert.equal(card.consolidationRunsNode.value, 'node-a');
});

test('a filter with no runs says no runs match', async () => {
    const { app, card } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    card.consolidationRunsNode.value = 'node-a';
    card.consolidationRunsHorizon.value = 'yearly';
    await app.loadConsolidationRuns();
    assert.equal(card.consolidationRunsList.textContent, 'No runs match these filters.');
});

test('a failed load says so in the card', async () => {
    const { app, card } = dashboard({ apiCall: () => { throw new Error('503'); } });
    await app.loadConsolidationRuns();
    assert.equal(card.consolidationRunsList.textContent, 'Could not load the consolidation runs.');
    assert.equal(card.consolidationRunsSchedule.textContent, '');
});

test('a slower older load does not overwrite the newer one', async () => {
    let release;
    const slow = new Promise(resolve => { release = resolve; });
    const serve = server();
    let calls = 0;
    const { app, card } = dashboard({
        apiCall: async endpoint => {
            if (endpoint.startsWith('/consolidation/runs') && calls++ === 0) {
                await slow;
                return { runs: [] };
            }
            return serve(endpoint);
        },
    });
    app._renderConsolidationNodeOptions(fixture.runs.nodes);
    const first = app.loadConsolidationRuns();
    card.consolidationRunsNode.value = 'node-a';
    await app.loadConsolidationRuns();
    release();
    await first;
    assert.equal(rows(card.consolidationRunsList).length, fixture.nodeA.runs.length);
});

test('consolidation_completed and sync_delta_completed reload the card', async () => {
    for (const handler of ['handleConsolidationCompleted', 'handleSyncDeltaCompleted']) {
        const serve = server();
        const { app, requests, timers } = dashboard({
            apiCall: endpoint => endpoint.startsWith('/consolidation/') ? serve(endpoint) : {},
        });
        app.currentView = 'dashboard';
        app.checkSyncStatus = async () => {};
        app[handler]({ time_horizon: 'daily', success: true, peer_id: 'hub-a' });
        assert.equal(timers.length, 1);
        await timers[0]();
        assert.ok(requests.includes('/consolidation/runs?limit=20'), `${handler} must reload the runs`);
    }
});

test('the node filter offers every node the server reports, not only those in the table', async () => {
    // fixture.newestOnly is the route's answer for limit=1: one run of node-b, and
    // `nodes` listing node-a too.
    const { app, card } = dashboard({ apiCall: endpoint => endpoint === '/consolidation/status' ? fixture.statusNone : fixture.newestOnly });
    await app.loadConsolidationRuns();
    assert.equal(rows(card.consolidationRunsList).length, 1);
    assert.deepEqual(card.consolidationRunsNode.children.map(option => option.value), ['', 'node-a', 'node-b']);
});

test('a live refresh with the same nodes leaves an open node dropdown alone', async () => {
    const { app, card } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    const before = [...card.consolidationRunsNode.children];
    await app.loadConsolidationRuns();
    assert.equal(card.consolidationRunsNode.children.length, before.length);
    assert.ok(card.consolidationRunsNode.children.every((option, i) => option === before[i]));
});

test('a selected node stays selected after its last run is gone', async () => {
    const { app, card } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    card.consolidationRunsNode.value = 'node-a';
    app.apiCall = async endpoint => endpoint === '/consolidation/status' ? fixture.statusNone : { runs: [], nodes: ['node-b', 'node-c'] };
    await app.loadConsolidationRuns();
    assert.deepEqual(card.consolidationRunsNode.children.map(option => option.value), ['', 'node-a', 'node-b', 'node-c']);
    assert.equal(card.consolidationRunsNode.value, 'node-a', 'the filter still names the runs the table shows');
});

test('runs still list when the schedule cannot be read', async () => {
    const serve = server();
    const { app, card } = dashboard({
        apiCall: endpoint => { if (endpoint === '/consolidation/status') throw new Error('503'); return serve(endpoint); },
    });
    await app.loadConsolidationRuns();
    assert.equal(rows(card.consolidationRunsList).length, 4);
    assert.equal(card.consolidationRunsSchedule.textContent, '');
});

test('the next run is the earliest across horizons', () => {
    const { app } = dashboard({ apiCall: server() });
    const next = app._nextConsolidationRun({
        next_daily: '2027-01-03T02:00:00+00:00',
        next_weekly: '2027-01-02T03:00:00+02:00',
        next_yearly: '2027-01-02T01:30:00+00:00',
    });
    assert.equal(next.horizon, 'weekly');
});

test('a render error does not reject the dashboard load', async () => {
    const { app } = dashboard({ apiCall: server() });
    app.renderConsolidationRuns = () => { throw new Error('render'); };
    await app.loadConsolidationRuns();
});

test('a language switch renders the card in the new language', async () => {
    const { app, card } = dashboard({ apiCall: server() });
    await app.loadConsolidationRuns();
    app.translations = catalog('de');
    app.currentView = 'dashboard';
    app.updateActiveFilters = () => {};
    app.renderRecentMemories = () => {};
    await app.rerenderActiveView();
    const header = card.consolidationRunsList.find(el => el.tagName === 'TH').map(th => th.textContent);
    assert.equal(header[0], 'Zeit');
    assert.equal(cells(rows(card.consolidationRunsList)[1])[3], 'Geplant');
    assert.match(card.consolidationRunsSchedule.textContent, /^Auf diesem Knoten ist keine Konsolidierung geplant/);
    // "All nodes" keeps its key, so applyTranslations() translates it without a rebuild.
    assert.equal(card.consolidationRunsNode.children[0].dataset.i18n, 'consolidation.runs.allNodes');
});
