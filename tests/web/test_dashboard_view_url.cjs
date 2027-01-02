// Run with: node --test tests/web/test_dashboard_view_url.cjs
//
// Regression test for #2166: switching sections left the address unchanged, so
// a refresh always reopened Dashboard and a section could not be linked to.
// The active section now lives in the URL hash (#search, #browse, ...); the
// dashboard is the default and has no hash.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const VIEWS = ['dashboard', 'search', 'ask', 'browse', 'documents', 'manage', 'analytics', 'qualityAnalytics', 'apiDocs'];

function element() {
    const classes = new Set();
    return {
        classList: {
            add: name => classes.add(name),
            remove: name => classes.delete(name),
            contains: name => classes.has(name),
        },
    };
}

function dashboard(href = 'http://localhost:8000/') {
    const navItems = Object.fromEntries(VIEWS.map(v => [v, element()]));
    const views = Object.fromEntries(VIEWS.map(v => [`${v}View`, element()]));
    // Elements showMemoryDetails touches; only the modal needs real state.
    const modalParts = {
        memoryModal: element(),
        modalTitle: {},
        modalContent: {},
        editMemoryBtn: {},
        deleteMemoryBtn: {},
        shareMemoryBtn: {},
    };
    const listeners = {};
    const location = new URL(href);
    const pushed = [];

    const history = {
        state: null,
        pushState(state, _title, url) {
            pushed.push(url);
            this.state = state;
            location.href = new URL(url, location.href).href;
        },
        replaceState(state, _title, url) {
            this.state = state;
            location.href = new URL(url, location.href).href;
        },
    };

    const context = vm.createContext({
        console: { log() {}, error() {}, warn() {} },
        document: {
            addEventListener() {},
            getElementById: id => views[id] || modalParts[id] || null,
            querySelector(selector) {
                const match = /^(?:\.nav-item)?\[data-view="([^"]*)"\]$/.exec(selector);
                if (!match) throw new Error(`unexpected selector: ${selector}`);
                return navItems[match[1]] || null;
            },
            querySelectorAll(selector) {
                if (selector === '.nav-item') return Object.values(navItems);
                if (selector === '.view-container') return Object.values(views);
                return [];
            },
        },
        window: {
            location,
            addEventListener(type, fn) { listeners[type] = fn; },
        },
        history,
        localStorage: { getItem: () => null, setItem() {} },
        URL,
        URLSearchParams,
    });
    vm.runInContext(
        fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8') + '\nthis.Dashboard = MemoryDashboard;',
        context
    );

    const app = Object.create(context.Dashboard.prototype);
    app.currentView = 'dashboard';
    app.authState = { initComplete: true };
    app.loaded = [];
    app.loadViewData = view => { app.loaded.push(view); };
    app.switchManageTab = () => {};

    // Navigate the way the browser does for Back/Forward: change the URL, then fire popstate.
    const popTo = url => {
        location.href = new URL(url, location.href).href;
        listeners.popstate();
    };
    app.setupMemoryDeepLinks();

    return { app, location, pushed, views, popTo };
}

test('switching sections records the section in the URL hash', () => {
    const { app, location, pushed } = dashboard();

    app.switchView('search');
    assert.equal(location.hash, '#search');
    app.switchView('qualityAnalytics');
    assert.equal(location.hash, '#qualityAnalytics');
    app.switchView('dashboard');
    assert.equal(location.hash, '');
    assert.equal(pushed.length, 3);

    // Selecting the section that is already in the address adds no history entry
    app.switchView('dashboard');
    assert.equal(pushed.length, 3);
});

test('switching sections keeps the path and query string', () => {
    const { app, location } = dashboard('http://localhost:8000/dashboard/?store=work');

    app.switchView('browse');
    assert.equal(location.href, 'http://localhost:8000/dashboard/?store=work#browse');
});

test('a refreshed or pasted URL reopens its section without a new history entry', () => {
    for (const view of VIEWS.filter(v => v !== 'dashboard')) {
        const { app, pushed, views } = dashboard(`http://localhost:8000/#${view}`);

        app.restoreViewFromUrl();
        assert.equal(app.currentView, view);
        assert.ok(views[`${view}View`].classList.contains('active'));
        assert.deepEqual(app.loaded, [view]);
        assert.equal(pushed.length, 0);
    }
});

test('a hash that does not name a section is ignored', () => {
    for (const hash of ['#', '#unknown', '#memoryModal', '#search"]', '#search%22%5D', '#search/x']) {
        const { app, pushed } = dashboard(`http://localhost:8000/${hash}`);

        app.restoreViewFromUrl();
        assert.equal(app.currentView, 'dashboard', hash);
        assert.deepEqual(app.loaded, [], hash);
        assert.equal(pushed.length, 0, hash);
    }
});

test('Back and Forward switch to the section in the address', () => {
    const { app, pushed, popTo } = dashboard();

    app.switchView('search');
    app.switchView('browse');
    const count = pushed.length;

    popTo('http://localhost:8000/#search');
    assert.equal(app.currentView, 'search');
    popTo('http://localhost:8000/');
    assert.equal(app.currentView, 'dashboard');
    popTo('http://localhost:8000/#browse');
    assert.equal(app.currentView, 'browse');
    // Restoring from history must not push new entries
    assert.equal(pushed.length, count);
});

test('an opened memory keeps the section hash; a shared link drops it', () => {
    const { app, location } = dashboard('http://localhost:8000/#search');
    app.restoreViewFromUrl();

    app.setTranslatedText = () => {};
    app.renderMemoryDetails = () => '';
    app.openModal = () => {};

    app.showMemoryDetails({ content_hash: 'abc123' });
    assert.equal(location.href, 'http://localhost:8000/?memory=abc123#search');
    assert.equal(app.getMemoryUrl('abc123'), 'http://localhost:8000/?memory=abc123');
});
