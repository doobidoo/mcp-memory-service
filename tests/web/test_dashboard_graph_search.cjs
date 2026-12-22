// Run with: node --test tests/web/test_dashboard_graph_search.cjs
// Jump-to-node search for the knowledge graph (#1855): ranking, keyboard,
// Escape ordering against focus mode, text-only rendering and the camera move
// in 3D, 2D force and rings.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const SOURCE = fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8');
const EN = JSON.parse(fs.readFileSync('src/mcp_memory_service/web/static/i18n/en.json', 'utf8'));
const DE = JSON.parse(fs.readFileSync('src/mcp_memory_service/web/static/i18n/de.json', 'utf8'));
// Values built inside the vm sandbox come from another realm; compare them as plain data.
const plain = value => JSON.parse(JSON.stringify(value));

// A small DOM: enough element behavior for the search code, with event
// bubbling to document and a capture phase so stopPropagation() is observable.
class FakeElement {
    constructor(doc, tag, id) {
        this.ownerDocument = doc;
        this.tagName = String(tag).toUpperCase();
        this.id = id || '';
        this.children = [];
        this.parentNode = null;
        this.attributes = {};
        this.dataset = {};
        this.style = {};
        this.listeners = {};
        this.hidden = false;
        this.value = '';
        this.title = '';
        this.className = '';
        this._text = '';
        const el = this;
        this.classList = {
            toggle(name, on) {
                const set = new Set(el.className.split(/\s+/).filter(Boolean));
                if (on === undefined ? !set.has(name) : on) set.add(name); else set.delete(name);
                el.className = [...set].join(' ');
            },
            add(name) { this.toggle(name, true); },
            remove(name) { this.toggle(name, false); },
            contains(name) { return el.className.split(/\s+/).includes(name); },
        };
    }
    set innerHTML(_value) { throw new Error(`innerHTML written on #${this.id || this.tagName}`); }
    get innerHTML() { return ''; }
    get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
    set textContent(value) { this.children = []; this._text = String(value); }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
    removeAttribute(name) { delete this.attributes[name]; }
    hasAttribute(name) { return name in this.attributes; }
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
    append(...children) { children.forEach(c => this.appendChild(c)); }
    replaceChildren(...children) { this.children = []; this._text = ''; this.append(...children); }
    contains(node) {
        for (let n = node; n; n = n.parentNode) if (n === this) return true;
        return false;
    }
    matches(selector) {
        if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
        if (selector === '[data-graph-search-index]') return this.dataset.graphSearchIndex !== undefined;
        if (selector.includes('input')) return this.tagName === 'INPUT';
        return false;
    }
    closest(selector) {
        for (let n = this; n && n.matches; n = n.parentNode) if (n.matches(selector)) return n;
        return null;
    }
    addEventListener(type, fn, options) {
        const capture = options === true || Boolean(options && options.capture);
        (this.listeners[type] ||= []).push({ fn, capture });
    }
    removeEventListener() {}
    focus() { this.ownerDocument.activeElement = this; }
    blur() { if (this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = null; this.blurred = true; }
    scrollIntoView() {}
    querySelector() { return null; }
    querySelectorAll() { return []; }
    getBoundingClientRect() { return { width: 800, height: 600, top: 0, left: 0 }; }
}

function fakeDocument() {
    const doc = {
        listeners: {},
        byId: new Map(),
        activeElement: null,
        body: null,
        createElement(tag) { return new FakeElement(doc, tag); },
        getElementById(id) { return doc.byId.get(id) || null; },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        addEventListener(type, fn, options) {
            const capture = options === true || Boolean(options && options.capture);
            (doc.listeners[type] ||= []).push({ fn, capture });
        },
        removeEventListener() {},
        register(el) { doc.byId.set(el.id, el); return el; },
    };
    doc.body = new FakeElement(doc, 'body');
    return doc;
}

function event(key, extra = {}) {
    return {
        key,
        stopped: false,
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this.stopped = true; },
        stopImmediatePropagation() { this.stopped = true; },
        ...extra,
    };
}

// Capture on document, then the target and its ancestors, then document bubble.
function dispatch(doc, target, type, evt) {
    evt.target = target;
    (doc.listeners[type] || []).filter(l => l.capture).forEach(l => l.fn(evt));
    for (let n = target; n && !evt.stopped; n = n.parentNode) {
        (n.listeners[type] || []).forEach(l => l.fn(evt));
    }
    if (!evt.stopped) (doc.listeners[type] || []).filter(l => !l.capture).forEach(l => l.fn(evt));
    return evt;
}

function fakeD3() {
    class Transform {
        constructor(k, x, y) { this.k = k; this.x = x; this.y = y; }
        translate(x, y) { return new Transform(this.k, this.x + this.k * x, this.y + this.k * y); }
        scale(k) { return new Transform(this.k * k, this.x, this.y); }
    }
    return {
        zoomIdentity: new Transform(1, 0, 0),
        zoomTransform: node => node.__transform || new Transform(1, 0, 0),
    };
}

function fakeSvg(initialScale = 1) {
    const node = { __transform: { k: initialScale, x: 0, y: 0 } };
    const calls = [];
    return {
        calls,
        node: () => node,
        transition() {
            const t = {
                ms: null,
                duration(ms) { this.ms = ms; return this; },
                call(fn, transform) { calls.push({ fn, transform, ms: this.ms }); return this; },
            };
            return t;
        },
    };
}

// Load the real MemoryDashboard class into a sandbox with the fake DOM and
// mount both search fields the way index.html does.
function dashboard({ translations = EN } = {}) {
    const doc = fakeDocument();
    const fields = {};
    for (const [prefix, slot] of [['graph', 'main'], ['graphFullscreen', 'fs']]) {
        const box = new FakeElement(doc, 'div');
        box.className = 'graph-search';
        box.dataset.graphSearch = slot;
        const input = doc.register(new FakeElement(doc, 'input', `${prefix}SearchInput`));
        const list = doc.register(new FakeElement(doc, 'ul', `${prefix}SearchResults`));
        list.hidden = true;
        box.append(input, list);
        doc.body.appendChild(box);
        fields[slot] = { box, input, list };
    }
    const context = vm.createContext({
        console,
        document: doc,
        navigator: { userAgent: 'node-test' },
        window: { addEventListener() {} },
        d3: fakeD3(),
        requestAnimationFrame() {},
        setTimeout,
        clearTimeout,
    });
    vm.runInContext(
        SOURCE + '\nthis.Dashboard = MemoryDashboard;'
            + '\nthis.SEARCH = { GRAPH_SEARCH_LIMIT, GRAPH_SEARCH_CAMERA_DISTANCE, GRAPH_SEARCH_TRANSITION_MS };',
        context,
    );
    const app = Object.create(context.Dashboard.prototype);
    app.translations = translations;
    app.fallbackTranslations = EN;
    app.currentGraphData = { nodes: [], edges: [] }; // a graph is loaded; the slots below draw it
    app._graphFocusNeighbors = new Set();
    app.hiddenGraphEdgeTypes = new Set();
    app.graphTypeColors = { decision: '#E24A4A', note: '#16A085', untyped: '#9B59B6' };
    app.focusCalls = [];
    app.setGraphFocus = (node, isFullscreen) => {
        app.focusCalls.push({ id: node.id, isFullscreen, node });
        app._graphFocusedNode = node;
    };
    app.clearCalls = 0;
    app.clearGraphFocus = () => { app.clearCalls += 1; app._graphFocusedNode = null; };
    app._updateRotateButton = () => { app.rotateButtonSynced = true; };
    app._initGraphSearch();
    return { app, context, doc, fields };
}

function fake3D(nodes) {
    const calls = [];
    return {
        calls,
        graphData: () => ({ nodes, links: [] }),
        cameraPosition: (...args) => { calls.push(args); return args.length ? undefined : { x: 0, y: 0, z: 420 }; },
    };
}

function nodes() {
    return [
        { id: 'a', type: 'note', connections: 2, content: 'Deploy notes for the staging cluster', tags: ['ops'] },
        { id: 'b', type: 'note', connections: 9, content: 'Kubernetes upgrade checklist', tags: ['kubernetes', 'ops'] },
        { id: 'c', type: 'decision', connections: 1, content: 'We chose Postgres over MySQL', tags: ['database', 'kube'] },
        { id: 'd', type: 'note', connections: 5, content: 'Notes mention kube in the middle', tags: [] },
        { id: 'e', type: 'note', connections: 7, content: 'kube-proxy restarts', tags: ['networking'] },
        { id: 'f', type: 'note', connections: 3, content: 'Unrelated memory', tags: ['misc'] },
    ];
}

function type(doc, input, text) {
    input.focus();
    input.value = text;
    dispatch(doc, input, 'input', event(undefined));
}

function hitIds(list) {
    return list.children.filter(c => c.dataset.graphSearchIndex !== undefined)
        .map(c => c.children[1].textContent);
}

test('exact tag match ranks above prefix matches, which rank above substrings', () => {
    const { app } = dashboard();
    const hits = app._searchGraphNodes(nodes(), 'KUBE');
    // c: exact tag "kube"; e: label starts with "kube" (7 conns); b: tag "kubernetes"
    // starts with it (9 conns); d: substring only.
    assert.deepEqual(plain(hits.map(h => [h.node.id, h.rank])), [['c', 3], ['b', 2], ['e', 2], ['d', 1]]);
    assert.deepEqual(plain(hits.map(h => h.tag)), ['kube', 'kubernetes', null, null]);
});

test('matching is case-insensitive over content and tags and keeps the top eight', () => {
    const { app, context } = dashboard();
    const many = Array.from({ length: 30 }, (_, i) => ({
        id: `n${i}`, type: 'note', connections: i, content: `Memory ${i}`, tags: i % 2 ? ['Alpha'] : [],
    }));
    assert.equal(context.SEARCH.GRAPH_SEARCH_LIMIT, 8);
    const hits = app._searchGraphNodes(many, 'alpha');
    assert.equal(hits.length, 8);
    assert.ok(hits.every(h => h.tag === 'Alpha' && h.rank === 3));
    // Ties go to the better connected node.
    assert.deepEqual(plain(hits.map(h => h.node.id)), ['n29', 'n27', 'n25', 'n23', 'n21', 'n19', 'n17', 'n15']);
    assert.equal(app._searchGraphNodes(many, 'memory 1').length, 8);
    assert.equal(app._searchGraphNodes(many, '   ').length, 0);
    // A comma-separated tag string is understood too.
    assert.equal(app._searchGraphNodes([{ id: 'x', content: 'y', tags: 'one, two' }], 'two')[0].tag, 'two');
});

test('only the nodes the slot draws are searched; the type filter is read, not changed', () => {
    const { app, doc, fields } = dashboard();
    app.hiddenGraphTypes = new Set(['decision']);
    const drawn = nodes().filter(n => n.type !== 'decision');
    app.graph3d_main = fake3D(drawn);
    type(doc, fields.main.input, 'kube');
    // The hidden decision "c" (exact tag "kube") is not offered.
    assert.deepEqual(hitIds(fields.main.list), ['Kubernetes upgrade checklist', 'kube-proxy restarts',
        'Notes mention kube in the middle']);
    assert.deepEqual([...app.hiddenGraphTypes], ['decision']);
    // The fullscreen field searches the fullscreen slot, which draws nothing yet.
    type(doc, fields.fs.input, 'kube');
    assert.equal(hitIds(fields.fs.list).length, 0);
});

test('the dropdown shows the type color, the preview and the matching tag', () => {
    const { app, doc, fields } = dashboard();
    app.graph3d_main = fake3D(nodes());
    type(doc, fields.main.input, 'kube');
    const { input, list } = fields.main;
    assert.equal(list.hidden, false);
    assert.equal(input.getAttribute('aria-expanded'), 'true');
    const [first, second] = list.children;
    assert.equal(first.getAttribute('role'), 'option');
    assert.equal(first.children[0].className, 'graph-search-dot');
    assert.equal(first.children[0].style.background, '#E24A4A');
    assert.equal(first.children[1].textContent, 'We chose Postgres over MySQL');
    assert.equal(first.children[2].className, 'graph-search-tag');
    assert.equal(first.children[2].textContent, 'kube');
    assert.equal(second.children[2].textContent, 'kubernetes');
    // The first hit is highlighted so Enter works right away.
    assert.ok(first.classList.contains('active'));
    assert.equal(input.getAttribute('aria-activedescendant'), first.id);
});

test('stored markup in content and tags is rendered as text, never as HTML', () => {
    const { app, doc, fields } = dashboard();
    const payload = '<img src=x onerror="window.pwned=1">';
    app.graph3d_main = fake3D([{ id: 'x', type: 'note', connections: 1, content: `${payload} body`, tags: [payload] }]);
    // FakeElement throws if innerHTML is written anywhere.
    type(doc, fields.main.input, '<img');
    const item = fields.main.list.children[0];
    assert.equal(item.children[1].textContent, `${payload} body`);
    assert.equal(item.children[2].textContent, payload);
    assert.ok(item.children.every(child => child.children.length === 0));
    assert.equal(item.attributes.onerror, undefined);
});

test('no hits shows the localized "no matches" row with its i18n key', () => {
    const { app, doc, fields } = dashboard({ translations: DE });
    app.graph3d_main = fake3D(nodes());
    type(doc, fields.main.input, 'zzzz');
    const rows = fields.main.list.children;
    assert.equal(rows.length, 1);
    assert.equal(rows[0].className, 'graph-search-empty');
    assert.equal(rows[0].dataset.i18n, 'analytics.graphSearchNoMatches');
    assert.equal(rows[0].textContent, DE['analytics.graphSearchNoMatches']);
    assert.equal(fields.main.list.hidden, false);
    // Enter with no hits does nothing.
    dispatch(doc, fields.main.input, 'keydown', event('Enter'));
    assert.equal(app.focusCalls.length, 0);
    // Clearing the field closes the dropdown.
    type(doc, fields.main.input, '');
    assert.equal(fields.main.list.hidden, true);
});

test('arrow keys move through the hits and wrap; Enter picks the highlighted hit', () => {
    const { app, doc, fields } = dashboard();
    const graph = fake3D(nodes());
    app.graph3d_main = graph;
    const { input, list } = fields.main;
    type(doc, input, 'kube');
    const active = () => list.children.findIndex(c => c.classList.contains('active'));
    assert.equal(active(), 0);
    const up = dispatch(doc, input, 'keydown', event('ArrowUp'));
    assert.ok(up.defaultPrevented);
    assert.equal(active(), 3); // wrapped to the last of four hits
    dispatch(doc, input, 'keydown', event('ArrowDown'));
    assert.equal(active(), 0); // and back around
    dispatch(doc, input, 'keydown', event('ArrowDown'));
    assert.equal(active(), 1);
    assert.equal(list.children[1].getAttribute('aria-selected'), 'true');
    assert.equal(list.children[0].getAttribute('aria-selected'), 'false');
    // IME composition keys are left alone.
    dispatch(doc, input, 'keydown', event('ArrowDown', { isComposing: true }));
    assert.equal(active(), 1);
    const enter = dispatch(doc, input, 'keydown', event('Enter'));
    assert.ok(enter.defaultPrevented);
    assert.deepEqual(app.focusCalls.map(c => [c.id, c.isFullscreen]), [['b', false]]);
    assert.equal(list.hidden, true);
    assert.equal(input.value, '');
    assert.equal(input.getAttribute('aria-expanded'), 'false');
});

test('clicking a hit picks it; clicking outside closes the dropdown', () => {
    const { app, doc, fields } = dashboard();
    app.graph3d_main = fake3D(nodes());
    const { input, list } = fields.main;
    type(doc, input, 'kube');
    // Pointer down inside the field keeps it open.
    dispatch(doc, list.children[2], 'pointerdown', event(undefined));
    assert.equal(list.hidden, false);
    const mousedown = dispatch(doc, list.children[2].children[1], 'mousedown', event(undefined));
    assert.ok(mousedown.defaultPrevented, 'the field keeps focus while a hit is clicked');
    dispatch(doc, list.children[2].children[1], 'click', event(undefined));
    assert.deepEqual(app.focusCalls.map(c => c.id), ['e']);

    type(doc, input, 'kube');
    assert.equal(list.hidden, false);
    const outside = doc.body.appendChild(new FakeElement(doc, 'canvas'));
    dispatch(doc, outside, 'pointerdown', event(undefined));
    assert.equal(list.hidden, true);
    assert.equal(app.focusCalls.length, 1);
});

test('the first Escape only closes the search; a second one outside clears focus', () => {
    const { app, doc, fields } = dashboard();
    app.graph3d_main = fake3D(nodes());
    // The dashboard's own Escape handler for focus mode, registered on document.
    for (const id of ['graphFullscreenModal']) doc.register(new FakeElement(doc, 'div', id)).style.display = 'none';
    const start = SOURCE.indexOf('// Escape key clears knowledge graph focus mode if active (#1855)');
    const end = SOURCE.indexOf('// Language dropdown', start);
    assert.ok(start > 0 && end > start, 'focus-mode Escape handler not found');
    vm.runInContext(`(function () { ${SOURCE.slice(start, end)} }).call(this.app);`,
        Object.assign(vm.createContext({ document: doc, app }), {}));

    const { input, list } = fields.main;
    app._graphFocusedNode = nodes()[0];
    type(doc, input, 'kube');
    const first = dispatch(doc, input, 'keydown', event('Escape'));
    assert.ok(first.stopped, 'Escape in the field must not reach the focus-mode handler');
    assert.equal(list.hidden, true);
    assert.equal(input.value, '');
    assert.ok(input.blurred);
    assert.equal(app.clearCalls, 0);
    assert.equal(app._graphFocusedNode.id, 'a');

    dispatch(doc, doc.body, 'keydown', event('Escape'));
    assert.equal(app.clearCalls, 1);
    assert.equal(app._graphFocusedNode, null);
});

test('Escape in the fullscreen field does not reach the fullscreen exit handler', () => {
    const { app, doc, fields } = dashboard();
    app.graph3d_fs = fake3D(nodes());
    let exited = 0;
    let legend = 0;
    // Mirror enterGraphFullscreen(): the real handler, bound to the app.
    const start = SOURCE.indexOf('this.fullscreenEscapeHandler = (e) => {');
    const end = SOURCE.indexOf("document.addEventListener('keydown', this.fullscreenEscapeHandler);", start);
    assert.ok(start > 0 && end > start, 'fullscreen Escape handler not found');
    app.exitGraphFullscreen = () => { exited += 1; };
    app.toggleGraphLegend = () => { legend += 1; };
    vm.runInContext(`(function () { ${SOURCE.slice(start, end)}
        document.addEventListener('keydown', this.fullscreenEscapeHandler); }).call(this.app);`,
    vm.createContext({ document: doc, app }));

    const { input, list } = fields.fs;
    app._graphFocusedNode = nodes()[1];
    type(doc, input, 'l');
    // Typing "l" into the field must not toggle the legend.
    dispatch(doc, input, 'keydown', event('l'));
    assert.equal(legend, 0);
    assert.equal(list.hidden, false);
    dispatch(doc, input, 'keydown', event('Escape'));
    assert.equal(list.hidden, true);
    assert.equal(app.clearCalls, 0);
    assert.equal(exited, 0);
    // Outside the field: first Escape clears focus, the next exits fullscreen, "l" toggles the legend.
    dispatch(doc, doc.body, 'keydown', event('Escape'));
    assert.equal(app.clearCalls, 1);
    assert.equal(exited, 0);
    dispatch(doc, doc.body, 'keydown', event('Escape'));
    assert.equal(exited, 1);
    dispatch(doc, doc.body, 'keydown', event('l'));
    assert.equal(legend, 1);
});

test('Escape that cancels an IME composition stays in the field and leaves the search alone', () => {
    const { app, doc, fields } = dashboard();
    app.graph3d_main = fake3D(nodes());
    let reached = 0;
    doc.addEventListener('keydown', () => { reached += 1; });
    const { input, list } = fields.main;
    type(doc, input, 'kube');
    for (const composing of [{ isComposing: true }, { keyCode: 229 }]) {
        const evt = dispatch(doc, input, 'keydown', event('Escape', composing));
        assert.equal(reached, 0, 'the focus-mode and fullscreen handlers must not see it');
        assert.equal(evt.defaultPrevented, false, 'the IME still handles the key');
        assert.equal(input.value, 'kube');
        assert.equal(list.hidden, false);
    }
});

test('3D: a fullscreen pick also pauses the inline graph, which shares the Pause/Play label', () => {
    const { app, doc, fields } = dashboard();
    app.graph3d_main = fake3D(nodes());
    app.graph3d_fs = fake3D(nodes());
    app.graph3dRotate_main = { active: true, alive: true };
    app.graph3dRotate_fs = { active: true, alive: true };
    type(doc, fields.fs.input, 'kubernetes');
    dispatch(doc, fields.fs.input, 'keydown', event('Enter'));
    assert.equal(app.graphRotationPaused, true);
    assert.equal(app.graph3dRotate_fs.active, false);
    assert.equal(app.graph3dRotate_main.active, false);
    // Dragging the fullscreen graph sets the shared flag but leaves the inline
    // one turning; a pick there must still stop it.
    app.graph3dRotate_main.active = true;
    type(doc, fields.main.input, 'kubernetes');
    dispatch(doc, fields.main.input, 'keydown', event('Enter'));
    assert.equal(app.graphRotationPaused, true);
    assert.equal(app.graph3dRotate_main.active, false);
});

test('3D: picking a hit pauses rotation and flies the camera to look at the node', () => {
    const { app, context, doc, fields } = dashboard();
    const drawn = nodes();
    drawn[1].x = 30; drawn[1].y = 40; drawn[1].z = 0; // |p| = 50
    const graph = fake3D(drawn);
    app.graph3d_fs = graph;
    app.graph3dRotate_fs = { active: true, alive: true };
    type(doc, fields.fs.input, 'kubernetes');
    dispatch(doc, fields.fs.input, 'keydown', event('Enter'));
    assert.deepEqual(app.focusCalls.map(c => [c.id, c.isFullscreen]), [['b', true]]);
    assert.equal(app.focusCalls[0].node, drawn[1], 'focus gets the live node of the slot');
    assert.equal(app.graph3dRotate_fs.active, false);
    assert.equal(app.graphRotationPaused, true);
    assert.ok(app.rotateButtonSynced);
    const { GRAPH_SEARCH_CAMERA_DISTANCE: d, GRAPH_SEARCH_TRANSITION_MS: ms } = context.SEARCH;
    const ratio = 1 + d / 50;
    assert.equal(graph.calls.length, 1);
    const [position, lookAt, duration] = graph.calls[0];
    assert.deepEqual({ ...position }, { x: 30 * ratio, y: 40 * ratio, z: 0 });
    assert.deepEqual({ ...lookAt }, { x: 30, y: 40, z: 0 });
    assert.equal(duration, ms);
    assert.ok(duration > 0 && duration <= 1500, 'a short, smooth transition');
});

test('3D: a node at the origin still gets a camera position in front of it', () => {
    const { app, context } = dashboard();
    const graph = fake3D([{ id: 'o', content: 'origin', x: 0, y: 0, z: 0 }]);
    app.graph3d_main = graph;
    assert.equal(app.jumpToGraphNode('o', false), true);
    assert.deepEqual({ ...graph.calls[0][0] }, { x: 0, y: 0, z: context.SEARCH.GRAPH_SEARCH_CAMERA_DISTANCE });
});

test('2D force: a d3.zoom transition centers the node in the SVG', () => {
    const { app, context, doc, fields } = dashboard();
    const drawn = nodes().map((n, i) => ({ ...n, x: 100 + i * 50, y: 80 + i * 10 }));
    const svg = fakeSvg(0.5);
    const zoom = { transform: function transform() {} };
    app.graphSimulation = { nodes: () => drawn };
    app.graphZoom_main = { svg, zoom, width: 800, height: 600 };
    type(doc, fields.main.input, 'postgres');
    dispatch(doc, fields.main.input, 'keydown', event('Enter'));
    assert.deepEqual(app.focusCalls.map(c => [c.id, c.isFullscreen]), [['c', false]]);
    assert.equal(svg.calls.length, 1);
    const { fn, transform, ms } = svg.calls[0];
    assert.equal(fn, zoom.transform);
    assert.equal(ms, context.SEARCH.GRAPH_SEARCH_TRANSITION_MS);
    // Zoomed in to at least 1.5x, and the node (200, 100) lands in the middle.
    assert.equal(transform.k, 1.5);
    assert.equal(transform.x + transform.k * 200, 400);
    assert.equal(transform.y + transform.k * 100, 300);
});

test('2D rings: the ring view is the zoom reference and its live size is used', () => {
    const { app, doc, fields } = dashboard();
    const drawn = nodes().map((n, i) => ({ ...n, x: i * 20, y: i * 30 }));
    const svg = fakeSvg(2);
    const view = { nodes: drawn, svg, zoom: { transform() {} }, width: 1000, height: 400 };
    app.ringGraph_fs = view;
    app.graphZoom_fs = view;
    type(doc, fields.fs.input, 'unrelated');
    dispatch(doc, fields.fs.input, 'keydown', event('Enter'));
    assert.deepEqual(app.focusCalls.map(c => [c.id, c.isFullscreen]), [['f', true]]);
    const { transform } = svg.calls[0];
    assert.equal(transform.k, 2); // already zoomed in: keep the user's scale
    assert.equal(transform.x + transform.k * 100, 500);
    assert.equal(transform.y + transform.k * 150, 200);
});

test('a re-render since the search is handled by looking the node up again', () => {
    const { app } = dashboard();
    const before = nodes();
    app.graph3d_main = fake3D(before);
    const after = nodes().map(n => ({ ...n }));
    app.graph3d_main = fake3D(after);
    assert.equal(app.jumpToGraphNode('b', false), true);
    assert.equal(app.focusCalls[0].node, after[1]);
    // A node a filter has since hidden is not focused.
    app.graph3d_main = fake3D(after.filter(n => n.id !== 'c'));
    assert.equal(app.jumpToGraphNode('c', false), false);
    assert.equal(app.focusCalls.length, 1);
    // Nothing drawn in the slot: nothing to search.
    assert.deepEqual([...app._graphSearchNodes(true)], []);
});

for (const outcome of ['returns no nodes', 'fails']) {
    test(`a reload that ${outcome} leaves nothing to search or jump to`, async () => {
        for (const view of ['3d', 'force', 'rings']) {
            const { app, context, doc, fields } = dashboard();
            const container = { innerHTML: '' };
            doc.byId.set('graphVisualizationContainer', container);
            // The renderer references outlive the reload; only the loaded data is dropped.
            if (view === '3d') app.graph3d_main = fake3D(nodes());
            if (view === 'force') {
                app.graphSimulation = { nodes };
                app.graphZoom_main = { svg: fakeSvg(), zoom: { transform() {} }, width: 800, height: 600 };
            }
            app._disposeConcentricRingView = () => {};
            app._syncDegreeSlider = () => {};
            app._updateEdgeFilterCounts = () => {};
            if (view === 'rings') app.ringGraph_main = { nodes: nodes() };
            app.use3DGraph = view === '3d';
            app.apiCall = async () => {
                if (outcome === 'fails') throw new Error('offline');
                return { nodes: [], edges: [] };
            };
            context.console = { ...console, error() {} };

            type(doc, fields.main.input, 'kube');
            assert.ok(hitIds(fields.main.list).length > 0, `${view}: hits before the reload`);
            await app.loadGraphVisualization();

            // The open dropdown does not keep offering the old graph.
            assert.equal(fields.main.list.hidden, true, `${view}: dropdown closed`);
            assert.equal(hitIds(fields.main.list).length, 0, view);
            // Neither does typing again, and a stale id opens no focus panel.
            type(doc, fields.main.input, 'kube');
            assert.equal(hitIds(fields.main.list).length, 0, `${view}: no hits after the reload`);
            assert.equal(fields.main.list.children[0].className, 'graph-search-empty');
            assert.equal(app.jumpToGraphNode('b', false), false);
            assert.equal(app.focusCalls.length, 0, view);
        }
    });
}

test('every render resets the slot zoom reference before the 2D views set it', () => {
    const body = SOURCE.slice(SOURCE.indexOf('    renderGraphVisualizationInContainer('),
        SOURCE.indexOf('    _concentricRingNodeRadius('));
    const reset = body.indexOf("this['graphZoom' + (isFullscreen ? '_fs' : '_main')] = null;");
    const render3d = body.indexOf('this.render3DGraph(');
    assert.ok(reset > 0 && reset < render3d, 'reset before the 3D branch returns');
    assert.ok(body.includes("this['graphZoom' + (isFullscreen ? '_fs' : '_main')] = { svg, zoom, width, height };"));
    assert.ok(SOURCE.includes("this['graphZoom' + slot] = view;"));
});

test('the search never touches the type filter or _filterGraphData', () => {
    const start = SOURCE.indexOf('    _initGraphSearch() {');
    const end = SOURCE.indexOf('     * Focus mode on node click:');
    const searchCode = SOURCE.slice(start, end);
    assert.ok(start > 0 && end > start);
    for (const forbidden of ['_filterGraphData', 'hiddenGraphTypes', '_renderTypeFilterPills',
        'toggleGraphTypeFilter', 'innerHTML', 'apiCall', 'fetch(']) {
        assert.ok(!searchCode.includes(forbidden), forbidden);
    }
    assert.match(searchCode, /second-brain-os \(MIT License\)\s*\n\s*\* by undefined-ui, search\(\)/);
});

// Ring recenter (650 ms) followed by a search pick. A tiny stand-in for the
// d3 calls _applyConcentricRingLayout makes: a transition records its target
// and only moves when the test advances it, and starting another unnamed
// transition on an element interrupts the running one, as d3 does.
function ringSelection(items) {
    const sel = {
        items,
        attr(name, value) {
            items.forEach((item, i) => { item.attrs[name] = typeof value === 'function' ? value(item.datum, i) : value; });
            return sel;
        },
        classed() { return sel; },
        interrupt() { items.forEach(item => { item.running = null; }); return sel; },
        each(fn) { items.forEach(item => fn.call(item, item.datum)); return sel; },
        transition() {
            items.forEach(item => { item.running = { from: { ...item.attrs }, to: {}, end: [] }; });
            const t = {
                attr(name, value) {
                    items.forEach((item, i) => {
                        if (item.running) item.running.to[name] = typeof value === 'function' ? value(item.datum, i) : value;
                    });
                    return t;
                },
                on(type, fn) { items.forEach(item => item.running && item.running.end.push(fn)); return t; },
                call() { return t; },
            };
            return t;
        },
    };
    return sel;
}

function ringView(app, context) {
    const drawn = nodes().map(n => ({ ...n }));
    const nodeById = new Map(drawn.map(n => [n.id, n]));
    const edges = [
        { source: 'a', target: 'b' }, { source: 'b', target: 'c' },
        { source: 'c', target: 'd' }, { source: 'd', target: 'e' },
    ];
    const items = data => data.map(datum => ({ datum, attrs: {}, running: null }));
    const guides = [];
    const ringLayer = {
        selectAll: () => ({
            data(radii) {
                radii.forEach((datum, i) => {
                    guides[i] ||= { attrs: {}, running: null };
                    guides[i].datum = datum;
                });
                guides.length = radii.length;
                return {
                    exit: () => ({ remove() {} }),
                    enter: () => ({ append: () => ({ attr() { return this; }, merge: () => ringSelection(guides) }) }),
                };
            },
            interrupt: () => ringSelection(guides).interrupt(),
        }),
    };
    const svg = fakeSvg(1);
    svg.call = () => svg; // the instant (non-animated) fit
    const view = {
        edges, guides, height: 600, width: 800, nodeById, nodes: drawn, ringLayer, svg,
        zoom: { transform() {}, scaleExtent() { return this; } },
        node: ringSelection(items(drawn)),
        label: ringSelection(items(drawn)),
        link: ringSelection(items(edges)),
    };
    context.d3.transition = () => ({ duration() { return this; }, ease() { return this; } });
    context.d3.easeCubicInOut = t => t;
    app.ringGraph_main = view;
    app.graphZoom_main = view;
    app._applyConcentricRingLayout(view, app._calculateConcentricRingLayout(drawn, edges, 'a', 800, 600), false);
    return view;
}

// Move every running transition to `fraction` of the way; at 1 it ends.
function advanceRing(view, fraction) {
    for (const list of [view.node.items, view.label.items, view.link.items, view.guides]) {
        list.forEach(item => {
            const run = item.running;
            if (!run) return;
            for (const [name, to] of Object.entries(run.to)) {
                item.attrs[name] = run.from[name] + (to - run.from[name]) * fraction;
            }
            if (fraction >= 1) {
                item.running = null;
                run.end.forEach(fn => fn(item.datum));
            }
        });
    }
}

function centeredPoint(svg) {
    const { transform } = svg.calls[svg.calls.length - 1];
    return { x: (400 - transform.x) / transform.k, y: (300 - transform.y) / transform.k };
}

test('2D rings: a pick during a recenter finishes the move, so the node is drawn where the camera looks', () => {
    const { app, context } = dashboard();
    const view = ringView(app, context);
    // The focus transitions are unnamed, like the ring move: starting them interrupts it.
    app.setGraphFocus = () => { view.node.interrupt(); view.label.interrupt(); view.link.interrupt(); };
    app.recenterConcentricRingGraph('e');
    advanceRing(view, 0.3); // the user picks a hit 30% into the move
    assert.equal(app.jumpToGraphNode('c', false), true);
    advanceRing(view, 1);

    const target = view.nodeById.get('c');
    const circle = view.node.items.find(item => item.datum.id === 'c');
    const label = view.label.items.find(item => item.datum.id === 'c');
    assert.deepEqual([circle.attrs.cx, circle.attrs.cy], [target.x, target.y]);
    assert.deepEqual([label.attrs.x, label.attrs.y], [target.x, target.y]);
    const edge = view.link.items.find(item => item.datum.source === 'b' && item.datum.target === 'c');
    assert.deepEqual([edge.attrs.x2, edge.attrs.y2], [target.x, target.y]);
    // Every circle and guide ring is at the final layout, not left half-moved.
    view.node.items.forEach(item => assert.deepEqual([item.attrs.cx, item.attrs.cy], [item.datum.x, item.datum.y]));
    view.guides.forEach(guide => assert.deepEqual([guide.attrs.r, guide.running], [guide.datum, null]));
    const point = centeredPoint(view.svg);
    assert.ok(Math.abs(point.x - circle.attrs.cx) < 1e-9 && Math.abs(point.y - circle.attrs.cy) < 1e-9);
});

test('2D rings: with no move running, a pick leaves a dragged node where the user put it', () => {
    const { app, context } = dashboard();
    const view = ringView(app, context);
    app.setGraphFocus = () => {};
    app.recenterConcentricRingGraph('e');
    advanceRing(view, 1); // the move ran to its end
    // A drag moves the datum and the drawn circle together.
    const dragged = view.nodeById.get('c');
    dragged.x = 37; dragged.y = 41;
    const circle = view.node.items.find(item => item.datum.id === 'c');
    circle.attrs.cx = 37; circle.attrs.cy = 41;
    const other = view.node.items.find(item => item.datum.id === 'a');
    other.attrs.cx = 5; // anything a settle would rewrite
    assert.equal(app.jumpToGraphNode('c', false), true);
    assert.deepEqual([dragged.x, dragged.y, circle.attrs.cx, circle.attrs.cy], [37, 41, 37, 41]);
    assert.equal(other.attrs.cx, 5);
    assert.deepEqual(centeredPoint(view.svg), { x: 37, y: 41 });
});
