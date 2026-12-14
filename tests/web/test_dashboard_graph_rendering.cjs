// Run with: node --test tests/web/test_dashboard_graph_rendering.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function dashboard() {
    const controls = [{ checked: false }, { checked: false }];
    const context = vm.createContext({
        console,
        document: {
            getElementById() { return null; },
            querySelectorAll() { return controls; },
            addEventListener() {},
        },
        navigator: { userAgent: 'node-test' },
        window: { addEventListener() {} },
        requestAnimationFrame() {},
        setTimeout,
        clearTimeout,
    });
    vm.runInContext(
        fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8')
            + '\nthis.Dashboard = MemoryDashboard;',
        context,
    );
    const app = Object.create(context.Dashboard.prototype);
    app._graphFocusNeighbors = new Set();
    app._syncDegreeSlider = () => {};
    app._renderFocusHUD = () => {};
    app._apply2DFocusState = () => {};
    app._clear2DFocusState = () => {};
    app._removeFocusHUD = () => {};
    return { app, context, controls };
}

function renderer(context) {
    const values = {};
    const updates = [];
    const graph = new Proxy({}, {
        get(_target, name) {
            return (...args) => {
                if (!args.length) return values[name];
                values[name] = args[0];
                updates.push(name);
                return graph;
            };
        },
    });
    context.window.ForceGraph3D = () => () => graph;
    return { graph, values, updates };
}

function graphData() {
    return {
        nodes: ['a', 'b', 'c', 'd'].map(id => ({ id, type: 'note' })),
        edges: [
            { source: 'a', target: 'b', connection_types: '["temporal_proximity"]' },
            { source: 'b', target: 'a', connection_types: '["temporal_proximity"]' },
            { source: 'b', target: 'c', connection_types: '["temporal_proximity","shared_concepts"]' },
            { source: 'c', target: 'd', relationship_type: 'fixes', connection_types: '["temporal_proximity"]' },
        ],
    };
}

function alpha(color) {
    assert.match(color, /^rgba\(/);
    const result = Number(color.slice(color.lastIndexOf(',') + 1, -1));
    assert(Number.isFinite(result));
    assert(result >= 0 && result <= 1);
    return result;
}

test('3D links use finite numeric opacity and per-link color alpha', () => {
    const { app, context } = dashboard();
    const { values } = renderer(context);
    app._addGraphCosmos = () => {};
    app.render3DGraph({ style: {}, addEventListener() {} }, graphData(), 800, 600, false);

    assert.equal(typeof values.linkOpacity, 'number');
    assert(Number.isFinite(values.linkOpacity));
    const link = { source: 'a', target: 'b', relationship_type: 'related' };
    const normal = alpha(values.linkColor(link));
    assert(normal > 0 && normal < 0.2);

    app._graphFocusedNode = { id: 'a' };
    app._graphFocusNeighbors = new Set(['a', 'b', 'c']);
    const direct = alpha(values.linkColor(link));
    const neighbour = alpha(values.linkColor({ source: { id: 'b' }, target: { id: 'c' } }));
    const background = alpha(values.linkColor({ source: 'c', target: 'd' }));
    assert(direct > neighbour && neighbour > background);
    assert(background < normal);
});

test('focusing and clearing focus refresh link colors in both views', () => {
    const { app, context } = dashboard();
    const { graph, values, updates } = renderer(context);
    const data = graphData();
    values.graphData = { nodes: data.nodes, links: data.edges };
    values.linkColor = () => 'rgba(149,165,166,0.12)';
    values.linkWidth = () => 0.4;
    values.linkDirectionalParticles = () => 0;
    app.graph3d_main = graph;
    app.graph3d_fs = graph;
    app.currentGraphData = data;

    app.setGraphFocus(data.nodes[0], false);
    assert(updates.includes('linkColor'));
    updates.length = 0;
    app.clearGraphFocus(false);
    assert.equal(updates.filter(name => name === 'linkColor').length, 2);
    assert.equal(app._graphFocusedNode, null);
});

test('time-only related edges are hidden by default without mutating source data', () => {
    const { app } = dashboard();
    const data = graphData();
    const before = JSON.stringify(data);
    const filtered = app._filterGraphData(data);
    assert.equal(filtered.nodes.length, 4);
    assert.equal(filtered.edges.length, 2);
    assert(filtered.edges.some(edge => edge.relationship_type === 'fixes'));
    assert.equal(JSON.stringify(data), before);

    app.showGraphTemporalLinks = true;
    assert.equal(app._filterGraphData(data).edges.length, 3);
});

test('temporal filter handles arrays, legacy strings and malformed metadata safely', () => {
    const { app } = dashboard();
    for (const types of [['temporal_proximity'], 'temporal_proximity']) {
        const data = graphData();
        data.edges = [{ source: 'a', target: 'b', connection_types: types }];
        assert.equal(app._filterGraphData(data).edges.length, 0);
    }
    for (const types of [null, '', 'invalid[', '[]', '{}', '["temporal_proximity", "semantic"]']) {
        const data = graphData();
        data.edges = [{ source: 'a', target: 'b', connection_types: types }];
        assert.equal(app._filterGraphData(data).edges.length, 1);
    }
});

test('temporal filtering runs before degree calculation and reciprocal collapse', () => {
    const { app } = dashboard();
    const data = graphData();
    // One direction carries additional evidence: it must survive the filter.
    data.edges[1].connection_types = '["temporal_proximity", "shared_tags"]';
    assert.equal(app._filterGraphData(data).edges.length, 3);
    data.edges[1].connection_types = '["temporal_proximity"]';
    app.minGraphDegree = 2;
    const filtered = app._filterGraphData(data);
    assert.equal(filtered.nodes.length, 1);
    assert.equal(filtered.nodes[0].id, 'c');
});

test('time-link controls stay synchronized and rerender without an API call', () => {
    const { app, controls } = dashboard();
    let renders = 0;
    app.applyGraphTypeFilter = () => { renders++; };
    app.apiCall = () => { throw new Error('filter must stay client-side'); };
    for (const checked of [true, false]) {
        app.handleGraphTemporalChange({ target: { checked } });
        assert.equal(app.showGraphTemporalLinks, checked);
        assert(controls.every(control => control.checked === checked));
    }
    assert.equal(renders, 2);
});

test('filter updates give normal and fullscreen renderers independent objects', () => {
    const { app } = dashboard();
    app.currentGraphData = graphData();
    app.use3DGraph = true;
    app.clearGraphFocus = () => {};
    let mainData, fullscreenData;
    app.graph3d_main = { graphData(data) { mainData = data; data.nodes[0].x = 99; } };
    app.graph3d_fs = { graphData(data) { fullscreenData = data; } };
    app.applyGraphTypeFilter();
    assert.notEqual(mainData, fullscreenData);
    assert.notEqual(mainData.nodes[0], fullscreenData.nodes[0]);
    assert.notEqual(mainData.links[0], fullscreenData.links[0]);
    assert.equal(fullscreenData.nodes[0].x, undefined);
    assert.equal(app.currentGraphData.nodes[0].x, undefined);
});

test('hover highlighting follows the currently filtered renderer data', () => {
    const { app, context } = dashboard();
    const { values } = renderer(context);
    app._addGraphCosmos = () => {};
    app.render3DGraph({ style: {}, addEventListener() {} }, graphData(), 800, 600, false);
    const nodes = ['a', 'b', 'd'].map(id => ({
        id,
        __baseColor: '#123456',
        __mat: { opacity: 0, color: { set() {} } },
    }));
    values.graphData = {
        nodes,
        links: [{ source: { id: 'a' }, target: { id: 'b' } }],
    };
    values.onNodeHover(nodes[0]);
    assert(nodes[0].__mat.opacity > nodes[2].__mat.opacity);
    assert.equal(nodes[0].__mat.opacity, nodes[1].__mat.opacity);
    values.onNodeHover(null);
    assert(nodes.every(node => node.__mat.opacity === nodes[0].__mat.opacity));
});

test('edge filters rerender the ring layout even with 3D mode selected', () => {
    const { app } = dashboard();
    app.currentGraphData = graphData();
    app.use3DGraph = true;
    app.graphLayout = 'rings';
    app.clearGraphFocus = () => {};
    let renders = 0;
    app._renderCurrentGraphViews = () => { renders++; };
    app.applyGraphTypeFilter();
    assert.equal(renders, 1);
});

test('fullscreen counts follow the displayed connections after filter changes', () => {
    const { app, context } = dashboard();
    const count = { textContent: '' };
    context.document.getElementById = id => id === 'graphFullscreenNodeCount' ? count : null;
    app.currentGraphData = graphData();
    app.use3DGraph = true;
    app.clearGraphFocus = () => {};
    app.applyGraphTypeFilter();
    assert.equal(count.textContent, '4 nodes, 2 edges');
    app.showGraphTemporalLinks = true;
    app.applyGraphTypeFilter();
    assert.equal(count.textContent, '4 nodes, 3 edges');
});

test('3D relationship filter fades hidden edge types to alpha 0 without calling graphData', () => {
    const { app, context } = dashboard();
    const { values, updates } = renderer(context);
    app._addGraphCosmos = () => {};
    const data = {
        nodes: ['a', 'b', 'c', 'd'].map(id => ({ id, type: 'note' })),
        edges: [
            { source: 'a', target: 'b', relationship_type: 'causes' },
            { source: 'b', target: 'c', relationship_type: 'contradicts' },
            { source: 'c', target: 'd', relationship_type: 'related' },
        ],
    };
    app.currentGraphData = data;
    app.use3DGraph = true;
    app.render3DGraph({ style: {}, addEventListener() {} }, data, 800, 600, false);

    // Pin simulated coordinates to verify positions are untouched.
    values.graphData.nodes.forEach((n, idx) => { n.x = idx * 10; n.y = idx * 20; n.z = idx * 30; });
    updates.length = 0;

    app.toggleGraphEdgeFilter('related');

    assert.equal(typeof values.linkOpacity, 'number');
    assert(!updates.includes('graphData'), 'edge filter must not re-feed graphData / restart layout');
    assert(updates.includes('linkColor'));
    assert(updates.includes('linkWidth'));
    assert(updates.includes('linkDirectionalParticles'));
    assert.equal(alpha(values.linkColor({ source: 'c', target: 'd', relationship_type: 'related' })), 0);
    assert.equal(values.linkWidth({ source: 'c', target: 'd', relationship_type: 'related' }), 0);
    assert.equal(values.linkDirectionalParticles({ source: 'c', target: 'd', relationship_type: 'related' }), 0);
    assert(alpha(values.linkColor({ source: 'b', target: 'c', relationship_type: 'contradicts' })) > 0);
    assert.deepEqual(
        values.graphData.nodes.map(n => [n.x, n.y, n.z]),
        [[0, 0, 0], [10, 20, 30], [20, 40, 60], [30, 60, 90]],
    );
});

test('soloGraphEdgeFilter keeps only contradicts visible until All resets it', () => {
    const { app, context } = dashboard();
    const { values } = renderer(context);
    app._addGraphCosmos = () => {};
    app.currentGraphData = graphData();
    app.use3DGraph = true;
    app.render3DGraph({ style: {}, addEventListener() {} }, graphData(), 800, 600, false);

    app.soloGraphEdgeFilter('contradicts');
    assert(alpha(values.linkColor({ source: 'a', target: 'b', relationship_type: 'contradicts' })) > 0);
    for (const rel of ['causes', 'fixes', 'supports', 'follows', 'related']) {
        assert.equal(alpha(values.linkColor({ source: 'a', target: 'b', relationship_type: rel })), 0);
    }

    // Repeating "show only" must not unexpectedly reveal the hidden types.
    app.soloGraphEdgeFilter('contradicts');
    assert(alpha(values.linkColor({ source: 'a', target: 'b', relationship_type: 'contradicts' })) > 0);
    for (const rel of ['causes', 'fixes', 'supports', 'follows', 'related']) {
        assert.equal(alpha(values.linkColor({ source: 'a', target: 'b', relationship_type: rel })), 0);
    }

    // Explicit reset also restores all relationship types.
    app.soloGraphEdgeFilter('contradicts');
    app.resetGraphEdgeFilter();
    for (const rel of ['causes', 'fixes', 'contradicts', 'supports', 'follows', 'related']) {
        assert(alpha(values.linkColor({ source: 'a', target: 'b', relationship_type: rel })) > 0);
    }
});

test('hidden relationship types persist in localStorage and handle malformed storage safely', () => {
    const { app, context } = dashboard();
    const store = new Map();
    context.localStorage = {
        getItem: key => (store.has(key) ? store.get(key) : null),
        setItem: (key, val) => store.set(key, String(val)),
    };

    app.toggleGraphEdgeFilter('related');
    app.toggleGraphEdgeFilter('follows');
    assert.deepEqual(
        JSON.parse(store.get('memoryDashboardGraphHiddenEdgeTypes')).sort(),
        ['follows', 'related'],
    );

    const restored = Object.create(context.Dashboard.prototype);
    restored._loadHiddenGraphEdgeTypes();
    assert(restored.hiddenGraphEdgeTypes.has('related'));
    assert(restored.hiddenGraphEdgeTypes.has('follows'));
    assert(!restored.hiddenGraphEdgeTypes.has('contradicts'));

    // Corrupted JSON and unknown entries must not throw or poison the set.
    store.set('memoryDashboardGraphHiddenEdgeTypes', '{not-json');
    restored._loadHiddenGraphEdgeTypes();
    assert.equal(restored.hiddenGraphEdgeTypes.size, 0);

    store.set('memoryDashboardGraphHiddenEdgeTypes', '["contradicts", "unknown_rel"]');
    restored._loadHiddenGraphEdgeTypes();
    assert.deepEqual([...restored.hiddenGraphEdgeTypes], ['contradicts']);

    // Restricted storage must not prevent the in-memory filter from working.
    context.localStorage = {
        getItem() { throw new Error('storage is disabled'); },
        setItem() { throw new Error('storage is disabled'); },
    };
    assert.doesNotThrow(() => restored._loadHiddenGraphEdgeTypes());
    assert.equal(restored.hiddenGraphEdgeTypes.size, 0);
    assert.doesNotThrow(() => app.toggleGraphEdgeFilter('contradicts'));
    assert(app.hiddenGraphEdgeTypes.has('contradicts'));
});

test('solo hides unlisted relationships and Related controls their visibility', () => {
    const { app, context } = dashboard();
    const { values, updates } = renderer(context);
    app._addGraphCosmos = () => {};
    const data = {
        nodes: ['a', 'b', 'c', 'd'].map(id => ({ id, type: 'note' })),
        edges: [
            { source: 'a', target: 'b', relationship_type: 'contradicts' },
            { source: 'a', target: 'c', relationship_type: 'shares_entity' },
            { source: 'b', target: 'd', relationship_type: 'derived_from' },
        ],
    };
    app.currentGraphData = data;
    app.render3DGraph({ style: {}, addEventListener() {} }, data, 800, 600, false);
    updates.length = 0;
    app.soloGraphEdgeFilter('contradicts');
    for (const link of values.graphData.links.slice(1)) {
        assert.equal(alpha(values.linkColor(link)), 0);
        assert.equal(values.linkWidth(link), 0);
        assert.equal(values.linkDirectionalParticles(link), 0);
    }
    assert(alpha(values.linkColor(values.graphData.links[0])) > 0);
    assert(!updates.includes('graphData'));

    app.resetGraphEdgeFilter();
    assert(values.graphData.links.every(link => alpha(values.linkColor(link)) > 0));
    app.toggleGraphEdgeFilter('related');
    assert(values.graphData.links.slice(1).every(link => alpha(values.linkColor(link)) === 0));
});

test('2D relationship filter fades SVG edges in place without re-layout and survives focus clear', () => {
    const { app, context } = dashboard();
    // Restore the real 2D focus/edge helpers instead of the minimal dashboard() no-ops.
    app._apply2DFocusState = context.Dashboard.prototype._apply2DFocusState;
    app._clear2DFocusState = context.Dashboard.prototype._clear2DFocusState;

    const mainLinks = [
        { source: 'a', target: 'b', relationship_type: 'contradicts', styles: {} },
        { source: 'b', target: 'c', relationship_type: 'related', styles: {} },
    ];
    const fsLinks = [
        { source: 'a', target: 'b', relationship_type: 'contradicts', styles: {} },
        { source: 'b', target: 'c', relationship_type: 'related', styles: {} },
    ];
    const containers = {
        graphVisualizationContainer: { links: mainLinks },
        graphFullscreenContainer: { links: fsLinks },
    };
    context.document.getElementById = id => containers[id] || null;
    const makeSelection = items => {
        const sel = {
            transition() { return sel; },
            duration() { return sel; },
            style(prop, val) {
                items.forEach(item => {
                    item.styles[prop] = typeof val === 'function' ? val(item) : val;
                });
                return sel;
            },
        };
        return sel;
    };
    context.d3 = {
        select(container) {
            return {
                select(selector) {
                    if (selector !== 'svg') return { empty: () => true };
                    return {
                        empty: () => false,
                        selectAll(cls) {
                            if (cls === '.graph-link') return makeSelection(container.links);
                            return makeSelection([]);
                        },
                    };
                },
            };
        },
    };

    app._renderCurrentGraphViews = () => { throw new Error('2D edge filter must not re-render layout'); };
    app.renderGraphVisualizationInContainer = () => { throw new Error('2D edge filter must not re-render layout'); };

    app.soloGraphEdgeFilter('contradicts');

    for (const links of [mainLinks, fsLinks]) {
        assert.equal(links[0].styles['stroke-opacity'], 0.6);
        assert.equal(links[0].styles['stroke-width'], 1.5);
        assert.equal(links[0].styles['pointer-events'], null);
        assert.equal(links[1].styles['stroke-opacity'], 0);
        assert.equal(links[1].styles['stroke-width'], 0);
        assert.equal(links[1].styles['pointer-events'], 'none');
    }

    // Focusing and clearing focus in 2D must keep hidden edges at opacity 0.
    app._apply2DFocusState({ id: 'a' }, new Set(['a', 'b']), false);
    assert.equal(mainLinks[0].styles['stroke-opacity'], 0.55);
    assert.equal(mainLinks[1].styles['stroke-opacity'], 0);
    assert.equal(mainLinks[1].styles['pointer-events'], 'none');

    app._clear2DFocusState(false);
    assert.equal(mainLinks[0].styles['stroke-opacity'], 0.6);
    assert.equal(mainLinks[1].styles['stroke-opacity'], 0);
    assert.equal(mainLinks[1].styles['pointer-events'], 'none');
});

test('click-to-focus excludes hidden relationship types and updates in place when edge filters change', () => {
    const { app, context } = dashboard();
    const { graph, values, updates } = renderer(context);
    app._addGraphCosmos = () => {};
    let lastHudGroups = null;
    app._renderFocusHUD = (_node, groups) => { lastHudGroups = groups; };

    const data = {
        nodes: ['a', 'b', 'c'].map(id => ({ id, type: 'note' })),
        edges: [
            { source: 'a', target: 'b', relationship_type: 'contradicts' },
            { source: 'a', target: 'c', relationship_type: 'related' },
        ],
    };
    app.currentGraphData = data;
    app.use3DGraph = true;
    app.render3DGraph({ style: {}, addEventListener() {} }, data, 800, 600, false);
    const liveNodes = values.graphData.nodes;
    liveNodes.forEach(n => {
        n.__baseColor = '#123456';
        n.__mat = { opacity: 0.6, color: { set() {} } };
    });

    // Focus node 'a' with all relationships visible: both b and c are neighbors.
    app.setGraphFocus(liveNodes[0], false);
    assert(app._graphFocusNeighbors.has('b'));
    assert(app._graphFocusNeighbors.has('c'));
    assert.deepEqual(Object.keys(lastHudGroups).sort(), ['contradicts', 'related']);

    // While focused, show only 'contradicts': focus stays on 'a', 'c' dims out, no graphData call.
    updates.length = 0;
    app.soloGraphEdgeFilter('contradicts');
    assert.equal(app._graphFocusedNode.id, 'a');
    assert(!updates.includes('graphData'));
    assert(app._graphFocusNeighbors.has('b'));
    assert(!app._graphFocusNeighbors.has('c'));
    assert.deepEqual(Object.keys(lastHudGroups), ['contradicts']);
    assert.equal(liveNodes[1].__mat.opacity, 0.85);
    assert.equal(liveNodes[2].__mat.opacity, 0.12);
    assert.equal(alpha(values.linkColor({ source: 'a', target: 'c', relationship_type: 'related' })), 0);
    assert.equal(values.linkDirectionalParticles({ source: 'a', target: 'c', relationship_type: 'related' }), 0);
    assert.equal(alpha(values.linkColor({ source: 'a', target: 'b', relationship_type: 'contradicts' })), 0.55);
    assert.equal(values.linkDirectionalParticles({ source: 'a', target: 'b', relationship_type: 'contradicts' }), 3);
});

test('3D hover highlighting ignores edges hidden by relationship filter', () => {
    const { app, context } = dashboard();
    const { values } = renderer(context);
    app._addGraphCosmos = () => {};
    app.render3DGraph({ style: {}, addEventListener() {} }, graphData(), 800, 600, false);
    const nodes = ['a', 'b', 'c'].map(id => ({
        id,
        __baseColor: '#123456',
        __mat: { opacity: 0.6, color: { set() {} } },
    }));
    values.graphData = {
        nodes,
        links: [
            { source: { id: 'a' }, target: { id: 'b' }, relationship_type: 'contradicts' },
            { source: { id: 'a' }, target: { id: 'c' }, relationship_type: 'related' },
        ],
    };

    app.toggleGraphEdgeFilter('related');
    values.onNodeHover(nodes[0]);
    assert.equal(nodes[0].__mat.opacity, 0.6);
    assert.equal(nodes[1].__mat.opacity, 0.6);
    assert.equal(nodes[2].__mat.opacity, 0.1);
});

test('relationship filters compose with temporal-link toggle and update fullscreen edge counts', () => {
    const { app, context } = dashboard();
    const count = { textContent: '' };
    context.document.getElementById = id => id === 'graphFullscreenNodeCount' ? count : null;
    app.currentGraphData = graphData();
    app.use3DGraph = true;
    app.clearGraphFocus = () => {};

    // Default: time-only related edge hidden -> 2 edges (1 related, 1 fixes).
    app.applyGraphTypeFilter();
    assert.equal(count.textContent, '4 nodes, 2 edges');

    // Hide 'related': only 'fixes' remains visible.
    app.toggleGraphEdgeFilter('related');
    assert.equal(count.textContent, '4 nodes, 1 edges');

    // Enable temporal links while 'related' stays hidden: still 1 visible edge ('fixes').
    app.showGraphTemporalLinks = true;
    app.applyGraphTypeFilter();
    assert.equal(count.textContent, '4 nodes, 1 edges');

    // Restore all relationship types: now all 3 edges (including temporal) are visible.
    app.resetGraphEdgeFilter();
    assert.equal(count.textContent, '4 nodes, 3 edges');
});

test('relationship filter pills render all 6 types and keep normal and fullscreen bars synchronized', () => {
    const { app, context } = dashboard();
    const makeEl = (tag) => {
        const listeners = {};
        const classes = new Set();
        const attrs = {};
        const el = {
            tagName: tag.toUpperCase(),
            children: [],
            dataset: {},
            style: {},
            textContent: '',
            get className() { return [...classes].join(' '); },
            set className(val) {
                classes.clear();
                String(val || '').split(/\s+/).filter(Boolean).forEach(c => classes.add(c));
            },
            classList: {
                add: c => classes.add(c),
                remove: c => classes.delete(c),
                contains: c => classes.has(c),
                toggle: (c, force) => {
                    const on = force === undefined ? !classes.has(c) : Boolean(force);
                    if (on) classes.add(c); else classes.delete(c);
                    return on;
                },
            },
            setAttribute: (k, v) => { attrs[k] = String(v); },
            getAttribute: k => attrs[k],
            appendChild(child) { el.children.push(child); return child; },
            getBoundingClientRect() { return { left: 0, width: 10, bottom: 10 }; },
            addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
            dispatch(type, event = {}) { (listeners[type] || []).forEach(fn => fn(event)); },
            querySelector(sel) {
                if (sel === '.graph-edge-count') {
                    return el.children.find(c => c.classList && c.classList.contains('graph-edge-count')) || null;
                }
                return null;
            },
            querySelectorAll(sel) {
                if (sel === '.graph-edge-filter') {
                    return el.children.filter(c => c.classList && c.classList.contains('graph-edge-filter'));
                }
                return [];
            },
            set innerHTML(_v) { el.children = []; },
        };
        return el;
    };

    const mainBar = makeEl('div');
    const fsBar = makeEl('div');
    context.document.createElement = tag => makeEl(tag);
    context.document.createTextNode = text => ({ nodeType: 3, textContent: text });
    context.document.body = makeEl('body');
    context.document.getElementById = id => {
        if (id === 'graphEdgeFilterBar') return mainBar;
        if (id === 'graphFullscreenEdgeFilterBar') return fsBar;
        return null;
    };
    context.document.querySelectorAll = selector => {
        if (selector.includes('graphEdgeFilterBar')) {
            return [...mainBar.children, ...fsBar.children];
        }
        return [];
    };
    app.t = (_key, fallback, vars) => {
        if (!vars) return fallback;
        return fallback.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
    };
    app.apiCall = () => { throw new Error('relationship filter must stay client-side'); };
    app.currentGraphData = graphData();
    app._renderEdgeFilterPills();

    const rels = mainBar.children.map(btn => btn.dataset.rel);
    assert.deepEqual(rels, ['all', 'causes', 'fixes', 'contradicts', 'supports', 'follows', 'related']);
    assert.deepEqual(fsBar.children.map(btn => btn.dataset.rel), rels);

    const findBtn = (bar, rel) => bar.children.find(btn => btn.dataset.rel === rel);
    assert.equal(findBtn(mainBar, 'fixes').querySelector('.graph-edge-count').textContent, '1');
    assert.equal(findBtn(mainBar, 'related').querySelector('.graph-edge-count').textContent, '1');
    assert.equal(findBtn(mainBar, 'all').classList.contains('active'), true);

    // Shift-click 'contradicts' in fullscreen bar -> syncs both bars to solo 'contradicts'.
    findBtn(fsBar, 'contradicts').dispatch('click', { shiftKey: true });
    for (const bar of [mainBar, fsBar]) {
        assert.equal(findBtn(bar, 'all').classList.contains('active'), false);
        assert.equal(findBtn(bar, 'contradicts').classList.contains('active'), true);
        assert.equal(findBtn(bar, 'contradicts').getAttribute('aria-pressed'), 'true');
        assert.equal(findBtn(bar, 'related').classList.contains('active'), false);
        assert.equal(findBtn(bar, 'related').getAttribute('aria-pressed'), 'false');
    }

    // Repeated Shift-click and a browser double-click sequence still mean solo.
    findBtn(fsBar, 'contradicts').dispatch('click', { shiftKey: true });
    findBtn(mainBar, 'contradicts').dispatch('click');
    findBtn(mainBar, 'contradicts').dispatch('click');
    findBtn(mainBar, 'contradicts').dispatch('dblclick');
    for (const bar of [mainBar, fsBar]) {
        assert.deepEqual(
            bar.children.filter(btn => btn.classList.contains('active'))
                .map(btn => btn.dataset.rel),
            ['contradicts'],
        );
    }

    // Click 'All' in main bar -> both bars restore all 6 types.
    findBtn(mainBar, 'all').dispatch('click', {});
    for (const bar of [mainBar, fsBar]) {
        assert.equal(findBtn(bar, 'all').classList.contains('active'), true);
        assert.equal(findBtn(bar, 'related').classList.contains('active'), true);
    }

    // Toggling temporal links updates 'related' pill counts in both bars.
    app.showGraphTemporalLinks = true;
    app.applyGraphTypeFilter();
    assert.equal(findBtn(mainBar, 'related').querySelector('.graph-edge-count').textContent, '2');
    assert.equal(findBtn(fsBar, 'related').querySelector('.graph-edge-count').textContent, '2');

    // Hover uses the currently loaded catalog without rebuilding the graph.
    app.t = context.Dashboard.prototype.t;
    app.fallbackTranslations = JSON.parse(fs.readFileSync(
        'src/mcp_memory_service/web/static/i18n/en.json', 'utf8',
    ));
    app.translations = app.fallbackTranslations;
    findBtn(mainBar, 'related').dispatch('mouseenter');
    assert.equal(app._pillTip.textContent, '2 edges');
    app.translations = JSON.parse(fs.readFileSync(
        'src/mcp_memory_service/web/static/i18n/de.json', 'utf8',
    ));
    findBtn(fsBar, 'related').dispatch('mouseenter');
    assert.equal(app._pillTip.textContent, '2 Kanten');
    findBtn(mainBar, 'fixes').dispatch('mouseenter');
    assert.equal(app._pillTip.textContent, '1 Kante');

    // Part 2's node-type count tooltips retain their existing behavior.
    const nodePill = makeEl('button');
    nodePill.dataset.count = '4 nodes';
    app._showPillTip(nodePill);
    assert.equal(app._pillTip.textContent, '4 nodes');

    app.currentGraphData.edges.push(
        { source: 'a', target: 'c', relationship_type: 'shares_entity' },
        { source: 'b', target: 'd', relationship_type: 'derived_from' },
    );
    app.applyGraphTypeFilter();
    for (const bar of [mainBar, fsBar]) {
        assert.equal(findBtn(bar, 'related').querySelector('.graph-edge-count').textContent, '4');
        assert.equal(findBtn(bar, 'all').querySelector('.graph-edge-count').textContent, '5');
    }
});
