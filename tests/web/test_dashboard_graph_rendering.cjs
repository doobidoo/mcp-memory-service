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
