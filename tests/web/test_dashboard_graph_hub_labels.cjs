// Run with: node --test tests/web/test_dashboard_graph_hub_labels.cjs
// Persistent labels for the biggest hubs in the 3D graph (#2294).
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function fakeThree() {
    class Object3D {
        constructor() {
            this.children = [];
            this.position = { x: 0, y: 0, z: 0 };
            this.scale = { x: 1, y: 1, z: 1, set(x, y, z) { this.x = x; this.y = y; this.z = z; } };
            this.visible = true;
        }
        add(child) { this.children.push(child); child.parent = this; }
    }
    class Sprite extends Object3D {
        constructor(material) {
            super();
            this.material = material;
            this.center = { x: 0.5, y: 0.5, set(x, y) { this.x = x; this.y = y; } };
        }
    }
    return {
        Group: class extends Object3D {},
        Sprite,
        SpriteMaterial: class { constructor(opts) { Object.assign(this, { opacity: 1 }, opts); } },
        CanvasTexture: class { constructor(canvas) { this.image = canvas; } },
        Color: class { constructor(hex) { this.hex = hex; } set(hex) { this.hex = hex; } },
        AdditiveBlending: 2,
    };
}

function fakeCanvas() {
    const canvas = { width: 300, height: 150, texts: [] };
    canvas.getContext = () => ({
        measureText: text => ({ width: text.length * 20 }),
        fillText: text => canvas.texts.push(text),
        createRadialGradient: () => ({ addColorStop() {} }),
        fillRect() {},
    });
    return canvas;
}

function dashboard({ storage } = {}) {
    const controls = [{ checked: true }, { checked: true }];
    const context = vm.createContext({
        console,
        document: {
            getElementById() { return null; },
            querySelectorAll(selector) {
                return selector === '[data-graph-hub-labels]' ? controls : [];
            },
            createElement: () => fakeCanvas(),
            addEventListener() {},
        },
        navigator: { userAgent: 'node-test' },
        window: { addEventListener() {}, THREE: fakeThree() },
        requestAnimationFrame() {},
        setTimeout,
        clearTimeout,
    });
    if (storage) context.localStorage = storage;
    vm.runInContext(
        fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8')
            + '\nthis.Dashboard = MemoryDashboard;',
        context,
    );
    const app = Object.create(context.Dashboard.prototype);
    app._graphFocusNeighbors = new Set();
    app.hiddenGraphEdgeTypes = new Set();
    app.showGraphHubLabels = app._loadGraphHubLabelsSetting();
    app._syncDegreeSlider = () => {};
    app._renderFocusHUD = () => {};
    app._apply2DFocusState = () => {};
    app._clear2DFocusState = () => {};
    app._removeFocusHUD = () => {};
    app._addGraphCosmos = () => {};
    return { app, context, controls };
}

function renderer(context) {
    const values = {};
    const graph = new Proxy({}, {
        get(_target, name) {
            return (...args) => {
                if (!args.length) return values[name];
                values[name] = args[0];
                return graph;
            };
        },
    });
    context.window.ForceGraph3D = () => () => graph;
    return { graph, values };
}

function storage(initial = {}) {
    const store = new Map(Object.entries(initial));
    return {
        store,
        getItem: key => (store.has(key) ? store.get(key) : null),
        setItem: (key, value) => store.set(key, String(value)),
    };
}

// Ten hubs h0..h9 with 100..10 connections, each with two leaves of its own
// that share a topic tag; every node also carries the tag 'everywhere'.
function hubData() {
    const nodes = [];
    const edges = [];
    for (let i = 0; i < 10; i++) {
        nodes.push({
            id: `h${i}`, type: i === 0 ? 'decision' : 'note', connections: 100 - i * 10,
            content: `hub ${i}`, tags: ['everywhere'],
        });
        for (const leaf of ['x', 'y']) {
            const id = `h${i}${leaf}`;
            nodes.push({ id, type: 'note', connections: 1, content: id, tags: ['everywhere', `topic${i}`] });
            edges.push({ source: `h${i}`, target: id, relationship_type: i === 1 ? 'causes' : 'related' });
            edges.push({ source: id, target: `h${i}`, relationship_type: i === 1 ? 'causes' : 'related' });
        }
    }
    return { nodes, edges };
}

function render(app, context, data) {
    const { values } = renderer(context);
    app.currentGraphData = data;
    app.use3DGraph = true;
    app.render3DGraph({ style: {}, addEventListener() {} }, data, 800, 600, false);
    return values;
}

// Build every node's 3D object the way 3d-force-graph does on a data change.
function build(values) {
    return values.graphData.nodes.map(node => ({ node, obj: values.nodeThreeObject(node) }));
}

function labelsOf(values) {
    return Object.fromEntries(values.graphData.nodes
        .filter(n => n.__hubLabel).map(n => [n.id, n.__hubLabel]));
}

test('the eight most connected nodes get a label from their neighbourhood tags', () => {
    const { app, context } = dashboard();
    const values = render(app, context, hubData());
    const labels = labelsOf(values);
    assert.deepEqual(Object.keys(labels).sort(), ['h0', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7']);
    // 'everywhere' is on every loaded node, so the neighbours' topic wins.
    assert.equal(labels.h0, 'topic0');
    assert.equal(labels.h7, 'topic7');
});

test('hub objects carry a camera-facing text sprite; other nodes stay plain glows', () => {
    const { app, context } = dashboard();
    const values = render(app, context, hubData());
    const built = build(values);
    const hub = built.find(b => b.node.id === 'h0');
    const leaf = built.find(b => b.node.id === 'h0x');
    const label = hub.node.__hubLabelSprite;
    assert.equal(hub.obj.children.length, 2);
    assert.equal(hub.obj.children[1], label);
    assert.equal(label.visible, true);
    assert.equal(label.material.map.image.texts[0], 'topic0');
    assert.equal(label.material.sizeAttenuation, false);
    assert.equal(label.material.depthTest, false);
    assert.equal(leaf.obj.children.length, 0);
    assert.equal(leaf.node.__hubLabelSprite, undefined);
});

test('labels fade with their node on focus and come back when it clears', () => {
    const { app, context } = dashboard();
    const values = render(app, context, hubData());
    const built = build(values);
    app.graph3d_main = { graphData: () => values.graphData, linkColor: () => app.graph3d_main,
        linkWidth: () => app.graph3d_main, linkDirectionalParticles: () => app.graph3d_main };
    const node = id => built.find(b => b.node.id === id).node;
    const opacity = id => {
        const label = node(id).__hubLabelSprite;
        label.onBeforeRender();
        return label.material.opacity;
    };
    assert.equal(opacity('h0'), 1);

    app.setGraphFocus(node('h0'), false);
    assert.equal(opacity('h0'), 1);
    assert(opacity('h1') < 0.25, 'a hub outside the focus set fades');

    app.clearGraphFocus(false);
    assert.equal(opacity('h1'), 1);
});

test('a hub hidden by a type pill or the degree slider loses its label to nobody', () => {
    const { app, context } = dashboard();
    const data = hubData();
    // h9 (not a top-8 hub) links to every other hub, so it is the only node
    // left at a minimum degree of 4.
    for (let i = 0; i < 9; i++) data.edges.push({ source: 'h9', target: `h${i}` });
    const values = render(app, context, data);
    app.currentGraphData = data;
    // The renderer draws a node, and with it its label, only while this holds.
    const drawn = () => values.graphData.nodes.filter(n => values.nodeVisibility(n));
    const labelled = () => drawn().filter(n => n.__hubLabel).map(n => n.id).sort().join();

    app.toggleGraphTypeFilter('decision'); // h0 is the only decision
    assert.equal(drawn().some(n => n.id === 'h0'), false);
    assert.equal(labelled(), 'h1,h2,h3,h4,h5,h6,h7', 'the ninth hub does not take the free label');

    app.toggleGraphTypeFilter('decision');
    app.handleGraphDegreeChange({ target: { value: '4' } }); // the top-8 hubs have 3 neighbours each
    assert.equal(drawn().map(n => n.id).join(), 'h9');
    assert.equal(labelled(), '');

    app.handleGraphDegreeChange({ target: { value: '1' } });
    assert.equal(labelsOf(values).h0, 'topic0');
    assert.equal(labelled(), 'h0,h1,h2,h3,h4,h5,h6,h7');
});

test('a hub whose edges are all hidden by the relationship filter loses its label', () => {
    const { app, context } = dashboard();
    const store = storage();
    context.localStorage = store;
    const values = render(app, context, hubData());
    build(values);
    app.graph3d_main = new Proxy({}, {
        get(_target, name) {
            if (name === 'graphData') return () => values.graphData;
            return () => app.graph3d_main;
        },
    });
    const label = id => values.graphData.nodes.find(n => n.id === id).__hubLabelSprite;

    app.toggleGraphEdgeFilter('causes'); // h1 only has 'causes' edges
    assert.equal(label('h1').visible, false);
    assert.equal(label('h0').visible, true);

    app.toggleGraphEdgeFilter('causes');
    assert.equal(label('h1').visible, true);

    // A hub created while its edges are hidden starts without its label.
    app.toggleGraphEdgeFilter('causes');
    const again = render(app, context, hubData());
    const built = build(again);
    assert.equal(built.find(b => b.node.id === 'h1').node.__hubLabelSprite.visible, false);
    assert.equal(built.find(b => b.node.id === 'h2').node.__hubLabelSprite.visible, true);
});

test('the toggle hides every label, syncs both checkboxes and persists', () => {
    const store = storage();
    const { app, context, controls } = dashboard({ storage: store });
    const values = render(app, context, hubData());
    build(values);
    app.graph3d_main = { graphData: () => values.graphData };
    const shown = v => v.graphData.nodes
        .filter(n => n.__hubLabelSprite && n.__hubLabelSprite.visible).length;
    assert.equal(shown(values), 8);

    app.handleGraphHubLabelsChange({ target: { checked: false } });
    assert.equal(shown(values), 0);
    assert(controls.every(c => c.checked === false));
    assert.equal(store.store.get('memoryDashboardGraphHubLabels'), 'off');

    // A graph built while the toggle is off starts without labels, and the
    // toggle reaches the renderer that replaced the first one.
    const later = render(app, context, hubData());
    build(later);
    assert.equal(shown(later), 0);
    app.handleGraphHubLabelsChange({ target: { checked: true } });
    assert.equal(shown(later), 8);
    assert.equal(store.store.get('memoryDashboardGraphHubLabels'), 'on');
});

test('the toggle defaults on and survives missing or failing storage', () => {
    assert.equal(dashboard().app.showGraphHubLabels, true);
    assert.equal(dashboard({ storage: storage() }).app.showGraphHubLabels, true);
    assert.equal(
        dashboard({ storage: storage({ memoryDashboardGraphHubLabels: 'off' }) }).app.showGraphHubLabels,
        false,
    );
    const broken = {
        getItem() { throw new Error('storage is disabled'); },
        setItem() { throw new Error('storage is disabled'); },
    };
    const { app } = dashboard({ storage: broken });
    assert.equal(app.showGraphHubLabels, true);
    assert.doesNotThrow(() => app.handleGraphHubLabelsChange({ target: { checked: false } }));
    assert.equal(app.showGraphHubLabels, false);
});

test('label text: shared tags skipped, no duplicate landmarks, content fallback', () => {
    const { app } = dashboard();
    const nodes = [
        { id: 'a', connections: 9, tags: ['common', 'storage'], content: 'a' },
        { id: 'b', connections: 8, tags: ['common', 'storage', 'sync'], content: 'b' },
        { id: 'c', connections: 7, tags: ['common'], content: '  A   long\ncontent preview that goes on' },
        { id: 'd', connections: 6, tags: [], content: 'short' },
        { id: 'e', connections: 5, content: 'no tags field' },
        { id: 'f', connections: 4, tags: 'not-an-array', content: '' },
    ];
    const labels = app._graphHubLabels(nodes, [
        { source: 'a', target: 'b' }, { source: 'b', target: 'a' },
    ]);
    // 'common' is on 3 of 6 nodes: not more than half, so it is a real tag.
    assert.equal(labels.get('a'), 'common');
    assert.equal(labels.get('b'), 'storage', 'a smaller hub skips the tag a bigger one shows');
    assert.equal(labels.get('c'), 'A long content preview t...');
    assert.equal(labels.get('d'), 'short');
    assert.equal(labels.get('e'), 'no tags field');
    assert.equal(labels.has('f'), false, 'nothing to show: no label');

    nodes.push({ id: 'g', connections: 1, tags: ['common'], content: 'g' });
    const moreCommon = app._graphHubLabels(nodes, []);
    assert.equal(moreCommon.get('a'), 'storage', 'a tag on more than half the nodes is skipped');
    assert.equal(moreCommon.get('c'), 'A long content preview t...');
});

test('long tags are cut like the content fallback and still never repeat', () => {
    const { app } = dashboard();
    const file = 'source_file:Quarterly-Planning-Notes-and-Retrospective-2026-final-v3.pdf';
    const other = 'source_file:Quarterly-Planning-Budget-2027.pdf'; // same first 24 chars
    const nodes = [
        { id: 'doc', connections: 9, tags: [file], content: 'chunk 1' },
        { id: 'doc2', connections: 1, tags: [file], content: 'chunk 2' },
        { id: 'budget', connections: 8, tags: [other, 'budget'], content: 'b' },
        ...['p', 'q', 'r', 's', 't'].map(id => ({ id, connections: 1, tags: [`own-${id}`], content: id })),
    ];
    const labels = app._graphHubLabels(nodes, [{ source: 'doc', target: 'doc2' }]);
    assert.equal(labels.get('doc'), 'source_file:Quarterly-Pl...');
    assert.equal(labels.get('doc').length, 27);
    // The second tag would cut to the same text, so the hub takes its next tag.
    assert.equal(labels.get('budget'), 'budget');
    assert(Array.from(labels.values()).every(text => text.length <= 27));

    // Whitespace in a tag collapses before the cut, like the content fallback.
    const spaced = app._graphHubLabels([
        { id: 'x', connections: 2, tags: ['  a\n  b  '] },
        { id: 'y', connections: 1, tags: [] },
    ], []);
    assert.equal(spaced.get('x'), 'a b');
});

test('a content fallback that matches a bigger hub label is left out', () => {
    const { app } = dashboard();
    const labels = app._graphHubLabels([
        { id: 'a', connections: 9, tags: [], content: 'Meeting notes: weekly sync with the storage team' },
        { id: 'b', connections: 8, tags: [], content: 'Meeting notes: weekly sync with the dashboard team' },
        { id: 'c', connections: 7, tags: ['meeting'], content: 'c' },
        { id: 'd', connections: 6, tags: [], content: 'meeting' },
        { id: 'e', connections: 5, tags: [], content: 'Release checklist' },
    ], []);
    assert.equal(labels.get('a'), 'Meeting notes: weekly sy...');
    assert.equal(labels.has('b'), false, 'same cut content as a bigger hub');
    assert.equal(labels.get('c'), 'meeting');
    assert.equal(labels.has('d'), false, 'content equal to a bigger hub tag label');
    assert.equal(labels.get('e'), 'Release checklist');
    const texts = Array.from(labels.values());
    assert.equal(new Set(texts).size, texts.length);
});

test('a content fallback equal to a skipped common tag is still shown', () => {
    const { app } = dashboard();
    // 'storage' is on 3 of 4 nodes, so it is skipped as a tag; hub a's content
    // is the same word, and no other hub shows it.
    const labels = app._graphHubLabels([
        { id: 'a', connections: 9, tags: ['storage'], content: 'storage' },
        { id: 'b', connections: 8, tags: ['storage', 'sync'], content: 'b' },
        { id: 'c', connections: 7, tags: ['storage'], content: 'storage' },
        { id: 'd', connections: 6, tags: [], content: 'd' },
    ], []);
    assert.equal(labels.get('a'), 'storage');
    assert.equal(labels.get('b'), 'sync');
    assert.equal(labels.has('c'), false, 'a repeat of a shown label is still left out');
    assert.equal(labels.get('d'), 'd');
});

test('fewer nodes than labels and an empty graph are handled', () => {
    const { app } = dashboard();
    assert.equal(app._graphHubLabels([], []).size, 0);
    const two = app._graphHubLabels([
        { id: 'a', connections: 2, tags: ['x'] },
        { id: 'b', connections: 2, tags: ['y'] },
    ], []);
    assert.equal(JSON.stringify([...two.entries()]), '[["a","x"],["b","y"]]');
});
