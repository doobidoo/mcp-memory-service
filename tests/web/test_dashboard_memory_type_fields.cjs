// Run with: node --test tests/web/test_dashboard_memory_type_fields.cjs
// #2165: the document upload form and the add/edit memory modal each have their own
// Memory Type select. The page is built from the real index.html, and getElementById
// returns the first element with an id, as a browser does, so a duplicate id makes the
// modal read and write the upload select.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const HTML = fs.readFileSync('src/mcp_memory_service/web/static/index.html', 'utf8');

function element(tag, id, body, position) {
    const options = tag === 'select'
        ? [...body.matchAll(/<option\b[^>]*\bvalue="([^"]*)"/g)].map(m => m[1])
        : null;
    let value = options ? (options[0] ?? '') : '';
    return {
        tagName: tag.toUpperCase(),
        id,
        position,
        options,
        get value() { return value; },
        // A select only takes a value that one of its options has, as in a browser.
        set value(v) { value = options ? (options.includes(String(v)) ? String(v) : '') : String(v); },
        disabled: false,
        textContent: '',
        innerHTML: '',
        classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
        addEventListener() {},
        querySelector: () => null,
        querySelectorAll: () => [],
        focus() {},
        click() {},
    };
}

// Every element with an id in the real page, in document order.
function page() {
    const elements = [];
    for (const m of HTML.matchAll(/<([a-zA-Z][\w-]*)\b[^>]*?\bid="([^"]+)"[^>]*>/g)) {
        const [tag, id] = [m[1].toLowerCase(), m[2]];
        let body = '';
        if (tag === 'select') {
            const end = HTML.indexOf('</select>', m.index);
            body = HTML.slice(m.index, end);
        }
        elements.push(element(tag, id, body, m.index));
    }
    return elements;
}

function dashboard() {
    const elements = page();
    const byId = id => elements.find(el => el.id === id) || null;
    const context = vm.createContext({
        console: { log() {}, warn() {}, error() {} },
        document: { getElementById: byId, addEventListener() {}, querySelector: () => null, querySelectorAll: () => [] },
        navigator: { userAgent: 'node-test' },
        window: { addEventListener() {} },
        localStorage: { getItem: () => null },
        setTimeout: () => 0,
    });
    vm.runInContext(fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8') + '\nthis.Dashboard = MemoryDashboard;', context);
    const app = Object.create(context.Dashboard.prototype);
    app.t = (_key, fallback) => fallback;
    app.showToast = () => {};
    app.closeModal = () => {};
    app.openModal = () => {};
    app.resetAddMemoryModal = () => {};
    app.setTranslatedText = () => {};
    app.editingMemory = null;
    app.currentView = '';

    // The selects the user sees: one in the Documents upload form, one inside the add/edit modal.
    const modalStart = HTML.indexOf('id="addMemoryModal"');
    assert.ok(modalStart > 0, 'index.html has the add memory modal');
    const selects = elements.filter(el => el.tagName === 'SELECT');
    const modalType = selects.find(el => el.position > modalStart && el.options.includes('idea'));
    const uploadType = selects.find(el => el.position < modalStart && el.options.includes('document'));
    assert.ok(modalType, 'the modal has a Type select');
    assert.ok(uploadType, 'the upload form has a Memory Type select');
    return { app, modalType, uploadType, elements, byId };
}

test('the upload form and the memory modal have different Memory Type ids', () => {
    const { modalType, uploadType, elements } = dashboard();
    assert.notEqual(modalType.id, uploadType.id);
    for (const el of [modalType, uploadType]) {
        assert.equal(elements.filter(other => other.id === el.id).length, 1, `id "${el.id}" is unique`);
    }
});

test('creating a memory saves the Type chosen in the modal, not the upload type', async () => {
    const { app, modalType, uploadType, byId } = dashboard();
    const calls = [];
    app.apiCall = async (path, method, payload) => { calls.push({ path, method, payload }); return { success: true }; };
    uploadType.value = 'reference';
    modalType.value = 'code';
    byId('memoryContent').value = 'A copper kite hangs beside the workshop window.';
    byId('memoryTags').value = 'kite';
    await app.handleSaveMemory();
    assert.equal(calls.length, 1);
    assert.equal(calls[0].method, 'POST');
    assert.equal(calls[0].payload.memory_type, 'code');
});

test('editing a memory preselects and saves its stored Type in the modal', async () => {
    const { app, modalType, uploadType } = dashboard();
    const calls = [];
    app.apiCall = async (path, method, payload) => { calls.push({ path, method, payload }); return { success: true, content_hash: 'h2' }; };
    uploadType.value = 'document';
    app.editMemory({ content: 'An idea about kites', tags: ['kite'], memory_type: 'idea', content_hash: 'h1' });
    assert.equal(modalType.value, 'idea');
    assert.equal(uploadType.value, 'document');
    await app.handleSaveMemory();
    assert.equal(calls.length, 1);
    assert.equal(calls[0].payload.memory_type, 'idea');
});

test('a document upload uses the Memory Type from the upload form', async () => {
    const { app, modalType, uploadType } = dashboard();
    app.setupDocumentsEventListeners();
    const configs = [];
    app.statusIsland = null;
    app._clearOperationError = () => {};
    app.updateUploadButton = () => {};
    app.loadUploadHistory = async () => {};
    app.setupDocumentsEventListeners = () => {};
    app.selectedFiles = [{ name: 'a.txt', size: 1, lastModified: 1 }];
    app.processingMode = 'individual';
    app.uploadSingleDocument = async (_file, config) => { configs.push(config); };
    uploadType.value = 'reference';
    modalType.value = 'code';
    await app.handleDocumentUpload();
    assert.equal(configs.length, 1);
    assert.equal(configs[0].memory_type, 'reference');
});
