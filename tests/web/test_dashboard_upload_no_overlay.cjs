// Run with: node --test tests/web/test_dashboard_upload_no_overlay.cjs
// handleDocumentUpload() no longer covers the page with the loading overlay (#2009), and the
// overlay itself is gone from the dashboard (#2096):
// the island reports the transfer, the upload button is disabled while it runs, and a
// second trigger is ignored.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function dashboard() {
    const button = { disabled: false, textContent: '' };
    const label = { textContent: '' };
    const context = vm.createContext({
        console: { log() {}, warn() {}, error() {} },
        document: { getElementById: (id) => ({ uploadBtn: button, uploadBtnLabel: label })[id] || null, addEventListener() {}, querySelectorAll: () => [] },
        window: { addEventListener() {} },
        localStorage: { getItem: () => null },
    });
    vm.runInContext(fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8') + '\nthis.Dashboard = MemoryDashboard;', context);
    context.Dashboard.prototype.init = () => {};
    const app = new context.Dashboard();
    const island = { reports: [], cleared: [], report(id, entry) { this.reports.push([id, entry]); }, clear(id) { this.cleared.push(id); } };
    app.statusIsland = island;
    app.selectedFiles = [{ name: 'a.txt', size: 1, lastModified: 1 }];
    app.processingMode = 'individual';
    app.loadUploadHistory = async () => {};
    return { app, island, button, label, document: context.document };
}

test('the file picker still works when an upload replaces the drop zone contents', async () => {
    const { app, document } = dashboard();
    let opened = 0;
    let input;
    let browse;
    // Bubble events through the persistent parent even after its children change.
    function element(id, parent) {
        const listeners = {};
        return {
            id,
            closest(selector) { return selector === '#' + id ? this : null; },
            addEventListener(type, fn) { (listeners[type] ??= []).push(fn); },
            emit(type, target = this) {
                for (const fn of listeners[type] || []) fn({ target });
                parent?.emit(type, target);
            },
        };
    }
    const dropZone = element('dropZone');
    const content = {
        set innerHTML(html) {
            input = element('fileInput', dropZone);
            input.click = () => { opened++; };
            browse = html.includes('fileSelectBtn') ? element('fileSelectBtn', dropZone) : null;
        },
    };
    dropZone.querySelector = selector => ({ '.drop-zone-content': content, '#fileInput': input })[selector];
    document.querySelector = () => null;
    document.getElementById = id => ({ dropZone, fileInput: input, fileSelectBtn: browse })[id];
    content.innerHTML = '<button id="fileSelectBtn"></button>';
    app.uploadSingleDocument = async () => {};
    app.setupDocumentsEventListeners();
    browse.emit('click');
    assert.equal(opened, 1);
    input.files = app.selectedFiles;
    input.emit('change');
    await app.handleDocumentUpload();
    assert.ok(browse);
    browse.emit('click');
    assert.equal(opened, 2);
    input.files = [{ name: 'next.txt' }];
    input.emit('change');
    assert.equal(app.selectedFiles[0].name, 'next.txt');
});

test('an upload shows no overlay, disables the button and reports busy to the island', async () => {
    const { app, island, button } = dashboard();
    let release;
    let calls = 0;
    app.uploadSingleDocument = () => { calls += 1; return new Promise((resolve) => { release = resolve; }); };
    const first = app.handleDocumentUpload();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(button.disabled, true);
    app.updateUploadButton(); // e.g. a chunk slider change mid-upload
    assert.equal(button.disabled, true);
    assert.equal(island.reports[0][0], 'upload-batch');
    assert.equal(island.reports[0][1].state, 'busy');
    await app.handleDocumentUpload(); // second trigger while running
    assert.equal(calls, 1);
    release();
    await first;
    assert.ok(island.cleared.includes('upload-batch'));
    assert.equal(app._uploading, false);
});

test('the upload count goes to the label, so the button keeps its icon (#2219)', () => {
    const { app, button, label } = dashboard();
    button.textContent = 'icon and label'; // writing this replaces every child, icon included
    app.updateUploadButton();
    assert.equal(label.textContent, 'Upload & Ingest 1 file');
    assert.ok(!button.disabled);
    app.selectedFiles = [];
    app.updateUploadButton();
    assert.equal(label.textContent, 'Upload & Ingest');
    assert.equal(button.disabled, true);
    assert.equal(button.textContent, 'icon and label');
});

test('a failed upload reports the file error and releases the guard', async () => {
    const { app } = dashboard();
    const errors = [];
    app.uploadSingleDocument = async () => { throw new Error('boom'); };
    app._reportOperationError = (source) => errors.push(source);
    await app.handleDocumentUpload();
    assert.equal(errors.length, 1);
    assert.equal(app._uploading, false);
});

test('the full-page loading overlay is gone from the dashboard (#2096)', () => {
    const { app } = dashboard();
    assert.equal(typeof app.setLoading, 'undefined');
    assert.equal('isLoading' in app, false);
    const dir = 'src/mcp_memory_service/web/static/';
    const js = fs.readFileSync(dir + 'app.js', 'utf8');
    assert.doesNotMatch(js, /setLoading|isLoading|loadingOverlay/);
    assert.doesNotMatch(fs.readFileSync(dir + 'index.html', 'utf8'), /loadingOverlay|loading-overlay/);
    assert.doesNotMatch(fs.readFileSync(dir + 'style.css', 'utf8'), /loading-overlay/);
});
