const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function dashboard() {
    const modal = {
        style: {},
        addEventListener() {},
        querySelector() { return this; },
    };
    const context = vm.createContext({
        document: {
            getElementById: () => modal,
            createElement: () => modal,
            body: { appendChild() {} },
            addEventListener() {},
        },
        window: { addEventListener() {} },
        navigator: { userAgent: 'node-test' },
        setTimeout() {},
    });
    const source = fs.readFileSync('src/mcp_memory_service/web/static/app.js', 'utf8');
    vm.runInContext(source + '\nthis.Dashboard = MemoryDashboard;', context);
    const app = Object.create(context.Dashboard.prototype);
    return { app, modal };
}

test('document chunks render page labels as text and omit missing pages', () => {
    const { app, modal } = dashboard();
    app.showDocumentChunks({
        source_file: 'notes.pdf',
        memories: ['<b>A&B</b>', 12, null].map(page => ({ content: 'text', metadata: { page } })),
    });

    assert.match(modal.innerHTML, /Page &lt;b&gt;A&amp;B&lt;\/b&gt;/);
    assert.doesNotMatch(modal.innerHTML, /<b>/);
    assert.match(modal.innerHTML, /Page 12/);
    assert.equal(modal.innerHTML.match(/Page /g).length, 2);
});

test('document viewer renders page and chunk metadata as text', async () => {
    const { app, modal } = dashboard();
    app.setCountedText = () => {};
    const chunk = { content: 'text', content_hash: 'abc', tags: [] };
    app.apiCall = async () => ({
        status: 'success', filename: 'notes.pdf', total_found: 2,
        memories: [
            { ...chunk, page: '<b>A&B</b>', chunk_index: '<i>index</i>' },
            { ...chunk, page: 12, chunk_index: 4 },
        ],
    });
    await app.viewDocumentMemory('notes');
    assert.match(modal.innerHTML, /Page &lt;b&gt;A&amp;B&lt;\/b&gt;/);
    assert.doesNotMatch(modal.innerHTML, /<b>|<i>/);
    assert.match(modal.innerHTML, /Chunk 1 /);
    assert.match(modal.innerHTML, /Chunk 5 .*Page 12/);
});

test('recent cards open their own memories after a document group', () => {
    const { app, modal } = dashboard();
    const cards = [new EventTarget(), new EventTarget()];
    modal.querySelectorAll = selector => selector === '.memory-card' ? cards : [];
    const opened = [];
    app.handleMemoryClick = memory => opened.push(memory.content_hash);
    const alpha = { content_hash: 'a', created_at: 3, content: 'Alpha', tags: [] };
    const bravo = { ...alpha, content_hash: 'b', created_at: 1, content: 'Bravo' };
    const doc = {
        content_hash: 'c', created_at: 4, content: 'Notes', tags: ['project'],
        metadata: { upload_id: 'u', source_file: 'notes.txt' },
    };
    app.renderRecentMemories([bravo, doc, alpha]);
    for (const card of cards) card.dispatchEvent(new Event('click'));
    assert.deepEqual(opened, ['a', 'b']);
});

test('document cards combine custom tags across chunks, including untagged chunks', () => {
    const { app } = dashboard();
    const chunk = { content: 'Notes', metadata: { upload_id: 'u', source_file: 'notes.txt' } };
    const [group] = app.groupMemoriesByUpload([
        { ...chunk, content_hash: 'a', tags: ['upload_id:u', 'agenda', 'venue'] },
        { ...chunk, content_hash: 'b', tags: ['venue', 'project'] },
        { ...chunk, content_hash: 'c', tags: [] },
    ]);
    assert.deepEqual([...group.tags], ['upload_id:u', 'agenda', 'venue', 'project']);
    const html = app.renderDocumentGroup(group);
    for (const tag of ['agenda', 'venue', 'project']) assert.ok(html.includes(`>${tag}</span>`));
    assert.doesNotMatch(html, /upload_id:u/);
});
