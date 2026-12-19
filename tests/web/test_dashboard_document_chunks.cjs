const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

test('document chunks render page labels as text and omit missing pages', () => {
    const modal = {
        addEventListener() {},
        querySelector() { return this; },
    };
    const context = vm.createContext({
        document: {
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
    app.showDocumentChunks({
        source_file: 'notes.pdf',
        memories: ['<b>A&B</b>', 12, null].map(page => ({ content: 'text', metadata: { page } })),
    });

    assert.match(modal.innerHTML, /Page &lt;b&gt;A&amp;B&lt;\/b&gt;/);
    assert.doesNotMatch(modal.innerHTML, /<b>/);
    assert.match(modal.innerHTML, /Page 12/);
    assert.equal(modal.innerHTML.match(/Page /g).length, 2);
});
