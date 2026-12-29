import { test } from 'node:test'
import assert from 'node:assert/strict'
import http from 'node:http'

import { _internal } from '../memory-plugin.js'

const { inboxStateKey, normalizeStores, postHarvest, searchInboxMemories, searchMemories, storeMemoryHttp } = _internal

function configFor(endpoint, memoryService = {}) {
  return {
    memoryService: {
      endpoint,
      apiKey: 'test-key',
      timeoutMs: 2000,
      allowSelfSignedCerts: false,
      ...normalizeStores(memoryService),
    },
  }
}

async function withServer(handler, run) {
  const requests = []
  const server = http.createServer(async (req, res) => {
    let body = ''
    for await (const chunk of req) body += chunk
    requests.push({ url: req.url, body: JSON.parse(body || '{}') })
    res.setHeader('Content-Type', 'application/json')
    handler(req, res)
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  try {
    return await run(`http://127.0.0.1:${server.address().port}`, requests)
  } finally {
    await new Promise((resolve) => server.close(resolve))
  }
}

function captureWarn(fn) {
  const original = console.warn
  const warnings = []
  console.warn = (...args) => warnings.push(args.join(' '))
  try { return { result: fn(), warnings } } finally { console.warn = original }
}

test('store config defaults keep default-store behavior', () => {
  assert.deepEqual(normalizeStores({}), { writeStore: 'default', readStores: ['default'] })
  assert.deepEqual(normalizeStores({ writeStore: 'opencode' }),
    { writeStore: 'opencode', readStores: ['default', 'opencode'] })
})

test('invalid writeStore disables capture with a warning instead of using default', async () => {
  for (const writeStore of ['', 'all']) {
    const { result, warnings } = captureWarn(() => normalizeStores({ writeStore }))
    assert.deepEqual(result, { writeStore: null, readStores: ['default'] })
    assert.ok(warnings.some((w) => /Invalid writeStore.*skipping capture/.test(w)), warnings.join(' | '))
  }
  // "all" is not a supported readStore either; invalid readStores fall back with a warning.
  const { result, warnings } = captureWarn(
    () => normalizeStores({ writeStore: 'opencode', readStores: ['all'] }))
  assert.deepEqual(result, { writeStore: 'opencode', readStores: ['default', 'opencode'] })
  assert.ok(warnings.some((w) => /Invalid readStores/.test(w)), warnings.join(' | '))

  await withServer((req, res) => {
    res.end(JSON.stringify({ success: true, content_hash: 'h2' }))
  }, async (endpoint, requests) => {
    const original = console.warn
    console.warn = () => {}
    let config
    try { config = configFor(endpoint, { writeStore: 'all' }) } finally { console.warn = original }
    await assert.rejects(storeMemoryHttp(config, 'hello', ['auto-capture'], 'note'),
      /Invalid writeStore.*skipping capture/)
    assert.equal(requests.length, 0, 'no write may reach the server, least of all the default store')
  })
})

test('search skips a store only on 403, other errors surface', async () => {
  let defaultStatus = 403
  const seen = []
  const server = http.createServer(async (req, res) => {
    let body = ''
    for await (const chunk of req) body += chunk
    const store = JSON.parse(body || '{}').store
    seen.push(store)
    res.setHeader('Content-Type', 'application/json')
    if (store === 'default' && defaultStatus) {
      res.statusCode = defaultStatus
      res.end(JSON.stringify({ detail: 'nope' }))
      return
    }
    res.end(JSON.stringify({ results: [
      { memory: { content: 'private fact', content_hash: 'h1', tags: [] } },
    ] }))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  try {
    const config = configFor(`http://127.0.0.1:${server.address().port}`, { writeStore: 'opencode' })
    const memories = await searchMemories(config, 'fact', [], 5)
    assert.equal(memories.length, 1)
    assert.deepEqual(seen, ['default', 'opencode'])
    defaultStatus = 500
    await assert.rejects(searchMemories(config, 'fact', [], 5), /500/)
  } finally {
    await new Promise((resolve) => server.close(resolve))
  }
})

test('inbox search skips a store only on 403, other errors surface', async () => {
  const config = {
    memoryService: { ...normalizeStores({ writeStore: 'opencode' }) },
    inbox: { tags: ['inbox'], maxItems: 5, agentId: null },
  }
  const since = new Date(Date.now() - 60_000)
  const forbidden = async (cfg, pathname, init) => {
    if (JSON.parse(init.body).store === 'default') {
      const error = new Error('403 Forbidden')
      error.status = 403
      throw error
    }
    return { results: [] }
  }
  assert.deepEqual((await searchInboxMemories(config, since, new Date(), forbidden)).memories, [])
  const broken = async () => {
    const error = new Error('500 Internal Server Error')
    error.status = 500
    throw error
  }
  await assert.rejects(searchInboxMemories(config, since, new Date(), broken), /500/)
})

test('a refusal from every store is an error, so the inbox marker does not advance', async () => {
  const refuse = async () => {
    const error = new Error('403 Forbidden')
    error.status = 403
    throw error
  }
  const since = new Date(Date.now() - 60_000)
  for (const memoryService of [{}, { writeStore: 'opencode' }]) {
    const config = {
      memoryService: normalizeStores(memoryService),
      inbox: { tags: ['inbox'], maxItems: 5, agentId: null },
    }
    await assert.rejects(searchInboxMemories(config, since, new Date(), refuse), /403/)
  }
  await withServer((req, res) => { res.statusCode = 403; res.end('{}') }, async (endpoint) => {
    await assert.rejects(searchMemories(configFor(endpoint, { writeStore: 'opencode' }), 'q', [], 2), /403/)
  })
})

test('capture writes to writeStore and search reads every readStore', async () => {
  await withServer((req, res) => {
    if (req.url === '/api/search') {
      res.end(JSON.stringify({ results: [
        { memory: { content: 'shared fact', content_hash: 'h1', tags: [] } },
      ] }))
    } else {
      res.end(JSON.stringify({ success: true, content_hash: 'h2' }))
    }
  }, async (endpoint, requests) => {
    const config = configFor(endpoint, { writeStore: 'opencode' })
    await storeMemoryHttp(config, 'hello', ['auto-capture'], 'note')
    const memories = await searchMemories(config, 'fact', [], 5)
    const writes = requests.filter((r) => r.url === '/api/memories')
    assert.equal(writes[0].body.store, 'opencode')
    const searches = requests.filter((r) => r.url === '/api/search')
    assert.deepEqual(searches.map((r) => r.body.store), ['default', 'opencode'])
    assert.equal(memories.length, 1)
  })
})

test('merged searches rank before applying the limit, with and without tags', async () => {
  const hit = (content, similarity_score) => ({ memory: { content, content_hash: content, tags: ['proj'] }, similarity_score })
  const byStore = { default: [hit('a', 0.2), hit('b', 0.3)], opencode: [hit('c', 0.9)] }
  const server = http.createServer(async (req, res) => {
    let body = ''
    for await (const chunk of req) body += chunk
    res.setHeader('Content-Type', 'application/json')
    res.end(JSON.stringify({ results: byStore[JSON.parse(body).store] }))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  try {
    const endpoint = `http://127.0.0.1:${server.address().port}`
    const merged = configFor(endpoint, { writeStore: 'opencode' })
    for (const tags of [['proj'], []]) {
      assert.deepEqual((await searchMemories(merged, 'q', tags, 2)).map((m) => m.content), ['c', 'b'])
    }
    // One store: keep the server's order, it may have reranked.
    assert.deepEqual((await searchMemories(configFor(endpoint), 'q', [], 2)).map((m) => m.content), ['a', 'b'])
  } finally {
    await new Promise((resolve) => server.close(resolve))
  }
})

test('private harvest needs explicit store support, default keeps the legacy path', async () => {
  let support = 'true'
  await withServer((req, res) => {
    res.end(JSON.stringify(req.method === 'GET' ? { store: support } : { results: [] }))
  }, async (endpoint, requests) => {
    await assert.rejects(postHarvest(configFor(endpoint, { writeStore: 'all' }), {}))
    assert.equal(requests.length, 0)
    const config = configFor(endpoint, { writeStore: 'opencode' })
    await assert.rejects(postHarvest(config, {}), /harvest.*store/i)
    assert.deepEqual(requests.map(r => r.url), ['/api/harvest/capabilities'])
    support = true
    await postHarvest(config, { dry_run: false })
    assert.deepEqual(requests[2], {
      url: '/api/harvest/scoped', body: { dry_run: false, store: 'opencode' },
    })
    await postHarvest(configFor(endpoint), {})
    assert.deepEqual(requests.slice(3), [{ url: '/api/harvest', body: {} }])
  })
})

test('private harvest shares one timeout across the probe and POST', async () => {
  await withServer((req, res) => {
    const reply = req.method === 'GET' ? { store: true } : { results: [] }
    setTimeout(() => res.end(JSON.stringify(reply)), 300)
  }, async (endpoint, requests) => {
    const config = configFor(endpoint, { writeStore: 'opencode' })
    config.memoryService.timeoutMs = 450
    await assert.rejects(postHarvest(config, {}), { name: 'AbortError' })
    assert.deepEqual(requests.map(r => r.url), ['/api/harvest/capabilities', '/api/harvest/scoped'])
  })
})

test('an old server never receives a private harvest POST', async () => {
  await withServer((req, res) => {
    res.writeHead(404)
    res.end()
  }, async (endpoint, requests) => {
    await assert.rejects(postHarvest(configFor(endpoint, { writeStore: 'opencode' }), {}))
    assert.deepEqual(requests.map(r => r.url), ['/api/harvest/capabilities'])
  })
})

test('each set of readStores has its own inbox marker, the default set keeps its key', () => {
  const original = inboxStateKey(configFor('http://localhost:8000'))
  assert.ok(!original.includes('readStores'), 'existing markers stay valid')
  const both = inboxStateKey(configFor('http://localhost:8000', { readStores: ['default', 'opencode'] }))
  assert.notEqual(both, original)
  assert.equal(inboxStateKey(configFor('http://localhost:8000', { readStores: ['opencode', 'default'] })), both)
})
