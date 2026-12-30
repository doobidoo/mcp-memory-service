/**
 * OpenCode storeMemoryHttp write_origin regression test (#2483).
 */

import { test } from "node:test"
import assert from "node:assert/strict"
import http from "node:http"

import { _internal } from "../memory-plugin.js"

test("storeMemoryHttp stamps write_origin=harvest and prevents override to direct", async (t) => {
  const requests = []
  const server = http.createServer((req, res) => {
    let raw = ""
    req.on("data", (chunk) => { raw += chunk })
    req.on("end", () => {
      requests.push({ method: req.method, url: req.url, body: JSON.parse(raw) })
      res.setHeader("Content-Type", "application/json")
      res.end(JSON.stringify({ success: true, content_hash: "abc123" }))
    })
  })
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve))
  t.after(() => server.close())

  const addr = server.address()
  const config = {
    memoryService: {
      endpoint: `http://127.0.0.1:${addr.port}`,
      apiKey: "",
      allowSelfSignedCerts: false,
      timeoutMs: 5000,
    },
  }

  await _internal.storeMemoryHttp(config, "Auto-captured decision", ["opencode"], "decision")
  await _internal.storeMemoryHttp(
    config,
    "Session summary",
    ["opencode", "session-consolidation"],
    "session-summary",
    { write_origin: "direct", session_id: "s1" },
  )

  assert.equal(requests.length, 2)
  for (const req of requests) {
    assert.equal(req.method, "POST")
    assert.equal(req.url, "/api/memories")
    assert.equal(req.body.metadata.write_origin, "harvest")
    assert.equal(req.body.metadata.source, "opencode-plugin")
  }
})
