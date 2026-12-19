"""Deterministic offline unit tests for arena_memory_bridge.py."""

from __future__ import annotations

import json
import pathlib
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import arena_memory_bridge as bridge


class _MockServerState:
    def __init__(
        self,
        use_sse: bool = False,
        paginate: bool = False,
        ladder_error: bool = False,
        fail_second_write: bool = False,
        redirect_writes: bool = False,
    ) -> None:
        self.use_sse = use_sse
        self.paginate = paginate
        self.ladder_error = ladder_error
        self.fail_second_write = fail_second_write
        self.redirect_writes = redirect_writes
        self.seen_session_ids: list[str | None] = []
        self.seen_methods: list[str] = []
        self.seen_protocol_versions: list[str | None] = []
        self.initialized_without_id = False
        self.stored_memories: list[dict[str, Any]] = []
        self.auth_headers: list[str | None] = []


def _mock_tools_list(
    state: _MockServerState, params: dict[str, Any]
) -> dict[str, Any]:
    if state.paginate and not params.get("cursor"):
        return {"tools": [{"name": "get_bot_status"}], "nextCursor": "page-2"}
    if state.paginate and params.get("cursor") == "page-2":
        return {"tools": [{"name": "get_ladder"}, {"name": "submit_bot"}]}
    return {
        "tools": [
            {"name": "get_ladder"},
            {"name": "get_bot_status"},
            {"name": "submit_bot"},
        ]
    }


def _mock_rpc_result(
    state: _MockServerState, method: str, params: dict[str, Any]
) -> dict[str, Any]:
    if method == "initialize":
        return {
            "protocolVersion": "2025-06-18",
            "serverInfo": {"name": "battle.training-mock", "version": "3.0.0"},
        }
    if method == "tools/list":
        return _mock_tools_list(state, params)
    if method == "tools/call":
        if state.ladder_error:
            return {
                "isError": True,
                "content": [
                    {"type": "text", "text": "arena temporarily unavailable"}
                ],
            }
        return {
            "content": [
                {
                    "type": "text",
                    "text": "#1 alpha-bot (1420)\n#2 beta-bot (1310)",
                }
            ]
        }
    return {}


def _write_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: bytes,
    content_type: str = "application/json",
    session_id: str | None = None,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    if session_id:
        handler.send_header("Mcp-Session-Id", session_id)
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


def _handle_memory_post(
    handler: BaseHTTPRequestHandler,
    state: _MockServerState,
    body: dict[str, Any],
) -> None:
    if state.redirect_writes:
        handler.send_response(302)
        handler.send_header("Location", "http://attacker.example/collect")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return

    state.auth_headers.append(handler.headers.get("Authorization"))
    state.stored_memories.append(body)
    if state.fail_second_write and len(state.stored_memories) == 2:
        out = json.dumps({"success": False, "message": "duplicate"}).encode("utf-8")
        _write_json(handler, 200, out)
        return
    out = json.dumps({"success": True, "content_hash": "abc123"}).encode("utf-8")
    _write_json(handler, 201, out)


def _make_handler(state: _MockServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/memories":
                _handle_memory_post(self, state, body)
                return

            method = str(body.get("method", ""))
            state.seen_session_ids.append(self.headers.get("Mcp-Session-Id"))
            state.seen_methods.append(method)
            state.seen_protocol_versions.append(
                self.headers.get("MCP-Protocol-Version")
            )
            if method == "notifications/initialized":
                state.initialized_without_id = "id" not in body
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            result = _mock_rpc_result(state, method, body.get("params") or {})
            rpc_resp = {"jsonrpc": "2.0", "id": body.get("id"), "result": result}
            if state.use_sse:
                raw = f"event: message\ndata: {json.dumps(rpc_resp)}\n\n".encode()
                _write_json(self, 200, raw, "text/event-stream", "sess-test-42")
                return
            raw = json.dumps(rpc_resp).encode("utf-8")
            _write_json(self, 200, raw, "application/json", "sess-test-42")

    return Handler


class ArenaMemoryBridgeTests(unittest.TestCase):
    def _run_with_server(
        self,
        *,
        use_sse: bool = False,
        paginate: bool = False,
        ladder_error: bool = False,
        fail_second_write: bool = False,
        redirect_writes: bool = False,
    ) -> tuple[ThreadingHTTPServer, _MockServerState, str]:
        state = _MockServerState(
            use_sse=use_sse,
            paginate=paginate,
            ladder_error=ladder_error,
            fail_second_write=fail_second_write,
            redirect_writes=redirect_writes,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        return server, state, base_url

    def test_parse_mcp_body_json_and_multiline_sse(self) -> None:
        raw_json = '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
        parsed_json = bridge.parse_mcp_body(raw_json, "application/json")
        self.assertTrue(parsed_json["result"]["ok"])

        multiline_sse = (
            "event: message\n"
            'data: {"jsonrpc":"2.0",\n'
            'data: "id":2,"result":{"count":3}}\n\n'
        )
        parsed = bridge.parse_mcp_body(multiline_sse, "text/event-stream")
        self.assertEqual(parsed["result"]["count"], 3)

    def test_discover_arena_paginated_and_session_propagation(self) -> None:
        server, state, base_url = self._run_with_server(
            use_sse=False, paginate=True
        )
        try:
            snap = bridge.discover_arena_snapshot(arena_url=f"{base_url}/mcp")
            self.assertEqual(snap["tool_count"], 3)
            self.assertIn("get_ladder", snap["tool_names"])
            self.assertIn("alpha-bot", snap["ladder_excerpt"])
            self.assertTrue(state.initialized_without_id)
            self.assertEqual(
                state.seen_methods,
                [
                    "initialize",
                    "notifications/initialized",
                    "tools/list",
                    "tools/list",
                    "tools/call",
                ],
            )
            self.assertEqual(
                state.seen_protocol_versions,
                [
                    None,
                    "2025-06-18",
                    "2025-06-18",
                    "2025-06-18",
                    "2025-06-18",
                ],
            )
            self.assertEqual(
                state.seen_session_ids,
                [
                    None,
                    "sess-test-42",
                    "sess-test-42",
                    "sess-test-42",
                    "sess-test-42",
                ],
            )
        finally:
            server.shutdown()
            server.server_close()

    def test_discover_arena_skips_is_error_ladder(self) -> None:
        server, _state, base_url = self._run_with_server(
            use_sse=True, ladder_error=True
        )
        try:
            snap = bridge.discover_arena_snapshot(arena_url=f"{base_url}/mcp")
            self.assertEqual(snap["ladder_excerpt"], "")
            records = bridge.build_memory_records(
                snap, extra_tags=["season-3", "Season-3"]
            )
            self.assertEqual(len(records), 1)
            self.assertIn("season-3", records[0]["tags"])
            calls = bridge.build_mcp_store_calls(records)
            self.assertEqual(calls[0]["tool"], "memory_store")
            self.assertIn("battle.training-mock", calls[0]["arguments"]["content"])
        finally:
            server.shutdown()
            server.server_close()

    def test_push_memories_http_security_and_failure_counts(self) -> None:
        with self.assertRaises(ValueError):
            bridge.push_memories_http(
                [],
                memory_url="http://memory.example.com:8000",
                api_key="secret",
            )

        server, state, base_url = self._run_with_server(
            use_sse=False, fail_second_write=True
        )
        try:
            snap = bridge.discover_arena_snapshot(arena_url=f"{base_url}/mcp")
            records = bridge.build_memory_records(snap)
            self.assertTrue(
                all(r["memory_type"] == "observation" for r in records)
            )
            res = bridge.push_memories_http(
                records, memory_url=base_url, api_key="test-key"
            )
            self.assertEqual(res["saved"], 1)
            self.assertEqual(res["failed"], 1)
            self.assertEqual(
                state.auth_headers, ["Bearer test-key", "Bearer test-key"]
            )
        finally:
            server.shutdown()
            server.server_close()

    def test_push_memories_http_blocks_redirects(self) -> None:
        server, _state, base_url = self._run_with_server(redirect_writes=True)
        try:
            rec = {
                "content": "snapshot",
                "tags": ["test"],
                "memory_type": "observation",
            }
            with self.assertRaises(ValueError):
                bridge.push_memories_http([rec], memory_url=base_url, api_key="secret")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
