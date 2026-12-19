"""Zero-dependency Streamable HTTP MCP bridge: battle.training -> mcp-memory-service.

Discovers tools and ladder context from https://api.battle.training/mcp,
formats structured memory entries (content, tags, metadata, memory_type), and
either prints `memory_store` MCP payloads (`--dry-run`) or posts them to a
running `mcp-memory-service` HTTP server (`POST /api/memories`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_ARENA_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_MEMORY_HTTP_URL = "http://127.0.0.1:8000"
MCP_PROTOCOL_VERSION = "2025-06-18"
MAX_MEMORY_CONTENT_LEN = 3200
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so Bearer credentials cannot leak across hosts."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise ValueError(
            f"Refusing to follow HTTP {code} redirect during authenticated write"
        )


def _flush_sse_frame(lines: list[str], events: list[str]) -> None:
    """Append a completed SSE data frame to events if it contains a payload."""
    if not lines:
        return
    payload = "\n".join(lines).strip()
    if payload and payload != "[DONE]":
        events.append(payload)
    lines.clear()


def _extract_sse_events(trimmed: str) -> list[str]:
    """Collect multiline `data:` frames from a text/event-stream response body."""
    events: list[str] = []
    current_lines: list[str] = []
    for raw_line in trimmed.splitlines():
        if not raw_line.strip():
            _flush_sse_frame(current_lines, events)
        elif raw_line.startswith("data:"):
            current_lines.append(raw_line[5:].removeprefix(" "))
    _flush_sse_frame(current_lines, events)
    return events


def parse_mcp_body(body_text: str, content_type: str = "") -> dict[str, Any]:
    """Parse a Streamable HTTP MCP response body (JSON or multiline SSE frames)."""
    trimmed = body_text.strip()
    if not trimmed:
        raise ValueError("Empty MCP response body")

    is_sse = "text/event-stream" in content_type or trimmed.startswith(
        ("event:", "data:")
    )
    if not is_sse:
        return json.loads(trimmed)

    events = _extract_sse_events(trimmed)
    if not events:
        raise ValueError("SSE response contained no JSON data frames")
    return json.loads(events[-1])


class StreamableMcpClient:
    """Minimal stdlib Streamable HTTP MCP client supporting JSON and SSE."""

    def __init__(
        self, url: str = DEFAULT_ARENA_MCP_URL, timeout_s: float = 15.0
    ) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._next_id = 1

    def _build_headers(self) -> dict[str, str]:
        """Build Streamable HTTP MCP headers including session and version."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "mcp-memory-service-battle-training-example/1.0",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    def _post_json(self, payload: dict[str, Any]) -> tuple[str, str]:
        """POST a JSON-RPC payload and return (content_type, response_text)."""
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._build_headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get(
                "mcp-session-id"
            )
            if sid:
                self.session_id = sid
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8", "replace")
        return content_type, raw

    def rpc(
        self, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Send one JSON-RPC 2.0 request to the Streamable HTTP MCP endpoint."""
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
            "params": params or {},
        }
        self._next_id += 1

        content_type, raw = self._post_json(payload)
        parsed = parse_mcp_body(raw, content_type)
        if "error" in parsed:
            raise RuntimeError(f"MCP error for {method}: {parsed['error']}")
        return parsed.get("result", {})

    def notify(
        self, method: str, params: dict[str, Any] | None = None
    ) -> None:
        """Send a JSON-RPC 2.0 notification (no id) and accept an empty body."""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params:
            payload["params"] = params
        content_type, raw = self._post_json(payload)
        if raw.strip():
            parsed = parse_mcp_body(raw, content_type)
            if isinstance(parsed, dict) and "error" in parsed:
                raise RuntimeError(f"MCP error for {method}: {parsed['error']}")

    def initialize(self) -> dict[str, Any]:
        """Initialize the MCP session and complete the initialized handshake."""
        result = self.rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "mcp-memory-service-bridge",
                    "version": "1.0.0",
                },
            },
        )
        negotiated = result.get("protocolVersion")
        if isinstance(negotiated, str) and negotiated.strip():
            self.protocol_version = negotiated.strip()
        else:
            self.protocol_version = MCP_PROTOCOL_VERSION
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        """List remote MCP tools, following nextCursor pagination if present."""
        all_tools: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            result = self.rpc("tools/list", params)
            page = result.get("tools", [])
            if isinstance(page, list):
                all_tools.extend(page)
            next_cursor = result.get("nextCursor")
            if (
                not next_cursor
                or not isinstance(next_cursor, str)
                or next_cursor in seen_cursors
            ):
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return all_tools

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Invoke a remote MCP tool by name."""
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}})


def extract_text_content(tool_result: dict[str, Any]) -> str:
    """Extract concatenated text items from an MCP tools/call result."""
    items = tool_result.get("content", [])
    if not isinstance(items, list):
        return ""
    parts = [
        str(item.get("text", "")).strip()
        for item in items
        if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
    ]
    return "\n".join(parts).strip()


def discover_arena_snapshot(
    arena_url: str = DEFAULT_ARENA_MCP_URL,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Connect to battle.training MCP and fetch server metadata and ladder text."""
    client = StreamableMcpClient(url=arena_url, timeout_s=timeout_s)
    init_res = client.initialize()
    tools = client.list_tools()
    tool_names = [
        str(t.get("name", ""))
        for t in tools
        if isinstance(t, dict) and t.get("name")
    ]

    ladder_text = ""
    if "get_ladder" in tool_names:
        try:
            ladder_res = client.call_tool("get_ladder", {})
            if not ladder_res.get("isError"):
                ladder_text = extract_text_content(ladder_res)
        except (OSError, RuntimeError, ValueError):
            ladder_text = ""

    return {
        "captured_at": dt.datetime.now(dt.UTC).isoformat(),
        "arena_url": arena_url,
        "session_id": client.session_id,
        "server_info": init_res.get("serverInfo", {}),
        "tool_count": len(tool_names),
        "tool_names": tool_names,
        "ladder_excerpt": ladder_text[:1200],
    }


def build_memory_records(
    snapshot: dict[str, Any],
    extra_tags: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert an arena discovery snapshot into mcp-memory-service records."""
    server_info = snapshot.get("server_info", {})
    server_name = server_info.get("name") or "battle.training"
    server_ver = server_info.get("version") or "unknown"
    tool_names = snapshot.get("tool_names", [])
    captured_at = snapshot.get("captured_at") or dt.datetime.now(dt.UTC).isoformat()
    base_tags = ["battle-training", "mcp-integration", "arena-snapshot"]
    if extra_tags:
        for tag in extra_tags:
            clean = tag.strip().lower()
            if clean and clean not in base_tags:
                base_tags.append(clean)

    summary_lines = [
        (
            f"Battle Training MCP inventory ({server_name} v{server_ver}) "
            f"captured at {captured_at}."
        ),
        f"Endpoint: {snapshot.get('arena_url', DEFAULT_ARENA_MCP_URL)}",
        f"Tools ({len(tool_names)}): {', '.join(tool_names[:30])}",
    ]
    records: list[dict[str, Any]] = [
        {
            "content": "\n".join(summary_lines)[:MAX_MEMORY_CONTENT_LEN],
            "tags": list(base_tags) + ["tool-inventory"],
            "memory_type": "observation",
            "metadata": {
                "source": "battle.training",
                "arena_url": snapshot.get("arena_url", DEFAULT_ARENA_MCP_URL),
                "tool_count": len(tool_names),
                "captured_at": captured_at,
            },
        }
    ]

    ladder_excerpt = str(snapshot.get("ladder_excerpt") or "").strip()
    if ladder_excerpt:
        ladder_body = (
            f"Battle Training ladder snapshot ({captured_at}):\n{ladder_excerpt}"
        )[:MAX_MEMORY_CONTENT_LEN]
        records.append(
            {
                "content": ladder_body,
                "tags": list(base_tags) + ["ladder-benchmark"],
                "memory_type": "observation",
                "metadata": {
                    "source": "battle.training",
                    "captured_at": captured_at,
                },
            }
        )

    return records


def build_mcp_store_calls(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap memory records as MCP `memory_store` tool invocation payloads."""
    return [
        {
            "tool": "memory_store",
            "arguments": {
                "content": rec["content"],
                "metadata": {
                    "tags": rec["tags"],
                    "type": rec.get("memory_type", "observation"),
                    **rec.get("metadata", {}),
                },
            },
        }
        for rec in records
    ]


def push_memories_http(
    records: list[dict[str, Any]],
    memory_url: str = DEFAULT_MEMORY_HTTP_URL,
    api_key: str = "",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Persist memory records to mcp-memory-service (`POST /api/memories`)."""
    parsed = urllib.parse.urlparse(memory_url)
    host = parsed.hostname or ""
    if api_key and parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ValueError(
            "Refusing to send Bearer API key over unencrypted HTTP to a "
            "non-loopback host; use https:// for remote deployments."
        )

    endpoint = memory_url.rstrip("/") + "/api/memories"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "mcp-memory-service-battle-training-example/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    opener = urllib.request.build_opener(_NoRedirectHandler())
    responses: list[dict[str, Any]] = []
    saved = 0
    failed = 0
    for rec in records:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(rec).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with opener.open(req, timeout=timeout_s) as resp:  # nosec B310
            raw = resp.read().decode("utf-8", "replace")
            body = json.loads(raw) if raw.strip() else {}
            ok = 200 <= resp.status < 300 and body.get("success") is True
            if ok:
                saved += 1
            else:
                failed += 1
            responses.append({"status": resp.status, "saved": ok, "body": body})
    return {"saved": saved, "failed": failed, "responses": responses}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the battle.training -> mcp-memory-service bridge."""
    parser = argparse.ArgumentParser(
        description=(
            "Bridge battle.training Streamable HTTP MCP snapshots into "
            "mcp-memory-service."
        )
    )
    parser.add_argument(
        "--arena-url",
        default=DEFAULT_ARENA_MCP_URL,
        help="Remote battle.training Streamable HTTP MCP URL.",
    )
    parser.add_argument(
        "--memory-url",
        default=os.environ.get("MCP_MEMORY_URL", DEFAULT_MEMORY_HTTP_URL),
        help="Target mcp-memory-service HTTP base URL.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("MCP_API_KEY", ""),
        help="Optional Bearer API key for mcp-memory-service.",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Extra tag to attach to stored memory records (repeatable).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Query the live remote MCP server instead of printing usage info.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print MCP memory_store payloads without posting to the server.",
    )
    args = parser.parse_args(argv)

    if not args.live:
        parser.print_help()
        return 0

    snapshot = discover_arena_snapshot(arena_url=args.arena_url)
    records = build_memory_records(snapshot, extra_tags=args.tag)
    if args.dry_run:
        output = {
            "snapshot": {
                "server_info": snapshot["server_info"],
                "tool_count": snapshot["tool_count"],
                "session_id_present": bool(snapshot["session_id"]),
            },
            "memory_store_calls": build_mcp_store_calls(records),
        }
        print(json.dumps(output, indent=2))
        return 0

    summary = push_memories_http(
        records, memory_url=args.memory_url, api_key=args.api_key
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
