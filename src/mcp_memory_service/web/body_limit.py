# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Request body-size limiting ASGI middleware.

Caps how many bytes a request may send so a caller cannot exhaust memory/disk
(e.g. by looping unbounded form fields) or attempt a buffer-overflow style
flood. Three tiers:

* ``/oauth/*`` auth endpoints — tight cap (default 64 KiB).
* document upload requests, including multipart overhead (default 64 MiB).
* everything else — global cap (default 1 MiB).

Both the declared ``Content-Length`` and the actually-streamed byte count are
enforced, so a missing/forged header or chunked transfer cannot bypass the cap.
"""

import json
import logging

from starlette.requests import ClientDisconnect
from starlette.routing import get_route_path
from starlette.types import Message, Receive, Scope, Send

from ..config import (
    DOCUMENT_UPLOAD_MAX_BODY_BYTES,
    HTTP_MAX_BODY_BYTES,
    OAUTH_MAX_BODY_BYTES,
)

logger = logging.getLogger(__name__)

_UPLOAD_PATHS = ("/api/documents/upload", "/api/documents/batch-upload")
_AUTH_PREFIXES = ("/oauth",)


def _limit_for_path(path: str, method: str = "POST") -> int:
    """Return the byte cap for the requested route."""
    if method == "POST" and path in _UPLOAD_PATHS:
        return DOCUMENT_UPLOAD_MAX_BODY_BYTES
    for prefix in _AUTH_PREFIXES:
        if path.startswith(prefix):
            return OAUTH_MAX_BODY_BYTES
    return HTTP_MAX_BODY_BYTES


def _declared_over_limit(scope: Scope, limit: int) -> bool:
    """Reject a declared oversize body before reading it."""
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value) > limit
            except (ValueError, TypeError):
                return False  # Count the received bytes instead.
    return False


class BodySizeLimitMiddleware:
    """Pure ASGI middleware enforcing a per-route request body-size cap."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = _limit_for_path(get_route_path(scope), scope.get("method", "POST"))

        if _declared_over_limit(scope, limit):
            await self._reject(send, limit)
            return

        state = {
            "received": 0,
            "over_limit": False,
            "rejected": False,
            "response_started": False,
        }

        async def receive_wrapper() -> Message:
            # Once the body is known to be over the limit, stop feeding real
            # data to the app: hand it a disconnect so its body parser unwinds.
            if state["over_limit"]:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                state["received"] += len(message.get("body", b""))
                if state["received"] > limit:
                    state["over_limit"] = True
                    # Do not let a parser consume the excess chunk and queue work.
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message):
            # Suppress the downstream response and emit 413 exactly once.
            if state["over_limit"]:
                # If the app already emitted its response start, the status line
                # and headers are on the wire — we can no longer inject a 413
                # without a duplicate http.response.start (RuntimeError). Stop
                # sending instead. (Not reachable for OAuth/JSON routes, which
                # read the whole body before responding, but guards streaming
                # handlers that flush headers early.)
                if state["response_started"]:
                    return
                if not state["rejected"]:
                    state["rejected"] = True
                    await self._reject(send, limit)
                return
            if message["type"] == "http.response.start":
                state["response_started"] = True
            await send(message)

        try:
            await self.app(scope, receive_wrapper, guarded_send)
        except ClientDisconnect:
            if not state["over_limit"]:
                raise

        # The app may finish without sending anything (e.g. it raised after the
        # disconnect). Ensure the client still gets a 413 — but only if no
        # response start has gone out yet.
        if state["over_limit"] and not state["rejected"] and not state["response_started"]:
            await self._reject(send, limit)

    @staticmethod
    async def _reject(send, limit: int) -> None:
        body = json.dumps(
            {
                "error": "payload_too_large",
                "error_description": f"Request body exceeds the maximum of {limit} bytes",
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
