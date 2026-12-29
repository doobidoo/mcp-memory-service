"""Opt-in SEP-2640 support for the MCP 1.x initialize handshake."""

import hashlib
from importlib.resources import files
from typing import Annotated, Any, Literal

import anyio
import yaml
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp import McpError, types
from mcp.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.session import ServerSession
from mcp.shared.message import SessionMessage
from pydantic import Discriminator, Tag

EXTENSION = "io.modelcontextprotocol/skills"
URI = "skill://remember-session/SKILL.md"
_CACHE = {"resultType": "complete", "ttlMs": 300_000, "cacheScope": "public"}


class _SkillParams(types.RequestParams):
    uri: str | None = None
    cursor: str | None = None


class _SkillRequest(types.Request):
    method: Literal["skills/list", "skills/get", "resources/read"]
    params: _SkillParams | None = None


# The SDK validates a closed union before dispatch. Extend it for this session
# only. Older 1.x releases inline the union instead of exporting ClientRequestType.
_StandardRequests = types.ClientRequest.model_fields["root"].annotation


def _request_kind(value: Any) -> str:
    # Route skill reads before the SDK's AnyUrl normalizes dot segments.
    if isinstance(value, _SkillRequest):
        return "skill"
    if isinstance(value, dict):
        method = value.get("method")
        if method in ("skills/list", "skills/get"):
            return "skill"
        params = value.get("params")
        if method == "resources/read" and isinstance(params, dict):
            uri = params.get("uri")
            if isinstance(uri, str) and uri.startswith("skill:"):
                return "skill"
    return "standard"


class _ClientRequest(types.ClientRequest):
    root: Annotated[
        Annotated[_StandardRequests, Tag("standard")]
        | Annotated[_SkillRequest, Tag("skill")],
        Discriminator(_request_kind),
    ]


class SkillServer(Server):
    """Serve one immutable package resource alongside the usual MCP handlers."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        data = files("mcp_memory_service").joinpath(
            "skills", "remember-session", "SKILL.md"
        ).read_bytes()
        self.text = data.decode("utf-8")
        frontmatter = yaml.safe_load(self.text.split("---", 2)[1])
        self.resource = types.Resource(
            uri=URI, name=frontmatter["name"], description=frontmatter["description"],
            mimeType="text/markdown", size=len(data),
        )
        self._entry = {
            "uri": URI,
            "frontmatter": frontmatter,
            "resources": [{
                "uri": URI,
                "size": len(data),
                "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            }],
        }
        self.request_handlers[_SkillRequest] = self._handle_skill

    def get_capabilities(
        self,
        notification_options: NotificationOptions,
        experimental_capabilities: dict[str, dict[str, Any]],
    ) -> types.ServerCapabilities:
        """Advertise the extension without optional directory reads."""
        caps = super().get_capabilities(notification_options, experimental_capabilities)
        caps.extensions = {**getattr(caps, "extensions", {}), EXTENSION: {}}
        return caps

    def response(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Resolve only the packaged skill, never a path supplied by the caller."""
        if method == "skills/list" and params.get("cursor") is None:
            return {**_CACHE, "skills": [self._entry]}
        if method == "resources/list":
            resource = self.resource.model_dump(mode="json", exclude_none=True)
            return {"resources": [resource]}
        if params.get("uri") == URI:
            if method == "skills/get":
                return {**_CACHE, "skill": self._entry}
            if method == "resources/read":
                return {**_CACHE, "contents": [{
                    "uri": URI, "mimeType": self.resource.mimeType, "text": self.text,
                }]}
        raise McpError(types.ErrorData(code=-32602, message="Invalid skill parameters"))

    async def _handle_skill(self, request: _SkillRequest) -> types.Result:
        params = request.params.model_dump() if request.params else {}
        return types.Result(**self.response(request.method, params))

    async def run(
        self,
        read_stream: MemoryObjectReceiveStream[SessionMessage | Exception],
        write_stream: MemoryObjectSendStream[SessionMessage],
        initialization_options: InitializationOptions,
        raise_exceptions: bool = False,
        stateless: bool = False,
    ) -> None:
        """Use SDK dispatch and lifecycle with a session-local request model."""
        session = ServerSession(
            read_stream, write_stream, initialization_options, stateless=stateless,
        )
        session._receive_request_type = _ClientRequest
        async with self.lifespan(self) as context, session:
            async with anyio.create_task_group() as tasks:
                try:
                    async for message in session.incoming_messages:
                        tasks.start_soon(
                            self._handle_message, message, session, context,
                            raise_exceptions,
                        )
                finally:
                    tasks.cancel_scope.cancel()
