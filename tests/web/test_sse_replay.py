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

"""Tests for SSE Last-Event-ID replay behaviour.

Exercises SSEManager directly with a fake Request so we don't need to
spin up the full FastAPI app or any storage backend.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Dict

import pytest

from mcp_memory_service.web import sse
from mcp_memory_service.web.sse import SSEEvent, SSEManager


@dataclass
class _FakeClient:
    host: str = "127.0.0.1"


class _FakeRequest:
    """Minimal fastapi.Request stand-in. Only exposes the attributes the
    SSEManager actually touches: .headers.get(...) and .client.host."""

    def __init__(self, headers=None, client_host: str = "127.0.0.1"):
        self.headers = headers or {}
        self.client = _FakeClient(host=client_host)


async def _drain(queue):
    """Drain a non-empty asyncio.Queue without blocking on the next get."""
    drained = []
    while not queue.empty():
        drained.append(queue.get_nowait())
    return drained


class _StrictClient:
    """EventSource client that takes the HTML standard literally.

    The last event ID starts empty on every stream, and only an event with an
    id changes it. The next connect sends whatever the last stream left.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, replay_buffer_size: int = 10
    ) -> None:
        self.manager = SSEManager(replay_buffer_size=replay_buffer_size)
        self.last_event_id = ""
        monkeypatch.setattr(sse, "sse_manager", self.manager)

    async def connect(self) -> Dict[str, Any]:
        """Open a stream and return the data of its welcome event."""
        headers = {"Last-Event-ID": self.last_event_id} if self.last_event_id else {}
        request = _FakeRequest(headers=headers)
        request.query_params = {}
        self.last_event_id = ""
        self._stream = (await sse.create_event_stream(request)).body_iterator
        return json.loads((await self.read())["data"])

    async def read(self) -> Dict[str, Any]:
        """Read one event, failing instead of hanging if none arrives."""
        event = await asyncio.wait_for(anext(self._stream), timeout=1)
        self.last_event_id = event.get("id", self.last_event_id)
        return event

    async def drop(self) -> None:
        """Lose the connection."""
        await self._stream.aclose()


def _stored(n: int) -> SSEEvent:
    return SSEEvent(event_type="memory_stored", data={"n": n})


@pytest.mark.asyncio
async def test_fresh_connect_has_no_replay_metadata():
    """A connect without Last-Event-ID gets the welcome event only, no replay key."""
    manager = SSEManager(replay_buffer_size=10)
    queue = await manager.add_connection("conn-1", _FakeRequest())

    events = await _drain(queue)
    assert len(events) == 1
    assert events[0].event_type == "connection_established"
    assert "replay" not in events[0].data


@pytest.mark.asyncio
async def test_resume_replays_events_after_id():
    """Reconnect with a known Last-Event-ID replays everything after it."""
    manager = SSEManager(replay_buffer_size=10)

    # Broadcast three events with no live connections (still buffered).
    e1 = SSEEvent(event_type="memory_stored", data={"n": 1})
    e2 = SSEEvent(event_type="memory_stored", data={"n": 2})
    e3 = SSEEvent(event_type="memory_stored", data={"n": 3})
    for e in (e1, e2, e3):
        await manager.broadcast_event(e)

    # Reconnect, claiming we last saw e1.
    queue = await manager.add_connection(
        "conn-r",
        _FakeRequest(headers={"Last-Event-ID": e1.event_id}),
        last_event_id=e1.event_id,
    )
    events = await _drain(queue)

    # Welcome first, then e2, then e3.
    assert events[0].event_type == "connection_established"
    assert events[0].data["replay"]["status"] == "resumed"
    assert events[0].data["replay"]["events_replayed"] == 2
    assert [e.event_id for e in events[1:]] == [e2.event_id, e3.event_id]


@pytest.mark.asyncio
async def test_resume_with_unknown_id_signals_overflow():
    """Reconnect with an id not in the buffer reports id_not_in_buffer and replays nothing."""
    manager = SSEManager(replay_buffer_size=10)
    await manager.broadcast_event(SSEEvent(event_type="memory_stored", data={"n": 1}))

    queue = await manager.add_connection(
        "conn-overflow",
        _FakeRequest(),
        last_event_id="00000000-0000-0000-0000-000000000000",
    )
    events = await _drain(queue)

    assert len(events) == 1  # welcome only
    replay = events[0].data["replay"]
    assert replay["status"] == "id_not_in_buffer"
    assert replay["events_replayed"] == 0


@pytest.mark.asyncio
async def test_filtered_broadcasts_are_not_buffered():
    """Filtered broadcasts target specific live connections; a reconnecting
    client must not receive them via replay because it wasn't an original target."""
    manager = SSEManager(replay_buffer_size=10)

    e_global = SSEEvent(event_type="memory_stored", data={"n": "global"})
    e_filtered = SSEEvent(event_type="memory_stored", data={"n": "filtered"})
    await manager.broadcast_event(e_global)
    await manager.broadcast_event(e_filtered, connection_filter={"some-other-conn"})

    queue = await manager.add_connection(
        "conn-r",
        _FakeRequest(),
        last_event_id=e_global.event_id,
    )
    events = await _drain(queue)

    # Welcome only — no replays after e_global, because e_filtered was not buffered.
    assert len(events) == 1
    assert events[0].data["replay"]["status"] == "resumed"
    assert events[0].data["replay"]["events_replayed"] == 0


@pytest.mark.asyncio
async def test_buffer_evicts_oldest_at_capacity():
    """A small buffer drops the oldest event; resume from an evicted id reports overflow."""
    manager = SSEManager(replay_buffer_size=2)

    e1 = SSEEvent(event_type="memory_stored", data={"n": 1})
    e2 = SSEEvent(event_type="memory_stored", data={"n": 2})
    e3 = SSEEvent(event_type="memory_stored", data={"n": 3})
    for e in (e1, e2, e3):
        await manager.broadcast_event(e)

    # e1 should be evicted; resume from e1 = overflow.
    queue = await manager.add_connection(
        "conn-evicted",
        _FakeRequest(),
        last_event_id=e1.event_id,
    )
    events = await _drain(queue)
    assert events[0].data["replay"]["status"] == "id_not_in_buffer"
    assert events[0].data["replay"]["buffer_oldest_id"] == e2.event_id


@pytest.mark.asyncio
async def test_heartbeats_are_not_buffered():
    """Heartbeats reach live connections but are excluded from the replay
    buffer — otherwise a quiet period would fill the buffer with pings."""
    manager = SSEManager(replay_buffer_size=10)

    real = SSEEvent(event_type="memory_stored", data={"n": 1})
    beat = SSEEvent(event_type="heartbeat", data={"ping": True})
    await manager.broadcast_event(real)
    await manager.broadcast_event(beat)

    queue = await manager.add_connection(
        "conn-hb",
        _FakeRequest(),
        last_event_id=real.event_id,
    )
    events = await _drain(queue)

    # Welcome only — heartbeat was filtered, so nothing to replay after `real`.
    assert len(events) == 1
    assert events[0].data["replay"]["status"] == "resumed"
    assert events[0].data["replay"]["events_replayed"] == 0


@pytest.mark.asyncio
async def test_replay_disabled_when_buffer_size_zero():
    """replay_buffer_size=0 disables replay entirely; Last-Event-ID is ignored."""
    manager = SSEManager(replay_buffer_size=0)
    await manager.broadcast_event(SSEEvent(event_type="memory_stored", data={"n": 1}))

    queue = await manager.add_connection(
        "conn-disabled",
        _FakeRequest(),
        last_event_id="any-id",
    )
    events = await _drain(queue)

    assert len(events) == 1
    assert "replay" not in events[0].data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type, filtered", [("heartbeat", False), ("memory_stored", True)]
)
async def test_resume_after_an_event_that_is_not_buffered(
    monkeypatch: pytest.MonkeyPatch, event_type: str, filtered: bool
) -> None:
    """A heartbeat or a filtered broadcast must not move the client's position."""
    client = _StrictClient(monkeypatch)
    await client.connect()
    await client.manager.broadcast_event(_stored(1))
    await client.read()
    await client.manager.broadcast_event(
        SSEEvent(event_type=event_type, data={}),
        connection_filter=set(client.manager.connections) if filtered else None,
    )
    await client.read()
    await client.drop()

    await client.manager.broadcast_event(_stored(2))
    welcome = await client.connect()

    assert welcome["replay"]["events_replayed"] == 1
    assert json.loads((await client.read())["data"])["n"] == 2
    await client.drop()


@pytest.mark.asyncio
async def test_resume_again_after_a_resume_without_new_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The welcome of a resumed stream keeps the position the client asked for."""
    client = _StrictClient(monkeypatch)
    await client.connect()
    await client.manager.broadcast_event(_stored(1))
    await client.read()
    await client.drop()
    await client.connect()
    await client.drop()

    await client.manager.broadcast_event(_stored(2))
    welcome = await client.connect()

    assert welcome["replay"]["events_replayed"] == 1
    assert json.loads((await client.read())["data"])["n"] == 2
    await client.drop()


@pytest.mark.asyncio
async def test_drop_between_the_welcome_and_the_replayed_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resumed welcome must not skip events that are still to be replayed."""
    client = _StrictClient(monkeypatch)
    await client.connect()
    await client.manager.broadcast_event(_stored(1))
    await client.read()
    await client.drop()
    await client.manager.broadcast_event(_stored(2))
    await client.connect()
    await client.drop()

    welcome = await client.connect()

    assert welcome["replay"]["events_replayed"] == 1
    assert json.loads((await client.read())["data"])["n"] == 2
    await client.drop()


@pytest.mark.asyncio
async def test_resume_after_dropping_before_the_first_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh stream starts at the newest buffered event, not before it."""
    client = _StrictClient(monkeypatch)
    await client.manager.broadcast_event(_stored(1))
    await client.connect()
    await client.drop()

    await client.manager.broadcast_event(_stored(2))
    welcome = await client.connect()

    assert welcome["replay"]["events_replayed"] == 1
    assert json.loads((await client.read())["data"])["n"] == 2
    await client.drop()


@pytest.mark.asyncio
async def test_drop_with_an_empty_buffer_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a buffered event to start from, the client learns it missed some."""
    client = _StrictClient(monkeypatch)
    await client.connect()
    await client.drop()

    await client.manager.broadcast_event(_stored(1))
    welcome = await client.connect()

    assert welcome["replay"]["status"] == "id_not_in_buffer"
    await client.drop()


@pytest.mark.asyncio
async def test_events_keep_their_id_when_replay_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """replay_buffer_size=0 does not remove the ids of ordinary events."""
    client = _StrictClient(monkeypatch, replay_buffer_size=0)
    await client.connect()
    event = _stored(1)
    await client.manager.broadcast_event(event)

    assert (await client.read())["id"] == event.event_id
    await client.drop()
