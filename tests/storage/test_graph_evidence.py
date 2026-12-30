"""GraphStorage.record_evidence (#1580), on a real SQLite file.

An observation is kept in the ``applicability_v1`` namespace of an edge's
metadata. The writer merges by observation id, leaves every other field
alone, and a later inference run through store_association keeps what is
there.
"""

import asyncio
import json
import os
import threading

import pytest

from mcp_memory_service.models.applicability import (
    NAMESPACE,
    build_observation,
    new_namespace,
)
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage import graph as graph_module
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

REMEDY = "a" * 64
ERROR = "b" * 64
OTHER = "c" * 64
HELD = {
    "sqlite.extended_code": "5",
    "sqlite.transaction_phase": "writer_held_at_begin",
}
STALE = {
    "sqlite.extended_code": "517",
    "sqlite.transaction_phase": "stale_read_snapshot",
}
# What the consolidator writes when it stores an association.
INFERRED = {
    "discovery_method": "semantic",
    "relationship_confidence": 0.8,
    "needs_review": False,
}


def observation(observation_id="o1", outcome="success", conditions=HELD, **overrides):
    arguments = dict(
        observation_id=observation_id,
        outcome=outcome,
        conditions=conditions,
        evidence_ref="logs/run-7.txt",
        observed_at="2026-12-21T02:00:00Z",
    )
    arguments.update(overrides)
    return build_observation(**arguments)


async def make_graph(temp_db_path, *edges):
    """The graph table as the storage migrations create it."""
    storage = SqliteVecMemoryStorage(os.path.join(temp_db_path, "evidence.db"))
    await storage.initialize()
    graph = GraphStorage(storage.db_path)
    for source, target, relationship_type in edges:
        assert await graph.store_association(
            source, target, 0.8, ["semantic"], INFERRED,
            relationship_type=relationship_type,
        )
    return graph, storage


async def close(graph, storage):
    await graph.close()
    await storage.close()


@pytest.fixture
async def graph(temp_db_path):
    pair, storage = await make_graph(temp_db_path, (REMEDY, ERROR, "fixes"))
    yield pair
    await close(pair, storage)


async def edge(graph, source=REMEDY, target=ERROR, relationship_type="fixes"):
    return await graph.get_directed_edge(source, target, relationship_type)


def observations(stored):
    return stored["metadata"][NAMESPACE]["observations"]


async def write_metadata(graph, metadata):
    """Put an edge's metadata there directly, as an older or newer build might."""
    conn = await graph._get_connection()
    async with graph._lock:
        conn.execute(
            "UPDATE memory_graph SET metadata = ? "
            "WHERE source_hash = ? AND target_hash = ?",
            (json.dumps(metadata), REMEDY, ERROR),
        )
        conn.commit()


async def test_record_adds_the_observation_and_leaves_the_inference_fields(graph):
    assert await graph.record_evidence(REMEDY, ERROR, observation()) == "recorded"
    metadata = (await edge(graph))["metadata"]
    assert {key: metadata[key] for key in INFERRED} == INFERRED
    record = metadata[NAMESPACE]
    assert (record["version"], record["remedy_hash"], record["error_hash"]) == (
        1, REMEDY, ERROR,
    )
    assert record["observations"] == {"o1": observation()}


async def test_the_same_report_again_writes_nothing(graph):
    assert await graph.record_evidence(REMEDY, ERROR, observation()) == "recorded"
    before = await edge(graph)
    sent_again = observation(observed_at="2026-12-21T04:00:00+02:00")
    assert await graph.record_evidence(REMEDY, ERROR, sent_again) == "already recorded"
    assert await edge(graph) == before


async def test_another_attempt_in_the_same_second_is_not_a_repeat(graph):
    assert await graph.record_evidence(
        REMEDY, ERROR, observation(observed_at="2026-12-21T02:00:00.100Z")
    ) == "recorded"
    before = await edge(graph)
    with pytest.raises(ValueError, match="already recorded with different content"):
        await graph.record_evidence(
            REMEDY, ERROR, observation(observed_at="2026-12-21T02:00:00.900Z")
        )
    assert await edge(graph) == before
    # The same instant in another spelling is still the same report.
    assert await graph.record_evidence(
        REMEDY, ERROR, observation(observed_at="2026-12-21T04:00:00.100000+02:00")
    ) == "already recorded"


async def test_a_second_observation_is_merged_by_id(graph):
    await graph.record_evidence(REMEDY, ERROR, observation("o1", "success", HELD))
    await graph.record_evidence(REMEDY, ERROR, observation("o2", "failure", STALE))
    assert sorted(observations(await edge(graph))) == ["o1", "o2"]


async def test_the_same_id_with_different_content_is_refused(graph):
    await graph.record_evidence(REMEDY, ERROR, observation())
    before = await edge(graph)
    for changed in (
        observation(outcome="failure"),
        observation(conditions=STALE),
        observation(evidence_ref="logs/another-run.txt"),
        observation(environment="Windows / Node 24.13 / SQLite 3.50.4"),
    ):
        with pytest.raises(ValueError, match="already recorded with different content"):
            await graph.record_evidence(REMEDY, ERROR, changed)
    assert await edge(graph) == before


@pytest.mark.parametrize("shape, message", [
    ("no edge", "no fixes edge runs from the remedy to the error"),
    ("reversed", "runs the other way"),
    ("related", "no fixes edge runs from the remedy to the error"),
])
async def test_an_observation_needs_a_fixes_edge_running_remedy_to_error(
    temp_db_path, shape, message
):
    edges = {
        "no edge": [],
        "reversed": [(ERROR, REMEDY, "fixes")],
        "related": [(REMEDY, ERROR, "related")],
    }[shape]
    graph, storage = await make_graph(temp_db_path, *edges)
    try:
        with pytest.raises(ValueError, match=message):
            await graph.record_evidence(REMEDY, ERROR, observation())
        for source, target, relationship_type in edges:
            stored = await edge(graph, source, target, relationship_type)
            assert NAMESPACE not in stored["metadata"]
        assert await edge(graph) is None
    finally:
        await close(graph, storage)


async def test_reinference_keeps_the_observations(graph):
    await graph.record_evidence(REMEDY, ERROR, observation())
    await graph.record_evidence(REMEDY, ERROR, observation("o2", "failure", STALE))
    # What a later consolidation run writes: its own fields again, and no
    # namespace of its own.
    reinferred = {
        "discovery_method": "semantic",
        "relationship_confidence": 0.9,
        "needs_review": True,
    }
    assert await graph.store_association(
        REMEDY, ERROR, 0.9, ["semantic"], reinferred, relationship_type="fixes"
    )
    metadata = (await edge(graph))["metadata"]
    assert {key: metadata[key] for key in reinferred} == reinferred
    assert sorted(metadata[NAMESPACE]["observations"]) == ["o1", "o2"]


async def test_a_caller_that_brings_its_own_namespace_is_not_overruled(graph):
    await graph.record_evidence(REMEDY, ERROR, observation())
    own = new_namespace(REMEDY, ERROR)
    own["observations"]["mine"] = observation("mine", "failure", STALE)
    assert await graph.store_association(
        REMEDY, ERROR, 0.9, ["semantic"], {**INFERRED, NAMESPACE: own},
        relationship_type="fixes",
    )
    assert sorted(observations(await edge(graph))) == ["mine"]


async def test_the_reverse_row_of_a_symmetric_edge_does_not_inherit_them(temp_db_path):
    # Re-inference may make the pair `related`, which is stored both ways.
    # The observations name remedy → error; the row that points the other
    # way must not carry them.
    graph, storage = await make_graph(temp_db_path, (REMEDY, ERROR, "fixes"))
    try:
        await graph.record_evidence(REMEDY, ERROR, observation())
        assert await graph.store_association(REMEDY, ERROR, 0.7, ["semantic"], INFERRED)
        assert NAMESPACE in (await edge(graph, relationship_type="related"))["metadata"]
        reverse = await edge(graph, ERROR, REMEDY, "related")
        assert NAMESPACE not in reverse["metadata"]
    finally:
        await close(graph, storage)


async def test_the_reverse_row_keeps_the_observations_that_name_it(temp_db_path):
    # Re-inference may pass the pair the other way for a type that is stored
    # both ways. The row it replaces then, remedy → error, is the row the
    # observations name; the row that points the other way is not.
    graph, storage = await make_graph(temp_db_path, (REMEDY, ERROR, "fixes"))
    try:
        await graph.record_evidence(REMEDY, ERROR, observation())
        assert await graph.store_association(ERROR, REMEDY, 0.7, ["semantic"], INFERRED)
        replaced = await edge(graph, relationship_type="related")
        assert observations(replaced) == {"o1": observation()}
        other_way = await edge(graph, ERROR, REMEDY, "related")
        assert NAMESPACE not in other_way["metadata"]
        # When inference draws the fixes edge again, the observation counts.
        assert await graph.store_association(
            REMEDY, ERROR, 0.8, ["semantic"], INFERRED, relationship_type="fixes"
        )
        assert observations(await edge(graph)) == {"o1": observation()}
    finally:
        await close(graph, storage)


async def test_another_type_on_the_row_lends_the_observations_to_no_claim(
    temp_db_path,
):
    # A later run may label the pair otherwise. The observations name the
    # claim that remedy fixes error: they stay on the row, are read by no
    # other claim, and count again when the row is fixes once more.
    graph, storage = await make_graph(temp_db_path, (REMEDY, ERROR, "fixes"))
    try:
        await graph.record_evidence(REMEDY, ERROR, observation())
        assert await graph.store_association(
            REMEDY, ERROR, 0.7, ["semantic"], INFERRED, relationship_type="causes"
        )
        assert observations(await edge(graph, relationship_type="causes")) == {
            "o1": observation(),
        }
        assert await edge(graph) is None
        with pytest.raises(ValueError, match="no fixes edge runs"):
            await graph.record_evidence(REMEDY, ERROR, observation("o2"))
        assert await graph.store_association(
            REMEDY, ERROR, 0.8, ["semantic"], INFERRED, relationship_type="fixes"
        )
        assert observations(await edge(graph)) == {"o1": observation()}
    finally:
        await close(graph, storage)


async def test_a_record_made_between_the_read_and_the_replace_is_kept(
    graph, monkeypatch
):
    # Two storages on one file, as two processes would be: the lock of the
    # first does not reach the second.
    other = GraphStorage(graph.db_path)
    await other._get_connection()
    started = threading.Event()
    outcome = {}

    def record_meanwhile():
        started.set()
        try:
            outcome["status"] = asyncio.run(
                other.record_evidence(REMEDY, ERROR, observation("o2"))
            )
        except Exception as exc:
            outcome["error"] = exc

    read = graph_module._stored_applicability
    writer = []

    def read_then_pause(metadata_json):
        # store_association has read the row and has not replaced it yet.
        if not writer:
            writer.append(threading.Thread(target=record_meanwhile))
            writer[0].start()
            assert started.wait(5)
            writer[0].join(0.5)
            # Still waiting: the row was read under the write lock.
            assert writer[0].is_alive()
        return read(metadata_json)

    try:
        monkeypatch.setattr(graph_module, "_stored_applicability", read_then_pause)
        await graph.record_evidence(REMEDY, ERROR, observation())
        assert await graph.store_association(
            REMEDY, ERROR, 0.9, ["semantic"], INFERRED, relationship_type="fixes"
        )
        writer[0].join(10)
        assert "error" not in outcome, outcome
        assert outcome["status"] == "recorded"
        assert sorted(observations(await edge(graph))) == ["o1", "o2"]
    finally:
        await other.close()


async def test_a_record_of_another_version_is_left_as_it_is(temp_db_path):
    graph, storage = await make_graph(temp_db_path, (REMEDY, ERROR, "fixes"))
    try:
        later = {**INFERRED, NAMESPACE: {"version": 2, "observations": {"x": {}}}}
        await write_metadata(graph, later)
        before = await edge(graph)
        with pytest.raises(ValueError, match="cannot extend"):
            await graph.record_evidence(REMEDY, ERROR, observation())
        assert await edge(graph) == before
    finally:
        await close(graph, storage)


async def test_a_record_that_names_another_pair_cannot_be_extended(temp_db_path):
    graph, storage = await make_graph(temp_db_path, (REMEDY, ERROR, "fixes"))
    try:
        other_pair = new_namespace(ERROR, REMEDY)
        other_pair["observations"]["o1"] = observation()
        await write_metadata(graph, {**INFERRED, NAMESPACE: other_pair})
        with pytest.raises(ValueError, match="cannot extend"):
            await graph.record_evidence(REMEDY, ERROR, observation("o2"))
    finally:
        await close(graph, storage)


async def test_deleting_the_edge_deletes_its_observations(graph):
    await graph.record_evidence(REMEDY, ERROR, observation())
    assert await graph.delete_association(REMEDY, ERROR)
    assert await edge(graph) is None


async def test_get_directed_edge_reads_one_direction_and_one_type(temp_db_path):
    # A pair holds one row, so the second edge needs a third memory.
    graph, storage = await make_graph(
        temp_db_path, (REMEDY, ERROR, "fixes"), (ERROR, OTHER, "related"),
    )
    try:
        forward = await edge(graph)
        assert (forward["source_hash"], forward["target_hash"]) == (REMEDY, ERROR)
        assert forward["metadata"] == INFERRED
        # Neither the reverse direction of the pair nor another type on it.
        assert await edge(graph, ERROR, REMEDY) is None
        assert await edge(graph, relationship_type="related") is None
        assert await edge(graph, ERROR, OTHER, "fixes") is None
        reverse_side = await edge(graph, ERROR, OTHER, "related")
        assert reverse_side["relationship_type"] == "related"
    finally:
        await close(graph, storage)


async def test_get_incoming_sources_reads_one_direction_and_one_type(temp_db_path):
    remedies = ["1" * 64, "2" * 64, "3" * 64]
    graph, storage = await make_graph(
        temp_db_path,
        *[(remedy, ERROR, "fixes") for remedy in remedies],
        (ERROR, OTHER, "fixes"),  # out of the error: not a remedy of it
        (OTHER, ERROR, "causes"),  # another claim on the error
    )
    try:
        # No evidence recorded: in hash order, and how many there are behind the page.
        assert await graph.get_incoming_sources(ERROR, "fixes", limit=2) == (
            remedies[:2], 3,
        )
        assert await graph.get_incoming_sources(ERROR, "fixes", limit=0) == ([], 3)
        # Without a limit the count is what was read.
        assert await graph.get_incoming_sources(ERROR, "fixes") == (remedies, 3)
        # Hashes the caller holds are left out, on the page and in the count.
        assert await graph.get_incoming_sources(
            ERROR, "fixes", exclude=remedies[:1]
        ) == (remedies[1:], 2)
        assert await graph.get_incoming_sources(ERROR, "causes") == ([OTHER], 1)
        assert await graph.get_incoming_sources(OTHER, "fixes") == ([ERROR], 1)
    finally:
        await close(graph, storage)


async def store_remedies(storage, count):
    """``count`` stored memories, in hash order, to put ``fixes`` edges on."""
    hashes = []
    for index in range(count):
        content = f"Remedy number {index} for the locked database."
        memory = Memory(
            content=content, content_hash=generate_content_hash(content), tags=["t"]
        )
        ok, message = await storage.store(memory, skip_semantic_dedup=True)
        assert ok, message
        hashes.append(memory.content_hash)
    return sorted(hashes)


async def test_recorded_evidence_comes_before_the_cap(temp_db_path):
    remedies = [str(digit) * 64 for digit in range(1, 6)]
    graph, storage = await make_graph(
        temp_db_path, *[(remedy, ERROR, "fixes") for remedy in remedies]
    )
    try:
        await graph.record_evidence(remedies[4], ERROR, observation())
        await graph.record_evidence(remedies[2], ERROR, observation())
        # Metadata nothing can parse, or a namespace that holds no record,
        # does not fail the read and does not count as evidence.
        conn = await graph._get_connection()
        conn.executemany(
            "UPDATE memory_graph SET metadata = ? WHERE source_hash = ?",
            [("{broken", remedies[1]), (json.dumps({NAMESPACE: None}), remedies[3])],
        )
        conn.commit()

        assert await graph.get_incoming_sources(ERROR, "fixes", limit=3) == (
            [remedies[2], remedies[4], remedies[0]], 5,
        )
    finally:
        await close(graph, storage)


async def test_superseded_sources_take_no_place_and_are_not_counted(temp_db_path):
    graph, storage = await make_graph(temp_db_path)
    try:
        remedies = await store_remedies(storage, 5)
        for remedy in remedies:
            assert await graph.store_association(
                remedy, ERROR, 0.8, ["semantic"], INFERRED, relationship_type="fixes"
            )
        # A record on a replaced remedy does not bring it back.
        await graph.record_evidence(remedies[0], ERROR, observation())
        assert await storage.mark_superseded_batch(
            [(remedies[4], old) for old in remedies[:3]]
        ) == 3

        assert await graph.get_incoming_sources(ERROR, "fixes", limit=1) == (
            [remedies[3]], 2,
        )
        assert await graph.get_incoming_sources(ERROR, "fixes") == (remedies[3:], 2)
    finally:
        await close(graph, storage)
