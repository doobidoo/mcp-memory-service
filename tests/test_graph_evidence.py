"""memory_graph record_evidence and memory_explore context, end to end (#1580).

A real sqlite-vec store holds the RFC's cast: an error, two learnings that
remedy it under different conditions, and a note that is not a remedy. The
two learnings are linked to the error by ``fixes`` edges, as inference would
store them. The schedules in tests/test_applicability_sqlite_case.py are
what was tried; their outcomes are recorded here through the tool, and the
view is read back through memory_explore.

Candidate retrieval is the one thing held fixed, so the order the view
starts from is known. Entity discovery, the knowledge map, the graph and
the scope gate all run for real.
"""

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mcp_memory_service.models.applicability import NAMESPACE
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.server.handlers import graph as graph_handlers
from mcp_memory_service.storage.graph import GraphStorage
from mcp_memory_service.storage.milvus_graph import MilvusGraphStorage
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash

HELD = {
    "sqlite.extended_code": 5,
    "sqlite.transaction_phase": "writer_held_at_begin",
}
STALE = {
    "sqlite.extended_code": 517,
    "sqlite.transaction_phase": "stale_read_snapshot",
}
INFERRED = {"discovery_method": "semantic", "relationship_confidence": 0.8}
CAST = [
    (
        "error",
        "SqliteError: database is locked (SQLITE_BUSY) while the sync job "
        "wrote during a crawl.",
        "error",
    ),
    (
        "wait",
        "When SQLite reports database is locked, wait briefly and retry: the "
        "writer still holds its transaction at BEGIN.",
        "learning",
    ),
    (
        "reread",
        "When SQLite reports database is locked on a stale read snapshot (517), "
        "roll back, read again and recompute. Retrying the stale transaction "
        "fails again.",
        "learning",
    ),
    (
        "note",
        "SQLite in WAL mode lets readers proceed while a writer is active.",
        "reference",
    ),
]


@pytest.fixture
async def case(temp_db_path, monkeypatch):
    """The store, its graph, a server over them, and retrieval held fixed."""
    storage = SqliteVecMemoryStorage(os.path.join(temp_db_path, "evidence.db"))
    await storage.initialize()
    graph = GraphStorage(storage.db_path)
    hashes = {}
    for name, content, memory_type in CAST:
        memory = Memory(
            content=content,
            content_hash=generate_content_hash(content),
            tags=["__test__"],
            memory_type=memory_type,
            created_at=time.time(),
        )
        ok, message = await storage.store(memory)
        assert ok, message
        hashes[name] = memory.content_hash
        assert await graph.store_entity_link(memory.content_hash, "SQLite", "tool")
    for remedy in ("wait", "reread"):
        assert await graph.store_association(
            hashes[remedy], hashes["error"], 0.8, ["semantic"], INFERRED,
            relationship_type="fixes",
        )

    monkeypatch.setattr(
        graph_handlers, "get_graph_storage", AsyncMock(return_value=graph)
    )
    # Most relevant first, as storage.retrieve would rank them: the note,
    # then bounded waiting, then rollback + reread.
    monkeypatch.setattr(
        graph_handlers, "_retrieve_candidates", retrieval(
            (hashes["note"], 0.9), (hashes["wait"], 0.8), (hashes["reread"], 0.7),
        )
    )
    server = MemoryServer(
        storage=storage, consolidator=None, consolidation_scheduler=None
    )
    # more: the remedies a test adds, by name
    state = SimpleNamespace(
        storage=storage, graph=graph, hashes=hashes, server=server, more={}
    )
    yield state
    await graph.close()
    await storage.close()


def retrieval(*scored):
    async def _retrieve(storage, query, n_results, tags, store):
        return [
            SimpleNamespace(
                memory=SimpleNamespace(content_hash=content_hash, content="chunk"),
                relevance_score=score,
            )
            for content_hash, score in scored
        ]
    return _retrieve


def record(case, outcome, conditions, observation_id, remedy="wait", **overrides):
    arguments = {
        "action": "record_evidence",
        "remedy_hash": case.hashes[remedy] if remedy in case.hashes else remedy,
        "error_hash": case.hashes["error"],
        "observation_id": observation_id,
        "outcome": outcome,
        "conditions": conditions,
        "evidence_ref": f"tests/test_applicability_sqlite_case.py#{observation_id}",
        "observed_at": "2026-12-21T02:00:00Z",
        "environment": "Python 3.12 / SQLite 3.46.1 / Linux",
    }
    arguments.update(overrides)
    return arguments


async def record_graph(case, arguments):
    result = await graph_handlers.handle_memory_graph(case.server, arguments)
    return json.loads(result[0].text)


async def explore(case, **arguments):
    request = {"query": "database is locked", "chunks_per_entity": 10, **arguments}
    result = await graph_handlers.handle_memory_explore(case.server, request)
    return json.loads(result[0].text)


def context(case, facts=None):
    named = {"error_hash": case.hashes["error"]}
    if facts is not None:
        named["facts"] = facts
    return named


def names(case, response):
    return {content_hash: name for name, content_hash in case.hashes.items()}


def order(case, response):
    by_hash = names(case, response)
    return [by_hash[c["hash"]] for c in response["entities"][0]["top_chunks"]]


def marked(case, response):
    """applicability by name, for the chunks that carry one."""
    by_hash = names(case, response)
    return {
        by_hash[c["hash"]]: c["applicability"]
        for c in response["entities"][0]["top_chunks"]
        if "applicability" in c
    }


def joined(case, response):
    """The joined remedies by name and verdict, in the order they are listed."""
    by_hash = {**names(case, response), **case.more}
    return [
        f"{by_hash[c['hash']]} [{c['applicability']['verdict']}]"
        for c in response["context"]["joined"]
    ]


def counts(response):
    """The counts of a context report."""
    return {
        key: response["context"][key]
        for key in (
            "remedies", "matches", "mismatches", "unknown", "held_back", "unexamined"
        )
    }


def verdicts_of(response):
    """The verdicts of the joined remedies, in the order they are listed."""
    return [
        entry["applicability"]["verdict"] for entry in response["context"]["joined"]
    ]


async def add_remedy(case, name, content, memory_type="learning", tags=("__test__",),
                     **store_arguments):
    """One more memory that claims to remedy the error, with its fixes edge."""
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=list(tags),
        memory_type=memory_type,
        created_at=time.time(),
    )
    ok, message = await case.storage.store(
        memory, skip_semantic_dedup=True, **store_arguments
    )
    assert ok, message
    assert await case.graph.store_association(
        memory.content_hash, case.hashes["error"], 0.8, ["semantic"], INFERRED,
        relationship_type="fixes",
    )
    case.more[memory.content_hash] = name
    return memory


def only_the_note_is_retrieved(case, monkeypatch):
    """Hold retrieval to the note, so every remedy is one it left out."""
    monkeypatch.setattr(
        graph_handlers,
        "_retrieve_candidates",
        retrieval((case.hashes["note"], 0.9)),
    )


async def observations_on(case, remedy):
    edge = await case.graph.get_directed_edge(
        case.hashes[remedy], case.hashes["error"], "fixes"
    )
    return edge["metadata"].get(NAMESPACE, {}).get("observations", {})


async def seeded(case):
    """The three observations the RFC's table evaluated."""
    for arguments in (
        record(case, "success", HELD, "held-wait"),
        record(case, "failure", STALE, "stale-wait"),
        record(case, "success", STALE, "stale-reread", remedy="reread"),
    ):
        assert (await record_graph(case, arguments))["status"] == "recorded"


async def test_a_read_scope_cannot_record_evidence(case, monkeypatch):
    server = case.server
    report = record(case, "success", HELD, "o1")
    assert await server.tool_requires_write("memory_graph", report)
    for action in graph_handlers.GRAPH_WRITE_ACTIONS:
        assert await server.tool_requires_write("memory_graph", {"action": action})
    for action in graph_handlers.GRAPH_READ_ACTIONS:
        assert not await server.tool_requires_write("memory_graph", {"action": action})

    monkeypatch.setattr(server, "_caller_scope_str", lambda: "read")
    with pytest.raises(PermissionError, match="insufficient_scope"):
        await server.call_tool("memory_graph", report)
    assert await observations_on(case, "wait") == {}


async def test_a_write_scope_records_through_the_tool(case, monkeypatch):
    monkeypatch.setattr(case.server, "_caller_scope_str", lambda: "read write")
    result = await case.server.call_tool(
        "memory_graph", record(case, "success", HELD, "o1")
    )
    assert json.loads(result[0].text)["status"] == "recorded"
    assert "o1" in await observations_on(case, "wait")


async def test_record_evidence_says_what_it_did(case):
    first = await record_graph(case, record(case, "success", HELD, "o1"))
    assert first == {
        "success": True,
        "status": "recorded",
        "remedy_hash": case.hashes["wait"],
        "error_hash": case.hashes["error"],
        "observation_id": "o1",
        "outcome": "success",
    }
    again = await record_graph(
        case,
        record(case, "success", HELD, "o1", observed_at="2026-12-21T04:00:00+02:00"),
    )
    assert again["status"] == "already recorded"


@pytest.mark.parametrize("change, refused_because", [
    ({"outcome": "worked"}, "outcome must be one of"),
    ({"conditions": {"sqlite.locked": "yes"}}, "unknown fact 'sqlite.locked'"),
    (
        {"conditions": {"sqlite.extended_code": 261}},
        "is not a value of 'sqlite.extended_code'",
    ),
    ({"conditions": {}}, "at least one fact"),
    ({"evidence_ref": ""}, "evidence_ref is required"),
    ({"observed_at": "earlier today"}, "ISO 8601"),
    ({"observation_id": "has spaces"}, "observation_id must start with"),
    ({"remedy_hash": "  "}, "remedy_hash is required"),
    ({"error_hash": None}, "error_hash is required"),
])
async def test_a_report_outside_the_contract_is_refused(case, change, refused_because):
    arguments = record(case, "success", HELD, "o1")
    arguments.update(change)
    result = await record_graph(case, arguments)
    assert result["success"] is False
    assert refused_because in result["error"]
    assert await observations_on(case, "wait") == {}


async def test_an_observation_needs_the_fixes_edge(case):
    # The note is not a remedy of the error, and the error is not a remedy.
    for remedy in ("note", "error"):
        result = await record_graph(
            case, record(case, "success", HELD, "o1", remedy=remedy)
        )
        assert result["success"] is False
        assert "no fixes edge runs from the remedy to the error" in result["error"]

    # An edge the other way round is a different claim, and the error says so.
    assert await case.graph.store_association(
        case.hashes["error"], case.hashes["note"], 0.5, ["semantic"], INFERRED,
        relationship_type="fixes",
    )
    result = await record_graph(
        case, record(case, "success", HELD, "o1", remedy="note")
    )
    assert result["success"] is False
    assert "runs the other way" in result["error"]
    assert await observations_on(case, "wait") == {}


async def test_the_same_id_with_different_content_is_refused(case):
    await record_graph(case, record(case, "success", HELD, "o1"))
    refused = await record_graph(case, record(case, "failure", HELD, "o1"))
    assert refused["success"] is False
    assert "already recorded with different content" in refused["error"]
    stored = await observations_on(case, "wait")
    assert [observation["outcome"] for observation in stored.values()] == ["success"]


async def test_another_attempt_in_the_same_second_is_not_a_repeat(case):
    first = record(case, "success", HELD, "o1", observed_at="2026-12-21T02:00:00.100Z")
    assert (await record_graph(case, first))["status"] == "recorded"
    later = record(case, "success", HELD, "o1", observed_at="2026-12-21T02:00:00.900Z")
    refused = await record_graph(case, later)
    assert refused["success"] is False
    assert "already recorded with different content" in refused["error"]


async def test_explore_without_context_is_unchanged(case):
    await seeded(case)
    response = await explore(case)
    assert set(response) == {"entities", "count"}
    assert order(case, response) == ["note", "wait", "reread"]
    assert marked(case, response) == {}


@pytest.mark.parametrize(
    "facts, expected, verdicts, counts",
    [
        (
            HELD,
            ["wait", "note", "reread"],
            {"wait": "matches", "reread": "unknown"},
            {"remedies": 2, "matches": 1, "mismatches": 0, "unknown": 1},
        ),
        (
            STALE,
            ["reread", "note", "wait"],
            {"reread": "matches", "wait": "mismatches"},
            {"remedies": 2, "matches": 1, "mismatches": 1, "unknown": 0},
        ),
    ],
)
async def test_explore_prefers_the_remedy_recorded_under_the_callers_conditions(
    case, facts, expected, verdicts, counts
):
    await seeded(case)
    error_hash = case.hashes["error"]

    async def fixes_edges():
        return [
            await case.graph.get_directed_edge(case.hashes[name], error_hash, "fixes")
            for name in ("wait", "reread")
        ]

    edges_before = await fixes_edges()
    response = await explore(case, context=context(case, facts))

    assert order(case, response) == expected
    marks = marked(case, response)
    assert {name: marks[name]["verdict"] for name in marks} == verdicts
    # Both conditionally valid learnings stay in the view; the note, which is
    # not a remedy, is not marked and keeps its place.
    assert set(order(case, response)) == {"note", "wait", "reread"}
    # Nothing was left out of the view, so nothing is joined.
    assert response["context"] == {
        "error_hash": case.hashes["error"], "status": "evaluated", **counts,
        "joined": [], "held_back": 0, "unexamined": 0,
    }
    # Reading the view writes nothing: no contradiction, no supersession.
    assert await fixes_edges() == edges_before


async def test_each_context_names_the_observation_it_rests_on(case):
    await seeded(case)
    under_held = marked(case, await explore(case, context=context(case, HELD)))
    assert under_held["wait"] == {
        "verdict": "matches",
        "observations": [{"id": "held-wait", "outcome": "success"}],
        "note": "",
    }
    assert under_held["reread"]["note"] == "no observation under these conditions"

    under_stale = marked(case, await explore(case, context=context(case, STALE)))
    assert under_stale["wait"] == {
        "verdict": "mismatches",
        "observations": [{"id": "stale-wait", "outcome": "failure"}],
        "note": "recorded as failing under these conditions",
    }
    assert under_stale["reread"]["observations"] == [
        {"id": "stale-reread", "outcome": "success"}
    ]


async def test_a_report_under_fewer_facts_does_not_move_a_remedy(case):
    # A success on record with only the code, and a failure under the code
    # and the phase the caller sees: the failure is what the view answers.
    for arguments in (
        record(case, "success", {"sqlite.extended_code": 517}, "code-only"),
        record(case, "failure", STALE, "stale-wait"),
        record(case, "success", STALE, "stale-reread", remedy="reread"),
    ):
        assert (await record_graph(case, arguments))["status"] == "recorded"

    response = await explore(case, context=context(case, STALE))
    assert order(case, response) == ["reread", "note", "wait"]
    assert marked(case, response)["wait"] == {
        "verdict": "mismatches",
        "observations": [{"id": "stale-wait", "outcome": "failure"}],
        "note": "recorded as failing under these conditions",
    }
    # The broad report stays on the edge, and a context that names only the
    # code is the one it answers.
    only_code = marked(
        case, await explore(case, context=context(case, {"sqlite.extended_code": 517}))
    )
    assert only_code["wait"]["verdict"] == "matches"


async def test_the_bare_error_message_is_context_missing(case):
    await seeded(case)
    response = await explore(case, context=context(case))
    assert response["context"]["status"] == "context missing"
    # Nothing is guessed: every remedy is unknown, no observation is offered
    # as a success, and the order is the retrieval order.
    assert order(case, response) == ["note", "wait", "reread"]
    for name in ("wait", "reread"):
        applicability = marked(case, response)[name]
        assert applicability["verdict"] == "unknown"
        assert applicability["observations"] == []
        assert applicability["note"] == "context missing"


async def test_a_context_that_names_nothing_known_is_an_error(case):
    await seeded(case)
    unknown_hash = await explore(
        case, context={"error_hash": "f" * 64, "facts": STALE}
    )
    assert unknown_hash["success"] is False
    assert "not a memory in this store" in unknown_hash["error"]

    unknown_fact = await explore(
        case,
        context={"error_hash": case.hashes["error"], "facts": {"sqlite.locked": "yes"}},
    )
    assert "unknown fact" in unknown_fact["error"]

    no_hash = await explore(case, context={"facts": STALE})
    assert "context.error_hash is required" in no_hash["error"]


async def test_a_record_this_version_cannot_read_is_unknown(case):
    await seeded(case)
    conn = await case.graph._get_connection()
    async with case.graph._lock:
        conn.execute(
            "UPDATE memory_graph SET metadata = ? "
            "WHERE source_hash = ? AND target_hash = ?",
            (
                json.dumps({**INFERRED, NAMESPACE: {"version": 2, "observations": {}}}),
                case.hashes["wait"],
                case.hashes["error"],
            ),
        )
        conn.commit()

    response = await explore(case, context=context(case, HELD))
    assert marked(case, response)["wait"]["note"] == "no readable record"
    assert marked(case, response)["wait"]["verdict"] == "unknown"
    assert set(await explore(case)) == {"entities", "count"}


async def test_control_when_retrieval_already_ranks_the_remedy_first(case, monkeypatch):
    await seeded(case)
    monkeypatch.setattr(
        graph_handlers,
        "_retrieve_candidates",
        retrieval(
            (case.hashes["wait"], 0.9),
            (case.hashes["note"], 0.8),
            (case.hashes["reread"], 0.7),
        ),
    )
    before = order(case, await explore(case))
    response = await explore(case, context=context(case, HELD))
    # The baseline already put the matching remedy first. The context adds
    # its mark and changes no position: no improvement, and that is the result.
    assert order(case, response) == before
    assert marked(case, response)["wait"]["verdict"] == "matches"


async def test_milvus_refuses_the_write_and_reads_unknown(case, monkeypatch):
    milvus = MilvusGraphStorage.__new__(MilvusGraphStorage)
    milvus.has_edge = AsyncMock(
        side_effect=lambda source, target, relationship_type: (
            source == case.hashes["wait"] and target == case.hashes["error"]
        )
    )
    monkeypatch.setattr(graph_handlers, "STORAGE_BACKEND", "milvus")
    monkeypatch.setattr(
        graph_handlers, "get_graph_storage", AsyncMock(return_value=milvus)
    )

    refused = await record_graph(case, record(case, "success", HELD, "o1"))
    assert refused["success"] is False
    assert "milvus" in refused["error"]
    assert "upsert" in refused["error"]
    assert await observations_on(case, "wait") == {}

    knowledge_map = [
        {
            "top_chunks": [
                {"hash": case.hashes["note"], "content": "note", "relevance": 0.9},
                {"hash": case.hashes["wait"], "content": "wait", "relevance": 0.8},
            ]
        }
    ]
    _, report = await graph_handlers._annotate_applicability(
        case.storage, milvus, knowledge_map, context(case, STALE)
    )
    note, wait = knowledge_map[0]["top_chunks"]
    assert "applicability" not in note
    assert wait["applicability"] == {
        "verdict": "unknown",
        "observations": [],
        "note": graph_handlers._NOT_READ,
    }
    assert (report["remedies"], report["unknown"]) == (1, 1)
    # Nothing is joined there either: this graph has no reader for the edges
    # into one memory, and the report says so.
    assert report["joined"] == []
    assert (report["held_back"], report["unexamined"]) == (0, 0)
    assert report["note"] == graph_handlers._NOT_JOINED


async def test_a_remedy_retrieval_did_not_return_is_joined(case, monkeypatch):
    await seeded(case)
    monkeypatch.setattr(
        graph_handlers,
        "_retrieve_candidates",
        retrieval((case.hashes["note"], 0.9), (case.hashes["wait"], 0.8)),
    )
    reread_edge = await case.graph.get_directed_edge(
        case.hashes["reread"], case.hashes["error"], "fixes"
    )

    response = await explore(case, context=context(case, STALE))

    # The view is what it was: one entity, and the list retrieval made of it.
    assert order(case, response) == ["note", "wait"]
    assert marked(case, response)["wait"]["verdict"] == "mismatches"
    # The remedy retrieval left out is in the report, marked as a returned
    # one is and read from the store for its content.
    assert joined(case, response) == ["reread [matches]"]
    entry = response["context"]["joined"][0]
    assert set(entry) == {"hash", "content", "applicability"}
    assert entry["content"] == (
        "When SQLite reports database is locked on a stale read snapshot (517), "
        "roll back, read again and recompute. Retrying the stale transaction "
        "fails again."
    )
    assert entry["applicability"] == {
        "verdict": "matches",
        "observations": [{"id": "stale-reread", "outcome": "success"}],
        "note": "",
    }
    assert counts(response) == {
        "remedies": 2, "matches": 1, "mismatches": 1, "unknown": 0,
        "held_back": 0, "unexamined": 0,
    }
    # Reading it wrote nothing.
    assert await case.graph.get_directed_edge(
        case.hashes["reread"], case.hashes["error"], "fixes"
    ) == reread_edge


async def test_a_remedy_cut_by_chunks_per_entity_is_joined(case, monkeypatch):
    # The row of the acceptance run: retrieval ranked reread fourth for the
    # entity, and the third chunk cut it off.
    await seeded(case)
    monkeypatch.setattr(
        graph_handlers,
        "_retrieve_candidates",
        retrieval(
            (case.hashes["note"], 0.9), (case.hashes["wait"], 0.8),
            (case.hashes["error"], 0.75), (case.hashes["reread"], 0.7),
        ),
    )

    response = await explore(case, chunks_per_entity=3, context=context(case, STALE))

    assert order(case, response) == ["note", "error", "wait"]
    assert joined(case, response) == ["reread [matches]"]
    assert counts(response) == {
        "remedies": 2, "matches": 1, "mismatches": 1, "unknown": 0,
        "held_back": 0, "unexamined": 0,
    }


async def test_a_remedy_the_view_holds_is_not_listed_twice(case):
    await seeded(case)
    response = await explore(case, context=context(case, STALE))
    assert order(case, response) == ["reread", "note", "wait"]
    assert response["context"]["joined"] == []
    assert response["context"]["held_back"] == 0


async def test_with_no_store_given_only_the_default_store_is_read(case, monkeypatch):
    await seeded(case)
    foreign = await add_remedy(
        case, "foreign", "A remedy kept in another store.", store="other"
    )
    only_the_note_is_retrieved(case, monkeypatch)

    # Retrieval with no store searches the default one. The join reads under
    # the same store, so the other partition's remedy is not in the report.
    response = await explore(case, context=context(case, STALE))
    assert joined(case, response) == ["reread [matches]", "wait [mismatches]"]
    assert "A remedy kept in another store" not in json.dumps(response)

    # The error is read under it too: one kept in another store is refused.
    their_error = Memory(
        content="An error kept in another store.",
        content_hash=generate_content_hash("An error kept in another store."),
        tags=["__test__"],
        memory_type="error",
        created_at=time.time(),
    )
    ok, message = await case.storage.store(their_error, store="other")
    assert ok, message
    assert await case.graph.store_association(
        foreign.content_hash, their_error.content_hash, 0.8, ["semantic"], INFERRED,
        relationship_type="fixes",
    )
    named = {"error_hash": their_error.content_hash, "facts": STALE}
    refused = await explore(case, context=named)
    assert refused["success"] is False
    assert "not a memory in this store" in refused["error"]
    # Only an explicit "all" reads it, with the remedy of its own store.
    everywhere = await explore(case, store="all", context=named)
    assert joined(case, everywhere) == ["foreign [unknown]"]


async def test_only_a_fixes_edge_into_the_error_makes_a_remedy(case, monkeypatch):
    await seeded(case)
    hashes = case.hashes
    # The error does not remedy the note, and a note that leads to the error
    # is not a remedy of it.
    assert await case.graph.store_association(
        hashes["error"], hashes["note"], 0.5, ["semantic"], INFERRED,
        relationship_type="fixes",
    )
    assert await case.graph.store_association(
        hashes["note"], hashes["error"], 0.5, ["semantic"], INFERRED,
        relationship_type="causes",
    )
    monkeypatch.setattr(
        graph_handlers, "_retrieve_candidates", retrieval((hashes["wait"], 0.8))
    )

    response = await explore(case, context=context(case, STALE))
    assert order(case, response) == ["wait"]
    assert joined(case, response) == ["reread [matches]"]


async def test_a_remedy_in_another_store_is_not_joined(case, monkeypatch):
    await seeded(case)
    await add_remedy(case, "foreign", "A remedy kept in another store.", store="other")
    only_the_note_is_retrieved(case, monkeypatch)

    scoped = await explore(case, store="default", context=context(case, STALE))
    assert joined(case, scoped) == ["reread [matches]", "wait [mismatches]"]
    assert "A remedy kept in another store" not in json.dumps(scoped)

    everywhere = await explore(case, store="all", context=context(case, STALE))
    assert joined(case, everywhere) == [
        "reread [matches]", "foreign [unknown]", "wait [mismatches]",
    ]


async def test_edges_of_another_store_take_no_place_in_the_join(case, monkeypatch):
    await seeded(case)
    for index in range(5):
        await add_remedy(case, f"foreign{index}", f"Foreign remedy {index}.", store="other")
    monkeypatch.setattr(graph_handlers, "_MAX_JOINED_CANDIDATES", 2)
    only_the_note_is_retrieved(case, monkeypatch)

    # Seven edges and two reads. Whatever the hash order, the caller's own two
    # remedies are the ones read, and the other store's edges are not counted.
    for arguments in ({}, {"store": "default"}):
        response = await explore(case, context=context(case, STALE), **arguments)
        assert joined(case, response) == ["reread [matches]", "wait [mismatches]"]
        assert response["context"]["unexamined"] == 0

    everywhere = await explore(case, store="all", context=context(case, STALE))
    assert everywhere["context"]["unexamined"] == 5


async def test_with_no_store_given_the_backend_says_which_one_is_read(case, monkeypatch):
    await seeded(case)
    await add_remedy(case, "foreign", "A remedy kept in another store.", store="other")
    only_the_note_is_retrieved(case, monkeypatch)

    # Milvus retrieve() reads every store when none is given, so the error and
    # the remedies have to be read the same way there.
    async def reads_every_store(query, n_results=5, tags=None, store=None):
        raise AssertionError("retrieval is held fixed")

    monkeypatch.setattr(case.storage, "retrieve", reads_every_store)
    response = await explore(case, context=context(case, STALE))
    assert "foreign [unknown]" in joined(case, response)


async def test_a_superseded_remedy_is_not_joined(case, monkeypatch):
    await seeded(case)
    newer = await add_remedy(case, "newer", "A newer version of the rollback note.")
    assert await case.storage.mark_superseded_batch(
        [(newer.content_hash, case.hashes["reread"])]
    ) == 1
    only_the_note_is_retrieved(case, monkeypatch)

    # Retrieval hides a superseded memory, and the join does not bring it
    # back. The newer note remedies the error too.
    response = await explore(case, context=context(case, STALE))
    assert joined(case, response) == ["newer [unknown]", "wait [mismatches]"]


async def test_a_remedy_still_waiting_for_its_embedding_is_not_joined(
    case, monkeypatch
):
    await seeded(case)
    pending = await add_remedy(case, "pending", "A remedy stored moments ago.")
    case.storage.conn.execute(
        "UPDATE memories SET embedding_pending = 1 WHERE content_hash = ?",
        (pending.content_hash,),
    )
    case.storage.conn.commit()
    only_the_note_is_retrieved(case, monkeypatch)

    response = await explore(case, context=context(case, STALE))
    assert joined(case, response) == ["reread [matches]", "wait [mismatches]"]
    # Not counted either: its edge is left out before anything is read.
    assert (response["context"]["held_back"], response["context"]["unexamined"]) == (
        0, 0,
    )


async def test_a_type_the_search_hides_is_joined_only_under_a_tag_filter(
    case, monkeypatch
):
    await seeded(case)
    await add_remedy(
        case, "log", "Consolidation run 42: nothing was merged.",
        memory_type="consolidation-run",
    )
    only_the_note_is_retrieved(case, monkeypatch)

    plain = await explore(case, context=context(case, STALE))
    assert joined(case, plain) == ["reread [matches]", "wait [mismatches]"]

    # A tag filter is the ask for hidden types, as it is for retrieval.
    asked = await explore(case, tags=["__test__"], context=context(case, STALE))
    assert joined(case, asked) == [
        "reread [matches]", "log [unknown]", "wait [mismatches]",
    ]


async def test_a_tag_filter_applies_to_joined_remedies(case, monkeypatch):
    await seeded(case)
    await add_remedy(
        case, "tagged", "A remedy tagged for one project.",
        tags=("__test__", "project-x"),
    )
    only_the_note_is_retrieved(case, monkeypatch)

    # What the filter kept out of retrieval is not joined, and it is not
    # counted as held back either.
    nothing = await explore(case, tags=["no-such-tag"], context=context(case, STALE))
    assert nothing["context"]["joined"] == []
    assert counts(nothing) == {
        "remedies": 0, "matches": 0, "mismatches": 0, "unknown": 0,
        "held_back": 0, "unexamined": 0,
    }

    response = await explore(case, tags=["project-x"], context=context(case, STALE))
    assert joined(case, response) == ["tagged [unknown]"]


async def test_a_tag_is_read_as_retrieval_reads_it(case, monkeypatch):
    await seeded(case)
    only_the_note_is_retrieved(case, monkeypatch)

    # retrieve() strips the tag asked for, so a tag with space around it
    # matches a memory tagged without it. The join reads the filter the same
    # way.
    response = await explore(case, tags=[" __test__ "], context=context(case, STALE))
    assert joined(case, response) == ["reread [matches]", "wait [mismatches]"]


async def test_a_tag_is_compared_as_like_compares_it(case, monkeypatch):
    await seeded(case)
    await add_remedy(case, "tagged", "A remedy for one project.", tags=("Project-X",))
    await add_remedy(case, "accented", "A remedy for one team.", tags=("Équipe",))
    only_the_note_is_retrieved(case, monkeypatch)

    async def asked(*tags):
        response = await explore(case, tags=list(tags), context=context(case, STALE))
        return joined(case, response)

    # LIKE ignores the case of ASCII letters and of no others.
    assert await asked("project-x") == ["tagged [unknown]"]
    assert await asked("PROJECT-X") == ["tagged [unknown]"]
    assert await asked("ÉQUIPE") == ["accented [unknown]"]
    assert await asked("équipe") == []


async def test_only_the_tags_retrieval_uses_filter_the_join(case, monkeypatch):
    await seeded(case)
    await add_remedy(case, "tagged", "A remedy for one project.", tags=("project-x",))
    only_the_note_is_retrieved(case, monkeypatch)

    # retrieve() reads the first 100 tags and ignores the rest.
    others = [f"other-{index}" for index in range(100)]
    within = await explore(
        case, tags=[*others[:99], "project-x"], context=context(case, STALE)
    )
    assert joined(case, within) == ["tagged [unknown]"]
    beyond = await explore(
        case, tags=[*others, "project-x"], context=context(case, STALE)
    )
    assert joined(case, beyond) == []


async def test_the_joined_list_is_as_long_as_an_entity_list(case, monkeypatch):
    await seeded(case)
    for index in range(4):
        remedy = await add_remedy(case, f"extra{index}", f"Remedy {index} of it.")
        assert (await record_graph(
            case,
            record(
                case, "success", STALE, f"extra-{index}",
                remedy=remedy.content_hash,
            ),
        ))["status"] == "recorded"
    only_the_note_is_retrieved(case, monkeypatch)

    # Six remedies, none returned: five recorded under the caller's
    # conditions and one against them.
    two = await explore(case, chunks_per_entity=2, context=context(case, STALE))
    assert verdicts_of(two) == ["matches", "matches"]
    assert counts(two) == {
        "remedies": 2, "matches": 2, "mismatches": 0, "unknown": 0,
        "held_back": 4, "unexamined": 0,
    }

    ten = await explore(case, chunks_per_entity=10, context=context(case, STALE))
    assert verdicts_of(ten) == ["matches"] * 5 + ["mismatches"]
    assert counts(ten) == {
        "remedies": 6, "matches": 5, "mismatches": 1, "unknown": 0,
        "held_back": 0, "unexamined": 0,
    }

    # An error many notes claim to fix: a bounded number of edges is read, and
    # the rest is counted, not read.
    monkeypatch.setattr(graph_handlers, "_MAX_JOINED_CANDIDATES", 3)
    capped = await explore(case, chunks_per_entity=10, context=context(case, STALE))
    assert len(capped["context"]["joined"]) == 3
    assert capped["context"]["held_back"] == 0
    assert capped["context"]["unexamined"] == 3


async def test_a_recorded_remedy_is_joined_past_a_full_page(case, monkeypatch):
    extras = [
        await add_remedy(case, f"extra{index}", f"Remedy {index} of it.")
        for index in range(5)
    ]
    last = max(memory.content_hash for memory in extras)
    assert (await record_graph(
        case, record(case, "success", STALE, "tried", remedy=last)
    ))["status"] == "recorded"
    monkeypatch.setattr(graph_handlers, "_MAX_JOINED_CANDIDATES", 1)
    only_the_note_is_retrieved(case, monkeypatch)

    response = await explore(case, context=context(case, STALE))

    assert [entry["hash"] for entry in response["context"]["joined"]] == [last]
    assert verdicts_of(response) == ["matches"]


async def test_superseded_remedies_do_not_fill_the_page(case, monkeypatch):
    extras = sorted(
        [
            await add_remedy(case, f"extra{index}", f"Remedy {index} of it.")
            for index in range(5)
        ],
        key=lambda memory: memory.content_hash,
    )
    newest = extras[-1].content_hash
    replaced = [case.hashes["wait"], case.hashes["reread"]]
    replaced += [memory.content_hash for memory in extras[:-1]]
    assert await case.storage.mark_superseded_batch(
        [(newest, old) for old in replaced]
    ) == len(replaced)
    monkeypatch.setattr(graph_handlers, "_MAX_JOINED_CANDIDATES", 1)
    only_the_note_is_retrieved(case, monkeypatch)

    response = await explore(case, context=context(case, STALE))

    assert [entry["hash"] for entry in response["context"]["joined"]] == [newest]
    assert response["context"]["unexamined"] == 0


async def test_what_was_not_looked_at_is_not_held_back(case, monkeypatch):
    await seeded(case)
    for index in range(4):
        await add_remedy(case, f"extra{index}", f"Remedy {index} of it.")
    monkeypatch.setattr(graph_handlers, "_MAX_JOINED_CANDIDATES", 3)
    only_the_note_is_retrieved(case, monkeypatch)

    # Six remedies, none carrying the tag asked for. The three looked at are
    # filtered out, and the three behind them are not held back either:
    # nothing says whether they could be shown.
    response = await explore(case, tags=["no-such-tag"], context=context(case, STALE))
    assert response["context"]["joined"] == []
    assert counts(response) == {
        "remedies": 0, "matches": 0, "mismatches": 0, "unknown": 0,
        "held_back": 0, "unexamined": 3,
    }


async def test_the_join_reads_only_the_fixes_edges_into_the_error(case, monkeypatch):
    await seeded(case)
    only_the_note_is_retrieved(case, monkeypatch)

    # The reader of every edge touching a memory, as memory_search uses it
    # for expand_hops: it reads everything before anything is cut.
    every_edge = AsyncMock(side_effect=AssertionError("read every edge"))
    monkeypatch.setattr(case.graph, "get_incident_edges", every_edge)
    reads = []
    original = getattr(case.graph, "get_incoming_sources", None)

    async def counted(target_hash, relationship_type, **keywords):
        reads.append((target_hash, relationship_type, keywords))
        return await original(target_hash, relationship_type, **keywords)

    monkeypatch.setattr(case.graph, "get_incoming_sources", counted, raising=False)

    response = await explore(case, context=context(case, STALE))

    every_edge.assert_not_called()
    assert joined(case, response) == ["reread [matches]", "wait [mismatches]"]
    # The fixes edges into the error, less the view and the error itself, and
    # a limit on how many are read.
    assert reads == [(
        case.hashes["error"],
        "fixes",
        {
            "exclude": {case.hashes["note"], case.hashes["error"]},
            "limit": graph_handlers._MAX_JOINED_CANDIDATES,
            "store": "default",
        },
    )]


async def test_the_bare_error_message_joins_remedies_as_unknown(case, monkeypatch):
    await seeded(case)
    only_the_note_is_retrieved(case, monkeypatch)

    response = await explore(case, context=context(case))
    assert response["context"]["status"] == "context missing"
    # Nothing is guessed for a joined remedy either.
    assert sorted(joined(case, response)) == ["reread [unknown]", "wait [unknown]"]
    for entry in response["context"]["joined"]:
        assert entry["applicability"] == {
            "verdict": "unknown", "observations": [], "note": "context missing",
        }
