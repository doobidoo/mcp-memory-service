#!/usr/bin/env python3
"""
Acceptance run for applicability evidence on remedy edges (#1580).

Goes through the actual retrieval path and prints one JSON report, in the
order the RFC asks for:

1. seeds a synthetic corpus, its entity links and two ``fixes`` edges;
2. records the baseline view (``memory_explore``, no context);
3. runs the two SQLite schedules in a sandbox and records each outcome
   through ``memory_graph`` ``record_evidence``;
4. evaluates the view under each context and compares it with the baseline,
   at the default three chunks per entity and at ten;
5. runs the controls, the later-version record and the re-inference case.

Usage:
    python scripts/verification/verify_applicability_evidence.py <workdir>

``<workdir>`` is a fresh directory: the store and the sandbox databases are
written there. Nothing is read from a configured database. The ranking is
only meaningful with a real embedding model, so check
``embedding_backend`` in the report; a hash fallback ranks by hash.
"""

import asyncio
import importlib.util
import json
import os
import platform
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

QUERY = "database is locked"
HELD = {"sqlite.transaction_phase": "writer_held_at_begin"}
STALE = {"sqlite.transaction_phase": "stale_read_snapshot"}
INFERRED = {"discovery_method": "semantic", "relationship_confidence": 0.8}

# name, memory type, content, entities the fixture links it to. Synthetic and
# non-sensitive: a fictional team's notes about SQLite.
CORPUS = [
    (
        "error", "error",
        "Sync job failed: SqliteError: database is locked (SQLITE_BUSY) while "
        "writing crawl results.",
        ["SQLite", "sync job"],
    ),
    (
        "wait", "learning",
        "When SQLite reports database is locked because another connection still "
        "holds its write transaction, wait briefly and retry: the lock clears "
        "when that writer commits.",
        ["SQLite"],
    ),
    (
        "reread", "learning",
        "When SQLite reports database is locked with SQLITE_BUSY_SNAPSHOT (517), "
        "the read snapshot is stale: roll back, read again and recompute. "
        "Retrying the update in the same transaction fails again.",
        ["SQLite"],
    ),
    (
        "busy_timeout", "decision",
        "Decision: set PRAGMA busy_timeout to 5000 ms on every connection in "
        "the worker pool.",
        ["SQLite", "worker pool"],
    ),
    (
        "wal", "learning",
        "Enable WAL mode with PRAGMA journal_mode=WAL so that readers do not "
        "block writers.",
        ["SQLite", "WAL mode"],
    ),
    (
        "antivirus", "observation",
        "Observation: database is locked also showed up on a Windows laptop "
        "while an antivirus scanner held the file open; excluding the data "
        "directory fixed it.",
        ["SQLite", "antivirus"],
    ),
    (
        "begin_immediate", "pattern",
        "Pattern: begin write transactions with BEGIN IMMEDIATE so the write "
        "lock is taken up front.",
        ["worker pool"],
    ),
    (
        "short_transactions", "pattern",
        "Pattern: keep transactions short in request handlers and commit before "
        "calling external services.",
        ["worker pool"],
    ),
    (
        "no_such_table", "error",
        "Import failed: SqliteError: no such table: crawl_pages. The cause was a "
        "migration that had not run; running migrations at startup fixed it.",
        ["crawl_pages"],
    ),
    (
        "disk_io", "error",
        "Export failed: SqliteError: disk I/O error (1034). The volume was full; "
        "freeing space and running PRAGMA integrity_check fixed it.",
        ["exports"],
    ),
    (
        "long_transaction", "observation",
        "Observation: the dashboard read connection held a transaction open for "
        "the whole export.",
        ["exports"],
    ),
    (
        "batch_rows", "learning",
        "The importer batches 500 rows per transaction to keep each write lock "
        "brief.",
        ["importer"],
    ),
    (
        "vacuum", "decision",
        "Decision: the nightly VACUUM runs at 03:00 to keep the database "
        "compact.",
        ["maintenance"],
    ),
    (
        "mysql_deadlock", "learning",
        "MySQL deadlock (1213): roll back and retry the transaction after a "
        "short, random delay.",
        ["MySQL"],
    ),
    (
        "postgres_lock_timeout", "learning",
        "Postgres canceled a statement due to lock timeout; set lock_timeout and "
        "retry the statement.",
        ["Postgres"],
    ),
]


def now():
    """The UTC time in the form an observation stores."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def load_sqlite_case():
    """The schedules of tests/test_applicability_sqlite_case.py, to run them."""
    path = REPO_ROOT / "tests" / "test_applicability_sqlite_case.py"
    spec = importlib.util.spec_from_file_location("sqlite_case", path)
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    return case


async def run(workdir, db_path):
    """Do the five steps and return the report."""
    from mcp_memory_service.config import SQLITE_VEC_PATH, TYPED_EDGES_ENABLED
    from mcp_memory_service.models.applicability import NAMESPACE
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.server import MemoryServer
    from mcp_memory_service.server.handlers import graph as graph_handlers
    from mcp_memory_service.storage.graph import GraphStorage
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
    from mcp_memory_service.utils.hashing import generate_content_hash

    assert SQLITE_VEC_PATH == db_path, SQLITE_VEC_PATH
    environment = "Python {} / SQLite {} / onnxruntime {} / {}".format(
        platform.python_version(), sqlite3.sqlite_version,
        onnxruntime.__version__, platform.platform(),
    )

    storage = SqliteVecMemoryStorage(db_path)
    await storage.initialize()
    embedding_backend = type(storage.embedding_model).__name__
    graph = GraphStorage(db_path)

    # 1. the fixture
    hashes = {}
    for name, memory_type, content, entities in CORPUS:
        memory = Memory(
            content=content, content_hash=generate_content_hash(content),
            tags=["acceptance-1580"], memory_type=memory_type,
            created_at=time.time(),
        )
        ok, message = await storage.store(memory)
        assert ok, message
        hashes[name] = memory.content_hash
        for entity in entities:
            assert await graph.store_entity_link(memory.content_hash, entity, "concept")
    # Typed edges are off by default, so the fixture draws the two it needs.
    for remedy in ("wait", "reread"):
        assert await graph.store_association(
            hashes[remedy], hashes["error"], 0.8, ["semantic"], INFERRED,
            relationship_type="fixes",
        )
    server = MemoryServer(
        storage=storage, consolidator=None, consolidation_scheduler=None
    )
    remedies = (hashes["wait"], hashes["reread"])

    def names():
        return {content_hash: name for name, content_hash in hashes.items()}

    async def explore(query=QUERY, **extra):
        """memory_explore, as the tool handler serves it."""
        result = await graph_handlers.handle_memory_explore(
            server, {"query": query, **extra}
        )
        return json.loads(result[0].text)

    def view(response):
        """Every entity that has chunks, with its chunks in the returned order."""
        by_hash = names()
        return {
            entity["name"]: [
                by_hash.get(chunk["hash"], chunk["hash"])
                + (" [" + chunk["applicability"]["verdict"] + "]"
                   if "applicability" in chunk else "")
                for chunk in entity["top_chunks"]
            ]
            for entity in response["entities"] if entity["top_chunks"]
        }

    def counts(response):
        """The remedy counts of a context report."""
        context = response.get("context", {})
        return {
            key: context[key]
            for key in ("remedies", "matches", "mismatches", "unknown")
            if key in context
        }

    def remedy_order(response):
        """The remedies among the returned chunks, in the returned order."""
        by_hash = names()
        return [
            by_hash[chunk["hash"]]
            for entity in response["entities"]
            for chunk in entity["top_chunks"] if chunk["hash"] in remedies
        ]

    async def record(remedy, outcome, conditions, observation_id, evidence_ref,
                     observed_at=None):
        """memory_graph record_evidence, as the tool handler serves it."""
        arguments = {
            "action": "record_evidence",
            "remedy_hash": hashes[remedy],
            "error_hash": hashes["error"],
            "observation_id": observation_id,
            "outcome": outcome,
            "conditions": conditions,
            "evidence_ref": evidence_ref,
            "observed_at": observed_at or now(),
            "environment": environment,
        }
        result = await graph_handlers.handle_memory_graph(server, arguments)
        return arguments, json.loads(result[0].text)

    # 2. the baseline, its candidates recorded before the view is evaluated
    baseline = await explore()
    by_hash = names()
    sqlite_chunks = next(
        e for e in baseline["entities"] if e["name"] == "SQLite"
    )["top_chunks"]
    report = {
        "run_at": now(),
        "environment": environment,
        "embedding_backend": embedding_backend,
        "typed_edges_enabled": TYPED_EDGES_ENABLED,
        "query": QUERY,
        "target_error_hash": hashes["error"],
        "corpus": len(CORPUS),
        "baseline": {
            "context_in_response": "context" in baseline,
            "candidates": view(baseline),
            "relevance_of_the_sqlite_chunks": [
                {"name": by_hash.get(c["hash"]), "relevance": round(c["relevance"], 4)}
                for c in sqlite_chunks
            ],
            "remedies_retrieved": remedy_order(baseline),
        },
    }

    # 3. the sandbox attempt: the two schedules, run for real
    case = load_sqlite_case()
    sandbox = os.path.join(workdir, "sandbox")
    os.makedirs(sandbox)
    attempts = {}

    held_path = os.path.join(sandbox, "held.db")
    writer, agent, seen = case._held_writer(held_path)
    held_code = int(seen.value.sqlite_errorcode)
    released = threading.Event()

    def release():
        time.sleep(0.3)
        writer.execute("COMMIT")
        released.set()

    threading.Thread(target=release).start()
    waiting = case._connect(held_path, 5.0)
    started = time.monotonic()
    waiting.execute("BEGIN IMMEDIATE")
    waiting.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
    waiting.execute("COMMIT")
    attempts["bounded wait under a held writer"] = {
        "schedule": "writer holds BEGIN IMMEDIATE; a second connection waits, bounded",
        "error_seen": {"code": held_code, "name": seen.value.sqlite_errorname},
        "waited_s": round(time.monotonic() - started, 3),
        "outcome": "success" if case._value(waiting) == 101 else "uncertain",
    }
    waiting.close()
    agent.close()
    writer.close()
    assert released.wait(5)

    stale_code = None
    for remedy, path_name in (("wait", "stale_retry.db"),
                              ("reread", "stale_rollback.db")):
        path = os.path.join(sandbox, path_name)
        other, agent = case._stale_snapshot(path)
        codes = []
        try:
            agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
        except sqlite3.OperationalError as exc:
            codes.append(int(exc.sqlite_errorcode))
        attempt = {
            "schedule": "stale read snapshot; another writer committed",
            "error_seen": {"code": codes[0]} if codes else None,
            "remedy": "bounded waiting, i.e. retrying the stale transaction"
            if remedy == "wait" else "rollback, read again, recompute",
        }
        if codes:
            stale_code = codes[0]
        if remedy == "wait":
            for _ in range(3):
                time.sleep(0.2)
                try:
                    agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
                    codes.append(None)
                except sqlite3.OperationalError as exc:
                    codes.append(int(exc.sqlite_errorcode))
            attempt["retry_codes"] = codes[1:]
            attempt["outcome"] = "success" if codes[-1] is None else "failure"
        else:
            agent.execute("ROLLBACK")
            attempt["reread_v"] = case._value(agent)
            agent.execute("BEGIN IMMEDIATE")
            agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
            agent.execute("COMMIT")
            attempt["outcome"] = "success" if case._value(agent) == 101 else "uncertain"
        attempts[
            "bounded wait under a stale snapshot" if remedy == "wait"
            else "rollback + reread under a stale snapshot"
        ] = attempt
        agent.close()
        other.close()

    attempts["rollback + reread under a held writer"] = {
        "schedule": "not attempted; the RFC did not evaluate this pairing",
        "outcome": "not attempted",
    }
    log_path = os.path.join(sandbox, "attempts.json")
    with open(log_path, "w", encoding="utf-8") as handle:
        json.dump(attempts, handle, indent=2)
    report["sandbox_attempts"] = attempts

    held = {"sqlite.extended_code": held_code, **HELD}
    stale = {"sqlite.extended_code": stale_code, **STALE}
    report["recorded"] = []
    first_reports = {}
    for remedy, key, observation_id, anchor in (
        ("wait", "bounded wait under a held writer", "acceptance-held-wait", "#held"),
        ("wait", "bounded wait under a stale snapshot", "acceptance-stale-wait",
         "#stale_retry"),
        ("reread", "rollback + reread under a stale snapshot",
         "acceptance-stale-reread", "#stale_rollback"),
    ):
        arguments, result = await record(
            remedy, attempts[key]["outcome"], held if "held" in key else stale,
            observation_id, log_path + anchor,
        )
        first_reports[observation_id] = arguments
        report["recorded"].append({
            key: result[key]
            for key in ("observation_id", "status", "outcome", "error") if key in result
        })

    # 4. the view under each context. Twice: at the default three chunks per
    #    entity, and at ten, where the fourth chunk retrieval ranked for the
    #    entity is kept.
    async def under(base, facts, **arguments):
        """The entity that holds a remedy: before and after, and the marks."""
        context = {"error_hash": hashes["error"]}
        if facts is not None:
            context["facts"] = facts
        response = await explore(context=context, **arguments)
        entity = next(
            (e for e in response["entities"]
             if any(c["hash"] in remedies for c in e["top_chunks"])),
            None,
        )
        name = entity["name"] if entity else None
        plain = next((e for e in base["entities"] if e["name"] == name), None)
        by_hash = names()
        return {
            "context_status": response.get("context", {}).get("status"),
            "context_counts": counts(response),
            "before": None if plain is None
            else [by_hash.get(c["hash"]) for c in plain["top_chunks"]],
            "after": view(response).get(name) if name else None,
            "marks": None if entity is None else {
                by_hash[c["hash"]]: c["applicability"]
                for c in entity["top_chunks"] if "applicability" in c
            },
        }

    report["view"] = {}
    for label, arguments in (
        ("default: 3 chunks per entity", {}),
        ("10 chunks per entity", {"chunks_per_entity": 10}),
    ):
        base = await explore(**arguments)
        report["view"][label] = {
            "baseline_candidates": view(base).get("SQLite"),
            "remedies_retrieved": remedy_order(base),
            "writer_held_at_begin": await under(base, held, **arguments),
            "stale_read_snapshot": await under(base, stale, **arguments),
            "bare error message": await under(base, None, **arguments),
        }

    # 5a. the controls
    async def control(label, query, facts, **arguments):
        """The same query with and without a context, side by side."""
        context = {"error_hash": hashes["error"]}
        if facts is not None:
            context["facts"] = facts
        plain = await explore(query, **arguments)
        marked = await explore(query, context=context, **arguments)
        return {
            "case": label,
            "query": query,
            "arguments": arguments,
            "entities_returned": len(plain["entities"]),
            "chunks_returned": sum(len(e["top_chunks"]) for e in plain["entities"]),
            "remedies_in_order_without_context": remedy_order(plain),
            "remedies_in_order_with_context": remedy_order(marked),
            "context_counts": counts(marked),
            "view_with_context": view(marked),
        }

    report["controls"] = [
        await control(
            "the baseline already puts the matching remedy first",
            "stale read snapshot: roll back, read again and recompute", stale,
        ),
        await control(
            "the added conditions do not help: the code without the phase",
            QUERY, {"sqlite.extended_code": stale_code},
        ),
        await control(
            "a query about something else; retrieval is not empty, vector search "
            "always returns neighbours",
            "quarterly marketing budget allocation", stale,
        ),
        await control(
            "empty retrieval: a tag no memory carries",
            QUERY, stale, tags=["no-such-tag"],
        ),
    ]

    # 5b. a record from a later version, then the contract with the option off
    edge = await graph.get_directed_edge(hashes["reread"], hashes["error"], "fixes")
    original = edge["metadata"]
    later = {
        **INFERRED,
        NAMESPACE: {"version": 2, "observations": {"x": {"outcome": "success"}}},
    }
    conn = await graph._get_connection()

    async def put_metadata(metadata):
        """Write an edge's metadata directly, as another build would have."""
        async with graph._lock:
            conn.execute(
                "UPDATE memory_graph SET metadata = ? "
                "WHERE source_hash = ? AND target_hash = ?",
                (json.dumps(metadata), hashes["reread"], hashes["error"]),
            )
            conn.commit()

    await put_metadata(later)
    later_view = await explore(
        "stale read snapshot: roll back, read again and recompute",
        context={"error_hash": hashes["error"], "facts": stale},
    )
    reread_chunk = next(
        (c for e in later_view["entities"] for c in e["top_chunks"]
         if c["hash"] == hashes["reread"]),
        None,
    )
    report["later_version_record"] = {
        "reread_in_view": reread_chunk is not None,
        "applicability": None if reread_chunk is None
        else reread_chunk["applicability"],
        "option_off_keys": sorted(await explore()),
        "edge_metadata_untouched": (
            await graph.get_directed_edge(hashes["reread"], hashes["error"], "fixes")
        )["metadata"] == later,
    }
    await put_metadata(original)

    # 5c. re-inference, the same report again, and the same id with other content
    before = (await graph.get_directed_edge(
        hashes["wait"], hashes["error"], "fixes"))["metadata"]
    await graph.store_association(
        hashes["wait"], hashes["error"], 0.85, ["semantic"],
        {"discovery_method": "semantic", "relationship_confidence": 0.85,
         "needs_review": False},
        relationship_type="fixes",
    )
    after = (await graph.get_directed_edge(
        hashes["wait"], hashes["error"], "fixes"))["metadata"]
    original_report = first_reports["acceptance-held-wait"]

    async def resend(**changes):
        """The first report again, with whatever the caller changed."""
        _, result = await record(
            "wait", changes.get("outcome", original_report["outcome"]),
            original_report["conditions"], "acceptance-held-wait",
            original_report["evidence_ref"],
            observed_at=changes.get("observed_at", original_report["observed_at"]),
        )
        return {key: result[key] for key in ("status", "error") if key in result}

    report["reinference"] = {
        "observations_kept": after[NAMESPACE] == before[NAMESPACE],
        "inference_fields_recalculated": (
            after["relationship_confidence"], after["needs_review"]
        ) == (0.85, False),
        "the_same_report_again": await resend(),
        "the_same_id_with_another_outcome": await resend(outcome="failure"),
        "the_same_id_with_another_time": await resend(
            observed_at="2000-01-01T00:00:00Z"
        ),
    }

    # 5d. different conditions made no contradiction and no supersession
    report["no_contradiction_no_supersession"] = {
        "fixes_edges_still_there": [
            await graph.get_directed_edge(hashes[name], hashes["error"], "fixes")
            is not None
            for name in ("wait", "reread")
        ],
        "contradicts_edges": [
            pair for pair in (("wait", "error"), ("reread", "error"),
                              ("wait", "reread"))
            if await graph.get_directed_edge(
                hashes[pair[0]], hashes[pair[1]], "contradicts")
        ],
        "remedies_still_live": [
            (await storage.get_by_hash(hashes[name])) is not None
            for name in ("wait", "reread")
        ],
    }

    await graph.close()
    await storage.close()
    return report


def main():
    """Run in a fresh directory given as the only argument."""
    if len(sys.argv) != 2:
        sys.exit("usage: verify_applicability_evidence.py <workdir>")
    workdir = sys.argv[1]
    os.makedirs(workdir, exist_ok=True)
    db_path = os.path.join(workdir, "acceptance.db")
    os.environ["MCP_MEMORY_SQLITE_PATH"] = db_path
    os.environ["MCP_SEMANTIC_DEDUP_ENABLED"] = "false"
    os.environ.setdefault("MCP_MEMORY_ONNX_ALLOW_DOWNLOAD", "0")
    report = asyncio.run(run(workdir, db_path))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
