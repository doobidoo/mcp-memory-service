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
   at the default three chunks per entity and at ten; a remedy that
   retrieval left out of the view is reported as joined;
5. runs the controls, the later-version record and the re-inference case.

Usage:
    python scripts/verification/verify_applicability_evidence.py <workdir>

``<workdir>`` is a fresh directory: the store and the sandbox databases are
written there. Nothing is read from a configured database: the backend is
set to ``sqlite_vec`` for this process, whatever the service is set to.
The ranking is only meaningful with a real embedding model, so check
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
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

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


def now() -> str:
    """The UTC time in the form an observation stores."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def load_sqlite_case() -> ModuleType:
    """The schedules of tests/test_applicability_sqlite_case.py, to run them."""
    path = REPO_ROOT / "tests" / "test_applicability_sqlite_case.py"
    spec = importlib.util.spec_from_file_location("sqlite_case", path)
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    return case


class Seeded:
    """The seeded store and the tool calls the report is made of.

    ``hashes`` maps the name of a memory of the corpus to its hash. The
    remedies of the fixture are the memories ``wait`` and ``reread``.
    """

    def __init__(
        self,
        storage: Any,
        graph: Any,
        server: Any,
        handlers: ModuleType,
        hashes: Dict[str, str],
        environment: str,
    ) -> None:
        self.storage = storage
        self.graph = graph
        self.server = server
        self.handlers = handlers
        self.hashes = hashes
        self.environment = environment
        self.remedies = (hashes["wait"], hashes["reread"])

    async def close(self) -> None:
        await self.graph.close()
        await self.storage.close()

    def names(self) -> Dict[str, str]:
        """The hash of each memory in the corpus, by name."""
        return {content_hash: name for name, content_hash in self.hashes.items()}

    async def explore(self, query: str = QUERY, **extra: Any) -> Dict[str, Any]:
        """memory_explore, as the tool handler serves it."""
        result = await self.handlers.handle_memory_explore(
            self.server, {"query": query, **extra}
        )
        return json.loads(result[0].text)

    def view(self, response: Dict[str, Any]) -> Dict[str, List[str]]:
        """Every entity that has chunks, with its chunks in the returned order."""
        by_hash = self.names()
        return {
            entity["name"]: [
                by_hash.get(chunk["hash"], chunk["hash"])
                + (" [" + chunk["applicability"]["verdict"] + "]"
                   if "applicability" in chunk else "")
                for chunk in entity["top_chunks"]
            ]
            for entity in response["entities"] if entity["top_chunks"]
        }

    def counts(self, response: Dict[str, Any]) -> Dict[str, int]:
        """The remedy counts of a context report."""
        context = response.get("context", {})
        return {
            key: context[key]
            for key in (
                "remedies", "matches", "mismatches", "unknown",
                "held_back", "unexamined",
            )
            if key in context
        }

    def joined(self, response: Dict[str, Any]) -> List[str]:
        """The remedies of the error that no entity returned, name and verdict."""
        by_hash = self.names()
        return [
            by_hash.get(entry["hash"], entry["hash"])
            + " [" + entry["applicability"]["verdict"] + "]"
            for entry in response.get("context", {}).get("joined", [])
        ]

    def remedy_order(self, response: Dict[str, Any]) -> List[str]:
        """The remedies among the returned chunks, in the returned order."""
        by_hash = self.names()
        return [
            by_hash[chunk["hash"]]
            for entity in response["entities"]
            for chunk in entity["top_chunks"] if chunk["hash"] in self.remedies
        ]

    def context(self, facts: Optional[Dict[str, str]]) -> Dict[str, Any]:
        """The explore context of the error, with the facts when there are any."""
        context: Dict[str, Any] = {"error_hash": self.hashes["error"]}
        if facts is not None:
            context["facts"] = facts
        return context

    async def record(
        self,
        remedy: str,
        outcome: str,
        conditions: Dict[str, Any],
        observation_id: str,
        evidence_ref: str,
        observed_at: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """memory_graph record_evidence, as the tool handler serves it."""
        arguments = {
            "action": "record_evidence",
            "remedy_hash": self.hashes[remedy],
            "error_hash": self.hashes["error"],
            "observation_id": observation_id,
            "outcome": outcome,
            "conditions": conditions,
            "evidence_ref": evidence_ref,
            "observed_at": observed_at or now(),
            "environment": self.environment,
        }
        result = await self.handlers.handle_memory_graph(self.server, arguments)
        return arguments, json.loads(result[0].text)

    def remedy_entity(self, response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The returned entity that has a remedy among its chunks."""
        return next(
            (entity for entity in response["entities"]
             if any(c["hash"] in self.remedies for c in entity["top_chunks"])),
            None,
        )

    def before(
        self, base: Dict[str, Any], entity: Optional[Dict[str, Any]]
    ) -> Optional[List[str]]:
        """The entity's chunks in the view without a context, by name."""
        if entity is None:
            return None
        plain = next(
            (e for e in base["entities"] if e["name"] == entity["name"]), None
        )
        if plain is None:
            return None
        by_hash = self.names()
        return [by_hash.get(c["hash"]) for c in plain["top_chunks"]]

    def after(
        self, response: Dict[str, Any], entity: Optional[Dict[str, Any]]
    ) -> Optional[List[str]]:
        """The entity's chunks under the context, by name and with their marks."""
        if entity is None:
            return None
        return self.view(response).get(entity["name"])

    def marks(self, entity: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """The applicability of each remedy chunk of the entity, by name."""
        if entity is None:
            return None
        by_hash = self.names()
        return {
            by_hash[c["hash"]]: c["applicability"]
            for c in entity["top_chunks"] if "applicability" in c
        }

    async def under(
        self, base: Dict[str, Any], facts: Optional[Dict[str, str]], **arguments: Any
    ) -> Dict[str, Any]:
        """The entity that holds a remedy: before and after, and the marks."""
        response = await self.explore(context=self.context(facts), **arguments)
        entity = self.remedy_entity(response)
        return {
            "context_status": response.get("context", {}).get("status"),
            "context_counts": self.counts(response),
            "before": self.before(base, entity),
            "after": self.after(response, entity),
            "marks": self.marks(entity),
            "joined": self.joined(response),
        }

    async def control(
        self,
        label: str,
        query: str,
        facts: Optional[Dict[str, str]],
        **arguments: Any,
    ) -> Dict[str, Any]:
        """The same query with and without a context, side by side."""
        plain = await self.explore(query, **arguments)
        marked = await self.explore(query, context=self.context(facts), **arguments)
        return {
            "case": label,
            "query": query,
            "arguments": arguments,
            "entities_returned": len(plain["entities"]),
            "chunks_returned": sum(len(e["top_chunks"]) for e in plain["entities"]),
            "remedies_in_order_without_context": self.remedy_order(plain),
            "remedies_in_order_with_context": self.remedy_order(marked),
            "context_counts": self.counts(marked),
            "joined": self.joined(marked),
            "view_with_context": self.view(marked),
        }


async def seed(db_path: str) -> Tuple[Seeded, str]:
    """Step 1: the store with its corpus, entity links and two fixes edges.

    Returns it with the tool calls made on it, and the name of the
    embedding backend, which says whether the ranking means anything.
    """
    # Not at the top: a test loads this script as a module, without onnxruntime.
    import onnxruntime  # inline import

    from mcp_memory_service.config import SQLITE_VEC_PATH
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.server import MemoryServer
    from mcp_memory_service.server.handlers import graph as handlers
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
    seeded = Seeded(storage, graph, server, handlers, hashes, environment)
    return seeded, embedding_backend


async def baseline(
    seeded: Seeded, embedding_backend: str, typed_edges_enabled: Any
) -> Dict[str, Any]:
    """Step 2: the view without a context. It starts the report."""
    baseline = await seeded.explore()
    by_hash = seeded.names()
    sqlite_chunks = next(
        entity for entity in baseline["entities"] if entity["name"] == "SQLite"
    )["top_chunks"]
    return {
        "run_at": now(),
        "environment": seeded.environment,
        "embedding_backend": embedding_backend,
        "typed_edges_enabled": typed_edges_enabled,
        "query": QUERY,
        "target_error_hash": seeded.hashes["error"],
        "corpus": len(CORPUS),
        "baseline": {
            "context_in_response": "context" in baseline,
            "candidates": seeded.view(baseline),
            "relevance_of_the_sqlite_chunks": [
                {"name": by_hash.get(c["hash"]), "relevance": round(c["relevance"], 4)}
                for c in sqlite_chunks
            ],
            "remedies_retrieved": seeded.remedy_order(baseline),
        },
    }


def attempt_under_a_held_writer(
    case: ModuleType, sandbox: str
) -> Tuple[Dict[str, Any], int]:
    """The bounded wait under a writer that holds BEGIN IMMEDIATE, run for real.

    Returns the attempt and the code the error it was run against raised.
    """
    held_path = os.path.join(sandbox, "held.db")
    writer, agent, seen = case._held_writer(held_path)
    held_code = int(seen.value.sqlite_errorcode)
    released = threading.Event()

    def release() -> None:
        time.sleep(0.3)
        writer.execute("COMMIT")
        released.set()

    threading.Thread(target=release).start()
    waiting = case._connect(held_path, 5.0)
    started = time.monotonic()
    waiting.execute("BEGIN IMMEDIATE")
    waiting.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
    waiting.execute("COMMIT")
    attempt = {
        "schedule": "writer holds BEGIN IMMEDIATE; a second connection waits, bounded",
        "error_seen": {"code": held_code, "name": seen.value.sqlite_errorname},
        "waited_s": round(time.monotonic() - started, 3),
        "outcome": "success" if case._value(waiting) == 101 else "uncertain",
    }
    waiting.close()
    agent.close()
    writer.close()
    assert released.wait(5)
    return attempt, held_code


def first_update(agent: sqlite3.Connection) -> List[Optional[int]]:
    """The code of the first update on the connection: none, when it went through."""
    codes: List[Optional[int]] = []
    try:
        agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
    except sqlite3.OperationalError as exc:
        codes.append(int(exc.sqlite_errorcode))
    return codes


def retry_update(agent: sqlite3.Connection, codes: List[Optional[int]]) -> None:
    """Try the update once more and note its code, or None when it went through."""
    try:
        agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
        codes.append(None)
    except sqlite3.OperationalError as exc:
        codes.append(int(exc.sqlite_errorcode))


def bounded_wait(
    case: ModuleType,
    agent: sqlite3.Connection,
    attempt: Dict[str, Any],
    codes: List[Optional[int]],
) -> None:
    """The remedy of waiting: the same update again, three times."""
    for _ in range(3):
        time.sleep(0.2)
        retry_update(agent, codes)
    attempt["retry_codes"] = codes[1:]
    attempt["outcome"] = "success" if codes[-1] is None else "failure"


def rollback_and_reread(
    case: ModuleType, agent: sqlite3.Connection, attempt: Dict[str, Any]
) -> None:
    """The remedy of rolling back: read again, then the update in a new transaction."""
    agent.execute("ROLLBACK")
    attempt["reread_v"] = case._value(agent)
    agent.execute("BEGIN IMMEDIATE")
    agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
    agent.execute("COMMIT")
    attempt["outcome"] = "success" if case._value(agent) == 101 else "uncertain"


def attempt_under_a_stale_snapshot(
    case: ModuleType, path: str, waiting: bool
) -> Tuple[Dict[str, Any], Optional[int]]:
    """The stale read snapshot schedule under one remedy.

    Returns the attempt and the code its first update raised, if it did.
    """
    other, agent = case._stale_snapshot(path)
    codes = first_update(agent)
    attempt = {
        "schedule": "stale read snapshot; another writer committed",
        "error_seen": {"code": codes[0]} if codes else None,
        "remedy": ("bounded waiting, i.e. retrying the stale transaction"
                   if waiting else "rollback, read again, recompute"),
    }
    if waiting:
        bounded_wait(case, agent, attempt, codes)
    else:
        rollback_and_reread(case, agent, attempt)
    agent.close()
    other.close()
    return attempt, codes[0] if codes else None


def attempts_under_a_stale_snapshot(
    case: ModuleType, sandbox: str
) -> Tuple[Dict[str, Any], Optional[int]]:
    """The stale read snapshot schedule under each remedy, and the code it raised."""
    attempts = {}
    code = None
    for waiting, file_name, key in (
        (True, "stale_retry.db", "bounded wait under a stale snapshot"),
        (False, "stale_rollback.db", "rollback + reread under a stale snapshot"),
    ):
        attempts[key], seen = attempt_under_a_stale_snapshot(
            case, os.path.join(sandbox, file_name), waiting
        )
        if seen is not None:
            code = seen
    return attempts, code


def sandbox_attempts(workdir: str) -> Tuple[Dict[str, Any], int, Optional[int]]:
    """Step 3a: the schedules of the SQLite case, run for real in a sandbox.

    Returns the attempts by name and the two codes they raised. The log is
    written next to the sandbox databases; it is the evidence of a record.
    """
    sandbox = os.path.join(workdir, "sandbox")
    os.makedirs(sandbox)
    case = load_sqlite_case()
    held_attempt, held_code = attempt_under_a_held_writer(case, sandbox)
    attempts = {"bounded wait under a held writer": held_attempt}
    stale_attempts, stale_code = attempts_under_a_stale_snapshot(case, sandbox)
    attempts.update(stale_attempts)
    attempts["rollback + reread under a held writer"] = {
        "schedule": "not attempted; the RFC did not evaluate this pairing",
        "outcome": "not attempted",
    }
    with open(os.path.join(sandbox, "attempts.json"), "w", encoding="utf-8") as handle:
        json.dump(attempts, handle, indent=2)
    return attempts, held_code, stale_code


async def record_attempts(
    seeded: Seeded,
    attempts: Dict[str, Any],
    held: Dict[str, Any],
    stale: Dict[str, Any],
    log_path: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Step 3b: each outcome recorded on its remedy's edge, through memory_graph.

    Returns what memory_graph answered for each, and the first report sent,
    which step 5c sends again.
    """
    recorded = []
    first_report = None
    for remedy, key, observation_id, anchor in (
        ("wait", "bounded wait under a held writer", "acceptance-held-wait", "#held"),
        ("wait", "bounded wait under a stale snapshot", "acceptance-stale-wait",
         "#stale_retry"),
        ("reread", "rollback + reread under a stale snapshot",
         "acceptance-stale-reread", "#stale_rollback"),
    ):
        arguments, result = await seeded.record(
            remedy, attempts[key]["outcome"], held if "held" in key else stale,
            observation_id, log_path + anchor,
        )
        if first_report is None:
            first_report = arguments
        recorded.append({
            field: result[field]
            for field in ("observation_id", "status", "outcome", "error")
            if field in result
        })
    return recorded, first_report


async def views(
    seeded: Seeded, held: Dict[str, Any], stale: Dict[str, Any]
) -> Dict[str, Any]:
    """Step 4: the view under each context.

    Twice: at the default three chunks per entity, where the fourth chunk
    retrieval ranked for the entity is cut from the list and joined from the
    graph instead, and at ten, where the list keeps it.
    """
    views = {}
    for label, arguments in (
        ("default: 3 chunks per entity", {}),
        ("10 chunks per entity", {"chunks_per_entity": 10}),
    ):
        base = await seeded.explore(**arguments)
        views[label] = {
            "baseline_candidates": seeded.view(base).get("SQLite"),
            "remedies_retrieved": seeded.remedy_order(base),
            "writer_held_at_begin": await seeded.under(base, held, **arguments),
            "stale_read_snapshot": await seeded.under(base, stale, **arguments),
            "bare error message": await seeded.under(base, None, **arguments),
        }
    return views


async def controls(
    seeded: Seeded, stale: Dict[str, Any], stale_code: Optional[int]
) -> List[Dict[str, Any]]:
    """Step 5a: the controls, each the same query with and without a context."""
    return [
        await seeded.control(
            "the baseline already puts the matching remedy first",
            "stale read snapshot: roll back, read again and recompute", stale,
        ),
        await seeded.control(
            "the added conditions do not help: the code without the phase",
            QUERY, {"sqlite.extended_code": stale_code},
        ),
        await seeded.control(
            "a query about something else; retrieval is not empty, vector search "
            "always returns neighbours",
            "quarterly marketing budget allocation", stale,
        ),
        await seeded.control(
            "empty retrieval: a tag no memory carries",
            QUERY, stale, tags=["no-such-tag"],
        ),
    ]


async def put_metadata(seeded: Seeded, metadata: Dict[str, Any]) -> None:
    """Write the reread edge's metadata directly, as another build would have."""
    conn = await seeded.graph._get_connection()
    async with seeded.graph._lock:
        conn.execute(
            "UPDATE memory_graph SET metadata = ? "
            "WHERE source_hash = ? AND target_hash = ?",
            (json.dumps(metadata), seeded.hashes["reread"], seeded.hashes["error"]),
        )
        conn.commit()


async def later_version_record(
    seeded: Seeded, stale: Dict[str, Any]
) -> Dict[str, Any]:
    """Step 5b: a record from a later version, then the contract with the option off."""
    from mcp_memory_service.models.applicability import NAMESPACE

    reread, error = seeded.hashes["reread"], seeded.hashes["error"]
    original = (await seeded.graph.get_directed_edge(reread, error, "fixes"))
    original = original["metadata"]
    later = {
        **INFERRED,
        NAMESPACE: {"version": 2, "observations": {"x": {"outcome": "success"}}},
    }
    await put_metadata(seeded, later)
    later_view = await seeded.explore(
        "stale read snapshot: roll back, read again and recompute",
        context=seeded.context(stale),
    )
    reread_chunk = next(
        (c for e in later_view["entities"] for c in e["top_chunks"]
         if c["hash"] == reread),
        None,
    )
    report = {
        "reread_in_view": reread_chunk is not None,
        "applicability": None if reread_chunk is None
        else reread_chunk["applicability"],
        "option_off_keys": sorted(await seeded.explore()),
        "edge_metadata_untouched": (
            await seeded.graph.get_directed_edge(reread, error, "fixes")
        )["metadata"] == later,
    }
    await put_metadata(seeded, original)
    return report


async def reinference(
    seeded: Seeded, first_report: Dict[str, Any]
) -> Dict[str, Any]:
    """Step 5c: re-inference, the same report again, and the same id otherwise."""
    from mcp_memory_service.models.applicability import NAMESPACE

    wait, error = seeded.hashes["wait"], seeded.hashes["error"]

    async def edge() -> Dict[str, Any]:
        return (await seeded.graph.get_directed_edge(wait, error, "fixes"))["metadata"]

    before = await edge()
    await seeded.graph.store_association(
        wait, error, 0.85, ["semantic"],
        {"discovery_method": "semantic", "relationship_confidence": 0.85,
         "needs_review": False},
        relationship_type="fixes",
    )
    after = await edge()

    async def resend(**changes: Any) -> Dict[str, Any]:
        """The first report again, with whatever the caller changed."""
        _, result = await seeded.record(
            "wait", changes.get("outcome", first_report["outcome"]),
            first_report["conditions"], "acceptance-held-wait",
            first_report["evidence_ref"],
            observed_at=changes.get("observed_at", first_report["observed_at"]),
        )
        return {key: result[key] for key in ("status", "error") if key in result}

    return {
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


async def no_contradiction_no_supersession(seeded: Seeded) -> Dict[str, Any]:
    """Step 5d: the conditions made no contradiction and no supersession."""
    hashes = seeded.hashes
    return {
        "fixes_edges_still_there": [
            await seeded.graph.get_directed_edge(hashes[name], hashes["error"], "fixes")
            is not None
            for name in ("wait", "reread")
        ],
        "contradicts_edges": [
            pair for pair in (("wait", "error"), ("reread", "error"),
                              ("wait", "reread"))
            if await seeded.graph.get_directed_edge(
                hashes[pair[0]], hashes[pair[1]], "contradicts"
            )
        ],
        "remedies_still_live": [
            (await seeded.storage.get_by_hash(hashes[name])) is not None
            for name in ("wait", "reread")
        ],
    }


async def run(workdir: str, db_path: str) -> Dict[str, Any]:
    """Do the five steps and return the report."""
    from mcp_memory_service.config import TYPED_EDGES_ENABLED

    seeded, embedding_backend = await seed(db_path)
    report = await baseline(seeded, embedding_backend, TYPED_EDGES_ENABLED)

    # 3. the sandbox attempt: the two schedules, run for real, and each
    #    outcome recorded through memory_graph
    attempts, held_code, stale_code = sandbox_attempts(workdir)
    held = {"sqlite.extended_code": held_code, **HELD}
    stale = {"sqlite.extended_code": stale_code, **STALE}
    report["sandbox_attempts"] = attempts
    report["recorded"], first_report = await record_attempts(
        seeded, attempts, held, stale,
        os.path.join(workdir, "sandbox", "attempts.json"),
    )
    report["view"] = await views(seeded, held, stale)
    report["controls"] = await controls(seeded, stale, stale_code)
    report["later_version_record"] = await later_version_record(seeded, stale)
    report["reinference"] = await reinference(seeded, first_report)
    report["no_contradiction_no_supersession"] = (
        await no_contradiction_no_supersession(seeded)
    )

    await seeded.close()
    return report


def main() -> None:
    """Run in a fresh directory given as the only argument."""
    if len(sys.argv) != 2:
        sys.exit("usage: verify_applicability_evidence.py <workdir>")
    workdir = sys.argv[1]
    os.makedirs(workdir, exist_ok=True)
    db_path = os.path.join(workdir, "acceptance.db")
    # The check builds its own SQLite store, whatever backend the service is
    # set to. The configuration reads these when it is first imported.
    os.environ["MCP_MEMORY_STORAGE_BACKEND"] = "sqlite_vec"
    os.environ["MCP_MEMORY_SQLITE_PATH"] = db_path
    os.environ["MCP_SEMANTIC_DEDUP_ENABLED"] = "false"
    os.environ.setdefault("MCP_MEMORY_ONNX_ALLOW_DOWNLOAD", "0")
    report = asyncio.run(run(workdir, db_path))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
