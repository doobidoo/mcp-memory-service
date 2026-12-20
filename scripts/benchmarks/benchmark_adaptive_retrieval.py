"""Offline pilot comparing MCP retrieval plans on disposable SQLite storage."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "docs/rfc/planned/adaptive-retrieval-pilot.json"
TEN_NOTES = ROOT / "docs/rfc/planned/adaptive-retrieval-ten-notes.json"


DEV = Path(__file__).with_name("devbench_dataset.json")


def paired_cases(dataset: dict) -> dict:
    """Join related DevBench questions, treating each tag set as alternatives."""
    questions = {q["id"]: q for q in dataset["queries"]}
    pairs = [
        ("exact-1", "exact-4"), ("exact-2", "semantic-4"),
        ("exact-3", "cross-3"), ("exact-5", "semantic-5"),
        ("semantic-1", "semantic-3"), ("semantic-2", "cross-5"),
        ("cross-1", "cross-4"), ("cross-2", "semantic-3"),
    ]
    cases = []
    for pair in pairs:
        plan = [questions[key]["question"] for key in pair]
        question = " ".join(plan)
        cases.append({
            "class": "multipart", "question": question, "rewrite": question,
            "plan": plan, "gold": [questions[k]["expected_tags"] for k in pair],
        })
    return {"memories": {m["id"]: m["content"] for m in dataset["memories"]},
            "cases": cases}


def fuse(lists: list[list[str]]) -> list[str]:
    """Combine full hashes from one store with one vote per list."""
    scores = defaultdict(float)
    best = {}
    for hits in lists:
        seen = set()
        for rank, key in enumerate(hits, 1):
            if key in seen:
                continue
            seen.add(key)
            scores[key] += 1 / (60 + rank)
            best[key] = min(best.get(key, rank), rank)
    return sorted(scores, key=lambda key: (-scores[key], best[key], key))


def reserve_first_hits(lists: list[list[str]], depth: int) -> list[str]:
    """Reserve each list's first hit, then fill by RRF over the top `depth`."""
    reserved: list[str] = []
    for hits in lists:
        if hits and hits[0] not in reserved:
            reserved.append(hits[0])
    for key in fuse([hits[:depth] for hits in lists]):
        if key not in reserved:
            reserved.append(key)
    return reserved


def metrics(ids: list[str], gold: list[list[str]]) -> tuple[int, float, float]:
    """Return complete coverage, recall and binary normalized DCG."""
    relevant = set().union(*gold)
    top = set(ids[:5])
    coverage = int(all(top.intersection(group) for group in gold))
    weights = [1 / math.log2(i + 2) for i in range(10)]
    dcg = sum(w for key, w in zip(ids, weights) if key in relevant)
    return coverage, len(top & relevant) / len(relevant), dcg / sum(weights[:len(relevant)])


def parse_hits(text: str, lookup: dict[str, str]) -> list[str]:
    """Reject malformed responses and hashes outside the fixture."""
    if text.startswith("No memories found"):
        return []
    hits = re.findall(r"^   Hash: ([a-f0-9]{64})$", text, re.M)
    if not text.startswith("Found ") or not hits or any(h not in lookup for h in hits):
        raise ValueError("Unexpected search response or unknown hash")
    return hits


class PilotServer:
    """Provide the handler with the isolated storage instance."""

    def __init__(self, storage: object) -> None:
        self.storage = storage
        self.memory_service = None

    async def _ensure_storage_initialized(self) -> object:
        return self.storage


async def _search_plan(server: PilotServer, queries: list[str], arm: str) -> list[str]:
    from mcp_memory_service.server.handlers.memory import handle_memory_search

    gate = asyncio.Semaphore(1 if arm == "D_serial" else 2)

    async def search(query: str) -> str:
        args = {"query": query, "limit": 30 // len(queries), "store": "default",
                "max_response_chars": 0, "expand_hops": 0, "rerank": False}
        if arm != "A":
            args["mode"] = "hybrid"
        async with gate:
            return (await handle_memory_search(server, args))[0].text

    async with asyncio.timeout(30), asyncio.TaskGroup() as group:
        tasks = [group.create_task(search(q)) for q in queries]
    return [task.result() for task in tasks]


def _bounded_ids(lists: list[list[str]], lookup: dict, memories: dict) -> list[str]:
    ids = []
    evidence = ""
    for key in fuse(lists)[:10]:
        entry = f"{key} {memories[lookup[key]]}\n"
        if len(evidence) + len(entry) > 8000:
            break
        evidence += entry
        ids.append(lookup[key])
    return ids


async def measure(server: PilotServer, case: dict, arm: str, lookup: dict,
                  memories: dict) -> dict:
    """Run one bounded plan and score the final evidence."""
    queries = {"A": [case["question"]], "B": [case["question"]],
               "C": [case["rewrite"]]}.get(arm, case["plan"])
    if not 1 <= len(queries) <= 3 or len(set(queries)) != len(queries):
        raise ValueError("Expected one to three distinct queries")
    start = time.perf_counter()
    texts = await _search_plan(server, queries, arm)
    lists = [parse_hits(text, lookup) for text in texts]
    ids = _bounded_ids(lists, lookup, memories)
    elapsed = (time.perf_counter() - start) * 1000
    return dict(ms=elapsed, ids=ids, scores=metrics(ids, case["gold"]),
                ranks=[[lookup[h] for h in hits] for hits in lists],
                modes=[re.findall(r"mode: ([a-z_]+)", t.splitlines()[0]) for t in texts],
                fallback=sum("[fallback:" in t for t in texts),
                calls=len(texts), bytes=sum(len(t.encode()) for t in texts))


async def _pilot_rows(server: PilotServer, data: dict, lookup: dict, repeats: int) -> dict:
    rows = defaultdict(list)
    rng = random.Random(42)
    jobs = [(i, arm) for i in range(len(data["cases"]))
            for arm in ("A", "B", "C", "D", "D_serial")]
    for iteration in range(-5, repeats):
        rng.shuffle(jobs)
        for i, arm in jobs:
            case = data["cases"][i]
            row = await measure(server, case, arm, lookup, data["memories"])
            if iteration >= 0:
                rows[f"{i}-{case['class']}-{arm}"].append(row)
    return rows


def _summary(rows: dict, repeats: int) -> dict:
    summary = {}
    for label, runs in sorted(rows.items()):
        times = sorted(row["ms"] for row in runs)
        result = dict(runs[0])
        del result["ms"]
        result.update(p50=round(statistics.median(times), 3),
                      p95=round(times[math.ceil(.95 * repeats) - 1], 3),
                      stable=all(r["ids"] == result["ids"] for r in runs))
        summary[label] = result
    return summary


@asynccontextmanager
async def fixture_server(memories: dict) -> AsyncIterator[tuple[PilotServer, dict]]:
    """Load unique passages into a disposable database and expose their IDs."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    lookup = {}
    with tempfile.TemporaryDirectory() as tmp:
        storage = SqliteVecMemoryStorage(str(Path(tmp) / "pilot.db"))
        await storage.initialize()
        try:
            for name, content in memories.items():
                key = hashlib.sha256(content.encode()).hexdigest()
                memory = Memory(content=content, content_hash=key,
                                created_at=1767225600, updated_at=1767225600)
                ok, _ = await storage.store(memory, skip_semantic_dedup=True)
                if not ok or key in lookup:
                    raise ValueError("Fixture ingestion failed")
                lookup[key] = name
            yield PilotServer(storage), lookup
        finally:
            await storage.close()


async def run(path: Path, repeats: int) -> dict:
    """Load a local corpus and interleave arms with deterministic scheduling."""
    raw = path.read_bytes()
    data = json.loads(raw)
    if path == DEV:
        data = paired_cases(data)
    async with fixture_server(data["memories"]) as (server, lookup):
        rows = await _pilot_rows(server, data, lookup, repeats)
    summary = _summary(rows, repeats)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), repeats=repeats, results=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, default=PILOT)
    source.add_argument("--paired", dest="dataset", action="store_const", const=DEV)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.dataset, args.repeats)), indent=2))
