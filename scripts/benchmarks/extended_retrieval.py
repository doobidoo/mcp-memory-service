"""Offline BoolQ retrieval study. See adaptive-retrieval-study.md."""

import asyncio
import hashlib
import json
import random
import re
import sys
import tempfile
from pathlib import Path

from scripts.benchmarks.benchmark_adaptive_retrieval import (
    PilotServer, fuse, measure,
)

TOPICS = (
    "canada water president ocean court league australia milk language xbox "
    "bank ireland river england football india texas company lake story "
    "train university island speed alcohol visa school queen tower income"
).split()


def build(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Select disjoint source passages and form three tasks per topic."""
    memories = {}
    cases = []
    seen = set()
    for index, topic in enumerate(TOPICS):
        selected = []
        for i, row in enumerate(rows):
            question = row["question"]
            passage = " ".join(row["passage"].split())
            words = set(re.findall("[a-z]+", question.lower()))
            if (words.intersection(TOPICS) != {topic} or topic not in passage.lower()
                    or passage in seen or not 80 <= len(passage) <= 725):
                continue
            key = str(i)
            seen.add(passage)
            memories[key] = passage
            selected.append((key, question))
            if len(selected) == 4:
                break
        if len(selected) != 4:
            raise ValueError(f"Insufficient examples for {topic}: {len(selected)}")
        for label, group in zip(("single", "multipart", "follow-up"),
                                (selected[:1], selected[1:3], selected[3:])):
            plan = [q for _, q in group]
            rewrite = "? ".join(plan)
            follow = label == "follow-up"
            cases.append(dict(
                topic=topic, split="dev" if index < 10 else "test",
                question=re.sub(rf"\b{topic}\b", "it", rewrite, flags=re.I)
                if follow else rewrite,
                history=[f"We are discussing {topic}."] if follow else [],
                rewrite=rewrite, plan=plan, gold=[[k] for k, _ in group],
                **{"class": label},
            ))
    for i, row in enumerate(rows):
        passage = " ".join(row["passage"].split())
        if passage not in seen and 80 <= len(passage) <= 725:
            memories[str(i)] = passage
            seen.add(passage)
        if len(memories) == 500:
            break
    if len(memories) != 500:
        raise ValueError("Too few distractors")
    return memories, cases


def select(lists: list[list[str]], reserve: int) -> list[str]:
    """Reserve ranks round-robin, then fill in reciprocal rank order."""
    prefix = [hits[i] for i in range(reserve) for hits in lists if i < len(hits)]
    return list(dict.fromkeys(prefix + fuse(lists)))[:10]


async def run(source: Path, output: Path) -> None:
    """Collect timings and ranked source IDs without exporting passages."""
    from mcp_memory_service.models.memory import Memory
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    memories, cases = build(json.loads(source.read_text()))
    lookup = {hashlib.sha256(v.encode()).hexdigest(): k for k, v in memories.items()}
    jobs = [(i, arm) for i, c in enumerate(cases)
            for arm in (["A", "B", "C"] if c["history"] else
                        ["A", "B", "D", "D_serial"] if len(c["plan"]) > 1
                        else ["A", "B"])]
    rng = random.Random(42)
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        storage = SqliteVecMemoryStorage(str(Path(tmp) / "study.db"))
        await storage.initialize()
        try:
            for key, name in lookup.items():
                memory = Memory(content=memories[name], content_hash=key,
                                created_at=1767225600, updated_at=1767225600)
                ok, _ = await storage.store(memory, skip_semantic_dedup=True)
                if not ok:
                    raise RuntimeError("Ingestion failed")
            server = PilotServer(storage)
            for iteration in range(-5, 20):
                print(iteration, flush=True)
                rng.shuffle(jobs)
                for i, arm in jobs:
                    row = await measure(server, cases[i], arm, lookup, memories)
                    if iteration < 0:
                        continue
                    ms = row.pop("ms")
                    record = records.setdefault(f"{i}:{arm}", dict(first=row, times=[]))
                    if record["first"]["ranks"] != row["ranks"]:
                        raise RuntimeError("Unstable ranking")
                    record["times"].append(round(ms, 4))
        finally:
            await storage.close()
    result = dict(records=records, corpus=list(memories),
                  hashes={v: k for k, v in lookup.items()},
                  checksum=hashlib.sha256(json.dumps(memories).encode()).hexdigest(),
                  cases=[{k: c[k] for k in ("topic", "split", "class", "gold")}
                         for c in cases])
    with output.open("x") as stream:
        json.dump(result, stream, sort_keys=True)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), Path(sys.argv[2])))
