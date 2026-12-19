"""Replay fusion against measured rankings, preserving content-hash tie breaks."""

import json
import math
import random
import statistics
import sys
from pathlib import Path

from scripts.benchmarks.benchmark_adaptive_retrieval import metrics
from scripts.benchmarks.extended_retrieval import select


def interval(diffs: list[int]) -> tuple[float, float]:
    """Return the percentile interval of paired coverage differences in points."""
    rng = random.Random(42)
    samples = sorted(100 * sum(rng.choices(diffs, k=len(diffs))) / len(diffs)
                     for _ in range(10000))
    return samples[249], samples[9749]


def replay(record: dict, hashes: dict, reserve: int) -> list[str]:
    """Recover server-independent rankings using the original tie keys."""
    inverse = {v: k for k, v in hashes.items()}
    ranks = [[hashes[k] for k in hits] for hits in record["first"]["ranks"]]
    return [inverse[h] for h in select(ranks, reserve)]


def report(data: dict) -> None:
    """Print development and held-out results independently."""
    records = data["records"]
    for split in ("dev", "test"):
        for label in ("single", "follow-up", "multipart"):
            cases = [(i, c) for i, c in enumerate(data["cases"])
                     if c["split"] == split and c["class"] == label]
            arms = {"single": ["A", "B"], "follow-up": ["A", "B", "C"],
                    "multipart": ["A", "B", "D", "D_serial", "R1", "R2"]}[label]
            print(f"\n### {split} / {label} ({len(cases)})\n")
            print("| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |")
            print("| --- | ---: | ---: | ---: | ---: |")
            coverage = {}
            for arm in arms:
                reserve = arm.startswith("R")
                times = []
                scores = []
                for i, case in cases:
                    row = records[f"{i}:{'D' if reserve else arm}"]
                    ids = replay(row, data["hashes"], int(arm[1]) if reserve else 0)
                    if not reserve and ids != row["first"]["ids"]:
                        raise ValueError("Replay did not recover measured ranking")
                    scores.append(metrics(ids, case["gold"]))
                    times.extend(row["times"])
                complete, recall, ndcg = zip(*scores)
                coverage[arm] = complete
                p95 = sorted(times)[math.ceil(.95 * len(times)) - 1]
                latency = "replay" if reserve else f"{p95:.2f}"
                print(f"| {arm} | {sum(complete)}/{len(cases)} | "
                      f"{statistics.mean(recall):.3f} | {statistics.mean(ndcg):.3f} "
                      f"| {latency} |")
            for arm in ("D", "R1", "R2") if label == "multipart" else ():
                diffs = [x - y for x, y in zip(coverage[arm], coverage["B"])]
                lo, hi = interval(diffs)
                print(f"\n{arm} vs B gained {diffs.count(1)} and lost "
                      f"{diffs.count(-1)} pairs. Paired 95% interval "
                      f"[{lo:.0f}, {hi:.0f}] percentage points.")


if __name__ == "__main__":
    report(json.loads(Path(sys.argv[1]).read_text()))
