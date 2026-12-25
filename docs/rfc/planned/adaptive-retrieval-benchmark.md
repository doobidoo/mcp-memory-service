# Adaptive retrieval benchmark protocol

**Status** Proposed experiment. No measured results yet.

## Fixtures and independence

Load the [synthetic pilot](adaptive-retrieval-pilot.json) into disposable
SQLite-vec storage. Map fixture IDs to stored hashes. Use a fixed clock,
identical metadata and a fresh snapshot per arm to avoid access-count drift.
The pilot checks plumbing only. Before scoring, expand to 30 single facts,
30 multipart questions and 30 follow-ups over at least 500 memories with
near misses. Reserve ten cases per class for development. Freeze the rest
by topic before tuning. Have a second reader check the evidence labels.
Write plans from the question and history alone, without reading gold text.

Follow the temporary storage pattern in
[DevBench](../../../scripts/benchmarks/benchmark_devbench.py). Exercise
the real MCP handler for every arm, including formatting. Verify that
returned IDs resolve uniquely before scoring. Flag ambiguous short hashes
as errors. Keep the full conversation out of tool arguments.

## Paired arms

| Arm | Input | Mode | Requested candidates |
| --- | --- | --- | --- |
| A | Last user turn | Omitted | 30 |
| B | Last user turn | Hybrid | 30 |
| C | One standalone rewrite | Hybrid | 30 |
| D | Fixed plan | Hybrid | 30 split evenly across calls |

Use identical store and agent scope. Disable reranking and graph expansion.
Preserve normal fallback and record when it fires. Hold the final response
to ten hits and 8,000 characters across all arms. Record intermediate bytes
and truncation separately. Compare D to C to isolate decomposition, C to B
for context resolution and B to A for mode choice. Single-fact D must match C.

For D, sum 1/(60 + rank) across lists using one-based ranks. Count only
the first occurrence per list per (store, full content hash). Break ties
by best rank then hash. Apply the final cap after fusion. Keep per-list
ranks for inspection. This constant is independent of backend fusion.
Repeat D sequentially to separate concurrency effects from search quality.

## Scoring and decision

Each inner gold array lists alternatives for one required fact. Report
the fraction of questions with every fact represented at five (primary),
Recall@5 over distinct relevant IDs and binary nDCG@10. For empty gold,
report false positives separately. Count failed plans as zero coverage.
Measure wall time from dispatch through final formatting, including queueing.
Use five warm-ups then 20 interleaved repetitions per case with seed 42.
Report cold start separately, warm p50/p95, calls, bytes and failures by class.
Record commit, hardware, embedding model and revision, backend settings,
response limits and corpus checksum. Retain IDs and timings without raw queries.

Proposed pilot-to-prototype gate on held-out multipart cases: D improves
complete coverage over C by at least 10 percentage points, with a positive
lower bound from 10,000 paired bootstrap resamples by question, and warm
p95 at most twice C. Report follow-ups separately. If inconclusive, expand
the sample before deciding. Repetitions are not independent questions.

Block promotion on any scope leak or changed single-query results. Test
other-store and other-agent decoys, excluded tags, time bounds, superseded
records, duplicate hits, empty lists, denied reads and a timed-out branch.
Verify canceled work releases resources. No production database is needed.

## Exploratory run on 2026-12-19

From the worktree root, with the project virtual environment active:

```sh
export PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MCP_HYBRID_SEARCH_ENABLED=true
python scripts/benchmarks/benchmark_adaptive_retrieval.py
python scripts/benchmarks/benchmark_adaptive_retrieval.py --paired
```

Base 23bfb1d2, macOS, SQLite-vec, local ONNX. The [three synthetic cases](adaptive-retrieval-results.json)
all reached full coverage in all arms. For the [paired run](adaptive-retrieval-paired.json)
we joined eight pairs of DevBench questions over 30 memories using only
their content. Each original question's expected tags count as alternative
IDs for one fact. One question occurs in two pairs. B and C intentionally
use the same text here. There is no context rewrite effect to estimate.

| Arm | Complete at 5 | Mean recall@5 | Mean nDCG@10 | Median case p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| A semantic | 6/8 | .875 | .934 | 4.05 |
| B hybrid | 8/8 | .885 | .909 | 5.00 |
| C hybrid control | 8/8 | .885 | .909 | 4.97 |
| D two queries, RRF | 3/8 | .635 | .756 | 8.22 |
| D sequential | 3/8 | .635 | .756 | 8.71 |

All 20 measured orderings per case and arm were stable after five warm-ups.
The saved ranks, scores, headers' mode labels, fallback counts and bytes
describe the first measured repetition. Times summarize all repetitions.
The handler reported no fallback in the saved samples.

All five missed facts ranked first or second in one branch and were absent
from the other branch's 15 hits. With k=60 even two rank-15 votes outweigh
one rank-1 vote. This displaced evidence specific to just one question.

As a post-hoc diagnostic, interleave the first two ranks from both lists
in plan order, append the saved fused IDs and deduplicate preserving first
occurrence. Rescoring the first ten gives 8/8 coverage, .844 recall and
.869 nDCG. Reserving just one rank gives 7/8. These are replays on the
same examples, without new timings. Neither beats B on coverage.

**Decision:** keep single hybrid search as the comparator. Test rank
reservation on independent examples before proposing a batch API.

This pilot shares one temporary database across arms with fixed creation
and update timestamps. It does not freeze the clock, reset access state,
measure cold starts, capture model revisions or include transport, plugins
or planning. The runner expects nonempty gold groups and aborts on errors.
Negative cases, isolation tests, per-arm snapshots and the larger held-out
study remain prerequisites for a production decision.
