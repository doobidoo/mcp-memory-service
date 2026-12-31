# Retrieval study on 500 passages and 90 questions

## Design

We use the local google/boolq validation split, revision
35b264d03638db9f4ce671b711558bf7ff0f80d5. The Parquet SHA-256 is
52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8.
Each of 30 topic words selects four distinct source passages. One original
question tests single lookup, two questions joined together test coverage,
and the fourth has the topic replaced by "it". The original fourth question
is an oracle rewrite. These are artificial conversations and decompositions.
Each source passage is the only labeled answer to its original question.
We measure source recovery, not yes/no correctness.

The first 10 topics are development cases. The remaining 20 are held out
for comparison. Both sets share a corpus with 380 additional distractors.
The selection rule requires the topic in the passage, which favors
lexical matching. Topics can overlap conceptually. No independent reader
reviewed the labels. This study cannot establish effectiveness on real
developer memories.

A uses default semantic retrieval. B uses hybrid. C restores the topic
before hybrid search. Identical calls are reused, so C equals B on
multipart and single questions. D splits a multipart question into two
hybrid calls of 15 hits each, then uses RRF with k=60. D_serial limits
concurrency to one. R1 and R2 reserve one or two ranks per branch in
round-robin order before filling from D. Replays use full hash tie breaks.
Every arm has 30 candidate slots and at most ten final hits. The longest
passage is 725 characters so ten entries fit the 8,000-character budget.

Five warm-ups precede 20 interleaved measurements per distinct case and arm.
Reported p95 pools warm handler timings within a class. Only questions are
resampled for the 10,000 paired bootstrap draws. SQLite-vec runs in one
temporary database with fixed record timestamps on macOS arm64. The clock
and access state are shared. No cold start, network, LLM or plugin timing.
The study tests retrieval quality. Scope isolation and failure handling
remain separate release gates.

## Reproduction

Convert the pinned validation file with PyArrow, then use the project Python
from the worktree root. The output path must be new.

```sh
python -c 'import json,sys,pyarrow.parquet as pq; json.dump(pq.read_table(sys.argv[1]).to_pylist(),sys.stdout)' "$PARQUET" > boolq.json
export PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MCP_HYBRID_SEARCH_ENABLED=true
python -m scripts.benchmarks.extended_retrieval boolq.json run.json
python -m scripts.benchmarks.report_extended_retrieval run.json
```

The [saved measurements](adaptive-retrieval-study.json) can be replayed
without PyArrow or the source text. They include ranked row IDs, hash keys,
first-run diagnostics and 20 timings per measured combination.

## Decision

Keep single hybrid retrieval as the comparator. It already recovered both
sources in all 20 held-out pairs. Plain RRF lost six. Reserving ranks
prevented those losses but could not meet the proposed ten-point gain.
The small nDCG improvement with R2 is exploratory. A zero-width bootstrap
interval on identical coverage outcomes does not establish equivalence.
Before adding an API, collect harder cases where one hybrid query fails.

All 270 rankings were stable across 5,400 measured runs. Hash keys were
reconstructed from the checksum-verified corpus after collection. The
report verified all original top-ten orders before scoring alternatives.

### dev / single (10)

| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| A | 10/10 | 1.000 | 1.000 | 8.95 |
| B | 10/10 | 1.000 | 0.963 | 19.10 |

### dev / follow-up (10)

| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| A | 9/10 | 0.900 | 0.863 | 10.09 |
| B | 9/10 | 0.900 | 0.863 | 19.71 |
| C | 10/10 | 1.000 | 0.950 | 19.09 |

### dev / multipart (10)

| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| A | 10/10 | 1.000 | 0.954 | 8.26 |
| B | 10/10 | 1.000 | 0.969 | 17.64 |
| D | 9/10 | 0.950 | 0.865 | 19.08 |
| D_serial | 9/10 | 0.950 | 0.865 | 21.48 |
| R1 | 10/10 | 1.000 | 0.969 | replay |
| R2 | 10/10 | 1.000 | 0.969 | replay |

D vs B gained 0 and lost 1 pairs. Paired 95% interval [-30, 0] percentage points.

R1 vs B gained 0 and lost 0 pairs. Paired 95% interval [0, 0] percentage points.

R2 vs B gained 0 and lost 0 pairs. Paired 95% interval [0, 0] percentage points.

### test / single (20)

| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| A | 20/20 | 1.000 | 0.963 | 8.31 |
| B | 20/20 | 1.000 | 0.963 | 20.08 |

### test / follow-up (20)

| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| A | 20/20 | 1.000 | 0.982 | 9.07 |
| B | 20/20 | 1.000 | 0.982 | 19.00 |
| C | 20/20 | 1.000 | 1.000 | 19.11 |

### test / multipart (20)

| Arm | Complete@5 | Recall@5 | nDCG@10 | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| A | 19/20 | 0.975 | 0.945 | 8.69 |
| B | 20/20 | 1.000 | 0.966 | 19.99 |
| D | 14/20 | 0.825 | 0.809 | 21.26 |
| D_serial | 14/20 | 0.825 | 0.809 | 21.26 |
| R1 | 20/20 | 1.000 | 0.973 | replay |
| R2 | 20/20 | 1.000 | 0.975 | replay |

D vs B gained 0 and lost 6 pairs. Paired 95% interval [-50, -10] percentage points.

R1 vs B gained 0 and lost 0 pairs. Paired 95% interval [0, 0] percentage points.

R2 vs B gained 0 and lost 0 pairs. Paired 95% interval [0, 0] percentage points.
