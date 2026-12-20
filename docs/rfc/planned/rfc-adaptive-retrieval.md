# RFC: Adaptive retrieval for MCP Memory Service

**Status** Draft for discussion, 2026-12-19\
**Base** 23bfb1d2\
**Decision requested** Whether to test client-planned searches before extending the MCP contract.

## Problem

“Why did we move repositories, and what changed in release automation?”
A top five full of migration notes can look relevant while omitting the
release decision entirely. We want to measure how often the caller receives
evidence for **every part** of a question within the same response budget.

[Jean Malaquias's article](https://www.linkedin.com/pulse/rag-isnt-dead-single-shot-vector-query-jean-malaquias-6hxte/)
motivated this question. Whether the extra searches pay off on personal
memory collections is still open.

## Current path

[The MCP handler](../../../src/mcp_memory_service/server/handlers/memory.py)
delegates to storage through _retrieve_search_results. The handler supplies
semantic when mode is absent. Hybrid availability in
[configuration](../../../src/mcp_memory_service/config/search.py) is a separate
setting. Record the effective backend behavior, including fallback.

After retrieval the handler applies additional filters and can rerank the
survivors with an optional cross-encoder. [Graph expansion](../../../src/mcp_memory_service/server/handlers/search_expand.py)
can attach neighbors to a hit. Neither operation guarantees that the initial
candidates cover a second question. Hybrid fusion combines signals for one
query. The experiment combines ranked lists across questions.

## Proposed first experiment

1. Keep the conversation on the client. Use hand-written plans first so a
   planner mistake cannot obscure a retrieval failure. A plan contains one
   to three distinct standalone queries. A single query uses the existing path.
2. Call memory_search for each query with the same read scope, filters and
   fixed time window. Only the query text varies. Limit concurrency to two.
   Keep exact hash lookups and filter-only requests on the existing path.
3. Fuse visible hits by reciprocal rank, retaining the contributing query
   indices and ranks for each memory. Return original evidence within the
   existing size budget. Do not synthesize answers or persist plans.
4. Reject invalid plans before dispatch. On authorization failure discard
   all results. On timeout cancel outstanding work and report the failed
   plan. Never silently treat missing evidence as a complete answer.

A client prototype costs extra MCP round trips but needs no new server
dependency. If transport or response truncation dominates, evaluate a
server batch with one shared filter envelope and a list of queries.
Keep search strategy separate from the existing mode argument. Preserve
single-call responses and tool schemas until a separate compatibility review.

## Decision after measurement

Use the [benchmark protocol](adaptive-retrieval-benchmark.md). If rewriting
alone explains the gain, document that client pattern. If fusion wins,
compare client orchestration with a bounded server batch. Only then test a
local planner against the fixed plans, including its latency and mistakes.
Defer automatic routing, iterative retries and remote models.

Open questions for the [discussion](adaptive-retrieval-discussion.md)
include client access to stable identifiers and acceptable latency.

## Pilot update

[Eight paired DevBench questions](adaptive-retrieval-benchmark.md#exploratory-run-on-2026-12-19)
exposed a failure in the proposed fusion rule. Five times, a first- or
second-ranked piece of evidence disappeared from the top five. Keep the
API unchanged while testing whether protecting each branch's best hits
generalizes beyond these examples.

## Independent corpus follow-up

The [500-passage study](adaptive-retrieval-study.md) replicated the RRF
loss on held-out pairs (14/20 complete versus 20/20 hybrid). Reserving
either one or two ranks restored 20/20 in replay. The proposed coverage
gate was not met. Keep the current API and seek difficult real-world
examples before testing another planner.
