# When does memory search need more than one query?

Have you asked a coding agent why a decision was made and what changed
afterward, only to get five memories about the decision and none about
the consequences?

We want to test whether splitting a question helps when the final answer
has the same space for evidence. The first experiment compares today's
search, explicit hybrid search, a single rewrite and several focused
searches combined by rank. The client supplies the plan. No new model
or server configuration is required for the experiment.

What would help most is a sanitized example of a question where search
missed part of the answer. Which facts did you expect in the first five
hits? Could your client combine results using stable memory IDs? How much
extra time would you accept for a complex question?

Please leave private memory contents and access credentials out of examples.

[Draft RFC](rfc-adaptive-retrieval.md) · [Evaluation plan](adaptive-retrieval-benchmark.md)

In a small local pilot over 30 DevBench memories, one hybrid query covered
both parts in eight of eight pairs. Splitting the questions and combining
by reciprocal rank covered only three. In each miss, a top-two hit from
one search lost to results shared by both searches. Do you have examples
where a single hybrid query misses a fact that a focused search finds?
