# Delta-sync tombstone checks

The `Tests + Coverage` job runs this check before pytest. TLC explores deliveries
of ten events for one content hash. A second check compares the resulting
states with [recompute_liveness](../../src/mcp_memory_service/storage/sync/apply.py)
from the editable install in this checkout.

## Run locally

From the repository root, use the project virtualenv and Java 17 on PATH.
Download the [TLA+ tools v1.7.4 release](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4)
once. The checker verifies the JAR's SHA-256 before running Java. Do not switch to
v1.8.0: upstream rebuilds the JAR of that release, so a pinned SHA-256 stops matching.

```sh
tools_dir=$(mktemp -d)
curl -fsSL https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar \
  -o "$tools_dir/tla2tools.jar"
.venv/bin/python specs/delta-sync/check_delta_sync.py "$tools_dir/tla2tools.jar"
```

Expect `1024 event sets, 12288 Python calls, 0 mismatches` and six
`Detected` lines. Each line confirms that TLC caught a deliberately broken rule.
An unexpected TLC result prints its output, including the counterexample when
available. A Python mismatch reports the event numbers in delivery order.

## What the model checks

[Delta.tla](Delta.tla) records the winning write and delete as events arrive.
Every event can arrive again. Three invariants compare those winners, the
live/dead/absent decision and the deletion timestamp with a separate table of
expected results for the set of received events.

| Event | Clock | Meaning |
| --- | ---: | --- |
| 1 | 10 | Delete d1 at time 101 |
| 2 | 20 | Delete d2 at time 202, renamed bl-d2 by bootstrap |
| 3 | 5 | Old create with no recreate_of field |
| 4 | 20 | Create naming bl-d2, tied with its delete |
| 5 | 25 | New legacy create with no recreate_of field |
| 6 | 30 | Create naming d1, stale once d2 arrives |
| 7 | 35 | Create naming d2 with the original clock and agent |
| 8, 9 | 40, 45 | Create with an empty string or null in recreate_of |
| 10 | 50 | Update naming d2 with the original clock and agent |

For example, after events 1, 2 and 6, the memory must stay deleted at time
202. Event 6 names an older delete. Event 7 can restore it because its clock
and agent reference survives the changed ID. A newer legacy create can also
restore a memory. An explicitly empty or null reference cannot.

The Python check uses ascending and descending event numbers for every set,
then appends each possible event to the ascending sequence. This samples
Python orderings, including duplicates. TLC explores the full finite model.
The model has one agent and zero logical clock counters. It does not cover
database writes, transport, compaction or other sets of input events.

Keep the event table, the Python fixtures and the TLA+ definitions in sync.
Within writes and within deletes, larger event numbers must correspond to
later clocks for the independent winner table to work. When changing the
policy, review the allowed writes in `Permitted` and the negative controls
separately.
