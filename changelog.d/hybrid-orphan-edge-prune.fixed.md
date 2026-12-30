- **Consolidation did not prune orphaned graph edges on the hybrid backend.**
  The cleanup added in #632 looked for the SQLite connection under `primary_storage`,
  but the hybrid backend calls it `primary`. It found no connection and reported 0 pruned
  edges without a warning, so edges to deleted or missing memories stayed in the graph.
  Pruning is now a storage method that hybrid passes to its SQLite primary. On
  `sqlite_vec` and `hybrid` it also runs under the connection lock and rolls back if it fails.
