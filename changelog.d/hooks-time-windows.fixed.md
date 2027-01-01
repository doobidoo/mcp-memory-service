- **Time-filtered searches in the Claude Code hooks failed or skipped recent memories.**
  The hooks sent windows such as `last-2-weeks` and `last-month` to
  `POST /api/search/by-time`, which answered 400, so those searches returned nothing. The
  shipped `last week` was accepted, but the server reads it as the previous calendar
  week, which left out the current one. The client now sends these windows as
  `last N days`. The mid-conversation hook also passes its topic as the semantic query
  instead of inside the time expression, and time searches over MCP call
  `memory_search` instead of the removed `recall_memory`. On the Cloudflare backend,
  `memory_search` with a query and a time filter now applies the window before it cuts
  the results to `limit`; older matches could fill every slot before.
