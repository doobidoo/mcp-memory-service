- **"last night" was not understood as a time (otavioturatti).**
  "yesterday night" worked, but "last night" did not: `POST /api/search/by-time` answered
  400, and `memory_search` with a query ignored such a `time_expr` and searched all
  memories. It is now the same window as "yesterday night", 22:00 to 04:59, also as
  either end of a range ("from last night to this morning", "from 2026-12-20 to last
  night"). Outside a range, another date or period in the same query still wins.
