- **Tag search `relevance_reason` no longer comes back blank when tag case or surrounding whitespace differs (guguguguxiang).**
  `POST /api/search/by-tag` strips and matches tags case-insensitively in storage, but built each
  result's `relevance_reason` with a literal set intersection (`set(memory.tags) & set(request.tags)`),
  leaving `"Tags match (ANY): "` empty whenever a stored tag and queried tag differed in letter case
  or surrounding spaces. Matched tags now use `strip().lower()` matching (consistent with
  `_matches_tag_filter`) while preserving stored tag spelling and order.
