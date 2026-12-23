- **`memory_search` missed memories whose tags contain capitals (#2336).**
  The MCP tools lowercase the tags they are asked for, while document ingestion keeps tags
  as typed (`memory ingest-document atlas.txt --tags ProjectAtlas`, `source_file:AtlasGuide.txt`).
  The SQL tag filters ignore case, but the Python re-check in `search_memories()` did not, so
  `memory_search` found nothing for a tag `memory_list` listed. It now ignores case like the
  SQL filters. Deletes are unchanged.
