- **The JSON import summary counts every record (#NNNN, prygw).** A record without a
  `content_hash`, or one that raised while it was imported, was logged and then left out of
  the summary, so `import_memories.py` reported 0 errors and exited successfully after
  losing it. These records count as errors now. The source breakdown also adds up when
  several files come from the same machine; before, the last file replaced the others.
