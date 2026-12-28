- **Auto-split content no longer stores the overlap as a memory of its own (#NNNN, prygw).**
  When a paragraph longer than the limit followed a paragraph break, line break or sentence
  end, the splitter found that same boundary again inside the overlap and cut there. The
  result was a fragment of about 50 characters that only repeated the end of the previous
  chunk. Boundaries inside the overlap are skipped now, and whitespace at the end of the
  content no longer produces such a fragment either.
