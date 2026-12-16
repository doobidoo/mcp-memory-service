- **CSV delimiter auto-detection no longer breaks on quoted fields (RobinALG87).**
  `CSVLoader._detect_delimiter` previously split raw lines on newlines and counted
  candidate delimiters with `str.count()`, so a delimiter or newline inside a quoted
  field produced uneven counts and caused semicolon-, tab-, or pipe-delimited files
  to fall back to commas. Detection now samples logical records through `csv.reader`
  using the active `quotechar`.
