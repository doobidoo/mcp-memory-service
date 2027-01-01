- **Python API `delete_by_tag()` now uses resolved path containment when checking the temp directory (starfallhour).**
  Previously, the production guard checked `db_path.startswith(tempfile.gettempdir())`, which could be
  bypassed by sibling paths sharing the temp prefix or `..` traversals. It now resolves both paths and
  checks `is_relative_to()`.
