- **CI failed on every pull request because a pinned download had changed.**
  The delta-sync model check loads `tla2tools.jar` from the TLA+ release v1.8.0 and
  verifies its SHA-256. Upstream rebuilt that JAR on 2026-12-31, so `Tests + Coverage`
  stopped before pytest. The check now uses v1.7.4, whose JAR dates from August 2024.
