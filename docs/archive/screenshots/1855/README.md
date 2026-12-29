# Relationship filter evidence

> **Archived.** This document is no longer maintained and may describe behavior that has changed or been removed.

These screenshots show the dashboard with a deterministic synthetic graph of
550 nodes. A local HTTP fixture serves the dashboard assets and graph API data;
the screenshots do not contain a user's stored memories. Chrome renders the
actual dashboard with D3 and 3d-force-graph at 1440 × 1100.

With time-only links disabled, the graph has 1,345 displayed connections,
including `shares_entity` and `derived_from` links grouped under Related / other.
Shift-clicking **Contradicts** leaves 148 connections visible and fades the other
1,197 in place. Browser checks confirmed unchanged node coordinates in both
views, disabled pointer events on hidden SVG edges, and no uncaught exceptions.
The fullscreen controls show the same selection and `550 nodes, 148 edges`.

| View | All relationships | Only contradicts |
| --- | --- | --- |
| 2D | [All](../../../screenshots/1855/2d-all-550-nodes.png) | [Contradicts](../../../screenshots/1855/2d-only-contradicts-550-nodes.png) |
| 3D | [All](../../../screenshots/1855/3d-all-550-nodes.png) | [Contradicts](../../../screenshots/1855/3d-only-contradicts-550-nodes.png) |

[Fullscreen synchronization](../../../screenshots/1855/3d-fullscreen-contradicts-sync.png).
