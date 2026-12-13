# Relationship filter evidence

These screenshots show the dashboard with a deterministic synthetic graph of
550 nodes. A local HTTP fixture serves the dashboard assets and graph API data;
the screenshots do not contain a user's stored memories. Chrome renders the
actual dashboard with D3 and 3d-force-graph at 1440 × 1100.

With time-only links disabled, the graph has 1,343 displayed connections.
Shift-clicking **Contradicts** leaves 148 connections visible and fades the other
1,195 in place. Browser checks confirmed unchanged node coordinates in both
views, disabled pointer events on hidden SVG edges, and no uncaught exceptions.
The fullscreen controls show the same selection and `550 nodes, 148 edges`.

| View | All relationships | Only contradicts |
| --- | --- | --- |
| 2D | [All](2d-all-550-nodes.png) | [Contradicts](2d-only-contradicts-550-nodes.png) |
| 3D | [All](3d-all-550-nodes.png) | [Contradicts](3d-only-contradicts-550-nodes.png) |

[Fullscreen synchronization](3d-fullscreen-contradicts-sync.png).
