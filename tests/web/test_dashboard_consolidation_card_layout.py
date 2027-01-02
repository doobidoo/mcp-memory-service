"""The consolidation card (#2097) sits in the dashboard grid.

The Quick Actions ``<section>`` used to be closed by a ``</div>``. A browser
reads that ``</div>`` as the end of ``.dashboard-grid``, so a card placed after
Quick Actions landed outside the grid and its ``grid-area`` did nothing.
"""

from html.parser import HTMLParser
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "mcp_memory_service" / "web"
INDEX_HTML = WEB / "static" / "index.html"
VOID_ELEMENTS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}


class _DashboardTree(HTMLParser):
    """Track open elements inside #dashboardView and record every misclosed tag."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.misclosed = []
        self.card_parent = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id") == "dashboardView":
            self.stack = [(tag, attrs)]
            return
        if not self.stack or tag in VOID_ELEMENTS:
            return
        if attrs.get("id") == "consolidationRunsCard":
            self.card_parent = self.stack[-1]
        self.stack.append((tag, attrs))

    def handle_startendtag(self, tag, attrs):
        """A self-closed tag opens nothing."""

    def handle_endtag(self, tag):
        if not self.stack:
            return
        open_tag, attrs = self.stack.pop()
        if open_tag != tag:
            self.misclosed.append(f"<{open_tag} {attrs}> closed by </{tag}>")


def _parse():
    tree = _DashboardTree()
    tree.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return tree


def test_every_dashboard_element_is_closed_by_its_own_tag():
    assert _parse().misclosed == []


def test_the_consolidation_card_is_a_cell_of_the_dashboard_grid():
    tag, attrs = _parse().card_parent
    assert (tag, attrs.get("class")) == ("div", "dashboard-grid")
