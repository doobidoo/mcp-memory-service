"""applyTranslations() must not erase markup inside a translated element (#2219).

It writes ``el.textContent``, which replaces every child node. An icon next to a
label therefore only survives when ``data-i18n`` sits on the label itself.
"""

from html.parser import HTMLParser
from pathlib import Path

INDEX_HTML = (
    Path(__file__).resolve().parents[2]
    / "src" / "mcp_memory_service" / "web" / "static" / "index.html"
)
VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "source", "track", "wbr",
}


class _Translated(HTMLParser):
    """Collects child elements of data-i18n elements, and the nav buttons."""

    def __init__(self):
        super().__init__()
        self.stack, self.erased, self.nav = [], [], {}
        self._view = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for key in filter(None, self.stack):
            self.erased.append(f"line {self.getpos()[0]}: <{tag}> inside {key}")
        if "nav-item" in (attrs.get("class") or "").split():
            self._view = attrs["data-view"]
            self.nav[self._view] = {"svg": 0, "keys": []}
        if self._view:
            self.nav[self._view]["svg"] += tag == "svg"
            if attrs.get("data-i18n"):
                self.nav[self._view]["keys"].append((tag, attrs["data-i18n"]))
        if tag not in VOID_TAGS:
            self.stack.append(attrs.get("data-i18n"))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.stack.pop()

    def handle_endtag(self, tag):
        if tag in VOID_TAGS:
            return
        self.stack.pop()
        if tag == "button":
            self._view = None


def _parsed():
    parser = _Translated()
    parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return parser


def test_no_translated_element_contains_other_elements():
    assert _parsed().erased == []


def test_every_navigation_button_keeps_its_icon_and_label():
    nav = _parsed().nav
    assert len(nav) == 8
    assert nav == {
        view: {"svg": 1, "keys": [("span", f"nav.{view}")]} for view in nav
    }
