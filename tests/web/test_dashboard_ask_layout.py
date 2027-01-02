"""Regression tests for the Ask tab single-panel layout and privacy text (#2621)."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "mcp_memory_service" / "web" / "static"
INDEX_HTML = STATIC / "index.html"
STYLE_CSS = STATIC / "style.css"
I18N_DIR = STATIC / "i18n"
ASK_MODEL_JSON = ROOT / "src" / "mcp_memory_service" / "ask_model.json"

VOID_TAGS = {"br", "hr", "img", "input", "link", "meta"}
REQUIRED_ASK_IDS = {
    "askView",
    "askForm",
    "askQuestion",
    "askSend",
    "askSearched",
    "askAnswer",
    "askStatus",
    "askSourcesBox",
    "askSources",
}
REQUIRED_ASK_PANEL_KEYS = {"ask.title", "ask.subtitle", "ask.privacy", "ask.send", "ask.sources"}


class _AskViewParser(HTMLParser):
    """Collect elements, classes, i18n keys and text inside #askView."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.in_ask_view = False
        self.ask_depth = 0
        self.ids = set()
        self.panel_ids = set()
        self.panel_keys = {}
        self.outside_classes = set()
        self._text_key = None

    def _in_panel(self):
        return any("ask-panel" in entry[1] for entry in self.stack)

    def _record_panel_attrs(self, attrs):
        if attrs.get("id"):
            self.panel_ids.add(attrs["id"])
        if attrs.get("data-i18n"):
            self.panel_keys.setdefault(attrs["data-i18n"], "")

    def _record_element(self, attrs):
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if self._in_panel():
            self._record_panel_attrs(attrs)
        elif "view-header" in (attrs.get("class") or "").split():
            self.outside_classes.add("view-header")

    def _enter_ask_view(self, attrs):
        if not self.in_ask_view and attrs.get("id") == "askView":
            self.in_ask_view = True
            self.ask_depth = len(self.stack) + 1

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())
        self._enter_ask_view(attrs)
        if tag not in VOID_TAGS:
            self.stack.append((tag, classes, attrs))
        if not self.in_ask_view:
            return
        self._record_element(attrs)
        if self._in_panel() and attrs.get("data-i18n"):
            self._text_key = attrs["data-i18n"]

    def handle_endtag(self, tag):
        if tag in VOID_TAGS or not self.stack:
            return
        popped = self.stack.pop()
        if popped[2].get("data-i18n") == self._text_key:
            self._text_key = None
        if self.in_ask_view and len(self.stack) < self.ask_depth:
            self.in_ask_view = False

    def handle_data(self, data):
        if self.in_ask_view and self._text_key:
            self.panel_keys[self._text_key] += data


def _strip_css_comments(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def _rule_body(css, selector):
    pattern = rf"(?:^|[}};\s]){re.escape(selector)}\s*\{{([^}}]*)\}}"
    match = re.search(pattern, css, flags=re.S)
    return match.group(1) if match else ""


def _parse_ask_view():
    parser = _AskViewParser()
    parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return parser


def test_ask_panel_is_single_card_containing_heading_subtitle_form_and_results():
    parsed = _parse_ask_view()
    assert REQUIRED_ASK_IDS <= parsed.ids
    assert "view-header" not in parsed.outside_classes
    assert REQUIRED_ASK_PANEL_KEYS <= set(parsed.panel_keys)
    assert {
        "askForm",
        "askQuestion",
        "askSend",
        "askSearched",
        "askAnswer",
        "askStatus",
        "askSourcesBox",
        "askSources",
    } <= parsed.panel_ids


def _css():
    return _strip_css_comments(STYLE_CSS.read_text(encoding="utf-8"))


def test_ask_panel_card_and_measure_styles():
    panel = _rule_body(_css(), ".ask-panel")
    for expected in (
        "background: white",
        "border-radius: var(--radius-xl)",
        "padding: var(--space-6)",
        "box-shadow: var(--shadow-md)",
    ):
        assert expected in panel
    assert "margin: 0 auto" not in panel
    assert "max-width:" not in panel


def test_ask_panel_inner_measure_spacing_and_dark_mode():
    css = _css()
    assert "max-width: 48rem" in _rule_body(css, ".ask-panel > *")
    assert "margin: 0 0 var(--space-6) 0" in _rule_body(css, ".ask-panel .ask-subtitle")
    dark_panel = _rule_body(css, "body.dark-mode .ask-panel")
    assert "background: var(--neutral-100)" in dark_panel
    assert "border-color: var(--neutral-200)" in dark_panel


def test_ask_form_wraps_cleanly_on_narrow_screens():
    css = _css()
    assert "flex-wrap: wrap" in _rule_body(css, ".ask-form")
    ask_input = _rule_body(css, ".ask-form .search-input")
    assert re.search(r"flex:\s*1\s+1\s+\d+rem", ask_input)
    assert "min-width: 0" in ask_input
    assert "max-width: 100%" in _rule_body(css, ".ask-form .btn")
    mobile = re.search(
        r"@media\s*\(max-width:\s*768px\)\s*\{([^}]*\.ask-panel[^}]*\{[^}]*\}[^}]*)\}",
        css,
        flags=re.S,
    )
    assert mobile is not None
    assert "padding: var(--space-4)" in _rule_body(mobile.group(1), ".ask-panel")


@pytest.mark.parametrize("catalog", sorted(I18N_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_ask_privacy_names_browser_model_in_every_catalog(catalog):
    model_name = json.loads(ASK_MODEL_JSON.read_text(encoding="utf-8"))["name"]
    text = json.loads(catalog.read_text(encoding="utf-8"))["ask.privacy"]
    assert model_name in text
    assert "{model}" not in text


def test_ask_privacy_html_fallback_matches_english_and_names_model():
    model_name = json.loads(ASK_MODEL_JSON.read_text(encoding="utf-8"))["name"]
    english = json.loads((I18N_DIR / "en.json").read_text(encoding="utf-8"))["ask.privacy"]
    parsed = _parse_ask_view()
    html_text = " ".join(parsed.panel_keys["ask.privacy"].split())
    assert model_name in html_text
    assert html_text == english
