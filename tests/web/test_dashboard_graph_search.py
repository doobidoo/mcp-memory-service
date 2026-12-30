"""Jump-to-node search for the knowledge graph (#1855).

Runs the Node regressions in test_dashboard_graph_search.cjs, and checks that the
two search fields are wired to the i18n catalogs and that every catalog
translates the new keys.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "mcp_memory_service" / "web" / "static"
APP_JS = STATIC / "app.js"
INDEX_HTML = STATIC / "index.html"
I18N_DIR = STATIC / "i18n"

# Every key the search uses, as en.json has it.
SEARCH_STRINGS = {
    "analytics.graphSearchPlaceholder": "Jump to node...",
    "analytics.graphSearchLabel": "Search graph nodes by content or tag",
    "analytics.graphSearchResults": "Matching nodes",
    "analytics.graphSearchNoMatches": "No matching nodes",
}

# index.html: (attribute, key, how many sites) for the inline and fullscreen fields together.
HTML_SITES = [
    ("data-i18n-placeholder", "analytics.graphSearchPlaceholder", 2),
    ("data-i18n-aria", "analytics.graphSearchLabel", 2),
    ("data-i18n-aria", "analytics.graphSearchResults", 2),
]

CATALOGS = sorted(path.name for path in I18N_DIR.glob("*.json"))


def _catalog(name):
    return json.loads((I18N_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_graph_search() -> None:
    result = subprocess.run(
        ["node", "--test", "tests/web/test_dashboard_graph_search.cjs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_english_catalog_has_every_search_string():
    english = _catalog("en.json")
    assert {key: english.get(key) for key in SEARCH_STRINGS} == SEARCH_STRINGS


@pytest.mark.parametrize("name", CATALOGS)
def test_every_catalog_translates_every_search_key(name):
    catalog = _catalog(name)
    missing = [key for key in SEARCH_STRINGS if not str(catalog.get(key, "")).strip()]
    assert not missing, f"{name} lacks {missing}"
    if name != "en.json":
        untranslated = [
            key for key in SEARCH_STRINGS if catalog[key] == SEARCH_STRINGS[key]
        ]
        assert not untranslated, f"{name} keeps the English text for {untranslated}"


def test_both_fields_reference_their_keys():
    html = INDEX_HTML.read_text(encoding="utf-8")
    counts = {
        (attr, key): len(re.findall(rf'{attr}="{re.escape(key)}"', html))
        for attr, key, _ in HTML_SITES
    }
    assert counts == {(attr, key): n for attr, key, n in HTML_SITES}


@pytest.mark.parametrize(
    ("prefix", "container"),
    [
        ("graph", 'class="chart-controls"'),
        ("graphFullscreen", 'class="graph-fullscreen-controls"'),
    ],
)
def test_each_field_sits_with_the_graph_controls_outside_the_canvas(prefix, container):
    html = INDEX_HTML.read_text(encoding="utf-8")
    input_tag = re.search(rf'<input [^>]*id="{prefix}SearchInput"[^>]*>', html)
    assert input_tag, f"{prefix}SearchInput missing"
    tag = input_tag.group(0)
    for attr in (
        'role="combobox"',
        'aria-autocomplete="list"',
        'aria-expanded="false"',
        f'aria-controls="{prefix}SearchResults"',
        'autocomplete="off"',
    ):
        assert attr in tag, attr
    assert re.search(
        rf'<ul id="{prefix}SearchResults" [^>]*role="listbox"[^>]*hidden>', html
    )
    # In the toolbar, not inside the container every render empties.
    toolbar = html.rindex(container, 0, input_tag.start())
    canvas = (
        "graphVisualizationContainer"
        if prefix == "graph"
        else "graphFullscreenContainer"
    )
    assert toolbar < input_tag.start() < html.index(f'id="{canvas}"')


def test_app_js_uses_the_no_matches_key_with_its_english_fallback():
    js = APP_JS.read_text(encoding="utf-8")
    calls = re.findall(r"this\.t\('analytics\.graphSearchNoMatches', '([^']*)'\)", js)
    assert calls == [SEARCH_STRINGS["analytics.graphSearchNoMatches"]]
    assert "dataset.i18n = 'analytics.graphSearchNoMatches'" in js


def test_search_logic_credits_second_brain_os():
    js = APP_JS.read_text(encoding="utf-8")
    assert re.search(
        r"second-brain-os \(MIT License\)\s*\n\s*\* by undefined-ui, search\(\)", js
    )
