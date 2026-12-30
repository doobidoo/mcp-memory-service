"""The settings dialog describes what the settings really do."""

import json
from pathlib import Path

import pytest

from mcp_memory_service.web.api.configuration import PARAM_DESCRIPTIONS

STATIC = Path(__file__).resolve().parents[2] / "src/mcp_memory_service/web/static"


@pytest.mark.parametrize("key", [
    "settings.quality.boost.label",
    "settings.quality.boost.help",
    "settings.credentials.syncHelpHttp",
])
def test_fallback_text_matches_the_english_catalog(key):
    catalog = json.loads((STATIC / "i18n/en.json").read_text(encoding="utf-8"))
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    assert f'="{key}">{catalog[key]}</' in html


def test_descriptions_name_the_limits_of_the_settings():
    assert "does not rerank" in PARAM_DESCRIPTIONS["MCP_QUALITY_BOOST_ENABLED"]
    assert "No effect" in PARAM_DESCRIPTIONS["MCP_HTTP_ENABLED"]
    assert "ignored by memory server" in PARAM_DESCRIPTIONS["MCP_HYBRID_SYNC_OWNER"]
