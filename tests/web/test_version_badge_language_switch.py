"""The version badge keeps its version number across a language switch.

applyTranslations() rewrites every element with a data-i18n attribute. The
header badge starts with data-i18n="header.versionLoading" and loadVersion()
replaces its text with the version. Unless loadVersion() removes data-i18n,
the next language switch overwrites the version with the "Loading..." string
(issue #2258). This test extracts the real loadVersion() and applyTranslations()
from app.js and runs them in node against a fake badge element.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[2] / "src" / "mcp_memory_service" / "web" / "static" / "app.js"


def _method(js, name):
    match = re.search(rf"^    (?:async )?{name}\([^)]*\) \{{\n.*?^    \}}\n", js, re.S | re.M)
    assert match, f"{name}() not found in app.js"
    return match.group(0).strip()


def _script(js):
    load = _method(js, "loadVersion")
    apply = _method(js, "applyTranslations")
    return f"""
const badge = {{
  textContent: 'Loading...',
  dataset: {{ i18n: 'header.versionLoading' }},
  removeAttribute(name) {{ if (name === 'data-i18n') delete this.dataset.i18n; }},
  hasAttribute() {{ return false; }},
  getAttribute() {{ return null; }},
}};
globalThis.document = {{
  getElementById: (id) => (id === 'versionBadge' ? badge : null),
  querySelectorAll: () => (badge.dataset.i18n ? [badge] : []),
}};
class Dashboard {{
  constructor(lang) {{
    this.currentLang = lang;
    this.translations = {{ 'header.versionLoading': lang === 'en' ? 'Loading...' : '加载中...' }};
    this.fallbackTranslations = {{}};
  }}
  t(key, fallback) {{ return this.translations[key] ?? fallback; }}
  async apiCall() {{
    if (process.argv[2] === 'error') throw new Error('health check failed');
    return {{ version: '13.3.0' }};
  }}
  updateLanguageSwitcher() {{}}
  {load}
  {apply}
}}
(async () => {{
  const app = new Dashboard('zh');
  await app.loadVersion();
  app.currentLang = 'en';
  app.translations = {{ 'header.versionLoading': 'Loading...' }};
  await app.applyTranslations();
  console.log(JSON.stringify({{ text: badge.textContent }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required")
@pytest.mark.parametrize(
    ("response", "expected"), [("ok", "v13.3.0"), ("error", "v?.?.?")]
)
def test_version_badge_keeps_version_after_language_switch(
    tmp_path: Path, response: str, expected: str,
) -> None:
    script = tmp_path / "check.js"
    script.write_text(_script(APP_JS.read_text(encoding="utf-8")), encoding="utf-8")
    out = subprocess.run(
        ["node", str(script), response], capture_output=True, text=True, timeout=30,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == {"text": expected}
