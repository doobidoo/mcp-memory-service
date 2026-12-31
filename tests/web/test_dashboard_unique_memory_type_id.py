"""Regression test for #2165: dashboard element ids must be unique.

The document upload form and the add/edit memory modal used to share
id="memoryType", so getElementById returned the wrong select.
"""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[2] / "src" / "mcp_memory_service" / "web" / "static"


def _html():
    return (STATIC / "index.html").read_text(encoding="utf-8")


def test_memory_type_id_is_unique():
    ids = re.findall(r'\bid="memoryType"', _html())
    assert len(ids) == 1


def test_upload_select_has_own_id():
    html = _html()
    assert len(re.findall(r'\bid="uploadMemoryType"', html)) == 1
    assert 'for="uploadMemoryType"' in html


def test_upload_code_uses_upload_id():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "this.memoryTypeInput = document.getElementById('uploadMemoryType')" in js
