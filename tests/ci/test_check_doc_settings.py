"""Tests for scripts/ci/check_doc_settings.py."""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_doc_settings.py"
spec = importlib.util.spec_from_file_location("check_doc_settings", SCRIPT)
cds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cds)

SOURCE = '''
import os
LIMIT = 1024 * 1024
A = os.getenv("MCP_HOST_X", "127.0.0.1")
B = safe_get_int_env("MCP_LIMIT_X", LIMIT, min_value=1)
C = safe_get_bool_env("MCP_FLAG_X", default=True)
D = os.getenv("MCP_PATH_X", os.path.join(BASE, "x.db"))
E = os.getenv("MCP_EMPTY_X", "")
F = os.getenv("MCP_NONE_X")
G = os.getenv("MCP_MIXED_X", "a")
I = os.getenv("MCP_MODEL_X", "all-MiniLM-L6-v2")
H = os.getenv("MCP_MIXED_X", compute())
'''
DEFAULTS = cds.code_defaults([SOURCE])


def wrong(text):
    known = set(cds.NAME_RE.findall(SOURCE))
    return cds.check({"doc.md": text}, known, DEFAULTS)


def test_code_defaults_keeps_literals_and_drops_computed_ones():
    assert DEFAULTS == {
        "MCP_HOST_X": {"127.0.0.1"},
        "MCP_LIMIT_X": {"1048576"},
        "MCP_FLAG_X": {"True"},
        "MCP_MODEL_X": {"all-MiniLM-L6-v2"},
    }


@pytest.mark.parametrize("text", [
    "| Variable | Default |\n|---|---|\n| `MCP_HOST_X` | `0.0.0.0` |",
    "| Variable | Purpose | Default |\n|---|---|---|\n"
    "| `MCP_FLAG_X` | switch | `false` |",
    "- `MCP_HOST_X`: bind address (default `0.0.0.0`).",
    "- `MCP_FLAG_X`: `true|false` (default: `false`)",
    "MCP_LIMIT_X=100  # default",
    "export MCP_LIMIT_X=5  # Default: 100",
    "- `MCP_FLAG_X` (default `0`)",
    # Names are case-sensitive, unlike booleans.
    "- `MCP_MODEL_X` (default `all-minilm-l6-v2`)",
])
def test_wrong_default_is_reported(text):
    findings = wrong(text)
    assert len(findings) == 1 and "defaults to" in findings[0]


@pytest.mark.parametrize("text", [
    "| Variable | Default |\n|---|---|\n| `MCP_HOST_X` | `127.0.0.1` |",
    "- `MCP_LIMIT_X`: bytes (default `1,048,576`)",
    "- `MCP_FLAG_X` (default `true`)",
    "- `MCP_FLAG_X` (default `1`)",
    "export MCP_LIMIT_X=5  # Default: 1048576",
    # A value that is set, not claimed to be the default.
    "export MCP_HOST_X=0.0.0.0",
    # The default belongs to the setting named last, which is computed.
    "- `MCP_HOST_X`, `MCP_PATH_X` (default `/data/x.db`)",
    # A table without a Default column states none.
    "| Variable | Example |\n|---|---|\n| `MCP_HOST_X` | `0.0.0.0` |",
])
def test_correct_or_unstated_default_passes(text):
    assert wrong(text) == []


def test_unknown_setting_is_reported_with_its_line():
    findings = wrong("ok\nSet `MCP_NOT_READ` to 1")
    assert findings == ["doc.md:2: no code reads MCP_NOT_READ"]


def test_name_prefix_is_not_a_setting():
    assert wrong("Per-tool `MCP_RATE_LIMIT_<tool>` overrides") == []


@pytest.mark.parametrize("path,excluded", [
    ("docs/archive/old.md", True),
    ("CHANGELOG.md", True),
    ("docs/adr/0008-x.md", True),
    ("docs/setup-guide.md", False),
    ("claude-hooks/CONFIGURATION.md", False),
])
def test_only_historical_documents_are_excluded(path, excluded):
    assert bool(cds.EXCLUDED.search(path)) is excluded


def test_repository_documents_match_the_code(capsys):
    assert cds.main() == 0, capsys.readouterr().out
