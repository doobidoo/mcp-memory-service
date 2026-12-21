"""Regression tests for ``MCP_MISTAKE_NOTE_DEDUP_THRESHOLD`` env parsing.

Config values are read at import time, so each case imports
``mcp_memory_service.config.search`` in a subprocess with a controlled
environment and prints the resolved value as JSON.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ENV_VAR = "MCP_MISTAKE_NOTE_DEDUP_THRESHOLD"
DEFAULT_THRESHOLD = 0.85

PROBE = (
    "import json;"
    "from mcp_memory_service.config import search;"
    "print(json.dumps(search.MCP_MISTAKE_NOTE_DEDUP_THRESHOLD))"
)


def _load_threshold(tmp_path: Path, value: str) -> float:
    """Import the search config in a subprocess and return the threshold."""
    proc_env = dict(os.environ)
    proc_env[ENV_VAR] = value
    proc_env["MCP_MEMORY_BASE_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", PROBE],
        capture_output=True,
        text=True,
        env=proc_env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("value", ["abc", "0.8x"])
def test_malformed_threshold_falls_back_to_default(
    tmp_path: Path, value: str
) -> None:
    assert _load_threshold(tmp_path, value) == pytest.approx(DEFAULT_THRESHOLD)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_threshold_falls_back_to_default(
    tmp_path: Path, value: str
) -> None:
    assert _load_threshold(tmp_path, value) == pytest.approx(DEFAULT_THRESHOLD)


def test_empty_threshold_uses_default(tmp_path: Path) -> None:
    assert _load_threshold(tmp_path, "") == pytest.approx(DEFAULT_THRESHOLD)


def test_valid_threshold_is_kept(tmp_path: Path) -> None:
    assert _load_threshold(tmp_path, "0.9") == pytest.approx(0.9)


@pytest.mark.parametrize("value,expected", [("1.5", 1.0), ("-0.2", 0.0)])
def test_out_of_range_threshold_is_still_clamped(
    tmp_path: Path, value: str, expected: float
) -> None:
    assert _load_threshold(tmp_path, value) == pytest.approx(expected)
