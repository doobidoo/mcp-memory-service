"""Regression tests for hybrid weight env parsing (#2278).

Config values are read at import time, so each case imports
``mcp_memory_service.config.search`` in a subprocess with a controlled
environment and prints the resolved values as JSON.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = (
    "import json;"
    "from mcp_memory_service.config import search;"
    "print(json.dumps({"
    "'keyword': search.MCP_HYBRID_KEYWORD_WEIGHT,"
    "'semantic': search.MCP_HYBRID_SEMANTIC_WEIGHT,"
    "'boost': search.MCP_HYBRID_RRF_CONSENSUS_BOOST}))"
)


def _load_search_config(tmp_path: Path, **env: str) -> dict[str, float]:
    proc_env = dict(os.environ)
    for key in (
        "MCP_HYBRID_KEYWORD_WEIGHT",
        "MCP_HYBRID_SEMANTIC_WEIGHT",
        "MCP_HYBRID_RRF_CONSENSUS_BOOST",
    ):
        proc_env[key] = ""
    proc_env.update(env)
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


def test_both_weights_zero_fall_back_to_defaults(tmp_path: Path) -> None:
    values = _load_search_config(
        tmp_path,
        MCP_HYBRID_KEYWORD_WEIGHT="0",
        MCP_HYBRID_SEMANTIC_WEIGHT="0",
    )
    assert values["keyword"] == pytest.approx(0.3)
    assert values["semantic"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "env,expected_keyword,expected_semantic",
    [
        ({"MCP_HYBRID_KEYWORD_WEIGHT": "abc"}, 0.3, 0.7),
        ({"MCP_HYBRID_SEMANTIC_WEIGHT": "nan"}, 0.3, 0.7),
        ({"MCP_HYBRID_SEMANTIC_WEIGHT": "inf"}, 0.3, 0.7),
        ({"MCP_HYBRID_KEYWORD_WEIGHT": "-inf"}, 0.3, 0.7),
        ({"MCP_HYBRID_KEYWORD_WEIGHT": "2"}, 0.3, 0.7),
    ],
)
def test_malformed_or_non_finite_weights_fall_back_to_defaults(
    tmp_path: Path,
    env: dict[str, str],
    expected_keyword: float,
    expected_semantic: float,
) -> None:
    values = _load_search_config(tmp_path, **env)
    assert values["keyword"] == pytest.approx(expected_keyword)
    assert values["semantic"] == pytest.approx(expected_semantic)


@pytest.mark.parametrize(
    "env,expected_keyword,expected_semantic",
    [
        (
            {"MCP_HYBRID_KEYWORD_WEIGHT": "0", "MCP_HYBRID_SEMANTIC_WEIGHT": "0.7"},
            0.0,
            1.0,
        ),
        (
            {"MCP_HYBRID_KEYWORD_WEIGHT": "0.3", "MCP_HYBRID_SEMANTIC_WEIGHT": "0"},
            1.0,
            0.0,
        ),
    ],
)
def test_single_zero_weight_is_valid_and_normalized(
    tmp_path: Path,
    env: dict[str, str],
    expected_keyword: float,
    expected_semantic: float,
) -> None:
    values = _load_search_config(tmp_path, **env)
    assert values["keyword"] == pytest.approx(expected_keyword)
    assert values["semantic"] == pytest.approx(expected_semantic)


@pytest.mark.parametrize("boost", ["abc", "nan", "inf"])
def test_malformed_or_non_finite_consensus_boost_falls_back(
    tmp_path: Path, boost: str
) -> None:
    values = _load_search_config(tmp_path, MCP_HYBRID_RRF_CONSENSUS_BOOST=boost)
    assert values["boost"] == pytest.approx(0.1)
