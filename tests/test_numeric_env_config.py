"""Regression tests for numeric env parsing in the config layer.

Config values are read at import time, so each case imports the config
submodules in a subprocess with a controlled environment and prints the
resolved values as JSON. Malformed or non-finite values must fall back to
the documented defaults (via ``safe_get_int_env`` / ``safe_get_float_env``)
instead of crashing config import or propagating ``nan``/``inf``.
"""

import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Every numeric env var parsed at import time by config/consolidation.py
# and config/quality.py, mapped to its documented default.
CONSOLIDATION_QUALITY_VARS = {
    "MCP_ASSOCIATION_MIN_SIMILARITY": 0.3,
    "MCP_ASSOCIATION_MAX_SIMILARITY": 0.7,
    "MCP_ASSOCIATION_MAX_PAIRS": 1000,
    "MCP_CLUSTERING_MIN_SIZE": 5,
    "MCP_COMPRESSION_MAX_LENGTH": 500,
    "MCP_FORGETTING_RELEVANCE_THRESHOLD": 0.1,
    "MCP_FORGETTING_ACCESS_THRESHOLD": 90,
    "MCP_FORGETTING_MIN_AGE_DAYS": 365,
    "MCP_CONSOLIDATION_BATCH_SIZE": 500,
    "MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR": 1.2,
    "MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY": 0.7,
    "MCP_QUALITY_BOOST_WEIGHT": 0.3,
    "MCP_MAINTAIN_AUTO_RESOLVE_THRESHOLD": 0.95,
    "MCP_AUTO_EXTRACT_MIN_CONFIDENCE": 0.6,
}

PROBE = (
    "import json;"
    "from mcp_memory_service.config import consolidation as c;"
    "from mcp_memory_service.config import quality as q;"
    "cfg = c.CONSOLIDATION_CONFIG;"
    "print(json.dumps({"
    "'MCP_ASSOCIATION_MIN_SIMILARITY': cfg['min_similarity'],"
    "'MCP_ASSOCIATION_MAX_SIMILARITY': cfg['max_similarity'],"
    "'MCP_ASSOCIATION_MAX_PAIRS': cfg['max_pairs_per_run'],"
    "'MCP_CLUSTERING_MIN_SIZE': cfg['min_cluster_size'],"
    "'MCP_COMPRESSION_MAX_LENGTH': cfg['max_summary_length'],"
    "'MCP_FORGETTING_RELEVANCE_THRESHOLD': cfg['relevance_threshold'],"
    "'MCP_FORGETTING_ACCESS_THRESHOLD': cfg['access_threshold_days'],"
    "'MCP_FORGETTING_MIN_AGE_DAYS': cfg['forgetting_min_age_days'],"
    "'MCP_CONSOLIDATION_BATCH_SIZE': cfg['batch_size'],"
    "'MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR':"
    " c.MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR,"
    "'MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY':"
    " c.MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY,"
    "'MCP_QUALITY_BOOST_WEIGHT': q.MCP_QUALITY_BOOST_WEIGHT,"
    "'MCP_MAINTAIN_AUTO_RESOLVE_THRESHOLD': q.MAINTAIN_AUTO_RESOLVE_THRESHOLD,"
    "'MCP_AUTO_EXTRACT_MIN_CONFIDENCE': q.MCP_AUTO_EXTRACT_MIN_CONFIDENCE}))"
)

CLOUDFLARE_VARS = {
    "CLOUDFLARE_LARGE_CONTENT_THRESHOLD": 1048576,
    "CLOUDFLARE_MAX_RETRIES": 3,
    "CLOUDFLARE_BASE_DELAY": 1.0,
}

CLOUDFLARE_PROBE = (
    "import json;"
    "from mcp_memory_service.config import storage as s;"
    "print(json.dumps({"
    "'CLOUDFLARE_LARGE_CONTENT_THRESHOLD': s.CLOUDFLARE_LARGE_CONTENT_THRESHOLD,"
    "'CLOUDFLARE_MAX_RETRIES': s.CLOUDFLARE_MAX_RETRIES,"
    "'CLOUDFLARE_BASE_DELAY': s.CLOUDFLARE_BASE_DELAY}))"
)


def _run_probe(tmp_path: Path, probe: str, cleared: dict, **env: str) -> dict:
    proc_env = dict(os.environ)
    for key in cleared:
        proc_env[key] = ""
    proc_env.update(env)
    proc_env["MCP_MEMORY_BASE_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=proc_env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def probe_all(tmp_path_factory):
    """Probe with every variable set to the same bad value, once per value.

    Each import costs a subprocess, and the variables do not influence each
    other, so one probe answers the question for all of them.
    """

    @functools.cache
    def run(bad: str) -> dict:
        return _run_probe(
            tmp_path_factory.mktemp("config"),
            PROBE,
            CONSOLIDATION_QUALITY_VARS,
            **dict.fromkeys(CONSOLIDATION_QUALITY_VARS, bad),
        )

    return run


@pytest.fixture(scope="module")
def probe_all_cloudflare(tmp_path_factory):
    """Same as ``probe_all`` for the Cloudflare variables."""

    @functools.cache
    def run(bad: str) -> dict:
        return _run_probe(
            tmp_path_factory.mktemp("config"),
            CLOUDFLARE_PROBE,
            CLOUDFLARE_VARS,
            MCP_MEMORY_STORAGE_BACKEND="cloudflare",
            CLOUDFLARE_API_TOKEN="test-token",
            CLOUDFLARE_ACCOUNT_ID="test-account",
            CLOUDFLARE_VECTORIZE_INDEX="test-index",
            CLOUDFLARE_D1_DATABASE_ID="test-d1",
            **dict.fromkeys(CLOUDFLARE_VARS, bad),
        )

    return run


@pytest.mark.parametrize("var,default", sorted(CONSOLIDATION_QUALITY_VARS.items()))
@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-inf"])
def test_malformed_numeric_env_falls_back_to_default(
    probe_all, var: str, default: float, bad: str
) -> None:
    assert probe_all(bad)[var] == pytest.approx(default)


def test_valid_numeric_env_values_are_honored(tmp_path: Path) -> None:
    values = _run_probe(
        tmp_path,
        PROBE,
        CONSOLIDATION_QUALITY_VARS,
        MCP_ASSOCIATION_MIN_SIMILARITY="0.45",
        MCP_CONSOLIDATION_BATCH_SIZE="250",
        MCP_QUALITY_BOOST_WEIGHT="0.5",
    )
    assert values["MCP_ASSOCIATION_MIN_SIMILARITY"] == pytest.approx(0.45)
    assert values["MCP_CONSOLIDATION_BATCH_SIZE"] == 250
    assert values["MCP_QUALITY_BOOST_WEIGHT"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "var,bad,default",
    [
        # Ranges that were already validated before this change.
        ("MCP_QUALITY_BOOST_WEIGHT", "2", 0.3),
        ("MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR", "3", 1.2),
        ("MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY", "-0.5", 0.7),
        ("MCP_AUTO_EXTRACT_MIN_CONFIDENCE", "1.5", 0.6),
    ],
)
def test_out_of_range_numeric_env_falls_back_to_default(
    tmp_path: Path, var: str, bad: str, default: float
) -> None:
    values = _run_probe(
        tmp_path, PROBE, CONSOLIDATION_QUALITY_VARS, **{var: bad}
    )
    assert values[var] == pytest.approx(default)


def test_range_boundaries_are_accepted(tmp_path: Path) -> None:
    # safe_get_float_env rejects only value < min or value > max, so the
    # endpoints of the pre-existing ranges stay valid (closed interval).
    lower = _run_probe(
        tmp_path,
        PROBE,
        CONSOLIDATION_QUALITY_VARS,
        MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR="1.0",
        MCP_QUALITY_BOOST_WEIGHT="0.0",
        MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY="0.0",
        MCP_AUTO_EXTRACT_MIN_CONFIDENCE="0.0",
    )
    assert lower["MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR"] == pytest.approx(1.0)
    assert lower["MCP_QUALITY_BOOST_WEIGHT"] == pytest.approx(0.0)
    assert lower["MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY"] == pytest.approx(0.0)
    assert lower["MCP_AUTO_EXTRACT_MIN_CONFIDENCE"] == pytest.approx(0.0)
    upper = _run_probe(
        tmp_path,
        PROBE,
        CONSOLIDATION_QUALITY_VARS,
        MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR="2.0",
        MCP_QUALITY_BOOST_WEIGHT="1.0",
        MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY="1.0",
        MCP_AUTO_EXTRACT_MIN_CONFIDENCE="1.0",
    )
    assert upper["MCP_CONSOLIDATION_QUALITY_BOOST_FACTOR"] == pytest.approx(2.0)
    assert upper["MCP_QUALITY_BOOST_WEIGHT"] == pytest.approx(1.0)
    assert upper["MCP_CONSOLIDATION_MIN_CONNECTED_QUALITY"] == pytest.approx(1.0)
    assert upper["MCP_AUTO_EXTRACT_MIN_CONFIDENCE"] == pytest.approx(1.0)


@pytest.mark.parametrize("var,default", sorted(CLOUDFLARE_VARS.items()))
@pytest.mark.parametrize("bad", ["abc", "nan", "inf"])
def test_malformed_cloudflare_numeric_env_falls_back_to_default(
    probe_all_cloudflare, var: str, default: float, bad: str
) -> None:
    assert probe_all_cloudflare(bad)[var] == pytest.approx(default)
