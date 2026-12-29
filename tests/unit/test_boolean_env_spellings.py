"""``1``, ``yes`` and ``on`` switch a setting on, like ``true``.

Several switches compared with ``'true'`` only. ``MCP_FORGETTING_ENABLED=1`` turned
forgetting off, and ``MCP_PEER_VERIFY_SSL=1`` turned certificate checks off.
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mcp_memory_service.compat import env_is_true
from mcp_memory_service.consolidation import quarantine
from mcp_memory_service.quality.config import QualityConfig
from mcp_memory_service.reasoning import nli
from mcp_memory_service.server.handlers import memory as memory_handlers
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.semantic_dedup import apply_semantic_dedup_config

# Read once at import, so each value needs its own process.
CONFIG_SWITCHES = {
    "MCP_CONSOLIDATION_ENABLED": "config.CONSOLIDATION_ENABLED",
    "MCP_MEMORY_INCLUDE_HOSTNAME": "config.INCLUDE_HOSTNAME",
    "MCP_DECAY_ENABLED": "cfg['decay_enabled']",
    "MCP_ASSOCIATIONS_ENABLED": "cfg['associations_enabled']",
    "MCP_CLUSTERING_ENABLED": "cfg['clustering_enabled']",
    "MCP_COMPRESSION_ENABLED": "cfg['compression_enabled']",
    "MCP_FORGETTING_ENABLED": "cfg['forgetting_enabled']",
    "MCP_CONSOLIDATION_INCREMENTAL": "cfg['incremental_mode']",
    "MCP_CONSOLIDATION_STORE_ASSOCIATIONS": "config.CONSOLIDATION_STORE_ASSOCIATIONS",
    "MCP_CONSOLIDATION_AUTO_SUPERSEDE": "config.CONSOLIDATION_AUTO_SUPERSEDE",
    "MCP_TYPED_EDGES_ENABLED": "config.TYPED_EDGES_ENABLED",
    "MCP_MDNS_ENABLED": "config.MDNS_ENABLED",
    "MCP_PEER_VERIFY_SSL": "config.PEER_VERIFY_SSL",
    "MCP_CONTRADICTION_DETECTION_ENABLED": "contradictions.CONTRADICTION_ENABLED",
    "MCP_CONTRADICTION_ON_STORE": "contradictions.CONTRADICTION_ON_STORE",
}


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on", "enabled", " 1 "])
def test_on_spellings(value: str) -> None:
    assert env_is_true(value) is True


@pytest.mark.parametrize("value", [None, "", "false", "0", "no", "off", "ture"])
def test_everything_else_is_off(value) -> None:
    assert env_is_true(value) is False


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False), ("", False)])
def test_config_switches(tmp_path, value: str, expected: bool) -> None:
    fields = ", ".join(f"'{name}': {expr}" for name, expr in CONFIG_SWITCHES.items())
    probe = (
        "import json\n"
        "from mcp_memory_service import config\n"
        "from mcp_memory_service.consolidation import contradictions\n"
        "cfg = config.CONSOLIDATION_CONFIG\n"
        f"print(json.dumps({{{fields}}}))\n"
    )
    env = {**os.environ, **dict.fromkeys(CONFIG_SWITCHES, value)}
    env["MCP_MEMORY_BASE_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, env=env, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    switches = json.loads(result.stdout.strip().splitlines()[-1])
    assert switches == dict.fromkeys(CONFIG_SWITCHES, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("value, expected", [("1", "nli belief"), ("0", ""), ("", "")])
async def test_on_store_checks_switch(monkeypatch, value: str, expected: str) -> None:
    monkeypatch.setenv("MCP_NLI_ON_STORE", value)
    monkeypatch.delenv("MCP_NLI_ON_STORE_ASYNC", raising=False)
    monkeypatch.setattr(
        memory_handlers, "_nli_note_after_store", AsyncMock(return_value="nli ")
    )
    monkeypatch.setattr(
        memory_handlers, "_belief_note_after_store", AsyncMock(return_value="belief")
    )
    note = await memory_handlers._on_store_checks_note(
        None, "content", {"memory": {}}, "default"
    )
    assert note == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("value, expected", [("1", "abc123"), ("0", None), ("", None)])
async def test_duplicate_rescue_switch(monkeypatch, value: str, expected) -> None:
    monkeypatch.setenv("MCP_NLI_ON_STORE", value)
    verdict = SimpleNamespace(label="contradiction", confidence=1.0)
    classifier = SimpleNamespace(classify=AsyncMock(return_value=verdict))
    monkeypatch.setattr(nli, "NLIClassifier", lambda backend: classifier)
    monkeypatch.setattr(quarantine, "_warn_if_gate_unreachable", lambda *_: None)
    existing = SimpleNamespace(content="The port is 8000.")
    service = SimpleNamespace(
        storage=SimpleNamespace(get_by_hash=AsyncMock(return_value=existing))
    )
    found = await MemoryService._contradiction_behind_duplicate(
        service,
        SimpleNamespace(content="The port is 8443."),
        "semantically similar to abc123",
    )
    assert found == expected


def test_quality_switches(monkeypatch) -> None:
    for name in ("SYSTEM", "BOOST", "IMPLICIT_BLEND", "FALLBACK"):
        monkeypatch.setenv(f"MCP_QUALITY_{name}_ENABLED", "1")
    config = QualityConfig.from_env()
    assert config.enabled is True
    assert config.boost_enabled is True
    assert config.implicit_blend_enabled is True
    assert config.fallback_enabled is True


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False), ("", False)])
def test_semantic_dedup_switch(value: str, expected: bool) -> None:
    target = SimpleNamespace()
    apply_semantic_dedup_config(target, {"MCP_SEMANTIC_DEDUP_ENABLED": value})
    assert target.semantic_dedup_enabled is expected
