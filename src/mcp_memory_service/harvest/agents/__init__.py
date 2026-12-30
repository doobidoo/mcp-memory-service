"""Per-agent harvest rules, one YAML file per agent (#1481)."""

from pathlib import Path
from typing import Any, Dict

import yaml


def load_agent_profile(agent: str) -> Dict[str, Any]:
    """Load the packaged profile of ``agent``.

    A missing file is a broken install and raises: without its rules the parser
    would drop every message of that agent and report an empty session.
    """
    if not agent.isidentifier():
        raise ValueError("agent has to be a plain name")
    path = Path(__file__).parent / f"{agent}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
