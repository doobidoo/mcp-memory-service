"""server.json must describe a package the MCP Registry can verify and start."""

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_readme_proves_ownership_of_the_registry_name():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.findall(r"<!-- mcp-name: (\S+) -->", readme) == [MANIFEST["name"]]


def test_package_name_is_a_command_uvx_can_run():
    package = MANIFEST["packages"][0]
    assert package["identifier"] == PROJECT["name"]
    assert package["identifier"] in PROJECT["scripts"]


def test_manifest_versions_agree_and_description_fits():
    assert MANIFEST["version"] == MANIFEST["packages"][0]["version"]
    assert len(MANIFEST["description"]) <= 100  # registry limit
