"""server.json must describe a package the MCP Registry can verify and start."""

import json
import re
import tomllib
from pathlib import Path

import yaml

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


def test_release_publishes_the_entry_after_pypi_and_only_for_tags():
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    jobs = yaml.safe_load(workflow)["jobs"]
    job = jobs["publish-mcp-registry"]
    assert job["needs"] == "publish-pypi"
    assert job["if"] == "startsWith(github.ref, 'refs/tags/v')"
    # The registry name is part of the lookup URL and has to follow server.json.
    assert MANIFEST["name"].replace("/", "%2F") in job["steps"][-1]["run"]
    # Only this job may ask GitHub for an identity token.
    assert [n for n, j in jobs.items() if "id-token" in j.get("permissions", {})] == [
        "publish-mcp-registry"
    ]
