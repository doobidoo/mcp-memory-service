"""Harvest finds the transcript directory of any working directory."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcp_memory_service.harvest.parser import claude_project_dir_name
from mcp_memory_service.server import MemoryServer
from mcp_memory_service.web.api.harvest import _resolve_project_path


@pytest.mark.parametrize(
    "cwd, name",
    [
        ("/Users/me/proj", "-Users-me-proj"),
        ("/home/me/my_app.web", "-home-me-my-app-web"),
        ("/home/me/My Notes", "-home-me-My-Notes"),
        ("C:\\Users\\me\\app", "C--Users-me-app"),
    ],
)
def test_name_matches_claude_code(cwd, name):
    assert claude_project_dir_name(cwd) == name


@pytest.fixture
def projects(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    directory = tmp_path / ".claude" / "projects"
    directory.mkdir(parents=True)
    return directory


def test_endpoint_accepts_the_name_the_hook_sends(projects):
    (projects / "-home-me-my-app-web").mkdir()

    resolved = _resolve_project_path("-home-me-my_app.web")

    assert resolved == (projects / "-home-me-my-app-web").resolve()


def test_endpoint_prefers_an_exact_match(projects):
    (projects / "my_app").mkdir()
    (projects / "my-app").mkdir()

    assert _resolve_project_path("my_app").name == "my_app"


def test_endpoint_does_not_follow_a_link_out(projects, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (projects / "my-app").symlink_to(outside)

    assert _resolve_project_path("my_app") != outside.resolve()


@pytest.mark.asyncio
async def test_tool_finds_the_project_of_the_working_directory(
    projects, tmp_path, monkeypatch
):
    monkeypatch.delenv("MCP_HARVEST_SESSION_DIR", raising=False)
    cwd = tmp_path / "my_app.web"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    (projects / claude_project_dir_name(str(Path.cwd()))).mkdir()

    server = SimpleNamespace()
    [reply] = await MemoryServer.handle_memory_harvest(server, {})

    assert "Project directory not found" not in reply.text, json.loads(reply.text)
