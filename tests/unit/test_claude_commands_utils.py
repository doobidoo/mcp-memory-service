"""The slash command installer must find the files in claude_commands/."""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "utils" / "claude_commands_utils.py"


def _load():
    spec = importlib.util.spec_from_file_location("claude_commands_utils", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_installs_every_command_but_not_the_readme(tmp_path, monkeypatch):
    utils = _load()
    monkeypatch.setattr(utils, "get_claude_commands_directory", lambda: tmp_path)

    success, installed = utils.install_command_files()

    sources = (REPO_ROOT / "claude_commands").glob("*.md")
    expected = {f.name for f in sources} - {"README.md"}
    assert success
    assert "memory-store.md" in expected
    assert set(installed) == expected == {f.name for f in tmp_path.glob("*.md")}
