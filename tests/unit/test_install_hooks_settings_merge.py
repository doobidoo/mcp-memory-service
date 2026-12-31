"""Regression tests for claude-hooks/install_hooks.py's settings.json merge logic.

Covers two bugs in HookInstaller.configure_claude_settings():

1. The opt-out path used to delete the entire "PreToolUse" key from an
   existing settings.json instead of only permission-request.js's own
   group, wiping out any other PreToolUse hook a user had registered
   (their own, or a different tool's) on every non-interactive reinstall
   -- install_permission_hook defaults to False when the prompt can't be
   asked (stdin isn't a TTY), so this fired on every unattended sync.

2. The per-hook-type merge check was all-or-nothing rather than
   per-group: appending a new group to an existing hook_type checked
   whether ALL new groups' commands were already present as one set, so
   as soon as one group in a batch was new, every group in that batch
   -- including ones already registered -- got re-appended, duplicating
   them.
"""

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest


def _load_install_hooks_module():
    repo_root = Path(__file__).resolve().parents[2]
    install_hooks_py = repo_root / "claude-hooks" / "install_hooks.py"
    spec = importlib.util.spec_from_file_location("install_hooks", install_hooks_py)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def installer(monkeypatch, tmp_path):
    module = _load_install_hooks_module()
    monkeypatch.setenv("HOME", str(tmp_path))
    inst = module.HookInstaller()
    inst.claude_hooks_dir = tmp_path / ".claude" / "hooks"
    (inst.claude_hooks_dir / "core").mkdir(parents=True, exist_ok=True)
    (inst.claude_hooks_dir / "core" / "permission-request.js").write_text("// stub\n")
    (inst.claude_hooks_dir / "statusline.sh").write_text("#!/bin/sh\n")
    return inst


def _pretooluse_groups(settings_path):
    settings = json.loads(settings_path.read_text())
    return settings.get("hooks", {}).get("PreToolUse", [])


@pytest.mark.parametrize("content", [
    b'{"permissions": {"deny": ["Read(.env)"]},}',  # trailing comma
    b'{"permissions": {"deny": ["Read(.env)"]}, "hooks": []}',
    '{"env": {"NAME": "Zo\u00eb"}}'.encode("cp1252"),
    b'[]',
])
def test_settings_that_cannot_be_merged_are_not_replaced(installer, capsys, content):
    settings_path = installer.claude_hooks_dir.parent / "settings.json"
    backup_path = settings_path.with_suffix(".json.backup")
    settings_path.write_bytes(content)

    assert installer.configure_claude_settings() is False
    assert settings_path.read_bytes() == content
    assert "not changed" in capsys.readouterr().out
    # Nothing was changed, so a second run finds the same file
    assert installer.configure_claude_settings() is False
    assert settings_path.read_bytes() == content
    assert not backup_path.exists()


@pytest.mark.parametrize("damaged", ['{"model": "opus",}', '{"model": "opus", "hooks": []}'])
def test_unusable_settings_do_not_replace_a_good_backup(installer, damaged):
    settings_path = installer.claude_hooks_dir.parent / "settings.json"
    backup_path = settings_path.with_suffix(".json.backup")
    settings_path.write_text('{"model": "opus"}')
    assert installer.configure_claude_settings()

    settings_path.write_text(damaged)
    assert not installer.configure_claude_settings()
    assert json.loads(backup_path.read_text()) == {"model": "opus"}


@pytest.mark.parametrize("content", [b"", b"\n", b'\xef\xbb\xbf{"model": "opus"}'])
def test_empty_settings_and_a_byte_order_mark_are_accepted(installer, content):
    settings_path = installer.claude_hooks_dir.parent / "settings.json"
    settings_path.write_bytes(content)

    assert installer.configure_claude_settings()

    settings = json.loads(settings_path.read_text())
    assert "SessionEnd" in settings["hooks"]
    assert settings.get("model") == ("opus" if b"opus" in content else None)


def test_opt_out_removes_only_permission_request_group(installer):
    """A user's own PreToolUse hook must survive opting out of permission-request."""
    settings_path = installer.claude_hooks_dir.parent / "settings.json"
    settings_path.write_text(json.dumps({
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "mcp__",
                    "hooks": [{"type": "command", "command": str(
                        installer.claude_hooks_dir / "core" / "permission-request.js"
                    )}],
                },
                {
                    "matcher": "Bash",
                    "hooks": [{"type": "command", "command": "some-users-own-hook"}],
                },
            ]
        }
    }))

    ok = installer.configure_claude_settings(install_permission_hook=False)
    assert ok

    groups = _pretooluse_groups(settings_path)
    commands = [h["command"] for g in groups for h in g["hooks"]]
    assert "some-users-own-hook" in commands
    assert not any("permission-request.js" in c for c in commands)


def test_reinstall_does_not_duplicate_existing_groups(installer):
    """Running the installer twice must not duplicate any PreToolUse group.

    This installer's own hook_config currently only ever produces one
    PreToolUse group per run, so it does not exercise the all-or-nothing
    vs. per-group distinction directly (that only matters once a
    hook_type's new-groups batch contains more than one group at a
    time). What this does verify: reinstalling doesn't duplicate a
    pre-existing group that the installer doesn't own, and the merge
    correctly treats "already registered" per-group rather than
    dropping/duplicating based on the whole hook_type's state."""
    settings_path = installer.claude_hooks_dir.parent / "settings.json"
    settings_path.write_text(json.dumps({
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "Bash",
                    "hooks": [{"type": "command", "command": "some-users-own-hook"}],
                }
            ]
        }
    }))

    for _ in range(2):
        ok = installer.configure_claude_settings(install_permission_hook=True)
        assert ok

    groups = _pretooluse_groups(settings_path)
    commands = [h["command"] for g in groups for h in g["hooks"]]
    assert commands.count("some-users-own-hook") == 1
    assert sum("permission-request.js" in c for c in commands) == 1
    assert len(groups) == 2


def test_opt_out_preserves_own_hook_sharing_a_group(installer):
    """A user's own hook sharing permission-request.js's matcher group must
    survive opting out -- group-level filtering used to drop it too, and
    the "other PreToolUse hooks preserved" message falsely claimed it
    hadn't."""
    settings_path = installer.claude_hooks_dir.parent / "settings.json"
    settings_path.write_text(json.dumps({
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "mcp__",
                    "hooks": [
                        {"type": "command", "command": str(
                            installer.claude_hooks_dir / "core" / "permission-request.js"
                        )},
                        {"type": "command", "command": "some-users-own-hook"},
                    ],
                },
            ]
        }
    }))

    ok = installer.configure_claude_settings(install_permission_hook=False)
    assert ok

    groups = _pretooluse_groups(settings_path)
    commands = [h["command"] for g in groups for h in g["hooks"]]
    assert "some-users-own-hook" in commands
    assert not any("permission-request.js" in c for c in commands)


def _commands(settings_path):
    hooks = json.loads(settings_path.read_text()).get("hooks", {})
    groups = [group for event in hooks.values() for group in event]
    return [hook["command"] for group in groups for hook in group["hooks"]]


def _run(installer, monkeypatch, *options):
    """Run the installer's main() without the claude CLI and the self-tests."""
    cls = type(installer)
    module = sys.modules[cls.__module__]
    monkeypatch.setattr(module, "HookInstaller", lambda: installer)
    monkeypatch.setattr(cls, "check_prerequisites", lambda self: True)
    monkeypatch.setattr(cls, "detect_claude_mcp_configuration", lambda self: None)
    monkeypatch.setattr(cls, "run_tests", lambda self, **_: True)
    argv = ["install_hooks.py", "--no-permission-hook", *options]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()


@pytest.fixture
def clean_installer(installer, tmp_path):
    """An installer whose target directory is empty."""
    shutil.rmtree(installer.claude_hooks_dir)
    installer.settings = tmp_path / ".claude" / "settings.json"
    installer.settings.parent.mkdir(exist_ok=True)
    return installer


@pytest.mark.parametrize(
    "options", [["--basic"], ["--natural-triggers"], ["--auto-capture"], []]
)
def test_every_registered_hook_can_load(clean_installer, monkeypatch, options):
    """No entry points to a missing file or a file with a missing import."""
    _run(clean_installer, monkeypatch, *options)

    commands = [c for c in _commands(clean_installer.settings) if c.startswith("node")]
    assert commands
    for command in commands:
        script = Path(command.split('"')[1])
        assert script.is_file(), command
        for module in re.findall(r"require\('(\.\.?/[^']+)'\)", script.read_text()):
            target = script.parent / module
            assert target.is_file() or target.with_suffix(".js").is_file(), module


def test_uninstall_removes_own_files_and_entries_only(clean_installer, monkeypatch):
    own_hook = {"type": "command", "command": "some-users-own-hook"}
    wrapper = clean_installer.claude_hooks_dir / "core" / "session-end.js.wrapper.sh"
    similar_hook = {"type": "command", "command": f'bash "{wrapper}"'}
    before = {
        "model": "opus",
        "hooks": {
            "Stop": [{"hooks": [own_hook]}],
            "PreCompact": [{"hooks": [own_hook, similar_hook]}],
        },
    }
    clean_installer.settings.write_text(json.dumps(before))
    _run(clean_installer, monkeypatch)
    config = clean_installer.claude_hooks_dir / "config.json"
    users_file = clean_installer.claude_hooks_dir / "core" / "my-hook.js"
    users_file.write_text("// mine\n")
    assert len(_commands(clean_installer.settings)) > 2

    _run(clean_installer, monkeypatch, "--uninstall")

    assert json.loads(clean_installer.settings.read_text()) == before
    left = [p for p in clean_installer.claude_hooks_dir.rglob("*") if p.is_file()]
    assert sorted(left) == sorted([config, users_file])


def test_uninstall_cleans_settings_without_files(clean_installer, monkeypatch):
    _run(clean_installer, monkeypatch, "--basic")
    shutil.rmtree(clean_installer.claude_hooks_dir)

    _run(clean_installer, monkeypatch, "--uninstall")

    assert _commands(clean_installer.settings) == []


def test_windows_entries_go_where_claude_code_reads_them(clean_installer, monkeypatch):
    clean_installer.platform_name = "windows"
    _run(clean_installer, monkeypatch, "--basic", "--auto-capture")

    commands = _commands(clean_installer.settings)
    assert any("session-end.js" in c for c in commands)
    assert any("auto-capture-hook.ps1" in c for c in commands)
    assert not any("session-start.js" in c for c in commands)


def test_fallback_config_uses_the_default_address(installer):
    http = installer.generate_basic_config()["memoryService"]["http"]
    assert http["endpoint"] == "http://127.0.0.1:8000"
