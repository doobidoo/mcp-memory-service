"""Exercise the complexity budget against real Git blobs, including partial staging."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts/pr/lib/check_complexity.py"


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.org")
    return tmp_path


def function(score, name="work"):
    return f"def {name}(x):\n    return " + " or ".join(["x"] * score) + "\n"


def stage(repo, source, path="with space.py"):
    (repo / path).write_text(source)
    git(repo, "add", path)


def check(repo, *args):
    return subprocess.run(
        [sys.executable, CHECK, *args],
        cwd=repo, text=True, capture_output=True, check=False,
    )


def test_gate_blocks_new_function_without_model(repo):
    stage(repo, function(9))
    result = subprocess.run(
        ["bash", ROOT / "scripts/pr/quality_gate.sh", "--staged"],
        cwd=repo,
        env=os.environ | {
            "MCP_QUALITY_LLM": "local",
            "MCP_QUALITY_LLM_URL": "http://127.0.0.1:1/v1",
        },
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "work has complexity 9 (limit 8)" in result.stdout


@pytest.mark.parametrize(
    "before,after,code", [(8, 9, 1), (10, 11, 1), (10, 9, 0), (10, 10, 0), (7, 8, 0)]
)
def test_budget(repo, before, after, code):
    stage(repo, function(15, "untouched") + function(before))
    git(repo, "commit", "-qm", "base")
    stage(repo, function(15, "untouched") + function(after).replace("x", "y"))
    result = check(repo, "--staged")
    assert result.returncode == code, result.stderr + result.stdout
    assert "untouched" not in result.stdout


def test_staged_and_committed_versions_ignore_worktree(repo):
    stage(repo, function(8))
    git(repo, "commit", "-qm", "base")
    stage(repo, function(9))
    (repo / "with space.py").write_text(function(1))
    assert check(repo, "--staged").returncode == 1
    git(repo, "commit", "-qm", "increase")
    stage(repo, function(1))
    assert check(repo, "--base", "HEAD^").returncode == 1


def test_qualified_names_and_nested_async_functions(repo):
    old = "class A:\n    " + function(12).replace("\n    ", "\n        ")
    stage(repo, old)
    git(repo, "commit", "-qm", "base")
    other = "class B:\n    " + function(9).replace("\n    ", "\n        ")
    nested = "def outer():\n    async " + function(9).replace("\n    ", "\n        ")
    stage(repo, old + other + nested)
    result = check(repo, "--staged")
    assert result.returncode == 1
    assert "B.work" in result.stdout and "outer.work" in result.stdout
    assert "A.work" not in result.stdout


def test_rename_preserves_baseline(repo):
    stage(repo, function(10))
    git(repo, "commit", "-qm", "base")
    git(repo, "mv", "with space.py", "renamed.py")
    assert check(repo, "--staged").returncode == 0


def test_hook_enforces_budget_before_model_selection(repo):
    # Isolate optional tools and run the repository hook in its own checkout.
    hook = repo / "scripts/hooks/pre-commit"
    hook.parent.mkdir(parents=True)
    shutil.copy(ROOT / "scripts/hooks/pre-commit", hook)
    helper = repo / CHECK.relative_to(ROOT)
    helper.parent.mkdir(parents=True)
    shutil.copy(CHECK, helper)
    tools = repo / "bin"
    tools.mkdir()
    for tool in ("dirname", "git"):
        (tools / tool).symlink_to(shutil.which(tool))
    stage(repo, function(9))
    result = subprocess.run(
        [shutil.which("bash"), hook],
        cwd=repo,
        env=os.environ | {"PATH": str(tools), "VIRTUAL_ENV": sys.prefix},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    assert "work has complexity 9 (limit 8)" in result.stdout


def test_invalid_python_does_not_silently_pass(repo):
    stage(repo, "def broken(:")
    result = check(repo, "--staged")
    assert result.returncode == 1
    assert "Cannot check complexity" in result.stderr
