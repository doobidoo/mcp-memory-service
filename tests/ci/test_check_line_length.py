"""Regression tests for scripts/ci/check_line_length.py."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts" / "ci" / "check_line_length.py"
_spec = importlib.util.spec_from_file_location("check_line_length", SCRIPT)
length = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(length)

LONG = "x = '" + "a" * 90 + "'"


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=repo, check=True, capture_output=True)


def _repo(tmp_path, monkeypatch, text):
    """Repository whose origin/main holds a.py with the given text."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text(text, encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.chdir(tmp_path)


def test_reports_added_lines_but_not_existing_ones(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, f"{LONG}\n")
    (tmp_path / "a.py").write_text(f"{LONG}\ny = 1\n{LONG}  # new\n")
    _git(tmp_path, "add", "-A")
    assert length.long_lines(length.staged_diff()) == ["a.py:3: 103 characters"]
    assert length.main() == 1


def test_reports_lines_already_committed_on_the_branch(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, "y = 1\n")
    (tmp_path / "b.py").write_text(f"{LONG}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "long line")
    # origin/main has moved on: its own lines are not this branch's.
    _git(tmp_path, "checkout", "-qb", "other", "origin/main")
    (tmp_path / "a.py").write_text("y = 2\n")
    _git(tmp_path, "commit", "-qam", "main moves on")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(tmp_path, "checkout", "-q", "-")
    assert length.long_lines(length.staged_diff()) == ["b.py:1: 96 characters"]
    assert "y = 2" not in length.staged_diff()


def test_ignores_moved_and_marked_lines_and_other_files(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, f"{LONG}\ny = 1\n")
    (tmp_path / "a.py").write_text(f"y = 1\nif y:\n    {LONG}\n")
    (tmp_path / "b.py").write_text(f"{LONG}  # noqa: E501\n")
    (tmp_path / "c.md").write_text(f"{LONG}\n")
    _git(tmp_path, "add", "-A")
    assert length.long_lines(length.staged_diff()) == []
    assert length.main() == 0


def test_counts_characters_and_allows_the_limit(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, "y = 1\n")
    (tmp_path / "ü.py").write_text(
        "#" + "ü" * 87 + "\n#" + "ü" * 88 + "\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    assert length.long_lines(length.staged_diff()) == ["ü.py:2: 89 characters"]


def test_copy_of_a_long_line_counts_as_new(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, f"{LONG}\ny = 1\n")
    (tmp_path / "a.py").write_text(f"y = 1\n{LONG}\n{LONG}")
    _git(tmp_path, "add", "-A")
    assert length.long_lines(length.staged_diff()) == ["a.py:3: 96 characters"]


def test_ignores_git_settings_and_the_current_directory(tmp_path, monkeypatch):
    lines = [str(n) for n in range(10)]
    _repo(tmp_path, monkeypatch, "\n".join(lines) + "\n")
    lines[0], lines[-1] = "x", "y"
    (tmp_path / "a.py").write_text("\n".join(lines) + "\n")
    (tmp_path / "b.py").write_text(f"{LONG}\n")
    (tmp_path / "sub").mkdir()
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "config", "diff.interHunkContext", "10")
    _git(tmp_path, "config", "diff.mnemonicPrefix", "true")
    monkeypatch.chdir(tmp_path / "sub")
    assert length.long_lines(length.staged_diff()) == ["b.py:1: 96 characters"]


def test_without_origin_main_reports_that_it_could_not_check(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, "y = 1\n")
    _git(tmp_path, "update-ref", "-d", "refs/remotes/origin/main")
    assert length.main() == 2


def test_added_line_that_looks_like_a_header_is_content():
    diff = f"+++ b/a.py\n@@ -0,0 +1,2 @@\n+++ {LONG}\n+{LONG}\n"
    assert length.long_lines(diff) == [
        "a.py:1: 99 characters", "a.py:2: 96 characters"]
