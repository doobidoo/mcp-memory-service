"""Good and bad examples for scripts/ci/check_added_python.py.

Every rule has to accept its good examples and report its bad ones. Checks 5, 6
and 6.5 of the pre-PR gate had no such examples and got both sides wrong.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "ci"))
import check_added_python as added  # noqa: E402

GOOD = [
    ("imports", "import os\n"),
    ("imports", "try:\n    import tomllib\nexcept ImportError:\n    pass\n"),
    ("imports", "def f():\n    import os  # inline import\n    return os\n"),
    # Deferred "from" imports are normal here (cycles, optional backends).
    ("imports", "def f():\n    from os import sep\n    return sep\n"),
    ("imports", 'TEXT = """\n    import os\n"""\n'),
    ("debug", "app.register(blueprint(1))\n"),
    ("debug", "\ufeffx = 1\n"),  # byte order mark
    ("debug", 'def f():\n    """Use print(x) to see it."""\n'),
    ("debug", "print(1)  # debug\n"),
    ("logging", 'logger.info(f"a {_sanitize_log_value(x)}")\n'),
    ("logging", 'logger.info(f"a {compat._sanitize_log_value(x)[:9]!r}")\n'),
    ("logging", 'logger.info(_sanitize_log_value(f"a {x}"))\n'),
    ("logging", 'logger.info("a %d", x)\n'),
    ("logging", 'logger.info(f"done")\n'),
    ("logging", 'console.info(f"a {x}")\n'),
]

BAD = [
    ("imports", "def f():\n    import os\n    return os\n"),
    ("imports", "class A:\n    async def f(self):\n        import os\n"),
    ("imports", "def f():\n    if f:\n            import os\n"),
    ("debug", "breakpoint()\n"),
    ("debug", "import pdb\n"),
    ("debug", "from pdb import set_trace\n"),
    ("debug", 'print("x"); y = "print"\n'),
    ("debug", "pprint.pprint(x)\n"),
    ("debug", "console.print(x)\n"),
    ("logging", 'logger.info(f"a {x}")\n'),
    ("logging", "logger.info(f'a {x}')\n"),
    ("logging", 'self._logger.error(\n    "a "\n    f"{x}"\n)\n'),
    ("logging", 'logger.info(f"{_sanitize_log_value(x)} {y}")\n'),
    ("logging", 'logger.info("a " + f"{x}")\n'),
]


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=repo, check=True, capture_output=True)


def _write(repo, path, text):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Repository whose origin/main holds src/old.py with one finding per rule."""
    _git(tmp_path, "init", "-q")
    _write(tmp_path, "src/old.py",
           'def f(x):\n    import os\n    print(x)\n    logger.info(\n'
           '        f"a {x}",\n    )\n')
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("rule, source", GOOD)
def test_accepts_good_example(repo, rule, source):
    _write(repo, "src/new.py", source)
    _git(repo, "add", "-A")
    assert added.main([rule]) == 0


@pytest.mark.parametrize("rule, source", BAD)
def test_reports_bad_example(repo, capsys, rule, source):
    _write(repo, "src/new.py", source)
    _git(repo, "add", "-A")
    assert added.main([rule]) == 1
    assert "BAD src/new.py:" in capsys.readouterr().out


@pytest.mark.parametrize("rule", ["imports", "debug", "logging"])
def test_old_findings_do_not_block_a_touched_file(repo, rule):
    old = (repo / "src/old.py").read_text()
    _write(repo, "src/old.py", old + "\n\ndef g():\n    return 1\n")
    _git(repo, "add", "-A")
    assert added.main([rule]) == 0


def test_changing_one_line_of_a_call_reports_the_call(repo, capsys):
    old = (repo / "src/old.py").read_text()
    _write(repo, "src/old.py", old.replace("a {x}", "b {x}"))
    _git(repo, "add", "-A")
    assert added.main(["logging"]) == 1
    assert "BAD src/old.py:4:" in capsys.readouterr().out


def test_reads_the_index_and_lines_committed_on_the_branch(repo):
    _write(repo, "src/new.py", "breakpoint()\n")
    _git(repo, "add", "-A")
    _write(repo, "src/new.py", "x = 1\n")  # not staged
    assert added.main(["debug"]) == 1
    _git(repo, "commit", "-qm", "debugger")
    assert added.main(["debug"]) == 1


def test_print_counts_only_in_the_library(repo):
    _write(repo, "scripts/tool.py", "print(1)\n")
    _write(repo, "claude-hooks/hook.py", "breakpoint()\n")
    _git(repo, "add", "-A")
    assert added.main(["debug"]) == 0


def test_file_that_does_not_parse_is_reported(repo, capsys):
    _write(repo, "src/new.py", "def f(:\n")
    _git(repo, "add", "-A")
    assert added.main(["debug"]) == 1
    assert "BAD src/new.py:1: does not parse" in capsys.readouterr().out


def test_without_origin_main_checks_the_staged_lines(repo):
    _git(repo, "update-ref", "-d", "refs/remotes/origin/main")
    old = (repo / "src/old.py").read_text()
    _write(repo, "src/old.py", old + "x = 1\n")
    _git(repo, "add", "-A")
    assert added.main(["logging"]) == 0
    _write(repo, "src/old.py", old + 'logger.info(f"a {x}")\n')
    _git(repo, "add", "-A")
    assert added.main(["logging"]) == 1
