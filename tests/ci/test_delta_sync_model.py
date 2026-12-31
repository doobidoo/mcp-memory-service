"""Failure modes of the delta-sync model check, without Java or downloads."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "specs" / "delta-sync" / "check_delta_sync.py"
_spec = importlib.util.spec_from_file_location("check_delta_sync", SCRIPT)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

INITIAL = r"""State 1:
/\ seen = {}
/\ status = "ABSENT"
/\ deletedAt = 0

"""
DELETE = r"""State 2:
/\ seen = {1}
/\ status = "DEAD"
/\ deletedAt = 101
"""


def test_rejects_incomplete_or_duplicate_dump(tmp_path):
    dump = tmp_path / "snapshot.dump"
    dump.write_text(INITIAL)
    with pytest.raises(ValueError, match="Incomplete TLC dump"):
        checker._read_dump(dump)
    dump.write_text(INITIAL + DELETE + DELETE)
    with pytest.raises(ValueError, match="duplicate state"):
        checker._read_dump(dump)


def test_compares_deleted_at_with_real_resolver(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "EVENTS", {1: checker.EVENTS[1]})
    dump = tmp_path / "snapshot.dump"
    dump.write_text(INITIAL + DELETE)
    checker._compare(dump)
    dump.write_text(INITIAL + DELETE.replace("101", "202"))
    with pytest.raises(AssertionError, match="101.*202"):
        checker._compare(dump)


@pytest.mark.parametrize(
    ("code", "output"),
    [
        (0, "Model checking completed"),
        (1, "Invariant CorrectStatus is violated."),
        (12, "Invariant OrderIndependent is violated."),
    ],
)
def test_control_requires_the_specific_failure(tmp_path, monkeypatch, code, output):
    def run(args, **kwargs):
        return subprocess.CompletedProcess(args, code, stdout=output)

    monkeypatch.setattr(checker.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Unexpected TLC result for StaleDelete"):
        checker._run_tlc(tmp_path, "StaleDelete")


def test_ci_readme_and_checker_name_the_same_release():
    """The pinned digest belongs to one release; all three places must load that one."""
    root = SCRIPT.parents[2]
    download = r"tlaplus/releases/download/(v[\d.]+)/tla2tools\.jar"
    found = {
        *re.findall(download, (root / ".github/workflows/ci.yml").read_text("utf-8")),
        *re.findall(download, (SCRIPT.parent / "README.md").read_text("utf-8")),
        *re.findall(r"tla2tools\.jar \((v[\d.]+)\)", SCRIPT.read_text("utf-8")),
    }
    assert found == {"v1.7.4"}


def test_bad_checksum_stops_before_java(tmp_path, monkeypatch):
    jar = tmp_path / "tla2tools.jar"
    jar.write_bytes(b"invalid")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(jar)])
    monkeypatch.setattr(checker, "_run_tlc", lambda *_: pytest.fail("Java invoked"))
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        checker.main()
