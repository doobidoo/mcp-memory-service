# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The CLI keeps working when stdout cannot encode its symbols (#2214).

On Windows a pipe or a redirected file gets the ANSI code page, cp1252, so the
first `click.echo` with an emoji raised UnicodeEncodeError and the command
exited 1, after `ontology add` had already written the type. The subprocess
tests set PYTHONIOENCODING=cp1252, which gives the child the same stream on
every platform, so they fail without the fix on Linux CI as well.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_cli_ontology import _make_database, _overlay_rows

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(tmp_path: Path, *args: str, encoding: str) -> subprocess.CompletedProcess:
    """Run the CLI with the given stdio encoding and return its raw bytes."""
    env = dict(os.environ)
    # The same isolation as test_cli_ontology._run: keep config inside tmp_path.
    env["MCP_MEMORY_BASE_DIR"] = str(tmp_path)
    env["MCP_MEMORY_BACKUPS_PATH"] = str(tmp_path / "backups")
    env["MCP_CONSOLIDATION_ARCHIVE_PATH"] = str(tmp_path / "consolidation_archive")
    for name in (
        "MCP_MEMORY_SQLITE_PATH",
        "MCP_MEMORY_SQLITEVEC_PATH",
        "MCP_SYNC_EVENTLOG",
        "MCP_MEMORY_ARCHIVE_PATH",
        "PYTHONUTF8",
    ):
        env.pop(name, None)
    env["PYTHONIOENCODING"] = encoding
    return subprocess.run(
        [sys.executable, "-m", "mcp_memory_service.cli.main", *args],
        capture_output=True,
        check=False,
        env=env,
        cwd=str(REPO_ROOT),
    )


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    path = tmp_path / "sqlite_vec.db"
    _make_database(path)
    return path


class TestCp1252Output:
    def test_ontology_add_succeeds_on_the_first_call(
        self, tmp_path: Path, db: Path
    ) -> None:
        """It used to write the type and then report a failure for it."""
        result = _run(
            tmp_path,
            "ontology",
            "add",
            "lesson",
            "--db-path",
            str(db),
            encoding="cp1252",
        )

        assert result.returncode == 0, result.stderr.decode("cp1252")
        assert b"\\u2705" in result.stdout
        assert b"lesson" in result.stdout
        assert _overlay_rows(db) == [("lesson", None)]

    def test_status_help_prints(self, tmp_path: Path) -> None:
        result = _run(tmp_path, "status", "--help", encoding="cp1252")

        assert result.returncode == 0, result.stderr.decode("cp1252")
        assert b"\\u2192" in result.stdout

    def test_a_utf8_stream_is_left_alone(self, tmp_path: Path, db: Path) -> None:
        result = _run(
            tmp_path,
            "ontology",
            "add",
            "lesson",
            "--db-path",
            str(db),
            encoding="utf-8",
        )

        assert result.returncode == 0, result.stderr.decode("utf-8")
        assert "✅".encode() in result.stdout
        assert b"\\u2705" not in result.stdout


class TestTolerateUnencodableOutput:
    """The helper itself, on streams the subprocess tests cannot produce."""

    def test_keeps_the_encoding_and_escapes_only_what_it_lacks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp1252")
        monkeypatch.setattr(sys, "stdout", stream)

        from mcp_memory_service.cli.main import _tolerate_unencodable_output

        _tolerate_unencodable_output()
        print("café ✅", end="")
        stream.flush()

        assert stream.encoding == "cp1252"
        assert raw.getvalue() == b"caf\xe9 \\u2705"

    def test_leaves_a_utf8_stream_strict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        monkeypatch.setattr(sys, "stdout", stream)

        from mcp_memory_service.cli.main import _tolerate_unencodable_output

        _tolerate_unencodable_output()

        assert stream.errors == "strict"

    def test_a_stream_without_reconfigure_does_not_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """click's test runner and captured output replace the streams."""
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        monkeypatch.setattr(sys, "stderr", None)

        from mcp_memory_service.cli.main import _tolerate_unencodable_output

        _tolerate_unencodable_output()
