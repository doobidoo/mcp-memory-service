"""Run the dashboard document viewer regression tests in pytest CI."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_document_chunk_labels() -> None:
    result = subprocess.run(
        ["node", "--test", "tests/web/test_dashboard_document_chunks.cjs"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
