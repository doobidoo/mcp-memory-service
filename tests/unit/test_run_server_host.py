"""Both copies of run_server.py bind the address from MCP_HTTP_HOST."""

import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script", ["run_server.py", "scripts/server/run_server.py"])
@pytest.mark.parametrize("https", [False, True])
@pytest.mark.parametrize("value, expected", [
    (None, "0.0.0.0"),
    ("", "0.0.0.0"),
    ("127.0.0.1", "127.0.0.1"),
])
def test_bind_address(monkeypatch, tmp_path, script, https, value, expected):
    monkeypatch.setattr("sys.path", list(sys.path))
    monkeypatch.delenv("MCP_HTTP_HOST", raising=False)
    if value is not None:
        monkeypatch.setenv("MCP_HTTP_HOST", value)
    monkeypatch.setenv("MCP_HTTPS_ENABLED", str(https).lower())
    for name in ("CERT", "KEY"):
        path = tmp_path / name
        path.touch()
        monkeypatch.setenv(f"MCP_SSL_{name}_FILE", str(path))

    with patch("uvicorn.run") as run:
        runpy.run_path(str(ROOT / script), run_name="__main__")

    assert run.call_args.kwargs["host"] == expected
    assert ("ssl_certfile" in run.call_args.kwargs) is https
