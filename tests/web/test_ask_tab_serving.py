"""The Ask tab's model: fetched on request, checked, and served to one worker only."""

import hashlib
import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from mcp_memory_service import ask_model
from mcp_memory_service.cli.main import cli
from mcp_memory_service.web import app as app_module

FILES = {
    "web-llm.js": b"export const engine = 1;",
    "model.wasm": b"\0asm-model",
    "model/resolve/main/params_shard_0.bin": b"weights",
}


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A three-file model whose "URLs" are local files; BASE_DIR is a temp folder."""
    origin = tmp_path / "origin"
    entries = []
    for index, (path, data) in enumerate(FILES.items()):
        file = origin / str(index)
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(data)
        entries.append({
            "path": path, "url": file.as_uri(), "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    monkeypatch.setattr(ask_model, "MANIFEST", {"name": "Tiny 1B", "files": entries})
    monkeypatch.setattr(ask_model, "MODEL_DIR", tmp_path / "base" / "ask-model")
    return origin


def _client():
    return TestClient(app_module.create_app())


def test_manifest_pins_every_file():
    manifest = json.loads(
        Path(ask_model.__file__).with_name("ask_model.json").read_text(encoding="utf-8")
    )

    for entry in manifest["files"]:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry["path"]
        # A commit id or an exact package version, never a moving branch.
        assert re.search(r"/[0-9a-f]{40}/|@\d+\.\d+\.\d+/", entry["url"]), entry["url"]
        assert entry["url"].startswith("https://")
        assert ".." not in entry["path"] and not entry["path"].startswith("/")
    assert {"web-llm.js", "model.wasm"} <= {e["path"] for e in manifest["files"]}


def test_install_fetches_all_files_and_a_second_run_fetches_none(source):
    assert not ask_model.is_installed()

    ask_model.install()

    assert ask_model.is_installed()
    for path, data in FILES.items():
        assert (ask_model.MODEL_DIR / path).read_bytes() == data
    for file in source.iterdir():
        file.unlink()  # a second run must not need the network
    ask_model.install()


def test_a_file_with_the_wrong_checksum_is_not_installed(source):
    (source / "0").write_bytes(b"export const engine = 2;")

    with pytest.raises(ValueError, match="web-llm.js"):
        ask_model.install()

    assert not (ask_model.MODEL_DIR / "web-llm.js").exists()
    assert list(ask_model.MODEL_DIR.rglob("*.part")) == []
    assert not ask_model.is_installed()


def test_an_interrupted_download_continues_with_the_missing_files(source):
    ask_model.install()
    (ask_model.MODEL_DIR / "model.wasm").write_bytes(b"half")
    assert not ask_model.is_installed()

    ask_model.install()

    assert (ask_model.MODEL_DIR / "model.wasm").read_bytes() == FILES["model.wasm"]


def test_changed_code_of_the_same_size_switches_the_tab_off(source):
    ask_model.install()
    (ask_model.MODEL_DIR / "web-llm.js").write_bytes(b"export const engine = 9;")

    assert not ask_model.is_installed()


def test_command_reports_a_failed_download_without_a_traceback(source):
    (source / "1").unlink()

    result = CliRunner().invoke(cli, ["ask-install"])

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_command_installs_and_says_what_to_do_next(source):
    result = CliRunner().invoke(cli, ["ask-install"])

    assert result.exit_code == 0, result.output
    assert "memory restart" in result.output
    assert ask_model.is_installed()


def test_without_the_model_nothing_announces_or_serves_it(source):
    client = _client()

    assert "data-ask-model" not in client.get("/").text
    assert client.get("/ask-model/web-llm.js").status_code == 404


@pytest.mark.parametrize("root_path", ["", "/memory"])
def test_installed_model_is_announced_and_served(source, monkeypatch, root_path):
    ask_model.install()
    monkeypatch.setattr(app_module, "HTTP_ROOT_PATH", root_path)
    client = _client()

    page = client.get(f"{root_path}/")
    assert '<body data-ask-model="Tiny 1B" data-ask-size="0.0">' in page.text
    assert page.headers["content-security-policy"] == app_module._DASHBOARD_CSP
    script = client.get(f"{root_path}/ask-model/web-llm.js")
    assert script.content == FILES["web-llm.js"]
    assert "javascript" in script.headers["content-type"]


def test_model_route_does_not_leave_its_folder(source):
    ask_model.install()
    (ask_model.MODEL_DIR.parent / "sqlite_vec.db").write_bytes(b"memories")
    client = _client()

    for path in ("../sqlite_vec.db", "%2e%2e/sqlite_vec.db", "..%2fsqlite_vec.db"):
        assert client.get(f"/ask-model/{path}").status_code == 404


def test_only_the_worker_may_run_webassembly():
    client = _client()

    worker = client.get("/static/ask-worker.js").headers["content-security-policy"]
    assert worker == (
        "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'"
    )
    for path in ("/", "/static/index.html"):
        assert "wasm" not in client.get(path).headers["content-security-policy"]
