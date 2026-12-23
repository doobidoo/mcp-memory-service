"""Regression tests for document chunk setting resolution (issue #2276)."""

import io
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
)
from unittest.mock import AsyncMock, MagicMock

import pytest
from click.testing import CliRunner
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient

from mcp_memory_service.cli.main import cli
from mcp_memory_service.config import documents as document_config
from mcp_memory_service.config.documents import resolve_document_chunk_settings
from mcp_memory_service.server.handlers.documents import (
    handle_ingest_directory,
    handle_ingest_document,
)
from mcp_memory_service.utils.directory_ingestion import FileIngestionProcessor
from mcp_memory_service.web.api import documents as web_documents


def _document_text() -> str:
    paragraph = "alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 4
    return "\n\n".join([paragraph] * 12)


@pytest.fixture(autouse=True)
def configured_chunk_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 1000)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 200)


def test_resolver_defaults_and_independent_environment_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_document_chunk_settings() == (1000, 200)

    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 350)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 40)
    assert resolve_document_chunk_settings() == (350, 40)
    assert resolve_document_chunk_settings(chunk_size=500) == (500, 40)
    assert resolve_document_chunk_settings(chunk_overlap=0) == (350, 0)
    assert resolve_document_chunk_settings(500, 0) == (500, 0)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (99, None),
        (10001, None),
        (None, -1),
        (None, 1001),
        (True, None),
        (200.0, None),
        ("200", None),
        (None, False),
    ],
)
def test_resolver_rejects_explicit_values_outside_bounds(
    chunk_size: Optional[object], chunk_overlap: Optional[object]
) -> None:
    with pytest.raises(ValueError):
        resolve_document_chunk_settings(chunk_size, chunk_overlap)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "env_size", "env_overlap"),
    [
        (200, 200, 1000, 200),
        (200, 201, 1000, 200),
        (200, None, 1000, 200),
        (None, 350, 350, 40),
        (None, None, 200, 200),
    ],
)
def test_resolver_rejects_overlap_not_smaller_than_size(
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: Optional[int],
    chunk_overlap: Optional[int],
    env_size: int,
    env_overlap: int,
) -> None:
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", env_size)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", env_overlap)
    with pytest.raises(ValueError, match="chunk_overlap.*chunk_size"):
        resolve_document_chunk_settings(chunk_size, chunk_overlap)


class _RecordingStorage:
    def __init__(self) -> None:
        self.memories: List[Any] = []

    async def store(self, memory: Any, **kwargs: Any) -> Tuple[bool, None]:
        self.memories.append(memory)
        return True, None

    async def close(self) -> None:
        return None


@pytest.fixture
def cli_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> Tuple[_RecordingStorage, AsyncMock]:
    storage = _RecordingStorage()
    get_storage = AsyncMock(return_value=storage)
    monkeypatch.setattr("mcp_memory_service.cli.utils.get_storage", get_storage)
    return storage, get_storage


def test_cli_ingest_document_honors_explicit_chunk_settings(
    tmp_path: Path, cli_storage: Tuple[_RecordingStorage, AsyncMock]
) -> None:
    storage, _ = cli_storage
    document = tmp_path / "doc.txt"
    document.write_text(_document_text(), encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        [
            "ingest-document",
            str(document),
            "--chunk-size",
            "200",
            "--chunk-overlap",
            "0",
            "--verbose",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Chunk size: 200, Overlap: 0" in result.output
    assert len(storage.memories) >= 10
    assert max(len(memory.content) for memory in storage.memories) <= 231


def test_cli_ingest_document_uses_environment_and_mixed_values(
    tmp_path: Path,
    cli_storage: Tuple[_RecordingStorage, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, _ = cli_storage
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 200)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 0)
    document = tmp_path / "doc.txt"
    document.write_text(_document_text(), encoding="utf-8")

    env_result = CliRunner().invoke(cli, ["ingest-document", str(document)])
    assert env_result.exit_code == 0, env_result.output
    env_count = len(storage.memories)
    assert env_count >= 10

    storage.memories.clear()
    mixed_result = CliRunner().invoke(
        cli,
        ["ingest-document", str(document), "--chunk-size", "1000"],
    )
    assert mixed_result.exit_code == 0, mixed_result.output
    assert 0 < len(storage.memories) < env_count


def test_cli_ingest_directory_accepts_overlap_and_mixed_fallback(
    tmp_path: Path,
    cli_storage: Tuple[_RecordingStorage, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, _ = cli_storage
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 0)
    (tmp_path / "doc.txt").write_text(_document_text(), encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        ["ingest-directory", str(tmp_path), "--chunk-size", "200"],
    )

    assert result.exit_code == 0, result.output
    assert len(storage.memories) >= 10
    assert max(len(memory.content) for memory in storage.memories) <= 231


@pytest.mark.parametrize(
    "options",
    [
        ["--chunk-size", "99"],
        ["--chunk-size", "10001"],
        ["--chunk-overlap", "-1"],
        ["--chunk-overlap", "1001"],
        ["--chunk-size", "200", "--chunk-overlap", "200"],
    ],
)
def test_cli_rejects_invalid_explicit_chunk_settings(
    tmp_path: Path,
    cli_storage: Tuple[_RecordingStorage, AsyncMock],
    options: List[str],
) -> None:
    _, get_storage = cli_storage
    document = tmp_path / "doc.txt"
    document.write_text(_document_text(), encoding="utf-8")

    result = CliRunner().invoke(cli, ["ingest-document", str(document), *options])

    assert result.exit_code != 0
    get_storage.assert_not_awaited()


@pytest.fixture
def isolated_upload_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Dict[str, Any]]:
    sessions: Dict[str, Any] = {}
    monkeypatch.setattr(web_documents, "upload_sessions", sessions)
    yield sessions
    sessions.clear()


@pytest.mark.asyncio
async def test_web_uploads_resolve_omitted_and_mixed_values(
    monkeypatch: pytest.MonkeyPatch,
    isolated_upload_sessions: Dict[str, Any],
) -> None:
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 350)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 40)
    background = MagicMock()

    await web_documents.upload_document(
        background_tasks=background,
        file=UploadFile(filename="doc.txt", file=io.BytesIO(b"hello")),
        tags="",
        chunk_size=None,
        chunk_overlap=0,
        memory_type="document",
        user=None,
    )
    single_args = background.add_task.call_args.args
    assert single_args[5:7] == (350, 0)
    Path(single_args[2]).unlink(missing_ok=True)

    background.reset_mock()
    await web_documents.batch_upload_documents(
        background_tasks=background,
        files=[UploadFile(filename="doc.txt", file=io.BytesIO(b"hello"))],
        tags="",
        chunk_size=500,
        chunk_overlap=None,
        memory_type="document",
        user=None,
    )
    batch_args = background.add_task.call_args.args
    assert batch_args[4:6] == (500, 40)
    for _, temp_path, _ in batch_args[2]:
        Path(temp_path).unlink(missing_ok=True)
    assert len(isolated_upload_sessions) == 2


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(99, None), (10001, None), (None, -1), (None, 1001), (200, 200)],
)
@pytest.mark.asyncio
async def test_web_upload_rejects_invalid_explicit_values(
    chunk_size: Optional[int],
    chunk_overlap: Optional[int],
    isolated_upload_sessions: Dict[str, Any],
) -> None:
    background = MagicMock()
    with pytest.raises(HTTPException) as exc_info:
        await web_documents.upload_document(
            background_tasks=background,
            file=UploadFile(filename="doc.txt", file=io.BytesIO(b"hello")),
            tags="",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            memory_type="document",
            user=None,
        )
    assert exc_info.value.status_code == 422
    background.add_task.assert_not_called()
    assert isolated_upload_sessions == {}


@pytest.mark.asyncio
async def test_web_processing_uses_constructor_chunk_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_upload_sessions: Dict[str, Any],
) -> None:
    storage = _RecordingStorage()
    monkeypatch.setattr(
        web_documents,
        "ensure_storage_initialized",
        AsyncMock(return_value=storage),
    )
    document = tmp_path / "doc.txt"
    document.write_text(_document_text(), encoding="utf-8")
    web_documents.upload_sessions["single"] = web_documents.UploadStatus(
        upload_id="single",
        status="queued",
        filename="doc.txt",
        created_at=web_documents.datetime.now(),
    )

    await web_documents.process_single_file_upload(
        "single", str(document), "doc.txt", [], 200, 0, "document"
    )

    assert len(storage.memories) >= 10
    assert max(len(memory.content) for memory in storage.memories) <= 231

    storage.memories.clear()
    batch_document = tmp_path / "batch.txt"
    batch_document.write_text(_document_text(), encoding="utf-8")
    web_documents.upload_sessions["batch"] = web_documents.UploadStatus(
        upload_id="batch",
        status="queued",
        filename="Batch (1 files)",
        created_at=web_documents.datetime.now(),
    )
    await web_documents.process_batch_upload(
        "batch",
        [("batch.txt", str(batch_document), batch_document.stat().st_size)],
        [],
        200,
        0,
        "document",
    )
    assert len(storage.memories) >= 10
    assert max(len(memory.content) for memory in storage.memories) <= 231
    assert set(isolated_upload_sessions) == {"single", "batch"}


_Calls = List[Tuple[Any, ...]]
_UploadClient = Tuple[TestClient, _Calls, _Calls]


@pytest.fixture
def web_upload_client(
    monkeypatch: pytest.MonkeyPatch,
    isolated_upload_sessions: Dict[str, Any],
) -> _UploadClient:
    single_calls: _Calls = []
    batch_calls: _Calls = []

    async def record_single(*args: Any) -> None:
        single_calls.append(args)
        Path(args[1]).unlink(missing_ok=True)

    async def record_batch(*args: Any) -> None:
        batch_calls.append(args)
        for _, temp_path, _ in args[1]:
            Path(temp_path).unlink(missing_ok=True)

    monkeypatch.setattr(web_documents, "process_single_file_upload", record_single)
    monkeypatch.setattr(web_documents, "process_batch_upload", record_batch)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 350)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 40)

    app = FastAPI()
    app.include_router(web_documents.router)
    app.dependency_overrides[web_documents.require_write_access] = lambda: None
    return TestClient(app), single_calls, batch_calls


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({}, (350, 40)),
        ({"chunk_size": ""}, (350, 40)),
        ({"chunk_size": "500"}, (500, 40)),
        ({"chunk_overlap": "0"}, (350, 0)),
        ({"chunk_size": "500", "chunk_overlap": "0"}, (500, 0)),
    ],
)
def test_web_upload_multipart_form_parsing(
    data: Dict[str, str],
    expected: Tuple[int, int],
    web_upload_client: _UploadClient,
) -> None:
    client, single_calls, _ = web_upload_client
    response = client.post(
        "/upload",
        data=data,
        files={"file": ("doc.txt", io.BytesIO(b"hello"), "text/plain")},
    )

    assert response.status_code == 200, response.text
    assert len(single_calls) == 1
    assert single_calls[0][4:6] == expected


@pytest.mark.parametrize(
    "data",
    [
        {"chunk_size": "99"},
        {"chunk_overlap": "1001"},
        {"chunk_size": "200", "chunk_overlap": "200"},
        {"chunk_size": "abc"},
    ],
)
def test_web_upload_multipart_rejects_invalid_values(
    data: Dict[str, str],
    web_upload_client: _UploadClient,
) -> None:
    client, single_calls, _ = web_upload_client
    response = client.post(
        "/upload",
        data=data,
        files={"file": ("doc.txt", io.BytesIO(b"hello"), "text/plain")},
    )

    assert response.status_code == 422, response.text
    assert single_calls == []


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({}, (350, 40)),
        ({"chunk_size": "500"}, (500, 40)),
        ({"chunk_overlap": "0"}, (350, 0)),
        ({"chunk_size": "500", "chunk_overlap": "0"}, (500, 0)),
    ],
)
def test_web_batch_upload_multipart_form_parsing(
    data: Dict[str, str],
    expected: Tuple[int, int],
    web_upload_client: _UploadClient,
) -> None:
    client, _, batch_calls = web_upload_client
    response = client.post(
        "/batch-upload",
        data=data,
        files=[("files", ("doc.txt", io.BytesIO(b"hello"), "text/plain"))],
    )

    assert response.status_code == 200, response.text
    assert len(batch_calls) == 1
    assert batch_calls[0][3:5] == expected


@pytest.mark.parametrize(
    "data",
    [
        {"chunk_size": "99"},
        {"chunk_size": "200", "chunk_overlap": "200"},
        {"chunk_overlap": "abc"},
    ],
)
def test_web_batch_upload_multipart_rejects_invalid_values(
    data: Dict[str, str],
    web_upload_client: _UploadClient,
) -> None:
    client, _, batch_calls = web_upload_client
    response = client.post(
        "/batch-upload",
        data=data,
        files=[("files", ("doc.txt", io.BytesIO(b"hello"), "text/plain"))],
    )

    assert response.status_code == 422, response.text
    assert batch_calls == []


@pytest.mark.asyncio
async def test_mcp_document_omitted_and_mixed_values_use_shared_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 200)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 0)
    storage = _RecordingStorage()
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=storage)
    document = tmp_path / "doc.txt"
    document.write_text(_document_text(), encoding="utf-8")

    result = await handle_ingest_document(server, {"file_path": str(document)})
    assert "Error" not in result[0].text
    assert len(storage.memories) >= 10
    assert max(len(memory.content) for memory in storage.memories) <= 231

    storage.memories.clear()
    result = await handle_ingest_document(
        server, {"file_path": str(document), "chunk_size": 1000}
    )
    assert "Error" not in result[0].text
    assert 0 < len(storage.memories) < 10


@pytest.mark.asyncio
async def test_mcp_directory_omitted_and_mixed_values_use_shared_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_SIZE", 350)
    monkeypatch.setattr(document_config, "DOCUMENT_CHUNK_OVERLAP", 40)
    (tmp_path / "doc.txt").write_text("sample", encoding="utf-8")
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=AsyncMock())
    captured = []
    original_init = FileIngestionProcessor.__init__

    def capture_init(self: Any, *args: Any, **kwargs: Any) -> None:
        captured.append(kwargs)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(FileIngestionProcessor, "__init__", capture_init)
    monkeypatch.setattr(
        FileIngestionProcessor, "process_file", AsyncMock(return_value=None)
    )

    await handle_ingest_directory(server, {"directory_path": str(tmp_path)})
    await handle_ingest_directory(
        server, {"directory_path": str(tmp_path), "chunk_overlap": 0}
    )

    assert (captured[0]["chunk_size"], captured[0]["chunk_overlap"]) == (350, 40)
    assert (captured[1]["chunk_size"], captured[1]["chunk_overlap"]) == (350, 0)


@pytest.mark.parametrize(
    ("handler", "arguments"),
    [
        (handle_ingest_document, {"file_path": "doc.txt", "chunk_size": 99}),
        (handle_ingest_document, {"file_path": "doc.txt", "chunk_overlap": 1001}),
        (
            handle_ingest_directory,
            {"directory_path": ".", "chunk_size": 200, "chunk_overlap": 200},
        ),
    ],
)
@pytest.mark.asyncio
async def test_mcp_handlers_reject_invalid_explicit_values(
    handler: Callable[[Any, Dict[str, Any]], Awaitable[Any]],
    arguments: Dict[str, Any],
) -> None:
    server = MagicMock()
    server._ensure_storage_initialized = AsyncMock(return_value=AsyncMock())

    result = await handler(server, arguments)

    assert "Error" in result[0].text
    server._ensure_storage_initialized.assert_not_awaited()
