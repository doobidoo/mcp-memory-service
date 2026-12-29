"""Bounded document request and temporary file handling."""

import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.testclient import TestClient

from mcp_memory_service.web import body_limit
from mcp_memory_service.web.api import documents


@pytest.mark.parametrize("route", ["upload", "batch-upload"])
def test_upload_limit_includes_multipart_and_streamed_bytes(monkeypatch, route):
    path = f"/api/documents/{route}"
    app = FastAPI()
    app.add_middleware(body_limit.BodySizeLimitMiddleware)
    accepted = []

    @app.post(path)
    async def upload(file: UploadFile = File(...)):
        accepted.append(file.filename)
        return {}

    client = TestClient(app)
    request = client.build_request("POST", path, files={"file": ("test.txt", b"ok")})
    body = request.read()
    headers = {"content-type": request.headers["content-type"]}
    monkeypatch.setattr(body_limit, "HTTP_MAX_BODY_BYTES", 8)
    monkeypatch.setattr(body_limit, "DOCUMENT_UPLOAD_MAX_BODY_BYTES", len(body))
    assert body_limit._limit_for_path(path, "PUT") == 8
    assert body_limit._limit_for_path(path + "/status") == 8
    assert client.post(path, headers=headers, content=body).status_code == 200
    monkeypatch.setattr(body_limit, "DOCUMENT_UPLOAD_MAX_BODY_BYTES", len(body) - 1)
    assert client.post(path, headers=headers, content=body).status_code == 413
    stream = iter([body[:12], body[12:]])
    assert client.post(path, headers=headers, content=stream).status_code == 413
    assert accepted == ["test.txt"]


@pytest.mark.asyncio
async def test_mounted_upload_counts_chunks_before_handing_off(monkeypatch):
    monkeypatch.setattr(body_limit, "HTTP_MAX_BODY_BYTES", 10)
    monkeypatch.setattr(body_limit, "DOCUMENT_UPLOAD_MAX_BODY_BYTES", 5)
    scope = {
        "type": "http",
        "method": "POST",
        "root_path": "/service",
        "path": "/service/api/documents/upload",
        "headers": [],
    }
    chunks = iter([b"abc", b"def"])
    processed, sent = [], []

    async def receive():
        chunk = next(chunks)
        return {"type": "http.request", "body": chunk, "more_body": chunk == b"abc"}

    async def send(message):
        sent.append(message)

    async def consume(scope, receive, send):
        processed.append(await Request(scope, receive).body())

    await body_limit.BodySizeLimitMiddleware(consume)(scope, receive, send)
    assert not processed
    assert [m["status"] for m in sent if "status" in m] == [413]


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_over_budget_upload_discards_partial_files(monkeypatch, tmp_path, batch):
    monkeypatch.setattr(documents.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(documents, "DOCUMENT_UPLOAD_MAX_BODY_BYTES", 5)
    monkeypatch.setattr(documents, "upload_sessions", {})
    background = MagicMock()
    with pytest.raises(HTTPException) as exc:
        if batch:
            files = [
                UploadFile(filename=name, file=io.BytesIO(b"abc"))
                for name in ("one.txt", "two.txt")
            ]
            await documents.batch_upload_documents(background, files, tags="")
        else:
            file = UploadFile(filename="one.txt", file=io.BytesIO(b"abcdef"))
            await documents.upload_document(background, file, tags="")
    assert exc.value.status_code == 413
    assert not list(tmp_path.iterdir())
    assert not documents.upload_sessions
    background.add_task.assert_not_called()


@pytest.mark.asyncio
async def test_upload_uses_bounded_reads_and_reports_size(monkeypatch, tmp_path):
    class SizedRead(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 64 * 1024
            return super().read(min(size, 2))

    monkeypatch.setattr(documents.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(documents, "DOCUMENT_UPLOAD_MAX_BODY_BYTES", 6)
    monkeypatch.setattr(documents, "upload_sessions", {})
    background = MagicMock()
    file = UploadFile(filename="note.txt", file=SizedRead(b"abcdef"))
    result = await documents.upload_document(background, file, tags="")
    assert documents.upload_sessions[result["upload_id"]].file_size == 6
    assert Path(background.add_task.call_args.args[2]).read_bytes() == b"abcdef"
