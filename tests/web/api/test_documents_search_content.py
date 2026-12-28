"""The upload id in GET /api/documents/search-content/{upload_id} is caller text."""

import logging

import pytest

from mcp_memory_service.web.api import documents

FORGED = "CRITICAL:root:forged line"


class _Storage:
    def __init__(self, error=None):
        self._error = error

    async def search_by_tags(self, tags):
        if self._error:
            raise self._error
        return []


async def _search(monkeypatch, storage, upload_id):
    monkeypatch.setattr(documents, "upload_sessions", {})
    monkeypatch.setattr(documents, "get_storage", lambda: storage)
    return await documents.search_document_content(
        upload_id=upload_id, limit=1000, user=None
    )


@pytest.mark.asyncio
async def test_unknown_upload_id_is_not_an_error(monkeypatch, caplog):
    """The dashboard shows its "no chunks" dialog for this answer."""
    with caplog.at_level(logging.DEBUG):
        response = await _search(monkeypatch, _Storage(), f"nope\n{FORGED}")

    assert response["status"] == "partial"
    assert response["total_found"] == 0
    assert response["memories"] == []
    assert response["error"] == "No memories found for this upload"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert FORGED not in caplog.text.splitlines()


@pytest.mark.asyncio
async def test_storage_error_cannot_forge_a_log_line(monkeypatch, caplog):
    storage = _Storage(RuntimeError(f"bad tag nope\n{FORGED}"))
    with caplog.at_level(logging.DEBUG):
        response = await _search(monkeypatch, storage, "nope")

    assert response["status"] == "partial"
    assert response["error"] == "An error occurred while searching document content"
    assert "RuntimeError: bad tag nope" in caplog.text
    assert FORGED not in caplog.text.splitlines()
