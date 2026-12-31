"""A Cloudflare backend whose D1 is real SQL on an in-memory SQLite database.

Shared by the Cloudflare tests: ``cloudflare_storage`` is the backend, ``d1``
routes its D1 calls to ``_FakeD1`` and turns Vectorize and R2 writes into
no-ops. Import the fixtures into a conftest or a test module to use them.
"""

import sqlite3
from unittest.mock import AsyncMock, Mock

import pytest

from mcp_memory_service.storage.cloudflare import CloudflareStorage


@pytest.fixture
def cloudflare_storage():
    return CloudflareStorage(
        api_token="test-token",
        account_id="test-account",
        vectorize_index="test-index",
        d1_database_id="test-db",
        r2_bucket="test-bucket",
        embedding_model="@cf/baai/bge-base-en-v1.5",
    )


class _FakeD1:
    """Answer D1 /query calls by running the SQL on an in-memory SQLite database."""

    def __init__(self, storage):
        self.storage = storage
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.statements = []

    async def __call__(self, method, url, **kwargs):
        assert method == "POST" and url == f"{self.storage.d1_url}/query"
        payload = kwargs["json"]
        if "batch" in payload:
            return Mock(json=Mock(return_value=self._batch(payload["batch"])))
        sql = payload["sql"]
        self.statements.append(sql)
        try:
            if sql.count(";") > 1:
                self.db.executescript(sql)
                rows, row_id = [], 0
            else:
                cursor = self.db.execute(sql, payload.get("params", []))
                rows = [dict(row) for row in cursor.fetchall()]
                row_id = cursor.lastrowid
            self.db.commit()
            result = {"success": True, "result": [{"results": rows, "meta": {"last_row_id": row_id}}]}
        except sqlite3.Error as error:
            result = {"success": False, "errors": [str(error)]}
        return Mock(json=Mock(return_value=result))

    def _batch(self, statements):
        # D1 runs a batch as one transaction and reports one result set per statement.
        result_sets = []
        try:
            for statement in statements:
                self.statements.append(statement["sql"])
                cursor = self.db.execute(statement["sql"], statement.get("params", []))
                rows = [dict(row) for row in cursor.fetchall()]
                result_sets.append({"success": True, "results": rows})
            self.db.commit()
        except sqlite3.Error as error:
            self.db.rollback()
            return {"success": False, "errors": [str(error)]}
        return {"success": True, "result": result_sets}

    def row(self, content_hash):
        return self.db.execute(
            "SELECT * FROM memories WHERE content_hash = ?", (content_hash,)
        ).fetchone()


@pytest.fixture
def d1(cloudflare_storage, monkeypatch):
    fake = _FakeD1(cloudflare_storage)
    monkeypatch.setattr(cloudflare_storage, "_retry_request", fake)
    for name in ("_store_vectorize_vector", "_delete_vectorize_vector",
                 "_store_r2_content", "_delete_r2_content"):
        monkeypatch.setattr(cloudflare_storage, name, AsyncMock())
    monkeypatch.setattr(cloudflare_storage, "_generate_embedding", AsyncMock(return_value=[0.1]))
    yield fake
    fake.db.close()
