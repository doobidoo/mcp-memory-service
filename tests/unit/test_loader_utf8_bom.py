#!/usr/bin/env python3
"""Document loaders must not treat a UTF-8 byte order mark as text."""

import codecs
from pathlib import Path

import pytest

from mcp_memory_service.ingestion.base import DocumentChunk, DocumentLoader
from mcp_memory_service.ingestion.csv_loader import CSVLoader
from mcp_memory_service.ingestion.json_loader import JSONLoader
from mcp_memory_service.ingestion.text_loader import TextLoader


async def _extract_chunks(
    loader: DocumentLoader, file_path: Path, **kwargs: object
) -> list[DocumentChunk]:
    """Collect the chunks produced by a real document loader."""
    return [chunk async for chunk in loader.extract_chunks(file_path, **kwargs)]


@pytest.mark.asyncio
async def test_json_with_utf8_bom_is_ingested(tmp_path: Path) -> None:
    """A JSON encoding signature is not passed to the JSON parser."""
    document = tmp_path / "person.json"
    document.write_bytes(codecs.BOM_UTF8 + b'{"name": "Ada"}')

    chunks = await _extract_chunks(JSONLoader(), document)

    assert len(chunks) > 0
    assert "name: Ada" in chunks[0].content


@pytest.mark.asyncio
async def test_json_last_resort_read_drops_utf8_bom(tmp_path: Path) -> None:
    """The UTF-8 replacement path also removes the encoding signature."""
    document = tmp_path / "invalid-byte.json"
    # An odd byte count: on Python 3.11 and 3.12 the UTF-16 attempt raises a plain
    # UnicodeError for an even one, and the last resort is never reached.
    document.write_bytes(codecs.BOM_UTF8 + b'{"name":"Ad\xff"}')

    chunks = await _extract_chunks(JSONLoader(), document)

    assert len(chunks) > 0
    assert chunks[0].metadata["encoding"] == "utf-8"
    assert "\ufffd" in chunks[0].content
    assert "\ufeff" not in chunks[0].content


@pytest.mark.asyncio
async def test_csv_plain_first_header_drops_utf8_bom(tmp_path: Path) -> None:
    """The first CSV header does not acquire a U+FEFF prefix."""
    document = tmp_path / "people.csv"
    document.write_bytes(codecs.BOM_UTF8 + b"name,city\nAda,London\n")

    chunks = await _extract_chunks(CSVLoader(), document)

    assert len(chunks) > 0
    assert chunks[0].metadata["headers"] == ["name", "city"]
    assert "name: Ada" in chunks[0].content
    assert "city: London" in chunks[0].content
    assert "\ufeff" not in chunks[0].content


@pytest.mark.asyncio
async def test_csv_quoted_first_header_keeps_columns(tmp_path: Path) -> None:
    """A quoted first header still starts with a quote after BOM removal."""
    document = tmp_path / "quoted-header.csv"
    document.write_bytes(
        codecs.BOM_UTF8 + b'"last, first",city\n"Lovelace, Ada",London\n'
    )

    chunks = await _extract_chunks(CSVLoader(), document)

    assert len(chunks) > 0
    assert chunks[0].metadata["headers"] == ["last, first", "city"]
    assert "last, first: Lovelace, Ada" in chunks[0].content
    assert "city: London" in chunks[0].content
    assert "\ufeff" not in chunks[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", [None, "utf-8"])
async def test_markdown_with_utf8_bom_keeps_first_header(
    tmp_path: Path, encoding: str | None
) -> None:
    """A BOM does not hide the first Markdown header."""
    document = tmp_path / "title.md"
    document.write_bytes(codecs.BOM_UTF8 + b"# Title\n\nA short note.")

    chunks = await _extract_chunks(TextLoader(), document, encoding=encoding)

    assert len(chunks) > 0
    assert chunks[0].metadata["header_count"] == 1
    assert chunks[0].content.startswith("# Title")


@pytest.mark.asyncio
async def test_only_leading_utf8_bom_is_removed(tmp_path: Path) -> None:
    """A U+FEFF inside the document is ordinary content and stays."""
    document = tmp_path / "middle.md"
    document.write_bytes(codecs.BOM_UTF8 + "# Title\n\nleft\ufeffright".encode())

    chunks = await _extract_chunks(TextLoader(), document, encoding="utf-8")

    assert len(chunks) > 0
    assert chunks[0].content.startswith("# Title")
    assert "left\ufeffright" in "".join(chunk.content for chunk in chunks)
