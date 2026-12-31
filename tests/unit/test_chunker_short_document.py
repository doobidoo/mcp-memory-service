"""A document shorter than min_chunk_size must still produce one chunk.

The loaders feed the whole file text to TextChunker. Dropping a short file
means ingestion reports success while storing nothing, so the text is lost.
"""

from pathlib import Path

import pytest

from mcp_memory_service.ingestion.chunker import ChunkingStrategy, TextChunker
from mcp_memory_service.ingestion.text_loader import TextLoader

SHORT_TEXT = "Deploy runbook: restart the worker, then check the queue depth."


def test_short_text_is_returned_as_one_chunk() -> None:
    chunker = TextChunker(ChunkingStrategy())

    chunks = chunker.chunk_text(SHORT_TEXT)

    assert [text for text, _ in chunks] == [SHORT_TEXT]
    assert chunks[0][1]["total_chunks"] == 1


def test_whitespace_only_text_still_produces_no_chunks() -> None:
    chunker = TextChunker(ChunkingStrategy())

    assert chunker.chunk_text("   \n\t  ") == []


@pytest.mark.asyncio
async def test_short_text_file_is_not_silently_dropped(tmp_path: Path) -> None:
    note = tmp_path / "runbook.txt"
    note.write_text(SHORT_TEXT, encoding="utf-8")

    chunks = [chunk async for chunk in TextLoader().extract_chunks(note)]

    assert [chunk.content for chunk in chunks] == [SHORT_TEXT]


@pytest.mark.asyncio
async def test_short_markdown_with_a_header_is_not_silently_dropped(
    tmp_path: Path,
) -> None:
    note = tmp_path / "runbook.md"
    note.write_text("# Runbook\n\nRestart the worker.", encoding="utf-8")

    chunks = [chunk async for chunk in TextLoader().extract_chunks(note)]

    assert [chunk.content for chunk in chunks] == ["# Runbook\n\nRestart the worker."]


SHORT_SECTIONS = ("# A\n\n\n" * 18).rstrip()


def test_document_whose_sections_are_all_too_short_still_produces_a_chunk() -> None:
    chunker = TextChunker(ChunkingStrategy())

    assert len(SHORT_SECTIONS) > ChunkingStrategy().min_chunk_size
    chunks = chunker.chunk_by_sections(SHORT_SECTIONS)

    assert [text for text, _ in chunks] == [SHORT_SECTIONS]


def test_paragraph_split_that_drops_every_piece_keeps_the_whole_text() -> None:
    chunker = TextChunker(ChunkingStrategy())

    chunks = chunker.chunk_text(SHORT_SECTIONS)

    assert [text for text, _ in chunks] == [SHORT_SECTIONS]
    assert chunks[0][1]["total_chunks"] == 1


@pytest.mark.asyncio
async def test_markdown_whose_sections_are_all_too_short_is_not_dropped(
    tmp_path: Path,
) -> None:
    note = tmp_path / "headings.md"
    note.write_text(SHORT_SECTIONS, encoding="utf-8")

    chunks = [chunk async for chunk in TextLoader().extract_chunks(note)]

    assert [chunk.content for chunk in chunks] == [SHORT_SECTIONS]


# Rebuilding dropped pieces must still respect chunk_size: a document that is
# longer than one chunk cannot come back as a single chunk that exceeds it.

TIGHT_STRATEGY = ChunkingStrategy(chunk_size=100, min_chunk_size=60, chunk_overlap=0)


def test_dropped_paragraphs_come_back_as_bounded_chunks() -> None:
    chunker = TextChunker(TIGHT_STRATEGY)
    paragraphs = ["A" * 55, "B" * 55, "C" * 55]
    document = "\n\n".join(paragraphs)

    assert len(document) > TIGHT_STRATEGY.chunk_size
    chunks = chunker.chunk_text(document)

    assert [text for text, _ in chunks] == paragraphs
    assert all(len(text) <= TIGHT_STRATEGY.chunk_size for text, _ in chunks)
    assert chunks[0][1]["total_chunks"] == 3


def test_dropped_pieces_are_packed_up_to_the_chunk_size() -> None:
    chunker = TextChunker(TIGHT_STRATEGY)
    paragraphs = [f"{index:02d}" + "x" * 53 for index in range(12)]
    document = "\n\n".join(paragraphs)

    chunks = [text for text, _ in chunker.chunk_text(document)]

    assert len(chunks) == len(paragraphs)
    assert all(len(text) <= TIGHT_STRATEGY.chunk_size for text in chunks)
    assert all(text.strip() for text in chunks)
    assert "\n\n".join(chunks) == document


def test_short_document_that_fits_in_one_chunk_is_not_split() -> None:
    chunker = TextChunker(TIGHT_STRATEGY)
    document = "\n\n".join(["A" * 30, "B" * 30])

    assert len(document) <= TIGHT_STRATEGY.chunk_size
    assert [text for text, _ in chunker.chunk_text(document)] == [document]


# A document below min_chunk_size is accepted whole, but that must not turn it
# into one chunk larger than chunk_size when the caller asked for smaller ones.
# TextLoader leaves min_chunk_size at its default, so this is the ordinary case
# for a caller that only lowers chunk_size.
SMALL_CHUNK_STRATEGY = ChunkingStrategy(
    chunk_size=50, min_chunk_size=100, chunk_overlap=0
)


def test_short_document_below_min_chunk_size_respects_a_smaller_chunk_size() -> None:
    chunker = TextChunker(SMALL_CHUNK_STRATEGY)
    document = "\n\n".join(["A" * 40, "B" * 40])

    assert len(document) < SMALL_CHUNK_STRATEGY.min_chunk_size
    chunks = [text for text, _ in chunker.chunk_text(document)]

    assert chunks == ["A" * 40, "B" * 40]
    assert all(len(text) <= SMALL_CHUNK_STRATEGY.chunk_size for text in chunks)
