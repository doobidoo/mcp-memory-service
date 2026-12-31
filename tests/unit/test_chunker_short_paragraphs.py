"""Paragraph chunking must not drop paragraphs below min_chunk_size.

With chunk_overlap below min_chunk_size (0 is a valid setting), the
paragraph chunker discarded a short paragraph whenever the next paragraph
started a new chunk, and also dropped a short last paragraph, so ingestion
reported success without that text.
"""

from pathlib import Path

import pytest

from mcp_memory_service.ingestion.chunker import ChunkingStrategy, TextChunker
from mcp_memory_service.ingestion.text_loader import TextLoader

SHORT = "IMPORTANT short note about the API key rotation."
TAIL = "TAIL fact: deploy on fridays."
LONG_A = ("word " * 195).strip()
LONG_B = ("more " * 195).strip()


def chunker(overlap: int = 0) -> TextChunker:
    return TextChunker(
        ChunkingStrategy(chunk_size=1000, chunk_overlap=overlap, min_chunk_size=100)
    )


def test_short_paragraph_before_a_long_one_is_not_dropped() -> None:
    text = "\n\n".join([SHORT, LONG_A, LONG_B, TAIL])

    chunks = chunker().chunk_text(text)

    assert any(SHORT in chunk for chunk, _ in chunks)
    assert all(len(chunk) <= 1000 for chunk, _ in chunks)


def test_short_last_paragraph_is_kept() -> None:
    text = "\n\n".join([SHORT, LONG_A, LONG_B, TAIL])

    chunks = chunker().chunk_text(text)

    assert TAIL in chunks[-1][0]
    assert all(len(chunk) <= 1000 for chunk, _ in chunks)


def test_default_overlap_output_is_unchanged_for_a_short_paragraph() -> None:
    """Short pieces that already reach a kept chunk on main stay as they were."""
    text = "\n\n".join([SHORT, LONG_A, LONG_B, TAIL])
    default_chunker = TextChunker(
        ChunkingStrategy(chunk_size=1000, min_chunk_size=100)
    )

    chunks = [chunk for chunk, _ in default_chunker.chunk_text(text)]

    assert chunks == [
        SHORT + " " + LONG_A,
        LONG_A[-199:] + " " + LONG_B,
        LONG_B[-199:] + " " + TAIL,
    ]


def test_short_last_paragraph_is_not_duplicated_with_overlap() -> None:
    text = "\n\n".join([LONG_A, LONG_B, TAIL])

    chunks = [chunk for chunk, _ in chunker(overlap=20).chunk_text(text)]
    joined = "\n".join(chunks)
    overlap_text = LONG_A[-20:]

    assert joined.count(TAIL) == 1
    assert chunks[-1].count(overlap_text) <= 1


@pytest.mark.asyncio
async def test_every_paragraph_survives_text_loader_with_zero_overlap(
    tmp_path: Path,
) -> None:
    note = tmp_path / "runbook.txt"
    note.write_text("\n\n".join([SHORT, LONG_A, LONG_B, TAIL]), encoding="utf-8")

    loader = TextLoader(chunk_size=1000, chunk_overlap=0)
    chunks = [chunk async for chunk in loader.extract_chunks(note)]
    joined = "\n".join(chunk.content for chunk in chunks)

    for marker in ("IMPORTANT", "word", "more", "TAIL"):
        assert marker in joined


def test_paragraphs_that_are_all_long_enough_are_chunked_as_before() -> None:
    text = "\n\n".join([LONG_A, LONG_B])

    chunks = [chunk for chunk, _ in chunker().chunk_text(text)]

    assert chunks == [LONG_A, LONG_B]


def test_short_last_paragraph_is_kept_with_default_overlap() -> None:
    first = ("alpha " * 150).strip() + "."
    second = ("bravo " * 150).strip() + ". Done."
    tail = "TAIL: owner is the infra team."
    text = "\n\n".join([first, second, tail])

    chunks = [chunk for chunk, _ in TextChunker(ChunkingStrategy()).chunk_text(text)]

    assert any(tail in chunk for chunk in chunks)


@pytest.mark.parametrize("overlap", [0, 10])
def test_kept_short_pieces_respect_a_chunk_size_below_min_chunk_size(
    overlap: int,
) -> None:
    first = "a" * 59 + "."
    second = "b" * 59 + "."
    small_chunker = TextChunker(
        ChunkingStrategy(chunk_size=50, chunk_overlap=overlap, min_chunk_size=100)
    )

    chunks = [
        chunk for chunk, _ in small_chunker.chunk_text("\n\n".join([first, second]))
    ]
    joined = "".join(chunks)

    assert all(len(chunk) <= 50 for chunk in chunks)
    assert joined.count("a") >= 59 and joined.count("b") >= 59
