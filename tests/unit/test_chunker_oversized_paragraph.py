"""A single paragraph longer than chunk_size must not be stored whole.

_chunk_by_paragraphs only split between paragraphs, so one long paragraph
(a log with no blank lines, a Markdown table, a long list) became one chunk
of the full paragraph length whatever chunk_size was configured. The
recovery path already guarantees chunks of at most chunk_size; an oversized
paragraph now goes through the same bounded splitting, on line boundaries
where the paragraph has lines.
"""

from pathlib import Path

import pytest

from mcp_memory_service.ingestion.chunker import ChunkingStrategy, TextChunker
from mcp_memory_service.ingestion.text_loader import TextLoader

SHORT = "IMPORTANT short note about the API key rotation."
TAIL = "TAIL fact: deploy on fridays."


def chunks_of(text: str, chunk_size: int, overlap: int = 0, min_size: int = 100):
    chunker = TextChunker(
        ChunkingStrategy(
            chunk_size=chunk_size, chunk_overlap=overlap, min_chunk_size=min_size
        )
    )
    return [chunk for chunk, _ in chunker.chunk_text(text)]


@pytest.mark.parametrize(("chunk_size", "overlap"), [(1000, 200), (200, 0)])
def test_long_prose_paragraph_respects_chunk_size(
    chunk_size: int, overlap: int
) -> None:
    paragraph = " ".join(f"word{i}" for i in range(1500))

    chunks = chunks_of(paragraph, chunk_size, overlap)

    assert len(chunks) > 1
    assert all(len(chunk) <= chunk_size for chunk in chunks)
    joined = " ".join(chunks)
    for marker in ("word0", "word750", "word1499"):
        assert marker in joined


def test_log_lines_are_split_on_line_boundaries() -> None:
    lines = [f"2026-12-21 INFO worker line {i} " + "x" * 40 for i in range(300)]

    chunks = chunks_of("\n".join(lines), chunk_size=200)

    assert all(len(chunk) <= 200 for chunk in chunks)
    # No line is cut in half and none is lost or repeated (overlap is 0).
    assert [line for chunk in chunks for line in chunk.splitlines()] == lines


def test_table_rows_are_split_on_line_boundaries() -> None:
    rows = [f"| issue {i} | status open | owner team-{i % 7} |" for i in range(200)]
    table = "\n".join(["| id | state | owner |", "|---|---|---|", *rows])

    chunks = chunks_of(table, chunk_size=200)

    assert all(len(chunk) <= 200 for chunk in chunks)
    assert [line for chunk in chunks for line in chunk.splitlines()] == (
        table.splitlines()
    )


def test_single_line_longer_than_chunk_size_is_windowed() -> None:
    chunks = chunks_of("x" * 5000, chunk_size=200)

    assert all(len(chunk) <= 200 for chunk in chunks)
    assert "".join(chunks) == "x" * 5000


def test_oversized_paragraph_between_short_ones_keeps_them() -> None:
    oversized = "\n".join(f"log line {i} " + "y" * 50 for i in range(100))
    text = "\n\n".join([SHORT, oversized, TAIL])

    chunks = chunks_of(text, chunk_size=200)

    assert all(len(chunk) <= 200 for chunk in chunks)
    assert SHORT in chunks[0]
    assert TAIL in chunks[-1]
    assert "log line 99" in " ".join(chunks)


def test_oversized_paragraph_with_chunk_size_below_min_chunk_size() -> None:
    paragraph = " ".join(f"w{i}" for i in range(200))

    chunks = chunks_of(paragraph, chunk_size=50, min_size=100)

    assert all(len(chunk) <= 50 for chunk in chunks)
    assert "w199" in " ".join(chunks)


@pytest.mark.asyncio
async def test_oversized_paragraph_survives_text_loader(tmp_path: Path) -> None:
    note = tmp_path / "export.log.txt"
    note.write_text(
        "\n".join(f"2026-12-21 INFO line {i} " + "z" * 60 for i in range(300)),
        encoding="utf-8",
    )

    loader = TextLoader(chunk_size=200, chunk_overlap=0)
    chunks = [chunk.content async for chunk in loader.extract_chunks(note)]

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert "line 299" in " ".join(chunks)


def test_extreme_overlap_does_not_amplify_a_single_line() -> None:
    # chunk_size=1001, chunk_overlap=1000 passes upload validation; the
    # window must still advance by at least half a chunk, not one
    # character, or 20k characters become ~19k stored chunks.
    text = "".join(f"{i:05d}" for i in range(4000))

    chunks = chunks_of(text, chunk_size=1001, overlap=1000)

    assert all(len(chunk) <= 1001 for chunk in chunks)
    assert len(chunks) <= 40
    assert chunks[0].startswith("00000")
    assert chunks[-1].endswith("03999")
    assert all(chunk in text for chunk in chunks)


def test_extreme_overlap_at_minimum_chunk_size_does_not_amplify() -> None:
    # Minimum chunk_size=100 with chunk_overlap=99: the half-window cap
    # advances at least 50 characters per window, so 4k characters stay
    # on the order of 2x the chunk count of chunk_overlap=0 (~40),
    # not ~3.9k chunks advancing one character at a time.
    text = "".join(f"{i:05d}" for i in range(800))

    chunks = chunks_of(text, chunk_size=100, overlap=99)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert len(chunks) <= 80
    assert chunks[0].startswith("00000")
    assert chunks[-1].endswith("00799")
    assert all(chunk in text for chunk in chunks)


def test_extreme_overlap_does_not_amplify_long_lines() -> None:
    lines = ["".join(f"{i:05d}" for i in range(n, n + 1000)) for n in (0, 1000)]
    text = "\n".join(lines)

    chunks = chunks_of(text, chunk_size=1001, overlap=1000)

    assert all(len(chunk) <= 1001 for chunk in chunks)
    assert len(chunks) <= 20
    assert chunks[0].startswith("00000")
    assert chunks[-1].endswith("01999")
