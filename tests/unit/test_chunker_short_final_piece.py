"""The character chunker must not drop a short final piece (#2319)."""

from pathlib import Path

import pytest

from mcp_memory_service.ingestion.chunker import ChunkingStrategy, TextChunker
from mcp_memory_service.ingestion.csv_loader import CSVLoader
from mcp_memory_service.ingestion.json_loader import JSONLoader


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loader_class, filename, content",
    [
        (CSVLoader, "people.csv", "name,city\nAlice,Paris\nBob,Oslo\nCarol,Rome\n"),
        (
            JSONLoader,
            "people.json",
            (
                '[{"name": "Alice", "city": "Paris"}, {"name": "Bob", "city": "Oslo"},'
                ' {"name": "Carol", "city": "Rome"}]'
            ),
        ),
    ],
)
async def test_loader_keeps_every_value_without_overlap(
    tmp_path: Path,
    loader_class: type[CSVLoader] | type[JSONLoader],
    filename: str,
    content: str,
) -> None:
    path = tmp_path / filename
    path.write_text(content)

    # Each chunk_size in this range cuts the file in a different place.
    for chunk_size in range(40, 140):
        loader = loader_class(chunk_size=chunk_size, chunk_overlap=0)
        chunks = [chunk.content async for chunk in loader.extract_chunks(path)]

        assert "Rome" in " ".join(chunks), f"chunk_size={chunk_size}"


@pytest.mark.parametrize("overlap", [0, 3])
def test_short_tail_is_kept(overlap: int) -> None:
    strategy = ChunkingStrategy(chunk_size=20, min_chunk_size=10, chunk_overlap=overlap)
    text = "a" * 20 + " tail"

    chunks = TextChunker(strategy)._chunk_by_characters(text)

    assert chunks[-1].endswith("tail")


@pytest.mark.parametrize("overlap", [0, 19])
def test_short_tail_after_blank_run_is_kept(overlap: int) -> None:
    strategy = ChunkingStrategy(chunk_size=20, min_chunk_size=10, chunk_overlap=overlap)
    text = "a" * 20 + " " * 200 + "tail"

    chunks = TextChunker(strategy)._chunk_by_characters(text)

    assert chunks[-1].endswith("tail")
