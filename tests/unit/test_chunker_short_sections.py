"""Section-aware chunking must not drop a short section next to a long one (#2249).

chunk_by_sections kept a section only at min_chunk_size or more, so a short
section was lost as soon as any other section was long enough to be kept.
A `#` line inside a fenced code block also started a section, which cut the
fence open and dropped its short pieces the same way.
"""

from pathlib import Path

import pytest

from mcp_memory_service.ingestion.chunker import ChunkingStrategy, TextChunker
from mcp_memory_service.ingestion.text_loader import TextLoader

RUNBOOK = """# Runbook

This service stores the nightly exports for the billing team. It runs on one host and is restarted every Sunday night.

## Port

The admin port is 8443.

## Restore

1. Stop the service.
2. Copy the backup over the live file.
3. Start the service.
"""

FENCED = """# Setup

This guide installs the exporter on a fresh host and checks that the nightly job can reach the database.

```bash
# install the package
pip install exporter
# check the connection
exporter check --db billing
```
"""

LONG_A = "Alpha " * 25
LONG_B = "Bravo " * 25


def non_blank_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


@pytest.mark.asyncio
async def test_short_sections_next_to_a_long_one_are_not_dropped(
    tmp_path: Path,
) -> None:
    note = tmp_path / "runbook.md"
    note.write_text(RUNBOOK, encoding="utf-8")

    chunks = [chunk.content async for chunk in TextLoader().extract_chunks(note)]

    stored = "\n".join(chunks)
    assert [line for line in non_blank_lines(RUNBOOK) if line not in stored] == []


def test_a_comment_inside_a_code_fence_does_not_start_a_section() -> None:
    chunker = TextChunker(ChunkingStrategy())

    chunks = [text for text, _ in chunker.chunk_by_sections(FENCED)]

    assert chunks == [FENCED.strip()]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_a_section_after_a_closed_fence_still_starts_a_chunk(fence: str) -> None:
    chunker = TextChunker(ChunkingStrategy())
    code = "\n".join(
        [
            f"{fence}bash",
            "# install the package from the internal index",
            "pip install exporter --index-url https://packages.example.internal/simple",
            "# check the connection",
            "exporter check --db billing --timeout 30",
            fence,
        ]
    )
    setup = f"# Setup\n\n{LONG_A.strip()}\n\n{code}"
    after = f"## Next\n\n{LONG_B.strip()}"

    chunks = [text for text, _ in chunker.chunk_by_sections(f"{setup}\n\n{after}\n")]

    assert chunks == [setup, after]


def test_headers_between_and_after_several_fences_still_start_sections() -> None:
    chunker = TextChunker(ChunkingStrategy())
    first = f"# First\n\n{LONG_A.strip()}\n\n```\na\n```\n\n```\nb\n```"
    middle = f"## Middle\n\n{LONG_B.strip()}\n\n~~~\n# not a heading\n~~~"
    after = f"## After\n\n{LONG_A.strip()}"

    chunks = [
        text
        for text, _ in chunker.chunk_by_sections(f"{first}\n\n{middle}\n\n{after}\n")
    ]

    assert chunks == [first, middle, after]


def test_an_unclosed_fence_runs_to_the_end_of_the_document() -> None:
    chunker = TextChunker(ChunkingStrategy())
    document = f"# Intro\n\n{LONG_A}\n\n```\n# not a heading\n{LONG_B}"

    chunks = [text for text, _ in chunker.chunk_by_sections(document)]

    assert chunks == [document.strip()]


def test_a_line_with_inline_backticks_does_not_open_a_fence() -> None:
    chunker = TextChunker(ChunkingStrategy())
    first = f"# One\n\n{LONG_A.strip()}\n\n```inline code``` is how I quote this"
    second = f"## Two\n\n{LONG_B.strip()}"
    third = f"## Three\n\n{LONG_A.strip()}"

    chunks = [
        text
        for text, _ in chunker.chunk_by_sections(f"{first}\n\n{second}\n\n{third}\n")
    ]

    assert chunks == [first, second, third]


def test_a_tilde_fence_with_a_backtick_in_its_info_string_still_opens() -> None:
    chunker = TextChunker(ChunkingStrategy())
    setup = f"# Setup\n\n{LONG_A.strip()}\n\n~~~ uses `npm`\n# not a heading\n~~~"
    after = f"## Next\n\n{LONG_B.strip()}"

    chunks = [text for text, _ in chunker.chunk_by_sections(f"{setup}\n\n{after}\n")]

    assert chunks == [setup, after]


def test_short_sections_join_the_next_section_and_a_short_tail_joins_the_last() -> None:
    chunker = TextChunker(ChunkingStrategy())
    head = "## Port\n\nThe admin port is 8443."
    first = f"# Alpha\n\n{LONG_A.strip()}"
    second = f"# Bravo\n\n{LONG_B.strip()}"
    tail = "## Note\n\nShort tail."
    document = "\n\n".join([head, first, second, tail])

    chunks = chunker.chunk_by_sections(document)

    assert [text for text, _ in chunks] == [
        f"{head}\n\n{first}",
        f"{second}\n\n{tail}",
    ]
    assert [meta["section_index"] for _, meta in chunks] == [1, 3]
    assert chunks[0][1]["section_start"] == 0
    assert chunks[1][1]["section_end"] == len(document)


def test_sections_that_are_all_long_enough_are_chunked_as_before() -> None:
    chunker = TextChunker(ChunkingStrategy())
    first = f"# Alpha\n\n{LONG_A.strip()}"
    second = f"# Bravo\n\n{LONG_B.strip()}"
    document = f"{first}\n\n{second}\n"

    chunks = chunker.chunk_by_sections(document)

    assert [text for text, _ in chunks] == [first, second]
    assert [meta["section_index"] for _, meta in chunks] == [1, 2]
    assert [(meta["section_start"], meta["section_end"]) for _, meta in chunks] == [
        (0, len(first) + 2),
        (len(first) + 2, len(document)),
    ]
