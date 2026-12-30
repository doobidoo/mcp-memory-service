"""The overlap carried into a chunk must not become a chunk of its own."""

from itertools import pairwise

import pytest

from mcp_memory_service.utils.content_splitter import split_content

INTRO = " ".join(f"intro{i}" for i in range(60))
BODY = " ".join(f"body{i}" for i in range(300))


def _repeated(chunks: list[str]) -> list[str]:
    """Chunks whose whole text is already in the chunk before them."""
    return [chunk for previous, chunk in pairwise(chunks) if chunk in previous]


@pytest.mark.parametrize(
    "separator",
    ["\n\n", "\n", "\n\n\n", "\n \n", ".  "],
    ids=["paragraph", "line", "extra-blank-line", "blank-line-with-space", "sentence"],
)
def test_overlap_is_not_stored_as_its_own_chunk(separator: str) -> None:
    """A long block after a boundary used to be preceded by an overlap-only chunk."""
    chunks = split_content(INTRO + separator + BODY, max_length=800, overlap=50)

    assert _repeated(chunks) == []
    assert all(len(chunk) <= 800 for chunk in chunks)


def test_overlap_still_leads_the_next_chunk_and_no_word_is_lost() -> None:
    """The next chunk keeps its context, and every word survives the split."""
    chunks = split_content(f"{INTRO}\n\n{BODY}", max_length=800, overlap=50)

    assert chunks[0] == INTRO
    assert chunks[1].startswith("intro")
    assert "body0" in chunks[1]
    assert set(" ".join(chunks).split()) == set(f"{INTRO} {BODY}".split())


def test_boundary_after_the_overlap_is_still_used() -> None:
    """Only boundaries inside the overlap are skipped, later ones still win."""
    second = " ".join(f"second{i}" for i in range(50))

    chunks = split_content(f"{INTRO}\n\n{second}\n\n{BODY}", max_length=800, overlap=50)

    assert chunks[1].endswith("second49")


def test_trailing_whitespace_does_not_repeat_the_overlap() -> None:
    """Whitespace past the limit leaves only overlap, which is already stored."""
    assert split_content(INTRO + "\n" * 400, max_length=800, overlap=50) == [INTRO]


def test_whitespace_longer_than_the_limit_does_not_repeat_the_overlap() -> None:
    """New text beyond the window must not leave a chunk of overlap alone."""
    text = "a" * 100 + ". " + " " * 900 + BODY
    chunks = split_content(text, max_length=800, overlap=50)

    assert chunks[0] == "a" * 100 + "."
    assert chunks[1].startswith("body0 ")
