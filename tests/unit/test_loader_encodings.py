"""Encoding detection of the document loaders (#2338, #2369)."""

import pytest

from mcp_memory_service.ingestion.csv_loader import CSVLoader
from mcp_memory_service.ingestion.json_loader import JSONLoader
from mcp_memory_service.ingestion.text_loader import TextLoader


@pytest.mark.asyncio
@pytest.mark.parametrize("trailing_newlines", [1, 2])
@pytest.mark.parametrize("rows", [5, 700])
async def test_cp1252_csv_keeps_characters_wherever_they_appear(
    tmp_path, rows, trailing_newlines
):
    """The whole file decides the encoding, not its first block (#2338).

    Two trailing newline counts cover odd and even file sizes: Python 3.11 and
    3.12 fail differently on them when UTF-16 is tried.
    """
    lines = ["name,city,fee"] + [f"user{i},Paris,1" for i in range(rows)]
    lines.append("Zoë,Málaga,5 €")
    path = tmp_path / "people.csv"
    path.write_bytes(("\n".join(lines) + "\n" * trailing_newlines).encode("cp1252"))

    loader = CSVLoader(chunk_size=100000, chunk_overlap=0)
    text = "".join([chunk.content async for chunk in loader.extract_chunks(path)])

    assert "\ufffd" not in text
    assert "Zoë" in text and "Málaga" in text and "5 €" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
async def test_unicode_csv_encodings_are_still_detected(tmp_path, encoding):
    """Trying cp1252 must not take files that are valid Unicode (#2338)."""
    path = tmp_path / "people.csv"
    path.write_bytes("name,city\nZoë,Málaga\n".encode(encoding))

    loader = CSVLoader(chunk_size=100000, chunk_overlap=0)
    chunks = [chunk async for chunk in loader.extract_chunks(path)]

    assert chunks[0].metadata["encoding"] == encoding
    assert "Zoë" in chunks[0].content and "Málaga" in chunks[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", ["", " "])
async def test_latin1_json_is_read_after_the_utf16_attempt(tmp_path, padding):
    """A failed UTF-16 attempt must not end the encoding fallback (#2338)."""
    path = tmp_path / "people.json"
    path.write_bytes(('{"city": "Málaga"}' + padding).encode("latin-1"))

    loader = JSONLoader(chunk_size=1000, chunk_overlap=0)
    chunks = [chunk async for chunk in loader.extract_chunks(path)]

    assert "Málaga" in "".join(chunk.content for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".md", ".markdown"])
@pytest.mark.parametrize("encoding", ["cp1252", "utf-16", "utf-8"])
async def test_markdown_encoding_is_detected(tmp_path, suffix, encoding):
    """Markdown that is not UTF-8 keeps its characters (#2369)."""
    content = "# Café\n\nJürgen's résumé: naïve façade, déjà vu, crème brûlée."
    path = tmp_path / f"notes{suffix}"
    path.write_bytes(content.encode(encoding))

    chunks = [chunk async for chunk in TextLoader().extract_chunks(path)]

    assert [chunk.content for chunk in chunks] == [content]


@pytest.mark.asyncio
@pytest.mark.parametrize("before", ["Written by José for", "# Café\n\nJürgen's résumé"])
async def test_damaged_utf8_markdown_loses_only_the_damaged_byte(tmp_path, before):
    """One stray byte must not send UTF-8 Markdown to detection (#2369)."""
    path = tmp_path / "notes.md"
    path.write_bytes(f"{before} ".encode() + b"\x92 end")

    chunks = [chunk async for chunk in TextLoader().extract_chunks(path)]

    assert [chunk.content for chunk in chunks] == [f"{before} \ufffd end"]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".txt", ".rst"])
@pytest.mark.parametrize(
    "sentence",
    [
        "La reunión con el equipo de diseño será el miércoles.",
        "Grüße aus Köln. Die Prüfung läuft über das Büro.",
        "Встреча во вторник в десять часов.",
    ],
)
async def test_damaged_utf8_text_loses_only_the_damaged_byte(
    tmp_path, suffix, sentence
):
    """One stray byte must not garble every accented character of the file."""
    path = tmp_path / f"notes{suffix}"
    path.write_bytes(f"{sentence} ".encode() + b"\x92" + f" {sentence}".encode())

    chunks = [chunk async for chunk in TextLoader().extract_chunks(path)]

    assert [chunk.content for chunk in chunks] == [f"{sentence} \ufffd {sentence}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "encoding, content",
    [
        ("iso2022_jp", "会議は火曜日です。資料を準備してください。"),
        ("hz", "会议定于星期二上午十点举行，请准备好材料。"),
        ("utf-16-le", "Plain English notes about the project."),
        ("cp1252", "Le café est fermé à Noël, désolé."),
    ],
)
async def test_other_text_encodings_are_still_detected(tmp_path, encoding, content):
    """The UTF-8 check must not take files that are valid UTF-8 by accident."""
    path = tmp_path / "notes.txt"
    path.write_bytes(content.encode(encoding))

    chunks = [chunk async for chunk in TextLoader().extract_chunks(path)]

    assert [chunk.content for chunk in chunks] == [content]


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
async def test_byte_order_mark_decides_before_the_utf8_check(tmp_path, encoding):
    """UTF-16 text can hold valid UTF-8 pairs, so its mark comes first (#2369)."""
    content = "# 胃癌\n\n胃癌 is stomach cancer."
    path = tmp_path / "notes.md"
    path.write_bytes(f"\ufeff{content}".encode(encoding))

    chunks = [chunk async for chunk in TextLoader().extract_chunks(path)]

    assert [chunk.content for chunk in chunks] == [content]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".md", ".txt"])
@pytest.mark.parametrize("encoding", [None, "utf-8"])
async def test_text_newlines_are_normalised(tmp_path, suffix, encoding):
    """Reading the bytes once keeps newline handling as it was (#2369)."""
    path = tmp_path / f"notes{suffix}"
    path.write_bytes(b"one\r\ntwo\rthree\n")

    content, _ = await TextLoader()._read_file_content(path, encoding)

    assert content == "one\ntwo\nthree\n"
