"""Exercise mcp_memory_service.cli.ingestion through the public Click command."""

import asyncio
from pathlib import Path

import pytest
from click.testing import CliRunner

from mcp_memory_service.cli.main import cli
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


@pytest.mark.parametrize(
    ("options", "expected_files"),
    [
        (["--extensions", "pdf,md"], ["manual.pdf", "notes.md"]),
        (["-e", ".pdf", "-e", "md"], ["manual.pdf", "notes.md"]),
        (["-e", "pdf, .md,", "-e", ".pdf"], ["manual.pdf", "notes.md"]),
        ([], ["manual.pdf", "notes.md", "other.txt"]),
        (["-e", ""], []),
        (["-e", ", ,"], []),
    ],
)
def test_ingest_directory_extensions(
    tmp_path: Path, options: list[str], expected_files: list[str]
) -> None:
    files = [tmp_path / name for name in ("manual.pdf", "notes.md", "other.txt")]
    for path in files:
        path.touch()

    result = CliRunner().invoke(
        cli, ["ingest-directory", str(tmp_path), "--dry-run", *options]
    )

    assert result.exit_code == (0 if expected_files else 1), result.output
    for path in files:
        assert result.output.count(str(path)) == expected_files.count(path.name)


@pytest.mark.parametrize(
    ("options", "expected_files"),
    [
        ([], ["a.md", "GUIDE.MD", "notes.TXT"]),
        (["-e", "md"], ["a.md", "GUIDE.MD"]),
        (["-e", ".MD"], ["a.md", "GUIDE.MD"]),
        (["-e", "md,MD"], ["a.md", "GUIDE.MD"]),
    ],
)
def test_ingest_directory_ignores_extension_case(
    tmp_path: Path, options: list[str], expected_files: list[str]
) -> None:
    subdir = tmp_path / "sub"
    subdir.mkdir()
    files = [tmp_path / "a.md", subdir / "GUIDE.MD", tmp_path / "notes.TXT"]
    for path in files:
        path.touch()

    result = CliRunner().invoke(
        cli, ["ingest-directory", str(tmp_path), "--dry-run", *options]
    )

    assert result.exit_code == 0, result.output
    for path in files:
        assert result.output.count(str(path)) == expected_files.count(path.name)


async def _read_sqlite_memories(db_path: Path, query_tag: str):
    storage = SqliteVecMemoryStorage(str(db_path))
    await storage.initialize()
    try:
        memories = await storage.get_all_memories()
        by_tag = await storage.search_by_tag([query_tag])
        raw_tags = storage.conn.execute("SELECT tags FROM memories").fetchall()
        return memories, by_tag, [row[0] for row in raw_tags]
    finally:
        await storage.close()


@pytest.mark.parametrize(
    ("options", "expected_tags", "query_tag"),
    [
        (
            ["--tags", "documentation, manual"],
            ["documentation", "manual"],
            "manual",
        ),
        (
            ["--tags", "documentation,manual", "-t", "documentation"],
            ["documentation", "manual"],
            "manual",
        ),
        (
            ["--tags", " , "],
            ["untagged"],
            "untagged",
        ),
    ],
)
def test_ingest_document_parses_comma_separated_tags(
    tmp_path: Path,
    temp_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected_tags: list[str],
    query_tag: str,
) -> None:
    db_path = Path(temp_db_path) / "ingest_doc_tags.db"
    monkeypatch.setattr("mcp_memory_service.config.SQLITE_VEC_PATH", str(db_path))
    doc = tmp_path / "manual.md"
    doc.write_text("Installation guide for the memory CLI.\n", encoding="utf-8")

    result = CliRunner().invoke(
        cli, ["ingest-document", str(doc), *options]
    )

    assert result.exit_code == 0, result.output
    memories, by_tag, raw_tags = asyncio.run(
        _read_sqlite_memories(db_path, query_tag)
    )
    assert len(memories) == 1
    assert len(by_tag) == 1
    assert sorted(memories[0].tags) == expected_tags
    assert sorted(raw_tags[0].split(",")) == expected_tags


@pytest.mark.parametrize(
    ("options", "expected_extra_tags", "query_tag"),
    [
        (
            ["--tags", "docs, manual"],
            ["docs", "manual"],
            "manual",
        ),
        (
            ["--tags", "docs,manual", "-t", "docs"],
            ["docs", "manual"],
            "manual",
        ),
        (
            ["--tags", " , "],
            [],
            "file_type:md",
        ),
    ],
)
def test_ingest_directory_parses_comma_separated_tags(
    tmp_path: Path,
    temp_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected_extra_tags: list[str],
    query_tag: str,
) -> None:
    db_path = Path(temp_db_path) / "ingest_dir_tags.db"
    monkeypatch.setattr("mcp_memory_service.config.SQLITE_VEC_PATH", str(db_path))
    docs_dir = tmp_path / "guides"
    docs_dir.mkdir()
    (docs_dir / "manual.md").write_text(
        "Batch ingestion guide for the memory CLI.\n", encoding="utf-8"
    )

    result = CliRunner().invoke(
        cli, ["ingest-directory", str(docs_dir), *options]
    )

    assert result.exit_code == 0, result.output
    memories, by_tag, raw_tags = asyncio.run(
        _read_sqlite_memories(db_path, query_tag)
    )
    assert len(memories) == 1
    assert len(by_tag) == 1
    expected_tags = sorted(
        [*expected_extra_tags, "source_dir:guides", "file_type:md"]
    )
    assert sorted(memories[0].tags) == expected_tags
    assert sorted(raw_tags[0].split(",")) == expected_tags
