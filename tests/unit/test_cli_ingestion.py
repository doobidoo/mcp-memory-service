"""Exercise mcp_memory_service.cli.ingestion through the public Click command."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from mcp_memory_service.cli.ingestion import _parse_cli_tags
from mcp_memory_service.cli.main import cli


class _RecordingStorage:
    """Capture stored Memory objects without opening a real backend."""

    def __init__(self) -> None:
        self.memories: list[Any] = []

    async def store(self, memory: Any, **kwargs: Any) -> tuple[bool, None]:
        self.memories.append(memory)
        return True, None

    async def close(self) -> None:
        return None


@pytest.fixture
def cli_storage(monkeypatch: pytest.MonkeyPatch) -> _RecordingStorage:
    storage = _RecordingStorage()
    monkeypatch.setattr(
        "mcp_memory_service.cli.utils.get_storage",
        AsyncMock(return_value=storage),
    )
    return storage


def _write_manual(directory: Path, name: str = "manual.md") -> Path:
    path = directory / name
    path.write_text("Installation guide for the memory CLI.\n", encoding="utf-8")
    return path


def test_parse_cli_tags_splits_strips_dedupes_and_drops_blanks() -> None:
    assert _parse_cli_tags(("documentation, manual",)) == ["documentation", "manual"]
    assert _parse_cli_tags(("documentation,manual", "documentation")) == [
        "documentation",
        "manual",
    ]
    assert _parse_cli_tags((" , ",)) == []
    assert _parse_cli_tags(("docs, manual", "docs", " guide ")) == [
        "docs",
        "manual",
        "guide",
    ]
    assert _parse_cli_tags(()) == []


def _assert_split_tags(tags: list[str], required: set[str]) -> None:
    assert required <= set(tags)
    assert not any("," in tag for tag in tags)
    assert not any(tag != tag.strip() or not tag.strip() for tag in tags)
    for tag in required:
        assert tags.count(tag) == 1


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


def test_ingest_document_splits_comma_separated_tags(
    tmp_path: Path, cli_storage: _RecordingStorage
) -> None:
    """--tags "documentation, manual" must become two tags (#2434)."""
    document = _write_manual(tmp_path)
    result = CliRunner().invoke(
        cli, ["ingest-document", str(document), "--tags", "documentation, manual"]
    )

    assert result.exit_code == 0, result.output
    assert cli_storage.memories
    _assert_split_tags(cli_storage.memories[0].tags, {"documentation", "manual"})


def test_ingest_document_deduplicates_repeated_cli_tags(
    tmp_path: Path, cli_storage: _RecordingStorage
) -> None:
    """Repeated -t/--tags values are split then deduped, preserving first order."""
    document = _write_manual(tmp_path)
    result = CliRunner().invoke(
        cli,
        [
            "ingest-document",
            str(document),
            "--tags",
            "documentation,manual",
            "-t",
            "documentation",
        ],
    )

    assert result.exit_code == 0, result.output
    assert cli_storage.memories
    tags = cli_storage.memories[0].tags
    _assert_split_tags(tags, {"documentation", "manual"})
    assert "documentation,manual" not in tags
    assert "documentation,manual,documentation" not in tags


def test_ingest_document_blank_tags_fall_back_to_untagged(
    tmp_path: Path, cli_storage: _RecordingStorage
) -> None:
    """Whitespace-only --tags must be ignored so Memory falls back to untagged."""
    document = _write_manual(tmp_path)
    result = CliRunner().invoke(
        cli, ["ingest-document", str(document), "--tags", " , "]
    )

    assert result.exit_code == 0, result.output
    assert cli_storage.memories
    assert cli_storage.memories[0].tags == ["untagged"]


def test_ingest_directory_splits_comma_separated_tags(
    tmp_path: Path, cli_storage: _RecordingStorage
) -> None:
    """--tags "docs, manual" must become two tags on directory ingest (#2434)."""
    _write_manual(tmp_path)
    result = CliRunner().invoke(
        cli, ["ingest-directory", str(tmp_path), "--tags", "docs, manual"]
    )

    assert result.exit_code == 0, result.output
    assert cli_storage.memories
    _assert_split_tags(cli_storage.memories[0].tags, {"docs", "manual"})


def test_ingest_directory_deduplicates_repeated_cli_tags(
    tmp_path: Path, cli_storage: _RecordingStorage
) -> None:
    """Directory ingest splits and dedupes repeated --tags/-t values."""
    _write_manual(tmp_path)
    result = CliRunner().invoke(
        cli,
        [
            "ingest-directory",
            str(tmp_path),
            "--tags",
            "documentation,manual",
            "-t",
            "documentation",
        ],
    )

    assert result.exit_code == 0, result.output
    assert cli_storage.memories
    tags = cli_storage.memories[0].tags
    _assert_split_tags(tags, {"documentation", "manual"})
    assert "documentation,manual" not in tags
    assert "documentation,manual,documentation" not in tags


def test_ingest_directory_blank_tags_are_dropped(
    tmp_path: Path, cli_storage: _RecordingStorage
) -> None:
    """Whitespace-only --tags must not be stored on directory ingest."""
    _write_manual(tmp_path)
    result = CliRunner().invoke(
        cli, ["ingest-directory", str(tmp_path), "--tags", " , "]
    )

    assert result.exit_code == 0, result.output
    assert cli_storage.memories
    tags = cli_storage.memories[0].tags
    assert " , " not in tags
    assert not any(tag != tag.strip() or not tag.strip() for tag in tags)
    assert any(tag.startswith("source_dir:") for tag in tags)
    assert any(tag.startswith("file_type:") for tag in tags)
