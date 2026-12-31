#!/usr/bin/env python3
"""
Unit tests for CSV document loader.
"""

import pytest
import asyncio
import csv
import io
from pathlib import Path

from mcp_memory_service.ingestion.csv_loader import CSVLoader
from mcp_memory_service.ingestion.base import DocumentChunk
from tests.unit.conftest import extract_chunks_from_temp_file


class TestCSVLoader:
    """Test suite for CSVLoader class."""

    def test_initialization(self):
        """Test basic initialization of CSVLoader."""
        loader = CSVLoader(chunk_size=500, chunk_overlap=50)

        assert loader.chunk_size == 500
        assert loader.chunk_overlap == 50
        assert 'csv' in loader.supported_extensions

    def test_can_handle_file(self):
        """Test file format detection."""
        loader = CSVLoader()

        # Create temporary test files
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "test.csv"
            csv_file.touch()

            txt_file = Path(tmpdir) / "test.txt"
            txt_file.touch()

            # Test supported formats
            assert loader.can_handle(csv_file) is True

            # Test unsupported formats
            assert loader.can_handle(txt_file) is False

    @pytest.mark.asyncio
    async def test_extract_chunks_simple_csv(self):
        """Test extraction from simple CSV file."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create test CSV file
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "test.csv"
            csv_content = """name,age,city
John,25,New York
Jane,30,San Francisco"""
            csv_file.write_text(csv_content)

            chunks = []
            async for chunk in loader.extract_chunks(csv_file):
                chunks.append(chunk)

            # Verify chunks were created
            assert len(chunks) > 0

            # Verify chunk structure
            first_chunk = chunks[0]
            assert isinstance(first_chunk, DocumentChunk)
            assert isinstance(first_chunk.content, str)
            assert first_chunk.source_file == csv_file

            # Verify content contains formatted rows
            content = first_chunk.content
            assert "name: John" in content
            assert "age: 25" in content
            assert "city: New York" in content
            assert "name: Jane" in content
            assert "age: 30" in content

    @pytest.mark.asyncio
    async def test_extract_chunks_csv_with_headers(self):
        """Test extraction from CSV with header detection."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create test CSV file with headers
        csv_content = """product,price,category
Widget,19.99,Electronics
Gadget,29.99,Electronics
Book,12.99,Media"""
        chunks = await extract_chunks_from_temp_file(loader, "test.csv", csv_content)

        content = chunks[0].content
        assert "product: Widget" in content
        assert "price: 19.99" in content
        assert "category: Electronics" in content

    @pytest.mark.asyncio
    async def test_only_row_is_kept_as_data(self):
        """A single row used to be taken for a header, which left nothing to store."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        chunks = await extract_chunks_from_temp_file(
            loader, "test.csv", "Rotate the signing key,platform team\n"
        )

        assert len(chunks) == 1
        assert "Rotate the signing key" in chunks[0].content
        assert "platform team" in chunks[0].content
        assert chunks[0].metadata["has_header"] is False
        assert chunks[0].metadata["row_count"] == 1

    @pytest.mark.asyncio
    async def test_only_row_is_a_header_if_the_caller_says_so(self):
        """An explicit has_header=True still wins for the same one-row file."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        chunks = await extract_chunks_from_temp_file(
            loader,
            "test.csv",
            "Rotate the signing key,platform team\n",
            has_header=True,
        )

        assert chunks == []

    @pytest.mark.asyncio
    async def test_extract_chunks_csv_no_headers(self):
        """Test extraction from CSV without headers."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create test CSV file without headers
        csv_content = """John,25,New York
Jane,30,San Francisco"""
        chunks = await extract_chunks_from_temp_file(
            loader,
            "test.csv",
            csv_content,
            has_header=False
        )

        content = chunks[0].content
        # Should use col_1, col_2, col_3 as headers
        assert "col_1: John" in content
        assert "col_2: 25" in content
        assert "col_3: New York" in content

    @pytest.mark.asyncio
    async def test_extract_chunks_different_delimiters(self):
        """Test extraction with different CSV delimiters."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Test semicolon delimiter
        csv_content = "name;age;city\nJohn;25;New York\nJane;30;San Francisco"
        chunks = await extract_chunks_from_temp_file(
            loader,
            "test.csv",
            csv_content,
            delimiter=';'
        )

        content = chunks[0].content
        assert "name: John" in content
        assert "age: 25" in content

    @pytest.mark.asyncio
    async def test_extract_chunks_row_numbers(self):
        """Test extraction with row numbers."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create test CSV file
        csv_content = """name,age
John,25
Jane,30"""
        chunks = await extract_chunks_from_temp_file(
            loader,
            "test.csv",
            csv_content,
            include_row_numbers=True
        )

        content = chunks[0].content
        assert "Row 1:" in content
        assert "Row 2:" in content

    @pytest.mark.asyncio
    async def test_extract_chunks_no_row_numbers(self):
        """Test extraction without row numbers."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create test CSV file
        csv_content = """name,age
John,25"""
        chunks = await extract_chunks_from_temp_file(
            loader,
            "test.csv",
            csv_content,
            include_row_numbers=False
        )

        content = chunks[0].content
        assert "Row:" in content
        assert "Row 1:" not in content

    @pytest.mark.asyncio
    async def test_extract_chunks_large_file_chunking(self):
        """Test that large CSV files are processed correctly."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create CSV with many rows
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "large.csv"
            rows = ["name,value"] + [f"item{i},{i}" for i in range(10)]
            csv_content = "\n".join(rows)
            csv_file.write_text(csv_content)

            # Process the file
            chunks = []
            async for chunk in loader.extract_chunks(csv_file, max_rows_per_chunk=50):
                chunks.append(chunk)

            # Should create at least one chunk
            assert len(chunks) >= 1

            # Verify all content is included
            all_content = "".join(chunk.content for chunk in chunks)
            assert "item0" in all_content
            assert "item9" in all_content
            assert "name: item0" in all_content
            assert "value: 0" in all_content

    @pytest.mark.asyncio
    async def test_extract_chunks_empty_file(self):
        """Test handling of empty CSV files."""
        loader = CSVLoader()

        # Create empty CSV file
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "empty.csv"
            csv_file.write_text("")

            # Should not raise error but return no chunks
            chunks = []
            async for chunk in loader.extract_chunks(csv_file):
                chunks.append(chunk)

            assert len(chunks) == 0

    @pytest.mark.asyncio
    async def test_extract_chunks_malformed_csv(self):
        """Test handling of malformed CSV files."""
        loader = CSVLoader()

        # Create malformed CSV file
        # CSV with inconsistent columns - should still work
        csv_content = """name,age,city
John,25
Jane,30,San Francisco,Extra"""
        chunks = await extract_chunks_from_temp_file(loader, "malformed.csv", csv_content)

        # Should handle gracefully
        assert len(chunks) > 0
        content = chunks[0].content
        assert "name: John" in content
        assert "name: Jane" in content

    @pytest.mark.asyncio
    async def test_extract_chunks_encoding_detection(self):
        """Test automatic encoding detection."""
        loader = CSVLoader()

        # Create CSV file with UTF-8 content
        csv_content = """name,city
José,São Paulo
François,Montréal"""
        chunks = await extract_chunks_from_temp_file(
            loader,
            "utf8.csv",
            csv_content,
            encoding='utf-8'
        )

        content = chunks[0].content
        assert "José" in content
        assert "São Paulo" in content

    @pytest.mark.asyncio
    async def test_extract_chunks_metadata(self):
        """Test that metadata is properly included."""
        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)

        # Create test CSV file
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "test.csv"
            csv_content = """name,age
John,25
Jane,30"""
            csv_file.write_text(csv_content)

            chunks = []
            async for chunk in loader.extract_chunks(csv_file):
                chunks.append(chunk)

            first_chunk = chunks[0]
            assert first_chunk.metadata['content_type'] == 'csv'
            assert first_chunk.metadata['has_header'] is True
            assert first_chunk.metadata['column_count'] == 2
            assert first_chunk.metadata['row_count'] == 2
            assert first_chunk.metadata['headers'] == ['name', 'age']
            assert 'file_size' in first_chunk.metadata
            assert first_chunk.metadata['loader_type'] == 'CSVLoader'

    @pytest.mark.asyncio
    async def test_extract_chunks_auto_detects_semicolon_with_newline(self):
        """A file with a trailing newline keeps its semicolon structure."""
        loader = CSVLoader()
        csv_content = "name;age;city\nJohn;25;New York\nJane;30;San Francisco\n"
        chunks = await extract_chunks_from_temp_file(loader, "semicolon.csv", csv_content)

        assert len(chunks) > 0
        assert chunks[0].metadata['delimiter'] == ';'
        assert chunks[0].metadata['headers'] == ['name', 'age', 'city']
        assert "name: John" in chunks[0].content
        assert "age: 25" in chunks[0].content

    @pytest.mark.asyncio
    async def test_extract_chunks_auto_detects_delimiter_with_quoted_fields(self):
        """Quoted delimiters and multiline quoted cells keep the real delimiter."""
        loader = CSVLoader()
        csv_content = (
            "name;notes;age\n"
            'John;"first; second\ncontinued";25\n'
            'Jane;"quoted ""a; b""";30\n'
        )
        chunks = await extract_chunks_from_temp_file(loader, "quoted.csv", csv_content)

        assert len(chunks) > 0
        assert chunks[0].metadata["delimiter"] == ";"
        assert chunks[0].metadata["headers"] == ["name", "notes", "age"]
        assert "name: John" in chunks[0].content
        assert "age: 25" in chunks[0].content
        assert 'notes: quoted "a; b"' in chunks[0].content

    @pytest.mark.asyncio
    async def test_extract_chunks_auto_detects_delimiter_with_custom_quotechar(self):
        """Delimiter auto-detection respects a caller-supplied quotechar."""
        loader = CSVLoader()
        csv_content = (
            "name;notes;age\n"
            "John;'first; second';25\n"
            "Jane;plain;30\n"
        )
        chunks = await extract_chunks_from_temp_file(
            loader,
            "single_quote.csv",
            csv_content,
            quotechar="'",
        )

        assert len(chunks) > 0
        assert chunks[0].metadata["delimiter"] == ";"
        assert chunks[0].metadata["headers"] == ["name", "notes", "age"]
        assert "notes: first; second" in chunks[0].content

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content, has_header, headers, column_count, expected",
        [
            pytest.param(
                "Quarterly sales report\n\nregion,product,amount\nNorth,Widget,1200\n",
                None,
                ["col_1"],
                3,
                "Row 1:\n  col_1: Quarterly sales report\n\n"
                "Row 2:\n  col_1: region\n  col_2: product\n  col_3: amount\n\n"
                "Row 3:\n  col_1: North\n  col_2: Widget\n  col_3: 1200",
                id="title line",
            ),
            pytest.param(
                "name,city\nJohn,New York,,late\nJane,Boston\n",
                None,
                ["name", "city"],
                4,
                "Row 1:\n  name: John\n  city: New York\n  col_3: \n  col_4: late\n\n"
                "Row 2:\n  name: Jane\n  city: Boston",
                id="row longer than the header",
            ),
            pytest.param(
                "name\nJohn,25\n",
                True,
                ["name"],
                2,
                "Row 1:\n  name: John\n  col_2: 25",
                id="explicit header",
            ),
            pytest.param(
                "name,city\nJohn,New York,,\nJane,Boston, \n",
                None,
                ["name", "city"],
                2,
                "Row 1:\n  name: John\n  city: New York\n\n"
                "Row 2:\n  name: Jane\n  city: Boston",
                id="blank trailing cells",
            ),
        ],
    )
    async def test_extract_chunks_keeps_cells_beyond_the_first_row(
        self, tmp_path, content, has_header, headers, column_count, expected
    ):
        """Cells beyond the width of the first row are kept under a numbered name."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(content, encoding="utf-8")

        loader = CSVLoader(chunk_size=1000, chunk_overlap=200)
        chunks = [
            chunk
            async for chunk in loader.extract_chunks(csv_file, has_header=has_header)
        ]

        assert len(chunks) == 1
        assert chunks[0].content.strip() == expected
        assert chunks[0].metadata["headers"] == headers
        assert chunks[0].metadata["column_count"] == column_count


class TestCSVLoaderRegistry:
    """Test CSV loader registration."""

    def test_loader_registration(self):
        """Test that CSV loader is registered."""
        from mcp_memory_service.ingestion.registry import get_loader_for_file

        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            # Test CSV file
            csv_file = Path(tmpdir) / "test.csv"
            csv_file.write_text("name,value\nJohn,25")

            loader = get_loader_for_file(csv_file)

            # Should get CSVLoader
            assert loader is not None
            assert isinstance(loader, CSVLoader)


class TestCSVDelimiterDetection:
    """Test CSV delimiter detection."""

    def test_detect_delimiter_comma(self):
        """Test comma delimiter detection."""
        loader = CSVLoader()
        content = "name,age,city\nJohn,25,New York\nJane,30,San Francisco"
        delimiter = loader._detect_delimiter(content)
        assert delimiter == ','

    def test_detect_delimiter_semicolon(self):
        """Test semicolon delimiter detection."""
        loader = CSVLoader()
        content = "name;age;city\nJohn;25;New York\nJane;30;San Francisco"
        delimiter = loader._detect_delimiter(content)
        assert delimiter == ';'

    def test_detect_delimiter_tab(self):
        """Test tab delimiter detection."""
        loader = CSVLoader()
        content = "name\tage\tcity\nJohn\t25\tNew York\nJane\t30\tSan Francisco"
        delimiter = loader._detect_delimiter(content)
        assert delimiter == '\t'

    def test_detect_delimiter_pipe(self):
        """Test pipe delimiter detection."""
        loader = CSVLoader()
        content = "name|age|city\nJohn|25|New York\nJane|30|San Francisco"
        delimiter = loader._detect_delimiter(content)
        assert delimiter == '|'

    def test_detect_delimiter_with_trailing_newline_and_crlf(self):
        """Blank rows, a trailing newline and CRLF must not break detection."""
        loader = CSVLoader()

        content_semi = "name;age;city\nJohn;25;New York\nJane;30;San Francisco\n"
        assert loader._detect_delimiter(content_semi) == ';'

        content_tab = "name\tage\tcity\r\nJohn\t25\tNew York\r\nJane\t30\tSan Francisco\r\n"
        assert loader._detect_delimiter(content_tab) == '\t'

        content_pipe = "name|age|city\n\nJohn|25|New York\n\nJane|30|San Francisco\n"
        assert loader._detect_delimiter(content_pipe) == '|'

    def test_detect_delimiter_with_empty_tab_fields(self):
        """Empty first and last cells keep their tabs in the sample."""
        loader = CSVLoader()
        content = "\tname\tage\t\n\tJohn\t25\t\n\tJane\t30\t\n"
        assert loader._detect_delimiter(content) == '\t'

    def test_detect_delimiter_with_unicode_separator_in_field(self):
        """A Unicode line separator inside a cell does not split the sample."""
        loader = CSVLoader()
        content = (
            "name;description;age\n"
            "John;First line\u2028Second line;25\n"
            "Jane;Another entry;30\n"
        )
        assert loader._detect_delimiter(content) == ';'

    def test_detect_delimiter_ignores_delimiters_inside_quoted_fields(self):
        """Delimiters inside quoted cells do not break consistency checks."""
        loader = CSVLoader()
        content = (
            "name;notes;age\n"
            'John;"first; second";25\n'
            "Jane;plain;30\n"
        )
        assert loader._detect_delimiter(content) == ";"

    def test_detect_delimiter_handles_multiline_quoted_fields(self):
        """Newlines inside quoted cells do not split a record into uneven lines."""
        loader = CSVLoader()
        content = (
            "name;notes;age\r\n"
            'John;"line 1\r\nline 2";25\r\n'
            "Jane;plain;30\r\n"
        )
        assert loader._detect_delimiter(content) == ";"

    def test_detect_delimiter_respects_custom_quotechar(self):
        """A non-default quotechar protects embedded delimiters during detection."""
        loader = CSVLoader()
        content = (
            "name|notes|age\n"
            "John|'a|b|c'|25\n"
            "Jane|plain|30\n"
        )
        assert loader._detect_delimiter(content, quotechar="'") == "|"

    def test_detect_delimiter_prefers_quote_consistent_over_quoted_punctuation(
        self,
    ):
        """Punctuation inside quoted cells must not outrank the real delimiter."""
        loader = CSVLoader()
        content = (
            'John;"a,b,c;foo;bar;baz"\n'
            'Jane;"d,e,f;foo;bar;baz"\n'
        )
        assert loader._detect_delimiter(content) == ";"

    @pytest.mark.asyncio
    async def test_extract_chunks_headerless_quoted_competing_delimiters(
        self, tmp_path
    ):
        """Headerless semicolon CSV with quoted commas keeps two columns."""
        csv_file = tmp_path / "competing.csv"
        csv_file.write_text(
            'John;"a,b,c;foo;bar;baz"\n'
            'Jane;"d,e,f;foo;bar;baz"\n',
            encoding="utf-8",
        )
        loader = CSVLoader()
        chunks = [
            chunk
            async for chunk in loader.extract_chunks(
                csv_file, has_header=False, include_row_numbers=False
            )
        ]
        assert len(chunks) == 1
        text = chunks[0].content
        assert "col_1: John" in text
        assert "col_2: a,b,c;foo;bar;baz" in text
        assert "col_1: Jane" in text
        assert "col_2: d,e,f;foo;bar;baz" in text
        assert "col_3:" not in text

    def test_detect_delimiter_handles_escaped_quotes_with_competing_delimiter(self):
        """Valid escaped literal quotes (\"\") must not penalize the real delimiter."""
        loader = CSVLoader()
        content = (
            'John;"12""";x,y\n'
            'Jane;"34""";z,w\n'
        )
        assert loader._detect_delimiter(content) == ";"

    def test_detect_delimiter_handles_escaped_quotes_and_quoted_delimiters(
        self,
    ):
        """Escaped quotes inside a field that also contains competing delimiters."""
        loader = CSVLoader()
        content = (
            'John;"12"",a,b";x,y\n'
            'Jane;"34"",c,d";z,w\n'
        )
        assert loader._detect_delimiter(content) == ";"

    @pytest.mark.asyncio
    async def test_extract_chunks_escaped_quote_with_competing_delimiter(
        self, tmp_path
    ):
        """Escaped quotes with competing unquoted commas preserve three columns."""
        csv_file = tmp_path / "escaped_quotes.csv"
        csv_file.write_text(
            'John;"12""";x,y\n'
            'Jane;"34""";z,w\n',
            encoding="utf-8",
        )
        loader = CSVLoader()
        chunks = [
            chunk
            async for chunk in loader.extract_chunks(
                csv_file, has_header=False, include_row_numbers=False
            )
        ]
        assert len(chunks) == 1
        assert chunks[0].metadata["delimiter"] == ";"
        assert chunks[0].metadata["column_count"] == 3
        text = chunks[0].content
        assert "col_1: John" in text
        assert 'col_2: 12"' in text
        assert "col_3: x,y" in text
        assert "col_1: Jane" in text
        assert 'col_2: 34"' in text
        assert "col_3: z,w" in text

    def test_detect_delimiter_preserves_unquoted_inch_marks(self):
        """Literal quotes inside unquoted cells must not penalize the real delimiter."""
        loader = CSVLoader()
        paired_inch_marks = (
            'Panel 12" x 6";Frame 14" x 8";red,blue\n'
            'Panel 10" x 5";Frame 12" x 7";green,yellow\n'
        )
        single_inch_marks = (
            '12" board;14" frame;red,blue\n'
            '10" board;12" frame;green,yellow\n'
        )
        assert loader._detect_delimiter(paired_inch_marks) == ";"
        assert loader._detect_delimiter(single_inch_marks) == ";"

    @pytest.mark.asyncio
    async def test_extract_chunks_unquoted_inch_marks_with_competing_delimiter(
        self, tmp_path
    ):
        """Unquoted inch marks with competing commas preserve three columns."""
        csv_file = tmp_path / "inch_marks.csv"
        csv_file.write_text(
            'Panel 12" x 6";Frame 14" x 8";red,blue\n'
            'Panel 10" x 5";Frame 12" x 7";green,yellow\n',
            encoding="utf-8",
        )
        loader = CSVLoader()
        chunks = [
            chunk
            async for chunk in loader.extract_chunks(
                csv_file, has_header=False, include_row_numbers=False
            )
        ]
        assert len(chunks) == 1
        assert chunks[0].metadata["delimiter"] == ";"
        assert chunks[0].metadata["column_count"] == 3
        text = chunks[0].content
        assert 'col_1: Panel 12" x 6"' in text
        assert 'col_2: Frame 14" x 8"' in text
        assert "col_3: red,blue" in text

    def test_detect_delimiter_skips_blank_quoted_records_in_quote_scan(self):
        """Prepended empty quoted records must not exhaust the quote scan budget."""
        loader = CSVLoader()
        content = (
            '""\n'
            '""\n'
            'John;"a,b,c;foo;bar;baz"\n'
            'Jane;"d,e,f;foo;bar;baz"\n'
        )
        assert loader._detect_delimiter(content) == ";"

    def test_detect_delimiter_allows_trailing_whitespace_after_closing_quote(self):
        """Trailing whitespace after a closing quote must not penalize the delimiter."""
        loader = CSVLoader()
        content = (
            'John;"foo" ;x,y\n'
            'Jane;"bar" ;z,w\n'
        )
        assert loader._detect_delimiter(content) == ";"

    @pytest.mark.asyncio
    async def test_extract_chunks_trailing_space_after_closing_quote(
        self, tmp_path
    ):
        """Quoted fields with trailing whitespace preserve all semicolon columns."""
        csv_file = tmp_path / "trailing_space.csv"
        csv_file.write_text(
            'John;"foo" ;x,y\n'
            'Jane;"bar" ;z,w\n',
            encoding="utf-8",
        )
        loader = CSVLoader()
        chunks = [
            chunk
            async for chunk in loader.extract_chunks(
                csv_file, has_header=False, include_row_numbers=False
            )
        ]
        assert len(chunks) == 1
        assert chunks[0].metadata["delimiter"] == ";"
        assert chunks[0].metadata["column_count"] == 3
        text = chunks[0].content
        assert "col_1: John" in text
        assert "col_2: foo" in text
        assert "col_3: x,y" in text

    def test_detect_delimiter_ignores_cut_record(self) -> None:
        content = "a;b;c\n" + ("x;" + "n" * 40000 + ";z\n") * 2
        assert CSVLoader()._detect_delimiter(content) == ";"

    def test_detect_delimiter_keeps_record_at_sample_boundary(self) -> None:
        sample = "a;b;c\nx;" + "n" * 65525 + ";z\n"
        assert len(sample) == CSVLoader._DETECTION_SAMPLE_CHARS
        assert CSVLoader()._detect_delimiter(sample + "q;r;s\n") == ";"

    def test_sample_boundary_inside_multiline_field(self) -> None:
        rows = "a;b;c\nx;y;z\n"
        sample = rows + "q;\"first line\n"
        assert CSVLoader._complete_sample(sample, ";", "\"") == rows

    def test_detect_delimiter_preserves_tab_after_quote(self) -> None:
        content = "\"foo\"\t;x,y\n\"bar\"\t;z,w\n"
        assert CSVLoader()._detect_delimiter(content) == "\t"

    def test_detect_delimiter_caps_sample_size_for_wide_records(
        self, monkeypatch
    ):
        """Delimiter detection only scans a bounded prefix of large inputs."""
        loader = CSVLoader()
        seen_lengths: list[int] = []
        original_sample = loader._sample_field_counts

        def spy_sample(
            content: str,
            delimiter: str,
            quotechar: str,
            sample_size: int = 5,
        ) -> tuple[list[int], int, int]:
            seen_lengths.append(len(content))
            return original_sample(content, delimiter, quotechar, sample_size)

        monkeypatch.setattr(loader, "_sample_field_counts", spy_sample)

        row = "name;notes;age\n" + ("John;\"hello\";25\n" * 6000)
        assert len(row) > CSVLoader._DETECTION_SAMPLE_CHARS
        assert loader._detect_delimiter(row) == ";"
        assert seen_lengths
        assert all(
            length <= CSVLoader._DETECTION_SAMPLE_CHARS
            for length in seen_lengths
        )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
