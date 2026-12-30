# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
CSV document loader for tabular data files.
"""

import csv
import logging
from pathlib import Path
from typing import AsyncGenerator, Iterable, List, Optional
import asyncio
import io

from .base import DocumentLoader, DocumentChunk
from .chunker import TextChunker, ChunkingStrategy
from ..compat import _sanitize_log_value

logger = logging.getLogger(__name__)


class CSVLoader(DocumentLoader):
    """
    Document loader for CSV data files.

    Features:
    - Automatic delimiter and header detection
    - Converts rows to text with column context
    - Handles large files with row-based chunking
    - Preserves table structure in metadata
    """

    _DETECTION_SAMPLE_CHARS = 65536

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize CSV loader.

        Args:
            chunk_size: Target size for text chunks in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        super().__init__(chunk_size, chunk_overlap)
        self.supported_extensions = ['csv']

        self.chunker = TextChunker(ChunkingStrategy(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            respect_paragraph_boundaries=False,  # CSV doesn't have paragraphs
            respect_sentence_boundaries=False,   # CSV doesn't have sentences
            min_chunk_size=10  # Allow smaller chunks for tabular data
        ))

    def can_handle(self, file_path: Path) -> bool:
        """
        Check if this loader can handle the given CSV file.

        Args:
            file_path: Path to the file to check

        Returns:
            True if this loader can process the CSV file
        """
        if not file_path.exists() or not file_path.is_file():
            return False

        extension = file_path.suffix.lower().lstrip('.')
        return extension in self.supported_extensions

    async def extract_chunks(self, file_path: Path, **kwargs) -> AsyncGenerator[DocumentChunk, None]:
        """
        Extract text chunks from a CSV file.

        Args:
            file_path: Path to the CSV file
            **kwargs: Additional options:
                - has_header: Whether file has headers (auto-detected if not specified)
                - delimiter: CSV delimiter (auto-detected if not specified)
                - quotechar: Quote character (default: ")
                - encoding: Text encoding (auto-detected if not specified)
                - max_rows_per_chunk: Maximum rows to include in each chunk
                - include_row_numbers: Whether to include row numbers in output

        Yields:
            DocumentChunk objects containing extracted text and metadata

        Raises:
            FileNotFoundError: If the CSV file doesn't exist
            ValueError: If the CSV file can't be parsed or processed
        """
        await self.validate_file(file_path)

        has_header = kwargs.get('has_header', None)  # Auto-detect if None
        delimiter = kwargs.get('delimiter', None)    # Auto-detect if None
        quotechar = kwargs.get('quotechar', '"')
        encoding = kwargs.get('encoding', None)      # Auto-detect if None
        max_rows_per_chunk = kwargs.get('max_rows_per_chunk', 50)
        include_row_numbers = kwargs.get('include_row_numbers', True)

        logger.info("Extracting chunks from CSV file: %s", _sanitize_log_value(file_path))

        try:
            # Read CSV data
            rows, detected_header, detected_delimiter, detected_encoding = await self._read_csv_file(
                file_path, has_header, delimiter, quotechar, encoding
            )

            if not rows:
                logger.warning("CSV file %s appears to be empty", _sanitize_log_value(file_path))
                return

            # Prepare headers
            headers = detected_header if detected_header else [f"col_{i+1}" for i in range(len(rows[0]))]
            # Rows can be longer than the first one, for example below a title line
            column_count = max(len(headers), max(map(self._used_width, rows)))

            # Convert rows to text chunks
            text_content = self._rows_to_text(
                rows, headers, max_rows_per_chunk, include_row_numbers
            )

            # Create base metadata
            base_metadata = self.get_base_metadata(file_path)
            base_metadata.update({
                'encoding': detected_encoding,
                'content_type': 'csv',
                'delimiter': detected_delimiter,
                'quotechar': quotechar,
                'has_header': bool(detected_header),
                'column_count': column_count,
                'row_count': len(rows),
                'headers': headers,
                'max_rows_per_chunk': max_rows_per_chunk,
                'include_row_numbers': include_row_numbers
            })

            # Chunk the text content
            chunks = self.chunker.chunk_text(text_content, base_metadata)

            for i, (chunk_text, chunk_metadata) in enumerate(chunks):
                yield DocumentChunk(
                    content=chunk_text,
                    metadata=chunk_metadata,
                    chunk_index=i,
                    source_file=file_path
                )

        except Exception as e:
            logger.error("Error extracting from CSV file %s: %s - %s", _sanitize_log_value(file_path), _sanitize_log_value(type(e).__name__), _sanitize_log_value(e))
            raise ValueError(f"Failed to extract CSV content: {str(e)}") from e

    @staticmethod
    def _detect_encoding(file_path: Path) -> str:
        """Return the first encoding that decodes the whole file.

        Args:
            file_path: Path to the CSV file

        Returns:
            Name of the encoding to read the file with
        """
        # UTF-32 goes before UTF-16, whose byte order mark is a prefix of its own.
        for candidate in ("utf-8", "utf-32", "utf-16", "cp1252"):
            try:
                with open(file_path, "r", encoding=candidate) as f:
                    f.read()
                return candidate
            except UnicodeError:
                # Before 3.13 a missing UTF-16/32 byte order mark is a plain
                # UnicodeError, not a UnicodeDecodeError.
                continue
        return "latin-1"  # Maps every byte, so it cannot fail.

    async def _read_csv_file(
        self,
        file_path: Path,
        has_header: Optional[bool],
        delimiter: Optional[str],
        quotechar: str,
        encoding: Optional[str]
    ) -> tuple:
        """
        Read and parse CSV file with automatic detection.

        Args:
            file_path: Path to the CSV file
            has_header: Whether file has headers
            delimiter: CSV delimiter
            quotechar: Quote character
            encoding: Text encoding

        Returns:
            Tuple of (rows, headers, detected_delimiter, detected_encoding)
        """
        def _read_sync():
            detected_encoding = encoding or self._detect_encoding(file_path)

            # Read full file content
            with open(file_path, 'r', encoding=detected_encoding, errors='replace') as f:
                content = f.read()
            # Drop the UTF-8 encoding signature before delimiter detection.
            content = content.removeprefix("\ufeff")

            # Auto-detect delimiter if not specified
            detected_delimiter = delimiter
            if detected_delimiter is None:
                detected_delimiter = self._detect_delimiter(
                    content, quotechar=quotechar
                )

            # Parse CSV
            csv_reader = csv.reader(
                io.StringIO(content),
                delimiter=detected_delimiter,
                quotechar=quotechar
            )

            rows = list(csv_reader)

            # Remove empty rows
            rows = [row for row in rows if any(cell.strip() for cell in row)]

            if not rows:
                return [], None, detected_delimiter, detected_encoding

            # Auto-detect headers if not specified
            detected_header = None
            if has_header is None:
                if self._starts_with_header(rows):
                    detected_header = rows[0]
                    rows = rows[1:]  # Remove header from data rows
            elif has_header:
                detected_header = rows[0]
                rows = rows[1:]

            return rows, detected_header, detected_delimiter, detected_encoding

        # Run file reading in thread pool
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _read_sync)

    @staticmethod
    def _collect_sample_counts(
        reader: Iterable[list[str]], sample_size: int
    ) -> list[int]:
        """Collect field counts from the first ``sample_size`` non-empty CSV rows."""
        counts: list[int] = []
        try:
            for row in reader:
                if any(cell.strip() for cell in row):
                    counts.append(len(row))
                    if len(counts) >= sample_size:
                        break
        except csv.Error:
            return []
        return counts

    @staticmethod
    def _find_field_end(content: str, pos: int, delimiter: str) -> int:
        """Return the index of the next delimiter, CR/LF newline, or EOF."""
        end = len(content)
        for sep in (delimiter, "\r", "\n"):
            idx = content.find(sep, pos, end)
            if idx != -1:
                end = idx
        return end

    @staticmethod
    def _advance_newline(content: str, pos: int) -> int:
        """Advance past a single CR, LF, or CRLF record terminator if present."""
        if content[pos:pos + 2] == "\r\n":
            return pos + 2
        if pos < len(content) and content[pos] in ("\r", "\n"):
            return pos + 1
        return pos

    @staticmethod
    def _consume_quoted_field(
        content: str, pos: int, delimiter: str, quotechar: str
    ) -> tuple[int, bool, bool, bool]:
        """Scan a quote-started CSV field.

        Returns:
            Tuple of (field_end, is_broken, is_valid_quoted, has_text)
        """
        n = len(content)
        inner_start = pos + 1
        pos = inner_start
        while True:
            quote_idx = content.find(quotechar, pos)
            if quote_idx == -1:
                has_text = bool(content[inner_start:n].strip())
                return n, True, False, has_text
            pos = quote_idx + 1
            if pos < n and content[pos] == quotechar:
                pos += 1  # Escaped quote pair ("") inside quoted field
                continue
            end = CSVLoader._find_field_end(content, pos, delimiter)
            trailing_text = content[pos:end].strip(" ")
            has_text = bool(
                content[inner_start:quote_idx].strip() or trailing_text
            )
            is_broken = bool(trailing_text)
            return end, is_broken, not is_broken, has_text

    @staticmethod
    def _consume_raw_field(
        content: str, pos: int, delimiter: str, quotechar: str
    ) -> tuple[int, bool, bool, bool]:
        """Scan one raw CSV field and report quote structure and text presence."""
        if pos < len(content) and content[pos] == quotechar:
            return CSVLoader._consume_quoted_field(content, pos, delimiter, quotechar)
        field_end = CSVLoader._find_field_end(content, pos, delimiter)
        return field_end, False, False, bool(content[pos:field_end].strip())

    @staticmethod
    def _consume_raw_record(
        content: str, pos: int, delimiter: str, quotechar: str
    ) -> tuple[int, int, int, bool]:
        """Scan one raw CSV record and return quote metrics and text presence."""
        broken = 0
        valid_quoted = 0
        has_text = False
        while True:
            pos, is_broken, is_valid_quoted, field_has_text = (
                CSVLoader._consume_raw_field(content, pos, delimiter, quotechar)
            )
            broken += int(is_broken)
            valid_quoted += int(is_valid_quoted)
            has_text = has_text or field_has_text
            if pos >= len(content) or content[pos] != delimiter:
                break
            pos += 1
        return CSVLoader._advance_newline(content, pos), broken, valid_quoted, has_text

    @staticmethod
    def _count_quote_metrics(
        content: str, delimiter: str, quotechar: str, record_limit: int
    ) -> tuple[int, int]:
        """Count broken and valid quoted fields across the first non-empty records."""
        pos = 0
        n = len(content)
        records_seen = 0
        broken_quotes = 0
        valid_quoted = 0
        while pos < n and records_seen < record_limit:
            pos, broken, valid, has_text = CSVLoader._consume_raw_record(
                content, pos, delimiter, quotechar
            )
            if has_text:
                broken_quotes += broken
                valid_quoted += valid
                records_seen += 1
        return broken_quotes, valid_quoted

    def _sample_field_counts(
        self,
        content: str,
        delimiter: str,
        quotechar: str,
        sample_size: int = 5,
    ) -> tuple[list[int], int, int]:
        """Count fields and quote metrics in the first non-empty CSV records.

        Args:
            content: CSV content sample
            delimiter: Candidate delimiter character
            quotechar: Quote character used to enclose fields
            sample_size: Maximum number of non-empty records to inspect

        Returns:
            Tuple of (field counts, broken quoted fields, valid quoted fields)
        """
        reader = csv.reader(
            io.StringIO(content, newline=""),
            delimiter=delimiter,
            quotechar=quotechar,
        )
        counts = self._collect_sample_counts(reader, sample_size)
        if not counts or not quotechar:
            return counts, 0, 0
        broken_quotes, valid_quoted = self._count_quote_metrics(
            content, delimiter, quotechar, len(counts)
        )
        return counts, broken_quotes, valid_quoted

    @staticmethod
    def _complete_sample(content: str, delimiter: str, quotechar: str) -> str:
        """Exclude the final, potentially incomplete record of a capped sample."""
        stream = io.StringIO(content, newline="")
        exhausted = False

        def lines() -> Iterable[str]:
            nonlocal exhausted
            yield from stream
            # csv.reader accepts unfinished quoted fields at EOF. Remember
            # whether it needed another physical line to finish this row.
            exhausted = True

        reader = csv.reader(lines(), delimiter=delimiter, quotechar=quotechar)
        end = 0
        remaining = 5
        try:
            for row in reader:
                if exhausted or content[stream.tell() - 1] not in "\r\n":
                    break
                end = stream.tell()
                if any(cell.strip() for cell in row):
                    remaining -= 1
                    if not remaining:
                        break
        except csv.Error:
            return ""
        return content[:end]

    def _detect_delimiter(self, content: str, quotechar: str = '"') -> str:
        """
        Auto-detect CSV delimiter by analyzing sample content.

        Uses ``csv.reader`` so delimiters and line breaks inside quoted fields
        do not distort per-record field counts, while blank rows and Unicode
        line separators inside cells are handled consistently with parsing.
        Candidates whose delimiters break quoted fields are penalized, while
        candidates with valid quoted fields are preferred over candidates that
        only split across unquoted text. Literal quotes inside unquoted fields
        (such as inch marks) and trailing spaces after a closing quote are
        preserved without penalty. Detection is bounded to a fixed prefix of
        the input to prevent unbounded CPU usage on very wide rows.

        Args:
            content: CSV content sample
            quotechar: Quote character used to enclose fields (default: ")

        Returns:
            Detected delimiter character
        """
        sample = content[: self._DETECTION_SAMPLE_CHARS]
        delimiters = [",", ";", "\t", "|", ":"]
        delimiter_scores: dict[str, tuple[int, int, int]] = {}

        for delimiter in delimiters:
            candidate = sample
            if len(sample) < len(content):
                candidate = self._complete_sample(sample, delimiter, quotechar)
            counts, broken_quotes, valid_quoted = self._sample_field_counts(
                candidate, delimiter, quotechar
            )
            if len(counts) >= 2 and len(set(counts)) == 1 and counts[0] > 1:
                # Prefer fewer broken quoted fields, then valid quoted structure,
                # then more delimiters per record.
                delimiter_scores[delimiter] = (
                    -broken_quotes,
                    int(valid_quoted > 0),
                    counts[0] - 1,
                )

        if delimiter_scores:
            return max(delimiter_scores, key=delimiter_scores.__getitem__)

        return ","  # Default fallback

    def _starts_with_header(self, rows: List[List[str]]) -> bool:
        """Guess whether the first row is a header: mostly text, few numbers.

        Args:
            rows: Non-empty CSV rows

        Returns:
            True if the first row appears to name the columns of the others
        """
        first_row = rows[0]
        # A header needs at least 2 columns, and a row below it to describe
        if len(rows) < 2 or len(first_row) < 2:
            return False
        non_numeric_count = sum(1 for cell in first_row if not self._is_numeric(cell))
        return non_numeric_count >= len(first_row) * 0.7  # 70% non-numeric

    def _is_numeric(self, value: str) -> bool:
        """
        Check if a string value represents a number.

        Args:
            value: String value to check

        Returns:
            True if value appears to be numeric
        """
        try:
            float(value.replace(',', '').replace(' ', ''))
            return True
        except ValueError:
            return False

    @staticmethod
    def _used_width(row: List[str]) -> int:
        """Return the number of cells up to the last one that is not blank."""
        width = len(row)
        while width and not row[width - 1].strip():
            width -= 1
        return width

    def _rows_to_text(
        self,
        rows: List[List[str]],
        headers: List[str],
        max_rows_per_chunk: int,
        include_row_numbers: bool
    ) -> str:
        """
        Convert CSV rows to formatted text.

        Args:
            rows: CSV data rows
            headers: Column headers
            max_rows_per_chunk: Maximum rows per chunk
            include_row_numbers: Whether to include row numbers

        Returns:
            Formatted text representation
        """
        if not rows:
            return "Empty CSV file\n"

        text_parts = []

        # Process rows in chunks to avoid memory issues with large files
        for i in range(0, len(rows), max_rows_per_chunk):
            chunk_rows = rows[i:i + max_rows_per_chunk]

            for row_idx, row in enumerate(chunk_rows):
                global_row_idx = i + row_idx + 1  # 1-based row numbering

                if include_row_numbers:
                    text_parts.append(f"Row {global_row_idx}:\n")
                else:
                    text_parts.append("Row:\n")

                # Ensure row has at least as many columns as headers
                while len(row) < len(headers):
                    row.append("")

                # Format each column
                for header, value in zip(headers, row):
                    text_parts.append(f"  {header}: {value}\n")

                # Keep the cells beyond the headers under a numbered name
                for col_idx in range(len(headers), self._used_width(row)):
                    text_parts.append(f"  col_{col_idx+1}: {row[col_idx]}\n")

                text_parts.append("\n")  # Blank line between rows

        return "".join(text_parts)


# Register the CSV loader
def _register_csv_loader():
    """Register CSV loader with the registry."""
    try:
        from .registry import register_loader
        register_loader(CSVLoader, ['csv'])
        logger.debug("CSV loader registered successfully")
    except ImportError:
        logger.debug("Registry not available during import")


# Auto-register when module is imported
_register_csv_loader()
