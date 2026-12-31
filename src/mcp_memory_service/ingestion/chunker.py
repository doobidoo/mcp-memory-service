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
Intelligent text chunking strategies for document ingestion.
"""

import re
import logging
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ChunkingStrategy:
    """Configuration for text chunking behavior."""
    chunk_size: int = 1000  # Target characters per chunk
    chunk_overlap: int = 200  # Characters to overlap between chunks
    respect_sentence_boundaries: bool = True
    respect_paragraph_boundaries: bool = True
    min_chunk_size: int = 100  # Minimum characters for a valid chunk


class TextChunker:
    """
    Intelligent text chunking that respects document structure.
    
    Provides multiple chunking strategies:
    - Sentence-aware chunking
    - Paragraph-aware chunking  
    - Token-based chunking
    - Custom delimiter chunking
    """
    
    def __init__(self, strategy: ChunkingStrategy = None):
        """
        Initialize text chunker.
        
        Args:
            strategy: Chunking configuration to use
        """
        self.strategy = strategy or ChunkingStrategy()
        
        # Sentence boundary patterns
        self.sentence_endings = re.compile(r'(?<=[.!?])\s+')
        self.paragraph_separator = re.compile(r'\n\s*\n')
        
        # Common section headers (for structured documents)
        self.section_headers = re.compile(
            r'^(#{1,6}\s+|Chapter\s+\d+|Section\s+\d+|Part\s+\d+|\d+\.\s+)',
            re.MULTILINE | re.IGNORECASE
        )
        # Markdown code fence lines: the fence, then an info string or nothing
        self.code_fence = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$', re.MULTILINE)
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Split text into chunks using the configured strategy.
        
        Args:
            text: Text content to chunk
            metadata: Base metadata to include with each chunk
            
        Returns:
            List of (chunk_text, chunk_metadata) tuples
        """
        stripped = text.strip() if text else ""
        if not stripped:
            return []
        
        metadata = metadata or {}
        chunks = self._split_document(text, stripped)
        
        # Add metadata to each chunk
        result = []
        for i, chunk_text in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata.update({
                'chunk_index': i,
                'chunk_length': len(chunk_text),
                'total_chunks': len(chunks),
                'chunking_strategy': self._get_strategy_name()
            })
            result.append((chunk_text, chunk_metadata))
        
        logger.debug("Created %d chunks from %d characters", len(chunks), len(text))
        return result
    
    def _split_document(self, text: str, stripped: str) -> List[str]:
        """
        Split an accepted document with the configured strategy.

        min_chunk_size governs chunks produced by splitting, not a whole
        document that is shorter than it: returning [] made ingestion of a
        short file report success while storing nothing. A document below
        min_chunk_size but above chunk_size still has to respect chunk_size,
        so it goes through the same bounded rebuild as the dropped pieces.

        A non-blank document can also produce nothing when every piece the
        splitter sees is below min_chunk_size: a short heading with short
        sections is the usual case. Reporting a successful ingest while
        storing nothing loses the text, so the chunks are rebuilt from the
        document instead. The rebuilt chunks still honour chunk_size: a long
        document must not arrive as one oversized chunk that no reader can
        split again.

        Args:
            text: Text content to chunk, as given by the caller
            stripped: The same text with surrounding whitespace removed

        Returns:
            List of non-empty chunks, never empty
        """
        if len(stripped) < self.strategy.min_chunk_size:
            return self._recover_dropped_units(stripped)
        if self.strategy.respect_paragraph_boundaries:
            chunks = self._chunk_by_paragraphs(text)
        elif self.strategy.respect_sentence_boundaries:
            chunks = self._chunk_by_sentences(text)
        else:
            chunks = self._chunk_by_characters(text)

        return chunks or self._recover_dropped_units(stripped)

    def _chunk_by_paragraphs(self, text: str) -> List[str]:
        """
        Chunk text by paragraph boundaries, respecting size limits.

        A piece below min_chunk_size is still kept as its own chunk when the
        overlap cannot carry it into the next chunk, so no paragraph is dropped.

        A single paragraph longer than chunk_size is sub-split instead of
        being stored whole: on line boundaries where it has lines (a log, a
        Markdown table, a list), otherwise into bounded windows. Without
        this, lowering chunk_size had no effect on such a paragraph.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        paragraphs = self.paragraph_separator.split(text)
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            if len(paragraph) > self.strategy.chunk_size:
                # Nothing carries the open piece into the sub-split chunks,
                # so a short piece would be lost unless it is kept here.
                chunks.extend(
                    self._finish_piece(current_chunk, lost_otherwise=True)
                )
                chunks.extend(self._split_oversized_paragraph(paragraph))
                current_chunk = ""
                continue

            # If adding this paragraph would exceed chunk size
            if (len(current_chunk) + len(paragraph) + 2 > self.strategy.chunk_size 
                and len(current_chunk) > 0):
                
                # Finalize current chunk
                # Keep a short piece the overlap cannot carry in full; otherwise
                # it would be lost when the next paragraph starts a new chunk.
                chunks.extend(self._finish_piece(
                    current_chunk,
                    lost_otherwise=len(current_chunk) > self.strategy.chunk_overlap,
                ))
                
                # Start new chunk with overlap
                overlap = self._get_overlap_text(current_chunk)
                current_chunk = overlap + paragraph
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add remaining text
        chunks.extend(self._finish_piece(current_chunk, lost_otherwise=bool(chunks)))
        
        return chunks
    
    def _finish_piece(self, piece: str, lost_otherwise: bool) -> List[str]:
        """Turn a finished paragraph piece into the chunks it contributes.

        Args:
            piece: The accumulated paragraph text.
            lost_otherwise: True when no later chunk would carry this text, so
                dropping a piece below min_chunk_size would lose it.

        Returns:
            The piece as one chunk if it reaches min_chunk_size. A shorter
            piece that would be lost is packed up to chunk_size. Otherwise [].
        """
        stripped = piece.strip()
        if len(stripped) >= self.strategy.min_chunk_size:
            return [stripped]
        if stripped and lost_otherwise:
            return self._recover_dropped_units(stripped)
        return []

    def _split_oversized_paragraph(self, paragraph: str) -> List[str]:
        """Sub-split one paragraph that is longer than chunk_size.

        Lines are packed whole where the paragraph has them, so a table row
        or log line is never cut in half; a single line longer than the
        limit falls back to the bounded windows the recovery path uses.
        min_chunk_size is not applied: a short tail is part of the document.

        Args:
            paragraph: Stripped paragraph longer than chunk_size

        Returns:
            Non-empty chunks, each at most chunk_size characters
        """
        lines = paragraph.splitlines()
        if len(lines) > 1:
            return self._pack_units(lines, "\n")
        return self._split_into_windows(paragraph)

    def _chunk_by_sentences(self, text: str) -> List[str]:
        """
        Chunk text by sentence boundaries, respecting size limits.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        sentences = self.sentence_endings.split(text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # If adding this sentence would exceed chunk size
            if (len(current_chunk) + len(sentence) + 1 > self.strategy.chunk_size 
                and len(current_chunk) > 0):
                
                # Finalize current chunk
                if len(current_chunk.strip()) >= self.strategy.min_chunk_size:
                    chunks.append(current_chunk.strip())
                
                # Start new chunk with overlap
                overlap = self._get_overlap_text(current_chunk)
                current_chunk = overlap + sentence
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add remaining text
        if len(current_chunk.strip()) >= self.strategy.min_chunk_size:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _chunk_by_characters(self, text: str) -> List[str]:
        """
        Chunk text by character count with overlap.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.strategy.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        covered = 0  # end of the text already held by a kept chunk
        
        while start < len(text):
            end = start + self.strategy.chunk_size
            
            # If this is not the last chunk, try to find a good break point
            if end < len(text):
                # Look for space to avoid breaking words
                for i in range(end, max(start + self.strategy.min_chunk_size, end - 100), -1):
                    if text[i].isspace():
                        end = i
                        break
            
            chunk = text[start:end].strip()
            # A short piece still stays when no kept chunk holds some of its text.
            # Text before start was already kept or blank, so only look from there.
            new_text = text[max(start, covered):end].strip()
            if len(chunk) >= self.strategy.min_chunk_size or new_text:
                chunks.append(chunk)
                covered = end
            
            # This chunk reached the end of the text. Stepping back by the
            # overlap would emit a trailing chunk already contained in this one.
            if end >= len(text):
                break
            
            # Move start position with overlap
            start = max(start + 1, end - self.strategy.chunk_overlap)
        
        return chunks
    
    def _recover_dropped_units(self, text: str) -> List[str]:
        """
        Rebuild chunks for a document whose split pieces were all dropped.

        min_chunk_size filters the pieces a splitter produces during normal
        splitting. It must not remove text from a document that was already
        accepted for ingestion, so the pieces are packed again without that
        filter. A document that already fits in one chunk stays whole, and a
        longer one is packed up to chunk_size so no chunk exceeds the limit.

        Args:
            text: Non-blank document text

        Returns:
            List of non-empty chunks, each at most chunk_size characters
        """
        if len(text) <= self.strategy.chunk_size:
            return [text]

        units, joiner = self._document_units(text)
        if units is None:
            return self._split_into_windows(text)

        return self._pack_units(units, joiner) or [text]

    def _document_units(self, text: str) -> Tuple[List[str] | None, str]:
        """
        Split the text at the boundary its strategy cares about.

        Args:
            text: Non-blank document text

        Returns:
            The pieces and the text that joins them, or None for the character
            strategy, which has no boundary and is split into fixed windows
        """
        if self.strategy.respect_paragraph_boundaries:
            return self.paragraph_separator.split(text), "\n\n"
        if self.strategy.respect_sentence_boundaries:
            return self.sentence_endings.split(text), " "
        return None, ""

    def _pack_units(self, units: List[str], joiner: str) -> List[str]:
        """
        Pack units into chunks of at most chunk_size, dropping none.

        Args:
            units: Text pieces in document order
            joiner: Text that separated the pieces in the document

        Returns:
            List of non-empty chunks, each at most chunk_size characters
        """
        chunks: List[str] = []
        current = ""
        for unit in units:
            current = self._pack_unit(chunks, current, unit, joiner)
        if current:
            chunks.append(current)
        return chunks

    def _pack_unit(
        self, chunks: List[str], current: str, unit: str, joiner: str
    ) -> str:
        """
        Add one unit and return the chunk left open for the next unit.

        Args:
            chunks: Chunks that were already closed
            current: Chunk still open, may be empty
            unit: Piece to add, may be empty
            joiner: Text that separated this piece from the previous one

        Returns:
            The chunk left open after adding this unit
        """
        unit = unit.strip()
        if not unit:
            return current

        # A single unit larger than the limit cannot be packed, so it is split
        # on its own rather than becoming one oversized chunk.
        if len(unit) > self.strategy.chunk_size:
            if current:
                chunks.append(current)
            chunks.extend(self._split_into_windows(unit))
            return ""

        if not current:
            return unit
        if len(current) + len(joiner) + len(unit) <= self.strategy.chunk_size:
            return current + joiner + unit

        chunks.append(current)
        return unit

    def _split_into_windows(self, text: str) -> List[str]:
        """
        Split text into chunks of at most chunk_size without dropping a piece.

        Only used for text that has already been accepted for ingestion, so
        min_chunk_size is not applied here: a short tail is part of the
        document and has to be stored.

        Args:
            text: Text to split

        Returns:
            List of non-empty chunks, each at most chunk_size characters
        """
        step = max(1, self.strategy.chunk_size)
        chunks: List[str] = []
        start = 0
        length = len(text)

        while start < length:
            end = self._window_end(text, start, step)

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= length:
                break

            start = self._next_window_start(start, end)

        return chunks or [text]

    def _next_window_start(self, start: int, end: int) -> int:
        """Start of the next window, advancing at least half a window.

        Overlap is capped at half the window just emitted. Without the
        cap, chunk_overlap close to chunk_size (both accepted by upload
        validation, e.g. 1000 of 1001) advances one character per chunk,
        so one upload becomes nearly one stored chunk per character.
        """
        overlap = max(0, min(self.strategy.chunk_overlap, (end - start) // 2))
        return max(start + 1, end - overlap)

    def _window_end(self, text: str, start: int, step: int) -> int:
        """
        End offset of the window that begins at start, trimmed to a word.

        Args:
            text: Text being split
            start: Offset the window begins at
            step: Maximum window length

        Returns:
            Offset the window ends at, always greater than start
        """
        length = len(text)
        end = min(start + step, length)

        # Prefer a word boundary, but never at the cost of an empty chunk.
        if end < length:
            for index in range(end, max(start + 1, end - 100), -1):
                if text[index - 1].isspace():
                    return max(index - 1, start + 1)

        return end

    def _get_overlap_text(self, text: str) -> str:
        """
        Get overlap text from the end of a chunk.
        
        Args:
            text: Text to extract overlap from
            
        Returns:
            Overlap text to include in next chunk
        """
        if self.strategy.chunk_overlap <= 0:
            return ""

        if len(text) <= self.strategy.chunk_overlap:
            return text + " "
        
        overlap = text[-self.strategy.chunk_overlap:]
        
        # Try to start overlap at a sentence boundary
        sentences = self.sentence_endings.split(overlap)
        if len(sentences) > 1:
            overlap = " ".join(sentences[1:])
        
        return overlap + " " if overlap else ""
    
    def _get_strategy_name(self) -> str:
        """Get human-readable name for current chunking strategy."""
        if self.strategy.respect_paragraph_boundaries:
            return "paragraph_aware"
        elif self.strategy.respect_sentence_boundaries:
            return "sentence_aware"
        else:
            return "character_based"
    
    def chunk_by_sections(self, text: str, metadata: Dict[str, Any] = None) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Chunk text by document sections (headers, chapters, etc.).
        
        Args:
            text: Text content to chunk
            metadata: Base metadata to include with each chunk
            
        Returns:
            List of (chunk_text, chunk_metadata) tuples
        """
        metadata = metadata or {}

        section_matches = self._section_matches(text)
        if not section_matches:
            # No sections found, use regular chunking
            return self.chunk_text(text, metadata)

        sections = self._sections(text, section_matches)
        groups = self._merge_short_sections(text, sections)
        chunks = self._section_chunks(text, groups, metadata)

        # A document made only of a short header (or short sections) still has
        # to reach storage as one chunk instead of being dropped entirely.
        if not chunks and text.strip():
            return self.chunk_text(text, metadata)

        return chunks

    def _section_matches(self, text: str) -> List[re.Match]:
        """Find the section headers of a text that are not inside a code fence."""
        # Headers and fences both come in text order, so walk the fences once
        fences = self._fenced_spans(text)
        section_matches = []
        fence_index = 0
        for match in self.section_headers.finditer(text):
            while fence_index < len(fences) and fences[fence_index][1] <= match.start():
                fence_index += 1
            if fence_index < len(fences) and fences[fence_index][0] <= match.start():
                continue
            section_matches.append(match)
        return section_matches

    @staticmethod
    def _sections(text: str, section_matches: List[re.Match]) -> List[List[int]]:
        """Split a text at its headers into non-blank [index, start, end] sections."""
        # Section i runs from boundary i to boundary i + 1
        boundaries = [0] + [match.start() for match in section_matches] + [len(text)]
        return [
            [index, start, end]
            for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]))
            if text[start:end].strip()
        ]

    def _merge_short_sections(self, text: str, sections: List[List[int]]) -> List[List[int]]:
        """
        Merge sections below min_chunk_size into groups that reach it.

        A section below min_chunk_size joins the next one, and a short last
        one joins the previous group, so no section is dropped here.
        """
        groups = []
        pending = None
        for index, start, end in sections:
            if pending is None:
                pending = [index, start, end]
            else:
                pending[2] = end
            if len(text[pending[1]:pending[2]].strip()) >= self.strategy.min_chunk_size:
                groups.append(pending)
                pending = None
        if pending is not None and groups:
            groups[-1][2] = pending[2]
        return groups

    def _section_chunks(
        self, text: str, groups: List[List[int]], metadata: Dict[str, Any]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Turn [index, start, end] groups into chunks with section metadata."""
        chunks = []
        for index, start, end in groups:
            section_text = text[start:end].strip()
            section_metadata = metadata.copy()
            section_metadata.update({
                'section_index': index,
                'is_section': True,
                'section_start': start,
                'section_end': end
            })

            # If section is too large, sub-chunk it
            if len(section_text) > self.strategy.chunk_size * 2:
                chunks.extend(self.chunk_text(section_text, section_metadata))
            else:
                chunks.append((section_text, section_metadata))
        return chunks

    def _fenced_spans(self, text: str) -> List[Tuple[int, int]]:
        """
        Find the fenced code blocks of a Markdown text.

        A fence closes on a line of the same character, at least as long as the
        opening fence, with nothing after it. An unclosed fence runs to the end
        of the text, as in CommonMark. A backtick line with another backtick
        after the fence does not open one.

        Args:
            text: Text to scan

        Returns:
            List of (start, end) character offsets, one per fenced block
        """
        spans = []
        opening = None
        for match in self.code_fence.finditer(text):
            fence = match.group(1)
            if opening is None:
                if self._opens_fence(match):
                    opening = match
            elif (fence[0] == opening.group(1)[0]
                  and len(fence) >= len(opening.group(1))
                  and not match.group(2).strip()):
                spans.append((opening.start(), match.end()))
                opening = None
        if opening is not None:
            spans.append((opening.start(), len(text)))
        return spans

    @staticmethod
    def _opens_fence(match: re.Match) -> bool:
        """Tell whether a fence-like line opens a fence."""
        # A backtick fence's info string cannot contain a backtick, so such a
        # line is inline code, not an opening fence.
        return match.group(1)[0] != '`' or '`' not in match.group(2)
