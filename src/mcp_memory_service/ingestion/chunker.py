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
        
        # min_chunk_size governs chunks produced by splitting, not a whole
        # document that is shorter than it: returning [] made ingestion of a
        # short file report success while storing nothing.
        if len(stripped) < self.strategy.min_chunk_size:
            chunks = [stripped]
        # Try different chunking strategies in order of preference
        elif self.strategy.respect_paragraph_boundaries:
            chunks = self._chunk_by_paragraphs(text)
        elif self.strategy.respect_sentence_boundaries:
            chunks = self._chunk_by_sentences(text)
        else:
            chunks = self._chunk_by_characters(text)

        # A non-blank document can still produce nothing when every piece the
        # splitter sees is below min_chunk_size: a short heading with short
        # sections is the usual case. Reporting a successful ingest while
        # storing nothing loses the text, so rebuild the chunks from the
        # document instead of dropping it. The rebuilt chunks still honour
        # chunk_size: a long document must not arrive as one oversized chunk
        # that no reader can split again.
        if not chunks:
            chunks = self._recover_dropped_units(stripped)
        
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
    
    def _chunk_by_paragraphs(self, text: str) -> List[str]:
        """
        Chunk text by paragraph boundaries, respecting size limits.
        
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
            
            # If adding this paragraph would exceed chunk size
            if (len(current_chunk) + len(paragraph) + 2 > self.strategy.chunk_size 
                and len(current_chunk) > 0):
                
                # Finalize current chunk
                if len(current_chunk.strip()) >= self.strategy.min_chunk_size:
                    chunks.append(current_chunk.strip())
                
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
        if len(current_chunk.strip()) >= self.strategy.min_chunk_size:
            chunks.append(current_chunk.strip())
        
        return chunks
    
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
            if len(chunk) >= self.strategy.min_chunk_size:
                chunks.append(chunk)
            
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

        if self.strategy.respect_paragraph_boundaries:
            units = self.paragraph_separator.split(text)
            joiner = "\n\n"
        elif self.strategy.respect_sentence_boundaries:
            units = self.sentence_endings.split(text)
            joiner = " "
        else:
            return self._split_into_windows(text)

        chunks: List[str] = []
        current = ""

        for unit in units:
            unit = unit.strip()
            if not unit:
                continue

            # A single unit larger than the limit cannot be packed, so it is
            # split on its own rather than becoming one oversized chunk.
            if len(unit) > self.strategy.chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._split_into_windows(unit))
                continue

            candidate = unit if not current else current + joiner + unit
            if len(candidate) > self.strategy.chunk_size:
                chunks.append(current)
                current = unit
            else:
                current = candidate

        if current:
            chunks.append(current)

        return chunks or [text]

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
        overlap = max(0, min(self.strategy.chunk_overlap, step - 1))
        chunks: List[str] = []
        start = 0
        length = len(text)

        while start < length:
            end = min(start + step, length)

            # Prefer a word boundary, but never at the cost of an empty chunk.
            if end < length:
                for i in range(end, max(start + 1, end - 100), -1):
                    if text[i - 1].isspace():
                        end = i - 1
                        break
                if end <= start:
                    end = min(start + step, length)

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= length:
                break

            start = max(start + 1, end - overlap)

        return chunks or [text]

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
        
        # Find section boundaries
        section_matches = list(self.section_headers.finditer(text))
        if not section_matches:
            # No sections found, use regular chunking
            return self.chunk_text(text, metadata)
        
        chunks = []
        section_start = 0
        
        for i, match in enumerate(section_matches):
            section_end = match.start()
            
            # Extract previous section if it exists
            if section_start < section_end:
                section_text = text[section_start:section_end].strip()
                if len(section_text) >= self.strategy.min_chunk_size:
                    section_metadata = metadata.copy()
                    section_metadata.update({
                        'section_index': i,
                        'is_section': True,
                        'section_start': section_start,
                        'section_end': section_end
                    })
                    
                    # If section is too large, sub-chunk it
                    if len(section_text) > self.strategy.chunk_size * 2:
                        sub_chunks = self.chunk_text(section_text, section_metadata)
                        chunks.extend(sub_chunks)
                    else:
                        chunks.append((section_text, section_metadata))
            
            section_start = match.start()
        
        # Handle final section
        if section_start < len(text):
            final_text = text[section_start:].strip()
            if len(final_text) >= self.strategy.min_chunk_size:
                final_metadata = metadata.copy()
                final_metadata.update({
                    'section_index': len(section_matches),
                    'is_section': True,
                    'section_start': section_start,
                    'section_end': len(text)
                })
                
                if len(final_text) > self.strategy.chunk_size * 2:
                    sub_chunks = self.chunk_text(final_text, final_metadata)
                    chunks.extend(sub_chunks)
                else:
                    chunks.append((final_text, final_metadata))
        
        # A document made only of a short header (or short sections) still has
        # to reach storage as one chunk instead of being dropped entirely.
        if not chunks and text.strip():
            return self.chunk_text(text, metadata)

        return chunks