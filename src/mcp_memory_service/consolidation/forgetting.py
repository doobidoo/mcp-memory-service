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

"""Controlled forgetting system with archival for memory management."""

import os
import json
import re
from typing import List, Dict, Any, Optional, Set
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

from .base import ConsolidationBase, ConsolidationConfig
from .decay import RelevanceScore
from ..compat import _sanitize_log_value
from ..models.memory import Memory
from ..utils.hashing import generate_content_hash

@dataclass
class ForgettingCandidate:
    """A memory candidate for forgetting."""
    memory: Memory
    relevance_score: RelevanceScore
    forgetting_reasons: List[str]
    archive_priority: int  # 1=high, 2=medium, 3=low
    can_be_deleted: bool

@dataclass
class ForgettingResult:
    """Result of forgetting operation."""
    memory_hash: str
    action_taken: str  # 'archived', 'compressed', 'deleted', 'skipped'
    archive_path: Optional[str]
    compressed_version: Optional[Memory]
    metadata: Dict[str, Any]

class ControlledForgettingEngine(ConsolidationBase):
    """
    Implements intelligent forgetting to maintain memory system health.
    
    Rather than deleting memories, this system compresses and archives 
    low-value memories while maintaining audit trails and recovery options.
    """
    
    def __init__(self, config: ConsolidationConfig):
        super().__init__(config)
        self.relevance_threshold = config.relevance_threshold
        self.archive_location = config.archive_location or "~/.mcp_memory_archive"
        
        # Ensure archive directory exists
        self.archive_path = Path(os.path.expanduser(self.archive_location))
        self.archive_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for different archive types
        self.daily_archive = self.archive_path / "daily"
        self.compressed_archive = self.archive_path / "compressed" 
        self.metadata_archive = self.archive_path / "metadata"
        
        for archive_dir in [self.daily_archive, self.compressed_archive, self.metadata_archive]:
            archive_dir.mkdir(exist_ok=True)
    
    async def process(self, memories: List[Memory], relevance_scores: List[RelevanceScore], **kwargs) -> List[ForgettingResult]:
        """Identify and process memories for controlled forgetting."""
        if not self._validate_memories(memories):
            return []
        
        # Create score lookup
        score_lookup = {score.memory_hash: score for score in relevance_scores}
        
        # Get access patterns from kwargs
        access_patterns = kwargs.get('access_patterns', {})
        time_horizon = kwargs.get('time_horizon', 'monthly')
        # dry_run: decide as usual, write no archive file (#2271)
        dry_run = kwargs.get("dry_run", False)
        
        # Identify forgetting candidates
        candidates = await self._identify_forgetting_candidates(
            memories, score_lookup, access_patterns, time_horizon
        )
        candidates = self._drop_incompressible(candidates)

        if not candidates:
            self.logger.info("No memories identified for forgetting")
            return []
        
        # Process candidates
        results = []
        for candidate in candidates:
            if dry_run:
                result = self._plan_forgetting_candidate(candidate)
            else:
                result = await self._process_forgetting_candidate(candidate)
            results.append(result)
        
        # Log forgetting summary
        actions_summary = {}
        for result in results:
            action = result.action_taken
            actions_summary[action] = actions_summary.get(action, 0) + 1
        
        self.logger.info("Forgetting results: %s", _sanitize_log_value(actions_summary))
        return results
    
    async def _identify_forgetting_candidates(
        self,
        memories: List[Memory],
        score_lookup: Dict[str, RelevanceScore],
        access_patterns: Dict[str, datetime],
        time_horizon: str
    ) -> List[ForgettingCandidate]:
        """
        Identify memories that are candidates for forgetting.

        Uses quality-based retention policy:
        - High quality (≥0.7): Preserve up to 365 days inactive
        - Medium quality (0.5-0.7): Preserve up to 180 days inactive
        - Low quality (<0.5): Archive after 30-90 days inactive (scaled by quality)
        """
        from ..config import (
            MCP_QUALITY_RETENTION_HIGH,
            MCP_QUALITY_RETENTION_MEDIUM,
            MCP_QUALITY_RETENTION_LOW_MIN,
            MCP_QUALITY_RETENTION_LOW_MAX
        )

        candidates = []
        current_time = datetime.now(timezone.utc)
        redundant = self._find_redundant_copies(memories, score_lookup)

        for memory in memories:
            # Skip protected memories
            if self._is_protected_memory(memory):
                continue

            # Get relevance score
            relevance_score = score_lookup.get(memory.content_hash)
            if not relevance_score:
                continue

            # Check if memory meets forgetting criteria
            forgetting_reasons = []
            can_be_deleted = False
            archive_priority = 3  # Default to low priority

            # Low relevance check
            if relevance_score.total_score < self.relevance_threshold:
                forgetting_reasons.append("low_relevance")
                archive_priority = min(archive_priority, 2)  # Medium priority

            # Access pattern check with quality-based thresholds
            last_accessed = access_patterns.get(memory.content_hash)
            if not last_accessed and memory.updated_at:
                last_accessed = datetime.fromtimestamp(memory.updated_at, tz=timezone.utc)

            if last_accessed:
                if last_accessed.tzinfo is None:
                    last_accessed = last_accessed.replace(tzinfo=timezone.utc)
                days_since_access = (current_time - last_accessed).days

                # Quality-based retention thresholds.
                # Read computed_quality (machine score), NOT the effective quality_score:
                # a human down-vote de-ranks search but must not push a memory toward
                # deletion — forgetting is not reversible the way ranking is (#1312).
                # Fallback to quality_score for memories stored before the split.
                quality_score = memory.metadata.get(
                    "computed_quality", memory.quality_score
                )

                if quality_score >= 0.7:
                    # High quality: Keep longer
                    threshold_days = MCP_QUALITY_RETENTION_HIGH
                elif quality_score >= 0.5:
                    # Medium quality: Standard retention
                    threshold_days = MCP_QUALITY_RETENTION_MEDIUM
                else:
                    # Low quality: Aggressive archival
                    # Scale between min and max based on quality score
                    threshold_days = int(
                        MCP_QUALITY_RETENTION_LOW_MIN +
                        (quality_score / 0.5) * (MCP_QUALITY_RETENTION_LOW_MAX - MCP_QUALITY_RETENTION_LOW_MIN)
                    )

                if days_since_access > threshold_days:
                    forgetting_reasons.append("old_access")
                    self.logger.info(
                        "Archival candidate: %s quality=%s, inactive=%sd, threshold=%sd",
                        _sanitize_log_value(memory.content_hash[:12]),
                        _sanitize_log_value(f"{quality_score:.2f}"),
                        _sanitize_log_value(f"{days_since_access:.0f}"),
                        _sanitize_log_value(threshold_days)
                    )
                    if days_since_access > threshold_days * 2:
                        archive_priority = min(archive_priority, 1)  # High priority
                        can_be_deleted = True  # Can be deleted if very old
            
            # Memory type specific checks
            memory_type = self._extract_memory_type(memory)
            # Check for temporary memories (legacy type or tag-based)
            is_temporary = (
                memory_type == 'temporary' or  # Legacy support
                'temporary' in memory.tags or
                't:temporary' in memory.tags  # New tag taxonomy
            )
            if is_temporary:
                age_days = self._get_memory_age_days(memory, current_time)
                if age_days > 7:  # Temporary memories older than a week
                    forgetting_reasons.append("expired_temporary")
                    can_be_deleted = True
                    archive_priority = 1
            
            # Content quality checks
            if self._is_low_quality_content(memory):
                forgetting_reasons.append("low_quality")
                archive_priority = min(archive_priority, 2)
            
            # Duplicate content check. Only copies that a memory which stays
            # already covers are flagged.
            if memory.content_hash in redundant:
                forgetting_reasons.append("potential_duplicate")
                can_be_deleted = True
                archive_priority = 1
            
            # Create candidate if reasons exist
            if forgetting_reasons:
                # Override time horizon restriction for certain types of deletable content
                can_delete_final = can_be_deleted
                if not (time_horizon in ['quarterly', 'yearly']):
                    # Still allow deletion for expired temporary memories and duplicates
                    if not ('expired_temporary' in forgetting_reasons or 'potential_duplicate' in forgetting_reasons):
                        can_delete_final = False
                
                candidate = ForgettingCandidate(
                    memory=memory,
                    relevance_score=relevance_score,
                    forgetting_reasons=forgetting_reasons,
                    archive_priority=archive_priority,
                    can_be_deleted=can_delete_final
                )
                candidates.append(candidate)
        
        # Sort by priority (higher priority = lower number = first in list)
        candidates.sort(key=lambda c: (c.archive_priority, -c.relevance_score.total_score))
        
        self.logger.info("Identified %s forgetting candidates", _sanitize_log_value(len(candidates)))
        return candidates
    
    def _is_low_quality_content(self, memory: Memory) -> bool:
        """Check if memory content appears to be low quality."""
        content = memory.content.strip()
        
        # Very short content
        if len(content) < 10:
            return True
        
        # Mostly punctuation or special characters
        alpha_chars = sum(1 for c in content if c.isalpha())
        if alpha_chars / len(content) < 0.3:  # Less than 30% alphabetic
            return True
        
        # Repetitive content patterns
        if len(set(content.split())) < len(content.split()) * 0.5:  # Less than 50% unique words
            return True
        
        # Common low-value patterns
        low_value_patterns = [
            'test', 'testing', 'hello world', 'lorem ipsum',
            'asdf', 'qwerty', '1234', 'temp', 'temporary'
        ]
        
        content_lower = content.lower()
        for pattern in low_value_patterns:
            if pattern in content_lower and len(content) < 100:
                return True
        
        return False
    
    def _appears_to_be_duplicate(self, memory: Memory, all_memories: List[Memory]) -> bool:
        """Check if memory appears to be a duplicate of another memory.

        Note this is a *symmetric* relation, so it is true for both members of a pair.
        Use :meth:`_find_redundant_copies` to decide what may be deleted.
        """
        return any(self._is_near_duplicate_of(memory, other) for other in all_memories
                   if other.content_hash != memory.content_hash)

    def _is_near_duplicate_of(self, memory: Memory, other_memory: Memory) -> bool:
        """Pairwise near-duplicate test. Symmetric by construction."""
        content = memory.content.strip().lower()

        # Skip very short content for duplicate detection
        if len(content) < 20:
            return False

        other_content = other_memory.content.strip().lower()

        # Exact match
        if content == other_content:
            return True

        # Very similar content (simple check): only worth testing on longer texts
        if min(len(content), len(other_content)) <= 50:
            return False

        # Check if one is a substring of the other with high overlap
        if content in other_content or other_content in content:
            return True

        # Check word overlap
        words1 = set(content.split())
        words2 = set(other_content.split())
        if min(len(words1), len(words2)) <= 5:
            return False

        overlap = len(words1.intersection(words2))
        union = len(words1.union(words2))
        return overlap / union > 0.8  # 80% word overlap

    @staticmethod
    def _keep_rank(memory: Memory, score_lookup: Dict[str, "RelevanceScore"]):
        """Sort key for "which copy is worth keeping" - lower sorts first (kept)."""
        score = score_lookup.get(memory.content_hash)
        return (
            -(score.total_score if score else 0.0),   # best relevance first
            memory.created_at or 0.0,                  # then the original, not the copy
            memory.content_hash or "",                 # then a stable tiebreak
        )

    @staticmethod
    def _words(text: str) -> str:
        """The words of a text on one line, without case, quotes and closing punctuation."""
        words = (word.lstrip("\"'(").rstrip(".,;:!?\"')") for word in text.lower().split())
        return " " + " ".join(word for word in words if word) + " "

    def _covers(self, kept: Memory, other: Memory) -> bool:
        """Whether ``other`` may go because ``kept``, which stays, says all of it.

        Two texts can share most words and still state different facts: one port,
        limit or "not" is enough. So the words of ``other`` must all stand in
        ``kept``, one after the other.
        """
        return self._words(other.content) in self._words(
            kept.content
        ) and self._is_near_duplicate_of(kept, other)

    def _find_redundant_copies(
        self, memories: List[Memory], score_lookup: Dict[str, "RelevanceScore"]
    ) -> Set[str]:
        """Hashes of the memories that a memory which stays already covers.

        Each memory is compared only with the ones already chosen to stay,
        never with one that goes itself.
        Texts contained in a longer one come last, which lets the longer one
        stay. Otherwise the best-ranked copy does.
        """
        texts = [self._words(m.content) for m in memories]

        def order(index: int) -> tuple:
            text = texts[index]
            contained = any(len(t) > len(text) and text in t for t in texts)
            return (contained, self._keep_rank(memories[index], score_lookup))

        kept: List[Memory] = []
        redundant = set()
        for index in sorted(range(len(memories)), key=order):
            memory = memories[index]
            if any(self._covers(other, memory) for other in kept):
                redundant.add(memory.content_hash)
            else:
                kept.append(memory)
        return redundant

    @staticmethod
    def _choose_action(candidate: ForgettingCandidate) -> str:
        """The action a candidate gets: "deleted", "archived" or "compressed"."""
        if candidate.can_be_deleted and "potential_duplicate" in candidate.forgetting_reasons:
            # Delete obvious duplicates or expired temporary content
            return "deleted"
        if candidate.archive_priority <= 2:
            # Archive high and medium priority candidates
            return "archived"
        # Compress low priority candidates
        return "compressed"

    def _drop_incompressible(
        self, candidates: List[ForgettingCandidate]
    ) -> List[ForgettingCandidate]:
        """Leave out memories that compressing would only store again as they are."""
        return [
            c for c in candidates
            if self._choose_action(c) != "compressed"
            or self._create_compressed_content(c.memory.content)
            != c.memory.content.strip()
        ]

    def _plan_forgetting_candidate(self, candidate: ForgettingCandidate) -> ForgettingResult:
        """The result a candidate would get, without writing anything (#2271)."""
        return ForgettingResult(
            memory_hash=candidate.memory.content_hash,
            action_taken=self._choose_action(candidate),
            archive_path=None,
            compressed_version=None,
            metadata={
                "archive_priority": candidate.archive_priority,
                "reasons": candidate.forgetting_reasons,
                "dry_run": True,
            },
        )

    async def _process_forgetting_candidate(self, candidate: ForgettingCandidate) -> ForgettingResult:
        """Process a single forgetting candidate."""
        memory = candidate.memory
        
        try:
            action = self._choose_action(candidate)
            if action == "deleted":
                return await self._delete_memory(candidate)
            if action == "archived":
                return await self._archive_memory(candidate)
            return await self._compress_memory(candidate)
        
        except Exception as e:
            self.logger.error("Error processing forgetting candidate %s: %s", _sanitize_log_value(memory.content_hash), _sanitize_log_value(e))
            return ForgettingResult(
                memory_hash=memory.content_hash,
                action_taken='skipped',
                archive_path=None,
                compressed_version=None,
                metadata={'error': str(e)}
            )
    
    async def _archive_memory(self, candidate: ForgettingCandidate) -> ForgettingResult:
        """Archive a memory to the filesystem."""
        memory = candidate.memory
        
        # Create archive filename with timestamp and hash
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_hash = memory.content_hash[:12]
        filename = f"{timestamp}_{short_hash}.json"
        
        # Choose archive directory based on priority
        if candidate.archive_priority == 1:
            archive_dir = self.daily_archive
        else:
            archive_dir = self.compressed_archive
        
        archive_file = archive_dir / filename
        
        # Create archive data
        archive_data = {
            'memory': memory.to_dict(),
            'relevance_score': {
                'total_score': candidate.relevance_score.total_score,
                'base_importance': candidate.relevance_score.base_importance,
                'decay_factor': candidate.relevance_score.decay_factor,
                'connection_boost': candidate.relevance_score.connection_boost,
                'access_boost': candidate.relevance_score.access_boost,
                'metadata': candidate.relevance_score.metadata
            },
            'forgetting_metadata': {
                'reasons': candidate.forgetting_reasons,
                'archive_priority': candidate.archive_priority,
                'archive_date': datetime.now().isoformat(),
                'original_hash': memory.content_hash
            }
        }
        
        # Write to archive
        with open(archive_file, 'w', encoding='utf-8') as f:
            json.dump(archive_data, f, indent=2, ensure_ascii=False)
        
        # Create metadata entry
        await self._create_metadata_entry(memory, archive_file, 'archived')
        
        return ForgettingResult(
            memory_hash=memory.content_hash,
            action_taken='archived',
            archive_path=str(archive_file),
            compressed_version=None,
            metadata={
                'archive_priority': candidate.archive_priority,
                'reasons': candidate.forgetting_reasons,
                'file_size': archive_file.stat().st_size
            }
        )
    
    async def _compress_memory(self, candidate: ForgettingCandidate) -> ForgettingResult:
        """Create a compressed version of the memory."""
        memory = candidate.memory
        original_content = memory.content
        
        # Simple compression: extract key information
        compressed_content = self._create_compressed_content(original_content)
        
        # Create compressed memory
        compressed_hash = generate_content_hash(compressed_content)
        compressed_memory = Memory(
            content=compressed_content,
            content_hash=compressed_hash,
            tags=memory.tags + ['compressed'],
            memory_type=memory.memory_type,  # Also decides how long it is kept
            metadata={
                **memory.metadata,
                'original_hash': memory.content_hash,
                'original_length': len(original_content),
                'compressed_length': len(compressed_content),
                'compression_ratio': len(compressed_content) / len(original_content),
                'compression_date': datetime.now().isoformat(),
                'forgetting_reasons': candidate.forgetting_reasons
            },
            embedding=memory.embedding,  # Preserve embedding
            created_at=memory.created_at,
            created_at_iso=memory.created_at_iso
        )
        
        # Archive original for recovery
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_hash = memory.content_hash[:12]
        archive_file = self.compressed_archive / f"original_{timestamp}_{short_hash}.json"
        
        with open(archive_file, 'w', encoding='utf-8') as f:
            json.dump({'memory': memory.to_dict()}, f, indent=2, ensure_ascii=False)
        
        # Create metadata entry
        await self._create_metadata_entry(memory, archive_file, 'compressed')
        
        return ForgettingResult(
            memory_hash=memory.content_hash,
            action_taken='compressed',
            archive_path=str(archive_file),
            compressed_version=compressed_memory,
            metadata={
                'original_length': len(original_content),
                'compressed_length': len(compressed_content),
                'compression_ratio': len(compressed_content) / len(original_content),
                'reasons': candidate.forgetting_reasons
            }
        )
    
    async def _delete_memory(self, candidate: ForgettingCandidate) -> ForgettingResult:
        """Delete a memory (with metadata backup)."""
        memory = candidate.memory
        
        # Always create a metadata backup before deletion
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_hash = memory.content_hash[:12]
        backup_file = self.metadata_archive / f"deleted_{timestamp}_{short_hash}.json"
        
        backup_data = {
            'memory': memory.to_dict(),
            'deletion_metadata': {
                'reasons': candidate.forgetting_reasons,
                'deletion_date': datetime.now().isoformat(),
                'relevance_score': candidate.relevance_score.total_score
            }
        }
        
        with open(backup_file, 'w', encoding='utf-8') as f:
            json.dump(backup_data, f, indent=2, ensure_ascii=False)
        
        return ForgettingResult(
            memory_hash=memory.content_hash,
            action_taken='deleted',
            archive_path=str(backup_file),
            compressed_version=None,
            metadata={
                'reasons': candidate.forgetting_reasons,
                'backup_location': str(backup_file)
            }
        )
    
    def _create_compressed_content(self, original_content: str) -> str:
        """Create compressed version of content preserving key information."""
        # Simple compression strategy: extract key sentences and important terms
        sentences = [s for s in original_content.split('.') if s.strip()]
        
        # Keep first and last sentences if content is long enough
        if len(sentences) > 3:
            key_sentences = [sentences[0].strip(), sentences[-1].strip()]
            middle_content = ' '.join(sentences[1:-1])
            
            # Extract important terms from middle content
            important_terms = self._extract_important_terms(middle_content)
            if important_terms:
                key_sentences.append(f"Key terms: {', '.join(important_terms[:5])}")
            
            compressed = '. '.join(key_sentences)
        else:
            # Content is already short, just clean it up
            compressed = original_content.strip()
        
        # Add compression indicator
        if len(compressed) < len(original_content) * 0.8:
            compressed += " [Compressed]"
        
        return compressed
    
    def _extract_important_terms(self, text: str) -> List[str]:
        """Extract important terms from text."""
        
        # Extract capitalized words, numbers, and technical terms
        terms = set()
        
        # Capitalized words (potential proper nouns)
        terms.update(re.findall(r'\b[A-Z][a-z]+\b', text))
        
        # Numbers and measurements
        terms.update(re.findall(r'\b\d+(?:\.\d+)?(?:\s*[a-zA-Z]+)?\b', text))
        
        # Words in quotes
        terms.update(re.findall(r'"([^"]*)"', text))
        
        # Technical-looking terms (CamelCase, with underscores, etc.)
        terms.update(re.findall(r'\b[a-z]+[A-Z][a-zA-Z]*\b', text))
        terms.update(re.findall(r'\b\w+_\w+\b', text))
        
        return list(terms)[:10]  # Limit to 10 terms
    
    async def _create_metadata_entry(self, memory: Memory, archive_path: Path, action: str):
        """Create a metadata entry for tracking archived/compressed memories."""
        metadata_file = self.metadata_archive / "forgetting_log.jsonl"
        
        entry = {
            'memory_hash': memory.content_hash,
            'action': action,
            'archive_path': str(archive_path),
            'timestamp': datetime.now().isoformat(),
            'memory_type': memory.memory_type,
            'tags': memory.tags,
            'content_length': len(memory.content)
        }
        
        # Append to log file
        with open(metadata_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')
    
    async def recover_memory(self, memory_hash: str) -> Optional[Memory]:
        """Recover a forgotten memory from archives."""
        # Search through archive directories
        for archive_dir in [self.daily_archive, self.compressed_archive]:
            for archive_file in archive_dir.glob("*.json"):
                try:
                    with open(archive_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    if not isinstance(data, dict):
                        continue

                    # Check both wrapped archives and legacy unwrapped compressed backups.
                    # Legacy backups come from Memory.to_dict(), which spreads custom metadata
                    # (including a possible "memory" key) at the top level alongside content_hash.
                    memory_data = data if 'content_hash' in data else data.get('memory')
                    if isinstance(memory_data, dict) and memory_data.get('content_hash') == memory_hash:
                        return Memory.from_dict(memory_data)
                
                except Exception as e:
                    self.logger.warning("Error reading archive file %s: %s", _sanitize_log_value(archive_file), _sanitize_log_value(e))
        
        return None
    
    def _scan_archive_files(self) -> tuple[int, int, int]:
        """Return (archived_count, compressed_count, total_size_bytes) from disk."""
        # Priority-2 archives live alongside compressed originals in compressed/.
        archived_files = 0
        compressed_files = 0
        total_size = 0
        for archive_dir, is_compressed_dir in (
            (self.daily_archive, False),
            (self.compressed_archive, True),
        ):
            if not archive_dir.exists():
                continue
            for file in archive_dir.glob("*.json"):
                try:
                    total_size += file.stat().st_size
                except FileNotFoundError:
                    continue
                if is_compressed_dir and file.name.startswith("original_"):
                    compressed_files += 1
                else:
                    archived_files += 1
        return archived_files, compressed_files, total_size

    @staticmethod
    def _update_timestamp_bounds(
        timestamp: Any, oldest: Optional[str], newest: Optional[str]
    ) -> tuple[Optional[str], Optional[str]]:
        if timestamp is not None and not isinstance(timestamp, str):
            raise TypeError("forgetting log timestamp must be a string")
        if not timestamp:
            return oldest, newest
        if not oldest or timestamp < oldest:
            oldest = timestamp
        if not newest or timestamp > newest:
            newest = timestamp
        return oldest, newest

    def _read_forgetting_log(self) -> Optional[Dict[str, Any]]:
        """Parse forgetting_log.jsonl, returning None if missing/empty/invalid."""
        log_file = self.metadata_archive / "forgetting_log.jsonl"
        try:
            counts = {'archived': 0, 'compressed': 0, 'deleted': 0}
            oldest: Optional[str] = None
            newest: Optional[str] = None
            has_entries = False
            with open(log_file, 'r', encoding='utf-8') as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    action = entry.get('action', 'unknown')
                    if action in counts:
                        counts[action] += 1
                    oldest, newest = self._update_timestamp_bounds(
                        entry.get('timestamp'), oldest, newest
                    )
                    has_entries = True
        except FileNotFoundError:
            return None
        except Exception as e:
            self.logger.warning(
                "Error reading forgetting log: %s", _sanitize_log_value(e)
            )
            return None

        if not has_entries:
            return None
        return {
            'total_archived': counts['archived'],
            'total_compressed': counts['compressed'],
            'total_deleted': counts['deleted'],
            'oldest_archive': oldest,
            'newest_archive': newest,
        }

    async def get_forgetting_statistics(self) -> Dict[str, Any]:
        """Get statistics about forgetting operations."""
        archived_files, compressed_files, archive_size_bytes = (
            self._scan_archive_files()
        )
        log_stats = self._read_forgetting_log()
        if log_stats is not None:
            return {**log_stats, 'archive_size_bytes': archive_size_bytes}
        return {
            'total_archived': archived_files,
            'total_compressed': compressed_files,
            'total_deleted': 0,
            'archive_size_bytes': archive_size_bytes,
            'oldest_archive': None,
            'newest_archive': None,
        }