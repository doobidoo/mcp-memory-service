#!/usr/bin/env python3
"""
Batch Relationship Type Update Script

Enriches existing graph relationships with inferred relationship types.

This script:
1. Fetches all existing graph edges
2. Fetches the associated memories
3. Re-analyzes each pair with relationship inference engine
4. Updates `relationship_type` field with inferred type

Usage:
    # Conservative run with default threshold (0.6) - recommended for new deployments
    python scripts/maintenance/update_graph_relationship_types.py [--dry-run] [--batch-size N]

    # Relaxed threshold (0.4) - recommended for existing graphs with limited diversity
    python scripts/maintenance/update_graph_relationship_types.py --min-confidence=0.4

Threshold Guidelines:
    - 0.6 (default): Conservative, high-precision relationship classification
    - 0.4: Balanced precision/recall, improves diversity (recommended for existing graphs)
    - 0.3: More relationships discovered but risk of false positives

Production Results (0.4 threshold on 2,392 edges):
    - Improved from 2 to 3 relationship types
    - Distribution: related (75.52%), contradicts (18.09%), follows (6.39%)
    - 572 edges updated (23.9%)
"""

import argparse
import asyncio
import sqlite3
import sys
import json
import logging
from typing import List, Dict, Tuple
from datetime import datetime

# Add parent directory to path for imports
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from mcp_memory_service.consolidation.relationship_inference import (
    RelationshipInferenceEngine,
)
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.config import SQLITE_VEC_PATH
from mcp_memory_service.compat import _sanitize_log_value

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def _stored_tags(raw: str | None) -> list[str]:
    """Read comma-separated SQLite tags or a legacy JSON array."""
    if not isinstance(raw, str):
        return []
    if raw.lstrip().startswith("["):
        try:
            tags = json.loads(raw)
        except (ValueError, RecursionError):
            return []
    else:
        tags = raw.split(",")
    return [tag.strip() for tag in tags if isinstance(tag, str) and tag.strip()]


class RelationshipBatchUpdater:
    """Batch updater for existing graph relationships."""

    def __init__(self, db_path: str, min_confidence: float = 0.6):
        """
        Initialize batch updater.

        Args:
            db_path: Path to SQLite database
            min_confidence: Minimum confidence score (0.0-1.0) to assign relationship type
        """
        self.db_path = db_path
        self.min_confidence = min_confidence
        self.inference_engine = RelationshipInferenceEngine(
            min_confidence=min_confidence
        )
        self.conn = None

    def connect(self) -> sqlite3.Connection:
        """Connect to SQLite database."""
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
        return self.conn

    def get_all_edges(self) -> List[Tuple]:
        """
        Fetch all edges from memory_graph table.

        Returns:
            List of (source_hash, target_hash, current_relationship_type, metadata)
        """
        conn = self.connect()

        query = """
            SELECT source_hash, target_hash, relationship_type, metadata
            FROM memory_graph
            WHERE relationship_type = 'related'
            ORDER BY created_at
        """
        cursor = conn.execute(query)
        return cursor.fetchall()

    def get_memories(self, hashes: List[str]) -> Dict[str, Memory]:
        """
        Fetch memories for given hashes.

        Args:
            hashes: List of memory content hashes

        Returns:
            Dict mapping hash -> Memory object
        """
        conn = self.connect()

        # Build placeholders list
        placeholders = ",".join("?" * len(hashes))

        query = f"""
            SELECT
                content_hash,
                content,
                memory_type,
                tags,
                created_at,
                updated_at,
                deleted_at
            FROM memories
            WHERE content_hash IN ({placeholders})
            AND deleted_at IS NULL
        """

        cursor = conn.execute(query, hashes)
        rows = cursor.fetchall()

        # Convert rows to Memory objects
        memories = {}
        for row in rows:
            memory = Memory(
                content=row["content"],
                content_hash=row["content_hash"],
                memory_type=row["memory_type"] or "observation",
                tags=_stored_tags(row["tags"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            memories[row["content_hash"]] = memory

        return memories

    def update_relationship_type(
        self, source_hash: str, target_hash: str, new_relationship_type: str
    ) -> bool:
        """
        Update relationship type for an edge.

        Args:
            source_hash: Source memory hash
            target_hash: Target memory hash
            new_relationship_type: New relationship type

        Returns:
            True if updated successfully
        """
        conn = self.connect()

        query = """
            UPDATE memory_graph
            SET relationship_type = ?
            WHERE source_hash = ?
              AND target_hash = ?
        """

        try:
            conn.execute(query, (new_relationship_type, source_hash, target_hash))
            conn.commit()
            return True
        except Exception as e:
            logger.error(
                "Failed to update relationship %s -> %s: %s",
                _sanitize_log_value(source_hash[:8]),
                _sanitize_log_value(target_hash[:8]),
                _sanitize_log_value(e),
            )
            conn.rollback()
            return False

    async def process_edges(
        self, dry_run: bool = False, batch_size: int = 100
    ) -> Dict[str, int]:
        """
        Process all edges and update relationship types.

        Args:
            dry_run: If True, don't make changes
            batch_size: Number of edges to process before commit

        Returns:
            Statistics dictionary
        """
        logger.info("Starting batch relationship type update")

        # Fetch all edges
        edges = self.get_all_edges()
        logger.info("Found %d edges to process", len(edges))

        # Collect all unique hashes
        all_hashes = set()
        for edge in edges:
            all_hashes.add(edge[0])  # source_hash
            all_hashes.add(edge[1])  # target_hash

        logger.info("Fetching %d unique memories...", len(all_hashes))

        # Fetch all memories in one query
        memory_map = self.get_memories(list(all_hashes))
        logger.info("Fetched %d memories", len(memory_map))

        # Process edges
        stats = {
            "total": len(edges),
            "processed": 0,
            "updated": 0,
            "skipped": 0,
            "failed": 0,
            "no_memories": 0,
        }

        for i, (source_hash, target_hash, current_rel_type, metadata) in enumerate(
            edges, 1
        ):
            stats["processed"] += 1

            # Get memories
            source_memory = memory_map.get(source_hash)
            target_memory = memory_map.get(target_hash)

            if not source_memory or not target_memory:
                logger.warning(
                    "Skipping edge %d/%d - missing memory data: %s <-> %s",
                    i, len(edges), _sanitize_log_value(source_hash[:8]),
                    _sanitize_log_value(target_hash[:8]),
                )
                stats["no_memories"] += 1
                stats["skipped"] += 1
                continue

            # Infer relationship type
            try:
                (
                    inferred_rel,
                    confidence,
                ) = await self.inference_engine.infer_relationship_type(
                    source_type=source_memory.memory_type,
                    target_type=target_memory.memory_type,
                    source_content=source_memory.content,
                    target_content=target_memory.content,
                    source_timestamp=source_memory.created_at,
                    target_timestamp=target_memory.created_at,
                    source_tags=source_memory.tags,
                    target_tags=target_memory.tags,
                )
            except Exception as e:
                logger.error(
                    "Failed to infer relationship %d/%d: %s",
                    i, len(edges), _sanitize_log_value(e),
                )
                stats["failed"] += 1
                continue

            # Skip if no change
            if inferred_rel == current_rel_type:
                logger.debug(
                    "Skipping edge %d/%d - no change needed: %s",
                    i, len(edges), _sanitize_log_value(current_rel_type),
                )
                stats["skipped"] += 1
                continue

            # Update edge
            log_args = (
                i, len(edges),
                _sanitize_log_value(source_hash[:8]),
                _sanitize_log_value(target_hash[:8]),
                _sanitize_log_value(current_rel_type),
                _sanitize_log_value(inferred_rel),
                confidence,
            )
            if dry_run:
                logger.info(
                    "[DRY RUN] Would update edge %d/%d: %s <-> %s "
                    "(%s -> %s, confidence: %.2f)", *log_args,
                )
                stats["updated"] += 1
            else:
                success = self.update_relationship_type(
                    source_hash, target_hash, inferred_rel
                )
                if success:
                    logger.info(
                        "Updated edge %d/%d: %s <-> %s (%s -> %s, confidence: %.2f)",
                        *log_args,
                    )
                    stats["updated"] += 1
                else:
                    stats["failed"] += 1

            # Progress update every 100 edges
            if i % 100 == 0:
                logger.info("Processed %d/%d edges...", i, len(edges))

            # Periodic commit
            if i % batch_size == 0 and not dry_run:
                logger.info("Committing batch at %d edges...", i)
                self.connect().commit()

        # Final commit
        if not dry_run:
            self.connect().commit()

        return stats

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None


def main():
    parser = argparse.ArgumentParser(
        description="Batch update relationship types in knowledge graph"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show changes without applying them"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of edges to process before commit (default: 100)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="Minimum confidence score (0.0-1.0, default: 0.6)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=str(SQLITE_VEC_PATH),
        help=f"Path to SQLite database (default: {SQLITE_VEC_PATH})",
    )
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("Batch Relationship Type Update Script")
    logger.info("=" * 70)
    logger.info("Database: %s", _sanitize_log_value(args.db_path))
    logger.info("Dry run: %s", args.dry_run)
    logger.info("Batch size: %d", args.batch_size)
    logger.info("Min confidence: %s", args.min_confidence)
    logger.info("=" * 70)
    logger.info("")

    try:
        updater = RelationshipBatchUpdater(
            db_path=args.db_path, min_confidence=args.min_confidence
        )

        if args.dry_run:
            logger.info("⚠️  DRY RUN MODE - No changes will be made\n")

        stats = asyncio.run(
            updater.process_edges(dry_run=args.dry_run, batch_size=args.batch_size)
        )

        # Print summary
        logger.info("")
        logger.info("=" * 70)
        logger.info("SUMMARY")
        logger.info("=" * 70)
        logger.info("Total edges: %d", stats["total"])
        logger.info("Processed: %d", stats["processed"])
        logger.info("Updated: %d", stats["updated"])
        logger.info("Skipped: %d", stats["skipped"])
        logger.info("Failed: %d", stats["failed"])
        logger.info("No memories: %d", stats["no_memories"])

        if args.dry_run:
            logger.info("")
            logger.info("⚠️  DRY RUN COMPLETE - Use without --dry-run to apply changes")

        logger.info("=" * 70)

        # Close connection
        updater.close()

        return 0

    except Exception as e:
        logger.error("Error: %s", _sanitize_log_value(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
