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
Quality system handler functions for MCP server.

Memory quality rating, evaluation, and distribution analysis.
Extracted from server_impl.py Phase 2.5 refactoring.
"""

import logging
import traceback
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from mcp import types

from ...config import (
    MAINTAIN_STALE_DAYS,
    MAINTAIN_AUTO_RESOLVE,
    MAINTAIN_AUTO_RESOLVE_THRESHOLD,
    MAINTAIN_AUTO_RESOLVE_AGE_DAYS,
)
from ...storage.base import CONFLICT_CHANGED

logger = logging.getLogger(__name__)


def _as_tag_list(value: object) -> List[str]:
    """Coerce a tag value to a list, splitting a comma-separated string.

    Tags reach entity extraction from two places and either can be a string:
    the `Memory.tags` attribute, and a caller-supplied `metadata["tags"]` that
    older HTTP clients wrote as `"seo,ciod,error"`. Unpacking a string yields one
    entity per character, which is how the graph filled up with `e`, `o` and `,`
    nodes (Issue #253). Case is left alone — entity names are not lowercased
    elsewhere in this path.
    """
    if isinstance(value, str):
        return [t.strip() for t in value.split(',') if t.strip()]
    if not value:
        return []
    return list(value)


from ...compat import _sanitize_log_value

async def handle_memory_quality(server, arguments: dict) -> List[types.TextContent]:
    """Unified handler for quality management operations."""
    action = arguments.get("action")

    if not action:
        return [types.TextContent(type="text", text="Error: action parameter is required")]

    # Validate action
    valid_actions = [
        "rate", "get", "analyze", "maintain", "maintain_status", "rebuild_entities",
        "dismiss",
    ]
    if action not in valid_actions:
        return [types.TextContent(
            type="text",
            text=f"Error: Invalid action '{action}'. Must be one of: {', '.join(valid_actions)}"
        )]

    try:
        if action == "rebuild_entities":
            # Keep optional maintenance backends out of ordinary quality calls.
            from .entity_rebuild import handle_rebuild_entities  # inline import
            return await handle_rebuild_entities(server, arguments)

        # These take the arguments as they are.
        direct = {"maintain": handle_maintain, "dismiss": handle_dismiss}

        # Route to appropriate handler based on action
        if action == "rate":
            # Rate a memory
            content_hash = arguments.get("content_hash")
            if not content_hash:
                return [types.TextContent(type="text", text="Error: content_hash is required for 'rate' action")]

            return await handle_rate_memory(server, {
                "content_hash": content_hash,
                "rating": arguments.get("rating"),
                "feedback": arguments.get("feedback", "")
            })

        elif action == "get":
            # Get quality metrics
            content_hash = arguments.get("content_hash")
            if not content_hash:
                return [types.TextContent(type="text", text="Error: content_hash is required for 'get' action")]

            return await handle_get_memory_quality(server, {"content_hash": content_hash})

        elif action == "analyze":
            # Analyze quality distribution
            return await handle_analyze_quality_distribution(server, {
                "min_quality": arguments.get("min_quality", 0.0),
                "max_quality": arguments.get("max_quality", 1.0)
            })

        elif action in direct:
            return await direct[action](server, arguments)

        elif action == "maintain_status":
            return await handle_maintain_status()

        else:
            # Should never reach here due to validation above
            return [types.TextContent(type="text", text=f"Error: Unknown action '{action}'")]

    except Exception as e:
        error_msg = f"Error in memory_quality action '{_sanitize_log_value(action)}': {str(e)}"
        logger.error(
            "%s\n%s",
            _sanitize_log_value(error_msg),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=error_msg)]


async def handle_rate_memory(server, arguments: dict) -> List[types.TextContent]:
    """Handle manual quality rating for a memory."""
    try:
        content_hash = arguments.get("content_hash")
        rating = arguments.get("rating")
        feedback = arguments.get("feedback", "")

        if not content_hash:
            return [types.TextContent(type="text", text="Error: content_hash is required")]
        if rating is None:
            return [types.TextContent(type="text", text="Error: rating is required")]

        # Convert string rating to integer (support both string and integer for backwards compatibility)
        if isinstance(rating, str):
            try:
                rating = int(rating)
            except ValueError:
                return [types.TextContent(type="text", text="Error: rating must be '-1', '0', or '1'")]

        if rating not in [-1, 0, 1]:
            return [types.TextContent(type="text", text="Error: rating must be -1, 0, or 1")]

        # Initialize storage
        storage = await server._ensure_storage_initialized()

        # Retrieve the memory
        try:
            memory = await storage.get_by_hash(content_hash)
            if not memory:
                return [types.TextContent(type="text", text=f"Error: Memory not found with hash: {content_hash}")]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Error retrieving memory: {str(e)}")]

        # Update metadata with user rating
        memory.metadata['user_rating'] = rating
        memory.metadata['user_feedback'] = feedback
        memory.metadata['user_rating_timestamp'] = time.time()

        # Quality model split (#1312): keep computed_quality (machine) separate from
        # user_rating (human). Preserve any existing computed_quality (seed it from the
        # current quality_score the first time, so a pre-split memory keeps its machine
        # value), then materialize the effective quality_score from both origins.
        from ...quality.config import effective_quality
        computed = memory.metadata.get('computed_quality')
        if computed is None:
            computed = memory.metadata.get('quality_score', 0.5)
            memory.metadata['computed_quality'] = computed
        existing_score = memory.metadata.get('quality_score', 0.5)
        new_quality_score = effective_quality(computed=computed, user_rating=rating)
        memory.metadata['quality_score'] = new_quality_score

        # Track historical ratings (capped; rating_history is not codec-compressed
        # and can push metadata past the 9.5KB Cloudflare sync limit — #1312).
        rating_history = memory.metadata.get('rating_history', [])
        rating_history.append({
            'rating': rating,
            'feedback': feedback,
            'timestamp': time.time(),
            'old_score': existing_score,
            'new_score': new_quality_score
        })
        memory.metadata['rating_history'] = rating_history[-10:]  # Keep last 10 ratings

        # Update memory in storage - only pass quality-related fields
        try:
            quality_updates = {
                'quality_score': memory.metadata['quality_score'],
                'computed_quality': memory.metadata['computed_quality'],
                'user_rating': memory.metadata['user_rating'],
                'user_feedback': memory.metadata['user_feedback'],
                'user_rating_timestamp': memory.metadata['user_rating_timestamp'],
                'rating_history': memory.metadata['rating_history']
            }

            success, message = await storage.update_memory_metadata(
                content_hash=content_hash,
                updates={'metadata': quality_updates},
                preserve_timestamps=True
            )

            if not success:
                return [types.TextContent(type="text", text=f"Error updating memory: {message}")]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Error updating memory: {str(e)}")]

        # Format response
        rating_text = {-1: "thumbs down", 0: "neutral", 1: "thumbs up"}[rating]
        response = [
            f"✅ Memory rated successfully: {rating_text}",
            f"Content hash: {content_hash}",
            f"New quality score: {new_quality_score:.3f} (was {existing_score:.3f})",
        ]
        if feedback:
            response.append(f"Feedback: {feedback}")

        return [types.TextContent(type="text", text="\n".join(response))]

    except Exception as e:
        logger.error(
            "Error in rate_memory: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error rating memory: {str(e)}")]


async def handle_get_memory_quality(server, arguments: dict) -> List[types.TextContent]:
    """Handle request for quality metrics of a specific memory."""
    try:
        content_hash = arguments.get("content_hash")

        if not content_hash:
            return [types.TextContent(type="text", text="Error: content_hash is required")]

        # Initialize storage
        storage = await server._ensure_storage_initialized()

        # Retrieve the memory
        try:
            memory = await storage.get_by_hash(content_hash)
            if not memory:
                return [types.TextContent(type="text", text=f"Error: Memory not found with hash: {content_hash}")]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Error retrieving memory: {str(e)}")]

        # Extract quality metrics
        from datetime import datetime

        quality_data = {
            "content_hash": content_hash,
            "quality_score": memory.metadata.get('quality_score', 0.5),
            "quality_provider": memory.metadata.get('quality_provider', 'implicit'),
            "access_count": memory.metadata.get('access_count', 0),
            "last_accessed_at": memory.metadata.get('last_accessed_at'),
            "ai_scores": memory.metadata.get('ai_scores', []),
            "user_rating": memory.metadata.get('user_rating'),
            "user_feedback": memory.metadata.get('user_feedback'),
            "quality_components": memory.metadata.get('quality_components', {})
        }

        # Format as readable text
        response_lines = [
            f"🔍 Quality Metrics for Memory: {content_hash}",
            "",
            f"Quality Score: {quality_data['quality_score']:.3f} / 1.0",
            f"Quality Provider: {quality_data['quality_provider']}",
            f"Access Count: {quality_data['access_count']}",
        ]

        if quality_data['last_accessed_at']:
            dt = datetime.fromtimestamp(quality_data['last_accessed_at'])
            response_lines.append(f"Last Accessed: {dt.strftime('%Y-%m-%d %H:%M:%S')}")

        if quality_data['user_rating'] is not None:
            rating_text = {-1: "👎 thumbs down", 0: "😐 neutral", 1: "👍 thumbs up"}[quality_data['user_rating']]
            response_lines.append(f"User Rating: {rating_text}")
            if quality_data['user_feedback']:
                response_lines.append(f"User Feedback: {quality_data['user_feedback']}")

        if quality_data['ai_scores']:
            response_lines.append(f"\nAI Score History ({len(quality_data['ai_scores'])} evaluations):")
            for i, score_entry in enumerate(quality_data['ai_scores'][-5:], 1):  # Show last 5
                score = score_entry.get('score', 0.0)
                provider = score_entry.get('provider', 'unknown')
                response_lines.append(f"  {i}. {score:.3f} (provider: {provider})")

        # Add JSON representation for programmatic access
        response_lines.append("\n📊 Full JSON Data:")
        response_lines.append(json.dumps(quality_data, indent=2))

        return [types.TextContent(type="text", text="\n".join(response_lines))]

    except Exception as e:
        logger.error(
            "Error in get_memory_quality: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error getting memory quality: {str(e)}")]


async def handle_analyze_quality_distribution(server, arguments: dict) -> List[types.TextContent]:
    """Handle request for system-wide quality analytics."""
    try:
        from ...utils.quality_analytics import (
            QualityDistributionAnalyzer,
            QualityRankingProcessor,
            QualityReportFormatter
        )

        min_quality = arguments.get("min_quality", 0.0)
        max_quality = arguments.get("max_quality", 1.0)

        # Initialize storage
        storage = await server._ensure_storage_initialized()

        # Retrieve all memories
        try:
            all_memories = await storage.get_all_memories()
        except Exception as e:
            logger.error(
                "Error retrieving all memories: %s\n%s",
                _sanitize_log_value(e),
                _sanitize_log_value(traceback.format_exc()),
            )
            return [types.TextContent(type="text", text=f"Error: Unable to retrieve all memories from storage backend: {str(e)}")]

        if not all_memories:
            return [types.TextContent(type="text", text="No memories found in database")]

        # Analyze distribution
        analyzer = QualityDistributionAnalyzer(all_memories, min_quality, max_quality)
        stats = analyzer.get_statistics()

        if not stats:
            return [types.TextContent(
                type="text",
                text=f"No memories found with quality score between {min_quality} and {max_quality}"
            )]

        # Get provider breakdown
        provider_counts = analyzer.get_provider_breakdown()

        # Get top and bottom performers
        top_10, bottom_10 = QualityRankingProcessor.get_top_and_bottom(
            analyzer.filtered_memories,
            top_n=10
        )

        # Format report
        response_lines = QualityReportFormatter.format_distribution_report(
            total_memories=stats["total_memories"],
            average_score=stats["average_score"],
            high_quality=stats["high_quality"],
            medium_quality=stats["medium_quality"],
            low_quality=stats["low_quality"],
            provider_counts=provider_counts,
            top_10=top_10,
            bottom_10=bottom_10,
            min_quality=min_quality,
            max_quality=max_quality
        )

        return [types.TextContent(type="text", text="\n".join(response_lines))]

    except Exception as e:
        logger.error(
            "Error in analyze_quality_distribution: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error analyzing quality distribution: {str(e)}")]


# =============================================================================
# Maintenance orchestrator (memory_quality action="maintain")
# =============================================================================

_last_maintain_run: Dict[str, Any] = {}


async def handle_maintain_status() -> List[types.TextContent]:
    """Return stats from the last maintain run.

    Note: state is held in-process memory and resets on server restart.
    """
    if not _last_maintain_run:
        return [types.TextContent(type="text", text=json.dumps({"status": "never_run"}))]
    return [types.TextContent(type="text", text=json.dumps(_last_maintain_run, indent=2, default=str))]


async def _auto_resolve(storage, winner_hash: str, loser_hash: str) -> Tuple[bool, str]:
    """Resolve a listed pair unless it was closed meanwhile. Returns the action."""
    ok, msg = await storage.resolve_conflict(winner_hash, loser_hash, only_if_open=True)
    if ok:
        return True, "auto_resolved"
    if msg == CONFLICT_CHANGED:
        return False, "skipped_conflict_changed"
    return False, f"resolve_failed: {msg}"


async def handle_maintain(server, arguments: dict) -> List[types.TextContent]:
    """
    One-shot maintenance cycle: conflicts → stale → quality.

    dry_run=true (default): report only, no mutations.
    """
    global _last_maintain_run
    dry_run = arguments.get("dry_run", True)

    storage = await server._ensure_storage_initialized()
    config = {
        "stale_days": MAINTAIN_STALE_DAYS,
        "auto_resolve": MAINTAIN_AUTO_RESOLVE,
        "auto_resolve_threshold": MAINTAIN_AUTO_RESOLVE_THRESHOLD,
        "auto_resolve_age_days": MAINTAIN_AUTO_RESOLVE_AGE_DAYS,
    }
    start = time.time()
    report: Dict[str, Any] = {
        "action": "maintain",
        "dry_run": dry_run,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "steps": {},
        "errors": [],
    }

    # Step 1: Conflict detection + optional auto-resolve
    try:
        conflicts = await storage.get_conflicts()
        resolved = 0
        skipped = 0
        conflict_details = []
        for c in conflicts:
            detail = {
                "hash_a": c["hash_a"],
                "hash_b": c["hash_b"],
                "similarity": round(c.get("similarity", 0), 3),
            }
            can_resolve = (
                config["auto_resolve"]
                and not dry_run
                and c.get("similarity", 0) >= config["auto_resolve_threshold"]
            )
            if can_resolve:
                # Two-signal guard: fetch both memories to check type + age
                mem_a = await storage.get_by_hash(c["hash_a"])
                mem_b = await storage.get_by_hash(c["hash_b"])
                if not mem_a or not mem_b:
                    skipped += 1
                    detail["action"] = "skipped_missing_memory"
                    conflict_details.append(detail)
                    continue

                # Guard 1: same memory_type required
                if (mem_a.memory_type or "") != (mem_b.memory_type or ""):
                    skipped += 1
                    detail["action"] = "skipped_type_mismatch"
                    conflict_details.append(detail)
                    continue

                # Guard 2: age delta must exceed threshold
                ts_a = mem_a.created_at or 0
                ts_b = mem_b.created_at or 0
                age_delta_days = abs(ts_a - ts_b) / 86400
                if age_delta_days < config["auto_resolve_age_days"]:
                    skipped += 1
                    detail["action"] = "skipped_age_too_close"
                    conflict_details.append(detail)
                    continue

                # Newer-wins: the memory with the higher created_at is the winner
                if ts_a >= ts_b:
                    winner_hash, loser_hash = c["hash_a"], c["hash_b"]
                else:
                    winner_hash, loser_hash = c["hash_b"], c["hash_a"]

                ok, detail["action"] = await _auto_resolve(
                    storage, winner_hash, loser_hash
                )
                if ok:
                    resolved += 1
                    detail["winner"] = winner_hash
                else:
                    skipped += 1
            else:
                skipped += 1
                detail["action"] = "skipped" if dry_run else "below_threshold"
            conflict_details.append(detail)
        report["steps"]["conflicts"] = {
            "total": len(conflicts),
            "auto_resolved": resolved,
            "skipped": skipped,
            "details": conflict_details[:20],
        }
    except Exception as e:
        report["errors"].append(f"conflicts: {e}")
        report["steps"]["conflicts"] = {"error": str(e)}

    # Step 1b: clear conflict:unresolved tags whose conflict is gone (#1840). After
    # auto-resolve, and guarded on its own so a failure keeps the totals above.
    try:
        stale_tags = await storage.reconcile_conflict_tags(dry_run=dry_run)
    except Exception as e:
        report["errors"].append(f"conflict_tags: {e}")
        stale_tags = {"error": str(e)}
    report["steps"].setdefault("conflicts", {})["stale_tags"] = stale_tags

    # Step 2: Stale memory detection
    try:
        stale_count = await storage.count_all_memories(stale_days=config["stale_days"])
        report["steps"]["stale"] = {
            "stale_days_threshold": config["stale_days"],
            "stale_count": stale_count,
        }
    except Exception as e:
        report["errors"].append(f"stale: {e}")
        report["steps"]["stale"] = {"error": str(e)}

    # Step 3: Quality snapshot
    try:
        all_memories = await storage.get_all_memories()
        if all_memories:
            scores = [m.quality_score for m in all_memories]
            if scores:
                avg = sum(scores) / len(scores)
                report["steps"]["quality"] = {
                    "total_scored": len(scores),
                    "average_score": round(avg, 3),
                    "high_quality": sum(1 for s in scores if s >= 0.7),
                    "medium_quality": sum(1 for s in scores if 0.5 <= s < 0.7),
                    "low_quality": sum(1 for s in scores if s < 0.5),
                }
            else:
                report["steps"]["quality"] = {"total_scored": 0, "message": "no quality scores available"}
        else:
            report["steps"]["quality"] = {"total_scored": 0, "message": "no memories"}
    except Exception as e:
        report["errors"].append(f"quality: {e}")
        report["steps"]["quality"] = {"error": str(e)}

    # Pre-fetch memories once; shared by Steps 4 and 5 to avoid duplicate DB calls.
    # Fallback guards against stale sys.modules cache when server runs across upgrades.
    try:
        from ...config import MAINTAIN_SCAN_LIMIT, MCP_INSIGHT_CARDS_ENABLED
    except ImportError:
        import os  # inline import: only needed on the config-import fallback path
        # Fallback: MCP_MAINTAIN_SCAN_LIMIT limits items scanned to prevent memory exhaustion.
        # High values risk performance degradation; 0 means unlimited.
        raw_limit = os.environ.get('MCP_MAINTAIN_SCAN_LIMIT', '2000') or '2000'
        try:
            MAINTAIN_SCAN_LIMIT = int(raw_limit)
        except ValueError:
            MAINTAIN_SCAN_LIMIT = 2000
        MCP_INSIGHT_CARDS_ENABLED = os.environ.get('MCP_INSIGHT_CARDS_ENABLED', '').lower() in ('1', 'true', 'yes')
    _all_mems = await storage.get_all_memories()
    _scan_slice = _all_mems if MAINTAIN_SCAN_LIMIT == 0 else _all_mems[:MAINTAIN_SCAN_LIMIT]

    # Step 4: Batch entity extraction
    try:
        from mcp_memory_service.reasoning.entities import EntityExtractor
        from .graph import get_graph_storage

        extractor = EntityExtractor(
            domain_extractors=EntityExtractor.get_domain_extractors()
        )
        total_entities = 0
        linked = 0

        graph = await get_graph_storage() if not dry_run else None

        for mem in _scan_slice:
            content = mem.content if hasattr(mem, 'content') else ""
            metadata = mem.metadata if hasattr(mem, 'metadata') else {}
            if isinstance(metadata, str):
                import json as _json
                try:
                    metadata = _json.loads(metadata)
                except Exception:
                    metadata = {}

            # `tags` is a top-level Memory attribute; `metadata` is the separate
            # custom-key dict and is empty on a normally-stored memory. Passing
            # metadata alone left the extractor's metadata-tag branch dead, so
            # every tag entity was silently dropped (Issue #218). Merge rather
            # than substitute: a caller-supplied metadata["tags"] stays valid.
            # Both sides can arrive as a comma-separated string, so normalize
            # each before unpacking — see _as_tag_list and Issue #253.
            merged_tags = list(dict.fromkeys([
                *_as_tag_list(metadata.get('tags')),
                *_as_tag_list(getattr(mem, 'tags', None)),
            ]))
            extraction_input = {**metadata, 'tags': merged_tags} if merged_tags else metadata

            entities = extractor.extract_entities(content, extraction_input)
            total_entities += len(entities)

            if graph:
                for ent in entities:
                    try:
                        await graph.store_entity_link(
                            mem.content_hash, ent.name, ent.entity_type
                        )
                        linked += 1
                    except Exception:
                        pass

        scanned = len(_scan_slice)
        if dry_run:
            report["steps"]["entities"] = {
                "skipped_dry_run": True,
                "memories_scanned": scanned,
                "entities_found": total_entities,
            }
        else:
            report["steps"]["entities"] = {
                "memories_scanned": scanned,
                "entities_found": total_entities,
                "links_stored": linked,
            }
    except Exception as e:
        report["errors"].append(f"entities: {e}")
        report["steps"]["entities"] = {"error": str(e)}

    # Step 5: Insight Cards generation (opt-in)
    if MCP_INSIGHT_CARDS_ENABLED:
        try:
            from ...consolidation.insights import InsightGenerator, store_insights

            mem_dicts = []
            for m in _scan_slice:
                mem_dicts.append({
                    "content_hash": m.content_hash,
                    "tags": m.tags if isinstance(m.tags, list) else [t.strip() for t in (m.tags or "").split(",") if t.strip()],
                    "memory_type": m.memory_type,
                    "created_at": m.created_at,
                })

            generator = InsightGenerator()
            insights = generator.generate_insights(mem_dicts, [])

            if dry_run:
                report["steps"]["insights"] = {
                    "skipped_dry_run": True,
                    "candidates": len(insights),
                    "types": {t: sum(1 for i in insights if i.insight_type == t) for t in ("pattern", "trend", "gap")},
                }
            else:
                from .graph import get_graph_storage
                insight_graph = await get_graph_storage()
                stored = await store_insights(insights, storage, graph=insight_graph)
                report["steps"]["insights"] = {
                    "generated": len(insights),
                    "stored": len(stored),
                    "types": {t: sum(1 for i in insights if i.insight_type == t) for t in ("pattern", "trend", "gap")},
                }
        except Exception as e:
            report["errors"].append(f"insights: {e}")
            report["steps"]["insights"] = {"error": str(e)}
    else:
        report["steps"]["insights"] = {"skipped": True, "reason": "MCP_INSIGHT_CARDS_ENABLED=false"}

    # Step 6: Temporal Contradiction Detection (opt-in)
    from mcp_memory_service.consolidation.contradictions import detect_contradictions, CONTRADICTION_ENABLED
    if CONTRADICTION_ENABLED:
        try:
            from .graph import get_graph_storage
            contradiction_graph = await get_graph_storage() if not dry_run else None
            contradiction_result = await detect_contradictions(
                storage, dry_run=dry_run, graph=contradiction_graph
            )
            report["steps"]["contradictions"] = contradiction_result
        except Exception as e:
            report["steps"]["contradictions"] = {"error": str(e)}
    else:
        report["steps"]["contradictions"] = {"skipped": True, "reason": "MCP_CONTRADICTION_DETECTION_ENABLED=false"}

    elapsed = round(time.time() - start, 2)
    report["elapsed_seconds"] = elapsed
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    report["success"] = len(report["errors"]) == 0

    _last_maintain_run = report
    return [types.TextContent(type="text", text=json.dumps(report, indent=2, default=str))]


# =============================================================================
# Conflict Detection & Resolution Handlers
# =============================================================================


async def handle_memory_conflicts(server, arguments: dict) -> List[types.TextContent]:
    """List unresolved memory conflicts."""
    await server._ensure_storage_initialized()
    conflicts = await server.storage.get_conflicts()
    if not conflicts:
        return [types.TextContent(type="text", text="No unresolved conflicts found.")]

    lines = [f"Found {len(conflicts)} conflict(s):\n"]
    for c in conflicts:
        # Full hashes: resolve and dismiss match them exactly.
        lines.append(f"- {c['hash_a']} vs {c['hash_b']} "
                     f"(similarity: {c['similarity']:.2f}, divergence: {c.get('divergence', '?')})")
        lines.append(f"  A: {c['content_a'][:100]}")
        lines.append(f"  B: {c['content_b'][:100]}")
    return [types.TextContent(type="text", text="\n".join(lines))]


async def handle_memory_resolve(server, arguments: dict) -> List[types.TextContent]:
    """Resolve a memory conflict. Accepts single pair or batch (hashes list)."""
    await server._ensure_storage_initialized()

    # Batch mode: list of {winner_hash, loser_hash} dicts
    hashes = arguments.get("hashes")
    if hashes and isinstance(hashes, list):
        results = []
        for pair in hashes:
            w = pair.get("winner_hash", "")
            l = pair.get("loser_hash", "")
            if w and l:
                ok, msg = await server.storage.resolve_conflict(w, l)
                results.append(msg)
        return [types.TextContent(type="text", text=f"Resolved {len(results)} conflict(s):\n" + "\n".join(results))]

    # Single mode (backward compat)
    winner = arguments.get("winner_hash", "")
    loser = arguments.get("loser_hash", "")
    if not winner or not loser:
        return [types.TextContent(type="text", text="Error: winner_hash and loser_hash required (or pass hashes list for batch)")]

    ok, msg = await server.storage.resolve_conflict(winner, loser)
    return [types.TextContent(type="text", text=msg)]


async def handle_dismiss(server, arguments: dict) -> List[types.TextContent]:
    """Dismiss a conflict that is not a contradiction; both memories stay current."""
    # The flag is for maintain and rebuild_entities. The schema default is true, so
    # a client that fills in defaults needs to know which value to send.
    if arguments.get("dry_run"):
        text = (
            "Error: dismiss has no dry run. Nothing was changed. "
            "Call it with dry_run=false to dismiss."
        )
        return [types.TextContent(type="text", text=text)]
    hash_a = arguments.get("hash_a", "")
    hash_b = arguments.get("hash_b", "")
    if not hash_a or not hash_b:
        text = "Error: hash_a and hash_b required"
        return [types.TextContent(type="text", text=text)]

    await server._ensure_storage_initialized()
    _, msg = await server.storage.dismiss_conflict(hash_a, hash_b)
    return [types.TextContent(type="text", text=msg)]
