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

"""Main dream-inspired consolidation orchestrator."""

import inspect
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Sequence, Tuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
import asyncio
import logging
import time
import traceback

from .base import ConsolidationConfig, ConsolidationReport, ConsolidationError
from .decay import ExponentialDecayCalculator, RelevanceScore
from .associations import CreativeAssociationEngine
from .clustering import SemanticClusteringEngine
from .compression import SemanticCompressionEngine
from .forgetting import ControlledForgettingEngine
from .health import ConsolidationHealthMonitor
from ..models.memory import Memory, MemoryQueryResult
from ..storage.graph import GraphStorage
from ..config import (
    GRAPH_STORAGE_MODE,
    CONSOLIDATION_AUTO_SUPERSEDE,
    CONSOLIDATION_STORE_ASSOCIATIONS,
    TYPED_EDGES_ENABLED,
)
from .relationship_inference import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_TYPED_CONFIDENCE,
    DEFAULT_MIN_TYPED_SIMILARITY,
    RelationshipInferenceEngine,
    apply_review_band,
)
from ..models.ontology import RUN_LOG_TYPE
from ..models.origin import CONSOLIDATION, ORIGIN_KEY
from .run_log import build_run_log, store_run_log
from .run_tracker import RunTracker, read_last_run_at
from ..compat import _sanitize_log_value
from ..utils.time_parser import memory_statement_time

logger = logging.getLogger(__name__)

# Lifecycle events a run announces through the consolidator's notifier (#2011).
# Every announced start is followed by exactly one CONSOLIDATION_COMPLETED with
# the same run_id; CONSOLIDATION_PHASE is sent when a phase that runs starts.
CONSOLIDATION_STARTED = "consolidation_started"
CONSOLIDATION_PHASE = "consolidation_phase"
CONSOLIDATION_COMPLETED = "consolidation_completed"

# Receives (event_type, data). The consolidator awaits it and swallows its errors.
ConsolidationNotifier = Callable[[str, Dict[str, Any]], Awaitable[None]]

# Deadline for storing a run log and pruning old ones (#2097). It also runs
# when a timeout cancels the run, where a remote backend's retries would
# otherwise hold the caller for minutes.
RUN_LOG_TIMEOUT_SECONDS = 5.0

# Most memories a dry run lists per phase; the phase's total is given alongside (#2271).
DRY_RUN_HASH_LIMIT = 100


def _said_at(memory: Memory) -> float:
    """When a memory was said (see memory_statement_time), 0.0 if unknown (#1858)."""
    return memory_statement_time(memory) or 0.0


def _supersede_pair(source: Memory, target: Memory) -> Tuple[str, str]:
    """``(newer_hash, older_hash)`` for a contradicts pair; a tie keeps the source.

    Ordered by statement time, not ingest time: a session harvested late must not
    win against what was said after it (#1858).
    """
    if _said_at(source) >= _said_at(target):
        return source.content_hash, target.content_hash
    return target.content_hash, source.content_hash


# Protocol for storage backend interface
class StorageProtocol(Protocol):
    async def get_all_memories(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        store: Optional[str] = "default",
    ) -> List[Memory]: pass
    async def get_memories_by_time_range(
        self,
        start_time: float,
        end_time: float,
        include_embeddings: bool = False,
        store: Optional[str] = None,
    ) -> List[Memory]:
        pass

    async def get_by_hash(self, content_hash: str) -> Optional[Memory]:
        pass

    async def count_all_memories(
        self,
        memory_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        stale_days: Optional[int] = None,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
    ) -> int:
        pass

    async def search_by_tag(
        self, tags: List[str], time_start: Optional[float] = None
    ) -> List[Memory]:
        pass

    async def store(
        self, memory: Memory, skip_semantic_dedup: bool = False
    ) -> Tuple[bool, str]:
        pass

    async def store_batch(self, memories: List[Memory]) -> List[Tuple[bool, str]]:
        pass

    async def retrieve(
        self,
        query: str,
        n_results: int = 5,
        tags: Optional[List[str]] = None,
        min_confidence: float = 0.0,
        include_superseded: bool = False,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> List[MemoryQueryResult]:
        pass

    async def search_memories(
        self,
        query: Optional[str] = None,
        mode: str = "semantic",
        time_expr: Optional[str] = None,
        after: Optional[str] = None,
        before: Optional[str] = None,
        tags: Optional[List[str]] = None,
        tag_match: str = "any",
        quality_boost: float = 0.0,
        limit: int = 10,
        include_debug: bool = False,
        include_superseded: bool = False,
        ranking_weights: Optional[Dict[str, float]] = None,
        store: Optional[str] = "default",
        agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        pass

    async def update_memory(self, memory: Memory) -> bool:
        pass

    async def update_memories_batch(
        self, memories: List[Memory], preserve_timestamps: bool = False
    ) -> List[bool]:
        pass

    async def update_memory_metadata(
        self,
        content_hash: str,
        updates: Dict[str, Any],
        preserve_timestamps: bool = True,
    ) -> Tuple[bool, str]:
        pass

    async def partial_references(
        self, hashes: set[str], store: Optional[str]
    ) -> list[dict]:
        """Return outgoing partial corrections, or none without graph support."""
        pass

    async def mark_superseded_batch(self, pairs: List[Tuple[str, str]]) -> int:
        pass

    async def get_stats(self) -> Dict[str, Any]:
        pass

    async def delete_memory(self, content_hash: str) -> bool:
        pass

    async def delete(self, content_hash: str) -> Tuple[bool, str]:
        pass

    async def get_memory_connections(self) -> Dict[str, int]:
        pass

    async def get_access_patterns(
        self, content_hashes: Optional[Sequence[str]] = None
    ) -> Dict[str, datetime]:
        pass


class SyncPauseContext:
    """Context manager for pausing/resuming hybrid backend sync."""

    def __init__(self, storage, logger):
        self.storage = storage
        self.logger = logger
        self.is_hybrid = hasattr(storage, "pause_sync") and hasattr(
            storage, "resume_sync"
        )
        self.sync_paused = False

    async def __aenter__(self):
        if self.is_hybrid:
            self.logger.info("Pausing hybrid backend sync during consolidation")
            result = await self.storage.pause_sync(owner=self)
            self.sync_paused = result["success"]
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.sync_paused:
            try:
                self.logger.info("Resuming hybrid backend sync after consolidation")
                await self.storage.resume_sync(owner=self)
            except Exception as e:
                self.logger.error(
                    "Failed to resume sync: %s\n%s",
                    _sanitize_log_value(e),
                    _sanitize_log_value(traceback.format_exc()),
                )


def check_horizon_requirements(
    time_horizon: str, phase_name: str, enabled_phases: Dict[str, List[str]]
) -> bool:
    """Check if a consolidation phase should run for the given horizon.

    Args:
        time_horizon: Current time horizon (daily, weekly, etc.)
        phase_name: Phase identifier (clustering, associations, etc.)
        enabled_phases: Dict mapping phase names to applicable horizons

    Returns:
        bool: True if phase should run
    """
    applicable_horizons = enabled_phases.get(phase_name, [])
    return time_horizon in applicable_horizons


# Horizon configuration.
#
# `window` is how far back a horizon reaches: a run considers memories created
# within the last `window`, which is what the `memory_consolidate` tool
# description promises for every horizon. `incremental` carries a window too,
# but only as the bootstrap span for its first run -- afterwards it advances a
# cursor from the last recorded run.
HORIZON_CONFIGS = {
    "daily": {"window": timedelta(days=1)},
    "weekly": {"window": timedelta(days=7)},
    "monthly": {"window": timedelta(days=30)},
    "quarterly": {"window": timedelta(days=90)},
    "yearly": {"window": timedelta(days=365)},
    "incremental": {"window": timedelta(days=1)},
}


class DreamInspiredConsolidator:
    """
    Main consolidation engine with biologically-inspired processing.

    Orchestrates the full consolidation pipeline including:
    - Exponential decay scoring
    - Creative association discovery
    - Semantic clustering and compression
    - Controlled forgetting with archival
    """

    # Phase enablement configuration
    ENABLED_PHASES = {
        "clustering": ["weekly", "monthly", "quarterly", "incremental"],
        "associations": ["weekly", "monthly", "incremental"],
        "compression": ["weekly", "monthly", "quarterly", "incremental"],
        "forgetting": ["monthly", "quarterly", "yearly"],
    }

    def __init__(
        self,
        storage: StorageProtocol,
        config: ConsolidationConfig,
        notifier: Optional[ConsolidationNotifier] = None,
    ):
        self.storage = storage
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.plugin_registry = None  # Set externally to fire on_consolidate hook
        # Lifecycle events (#2011). None is a no-op; the web application wires
        # it to SSE, so this module does not depend on web.sse.
        self.notifier: Optional[ConsolidationNotifier] = notifier

        # Initialize component engines
        self.decay_calculator = ExponentialDecayCalculator(config)
        self.association_engine = CreativeAssociationEngine(config)
        self.clustering_engine = SemanticClusteringEngine(config)
        self.compression_engine = SemanticCompressionEngine(config)
        self.forgetting_engine = ControlledForgettingEngine(config)
        self.relationship_inference = RelationshipInferenceEngine(
            min_confidence=DEFAULT_MIN_CONFIDENCE,
            min_typed_confidence=DEFAULT_MIN_TYPED_CONFIDENCE,
            min_typed_similarity=DEFAULT_MIN_TYPED_SIMILARITY,
            typed_edges_enabled=TYPED_EDGES_ENABLED,
        )

        # Initialize health monitoring (pass self so checks inspect live components)
        self.health_monitor = ConsolidationHealthMonitor(config, consolidator=self)

        # Initialize run tracker for incremental consolidation
        self.run_tracker: Optional[RunTracker] = None

        # Graph storage initialized lazily in consolidate() to avoid
        # blocking I/O in __init__ (Milvus backend needs async init).
        self.graph_storage = None
        self._graph_storage_initialized = False
        self._graph_storage_lock = asyncio.Lock()

        # Performance tracking
        self.last_consolidation_times = {}
        self.consolidation_stats = {
            "total_runs": 0,
            "successful_runs": 0,
            "total_memories_processed": 0,
            "total_associations_created": 0,
            "total_clusters_created": 0,
            "total_memories_compressed": 0,
            "total_memories_archived": 0,
        }

    async def _init_graph_storage(self) -> None:
        """Initialize graph storage with appropriate backend.

        Supports SQLite-vec, Hybrid (via SQLite primary), and Milvus backends.
        Cloudflare-only backend does not support graph storage.
        """
        try:
            # Try to get db_path from storage backend
            # Hybrid backend: storage.primary.db_path
            # SQLite-vec backend: storage.db_path
            if hasattr(self.storage, "primary") and hasattr(
                self.storage.primary, "db_path"
            ):
                # Hybrid backend
                db_path = self.storage.primary.db_path
                self.graph_storage = GraphStorage(db_path)
                self.logger.info(
                    "Initialized GraphStorage with hybrid backend: %s",
                    _sanitize_log_value(db_path),
                )
            elif hasattr(self.storage, "db_path"):
                # SQLite-vec backend
                db_path = self.storage.db_path
                self.graph_storage = GraphStorage(db_path)
                self.logger.info(
                    "Initialized GraphStorage with SQLite backend: %s",
                    _sanitize_log_value(db_path),
                )
            elif hasattr(self.storage, "uri") and hasattr(self.storage, "collection_name"):
                # Milvus backend — use MilvusGraphStorage with async init
                try:
                    from ..storage.milvus_graph import MilvusGraphStorage
                    self.graph_storage = MilvusGraphStorage(
                        uri=self.storage.uri,
                        token=getattr(self.storage, "token", None),
                        collection_name=self.storage.collection_name,
                    )
                    await self.graph_storage.initialize()
                    self.logger.info(
                        "Initialized MilvusGraphStorage for consolidation "
                        "(uri=%s, collection=%s)",
                        self.storage.uri,
                        self.graph_storage.collection_name,
                    )
                except ImportError:
                    self.logger.warning(
                        "pymilvus not available, graph storage disabled for Milvus backend"
                    )
                    self.graph_storage = None
                    return
            else:
                # Cloudflare-only or unsupported backend
                self.logger.warning(
                    "Storage backend does not support graph storage (no db_path or uri)"
                )
                self.graph_storage = None
                return

            self.logger.info("Graph storage mode: %s", GRAPH_STORAGE_MODE)

        except Exception as e:
            self.logger.warning("Failed to initialize graph storage: %s", _sanitize_log_value(e))
            self.graph_storage = None

    def _resolve_tracker_db_path(self) -> Optional[Path]:
        """Resolve path for the run tracker SQLite DB (next to main memory DB).

        The tracker is always SQLite regardless of the memory backend — it only
        records run watermarks. Returning None disables it, which silently
        pins incremental consolidation to its 24h bootstrap window forever, so
        every backend needs a resolvable location.
        """
        db_path = None
        if hasattr(self.storage, "primary") and hasattr(self.storage.primary, "db_path"):
            db_path = getattr(self.storage.primary, "db_path", None)
        if not isinstance(db_path, (str, Path)) and hasattr(self.storage, "db_path"):
            db_path = getattr(self.storage, "db_path", None)
        if isinstance(db_path, (str, Path)):
            return Path(db_path).parent / "consolidation_runs.db"

        # Milvus Lite: co-locate with the local Milvus file.
        lite_path = getattr(self.storage, "lite_db_path", None)
        if isinstance(lite_path, (str, Path)):
            return Path(lite_path).parent / "consolidation_runs.db"

        # Remote backends (Milvus server, Zilliz, Cloudflare) have no local
        # data file — fall back to the configured base directory so the
        # watermark still persists across runs.
        try:
            from ..config import BASE_DIR
            if BASE_DIR:
                return Path(BASE_DIR) / "consolidation_runs.db"
        except Exception:  # noqa: BLE001
            self.logger.debug("BASE_DIR unavailable for consolidation run tracker")
        return None

    async def consolidate(
        self, time_horizon: str, trigger: str = "manual", **kwargs
    ) -> ConsolidationReport:
        """
        Run full consolidation pipeline for given time horizon.

        Args:
            time_horizon: 'daily', 'weekly', 'monthly', 'quarterly', 'yearly'
            trigger: 'scheduled' or 'manual', recorded in the run log
            **kwargs: Additional parameters for consolidation

        Returns:
            ConsolidationReport with results and performance metrics
        """
        start_time = datetime.now()
        report = ConsolidationReport(
            time_horizon=time_horizon,
            start_time=start_time,
            end_time=start_time,  # Will be updated at the end
            memories_processed=0,
        )

        is_incremental = time_horizon == "incremental"
        # Set once the start is announced; the finally block then owes exactly
        # one completion. A run rejected by the incremental guard announces
        # neither, so it cannot end the run that holds the slot (#2011).
        run_id: Optional[str] = None
        succeeded = False

        try:
            self.logger.info(
                "Starting %s consolidation - this may take several minutes depending on memory count...",
                _sanitize_log_value(time_horizon)
            )

            # Incremental: initialize run_tracker, concurrency guard, timeout
            if await self._acquire_incremental_slot(time_horizon):
                self.logger.info("Incremental consolidation already in flight, skipping")
                return self._finalize_report(report, ["Skipped: concurrent run in flight"])

            run_id = uuid.uuid4().hex
            await self._notify(
                CONSOLIDATION_STARTED,
                {"run_id": run_id, "time_horizon": time_horizon},
            )

            await self._ensure_graph_storage()

            # Use context manager for sync pause/resume
            async with SyncPauseContext(self.storage, self.logger):
                report = await self._run_consolidation_pass(
                    report, time_horizon, is_incremental, run_id=run_id, **kwargs
                )
            succeeded = not report.errors
            return report

        except ConsolidationError as e:
            # Re-raise configuration and validation errors
            self.logger.error(
                "Configuration error during %s consolidation: %s",
                _sanitize_log_value(time_horizon), _sanitize_log_value(e)
            )
            self.health_monitor.record_error(
                "consolidator", e, {"time_horizon": time_horizon}
            )
            report.errors.append(str(e))
            raise
        except Exception as e:
            self.logger.error("Error during %s consolidation: %s", _sanitize_log_value(time_horizon), _sanitize_log_value(e))
            self.health_monitor.record_error(
                "consolidator", e, {"time_horizon": time_horizon}
            )
            return self._finalize_report(report, [str(e)])
        except asyncio.CancelledError:
            report.errors.append("Cancelled")
            raise
        finally:
            if is_incremental and self.run_tracker:
                self.run_tracker.release("incremental")
            if run_id is not None:
                # Also reached on cancellation (a timeout around this call),
                # where succeeded is still False.
                try:
                    await self._log_run(report, run_id, trigger, succeeded)
                finally:
                    await self._notify(
                        CONSOLIDATION_COMPLETED,
                        {
                            "run_id": run_id,
                            "time_horizon": time_horizon,
                            "success": succeeded,
                        },
                    )

    async def _log_run(
        self, report: ConsolidationReport, run_id: str, trigger: str, succeeded: bool
    ) -> None:
        """Store the run as a run log memory; its failure never fails the run (#2097).

        Incremental runs that found nothing to do are not logged.
        """
        nothing_done = succeeded and not report.memories_processed
        if report.time_horizon == "incremental" and nothing_done:
            return
        try:
            run_log = build_run_log(report, run_id, trigger, succeeded)
            await asyncio.wait_for(
                store_run_log(self.storage, run_log, self.config.run_log_keep),
                timeout=RUN_LOG_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            self.logger.warning(
                "Failed to store consolidation run log: %s", _sanitize_log_value(exc)
            )

    async def _notify(self, event_type: str, data: Dict[str, Any]) -> None:
        """Hand one lifecycle event to the notifier; its failure never fails the run."""
        if self.notifier is None:
            return
        try:
            await self.notifier(event_type, data)
        except Exception as exc:
            self.logger.debug(
                "Consolidation notifier failed on %s: %s",
                event_type, _sanitize_log_value(exc),
            )

    async def _announce_phase(
        self, run_id: Optional[str], time_horizon: str, phase: str
    ) -> None:
        """Announce that *phase* starts. Nothing outside a run started by consolidate()."""
        if run_id is None:
            return
        await self._notify(
            CONSOLIDATION_PHASE,
            {"run_id": run_id, "time_horizon": time_horizon, "phase": phase},
        )

    async def _run_relevance_phase(
        self, memories: List[Memory], time_horizon: str, run_id: Optional[str] = None
    ) -> List[RelevanceScore]:
        """Phase 1/6: score memories by relevance and persist the scores.

        Skipped when decay is disabled (#1354). The flag is checked here rather
        than in :meth:`_run_phase_schedule` to keep that method's complexity down.
        """
        if not self.config.decay_enabled:
            self.logger.info("Decay disabled, skipping Phase 1/6 (relevance scoring)")
            return []
        await self._announce_phase(run_id, time_horizon, "relevance")
        self.logger.info(
            "📊 Phase 1/6: Calculating relevance scores for %s memories...",
            len(memories),
        )
        performance_start = time.time()
        relevance_scores = await self._update_relevance_scores(
            memories, time_horizon
        )
        self.logger.info(
            "✓ Relevance scoring completed in %.1fs",
            time.time() - performance_start,
        )
        return relevance_scores

    async def _run_clustering_phase(
        self, memories: List[Memory], time_horizon: str, run_id: Optional[str] = None
    ) -> List:
        """Phase 2/6: cluster memories by semantic similarity."""
        await self._announce_phase(run_id, time_horizon, "clustering")
        self.logger.info("🔗 Phase 2/6: Clustering memories by semantic similarity...")
        performance_start = time.time()
        clusters = await self.clustering_engine.process(memories)
        self.logger.info(
            "✓ Clustering completed in %.1fs, created %s clusters",
            time.time() - performance_start,
            len(clusters),
        )
        return clusters

    async def _run_associations_phase(
        self, memories: List[Memory], time_horizon: str, run_id: Optional[str] = None
    ) -> List:
        """Phase 3/6: discover and store creative associations."""
        await self._announce_phase(run_id, time_horizon, "associations")
        self.logger.info("🧠 Phase 3/6: Discovering creative associations...")
        performance_start = time.time()
        existing_associations = await self._get_existing_associations()
        associations = await self.association_engine.process(
            memories, existing_associations=existing_associations
        )
        self.logger.info(
            "✓ Association discovery completed in %.1fs, found %s associations",
            time.time() - performance_start,
            len(associations),
        )
        await self._store_associations(associations)
        return associations

    async def _run_compression_phase(
        self,
        clusters: List,
        memories: List[Memory],
        time_horizon: str,
        run_id: Optional[str] = None,
    ) -> List:
        """Phase 4/6: compress clusters and store compressed results."""
        await self._announce_phase(run_id, time_horizon, "compression")
        self.logger.info("🗜️ Phase 4/6: Compressing memory clusters...")
        performance_start = time.time()
        compression_results = await self.compression_engine.process(
            clusters, memories
        )
        self.logger.info(
            "✓ Compression completed in %.1fs, compressed %s clusters",
            time.time() - performance_start,
            len(compression_results),
        )
        await self._handle_compression_results(compression_results)
        return compression_results

    async def _run_consolidation_pass(
        self,
        report: ConsolidationReport,
        time_horizon: str,
        is_incremental: bool,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> ConsolidationReport:
        """Run one full pipeline pass inside the sync-pause context."""
        memories = await self._get_memories_for_horizon(time_horizon, **kwargs)
        report.memories_processed = len(memories)

        if not memories:
            self.logger.info(
                "No memories to process for %s consolidation",
                _sanitize_log_value(time_horizon)
            )
            # Record run even on 0 memories to advance timestamp
            if is_incremental and self.run_tracker:
                await self.run_tracker.record_run("incremental", 0)
            return self._finalize_report(report, [])

        self.logger.info("✓ Found %s memories to process", len(memories))

        # 2-6. Run the conditional consolidation phases
        await self._run_phase_schedule(memories, time_horizon, report, run_id=run_id)

        return await self._finalize_consolidation(
            report, memories, is_incremental, run_id=run_id
        )

    async def _acquire_incremental_slot(self, time_horizon: str) -> bool:
        """Initialize the run tracker and acquire the incremental slot.

        Returns True when the run should be skipped (another run is in flight).
        """
        if time_horizon != "incremental":
            return False
        if self.run_tracker is None:
            db_path = self._resolve_tracker_db_path()
            db_path = Path(str(db_path)) if db_path else None
            if db_path:
                self.run_tracker = RunTracker(db_path)
        if self.run_tracker and not self.run_tracker.try_acquire("incremental"):
            return True
        return False

    async def _ensure_graph_storage(self) -> None:
        """Lazily initialize graph storage under the double-init lock."""
        async with self._graph_storage_lock:
            if not self._graph_storage_initialized:
                await self._init_graph_storage()
                self._graph_storage_initialized = True

    async def _run_phase_schedule(
        self,
        memories: List[Memory],
        time_horizon: str,
        report: ConsolidationReport,
        run_id: Optional[str] = None,
    ) -> None:
        """Run the conditional consolidation phases (1-6) and update *report*.

        Each phase announces its own start, so a phase that is disabled or
        skipped (compression without clusters) sends nothing.
        """
        await self._run_relevance_phase(memories, time_horizon, run_id=run_id)

        clusters: list = []
        if self.config.clustering_enabled and check_horizon_requirements(
            time_horizon, "clustering", self.ENABLED_PHASES
        ):
            clusters = await self._run_clustering_phase(
                memories, time_horizon, run_id=run_id
            )
            report.clusters_created = len(clusters)

        if self.config.associations_enabled and check_horizon_requirements(
            time_horizon, "associations", self.ENABLED_PHASES
        ):
            associations = await self._run_associations_phase(
                memories, time_horizon, run_id=run_id
            )
            report.associations_discovered = len(associations)

        if (
            self.config.compression_enabled
            and clusters
            and check_horizon_requirements(
                time_horizon, "compression", self.ENABLED_PHASES
            )
        ):
            compression_results = await self._run_compression_phase(
                clusters, memories, time_horizon, run_id=run_id
            )
            report.memories_compressed = len(compression_results)

        # Forgetting gets its own candidate selector that reaches beyond the
        # horizon window into the stale tail (Codeberg #325).
        if self.config.forgetting_enabled and check_horizon_requirements(
            time_horizon, "forgetting", self.ENABLED_PHASES
        ):
            await self._run_forgetting_phase(time_horizon, report, run_id=run_id)

    async def _finalize_consolidation(
        self,
        report: ConsolidationReport,
        memories: List[Memory],
        is_incremental: bool,
        run_id: Optional[str] = None,
    ) -> ConsolidationReport:
        """Post-phase bookkeeping: prune, stats, timestamps, events, report."""
        await self._announce_phase(run_id, report.time_horizon, "finalizing")
        orphaned = await self._prune_orphaned_graph_edges()
        if orphaned > 0:
            self.logger.info("🧹 Pruned %s orphaned graph edges", orphaned)

        self._update_consolidation_stats(report)

        if self.config.incremental_mode:
            await self._update_consolidation_timestamps(memories)

        report = self._finalize_report(report, [])

        if is_incremental and self.run_tracker:
            await self.run_tracker.record_run(
                "incremental", report.memories_processed
            )

        if self.plugin_registry:
            await self.plugin_registry.fire('on_consolidate', {
                **report.performance_metrics,
                'time_horizon': report.time_horizon,
                'memories_processed': report.memories_processed,
                'associations_discovered': report.associations_discovered,
                'clusters_created': report.clusters_created,
            })
        return report

    async def _get_memories_for_horizon(
        self, time_horizon: str, **kwargs
    ) -> List[Memory]:
        """Get the memories a horizon may touch: those created inside its window.

        Every horizon reaches back exactly as far as its documented window
        (`daily` one day, `weekly` seven, and so on). With incremental mode
        enabled the window is then narrowed to the oldest `batch_size` memories
        inside it, so a run stays bounded on a large store.
        """
        now = datetime.now(timezone.utc)

        # Validate time horizon
        if time_horizon not in HORIZON_CONFIGS:
            raise ConsolidationError(f"Unknown time horizon: {time_horizon}")

        window = HORIZON_CONFIGS[time_horizon]["window"]

        # Incremental: only memories created since last run
        if time_horizon == "incremental":
            last_run = await self._last_incremental_run_at()
            # Bootstrap: use the configured window on first run
            if last_run is None:
                last_run = (now - window).timestamp()
            return await self._get_memories_in_range(last_run, now.timestamp())

        memories = await self._get_memories_in_range(
            (now - window).timestamp(), now.timestamp()
        )

        if self.config.incremental_mode:
            memories = self._take_oldest_batch(memories)

        return memories

    async def _last_incremental_run_at(self) -> Optional[float]:
        """When the last incremental run was recorded, or None if never.

        A run sets up its tracker before it selects memories. A dry run has no
        tracker after a restart, so it reads the saved progress read-only (#2271).
        """
        if self.run_tracker:
            return await self.run_tracker.get_last_run_at("incremental")
        return read_last_run_at(self._resolve_tracker_db_path(), "incremental")

    async def _get_memories_in_range(
        self, start_time: float, end_time: float
    ) -> List[Memory]:
        """Select source memories in the same partition as the derived memories."""
        # The writer creates summaries and associations in the default store.
        # Memory objects from a global scan do not retain partition information.
        memories = await self.storage.get_memories_by_time_range(
            start_time, end_time, include_embeddings=True, store="default",
        )
        return [m for m in memories if m.memory_type != RUN_LOG_TYPE]

    async def _get_forgetting_candidates(
        self, time_horizon: str
    ) -> List[Memory]:
        """Get forgetting candidates that reach beyond the horizon window.

        Codeberg #325: every horizon means its documented window, so nothing
        younger than the floor enters the forgetting phase.  This method
        queries everything older than ``forgetting_min_age_days`` (default 365),
        then bounds the read to ``batch_size`` so a run stays finite.

        The ``forgetting_min_age_days`` config acts as a floor:
        nothing younger than that is considered stale enough for archival.
        Set via ``MCP_FORGETTING_MIN_AGE_DAYS`` env var.
        """
        now = datetime.now(timezone.utc)

        window = HORIZON_CONFIGS[time_horizon]["window"]
        min_age_days = max(self.config.forgetting_min_age_days, window.days)
        min_age_cutoff = (now - timedelta(days=min_age_days)).timestamp()

        # Query everything older than the floor (the stale tail)
        candidates = await self._get_memories_in_range(0.0, min_age_cutoff)

        # Always bound the read so a deployment with thousands of stale
        # memories does not load them all into one run.
        if len(candidates) > self.config.batch_size:
            candidates = self._take_oldest_batch(candidates)

        self.logger.info(
            "Forgetting candidates: %s memories older than %sd",
            len(candidates),
            min_age_days,
        )
        return candidates

    async def _run_forgetting_phase(
        self, time_horizon: str, report: ConsolidationReport, run_id: Optional[str] = None
    ) -> list:
        """Run the controlled-forgetting phase and update *report* in place.

        Extracted from :meth:`consolidate` to keep that method's cyclomatic
        complexity under the pre-commit gate.
        """
        await self._announce_phase(run_id, time_horizon, "forgetting")
        self.logger.info("🗂️ Phase 5/6: Applying controlled forgetting...")
        performance_start = time.time()
        forgetting_candidates, forgetting_results = await self._decide_forgetting(
            time_horizon, dry_run=False
        )
        if not forgetting_candidates:
            return []

        report.memories_archived = len(
            [r for r in forgetting_results if r.action_taken in ["archived", "deleted"]]
        )
        self.logger.info(
            "✓ Forgetting completed in %.1fs, processed %d candidates",
            time.time() - performance_start,
            len(forgetting_results),
        )

        # Retained rows must sort behind candidates not processed yet.
        await self._update_consolidation_timestamps(forgetting_candidates)
        await self._apply_forgetting_results(forgetting_results)
        return forgetting_results

    async def _decide_forgetting(
        self, time_horizon: str, dry_run: bool
    ) -> Tuple[List[Memory], list]:
        """Select the forgetting candidates and decide what happens to each.

        With *dry_run* nothing is written: no relevance scores, no archive files.
        Without it the forgetting engine writes its archive files; the store is
        changed afterwards by :meth:`_apply_forgetting_results`.
        """
        forgetting_candidates = await self._get_forgetting_candidates(time_horizon)
        if not forgetting_candidates:
            self.logger.info("No stale-tail candidates for forgetting")
            return [], []

        # Forgetting needs scores even with decay off; it just must not persist them (#1354).
        forgetting_scores = await self._update_relevance_scores(
            forgetting_candidates,
            time_horizon,
            persist=self.config.decay_enabled and not dry_run,
        )
        access_patterns = await self._get_access_patterns(
            [m.content_hash for m in forgetting_candidates]
        )
        forgetting_results = await self.forgetting_engine.process(
            forgetting_candidates,
            forgetting_scores,
            access_patterns=access_patterns,
            time_horizon=time_horizon,
            dry_run=dry_run,
        )
        return forgetting_candidates, forgetting_results

    async def preview(self, time_horizon: str) -> Dict[str, Any]:
        """Report what ``consolidate(time_horizon)`` would change, writing nothing (#2271).

        Only the forgetting phase is previewed so far. The other phases that a
        run of this horizon would start are skipped and named under
        ``not_previewed``. Nothing is written to the store, its sync event log,
        the consolidation archive or the run log, no lifecycle event is sent,
        and no consolidation timestamp moves, so a real run right after selects
        the same memories.

        Args:
            time_horizon: The horizon a run would use ('daily', 'weekly', ...).

        Returns:
            A dict with ``dry_run``, ``time_horizon``, ``memories_processed``,
            ``phases`` (per previewed phase: ``total`` and up to
            ``DRY_RUN_HASH_LIMIT`` ``memories`` with ``content_hash`` and
            ``action``) and ``not_previewed``.
        """
        if time_horizon not in HORIZON_CONFIGS:
            raise ConsolidationError(f"Unknown time horizon: {time_horizon}")

        memories = await self._get_memories_for_horizon(time_horizon)
        plan: Dict[str, Any] = {
            "dry_run": True,
            "time_horizon": time_horizon,
            "memories_processed": len(memories),
            "phases": {},
            "not_previewed": [],
        }
        # A real run stops here too, before any phase (see _run_consolidation_pass).
        if not memories:
            return plan

        plan["not_previewed"] = self._phases_not_previewed(time_horizon)
        if self.config.forgetting_enabled and check_horizon_requirements(
            time_horizon, "forgetting", self.ENABLED_PHASES
        ):
            _, results = await self._decide_forgetting(time_horizon, dry_run=True)
            affected = [r for r in results if r.action_taken != "skipped"]
            plan["phases"]["forgetting"] = {
                "total": len(affected),
                "memories": [
                    {"content_hash": r.memory_hash, "action": r.action_taken}
                    for r in affected[:DRY_RUN_HASH_LIMIT]
                ],
            }
        return plan

    def _phases_not_previewed(self, time_horizon: str) -> List[str]:
        """Phases a run of *time_horizon* would start that a dry run skips."""
        enabled = {
            "relevance": self.config.decay_enabled,
            "clustering": self.config.clustering_enabled
            and check_horizon_requirements(
                time_horizon, "clustering", self.ENABLED_PHASES
            ),
            "associations": self.config.associations_enabled
            and check_horizon_requirements(
                time_horizon, "associations", self.ENABLED_PHASES
            ),
            "compression": self.config.compression_enabled
            and self.config.clustering_enabled
            and check_horizon_requirements(
                time_horizon, "compression", self.ENABLED_PHASES
            ),
        }
        return [phase for phase, runs in enabled.items() if runs]

    def _take_oldest_batch(self, memories: List[Memory]) -> List[Memory]:
        """Narrow a window to the oldest `batch_size` memories in it.

        Least-recently-consolidated first, so repeated runs work through the
        window instead of re-processing the same head every time.
        """
        def sort_key(memory: Memory) -> float:
            # Check metadata for last consolidation timestamp
            if memory.metadata and "last_consolidated_at" in memory.metadata:
                return float(memory.metadata["last_consolidated_at"])
            # Fall back to created_at (treat never-consolidated as oldest)
            return memory.created_at if memory.created_at else 0.0

        memories = sorted(memories, key=sort_key)

        batch_size = self.config.batch_size
        if len(memories) > batch_size:
            self.logger.info(
                "Processing %d oldest memories (out of %d in the window)",
                batch_size,
                len(memories),
            )
            memories = memories[:batch_size]
        return memories

    async def _update_relevance_scores(
        self, memories: List[Memory], time_horizon: str, persist: bool = True
    ) -> List[RelevanceScore]:
        """Calculate relevance scores; write them to memory metadata when *persist*."""
        # Get connection and access data
        connections = await self._get_memory_connections()
        access_patterns = await self._get_access_patterns(
            [m.content_hash for m in memories]
        )

        # Calculate relevance scores
        relevance_scores = await self.decay_calculator.process(
            memories,
            connections=connections,
            access_patterns=access_patterns,
            reference_time=datetime.now(timezone.utc),
        )
        if not persist:
            return relevance_scores

        # Update memory metadata with relevance scores (v8.47.1 - batch optimization)
        # Collect all memories to update, then use single batch operation for 50-100x speedup
        memories_to_update = []
        for memory in memories:
            score = next(
                (s for s in relevance_scores if s.memory_hash == memory.content_hash),
                None,
            )
            if score:
                updated_memory = (
                    await self.decay_calculator.update_memory_relevance_metadata(
                        memory, score
                    )
                )
                memories_to_update.append(updated_memory)

        # Single batch transaction instead of 500+ sequential calls
        if memories_to_update:
            await self.storage.update_memories_batch(memories_to_update, preserve_timestamps=True)

        return relevance_scores

    async def _get_memory_connections(self) -> Dict[str, int]:
        """Get memory connection counts from storage."""
        try:
            return await self.storage.get_memory_connections()
        except AttributeError:
            # Fallback if storage doesn't implement connection tracking
            self.logger.warning("Storage backend doesn't support connection tracking")
            return {}

    async def _get_access_patterns(
        self, content_hashes: Optional[Sequence[str]] = None
    ) -> Dict[str, datetime]:
        """Get memory access patterns from storage, scoped to the candidate window.

        Consumers (decay boost, forgetting) only look up hashes that are in the current
        batch, so passing the window keeps per-run memory and latency proportional to
        the batch instead of the whole ever-accessed population.

        Backends that predate the ``content_hashes`` parameter (including third-party
        implementations of the storage protocol) are detected by signature and called
        with no arguments, so they keep working unchanged.
        """
        try:
            getter = self.storage.get_access_patterns
        except AttributeError:
            # Fallback if storage doesn't implement access tracking
            self.logger.warning(
                "Storage backend doesn't support access pattern tracking"
            )
            return {}
        try:
            style = (
                None if content_hashes is None
                else self._access_window_call_style(getter)
            )
            if style == "keyword":
                return await getter(content_hashes=content_hashes)
            if style == "positional":
                return await getter(content_hashes)
            return await getter()
        except AttributeError:
            self.logger.warning(
                "Storage backend doesn't support access pattern tracking"
            )
            return {}

    @staticmethod
    def _access_window_call_style(getter) -> Optional[str]:
        """How to hand the candidate window to a backend's ``get_access_patterns``.

        Returns ``"keyword"`` or ``"positional"`` when the signature can take the
        window, and ``None`` for a backend that predates the parameter (it is then
        called with no arguments).

        Checked by signature rather than by catching ``TypeError``, so a genuine
        ``TypeError`` raised *inside* a backend is not silently downgraded to a
        full-population query. Accepting the window and passing it are decided
        together: a ``**kwargs`` forwarder or a keyword-only ``content_hashes``
        accepts it only by name, a ``*args`` forwarder or a positional-only
        parameter only by position. Keyword is preferred whenever it binds, because
        it cannot land on an unrelated first parameter the way a positional value can.
        """
        try:
            params = inspect.signature(getter).parameters
        except (TypeError, ValueError):
            return None
        named = params.get("content_hashes")
        if named is not None:
            if named.kind is inspect.Parameter.POSITIONAL_ONLY:
                return "positional"
            if named.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                return "keyword"
        kinds = {p.kind for p in params.values()}
        if inspect.Parameter.VAR_KEYWORD in kinds:
            return "keyword"
        if inspect.Parameter.VAR_POSITIONAL in kinds:
            return "positional"
        return None

    async def _get_existing_associations(self) -> set:
        """Get existing memory associations to avoid duplicates."""
        try:
            # Look for existing association memories by tag instead of scanning all
            all_memories = await self.storage.get_all_memories(
                tags=["association"], store="default"
            )
            associations = set()

            for memory in all_memories:
                if "source_memory_hashes" in memory.metadata:
                    source_hashes = memory.metadata["source_memory_hashes"]
                    if isinstance(source_hashes, list) and len(source_hashes) >= 2:
                        pair_key = tuple(sorted(source_hashes[:2]))
                        associations.add(pair_key)

            return associations

        except Exception as e:
            self.logger.warning("Error getting existing associations: %s", _sanitize_log_value(e))
            return set()

    async def _store_associations(self, associations) -> None:
        """
        Store discovered associations using configured graph storage mode.

        Supports three modes:
        - memories_only: Store as Memory objects (legacy, backward compatible)
        - dual_write: Store in BOTH memories and graph table (transition mode, default)
        - graph_only: Only store in graph table (recommended, modern)
        """
        if not associations:
            return

        assoc_count = len(associations)
        self.logger.info(
            "Storing %d associations using mode: %s", assoc_count, GRAPH_STORAGE_MODE
        )

        # Store in memories table if enabled (and not suppressed by config)
        if GRAPH_STORAGE_MODE in ["memories_only", "dual_write"] and CONSOLIDATION_STORE_ASSOCIATIONS:
            await self._store_associations_in_memories(associations)

        # Store in graph table if enabled
        if GRAPH_STORAGE_MODE in ["dual_write", "graph_only"]:
            await self._store_associations_in_graph_table(associations)

    async def _store_associations_in_memories(self, associations) -> None:
        """Store associations as Memory objects (legacy method)."""
        stored_count = 0
        failed_count = 0

        for association in associations:
            try:
                # Create memory content from association
                source_hashes = association.source_memory_hashes
                similarity = association.similarity_score
                connection_type = association.connection_type

                content = f"Association between memories {source_hashes[0][:8]} and {source_hashes[1][:8]}: {connection_type} (similarity: {similarity:.3f})"

                # Create association memory
                association_memory = Memory(
                    content=content,
                    content_hash=f"assoc_{source_hashes[0][:8]}_{source_hashes[1][:8]}",
                    tags=["association", "discovered"] + connection_type.split(", "),
                    memory_type="observation",
                    metadata={
                        "source_memory_hashes": source_hashes,
                        "similarity_score": similarity,
                        "connection_type": connection_type,
                        "discovery_method": association.discovery_method,
                        "discovery_date": association.discovery_date.isoformat(),
                        **association.metadata,
                        ORIGIN_KEY: CONSOLIDATION,
                    },
                    created_at=datetime.now().timestamp(),
                    created_at_iso=datetime.now().isoformat() + "Z",
                )

                # Store the association memory; skip semantic dedup because
                # all association memories share very similar templated content.
                success, reason = await self.storage.store(
                    association_memory, skip_semantic_dedup=True
                )
                if success:
                    stored_count += 1
                else:
                    failed_count += 1
                    self.logger.warning(
                        "Failed to store association memory for %s <-> %s: %s",
                        source_hashes[0][:8],
                        source_hashes[1][:8],
                        _sanitize_log_value(reason),
                    )

            except Exception as e:
                failed_count += 1
                # Try to extract hashes for better debugging context
                try:
                    hashes = association.source_memory_hashes
                    hash_info = f"{hashes[0][:8]} <-> {hashes[1][:8]} "
                except (AttributeError, IndexError):
                    hash_info = ""
                self.logger.warning(
                    "Error storing association %sas memory: %s",
                    hash_info,
                    _sanitize_log_value(e),
                )

        if failed_count > 0:
            self.logger.info(
                "Stored %d associations as memories (%d failed)", stored_count, failed_count
            )
        else:
            self.logger.info("Stored %d associations as memories", stored_count)

    async def _correction_pairs(self, associations: Sequence) -> set[frozenset[str]]:
        """Protect explicit corrections from inferred edges in either direction."""
        if not hasattr(type(self.storage), "partial_references"):
            return set()
        hashes = list({
            h for pair in associations
            for h in (getattr(pair, "source_memory_hashes", None) or [])[:2]
        })
        protected = set()
        for start in range(0, len(hashes), 500):
            edges = await self.storage.partial_references(
                set(hashes[start:start + 500]), store="default"
            )
            protected.update(
                frozenset((edge["source_hash"], edge["target_hash"])) for edge in edges
            )
        return protected

    async def _store_associations_in_graph_table(self, associations) -> None:
        """Store associations in graph table using GraphStorage."""
        if self.graph_storage is None:
            self.logger.warning(
                "GraphStorage not available, skipping graph table storage"
            )
            return

        stored_count = 0
        failed_count = 0
        supersede_pairs = []

        # Build hash -> memory lookup map for efficiency
        all_memories = await self.storage.get_all_memories()
        memory_map = {m.content_hash: m for m in all_memories}

        # A symmetric inferred edge would replace the explicit row even
        # when discovery presented the newer memory first.
        protected = await self._correction_pairs(associations)
        for association in associations:
            try:
                source_hashes = association.source_memory_hashes
                if len(source_hashes) < 2:
                    self.logger.warning(
                        "Invalid association: less than 2 source hashes"
                    )
                    failed_count += 1
                    continue

                source_hash = source_hashes[0]
                target_hash = source_hashes[1]

                # Get source and target memories for relationship inference
                if frozenset((source_hash, target_hash)) in protected:
                    continue
                source_memory = memory_map.get(source_hash)
                target_memory = memory_map.get(target_hash)

                # Convert connection_type string to list
                connection_types = [
                    ct.strip() for ct in association.connection_type.split(",")
                ]

                # Infer relationship type if both memories available
                relationship_type = "related"
                confidence = 0.0
                if source_memory and target_memory:
                    try:
                        (
                            inferred_rel,
                            confidence,
                        ) = await self.relationship_inference.infer_relationship_type(
                            source_type=source_memory.memory_type,
                            target_type=target_memory.memory_type,
                            source_content=source_memory.content,
                            target_content=target_memory.content,
                            source_timestamp=source_memory.created_at,
                            target_timestamp=target_memory.created_at,
                            source_tags=source_memory.tags,
                            target_tags=target_memory.tags,
                            similarity=association.similarity_score,
                        )
                        if inferred_rel != "related":
                            relationship_type = inferred_rel
                            self.logger.debug(
                                "Inferred relationship '%s' (confidence: %.2f) for %s <-> %s",
                                _sanitize_log_value(inferred_rel), confidence, source_hash[:8], target_hash[:8],
                            )
                    except Exception as e:
                        self.logger.warning(
                            "Failed to infer relationship type for %s <-> %s: %s",
                            source_hash[:8], target_hash[:8], _sanitize_log_value(e),
                        )

                relationship_type, needs_review = apply_review_band(
                    relationship_type, confidence
                )

                # Inference owns these fields, even when discovery metadata
                # contains stale confidence or review values.
                metadata = {
                    "discovery_method": association.discovery_method,
                    "discovery_date": association.discovery_date.isoformat(),
                    **association.metadata,
                    "relationship_confidence": round(confidence, 3),
                    "needs_review": needs_review,
                }

                # Store in graph table with inferred relationship type
                success = await self.graph_storage.store_association(
                    source_hash=source_hash,
                    target_hash=target_hash,
                    similarity=association.similarity_score,
                    connection_types=connection_types,
                    metadata=metadata,
                    relationship_type=relationship_type,
                )

                if success:
                    stored_count += 1

                    # Only the top band is eligible for opt-in superseding.
                    # Keyword-only contradictions remain review candidates.
                    if (
                        relationship_type == "contradicts"
                        and not needs_review
                        and source_memory
                        and target_memory
                    ):
                        supersede_pairs.append(_supersede_pair(source_memory, target_memory))
                else:
                    failed_count += 1

            except Exception as e:
                failed_count += 1
                self.logger.warning("Failed to store association in graph table: %s", _sanitize_log_value(e))

        await self._auto_supersede(supersede_pairs)

        if failed_count > 0:
            self.logger.info(
                "Stored %d associations in graph table (%d failed)", stored_count, failed_count
            )
        else:
            self.logger.info("Stored %d associations in graph table", stored_count)

    async def _auto_supersede(self, supersede_pairs) -> None:
        """Batch-mark older memories from eligible top-band contradictions.

        Disabled by default (MCP_CONSOLIDATION_AUTO_SUPERSEDE=false); the contradicts
        edges are already stored at this point either way.
        """
        if not supersede_pairs:
            return
        if not CONSOLIDATION_AUTO_SUPERSEDE:
            self.logger.info(
                "Auto-supersede disabled: left %s contradicts pairs visible",
                _sanitize_log_value(len(supersede_pairs)),
            )
            return
        storage = getattr(self.storage, "primary_storage", None) or self.storage
        if hasattr(storage, 'mark_superseded_batch'):
            marked = await storage.mark_superseded_batch(supersede_pairs)
            self.logger.info(
                "Auto-superseded %s memories on contradiction detection",
                _sanitize_log_value(marked),
            )

    async def _handle_compression_results(self, compression_results) -> None:
        """Handle storage of compressed memories — batched for efficiency."""
        if not compression_results:
            return

        compressed_memories = [r.compressed_memory for r in compression_results]

        # Use store_batch if available, fall back to sequential store
        if hasattr(self.storage, 'store_batch'):
            results = await self.storage.store_batch(compressed_memories)
        else:
            results = []
            for mem in compressed_memories:
                results.append(await self.storage.store(mem))

        for (success, msg), result in zip(results, compression_results):
            if not success:
                cluster_id = result.cluster_id
                logger.warning(
                    "Failed to store compressed memory for cluster %s: %s",
                    cluster_id, _sanitize_log_value(msg),
                )

    async def _apply_forgetting_results(self, forgetting_results) -> None:
        """Apply forgetting results to the storage backend."""
        for result in forgetting_results:
            if result.action_taken == "deleted":
                await self.storage.delete_memory(result.memory_hash)
            elif result.action_taken == "compressed" and result.compressed_version:
                # Store first: the original may only go once its replacement is
                # there. The two are similar, so skip the semantic check.
                success, message = await self.storage.store(
                    result.compressed_version, skip_semantic_dedup=True
                )
                if success:
                    await self.storage.delete_memory(result.memory_hash)
                else:
                    logger.warning(
                        "Keeping %s, its compressed version was not stored: %s",
                        _sanitize_log_value(result.memory_hash),
                        _sanitize_log_value(message),
                    )
            # 'archived' memories are handled by the forgetting engine

    async def _prune_orphaned_graph_edges(self) -> int:
        """Remove graph edges referencing deleted or non-existent memories (#632).

        Note: has_entity edges use target_hash for entity *names* (not content
        hashes), so the target-existence check must exclude them. Source-orphan
        pruning still applies to has_entity (if the memory is deleted, its
        entity links should go too).
        """
        try:
            conn = getattr(self.storage, 'conn', None)
            # For hybrid backend, access the primary (sqlite) storage
            if conn is None:
                primary = getattr(self.storage, 'primary_storage', None)
                if primary:
                    conn = getattr(primary, 'conn', None)
            if conn is None:
                return 0

            cursor = conn.execute("""
                DELETE FROM memory_graph
                WHERE NOT EXISTS (
                    SELECT 1 FROM memories m
                    WHERE m.content_hash = memory_graph.source_hash
                    AND m.deleted_at IS NULL
                )
                OR (
                    memory_graph.relationship_type != 'has_entity'
                    AND NOT EXISTS (
                        SELECT 1 FROM memories m
                        WHERE m.content_hash = memory_graph.target_hash
                        AND m.deleted_at IS NULL
                    )
                )
            """)
            conn.commit()
            return cursor.rowcount
        except Exception as e:
            self.logger.warning("Failed to prune orphaned graph edges: %s", _sanitize_log_value(e))
            return 0

    async def _update_consolidation_timestamps(self, memories: List[Memory]) -> None:
        """Mark memories with last_consolidated_at timestamp for incremental mode using batch updates."""
        consolidation_time = datetime.now().timestamp()

        mem_count = len(memories)
        self.logger.info(
            "Marking %d memories with consolidation timestamp (batch mode)", mem_count
        )

        # Update all memories in-place
        for memory in memories:
            if memory.metadata is None:
                memory.metadata = {}
            memory.metadata["last_consolidated_at"] = consolidation_time

        # Use batch update for optimal performance
        try:
            results = await self.storage.update_memories_batch(memories, preserve_timestamps=True)
            success_count = sum(results)
            self.logger.info(
                "Consolidation timestamps updated: %d/%d memories",
                success_count, mem_count,
            )

            if success_count < mem_count:
                failed_count = mem_count - success_count
                self.logger.warning(
                    "%d memories failed to update during timestamp marking", failed_count
                )

        except Exception as e:
            self.logger.error("Batch timestamp update failed: %s", _sanitize_log_value(e))
            # Fallback to individual updates if batch fails
            self.logger.info("Falling back to individual timestamp updates")
            success_count = 0
            for memory in memories:
                try:
                    success = await self.storage.update_memory(memory)
                    if success:
                        success_count += 1
                except Exception as mem_error:
                    self.logger.warning(
                        "Failed to update consolidation timestamp for %s: %s",
                        _sanitize_log_value(memory.content_hash),
                        _sanitize_log_value(mem_error),
                    )

            self.logger.info(
                "Fallback completed: %d/%d memories updated", success_count, mem_count
            )

    def _update_consolidation_stats(self, report: ConsolidationReport) -> None:
        """Update internal consolidation statistics."""
        self.consolidation_stats["total_runs"] += 1
        if not report.errors:
            self.consolidation_stats["successful_runs"] += 1

        self.consolidation_stats["total_memories_processed"] += (
            report.memories_processed
        )
        self.consolidation_stats["total_associations_created"] += (
            report.associations_discovered
        )
        self.consolidation_stats["total_clusters_created"] += report.clusters_created
        self.consolidation_stats["total_memories_compressed"] += (
            report.memories_compressed
        )
        self.consolidation_stats["total_memories_archived"] += report.memories_archived

        # Update last consolidation time
        self.last_consolidation_times[report.time_horizon] = report.start_time

    def _finalize_report(
        self, report: ConsolidationReport, errors: List[str]
    ) -> ConsolidationReport:
        """Finalize the consolidation report."""
        report.end_time = datetime.now()
        report.errors.extend(errors)

        # Add performance metrics
        duration = (report.end_time - report.start_time).total_seconds()
        success = len(errors) == 0
        report.performance_metrics = {
            "duration_seconds": duration,
            "memories_per_second": report.memories_processed / duration
            if duration > 0
            else 0,
            "success": success,
        }

        # Record performance in health monitor
        self.health_monitor.record_consolidation_performance(
            time_horizon=report.time_horizon,
            duration=duration,
            memories_processed=report.memories_processed,
            success=success,
            errors=errors,
        )

        # Log summary
        if errors:
            self.logger.error(
                "Consolidation %s completed with errors: %s",
                report.time_horizon,
                _sanitize_log_value(errors),
            )
        else:
            self.logger.info(
                "Consolidation %s completed successfully: "
                "%d memories, %d associations, %d clusters, "
                "%d compressed, %d archived in %.2fs",
                report.time_horizon,
                report.memories_processed,
                report.associations_discovered,
                report.clusters_created,
                report.memories_compressed,
                report.memories_archived,
                duration,
            )

        return report

    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the consolidation system."""
        health = await self.health_monitor.check_overall_health()
        # check_overall_health() always returns an empty 'statistics' dict —
        # it has no reference to this consolidator's run counters. Merge them
        # in here so `memory_consolidate status` reports real totals.
        health['statistics'] = dict(self.consolidation_stats)
        return health

    async def get_health_summary(self) -> Dict[str, Any]:
        """Get a summary of consolidation system health."""
        return await self.health_monitor.get_health_summary()

    def get_error_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent error history."""
        return self.health_monitor.error_history[-limit:]

    def get_performance_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent performance history."""
        return self.health_monitor.performance_history[-limit:]

    def resolve_health_alert(self, alert_id: str):
        """Resolve a health alert."""
        self.health_monitor.resolve_alert(alert_id)

    async def get_consolidation_recommendations(
        self, time_horizon: str
    ) -> Dict[str, Any]:
        """Get recommendations for consolidation based on current memory state."""
        try:
            memories = await self._get_memories_for_horizon(time_horizon)

            if not memories:
                return {
                    "recommendation": "no_action",
                    "reason": "No memories to process",
                    "memory_count": 0,
                }

            # Analyze memory distribution
            memory_types = {}
            total_size = 0
            old_memories = 0
            now = datetime.now(timezone.utc)

            for memory in memories:
                memory_type = memory.memory_type or "standard"
                memory_types[memory_type] = memory_types.get(memory_type, 0) + 1
                total_size += len(memory.content)

                if memory.created_at:
                    age_days = (now - datetime.fromtimestamp(memory.created_at, tz=timezone.utc)).days
                    if age_days > 30:
                        old_memories += 1

            # Generate recommendations
            recommendations = []

            if len(memories) > 1000:
                recommendations.append(
                    "Consider running compression to reduce memory usage"
                )

            if old_memories > len(memories) * 0.5:
                recommendations.append(
                    "Many old memories present - consider forgetting/archival"
                )

            if len(memories) > 100 and time_horizon in ["weekly", "monthly"]:
                recommendations.append("Good candidate for association discovery")

            if not recommendations:
                recommendations.append("Memory state looks healthy")

            return {
                "recommendation": "consolidation_beneficial"
                if len(recommendations) > 1
                else "optional",
                "reasons": recommendations,
                "memory_count": len(memories),
                "memory_types": memory_types,
                "total_size_bytes": total_size,
                "old_memory_percentage": (old_memories / len(memories)) * 100,
                "estimated_duration_seconds": len(memories) * 0.01,  # Rough estimate
            }

        except Exception as e:
            return {"recommendation": "error", "error": str(e), "memory_count": 0}
