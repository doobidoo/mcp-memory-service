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

from __future__ import annotations

"""
Analytics endpoints for the HTTP interface.

Provides usage statistics, trends, and performance metrics for the memory system.
"""

import logging
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta, timezone
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum

from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel

from ...compat import _sanitize_log_value
from ...storage.base import MemoryStorage
# OAuth config no longer needed - auth is always enabled
from ..dependencies import get_storage
from .store_scope import resolve_store

# OAuth authentication imports
from ..oauth.middleware import require_read_access, require_store_read, AuthenticationResult

router = APIRouter()
logger = logging.getLogger(__name__)


# Helper functions for analytics endpoints
async def fetch_storage_stats(storage: MemoryStorage) -> Dict[str, Any]:
    """Fetch storage statistics from the storage backend.

    Args:
        storage: MemoryStorage backend instance

    Returns:
        Dict containing storage stats, or empty dict if unavailable
    """
    if hasattr(storage, 'get_stats'):
        try:
            return await storage.get_stats()
        except Exception as e:
            logger.warning("Failed to retrieve storage stats: %s", _sanitize_log_value(e))
            return {}
    return {}


def calculate_tag_statistics(tag_data: List[Dict[str, Any]], total_memories: int) -> List[TagUsageStats]:
    """Calculate tag usage statistics with percentages.

    Args:
        tag_data: List of dicts with 'tag' and 'count' keys
        total_memories: Total number of memories for percentage calculation

    Returns:
        List of TagUsageStats objects
    """
    tags = []
    for tag_item in tag_data:
        percentage = (tag_item["count"] / total_memories * 100) if total_memories > 0 else 0
        tags.append(TagUsageStats(
            tag=tag_item["tag"],
            count=tag_item["count"],
            percentage=round(percentage, 1),
            growth_rate=None  # Would need historical data to calculate
        ))
    return tags


def calculate_activity_time_ranges(timestamps: List[float], granularity: str) -> Tuple[List[ActivityBreakdown], set, List]:
    """Calculate activity breakdown by time range (hourly, daily, weekly).

    Args:
        timestamps: List of Unix timestamps
        granularity: One of 'hourly', 'daily', 'weekly'

    Returns:
        Tuple of (breakdown_list, active_days_set, activity_dates_list)
    """
    breakdown = []
    active_days = set()
    activity_dates = []

    # Convert all timestamps to datetime objects and populate active_days/activity_dates once
    dts = [datetime.fromtimestamp(ts, tz=timezone.utc) for ts in timestamps]
    for dt in dts:
        active_days.add(dt.date())
        activity_dates.append(dt.date())

    if granularity == "hourly":
        hour_counts = defaultdict(int)
        for dt in dts:
            hour_counts[dt.hour] += 1

        for hour in range(24):
            count = hour_counts.get(hour, 0)
            label = f"{hour:02d}:00"
            breakdown.append(ActivityBreakdown(
                period="hourly",
                count=count,
                label=label,
                hour=hour
            ))

    elif granularity == "daily":
        day_counts = defaultdict(int)
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        for dt in dts:
            day_counts[dt.weekday()] += 1

        for i, day_name in enumerate(day_names):
            count = day_counts.get(i, 0)
            breakdown.append(ActivityBreakdown(
                period="daily",
                count=count,
                label=day_name,
                weekday=i
            ))

    else:  # weekly
        week_counts = defaultdict(int)
        for dt in dts:
            # Get ISO week number with year
            year, week_num, _ = dt.isocalendar()
            week_key = f"{year}-W{week_num:02d}"
            week_counts[week_key] += 1

        # Last 12 weeks
        now = datetime.now(timezone.utc)
        for i in range(12):
            # Calculate target date
            target_date = now - timedelta(weeks=(11 - i))
            year, week_num, _ = target_date.isocalendar()
            week_key = f"{year}-W{week_num:02d}"
            count = week_counts.get(week_key, 0)
            breakdown.append(ActivityBreakdown(
                period="weekly",
                count=count,
                label=f"Week {week_num} ({year})",
                iso_year=year,
                iso_week=week_num
            ))

    return breakdown, active_days, activity_dates


def aggregate_type_statistics(type_counts: Dict[str, int], total_memories: int) -> List[MemoryTypeDistribution]:
    """Aggregate memory type statistics with percentages.

    Args:
        type_counts: Dict mapping memory types to counts
        total_memories: Total number of memories

    Returns:
        List of MemoryTypeDistribution objects, sorted by count descending
    """
    types = []
    for mem_type, count in type_counts.items():
        percentage = (count / total_memories * 100) if total_memories > 0 else 0
        types.append(MemoryTypeDistribution(
            memory_type=mem_type,
            count=count,
            percentage=round(percentage, 1)
        ))

    # Sort by count
    types.sort(key=lambda x: x.count, reverse=True)
    return types


# Period Configuration for Analytics
class PeriodType(str, Enum):
    """Valid time period types for analytics."""
    WEEK = "week"
    MONTH = "month"
    QUARTER = "quarter"
    YEAR = "year"


@dataclass
class PeriodConfig:
    """Configuration for time period analysis."""
    days: int
    interval_days: int


PERIOD_CONFIGS = {
    PeriodType.WEEK: PeriodConfig(days=7, interval_days=1),
    PeriodType.MONTH: PeriodConfig(days=30, interval_days=7),  # Weekly aggregation for monthly view
    PeriodType.QUARTER: PeriodConfig(days=90, interval_days=7),
    PeriodType.YEAR: PeriodConfig(days=365, interval_days=30),
}


def get_period_config(period: PeriodType) -> PeriodConfig:
    """Get configuration for the specified time period.

    Args:
        period: Time period identifier (week, month, quarter, year)

    Returns:
        PeriodConfig for the specified period

    Raises:
        HTTPException: If period is invalid
    """
    config = PERIOD_CONFIGS.get(period)
    if not config:
        valid_periods = ', '.join(p.value for p in PeriodType)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid period. Use: {valid_periods}"
        )
    return config


# Response Models
class AnalyticsOverview(BaseModel):
    """Overview statistics for the memory system."""
    total_memories: int
    memories_this_week: int
    memories_this_month: int
    unique_tags: int
    database_size_mb: Optional[float]
    uptime_seconds: Optional[float]
    backend_type: str


class MemoryGrowthPoint(BaseModel):
    """Data point for memory growth over time."""
    date: str  # YYYY-MM-DD format
    count: int
    cumulative: int
    label: Optional[str] = None  # Human-readable label (e.g., "Week of Nov 1", "November 2024")


class MemoryGrowthData(BaseModel):
    """Memory growth data over time."""
    data_points: List[MemoryGrowthPoint]
    period: str  # "week", "month", "quarter", "year"


class TagUsageStats(BaseModel):
    """Usage statistics for a specific tag."""
    tag: str
    count: int
    percentage: float
    growth_rate: Optional[float]  # Growth rate compared to previous period


class TagUsageData(BaseModel):
    """Tag usage analytics."""
    tags: List[TagUsageStats]
    total_memories: int
    period: str


class MemoryTypeDistribution(BaseModel):
    """Distribution of memories by type."""
    memory_type: str
    count: int
    percentage: float


class MemoryTypeData(BaseModel):
    """Memory type distribution data."""
    types: List[MemoryTypeDistribution]
    total_memories: int


class SearchAnalytics(BaseModel):
    """Search usage analytics."""
    total_searches: int = 0
    avg_response_time: Optional[float] = None
    popular_tags: List[Dict[str, Any]] = []
    search_types: Dict[str, int] = {}


class PerformanceMetrics(BaseModel):
    """System performance metrics."""
    avg_response_time: Optional[float] = None
    memory_usage_mb: Optional[float] = None
    storage_latency: Optional[float] = None
    error_rate: Optional[float] = None


class ActivityHeatmapData(BaseModel):
    """Activity heatmap data for calendar view."""
    date: str  # YYYY-MM-DD format
    count: int
    level: int  # 0-4 activity level for color coding


class ActivityHeatmapResponse(BaseModel):
    """Response containing activity heatmap data."""
    data: List[ActivityHeatmapData]
    total_days: int
    max_count: int


class TopTagsReport(BaseModel):
    """Enhanced top tags report with trends and co-occurrence."""
    tag: str
    count: int
    percentage: float
    growth_rate: Optional[float]
    trending: bool  # Is usage increasing
    co_occurring_tags: List[Dict[str, Any]]  # Tags that appear with this tag


class TopTagsResponse(BaseModel):
    """Response for top tags report."""
    tags: List[TopTagsReport]
    period: str


class ActivityBreakdown(BaseModel):
    """Activity breakdown by time period."""
    period: str  # hour, day, week, month
    count: int
    label: str  # English display text, e.g. "Monday", "14:00", "Week 44 (2026)"
    # Machine-readable period, so clients can render the label in their own language.
    hour: Optional[int] = None  # hourly: 0-23 (UTC)
    weekday: Optional[int] = None  # daily: 0 = Monday ... 6 = Sunday
    iso_year: Optional[int] = None  # weekly
    iso_week: Optional[int] = None  # weekly


class ActivityReport(BaseModel):
    """Comprehensive activity report."""
    breakdown: List[ActivityBreakdown]
    peak_times: List[str]  # English labels of peak_periods, kept for existing clients
    peak_periods: List[ActivityBreakdown] = []
    active_days: int
    total_days: int
    current_streak: int
    longest_streak: int


class LargestMemory(BaseModel):
    """A single large memory entry."""
    content_hash: str
    size_bytes: int
    size_kb: float
    created_at: Optional[str] = None
    tags: List[str] = []
    preview: str  # First 100 chars


class GrowthTrendPoint(BaseModel):
    """Storage growth at a point in time."""
    date: str  # ISO format YYYY-MM-DD
    total_size_mb: float
    memory_count: int


class StorageStats(BaseModel):
    """Storage statistics and largest memories."""
    total_size_mb: float
    average_memory_size: float
    largest_memories: List[LargestMemory]
    growth_trend: List[GrowthTrendPoint]
    storage_efficiency: float  # Percentage of efficient storage


@router.get("/overview", response_model=AnalyticsOverview, tags=["analytics"])
async def get_analytics_overview(
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get overview analytics for the memory system.

    Returns key metrics including total memories, recent activity, and system stats.
    """
    try:
        # Get detailed health data which contains most stats
        if hasattr(storage, 'get_stats'):
            try:
                stats = await storage.get_stats()
                logger.info("Storage stats: %s", _sanitize_log_value(stats))  # Debug logging
            except Exception as e:
                logger.warning("Failed to retrieve storage stats: %s", _sanitize_log_value(e))
                stats = {}
        else:
            stats = {}

        scope = resolve_store(store)
        week_ago_ts = (datetime.now(timezone.utc) - timedelta(days=7)).timestamp()
        month_ago_ts = (datetime.now(timezone.utc) - timedelta(days=30)).timestamp()

        if scope is None:
            # Legacy all-store path: keep the aggregates storage already computes
            # across the whole database.
            scoped_recent = await storage.get_recent_memories(n=5000)
            memories_this_week = stats.get("memories_this_week", 0)
            total_memories = stats.get("total_memories", 0)
            unique_tags = stats.get("unique_tags", 0)
            memories_this_month = sum(
                1 for m in scoped_recent if m.created_at and m.created_at > month_ago_ts
            )
        else:
            # Scoped path: derive every metric from storage counts. Sampling the
            # newest 5,000 rows made these numbers depend on the partition size
            # (a larger store silently under-reported its recent activity and tags).
            week_timestamps = await storage.get_memory_timestamps(days=7, store=scope)
            month_timestamps = await storage.get_memory_timestamps(days=30, store=scope)
            memories_this_week = sum(1 for ts in week_timestamps if ts and ts > week_ago_ts)
            memories_this_month = sum(1 for ts in month_timestamps if ts and ts > month_ago_ts)
            total_memories = await storage.count_all_memories(store=scope)
            tag_rows = await storage.get_all_tags_with_counts(store=scope)
            unique_tags = len(tag_rows)

        return AnalyticsOverview(
            total_memories=total_memories,
            memories_this_week=memories_this_week,
            memories_this_month=memories_this_month,
            unique_tags=unique_tags,
            database_size_mb=stats.get("primary_stats", {}).get("database_size_mb") or stats.get("database_size_mb"),
            uptime_seconds=None,  # Would need to be calculated from health endpoint
            backend_type=stats.get("storage_backend", "unknown")
        )

    except Exception as e:
        logger.error("Failed to get analytics overview: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get analytics overview: {str(e)}")


# Label formatters for each period type
PERIOD_LABEL_FORMATTERS = {
    PeriodType.WEEK: lambda date: date.strftime("%b %d"),  # "Nov 15"
    PeriodType.MONTH: lambda date: f"Week of {date.strftime('%b %d')}",  # "Week of Nov 15"
    PeriodType.QUARTER: lambda date: f"Week of {date.strftime('%b %d')}",  # "Week of Nov 15"
    PeriodType.YEAR: lambda date: date.strftime("%B %Y"),  # "November 2024"
}


def _generate_interval_label(date: datetime, period: PeriodType) -> str:
    """
    Generate a human-readable label for a date interval based on the period type.

    Args:
        date: The date for the interval
        period: The period type (week, month, quarter, year)

    Returns:
        A formatted label string
    """
    formatter = PERIOD_LABEL_FORMATTERS.get(period)
    if formatter:
        return formatter(date)
    # Fallback to ISO format
    return date.strftime("%Y-%m-%d")


@router.get("/memory-growth", response_model=MemoryGrowthData, tags=["analytics"])
async def get_memory_growth(
    period: PeriodType = Query(PeriodType.MONTH, description="Time period: week, month, quarter, year"),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get memory growth data over time.

    Returns data points showing how the memory count has grown over the specified period.
    """
    try:
        # Get period configuration
        config = get_period_config(period)
        days = config.days
        interval_days = config.interval_days

        # Calculate date ranges
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=days)

        # This is a simplified implementation
        # In a real system, we'd need efficient date-range queries in the storage layer
        data_points = []
        cumulative = 0

        try:
            # Performance optimization: Use database-layer filtering instead of
            # fetching all memories and filtering in Python (10x improvement)
            # This pushes the date range filter to the storage backend (SQLite WHERE clause
            # or Cloudflare D1 query), reducing memory consumption and network transfer
            date_counts = defaultdict(int)
            start_timestamp = start_date.timestamp()
            end_timestamp = end_date.timestamp()

            # Fetch timestamps only for the requested partition, then keep the
            # date window. Loading full memory rows (content + embeddings) here
            # made a short window scale with the whole store.
            timestamps_in_range = [
                ts for ts in await storage.get_memory_timestamps(store=resolve_store(store))
                if ts and start_timestamp <= ts <= end_timestamp
            ]

            # Group by date
            for ts in timestamps_in_range:
                mem_date = datetime.fromtimestamp(ts, tz=timezone.utc).date()
                date_counts[mem_date] += 1

            # Create data points
            current_date = start_date.date()
            while current_date <= end_date.date():
                # For intervals > 1 day, sum counts across the entire interval
                interval_end = current_date + timedelta(days=interval_days)
                count = 0

                # Sum all memories within this interval
                check_date = current_date
                while check_date < interval_end and check_date <= end_date.date():
                    count += date_counts.get(check_date, 0)
                    check_date += timedelta(days=1)

                cumulative += count

                # Convert date to datetime for label generation
                current_datetime = datetime.combine(current_date, datetime.min.time())
                label = _generate_interval_label(current_datetime, period)

                data_points.append(MemoryGrowthPoint(
                    date=current_date.isoformat(),
                    count=count,
                    cumulative=cumulative,
                    label=label
                ))

                current_date += timedelta(days=interval_days)

        except Exception as e:
            logger.warning("Failed to calculate memory growth: %s", _sanitize_log_value(e))
            # Return empty data if calculation fails
            data_points = []

        return MemoryGrowthData(
            data_points=data_points,
            period=period.value
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get memory growth data: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get memory growth data: {str(e)}")


@router.get("/tag-usage", response_model=TagUsageData, tags=["analytics"])
async def get_tag_usage_analytics(
    period: str = Query("all", description="Time period: week, month, all"),
    limit: int = Query(20, description="Maximum number of tags to return"),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get tag usage analytics.

    Returns statistics about tag usage, optionally filtered by time period.
    """
    try:
        memories = await storage.get_all_memories(store=resolve_store(store))
        days = {"week": 7, "month": 30}.get(period)
        if days is not None:
            cutoff_ts = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
            memories = [memory for memory in memories if memory.created_at and memory.created_at >= cutoff_ts]
        # Count each tag once per memory, so duplicates don't skew counts
        # or strengths.
        memory_tag_sets = [
            {tag for tag in (memory.tags or []) if tag} for memory in memories
        ]
        tag_counter = Counter(
            tag for tags in memory_tag_sets for tag in tags
        )
        tag_data = [{"tag": tag, "count": count} for tag, count in tag_counter.items()]
        total_memories = len(memories)

        # Sort by count and limit
        tag_data.sort(key=lambda x: (-x["count"], x["tag"]))
        tag_data = tag_data[:limit]

        # Convert to response format using helper
        tags = calculate_tag_statistics(tag_data, total_memories)

        return TagUsageData(
            tags=tags,
            total_memories=total_memories,
            period=period
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get tag usage analytics: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get tag usage analytics: {str(e)}")


@router.get("/memory-types", response_model=MemoryTypeData, tags=["analytics"])
async def get_memory_type_distribution(
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get distribution of memories by type.

    Returns statistics about how memories are categorized by type.
    """
    try:
        scope = resolve_store(store)
        # Soft-deleted rows are tombstones and must not be counted, otherwise the
        # type breakdown disagrees with the scoped listing and the overview.
        if scope is None:
            store_clause = " WHERE deleted_at IS NULL"
            store_params: tuple = ()
        else:
            store_clause = " WHERE deleted_at IS NULL AND store = ?"
            store_params = (scope,)

        # Try to get accurate counts from storage layer if available
        if hasattr(storage, 'get_type_counts'):
            type_counts_data = await storage.get_type_counts(store=scope)
            type_counts = dict(type_counts_data)
            total_memories = sum(type_counts.values())
        # For Hybrid storage, access underlying SQLite primary storage
        elif hasattr(storage, 'primary') and hasattr(storage.primary, 'conn') and storage.primary.conn:
            # Hybrid storage - access underlying SQLite storage
            cursor = storage.primary.conn.cursor()
            cursor.execute(f"""
                SELECT
                    CASE
                        WHEN memory_type IS NULL OR memory_type = '' THEN 'untyped'
                        ELSE memory_type
                    END as mem_type,
                    COUNT(*) as count
                FROM memories{store_clause}
                GROUP BY mem_type
            """, store_params)
            type_counts = {row[0]: row[1] for row in cursor.fetchall()}

            cursor.execute(f"SELECT COUNT(*) FROM memories{store_clause}", store_params)
            total_memories = cursor.fetchone()[0]
        elif hasattr(storage, 'conn') and storage.conn:
            # Direct SQLite storage
            cursor = storage.conn.cursor()
            cursor.execute(f"""
                SELECT
                    CASE
                        WHEN memory_type IS NULL OR memory_type = '' THEN 'untyped'
                        ELSE memory_type
                    END as mem_type,
                    COUNT(*) as count
                FROM memories{store_clause}
                GROUP BY mem_type
            """, store_params)
            type_counts = {row[0]: row[1] for row in cursor.fetchall()}

            cursor.execute(f"SELECT COUNT(*) FROM memories{store_clause}", store_params)
            total_memories = cursor.fetchone()[0]
        else:
            # Fallback to sampling approach (less accurate for large databases)
            logger.warning("Using sampling approach for memory type distribution - results may not reflect entire database")
            memories = await storage.get_all_memories(store=scope, limit=1000)

            type_counts = defaultdict(int)
            for memory in memories:
                mem_type = memory.memory_type or "untyped"
                type_counts[mem_type] += 1

            total_memories = len(memories)

        # Convert to response format using helper
        types = aggregate_type_statistics(type_counts, total_memories)

        return MemoryTypeData(
            types=types,
            total_memories=total_memories
        )

    except Exception as e:
        logger.error("Failed to get memory type distribution: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get memory type distribution: {str(e)}")


@router.get("/relationship-types", response_model=Dict[str, int], tags=["analytics"])
async def get_relationship_type_distribution(
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get distribution of relationship types in the knowledge graph.

    Returns statistics about typed relationships between memories (v9.0.0+).
    Shows how many edges exist for each relationship type (causes, fixes, etc.).
    """
    try:
        scope = resolve_store(store)
        conn = getattr(storage, "conn", None)
        primary = getattr(storage, "primary", None)
        if conn is None and primary is not None:
            conn = getattr(primary, "conn", None)
        if conn is not None:
            store_clause = ""
            store_params: tuple = ()
            if scope is not None:
                store_clause = "AND source.store = ? AND target.store = ?"
                store_params = (scope, scope)

            rows = conn.execute(
                f"""
                SELECT
                    CASE
                        WHEN mg.relationship_type IS NULL OR mg.relationship_type = '' THEN 'untyped'
                        ELSE mg.relationship_type
                    END AS rel_type,
                    COUNT(*) AS count
                FROM memory_graph mg
                JOIN memories source ON source.content_hash = mg.source_hash
                 AND source.deleted_at IS NULL
                JOIN memories target ON target.content_hash = mg.target_hash
                 AND target.deleted_at IS NULL
                WHERE 1 = 1 {store_clause}
                GROUP BY rel_type
                ORDER BY count DESC, rel_type ASC
                """,
                store_params,
            ).fetchall()
            return {row[0]: row[1] for row in rows}

        graph_data = await storage.get_graph_visualization_data(
            limit=10000, min_connections=1, store=scope
        )
        allowed = {memory.content_hash for memory in await storage.get_all_memories(store=scope)}
        distribution = Counter(
            edge.get("relationship_type") or "untyped"
            for edge in graph_data.get("edges", [])
            if edge.get("source") in allowed and edge.get("target") in allowed
        )
        return dict(distribution)

    except Exception as e:
        logger.error("Failed to get relationship type distribution: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get relationship type distribution: {str(e)}")


class GraphVisualizationData(BaseModel):
    """Graph data for D3.js visualization."""
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    meta: Dict[str, Any]


@router.get("/graph-visualization", response_model=GraphVisualizationData, tags=["analytics"])
async def get_graph_visualization(
    limit: int = Query(1000, description="Maximum number of nodes to include", ge=1, le=10000),
    min_connections: int = Query(1, description="Minimum connections per node", ge=1),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get knowledge graph data for interactive visualization.

    Returns the most connected memories and their typed relationships in D3.js-compatible format
    for force-directed graph rendering (v9.0.0+).

    Nodes are memories, colored by type. Edges are typed relationships.
    """
    try:
        scope = resolve_store(store)
        # Scope the selection inside storage so ``limit`` picks the most connected
        # nodes *of the requested store*. Filtering afterwards let another store's
        # nodes consume the global top slots and left the scoped view empty.
        graph_data = await storage.get_graph_visualization_data(
            limit, min_connections, store=scope
        )
        # How much of the store the graph can show at all, independent of
        # ``limit``: a memory without a memory-to-memory edge is never a node.
        # The total is only shown next to the connected count, and counting
        # every memory is not free on Milvus, so skip it when it has no use.
        connected = await storage.count_connected_memories(store=scope)
        graph_data["meta"]["connected_memories"] = connected
        graph_data["meta"]["total_memories"] = (
            await storage.count_all_memories(store=scope) if connected is not None else None
        )
        return GraphVisualizationData(**graph_data)

    except Exception as e:
        logger.error("Failed to get graph visualization data: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get graph visualization data: {str(e)}")


@router.get("/search-analytics", response_model=SearchAnalytics, tags=["analytics"])
async def get_search_analytics(
    user: AuthenticationResult = Depends(require_read_access)
):
    """
    Get search usage analytics.

    Returns statistics about search patterns and performance.
    This is a placeholder - real implementation would need search logging.
    """
    # Placeholder implementation
    # In a real system, this would analyze search logs
    return SearchAnalytics(
        total_searches=0,
        avg_response_time=None,
        popular_tags=[],
        search_types={}
    )


@router.get("/performance", response_model=PerformanceMetrics, tags=["analytics"])
async def get_performance_metrics(
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_read_access)
):
    """
    Get system performance metrics.

    Returns performance statistics for the memory system.
    """
    # Placeholder implementation
    # In a real system, this would collect actual performance metrics
    return PerformanceMetrics(
        avg_response_time=None,
        memory_usage_mb=None,
        storage_latency=None,
        error_rate=None
    )


@router.get("/activity-heatmap", response_model=ActivityHeatmapResponse, tags=["analytics"])
async def get_activity_heatmap(
    days: int = Query(365, description="Number of days to include in heatmap"),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get activity heatmap data for calendar view.

    Returns daily activity counts for the specified period, with activity levels for color coding.
    """
    try:
        # Only timestamps are needed; ``days + 1`` keeps the inclusive date
        # boundary of the original in-Python window while staying in storage.
        timestamps = [
            ts for ts in await storage.get_memory_timestamps(days=days + 1, store=resolve_store(store))
            if ts is not None
        ]

        # Group by date
        date_counts = defaultdict(int)

        end_date = datetime.now(timezone.utc).date()
        start_date = end_date - timedelta(days=days)

        for timestamp in timestamps:
            mem_date = datetime.fromtimestamp(timestamp, tz=timezone.utc).date()
            if start_date <= mem_date <= end_date:
                date_counts[mem_date] += 1

        # Create heatmap data
        heatmap_data = []
        total_days = 0
        # Levels are relative to the busiest day of the whole window, so the
        # maximum has to be known before the first day is graded.
        max_count = max(date_counts.values(), default=0)

        current_date = start_date
        while current_date <= end_date:
            count = date_counts.get(current_date, 0)
            if count > 0:
                total_days += 1

            # Calculate activity level (0-4)
            if count == 0:
                level = 0
            elif count <= max_count * 0.25:
                level = 1
            elif count <= max_count * 0.5:
                level = 2
            elif count <= max_count * 0.75:
                level = 3
            else:
                level = 4

            heatmap_data.append(ActivityHeatmapData(
                date=current_date.isoformat(),
                count=count,
                level=level
            ))

            current_date += timedelta(days=1)

        return ActivityHeatmapResponse(
            data=heatmap_data,
            total_days=total_days,
            max_count=max_count
        )

    except Exception as e:
        logger.error("Failed to get activity heatmap: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get activity heatmap: {str(e)}")


@router.get("/top-tags", response_model=TopTagsResponse, tags=["analytics"])
async def get_top_tags_report(
    period: str = Query("30d", description="Time period: 7d, 30d, 90d, all"),
    limit: int = Query(
        20, ge=1, le=200, description="Maximum number of tags to return"
    ),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get enhanced top tags report with trends and co-occurrence patterns.

    Returns detailed tag analytics including usage trends and related tags.
    """
    try:
        # Parse period
        if period == "7d":
            days = 7
        elif period == "30d":
            days = 30
        elif period == "90d":
            days = 90
        else:  # "all"
            days = None

        memories = await storage.get_all_memories(store=resolve_store(store))
        if days is not None:
            cutoff_ts = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
            memories = [memory for memory in memories if memory.created_at and memory.created_at >= cutoff_ts]

        # Count each tag once per memory, so duplicates don't skew counts
        # or strengths.
        memory_tag_sets = [
            {tag for tag in (memory.tags or []) if tag} for memory in memories
        ]
        tag_counter = Counter(tag for tags in memory_tag_sets for tag in tags)
        tag_data = [{"tag": tag, "count": count} for tag, count in tag_counter.items()]
        total_memories = len(memories)

        if total_memories == 0:
            return TopTagsResponse(tags=[], period=period)

        # Sort and limit
        tag_data.sort(key=lambda x: (-x["count"], x["tag"]))
        tag_data = tag_data[:limit]

        # Count how often each pair of tags is stored on the same memory.
        # Only the returned tags get counters; every tag can still be a companion.
        pair_counts: Dict[str, Counter] = {
            item["tag"]: Counter() for item in tag_data
        }
        for memory_tags in memory_tag_sets:
            for tag in memory_tags.intersection(pair_counts):
                pair_counts[tag].update(memory_tags - {tag})

        enhanced_tags = []
        for tag_item in tag_data:
            percentage = (tag_item["count"] / total_memories * 100) if total_memories > 0 else 0

            # strength: share of this tag's memories that also carry the other tag
            co_occurring = [
                {
                    "tag": other,
                    "count": count,
                    "strength": round(count / tag_item["count"], 2),
                }
                for other, count in sorted(
                    pair_counts.get(tag_item["tag"], Counter()).items(),
                    key=lambda item: (-item[1], item[0]),
                )[:5]
            ]

            enhanced_tags.append(TopTagsReport(
                tag=tag_item["tag"],
                count=tag_item["count"],
                percentage=round(percentage, 1),
                growth_rate=None,  # Would need historical data
                trending=False,    # Would need trend analysis
                co_occurring_tags=co_occurring
            ))

        return TopTagsResponse(
            tags=enhanced_tags,
            period=period
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get top tags report: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get top tags report: {str(e)}")


@router.get("/activity-breakdown", response_model=ActivityReport, tags=["analytics"])
async def get_activity_breakdown(
    granularity: str = Query("daily", description="Time granularity: hourly, daily, weekly"),
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get activity breakdown and patterns.

    Returns activity statistics by time period, peak times, and streak information.
    """
    try:
        # Get last 90 days of timestamps (adequate for all granularity levels).
        cutoff_ts = (datetime.now(timezone.utc) - timedelta(days=90)).timestamp()
        timestamps = [
            ts for ts in await storage.get_memory_timestamps(days=90, store=resolve_store(store))
            if ts is not None and ts >= cutoff_ts
        ]

        # Group by granularity using helper function
        breakdown, active_days, activity_dates = calculate_activity_time_ranges(timestamps, granularity)

        # Calculate streaks
        activity_dates = sorted(set(activity_dates))
        current_streak = 0
        longest_streak = 0

        if activity_dates:
            # Current streak - check backwards from today
            today = datetime.now(timezone.utc).date()
            activity_dates_set = set(activity_dates)

            # A streak is only "current" if it includes today
            if today in activity_dates_set:
                day_to_check = today
                while day_to_check in activity_dates_set:
                    current_streak += 1
                    day_to_check -= timedelta(days=1)

            # Longest streak - iterate through sorted dates
            temp_streak = 1  # Start at 1, not 0
            longest_streak = 1  # At least 1 if there's any activity

            for i in range(1, len(activity_dates)):
                if activity_dates[i] == activity_dates[i-1] + timedelta(days=1):
                    temp_streak += 1
                    longest_streak = max(longest_streak, temp_streak)
                else:
                    temp_streak = 1  # Reset to 1, not 0

        # Find peak times (top 3)
        sorted_breakdown = sorted(breakdown, key=lambda x: x.count, reverse=True)
        peak_periods = sorted_breakdown[:3]
        peak_times = [item.label for item in peak_periods]

        # Calculate total_days as the span from oldest to newest memory
        total_days = (activity_dates[-1] - activity_dates[0]).days + 1 if len(activity_dates) >= 2 else len(activity_dates)

        return ActivityReport(
            breakdown=breakdown,
            peak_times=peak_times,
            peak_periods=peak_periods,
            active_days=len(active_days),
            total_days=total_days,
            current_streak=current_streak,
            longest_streak=max(longest_streak, current_streak)
        )

    except Exception as e:
        logger.error("Failed to get activity breakdown: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get activity breakdown: {str(e)}")


@router.get("/storage-stats", response_model=StorageStats, tags=["analytics"])
async def get_storage_stats(
    store: str = Query("default", description="Target store partition (default: 'default'). Use 'all' for every store."),
    storage: MemoryStorage = Depends(get_storage),
    user: AuthenticationResult = Depends(require_store_read)
):
    """
    Get storage statistics and largest memories.

    Returns comprehensive storage analytics including size trends and largest memories.
    """
    try:
        # Get basic stats
        if hasattr(storage, 'get_stats'):
            stats = await storage.get_stats()
        else:
            stats = {}

        scope = resolve_store(store)
        total_memories = stats.get("primary_stats", {}).get("total_memories") or stats.get("total_memories") or 0

        if scope is None:
            recent_memories = await storage.get_recent_memories(n=100)
            largest_memories_objs = await storage.get_largest_memories(n=10)
        else:
            scoped_memories = await storage.get_all_memories(store=scope)
            total_memories = len(scoped_memories)
            recent_memories = sorted(scoped_memories, key=lambda memory: memory.created_at or 0, reverse=True)[:100]
            largest_memories_objs = sorted(scoped_memories, key=lambda memory: len(memory.content or ""), reverse=True)[:10]

        # ``total_size_mb`` reports the content bytes held by the selected scope.
        # It previously mixed two units: the database file size for the all-store
        # view and the summed content length for a named store, so the two numbers
        # were not comparable. Aggregate in SQL when the backend exposes a raw
        # connection so the value stays consistent across scopes.
        total_size_mb = None
        raw_conn = getattr(storage, "conn", None)
        if raw_conn is None:
            raw_conn = getattr(getattr(storage, "primary", None), "conn", None)
        if raw_conn is not None:
            try:
                if scope is None:
                    size_cursor = raw_conn.execute(
                        "SELECT COALESCE(SUM(LENGTH(content)), 0) FROM memories WHERE deleted_at IS NULL"
                    )
                else:
                    size_cursor = raw_conn.execute(
                        "SELECT COALESCE(SUM(LENGTH(content)), 0) FROM memories "
                        "WHERE deleted_at IS NULL AND store = ?",
                        (scope,),
                    )
                size_row = size_cursor.fetchone()
                total_size_mb = (float(size_row[0]) if size_row and size_row[0] is not None else 0.0) / (1024 * 1024)
            except Exception as e:
                logger.warning(
                    "Failed to compute scoped content size: %s",
                    _sanitize_log_value(e),
                )
                total_size_mb = None

        if total_size_mb is None:
            total_size_mb = stats.get("primary_stats", {}).get("database_size_mb") or stats.get("database_size_mb") or 0

        # Get recent memories for average size calculation (smaller sample)

        if recent_memories:
            # Calculate average memory size from recent sample
            total_content_length = sum(len(memory.content or "") for memory in recent_memories)
            average_memory_size = total_content_length / len(recent_memories)
        else:
            average_memory_size = 0

        largest_memories = []
        for memory in largest_memories_objs:
            size_bytes = len(memory.content or "")
            content = memory.content or ""
            largest_memories.append(LargestMemory(
                content_hash=memory.content_hash,
                size_bytes=size_bytes,
                size_kb=round(size_bytes / 1024, 2),
                created_at=datetime.fromtimestamp(memory.created_at, tz=timezone.utc).isoformat() if memory.created_at else None,
                tags=memory.tags or [],
                preview=content[:100] + "..." if len(content) > 100 else content
            ))

        # Placeholder growth trend (would need historical data)
        now = datetime.now(timezone.utc)
        growth_trend = [
            GrowthTrendPoint(
                date=(now - timedelta(days=i)).date().isoformat(),
                total_size_mb=round(total_size_mb * (0.9 + i * 0.01), 2),
                memory_count=int(total_memories * (0.9 + i * 0.01))
            )
            for i in range(30, 0, -1)
        ]

        # Storage efficiency (placeholder)
        storage_efficiency = 85.0  # Would calculate based on deduplication, etc.

        return StorageStats(
            total_size_mb=round(total_size_mb, 2),
            average_memory_size=round(average_memory_size, 2),
            largest_memories=largest_memories,
            growth_trend=growth_trend,
            storage_efficiency=storage_efficiency
        )

    except Exception as e:
        logger.error("Failed to get storage stats: %s", _sanitize_log_value(e))
        raise HTTPException(status_code=500, detail=f"Failed to get storage stats: {str(e)}")
