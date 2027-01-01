"""Deduplication must leave a survivor.

`_appears_to_be_duplicate` is a *symmetric* predicate: if A is a near-duplicate of B then
B is a near-duplicate of A. `_identify_forgetting_candidates` asks it once per memory
against the whole list, so both members of a near-duplicate pair are flagged
`potential_duplicate`, both get `can_be_deleted=True` (this reason bypasses the
time-horizon restriction, so it fires at every horizon), and `_apply_forgetting_results`
calls `storage.delete_memory()` on both.

The realistic shape is a note and its slightly edited follow-up: different content, so
genuinely different hashes, but >80% word overlap. Deduplicating them deletes *both*.
"""

import pytest
from datetime import datetime, timedelta, timezone

from mcp_memory_service.consolidation.forgetting import ControlledForgettingEngine
from mcp_memory_service.consolidation.decay import RelevanceScore
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.utils.hashing import generate_content_hash

try:
    import sqlite_vec  # noqa: F401
    SQLITE_VEC_AVAILABLE = True
except ImportError:
    SQLITE_VEC_AVAILABLE = False


ORIGINAL = (
    "The deployment pipeline retries a failed migration three times before it gives up "
    "and rolls the release back to the previous known-good revision of the service."
)
FOLLOW_UP = ORIGINAL + " Confirmed again on staging."
THIRD = ORIGINAL + " Confirmed again on staging and in production."


def _mem(content, h, days_old=1):
    ts = (datetime.now(timezone.utc) - timedelta(days=days_old)).timestamp()
    return Memory(
        content=content,
        content_hash=h,
        tags=["standard"],
        memory_type="observation",
        embedding=[0.1] * 8,
        created_at=ts,
        updated_at=ts,
    )


def _score(h, total=0.9):
    return RelevanceScore(
        memory_hash=h, total_score=total, base_importance=1.0, decay_factor=1.0,
        connection_boost=1.0, access_boost=1.0, metadata={},
    )


# Pairs that share more than 80% of their words and state different facts. In the
# last one, the first text is also the start of the second.
DIFFERENT_FACTS = [
    (
        "Customers on the starter plan may keep their exported reports for at most "
        "30 days after the account is closed.",
        "Customers on the starter plan may keep their exported reports for at most "
        "300 days after the account is closed.",
    ),
    (
        "The nightly cleanup job must be paused before every database migration "
        "because it holds locks on the orders table.",
        "The nightly cleanup job must not be paused before every database migration "
        "because it holds locks on the orders table.",
    ),
    (
        "The staging server of the billing service in Frankfurt listens on port 80",
        "The staging server of the billing service in Frankfurt listens on port 8080",
    ),
]


def _sliding_notes():
    """Five 20-word notes, each two words further along the same text."""
    words = [f"word{i}" for i in range(30)]
    starts = range(0, 10, 2)
    return [_mem(" ".join(words[i : i + 20]), f"hash_{i}") for i in starts]


@pytest.mark.unit
class TestDuplicatePairSurvivor:

    @pytest.fixture
    def engine(self, consolidation_config):
        return ControlledForgettingEngine(consolidation_config)

    async def _deleted(self, engine, memories):
        scores = [_score(m.content_hash) for m in memories]
        results = await engine.process(memories, scores, access_patterns={},
                                       time_horizon="weekly")
        return [r.memory_hash for r in results if r.action_taken == "deleted"]

    @pytest.mark.asyncio
    async def test_near_duplicate_pair_keeps_one_survivor(self, engine):
        """A note and its edited follow-up: at most one may be deleted."""
        memories = [_mem(ORIGINAL, "hash_original"), _mem(FOLLOW_UP, "hash_follow_up")]
        deleted = await self._deleted(engine, memories)
        assert len(deleted) <= 1, (
            "deduplication deleted every copy (%s): nothing is left in storage and only a "
            "JSON backup under the archive path survives" % deleted
        )

    @pytest.mark.asyncio
    async def test_three_near_duplicates_keep_exactly_one(self, engine):
        """Three revisions of the same note: two may go, one must stay."""
        memories = [_mem(ORIGINAL, "hash_original"), _mem(FOLLOW_UP, "hash_follow_up"),
                    _mem(THIRD, "hash_third")]
        deleted = await self._deleted(engine, memories)
        assert len(deleted) == len(memories) - 1, (
            "expected exactly one survivor out of %d near-duplicates, %d were deleted (%s)"
            % (len(memories), len(deleted), deleted)
        )

    @pytest.mark.asyncio
    async def test_survivor_is_the_highest_scoring_copy(self, engine):
        """The copy the system rates highest is the one that stays."""
        memories = [_mem(ORIGINAL, "hash_low"), _mem(FOLLOW_UP, "hash_high")]
        scores = [_score("hash_low", 0.30), _score("hash_high", 0.95)]
        results = await engine.process(memories, scores, access_patterns={},
                                       time_horizon="weekly")
        deleted = [r.memory_hash for r in results if r.action_taken == "deleted"]
        assert "hash_high" not in deleted, (
            "the best-rated copy was deleted and a worse one kept: %s" % deleted
        )

    @pytest.mark.parametrize("short_score, long_score", [(0.95, 0.30), (0.30, 0.95)])
    @pytest.mark.asyncio
    async def test_longer_memory_outlives_the_one_it_contains(
        self, engine, short_score, long_score
    ):
        """A runbook that quotes a short note is not a copy of that note."""
        runbook = ORIGINAL + " Steps: " + " ".join(f"check{i}" for i in range(80))
        memories = [_mem(ORIGINAL, "hash_note"), _mem(runbook, "hash_runbook")]
        scores = [_score("hash_note", short_score), _score("hash_runbook", long_score)]
        results = await engine.process(
            memories, scores, access_patterns={}, time_horizon="weekly"
        )
        deleted = [r.memory_hash for r in results if r.action_taken == "deleted"]
        assert deleted == ["hash_note"]

    @pytest.mark.asyncio
    async def test_notes_that_each_hold_words_of_their_own_all_stay(self, engine):
        """Each note resembles its neighbour, but ends with words only it has."""
        memories = _sliding_notes()
        assert engine._is_near_duplicate_of(memories[0], memories[1])
        assert await self._deleted(engine, memories) == []

    @pytest.mark.asyncio
    async def test_unique_memory_is_never_a_duplicate(self, engine):
        """Control: a memory with no twin is never deleted as a duplicate."""
        deleted = await self._deleted(engine, [_mem(ORIGINAL, "hash_only")])
        assert deleted == []


@pytest.mark.unit
@pytest.mark.skipif(not SQLITE_VEC_AVAILABLE, reason="sqlite-vec not available")
class TestDuplicateSurvivorInRealStorage:
    """End-to-end through the real sqlite-vec backend.

    The unit tests above stop at `action_taken == "deleted"`. This change decides what
    gets deleted from storage, so this test walks the whole path: real
    `SqliteVecMemoryStorage`, real `generate_content_hash` hashes (storage keys on the
    real hash and so does the fix), `forgetting_engine.process()` followed by
    `DreamInspiredConsolidator._apply_forgetting_results()`, then counts what is left.
    Pre-fix, three stored near-duplicates end as zero rows.
    """

    async def _survivors_after_forgetting(self, tmp_path, consolidation_config, contents):
        from mcp_memory_service.consolidation.consolidator import (
            DreamInspiredConsolidator,
        )
        from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

        storage = SqliteVecMemoryStorage(str(tmp_path / "t.db"))
        await storage.initialize()
        try:
            # Oldest first, so the survivor-choice on a score tie is exercised too.
            for days_old, content in enumerate(reversed(contents), start=1):
                memory = _mem(content, generate_content_hash(content), days_old=days_old)
                # skip_semantic_dedup: the bug's precondition is near-duplicates that
                # are already in storage (accumulated outside the dedup time window).
                success, message = await storage.store(memory, skip_semantic_dedup=True)
                assert success, message

            consolidator = DreamInspiredConsolidator(storage, consolidation_config)
            memories = await storage.get_all_memories()
            assert len(memories) == len(contents)
            scores = [_score(m.content_hash) for m in memories]
            results = await consolidator.forgetting_engine.process(
                memories, scores, access_patterns={}, time_horizon="weekly"
            )
            await consolidator._apply_forgetting_results(results)
            return await storage.get_all_memories()
        finally:
            if storage.conn:
                storage.conn.close()

    @pytest.mark.asyncio
    async def test_three_near_duplicates_leave_one_row_in_storage(
        self, tmp_path, consolidation_config
    ):
        survivors = await self._survivors_after_forgetting(
            tmp_path, consolidation_config, [ORIGINAL, FOLLOW_UP, THIRD]
        )
        assert len(survivors) == 1, (
            f"expected exactly one row left in sqlite-vec storage after deduplicating "
            f"3 near-duplicates, found {len(survivors)}"
        )

    @pytest.mark.parametrize("first, second", DIFFERENT_FACTS)
    @pytest.mark.asyncio
    async def test_similar_notes_with_different_facts_both_stay_in_storage(
        self, tmp_path, consolidation_config, first, second
    ):
        survivors = await self._survivors_after_forgetting(
            tmp_path, consolidation_config, [first, second]
        )
        assert {m.content for m in survivors} == {first, second}

    @pytest.mark.asyncio
    async def test_near_duplicate_pair_leaves_one_row_in_storage(
        self, tmp_path, consolidation_config
    ):
        survivors = await self._survivors_after_forgetting(
            tmp_path, consolidation_config, [ORIGINAL, FOLLOW_UP]
        )
        assert len(survivors) == 1, (
            f"expected exactly one row left in sqlite-vec storage after deduplicating "
            f"a near-duplicate pair, found {len(survivors)}"
        )
