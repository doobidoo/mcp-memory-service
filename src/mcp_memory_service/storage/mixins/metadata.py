"""MetadataMixin: update_memory_metadata, batch updates, conflicts, versioning, staleness."""

import json
import logging
import os
import time
import traceback
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional, Set

try:
    from sqlite_vec import serialize_float32
except ImportError:
    pass

from ...models.memory import Memory, MemoryQueryResult
from ...models.ontology import coerce_memory_type
from ...utils.hashing import generate_content_hash
from ...compat import _sanitize_log_value
from ..base import CONFLICT_CHANGED
from ..preconditions import (
    current_values,
    failure_message,
    precondition_holds,
    validate_if_metadata,
)
from ..shared import (
    _access_metadata_merge_sql,
    _exclude_versioned_parent,
    _merge_access_metadata_text,
)

logger = logging.getLogger(__name__)

CONFLICT_TAG = "conflict:unresolved"


def _store_clause(store: Optional[str]) -> Tuple[str, Tuple[str, ...]]:
    """SQL suffix confining a hash-addressed statement to one store (#1875).

    ``None`` and ``"all"`` mean unscoped, the same as on the read paths.
    """
    if store is None or store == "all":
        return "", ()
    return " AND store = ?", (store,)


# Keys of ``updates`` that are columns or handled by name, not custom metadata.
_PROTECTED_UPDATE_FIELDS = frozenset(
    {
        "content",
        "content_hash",
        "tags",
        "memory_type",
        "metadata",
        "embedding",
        "created_at",
        "created_at_iso",
        "updated_at",
        "updated_at_iso",
        "superseded_by",
    }
)


def _invalid_update(updates: Dict[str, Any]) -> Optional[str]:
    """Why ``updates`` cannot be applied, or None if it can."""
    if "tags" in updates and not isinstance(updates["tags"], list):
        return "Tags must be provided as a list of strings"
    if "metadata" in updates and not isinstance(updates["metadata"], dict):
        return "Metadata must be provided as a dictionary"
    return None


def _requested_superseded_by(updates: Dict[str, Any]) -> Optional[str]:
    """The ``superseded_by`` value to store; an empty string clears the column."""
    requested = updates["superseded_by"]
    return None if requested == "" else requested


def _merge_update_into_metadata(
    current: Dict[str, Any], updates: Dict[str, Any]
) -> Dict[str, Any]:
    """The stored custom metadata with the fields of ``updates`` merged in."""
    merged = current.copy()
    merged.update(updates.get("metadata", {}))
    merged.update(
        {k: v for k, v in updates.items() if k not in _PROTECTED_UPDATE_FIELDS}
    )
    if "superseded_by" in updates:
        # Reconcile the legacy JSON value so an export or a JSON-reading
        # backend does not keep hiding the memory after the column changes.
        superseded_by = _requested_superseded_by(updates)
        if superseded_by is None:
            merged.pop("superseded_by", None)
        else:
            merged["superseded_by"] = superseded_by
    return merged


def _tag_set(tags: Optional[str]) -> Set[str]:
    return set(tags.split(",") if tags else [])


def _is_structural_change(
    updates: Dict[str, Any], tags: Tuple[Any, Any], memory_type: Tuple[Any, Any]
) -> bool:
    """Whether an update changes more than custom metadata; pairs are (stored, new)."""
    return (
        _tag_set(tags[0]) != _tag_set(tags[1])
        or memory_type[0] != memory_type[1]
        or "content" in updates
    )


def _updated_timestamps(
    updates: Dict[str, Any],
    stored: Tuple[Any, Any, Any, Any],
    preserve_timestamps: bool,
    structural_change: bool,
    now: float,
) -> Tuple[Any, Any, Any, Any]:
    """New created_at, created_at_iso, updated_at, updated_at_iso from the stored."""
    created_at, created_at_iso, updated_at, updated_at_iso = stored
    now_iso = datetime.utcfromtimestamp(now).isoformat() + "Z"
    if not preserve_timestamps:
        return (
            updates.get("created_at", created_at),
            updates.get("created_at_iso", created_at_iso),
            updates.get("updated_at", now),
            updates.get("updated_at_iso", now_iso),
        )
    if structural_change:
        return created_at, created_at_iso, now, now_iso
    return created_at, created_at_iso, updated_at or now, updated_at_iso or now_iso


def _updated_fields_summary(updates: Dict[str, Any]) -> str:
    """The success message: which fields an applied update changed."""
    names = {
        "tags": "tags",
        "memory_type": "memory_type",
        "metadata": "custom_metadata",
        "superseded_by": "superseded_by",
    }
    fields = [label for key, label in names.items() if key in updates]
    fields.extend(key for key in updates if key not in _PROTECTED_UPDATE_FIELDS)
    fields.append("updated_at")
    return f"Updated fields: {', '.join(fields)}"


# A memory's contradicts partners, read over edges in either direction: the graph
# can hold a pair one-way (a later INSERT OR REPLACE of another relationship type
# overwrites one direction), and get_conflicts() reads only the source < target
# edge, so a pair can be listed through either row's outgoing edge.
_CONTRADICTS_PARTNERS_SQL = (
    "SELECT target_hash FROM memory_graph "
    "WHERE relationship_type = 'contradicts' AND source_hash = :h AND target_hash != :h "
    "UNION "
    "SELECT source_hash FROM memory_graph "
    "WHERE relationship_type = 'contradicts' AND target_hash = :h AND source_hash != :h"
)

# Whether any of those partners is current: neither soft-deleted nor superseded,
# the same condition get_conflicts() applies to both sides of a pair.
_HAS_CURRENT_PARTNER_SQL = (
    f"SELECT 1 FROM memories p WHERE p.content_hash IN ({_CONTRADICTS_PARTNERS_SQL}) "
    "AND p.deleted_at IS NULL AND (p.superseded_by IS NULL OR p.superseded_by = '') "
    "LIMIT 1"
)

# The contradicts edges of one pair while both memories are current. A pair with a
# superseded or deleted side is history, not a conflict. Either direction counts:
# get_conflicts() shows a pair by its source < target edge only, but a lone edge the
# other way keeps the conflict tag on both memories all the same.
_OPEN_CONFLICT_EDGES_SQL = (
    "SELECT g.source_hash, g.target_hash, g.metadata FROM memory_graph g "
    "JOIN memories s ON s.content_hash = g.source_hash "
    "JOIN memories t ON t.content_hash = g.target_hash "
    "WHERE g.relationship_type = 'contradicts' "
    "AND ((g.source_hash = :a AND g.target_hash = :b) "
    "OR (g.source_hash = :b AND g.target_hash = :a)) "
    "AND s.deleted_at IS NULL AND (s.superseded_by IS NULL OR s.superseded_by = '') "
    "AND t.deleted_at IS NULL AND (t.superseded_by IS NULL OR t.superseded_by = '')"
)


class _ConflictChanged(Exception):
    """Raised inside a resolve whose pair is no longer open, to roll it back."""


class MetadataMixin:
    """Mixin providing metadata updates, conflict detection, versioning, and staleness."""

    async def _persist_access_metadata(self, memory: Memory):
        """Persist access tracking metadata (access_count, last_accessed_at) to storage."""
        merged_sql, merged_params = _access_metadata_merge_sql("metadata", memory.metadata)

        def update_metadata():
            # #1464: write only the access keys, not the whole snapshot.
            self.conn.execute(
                f"UPDATE memories SET metadata = {merged_sql} WHERE content_hash = ?",
                (*merged_params, memory.content_hash),
            )
            self._merge_access_metadata_sqlite_rejects([memory])
            self.conn.commit()

        await self._execute_with_retry(update_metadata)

    async def _persist_access_metadata_batch(self, memories: List[Memory]):
        """Batch-persist access metadata for multiple memories in one transaction."""
        if not memories:
            return

        def batch_update():
            # issue #1239: persist BOTH the metadata JSON and the dedicated
            # last_accessed column, so staleness/decay measure disuse (not age).
            # The column is what _apply_stale_days_filter reads.
            # issue #1464: merge only the access keys into the stored JSON, so a
            # metadata update committed after the snapshot was read survives.
            # Memories that carry the same access keys share one statement.
            statements: Dict[str, List[tuple]] = {}
            for m in memories:
                merged_sql, merged_params = _access_metadata_merge_sql("metadata", m.metadata)
                la = m.metadata.get("last_accessed_at")
                last_accessed = int(la) if la is not None else None
                statements.setdefault(merged_sql, []).append(
                    (*merged_params, last_accessed, m.content_hash)
                )
            for merged_sql, rows in statements.items():
                self.conn.executemany(
                    f"UPDATE memories SET metadata = {merged_sql}, last_accessed = ? "
                    "WHERE content_hash = ? AND deleted_at IS NULL",
                    rows,
                )
            self._merge_access_metadata_sqlite_rejects(memories)
            self.conn.commit()

        await self._execute_with_retry(batch_update)

    def _merge_access_metadata_sqlite_rejects(self, memories: List[Memory]) -> None:
        """Merge access keys in Python into rows SQLite's JSON functions reject.

        The SQL merge leaves such rows unchanged (see
        ``_access_metadata_merge_sql``). This runs in the caller's transaction,
        before its commit, and only touches the access keys.
        """
        by_hash = {m.content_hash: m for m in memories}
        hashes = list(by_hash)
        for start in range(0, len(hashes), 500):
            chunk = hashes[start:start + 500]
            placeholders = ",".join("?" * len(chunk))
            rejected = self.conn.execute(
                "SELECT content_hash, metadata FROM memories "
                f"WHERE content_hash IN ({placeholders}) AND deleted_at IS NULL "
                "AND metadata IS NOT NULL AND metadata != '' AND NOT json_valid(metadata)",
                chunk,
            ).fetchall()
            for content_hash, stored in rejected:
                self.conn.execute(
                    "UPDATE memories SET metadata = ? WHERE content_hash = ?",
                    (_merge_access_metadata_text(stored, by_hash[content_hash].metadata), content_hash),
                )

    def _read_merge_write_metadata(
        self,
        content_hash: str,
        updates: Dict[str, Any],
        preserve_timestamps: bool,
        store: Optional[str],
        if_metadata: Optional[Dict[str, Any]],
    ) -> Optional[str]:
        """Apply one metadata update to the row as it is now.

        Runs in the caller's SAVEPOINT, under the write lock.

        Returns None when the row was updated, otherwise the reason it was not;
        nothing is written and no sync event is logged in that case.
        """
        store_sql, store_params = _store_clause(store)
        row = self.conn.execute(
            "SELECT tags, memory_type, metadata, "
            "created_at, created_at_iso, updated_at, updated_at_iso "
            "FROM memories WHERE content_hash = ? AND deleted_at IS NULL" + store_sql,
            (content_hash, *store_params),
        ).fetchone()
        if not row:
            return f"Memory with hash {content_hash} not found"
        invalid = _invalid_update(updates)
        if invalid:
            return invalid

        current_tags, current_type, metadata_json, *timestamps = row
        current_metadata = self._safe_json_loads(
            metadata_json, "update_memory_metadata"
        )
        if if_metadata is not None and not precondition_holds(
            if_metadata, current_metadata
        ):
            return failure_message(current_values(if_metadata, current_metadata))
        new_tags = ",".join(updates["tags"]) if "tags" in updates else current_tags
        new_type = updates.get("memory_type", current_type)
        structural_change = _is_structural_change(
            updates, (current_tags, new_tags), (current_type, new_type)
        )
        now = time.time()
        new_timestamps = _updated_timestamps(
            updates, tuple(timestamps), preserve_timestamps, structural_change, now
        )
        set_sql, set_params = self._superseded_by_assignment(updates, now)
        self.conn.execute(
            "UPDATE memories SET tags = ?, memory_type = ?, metadata = ?, "
            "created_at = ?, created_at_iso = ?, updated_at = ?, updated_at_iso = ?"
            + set_sql
            + " WHERE content_hash = ? AND deleted_at IS NULL"
            + store_sql,
            (
                new_tags,
                new_type,
                json.dumps(_merge_update_into_metadata(current_metadata, updates)),
                *new_timestamps,
                *set_params,
                content_hash,
                *store_params,
            ),
        )
        self._log_metadata_update(content_hash, updates, new_timestamps[2])
        return None

    @staticmethod
    def _superseded_by_assignment(
        updates: Dict[str, Any], now: float
    ) -> Tuple[str, List[Any]]:
        """SET suffix and parameters for an explicitly requested ``superseded_by``.

        Fix for bug #1352. The column is touched only when the caller asks:
        rewriting it on every unrelated update could undo a supersession.
        """
        if "superseded_by" not in updates:
            return "", []
        superseded_by = _requested_superseded_by(updates)
        # Issue #1724 follow-up (review): superseded_at is the historical instant
        # the row ceased being current. Stamp it only on the actual current ->
        # superseded transition; preserve the original on retries / re-points, and
        # clear it when superseded_by is cleared. (Column refs inside the CASE see
        # pre-update values.)
        return (
            ", superseded_by = ?, superseded_at = CASE "
            "WHEN ? IS NULL THEN NULL "
            "WHEN superseded_by IS NULL OR superseded_by = '' THEN ? "
            "ELSE superseded_at END"
        ), [superseded_by, superseded_by, now]

    def _log_metadata_update(
        self, content_hash: str, updates: Dict[str, Any], updated_at: Any
    ) -> None:
        """Append the sync event for a row just updated, in the same SAVEPOINT."""
        if not hasattr(self, "_append_sync_event"):
            return
        payload = {
            "content_hash": content_hash,
            "updates": updates,
            "updated_at": updated_at,
        }
        if "superseded_by" in updates:
            # Issue #1773: carry the origin's superseded_at (the CASE in the UPDATE
            # may have kept an earlier instant) so receivers never re-stamp it.
            payload["superseded_at"] = self._read_superseded_at(content_hash)
        self._append_sync_event(self.conn, "update_metadata", content_hash, payload)

    async def update_memory_metadata(
        self,
        content_hash: str,
        updates: Dict[str, Any],
        preserve_timestamps: bool = True,
        store: Optional[str] = None,
        if_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Update memory metadata without recreating the entire memory entry.

        With ``store`` set (other than ``"all"``), a memory in another store
        is reported as not found and left untouched (#1875).

        With ``if_metadata`` set, the update applies only while each named
        metadata key still equals the expected value (``None``: key absent).
        Of two callers that expect the same state and change it, only one is
        applied. The other gets ``(False, failure_message(...))`` with the
        current values (#2269).

        The row is read, checked, merged and written under one write lock for
        every caller, so ``updates`` is always merged into the stored metadata
        as it is now, not into a copy read before another writer committed.
        """
        try:
            if not self.conn:
                return False, "Database not initialized"

            invalid = None if if_metadata is None else validate_if_metadata(if_metadata)
            if invalid:
                return False, invalid

            def _do_update():
                # SAVEPOINT so a failure (UPDATE or event append) rolls back atomically
                # WITHIN this serialized operation — never with a bare rollback outside the
                # lock, which could discard another worker's transaction (greptile P1).
                # The read is inside it too (#2269). The write lock is taken first: a
                # transaction that starts with a read cannot wait for another process
                # (busy_timeout does not apply to the upgrade), it fails as locked. A
                # retry after a locked database starts over with a new read.
                began = not self.conn.in_transaction
                if began:
                    self.conn.execute("BEGIN IMMEDIATE")
                sp = f"update_meta_{os.urandom(4).hex()}"
                try:
                    self.conn.execute(f"SAVEPOINT {sp}")
                    try:
                        refusal = self._read_merge_write_metadata(
                            content_hash,
                            updates,
                            preserve_timestamps,
                            store,
                            if_metadata,
                        )
                        self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                    except Exception:
                        # Fail-closed (ADR-0008): discard the UPDATE and the
                        # event together.
                        self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                        self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                        raise
                except Exception:
                    if began:
                        self.conn.rollback()
                    raise
                if refusal is not None:
                    # Nothing was written: only give up the lock taken here, and leave
                    # a transaction that was already open to its owner.
                    if began:
                        self.conn.rollback()
                    return refusal
                try:
                    self.conn.commit()
                except Exception:
                    # The SAVEPOINT is already RELEASE'd, so a failed commit can't be undone
                    # by a savepoint rollback — roll the whole transaction back so the update
                    # does not linger pending and leak into a later write (greptile P1).
                    self.conn.rollback()
                    raise
                return None

            refusal = await self._execute_with_retry(_do_update)
            if refusal is not None:
                return False, refusal

            logger.info("Successfully updated metadata for memory %s", _sanitize_log_value(content_hash))
            return True, _updated_fields_summary(updates)

        except Exception as e:
            error_msg = f"Error updating memory metadata: {str(e)}"
            logger.error(
                "%s\n%s",
                _sanitize_log_value(error_msg),
                _sanitize_log_value(traceback.format_exc()),
            )
            return False, error_msg

    async def update_memories_batch(self, memories: List[Memory], preserve_timestamps: bool = False) -> List[bool]:
        """Update multiple memories in a single database transaction."""
        if not memories:
            return []

        try:
            if not self.conn:
                return [False] * len(memories)

            results = [False] * len(memories)
            now = time.time()
            now_iso = datetime.utcfromtimestamp(now).isoformat() + "Z"

            def _batch_update():
                cursor = self.conn.cursor()
                for idx, memory in enumerate(memories):
                    try:
                        cursor.execute(
                            """
                            SELECT content, tags, memory_type, metadata, created_at, created_at_iso,
                                   updated_at, updated_at_iso
                            FROM memories WHERE content_hash = ? AND deleted_at IS NULL
                        """,
                            (memory.content_hash,),
                        )

                        row = cursor.fetchone()
                        if not row:
                            logger.warning("Memory %s not found during batch update", _sanitize_log_value(memory.content_hash))
                            continue

                        (content, current_tags, current_type, current_metadata_str,
                         created_at, created_at_iso, current_updated_at, current_updated_at_iso) = row

                        current_metadata = self._safe_json_loads(current_metadata_str, "update_memories_batch")

                        if memory.metadata:
                            merged_metadata = current_metadata.copy()
                            merged_metadata.update(memory.metadata)
                        else:
                            merged_metadata = current_metadata

                        new_tags = ",".join(memory.tags) if memory.tags else current_tags
                        new_type = memory.memory_type if memory.memory_type else current_type

                        structural_change = (
                            set(new_tags.split(",") if new_tags else [])
                            != set(current_tags.split(",") if current_tags else [])
                            or new_type != current_type
                        )
                        if preserve_timestamps and not structural_change:
                            mem_updated_at = current_updated_at if current_updated_at else now
                            mem_updated_at_iso = current_updated_at_iso if current_updated_at_iso else now_iso
                        else:
                            mem_updated_at = now
                            mem_updated_at_iso = now_iso

                        cursor.execute(
                            """
                            UPDATE memories SET
                                tags = ?, memory_type = ?, metadata = ?,
                                updated_at = ?, updated_at_iso = ?
                            WHERE content_hash = ? AND deleted_at IS NULL
                        """,
                            (
                                new_tags,
                                new_type,
                                json.dumps(merged_metadata),
                                mem_updated_at,
                                mem_updated_at_iso,
                                memory.content_hash,
                            ),
                        )

                        results[idx] = True

                    except Exception as e:
                        logger.warning("Failed to update memory %s in batch: %s", _sanitize_log_value(memory.content_hash), _sanitize_log_value(str(e)))
                        continue

                self.conn.commit()

            await self._execute_with_retry(_batch_update)

            success_count = sum(results)
            logger.info("Batch update completed: %s/%s memories updated successfully", success_count, len(memories))

            return results

        except Exception as e:
            if self.conn:
                await self._run_in_thread(self.conn.rollback)
            logger.error(
                "Batch update failed: %s\n%s",
                _sanitize_log_value(str(e)),
                _sanitize_log_value(traceback.format_exc()),
            )
            return [False] * len(memories)

    def _read_superseded_at(self, content_hash: str) -> float | None:
        """Return the row's superseded_at as written by the current transaction."""
        row = self.conn.execute(
            "SELECT superseded_at FROM memories WHERE content_hash = ? AND deleted_at IS NULL",
            (content_hash,),
        ).fetchone()
        return row[0] if row else None

    def _append_supersede_event(self, content_hash: str) -> None:
        """Log a supersede of ``content_hash`` for delta-sync peers (issue #1773).

        Runs inside the caller's transaction/savepoint, so the UPDATE and the event
        commit or roll back together (ADR-0008). The event is an ``update_metadata``
        whose ``updates`` holds only ``superseded_by``, a field peers already treat as
        protected, and whose ``superseded_at`` sits at the payload top level, where a
        peer without #1773 never reads it. Both values and ``updated_at`` are read back
        from the row, so receivers write the origin's values instead of re-stamping.
        """
        if not hasattr(self, '_append_sync_event'):
            return
        row = self.conn.execute(
            "SELECT superseded_by, superseded_at, updated_at FROM memories "
            "WHERE content_hash = ? AND deleted_at IS NULL",
            (content_hash,),
        ).fetchone()
        if row is None:
            return
        superseded_by, superseded_at, updated_at = row
        payload = {
            'content_hash': content_hash,
            'updates': {'superseded_by': superseded_by},
            'superseded_at': superseded_at,
            'updated_at': updated_at,
        }
        self._append_sync_event(self.conn, 'update_metadata', content_hash, payload)

    def _supersede_with_event(self, winner_hash: str, loser_hash: str, now: float) -> None:
        """Point ``loser_hash`` at ``winner_hash`` and log the change for sync peers.

        Issue #1724 / follow-up review: stamp superseded_at only on the actual
        current -> superseded transition. A retried call (same winner) or a re-point
        keeps the ORIGINAL replacement moment — re-stamping would corrupt the
        historical instant that point-in-time queries rely on. (CASE sees pre-update
        values.) A retry that changes nothing logs no event.
        """
        before = self.conn.execute(
            "SELECT superseded_by FROM memories WHERE content_hash = ? AND deleted_at IS NULL",
            (loser_hash,),
        ).fetchone()
        cur = self.conn.execute(
            "UPDATE memories SET superseded_by = ?, "
            "superseded_at = CASE WHEN superseded_by IS NULL OR superseded_by = '' "
            "THEN ? ELSE superseded_at END "
            "WHERE content_hash = ? AND deleted_at IS NULL",
            (winner_hash, now, loser_hash),
        )
        if cur.rowcount > 0 and before is not None and before[0] != winner_hash:
            self._append_supersede_event(loser_hash)
        if cur.rowcount > 0:
            # Issue #1840: the loser no longer keeps its conflicts alive.
            self._clear_stale_conflict_tags(self._contradicts_partners(loser_hash))

    def _contradicts_partners(self, content_hash: str) -> List[str]:
        """Hashes linked to ``content_hash`` by a contradicts edge, either direction."""
        return [
            row[0]
            for row in self.conn.execute(_CONTRADICTS_PARTNERS_SQL, {"h": content_hash})
        ]

    def _find_stale_conflict_tags(self, hashes) -> List[Tuple[str, str]]:
        """Current rows among ``hashes`` tagged conflict:unresolved with no current partner.

        Returns ``(content_hash, tags_without_the_conflict_tag)`` pairs. Superseded and
        deleted rows are skipped: they keep their own tags as history.
        """
        stale = []
        for content_hash in dict.fromkeys(h for h in hashes if h):
            row = self.conn.execute(
                "SELECT tags FROM memories WHERE content_hash = ? AND deleted_at IS NULL "
                "AND (superseded_by IS NULL OR superseded_by = '')",
                (content_hash,),
            ).fetchone()
            if not row or not row[0]:
                continue
            tags = [t.strip() for t in row[0].split(",") if t.strip()]
            if CONFLICT_TAG not in tags:
                continue
            if self.conn.execute(_HAS_CURRENT_PARTNER_SQL, {"h": content_hash}).fetchone():
                continue
            stale.append((content_hash, ",".join(t for t in tags if t != CONFLICT_TAG)))
        return stale

    def _clear_stale_conflict_tags(self, hashes) -> int:
        """Issue #1840: drop conflict:unresolved where no current conflict partner remains.

        Synchronous, on the caller's connection and inside the caller's transaction or
        savepoint, so the clearing lands or vanishes with the supersede or delete that
        caused it. Clear-only: it never adds the tag. Like _record_conflicts() and
        resolve_conflict(), it logs no sync event and leaves updated_at alone. A peer
        that applies the supersede or delete through sync does not clear inline; its
        reconcile_conflict_tags() pass does.
        """
        stale = self._find_stale_conflict_tags(hashes)
        for content_hash, tags in stale:
            self.conn.execute(
                "UPDATE memories SET tags = ? WHERE content_hash = ? AND deleted_at IS NULL",
                (tags, content_hash),
            )
        return len(stale)

    async def reconcile_conflict_tags(self, dry_run: bool = True) -> Dict[str, Any]:
        """Clear conflict:unresolved from current memories with no current partner (#1840).

        Catches what the inline cleanup does not reach: tags written before the fix,
        bulk deletes, sync-applied tombstones, and direct metadata supersedes.
        dry_run=True (default) only reports.
        """
        if not self.conn:
            return {"supported": False}

        def _reconcile():
            sp = f"reconcile_conflict_tags_{os.urandom(4).hex()}"
            self.conn.execute(f"SAVEPOINT {sp}")
            try:
                candidates = [
                    row[0]
                    for row in self.conn.execute(
                        "SELECT content_hash FROM memories WHERE deleted_at IS NULL "
                        "AND (superseded_by IS NULL OR superseded_by = '') AND tags LIKE ?",
                        (f"%{CONFLICT_TAG}%",),
                    )
                ]
                stale = self._find_stale_conflict_tags(candidates)
                if not dry_run:
                    for content_hash, tags in stale:
                        self.conn.execute(
                            "UPDATE memories SET tags = ? WHERE content_hash = ? "
                            "AND deleted_at IS NULL",
                            (tags, content_hash),
                        )
                self.conn.execute(f"RELEASE SAVEPOINT {sp}")
            except Exception:
                self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                raise
            if not dry_run:
                self.conn.commit()
            return [content_hash for content_hash, _ in stale]

        # Same lock StoreMixin holds across its INSERT/commit sequence, so the commit
        # below cannot land between a concurrent store()'s insert and its commit.
        async with self._savepoint_lock:
            stale_hashes = await self._execute_with_retry(_reconcile)
        return {
            "supported": True,
            "dry_run": dry_run,
            "found": len(stale_hashes),
            "cleared": 0 if dry_run else len(stale_hashes),
            "hashes": [h[:12] for h in stale_hashes[:20]],
        }

    async def reference_candidates(self, prefix: str, store: str) -> list[str]:
        """Find up to two current hashes in one store to establish uniqueness."""
        def lookup() -> list[str]:
            rows = self.conn.execute(
                "SELECT content_hash FROM memories WHERE content_hash GLOB ? "
                "AND store = ? AND deleted_at IS NULL "
                "AND COALESCE(superseded_by, '') = '' LIMIT 2",
                (prefix + "*", store),
            )
            return [row[0] for row in rows]

        return await self._execute_with_retry(lookup)

    async def apply_reference(
        self, old: str, new: str, store: str, reference: dict
    ) -> bool:
        """Recheck both endpoints under the writer lock before linking them."""
        def link() -> bool:
            with self.conn:
                self.conn.execute("BEGIN IMMEDIATE")
                current = self.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE content_hash IN (?, ?) "
                    "AND store = ? AND deleted_at IS NULL "
                    "AND COALESCE(superseded_by, '') = ''",
                    (old, new, store),
                ).fetchone()[0]
                if current != 2:
                    return False
                now = time.time()
                if reference["scope"] == "full":
                    self._supersede_with_event(new, old, now)
                else:
                    self.conn.execute(
                        "INSERT INTO memory_graph (source_hash, target_hash, "
                        "similarity, connection_types, metadata, created_at, "
                        "relationship_type) VALUES (?, ?, 1.0, ?, ?, ?, ?)",
                        (old, new, '["explicit"]', json.dumps(reference), now,
                         "partially_superseded_by"),
                    )
                return True

        async with self._savepoint_lock:
            return await self._execute_with_retry(link)

    async def partial_references(
        self, hashes: set[str], store: Optional[str]
    ) -> list[dict]:
        """Read outgoing corrections for one page, scoped to both endpoints."""
        if not hashes:
            return []

        def lookup() -> list[dict]:
            marks = ",".join("?" for _ in hashes)
            rows = self.conn.execute(
                "SELECT g.source_hash, g.target_hash, g.metadata, g.created_at "
                "FROM memory_graph g JOIN memories a ON a.content_hash = g.source_hash "
                "JOIN memories b ON b.content_hash = g.target_hash AND b.store = a.store "
                f"WHERE g.source_hash IN ({marks}) AND (? IS NULL OR a.store = ?) "
                "AND a.deleted_at IS NULL "
                "AND g.relationship_type = 'partially_superseded_by' "
                "AND b.deleted_at IS NULL AND COALESCE(b.embedding_pending, 0) = 0 "
                "ORDER BY g.created_at DESC",
                (*hashes, store, store),
            )
            columns = [column[0] for column in rows.description]
            return [dict(zip(columns, row)) for row in rows]

        return await self._execute_with_retry(lookup)

    async def mark_superseded_batch(self, pairs: list[tuple[str, str]]) -> int:
        """Mark memories as superseded in a single transaction."""
        if not pairs or not self.conn:
            return 0

        def _batch_mark():
            now = time.time()
            # SAVEPOINT: the UPDATEs and their sync events land or vanish together
            # (fail-closed, ADR-0008), as in update_memory_metadata.
            sp = f"supersede_batch_{os.urandom(4).hex()}"
            self.conn.execute(f"SAVEPOINT {sp}")
            try:
                for winner, loser in pairs:
                    self._supersede_with_event(winner, loser, now)
                self.conn.execute(f"RELEASE SAVEPOINT {sp}")
            except Exception:
                self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                raise
            self.conn.commit()
            return len(pairs)

        try:
            return await self._execute_with_retry(_batch_mark)
        except Exception as e:
            logger.error("mark_superseded_batch failed: %s", _sanitize_log_value(str(e)))
            if self.conn:
                await self._run_in_thread(self.conn.rollback)
            return 0

    @staticmethod
    def _effective_confidence(
        confidence: Optional[float],
        last_accessed: Optional[float],
        created_at: Optional[float] = None,
        now: Optional[float] = None,
    ) -> float:
        """Compute time-decayed confidence score."""
        decay_window = float(os.environ.get("MEMORY_DECAY_WINDOW_DAYS", "0"))
        if decay_window <= 0:
            return confidence if confidence is not None else 1.0
        decay_rate = 0.5
        ts_now = now or time.time()
        reference = last_accessed or created_at or ts_now
        days_since = (ts_now - reference) / 86400.0
        staleness = days_since / decay_window
        decay = max(0.0, 1.0 - staleness * decay_rate)
        return round((confidence if confidence is not None else 1.0) * decay, 4)

    def _detect_conflicts(
        self, new_hash: str, new_content: str, embedding, exclude_hash: Optional[str] = None,
        store: Optional[str] = None,
    ) -> list:
        """Detect conflicting active memories for a newly stored memory.

        With ``store`` set (other than ``"all"``) only memories of that store are
        compared: _record_conflicts() tags the other memory and links the pair,
        which a caller confined to one store must not do to another
        (GHSA-989p-hfjf-q97q).
        """
        from difflib import SequenceMatcher

        SIMILARITY_THRESHOLD = 0.95
        DIVERGENCE_THRESHOLD = 0.20

        if not self.conn or embedding is None:
            return []

        # Qualified: memory_embeddings has a store column as well.
        confined = store not in (None, "all")
        store_sql = " AND m.store = ?" if confined else ""
        store_params = (store,) if confined else ()
        try:
            cursor = self.conn.execute(
                f"""SELECT m.content_hash, m.content,
                          vec_distance_cosine(me.content_embedding, ?) as distance
                   FROM memories m
                   JOIN memory_embeddings me ON m.rowid = me.rowid
                   WHERE m.deleted_at IS NULL
                     AND (m.superseded_by IS NULL OR m.superseded_by = '')
                     AND m.content_hash NOT IN (?, ?){store_sql}
                   ORDER BY distance ASC
                   LIMIT 5""",
                (
                    serialize_float32(embedding),
                    new_hash,
                    exclude_hash if exclude_hash is not None else new_hash,
                    *store_params,
                ),
            )
            candidates = cursor.fetchall()
        except Exception as e:
            logger.warning("Conflict detection query failed: %s", _sanitize_log_value(str(e)))
            return []

        conflicts = []
        for cand_hash, cand_content, distance in candidates:
            similarity = max(0.0, 1.0 - float(distance))
            if similarity < SIMILARITY_THRESHOLD:
                continue

            ratio = SequenceMatcher(None, new_content.lower(), cand_content.lower()).ratio()
            divergence = 1.0 - ratio
            if divergence < DIVERGENCE_THRESHOLD:
                continue

            conflicts.append({
                "existing_hash": cand_hash,
                "existing_content": cand_content,
                "similarity": round(similarity, 4),
                "divergence": round(divergence, 4),
            })

        return conflicts

    async def _record_conflicts(self, new_hash: str, conflicts: list) -> None:
        """Tag conflicting memories and create graph edges."""
        import json as _json  # inline import

        def _record_all_conflicts():
            for c in conflicts:
                existing_hash = c["existing_hash"]
                metadata = _json.dumps({
                    "similarity": c["similarity"],
                    "divergence": c["divergence"],
                    "detected_at": time.time(),
                })

                for h in (new_hash, existing_hash):
                    cursor = self.conn.execute(
                        "SELECT tags FROM memories WHERE content_hash = ?", (h,)
                    )
                    row = cursor.fetchone()
                    if row:
                        tags = row[0] or ""
                        if "conflict:unresolved" not in tags:
                            new_tags = f"{tags},conflict:unresolved" if tags else "conflict:unresolved"
                            self.conn.execute(
                                "UPDATE memories SET tags = ? WHERE content_hash = ? AND deleted_at IS NULL",
                                (new_tags, h),
                            )

                connection_types_json = _json.dumps(["semantic"])
                now = time.time()
                for src, tgt in ((new_hash, existing_hash), (existing_hash, new_hash)):
                    self.conn.execute(
                        """INSERT OR REPLACE INTO memory_graph
                           (source_hash, target_hash, similarity, connection_types,
                            metadata, created_at, relationship_type)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (src, tgt, c["similarity"], connection_types_json,
                         metadata, now, "contradicts"),
                    )

            self.conn.commit()

        await self._execute_with_retry(_record_all_conflicts)
        logger.info("Recorded %s conflict(s) for %s", len(conflicts), _sanitize_log_value(new_hash[:8]))

    async def get_conflicts(self) -> list:
        """Return all unresolved conflict pairs."""
        if not self.conn:
            return []

        try:
            def _get_conflicts():
                cursor = self.conn.execute(
                    """SELECT g.source_hash, g.target_hash, g.similarity, g.metadata,
                              m1.content AS content_a, m2.content AS content_b
                       FROM memory_graph g
                       JOIN memories m1 ON m1.content_hash = g.source_hash
                       JOIN memories m2 ON m2.content_hash = g.target_hash
                       WHERE g.relationship_type = 'contradicts'
                       AND m1.deleted_at IS NULL AND (m1.superseded_by IS NULL OR m1.superseded_by = '')
                       AND m2.deleted_at IS NULL AND (m2.superseded_by IS NULL OR m2.superseded_by = '')
                       AND g.source_hash < g.target_hash"""
                )
                return cursor.fetchall()

            results = []
            for row in await self._execute_with_retry(_get_conflicts):
                meta = self._safe_json_loads(row[3], "get_conflicts") if row[3] else {}
                results.append({
                    "hash_a": row[0],
                    "hash_b": row[1],
                    "content_a": row[4],
                    "content_b": row[5],
                    "similarity": row[2],
                    "divergence": meta.get("divergence"),
                    "detected_at": meta.get("detected_at"),
                })
            return results
        except Exception as e:
            logger.error("get_conflicts error: %s", _sanitize_log_value(str(e)))
            return []

    async def resolve_conflict(
        self, winner_hash: str, loser_hash: str, only_if_open: bool = False
    ) -> Tuple[bool, str]:
        """Resolve a conflict: supersede loser, boost winner confidence.

        With only_if_open the pair is read again in the transaction that supersedes
        the loser. If it was dismissed, or either memory was superseded or deleted,
        nothing changes and the message is CONFLICT_CHANGED.
        """
        try:
            if not self.conn:
                return False, "Database not initialized"
            if winner_hash == loser_hash:
                return False, "Winner and loser must be different memories"

            def _check_both_exist():
                for h, label in ((winner_hash, "Winner"), (loser_hash, "Loser")):
                    cursor = self.conn.execute(
                        "SELECT content_hash FROM memories WHERE content_hash = ? AND deleted_at IS NULL",
                        (h,),
                    )
                    if not cursor.fetchone():
                        return label, h
                return None

            # With only_if_open a deleted memory is one more way to be closed.
            missing = None if only_if_open else (
                await self._execute_with_retry(_check_both_exist)
            )
            if missing:
                label, h = missing
                return False, f"{label} memory {h} not found or deleted"

            now = time.time()

            def _do_resolve():
                # SAVEPOINT around every write: the supersede, its sync event (#1773),
                # the winner's confidence and the tag cleanup land or vanish together
                # (fail-closed, ADR-0008). On a clean connection this savepoint is the
                # outermost transaction, so it is released only after the last write.
                sp = f"resolve_conflict_{os.urandom(4).hex()}"
                self.conn.execute(f"SAVEPOINT {sp}")
                try:
                    # This read and the writes below share one snapshot: if another
                    # process commits in between, SQLite refuses the first write
                    # and _execute_with_retry() starts over with a new read.
                    if only_if_open:
                        self._require_open_conflict(winner_hash, loser_hash)
                    self._supersede_with_event(winner_hash, loser_hash, now)

                    self.conn.execute(
                        "UPDATE memories SET confidence = 1.0, last_accessed = ? WHERE content_hash = ? AND deleted_at IS NULL",
                        (int(now), winner_hash),
                    )

                    # The loser is out of every conflict now. The winner keeps the tag
                    # while it still contradicts another current memory (#1840);
                    # _supersede_with_event() already cleared the loser's other partners.
                    cursor = self.conn.execute(
                        "SELECT tags FROM memories WHERE content_hash = ? AND deleted_at IS NULL",
                        (loser_hash,),
                    )
                    row = cursor.fetchone()
                    if row and row[0]:
                        tags = [t.strip() for t in row[0].split(",") if t.strip() != CONFLICT_TAG]
                        self.conn.execute(
                            "UPDATE memories SET tags = ? WHERE content_hash = ? AND deleted_at IS NULL",
                            (",".join(tags), loser_hash),
                        )
                    self._clear_stale_conflict_tags([winner_hash])
                    self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                except Exception:
                    self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                    self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                    raise
                try:
                    self.conn.commit()
                except Exception:
                    self.conn.rollback()
                    raise

            await self._execute_with_retry(_do_resolve)
            logger.info("Conflict resolved: %s wins over %s", _sanitize_log_value(winner_hash[:8]), _sanitize_log_value(loser_hash[:8]))
            return True, f"Conflict resolved: {winner_hash[:8]} supersedes {loser_hash[:8]}"

        except _ConflictChanged:
            return False, CONFLICT_CHANGED
        except Exception as e:
            logger.error("resolve_conflict error: %s", _sanitize_log_value(str(e)))
            return False, str(e)

    def _open_conflict_edges(self, hash_a: str, hash_b: str) -> list:
        """The pair's contradicts edges, or [] once it is no longer a conflict."""
        return self.conn.execute(
            _OPEN_CONFLICT_EDGES_SQL, {"a": hash_a, "b": hash_b}
        ).fetchall()

    def _require_open_conflict(self, hash_a: str, hash_b: str) -> None:
        if not self._open_conflict_edges(hash_a, hash_b):
            raise _ConflictChanged

    async def dismiss_conflict(self, hash_a: str, hash_b: str) -> Tuple[bool, str]:
        """Dismiss a conflict that is not one: keep both memories, close the pair.

        The pair's contradicts edges become ``related`` ones that record the
        dismissal, so get_conflicts() no longer lists it. Each memory loses
        conflict:unresolved unless it still contradicts another current memory.
        Content, confidence and supersession stay as they are.
        """
        if not self.conn:
            return False, "Database not initialized"
        try:
            async with self._savepoint_lock:
                dismissed = await self._execute_with_retry(
                    lambda: self._dismiss_conflict_rows(hash_a, hash_b)
                )
        except Exception as e:
            logger.error("dismiss_conflict error: %s", _sanitize_log_value(str(e)))
            return False, str(e)
        if not dismissed:
            return False, f"No unresolved conflict between {hash_a} and {hash_b}"
        logger.info(
            "Conflict dismissed: %s and %s",
            _sanitize_log_value(hash_a[:8]), _sanitize_log_value(hash_b[:8]),
        )
        return True, (
            f"Conflict dismissed: {hash_a[:8]} and {hash_b[:8]} both stay current"
        )

    def _dismiss_conflict_rows(self, hash_a: str, hash_b: str) -> int:
        """Relabel the pair's edges and clear its tags. Returns the edge count."""
        sp = f"dismiss_conflict_{os.urandom(4).hex()}"
        self.conn.execute(f"SAVEPOINT {sp}")
        try:
            edges = self._open_conflict_edges(hash_a, hash_b)
            for source, target, raw in edges:
                metadata = self._safe_json_loads(raw, "dismiss_conflict") if raw else {}
                metadata.update(dismissed_from="contradicts", dismissed_at=time.time())
                self.conn.execute(
                    "UPDATE memory_graph "
                    "SET relationship_type = 'related', metadata = ? "
                    "WHERE source_hash = ? AND target_hash = ?",
                    (json.dumps(metadata), source, target),
                )
            if edges:
                self._clear_stale_conflict_tags([hash_a, hash_b])
            self.conn.execute(f"RELEASE SAVEPOINT {sp}")
        except Exception:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
            self.conn.execute(f"RELEASE SAVEPOINT {sp}")
            raise
        try:
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return len(edges)

    async def retrieve_with_staleness(
        self,
        query: str,
        n_results: int = 5,
        tags: Optional[List[str]] = None,
        min_confidence: float = 0.0,
    ) -> List[MemoryQueryResult]:
        """Semantic search with staleness-aware confidence scoring."""
        fetch_n = max(n_results * 3, 20) if min_confidence > 0.0 else n_results
        raw = await self.retrieve(query, fetch_n, tags)
        if not raw:
            return raw

        hashes = [r.memory.content_hash for r in raw]
        placeholders = ",".join("?" * len(hashes))

        def _fetch_staleness_meta(ph=placeholders, h=hashes):
            cursor = self.conn.execute(
                f"SELECT content_hash, confidence, last_accessed, created_at "
                f"FROM memories WHERE content_hash IN ({ph})",
                h,
            )
            return cursor.fetchall()

        meta = {row[0]: row[1:] for row in await self._execute_with_retry(_fetch_staleness_meta)}

        now = time.time()
        enriched: List[MemoryQueryResult] = []
        hashes_to_touch: List[str] = []

        for result in raw:
            ch = result.memory.content_hash
            confidence, last_accessed, created_at = meta.get(ch, (1.0, None, None))
            eff = self._effective_confidence(confidence, last_accessed, created_at, now)

            if eff < min_confidence:
                continue

            result.debug_info["effective_confidence"] = eff
            result.debug_info["confidence"] = confidence if confidence is not None else 1.0
            result.debug_info["last_accessed"] = last_accessed
            hashes_to_touch.append(ch)
            enriched.append(result)

            if len(enriched) >= n_results:
                break

        if hashes_to_touch:
            def _touch(hashes=hashes_to_touch, ts=now):
                self.conn.executemany(
                    "UPDATE memories SET last_accessed = ? WHERE content_hash = ? AND deleted_at IS NULL",
                    [(int(ts), h) for h in hashes],
                )
                self.conn.commit()
            try:
                await self._execute_with_retry(_touch)
            except Exception as e:
                logger.warning("Failed to update last_accessed (non-fatal): %s", _sanitize_log_value(str(e)))

        return enriched

    def _version_family_members(self, content_hash: str) -> List[Tuple[str, Optional[int]]]:
        """Return every hash and version in the bidirectional parent/supersession chain."""
        return self.conn.execute(
            """
            WITH RECURSIVE version_family(content_hash) AS (
                SELECT ?
                UNION
                SELECT m.parent_id FROM memories m
                JOIN version_family f ON m.content_hash = f.content_hash
                WHERE m.parent_id IS NOT NULL AND m.deleted_at IS NULL
                UNION
                SELECT m.content_hash FROM memories m
                JOIN version_family f ON m.parent_id = f.content_hash
                WHERE m.deleted_at IS NULL
                UNION
                SELECT m.superseded_by FROM memories m
                JOIN version_family f ON m.content_hash = f.content_hash
                WHERE m.superseded_by IS NOT NULL AND m.superseded_by <> ''
                AND m.deleted_at IS NULL
                UNION
                SELECT m.content_hash FROM memories m
                JOIN version_family f ON m.superseded_by = f.content_hash
                WHERE m.deleted_at IS NULL
                AND EXISTS (
                    SELECT 1 FROM memories current
                    WHERE current.content_hash = f.content_hash
                    AND current.deleted_at IS NULL
                )
            )
            SELECT content_hash, version FROM memories
            WHERE content_hash IN (SELECT content_hash FROM version_family)
            AND deleted_at IS NULL
            """,
            (content_hash,),
        ).fetchall()

    def _prepare_versioned_update(
        self, old_hash: str, old_version: Optional[int], new_memory: Memory
    ) -> int:
        """Choose the next family version and avoid hashes already in that family."""
        members = self._version_family_members(old_hash)
        versions = [version or 1 for _, version in members]
        new_version = max([old_version or 1, *versions]) + 1
        if new_memory.content_hash in {content_hash for content_hash, _ in members}:
            new_memory.content_hash = generate_content_hash(
                f"{new_memory.content}\0{old_hash}\0{new_version}"
            )
        return new_version

    async def _read_versioned_row(self, content_hash: str, store: Optional[str]):
        """Read the current row and its inherited fields in the requested store."""
        store_sql, store_params = _store_clause(store)

        def _read():
            return self.conn.execute(
                "SELECT content_hash, tags, memory_type, version, metadata, store FROM memories "
                "WHERE content_hash = ? AND deleted_at IS NULL" + store_sql,
                (content_hash, *store_params),
            ).fetchone()

        return await self._execute_with_retry(_read)

    def _build_versioned_memory(
        self,
        row,
        new_content: str,
        new_tags: Optional[List[str]],
        new_memory_type: Optional[str],
    ) -> Memory:
        """Build a new version with inherited tags, type, and custom metadata."""
        _, old_tags, old_type, _, old_metadata, _ = row
        resolved_tags = new_tags if new_tags is not None else (
            [tag for tag in old_tags.split(",") if tag and tag.strip() != CONFLICT_TAG]
            if old_tags else []
        )
        resolved_type = (
            coerce_memory_type(new_memory_type)
            if new_memory_type is not None
            else old_type
        )
        inherited_metadata = (
            self._safe_json_loads(old_metadata, "update_memory_versioned")
            if old_metadata else {}
        )
        inherited_metadata.pop("superseded_by", None)
        inherited_metadata.pop("evolution_reason", None)
        return Memory(
            content=new_content,
            content_hash=generate_content_hash(new_content),
            tags=resolved_tags,
            memory_type=resolved_type,
            metadata=inherited_metadata,
        )

    async def _link_new_version(
        self,
        old_hash: str,
        new_hash: str,
        new_version: int,
        reason: Optional[str],
        store: Optional[str],
    ) -> None:
        """Link parent and child and supersede the old row in one transaction."""
        store_sql, store_params = _store_clause(store)

        def _link():
            try:
                self.conn.execute(
                    "UPDATE memories SET parent_id = ?, version = ? WHERE content_hash = ?",
                    (old_hash, new_version, new_hash),
                )
                row = self.conn.execute(
                    "SELECT metadata FROM memories WHERE content_hash = ? AND deleted_at IS NULL"
                    + store_sql,
                    (old_hash, *store_params),
                ).fetchone()
                old_metadata = self._safe_json_loads(
                    row[0], "update_memory_versioned"
                ) if row and row[0] else {}
                old_metadata["superseded_by"] = new_hash
                if reason:
                    old_metadata["evolution_reason"] = reason
                superseded = self.conn.execute(
                    "UPDATE memories SET superseded_by = ?, superseded_at = ?, metadata = ? "
                    "WHERE content_hash = ? AND deleted_at IS NULL AND superseded_by IS NULL"
                    + store_sql,
                    (
                        new_hash,
                        time.time(),
                        json.dumps(old_metadata),
                        old_hash,
                        *store_params,
                    ),
                )
                if superseded.rowcount == 0:
                    raise RuntimeError(
                        f"old version {old_hash[:8]} is no longer current (concurrent update)"
                    )
                self._append_supersede_event(old_hash)
                self._clear_stale_conflict_tags(
                    [new_hash, *self._contradicts_partners(old_hash)]
                )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

        await self._execute_with_retry(_link)

    @staticmethod
    def _versioned_success_message(store_message: str) -> str:
        """Preserve storage normalization notes in the versioned-update response."""
        message = "Memory versioned successfully"
        store_note = store_message.removeprefix("Memory stored successfully").strip()
        if store_note:
            return f"{message} {store_note}"
        if not store_message.startswith("Memory stored successfully"):
            return f"{message} ({store_message})"
        return message

    async def _store_new_version(
        self,
        old_hash: str,
        new_version: int,
        old_store: Optional[str],
        new_memory: Memory,
        reason: Optional[str],
        store: Optional[str],
    ) -> Tuple[bool, str, Optional[str]]:
        """Store and link a genuinely new version, cleaning up if linking fails."""
        new_hash = new_memory.content_hash
        with _exclude_versioned_parent(old_hash):
            store_ok, store_message = await self.store(
                new_memory, skip_semantic_dedup=True, store=old_store or "default"
            )
        if not store_ok:
            return False, f"Failed to store new version: {store_message}", None

        try:
            await self._link_new_version(
                old_hash, new_hash, new_version, reason, store
            )
        except Exception as link_error:
            try:
                await self.delete(new_hash)
            except Exception:
                logger.error(
                    "Failed to clean up orphan version %s after link failure",
                    _sanitize_log_value(new_hash[:8]),
                )
            logger.error(
                "update_memory_versioned link failed: %s",
                _sanitize_log_value(str(link_error)),
            )
            return False, f"Failed to link version: {link_error}", None

        logger.info(
            "Memory evolved: %s → %s (v%d)",
            _sanitize_log_value(old_hash[:8]),
            _sanitize_log_value(new_hash[:8]),
            new_version,
        )
        return True, self._versioned_success_message(store_message), new_hash

    async def update_memory_versioned(
        self,
        content_hash: str,
        new_content: str,
        new_tags: Optional[List[str]] = None,
        new_memory_type: Optional[str] = None,
        reason: Optional[str] = None,
        store: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Store a linked new version, including repeated or same-hash text."""
        try:
            if not self.conn:
                return False, "Database not initialized", None

            row = await self._read_versioned_row(content_hash, store)
            if not row:
                return False, f"Memory {content_hash} not found", None

            old_hash, _, _, old_version, _, old_store = row
            new_memory = self._build_versioned_memory(
                row, new_content, new_tags, new_memory_type
            )
            new_version = await self._execute_with_retry(
                lambda: self._prepare_versioned_update(
                    old_hash, old_version, new_memory
                )
            )
            return await self._store_new_version(
                old_hash, new_version, old_store, new_memory, reason, store
            )
        except Exception as e:
            logger.error("update_memory_versioned error: %s", _sanitize_log_value(str(e)))
            return False, str(e), None

    async def get_memory_history(self, content_hash: str) -> List[Dict[str, Any]]:
        """Return full version lineage for a memory, oldest-first."""
        try:
            if not self.conn:
                return []

            current = content_hash
            visited: Set[str] = set()
            while True:
                if current in visited:
                    break
                visited.add(current)
                _current = current

                def _get_parent(c=_current):
                    cursor = self.conn.execute(
                        """SELECT m.parent_id FROM memories m
                           WHERE m.content_hash = ? AND m.parent_id IS NOT NULL
                           AND EXISTS (SELECT 1 FROM memories p WHERE p.content_hash = m.parent_id)""",
                        (c,),
                    )
                    return cursor.fetchone()

                row = await self._execute_with_retry(_get_parent)
                if not row:
                    break
                current = row[0]

            root = current

            def _get_lineage(r=root):
                cursor = self.conn.execute(
                    """
                    WITH RECURSIVE lineage(content_hash, content, version, parent_id, superseded_by, created_at) AS (
                        SELECT content_hash, content, version, parent_id, superseded_by, created_at
                        FROM memories WHERE content_hash = ? AND deleted_at IS NULL
                        UNION ALL
                        SELECT m.content_hash, m.content, m.version, m.parent_id, m.superseded_by, m.created_at
                        FROM memories m
                        INNER JOIN lineage l ON m.parent_id = l.content_hash
                        WHERE m.deleted_at IS NULL
                    )
                    SELECT content_hash, content, version, parent_id, superseded_by, created_at
                    FROM lineage
                    ORDER BY COALESCE(version, 1) ASC
                    """,
                    (r,),
                )
                return cursor.fetchall()

            lineage_rows = await self._execute_with_retry(_get_lineage)
            return [
                {
                    "content_hash": r[0],
                    "content": r[1],
                    "version": r[2] or 1,
                    "parent_id": r[3],
                    "superseded_by": r[4],
                    "created_at": r[5],
                    "active": r[4] is None,
                }
                for r in lineage_rows
            ]

        except Exception as e:
            logger.error("get_memory_history error: %s", _sanitize_log_value(str(e)))
            return []

    async def list_superseded_orphans(self, limit: int = 1000) -> List[Dict[str, Any]]:
        """List live memories whose ``superseded_by`` points at a missing winner.

        Diagnostic / read-only (bug #1352). A loser row is "orphaned" when its
        ``superseded_by`` column references a winner that no longer exists as a
        live row — because the winner was deleted or purged. Such losers stay
        hidden from default retrieval (``superseded_by IS NULL`` filter) with no
        surviving winner to point at, so they are invisible forever until the
        column is cleared. This surfaces them; it does NOT modify anything.

        A winner is "missing" when there is no row with that ``content_hash`` and
        ``deleted_at IS NULL`` (absent entirely, or soft-deleted).

        Returns a list of dicts: ``content_hash``, ``superseded_by`` (the dangling
        winner hash), ``content`` (truncated), and ``created_at``.
        """
        try:
            if not self.conn:
                return []

            def _query():
                cursor = self.conn.execute(
                    """
                    SELECT loser.content_hash,
                           loser.superseded_by,
                           substr(loser.content, 1, 200),
                           loser.created_at
                    FROM memories AS loser
                    WHERE loser.deleted_at IS NULL
                      AND loser.superseded_by IS NOT NULL
                      AND loser.superseded_by != ''
                      AND NOT EXISTS (
                          SELECT 1 FROM memories AS winner
                          WHERE winner.content_hash = loser.superseded_by
                            AND winner.deleted_at IS NULL
                      )
                    ORDER BY loser.created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
                return cursor.fetchall()

            rows = await self._execute_with_retry(_query)
            return [
                {
                    "content_hash": r[0],
                    "superseded_by": r[1],
                    "content": r[2],
                    "created_at": r[3],
                }
                for r in rows
            ]

        except Exception as e:
            logger.error("list_superseded_orphans error: %s", _sanitize_log_value(str(e)))
            return []
