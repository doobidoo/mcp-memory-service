"""Resolve explicit replacements before storage and link only after success."""

import json
import logging
import re
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional

from ...compat import _sanitize_log_value
from ...storage.shared import _exclude_versioned_parent
from ...utils.time_parser import parse_as_of
from .search_expand import _Scope, _visible

logger = logging.getLogger(__name__)


@dataclass
class StoreReference:
    """One memory_store request, including an unresolved reference."""

    storage: Any
    store: str
    reference: dict
    status: str = "invalid"
    target: Optional[str] = None

    async def resolve(self) -> None:
        """Find a unique current target before the new hash enters the store."""
        ref = self.reference
        if not isinstance(ref, dict) or not self.store or self.store == "all":
            return
        prefix = ref.get("hash")
        if not isinstance(prefix, str) or not re.fullmatch("[0-9a-fA-F]{8,64}", prefix):
            return
        if ref.get("scope") not in ("full", "partial"):
            return
        detail = ref.get("detail", "")
        if not isinstance(detail, str) or len(detail) > 500:
            return
        if not hasattr(type(self.storage), "reference_candidates"):
            self.status = "unsupported_backend"
            return
        try:
            matches = await self.storage.reference_candidates(prefix.lower(), self.store)
        except Exception as exc:
            logger.warning("Reference lookup failed: %s", _sanitize_log_value(exc))
            self.status = "failed"
            return
        if not matches:
            self.status = "not_found"
        elif len(matches) > 1:
            self.status = "ambiguous (candidates: " + ", ".join(matches) + ")"
        else:
            self.target = matches[0]

    def exclude_conflict(self):
        """An explicit correction is not a conflict to resolve again."""
        return _exclude_versioned_parent(self.target) if self.target else nullcontext()

    async def report(self, result: dict) -> str:
        """A link failure must never turn an accepted write into a failed store."""
        if self.target is None:
            return f"\nreference_status: {self.status}"
        if "memories" in result:
            return "\nreference_status: chunked (no single replacement hash)"
        new_hash = result["memory"]["content_hash"]
        if new_hash == self.target:
            return "\nreference_status: invalid"
        try:
            linked = await self.storage.apply_reference(
                self.target, new_hash, self.store, self.reference
            )
        except Exception as exc:
            logger.warning("Reference link failed: %s", _sanitize_log_value(exc))
            linked = False
        status = "applied" if linked else "failed"
        return f"\nreference_status: {status} ({self.reference['scope']} {self.target})"


async def attach_corrections(storage: Any, arguments: dict, memories: list[dict]) -> None:
    """Only show corrections that the same search is allowed to see."""
    if not memories or not hasattr(type(storage), "partial_references"):
        return
    store = arguments.get("store", "default")
    if store == "all":
        store = None
    try:
        as_of = arguments.get("as_of")
        scope = _Scope(
            storage, None, store, arguments.get("agent_id") or None,
            parse_as_of(as_of) if as_of is not None else None,
            bool(arguments.get("include_superseded")),
        )
        hashes = {m["content_hash"] for m in memories if m.get("content_hash")}
        edges = await storage.partial_references(hashes, store)
        hints = {}
        for edge in edges:
            if scope.as_of is not None and edge["created_at"] > scope.as_of:
                continue
            target = edge["target_hash"]
            if await _visible(scope, target) is None:
                continue
            detail = json.loads(edge["metadata"] or "{}").get("detail")
            line = f"\n   partially_superseded_by: {target}"
            if isinstance(detail, str) and detail:
                line += " (" + " ".join(detail.split()) + ")"
            hints.setdefault(edge["source_hash"], []).append(line)
        for memory in memories:
            if lines := hints.get(memory.get("content_hash")):
                memory["_corrections"] = "".join(lines)
    except Exception as exc:
        logger.warning("Correction lookup failed: %s", _sanitize_log_value(exc))
