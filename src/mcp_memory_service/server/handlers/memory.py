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
Memory handler functions for MCP server.

Core CRUD operations, retrieval, search, deletion, and timeframe-based operations.
Extracted from server_impl.py Phase 2.1 refactoring.
"""

import asyncio
import json
import logging
import os

# Server-side hostname stamping (RFC mcp-hostname-stamping): the MCP store path
# honors MCP_MEMORY_INCLUDE_HOSTNAME like the Web API already does.
import socket as _socket
import time
import traceback
import uuid
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Callable, List, Optional

from mcp import types

from ...config import INCLUDE_HOSTNAME

# Import response limiter for truncation support
from ..utils.response_limiter import format_truncated_response, truncate_memories
from ...models.origin import (
    DIRECT,
    ORIGIN_KEY,
    neutralize_origin_lines,
    origin_label,
    without_origin,
)
from .search_expand import attach_related, format_related
from .store_reference import StoreReference, attach_corrections

logger = logging.getLogger(__name__)


from ...compat import _sanitize_log_value, env_is_true
from ...storage.preconditions import (
    PRECONDITION_FAILED,
    parse_failure,
    validate_if_metadata,
)

def _resolve_hostname(client_hostname: Optional[str]) -> Optional[str]:
    """Resolve the hostname to stamp on a stored memory (RFC mcp-hostname-stamping).

    Precedence: an explicit client_hostname wins; otherwise, when
    MCP_MEMORY_INCLUDE_HOSTNAME is enabled, resolve the SERVER host
    (the service runs on one machine — host is a fact of the process),
    mirroring web/api/memories.py. Best-effort: a gethostname() failure
    never breaks the write (returns the original value, i.e. None).
    """
    if client_hostname or not INCLUDE_HOSTNAME:
        return client_hostname
    try:
        return _socket.gethostname()
    except Exception as e:  # noqa: BLE001 - best-effort, never fail the write
        logger.warning("hostname resolve failed (non-fatal): %s", _sanitize_log_value(e))
        return client_hostname


def _get_max_response_chars(arguments: dict) -> int:
    """Get max_response_chars from arguments or environment variable default.

    Priority:
    1. Explicit argument value
    2. MCP_MAX_RESPONSE_CHARS environment variable
    3. 0 (unlimited)
    """
    explicit = arguments.get("max_response_chars")
    if explicit is not None:
        try:
            return int(explicit)
        except (ValueError, TypeError):
            logger.warning("Invalid max_response_chars value: %s", _sanitize_log_value(explicit))

    env_default = os.environ.get("MCP_MAX_RESPONSE_CHARS")
    if env_default:
        try:
            return int(env_default)
        except ValueError:
            logger.warning("Invalid MCP_MAX_RESPONSE_CHARS value: %s", _sanitize_log_value(env_default))

    return 0  # Unlimited


def _memories_to_dicts(memories: list, score_key: str = 'similarity_score') -> list:
    """
    Convert a list of memory objects/dicts to standardized dict format for truncation.

    Centralizes the conversion logic used across multiple handlers to reduce code duplication.
    Handles both dict-style results (from memory_service) and object-style results.

    Args:
        memories: List of memory dicts or objects
        score_key: Key to use for the relevance/similarity score in source data

    Returns:
        List of dicts with standardized keys for truncate_memories()
    """
    result = []
    for memory in memories:
        if isinstance(memory, dict):
            result.append({
                'content': memory.get('content', ''),
                'content_hash': memory.get('content_hash', ''),
                'created_at': memory.get('created_at'),
                'tags': memory.get('tags', []),
                'relevance_score': memory.get(score_key, memory.get('relevance_score', 0)),
                'memory_type': memory.get('memory_type'),
            })
        else:
            # Handle object-style results (e.g., MemoryQueryResult)
            result.append({
                'content': getattr(memory, 'content', ''),
                'content_hash': getattr(memory, 'content_hash', ''),
                'created_at': getattr(memory, 'created_at', None),
                'tags': getattr(memory, 'tags', []) or [],
                'relevance_score': getattr(memory, score_key, getattr(memory, 'relevance_score', 0)),
                'memory_type': getattr(memory, 'memory_type', None),
            })
    return result


def _query_results_to_dicts(results: list) -> list:
    """
    Convert MemoryQueryResult objects to standardized dict format for truncation.

    Handles results from storage.recall(), storage.retrieve_with_quality_boost(),
    and similar methods that return objects with .memory and .relevance_score attributes.

    Args:
        results: List of MemoryQueryResult objects (with .memory and .relevance_score)

    Returns:
        List of dicts with standardized keys for truncate_memories()
    """
    memory_dicts = []
    for result in results:
        memory = result.memory
        # Handle both timestamp (datetime) and created_at (various formats)
        if hasattr(memory, 'timestamp') and memory.timestamp:
            created_at = memory.timestamp.isoformat() if hasattr(memory.timestamp, 'isoformat') else memory.timestamp
        else:
            created_at = getattr(memory, 'created_at', None)

        memory_dicts.append({
            'content': memory.content,
            'content_hash': memory.content_hash,
            'created_at': created_at,
            'tags': memory.tags if memory.tags else [],
            'relevance_score': result.relevance_score if hasattr(result, 'relevance_score') else None,
        })
    return memory_dicts


def _get_truncated_response_if_needed(
    memories: list,
    max_chars: int,
    to_dict_converter: Callable[[list], list],
    header: str = ""
) -> Optional[List[types.TextContent]]:
    """
    Apply truncation and return a formatted response if a character limit is set.

    This helper consolidates the truncation logic used across multiple handlers
    (handle_retrieve_memory, handle_retrieve_with_quality_boost, handle_search_by_tag,
    handle_recall_memory, handle_recall_by_timeframe) to reduce code duplication.

    Args:
        memories: List of memory objects/dicts to potentially truncate
        max_chars: Maximum response size in characters. 0 or negative = no truncation
        to_dict_converter: Function to convert memories to standardized dict format
        header: Optional header to prepend to the response

    Returns:
        List[types.TextContent] if truncation was applied (max_chars > 0),
        None otherwise (caller should proceed with normal formatting)

    Example:
        truncated_response = _get_truncated_response_if_needed(
            memories,
            max_response_chars,
            lambda m: _memories_to_dicts(m, score_key='similarity_score')
        )
        if truncated_response:
            return truncated_response
        # ... continue with normal formatting
    """
    if max_chars <= 0:
        return None

    memory_dicts = to_dict_converter(memories)
    truncated, meta = truncate_memories(memory_dicts, max_chars)
    response_text = header + format_truncated_response(truncated, meta)
    return [types.TextContent(type="text", text=response_text)]


def _one_dedup_note(decision: dict) -> str:
    """One clause for a single dedup decision, including a chunk index when present."""
    outcome = decision.get("dedup_outcome")
    matched = decision.get("matched_hash") or ""
    index = decision.get("chunk_index")
    where = f"chunk {index}: " if index is not None else ""
    if outcome == "superseded" and matched:
        return f"\nSuperseded previous memory {matched} ({where}dedup_outcome: superseded)."
    if outcome == "deduplicated" and matched:
        return f" ({where}dedup_outcome: deduplicated, matched_hash: {matched})"
    return ""


def _dedup_outcome_note(result: dict) -> str:
    """Name every semantic-dedup decision on a store, or empty when there was none."""
    decisions = result.get("dedup_decisions")
    if decisions:
        return "".join(_one_dedup_note(decision) for decision in decisions)
    return _one_dedup_note(result)


async def _nli_note_after_store(server, result: dict, store: str) -> str:
    """Run the inline NLI contradiction check for the memory just stored.

    The check compares within ``store``, the partition the memory was written
    to (GHSA-989p-hfjf-q97q). Returns the line to append to the response.
    """
    try:
        from ...reasoning.nli import detect_contradictions_nli
        mem_hash = result["memory"].get("content_hash")
        if mem_hash:
            nli_result = await detect_contradictions_nli(
                server.storage, memory_hash=mem_hash, dry_run=False, store=store
            )
            if nli_result.get("pairs_detected", 0) > 0:
                return f"\n⚠️ Contradiction detected: {nli_result['pairs_detected']} conflict(s) registered."
    except Exception as e:
        logger.debug("NLI on-store check failed: %s", _sanitize_log_value(e))
    return ""


async def _auto_capture_note(server, arguments: dict, content, result: dict, conversation_id) -> str:
    """RFC #1008 §3: optional inline auto-capture from the stored content.

    Returns the line to append to the response, empty when nothing ran.
    """
    from ...config import MCP_AUTO_EXTRACT_DEFAULT, MCP_AUTO_EXTRACT_MIN_CONFIDENCE
    from ...harvest.auto_capture import (
        AutoCaptureService,
        parent_hash_from_store_result,
    )

    auto_extract = arguments.get("auto_extract")
    if auto_extract is None:
        auto_extract = MCP_AUTO_EXTRACT_DEFAULT

    # Recursion guard: skip auto-extract for memories produced by auto-capture itself
    metadata_arg = arguments.get("metadata") or {}
    if isinstance(metadata_arg, dict) and metadata_arg.get("source") == "auto_capture":
        auto_extract = False

    if not (auto_extract and content):
        return ""
    try:
        min_conf = arguments.get("min_extract_confidence")
        if min_conf is None:
            min_conf = MCP_AUTO_EXTRACT_MIN_CONFIDENCE
        capture_service = AutoCaptureService(
            memory_service=server.memory_service,
            min_confidence=min_conf,
            types=arguments.get("extract_types"),
        )
        capture = await capture_service.capture(
            content,
            role=arguments.get("role") or "assistant",
            parent_hash=parent_hash_from_store_result(result),
            conversation_id=conversation_id,
            dry_run=False,
            # The store the caller named, not the handler's "default" fallback:
            # capture() leaves an unnamed store to the storage defaults, and a
            # named one is enforced (GHSA-989p-hfjf-q97q).
            store=arguments.get("store"),
        )
        if capture.candidates:
            return (
                f"\nAuto-capture: {capture.stored} stored, {capture.evolved} evolved "
                f"from {len(capture.candidates)} candidate(s)."
            )
    except Exception as cap_err:
        logger.warning("auto-capture failed: %s", _sanitize_log_value(cap_err))
    return ""


def _restore_deleted_flag(arguments: dict) -> bool:
    """The caller's restore_deleted, which must be a real boolean (#1560).

    `bool("false")` is True. The /mcp route hands tool arguments to this
    handler without validating them against the tool schema, so a restore
    must be asked for with a real boolean, never a string.
    """
    restore_deleted = arguments.get("restore_deleted", False)
    if not isinstance(restore_deleted, bool):
        raise ValueError(
            "restore_deleted must be a boolean (true/false), "
            f"got {type(restore_deleted).__name__}"
        )
    return restore_deleted


def _not_stored_response(result: dict) -> List[types.TextContent]:
    """Answer a store the MemoryService refused, or raise when it failed."""
    error_msg = f"{result.get('error', 'Unknown error')}{_dedup_outcome_note(result)}"
    if result.get("refused_recreate"):
        # #1560: a refused re-create is the answer the caller chose by not
        # passing restore_deleted — plain text, not isError. Unlike the
        # failures #1601 covers, nothing was lost here: the tombstone is
        # intact and the message says how to proceed.
        return [types.TextContent(type="text", text=error_msg)]
    # A refused write is a failure. Return-as-text made the MCP envelope
    # report isError=False while nothing was stored, so automation counted
    # it as success (#1601). Raise: the SDK answers isError=True.
    raise RuntimeError(f"Error storing memory: {error_msg}")


def _raise_on_failed_chunks(result: dict) -> None:
    """Partial writes are failures too (#1601).

    Some chunks never reached the database, so reporting success lets a
    harvester skip them permanently.
    """
    failed_chunks = result.get("failed_chunks") or 0
    if failed_chunks:
        raise RuntimeError(
            f"Error storing memory: {failed_chunks} of "
            f"{result.get('total_chunks', '?')} chunks failed to store"
        )


def _stored_headline(result: dict) -> tuple:
    """The success line with its dedup notes, and the type the memory was stored as."""
    if "memories" in result:
        # Chunked response - multiple memories created
        num_chunks = len(result["memories"])
        original_hash = result.get("original_hash", "unknown")
        message = f"Successfully stored {num_chunks} memory chunks (original hash: {original_hash})"
        effective_type = result["memories"][0].get("memory_type") if result["memories"] else None
    else:
        message = f"Memory stored successfully (hash: {result['memory']['content_hash']})"
        effective_type = result["memory"].get("memory_type")
    return message + _dedup_outcome_note(result), effective_type


def _coercion_warning(requested, effective) -> str:
    """Name the runtime registration when an unknown memory_type was coerced (#2127).

    Memory.__post_init__ rewrites a type the ontology does not know to
    "observation" and only logs it. Without this echo the caller sees
    "success" while their type filter silently breaks.
    """
    if not effective or effective == requested:
        return ""
    return (
        f"\nWarning: requested memory_type '{requested}' is not in the "
        f"ontology — stored as '{effective}'. "
        f"Register it without a restart with `memory ontology add {requested}`, "
        f"or at startup via the MCP_CUSTOM_MEMORY_TYPES env var, "
        f"e.g. '{{\"{requested}\": []}}'."
    )


def _contradiction_note(result: dict) -> str:
    """Issue #1216 (1b): say when a near-duplicate was filed as a contradiction."""
    if result.get("filed_as_contradiction"):
        # A value-swap rescued from dedup rejection, not silently dropped.
        return (
            "\n⚠️ Filed as a contradiction of an existing near-duplicate and "
            "quarantined, rather than dropped as a duplicate."
        )
    failed = result.get("contradiction_filing_failed")
    if not failed:
        return ""
    # Stored past dedup, but the quarantine step failed: say so, and name the
    # memory so it can be quarantined or deleted by hand.
    stored_hash = (result.get("memory") or {}).get("content_hash", "")
    err = (failed.get("quarantine") or {}).get("message", "unknown error")
    # The backend error can carry paths / SQL / provider detail: keep it in
    # the log (sanitized), give the client a stable public message.
    logger.warning(
        "Quarantine filing failed for %s (contradicts %s): %s",
        stored_hash[:8], str(failed.get("contradicts", ""))[:8], _sanitize_log_value(err),
    )
    return (
        f"\n⚠️ Stored past semantic dedup because it contradicts near-duplicate "
        f"{failed.get('contradicts', '')[:8]}, but quarantining it FAILED. "
        f"It is stored and active, not quarantined — quarantine or delete "
        f"{stored_hash[:8]} manually."
    )


def _store_result_message(result: dict, memory_type, type_was_explicit: bool) -> str:
    """The response text for a successful store: headline, dedup, coercion, contradiction.

    Only a type the caller asked for is checked for coercion: the default
    "note" applied when the type is omitted never warns.
    """
    message, effective_type = _stored_headline(result)
    if type_was_explicit:
        message += _coercion_warning(memory_type, effective_type)
    return message + _contradiction_note(result)


def _schedule_background_checks(server, content, result: dict, store: str):
    """MCP_NLI_ON_STORE_ASYNC (issue #1630): run the checks in the background.

    The write does not wait for the model; the result goes to the log, not to
    this response. Returns the note to append, or None when scheduling failed
    and the checks should run inline instead.
    """
    try:
        from ...consolidation.quarantine import schedule_on_store_checks

        if schedule_on_store_checks(server.storage, content, result["memory"]["content_hash"], store=store):
            return "\n(contradiction checks scheduled in the background)"
        return "\n(contradiction checks skipped: background capacity is full)"
    except Exception as e:
        logger.debug("Could not schedule background NLI checks: %s", _sanitize_log_value(e))
        return None


async def _belief_note_after_store(server, content, result: dict, store: str) -> str:
    """§6: check the memory just stored against active beliefs."""
    try:
        from ...consolidation.belief_service import BeliefService
        from ...consolidation.quarantine import check_beliefs_on_store

        quarantine_result = await check_beliefs_on_store(
            server.storage, BeliefService(server.storage),
            content, result["memory"]["content_hash"], store=store,
        )
        if quarantine_result and quarantine_result.get("status") == "quarantined":
            result["quarantine_warning"] = quarantine_result
            return "\n⚠️ Memory quarantined: contradicts an active belief."
    except Exception as e:
        logger.debug("Belief quarantine check failed: %s", _sanitize_log_value(e))
    return ""


async def _on_store_checks_note(server, content, result: dict, store: str) -> str:
    """Phase 3: the opt-in contradiction checks on store, for single memories only."""
    nli_on_store = env_is_true(os.environ.get("MCP_NLI_ON_STORE"))
    if not nli_on_store or "memory" not in result:
        return ""
    if os.environ.get("MCP_NLI_ON_STORE_ASYNC", "").strip().lower() in {"true", "1", "yes"}:
        scheduled = _schedule_background_checks(server, content, result, store)
        if scheduled is not None:
            return scheduled
    note = await _nli_note_after_store(server, result, store)
    return note + await _belief_note_after_store(server, content, result, store)


async def handle_store_memory(server, arguments: dict) -> List[types.TextContent]:
    content = arguments.get("content")
    metadata = arguments.get("metadata", {})

    if not content:
        # Nothing to store: must not look like success (#1601).
        raise ValueError("Content is required")

    try:
        # Initialize storage lazily when needed (also initializes memory_service)
        await server._ensure_storage_initialized()

        # Track whether the user explicitly supplied a type. The default
        # "note" is silently applied when omitted, so we should only warn
        # about coercion for explicit, user-provided types.
        type_was_explicit = "type" in metadata
        memory_type = metadata.get("type", "note")  # HTTP server uses metadata.type
        conversation_id = arguments.get("conversation_id")
        store = arguments.get("store", "default")

        # Call shared MemoryService business logic
        reference = None
        if "reference" in arguments:
            reference = StoreReference(
                server.memory_service.storage, store, arguments["reference"]
            )
            await reference.resolve()
        with reference.exclude_conflict() if reference else nullcontext():
            result = await server.memory_service.store_memory(
                content=content,
                tags=metadata.get("tags", ""),
                memory_type=memory_type,
                metadata=metadata,
                # RFC mcp-hostname-stamping: resolve server host when the client did
                # not supply one and the flag is on (best-effort; see _resolve_hostname).
                client_hostname=_resolve_hostname(arguments.get("client_hostname")),
                conversation_id=conversation_id,
                agent_id=arguments.get("agent_id"),
                store=store,
                restore_deleted=_restore_deleted_flag(arguments),
                origin=DIRECT,
                **({"skip_semantic_dedup": True} if reference else {}),
            )

        if not result.get("success"):
            return _not_stored_response(result)
        _raise_on_failed_chunks(result)

        message = _store_result_message(result, memory_type, type_was_explicit)
        if reference:
            message += await reference.report(result)
        message += await _on_store_checks_note(server, content, result, store)
        message += await _auto_capture_note(server, arguments, content, result, conversation_id)
        return [types.TextContent(type="text", text=message)]

    except Exception as e:
        logger.error(
            "Error storing memory: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        # Re-raise: a failed write must reach the caller as isError=True (#1601).
        raise


async def handle_memory_observe(server, arguments: dict) -> List[types.TextContent]:
    """Observe conversation text and auto-extract facts/decisions without storing raw content."""
    from ...config import MCP_AUTO_EXTRACT_MIN_CONFIDENCE
    from ...harvest.auto_capture import (
        AutoCaptureService,
        parent_hash_from_store_result,
    )
    from ...services.memory_service import normalize_tags

    content = arguments.get("content")
    if not content:
        return [types.TextContent(type="text", text="Error: content is required")]

    try:
        await server._ensure_storage_initialized()

        dry_run = arguments.get("dry_run", False)
        store_source = arguments.get("store_source", False)
        conversation_id = arguments.get("conversation_id")
        parent_hash = arguments.get("parent_hash")

        if store_source:
            metadata = arguments.get("metadata") or {}
            tags = metadata.get("tags", "auto-capture-source")
            store_result = await server.memory_service.store_memory(
                content=content,
                tags=normalize_tags(tags),
                memory_type=metadata.get("type", "observation"),
                metadata=metadata,
                conversation_id=conversation_id,
                origin=DIRECT,
            )
            if not store_result.get("success"):
                return [types.TextContent(
                    type="text",
                    text=f"Error storing source: {store_result.get('error', 'unknown')}",
                )]
            parent_hash = parent_hash_from_store_result(store_result)

        min_conf = arguments.get("min_confidence")
        if min_conf is None:
            min_conf = MCP_AUTO_EXTRACT_MIN_CONFIDENCE
        service = AutoCaptureService(
            memory_service=server.memory_service,
            min_confidence=min_conf,
            types=arguments.get("types"),
        )
        capture = await service.capture(
            content,
            role=arguments.get("role") or "assistant",
            parent_hash=parent_hash,
            conversation_id=conversation_id,
            dry_run=dry_run,
        )
        return [types.TextContent(type="text", text=json.dumps(capture.to_dict(), indent=2))]

    except Exception as e:
        logger.error(
            "Error in memory_observe: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error in memory_observe: {str(e)}")]


async def handle_store_session(server, arguments: dict) -> List[types.TextContent]:
    """Store a conversation session, with automatic chunking for long sessions.

    Short sessions (≤ chunk_size chars) are stored as a single memory.
    Long sessions are split into chunks, each with its own embedding,
    all sharing the same session:<id> tag for grouped retrieval.
    """
    turns = arguments.get("turns")
    if not turns:
        return [types.TextContent(type="text", text="Error: turns is required and must be non-empty")]

    session_id = arguments.get("session_id") or str(uuid.uuid4())
    extra_tags = arguments.get("tags", [])
    if isinstance(extra_tags, str):
        extra_tags = [t.strip() for t in extra_tags.split(",") if t.strip()]
    store = arguments.get("store", "default")

    lines = []
    for turn in turns:
        role = turn.get("role", "unknown")
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"[{role}] {content}")
    if not lines:
        # Nothing to store: raise so the envelope reports a failure (#1601).
        raise ValueError("all turns have empty content")

    full_content = "\n".join(lines)
    base_tags = [f"session:{session_id}"] + extra_tags

    # Chunking threshold: ~1500 chars is roughly the embedding model window.
    # Set SESSION_CHUNK_SIZE=0 to disable chunking entirely.
    try:
        chunk_size = int(os.environ.get("SESSION_CHUNK_SIZE", "1500"))
    except (ValueError, TypeError):
        chunk_size = 1500

    try:
        await server._ensure_storage_initialized()

        if chunk_size <= 0 or len(full_content) <= chunk_size:
            # Short session — store as single memory (original behavior)
            result = await server.memory_service.store_memory(
                content=full_content,
                tags=base_tags,
                memory_type="session",
                agent_id=arguments.get("agent_id"),
                metadata=arguments.get("metadata", {}),
                client_hostname=_resolve_hostname(arguments.get("client_hostname")),
                store=store,
                origin=DIRECT,
            )
            if not result.get("success"):
                # Refused write = failure; raise so the SDK sets isError=True (#1601).
                raise RuntimeError(
                    f"Error storing session: {result.get('error', 'Unknown error')}"
                )
            memory_hash = result["memory"]["content_hash"]
            return [types.TextContent(
                type="text",
                text=f"Session stored successfully (session_id: {session_id}, hash: {memory_hash}, turns: {len(lines)})"
            )]

        # Long session — chunk by turns, respecting chunk_size
        chunks = _chunk_session_lines(lines, chunk_size)
        stored = 0

        for i, chunk_lines in enumerate(chunks):
            chunk_content = "\n".join(chunk_lines)
            chunk_tags = base_tags + [f"chunk:{i+1}/{len(chunks)}"]
            result = await server.memory_service.store_memory(
                content=chunk_content,
                tags=chunk_tags,
                memory_type="session",
                agent_id=arguments.get("agent_id"),
                metadata=arguments.get("metadata", {}),
                client_hostname=_resolve_hostname(arguments.get("client_hostname")),
                store=store,
                origin=DIRECT,
            )
            if not result.get("success"):
                error = result.get("error", "Unknown error")
                # Partial chunk failure is still a failure for the caller: raise (#1601).
                raise RuntimeError(
                    f"Error storing session chunk {i+1}/{len(chunks)}: {error} "
                    f"(stored {stored}/{len(chunks)} before failure)"
                )
            stored += 1

        return [types.TextContent(
            type="text",
            text=f"Session stored successfully (session_id: {session_id}, chunks: {stored}/{len(chunks)}, turns: {len(lines)})"
        )]
    except Exception as e:
        logger.error(
            "Error storing session: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        # Re-raise: a failed write must reach the client as isError=True (#1601),
        # not as a successful envelope carrying error text.
        raise


def _chunk_session_lines(lines: List[str], chunk_size: int) -> List[List[str]]:
    """Split session lines into chunks respecting char size limit.

    Each chunk tries to stay under chunk_size chars while keeping
    complete turns together (never splits mid-turn).
    """
    chunks = []
    current_chunk = []
    current_size = 0

    for line in lines:
        line_size = len(line) + 1  # +1 for newline
        if current_chunk and current_size + line_size > chunk_size:
            chunks.append(current_chunk)
            current_chunk = []
            current_size = 0
        current_chunk.append(line)
        current_size += line_size

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


async def handle_retrieve_memory(server, arguments: dict) -> List[types.TextContent]:
    query = arguments.get("query")
    n_results = arguments.get("n_results", 5)
    max_response_chars = _get_max_response_chars(arguments)

    if not query:
        return [types.TextContent(type="text", text="Error: Query is required")]

    try:
        # Initialize storage lazily when needed (also initializes memory_service)
        await server._ensure_storage_initialized()

        # Track performance
        start_time = time.time()

        # Call shared MemoryService business logic
        result = await server.memory_service.retrieve_memories(
            query=query,
            n_results=n_results
        )

        query_time_ms = (time.time() - start_time) * 1000

        # Record query time for performance monitoring
        server.record_query_time(query_time_ms)

        if result.get("error"):
            return [types.TextContent(type="text", text=f"Error retrieving memories: {result['error']}")]

        memories = result.get("memories", [])
        if not memories:
            return [types.TextContent(type="text", text="No matching memories found")]

        # Apply truncation if max_response_chars is specified
        truncated_response = _get_truncated_response_if_needed(
            memories,
            max_response_chars,
            _memories_to_dicts
        )
        if truncated_response:
            return truncated_response

        # Format results in HTTP server style (different from MCP server)
        formatted_results = []
        for i, memory in enumerate(memories):
            memory_info = [f"Memory {i+1}:"]
            # HTTP server uses created_at instead of timestamp
            created_at = memory.get("created_at")
            if created_at:
                # Parse ISO string and format
                try:
                    # Handle both float (timestamp) and string (ISO format) types
                    if isinstance(created_at, (int, float)):
                        dt = datetime.fromtimestamp(created_at)
                    else:
                        dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    memory_info.append(f"Timestamp: {dt.strftime('%Y-%m-%d %H:%M:%S')}")
                except (ValueError, TypeError):
                    memory_info.append(f"Timestamp: {created_at}")

            memory_info.extend([
                f"Content: {memory['content']}",
                f"Hash: {memory['content_hash']}",
                f"Relevance Score: {memory['similarity_score']:.2f}"
            ])
            tags = memory.get("tags", [])
            if tags:
                memory_info.append(f"Tags: {', '.join(tags)}")
            memory_info.append("---")
            formatted_results.append("\n".join(memory_info))

        return [types.TextContent(
            type="text",
            text="Found the following memories:\n\n" + "\n".join(formatted_results)
        )]
    except Exception as e:
        logger.error(
            "Error retrieving memories: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error retrieving memories: {str(e)}")]


async def handle_retrieve_with_quality_boost(server, arguments: dict) -> List[types.TextContent]:
    """Handle quality-boosted memory retrieval with reranking."""
    query = arguments.get("query")
    n_results = arguments.get("n_results", 10)
    quality_weight = arguments.get("quality_weight", 0.3)
    max_response_chars = _get_max_response_chars(arguments)

    if not query:
        return [types.TextContent(type="text", text="Error: Query is required")]

    # Validate quality_weight
    if not 0.0 <= quality_weight <= 1.0:
        return [types.TextContent(
            type="text",
            text=f"Error: quality_weight must be 0.0-1.0, got {quality_weight}"
        )]

    try:
        # Initialize storage
        storage = await server._ensure_storage_initialized()

        # Track performance
        start_time = time.time()

        # Call quality-boosted retrieval
        results = await storage.retrieve_with_quality_boost(
            query=query,
            n_results=n_results,
            quality_boost=True,
            quality_weight=quality_weight
        )

        query_time_ms = (time.time() - start_time) * 1000

        # Record query time for performance monitoring
        server.record_query_time(query_time_ms)

        if not results:
            return [types.TextContent(type="text", text="No matching memories found")]

        # Apply truncation if max_response_chars is specified
        truncated_response = _get_truncated_response_if_needed(
            results,
            max_response_chars,
            _query_results_to_dicts,
            header=f"# Quality-Boosted Search Results\nQuery: {query}\nQuality Weight: {quality_weight:.1%}\n\n"
        )
        if truncated_response:
            return truncated_response

        # Format results with quality information
        response_parts = [
            f"# Quality-Boosted Search Results",
            f"Query: {query}",
            f"Quality Weight: {quality_weight:.1%} (Semantic: {1-quality_weight:.1%})",
            f"Results: {len(results)}",
            f"Search Time: {query_time_ms:.0f}ms",
            ""
        ]

        for i, result in enumerate(results, 1):
            memory = result.memory
            semantic_score = result.debug_info.get('original_semantic_score', 0) if result.debug_info else result.relevance_score
            quality_score = result.debug_info.get('quality_score', 0.5) if result.debug_info else memory.quality_score
            composite_score = result.relevance_score

            # Format timestamp
            created_at = memory.created_at
            if created_at:
                try:
                    dt = datetime.fromtimestamp(created_at)
                    timestamp_str = dt.strftime('%Y-%m-%d %H:%M:%S')
                except (ValueError, TypeError):
                    timestamp_str = str(created_at)
            else:
                timestamp_str = "N/A"

            memory_info = [
                f"## Result {i} (Score: {composite_score:.3f})",
                f"- Semantic: {semantic_score:.3f}",
                f"- Quality: {quality_score:.3f}",
                f"- Timestamp: {timestamp_str}",
                f"- Hash: {memory.content_hash}",
                f"- Content: {memory.content[:200]}{'...' if len(memory.content) > 200 else ''}",
            ]

            if memory.tags:
                memory_info.append(f"- Tags: {', '.join(memory.tags)}")

            response_parts.append("\n".join(memory_info))
            response_parts.append("")

        return [types.TextContent(type="text", text="\n".join(response_parts))]

    except Exception as e:
        logger.error(
            "Error in quality-boosted retrieval: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(
            type="text",
            text=f"Error retrieving memories with quality boost: {str(e)}"
        )]


class _InvalidTagMatchError(ValueError):
    """Raised when a tool's advertised tag-match enum is not respected."""


def _validate_tag_match(arguments: dict) -> None:
    """Reject invalid tag-match values without validating unrelated arguments."""
    tag_match = arguments.get("tag_match", "any")
    if tag_match not in ("any", "all"):
        raise _InvalidTagMatchError("Invalid tag_match: expected 'any' or 'all'")


async def handle_memory_list(server, arguments: dict) -> List[types.TextContent]:
    """Unified handler for listing memories with pagination and optional filters."""
    from ...services.memory_service import normalize_tags

    _validate_tag_match(arguments)

    try:
        # Initialize storage when needed
        await server._ensure_storage_initialized()

        # Get parameters
        page = arguments.get("page", 1)
        page_size = arguments.get("page_size", 20)
        tags = arguments.get("tags")
        tag_match = arguments.get("tag_match", "any")
        memory_type = arguments.get("memory_type")
        stale_days = arguments.get("stale_days")
        store = arguments.get("store", "default")
        if store == "all":
            store = None

        # Normalize tags if provided
        if tags:
            tags = normalize_tags(tags)

        # Call memory service list_memories
        agent_id = arguments.get("agent_id") or None
        result = await server.memory_service.list_memories(
            page=page,
            page_size=page_size,
            tags=tags,
            tag_match=tag_match,
            memory_type=memory_type,
            stale_days=stale_days,
            store=store,
            agent_id=agent_id,
        )

        # Check for errors
        if result.get("error"):
            return [types.TextContent(type="text", text=f"Error listing memories: {result['error']}")]

        # Format response
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2, default=str)
        )]

    except Exception as e:
        error_msg = f"Error listing memories: {str(e)}"
        logger.error(
            "%s\n%s",
            _sanitize_log_value(error_msg),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=error_msg)]


async def handle_search_by_tag(server, arguments: dict) -> List[types.TextContent]:
    from ...services.memory_service import normalize_tags

    tags = normalize_tags(arguments.get("tags", []))
    max_response_chars = _get_max_response_chars(arguments)

    if not tags:
        return [types.TextContent(type="text", text="Error: Tags are required")]

    try:
        # Initialize storage lazily when needed (also initializes memory_service)
        await server._ensure_storage_initialized()

        # Call shared MemoryService business logic
        result = await server.memory_service.search_by_tag(tags=tags)

        if result.get("error"):
            return [types.TextContent(type="text", text=f"Error searching by tags: {result['error']}")]

        memories = result.get("memories", [])
        if not memories:
            return [types.TextContent(
                type="text",
                text=f"No memories found with tags: {', '.join(tags)}"
            )]

        # Apply truncation if max_response_chars is specified
        truncated_response = _get_truncated_response_if_needed(
            memories,
            max_response_chars,
            _memories_to_dicts
        )
        if truncated_response:
            return truncated_response

        formatted_results = []
        for i, memory in enumerate(memories):
            memory_info = [f"Memory {i+1}:"]
            created_at = memory.get("created_at")
            if created_at:
                try:
                    # Handle both float (timestamp) and string (ISO format) types
                    if isinstance(created_at, (int, float)):
                        dt = datetime.fromtimestamp(created_at)
                    else:
                        dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    memory_info.append(f"Timestamp: {dt.strftime('%Y-%m-%d %H:%M:%S')}")
                except (ValueError, TypeError) as e:
                    memory_info.append(f"Timestamp: {created_at}")

            memory_info.extend([
                f"Content: {memory['content']}",
                f"Hash: {memory['content_hash']}",
                f"Tags: {', '.join(memory.get('tags', []))}"
            ])
            memory_type = memory.get("memory_type")
            if memory_type:
                memory_info.append(f"Type: {memory_type}")
            memory_info.append("---")
            formatted_results.append("\n".join(memory_info))

        return [types.TextContent(
            type="text",
            text="Found the following memories:\n\n" + "\n".join(formatted_results)
        )]
    except Exception as e:
        logger.error(
            "Error searching by tags: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error searching by tags: {str(e)}")]


async def handle_delete_memory(server, arguments: dict) -> List[types.TextContent]:
    content_hash = arguments.get("content_hash")

    try:
        # Initialize storage lazily when needed (also initializes memory_service)
        await server._ensure_storage_initialized()

        # Call shared MemoryService business logic
        result = await server.memory_service.delete_memory(content_hash)

        # Handle response based on success/failure format
        if result["success"]:
            return [types.TextContent(type="text", text=f"Memory deleted successfully: {result['content_hash']}")]
        else:
            return [types.TextContent(type="text", text=f"Failed to delete memory: {result.get('error', 'Unknown error')}")]
    except Exception as e:
        logger.error(
            "Error deleting memory: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error deleting memory: {str(e)}")]


async def handle_delete_by_tag(server, arguments: dict) -> List[types.TextContent]:
    """Handler for deleting memories by tags."""
    from ...services.memory_service import normalize_tags

    tags = arguments.get("tags", [])

    if not tags:
        return [types.TextContent(type="text", text="Error: Tags array is required")]

    # Normalize tags (handles comma-separated strings and arrays)
    tags = normalize_tags(tags)

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()
        # Use delete_by_tags (plural) since tags is a list after normalize_tags
        count, message, deleted_hashes = await storage.delete_by_tags(tags)
        return [types.TextContent(type="text", text=message)]
    except Exception as e:
        logger.error(
            "Error deleting by tag: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error deleting by tag: {str(e)}")]


async def handle_delete_by_tags(server, arguments: dict) -> List[types.TextContent]:
    """Handler for explicit multiple tag deletion with progress tracking."""
    from ...services.memory_service import normalize_tags

    tags = normalize_tags(arguments.get("tags", []))

    if not tags:
        return [types.TextContent(type="text", text="Error: Tags array is required")]

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        # Generate operation ID for progress tracking
        operation_id = f"delete_by_tags_{uuid.uuid4().hex[:8]}"

        # Send initial progress notification
        await server.send_progress_notification(operation_id, 0, f"Starting deletion of memories with tags: {', '.join(tags)}")

        # Execute deletion with progress updates
        await server.send_progress_notification(operation_id, 25, "Searching for memories to delete...")

        # If storage supports progress callbacks, use them
        if hasattr(storage, 'delete_by_tags_with_progress'):
            count, message = await storage.delete_by_tags_with_progress(
                tags,
                progress_callback=lambda p, msg: asyncio.create_task(
                    server.send_progress_notification(operation_id, 25 + (p * 0.7), msg)
                )
            )
        else:
            await server.send_progress_notification(operation_id, 50, "Deleting memories...")
            count, message, deleted_hashes = await storage.delete_by_tags(tags)
            await server.send_progress_notification(operation_id, 90, f"Deleted {count} memories")

        # Complete the operation
        await server.send_progress_notification(operation_id, 100, f"Deletion completed: {message}")

        return [types.TextContent(type="text", text=f"{message} (Operation ID: {operation_id})")]
    except Exception as e:
        logger.error(
            "Error deleting by tags: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error deleting by tags: {str(e)}")]


async def handle_delete_by_all_tags(server, arguments: dict) -> List[types.TextContent]:
    """Handler for deleting memories that contain ALL specified tags."""
    from ...services.memory_service import normalize_tags

    tags = normalize_tags(arguments.get("tags", []))

    if not tags:
        return [types.TextContent(type="text", text="Error: Tags array is required")]

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()
        count, message = await storage.delete_by_all_tags(tags)
        return [types.TextContent(type="text", text=message)]
    except Exception as e:
        logger.error(
            "Error deleting by all tags: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error deleting by all tags: {str(e)}")]


async def handle_memory_delete(server, arguments: dict) -> List[types.TextContent]:
    """Unified handler for memory deletion with flexible filtering."""
    from ...services.memory_service import normalize_tags

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        # Normalize tags if present
        tags = arguments.get("tags")
        if tags:
            tags = normalize_tags(tags)

        store = arguments.get("store", "default")
        if store == "all":
            store = None

        # Call unified delete_memories method
        result = await storage.delete_memories(
            content_hash=arguments.get("content_hash"),
            tags=tags,
            tag_match=arguments.get("tag_match", "any"),
            before=arguments.get("before"),
            after=arguments.get("after"),
            dry_run=arguments.get("dry_run", False),
            store=store,
        )

        # Format response
        if result["success"]:
            response = result["message"]
            if result.get("dry_run"):
                response += f"\n\nWould delete {result['deleted_count']} memories"
                if result['deleted_count'] > 0:
                    response += f"\nHashes: {', '.join(result['deleted_hashes'][:5])}"
                    if result['deleted_count'] > 5:
                        response += f" ... and {result['deleted_count'] - 5} more"
            else:
                response += f"\n\nDeleted {result['deleted_count']} memories"
        else:
            response = f"Error: {result.get('error', 'Unknown error')}"

        return [types.TextContent(type="text", text=response)]

    except Exception as e:
        logger.error(
            "Error in memory_delete: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error deleting memories: {str(e)}")]


async def handle_cleanup_duplicates(server, arguments: dict) -> List[types.TextContent]:
    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()
        count, message = await storage.cleanup_duplicates()
        return [types.TextContent(type="text", text=message)]
    except Exception as e:
        logger.error(
            "Error cleaning up duplicates: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error cleaning up duplicates: {str(e)}")]


async def _format_beliefs_section(arguments: dict, storage) -> str:
    """Append beliefs section if include_beliefs=True."""
    if not arguments.get("include_beliefs"):
        return ""
    try:
        from ...consolidation.belief_service import BeliefService

        svc = BeliefService(storage)
        # Same store as the memory results above, so a per-store grant can
        # cover include_beliefs (#1877).
        beliefs = await svc.get_beliefs(store=arguments.get("store", "default"))

        if not beliefs:
            return ""

        lines = ["\n\n--- Beliefs (derived knowledge) ---"]
        for idx, b in enumerate(beliefs, 1):
            lines.append(
                f"{idx}. [conf={b['confidence']:.2f}] {b['content']}\n"
                f"   Hash: {b['belief_hash']}\n"
                f"   Status: {b['status']} | Sources: {len(b.get('derived_from', []))}"
            )
        return neutralize_origin_lines("\n".join(lines))
    except Exception:
        return ""


def _should_use_cascading_fallback(
    arguments: dict, query: str | None, memories: list[dict]
) -> bool:
    """Return whether sparse semantic or hybrid results should use fallback."""
    minimum_results = 3
    if not (
        arguments.get("fallback", False)
        and query
        and arguments.get("mode", "semantic") in ("semantic", "hybrid")
        and len(memories) < minimum_results
    ):
        return False

    high_score_count = sum(
        1 for memory in memories if memory.get("similarity_score", 0) >= 0.4
    )
    return high_score_count < minimum_results


def _append_unique_fallback_memories(
    memories: list[dict],
    fallback_memories: list[dict],
    seen_hashes: set[str | None],
    match_method: str,
) -> None:
    """Append fallback memories that are not already present."""
    for memory in fallback_memories:
        content_hash = memory.get("content_hash")
        if content_hash not in seen_hashes:
            memory["match_method"] = match_method
            memories.append(memory)
            seen_hashes.add(content_hash)


async def _collect_cascading_fallback_memories(
    storage, filters: dict, query: str, memories: list[dict], limit: int,
    store=None,
) -> list[dict]:
    """Combine exact and tag fallback results while preserving their labels.

    ``store`` is the partition the main search ran in (``None`` for ``all``),
    so the fallbacks never return another store's memories (#1876).
    """
    seen_hashes = {memory.get("content_hash") for memory in memories}
    filters = {**filters, "store": store}
    exact_memories = await _search_exact_fallback(storage, query, limit, filters)
    _append_unique_fallback_memories(
        memories, exact_memories, seen_hashes, "exact_fallback"
    )
    if len(memories) < limit:
        tag_memories = await _search_tag_fallback(storage, query, limit, filters)
        _append_unique_fallback_memories(
            memories, tag_memories, seen_hashes, "tag_fallback"
        )

    for memory in memories:
        if "match_method" not in memory:
            memory["match_method"] = "semantic"
    return memories[:limit]


async def _search_exact_fallback(
    storage, query: str, limit: int, filters: dict,
) -> list[dict]:
    """Return exact-search candidates, treating a backend error as no matches."""
    result = await storage.search_memories(
        query=query,
        mode="exact",
        limit=limit,
        **filters,
    )
    if "error" in result:
        return []
    return result.get("memories", [])


async def _search_tag_fallback(
    storage, query: str, limit: int, filters: dict,
) -> list[dict]:
    """Return tag-search candidates for tokens extracted from the query."""
    query_tokens = [
        token.strip().lower().strip(".,;:!?\"'()[]{}")
        for token in query.split()
        if len(token.strip()) > 2
    ]
    if not query_tokens:
        return []
    if filters.get("tags"):
        filters = {**filters, "fallback_tags": query_tokens}
    else:
        filters = {**filters, "tags": query_tokens, "tag_match": "any"}
    result = await storage.search_memories(
        query=None,
        mode="semantic",
        limit=limit,
        **filters,
    )
    if "error" in result:
        return []
    return result.get("memories", [])


_HASH_LOOKUP_SUPPORTED_ARGUMENTS = frozenset({
    "content_hash",
    "store",
    "entity",
    "limit",
    "max_response_chars",
    "include_beliefs",
    "expand_hops",
})


async def _retrieve_by_hash(storage, content_hash: str, store):
    # Every backend confines get_by_hash to ``store`` (remote_http refuses a
    # named store against a peer that does not advertise store_scoped_access,
    # and reports the memory as missing), so a hash from another store comes
    # back as not found (#2120).
    memory = await storage.get_by_hash(content_hash, store=store)
    memories = [memory.to_dict()] if memory else []
    return {
        "memories": memories,
        "total": len(memories),
        "content_hash": content_hash,
        "mode": "hash",
    }, None


async def _retrieve_search_results(storage, arguments: dict, normalize_tags):
    """Run unified retrieval and its optional exact/tag fallback stages."""
    tags = arguments.get("tags")
    if tags:
        tags = normalize_tags(tags)

    store = arguments.get("store", "default")
    if store == "all":
        store = None

    query = arguments.get("query")
    content_hash = arguments.get("content_hash")
    if content_hash is not None:
        if "query" in arguments:
            return {"error": "query and content_hash are mutually exclusive"}, None
        if not isinstance(content_hash, str) or not content_hash.strip():
            return {"error": "content_hash must be a non-empty string"}, None
        unsupported = sorted(set(arguments) - _HASH_LOOKUP_SUPPORTED_ARGUMENTS)
        if unsupported:
            message = (
                "content_hash cannot be combined with search arguments: "
                + ", ".join(unsupported)
            )
            return {"error": message}, None
        return await _retrieve_by_hash(storage, content_hash.strip(), store)

    filters = {
        "time_expr": arguments.get("time_expr"),
        "after": arguments.get("after"),
        "before": arguments.get("before"),
        "tags": tags,
        "tag_match": arguments.get("tag_match", "any"),
        "include_superseded": arguments.get("include_superseded", False),
        "agent_id": arguments.get("agent_id") or None,
        "as_of": arguments.get("as_of"),
    }

    # Rerank stage (issue #1602): with `rerank=true` on an enabled setup the
    # candidate pool inflates to MCP_RERANK_CANDIDATES (default 40) so the
    # cross-encoder has something to order; otherwise the fetch is
    # byte-identical to today's.
    from ...quality.search_rerank import resolve_fetch_limit

    limit = resolve_fetch_limit(arguments, arguments.get("limit", 10))
    result = await storage.search_memories(
        query=query,
        mode=arguments.get("mode", "semantic"),
        quality_boost=arguments.get("quality_boost", 0.0),
        limit=limit,
        include_debug=arguments.get("include_debug", False),
        ranking_weights=arguments.get("ranking_weights"),
        store=store,
        **filters,
    )
    if "error" in result:
        return result, None

    memories = result["memories"]
    fallback_used = None
    if _should_use_cascading_fallback(arguments, query, memories):
        memories = await _collect_cascading_fallback_memories(
            storage, filters, query, memories, limit, store=store
        )
        result["memories"] = memories
        result["total"] = len(memories)
        fallback_used = True
    return result, fallback_used


async def _filter_search_results_by_entity(
    arguments: dict, memories: list[dict]
) -> tuple[list[dict], str | None]:
    """Restrict search results to an entity, or return a user-facing error."""
    entity_filter = arguments.get("entity")
    if not entity_filter:
        return memories, None

    from .graph import get_graph_storage

    graph = await get_graph_storage()
    if not graph:
        return memories, (
            "Error: entity filter requires a backend with graph support; "
            f"'{_sanitize_log_value(entity_filter)}' cannot be applied."
        )
    try:
        entity_hashes = set(await graph.find_memories_by_entity(entity_filter))
    except Exception as e:
        # Deliberately not passing exc_info: the logging module appends the
        # formatted traceback, which carries raw str(e) and so reintroduces
        # the newline forgery the wraps above exist to stop.
        logger.error(
            "Entity filter lookup failed for %s: %s\n%s",
            _sanitize_log_value(entity_filter),
            _sanitize_log_value(str(e)),
            _sanitize_log_value(traceback.format_exc()),
        )
        return memories, (
            "Error: entity filter lookup failed for "
            f"'{_sanitize_log_value(entity_filter)}': {e}"
        )

    # An entity with no linked memories filters everything out. Returning
    # unfiltered results for an explicit filter would be a silent lie.
    return [memory for memory in memories if memory.get("content_hash") in entity_hashes], None


async def _apply_memory_search_plugins(
    server, query: str | None, memories: list[dict], memory_service_type
):
    """Apply retrieval plugins when the server uses the standard service."""
    if not isinstance(server.memory_service, memory_service_type):
        return None
    return await server.memory_service.apply_retrieve_plugins(query, memories)


async def _apply_memory_search_filters(
    server, arguments: dict, query: str | None, result: dict,
    memory_service_type,
) -> tuple[list[dict], int, str | None]:
    """Apply entity filtering and retrieval plugins to the unified result."""
    memories = result["memories"]
    total = result["total"]
    memories, entity_error = await _filter_search_results_by_entity(
        arguments, memories
    )
    if entity_error:
        return memories, total, entity_error
    if arguments.get("entity"):
        total = len(memories)
        result["memories"] = memories
        result["total"] = total

    # Plugins must see the final unified-search result after fallback and entity
    # filtering, matching the legacy MemoryService retrieval path.
    plugin_memories = await _apply_memory_search_plugins(
        server, query, memories, memory_service_type
    )
    if plugin_memories is not None:
        memories = plugin_memories
        total = len(memories)
        result["memories"] = memories
        result["total"] = total
    return memories, total, None


def _summary_without_result_reason(memories: list[dict]) -> str | None:
    """Explain why a requested summary could not be produced without a result."""
    if memories:
        return "a query and a configured LLM provider are required"
    return None


async def _serialize_memory_search_summary(
    summary, total: int, result: dict, fallback_used: bool,
    arguments: dict, storage,
) -> str:
    """Serialize a validated summary with the source and retrieval metadata."""
    payload = {
        "summarized": True,
        "summary": summary.text,
        "source_hashes": summary.source_hashes,
        "snapshot": summary.snapshot,
        "summarized_count": summary.summarized_count,
        "omitted_count": summary.omitted_count,
        "total": total,
        "query": result.get("query"),
        "mode": result.get("mode"),
        "provider": summary.provider,
        "model": summary.model,
    }
    if fallback_used:
        payload["fallback_used"] = True
    if result.get("debug"):
        payload["debug"] = result["debug"]
    beliefs_section = await _format_beliefs_section(arguments, storage)
    if beliefs_section:
        payload["beliefs"] = beliefs_section.strip()
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


async def _summarize_memory_search(
    arguments: dict, query: str | None, memories: list[dict], total: int,
    result: dict, fallback_used: bool, storage, max_response_chars: int,
) -> tuple[types.TextContent | None, str]:
    """Build a summary response or a safe warning before raw-result formatting."""
    if arguments.get("summarize") is not True:
        return None, ""

    from ...services.search_summarizer import (
        MemorySearchSummarizer,
        SearchSummarizationDisabled,
    )

    reason = None
    try:
        summary = await MemorySearchSummarizer().summarize(query, memories)
        if summary is None:
            reason = _summary_without_result_reason(memories)
        else:
            summary_text = await _serialize_memory_search_summary(
                summary, total, result, fallback_used, arguments, storage
            )
            if max_response_chars <= 0 or len(summary_text) <= max_response_chars:
                return types.TextContent(type="text", text=summary_text), ""
            reason = "summary and source metadata exceed max_response_chars"
    except SearchSummarizationDisabled as e:
        reason = str(e)
    except Exception as e:
        # Do not expose provider errors or retrieved content to callers.
        logger.warning("Memory search summarization failed: %s", _sanitize_log_value(e))
        reason = "the provider failed or the summary/source validation failed"

    if not reason:
        return None, ""
    warning = f"Summarization unavailable: {reason}. Returning raw results.\n\n"
    return None, warning


def _build_memory_search_header(result: dict, total: int, fallback_used: bool) -> str:
    """Format the shared header used by raw and truncated search results."""
    header = f"Found {total} memories"
    if result.get("mode"):
        header += f" (mode: {result['mode']})"
    if fallback_used:
        header += " [fallback: exact+tag]"
    if result.get("content_hash"):
        header += f" for content hash: '{result['content_hash']}'"
    elif result.get("query"):
        header += f" for query: '{result['query']}'"
    return header


def _format_memory_search_debug(result: dict) -> str:
    """Format optional retrieval diagnostics without changing their order."""
    if not result.get("debug"):
        return ""
    debug = result["debug"]
    text = "\n\nDebug Info:"
    text += f"\n  Pre-filter count: {debug.get('pre_filter_count', 'N/A')}"
    text += f"\n  Post-filter count: {debug.get('post_filter_count', 'N/A')}"
    if debug.get("quality_boost"):
        text += f"\n  Quality boost: {debug['quality_boost']}"
    time_filter = debug.get("time_filter")
    if time_filter:
        if time_filter.get("time_expr"):
            text += f"\n  Time expression: {time_filter['time_expr']}"
        if time_filter.get("start_timestamp") or time_filter.get("end_timestamp"):
            text += (
                f"\n  Time range: {time_filter.get('start_timestamp')} - "
                f"{time_filter.get('end_timestamp')}"
            )
    text += _format_rerank_timing(debug.get("rerank_timing"))
    return text


def _format_rerank_timing(timing) -> str:
    """One block per stage of the rerank path (issue #1669); empty when the
    stage did not run under include_debug."""
    if not timing:
        return ""
    text = "\n  Rerank timing (ms):"
    if "search_ms" in timing:
        text += f"\n    search: {timing['search_ms']} (pool {timing.get('pool')})"
        text += f"\n    filters: {timing['filters_ms']}"
    if "resolve_ms" in timing:
        text += (
            f"\n    scorer resolve: {timing['resolve_ms']}"
            f" ({'cold' if timing.get('scorer_cold') else 'warm'},"
            f" hop {timing.get('resolve_hop_ms')})"
        )
    if "score_ms" in timing:
        text += (
            f"\n    score: {timing['score_ms']} (hop {timing.get('score_hop_ms')},"
            f" {timing.get('candidates')} candidates)"
        )
        for chunk in timing.get("chunks") or ():
            text += (
                f"\n      chunk of {chunk.get('items')} x {chunk.get('max_len')} tokens:"
                f" tokenize {chunk.get('tokenize_ms')}, run {chunk.get('run_ms')}"
            )
    if "rerank_ms" in timing:
        text += f"\n    rerank stage total: {timing['rerank_ms']}"
        # The fallback note means the scorer was asked and the baseline order
        # was kept; an empty pool never asked it, so it says nothing.
        if "candidates" in timing and not timing.get("applied", True):
            text += " (fell back to the unreranked order)"
    return text


def _format_search_status(memory: dict) -> str:
    """Show the version status evaluated by storage at the requested time."""
    if not memory.get("status"):
        return ""
    line = f"\n   Status: {memory['status']}"
    if memory.get("superseded_by"):
        line += f" by {memory['superseded_by'][:12]}"
        if memory.get("superseded_at_iso"):
            line += f" at {memory['superseded_at_iso']}"
    return line


def _format_search_memory(memory: dict, index: int, fallback_used: bool) -> str:
    """Format one raw memory and its retrieval metadata."""
    created_at = memory.get("created_at_iso") or str(memory.get("created_at", ""))
    tags = memory.get("tags", [])
    tags_display = f" [{', '.join(tags)}]" if tags else ""
    content_hash = memory.get("content_hash", "")
    match_info = ""
    if fallback_used and memory.get("match_method"):
        match_info = f" (via {memory['match_method']})"
    # Tags and other fields hold client text too, not only the content (#2333).
    details = neutralize_origin_lines(
        f"   Hash: {content_hash}\n"
        f"   Created: {created_at}{tags_display}{match_info}"
        + _format_search_status(memory)
        + memory.get("_corrections", "") + format_related(memory)
    )
    return (
        f"{index}. {neutralize_origin_lines(memory.get('content', ''))}\n"
        f"   Origin: {origin_label(memory)}\n"
        f"{details}"
    )


async def _format_truncated_memory_search(
    arguments: dict, storage, memories: list[dict], total: int, result: dict,
    fallback_used: bool, max_response_chars: int, summary_warning: str,
) -> types.TextContent:
    """Format search results through the configured response-length limiter."""
    from ..utils.response_limiter import format_bounded_response

    memory_dicts = [
        {
            # Count status, corrections and neighbours in the same block so
            # the limiter can only drop them together with their memory.
            "content": (
                memory.get("content", "") + _format_search_status(memory)
                + memory.get("_corrections", "")
                + format_related(memory)
            ),
            "origin": origin_label(memory),
            "content_hash": memory.get("content_hash", ""),
            "created_at": memory.get("created_at_iso")
            or str(memory.get("created_at", "")),
            "tags": memory.get("tags", []),
        }
        for memory in memories
    ]
    # Under a limit the diagnostics asked for with include_debug ride after
    # the results as the optional section, never in the required header: the
    # limiter drops an optional section before it drops a memory (Greptile
    # on #1701: in the header a long debug block could leave only the header).
    header = _build_memory_search_header(result, total, fallback_used) + "\n\n"
    optional_section = (
        _format_memory_search_debug(result)
        + await _format_beliefs_section(arguments, storage)
    )
    # Every positive limit goes through the bounded formatter, with or
    # without a summarization warning in front: the no-warning branch used to
    # budget only the memories and append the header, the truncation notice
    # and the optional section uncounted (doobidoo and ducanhnguyen223 on
    # #1701), so a response could exceed the limit by the whole debug block.
    response_text = format_bounded_response(
        memory_dicts,
        max_response_chars,
        header=summary_warning + header,
        footer=optional_section,
    )
    return types.TextContent(type="text", text=response_text)


async def _format_empty_memory_search(
    arguments: dict, storage, result: dict, max_response_chars: int,
    summary_warning: str,
) -> types.TextContent:
    """Format an empty result, including optional query and belief context."""
    from ..utils.response_limiter import format_bounded_response

    response = "No memories found"
    if result.get("content_hash"):
        response += f" for content hash: '{result['content_hash']}'"
    elif result.get("query"):
        response += f" for query: '{result['query']}'"
    # A zero-hit search still carries the diagnostics the caller asked for
    # (filter counts, and the search/filter timing of #1669): a slow empty
    # search is the one that needs them (Greptile on #1701).
    optional_section = (
        _format_memory_search_debug(result)
        + await _format_beliefs_section(arguments, storage)
    )
    # Every positive limit goes through the limiter, with or without a
    # summarization warning in front (doobidoo and ducanhnguyen223 on #1701).
    if max_response_chars > 0:
        response = format_bounded_response(
            [],
            max_response_chars,
            header=summary_warning + response,
            footer=optional_section,
        )
        return types.TextContent(type="text", text=response)
    return types.TextContent(
        type="text", text=summary_warning + response + optional_section
    )


async def _format_full_memory_search(
    arguments: dict, storage, memories: list[dict], total: int, result: dict,
    fallback_used: bool, summary_warning: str,
) -> types.TextContent:
    """Format the full, non-truncated raw memory-search response."""
    formatted_results = [
        _format_search_memory(memory, index, fallback_used)
        for index, memory in enumerate(memories, 1)
    ]
    header = _build_memory_search_header(result, total, fallback_used)
    header += _format_memory_search_debug(result)
    beliefs_section = await _format_beliefs_section(arguments, storage)
    return types.TextContent(
        type="text",
        text=(
            summary_warning + header + "\n\n"
            + "\n\n".join(formatted_results) + beliefs_section
        ),
    )


async def handle_memory_search(server, arguments: dict) -> List[types.TextContent]:
    """Unified handler for memory search with flexible modes and filters."""
    from ...services.memory_service import MemoryService, normalize_tags

    _validate_tag_match(arguments)

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        # Get max_response_chars for truncation
        max_response_chars = _get_max_response_chars(arguments)
        query = arguments.get("query")
        t_begin = time.perf_counter()
        result, fallback_used = await _retrieve_search_results(
            storage, arguments, normalize_tags
        )
        t_searched = time.perf_counter()

        # Check for errors
        if "error" in result:
            return [types.TextContent(type="text", text=f"Error: {result['error']}")]
        pool = len(result.get("memories") or ())

        memories, total, filter_error = await _apply_memory_search_filters(
            server, arguments, query, result, MemoryService
        )
        if filter_error:
            return [types.TextContent(type="text", text=filter_error)]
        t_filtered = time.perf_counter()

        # Optional second-stage rerank (issue #1602): per-call opt-in, gated by
        # MCP_RERANK_ENABLED. Runs after every narrowing stage, so callers see
        # the final ordering. Off it is a passthrough -- byte-identical to
        # today's response.
        from ...quality.search_rerank import apply_search_rerank
        memories, total = await apply_search_rerank(
            arguments, query, memories, total, result
        )
        t_reranked = time.perf_counter()
        # Stage timing for the rerank path (issue #1669): present only when the
        # rerank stage ran under include_debug. The stages before it are added
        # here, where they are measured; formatting comes after the response is
        # built, so it can only be logged.
        rerank_timing = (result.get("debug") or {}).get("rerank_timing")
        if rerank_timing is not None:
            rerank_timing["search_ms"] = round((t_searched - t_begin) * 1000, 1)
            rerank_timing["pool"] = pool
            rerank_timing["filters_ms"] = round((t_filtered - t_searched) * 1000, 1)
            rerank_timing["rerank_ms"] = round((t_reranked - t_filtered) * 1000, 1)
        response = await _finish_memory_search(
            arguments, query, memories, total, result, fallback_used, storage,
            max_response_chars,
        )
        if rerank_timing is not None:
            logger.debug(
                "memory_search rerank timing: search %.1f ms (pool %d) | filters %.1f ms"
                " | rerank %.1f ms | format %.1f ms",
                rerank_timing["search_ms"], pool, rerank_timing["filters_ms"],
                rerank_timing["rerank_ms"], (time.perf_counter() - t_reranked) * 1000,
            )
        return response

    except Exception as e:
        logger.error(
            "Error in memory_search: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error searching memories: {str(e)}")]


async def _finish_memory_search(
    arguments, query, memories, total, result, fallback_used, storage,
    max_response_chars,
) -> List[types.TextContent]:
    """Summarize, truncate or format the search result: the tail of
    ``handle_memory_search``, moved out so the handler can time the stages
    before it (issue #1669). Behaviour unchanged."""
    # Summarize only after retrieval, filters, and plugins. The helper keeps
    # raw results intact as a safe fallback when the provider is unavailable.
    summary_response, summary_warning = await _summarize_memory_search(
        arguments, query, memories, total, result, fallback_used, storage,
        max_response_chars,
    )
    if summary_response is not None:
        return [summary_response]

    # Graph expansion (#2162): opt-in, after every narrowing stage and only
    # when raw results are returned. A summary replaces the memories, so it
    # has nothing to hang neighbours on.
    await attach_corrections(storage, arguments, memories)
    related_error = await attach_related(
        storage, arguments, memories, may_truncate=max_response_chars > 0
    )
    if related_error:
        return [types.TextContent(type="text", text=related_error)]

    if max_response_chars > 0 and memories:
        return [await _format_truncated_memory_search(
            arguments, storage, memories, total, result, fallback_used,
            max_response_chars, summary_warning,
        )]
    if not memories:
        return [await _format_empty_memory_search(
            arguments, storage, result, max_response_chars, summary_warning
        )]
    return [await _format_full_memory_search(
        arguments, storage, memories, total, result, fallback_used,
        summary_warning,
    )]


def _normalize_update_fields(updates: dict) -> None:
    """Normalize the caller's tags and memory_type in place and drop a claimed origin.

    The type gets the ontology coercion a store applies. The in-place update
    used to hand any string to storage as the type (GHSA-6wcg-fr6r-q2m5).
    Storage itself must not coerce: sync replays types through the same call,
    and a node that lacks a custom type has to keep it.
    """
    from ...models.ontology import coerce_memory_type  # inline import: matches the handlers' lazy service imports
    from ...services.memory_service import normalize_tags  # inline import: matches the handlers' lazy service imports
    if "tags" in updates:
        updates["tags"] = normalize_tags(updates["tags"])
    if "memory_type" in updates:
        updates["memory_type"] = coerce_memory_type(updates["memory_type"])
    # The origin is the server's to set, nested or as a top-level field (#2333).
    updates.pop(ORIGIN_KEY, None)
    if isinstance(updates.get("metadata"), dict):
        updates["metadata"] = without_origin(updates["metadata"])


# Shown when memory_update receives new content without versioned=true.
_CONTENT_NOT_CHANGED = (
    "content was not changed. To change it, set versioned=true and provide updates.content."
)


def _drop_versioned_only_fields(updates: dict) -> tuple[dict, str]:
    """Return the fields an in-place update may write, and a note if new content was dropped.

    content and reason apply to versioned updates only; strip them so they
    cannot advance updated_at or leak into custom metadata on this path.
    Tell the caller when new content was dropped: a plain success reads as
    "the correction was saved" while search keeps returning the old text.
    """
    note = f" Note: {_CONTENT_NOT_CHANGED}" if updates.get("content") else ""
    return {k: v for k, v in updates.items() if k not in ("content", "reason")}, note


def _invalid_condition(if_metadata: Any, versioned: bool) -> Optional[str]:
    """Why a memory_update precondition cannot be used, or None (#2269)."""
    if if_metadata is None:
        return None
    invalid = validate_if_metadata(if_metadata)
    if invalid:
        return invalid
    return "if_metadata cannot be combined with versioned=true." if versioned else None


def _conditional_outcome(
    content_hash: str, success: bool, message: str
) -> Optional[List[types.TextContent]]:
    """Result of a conditional update, with the outcome as JSON on the last line.

    Losing the race is an expected result, not a tool error. Any other failure
    returns None and is reported like that of an ordinary update.
    """
    if success:
        logger.info(
            "Conditional update applied for memory %s",
            _sanitize_log_value(content_hash),
        )
        text, outcome = f"Successfully updated memory metadata. {message}", {
            "applied": True
        }
    else:
        current = parse_failure(message)
        if current is None:
            return None
        logger.info(
            "Conditional update not applied for memory %s: precondition failed",
            _sanitize_log_value(content_hash),
        )
        text = "Update not applied: the memory no longer matches if_metadata."
        outcome = {"applied": False, "reason": PRECONDITION_FAILED, "current": current}
    return [types.TextContent(type="text", text=f"{text}\n{json.dumps(outcome)}")]


async def _update_metadata_in_place(
    storage: Any,
    content_hash: str,
    updates: dict,
    if_metadata: Optional[dict],
    **options: Any,
) -> List[types.TextContent]:
    """Run memory_update without a new version and phrase the result."""
    updates, note = _drop_versioned_only_fields(updates)
    if note and not updates:
        return [types.TextContent(type="text", text=f"Error: {_CONTENT_NOT_CHANGED}")]
    # Passed only when set, so the call is unchanged for ordinary updates.
    if if_metadata is not None:
        options["if_metadata"] = if_metadata
    success, message = await storage.update_memory_metadata(
        content_hash=content_hash, updates=updates, **options
    )
    if if_metadata is not None:
        outcome = _conditional_outcome(
            content_hash, success, message + note if success else message
        )
        if outcome is not None:
            return outcome

    if success:
        logger.info(
            "Successfully updated metadata for memory %s",
            _sanitize_log_value(content_hash),
        )
        return [
            types.TextContent(
                type="text",
                text=f"Successfully updated memory metadata. {message}{note}",
            )
        ]
    logger.warning(
        "Failed to update metadata for memory %s: %s",
        _sanitize_log_value(content_hash),
        _sanitize_log_value(message),
    )
    return [
        types.TextContent(
            type="text", text=f"Failed to update memory metadata: {message}"
        )
    ]


async def handle_update_memory_metadata(server, arguments: dict) -> List[types.TextContent]:
    """Handle memory metadata update requests."""
    try:
        content_hash = arguments.get("content_hash")
        updates = arguments.get("updates")
        preserve_timestamps = arguments.get("preserve_timestamps", True)

        if not content_hash:
            return [types.TextContent(type="text", text="Error: content_hash is required")]

        if not updates:
            return [types.TextContent(type="text", text="Error: updates dictionary is required")]

        if not isinstance(updates, dict):
            return [types.TextContent(type="text", text="Error: updates must be a dictionary")]

        _normalize_update_fields(updates)

        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        # Per-store confinement for this hash-addressed update. The transport
        # gate authorizes the *claimed* store, but the update resolves by
        # content_hash and would otherwise ignore it — so a token scoped to one
        # store could update another store's memory. When a store is claimed,
        # resolve the hash within it first: get_by_hash confines to ``store`` on
        # every backend, so a hash from another store comes back missing -> not
        # found (remote_http refuses a named store against a peer that does not
        # advertise store_scoped_access, which reads the same way) (#2120).
        claimed_store = arguments.get("store")
        # Handed to the storage calls below as well, so the lookup and the write
        # themselves are confined (#1875).
        scope: dict = {}
        if claimed_store is not None and claimed_store != "all":
            # Raise rather than return: a refused update must surface as a tool
            # error (isError=true), so a client checking the MCP success flag
            # cannot mistake it for a completed write. The /mcp shim and the SDK
            # both map a raised exception to isError; the broad except below
            # re-raises PermissionError so it is not flattened into a
            # success-looking TextContent.
            if await storage.get_by_hash(content_hash, store=claimed_store) is None:
                raise PermissionError("memory not found in the requested store")
            scope = {"store": claimed_store}

        versioned = arguments.get("versioned", False)

        # Conditional update (#2269): apply only while the named metadata keys
        # still hold the expected values. Validated before any write.
        if_metadata = arguments.get("if_metadata")
        invalid = _invalid_condition(if_metadata, versioned)
        if invalid:
            return [types.TextContent(type="text", text=f"Error: {invalid}")]

        if versioned:
            # Check if backend supports versioned updates
            if not hasattr(storage, "update_memory_versioned"):
                return [types.TextContent(
                    type="text",
                    text="Error: versioned updates are not supported by the current storage backend."
                )]

            new_content = updates.get("content", "")
            if not new_content:
                return [types.TextContent(
                    type="text",
                    text="Error: versioned update requires 'content' field in updates."
                )]

            # Validate before any write: a truthy non-dict (a list, a string) would
            # only fail at .items() below, after update_memory_versioned() has
            # already superseded the old row.
            caller_metadata = updates.get("metadata")
            if caller_metadata is not None and not isinstance(caller_metadata, dict):
                return [types.TextContent(
                    type="text",
                    text="Error: metadata must be a dictionary of custom fields."
                )]
            success, message, new_hash = await storage.update_memory_versioned(
                content_hash=content_hash,
                new_content=new_content,
                new_tags=updates.get("tags"),
                new_memory_type=updates.get("memory_type"),
                reason=updates.get("reason"),
                **scope,
            )

            if success:
                # The new version inherits the old row's custom metadata, and the
                # schema tells callers that fields passed in metadata override those
                # inherited values, so apply them after the write. Same merge
                # evolve_memory() uses: caller keys win over the inherited ones.
                # tags/type are excluded — they are dedicated Memory fields and
                # already went through new_tags/new_memory_type above. superseded_by
                # and evolution_reason are lineage keys the storage layer owns: a
                # caller-supplied superseded_by makes Milvus hide this very version
                # from search (milvus.py:1721), and evolution_reason describes the
                # parent row, not this one.
                final_metadata = {
                    k: v for k, v in (caller_metadata or {}).items()
                    if k not in ("tags", "type", "superseded_by", "evolution_reason")
                }
                overrides_applied = True
                if final_metadata:
                    meta_ok, meta_msg = await storage.update_memory_metadata(
                        new_hash, {"metadata": final_metadata}, preserve_timestamps=True, **scope
                    )
                    overrides_applied = meta_ok
                    if not meta_ok:
                        message = f"{message} (metadata overrides were NOT applied: {meta_msg})"
                logger.info("Versioned update: %s -> %s", _sanitize_log_value(content_hash), _sanitize_log_value(new_hash))
                # Say which of the two happened: the version is committed either
                # way, so a caller cannot tell a failed override from a clean run
                # unless the text separates them.
                status = (
                    "Versioned update successful."
                    if overrides_applied
                    else "Versioned update created the new version, but the metadata overrides were not applied."
                )
                return [types.TextContent(
                    type="text",
                    text=f"{status} New hash: {new_hash}, parent hash: {content_hash}. {message}"
                )]
            else:
                return [types.TextContent(type="text", text=f"Failed versioned update: {message}")]

        return await _update_metadata_in_place(
            storage,
            content_hash,
            updates,
            if_metadata,
            preserve_timestamps=preserve_timestamps,
            **scope,
        )

    except PermissionError:
        # A store-scope refusal must propagate as a tool error (isError), not be
        # flattened into a success-looking TextContent by the handler below.
        raise
    except Exception as e:
        error_msg = f"Error updating memory metadata: {str(e)}"
        logger.error(
            "%s\n%s",
            _sanitize_log_value(error_msg),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=error_msg)]


async def handle_debug_retrieve(server, arguments: dict) -> List[types.TextContent]:
    query = arguments.get("query")
    n_results = arguments.get("n_results", 5)
    similarity_threshold = arguments.get("similarity_threshold", 0.0)

    if not query:
        return [types.TextContent(type="text", text="Error: Query is required")]

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        from ...utils.debug import debug_retrieve_memory
        results = await debug_retrieve_memory(
            storage,
            query,
            n_results,
            similarity_threshold
        )

        if not results:
            return [types.TextContent(type="text", text="No matching memories found")]

        formatted_results = []
        for i, result in enumerate(results):
            memory_info = [
                f"Memory {i+1}:",
                f"Content: {result.memory.content}",
                f"Hash: {result.memory.content_hash}",
                f"Similarity Score: {result.relevance_score:.4f}"
            ]

            # Add debug info if available
            if result.debug_info:
                if 'raw_distance' in result.debug_info:
                    memory_info.append(f"Raw Distance: {result.debug_info['raw_distance']:.4f}")
                if 'backend' in result.debug_info:
                    memory_info.append(f"Backend: {result.debug_info['backend']}")
                if 'query' in result.debug_info:
                    memory_info.append(f"Query: {result.debug_info['query']}")
                if 'similarity_threshold' in result.debug_info:
                    memory_info.append(f"Threshold: {result.debug_info['similarity_threshold']:.2f}")

            if result.memory.tags:
                memory_info.append(f"Tags: {', '.join(result.memory.tags)}")
            memory_info.append("---")
            formatted_results.append("\n".join(memory_info))

        return [types.TextContent(
            type="text",
            text="Found the following memories:\n\n" + "\n".join(formatted_results)
        )]
    except Exception as e:
        return [types.TextContent(type="text", text=f"Error in debug retrieve: {str(e)}")]


async def handle_exact_match_retrieve(server, arguments: dict) -> List[types.TextContent]:
    content = arguments.get("content")
    if not content:
        return [types.TextContent(type="text", text="Error: Content is required")]

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        from ...utils.debug import exact_match_retrieve
        memories = await exact_match_retrieve(storage, content)

        if not memories:
            return [types.TextContent(type="text", text="No exact matches found")]

        formatted_results = []
        for i, memory in enumerate(memories):
            memory_info = [
                f"Memory {i+1}:",
                f"Content: {memory.content}",
                f"Hash: {memory.content_hash}"
            ]

            if memory.tags:
                memory_info.append(f"Tags: {', '.join(memory.tags)}")
            memory_info.append("---")
            formatted_results.append("\n".join(memory_info))

        return [types.TextContent(
            type="text",
            text="Found the following exact matches:\n\n" + "\n".join(formatted_results)
        )]
    except Exception as e:
        return [types.TextContent(type="text", text=f"Error in exact match retrieve: {str(e)}")]


async def handle_get_raw_embedding(server, arguments: dict) -> List[types.TextContent]:
    content = arguments.get("content")
    if not content:
        return [types.TextContent(type="text", text="Error: Content is required")]

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        from ...utils.debug import get_raw_embedding
        result = await asyncio.to_thread(get_raw_embedding, storage, content)

        if result["status"] == "success":
            embedding = result["embedding"]
            dimension = result["dimension"]
            # Show first 10 and last 10 values for readability
            if len(embedding) > 20:
                embedding_str = f"[{', '.join(f'{x:.6f}' for x in embedding[:10])}, ..., {', '.join(f'{x:.6f}' for x in embedding[-10:])}]"
            else:
                embedding_str = f"[{', '.join(f'{x:.6f}' for x in embedding)}]"

            return [types.TextContent(
                type="text",
                text=f"Embedding generated successfully:\n"
                     f"Dimension: {dimension}\n"
                     f"Vector: {embedding_str}"
            )]
        else:
            return [types.TextContent(
                type="text",
                text=f"Failed to generate embedding: {result['error']}"
            )]

    except Exception as e:
        return [types.TextContent(type="text", text=f"Error getting raw embedding: {str(e)}")]


async def handle_recall_memory(server, arguments: dict) -> List[types.TextContent]:
    """
    Handle memory recall requests with natural language time expressions.

    Supports queries like:
    - "yesterday"
    - "last week"
    - "2 days ago"
    - "last Monday"
    - "from January to March"
    """
    from ...utils.time_parser import extract_time_expression

    query = arguments.get("query", "")
    n_results = arguments.get("n_results", 5)
    max_response_chars = _get_max_response_chars(arguments)

    if not query:
        return [types.TextContent(type="text", text="Error: Query is required")]

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        # Parse natural language time expressions
        cleaned_query, (start_timestamp, end_timestamp) = extract_time_expression(query)

        # Log the parsed timestamps and clean query (query text at DEBUG: it is the user's prompt)
        logger.debug("Original query: %s", _sanitize_log_value(query))
        logger.debug("Cleaned query for semantic search: %s", _sanitize_log_value(cleaned_query))
        logger.info("Parsed time range: %s to %s", start_timestamp, end_timestamp)

        # Log more detailed timestamp information for debugging
        if start_timestamp is not None:
            start_dt = datetime.fromtimestamp(start_timestamp)
            logger.info("Start timestamp: %s (%s)", start_timestamp, start_dt.strftime('%Y-%m-%d %H:%M:%S'))
        if end_timestamp is not None:
            end_dt = datetime.fromtimestamp(end_timestamp)
            logger.info("End timestamp: %s (%s)", end_timestamp, end_dt.strftime('%Y-%m-%d %H:%M:%S'))

        # No fallback re-parse of the raw query: extract_time_expression already
        # matched every time expression with word boundaries, while
        # parse_time_expression has none, so re-parsing "Spring Boot config" or
        # "fallback config" turned "spring" / "fall" into a season filter.

        # Format human-readable time range for response
        time_range_str = ""
        if start_timestamp is not None and end_timestamp is not None:
            start_dt = datetime.fromtimestamp(start_timestamp)
            end_dt = datetime.fromtimestamp(end_timestamp)
            time_range_str = f" from {start_dt.strftime('%Y-%m-%d %H:%M')} to {end_dt.strftime('%Y-%m-%d %H:%M')}"

        # Retrieve memories with timestamp filter and optional semantic search
        # If cleaned_query is empty or just whitespace after removing time expressions,
        # we should perform time-based retrieval only
        semantic_query = cleaned_query.strip() if cleaned_query.strip() else None

        # Use the enhanced recall method that combines semantic search with time filtering,
        # or just time filtering if no semantic query
        results = await storage.recall(
            query=semantic_query,
            n_results=n_results,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp
        )

        if not results:
            no_results_msg = f"No memories found{time_range_str}"
            return [types.TextContent(type="text", text=no_results_msg)]

        # Apply truncation if max_response_chars is specified
        truncated_response = _get_truncated_response_if_needed(
            results,
            max_response_chars,
            _query_results_to_dicts,
            header=f"Found memories{time_range_str}:\n\n" if time_range_str else ""
        )
        if truncated_response:
            return truncated_response

        # Format results
        formatted_results = []
        for i, result in enumerate(results):
            memory_dt = result.memory.timestamp

            memory_info = [
                f"Memory {i+1}:",
            ]

            # Add timestamp if available
            if memory_dt:
                memory_info.append(f"Timestamp: {memory_dt.strftime('%Y-%m-%d %H:%M:%S')}")

            # Add other memory information
            memory_info.extend([
                f"Content: {result.memory.content}",
                f"Hash: {result.memory.content_hash}"
            ])

            # Add relevance score if available (may not be for time-only queries)
            if hasattr(result, 'relevance_score') and result.relevance_score is not None:
                memory_info.append(f"Relevance Score: {result.relevance_score:.2f}")

            # Add tags if available
            if result.memory.tags:
                memory_info.append(f"Tags: {', '.join(result.memory.tags)}")

            memory_info.append("---")
            formatted_results.append("\n".join(memory_info))

        # Include time range in response if available
        found_msg = f"Found {len(results)} memories{time_range_str}:"
        return [types.TextContent(
            type="text",
            text=f"{found_msg}\n\n" + "\n".join(formatted_results)
        )]

    except Exception as e:
        logger.error(
            "Error in recall_memory: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(type="text", text=f"Error recalling memories: {str(e)}")]


async def handle_recall_by_timeframe(server, arguments: dict) -> List[types.TextContent]:
    """Handle recall by timeframe requests."""
    max_response_chars = _get_max_response_chars(arguments)

    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        start_date = datetime.fromisoformat(arguments["start_date"]).date()
        end_date = datetime.fromisoformat(arguments.get("end_date", arguments["start_date"])).date()
        n_results = arguments.get("n_results", 5)

        # Get timestamp range
        start_timestamp = datetime(start_date.year, start_date.month, start_date.day).timestamp()
        end_timestamp = datetime(end_date.year, end_date.month, end_date.day, 23, 59, 59).timestamp()

        # Log the timestamp values for debugging
        logger.info("Recall by timeframe: %s to %s", start_date, end_date)
        logger.info("Start timestamp: %s (%s)", start_timestamp, datetime.fromtimestamp(start_timestamp).strftime('%Y-%m-%d %H:%M:%S'))
        logger.info("End timestamp: %s (%s)", end_timestamp, datetime.fromtimestamp(end_timestamp).strftime('%Y-%m-%d %H:%M:%S'))

        # Retrieve memories with proper parameters - query is None because this is pure time-based filtering
        results = await storage.recall(
            query=None,
            n_results=n_results,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp
        )

        if not results:
            return [types.TextContent(type="text", text=f"No memories found from {start_date} to {end_date}")]

        # Apply truncation if max_response_chars is specified
        truncated_response = _get_truncated_response_if_needed(
            results,
            max_response_chars,
            _query_results_to_dicts,
            header=f"Found memories from {start_date} to {end_date}:\n\n"
        )
        if truncated_response:
            return truncated_response

        formatted_results = []
        for i, result in enumerate(results):
            memory_timestamp = result.memory.timestamp
            memory_info = [
                f"Memory {i+1}:",
            ]

            # Add timestamp if available
            if memory_timestamp:
                memory_info.append(f"Timestamp: {memory_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")

            memory_info.extend([
                f"Content: {result.memory.content}",
                f"Hash: {result.memory.content_hash}"
            ])

            if result.memory.tags:
                memory_info.append(f"Tags: {', '.join(result.memory.tags)}")
            memory_info.append("---")
            formatted_results.append("\n".join(memory_info))

        return [types.TextContent(
            type="text",
            text=f"Found {len(results)} memories from {start_date} to {end_date}:\n\n" + "\n".join(formatted_results)
        )]

    except Exception as e:
        logger.error(
            "Error in recall_by_timeframe: %s\n%s",
            _sanitize_log_value(e),
            _sanitize_log_value(traceback.format_exc()),
        )
        return [types.TextContent(
            type="text",
            text=f"Error recalling memories: {str(e)}"
        )]


async def handle_delete_by_timeframe(server, arguments: dict) -> List[types.TextContent]:
    """Handle delete by timeframe requests."""
    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        start_date = datetime.fromisoformat(arguments["start_date"]).date()
        end_date = datetime.fromisoformat(arguments.get("end_date", arguments["start_date"])).date()
        tag = arguments.get("tag")

        count, message = await storage.delete_by_timeframe(start_date, end_date, tag)
        return [types.TextContent(
            type="text",
            text=f"Deleted {count} memories: {message}"
        )]

    except Exception as e:
        return [types.TextContent(
            type="text",
            text=f"Error deleting memories: {str(e)}"
        )]


async def handle_delete_before_date(server, arguments: dict) -> List[types.TextContent]:
    """Handle delete before date requests."""
    try:
        # Initialize storage lazily when needed
        storage = await server._ensure_storage_initialized()

        before_date = datetime.fromisoformat(arguments["before_date"]).date()
        tag = arguments.get("tag")

        count, message = await storage.delete_before_date(before_date, tag)
        return [types.TextContent(
            type="text",
            text=f"Deleted {count} memories: {message}"
        )]

    except Exception as e:
        return [types.TextContent(
            type="text",
            text=f"Error deleting memories: {str(e)}"
        )]
