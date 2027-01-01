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
Helpers shared by both Milvus modules: escaping for filter expressions and
draining a ``QueryIterator``.

Milvus takes filters as expression strings, so every caller-supplied value ends
up interpolated into a double-quoted literal. Both Milvus modules build those
strings, hence the shared helper rather than a copy in each (issue #244). Both
modules also drain ``QueryIterator``s, so the drain loop lives here once as
well (#2548), and both load collections that already exist (#2598).
"""

import logging
from typing import Any, Protocol

from ..compat import _sanitize_log_value

logger = logging.getLogger(__name__)


class QueryIteratorLike(Protocol):
    """What ``drain_query_iterator`` needs from a pymilvus ``QueryIterator``.

    Described structurally so this module does not import pymilvus.
    """

    # The bodies are `pass` rather than `...`: both are no-ops, but CodeQL's
    # py/ineffectual-statement ("Statement has no effect") flags the ellipsis
    # expression in a Protocol stub. The bodies stay comments plus `pass`
    # because a docstring is a statement of its own and would make the `pass`
    # unnecessary (ruff PIE790).
    def next(self) -> list:
        # Return the next batch of rows, or an empty list at the end.
        pass

    def close(self) -> None:
        # Release the iterator on the server.
        pass


def drain_query_iterator(iterator: QueryIteratorLike) -> list[dict[str, Any]]:
    """Drain a pymilvus ``QueryIterator`` into a plain list, once per row.

    Milvus Lite can return the last batch of a scan a second time before the
    iterator reports end-of-data with an empty batch. Every scan in the Milvus
    storage backends that collects rows into a list goes through this helper so
    that a repeated batch cannot be counted or paged twice: rows are
    de-duplicated by their primary-key ``id``, and rows without an ``id`` are
    kept as returned. The iterator is always closed, and a close error never
    masks the rows already drained.

    Args:
        iterator: Object exposing ``next()`` (returning a batch or an empty
            falsy value at the end) and ``close()``.

    Returns:
        The rows of every batch, with later duplicates of an ``id`` dropped.
    """
    rows: list[dict[str, Any]] = []
    seen_ids: set = set()
    try:
        while True:
            batch = iterator.next()
            if not batch:
                break
            for row in batch:
                row_id = row.get("id") if isinstance(row, dict) else None
                if row_id is not None:
                    if row_id in seen_ids:
                        continue
                    seen_ids.add(row_id)
                rows.append(row)
    finally:
        try:
            iterator.close()
        except Exception:  # noqa: BLE001, S110 — teardown must not raise
            pass
    return rows


def escape_expr_value(value: str) -> str:
    """Escape a value for interpolation into a Milvus expression string literal.

    The backslash is escaped first: doing the quote first would then escape the
    backslash that step just introduced. Escaping only the quote - the previous
    behaviour - left a trailing backslash to consume the closing quote, which
    made the whole expression unparseable and the query fail on input as
    ordinary as a Windows path.

    Args:
        value: Raw value destined for a ``"..."`` literal in a filter expression.

    Returns:
        The value with backslashes and double quotes escaped.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def ids_as_filter(
    method_name: str, kwargs: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Turn the ``ids`` of a client call into a filter with escaped values.

    pymilvus builds ``id in ['...']`` from ``ids`` without escaping them, so a
    quote in an id ends the list and the rest is read as further conditions.
    ``get`` takes no filter and becomes the ``query`` it is built on. An empty
    list stays as it is: pymilvus answers it without asking the server.
    """
    ids = kwargs.get("ids")
    if not ids:
        return method_name, kwargs
    if kwargs.get("filter"):
        raise ValueError("Pass ids or a filter, not both: one would be dropped")
    call = {key: value for key, value in kwargs.items() if key != "ids"}
    literals = ", ".join(f'"{escape_expr_value(value)}"' for value in ids)
    call["filter"] = f"id in [{literals}]"
    return ("query" if method_name == "get" else method_name), call


def load_existing_collection(client: Any, collection_name: str) -> None:
    """Load a collection that was already there, so that it can be read.

    ``create_collection`` loads a new one. After a reopen Milvus Lite refuses
    every read until this is called; on a server that has it loaded it changes
    nothing. A failure is logged and not raised: writes still work without it.
    """
    try:
        client.load_collection(collection_name=collection_name)
    except Exception as exc:  # noqa: BLE001 - reads report the same problem
        logger.warning(
            "Could not load Milvus collection '%s': %s",
            collection_name, _sanitize_log_value(exc),
        )
