"""Store-confined reads for the ``memory://`` resources (#1880).

A resource URI may end in ``?store=<name>``. The caller has checked that the
credential grants that store; everything here reads only from it.
"""

import json
import re
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote

_STORE_SELECTOR = re.compile(r"\?store=([^&?#/]+)$")


def split_store_selector(uri: str) -> Tuple[str, Optional[str]]:
    """Split ``memory://tags?store=x`` into the plain URI and the store.

    ``all`` means unscoped, as in the tools, and comes back as None. Any other
    question mark stays part of the URI, because search queries contain them.
    """
    match = _STORE_SELECTOR.search(uri)
    if match is None:
        return uri, None
    store = unquote(match.group(1))
    return uri[:match.start()], None if store == "all" else store


async def _store_payload(storage: Any, uri: str, store: str) -> Dict[str, Any]:
    if uri == "memory://stats":
        return {"total_memories": await storage.count_all_memories(store=store)}

    if uri == "memory://tags":
        counts = await storage.get_all_tags_with_counts(store=store)
        tags = sorted(entry["tag"] for entry in counts)
        return {"tags": tags, "count": len(tags)}

    argument = unquote(uri.split("/", 3)[-1])
    if uri.startswith("memory://recent/"):
        memories = await storage.get_all_memories(limit=int(argument), store=store)
        return {"memories": [m.to_dict() for m in memories], "count": len(memories)}

    if uri.startswith("memory://tag/"):
        memories = await storage.get_all_memories(tags=[argument], store=store)
        return {
            "tag": argument,
            "memories": [m.to_dict() for m in memories],
            "count": len(memories),
        }

    if uri.startswith("memory://search/"):
        results = await storage.retrieve(argument, n_results=10, store=store)
        return {
            "query": argument,
            "results": [r.to_dict() for r in results],
            "count": len(results),
        }

    raise ValueError(f"Resource does not support a store: {uri}")


async def read_store_resource(storage: Any, uri: str, store: str) -> str:
    """Answer one resource from ``store`` only, or raise ValueError."""
    payload = {"store": store, **await _store_payload(storage, uri, store)}
    return json.dumps(payload, indent=2, default=str)
