"""Memory.to_dict(): a key in metadata never replaces the memory's own fields (#2211).

The dict spread metadata after the fixed fields, so a metadata key named
content_hash, type or one of the timestamp names won. On a real store that
handed the contradiction detector hashes no row has.
"""

import pytest

from mcp_memory_service.models.memory import Memory

CREATED = 1_700_000_000.0
CREATED_ISO = "2023-11-14T22:13:20Z"


def _memory(metadata: dict) -> Memory:
    return Memory(
        content="the cache TTL is five minutes",
        content_hash="row-hash",
        tags=["cache", "ttl"],
        memory_type="note",
        metadata=metadata,
        created_at=CREATED,
        created_at_iso=CREATED_ISO,
        updated_at=CREATED,
        updated_at_iso=CREATED_ISO,
    )


OWN_FIELDS = {
    "content": "the cache TTL is five minutes",
    "content_hash": "row-hash",
    "tags_str": "cache,ttl",
    "type": "note",
    "timestamp": CREATED,
    "timestamp_float": CREATED,
    "timestamp_str": CREATED_ISO,
    "created_at": CREATED,
    "created_at_iso": CREATED_ISO,
    "updated_at": CREATED,
    "updated_at_iso": CREATED_ISO,
    "tags": ["cache", "ttl"],
}


@pytest.mark.parametrize("key", sorted(OWN_FIELDS))
def test_metadata_key_does_not_replace_the_field(key):
    result = _memory({key: "from-metadata"}).to_dict()

    assert result[key] == OWN_FIELDS[key]


def test_other_metadata_keys_still_reach_the_dict():
    result = _memory({"content_hash": "from-metadata", "quality_score": 0.8}).to_dict()

    assert result["quality_score"] == 0.8
    assert result["content_hash"] == "row-hash"


def test_metadata_itself_is_left_alone():
    memory = _memory({"content_hash": "from-metadata"})

    memory.to_dict()

    assert memory.metadata == {"content_hash": "from-metadata"}


def test_round_trip_keeps_the_row_hash():
    result = Memory.from_dict(_memory({"content_hash": "from-metadata"}).to_dict())

    assert result.content_hash == "row-hash"
    assert "content_hash" not in result.metadata
