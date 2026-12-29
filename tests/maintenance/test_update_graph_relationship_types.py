"""Relationship updates read SQLite tags as data."""

import pytest

from scripts.maintenance.update_graph_relationship_types import RelationshipBatchUpdater


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("math, 1 + 2, , science", ["math", "1 + 2", "science"]),
        ("1 + 2", ["1 + 2"]),
        ('["math", "science"]', ["math", "science"]),
        ('["math", null, 3]', ["math"]),
        ("[", ["untagged"]),
        (None, ["untagged"]),
    ],
)
def test_batch_updater_reads_tag_strings(stored, expected):
    updater = RelationshipBatchUpdater(":memory:")
    conn = updater.connect()
    try:
        conn.execute(
            "CREATE TABLE memories (content_hash, content, memory_type, tags, "
            "created_at, updated_at, deleted_at)"
        )
        conn.execute(
            "INSERT INTO memories VALUES ('a', 'example', 'note', ?, 1, 1, NULL)",
            (stored,),
        )
        assert updater.get_memories(["a"])["a"].tags == expected
    finally:
        conn.close()


def test_update_failure_logs_one_line(caplog):
    updater = RelationshipBatchUpdater(":memory:")
    try:
        assert not updater.update_relationship_type("a\nb", "c\rd", "related")
        message = caplog.records[-1].getMessage()
        assert len(message.splitlines()) == 1
        assert "Failed to update relationship" in message
    finally:
        updater.close()
