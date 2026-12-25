"""Regression tests for case-insensitive tag filters on CloudflareStorage (#2397).

Runs the real D1 SQL emitted by CloudflareStorage against an in-memory SQLite
database (_FakeD1), where tags.name is TEXT UNIQUE NOT NULL without COLLATE NOCASE.
"""

from mcp_memory_service.models.memory import Memory
from mcp_memory_service.utils.hashing import generate_content_hash
from tests.storage import _cloudflare_fakes

cloudflare_storage = _cloudflare_fakes.cloudflare_storage
d1 = _cloudflare_fakes.d1


async def _seed(storage, content: str, tags: list[str]) -> Memory:
    memory = Memory(
        content=content,
        content_hash=generate_content_hash(content),
        tags=tags,
    )
    ok, message = await storage.store(memory)
    assert ok, message
    return memory


async def test_load_rows_by_vector_id_matches_tags_case_insensitively(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    atlas = await _seed(cloudflare_storage, "atlas doc", ["ProjectAtlas"])
    lower = await _seed(cloudflare_storage, "lower doc", ["projectbeta"])
    other = await _seed(cloudflare_storage, "other doc", ["Unrelated"])

    rows = await cloudflare_storage._load_rows_by_vector_id(
        [atlas.content_hash, lower.content_hash, other.content_hash],
        tags=["projectatlas", "PROJECTBETA"],
    )

    assert rows[atlas.content_hash]["tag_match"] == 1
    assert rows[lower.content_hash]["tag_match"] == 1
    assert rows[other.content_hash]["tag_match"] == 0


async def test_get_and_count_all_memories_match_tags_case_insensitively(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    atlas = await _seed(cloudflare_storage, "atlas note", ["ProjectAtlas", "Backend"])
    other = await _seed(cloudflare_storage, "other note", ["Frontend"])

    any_memories = await cloudflare_storage.get_all_memories(
        tags=["projectatlas"], tag_match="any"
    )
    assert [m.content_hash for m in any_memories] == [atlas.content_hash]
    assert (
        await cloudflare_storage.count_all_memories(tags=["projectatlas"], tag_match="any")
        == 1
    )

    all_memories = await cloudflare_storage.get_all_memories(
        tags=["projectatlas", "BACKEND"], tag_match="all"
    )
    assert [m.content_hash for m in all_memories] == [atlas.content_hash]
    assert (
        await cloudflare_storage.count_all_memories(
            tags=["projectatlas", "BACKEND"], tag_match="all"
        )
        == 1
    )

    # Unmatched tag still excludes both memories.
    assert await cloudflare_storage.get_all_memories(tags=["missing"], tag_match="any") == []
    assert await cloudflare_storage.count_all_memories(tags=["missing"], tag_match="any") == 0
    assert other.content_hash not in {m.content_hash for m in any_memories}


async def test_get_and_count_all_memories_all_match_deduplicates_case_variants(
    cloudflare_storage, d1
):
    await cloudflare_storage._initialize_d1_schema()
    # A memory carrying both "Ops" and "ops" only satisfies one distinct lowercased tag,
    # so it must not satisfy a two-tag "all" query for ["ops", "backend"].
    only_ops = await _seed(cloudflare_storage, "ops only", ["Ops", "ops"])
    both = await _seed(cloudflare_storage, "ops and backend", ["Ops", "Backend"])

    memories = await cloudflare_storage.get_all_memories(
        tags=["ops", "backend"], tag_match="all"
    )
    assert [m.content_hash for m in memories] == [both.content_hash]
    assert (
        await cloudflare_storage.count_all_memories(
            tags=["ops", "backend"], tag_match="all"
        )
        == 1
    )
    assert only_ops.content_hash not in {m.content_hash for m in memories}


async def test_search_by_tags_matches_case_insensitively_and_deduplicates_and_count(
    cloudflare_storage, d1
):
    await cloudflare_storage._initialize_d1_schema()
    only_ops = await _seed(cloudflare_storage, "ops variants", ["Ops", "ops"])
    atlas = await _seed(cloudflare_storage, "atlas ops", ["ProjectAtlas", "Ops"])

    or_results = await cloudflare_storage.search_by_tags(
        ["projectatlas"], operation="OR"
    )
    assert [m.content_hash for m in or_results] == [atlas.content_hash]

    legacy_or_results = await cloudflare_storage.search_by_tag(["projectatlas"])
    assert [m.content_hash for m in legacy_or_results] == [atlas.content_hash]

    and_results = await cloudflare_storage.search_by_tags(
        ["ops", "projectatlas"], operation="AND"
    )
    assert [m.content_hash for m in and_results] == [atlas.content_hash]
    assert only_ops.content_hash not in {m.content_hash for m in and_results}


async def test_repeated_requested_tags_deduplicate_in_all_and_queries(
    cloudflare_storage, d1
):
    await cloudflare_storage._initialize_d1_schema()
    only_ops = await _seed(cloudflare_storage, "single ops tag", ["Ops"])

    all_memories = await cloudflare_storage.get_all_memories(
        tags=["ops", "OPS"], tag_match="all"
    )
    assert [m.content_hash for m in all_memories] == [only_ops.content_hash]
    assert (
        await cloudflare_storage.count_all_memories(
            tags=["ops", "OPS"], tag_match="all"
        )
        == 1
    )

    and_results = await cloudflare_storage.search_by_tags(
        ["ops", "OPS"], operation="AND"
    )
    assert [m.content_hash for m in and_results] == [only_ops.content_hash]


async def test_non_ascii_tags_still_match_across_read_paths(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    non_ascii = await _seed(cloudflare_storage, "non-ascii tag doc", ["Ärger", "ÄrgerTest"])

    rows = await cloudflare_storage._load_rows_by_vector_id(
        [non_ascii.content_hash],
        tags=["Ärger"],
    )
    assert rows[non_ascii.content_hash]["tag_match"] == 1

    rows_mixed = await cloudflare_storage._load_rows_by_vector_id(
        [non_ascii.content_hash],
        tags=["Ärgertest"],
    )
    assert rows_mixed[non_ascii.content_hash]["tag_match"] == 1

    all_memories = await cloudflare_storage.get_all_memories(
        tags=["Ärger"], tag_match="any"
    )
    assert [m.content_hash for m in all_memories] == [non_ascii.content_hash]
    assert (
        await cloudflare_storage.count_all_memories(tags=["Ärger"], tag_match="any")
        == 1
    )

    search_results = await cloudflare_storage.search_by_tags(
        ["Ärger", "Ärgertest"], operation="AND"
    )
    assert [m.content_hash for m in search_results] == [non_ascii.content_hash]


async def test_delete_by_tag_removes_every_memory_the_count_reports(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    await _seed(cloudflare_storage, "upper ops memory", ["Ops"])
    await _seed(cloudflare_storage, "lower ops memory", ["ops"])
    other = await _seed(cloudflare_storage, "other memory", ["OpsTeam"])

    # The dashboard's bulk delete asks the user to confirm this count.
    assert await cloudflare_storage.count_memories_by_tag(["ops"]) == 2
    deleted_count, _ = await cloudflare_storage.delete_by_tag("ops")
    assert deleted_count == 2

    remaining = await cloudflare_storage.get_all_memories()
    assert [m.content_hash for m in remaining] == [other.content_hash]


async def test_search_by_tags_excludes_soft_deleted_memories(cloudflare_storage, d1):
    await cloudflare_storage._initialize_d1_schema()
    live = await _seed(cloudflare_storage, "live memory", ["ProjectAtlas"])
    deleted = await _seed(cloudflare_storage, "secret memory", ["ProjectAtlas"])

    ok, _ = await cloudflare_storage.delete(deleted.content_hash)
    assert ok

    or_results = await cloudflare_storage.search_by_tags(
        ["projectatlas"], operation="OR"
    )
    assert [m.content_hash for m in or_results] == [live.content_hash]

    legacy_results = await cloudflare_storage.search_by_tag(["projectatlas"])
    assert [m.content_hash for m in legacy_results] == [live.content_hash]
