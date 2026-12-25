"""Claude Code user entries: both content shapes, typed prompts vs harness text (#2393)."""
import json

import pytest

from mcp_memory_service.harvest.harvester import SessionHarvester
from mcp_memory_service.harvest.parser import TranscriptParser
from mcp_memory_service.services.memory_service import MemoryService
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

PROMPT = "Convention: always use tabs in Makefiles"
REMINDER = "<system-reminder>context</system-reminder>"


def as_string(text):
    return text


def as_blocks(text):
    return [{"type": "text", "text": text}]


both_shapes = pytest.mark.parametrize("shape", [as_string, as_blocks])


def _write_session(directory, content, role="user", **envelope):
    entry = {"type": role, "message": {"role": role, "content": content},
             "timestamp": "2026-03-25T10:00:00Z", "uuid": "u1", **envelope}
    path = directory / "session.jsonl"
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    return path


def _parse(directory, content, **envelope):
    path = _write_session(directory, content, **envelope)
    return [m.text for m in TranscriptParser().parse_file(path)]


@both_shapes
@pytest.mark.parametrize("role", ["user", "assistant"])
def test_both_shapes_give_the_same_message(tmp_path, shape, role):
    path = _write_session(tmp_path, shape(f"  {PROMPT}\n"), role=role)
    [message] = TranscriptParser().parse_file(path)
    assert (message.role, message.text) == (role, PROMPT)
    assert (message.timestamp, message.uuid) == ("2026-03-25T10:00:00Z", "u1")


@pytest.mark.parametrize("content", ["", "  \n", REMINDER, "<command-name>/release</command-name>"])
def test_string_without_a_prompt_is_not_harvested(tmp_path, content):
    assert _parse(tmp_path, content) == []


@both_shapes
@pytest.mark.parametrize("envelope", [
    {"isMeta": True},
    {"isCompactSummary": True},
    {"origin": {"kind": "task-notification"}},
    {"origin": {"kind": "peer"}},
    {"turnOrigin": "task_notification"},
    {"turnOrigin": "scheduled", "origin": {"kind": "human"}},
    # Inside a turn the user started, an injected entry is still not theirs.
    {"turnOrigin": "human", "isCompactSummary": True},
    {"turnOrigin": "human", "origin": {"kind": "task-notification"}},
])
def test_flagged_entries_are_not_harvested(tmp_path, shape, envelope):
    assert _parse(tmp_path, shape(PROMPT), **envelope) == []


@both_shapes
@pytest.mark.parametrize("prefix", [
    "<task-notification>", "<local-command-caveat>", "<local-command-stdout>",
    "<local-command-stderr>", "<bash-stdout>", "<bash-stderr>", "<side-sessions-event>",
    "Another Claude session sent: ", "[SYSTEM NOTIFICATION - NOT USER INPUT] ",
])
def test_legacy_prefixes_are_not_harvested(tmp_path, shape, prefix):
    assert _parse(tmp_path, shape(f"\n{prefix}{PROMPT}")) == []


def test_reminder_block_does_not_hide_a_notification(tmp_path):
    content = as_blocks(REMINDER) + as_blocks(f"<task-notification>{PROMPT}</task-notification>")
    assert _parse(tmp_path, content) == []


@both_shapes
@pytest.mark.parametrize("envelope", [
    {},
    {"isMeta": False, "isCompactSummary": False},
    {"origin": {"kind": "human"}, "turnOrigin": "human"},
    {"turnOrigin": "sdk"},
    {"origin": None, "turnOrigin": None},
])
def test_typed_prompts_are_harvested(tmp_path, shape, envelope):
    assert _parse(tmp_path, shape(PROMPT), **envelope) == [PROMPT]


@both_shapes
def test_fork_boilerplate_is_cut_and_the_task_kept(tmp_path, shape):
    preamble = "<fork-boilerplate>\nConvention: never spawn forks\n</fork-boilerplate>"
    assert _parse(tmp_path, shape(f"{preamble}\n{PROMPT}")) == [PROMPT]
    assert _parse(tmp_path, shape(preamble)) == []


@both_shapes
def test_prefix_is_not_applied_to_a_known_human_origin(tmp_path, shape):
    text = f"Another Claude session told me: {PROMPT}"
    assert _parse(tmp_path, shape(text), origin={"kind": "human"}) == [text]


def test_marker_inside_a_prompt_does_not_drop_it(tmp_path):
    text = f"{PROMPT}, and what does <task-notification> mean?"
    assert _parse(tmp_path, text) == [text]


async def _coverage(tmp_path, temp_db_path, content, **envelope):
    _write_session(tmp_path, content, **envelope)
    storage = SqliteVecMemoryStorage(f"{temp_db_path}/coverage.db")
    await storage.initialize()
    try:
        harvester = SessionHarvester(project_dir=tmp_path, memory_service=MemoryService(storage))
        return await harvester.verify_session_coverage("session", use_llm=False)
    finally:
        await storage.close()


@pytest.mark.asyncio
@both_shapes
async def test_unsaved_typed_prompt_is_not_safe_to_delete(tmp_path, temp_db_path, shape):
    report = await _coverage(tmp_path, temp_db_path, shape(PROMPT))
    assert report["total_insights"] == 1
    assert PROMPT in report["missing_insights"][0]
    assert report["safe_to_delete"] is False


@pytest.mark.asyncio
@both_shapes
@pytest.mark.parametrize("text, envelope", [
    (f"<task-notification>{PROMPT}</task-notification>", {}),
    (PROMPT, {"isCompactSummary": True}),
])
async def test_harness_text_is_no_insight(tmp_path, temp_db_path, shape, text, envelope):
    report = await _coverage(tmp_path, temp_db_path, shape(text), **envelope)
    assert report["total_insights"] == 0
    assert report["safe_to_delete"] is True
