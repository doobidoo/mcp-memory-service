"""Pins what the Kiro parser harvests, so its rules can move into YAML (#1481).

``golden/kiro.json`` was recorded from the parser with the rules still in code.
It holds the messages, the extracted candidates and ``coverage_report()`` for each
Kiro format. A deliberate behaviour change updates the file in the same PR.
"""

import json
import os
import sqlite3
from dataclasses import asdict
from pathlib import Path

import pytest

from mcp_memory_service.harvest.agents import load_agent_profile
from mcp_memory_service.harvest.extractor import PatternExtractor
from mcp_memory_service.harvest.parser import TranscriptParser

GOLDEN = Path(__file__).parent / "golden" / "kiro.json"

DECISION = "We decided to use SQLite over FAISS because it supports WAL mode."
CAUSE = "The root cause was a connection pool that nobody closed after the test."
RULE = "Convention: always use journal_mode=WAL for concurrent SQLite access."
INJECTED = f"<system-reminder>{DECISION}</system-reminder>"
LONG = f"{CAUSE} " + "x" * 10_001


def _text(data):
    return {"kind": "text", "data": data}


def _legacy(kind, content):
    return {"kind": kind, "timestamp": "t", "uuid": "u", "data": {"content": content}}


def _payload(payload_type, content):
    payload = {"type": payload_type, "content": content}
    return {"id": "i", "timestamp": "t", "payload": payload}


LEGACY = [
    _legacy("Prompt", [_text(DECISION)]),
    _legacy("Response", [_text(CAUSE), {"kind": "toolUse", "data": {}}]),
    _legacy("AssistantMessage", RULE),
    _legacy("AssistantMessage", [_text(INJECTED), _text(LONG), _text(" "), "bare"]),
    _legacy("Prompt", INJECTED),
    _legacy("Prompt", None),
    _legacy("ToolResults", [{"kind": "toolResult", "data": {"content": CAUSE}}]),
    _legacy("ToolResult", [_text(CAUSE)]),
    _legacy("Compaction", [_text(CAUSE)]),
]
PAYLOAD = [
    _payload("user", DECISION),
    _payload("assistant", RULE),
    _payload("assistant", LONG),
    _payload("assistant", INJECTED),
    _payload("user", [DECISION]),
    _payload("tool_result", LONG),
    _payload("tool_result", INJECTED),
    _payload("tool_result", None),
    _payload("tool_call", CAUSE),
    _payload(["user"], DECISION),
    {"id": "i", "payload": None},
]
HISTORY = [
    {
        "user": {"content": {"Prompt": {"prompt": DECISION}}},
        "assistant": {"Response": {"content": CAUSE}},
    },
    {
        "user": {"content": {"ToolUseResults": {}}},
        "assistant": {"ToolUse": {"content": RULE}},
    },
    {
        "user": {"content": {"Prompt": {"prompt": INJECTED}}},
        "assistant": {"ToolUse": {"content": RULE}, "Response": {"content": CAUSE}},
    },
    {"assistant": {"Refusal": {"content": CAUSE}}},
]


def _parse_lines(lines):
    def parse(parser, tmp_path):
        session = tmp_path / "session.jsonl"
        body = "".join(json.dumps(line) + "\n" for line in lines)
        session.write_text(body, encoding="utf-8")
        return parser.parse_file(session)

    return parse


def _parse_history(parser, tmp_path):
    database = tmp_path / "data.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE conversations_v2 (value TEXT)")
    row = (json.dumps({"history": HISTORY}),)
    connection.execute("INSERT INTO conversations_v2 VALUES (?)", row)
    connection.commit()
    connection.close()
    return parser.parse_sqlite(database)


SOURCES = {
    "legacy": _parse_lines(LEGACY),
    "payload": _parse_lines(PAYLOAD),
    "sqlite": _parse_history,
}


def _harvest(source, tmp_path):
    parser = TranscriptParser()
    messages = SOURCES[source](parser, tmp_path)
    extractor = PatternExtractor(locale="en")
    candidates = [
        asdict(candidate)
        for message in messages
        for candidate in extractor.extract(message)
    ]
    return {
        "messages": [asdict(message) for message in messages],
        "candidates": candidates,
        "coverage": parser.coverage_report(),
    }


def test_the_parser_takes_its_kiro_rules_from_the_profile():
    profile = load_agent_profile("kiro")
    assert TranscriptParser.KIRO_KIND_MAP == profile["legacy_kind_roles"]
    assert TranscriptParser.PAYLOAD_ROLE_MAP == profile["payload_type_roles"]


@pytest.mark.parametrize("agent", ["../patterns/en", "/etc/hosts", ""])
def test_a_profile_is_named_not_addressed(agent):
    with pytest.raises(ValueError):
        load_agent_profile(agent)


@pytest.mark.parametrize("source", sorted(SOURCES))
def test_kiro_harvest_matches_the_recording(source, tmp_path):
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))[source]
    assert recorded["candidates"], "the recording has to exercise the extractor"
    assert _harvest(source, tmp_path) == recorded


def test_kiro_sessions_are_found_in_every_layout(tmp_path):
    layouts = [
        "flat.jsonl",
        "cli/mirror.jsonl",
        "hash/uuid/messages.jsonl",
        "other/stray.jsonl",
        "hash/uuid/notes.jsonl",
    ]
    for age, name in enumerate(layouts):
        session = tmp_path / name
        session.parent.mkdir(parents=True, exist_ok=True)
        session.write_text("{}", encoding="utf-8")
        os.utime(session, (1000 - age, 1000 - age))

    found = TranscriptParser().find_sessions(tmp_path, count=10)
    assert [str(p.relative_to(tmp_path)) for p in found] == layouts[:3]
