"""A line the parser does not expect costs that line, not the whole harvest."""

import json

import pytest

from mcp_memory_service.harvest.parser import TranscriptParser

CLAUDE = {
    "type": "assistant",
    "message": {"content": [{"type": "text", "text": "We chose SQLite."}]},
}
KIRO = {
    "kind": "AssistantMessage",
    "data": {"content": [{"kind": "text", "data": "We chose SQLite."}]},
}
OPENCLAW = {
    "traceSchema": "openclaw-trajectory",
    "type": "prompt.submitted",
    "data": {"prompt": "We chose SQLite."},
}


@pytest.mark.parametrize(
    "good, unexpected",
    [
        (CLAUDE, None),
        (CLAUDE, ["type"]),
        (CLAUDE, "type"),
        (CLAUDE, 7),
        (CLAUDE, {"type": "assistant", "message": None}),
        (CLAUDE, {"type": "assistant", "message": "text"}),
        (CLAUDE, {"type": "user", "message": {"content": None}}),
        (CLAUDE, {"type": "user", "message": {"content": 7}}),
        (
            CLAUDE,
            {"type": "user", "message": {"content": [{"type": "text", "text": None}]}},
        ),
        (KIRO, {"kind": "AssistantMessage", "data": None}),
        (
            KIRO,
            {
                "kind": "AssistantMessage",
                "data": {"content": [{"kind": "text", "data": None}]},
            },
        ),
        (OPENCLAW, {"type": "prompt.submitted", "data": None}),
        (OPENCLAW, {"type": "prompt.submitted", "data": {"prompt": None}}),
        (OPENCLAW, {"type": "model.completed", "data": None}),
    ],
)
def test_other_lines_are_still_parsed(tmp_path, good, unexpected):
    session = tmp_path / "session.jsonl"
    lines = [json.dumps(line) for line in (good, unexpected, good)]
    session.write_text("\n".join(lines))

    messages = TranscriptParser().parse_file(session)

    assert [m.text for m in messages] == ["We chose SQLite."] * 2


def test_leading_null_line_does_not_hide_the_format(tmp_path):
    session = tmp_path / "session.jsonl"
    session.write_text(f"null\n{json.dumps(CLAUDE)}\n")

    assert len(TranscriptParser().parse_file(session)) == 1


def test_line_cut_inside_a_character(tmp_path):
    session = tmp_path / "session.jsonl"
    session.write_bytes(json.dumps(CLAUDE).encode() + b'\n{"type": "user", "x": "\xc3')

    assert len(TranscriptParser().parse_file(session)) == 1


@pytest.mark.parametrize(
    "malformed",
    [b'{"type": "assistant", "mess', b'{"type": "user", "x": "\xc3', b"\xff\xfe"],
)
def test_malformed_line_between_good_ones(tmp_path, malformed):
    session = tmp_path / "session.jsonl"
    good = json.dumps(CLAUDE).encode()
    session.write_bytes(b"\n".join([good, malformed, good]))

    messages = TranscriptParser().parse_file(session)

    assert [m.text for m in messages] == ["We chose SQLite."] * 2
