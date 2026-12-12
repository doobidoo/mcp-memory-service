"""The labeling queue with a cap on how often one note may sit on a pair.

On doobidoo's store (#1460) ten of the top 20 of a re-exported queue were
one recent open-items note against ten older lists, none of them tagged, so
``--exclude-tag`` could not reach them. No model and no store here: the
neighbour search answers from a table and the head is a stub on _head_probs.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] / "scripts" / "nli"
          / "export_band_pairs.py")

_spec = importlib.util.spec_from_file_location("export_band_pairs", SCRIPT)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)

DAY = 86400.0
T0 = 1735689600.0


def _text(name):
    return f"note {name}"


# h is the note that pairs with half the window; a is the newer side of one
# of its pairs and the older side of the rest
AGES = {"z": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "h": 9}
# (older, newer, what the stub head gives the pair), most likely first
PAIRS = [
    ("z", "a", 0.99), ("a", "h", 0.95), ("b", "h", 0.90), ("c", "h", 0.85),
    ("d", "h", 0.80), ("a", "b", 0.75), ("a", "e", 0.70), ("e", "f", 0.65),
    ("c", "d", 0.60),
]
ID2LABEL = {0: "changes", 1: "ends", 2: "repeats", 3: "unrelated"}


def _note(name):
    return SimpleNamespace(content_hash=f"h_{name}", content=_text(name),
                           memory_type="note", created_at=T0 + AGES[name] * DAY,
                           metadata={}, tags=[])


def _hit(name, similarity):
    """A search_memories() result entry: Memory.to_dict() + similarity_score."""
    return {"content_hash": f"h_{name}", "similarity_score": similarity,
            "type": "note", "created_at": T0 + AGES[name] * DAY}


NOTES = [_note(name) for name in AGES]
NEIGHBOURS = {_text(name): [_hit(name, 1.0)] for name in AGES}
for older, newer, _ in PAIRS:
    NEIGHBOURS[_text(older)].append(_hit(newer, 0.80))
    NEIGHBOURS[_text(newer)].append(_hit(older, 0.80))
SURE = {frozenset((_text(older), _text(newer))): p for older, newer, p in PAIRS}

UNCAPPED = [("note z", "note a"), ("note a", "note h"), ("note b", "note h"),
            ("note c", "note h"), ("note d", "note h"), ("note a", "note b"),
            ("note a", "note e"), ("note e", "note f"), ("note c", "note d")]


def _stub_probs(head_dir, rows, flag):
    probs = []
    for row in rows:
        p = SURE[frozenset((row["older"], row["newer"]))]
        probs.append([p, 0.0, 0.0, round(1 - p, 4)])
    return probs, ID2LABEL, 1.0


class _Store:
    """Answers the neighbour search from the table; nothing else is asked of it."""

    async def get_all_memories(self):
        return list(NOTES)

    async def search_memories(self, query, limit):
        return {"memories": [dict(hit) for hit in NEIGHBOURS[query]]}

    async def close(self):
        pass


@pytest.fixture
def window(monkeypatch):
    """The first real-store run's update window on the real detector module."""
    from mcp_memory_service.consolidation import contradictions

    monkeypatch.setattr(contradictions, "SIMILARITY_MIN", 0.75)
    monkeypatch.setattr(contradictions, "SIMILARITY_MAX", 0.95)
    return contradictions


def _export(window, monkeypatch, capsys, tmp_path, *extra, queue=True):
    """export through main(), in the update window; (rows, what it printed)."""
    store = _Store()

    async def open_storage(db_path):
        return store

    monkeypatch.setenv("MCP_CONTRADICTION_DETECTION_ENABLED", "false")
    monkeypatch.setattr(harness, "_open_storage", open_storage)
    monkeypatch.setattr(harness, "_head_probs", _stub_probs)
    out = tmp_path / "pairs.jsonl"
    argv = ["export_band_pairs.py", "export", "--db", "unused.db",
            "--out", str(out),
            "--sim-min", "0.75", "--sim-max", "0.95", *extra]
    if queue:
        argv += ["--queue", "fourway_head"]
    monkeypatch.setattr(sys, "argv", argv)
    harness.main()
    with open(out, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return rows, capsys.readouterr().out


def _sides(rows):
    return [(row["older"], row["newer"]) for row in rows]


def test_pairs_past_the_cap_follow_every_kept_pair(
        window, tmp_path, monkeypatch, capsys):
    plain, _ = _export(window, monkeypatch, capsys, tmp_path)
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            "--queue-cap", "2")
    assert _sides(plain) == UNCAPPED
    # z, a and h sit on two kept pairs each; c-h and d-h wait for h, a-b
    # and a-e for a, a on the newer side of z-a and the older of a-h
    assert [(row["queue_rank"], *sides) for row, sides in zip(rows, _sides(rows))] == [
        (1, "note z", "note a"), (2, "note a", "note h"), (3, "note b", "note h"),
        (4, "note e", "note f"), (5, "note c", "note d"),
        (6, "note c", "note h"), (7, "note d", "note h"),
        (8, "note a", "note b"), (9, "note a", "note e")]
    # the queue is an order, not a filter
    assert sorted(_sides(rows)) == sorted(UNCAPPED)
    lines = printed.splitlines()
    assert lines[0] == "exported 9 pairs to " + str(tmp_path / "pairs.jsonl")
    assert lines[3] == "  p>=0.9: 3  p>=0.75: 6  p>=0.5: 9"
    assert lines[4] == ("  4 pairs held back past the cap of 2 per note; "
                        "the kept queue ends at rank 5")
    # counts only: no note text reaches the terminal
    assert "note h" not in printed


def test_a_cap_of_one_leaves_one_pair_per_note_in_front(
        window, tmp_path, monkeypatch, capsys):
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            "--queue-cap", "1")
    assert _sides(rows) == [
        ("note z", "note a"), ("note b", "note h"), ("note e", "note f"),
        ("note c", "note d"),
        ("note a", "note h"), ("note c", "note h"), ("note d", "note h"),
        ("note a", "note b"), ("note a", "note e")]
    assert ("  5 pairs held back past the cap of 1 per note; "
            "the kept queue ends at rank 4") in printed


def test_a_cap_no_note_reaches_leaves_the_queue_and_its_output_alone(
        window, tmp_path, monkeypatch, capsys):
    # h and a sit on four pairs each
    plain, plain_printed = _export(window, monkeypatch, capsys, tmp_path)
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            "--queue-cap", "6")
    assert _sides(rows) == UNCAPPED
    assert printed == plain_printed
    assert "held back" not in printed


def test_a_held_back_pair_leaves_the_other_notes_allowance_alone():
    # a hub's pairs are held back before the hub's last note comes up with
    # a note of its own; that pair must still be kept
    ranked = [{"older": "hub", "newer": f"n{i}", "queue_rank": i}
              for i in range(1, 5)]
    ranked.append({"older": "n4", "newer": "x", "queue_rank": 5})
    rows, probs, held = harness._cap_queue(ranked, [0.9, 0.8, 0.7, 0.6, 0.5], 1)

    assert _sides(rows) == [("hub", "n1"), ("n4", "x"), ("hub", "n2"),
                            ("hub", "n3"), ("hub", "n4")]
    assert [row["queue_rank"] for row in rows] == [1, 2, 3, 4, 5]
    assert probs == [0.9, 0.5, 0.8, 0.7, 0.6]
    assert held == 3


@pytest.mark.parametrize("extra, message", [
    (("--queue-cap", "3"), "--queue-cap needs --queue"),
    (("--queue", "fourway_head", "--queue-cap", "0"),
     "--queue-cap must be 1 or more"),
])
def test_a_cap_that_cannot_apply_is_refused(tmp_path, extra, message):
    # refused before the store is opened, so nothing stands in for it
    out = tmp_path / "pairs.jsonl"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "export", "--db", "unused.db",
         "--out", str(out), *extra],
        capture_output=True, text=True, cwd=str(SCRIPT.parents[2]))
    assert proc.returncode != 0
    assert message in proc.stderr
    assert not out.exists()
