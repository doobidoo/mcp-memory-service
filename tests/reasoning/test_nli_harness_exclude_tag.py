"""What ``export`` leaves out, said out loud: pairs with a tagged note, and
pairs with a note the memory listing does not hold.

doobidoo's store (#1460) gave 18,718 candidates and 18,669 rows with nothing
excluded, and a third of its saturated queue top was the consolidator's own
association notes against each other. No model and no store here: the
neighbour search answers from a table, the head is a stub on _head_probs,
and ``get_by_hash`` says which side of the store a missing note is on.
"""

import importlib.util
import json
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


def _note(name, age, tags=()):
    return SimpleNamespace(content_hash=f"h_{name}", content=f"note {name}",
                           memory_type="note", created_at=T0 + age * DAY,
                           metadata={}, tags=list(tags))


def _hit(name, similarity, age):
    """A search_memories() result entry: Memory.to_dict() + similarity_score."""
    return {"content_hash": f"h_{name}", "similarity_score": similarity,
            "type": "note", "created_at": T0 + age * DAY}


# note c carries the tags the consolidator gives an association, note d the
# tag a session hook gives its summary
LISTED = [_note("a", 0), _note("b", 1),
          _note("c", 2, ("association", "discovered")),
          _note("d", 3, ("session-summary",))]
NEIGHBOURS = {
    "note a": [_hit("a", 1.0, 0), _hit("b", 0.80, 1), _hit("c", 0.90, 2)],
    "note b": [_hit("b", 1.0, 1), _hit("a", 0.80, 0), _hit("d", 0.88, 3),
               _hit("x", 0.84, 9)],
    "note c": [_hit("c", 1.0, 2), _hit("a", 0.90, 0), _hit("d", 0.76, 3)],
    "note d": [_hit("d", 1.0, 3), _hit("b", 0.88, 1), _hit("c", 0.76, 2)],
}
ID2LABEL = {0: "changes", 1: "ends", 2: "repeats", 3: "unrelated"}


def _stub_probs(head_dir, rows, flag):
    return [[0.30, 0.0, 0.0, 0.70]] * len(rows), ID2LABEL, 1.0


class _Store:
    """Answers the neighbour search from the table.

    With ``gap`` note x is a neighbour of note b — the listing does not hold
    it — and ``finds_x`` says whether a lookup by hash finds it: in the
    default store, anywhere at all.
    """

    def __init__(self, finds_x=(False, True), gap=True):
        self.finds_x = finds_x
        self.gap = gap

    async def get_all_memories(self):
        return list(LISTED)

    async def search_memories(self, query, limit):
        hits = NEIGHBOURS[query]
        if not self.gap:
            hits = [hit for hit in hits if hit["content_hash"] != "h_x"]
        return {"memories": [dict(hit) for hit in hits]}

    async def get_by_hash(self, content_hash, store=None):
        if content_hash != "h_x":
            return None
        found = self.finds_x[0] if store == "default" else self.finds_x[1]
        return _note("x", 9) if found else None

    async def close(self):
        pass


@pytest.fixture
def window(monkeypatch):
    """The first real-store run's update window on the real detector module."""
    from mcp_memory_service.consolidation import contradictions

    monkeypatch.setattr(contradictions, "SIMILARITY_MIN", 0.75)
    monkeypatch.setattr(contradictions, "SIMILARITY_MAX", 0.95)
    return contradictions


def _export(window, monkeypatch, capsys, tmp_path, *extra,
            finds_x=(False, True), gap=True, queue=True):
    """export through main(), in the update window; (rows, what it printed)."""
    store = _Store(finds_x, gap)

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
    return sorted((r["older"], r["newer"]) for r in rows)


# with the gap, the window holds five pairs: (a, b), (a, c), (b, d), (c, d)
# and (b, x)
def test_a_tagged_note_takes_its_pairs_out_on_either_side(
        window, tmp_path, monkeypatch, capsys):
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            "--exclude-tag", "association")
    # (a, c) and (c, d) had note c; (b, x) belongs to the missing note
    assert _sides(rows) == [("note a", "note b"), ("note b", "note d")]
    lines = printed.splitlines()
    assert lines[0].startswith("exported 2 pairs to")
    assert lines[1] == ("detector summary: candidates=5 protected_skipped=0 "
                        "search_errors=0")
    assert lines[2:4] == [
        "  1 pair left out with a note the listing does not hold "
        "(1 note: in another store 1)",
        "  2 pairs left out with a tagged note (association)",
    ]


def test_the_plain_export_takes_tagged_pairs_out_too(
        window, tmp_path, monkeypatch, capsys):
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            gap=False, queue=False,
                            *("--exclude-tag", "association"))
    # the detector's scan pairs (a, b), (b, d) and (c, d)
    assert _sides(rows) == [("note a", "note b"), ("note b", "note d")]
    assert ("detector summary: candidates=3 protected_skipped=0 "
            "search_errors=0") in printed
    assert "  1 pair left out with a tagged note (association)" in printed


def test_exclude_tag_repeats_and_matches_any_tag_on_the_note(
        window, tmp_path, monkeypatch, capsys):
    # "discovered" is note c's other tag; "session-summary" is note d's
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            "--exclude-tag", "discovered",
                            "--exclude-tag", "session-summary")
    assert _sides(rows) == [("note a", "note b")]
    assert ("  3 pairs left out with a tagged note "
            "(discovered, session-summary)") in printed


def test_a_tag_no_note_carries_takes_nothing_out_and_says_so(
        window, tmp_path, monkeypatch, capsys):
    rows, printed = _export(window, monkeypatch, capsys, tmp_path,
                            "--exclude-tag", "nope")
    assert len(rows) == 4
    assert "  0 pairs left out with a tagged note (nope)" in printed


@pytest.mark.parametrize("finds_x, reason", [
    ((False, True), "in another store"),
    ((True, True), "the listing could not read"),
    ((False, False), "not found by hash"),
])
def test_a_note_the_listing_does_not_hold_is_counted_with_its_reason(
        window, tmp_path, monkeypatch, capsys, finds_x, reason):
    rows, printed = _export(window, monkeypatch, capsys, tmp_path, finds_x=finds_x)
    # x's pair is gone from the file, and the gap between 5 candidates and 4
    # rows is accounted for instead of left to arithmetic
    assert _sides(rows) == [("note a", "note b"), ("note a", "note c"),
                            ("note b", "note d"), ("note c", "note d")]
    assert (f"  1 pair left out with a note the listing does not hold "
            f"(1 note: {reason} 1)") in printed
    # counts only: the missing note's text stays out of the terminal
    assert "note x" not in printed


def test_each_missing_note_is_asked_apart_from_the_pairs_it_took(
        window, tmp_path, monkeypatch, capsys):
    # both at note d's side now: x, which another store holds, and y, which
    # no lookup by hash finds
    monkeypatch.setitem(NEIGHBOURS, "note d", NEIGHBOURS["note d"] + [
        _hit("x", 0.80, 9), _hit("y", 0.80, 9)])
    rows, printed = _export(window, monkeypatch, capsys, tmp_path)
    assert len(rows) == 4
    assert ("  3 pairs left out with a note the listing does not hold "
            "(2 notes: in another store 1, not found by hash 1)") in printed


def test_without_a_gap_or_a_filter_the_plain_export_says_nothing_extra(
        window, tmp_path, monkeypatch, capsys):
    rows, printed = _export(window, monkeypatch, capsys, tmp_path, gap=False,
                            queue=False)
    assert len(rows) == 3
    assert len(printed.splitlines()) == 3
    assert "left out" not in printed
