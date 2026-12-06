"""The labeling queue in the #1460 harness: the update window as a pool,
ranked by a head, with the pairs already labeled left out, and the yield
read back off the labeled queue.

No model and no store: the neighbour search is answered from a table and
the head by a stub on _head_probs. Each test pins a property the next
real-store round depends on — the pool holds every pair the window has, a
memorized pair cannot top its own queue, the file is written in queue
order, and the yield reads the queue the labeler worked through.
"""

import asyncio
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


def _note(name, age):
    return SimpleNamespace(content_hash=f"h_{name}", content=f"note {name}",
                           memory_type="note", created_at=T0 + age * DAY,
                           metadata={}, tags=[])


def _hit(name, similarity, age):
    """A search_memories() result entry: Memory.to_dict() + similarity_score."""
    return {"content_hash": f"h_{name}", "similarity_score": similarity,
            "type": "note", "created_at": T0 + age * DAY}


# Four notes, A oldest. The window 0.75-0.95 holds four pairs; note B and
# note C are 0.70 apart, under it.
NOTES = [_note("a", 0), _note("b", 1), _note("c", 2), _note("d", 3)]
NEIGHBOURS = {
    "note a": [_hit("a", 1.0, 0), _hit("b", 0.80, 1), _hit("c", 0.90, 2)],
    "note b": [_hit("b", 1.0, 1), _hit("a", 0.80, 0), _hit("c", 0.70, 2),
               _hit("d", 0.88, 3)],
    "note c": [_hit("c", 1.0, 2), _hit("a", 0.90, 0), _hit("b", 0.70, 1),
               _hit("d", 0.76, 3)],
    "note d": [_hit("d", 1.0, 3), _hit("b", 0.88, 1), _hit("c", 0.76, 2)],
}

ID2LABEL = {0: "changes", 1: "ends", 2: "repeats", 3: "unrelated"}
# the stub head is sure about two pairs and doubts the third
SURE = {("note b", "note d"), ("note c", "note d")}


class _Store:
    """Answers the neighbour search from the table; nothing else is asked of it."""

    async def get_all_memories(self):
        return list(NOTES)

    async def search_memories(self, query, limit):
        return {"memories": [dict(hit) for hit in NEIGHBOURS[query]]}

    async def close(self):
        pass


def _state():
    return {"protected_skipped": 0, "search_errors": 0, "last_search_error": ""}


def _stub_probs(head_dir, rows, flag):
    probs = [[0.95, 0.0, 0.0, 0.05] if (r["older"], r["newer"]) in SURE
             else [0.30, 0.0, 0.0, 0.70] for r in rows]
    return probs, ID2LABEL, 1.5


@pytest.fixture
def window(monkeypatch):
    """The first real-store run's update window on the real detector module."""
    from mcp_memory_service.consolidation import contradictions

    monkeypatch.setattr(contradictions, "SIMILARITY_MIN", 0.75)
    monkeypatch.setattr(contradictions, "SIMILARITY_MAX", 0.95)
    return contradictions


def _pairs(pairs):
    return sorted((p["older_hash"], p["newer_hash"], p["similarity"]) for p in pairs)


def test_pool_holds_every_pair_of_the_window_once_older_first(window):
    pool = asyncio.run(harness._window_pairs(_Store(), NOTES, _state()))
    assert _pairs(pool) == [
        ("h_a", "h_b", 0.80), ("h_a", "h_c", 0.90),
        ("h_b", "h_d", 0.88), ("h_c", "h_d", 0.76),
    ]


def test_pool_shows_the_update_the_detector_scan_leaves_out(window):
    """The detector's scan lets each memory lose once, in iteration order:
    note A pairs with B or with C, not both. If A -> C is the update, a
    queue built from that scan cannot put it in front of the labeler."""
    scan = asyncio.run(window._scan(_Store(), NOTES, _state()))
    pool = asyncio.run(harness._window_pairs(_Store(), NOTES, _state()))
    assert ("h_a", "h_c", 0.90) not in _pairs(scan)
    assert ("h_a", "h_c", 0.90) in _pairs(pool)
    assert len(pool) == len(scan) + 1


def test_pairs_a_labeled_file_holds_are_left_out_either_way_round(tmp_path):
    labeled = tmp_path / "labeled.jsonl"
    labeled.write_text("".join(json.dumps(r) + "\n" for r in [
        {"older": "note a", "newer": "note c", "label": "updates"},
        {"older": "note b", "newer": "note a", "label": "neutral"},
    ]), encoding="utf-8")
    lines = [{"older": o, "newer": n, "similarity": s} for o, n, s in [
        ("note a", "note b", 0.80), ("note a", "note c", 0.90),
        ("note b", "note d", 0.88)]]
    kept, left_out = harness._without_labeled(lines, [str(labeled)])
    assert [(l["older"], l["newer"]) for l in kept] == [("note b", "note d")]
    assert left_out == 2


def test_queue_orders_by_likelihood_then_similarity(monkeypatch):
    monkeypatch.setattr(harness, "_head_probs", _stub_probs)
    lines = [{"older": "note a", "newer": "note b", "similarity": 0.80},
             {"older": "note b", "newer": "note d", "similarity": 0.88},
             {"older": "note c", "newer": "note d", "similarity": 0.76}]
    ranked, p, _ = harness._rank_queue(lines, "fourway_head_adapted")
    # both sure pairs come first, the more similar one ahead
    assert [(r["queue_rank"], r["older"]) for r in ranked] == [
        (1, "note b"), (2, "note c"), (3, "note a")]
    assert p == [0.95, 0.95, 0.30]


def test_equal_pairs_keep_scan_order(monkeypatch):
    def even(head_dir, rows, flag):
        return [[0.5, 0.0, 0.0, 0.5]] * len(rows), ID2LABEL, 1.0

    monkeypatch.setattr(harness, "_head_probs", even)
    lines = [{"older": "note a", "newer": n, "similarity": 0.8}
             for n in ("note b", "note c")]
    ranked, p, _ = harness._rank_queue(lines, "head")
    assert [r["queue_rank"] for r in ranked] == [1, 2]
    assert p == [0.5, 0.5]


def _export(monkeypatch, *extra):
    """export through main(), in the update window, store and head stubbed."""
    store = _Store()

    async def open_storage(db_path):
        return store

    monkeypatch.setenv("MCP_CONTRADICTION_DETECTION_ENABLED", "false")
    monkeypatch.setattr(harness, "_open_storage", open_storage)
    monkeypatch.setattr(harness, "_head_probs", _stub_probs)
    monkeypatch.setattr(
        sys, "argv",
        ["export_band_pairs.py", "export", "--db", "unused.db",
         "--sim-min", "0.75", "--sim-max", "0.95", *extra])
    harness.main()


def test_export_queue_is_written_in_queue_order_without_the_labeled(
        window, tmp_path, monkeypatch, capsys):
    out = tmp_path / "queue.jsonl"
    labeled = tmp_path / "labeled.jsonl"
    labeled.write_text(json.dumps(
        {"older": "note a", "newer": "note c", "label": "updates"}) + "\n",
        encoding="utf-8")
    _export(monkeypatch, "--out", str(out), "--queue", "fourway_head_adapted",
            "--exclude", str(labeled))

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    # file order is rank order; the labeled pair is gone; no verdict rides along
    assert [(r["queue_rank"], r["older"], r["newer"]) for r in rows] == [
        (1, "note b", "note d"), (2, "note c", "note d"), (3, "note a", "note b")]
    assert set(rows[0]) == {"older", "newer", "similarity", "label", "queue_rank"}

    printed = capsys.readouterr().out
    assert "exported 3 pairs to" in printed
    assert "candidates=4 protected_skipped=0 search_errors=0" in printed
    assert "queue: every pair in 0.75-0.95, ranked by fourway_head_adapted" in printed
    assert "p>=0.9: 2  p>=0.75: 2  p>=0.5: 2" in printed
    assert "1 already labeled, left out" in printed
    # counts only: no pair text reaches the terminal
    assert "note a" not in printed and "note b" not in printed


def test_export_without_queue_keeps_the_detector_scan_and_its_output(
        window, tmp_path, monkeypatch, capsys):
    out = tmp_path / "pairs.jsonl"
    _export(monkeypatch, "--out", str(out))

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    # the pair the pool has and the scan leaves out must not be here either:
    # rows carry note texts, so the texts are what has to be compared
    assert ("note a", "note c") not in [(r["older"], r["newer"]) for r in rows]
    assert len(rows) == 3
    assert all("queue_rank" not in r for r in rows)
    printed = capsys.readouterr().out
    assert "exported 3 band candidate pairs to" in printed
    assert "band candidate pairs" in printed.splitlines()[0]
    assert len(printed.splitlines()) == 3
    assert "ranked by" not in printed and "already labeled" not in printed


def _yield(tmp_path, rows):
    pairs = tmp_path / "queue.jsonl"
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "yield", "--pairs", str(pairs)],
        capture_output=True, text=True, cwd=str(SCRIPT.parents[2]),
    )


def test_yield_reports_the_updates_found_per_stretch(tmp_path):
    # every fifth row an update; the labeler stopped at 59
    rows = [{"older": f"a{rank}", "newer": f"b{rank}",
             "label": "updates" if rank % 5 == 0 else "neutral",
             "queue_rank": rank} for rank in range(1, 60)]
    rows.append({"older": "a60", "newer": "b60", "label": "", "queue_rank": 60})
    proc = _yield(tmp_path, rows)
    assert proc.returncode == 0, proc.stderr[-400:]
    report = json.loads(proc.stdout)
    assert report["n_pairs"] == 60
    assert report["labeled_with_rank"] == 59
    assert report["updates"] == 11
    assert report["by_rank"] == {
        "1-25": {"labeled": 25, "updates": 5},
        "26-50": {"labeled": 25, "updates": 5},
        "51-100": {"labeled": 9, "updates": 1},
    }


def test_yield_counts_the_heads_own_labels_as_updates(tmp_path):
    rows = [{"older": "a", "newer": "b", "label": "changes", "queue_rank": 1},
            {"older": "a", "newer": "c", "label": "ends", "queue_rank": 2},
            {"older": "a", "newer": "d", "label": "unrelated", "queue_rank": 3},
            {"older": "a", "newer": "e", "label": "contradiction", "queue_rank": 4}]
    report = json.loads(_yield(tmp_path, rows).stdout)
    assert report["updates"] == 2
    assert report["by_rank"] == {"1-25": {"labeled": 4, "updates": 2}}


def test_yield_refuses_a_file_that_is_not_a_queue(tmp_path):
    rows = [{"older": "a", "newer": "b", "label": "updates"}]
    proc = _yield(tmp_path, rows)
    assert proc.returncode != 0
    assert "queue_rank" in proc.stderr


def test_yield_refuses_a_typo_label_instead_of_skipping_it(tmp_path):
    # a silent skip would read as a poorer queue than the labeler labeled
    rows = [{"older": "a", "newer": "b", "label": "update", "queue_rank": 1},
            {"older": "a", "newer": "c", "label": "neutral", "queue_rank": 2}]
    proc = _yield(tmp_path, rows)
    assert proc.returncode != 0
    assert "unknown label values present" in proc.stderr
