"""The note on a labeled row in the #1460 harness.

Three things a label cannot say ride on a row's ``note``: the pair crosses
projects, the newer note declares the older one replaced, the newer note
corrects part of the older one. ``yield`` and ``score`` count each mark on
its own, and a word that is not a mark is refused with its row, as a typo'd
label is. No model and no store: the head is a stub on _head_probs.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] / "scripts" / "nli"
          / "export_band_pairs.py")

_spec = importlib.util.spec_from_file_location("export_band_pairs", SCRIPT)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)


def _write(tmp_path, rows, name="pairs.jsonl"):
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")
    return path


def _run(sub, path, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), sub, "--pairs", str(path), *extra],
        capture_output=True, text=True, cwd=str(SCRIPT.parents[2]),
    )


class TestTheNote:
    def test_the_note_is_words_and_holds_more_than_one_mark(self):
        row = {"label": "contradiction", "note": "partial  declared"}
        marks = harness.row_marks(row, "p.jsonl, line 1")
        assert marks == {"partial", "declared"}
        # no note is no mark, on a labeled row as on an unlabeled one
        assert harness.row_marks({"label": "updates"}, "p.jsonl, line 2") == set()
        bare = {"label": "", "note": ""}
        assert harness.row_marks(bare, "p.jsonl, line 3") == set()

    @pytest.mark.parametrize(
        "note", ["partail", "cross project", "Partial", ["partial"]])
    def test_anything_else_is_refused_with_the_row(self, note):
        with pytest.raises(SystemExit) as e:
            harness.row_marks({"label": "contradiction", "note": note},
                              "p.jsonl, line 3")
        message = str(e.value)
        assert "p.jsonl, line 3" in message and "note" in message
        # and says what a note may hold
        assert all(mark in message for mark in ("cross-project", "declared", "partial"))

    @pytest.mark.parametrize(
        "label", ["updates", "changes", "ends", "entailment", "repeats"])
    def test_partial_never_rides_an_update_or_a_repeat(self, label):
        # a partial correction leaves the older note right in part
        with pytest.raises(SystemExit) as e:
            harness.row_marks({"label": label, "note": "partial"}, "p.jsonl, line 1")
        assert "partial goes with contradiction or neutral" in str(e.value)

    @pytest.mark.parametrize(
        "label", ["contradiction", "neutral", "unrelated", "", None])
    def test_partial_goes_with_a_correction_or_with_no_label_yet(self, label):
        row = {"label": label, "note": "partial"}
        assert harness.row_marks(row, "p.jsonl, line 1") == {"partial"}


class TestYield:
    def test_each_mark_is_counted_on_its_own(self, tmp_path):
        rows = [
            {"older": "a1", "newer": "a2", "label": "updates", "queue_rank": 1,
             "note": "cross-project"},
            {"older": "b1", "newer": "b2", "label": "neutral", "queue_rank": 2,
             "note": "declared partial"},
            {"older": "c1", "newer": "c2", "label": "contradiction", "queue_rank": 3,
             "note": "declared partial"},
            {"older": "d1", "newer": "d2", "label": "updates", "queue_rank": 4},
            # marked before it was labeled: in no count until it has a label
            {"older": "e1", "newer": "e2", "label": "", "queue_rank": 5,
             "note": "cross-project"},
        ]
        proc = _run("yield", _write(tmp_path, rows))
        assert proc.returncode == 0, proc.stderr[-400:]
        report = json.loads(proc.stdout)
        assert report["updates"] == 2
        assert report["marked"] == {
            "cross-project": {"labeled": 1, "updates": 1},
            "declared": {"labeled": 2, "updates": 0},
            "partial": {"labeled": 2, "updates": 0},
        }

    def test_a_file_without_notes_reports_no_mark(self, tmp_path):
        rows = [{"older": "a", "newer": "b", "label": "updates", "queue_rank": 1}]
        report = json.loads(_run("yield", _write(tmp_path, rows)).stdout)
        assert report["marked"] == {}

    def test_a_word_that_is_not_a_mark_stops_yield_at_the_row(self, tmp_path):
        rows = [{"older": "a", "newer": "b", "label": "updates", "queue_rank": 1},
                {"older": "a", "newer": "c", "label": "neutral", "queue_rank": 2,
                 "note": "partail"}]
        proc = _run("yield", _write(tmp_path, rows))
        assert proc.returncode != 0
        assert "line 2" in proc.stderr and "unknown note value" in proc.stderr


ID2LABEL = {0: "changes", 1: "ends", 2: "repeats", 3: "unrelated"}
# the stub head supersedes these pairs and leaves every other one alone
SURE = {("a1", "a2"), ("b1", "b2"), ("c1", "c2"), ("e1", "e2")}
ROWS = [
    {"older": "a1", "newer": "a2", "label": "updates", "note": "cross-project"},
    {"older": "b1", "newer": "b2", "label": "neutral",
     "note": "cross-project declared"},
    {"older": "c1", "newer": "c2", "label": "contradiction",
     "note": "declared partial"},
    {"older": "d1", "newer": "d2", "label": "neutral", "note": "partial"},
    {"older": "e1", "newer": "e2", "label": "updates"},
    {"older": "f1", "newer": "f2", "label": "", "note": "cross-project"},
]


def _stub_probs(head_dir, rows, flag, max_len=None):
    probs = [[0.95, 0.0, 0.0, 0.05] if (r["older"], r["newer"]) in SURE
             else [0.05, 0.0, 0.0, 0.95] for r in rows]
    return probs, ID2LABEL, 1.5


class TestScore:
    def _score(self, tmp_path, monkeypatch, capsys, rows=ROWS, *extra):
        path = _write(tmp_path, rows)
        monkeypatch.setattr(harness, "_head_probs", _stub_probs)
        monkeypatch.setattr(sys, "argv", [
            str(SCRIPT), "score", "--pairs", str(path), "--backend", "heuristic",
            "--fourway-head", str(tmp_path / "head"), *extra])
        harness.main()
        return json.loads(capsys.readouterr().out)

    def test_the_two_columns_come_per_mark(self, tmp_path, monkeypatch, capsys):
        report = self._score(tmp_path, monkeypatch, capsys)
        assert report["fourway"]["non_updates_retired"] == 2
        assert report["fourway"]["by_mark"] == {
            "cross-project": {"labeled": 2, "updates_superseded": 1,
                              "non_updates_retired": 1},
            "declared": {"labeled": 2, "updates_superseded": 0,
                         "non_updates_retired": 2},
            "partial": {"labeled": 2, "updates_superseded": 0,
                        "non_updates_retired": 1},
        }
        # a row with two marks counts under both; the unlabeled one under none
        counts = [m["labeled"] for m in report["fourway"]["by_mark"].values()]
        assert counts == [2, 2, 2]

    def test_a_file_without_notes_has_an_empty_table(
            self, tmp_path, monkeypatch, capsys):
        rows = [{"older": "a1", "newer": "a2", "label": "updates"}]
        report = self._score(tmp_path, monkeypatch, capsys, rows)
        assert report["fourway"]["by_mark"] == {}

    def test_a_word_that_is_not_a_mark_stops_score_at_the_row(self, tmp_path):
        rows = [{"older": "a", "newer": "b", "label": "updates"},
                {"older": "a", "newer": "c", "label": "neutral", "note": "supersedes"}]
        proc = _run("score", _write(tmp_path, rows), "--backend", "heuristic")
        assert proc.returncode != 0
        assert "line 2" in proc.stderr and "unknown note value" in proc.stderr
