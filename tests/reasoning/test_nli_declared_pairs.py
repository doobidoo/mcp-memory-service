"""Pairs a store's own notes declare as replacements (#1460).

A note that names the hash of another note near a word such as "supersedes"
is a candidate update. No model here: a small SQLite file stands in for the
store.
"""

import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[2] / "scripts" / "nli"
          / "declared_pairs.py")

_spec = importlib.util.spec_from_file_location("declared_pairs", SCRIPT)
declared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(declared)


def _hash(name):
    return hashlib.sha256(name.encode()).hexdigest()


OLD, OTHER, GONE = _hash("old"), _hash("other"), _hash("gone")
NOTES = {
    # name: (content, created_at, deleted_at)
    "old": ("Open items: PR 12 is open.", 1.0, None),
    "other": ("Release notes for 1.2.", 2.0, None),
    "gone": ("An earlier draft.", 0.5, 5.0),
    "new": (f"Open items, evening. Supersedes the morning list {OLD[:8]}.", 3.0, None),
    "mention": (f"See also {OTHER[:8]} for the release.", 4.0, None),
    "far": ("Correction. " + "x " * 200 + f"Details in {OTHER[:8]}.", 5.0, None),
    "self": (f"This note replaces nothing but names itself {_hash('self')[:8]}.",
             6.0, None),
    "ghost": (f"Replaces {GONE[:8]} and the unknown deadbeef00.", 7.0, None),
    "deleted": (f"Supersedes {OLD[:8]}.", 8.0, 9.0),
}


def _rows():
    return [(_hash(n), c, d) for n, (c, _, d) in NOTES.items()]


def test_reference_near_a_keyword_makes_a_pair():
    pairs = declared.declared_pairs(_rows())
    assert pairs == {(_hash("new"), OLD), (_hash("ghost"), GONE)}


def test_declared_excerpt_reaches_back_to_the_keyword():
    # the reference sits 231 characters after the keyword, inside the 250 window
    newer = "Supersedes " + "x " * 115 + OLD[:8] + " as of today."
    newer_hash = _hash("late-reference")
    rows = declared.queue_rows({(newer_hash, OLD)},
                               {newer_hash: (newer, 3.0), OLD: (NOTES["old"][0], 1.0)})
    assert "Supersedes" in rows[0]["declared"] and OLD[:8] in rows[0]["declared"]


def test_declared_excerpt_is_cut_from_newer_as_written():
    newer = f"Status.\nSupersedes\tthe  morning list\n{OLD[:8]} as of today."
    newer_hash = _hash("multiline")
    rows = declared.queue_rows({(newer_hash, OLD)},
                               {newer_hash: (newer, 3.0), OLD: (NOTES["old"][0], 1.0)})
    assert "Supersedes" in rows[0]["declared"] and rows[0]["declared"] in newer


def test_window_reaches_a_far_reference_when_widened():
    pairs = declared.declared_pairs(_rows(), after=1000)
    assert (_hash("far"), OTHER) in pairs


def test_cli_writes_queue_rows_and_no_text_to_stdout(tmp_path):
    db = tmp_path / "copy.db"
    con = sqlite3.connect(db)
    con.execute("create table memories (content_hash text, content text,"
                " created_at real, deleted_at real)")
    con.executemany("insert into memories values (?, ?, ?, ?)",
                    [(_hash(n), c, t, d) for n, (c, t, d) in NOTES.items()])
    con.commit()
    con.close()
    out = tmp_path / "declared.jsonl"
    run = subprocess.run([sys.executable, str(SCRIPT), "--db", str(db), "--out", str(out)],
                         capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["queue_rank"], r["newer_hash"], r["older_hash"]) for r in rows] == [
        (1, _hash("new"), OLD), (2, _hash("ghost"), GONE)]
    assert rows[0]["older"] == NOTES["old"][0] and rows[0]["label"] == ""
    # the mark yield and score count, so the row still says it once the
    # declaration is cut from newer
    assert rows[0]["note"] == "declared"
    assert "Supersedes the morning list" in rows[0]["declared"]
    assert "declared pairs: 2" in run.stdout
    assert "older note still live: 1" in run.stdout
    assert "Open items" not in run.stdout
