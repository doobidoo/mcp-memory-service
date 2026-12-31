#!/usr/bin/env python
"""Export the pairs a store's own notes declare as replacements, for labeling.

The labeling queue of export_band_pairs.py finds updates by similarity, and
on doobidoo's store (#1460) that gave about one update per ten labeled pairs.
The same store held 90 pairs where a note names the note it replaces: a word
such as "supersedes", "replaces" or "correction to", followed by the content
hash (or a prefix of it) of another memory. This script collects those pairs
as a queue in the row shape of the band export, oldest declaration first:

    python scripts/nli/declared_pairs.py --db /path/to/copy.db --out declared.jsonl

The database is opened read-only. The summary carries counts and never a
note's text; the queue file holds the texts and stays on the machine.

A declared pair is a candidate and not a label. On that store 32 of the 90
were full replacements, 38 corrected one point of a note that otherwise
stands (labeled contradiction), and the rest only mentioned the other note.
Each row keeps the declaration in "declared": the text from the keyword to the
reference, with some context on both sides. That text gives the answer away:
cut it from "newer" before a head is adapted or scored on these pairs. Each
row also carries "declared" in its note, the mark export_band_pairs.py's yield
and score count, so the file still says which pairs these are once the text
is cut.
"""

import argparse
import json
import re
import sqlite3
from pathlib import Path

KEYWORD = re.compile(
    r"supersed|replac|ersetzt|abgel[oö]st|l[oö]st .{0,40} ab\b|korrektur"
    r"|corrects|correction|obsolet|outdated|veraltet|[uü]berholt", re.I)
HASH_REF = re.compile(r"\b[0-9a-f]{8,64}\b")
BEFORE = 40   # a reference may start this many characters before the keyword ends
AFTER = 250   # and at most this many after it


def declared_pairs(rows: list, after: int = AFTER) -> set:
    """(newer_hash, older_hash) for every live note that names another one.

    rows are (content_hash, content, deleted_at). A reference counts when it
    sits near a keyword and is the prefix of exactly one other hash.
    """
    hashes = [h for h, content, _ in rows if content]
    pairs = set()
    for own, content, deleted_at in rows:
        if deleted_at is not None or not content:
            continue
        ends = [m.end() for m in KEYWORD.finditer(content)]
        if not ends:
            continue
        for ref in HASH_REF.finditer(content):
            if not any(-BEFORE <= ref.start() - end <= after for end in ends):
                continue
            # ponytail: linear scan per reference; index by 8-char prefix
            # if a store gets slow
            hits = [h for h in hashes if h != own and h.startswith(ref.group(0))]
            if len(hits) == 1:
                pairs.add((own, hits[0]))
    return pairs


def declaration_excerpt(newer: str, older_hash: str, after: int = AFTER,
                        pad: int = 60) -> str:
    """The text in newer that declares older_hash, from its keyword to the reference.

    A slice of newer as written, so it can be cut out again by a plain replace.

    Every keyword in reach of the reference is inside the excerpt, so cutting
    the excerpt out of newer leaves no declaring keyword behind.
    """
    for ref in HASH_REF.finditer(newer):
        if not older_hash.startswith(ref.group(0)):
            continue
        near = [m for m in KEYWORD.finditer(newer)
                if -BEFORE <= ref.start() - m.end() <= after]
        if near:
            start = min(m.start() for m in near)
            end = max(ref.end(), max(m.end() for m in near))
            return newer[max(0, start - pad):end + pad]
    return ""


def queue_rows(pairs: set, by_hash: dict, after: int = AFTER) -> list:
    """Queue rows for the pairs; by_hash maps a hash to (content, created_at)."""
    rows = []
    for newer_hash, older_hash in sorted(
            pairs, key=lambda p: (by_hash[p[0]][1] or 0, p[1])):
        newer, older = by_hash[newer_hash][0], by_hash[older_hash][0]
        rows.append({
            "queue_rank": len(rows) + 1, "older": older, "newer": newer,
            "label": "", "similarity": None,
            "older_hash": older_hash, "newer_hash": newer_hash,
            "declared": declaration_excerpt(newer, older_hash, after),
            "note": "declared",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", required=True,
                        help="SQLite store, opened read-only; use a copy")
    parser.add_argument("--out", required=True, help="output JSONL path")
    parser.add_argument("--after", type=int, default=AFTER,
                        help="characters a reference may follow its keyword "
                             f"(default {AFTER})")
    args = parser.parse_args()

    con = sqlite3.connect(Path(args.db).resolve().as_uri() + "?mode=ro", uri=True)
    stored = con.execute(
        "select content_hash, content, created_at, deleted_at from memories").fetchall()
    con.close()
    by_hash = {h: (content, created) for h, content, created, _ in stored}
    live = {h for h, _, _, deleted in stored if deleted is None}
    pairs = declared_pairs([(h, c, d) for h, c, _, d in stored], args.after)
    rows = queue_rows(pairs, by_hash, args.after)
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    in_order = sum(1 for n, o in pairs
                   if by_hash[n][1] and by_hash[o][1] and by_hash[o][1] < by_hash[n][1])
    print(f"memories: {len(stored)}, live: {len(live)}")
    print(f"declared pairs: {len(pairs)} "
          f"({len({n for n, _ in pairs})} distinct newer, "
          f"{len({o for _, o in pairs})} distinct older)")
    print(f"older note still live: {sum(1 for _, o in pairs if o in live)}, "
          f"older note written first: {in_order}")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
