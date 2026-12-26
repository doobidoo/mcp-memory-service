#!/usr/bin/env python
"""Export the similarity-band detector's own candidate pairs for labeling.

Part of #1848: before the NLI gate wiring can merge, the comparison harness
needs hand-labeled pairs drawn from a real store's band candidates — the
decisions the gate will actually make. This script produces exactly those
pairs for a store you point it at, on a read-only basis, in three steps:

    # 1. export candidate pairs for labeling (band settings as env vars)
    python scripts/nli/export_band_pairs.py export \
        --db /path/to/memory.db --out pairs.jsonl

    # 2. label them: fill the "label" field per line with exactly one of
    #    contradiction | updates | neutral | entailment
    #    ("updates" = the later statement updates the earlier one rather than
    #    refuting it — a schedule that changed, a version that moved; see the
    #    Hindsight note in #1460)
    #    A labeled row may carry a "note" as well, words for what the label
    #    cannot say. yield and score count each on its own line:
    #      cross-project  the two notes belong to different projects
    #      declared       the newer note names the older one as replaced
    #      partial        the newer note corrects part of the older one and
    #                     the rest stands: labeled contradiction or neutral,
    #                     trained as neutral by --adapt-pairs

    # 3. score the labels against the NLI backend (local model) and print a
    #    summary table that carries counts, precision/recall, the 4-way
    #    judgment table and latency — never the pair texts, so a private
    #    store stays private
    python scripts/nli/export_band_pairs.py score --pairs pairs.jsonl

Point ``--db`` at a copy of the store: initialization runs the storage's
own migrations, and the export scan's searches record access stats, so the
live database is not the right target. The export itself decides nothing —
it only collects the candidates the band detector would pair up.

A store short of labeled updates (#1460: adaptation on the one real store
had 23) exports the window they sit in as a labeling queue instead: every
pair the window holds, most likely to be an update first, ranked by a head
adapted on the pairs already labeled.

    python scripts/nli/export_band_pairs.py export \
        --db /path/to/memory.db --out queue.jsonl \
        --sim-min 0.75 --sim-max 0.95 \
        --queue fourway_head_adapted --exclude labeled.jsonl

Label from the top. Each row keeps its ``queue_rank``, and ``yield`` reports
the updates found per stretch of the queue:

    python scripts/nli/export_band_pairs.py yield --pairs queue.jsonl

Label a few rows from the tail as well: against them, those stretches say
whether the ranking was worth anything.

A store that writes its own memories — the consolidator's associations, a
session hook's summaries — keeps them out of the pool with
``--exclude-tag``. The summary then accounts for every pair the scan found
and the export left out.

A note that pairs with half the window can still fill the top of a queue
without carrying a tag — a list written to the same template every week.
``--queue-cap N`` holds back the pairs past the Nth appearance of a note:
they follow every kept pair, in the order they had, and the queue loses
none.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from typing import TYPE_CHECKING

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

if TYPE_CHECKING:  # the storage stack is imported lazily; only the hint needs it
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage


async def _open_storage(db_path: str):
    from mcp_memory_service.config.embedding import EMBEDDING_MODEL_NAME
    from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage

    # The service passes the configured model into the constructor at startup;
    # the bare default here would load all-MiniLM-L6-v2 against a store built
    # with a different model and die on the dimension mismatch. Reuse the
    # config default (MCP_EMBEDDING_MODEL) so a custom-model store opens.
    storage = SqliteVecMemoryStorage(db_path, embedding_model=EMBEDDING_MODEL_NAME)
    await storage.initialize()
    return storage


def _window_edges(args: argparse.Namespace) -> tuple[float, float]:
    """The export's similarity window: --sim-min / --sim-max first, then the
    env vars the detector's own band reads (MCP_CONTRADICTION_SIM_MIN /
    _SIM_MAX), then the detector's defaults."""
    lo = args.sim_min if args.sim_min is not None else float(
        os.environ.get("MCP_CONTRADICTION_SIM_MIN", "0.4"))
    hi = args.sim_max if args.sim_max is not None else float(
        os.environ.get("MCP_CONTRADICTION_SIM_MAX", "0.75"))
    return lo, hi


async def _window_pairs(storage: "SqliteVecMemoryStorage", memories: list,
                        scan_state: dict) -> list[dict]:
    """Every pair the similarity window holds, each pair once.

    The detector's own scan lets each memory lose only once, in iteration
    order. Right for superseding, wrong for a labeling queue: a note with
    two later states shows one of them, and which one depends on the scan
    order. Same neighbour search, band test and time order as
    ``contradictions._scan``; only that bookkeeping is left out.
    """
    from mcp_memory_service.consolidation import contradictions

    pairs = {}
    for memory in memories:
        if not contradictions._is_scannable(memory, set()):
            continue
        similar = await contradictions._search_neighbours(
            storage, memory.content, scan_state)
        if not similar:
            continue
        if not contradictions._finds_itself(memory.content_hash, similar):
            continue
        for cand_hash, similarity, cand in contradictions._band_candidates(
                memory.content_hash, memory.memory_type, similar):
            key = frozenset((memory.content_hash, cand_hash))
            if key not in pairs:
                older, newer = contradictions._order_pair(memory, cand_hash, cand)
                pairs[key] = {"older_hash": older, "newer_hash": newer,
                              "similarity": similarity}
    return list(pairs.values())


def _pair_lines(pairs: list, by_hash: dict) -> list[dict]:
    """Export rows for the pairs whose two memories the scan still holds."""
    lines = []
    for pair in pairs:
        older = by_hash.get(pair["older_hash"])
        newer = by_hash.get(pair["newer_hash"])
        if older is not None and newer is not None:
            lines.append({"older": older.content, "newer": newer.content,
                          "similarity": pair["similarity"], "label": ""})
    return lines


def _without_labeled(lines: list, paths: list) -> tuple[list, int]:
    """Leave out the pairs these files already hold, by text, either way
    round. A head ranks the pairs it was adapted on to the top of its own
    queue — memorized, not found. Returns (kept, left_out).
    """
    seen = set()
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    seen.add((row["older"], row["newer"]))
                    seen.add((row["newer"], row["older"]))
    kept = [line for line in lines if (line["older"], line["newer"]) not in seen]
    return kept, len(lines) - len(kept)


def _split_unlisted(pairs: list, by_hash: dict) -> tuple[list, list]:
    """Split the scan's pairs into those the listing holds on both sides and
    the notes it does not hold.

    ``get_all_memories()`` lists the default store; the neighbour search
    filters on the embedding row's store instead. A note whose two store
    columns disagree comes back as a neighbour and is missing from the
    listing, and its pairs used to vanish without a word. Returns (held,
    missing hashes).
    """
    held, missing = [], set()
    for pair in pairs:
        absent = {h for h in (pair["older_hash"], pair["newer_hash"])
                  if h not in by_hash}
        if absent:
            missing |= absent
        else:
            held.append(pair)
    return held, sorted(missing)


async def _why_unlisted(storage: "SqliteVecMemoryStorage", hashes: list) -> dict:
    """Ask each missing note why the listing lacks it."""
    reasons = {"in another store": 0, "the listing could not read": 0,
               "not found by hash": 0}
    for content_hash in hashes:
        if await storage.get_by_hash(content_hash, store="default") is not None:
            reasons["the listing could not read"] += 1
        elif await storage.get_by_hash(content_hash) is not None:
            reasons["in another store"] += 1
        else:
            reasons["not found by hash"] += 1
    return reasons


def _without_tagged(pairs: list, by_hash: dict, tags: list) -> tuple[list, int]:
    """Leave out the pairs with a memory carrying one of ``tags`` on either
    side. The notes a store's own tools write — the consolidator's
    associations, a session hook's summaries — are not labeling material.
    Returns (kept, left_out).
    """
    excluded = set(tags)
    kept = []
    for pair in pairs:
        sides = (by_hash[pair["older_hash"]], by_hash[pair["newer_hash"]])
        if not any(excluded & set(memory.tags or []) for memory in sides):
            kept.append(pair)
    return kept, len(pairs) - len(kept)


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}{'s' if count != 1 else ''}"


def _unlisted_note(left_out: int, missing: list, reasons: dict) -> str:
    """'' when nothing was dropped for a missing note. Pairs and notes are
    counted apart: one missing note takes several pairs with it."""
    if not left_out:
        return ""
    counts = ", ".join(f"{why} {n}" for why, n in reasons.items() if n)
    return (f"{_count(left_out, 'pair')} left out with a note the listing "
            f"does not hold ({_count(len(missing), 'note')}: {counts})")


async def cmd_export(args: argparse.Namespace) -> None:
    from mcp_memory_service.consolidation import contradictions

    if args.queue_cap is not None:
        if not args.queue:
            sys.exit("--queue-cap needs --queue")
        if args.queue_cap < 1:
            sys.exit("--queue-cap must be 1 or more")
    os.environ["MCP_CONTRADICTION_DETECTION_ENABLED"] = "true"
    window = _window_edges(args)
    contradictions.SIMILARITY_MIN, contradictions.SIMILARITY_MAX = window

    storage = await _open_storage(args.db)
    try:
        # Not a pure read: initialization runs the storage's own migrations
        # and the scan's searches record access stats — point --db at a
        # copy of the store, not the live database.
        memories = await storage.get_all_memories()
        scan_state = {
            "protected_skipped": 0,
            "search_errors": 0,
            "last_search_error": "",
        }
        if args.queue:
            pairs = await _window_pairs(storage, memories, scan_state)
        else:
            # _scan is the band detector's own candidate generation (what
            # detect_contradictions runs); it returns full hashes, unlike the
            # truncated pair summary in detect_contradictions' results dict.
            pairs = await contradictions._scan(storage, memories, scan_state)
        by_hash = {m.content_hash: m for m in memories}
        candidates = len(pairs)
        # asked here: the lookup needs the storage open
        pairs, missing = _split_unlisted(pairs, by_hash)
        reasons = await _why_unlisted(storage, missing)
    finally:
        await storage.close()

    dropped = [_unlisted_note(candidates - len(pairs), missing, reasons)]
    if args.exclude_tag:
        pairs, tagged = _without_tagged(pairs, by_hash, args.exclude_tag)
        dropped.append(f"{_count(tagged, 'pair')} left out with a tagged note "
                       f"({', '.join(args.exclude_tag)})")
    lines = _pair_lines(pairs, by_hash)
    if args.exclude:
        lines, left_out = _without_labeled(lines, args.exclude)
        dropped.append(f"{left_out} already labeled, left out")
    queue_p, head_ms, held = [], 0.0, 0
    if args.queue:
        lines, queue_p, head_ms = _rank_queue(lines, args.queue)
        if args.queue_cap is not None:
            lines, queue_p, held = _cap_queue(lines, queue_p, args.queue_cap)

    with open(args.out, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    _print_export(args, candidates, lines, window, scan_state,
                  dropped, queue_p, head_ms, held)


def _print_export(args: argparse.Namespace, n_pairs: int, lines: list,
                  window: tuple, scan_state: dict, dropped: list,
                  queue_p: list, head_ms: float, held: int) -> None:
    """Counts only — never a pair text, so a private store stays private."""
    kind = "pairs" if args.queue else "band candidate pairs"
    print(f"exported {len(lines)} {kind} to {args.out}")
    print(f"detector summary: candidates={n_pairs} "
          f"protected_skipped={scan_state['protected_skipped']} "
          f"search_errors={scan_state['search_errors']}")
    notes = [f"  {note}" for note in dropped if note]
    if notes:
        print("\n".join(notes))
    if args.queue:
        # sorted by p, so each count is also the rank its stretch ends at —
        # until a cap holds pairs back; the next line then says how many
        print(f"queue: every pair in {window[0]:g}-{window[1]:g}, ranked by "
              f"{args.queue} ({head_ms} ms/pair), most likely to supersede first")
        print("  " + "  ".join(f"p>={t}: {sum(p >= t for p in queue_p)}"
                               for t in (0.9, 0.75, 0.5)))
        if held:
            print(f"  {_count(held, 'pair')} held back past the cap of "
                  f"{args.queue_cap} per note; the kept queue ends at "
                  f"rank {len(lines) - held}")
    print("note: the scan records access stats — run against a copy of the store")


LABELS = ("contradiction", "updates", "neutral", "entailment")
# the four head classes, mapped onto the gold rows they answer to, so an
# export labeled either way scores (--adapt-pairs accepts both schemes;
# scoring used to accept only the gold one)
FOUR2GOLD = {"changes": "updates", "ends": "updates",
             "repeats": "entailment", "unrelated": "neutral"}
# What the note on a labeled row may say (#1460), for what the label cannot:
# a pair that crosses projects, a newer note that names the one it replaces,
# a correction of part of a note whose rest stands.
MARKS = ("cross-project", "declared", "partial")
# the labels a partial correction never has: an update supersedes the older
# note and a repeat sends it to dedup, and the older note is still right
NEVER_PARTIAL = ("updates", "changes", "ends", "entailment", "repeats")

# ── 4-way judgment (#1460) ───────────────────────────────────────────────────
#
# The policy needs four answers — unrelated / repeats / changes / ends — and a
# 3-class NLI model cannot emit them directly. The prototype in the issue
# shows they fall out of running the SAME model in both directions plus a
# short end-of-life word list:
#
#   repeats   newer->older entailment, nothing contradictory: paraphrases and
#             supersets share this shape; both belong on dedup, which merges
#             instead of retiring, so one bucket is the safe call
#   changes   contradiction both ways, no end-of-life word
#   ends      contradiction (one- or two-way) AND a core end-of-life word in
#             the newer side — the word list is the prior that makes a
#             single-direction contradiction actionable
#   unrelated everything else; single-direction contradiction without an
#             end-of-life word is deliberately inert (it caused 3 of the 5
#             unrelated false positives in the prototype's v1 rules)
FOURWAY_CLASSES = ("unrelated", "repeats", "changes", "ends")

ENDS_SIGNALS = (
    "closed", "cancelled", "canceled", "deprecated", "removed", "retired",
    "shut down", "shutdown", "taken offline", "was returned", "ended",
)
# deliberately NOT in the list: "disabled" (usually a config change, cf.
# "dark mode is disabled by default"), "no longer" (usually a version bump,
# cf. "2.3.1 is no longer live"), "stopped"/"gone" (too generic).

# What each side implies as an action, spelled out so the report never
# implies more than the labels say. Gold: the policy in #1460 — updates
# supersede, entailment is dedup material, neutral is left alone, and a
# labeled contradiction goes to review, not supersede (point 2: both sides
# claim to be current). Pred: changes/ends supersede, repeats dedup,
# unrelated left alone.
GOLD_ACTIONS = {"updates": "supersede", "entailment": "dedup",
                "neutral": "leave", "contradiction": "review"}
PRED_ACTIONS = {"changes": "supersede", "ends": "supersede",
                "repeats": "dedup", "unrelated": "leave"}


# Word-boundary anchored: "The details were disclosed" must not fire on
# "closed" — a substring hit here turns an inert single-direction
# contradiction into a retirement decision (#1967 review).
_ENDS_RE = re.compile(r"\b(?:" + "|".join(ENDS_SIGNALS) + r")\b", re.IGNORECASE)


def _ends_signal(text: str) -> bool:
    return bool(_ENDS_RE.search(text))


def fourway_decide(older: str, newer: str, fwd_label: str, rev_label: str) -> str:
    """Map one bidirectional NLI result to the four policy classes.

    Pure function of the two verdict labels plus the newer text's ends
    signal, so tests can drive it without a model.
    """
    if rev_label == "entailment" and fwd_label != "contradiction":
        return "repeats"
    if fwd_label == "contradiction" and rev_label == "contradiction":
        return "ends" if _ends_signal(newer) else "changes"
    if "contradiction" in (fwd_label, rev_label) and _ends_signal(newer):
        return "ends"
    return "unrelated"


def _prf(preds, golds, pred_positive, gold_positive):
    tp = sum(1 for p, g in zip(preds, golds) if p in pred_positive and g in gold_positive)
    fp = sum(1 for p, g in zip(preds, golds) if p in pred_positive and g not in gold_positive)
    fn = sum(1 for p, g in zip(preds, golds) if p not in pred_positive and g in gold_positive)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "tp": tp, "fp": fp, "fn": fn}


def _fourway_table(rows, fourway_preds):
    """The gate block every judgment path shares: confusion against gold as
    labeled (contradiction keeps its own row, not folded into changes), the
    action maps, and the shipping number — labeled non-updates the judgment
    would retire, on its own line.
    """
    return {
        "confusion_gold_x_pred": {
            gold: {pred: sum(
                1 for r, p in zip(rows, fourway_preds)
                if r.get("label") == gold and p == pred)
                for pred in FOURWAY_CLASSES}
            for gold in LABELS
        },
        "gold_actions": GOLD_ACTIONS,
        "pred_actions": PRED_ACTIONS,
        "action_agreement": sum(
            1 for r, p in zip(rows, fourway_preds)
            if r.get("label") in GOLD_ACTIONS
            and GOLD_ACTIONS[r["label"]] == PRED_ACTIONS[p]
        ),
        "non_updates_retired": sum(
            1 for r, p in zip(rows, fourway_preds)
            if r.get("label") not in (None, "", "updates")
            and PRED_ACTIONS[p] == "supersede"
        ),
    }


def _by_mark(rows: list, fourway_preds: list) -> dict:
    """The fold table's two columns for the labeled rows of each mark the
    file carries, in MARKS order: {mark: {labeled, updates_superseded,
    non_updates_retired}}. A row with two marks counts under both. {}
    where no labeled row carries one.
    """
    by_mark = {}
    for mark in MARKS:
        carrying = [(r, p) for r, p in zip(rows, fourway_preds)
                    if mark in r["marks"] and r.get("label") in LABELS]
        if carrying:
            by_mark[mark] = _mark_tally(carrying)
    return by_mark


def _mark_tally(carrying: list) -> dict:
    """Labeled rows, and among those the judgment supersedes: the updates,
    and the rest, which it retires."""
    hit = [r["label"] == "updates" for r, p in carrying
           if PRED_ACTIONS[p] == "supersede"]
    return {"labeled": len(carrying), "updates_superseded": sum(hit),
            "non_updates_retired": len(hit) - sum(hit)}


def _head_limit(head_cfg: dict, asked: int | None) -> int:
    """The length a head is read at: the one asked for, else the limit it
    was trained at. train_fourway_head.py writes the limit next to the
    weights; 128 predates that and stays the default."""
    if asked is not None:
        return asked
    return int(head_cfg.get("fourway_max_len", 128))


def _head_probs(head_dir: str, rows: list, flag: str,
                max_len: int | None = None) -> tuple[list, dict, float]:
    """Per-pair class probabilities from a fine-tuned 4-way head: one inference.

    ``flag`` is the option the head dir came from, for the refusals, and
    ``max_len`` replaces the limit saved with the head, to read the same
    weights at another length. Expects the files
    scripts/nli/train_fourway_head.py writes into --out: model.onnx,
    tokenizer.json, config.json. Returns (probs, id2label, ms_per_pair),
    probs[i] a list in label-id order.
    """
    missing = [f for f in ("model.onnx", "tokenizer.json", "config.json")
               if not os.path.isfile(os.path.join(head_dir, f))]
    if missing:
        sys.exit(f"{flag} {head_dir}: missing {', '.join(missing)}")
    try:
        import numpy as np  # inline import: only the head scoring needs it
        import onnxruntime as ort  # inline import: same
        from tokenizers import Tokenizer  # inline import: same
    except ImportError as e:
        sys.exit(f"{flag} needs onnxruntime and tokenizers: {e}")
    with open(os.path.join(head_dir, "config.json"), encoding="utf-8") as fh:
        head_cfg = json.load(fh)
    id2label = {int(k): v for k, v in head_cfg["id2label"].items()}
    if set(id2label.values()) != set(FOURWAY_CLASSES):
        sys.exit(f"{flag} {head_dir}: id2label must be exactly "
                 f"{sorted(FOURWAY_CLASSES)}, got {sorted(id2label.values())}")
    max_len = _head_limit(head_cfg, max_len)
    session = ort.InferenceSession(
        os.path.join(head_dir, "model.onnx"), providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(os.path.join(head_dir, "tokenizer.json"))
    tok.enable_truncation(max_length=max_len)
    tok.enable_padding()
    names = {i.name for i in session.get_inputs()}
    probs = []
    t0 = time.perf_counter()
    for i in range(0, len(rows), 32):
        enc = tok.encode_batch([[r["older"], r["newer"]] for r in rows[i:i + 32]])
        feed = {name: np.array([getattr(e, attr) for e in enc], dtype=np.int64)
                for name, attr in (("input_ids", "ids"),
                                   ("attention_mask", "attention_mask"),
                                   ("token_type_ids", "type_ids"))
                if name in names}
        # float64: a queue is ordered by differences float32 rounds away
        # once the head is sure (1 - 1e-9 comes out as exactly 1.0)
        logits = session.run(None, feed)[0].astype(np.float64)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs.extend((exp / exp.sum(axis=1, keepdims=True)).tolist())
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
    return probs, id2label, round(ms, 1)


def _head_fourway(head_dir: str, rows: list,
                  max_len: int | None = None) -> tuple[list, float]:
    """Score every pair with a fine-tuned 4-way head: its top class.

    The head replaces the bidirectional 3-way run + fourway_decide — it was
    trained on ordered (older, newer) pairs to answer the store's question
    directly ("does B make A out of date?"), so the temporal order the rule
    machinery reconstructs is already what the model reads. Returns
    (preds, ms_per_pair). ``max_len`` is the length to read at, as in
    _head_probs.
    """
    probs, id2label, ms = _head_probs(head_dir, rows, "--fourway-head", max_len)
    return [id2label[max(range(len(p)), key=p.__getitem__)] for p in probs], ms


def _rank_queue(lines: list, head_dir: str) -> tuple[list, list, float]:
    """Order the pool by a head's probability that the pair supersedes.

    Returns (rows in queue order, each with a 1-based queue_rank; that
    probability per row in the same order; ms_per_pair). Ties go to the
    more similar pair, then to scan order.
    """
    probs, id2label, ms = _head_probs(head_dir, lines, "--queue")
    supersedes = [i for i, name in id2label.items()
                  if PRED_ACTIONS[name] == "supersede"]
    p = [sum(row[i] for i in supersedes) for row in probs]
    order = sorted(range(len(lines)),
                   key=lambda i: (-p[i], -lines[i]["similarity"]))
    ranked = [{**lines[i], "queue_rank": rank} for rank, i in enumerate(order, 1)]
    return ranked, [p[i] for i in order], ms


def _cap_queue(ranked: list, probs: list, cap: int) -> tuple[list, list, int]:
    """Hold back the pairs past ``cap`` appearances of a note, so one note
    that pairs with half the window cannot fill the top of the queue.

    Walks the queue as ranked, most likely to supersede first. A pair stays
    while both its notes are under the cap, counting a note on either side;
    the rest follow every kept pair, in the order they had. The ranks are
    given out again and no pair is lost. Returns (rows, their
    probabilities, how many pairs the cap held back).
    """
    seen, kept, held = {}, [], []
    for row, p in zip(ranked, probs):
        notes = (row["older"], row["newer"])
        if all(seen.get(note, 0) < cap for note in notes):
            for note in notes:
                seen[note] = seen.get(note, 0) + 1
            kept.append((row, p))
        else:
            held.append((row, p))
    ordered = kept + held
    rows = [{**row, "queue_rank": rank}
            for rank, (row, _) in enumerate(ordered, 1)]
    return rows, [p for _, p in ordered], len(held)


# Labeling queue: stretches of rank that double, so the yield block stays
# short however far the labeler got.
RANK_BANDS = (25, 50, 100, 200, 400, None)


def _rank_band(rank: int) -> str:
    """The band a queue rank falls in: 1-25, 26-50, 51-100, ..., 401+."""
    low = 1
    for high in RANK_BANDS:
        if high is None or rank <= high:
            return f"{low}-{high}" if high else f"{low}+"
        low = high + 1


def _queue_yield(labeled: list) -> dict:
    """Updates found per stretch of a labeling queue.

    The queue is labeled from the top. A stretch's rate against the pool's
    own — a few rows labeled from the tail — is what says whether the
    ranking was worth anything.
    """
    bands = {}
    for row in labeled:
        band = bands.setdefault(_rank_band(row["queue_rank"]),
                                {"labeled": 0, "updates": 0})
        band["labeled"] += 1
        band["updates"] += row["label"] == "updates"
    return dict(sorted(bands.items(),
                       key=lambda item: int(item[0].split("-")[0].rstrip("+"))))


def _refuse_unknown_labels(rows: list) -> None:
    """score's rule, for yield: a typo'd label is an error, not a skip."""
    known = LABELS + tuple(FOUR2GOLD)
    bad = [r.get("label") for r in rows
           if r.get("label") not in known and r.get("label") not in (None, "")]
    if bad:
        sys.exit(f"unknown label values present (e.g. {bad[0]!r}); "
                 f"label must be one of: " + ", ".join(known))


def row_marks(row: dict, where: str) -> frozenset:
    """The marks in a row's ``note``, which is words off MARKS, or none.

    Anything else is refused with the row, as a typo'd label is: a
    ``partail`` that read as no mark would train a partial correction as
    nothing at all. So is ``partial`` on a row labeled an update or a
    repeat.
    """
    note = row.get("note") or ""
    marks = frozenset(note.split()) if isinstance(note, str) else None
    if marks is None:
        sys.exit(f"{where}: note must be words, one of: " + ", ".join(MARKS))
    unknown = sorted(marks.difference(MARKS))
    if unknown:
        sys.exit(f"{where}: unknown note value (e.g. {unknown[0]!r}); note "
                 f"must be words from: " + ", ".join(MARKS))
    if "partial" in marks and row.get("label") in NEVER_PARTIAL:
        sys.exit(f"{where}: partial goes with contradiction or neutral, not "
                 f"{row.get('label')!r}: the older note is still right in part")
    return marks


def _read_pairs(path: str) -> list:
    """The rows of a pairs file, each with its note read into ``marks``
    (row_marks). A bad note stops the run at its row, here as in the
    trainer."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                row = json.loads(line)
                row["marks"] = row_marks(row, f"{path}, line {n}")
                rows.append(row)
    return rows


def _queue_labeled(rows: list) -> list:
    """The labeled rows of a queue, their labels in the gold scheme."""
    return [{**r, "label": FOUR2GOLD.get(r["label"], r["label"])}
            for r in rows
            if r.get("label") in LABELS + tuple(FOUR2GOLD)
            and isinstance(r.get("queue_rank"), int)]


def _marked(labeled: list) -> dict:
    """{mark: {labeled, updates}} for the marks the labeled rows carry, in
    MARKS order. {} where none carries one."""
    marked = {}
    for mark in MARKS:
        carrying = [r for r in labeled if mark in r["marks"]]
        if carrying:
            marked[mark] = {
                "labeled": len(carrying),
                "updates": sum(r["label"] == "updates" for r in carrying)}
    return marked


async def cmd_yield(args: argparse.Namespace) -> None:
    rows = _read_pairs(args.pairs)
    _refuse_unknown_labels(rows)
    labeled = _queue_labeled(rows)
    if not labeled:
        sys.exit(f"{args.pairs}: no labeled row with a queue_rank — yield "
                 f"needs a queue from export --queue, labels filled in")
    print(json.dumps({
        "n_pairs": len(rows),
        "labeled_with_rank": len(labeled),
        "updates": sum(r["label"] == "updates" for r in labeled),
        "by_rank": _queue_yield(labeled),
        "marked": _marked(labeled),
    }, indent=2))


def _asked_len(args: argparse.Namespace) -> int | None:
    """``--max-len`` as given, after its two refusals: only a head carries a
    limit to replace, and a length is 1 or more."""
    if args.max_len is None:
        return None
    if not args.fourway_head:
        sys.exit("--max-len goes with --fourway-head: only a head carries a "
                 "limit to replace, the 3-way run reads 512")
    if args.max_len < 1:
        sys.exit("--max-len must be 1 or more")
    return args.max_len


async def cmd_score(args):
    from mcp_memory_service.reasoning.nli import NLIClassifier

    max_len = _asked_len(args)
    rows = _read_pairs(args.pairs)
    for r in rows:
        if r.get("label") in FOUR2GOLD:
            r["label"] = FOUR2GOLD[r["label"]]
    # Unlabeled rows no longer abort the run: a machine pass over an
    # unlabeled export is how the review lists get built (verdict counts for
    # everything, gate tables for the labeled subset).
    labeled = [r for r in rows if r.get("label") in LABELS]
    bad_labels = [r.get("label") for r in rows
                  if r.get("label") not in LABELS and r.get("label") not in (None, "")]
    if bad_labels:
        sys.exit(f"unknown label values present (e.g. {bad_labels[0]!r}); "
                 f"label must be one of: " + ", ".join(LABELS))

    # Explicit backend, never "auto": a silently-heuristic run used to print
    # backend_configured: heuristic with degraded_to_heuristic: false, which
    # reads like a clean model run. The default is the model, because the
    # harness exists to measure it; --backend heuristic opts out on purpose.
    classifier = NLIClassifier(backend=args.backend)
    pairs = [(r["older"], r["newer"]) for r in rows]
    await classifier.classify_batch(pairs)  # cold load — model + session, untimed
    t0 = time.perf_counter()
    verdicts = await classifier.classify_batch(pairs)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    preds = [v.label for v in verdicts]
    report = {
        "n_pairs": len(rows),
        "labeled": len(labeled),
        "unlabeled": len(rows) - len(labeled),
        "labels": {lbl: sum(1 for r in labeled if r["label"] == lbl) for lbl in LABELS},
        "verdicts": {lbl: preds.count(lbl) for lbl in ("contradiction", "neutral", "entailment")},
        "backend_configured": classifier.backend,
        "backend_is_model": classifier.backend == "transformers",
        "degraded_to_heuristic": classifier.degraded,
        "batch_ms_warm": round(elapsed_ms, 1),
        "per_pair_ms_warm": round(elapsed_ms / max(1, len(rows)), 1),
    }
    if labeled:
        golds = [r["label"] for r in labeled]
        labeled_preds = [p for p, r in zip(preds, rows) if r.get("label") in LABELS]

        # Two gate readings, so the labeled data can settle the policy question
        # in #1460 instead of presupposing it. The model only emits the three NLI
        # labels; "updates" exists on the gold side.
        #   contradiction_only: supersede iff the model says contradiction.
        #   with_updates: gold positives are contradiction+updates (the Hindsight
        #   reading — a later statement that updates an earlier one should also
        #   supersede), model positives are contradiction+entailment, the NLI
        #   label an update most often takes.
        report["gate_contradiction_only"] = _prf(
            labeled_preds, golds, {"contradiction"}, {"contradiction"})
        report["gate_with_updates"] = _prf(
            labeled_preds, golds, {"contradiction", "entailment"},
            {"contradiction", "updates"})

    # 4-way report (#1460). Two producers of the same table:
    #   --fourway-head: a fine-tuned 4-way head, one inference per pair
    #   default: the 3-way model in both directions, mapped through
    #     fourway_decide — the second direction is the whole point
    # Gold labels stay as labeled — contradiction is its own row, not folded
    # into changes, so the table shows whether the "both sides claim to be
    # current" class lands where the policy sends it to review.
    if args.fourway_head:
        fourway_preds, head_ms = _head_fourway(args.fourway_head, rows, max_len)
        report["fourway"] = {
            **_fourway_table(rows, fourway_preds),
            "by_mark": _by_mark(rows, fourway_preds),
            "head_model": args.fourway_head,
            "per_pair_ms_head": head_ms,
        }
        if max_len is not None:
            # says that the head did not read at its own limit
            report["fourway"]["max_len"] = max_len
    elif classifier.backend == "transformers" and not classifier.degraded:
        t0 = time.perf_counter()
        reverse = await classifier.classify_batch([(r["newer"], r["older"]) for r in rows])
        fourway_ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
        # The guard above was checked before this call; the second direction
        # can still fail (and degrade to the heuristic) after the first one
        # succeeded. A half-model table must not present itself as model-run:
        # re-check, refresh the flag the report already copied, and bail to
        # the explicit refusal instead.
        if classifier.degraded:
            report["degraded_to_heuristic"] = True
            report["fourway"] = None
            report["fourway_note"] = ("degraded to the heuristic during the second "
                                      "direction; no 4-way table")
            print(json.dumps(report, indent=2))
            return
        fourway_preds = [
            fourway_decide(r["older"], r["newer"], f.label, rv.label)
            for r, f, rv in zip(rows, verdicts, reverse)
        ]
        report["fourway"] = {
            **_fourway_table(rows, fourway_preds),
            "by_mark": _by_mark(rows, fourway_preds),
            "per_pair_ms_second_direction": round(fourway_ms, 1),
        }
    else:
        report["fourway"] = None
        report["fourway_note"] = ("bidirectional judgment needs the transformers "
                                  "backend; not computed for " + classifier.backend)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export", help="export band candidate pairs for labeling")
    p_export.add_argument("--db", required=True,
                          help="path to a copy of the sqlite memory.db (the scan records access stats)")
    p_export.add_argument("--out", required=True, help="output JSONL path")
    p_export.add_argument("--sim-min", type=float, default=None,
                          help="lower edge of the similarity window (default: the "
                               "detector's MCP_CONTRADICTION_SIM_MIN, else 0.4)")
    p_export.add_argument("--sim-max", type=float, default=None,
                          help="upper edge of the similarity window (default: the "
                               "detector's MCP_CONTRADICTION_SIM_MAX, else 0.75)")
    p_export.add_argument("--queue", metavar="DIR", default=None,
                          help="rank the export as a labeling queue for updates with "
                               "this 4-way head (a dir written by "
                               "train_fourway_head.py, adapted on the store's own "
                               "labels): every pair the window holds, most likely to "
                               "supersede first, queue_rank on each row")
    p_export.add_argument("--exclude", metavar="JSONL", action="append", default=[],
                          help="pairs file whose pairs are left out (repeatable): the "
                               "labeled set a head was adapted on comes back on top "
                               "of its own queue")
    p_export.add_argument("--exclude-tag", metavar="TAG", action="append",
                          default=[],
                          help="leave out every pair with a memory carrying this "
                               "tag on either side (repeatable): what a store's "
                               "own tools write, like the consolidator's "
                               "associations, is not labeling material")
    p_export.add_argument("--queue-cap", metavar="N", type=int, default=None,
                          help="with --queue: a note sits on at most N pairs "
                               "before the rest, which follow every kept pair — "
                               "one note that pairs with half the window no "
                               "longer fills the top")

    p_score = sub.add_parser("score", help="score pairs against an NLI backend")
    p_score.add_argument("--pairs", required=True,
                         help="JSONL from the export step; rows may be labeled or not")
    p_score.add_argument("--backend", default="transformers",
                         choices=("transformers", "heuristic", "cascade", "llm"),
                         help="NLI backend to run (default: transformers — the thing this "
                              "harness measures; heuristic is regex patterns, not the model)")
    p_score.add_argument("--fourway-head", metavar="DIR", default=None,
                         help="score the 4-way table with a fine-tuned head (dir written "
                              "by scripts/nli/train_fourway_head.py) instead of the "
                              "bidirectional 3-way run + fourway_decide")
    p_score.add_argument("--max-len", metavar="N", type=int, default=None,
                         help="with --fourway-head: read the head at N tokens "
                              "instead of the limit saved with it, to score the "
                              "same weights at another length; the report then "
                              "says max_len")

    p_yield = sub.add_parser("yield",
                             help="updates found per stretch of a labeled queue")
    p_yield.add_argument("--pairs", required=True,
                         help="a queue from the export step, labeled from the top")

    args = parser.parse_args()
    asyncio.run({"export": cmd_export, "score": cmd_score,
                 "yield": cmd_yield}[args.cmd](args))


if __name__ == "__main__":
    main()
