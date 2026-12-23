#!/usr/bin/env python
"""Propose labels for exported pairs with a local chat model, as a pre-filter.

Labeling a queue by hand costs a look at every pair. A local model can sort
the pairs first, so the hand looks only at the ones it calls updates or
contradiction. It proposes and does not decide: on doobidoo's store (#1460)
the better of two local models agreed with 120 of 140 hand labels, flagged
11 of the 13 hand-labeled updates and called 8 neutral pairs updates.

    # 1. calibrate on pairs that already carry a hand label
    python scripts/nli/llm_prefilter.py label --model MODEL \\
        --out calib.jsonl labeled.jsonl
    python scripts/nli/llm_prefilter.py agree calib.jsonl

    # 2. propose labels for a queue that has none yet
    python scripts/nli/llm_prefilter.py label --model MODEL --all \\
        --out proposed.jsonl queue.jsonl

The pair texts go to --url, an OpenAI-compatible chat endpoint. Anything but
a loopback address is refused unless --allow-remote is given, because the
texts are a private store. A loopback address is reached directly, whatever
proxy the environment names. The output keeps the hand label in "gold" (the
model never sees it) next to "pred" and the model's "reason"; the reason
paraphrases the notes, so that file stays on the machine as well. Each row
carries the two content hashes of its pair, so proposals from several queue
files can be told apart.

The rule for a partial correction is in the prompt: a note that corrects one
point of an older note that otherwise stands is contradiction, not updates.
"""

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from urllib.parse import urlparse

DEFAULT_URL = "http://127.0.0.1:11437/v1/chat/completions"
LABELS = ("updates", "contradiction", "entailment", "neutral")
# hand labels may use the four head classes; same mapping as export_band_pairs.py
FOUR2GOLD = {"changes": "updates", "ends": "updates",
             "repeats": "entailment", "unrelated": "neutral"}
MAX_CHARS = 3500  # per side of a pair
SYSTEM = (
    "You label pairs of notes from one person's memory store. OLDER "
    "was written before NEWER.\n"
    "Decide what NEWER means for OLDER and answer with exactly one "
    "label:\n"
    "\n"
    "updates: NEWER replaces OLDER as a whole. The state, decision "
    "or version that OLDER describes is no longer current because of "
    "what NEWER says, and nothing in OLDER needs to be kept. "
    "Example: a status note followed by a later status note on the "
    "same thing; a draft followed by its final version; a claim "
    "followed by a note saying the whole claim was wrong.\n"
    "contradiction: NEWER corrects or contradicts only a part of "
    "OLDER while the rest of OLDER still stands, or the two notes "
    "disagree and it is unclear which one is current. A human should "
    "look. Example: \"correction to finding 3 only, everything else "
    "stands\"; \"replaces parts of\".\n"
    "entailment: NEWER says the same thing as OLDER and adds nothing "
    "that changes it (repeat, translation, shorter restatement, a "
    "chunk of the same document).\n"
    "neutral: everything else. Different topics, different issues or "
    "pull requests, different dates of the same kind of report (two "
    "releases, two triage notes, two open-items lists on different "
    "subjects), a follow-up that continues the work without making "
    "OLDER wrong, a note that only mentions or adds to OLDER, "
    "transcript fragments.\n"
    "\n"
    "Same format or same template does not make an update. If in "
    "doubt between updates and neutral, answer neutral.\n"
    "Answer with one JSON object and nothing else: {\"label\": \"<one "
    "of updates|contradiction|entailment|neutral>\", \"reason\": \"<at "
    "most 20 words>\"}"
)


def is_loopback(url: str) -> bool:
    return urlparse(url).hostname in ("127.0.0.1", "localhost", "::1")


def opener_for(url: str) -> urllib.request.OpenerDirector:
    """An opener that ignores proxy settings for a loopback url.

    urllib sends a request to 127.0.0.1 through http_proxy when no_proxy is
    unset, and the body holds both notes.
    """
    if is_loopback(url):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def parse_answer(text: str) -> tuple[str, str]:
    """(label, reason) from the model's reply; INVALID when it is not one of LABELS."""
    try:
        answer = json.loads(text[text.find("{"):text.rfind("}") + 1])
        label = answer.get("label", "")
        reason = str(answer.get("reason", ""))[:200]
        return (label if label in LABELS else "INVALID"), reason
    except (ValueError, AttributeError):
        return "INVALID", str(text or "")[:200]


def ask(url: str, model: str, older: str, newer: str) -> tuple[str, str]:
    body = {
        "model": model, "temperature": 0, "max_tokens": 200,
        # some local servers stream when the field is absent
        "stream": False,
        # Qwen on oMLX thinks by default and then runs out of tokens before the answer
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"OLDER:\n{older[:MAX_CHARS]}\n\n"
                                        f"NEWER:\n{newer[:MAX_CHARS]}"},
        ],
    }
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with opener_for(url).open(request, timeout=300) as response:
        return parse_answer(json.load(response)["choices"][0]["message"]["content"])


def run_label(args: argparse.Namespace) -> None:
    if not is_loopback(args.url) and not args.allow_remote:
        sys.exit(f"{args.url} is not a loopback address and the pairs are private; "
                 "pass --allow-remote to send them there anyway")
    rows = []
    for path in args.pairs:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row.get("label") or args.all:
                    rows.append((path.rsplit("/", 1)[-1], row))
    rows = rows[:args.limit]
    with open(args.out, "w", encoding="utf-8") as fh:
        for n, (src, row) in enumerate(rows, 1):
            started = time.time()
            pred, reason = ask(args.url, args.model, row["older"], row["newer"])
            fh.write(json.dumps({"src": src, "rank": row.get("queue_rank"),
                                 "older_hash": row.get("older_hash"),
                                 "newer_hash": row.get("newer_hash"),
                                 "gold": row.get("label", ""), "pred": pred,
                                 "reason": reason}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{n}/{len(rows)} {src} {row.get('queue_rank')} {pred} "
                  f"{time.time() - started:.1f}s", flush=True)


def agreement(rows: list) -> tuple[int, Counter]:
    """Rows that agree, and the (gold, pred) counts."""
    return (sum(r["gold"] == r["pred"] for r in rows),
            Counter((r["gold"], r["pred"]) for r in rows))


def gold_rows(path: str) -> list:
    """The hand-labeled rows of a label output, with gold in the four LABELS."""
    with open(path, encoding="utf-8") as fh:
        rows = [{**r, "gold": FOUR2GOLD.get(r["gold"], r["gold"])}
                for r in map(json.loads, fh) if r["gold"]]
    unknown = sorted({r["gold"] for r in rows} - set(LABELS))
    if unknown:
        sys.exit(f"unknown hand labels in {path}: {', '.join(unknown)}")
    return rows


def run_agree(args: argparse.Namespace) -> None:
    rows = gold_rows(args.labeled)
    agree, counts = agreement(rows)
    columns = list(LABELS) + ["INVALID"]
    print(f"n {len(rows)} agree {agree}")
    print("gold x pred".ljust(15) + "".join(c[:7].rjust(9) for c in columns))
    for gold in LABELS:
        cells = (str(counts[(gold, c)]).rjust(9) for c in columns)
        print(gold.ljust(15) + "".join(cells))
    print("disagreements (src rank gold->pred):")
    for r in rows:
        if r["gold"] != r["pred"]:
            print(f"  {r['src']} {r['rank']} {r['gold']} -> {r['pred']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_label = sub.add_parser("label", help="propose a label per pair")
    p_label.add_argument("pairs", nargs="+", help="JSONL files in the export row shape")
    p_label.add_argument("--out", required=True, help="output JSONL path")
    p_label.add_argument("--model", required=True, help="model id the endpoint serves")
    p_label.add_argument("--url", default=DEFAULT_URL,
                         help="OpenAI-compatible chat endpoint "
                              f"(default {DEFAULT_URL})")
    p_label.add_argument("--allow-remote", action="store_true",
                         help="send the pair texts to an address that is not loopback")
    p_label.add_argument("--all", action="store_true",
                         help="also rows without a hand label "
                              "(default: labeled rows only)")
    p_label.add_argument("--limit", type=int, default=None, help="stop after N rows")
    p_label.set_defaults(run=run_label)
    p_agree = sub.add_parser(
        "agree", help="compare proposed labels with the hand labels")
    p_agree.add_argument("labeled", help="output of label, run on hand-labeled rows")
    p_agree.set_defaults(run=run_agree)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
