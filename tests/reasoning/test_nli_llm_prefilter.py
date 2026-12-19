"""The local-model pre-filter for labeling queues (#1460), without a model."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] / "scripts" / "nli"
          / "llm_prefilter.py")

_spec = importlib.util.spec_from_file_location("llm_prefilter", SCRIPT)
prefilter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prefilter)


def test_parse_answer_takes_the_json_object_out_of_the_reply():
    reply = 'Sure. {"label": "updates", "reason": "later status"} done'
    assert prefilter.parse_answer(reply) == ("updates", "later status")


@pytest.mark.parametrize("reply", ['{"label": "replaces"}', "no json at all", "[1, 2]"])
def test_parse_answer_marks_anything_else_invalid(reply):
    assert prefilter.parse_answer(reply)[0] == "INVALID"


def test_label_refuses_an_address_that_is_not_loopback(tmp_path):
    args = SimpleNamespace(url="https://api.example.com/v1/chat/completions",
                           allow_remote=False, pairs=[], out=str(tmp_path / "o.jsonl"),
                           model="m", all=False, limit=None)
    with pytest.raises(SystemExit, match="not a loopback address"):
        prefilter.run_label(args)
    assert not (tmp_path / "o.jsonl").exists()
    assert prefilter.is_loopback(prefilter.DEFAULT_URL)


def test_agreement_counts_gold_against_pred():
    rows = [{"gold": "updates", "pred": "updates"}, {"gold": "neutral", "pred": "updates"}]
    agree, counts = prefilter.agreement(rows)
    assert agree == 1 and counts[("neutral", "updates")] == 1
