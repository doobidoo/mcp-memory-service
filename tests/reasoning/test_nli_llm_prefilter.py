"""The local-model pre-filter for labeling queues (#1460), without a model."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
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


@pytest.mark.parametrize(
    "reply", ['{"label": "replaces"}', "no json at all", "[1, 2]", None])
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


class _Chat(BaseHTTPRequestHandler):
    """Answers every chat request with the label updates."""

    requests = []

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        type(self).requests.append(json.loads(self.rfile.read(length)))
        content = '{"label": "updates", "reason": "r"}'
        reply = {"choices": [{"message": {"content": content}}]}
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def chat_url():
    server = HTTPServer(("127.0.0.1", 0), _Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    server.shutdown()
    server.server_close()


def _queue_file(directory):
    """A one-row queue named queue.jsonl, with hashes that carry the directory name."""
    directory.mkdir()
    row = {"queue_rank": 1, "older": "o", "newer": "n", "label": "",
           "older_hash": f"old-{directory.name}", "newer_hash": f"new-{directory.name}"}
    (directory / "queue.jsonl").write_text(json.dumps(row) + "\n")
    return str(directory / "queue.jsonl")


def test_loopback_request_does_not_go_through_the_proxy(chat_url, monkeypatch):
    # a proxy nothing listens on: a request that goes through it fails
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    assert prefilter.ask(chat_url, "m", "o", "n") == ("updates", "r")


def test_request_asks_for_one_reply_and_not_a_stream(chat_url):
    prefilter.ask(chat_url, "m", "o", "n")
    assert _Chat.requests[-1]["stream"] is False


def test_label_names_each_pair_by_its_hashes(chat_url, tmp_path):
    out = tmp_path / "proposed.jsonl"
    files = [_queue_file(tmp_path / "a"), _queue_file(tmp_path / "b")]
    args = SimpleNamespace(url=chat_url, allow_remote=False, out=str(out), model="m",
                           pairs=files, all=True, limit=None)
    prefilter.run_label(args)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["older_hash"], r["newer_hash"], r["pred"]) for r in rows] == [
        ("old-a", "new-a", "updates"), ("old-b", "new-b", "updates")]


def _proposals(tmp_path, golds):
    path = tmp_path / "calib.jsonl"
    path.write_text("".join(
        json.dumps({"src": "q.jsonl", "rank": n, "gold": gold, "pred": pred}) + "\n"
        for n, (gold, pred) in enumerate(golds, 1)))
    return SimpleNamespace(labeled=str(path))


def test_agree_reads_hand_labels_in_the_four_head_classes(tmp_path, capsys):
    prefilter.run_agree(_proposals(tmp_path, [
        ("changes", "updates"), ("ends", "updates"), ("repeats", "entailment"),
        ("unrelated", "neutral"), ("contradiction", "neutral")]))
    assert "n 5 agree 4" in capsys.readouterr().out


def test_agree_refuses_a_hand_label_it_does_not_know(tmp_path):
    with pytest.raises(SystemExit, match="unknown hand labels.*replaces"):
        prefilter.run_agree(_proposals(tmp_path, [("replaces", "updates")]))


def test_agreement_counts_gold_against_pred():
    rows = [{"gold": "updates", "pred": "updates"},
            {"gold": "neutral", "pred": "updates"}]
    agree, counts = prefilter.agreement(rows)
    assert agree == 1 and counts[("neutral", "updates")] == 1
