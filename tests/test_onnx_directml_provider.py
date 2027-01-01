"""DirectML is selected under its registered name, and runs one call at a time (#2589).

CI has no DirectML device, so only the list of installed providers and the ONNX
Runtime session are replaced. Loading, tokenizing and threading are the real code.
"""

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

from mcp_memory_service.embeddings.onnx_embeddings import (
    ONNXEmbeddingModel,
    _get_preferred_providers,
)
from mcp_memory_service.quality.onnx_ranker import ONNXRankerModel

CPU = "CPUExecutionProvider"
DIRECTML = "DmlExecutionProvider"


@pytest.fixture
def directml_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The name must be one ONNX Runtime knows, or these tests could repeat the bug.
    assert DIRECTML in ort.get_all_providers()
    monkeypatch.delenv("MCP_MEMORY_ONNX_PROVIDERS", raising=False)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [DIRECTML, CPU])


def test_embeddings_prefer_directml(directml_installed: None) -> None:
    assert _get_preferred_providers() == [DIRECTML, CPU]


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("auto", [DIRECTML, CPU]),
        ("directml", [DIRECTML, CPU]),
        ("cpu", [CPU]),
        ("cuda", [CPU]),
    ],
)
def test_quality_ranker_selects_directml(
    directml_installed: None, device: str, expected: list[str]
) -> None:
    # Skip __init__, which needs the exported model on disk.
    ranker = ONNXRankerModel.__new__(ONNXRankerModel)
    assert ranker._detect_providers(device) == expected


class MeetingSession:
    """Session whose run() waits for a second caller, and counts how many are inside."""

    def __init__(self, *args: object, providers: list[str], **kwargs: object) -> None:
        self._providers = providers
        self._count_lock = threading.Lock()
        self._active = 0
        self.most_at_once = 0
        self.calls = 0
        self._meeting = threading.Barrier(2)

    def get_providers(self) -> list[str]:
        return self._providers

    def get_inputs(self) -> list[SimpleNamespace]:
        names = ("input_ids", "attention_mask", "token_type_ids")
        return [SimpleNamespace(name=name) for name in names]

    def run(self, _names: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        with self._count_lock:
            self.calls += 1
            self._active += 1
            self.most_at_once = max(self.most_at_once, self._active)
        try:
            self._meeting.wait(timeout=1)
        except threading.BrokenBarrierError:
            pass  # Nobody else came in: the calls take turns.
        with self._count_lock:
            self._active -= 1
        batch, sequence = feed["input_ids"].shape
        return [np.zeros(self.output_shape(batch, sequence), dtype=np.float32)]

    @staticmethod
    def output_shape(batch: int, sequence: int) -> tuple[int, ...]:
        return (batch, 3)


class MeetingEmbeddingSession(MeetingSession):
    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(shape=["batch", "sequence", 2])]

    @staticmethod
    def output_shape(batch: int, sequence: int) -> tuple[int, ...]:
        return (batch, sequence, 2)


def _write_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").touch()
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "text": 1}, "[UNK]")
    )
    tokenizer.save(str(model_dir / "tokenizer.json"))


def _most_at_once(session: MeetingSession, call: Callable[[], object]) -> int:
    with ThreadPoolExecutor(max_workers=2) as pool:
        for done in [pool.submit(call) for _ in range(2)]:
            done.result(timeout=30)
    assert session.calls == 2
    return session.most_at_once


one_at_a_time_only_on_directml = pytest.mark.parametrize(
    ("providers", "expected"), [([DIRECTML, CPU], 1), ([CPU], 2)]
)


@one_at_a_time_only_on_directml
def test_embedding_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    providers: list[str],
    expected: int,
) -> None:
    _write_model(tmp_path / "onnx")
    monkeypatch.setattr(ONNXEmbeddingModel, "DOWNLOAD_PATH", tmp_path)
    monkeypatch.setattr(ort, "InferenceSession", MeetingEmbeddingSession)
    model = ONNXEmbeddingModel(preferred_providers=providers)
    assert _most_at_once(model._model, lambda: model.encode(["text"])) == expected


@one_at_a_time_only_on_directml
@pytest.mark.parametrize(
    "model_name", ["nvidia-quality-classifier-deberta", "ms-marco-MiniLM-L-6-v2"]
)
@pytest.mark.parametrize("batch", [False, True])
def test_quality_ranker_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    providers: list[str],
    expected: int,
    model_name: str,
    batch: bool,
) -> None:
    _write_model(tmp_path / model_name)
    monkeypatch.setenv("MCP_QUALITY_ONNX_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(ort, "InferenceSession", MeetingSession)
    ranker = ONNXRankerModel(model_name, preferred_providers=providers)

    def score() -> object:
        if batch:
            return ranker.score_quality_batch([("text", "text"), ("text", "text")])
        return ranker.score_quality("text", "text")

    assert _most_at_once(ranker._model, score) == expected
