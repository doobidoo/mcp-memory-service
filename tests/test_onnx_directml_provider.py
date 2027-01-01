"""DirectML is named ``DmlExecutionProvider`` by ONNX Runtime, so that is the name both paths look for.

The name the code used, ``DirectMLExecutionProvider``, is not one ONNX Runtime knows, so a Windows
machine with ``onnxruntime-directml`` installed fell through to the CPU without a warning.
"""

import pytest


class _Ort:
    """The part of ``onnxruntime`` that both modules use."""

    def __init__(self, providers):
        self._providers = providers

    def get_available_providers(self):
        return self._providers


def _modules():
    from mcp_memory_service.embeddings import onnx_embeddings
    from mcp_memory_service.quality import onnx_ranker

    return onnx_embeddings, onnx_ranker


def test_embeddings_prefer_directml_when_onnxruntime_has_it(monkeypatch):
    onnx_embeddings, _ = _modules()
    monkeypatch.setattr(onnx_embeddings, "ort", _Ort(["DmlExecutionProvider", "CPUExecutionProvider"]), raising=False)
    monkeypatch.delenv("MCP_MEMORY_ONNX_PROVIDERS", raising=False)

    assert onnx_embeddings._get_preferred_providers() == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_quality_scoring_picks_directml_for_auto_and_for_the_directml_device(monkeypatch):
    _, onnx_ranker = _modules()
    monkeypatch.setattr(onnx_ranker, "ort", _Ort(["DmlExecutionProvider", "CPUExecutionProvider"]), raising=False)
    ranker = onnx_ranker.ONNXRankerModel.__new__(onnx_ranker.ONNXRankerModel)

    assert ranker._detect_providers("auto") == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert ranker._detect_providers("directml") == ["DmlExecutionProvider", "CPUExecutionProvider"]
    # No CUDA on that machine, so only the CPU is left.
    assert ranker._detect_providers("cuda") == ["CPUExecutionProvider"]


def test_the_name_is_the_one_onnxruntime_lists():
    ort = pytest.importorskip("onnxruntime")
    providers = ort.get_all_providers()

    assert "DmlExecutionProvider" in providers
    assert "DirectMLExecutionProvider" not in providers
