"""Quality scoring system for memory evaluation."""
from typing import TYPE_CHECKING

from ..offline_mode import setup_offline_mode

# At server startup, so that MCP_MEMORY_OFFLINE and the cache paths are set before
# anything imports huggingface_hub. onnx_ranker, which needs them, loads later.
setup_offline_mode()

from .scorer import QualityScorer
from .ai_evaluator import QualityEvaluator
from .implicit_signals import ImplicitSignalsEvaluator
from .config import QualityConfig

if TYPE_CHECKING:
    from .onnx_ranker import ONNXRankerModel

__all__ = [
    'QualityScorer',
    'ONNXRankerModel',
    'QualityEvaluator',
    'ImplicitSignalsEvaluator',
    'QualityConfig'
]


def __getattr__(name: str) -> type:
    # onnx_ranker imports torch and transformers, so it loads on first access:
    # the server imports this package at startup (#2242).
    if name == 'ONNXRankerModel':
        from .onnx_ranker import ONNXRankerModel  # inline import: pulls in torch (#2242)
        return ONNXRankerModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
