"""Entry point to the local ONNX ranker that does not import it up front.

``onnx_ranker`` imports torch and transformers at module level, which takes
seconds. The server imports the quality package at startup, and most setups never
load the ranker, so its users go through this function instead (#2242).
"""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .onnx_ranker import ONNXRankerModel


def get_onnx_ranker_model(
    model_name: Optional[str] = None, device: str = "auto"
) -> Optional["ONNXRankerModel"]:
    """Import ``onnx_ranker`` and hand over to its loader."""
    from . import onnx_ranker  # inline import: pulls in torch (#2242)
    return onnx_ranker.get_onnx_ranker_model(model_name=model_name, device=device)
