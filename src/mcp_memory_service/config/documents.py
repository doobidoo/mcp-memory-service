"""Document processing configuration — LlamaParse, chunking."""
import os
import logging
from typing import Optional, Tuple

from .base import safe_get_int_env

logger = logging.getLogger(__name__)

# =============================================================================
# Document Processing Configuration (Semtools Integration)
# =============================================================================

# Semtools configuration for enhanced document parsing
# LlamaParse API key for advanced OCR and table extraction
LLAMAPARSE_API_KEY = os.getenv('LLAMAPARSE_API_KEY', None)

# Document chunking configuration
DEFAULT_DOCUMENT_CHUNK_SIZE = 1000
DEFAULT_DOCUMENT_CHUNK_OVERLAP = 200
MIN_DOCUMENT_CHUNK_SIZE = 100
MAX_DOCUMENT_CHUNK_SIZE = 10000
MIN_DOCUMENT_CHUNK_OVERLAP = 0
MAX_DOCUMENT_CHUNK_OVERLAP = 1000

DOCUMENT_CHUNK_SIZE = safe_get_int_env(
    "MCP_DOCUMENT_CHUNK_SIZE",
    DEFAULT_DOCUMENT_CHUNK_SIZE,
    min_value=MIN_DOCUMENT_CHUNK_SIZE,
    max_value=MAX_DOCUMENT_CHUNK_SIZE,
)
DOCUMENT_CHUNK_OVERLAP = safe_get_int_env(
    "MCP_DOCUMENT_CHUNK_OVERLAP",
    DEFAULT_DOCUMENT_CHUNK_OVERLAP,
    min_value=MIN_DOCUMENT_CHUNK_OVERLAP,
    max_value=MAX_DOCUMENT_CHUNK_OVERLAP,
)


def _validate_explicit_chunk_value(
    name: str, value: Optional[int], minimum: int, maximum: int
) -> None:
    """Validate one explicitly supplied chunking value."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")


def resolve_document_chunk_settings(
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Tuple[int, int]:
    """Resolve chunk settings independently for size and overlap.

    An explicit value wins for its own setting, including an explicit
    overlap of zero. An omitted value falls back to the corresponding
    ``MCP_DOCUMENT_CHUNK_*`` environment setting, which itself defaults to
    1000/200. Explicit values use the same bounds as the environment
    settings, and the resolved overlap must be smaller than the resolved
    chunk size.

    Args:
        chunk_size: Explicit chunk size, or ``None`` to use configuration.
        chunk_overlap: Explicit chunk overlap, or ``None`` to use
            configuration.

    Returns:
        The resolved ``(chunk_size, chunk_overlap)`` pair.

    Raises:
        ValueError: If an explicit value is not an integer in bounds, or if
            the resolved overlap is not smaller than the resolved size.
    """
    _validate_explicit_chunk_value(
        "chunk_size",
        chunk_size,
        MIN_DOCUMENT_CHUNK_SIZE,
        MAX_DOCUMENT_CHUNK_SIZE,
    )
    _validate_explicit_chunk_value(
        "chunk_overlap",
        chunk_overlap,
        MIN_DOCUMENT_CHUNK_OVERLAP,
        MAX_DOCUMENT_CHUNK_OVERLAP,
    )

    resolved_size = DOCUMENT_CHUNK_SIZE if chunk_size is None else chunk_size
    resolved_overlap = (
        DOCUMENT_CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    )
    if resolved_overlap >= resolved_size:
        raise ValueError(
            f"chunk_overlap ({resolved_overlap}) must be smaller than "
            f"chunk_size ({resolved_size}); use a smaller chunk_overlap "
            "or a larger chunk_size"
        )
    return resolved_size, resolved_overlap

# Log semtools configuration
if LLAMAPARSE_API_KEY:
    logger.info("LlamaParse API key configured - enhanced document parsing available")
else:
    logger.debug("LlamaParse API key not set - semtools will use basic parsing mode")

logger.info("Document chunking: size=%d, overlap=%d", DOCUMENT_CHUNK_SIZE, DOCUMENT_CHUNK_OVERLAP)

# =============================================================================
# End Document Processing Configuration
# =============================================================================
