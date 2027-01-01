"""Rules ONNX Runtime sets for using an inference session."""

import threading
from contextlib import AbstractContextManager, nullcontext
from typing import Any

DIRECTML_PROVIDER = "DmlExecutionProvider"


def run_guard(session: Any) -> AbstractContextManager[Any]:
    """Return the context manager to hold during each ``run()`` of this session.

    Only one thread at a time may call ``run()`` on a DirectML session, so it gets a
    lock. Other providers allow concurrent calls and get a guard that does nothing.
    https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
    """
    if DIRECTML_PROVIDER in session.get_providers():
        return threading.Lock()
    return nullcontext()
