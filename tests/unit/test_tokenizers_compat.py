"""Guard the ONNX tokenizer API used by the embedding backend (#2277)."""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize("extra", ["sqlite", "ml", "nli"])
def test_tokenizers_compatibility(extra: str) -> None:
    """Allow the known working release and exclude the incompatible 1.x API."""
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    requirements = map(Requirement, project["optional-dependencies"][extra])
    versions = next(req.specifier for req in requirements if req.name == "tokenizers")
    assert "0.22.2" in versions
    assert "1.0.0" not in versions
    assert "1.1.0" not in versions
