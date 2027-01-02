"""Files behind the dashboard's Ask tab: WebLLM and one language model.

Nothing here is part of the package. ``memory ask-install`` downloads the files
listed in ask_model.json, each pinned to a fixed revision and a SHA-256, and the
HTTP server then serves them itself. The browser never has to contact another host.
"""

import hashlib
import json
import os
import ssl
import urllib.request
from collections.abc import Callable
from pathlib import Path

import certifi

from .config.base import BASE_DIR

MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
MODEL_DIR = Path(BASE_DIR) / "ask-model"
# These run in the dashboard's origin, so their content is checked on every start.
CODE_SUFFIXES = (".js", ".wasm")


def size_gb() -> float:
    """Size of all files in gigabytes, one decimal."""
    return round(sum(entry["size"] for entry in MANIFEST["files"]) / 1e9, 1)


def _has_size(entry: dict) -> bool:
    path = MODEL_DIR / entry["path"]
    return path.is_file() and path.stat().st_size == entry["size"]


def _has_checksum(entry: dict) -> bool:
    with open(MODEL_DIR / entry["path"], "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == entry["sha256"]


def is_installed() -> bool:
    """True when every file is complete and the code files are the pinned ones."""
    return all(
        _has_size(entry)
        and (not entry["path"].endswith(CODE_SUFFIXES) or _has_checksum(entry))
        for entry in MANIFEST["files"]
    )


def _download(entry: dict, context: ssl.SSLContext) -> None:
    """Fetch one file and move it into place only when its checksum matches."""
    target = MODEL_DIR / entry["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    try:
        with (
            urllib.request.urlopen(entry["url"], timeout=60, context=context) as source,
            open(part, "wb") as file,
        ):
            while chunk := source.read(1 << 20):
                digest.update(chunk)
                file.write(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for {entry['path']}")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def install(report: Callable[[str], None] = lambda _line: None) -> None:
    """Download the files that are missing or damaged."""
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    total = len(MANIFEST["files"])
    for number, entry in enumerate(MANIFEST["files"], start=1):
        if _has_size(entry) and _has_checksum(entry):
            continue
        report(f"[{number}/{total}] {entry['path']} ({entry['size'] / 1e6:.1f} MB)")
        _download(entry, context)
