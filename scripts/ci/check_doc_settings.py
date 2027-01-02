#!/usr/bin/env python3
"""Check the settings documented in tracked Markdown files against the code.

Two checks, both offline:

1. Unknown names. Every MCP_* and CLOUDFLARE_* variable a document mentions must
   occur in a code or config file. A setting nothing reads does nothing, however
   convincing its description is.
2. Wrong defaults. Where a document states a default, it must match the literal
   default in src/. Three forms are recognised: a table with a "Default" column,
   "`NAME` ... default `value`" in prose, and "NAME=value  # default".

Defaults the code computes (paths, per-OS values) or leaves empty are not
compared. Historical documents are skipped, see EXCLUDED.

Standard library only, so it runs on a bare runner with no install step. Runs on
every pull request (.github/workflows/links.yml) and as check 6.12 of
scripts/pr/pre_pr_check.sh.

Exit codes: 0 no findings, 1 findings.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Records of what was true at the time; they are not maintained.
EXCLUDED = re.compile(
    r"(^|/)archive/|^CHANGELOG|^changelog\.d/"
    r"|^docs/(adr|benchmarks|plans|rfc|superpowers|specs)/|^specs/"
)
CODE_FILES = ("*.py", "*.js", "*.mjs", "*.ts", "*.sh", "*.ps1", "*.bat", "*.yml",
              "*.yaml", "*.json", "*.toml", "*Dockerfile*")
# Names a document mentions on purpose although no code reads them.
ALLOWED_UNKNOWN = {
    "MCP_MEMORY": "prefix used with grep",
    "MCP_TEST_ALLOW_CLOUD_BACKEND": "read by tests/conftest.py",
    "MCP_TIMEOUT": "read by Claude Code, not by this project",
    "CLOUDFLARE_EMBEDDING_SOURCE": "planned in #1113, remove once it is read",
    # Listed as deprecated or unused in docs/integrations/multi-client.md.
    "MCP_MEMORY_HTTP_HOST": "deprecated",
    "MCP_MEMORY_HTTP_PORT": "deprecated",
    "MCP_MEMORY_ENABLE_WAL": "deprecated",
    "MCP_MEMORY_ENABLE_SSE": "deprecated",
    "MCP_MEMORY_MULTI_CLIENT": "deprecated",
    "MCP_MEMORY_MAX_CLIENTS": "deprecated",
}

NAME = r"(?:MCP|CLOUDFLARE)_[A-Z0-9_]*[A-Z0-9]"
NAME_RE = re.compile(rf"\b{NAME}\b(?!_)")
TABLE_NAME = re.compile(rf"^`({NAME})`$")
# The lazy gap must not cross another setting, or its default gets the wrong owner.
PROSE = re.compile(
    rf"`({NAME})`(?:(?!`{NAME}`).){{0,160}}?"
    r"\bdefaults?(?: to| is)?:?\s+`([^`]+)`", re.I)
ASSIGNMENT = re.compile(
    rf"^\s*(?:#\s*)?(?:export\s+|-\s+)?({NAME})=(\S+)"
    r"\s+#\s*default\b(?::\s*([^\s,;)]+))?", re.I)
COMPUTED = object()
BOOLEANS = {"true": "true", "1": "true", "yes": "true", "on": "true",
            "false": "false", "0": "false", "no": "false", "off": "false"}


def tracked(*patterns: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--", *patterns], cwd=REPO_ROOT,
                         capture_output=True, text=True, check=True).stdout
    return out.splitlines()


def read(path: str) -> str:
    """Contents of a tracked file, or "" if it was deleted but not yet staged."""
    try:
        return (REPO_ROOT / path).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _literal(node: ast.AST, constants: dict[str, ast.AST]) -> object:
    """Value of a literal, a module constant or simple arithmetic, else None."""
    if isinstance(node, ast.Name) and node.id in constants:
        node = constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = _literal(node.left, constants), _literal(node.right, constants)
        numbers = all(isinstance(v, (int, float)) for v in (left, right))
        return left * right if numbers else None
    return node.value if isinstance(node, ast.Constant) else None


def _default_argument(call: ast.Call) -> ast.AST | None:
    if len(call.args) > 1:
        return call.args[1]
    return next((k.value for k in call.keywords if k.arg == "default"), None)


def _setting_name(node: ast.AST) -> str | None:
    """Name of the setting a call reads through its first argument, if any."""
    if not isinstance(node, ast.Call) or not node.args:
        return None
    first = node.args[0]
    name = first.value if isinstance(first, ast.Constant) else None
    return name if isinstance(name, str) and NAME_RE.fullmatch(name) else None


def _module_constants(tree: ast.Module) -> dict[str, ast.AST]:
    return {t.id: n.value for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name)}


def _reads(source: str) -> Iterator[tuple[str, object]]:
    """Yield (setting, literal default) for every read, COMPUTED if it is no literal."""
    tree = ast.parse(source)
    constants = _module_constants(tree)
    for node in ast.walk(tree):
        name = _setting_name(node)
        argument = _default_argument(node) if name else None
        if argument is None:
            continue
        value = _literal(argument, constants)
        is_literal = value is not None or isinstance(argument, ast.Constant)
        yield name, value if is_literal else COMPUTED


def code_defaults(sources: list[str]) -> dict[str, set[str]]:
    """Map each setting to its literal defaults.

    A setting read with a computed default anywhere is left out: the literal seen
    elsewhere would not be the whole truth.
    """
    found: dict[str, set[object]] = {}
    for source in sources:
        for name, value in _reads(source):
            found.setdefault(name, set()).add(value)
    stated = {k: v - {None, ""} for k, v in found.items() if COMPUTED not in v}
    return {k: {str(value) for value in v} for k, v in stated.items() if v}


def _number(value: str) -> float | None:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def matches(documented: str, actual: str) -> bool:
    """Compare a documented default with the code's, by the type of the latter."""
    documented = documented.strip().strip("\"'")
    if actual.lower() in ("true", "false"):
        return BOOLEANS.get(documented.lower()) == actual.lower()
    number = _number(actual)
    if number is not None:
        return _number(documented) == number
    return documented == actual


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _table_default(cells: list[str], column: int | None) -> tuple[str, str] | None:
    if column is None or len(cells) <= column:
        return None
    name = TABLE_NAME.match(cells[0])
    value = re.match(r"`([^`]+)`", cells[column])
    return (name[1], value[1]) if name and value else None


def _text_defaults(line: str) -> list[tuple[str, str]]:
    found = [(m[1], m[2]) for m in PROSE.finditer(line)]
    assignment = ASSIGNMENT.match(line)
    if assignment:
        found.append((assignment[1], assignment[3] or assignment[2]))
    return found


def documented_defaults(text: str) -> list[tuple[int, str, str]]:
    """Return (line, setting, default) for every default the text states."""
    found = []
    column = None
    for number, line in enumerate(text.splitlines(), 1):
        row = None
        if line.lstrip().startswith("|"):
            cells = _cells(line)
            headers = [c.lower() for c in cells]
            column = headers.index("default") if "default" in headers else column
            row = _table_default(cells, column)
        else:
            column = None
        found += [(number, *d) for d in ([row] if row else _text_defaults(line))]
    return found


def _unknown_names(text: str, known: set[str]) -> list[tuple[int, str]]:
    return [(number, name) for number, line in enumerate(text.splitlines(), 1)
            for name in sorted(set(NAME_RE.findall(line)) - known)]


def check(documents: dict[str, str], known: set[str],
          defaults: dict[str, set[str]]) -> list[str]:
    known = known | set(ALLOWED_UNKNOWN)
    findings = []
    for path, text in documents.items():
        findings += [f"{path}:{number}: no code reads {name}"
                     for number, name in _unknown_names(text, known)]
        for number, name, value in documented_defaults(text):
            actual = defaults.get(name)
            if actual and not any(matches(value, a) for a in actual):
                findings.append(f"{path}:{number}: {name} defaults to "
                                f"{' or '.join(sorted(actual))}, not {value}")
    return findings


def main() -> int:
    documents = {f: read(f) for f in tracked("*.md") if not EXCLUDED.search(f)}
    known = set()
    for path in tracked(*CODE_FILES):
        if not path.startswith("tests/"):
            known.update(NAME_RE.findall(read(path)))
    defaults = code_defaults([read(f) for f in tracked("src/*.py")])
    findings = check(documents, known, defaults)
    for finding in findings:
        print(f"WRONG  {finding}")
    print(f"Documented settings: {len(documents)} files, "
          f"{len(defaults)} known defaults, {len(findings)} wrong")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
