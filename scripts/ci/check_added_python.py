#!/usr/bin/env python3
"""Look for inline imports, debug code and raw log values in added Python lines.

A finding counts only if one of its lines was added since the merge base with
origin/main, committed or staged. Older findings in a touched file do not block.
The syntax tree decides, so code inside strings is ignored and a call may span
lines. The allowing comments are searched as plain text on the finding's lines.

Rules:
  imports  "import x" inside a function. "# inline import" on its line allows it.
           "from x import y" is left alone: it is how this code defers imports.
  debug    breakpoint(), an import of pdb, and in src/ also print() and pprint().
           "# debug" on a line of the call or import allows it.
  logging  logger.debug() to logger.critical() with an f-string among the
           positional arguments, when a value in it is not wrapped in
           _sanitize_log_value(). The sanitizer has to be the outermost call
           inside the braces; a slice of its result is fine.

claude-hooks/ is not checked. Runs as checks 5, 6 and 6.5 of
scripts/pr/pre_pr_check.sh. Standard library only.

Usage: check_added_python.py imports|debug|logging
Exit codes: 0 nothing found, 1 findings or wrong usage, 3 no origin/main to
compare with. Not 2, which Python itself returns when it cannot open a script.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator

from check_line_length import changed_lines, staged_diff

LOG_METHODS = {"debug", "info", "warning", "error", "critical"}
SANITIZER = "_sanitize_log_value"


def inline_imports(tree: ast.Module, path: str) -> Iterator[ast.stmt]:
    """Yield the "import x" statements inside functions."""
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from (n for n in ast.walk(function) if isinstance(n, ast.Import))


def _called_name(call: ast.Call) -> str:
    """Return the last part of the called name: "c" for a.b.c()."""
    return ast.unparse(call.func).split(".")[-1]


def _is_debug(node: ast.AST, calls: set[str]) -> bool:
    """Return whether the node calls one of the names or imports pdb."""
    if isinstance(node, ast.Call):
        return _called_name(node) in calls
    if isinstance(node, ast.Import):
        return any(alias.name == "pdb" for alias in node.names)
    return isinstance(node, ast.ImportFrom) and node.module == "pdb"


def debug_code(tree: ast.Module, path: str) -> Iterator[ast.AST]:
    """Yield debugger calls and imports, and in the library also prints."""
    calls = {"breakpoint"}
    if path.startswith("src/"):
        calls |= {"print", "pprint"}
    yield from (node for node in ast.walk(tree) if _is_debug(node, calls))


def _is_sanitized(node: ast.AST) -> bool:
    """Return whether the node is a sanitizer call, or a slice of one."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return isinstance(node, ast.Call) and _called_name(node) == SANITIZER


def _has_raw_value(node: ast.AST) -> bool:
    """Return whether an f-string in the node holds an unwrapped value."""
    if _is_sanitized(node):
        return False
    if isinstance(node, ast.FormattedValue):
        return not _is_sanitized(node.value)
    return any(_has_raw_value(child) for child in ast.iter_child_nodes(node))


def raw_log_values(tree: ast.Module, path: str) -> Iterator[ast.Call]:
    """Yield logger calls that put an unwrapped value into an f-string."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in LOG_METHODS
                and ast.unparse(node.func.value).endswith("logger")
                and any(_has_raw_value(arg) for arg in node.args)):
            yield node


Rule = Callable[[ast.Module, str], Iterator[ast.AST]]
# Rule name: (function, comment that allows a finding or None).
RULES: dict[str, tuple[Rule, str | None]] = {
    "imports": (inline_imports, "# inline import"),
    "debug": (debug_code, "# debug"),
    "logging": (raw_log_values, None),
}


def findings(rule: str, path: str, source: bytes, added: set[int]) -> list[str]:
    """Return "path:line: code" for every finding that has an added line."""
    find, marker = RULES[rule]
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"{path}:{error.lineno}: does not parse"]
    lines = source.decode("utf-8", errors="replace").split("\n")
    found = {}  # by line: a nested function is walked twice
    for node in find(tree, path):
        text = "\n".join(lines[node.lineno - 1:node.end_lineno])
        if added.isdisjoint(range(node.lineno, node.end_lineno + 1)):
            continue
        if marker is None or marker not in text:
            found[node.lineno] = lines[node.lineno - 1].strip()
    return [f"{path}:{number}: {text}" for number, text in sorted(found.items())]


def _added_lines(diff: str) -> dict[str, set[int]]:
    """Return the added line numbers of every checked file."""
    added = defaultdict(set)
    for path, number, _ in changed_lines(diff)[0]:
        if not path.startswith("claude-hooks/"):
            added[path].add(number)
    return added


def main(argv: list[str]) -> int:
    """Print the findings of one rule and return the exit code."""
    if len(argv) != 1 or argv[0] not in RULES:
        print(f"Usage: check_added_python.py {'|'.join(RULES)}")
        return 1
    diff = staged_diff()
    if diff is None:
        print("No merge base with origin/main")
        return 3
    found = []
    for path, numbers in _added_lines(diff).items():
        source = subprocess.run(["git", "show", f":{path}"], capture_output=True,
                                check=True).stdout
        found += findings(argv[0], path, source, numbers)
    for item in found:
        print(f"BAD {item}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
