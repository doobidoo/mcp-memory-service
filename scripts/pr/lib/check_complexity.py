"""Check the Radon cyclomatic complexity budget on staged or committed changes."""

import argparse
import ast
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator

try:
    from radon.complexity import cc_visit_ast
except ImportError:
    sys.exit("Radon is required. Install dev dependencies with pip install -e '.[dev]'.")

LIMIT = 8


def changed_blobs(revisions: list[str]) -> Iterator[tuple[str, str, str]]:
    """Yield the path and both blob IDs, preserving Git's rename detection."""
    raw = subprocess.check_output([
        "git", "diff", "--raw", "-z", "--no-abbrev", "-M", "--diff-filter=AMRT",
        *revisions, "--", "*.py",
    ])
    records = iter(raw.split(b"\0")[:-1])
    for header in records:
        old_mode, mode, old, new, status = header.decode().split()
        path = next(records)
        if status.startswith("R"):
            path = next(records)
        if mode.startswith("100") and old != new:
            yield os.fsdecode(path), old if old_mode.startswith(":100") else "", new


def functions(node: ast.AST, prefix: str = "") -> Iterator[tuple[str, int, int]]:
    """Include methods and closures, keeping their enclosing scopes distinct."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        name = prefix + node.name
        if not isinstance(node, ast.ClassDef):
            yield name, node.lineno, cc_visit_ast(node)[0].complexity
        prefix = name + "."
    for child in ast.iter_child_nodes(node):
        yield from functions(child, prefix)


def scores(blob: str, path: str) -> dict[tuple[str, int], tuple[int, int]]:
    """Index by qualified name and occurrence (e.g. property getter and setter)."""
    if not blob:
        return {}
    source = subprocess.check_output(["git", "cat-file", "blob", blob])
    seen = Counter()
    result = {}
    for name, line, score in functions(ast.parse(source, filename=path)):
        seen[name] += 1
        result[name, seen[name]] = line, score
    return result


def check(revisions: list[str]) -> int:
    """Fail only on a new violation or an increase above the inherited score."""
    failed = False
    for path, old, new in changed_blobs(revisions):
        baseline = scores(old, path)
        for key, (line, score) in scores(new, path).items():
            limit = max(LIMIT, baseline.get(key, (0, 0))[1])
            if score > limit:
                print(
                    f"{path!a}:{line}: {key[0]} has complexity {score} (limit {limit})"
                )
                failed = True
    if not failed:
        print("Cyclomatic complexity (Radon): OK")
    return int(failed)


def main() -> int:
    """Compare HEAD with the index or compare a base commit with a given head."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--base")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()
    try:
        return check(["--cached"] if args.staged else [args.base, args.head])
    except (subprocess.CalledProcessError, SyntaxError) as error:
        print(f"Cannot check complexity: {str(error)!a}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
