#!/usr/bin/env python3
"""Check that added Python lines stay within the 88 characters of AGENTS.md.

The tree has thousands of older, longer lines, so only lines added since the
merge base with origin/main count, committed or staged. A long line that was
only moved is not reported. End a line that cannot be wrapped, such as a long
URL, with "# noqa: E501".

Runs as check 6.13 of scripts/pr/pre_pr_check.sh. Standard library only.

Exit codes: 0 no long lines, 1 long lines found, 2 no origin/main to compare with.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter

LIMIT = 88
HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _hunk_sizes(hunk: re.Match) -> tuple[int, int]:
    """Return how many removed and added lines follow a hunk header."""
    return int(hunk[1] or 1), int(hunk[3] or 1)


def changed_lines(diff: str) -> tuple[list[tuple[str, int, str]], Counter[str]]:
    """Return added lines as (path, line number, text) and the removed texts.

    Expects a diff without context lines. Hunk sizes decide what is content, so
    an added line that looks like a diff header is still read as a line.
    """
    added: list[tuple[str, int, str]] = []
    removed: Counter[str] = Counter()
    # "\ No newline at end of file" is not counted in the hunk sizes.
    lines = [line for line in diff.split("\n") if not line.startswith("\\")]
    path, i = "", 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/").rstrip("\t")
        elif hunk := HUNK.match(line):
            old, new = _hunk_sizes(hunk)
            removed.update(text[1:].strip() for text in lines[i:i + old])
            i += old
            added += [(path, int(hunk[2]) + n, text[1:].rstrip("\r"))
                      for n, text in enumerate(lines[i:i + new])]
            i += new
    return added, removed


def long_lines(diff: str) -> list[str]:
    """Return "path:line: length" for every added line over the limit."""
    added, removed = changed_lines(diff)
    found = []
    for path, number, text in added:
        if len(text) <= LIMIT or text.endswith("# noqa: E501"):
            continue
        if removed[text.strip()]:
            removed[text.strip()] -= 1  # moved; a further copy is a new line
            continue
        found.append(f"{path}:{number}: {len(text)} characters")
    return found


def staged_diff(fallback: str | None = None) -> str | None:
    """Diff of the index against the merge base with origin/main.

    Without a merge base, compare with the fallback commit, or return None.
    """
    base = subprocess.run(["git", "merge-base", "HEAD", "origin/main"],
                          capture_output=True, text=True).stdout.strip() or fallback
    if not base:
        return None
    # The flags override user settings that would change the format.
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", "diff", "--cached", "-U0",
         "--inter-hunk-context=0", "--no-color", "--no-ext-diff",
         "--src-prefix=a/", "--dst-prefix=b/", base, "--", ":(top)*.py"],
        capture_output=True, check=True,
    ).stdout.decode("utf-8", errors="replace")


def main() -> int:
    """Print the long lines and return the exit code."""
    diff = staged_diff()
    if diff is None:
        print("No merge base with origin/main")
        return 2
    found = long_lines(diff)
    for item in found:
        print(f"LONG {item}")
    print(f"Added Python lines over {LIMIT} characters: {len(found)}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
