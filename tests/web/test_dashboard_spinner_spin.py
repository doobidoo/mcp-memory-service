"""Ordinary spinners rotate in place; the search button keeps its own animation.

``style.css`` used to define ``@keyframes spin`` twice. The later block is the
one the search filter button needs, ``translate(-50%, -50%) rotate(...)``, and
it replaced the rotation-only animation. Every other spinner then drifted
up-left by half its size and snapped back (#2167).
"""

import re
from pathlib import Path

CSS = re.sub(
    r"/\*.*?\*/",
    "",
    (
        Path(__file__).parents[2]
        / "src"
        / "mcp_memory_service"
        / "web"
        / "static"
        / "style.css"
    ).read_text(encoding="utf-8"),
    flags=re.DOTALL,
)

ORDINARY_SPINNERS = (".loading-spinner", ".action-spinner", ".restart-spinner")
FILTER_SPINNER = ".filter-actions .btn.loading::after"
CENTERED_NAME = "spin-centered"


def _brace_body(text, open_index):
    """Return the text inside the brace that starts at ``open_index``."""
    depth = 0
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index]
    raise AssertionError("unbalanced braces")


def _keyframes(name):
    """Bodies of ``@keyframes <name>``, excluding names that only share a prefix."""
    pattern = re.compile(r"@keyframes\s+" + re.escape(name) + r"\s*\{")
    return [_brace_body(CSS, match.end() - 1) for match in pattern.finditer(CSS)]


def _rule_bodies(selector):
    """Bodies of rules whose selector is exactly ``selector`` on its own line."""
    pattern = re.compile(
        r"(?:^|\n)\s*" + re.escape(selector) + r"\s*\{",
    )
    return [_brace_body(CSS, match.end() - 1) for match in pattern.finditer(CSS)]


def _animation_name(body):
    """The name in an ``animation`` shorthand, ignoring timing tokens."""
    match = re.search(r"(?<![\w-])animation:\s*([^;]+)", body)
    if match is None:
        return None
    skip = {
        "linear",
        "ease",
        "ease-in",
        "ease-out",
        "ease-in-out",
        "infinite",
        "forwards",
        "backwards",
        "both",
        "none",
        "normal",
        "reverse",
        "alternate",
        "alternate-reverse",
        "paused",
        "running",
    }
    for token in match.group(1).split():
        if token in skip or re.match(r"^[\d.]+m?s$", token):
            continue
        if token.startswith(("cubic-bezier", "steps")):
            continue
        return token
    return None


def test_spin_is_defined_once_and_only_rotates():
    """The shared animation must not pick up the filter button's translation."""
    blocks = _keyframes("spin")
    assert len(blocks) == 1, f"expected one @keyframes spin, found {len(blocks)}"
    body = blocks[0]
    assert "rotate(" in body
    assert "translate(" not in body, body


def test_search_filter_spinner_has_its_own_centered_animation():
    """The absolutely positioned filter ring keeps translate(-50%, -50%)."""
    bodies = _rule_bodies(FILTER_SPINNER)
    assert len(bodies) == 1
    assert _animation_name(bodies[0]) == CENTERED_NAME, _animation_name(bodies[0])
    blocks = _keyframes(CENTERED_NAME)
    assert len(blocks) == 1, f"expected one @keyframes {CENTERED_NAME}"
    assert "translate(-50%, -50%)" in blocks[0]
    assert "rotate(360deg)" in blocks[0]


def test_ordinary_spinners_keep_the_rotation_only_animation():
    for selector in ORDINARY_SPINNERS:
        bodies = [body for body in _rule_bodies(selector) if _animation_name(body)]
        assert bodies, selector
        assert [_animation_name(body) for body in bodies] == ["spin"]
