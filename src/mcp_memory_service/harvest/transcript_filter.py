"""Tells typed prompts from harness-injected user entries in Claude Code transcripts.

Python counterpart of ``claude-hooks/utilities/transcript-filter.js``, which
documents the transcript shapes. Keep the rules of the two in step. The JS module
also separates injected entries into attachments and turn starters for its
backward scan; harvest pairs no turns, so "typed or not" is enough here.
"""

import re


def _span(tag: str) -> re.Pattern[str]:
    # Innermost span first (no opening tag inside), so nesting resolves by looping.
    return re.compile(rf"<{tag}>(?:(?!<{tag}>)[\s\S])*?</{tag}>")


_REMINDER = _span("system-reminder")
_FORK_BOILERPLATE = _span("fork-boilerplate")

# How injected entries start in older transcripts, which carry no ``origin``.
_INJECTED_PREFIX = re.compile(
    r"\s*(?:<(?:task-notification"
    r"|local-command-caveat|local-command-stdout|local-command-stderr"
    r"|bash-stdout|bash-stderr|side-sessions-event)[\s>]"
    r"|Another Claude session|\[SYSTEM NOTIFICATION)"
)

_USER_TURN_ORIGINS = ("human", "sdk")


def _strip_spans(text: str, *spans: re.Pattern[str]) -> str:
    """Remove tag spans, repeating so that nested spans go as a whole."""
    while True:
        stripped = text
        for span in spans:
            stripped = span.sub("", stripped)
        if stripped == text:
            return text.strip()
        text = stripped


def strip_fork_boilerplate(text: str) -> str:
    """Cut the preamble Claude Code puts in front of a forked session's task."""
    return _strip_spans(text, _FORK_BOILERPLATE)


def is_typed_prompt(entry: dict, text: str) -> bool:
    """True if a ``user`` entry holds text the user typed.

    Args:
        entry: One parsed transcript line of type ``user``.
        text: The text of the whole entry, blocks joined.
    """
    turn_origin = entry.get("turnOrigin")
    if isinstance(turn_origin, str) and turn_origin not in _USER_TURN_ORIGINS:
        return False

    origin = entry.get("origin")
    kind = origin.get("kind") if isinstance(origin, dict) else None
    if isinstance(kind, str) and kind != "human":
        return False
    if entry.get("isCompactSummary") is True or entry.get("isMeta") is True:
        return False

    # Strip first: a reminder in front of a notification must not hide it.
    remaining = _strip_spans(text, _REMINDER, _FORK_BOILERPLATE)
    if not remaining:
        return False
    # A known human origin is trusted, so a typed prompt that merely begins like
    # a notification is kept.
    return kind == "human" or not _INJECTED_PREFIX.match(remaining)
