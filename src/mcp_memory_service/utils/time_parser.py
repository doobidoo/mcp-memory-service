# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Natural language time expression parser for MCP Memory Service.

This module provides utilities to parse and understand various time expressions
for retrieving memories based on when they were stored.
"""
import re
import logging
from datetime import datetime, timedelta, date, time, timezone
from typing import Tuple, Optional, Dict

from ..compat import _sanitize_log_value
from .time_locales import to_english

logger = logging.getLogger(__name__)

# Named time periods and their approximate date ranges
NAMED_PERIODS = {
    # Holidays (US/Western-centric, would need localization for global use)
    "christmas": {"month": 12, "day": 25, "window": 3},
    "new year": {"month": 1, "day": 1, "window": 3},
    "valentine": {"month": 2, "day": 14, "window": 1},
    "halloween": {"month": 10, "day": 31, "window": 3},
    "thanksgiving": {"month": 11, "day": -1, "window": 3},  # -1 means fourth Thursday
    
    # Seasons (Northern Hemisphere)
    "spring": {"start_month": 3, "start_day": 20, "end_month": 6, "end_day": 20},
    "summer": {"start_month": 6, "start_day": 21, "end_month": 9, "end_day": 22},
    "fall": {"start_month": 9, "start_day": 23, "end_month": 12, "end_day": 20},
    "autumn": {"start_month": 9, "start_day": 23, "end_month": 12, "end_day": 20},
    "winter": {"start_month": 12, "start_day": 21, "end_month": 3, "end_day": 19},
}

# Time of day mappings (24-hour format)
TIME_OF_DAY = {
    "morning": (5, 11),    # 5:00 AM - 11:59 AM
    "noon": (12, 12),      # 12:00 PM
    "afternoon": (13, 17), # 1:00 PM - 5:59 PM
    "evening": (18, 21),   # 6:00 PM - 9:59 PM
    "night": (22, 4),      # 10:00 PM - 4:59 AM (wraps around midnight)
    "midnight": (0, 0),    # 12:00 AM
}

# Regular expressions for various time patterns.
# Note: all patterns are applied to input that is pre-truncated to _MAX_TIME_QUERY_LEN
# characters, which prevents ReDoS on adversarial inputs.
PATTERNS = {
    # Use \d{1,4} instead of \d+ to bound digit repetition and avoid polynomial backtracking
    "relative_days": re.compile(r'(?:(\d{1,4})\s+days?\s+ago)|(?:day\s+before\s+yesterday)|(?:yesterday)|(?:today)'),
    "relative_weeks": re.compile(r'(\d{1,4})\s+weeks?\s+ago'),
    "relative_months": re.compile(r'(\d{1,4})\s+months?\s+ago'),
    "relative_years": re.compile(r'(\d{1,4})\s+years?\s+ago'),
    "last_n_periods": re.compile(r'\blast\s+(\d{1,4})\s+(days?|weeks?|months?|years?)\b'),
    # "weekend" is tried before "week", and the trailing \b keeps "week" from
    # matching the start of "weekend", "weekday" or "weekly".
    "last_period": re.compile(
        r'last\s+(day|weekend|week|month|year|summer|spring|winter|fall|autumn)\b'
    ),
    "this_period": re.compile(
        r'this\s+(day|weekend|week|month|year|summer|spring|winter|fall|autumn)\b'
    ),
    "month_name": re.compile(r'(january|february|march|april|may|june|july|august|september|october|november|december)'),
    # Use \S[^&]*? instead of .+? to prevent backtracking on whitespace-only strings
    # "date_range": re.compile(r'between\s+(\S[^&]{0,50}?)\s+and\s+(\S[^&]{0,50}?)(?=\s|$)'),
    "time_of_day": re.compile(r'(morning|afternoon|evening|night|noon|midnight)'),
    "recent": re.compile(r'recent|lately|recently'),
    "specific_date": re.compile(r'(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?'),
    "full_date": re.compile(r'(\d{4})[/-](\d{1,2})[/-](\d{1,2})'),
    "named_period": re.compile(
        r'(spring|summer|winter|fall|autumn|christmas|new\s*year|valentine|halloween|thanksgiving|spring\s*break|summer\s*break|winter\s*break)'
        r'(?:\s+(?:of\s+)?(\d{4})\b(?![-/]\d))?'
    ),
    "half_year": re.compile(r'(first|second)\s+half\s+of\s+(\d{4})'),
    "quarter": re.compile(r'(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter(?:\s+(?:of\s+)?(\d{4}))?'),
}

_MAX_TIME_QUERY_LEN = 500  # guard against ReDoS on user-supplied input
_RANGE_ENDPOINT_PATTERNS = (
    "relative_days", "relative_weeks", "relative_months", "relative_years",
    "last_n_periods", "last_period", "this_period", "month_name", "recent",
    "specific_date", "full_date", "named_period", "half_year", "quarter",
)
_RANGE_DAYPART_ENDPOINT = re.compile(
    rf"(?:{PATTERNS['relative_days'].pattern})\s+(?:in\s+the\s+)?"
    rf"(?:{PATTERNS['time_of_day'].pattern})|"
    rf"(?:{PATTERNS['time_of_day'].pattern})\s+(?:day\s+before\s+yesterday|yesterday|today)"
)
_WEEKDAYS = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
)
# The phrases of _DAY_PHRASE, with the daypart that may follow a weekday
_RANGE_DAY_PHRASE_ENDPOINT = (
    rf"last\s+(?:(?:{'|'.join(_WEEKDAYS)})"
    rf"(?:\s+(?:in\s+the\s+)?{PATTERNS['time_of_day'].pattern})?|night)\b(?!\s+of\b)"
    r"|this\s+(?:morning|afternoon|evening)\b"
)
_RANGE_ENDPOINT = "|".join(
    [f"(?:{PATTERNS[name].pattern})" for name in _RANGE_ENDPOINT_PATTERNS]
    + [_RANGE_DAY_PHRASE_ENDPOINT]
)
_BARE_MONTH = re.compile(PATTERNS["month_name"].pattern)
# Full names before abbreviations, so "january" is not cut down to "jan".
# "may" is only the full name; "sept" is tried before "sep".
_MONTH_NAMES = (
    "january|february|march|april|may|june|july|august|september|october|"
    "november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
)
_MONTH_TOKEN = rf"\b({_MONTH_NAMES})\b"
_ORDINAL_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_MONTH_YEAR_SEP = r"(?:\s+|\s*,\s*)"
# "15 january 2025", "15th jan, 2025". The year is required: "15 january"
# stays a bare month, the same rule as "january 15".
_RANGE_DAY_MONTH_YEAR = re.compile(
    rf"\b{_ORDINAL_DAY}\s+{_MONTH_TOKEN}{_MONTH_YEAR_SEP}(\d{{4}})"
)
# "march 2024", or one day of it: "march 5, 2024", "jan 15, 2025"
_RANGE_MONTH_YEAR = re.compile(
    rf"{_MONTH_TOKEN}\s+(?:{_ORDINAL_DAY}{_MONTH_YEAR_SEP})?(\d{{4}})"
)
# Day-first first, so "15 january 2025" is not read as the tail "january 2025".
_RANGE_CALENDAR_ENDPOINT = (
    f"(?:{_RANGE_DAY_MONTH_YEAR.pattern}|{_RANGE_MONTH_YEAR.pattern})"
)
# Whole words only, so a longer number ("march 20245") is not cut down to a
# year, and the year of a date that follows ("march 2024-07-17") is not taken
# for the month's.
_MONTH_YEAR = re.compile(rf"\b{_RANGE_CALENDAR_ENDPOINT}\b(?![-/]\d)")
# "1 to 10 november 2025", "1st-10th nov, 2025". The day-first match is only
# the end day; this is the day number and range word sitting in front of it.
_DAY_RANGE_HEAD = re.compile(
    r"\b\d{1,2}(?:st|nd|rd|th)?\s*(?:-|to|and|&)\s*$"
)
_DAY_SPAN = re.compile(
    rf"\b{_ORDINAL_DAY}\s*(?:-|to|and|&)\s*{_ORDINAL_DAY}\s+"
    rf"{_MONTH_TOKEN}{_MONTH_YEAR_SEP}(\d{{4}})\b(?![-/]\d)"
)
_DATED_MONTH = re.compile(rf"\b(?:{_MONTH_NAMES})\b")
PATTERNS["date_range"] = re.compile(
    rf"between\s+(\S[^&]{{0,50}}?)\s+and\s+"
    rf"({_RANGE_DAYPART_ENDPOINT.pattern}|{_RANGE_CALENDAR_ENDPOINT}|{_RANGE_ENDPOINT}|now)"
    rf"(?=[\s.,;:!?]|$)"
)
PATTERNS["from_to"] = re.compile(
    rf"from\s+(\S[^&]{{0,50}}?)\s+to\s+"
    rf"({_RANGE_DAYPART_ENDPOINT.pattern}|{_RANGE_CALENDAR_ENDPOINT}|{_RANGE_ENDPOINT}|now)"
    # Sentence punctuation may follow a complete endpoint; only "\s|$" made
    # "march 2024." fall back to "march" and dropped "2024-03-31." entirely.
    rf"(?=[\s.,;:!?]|$)"
)


_DAY_PHRASE = re.compile(
    # "last friday of the month" is not the most recent Friday
    rf"\blast\s+({'|'.join(_WEEKDAYS)}|night)\b(?!\s+of\b)"
    r"|\bthis\s+(?=(?:morning|afternoon|evening)\b)",
    re.IGNORECASE,
)


_WEEKDAY = re.compile(rf"\b(?:{'|'.join(_WEEKDAYS)})\b")
_LAST_WEEK_DAY = re.compile(rf"\b({'|'.join(_WEEKDAYS)})(?: of)? last week\b")


def _resolve_last_week_days(query: str) -> str:
    """Rewrite "friday of last week" as "N days ago".

    "last friday" is the most recent one, which can be in this week. A weekday
    without its week ("between monday and friday of last week") leaves the query
    as it is, because the two days would be read in different weeks.
    """
    if len(_WEEKDAY.findall(query)) != len(_LAST_WEEK_DAY.findall(query)):
        return query
    week_ago = date.today().weekday() + 7
    return _LAST_WEEK_DAY.sub(
        lambda match: f"{week_ago - _WEEKDAYS.index(match[1])} days ago", query
    )


def _resolve_day_phrases(query: str) -> str:
    """Rewrite "last tuesday" as "N days ago" and "this morning" as "today morning".

    "last night" becomes "yesterday night". The patterns for those forms already
    handle dayparts and range ends. "last" is the most recent such weekday
    before today: a week ago when today is one.
    Days that run backwards ("from last monday to last friday" on a Wednesday)
    leave the query as it is, because only one end would be used.
    """
    found: list[int] = []

    def relative_day(match: re.Match[str]) -> str:
        if match.group(1) is None:
            found.append(0)
            return "today "
        if match.group(1).lower() == "night":
            found.append(1)
            return "yesterday night"
        weekday = _WEEKDAYS.index(match.group(1).lower())
        found.append((date.today().weekday() - weekday - 1) % 7 + 1)
        return f"{found[-1]} days ago"

    resolved = _DAY_PHRASE.sub(relative_day, query)
    return resolved if found == sorted(found, reverse=True) else query


def _parse_day_phrases(
    query: str, base_year: Optional[int]
) -> Tuple[Optional[float], Optional[float]]:
    """Parse "last tuesday" and "this morning" when nothing else was a time."""
    resolved = _resolve_day_phrases(query)
    if resolved == query:
        return None, None
    return parse_time_expression(resolved, base_year)


def _extract_day_phrases(
    query: str, cleaned: str, window: Tuple[Optional[float], Optional[float]]
) -> Tuple[str, Tuple[Optional[float], Optional[float]]]:
    """Extract "last tuesday" and "this morning" when nothing else was a time."""
    if window != (None, None) or not _DAY_PHRASE.search(query):
        return cleaned, window
    resolved = _resolve_day_phrases(query)
    if resolved == query:
        # Days that run backwards are not a window, so they stay search text.
        return query, window
    return extract_time_expression(resolved)


def _explicit_date_in(query: str) -> Optional[Tuple[str, Optional[str], str]]:
    """Month, day, and year of the first explicit calendar date in ``query``.

    Day-first fills the first three groups ("15 january 2025", "15 jan, 2025")
    and month-first the last three ("january 15, 2025", "january 2025"). The
    day is None for a bare month and year, and when the day-first match is
    only the end of a span ("1 to 10 november 2025"). Returns None when no
    four-digit year follows.
    """
    match = _MONTH_YEAR.search(query)
    if match is None:
        return None
    day, month, year, alt_month, alt_day, alt_year = match.groups()
    if month is not None:
        # "1 to 10 november 2025": this match is only the end day.
        if _DAY_RANGE_HEAD.search(query[:match.start()]):
            return month, None, year
        return month, day, year
    return alt_month, alt_day, alt_year


def _real_day_span(
    start_ts: Optional[float],
    end_ts: Optional[float],
    start_day: int,
    end_day: int,
) -> bool:
    """True when the timestamps are exactly those days, first then last."""
    if start_ts is None or end_ts is None or start_ts > end_ts:
        return False
    started = datetime.fromtimestamp(start_ts).day == start_day
    ended = datetime.fromtimestamp(end_ts).day == end_day
    return started and ended


def _same_month_day_span(query: str) -> Optional[Tuple[float, float]]:
    """``1 to 10 november 2025`` as those days, or None.

    A second month name stays the whole month. So does a pair of numbers
    that are not real days in order.
    """
    if _dated_month_count(query) != 1:
        return None
    match = _DAY_SPAN.search(query)
    if match is None:
        return None
    start_day = int(match.group(1))
    end_day = int(match.group(2))
    month_name = match.group(3)
    year = int(match.group(4))
    start_ts, _ = get_month_range(month_name, year, start_day)
    _, end_ts = get_month_range(month_name, year, end_day)
    if not _real_day_span(start_ts, end_ts, start_day, end_day):
        return None
    return start_ts, end_ts


def _is_explicit_dated_month(expr: str) -> bool:
    """True when ``expr`` is one month, an optional day, and a four-digit year."""
    text = expr.strip().lower()
    if _RANGE_DAY_MONTH_YEAR.fullmatch(text) is not None:
        return True
    return _RANGE_MONTH_YEAR.fullmatch(text) is not None


def _dated_month_count(query: str) -> int:
    """How many month names, full or abbreviated, ``query`` contains."""
    return len(_DATED_MONTH.findall(query))


def _resolve_yearless_date(
    month: int, day: int, today: date, anchor_year: Optional[int] = None
) -> Optional[date]:
    """Resolve a yearless month/day to its most recent real occurrence.

    Without ``anchor_year``, return the latest occurrence on or before
    ``today``, walking back over years where the combination does not exist
    (Feb 29 in non-leap years). With ``anchor_year``, return the occurrence
    in or before that year so both ends of a date range can share one year.

    Returns None when no calendar year contains the month/day (e.g. 2/30).
    """
    latest = today if anchor_year is None else date(anchor_year, 12, 31)
    for year in range(latest.year, latest.year - 200, -1):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if candidate <= latest:
            return candidate
    return None

_YEARLESS_MD = re.compile(r"^(\d{1,2})[/-](\d{1,2})$")


def _anchor_yearless_range(
    start_expr: str,
    end_expr: str,
    start_ts: Optional[float],
    end_ts: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Keep a yearless ``between M/D and M/D`` range in one annual window.

    Independent rollback of both sides can invert a range ("between 1/31
    and 12/25" in September) or stretch it across extra years ("between
    2/29 and 12/25": Feb 29 walks back to the previous leap year while
    the end stays in its own most recent occurrence). Anchor both ends on
    the end's window instead: a same-year window starts in the end's
    year, a cross-year window the year before, and when the start
    month/day does not exist there (Feb 29 in a non-leap year) the whole
    window moves back to the year where it does (issue #1347).

    Sides that are not a bare yearless month/day (explicit years, month
    names, relative expressions) keep the original behavior: only the
    inverted-yearless-start re-anchor applies to them.
    """
    if start_ts is None or end_ts is None:
        return start_ts, end_ts
    start_match = _YEARLESS_MD.match(start_expr.strip().lower())
    end_match = _YEARLESS_MD.match(end_expr.strip().lower())
    if start_match is None or end_match is None:
        if start_ts > end_ts and not _is_explicit_dated_month(start_expr):
            end_year = datetime.fromtimestamp(end_ts).year
            reanchored_ts, _ = parse_time_expression(start_expr, base_year=end_year)
            if reanchored_ts is not None and reanchored_ts <= end_ts:
                start_ts = reanchored_ts
        return start_ts, end_ts
    sm, sd = int(start_match.group(1)), int(start_match.group(2))
    em, ed = int(end_match.group(1)), int(end_match.group(2))
    today = date.today()
    end_year = datetime.fromtimestamp(end_ts).year
    cross_year = (sm, sd) > (em, ed)
    start = _resolve_yearless_date(
        sm, sd, today, end_year - 1 if cross_year else end_year
    )
    if start is None:
        return start_ts, end_ts
    end = _resolve_yearless_date(
        em, ed, today, start.year + 1 if cross_year else start.year
    )
    if end is None or end < start:
        return start_ts, end_ts
    return (
        datetime.combine(start, time.min).timestamp(),
        datetime.combine(end, time.max).timestamp(),
    )


def _parse_range_side(expr: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse one end of a ``from X to Y`` range.

    ``now`` means today; anything else is parsed like a single expression.
    """
    expr = expr.strip()
    if expr == "now":
        expr = "today"
    return parse_time_expression(expr)


def _has_explicit_year(expr: str) -> bool:
    """True when ``expr`` names a calendar year (not a relative expression)."""
    text = expr.strip().lower()
    if (
        _MONTH_YEAR.search(text) is not None
        or PATTERNS["full_date"].search(text) is not None
        or PATTERNS["half_year"].search(text) is not None
    ):
        return True
    specific = PATTERNS["specific_date"].search(text)
    if specific is not None and specific.group(3) is not None:
        return True
    quarter = PATTERNS["quarter"].search(text)
    return quarter is not None and quarter.group(2) is not None


def _reanchor_bare_month_start(
    start_expr: str, start_ts: float, end_ts: float
) -> float:
    """Move a bare start month into the end's year when that makes it valid.

    A bare month resolves to its most recent occurrence, which can land after
    an end month that carries an explicit year ("from march to may 2024").
    Try the end's year first, then the year before it for a cross-year window
    ("from november to january 2025"). Leave the original start untouched
    when no year gives a non-inverted range, so an intentionally inverted
    window such as "from march to january" keeps its single-month fallback.
    """
    bare_month = _BARE_MONTH.fullmatch(start_expr.strip().lower())
    if bare_month is None:
        return start_ts
    end_year = datetime.fromtimestamp(end_ts).year
    for year in (end_year, end_year - 1):
        reanchored_ts, _ = get_month_range(bare_month.group(1), year)
        if reanchored_ts <= end_ts:
            return reanchored_ts
    return start_ts


def _reanchor_bare_month_end(
    start_expr: str,
    end_expr: str,
    start_ts: Optional[float],
    end_ts: Optional[float],
) -> Optional[float]:
    """Move a bare end month forward from the start's year when shorter.

    A bare month resolves to its most recent occurrence, which stretches a
    range whose start carries an explicit year ("between january 2025 and
    march" ending in March 2026). Try the start's year first, then the next
    year for a cross-year window ("from november 2024 to february"). Only
    accept a candidate that stays non-inverted and no later than the original
    end, so no future window is created (#1347).
    """
    if start_ts is None or end_ts is None:
        return end_ts
    bare_month = _BARE_MONTH.fullmatch(end_expr.strip().lower())
    if bare_month is None or not _has_explicit_year(start_expr):
        return end_ts
    start_year = datetime.fromtimestamp(start_ts).year
    for year in (start_year, start_year + 1):
        _, reanchored_end = get_month_range(bare_month.group(1), year)
        if start_ts <= reanchored_end <= end_ts:
            return reanchored_end
    return end_ts


def _calculate_season_date_range(
    period: str,
    season_info: Dict[str, int],
    base_year: int,
    current_month: Optional[int] = None
) -> Tuple[datetime, datetime]:
    """
    Calculate start and end dates for a season, handling winter's year boundary.

    Args:
        period: Season name ("winter", "spring", "summer", "fall"/"autumn")
        season_info: Dictionary with start_month, start_day, end_month, end_day
        base_year: The year to use as reference for calculation
        current_month: Current month (1-12) for context-aware winter calculation (optional)

    Returns:
        Tuple of (start_datetime, end_datetime) for the season
    """
    if period == "winter":
        # Winter spans year boundary (Dec -> Mar)
        # Determine start year based on current month context
        if current_month is not None and current_month <= 3:
            # We're in Jan-Mar, so winter started the previous year
            start_year = base_year - 1
            end_year = base_year
        else:
            # We're in any other month, winter starts this year
            start_year = base_year
            end_year = base_year + 1

        start_dt = datetime(start_year, season_info["start_month"], season_info["start_day"])
        end_dt = datetime(end_year, season_info["end_month"], season_info["end_day"], 23, 59, 59)
    else:
        # All other seasons fall within a single calendar year
        start_dt = datetime(base_year, season_info["start_month"], season_info["start_day"])
        end_dt = datetime(base_year, season_info["end_month"], season_info["end_day"], 23, 59, 59)

    return start_dt, end_dt

_OPEN_RANGE = re.compile(r"(since|after|before|until|till) (.+)")
_YEARLESS_DAY = re.compile(
    rf"(?:the )?(?:{_ORDINAL_DAY} (?:of )?{_MONTH_TOKEN}|{_MONTH_TOKEN} {_ORDINAL_DAY})"
)
_INSTANT = 1e-6  # smallest step between a period and what comes before or after it


def _yearless_day_to_numeric(expr: str) -> str:
    """ "december 30" as "12/30": written out it is read as all of December."""
    match = _YEARLESS_DAY.fullmatch(expr)
    if match is None:
        return expr
    day, month = match[1] or match[4], match[2] or match[3]
    names = PATTERNS["month_name"].pattern.strip("()").split("|")
    number = next(i for i, name in enumerate(names, 1) if name.startswith(month[:3]))
    return f"{number}/{day}"


def _parse_open_range(
    query: str, base_year: Optional[int]
) -> Optional[Tuple[Optional[float], Optional[float]]]:
    """Read "since monday" or "before 2026-12-01", which are open on one side.

    Returns None when the rest is more than a time expression: in "after the
    meeting yesterday" the word does not belong to the time.
    """
    match = _OPEN_RANGE.fullmatch(query)
    if match is None:
        return None
    period = _yearless_day_to_numeric(match.group(2))
    if extract_time_expression(period)[0]:
        return None
    start, end = parse_time_expression(period, base_year)
    if start is None or end is None:
        return None
    return {
        "since": (start, None),
        "after": (end + _INSTANT, None),
        "before": (None, start - _INSTANT),
    }.get(match.group(1), (None, end))


def parse_time_expression(
    query: str, base_year: Optional[int] = None
) -> Tuple[Optional[float], Optional[float]]:
    """
    Parse a natural language time expression and return timestamp range.

    Args:
        query: A natural language query with time expressions
        base_year: Optional year to resolve yearless dates/quarters against,
            used to keep both ends of a date range inside one calendar year

    Returns:
        Tuple of (start_timestamp, end_timestamp), either may be None
    """
    # Truncate excessively long input to prevent ReDoS on pathological strings
    query = _resolve_last_week_days(to_english(query[:_MAX_TIME_QUERY_LEN]))
    open_range = _parse_open_range(query, base_year)
    if open_range is not None:
        return open_range

    # Check for multiple patterns in a single query
    try:
        # First check for date ranges like "between X and Y"
        date_range_match = PATTERNS["date_range"].search(query)
        if date_range_match:
            start_expr = date_range_match.group(1).rstrip(".,;:!?")
            end_expr = date_range_match.group(2).rstrip(".,;:!?")
            start_ts, _ = _parse_range_side(start_expr)
            _, end_ts = _parse_range_side(end_expr)
            if start_ts is not None and end_ts is not None:
                # Both sides roll back independently; keep the result inside
                # one annual window (see _anchor_yearless_range).
                start_ts, end_ts = _anchor_yearless_range(
                    start_expr, end_expr, start_ts, end_ts
                )
                end_ts = _reanchor_bare_month_end(
                    start_expr, end_expr, start_ts, end_ts
                )
                # A cross-year month window ("between november and january")
                # starts the year before its end, like the yearless M/D case;
                # left inverted it matches nothing. Only a bare month name moves:
                # a start with an explicit year keeps the year the user gave.
                if start_ts > end_ts:
                    start_ts = _reanchor_bare_month_start(start_expr, start_ts, end_ts)
                if start_ts <= end_ts:
                    return start_ts, end_ts

        # Documented recall example. Ends that are not times fall through
        # ("from Alice to Bob yesterday" is still yesterday).
        from_to_match = PATTERNS["from_to"].search(query)
        if from_to_match:
            start_expr = from_to_match.group(1)
            end_expr = from_to_match.group(2)
            start_ts, _ = _parse_range_side(start_expr)
            _, end_ts = _parse_range_side(end_expr)
            if start_ts is not None and end_ts is not None:
                start_ts, end_ts = _anchor_yearless_range(
                    start_expr, end_expr, start_ts, end_ts
                )
                end_ts = _reanchor_bare_month_end(
                    start_expr, end_expr, start_ts, end_ts
                )
                # A bare start month takes the end's year when the user gave a
                # year on the end ("from march to may 2024"). Without that year,
                # an inverted window such as "from march to january" keeps its
                # single-expression fallback.
                if start_ts > end_ts and _is_explicit_dated_month(end_expr):
                    start_ts = _reanchor_bare_month_start(start_expr, start_ts, end_ts)
                if start_ts <= end_ts:
                    return start_ts, end_ts

        # Check year-first dates before month/day dates.
        full_date_match = PATTERNS["full_date"].search(query)
        if full_date_match:
            year, month, day = full_date_match.groups()
            try:
                specific_date = date(int(year), int(month), int(day))
                start_dt = datetime.combine(specific_date, time.min)
                end_dt = datetime.combine(specific_date, time.max)
                return start_dt.timestamp(), end_dt.timestamp()
            except ValueError as e:
                logger.warning("Invalid date: %s", _sanitize_log_value(e))
                return None, None
            
        # Check for specific dates (MM/DD/YYYY)
        specific_date_match = PATTERNS["specific_date"].search(query)
        if specific_date_match:
            month, day, year_str = specific_date_match.groups()
            month = int(month)
            day = int(day)
            year_given = year_str is not None
            current_year = datetime.now().year
            year = int(year_str) if year_given else current_year
            # Handle 2-digit years
            if year_given and year < 100:
                year = 2000 + year if year < 50 else 1900 + year

            try:
                if year_given:
                    specific_date = date(year, month, day)
                else:
                    # A yearless date refers to its most recent (past)
                    # occurrence, same rule as holidays and seasons. Feb 29
                    # resolves to the previous leap year instead of failing.
                    specific_date = _resolve_yearless_date(
                        month, day, date.today(), base_year
                    )
                    if specific_date is None:
                        raise ValueError(f"no calendar year contains {month:02d}/{day:02d}")
                start_dt = datetime.combine(specific_date, time.min)
                end_dt = datetime.combine(specific_date, time.max)
                return start_dt.timestamp(), end_dt.timestamp()
            except ValueError as e:
                logger.warning("Invalid date: %s", _sanitize_log_value(e))
                return None, None
        
        # Relative days: "X days ago", "yesterday", "today"
        days_ago_match = PATTERNS["relative_days"].search(query)
        if days_ago_match:
            # "day before yesterday" contains "yesterday"; check it first.
            if re.search(r"\bday\s+before\s+yesterday\b", query):
                days = 2
            elif "yesterday" in query:
                days = 1
            elif "today" in query:
                days = 0
            else:
                days = int(days_ago_match.group(1))
                
            target_date = date.today() - timedelta(days=days)
            
            # Check for time of day modifiers
            time_of_day_match = PATTERNS["time_of_day"].search(query)
            if time_of_day_match:
                # Narrow the range based on time of day
                return get_time_of_day_range(target_date, time_of_day_match.group(1))
            else:
                # Return the full day
                start_dt = datetime.combine(target_date, time.min)
                end_dt = datetime.combine(target_date, time.max)
                return start_dt.timestamp(), end_dt.timestamp()
        
        # Relative weeks: "X weeks ago"
        weeks_ago_match = PATTERNS["relative_weeks"].search(query)
        if weeks_ago_match:
            weeks = int(weeks_ago_match.group(1))
            target_date = date.today() - timedelta(weeks=weeks)
            # Get the start of the week (Monday)
            start_date = target_date - timedelta(days=target_date.weekday())
            end_date = start_date + timedelta(days=6)
            start_dt = datetime.combine(start_date, time.min)
            end_dt = datetime.combine(end_date, time.max)
            return start_dt.timestamp(), end_dt.timestamp()
        
        # Relative months: "X months ago"
        months_ago_match = PATTERNS["relative_months"].search(query)
        if months_ago_match:
            months = int(months_ago_match.group(1))
            current = datetime.now()
            # Calculate target month
            year = current.year
            month = current.month - months
            
            # Adjust year if month goes negative
            while month <= 0:
                year -= 1
                month += 12
                
            # Get first and last day of the month
            first_day = date(year, month, 1)
            if month == 12:
                last_day = date(year + 1, 1, 1) - timedelta(days=1)
            else:
                last_day = date(year, month + 1, 1) - timedelta(days=1)
                
            start_dt = datetime.combine(first_day, time.min)
            end_dt = datetime.combine(last_day, time.max)
            return start_dt.timestamp(), end_dt.timestamp()
        
        # Relative years: "X years ago"
        years_ago_match = PATTERNS["relative_years"].search(query)
        if years_ago_match:
            years = int(years_ago_match.group(1))
            current_year = datetime.now().year
            target_year = current_year - years
            start_dt = datetime(target_year, 1, 1, 0, 0, 0)
            end_dt = datetime(target_year, 12, 31, 23, 59, 59)
            return start_dt.timestamp(), end_dt.timestamp()

        # "Last N X" expressions (e.g., "last 3 days", "last 2 weeks")
        # Check this BEFORE "last_period" to match more specific pattern first
        last_n_periods_match = PATTERNS["last_n_periods"].search(query)
        if last_n_periods_match:
            n = int(last_n_periods_match.group(1))
            period = last_n_periods_match.group(2)
            return get_last_n_periods_range(n, period)

        # "Last X" expressions (e.g., "last week", "last month")
        last_period_match = PATTERNS["last_period"].search(query)
        if last_period_match:
            period = last_period_match.group(1)
            return get_last_period_range(period)
        
        # "This X" expressions
        this_period_match = PATTERNS["this_period"].search(query)
        if this_period_match:
            period = this_period_match.group(1)
            return get_this_period_range(period)
        
        # "1 to 10 november 2025" is those days. The single day below
        # would keep only the last one.
        span = _same_month_day_span(query)
        if span is not None:
            return span

        # A month name with a year right after it keeps that year
        # ("january 2025"), and a day on either side is that one day
        # ("15 january 2025", "jan 15, 2025").
        explicit = _explicit_date_in(query)
        if explicit is not None:
            month_name, day, year = explicit
            # A second month name can be the other end of a range that was not
            # read above ("november 1 to november 10, 2025"): keep the month.
            if day is None or _dated_month_count(query) > 1:
                return get_month_range(month_name, int(year))
            return get_month_range(month_name, int(year), int(day))

        # Month names without a year: the most recent such month
        month_match = PATTERNS["month_name"].search(query)
        if month_match:
            month_name = month_match.group(1)
            return get_month_range(month_name)
        
        # Named periods (holidays, etc.)
        named_period_match = PATTERNS["named_period"].search(query)
        if named_period_match:
            period_name = named_period_match.group(1)  # <-- Just get the matched group without replacing
            year_str = named_period_match.group(2)
            year = int(year_str) if year_str else base_year
            return get_named_period_range(period_name, year=year)
        
        # Half year expressions
        half_year_match = PATTERNS["half_year"].search(query)
        if half_year_match:
            half = half_year_match.group(1)
            year_str = half_year_match.group(2)
            year = int(year_str) if year_str else datetime.now().year
            
            if half.lower() == "first":
                start_dt = datetime(year, 1, 1, 0, 0, 0)
                end_dt = datetime(year, 6, 30, 23, 59, 59)
            else:  # "second"
                start_dt = datetime(year, 7, 1, 0, 0, 0)
                end_dt = datetime(year, 12, 31, 23, 59, 59)
                
            return start_dt.timestamp(), end_dt.timestamp()
        
        # Quarter expressions
        quarter_match = PATTERNS["quarter"].search(query)
        if quarter_match:
            quarter = quarter_match.group(1).lower()
            year_str = quarter_match.group(2)
            year_given = year_str is not None
            year = int(year_str) if year_given else datetime.now().year

            # Map textual quarter to number
            quarter_num = {"first": 1, "1st": 1, "second": 2, "2nd": 2,
                          "third": 3, "3rd": 3, "fourth": 4, "4th": 4}[quarter]

            # A yearless quarter that has not started yet this year refers to
            # its most recent (past) occurrence, same rule as holidays/seasons.
            quarter_month = (quarter_num - 1) * 3 + 1
            if not year_given:
                if base_year is not None:
                    year = base_year
                elif date(year, quarter_month, 1) > date.today():
                    year -= 1
            start_dt = datetime(year, quarter_month, 1, 0, 0, 0)
            
            if quarter_month + 3 > 12:
                end_dt = datetime(year + 1, 1, 1, 0, 0, 0) - timedelta(seconds=1)
            else:
                end_dt = datetime(year, quarter_month + 3, 1, 0, 0, 0) - timedelta(seconds=1)
                
            return start_dt.timestamp(), end_dt.timestamp()
        
        # Recent/fuzzy time expressions
        recent_match = PATTERNS["recent"].search(query)
        if recent_match:
            # Default to last 7 days for "recent"
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=7)
            return start_dt.timestamp(), end_dt.timestamp()
            
        # No other time expression: "last tuesday", "this morning", or nothing
        return _parse_day_phrases(query, base_year)
        
    except Exception as e:
        logger.error("Error parsing time expression: %s", _sanitize_log_value(e))
        return None, None

def get_time_of_day_range(target_date: date, time_period: str) -> Tuple[float, float]:
    """Get timestamp range for a specific time of day on a given date."""
    if time_period in TIME_OF_DAY:
        start_hour, end_hour = TIME_OF_DAY[time_period]
        
        # Handle periods that wrap around midnight
        if start_hour > end_hour:  # e.g., "night" = (22, 4)
            # For periods that span midnight, we need to handle specially
            if time_period == "night":
                start_dt = datetime.combine(target_date, time(start_hour, 0))
                end_dt = datetime.combine(target_date + timedelta(days=1), time(end_hour, 59, 59))
            else:
                # Default handling for other wrapping periods
                start_dt = datetime.combine(target_date, time(start_hour, 0))
                end_dt = datetime.combine(target_date + timedelta(days=1), time(end_hour, 59, 59))
        else:
            # Normal periods within a single day
            start_dt = datetime.combine(target_date, time(start_hour, 0))
            if end_hour == start_hour:  # For noon, midnight (specific hour)
                end_dt = datetime.combine(target_date, time(end_hour, 59, 59))
            else:
                end_dt = datetime.combine(target_date, time(end_hour, 59, 59))
                
        return start_dt.timestamp(), end_dt.timestamp()
    else:
        # Fallback to full day
        start_dt = datetime.combine(target_date, time.min)
        end_dt = datetime.combine(target_date, time.max)
        return start_dt.timestamp(), end_dt.timestamp()

def get_last_period_range(period: str) -> Tuple[float, float]:
    """Get timestamp range for 'last X' expressions."""
    now = datetime.now()
    today = date.today()
    
    if period == "day":
        # Last day = yesterday
        yesterday = today - timedelta(days=1)
        start_dt = datetime.combine(yesterday, time.min)
        end_dt = datetime.combine(yesterday, time.max)
    elif period == "week":
        # Last week = previous calendar week (Mon-Sun)
        # Find last Monday
        last_monday = today - timedelta(days=today.weekday() + 7)
        # Find last Sunday
        last_sunday = last_monday + timedelta(days=6)
        start_dt = datetime.combine(last_monday, time.min)
        end_dt = datetime.combine(last_sunday, time.max)
    elif period == "weekend":
        # Last weekend = Saturday and Sunday of the previous calendar week
        last_saturday = today - timedelta(days=today.weekday() + 2)
        start_dt = datetime.combine(last_saturday, time.min)
        end_dt = datetime.combine(last_saturday + timedelta(days=1), time.max)
    elif period == "month":
        # Last month = previous calendar month
        first_of_this_month = date(today.year, today.month, 1)
        if today.month == 1:
            last_month = 12
            last_month_year = today.year - 1
        else:
            last_month = today.month - 1
            last_month_year = today.year
            
        first_of_last_month = date(last_month_year, last_month, 1)
        last_of_last_month = first_of_this_month - timedelta(days=1)
        
        start_dt = datetime.combine(first_of_last_month, time.min)
        end_dt = datetime.combine(last_of_last_month, time.max)
    elif period == "year":
        # Last year = previous calendar year
        last_year = today.year - 1
        start_dt = datetime(last_year, 1, 1, 0, 0, 0)
        end_dt = datetime(last_year, 12, 31, 23, 59, 59)
    elif period in ["summer", "spring", "winter", "fall", "autumn"]:
        # Select the most recent occurrence that has fully ended. Starting from
        # this year's occurrence also handles winter's year boundary without
        # treating the current or upcoming season as "last".
        season_info = NAMED_PERIODS[period]
        year = today.year
        start_dt, end_dt = _calculate_season_date_range(period, season_info, year)
        while end_dt.date() >= today:
            year -= 1
            start_dt, end_dt = _calculate_season_date_range(
                period, season_info, year
            )
    else:
        # Fallback - last 24 hours
        end_dt = now
        start_dt = end_dt - timedelta(days=1)
        
    return start_dt.timestamp(), end_dt.timestamp()

def get_last_n_periods_range(n: int, period: str) -> Tuple[float, float]:
    """Get timestamp range for 'last N X' expressions (e.g., 'last 3 days')."""
    now = datetime.now()
    today = date.today()

    # Normalize period to singular form
    period = period.rstrip('s')  # Remove trailing 's' if present

    if period == "day":
        # Last N days means from N days ago 00:00 until now
        start_date = today - timedelta(days=n)
        start_dt = datetime.combine(start_date, time.min)
        end_dt = now
    elif period == "week":
        # Last N weeks means from N weeks ago Monday 00:00 until now
        start_date = today - timedelta(weeks=n)
        # Get Monday of that week
        start_date = start_date - timedelta(days=start_date.weekday())
        start_dt = datetime.combine(start_date, time.min)
        end_dt = now
    elif period == "month":
        # Last N months means from N months ago first day 00:00 until now
        current = datetime.now()
        year = current.year
        month = current.month - n

        # Handle year boundary
        while month <= 0:
            month += 12
            year -= 1

        start_date = date(year, month, 1)
        start_dt = datetime.combine(start_date, time.min)
        end_dt = now
    elif period == "year":
        # Last N years means from N years ago Jan 1 00:00 until now
        start_year = today.year - n
        start_dt = datetime(start_year, 1, 1, 0, 0, 0)
        end_dt = now
    else:
        # Fallback - interpret as days
        start_date = today - timedelta(days=n)
        start_dt = datetime.combine(start_date, time.min)
        end_dt = now

    return start_dt.timestamp(), end_dt.timestamp()

def get_this_period_range(period: str) -> Tuple[float, float]:
    """Get timestamp range for 'this X' expressions."""
    now = datetime.now()
    today = date.today()
    
    if period == "day":
        # This day = today
        start_dt = datetime.combine(today, time.min)
        end_dt = datetime.combine(today, time.max)
    elif period == "week":
        # This week = current calendar week (Mon-Sun)
        # Find this Monday
        monday = today - timedelta(days=today.weekday())
        sunday = monday + timedelta(days=6)
        start_dt = datetime.combine(monday, time.min)
        end_dt = datetime.combine(sunday, time.max)
    elif period == "weekend":
        # This weekend = Saturday and Sunday of the current calendar week
        saturday = today + timedelta(days=5 - today.weekday())
        start_dt = datetime.combine(saturday, time.min)
        end_dt = datetime.combine(saturday + timedelta(days=1), time.max)
    elif period == "month":
        # This month = current calendar month
        first_of_month = date(today.year, today.month, 1)
        if today.month == 12:
            first_of_next_month = date(today.year + 1, 1, 1)
        else:
            first_of_next_month = date(today.year, today.month + 1, 1)
            
        last_of_month = first_of_next_month - timedelta(days=1)
        
        start_dt = datetime.combine(first_of_month, time.min)
        end_dt = datetime.combine(last_of_month, time.max)
    elif period == "year":
        # This year = current calendar year
        start_dt = datetime(today.year, 1, 1, 0, 0, 0)
        end_dt = datetime(today.year, 12, 31, 23, 59, 59)
    elif period in ["summer", "spring", "winter", "fall", "autumn"]:
        # This season
        season_info = NAMED_PERIODS[period]
        current_year = today.year
        
        # Calculate season date range (handles winter's year boundary)
        start_dt, end_dt = _calculate_season_date_range(period, season_info, current_year, today.month)
    else:
        # Fallback - current 24 hours
        end_dt = now
        start_dt = datetime.combine(today, time.min)
        
    return start_dt.timestamp(), end_dt.timestamp()

def get_month_range(
    month_name: str, year: Optional[int] = None, day: Optional[int] = None
) -> Tuple[float, float]:
    """Get timestamp range for a named month (the most recent one unless ``year`` is given).

    With ``day``, only that day; a day the month does not have is ignored.
    """
    # Map month name to number
    month_map = {
        "january": 1, "jan": 1, "february": 2, "feb": 2,
        "march": 3, "mar": 3, "april": 4, "apr": 4,
        "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
        "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
        "october": 10, "oct": 10, "november": 11, "nov": 11,
        "december": 12, "dec": 12,
    }
    
    if month_name in month_map:
        month_num = month_map[month_name]
        if year is None:
            current_year = datetime.now().year

            # If the month is in the future for this year, use last year
            current_month = datetime.now().month
            year = current_year if month_num <= current_month else current_year - 1
        
        # Get first and last day of the month
        first_day = date(year, month_num, 1)
        if month_num == 12:
            last_day = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = date(year, month_num + 1, 1) - timedelta(days=1)

        if day is not None and 1 <= day <= last_day.day:
            first_day = last_day = date(year, month_num, day)

        start_dt = datetime.combine(first_day, time.min)
        end_dt = datetime.combine(last_day, time.max)
        return start_dt.timestamp(), end_dt.timestamp()
    else:
        return None, None

def get_named_period_range(
    period_name: str, year: Optional[int] = None
) -> Tuple[Optional[float], Optional[float]]:
    """Get timestamp range for named periods like holidays and seasons."""
    period_name = period_name.lower().replace("_", " ")
    current_year = datetime.now().year
    current_month = datetime.now().month
    current_day = datetime.now().day
    
    if period_name in NAMED_PERIODS:
        info = NAMED_PERIODS[period_name]
        # Found matching period
        # Determine if the period is in the past or future for this year
        if "month" in info and "day" in info:
            # Simple fixed-date holiday
            month = info["month"]
            day = info["day"]
            window = info.get("window", 1)  # Default 1-day window

            def _holiday_date(target_year: int) -> date:
                if day == -1 and month == 11:  # Thanksgiving
                    # Fourth Thursday in November
                    first_day = date(target_year, 11, 1)
                    first_thursday = first_day + timedelta(days=((3 - first_day.weekday()) % 7))
                    return first_thursday + timedelta(weeks=3)
                return date(target_year, month, day)

            if year is not None:
                target_date = _holiday_date(year)
            else:
                # Use the most recent occurrence whose window has started. One that
                # is still ahead holds no memories yet. Next year's is checked
                # first because New Year's window opens in late December.
                today = date(current_year, current_month, current_day)
                for candidate_year in (current_year + 1, current_year, current_year - 1):
                    target_date = _holiday_date(candidate_year)
                    if target_date - timedelta(days=window) <= today:
                        break

            # Create date range with window
            start_date = target_date - timedelta(days=window)
            end_date = target_date + timedelta(days=window)
            
            start_dt = datetime.combine(start_date, time.min)
            end_dt = datetime.combine(end_date, time.max)
            return start_dt.timestamp(), end_dt.timestamp()
            
        elif "start_month" in info and "end_month" in info:
            if year is not None:
                start_dt, end_dt = _calculate_season_date_range(period_name, info, year)
                return start_dt.timestamp(), end_dt.timestamp()

            # Season or date range
            start_month = info["start_month"]
            start_day = info["start_day"]
            end_month = info["end_month"]
            end_day = info["end_day"]
            
            # Determine year based on current date
            if start_month > end_month:  # Period crosses year boundary
                if current_month < end_month or (current_month == end_month and current_day <= end_day):
                    # We're in the end part of the period that started last year
                    start_dt = datetime(current_year - 1, start_month, start_day)
                    end_dt = datetime(current_year, end_month, end_day, 23, 59, 59)
                else:
                    # The period is either coming up this year or happened earlier this year
                    if current_month > start_month or (current_month == start_month and current_day >= start_day):
                        # Period already started this year
                        start_dt = datetime(current_year, start_month, start_day)
                        end_dt = datetime(current_year + 1, end_month, end_day, 23, 59, 59)
                    else:
                        # Period from last year
                        start_dt = datetime(current_year - 1, start_month, start_day)
                        end_dt = datetime(current_year, end_month, end_day, 23, 59, 59)
            else:
                # Period within a single year
                # Check if period has already occurred this year
                if (current_month > end_month or 
                    (current_month == end_month and current_day > end_day)):
                    # Period already passed this year
                    start_dt = datetime(current_year, start_month, start_day)
                    end_dt = datetime(current_year, end_month, end_day, 23, 59, 59)
                else:
                    # Check if current date is within the period
                    is_within_period = (
                        (current_month > start_month or 
                            (current_month == start_month and current_day >= start_day))
                        and
                        (current_month < end_month or 
                            (current_month == end_month and current_day <= end_day))
                    )
                    
                    if is_within_period:
                        # We're in the period this year
                        start_dt = datetime(current_year, start_month, start_day)
                        end_dt = datetime(current_year, end_month, end_day, 23, 59, 59)
                    else:
                        # Period from last year
                        start_dt = datetime(current_year - 1, start_month, start_day)
                        end_dt = datetime(current_year - 1, end_month, end_day, 23, 59, 59)
            
            return start_dt.timestamp(), end_dt.timestamp()
    
    # If no match found
    return None, None

# A bare month or season name is only a date when something around it says so.
_MONTH_OR_SEASON_NAMES = frozenset(
    "january february march april may june july august september october "
    "november december spring summer winter fall autumn".split()
)
# Words that, right before a month or season name, make it a time reference:
# "in spring", "last march", "since january", "early march", "past spring".
# An article may follow the word ("in the spring"); "mid" also takes a hyphen
# ("mid-march"). "next" is left out on purpose: a bare month or season means
# the most recent one, so "next march" would select last March.
_TIME_CONTEXT_LEAD = re.compile(
    r"\b(?:(?:in|during|since|until|till|before|after|by|from|last|this"
    r"|of|early|late|past)\s+|mid(?:\s+|-))(?:the\s+)?$",
    re.IGNORECASE,
)
_TIME_CONTEXT_LOOKBACK = 32  # characters searched before a match for a context word
# What may follow a month or season name that has a context word: the end of the
# query, punctuation that is not glued to the next word ("spring.io" and
# "spring-boot" are names), or a whole word that carries the request on: "and",
# "or", "about", "for", "with", "on", "we", "I" ("notes in march about docker",
# "in march we chose sqlite"). Anything else makes it a name: "in Spring Boot".
_TIME_CONTEXT_TRAIL = re.compile(
    r"\s*(?:$|[^\w\s]+(?:\s|$)|(?:and|or|about|for|with|on|we|i)\b)",
    re.IGNORECASE,
)


# Helper function to detect time expressions in a general query
def extract_time_expression(query: str) -> Tuple[str, Tuple[Optional[float], Optional[float]]]:
    """
    Extract time-related expressions from a query and return the timestamps.
    
    Args:
        query: A natural language query that may contain time expressions
        
    Returns:
        Tuple of (cleaned_query, (start_timestamp, end_timestamp))
        The cleaned_query has time expressions removed
    """
    # The extractor's quarter pattern below only recognizes "quarter of YYYY".
    # Normalize "quarter YYYY" so the explicit year is consumed, while leaving
    # a following full date such as "2020-05-01" to the date matcher.
    query = re.sub(
        r"\b((?:first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter)\s+"
        r"(?=\d{4}\b(?![-/]\d))",
        r"\1 of ",
        query,
        flags=re.IGNORECASE,
    )
    # Check for time expressions. A daypart has to travel with the day:
    # parse_time_expression("yesterday morning") is 05:00-11:59, but matching
    # only "yesterday" left the whole day and the word "morning" as search text.
    # "recently" must be tried before "recent" or the match stops at "recent"
    # and the search text keeps "ly".
    daypart = "morning|afternoon|evening|night|noon|midnight"
    time_expressions = [
        rf'\b\d+\s+days?\s+ago(?:\s+(?:{daypart}))?\b',
        rf'\b(?:{daypart})\s+(?:day\s+before\s+yesterday|yesterday|today)\b',
        rf'\b(?:day\s+before\s+yesterday|yesterday|today)(?:\s+(?:{daypart}))?\b',
        r'\b\d+\s+weeks?\s+ago\b',
        r'\b\d+\s+months?\s+ago\b',
        r'\b\d+\s+years?\s+ago\b',
        # "last 2 weeks": unmatched, a word such as "recent" or "summer"
        # elsewhere in the query set the window instead.
        r"\blast\s+\d{1,4}\s+(?:days?|weeks?|months?|years?)\b",
        r'\blast\s+(day|weekend|week|month|year|summer|spring|winter|fall|autumn)\b',
        r'\bthis\s+(day|weekend|week|month|year|summer|spring|winter|fall|autumn)\b',
        # The span comes first, so "1 to 10 november 2025" is not cut
        # down to the end day and "1 to" is not left as search text.
        (
            rf"{_DAY_SPAN.pattern}|{_MONTH_YEAR.pattern}"
            rf"|\b{PATTERNS['month_name'].pattern}\b"
        ),
        rf'\bbetween\s+\S[^&]{{0,50}}?\s+and\s+(?:{_RANGE_DAYPART_ENDPOINT.pattern}|{_RANGE_CALENDAR_ENDPOINT}|{_RANGE_ENDPOINT}|now)\b',
        r'\bin\s+the\s+(morning|afternoon|evening|night|noon|midnight)\b',
        r'\b(?:recently|lately|recent)\b',
        r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b',
        rf"\b{PATTERNS['full_date'].pattern}\b",
        r'\b(spring|summer|winter|fall|autumn|christmas|new\s*year|valentine|halloween|thanksgiving|spring\s*break|summer\s*break|winter\s*break)(?:\s+(?:of\s+)?\d{4}(?![-/]\d))?\b',
        r'\b(first|second)\s+half\s+of\s+\d{4}\b',
        r'\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter(?:\s+of\s+\d{4})?\b',
        rf'\bfrom\s+\S[^&]{{0,50}}?\s+to\s+(?:{_RANGE_DAYPART_ENDPOINT.pattern}|{_RANGE_CALENDAR_ENDPOINT}|{_RANGE_ENDPOINT}|now)\b'
    ]
    
    # Combine all patterns
    combined_pattern = '|'.join(f'({expr})' for expr in time_expressions)
    combined_regex = re.compile(combined_pattern, re.IGNORECASE)
    
    # Find all matches
    matches = list(combined_regex.finditer(query))
    if not matches:
        return _extract_day_phrases(query, query, (None, None))
    
    # Extract the time expressions. A bare month or season name ("spring",
    # "march") is a date only with a time word right before it ("in spring",
    # "last march") or when it is the whole query. Anywhere else it is search
    # text: "Spring Boot config", "what may happen". With a time word, what
    # follows has to fit too: "in Spring Boot" is a name, "in spring" is a date.
    time_expressions = []
    # Character spans of the accepted expressions, in order and not
    # overlapping. Only these leave the search text: removing the expression's
    # text would also cut other copies of it ("in spring" ends "plugin spring").
    spans = []
    previous_end = 0
    for match in matches:
        start, end = match.span()
        expression = query[start:end]
        if expression.lower() in _MONTH_OR_SEASON_NAMES:
            lead = _TIME_CONTEXT_LEAD.search(
                query, max(previous_end, start - _TIME_CONTEXT_LOOKBACK), start
            )
            if lead is not None and _TIME_CONTEXT_TRAIL.match(query, end):
                # The context word leaves the search text with the date.
                start = lead.start()
            elif re.search(r"\w", query[:start] + query[end:]):
                previous_end = end
                continue
        time_expressions.append(expression)
        spans.append((start, end))
        previous_end = end

    if not time_expressions:
        return _extract_day_phrases(query, query, (None, None))
    
    # Parse time expressions to get timestamps
    full_time_expression = ' '.join(time_expressions)
    start_ts, end_ts = parse_time_expression(full_time_expression)
    
    # Remove only the accepted spans from the query, by position.
    remaining = []
    position = 0
    for span_start, span_end in spans:
        remaining.append(query[position:span_start])
        position = span_end
    remaining.append(query[position:])
    cleaned_query = ''.join(remaining)
    
    # Clean up multiple spaces
    cleaned_query = re.sub(r'\s+', ' ', cleaned_query).strip()
    
    return _extract_day_phrases(query, cleaned_query, (start_ts, end_ts))

def parse_boundary(value: str) -> float:
    """Epoch for an ``after=``/``before=`` filter string.

    A bare ``YYYY-MM-DD`` is a calendar day and resolves against the host's local
    day, matching what "today"/"yesterday" and the date-based deletion paths use.
    A datetime with a time component is an instant, and is read as UTC unless it
    carries its own offset.
    """
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is not None:
        return dt.timestamp()
    if len(value.strip()) == 10:  # date only: host-local calendar day
        return dt.timestamp()
    return dt.replace(tzinfo=timezone.utc).timestamp()


def statement_time(value) -> Optional[float]:
    """Epoch of a transcript or ``metadata.source_time`` timestamp, or None (#1858).

    Accepts ISO strings (offset honoured, naive read as UTC, as parse_boundary
    does), epoch seconds and epoch milliseconds, as numbers or numeric strings.
    Anything else is None: a missing time must leave the caller's old behaviour
    in place, never order a statement as if it were from 1970.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            try:
                return parse_boundary(text)
            except ValueError:
                return None
    if isinstance(value, (int, float)):
        seconds = float(value)
        if not seconds > 0:  # also rejects NaN
            return None
        return seconds / 1000.0 if seconds > 1e11 else seconds  # 1e11 s is year 5138
    return None


def memory_statement_time(memory) -> Optional[float]:
    """When a stored memory was said, or None if unknown (#1858).

    ``metadata.source_time`` counts only while ``metadata.source_content_hash``
    still names the memory's content: a versioned update inherits custom
    metadata, so after an edit the inherited time would describe text that is
    gone. Otherwise ``created_at``, the time the current content was written.
    """
    metadata = getattr(memory, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("source_content_hash") == memory.content_hash:
        said = statement_time(metadata.get("source_time"))
        if said is not None:
            return said
    return statement_time(getattr(memory, "created_at", None))


def parse_as_of(value: str) -> float:
    """Epoch for an ``as_of`` point-in-time query (issue #1724).

    Knowledge-time semantics: "what did the store contain at this instant".
    Accepts ISO dates/datetimes plus the Carrel-style shorthands, where a
    year or month means the **last day of that period**:

    - ``"2024"`` -> 2024-12-31 23:59:59
    - ``"2024-03"`` -> last day of March 2024, 23:59:59
    - ``"2024-03-15"`` -> end of that calendar day (so memories created
      during the day are included: ``created_at <= as_of``)
    - full datetimes -> the exact instant (UTC unless an offset is given)

    Bare dates resolve against the host's local day, matching parse_boundary.
    Raises ValueError on unparseable input.
    """
    text = value.strip()
    if re.fullmatch(r"\d{4}", text):  # YYYY -> Dec 31, end of day
        year = int(text)
        dt = datetime(year, 12, 31, 23, 59, 59, 999999)
        return dt.timestamp()  # host-local, like parse_boundary's bare dates
    if re.fullmatch(r"\d{4}-\d{2}", text):  # YYYY-MM -> last day of month, end of day
        year, month = int(text[:4]), int(text[5:7])
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid as_of month: {value!r}. Use YYYY, YYYY-MM, or an ISO date.")
        # Last instant of the month: timestamps keep sub-second precision, so
        # the bound includes the whole final second.
        if month == 12:
            last = datetime(year, 12, 31, 23, 59, 59, 999999)
        else:
            last = datetime(year, month + 1, 1, 23, 59, 59, 999999) - timedelta(days=1)
        return last.timestamp()  # host-local, like parse_boundary's bare dates
    dt = datetime.fromisoformat(text)  # raises ValueError when unparseable
    if dt.tzinfo is not None:
        return dt.timestamp()
    if len(text) == 10:  # bare YYYY-MM-DD -> end of that calendar day
        return dt.replace(hour=23, minute=59, second=59, microsecond=999999).timestamp()
    return dt.replace(tzinfo=timezone.utc).timestamp()
