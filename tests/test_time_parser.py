"""
Unit tests for time_parser module
"""
import pytest
from datetime import datetime, date, timedelta
import time

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from mcp_memory_service.utils.time_parser import (
    parse_time_expression,
    extract_time_expression,
    get_time_of_day_range,
    get_last_period_range,
    get_this_period_range,
    get_month_range,
    get_named_period_range
)

def _freeze_clock(monkeypatch, today: date) -> None:
    """Pin date.today()/datetime.now() seen by parse_time_expression to `today`."""

    class FixedDate(date):
        @classmethod
        def today(cls):
            return cls.fromordinal(today.toordinal())

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(today.year, today.month, today.day, 12, tzinfo=tz)

    monkeypatch.setitem(parse_time_expression.__globals__, "date", FixedDate)
    monkeypatch.setitem(parse_time_expression.__globals__, "datetime", FixedDateTime)



class TestTimeParser:
    """Test time parsing functionality"""
    
    def test_relative_days(self):
        """Test parsing relative day expressions"""
        # Test "yesterday"
        start_ts, end_ts = parse_time_expression("yesterday")
        assert start_ts is not None
        assert end_ts is not None
        
        yesterday = date.today() - timedelta(days=1)
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        assert start_dt.date() == yesterday
        assert end_dt.date() == yesterday
        assert start_dt.time() == datetime.min.time()
        assert end_dt.time().hour == 23
        assert end_dt.time().minute == 59
        
        # Test "3 days ago"
        start_ts, end_ts = parse_time_expression("3 days ago")
        three_days_ago = date.today() - timedelta(days=3)
        start_dt = datetime.fromtimestamp(start_ts)
        assert start_dt.date() == three_days_ago
        
        # Test "today"
        start_ts, end_ts = parse_time_expression("today")
        start_dt = datetime.fromtimestamp(start_ts)
        assert start_dt.date() == date.today()
    
    def test_relative_weeks(self):
        """Test parsing relative week expressions"""
        start_ts, end_ts = parse_time_expression("2 weeks ago")
        assert start_ts is not None
        assert end_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        # Should be a Monday to Sunday range
        assert start_dt.weekday() == 0  # Monday
        assert end_dt.weekday() == 6    # Sunday
        
        # Should be roughly 2 weeks ago
        days_ago = (date.today() - start_dt.date()).days
        assert 14 <= days_ago <= 20  # Allow some flexibility for week boundaries
    
    def test_relative_months(self):
        """Test parsing relative month expressions"""
        start_ts, end_ts = parse_time_expression("1 month ago")
        assert start_ts is not None
        assert end_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        # Should be first to last day of the month
        assert start_dt.day == 1
        assert (end_dt + timedelta(days=1)).day == 1  # Next day is first of next month
    
    @pytest.mark.parametrize(
        "expression", ["2024/05/10", "2024/2/29", "from 2024/5/9 to 2024/5/10"]
    )
    def test_year_first_slash_dates(self, expression):
        expected = parse_time_expression(expression.replace("/", "-"))
        assert expected[0] is not None
        assert parse_time_expression(expression) == expected
        assert extract_time_expression(f"notes {expression}") == ("notes", expected)

    def test_specific_dates(self):
        """Test parsing specific date formats"""
        # Test MM/DD/YYYY format with unambiguous date
        start_ts, end_ts = parse_time_expression("03/15/2024")
        assert start_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        assert start_dt.year == 2024
        assert start_dt.month == 3
        assert start_dt.day == 15
        
        # Test YYYY-MM-DD format
        start_ts, end_ts = parse_time_expression("2024-06-15")
        assert start_ts is not None
        start_dt = datetime.fromtimestamp(start_ts)
        assert start_dt.date() == date(2024, 6, 15)
    
    def test_month_names(self):
        """Test parsing month names"""
        current_year = datetime.now().year
        current_month = datetime.now().month
        
        # Test a past month
        start_ts, end_ts = parse_time_expression("january")
        start_dt = datetime.fromtimestamp(start_ts)

        # Should be this year's January if we're in/past January, otherwise last year's
        # Matches implementation logic: month_num <= current_month
        expected_year = current_year if 1 <= current_month else current_year - 1
        assert start_dt.month == 1
        assert start_dt.year == expected_year

    def test_month_name_keeps_its_year(self, monkeypatch):
        """Issue #1997: a year after a month name was dropped outside a range."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        for query, first, last in (
            ("january 2025", date(2025, 1, 1), date(2025, 1, 31)),
            ("december 2024", date(2024, 12, 1), date(2024, 12, 31)),
            ("memories from january 2025", date(2025, 1, 1), date(2025, 1, 31)),
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert datetime.fromtimestamp(start_ts).date() == first, query
            assert datetime.fromtimestamp(end_ts).date() == last, query

        # Without a year right after it, a month name is still the most recent
        # such month, and a number elsewhere in the query is not its year.
        latest_january = parse_time_expression("january")
        assert datetime.fromtimestamp(latest_january[0]).date() == date(2026, 1, 1)
        for query in ("january notes from 2024", "january 20245"):
            assert parse_time_expression(query) == latest_january, query

    def test_month_day_year_is_that_day(self, monkeypatch):
        """The day and year were dropped: all of the latest November was searched."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        same_day = parse_time_expression("2025-11-05")
        for query in (
            "november 5, 2025",
            "November 05 2025",
            "november 5,2025",
            "november 5th, 2025",
            "notes from november 5, 2025.",
        ):
            assert parse_time_expression(query) == same_day, query

        # A day the month does not have leaves the month and year. (None, None)
        # would make memory_search(query=..., time_expr=...) drop the time filter.
        assert parse_time_expression("february 29, 2024") == parse_time_expression(
            "2024-02-29"
        )
        february_2025 = parse_time_expression("february 2025")
        for query in ("february 29, 2025", "february 30, 2025", "february 0, 2025"):
            assert parse_time_expression(query) == february_2025, query

        # Without a whole four-digit year after the day, nothing changes.
        latest_november = parse_time_expression("november")
        for query in ("november 5", "november 5, 20255", "november 52025"):
            assert parse_time_expression(query) == latest_november, query

    def test_month_day_year_range_sides(self, monkeypatch):
        """Both sides of a range dropped the day and the year."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        for query, iso_query in (
            (
                "from november 1, 2025 to november 10, 2025",
                "from 2025-11-01 to 2025-11-10",
            ),
            (
                "between december 28, 2024 and january 3rd, 2025.",
                "between 2024-12-28 and 2025-01-03",
            ),
            ("from november 1, 2025 to now", "from 2025-11-01 to now"),
        ):
            assert parse_time_expression(query) == parse_time_expression(iso_query), query

        # Two dates that are not read as a range are not cut down to one day.
        november_2025 = parse_time_expression("november 2025")
        for query in (
            "from november 1 to november 10, 2025",
            "november 1, 2025 to november 10, 2025",
            "from november 10, 2025 to november 1, 2025",
            "from november 1, 2025 to november 31, 2025",
        ):
            assert parse_time_expression(query) == november_2025, query

    def test_day_first_date_is_that_day(self, monkeypatch):
        """Issue #2253: the day was dropped, and a comma before the year hid it."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        january_15 = parse_time_expression("2025-01-15")
        for query in (
            "15 january 2025",
            "15 january, 2025",
            "15th january 2025",
            "15 jan 2025",
            "15 jan, 2025",
            "15th jan, 2025",
            "January 15 2025",
            "jan 15, 2025",
            "notes from 15 january 2025.",
        ):
            assert parse_time_expression(query) == january_15, query

        november_5 = parse_time_expression("2025-11-05")
        for query in ("5 november 2025", "5 november, 2025", "5th nov, 2025"):
            assert parse_time_expression(query) == november_5, query

        # "sept" is longer than "sep", and "march" longer than "mar".
        for query, iso_query in (
            ("15 september 2025", "2025-09-15"),
            ("15 sept, 2025", "2025-09-15"),
            ("15 sep 2025", "2025-09-15"),
            ("sept 15, 2025", "2025-09-15"),
            ("15 march 2025", "2025-03-15"),
            ("15 mar, 2025", "2025-03-15"),
        ):
            assert parse_time_expression(query) == parse_time_expression(iso_query), query

        # A day the month does not have leaves the month and year, same as
        # "february 29, 2025". A real leap day is that day.
        february_2025 = parse_time_expression("february 2025")
        assert parse_time_expression("29 february 2025") == february_2025
        assert parse_time_expression("29 february 2024") == parse_time_expression(
            "2024-02-29"
        )

        # Without a four-digit year, a day in front of a month name is still
        # that month. An abbreviation with no year is not a date.
        latest_january = parse_time_expression("january")
        for query in ("15 january", "15th january", "january 15"):
            assert parse_time_expression(query) == latest_january, query
        assert parse_time_expression("15 jan") == (None, None)
        assert parse_time_expression("jan 15") == (None, None)

        january_2025 = parse_time_expression("january 2025")
        assert datetime.fromtimestamp(january_2025[0]).date() == date(2025, 1, 1)
        assert datetime.fromtimestamp(january_2025[1]).date() == date(2025, 1, 31)

    def test_day_first_range_sides(self, monkeypatch):
        """Both sides of a day-first range dropped the day (#2253)."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        for query, iso_query in (
            (
                "from 1 november 2025 to 10 november 2025",
                "from 2025-11-01 to 2025-11-10",
            ),
            (
                "from 1 november, 2025 to 10 november, 2025",
                "from 2025-11-01 to 2025-11-10",
            ),
            (
                "between 28 december 2024 and 3 january 2025",
                "between 2024-12-28 and 2025-01-03",
            ),
            (
                "between 28 dec, 2024 and 3 jan 2025",
                "between 2024-12-28 and 2025-01-03",
            ),
            ("from 1 november 2025 to now", "from 2025-11-01 to now"),
        ):
            assert parse_time_expression(query) == parse_time_expression(iso_query), query

    def test_day_span_inside_one_month(self, monkeypatch):
        """A day span in one month is those days, not the last day (#2253)."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        start = datetime(2025, 11, 1, 0, 0, 0)
        end = datetime(2025, 11, 10, 23, 59, 59, 999999)
        for query in (
            "between 1 and 10 november 2025",
            "from 1 to 10 november 2025",
            "1st-10th november 2025",
            "1 to 10 november 2025",
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert datetime.fromtimestamp(start_ts) == start, query
            assert datetime.fromtimestamp(end_ts) == end, query

        for query in (
            "notes between 1 and 10 november 2025",
            "notes from 1 to 10 november 2025",
            "notes 1st-10th november 2025",
            "notes 1 to 10 november 2025",
        ):
            cleaned, (start_ts, end_ts) = extract_time_expression(query)
            assert cleaned == "notes", query
            assert datetime.fromtimestamp(start_ts) == start, query
            assert datetime.fromtimestamp(end_ts) == end, query

    def test_extract_day_first_date(self, monkeypatch):
        """Recall kept the day as search text and searched the whole month."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        for query, cleaned, iso_query in (
            ("budget notes 15 january 2025", "budget notes", "2025-01-15"),
            ("budget notes 15 jan, 2025", "budget notes", "2025-01-15"),
            (
                "budget notes from 1 november 2025 to 10 november 2025",
                "budget notes",
                "from 2025-11-01 to 2025-11-10",
            ),
            (
                "budget notes between 28 december 2024 and 3 january 2025",
                "budget notes",
                "between 2024-12-28 and 2025-01-03",
            ),
        ):
            assert extract_time_expression(query) == (
                cleaned,
                parse_time_expression(iso_query),
            ), query

    def test_seasons(self):
        """Test parsing season names"""
        # Test summer
        start_ts, end_ts = parse_time_expression("last summer")
        assert start_ts is not None
        assert end_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        # Summer is roughly June 21 to September 22
        assert start_dt.month == 6
        assert end_dt.month == 9

    @pytest.mark.parametrize(
        ("season", "expected_start", "expected_end"),
        [
            ("spring", date(2026, 3, 20), date(2026, 6, 20)),
            ("summer", date(2025, 6, 21), date(2025, 9, 22)),
            ("fall", date(2025, 9, 23), date(2025, 12, 20)),
            ("winter", date(2025, 12, 21), date(2026, 3, 19)),
        ],
    )
    def test_last_seasons_are_most_recent_completed_occurrences(
        self, monkeypatch, season, expected_start, expected_end
    ):
        """Test that "last" never selects a future or stale season."""
        today = date(2026, 9, 8)

        class FixedDate(date):
            @classmethod
            def today(cls):
                return cls.fromordinal(today.toordinal())

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 9, 8, 12, tzinfo=tz)

        monkeypatch.setitem(parse_time_expression.__globals__, "date", FixedDate)
        monkeypatch.setitem(parse_time_expression.__globals__, "datetime", FixedDateTime)

        start_ts, end_ts = parse_time_expression(f"last {season}")

        assert datetime.fromtimestamp(start_ts).date() == expected_start  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == expected_end  # noqa: DTZ006
    
    def test_holidays(self):
        """Test parsing holiday names"""
        # Test Christmas
        start_ts, end_ts = parse_time_expression("christmas")
        assert start_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        # Christmas window should include Dec 25 +/- a few days
        assert start_dt.month == 12
        assert 22 <= start_dt.day <= 25
        assert 25 <= end_dt.day <= 28

    @pytest.mark.parametrize(
        ("today", "holiday", "expected_start", "expected_end"),
        [
            # Holidays still ahead this year resolve to last year's occurrence.
            (date(2026, 9, 25), "christmas", date(2025, 12, 22), date(2025, 12, 28)),
            (date(2026, 9, 25), "halloween", date(2025, 10, 28), date(2025, 11, 3)),
            (date(2026, 9, 25), "thanksgiving", date(2025, 11, 24), date(2025, 11, 30)),
            # Holidays already behind us this year resolve to this year's.
            (date(2026, 9, 25), "valentine", date(2026, 2, 13), date(2026, 2, 15)),
            (date(2026, 9, 25), "new year", date(2025, 12, 29), date(2026, 1, 4)),
            # Inside the window, the occurrence in progress is the one meant.
            (date(2026, 12, 24), "christmas", date(2026, 12, 22), date(2026, 12, 28)),
            # New Year switches to the coming occurrence the day its window opens.
            (date(2026, 12, 28), "new year", date(2025, 12, 29), date(2026, 1, 4)),
            (date(2026, 12, 29), "new year", date(2026, 12, 29), date(2027, 1, 4)),
            (date(2026, 12, 30), "new year", date(2026, 12, 29), date(2027, 1, 4)),
        ],
    )
    def test_holidays_are_most_recent_occurrences(
        self, monkeypatch, today, holiday, expected_start, expected_end
    ):
        """Test that a holiday never selects a future or year-old occurrence."""

        class FixedDate(date):
            @classmethod
            def today(cls):
                return cls.fromordinal(today.toordinal())

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(today.year, today.month, today.day, 12, tzinfo=tz)

        monkeypatch.setitem(parse_time_expression.__globals__, "date", FixedDate)
        monkeypatch.setitem(parse_time_expression.__globals__, "datetime", FixedDateTime)

        start_ts, end_ts = parse_time_expression(holiday)

        assert datetime.fromtimestamp(start_ts).date() == expected_start  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == expected_end  # noqa: DTZ006

    def test_time_of_day(self):
        """Test time of day parsing"""
        # Test "yesterday morning"
        start_ts, end_ts = parse_time_expression("yesterday morning")
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        yesterday = date.today() - timedelta(days=1)
        assert start_dt.date() == yesterday
        assert 5 <= start_dt.hour <= 6  # Morning starts at 5 AM
        assert 11 <= end_dt.hour <= 12  # Morning ends before noon
    
    def test_date_ranges(self):
        """Test date range expressions"""
        start_ts, end_ts = parse_time_expression("between january and march")
        assert start_ts is not None
        assert end_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        assert start_dt.month == 1
        assert end_dt.month == 3

    def test_from_to_covers_the_whole_window(self, monkeypatch):
        """`from X to Y` is a range, the same window `between X and Y` already is.

        The recall handler documents "from January to March". Without a from/to
        pattern the first date or month was returned alone, so an ISO range
        collapsed to its first day.
        """
        # In January and February "march" resolves to last year, which would
        # invert the month window; pin the clock after March.
        _freeze_clock(monkeypatch, date(2026, 11, 10))
        start_ts, end_ts = parse_time_expression("from 2024-01-01 to 2024-03-31")
        assert datetime.fromtimestamp(start_ts) == datetime(2024, 1, 1, 0, 0, 0)
        end_dt = datetime.fromtimestamp(end_ts)
        assert (end_dt.year, end_dt.month, end_dt.day) == (2024, 3, 31)

        month_start, month_end = parse_time_expression("from january to march")
        between_start, between_end = parse_time_expression("between january and march")
        assert (month_start, month_end) == (between_start, between_end)
        assert datetime.fromtimestamp(month_end).month == 3

        _, (recall_start, recall_end) = extract_time_expression("from January to March")
        assert datetime.fromtimestamp(recall_start).month == 1
        assert datetime.fromtimestamp(recall_end).month == 3

        relative_start, relative_end = parse_time_expression(
            "from 3 days ago to 1 day ago"
        )
        expected_start, _ = parse_time_expression("3 days ago")
        _, expected_end = parse_time_expression("1 day ago")
        assert (relative_start, relative_end) == (expected_start, expected_end)

        daypart_start, daypart_end = parse_time_expression(
            "from yesterday morning to today"
        )
        expected_start, _ = parse_time_expression("yesterday morning")
        _, expected_end = parse_time_expression("today")
        assert (daypart_start, daypart_end) == (expected_start, expected_end)

        # "today in the morning" is a supported expression on its own, so the
        # range end keeps the daypart instead of widening to the whole day.
        for query, end_expr in (
            ("from yesterday to today in the morning", "today in the morning"),
            ("from yesterday to today morning", "today morning"),
        ):
            range_start, range_end = parse_time_expression(query)
            expected_start, _ = parse_time_expression("yesterday")
            _, expected_end = parse_time_expression(end_expr)
            assert (range_start, range_end) == (expected_start, expected_end)

    def test_from_to_that_is_not_a_date_keeps_a_later_expression(self):
        """`from Alice to Bob yesterday` is not a date range."""
        yesterday_start, yesterday_end = parse_time_expression("yesterday")
        for query in ("from Alice to Bob yesterday", "from May to Bob yesterday"):
            start_ts, end_ts = parse_time_expression(query)
            assert (start_ts, end_ts) == (yesterday_start, yesterday_end)

    def test_from_to_edge_endpoints(self, monkeypatch):
        """Inverted month windows fall back, month-name years are kept, `now` is today."""
        _freeze_clock(monkeypatch, date(2026, 1, 10))
        march_start, _ = parse_time_expression("march")
        _, january_end = parse_time_expression("january")
        assert parse_time_expression("from march to january") == (march_start, january_end)

        _freeze_clock(monkeypatch, date(2026, 11, 10))
        assert parse_time_expression("from march to january") == parse_time_expression("march")

        start_ts, end_ts = parse_time_expression("from January 2024 to March 2024")
        assert datetime.fromtimestamp(start_ts) == datetime(2024, 1, 1, 0, 0, 0)
        end_dt = datetime.fromtimestamp(end_ts)
        assert (end_dt.year, end_dt.month, end_dt.day) == (2024, 3, 31)

        # A bare start month takes the end month's year when that makes the
        # range valid, including a cross-year window. "from march to january"
        # above keeps its single-month fallback.
        for query, first, last in (
            ("from march to may 2024", date(2024, 3, 1), date(2024, 5, 31)),
            ("from january to march 2024", date(2024, 1, 1), date(2024, 3, 31)),
            ("from november to january 2025", date(2024, 11, 1), date(2025, 1, 31)),
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert datetime.fromtimestamp(start_ts).date() == first, query
            assert datetime.fromtimestamp(end_ts).date() == last, query

        now_start, now_end = parse_time_expression("from 2024-01-01 to now")
        _, today_end = parse_time_expression("today")
        assert datetime.fromtimestamp(now_start) == datetime(2024, 1, 1, 0, 0, 0)
        assert now_end == today_end

        # Sentence punctuation after the end must not shorten the endpoint
        # ("march 2024." falling back to "march") or drop the range.
        for query in (
            "from January 2024 to March 2024",
            "from 2024-01-01 to 2024-03-31",
            "from yesterday to today in the morning",
        ):
            expected = parse_time_expression(query)
            for punct in (".", ",", "?", "!", ";", ":"):
                assert parse_time_expression(query + punct) == expected, query + punct

    def test_between_that_is_not_a_date_keeps_a_later_expression(self):
        """`between Alice and Bob yesterday` is not a date range."""
        yesterday_start, yesterday_end = parse_time_expression("yesterday")
        for query in (
            "between Alice and Bob yesterday",
            "between sales and marketing yesterday",
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert (start_ts, end_ts) == (yesterday_start, yesterday_end), query

    def test_between_edge_endpoints(self, monkeypatch):
        """Month-name years are kept, `now` is today, and punctuation is accepted."""
        start_ts, end_ts = parse_time_expression("between January 2024 and March 2024")
        assert datetime.fromtimestamp(start_ts) == datetime(2024, 1, 1, 0, 0, 0)
        end_dt = datetime.fromtimestamp(end_ts)
        assert (end_dt.year, end_dt.month, end_dt.day) == (2024, 3, 31)

        now_start, now_end = parse_time_expression("between 2024-01-01 and now")
        _, today_end = parse_time_expression("today")
        assert datetime.fromtimestamp(now_start) == datetime(2024, 1, 1, 0, 0, 0)
        assert now_end == today_end

        for query, end_expr in (
            ("between yesterday and today in the morning", "today in the morning"),
            ("between yesterday and today morning", "today morning"),
        ):
            range_start, range_end = parse_time_expression(query)
            expected_start, _ = parse_time_expression("yesterday")
            _, expected_end = parse_time_expression(end_expr)
            assert (range_start, range_end) == (expected_start, expected_end)

        # Sentence punctuation after the end must not shorten the endpoint
        for query in (
            "between January 2024 and March 2024",
            "between 2024-01-01 and 2024-03-31",
            "between yesterday and today in the morning",
        ):
            expected = parse_time_expression(query)
            for punct in (".", ",", "?", "!", ";", ":"):
                assert parse_time_expression(query + punct) == expected, query + punct

    def test_quarters(self):
        """Test quarter expressions"""
        start_ts, end_ts = parse_time_expression("first quarter of 2024")
        assert start_ts is not None
        
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        assert start_dt == datetime(2024, 1, 1, 0, 0, 0)
        assert end_dt.year == 2024
        assert end_dt.month == 3
        assert end_dt.day == 31

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            # Yearless dates still ahead this year resolve to last year's.
            ("12/25", date(2025, 12, 25)),
            ("10-01", date(2025, 10, 1)),
            # Dates already behind us this year resolve to this year's.
            ("1/31", date(2026, 1, 31)),
            ("9/25", date(2026, 9, 25)),
            # Explicit years are respected even when they are in the future.
            ("12/25/2026", date(2026, 12, 25)),
            ("12/25/26", date(2026, 12, 25)),
        ],
    )
    def test_yearless_dates_are_most_recent_occurrences(
        self, monkeypatch, query, expected
    ):
        """A yearless date never selects a future window (issue #1347)."""
        today = date(2026, 9, 25)

        class FixedDate(date):
            @classmethod
            def today(cls):
                return cls.fromordinal(today.toordinal())

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(today.year, today.month, today.day, 12, tzinfo=tz)

        monkeypatch.setitem(parse_time_expression.__globals__, "date", FixedDate)
        monkeypatch.setitem(parse_time_expression.__globals__, "datetime", FixedDateTime)

        start_ts, _ = parse_time_expression(query)

        assert datetime.fromtimestamp(start_ts).date() == expected  # noqa: DTZ006

    @pytest.mark.parametrize(
        ("query", "expected_start", "expected_end"),
        [
            # A yearless quarter that has not started yet resolves to last year's.
            ("fourth quarter", date(2025, 10, 1), date(2025, 12, 31)),
            ("4th quarter", date(2025, 10, 1), date(2025, 12, 31)),
            # Quarters started or completed this year resolve to this year's.
            ("2nd quarter", date(2026, 4, 1), date(2026, 6, 30)),
            ("third quarter", date(2026, 7, 1), date(2026, 9, 30)),
            # Explicit years are respected even when they are in the future.
            ("first quarter of 2027", date(2027, 1, 1), date(2027, 3, 31)),
        ],
    )
    def test_yearless_quarters_are_most_recent_occurrences(
        self, monkeypatch, query, expected_start, expected_end
    ):
        """A yearless quarter never selects a future window (issue #1347)."""
        today = date(2026, 9, 25)

        class FixedDate(date):
            @classmethod
            def today(cls):
                return cls.fromordinal(today.toordinal())

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(today.year, today.month, today.day, 12, tzinfo=tz)

        monkeypatch.setitem(parse_time_expression.__globals__, "date", FixedDate)
        monkeypatch.setitem(parse_time_expression.__globals__, "datetime", FixedDateTime)

        start_ts, end_ts = parse_time_expression(query)

        assert datetime.fromtimestamp(start_ts).date() == expected_start  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == expected_end  # noqa: DTZ006

    def test_cross_year_date_range_is_not_inverted(self, monkeypatch):
        """'between 12/1 and 1/31' spans last December into this January (issue #1347)."""
        today = date(2026, 9, 25)

        class FixedDate(date):
            @classmethod
            def today(cls):
                return cls.fromordinal(today.toordinal())

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(today.year, today.month, today.day, 12, tzinfo=tz)

        monkeypatch.setitem(parse_time_expression.__globals__, "date", FixedDate)
        monkeypatch.setitem(parse_time_expression.__globals__, "datetime", FixedDateTime)

        start_ts, end_ts = parse_time_expression("between 12/1 and 1/31")

        assert datetime.fromtimestamp(start_ts).date() == date(2025, 12, 1)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2026, 1, 31)  # noqa: DTZ006

    @pytest.mark.parametrize(
        ("today", "expected"),
        [
            (date(2028, 1, 15), date(2024, 2, 29)),  # before Feb 29 of a leap year
            (date(2028, 3, 1), date(2028, 2, 29)),  # after Feb 29 of a leap year
            (date(2026, 9, 25), date(2024, 2, 29)),  # non-leap current year
        ],
    )
    def test_yearless_feb_29_resolves_to_most_recent_leap_year(
        self, monkeypatch, today, expected
    ):
        """`2/29` picks the latest real Feb 29 on or before today."""
        _freeze_clock(monkeypatch, today)

        start_ts, _ = parse_time_expression("2/29")

        assert start_ts is not None
        assert datetime.fromtimestamp(start_ts).date() == expected  # noqa: DTZ006

    def test_between_ranges_never_invert_after_rollback(self, monkeypatch):
        """`between 1/31 and 12/25` spans one calendar year, not an inverted window."""
        _freeze_clock(monkeypatch, date(2026, 9, 25))

        start_ts, end_ts = parse_time_expression("between 1/31 and 12/25")

        assert start_ts is not None and end_ts is not None
        assert datetime.fromtimestamp(start_ts).date() == date(2025, 1, 31)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2025, 12, 25)  # noqa: DTZ006

    @pytest.mark.parametrize(
        ("query", "expected_start", "expected_end"),
        [
            # Feb 29 start walks back to 2024; the end must follow into the
            # same annual window instead of staying at its own 2025 rollback.
            ("between 2/29 and 12/25", date(2024, 2, 29), date(2024, 12, 25)),
            # Cross-year window starting on Feb 29: 2025 has no Feb 29, so
            # the last complete window is 2024-02-29 through 2025-01-31.
            ("between 2/29 and 1/31", date(2024, 2, 29), date(2025, 1, 31)),
            # Cross-year window ending on Feb 29: last complete occurrence
            # starts in 2023, not an inverted 2025 -> 2024 span.
            ("between 12/25 and 2/29", date(2023, 12, 25), date(2024, 2, 29)),
            # Cross-year window whose 2026 occurrence is not complete yet
            # (checked with its own frozen date below).
        ],
    )
    def test_between_leap_day_ranges_stay_in_one_annual_window(
        self, monkeypatch, query, expected_start, expected_end
    ):
        """A yearless range with Feb 29 keeps both ends in one annual window."""
        _freeze_clock(monkeypatch, date(2026, 9, 25))

        start_ts, end_ts = parse_time_expression(query)

        assert start_ts is not None and end_ts is not None
        assert datetime.fromtimestamp(start_ts).date() == expected_start  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == expected_end  # noqa: DTZ006

    def test_between_leap_day_range_after_window_year(self, monkeypatch):
        """`between 2/29 and 12/25` in 2027 still picks the 2024 window."""
        _freeze_clock(monkeypatch, date(2027, 6, 15))

        start_ts, end_ts = parse_time_expression("between 2/29 and 12/25")

        assert start_ts is not None and end_ts is not None
        assert datetime.fromtimestamp(start_ts).date() == date(2024, 2, 29)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2024, 12, 25)  # noqa: DTZ006

    def test_between_cross_year_range_before_window_completes(self, monkeypatch):
        """`between 12/25 and 3/1` in January uses the last completed window."""
        _freeze_clock(monkeypatch, date(2026, 1, 10))

        start_ts, end_ts = parse_time_expression("between 12/25 and 3/1")

        assert start_ts is not None and end_ts is not None
        assert datetime.fromtimestamp(start_ts).date() == date(2024, 12, 25)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2025, 3, 1)  # noqa: DTZ006

    def test_explicit_quarter_year_without_of_is_respected(self, monkeypatch):
        """`4th quarter 2026` keeps the explicit year even before Q4 starts."""
        _freeze_clock(monkeypatch, date(2026, 9, 25))

        start_ts, end_ts = parse_time_expression("4th quarter 2026")

        assert datetime.fromtimestamp(start_ts).date() == date(2026, 10, 1)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2026, 12, 31)  # noqa: DTZ006
    
    @pytest.mark.parametrize(
        ("quarter", "expected_start", "expected_end"),
        [
            ("first", date(2020, 1, 1), date(2020, 3, 31)),
            ("second", date(2020, 4, 1), date(2020, 6, 30)),
            ("third", date(2020, 7, 1), date(2020, 9, 30)),
            ("fourth", date(2020, 10, 1), date(2020, 12, 31)),
            ("1st", date(2020, 1, 1), date(2020, 3, 31)),
            ("2nd", date(2020, 4, 1), date(2020, 6, 30)),
            ("3rd", date(2020, 7, 1), date(2020, 9, 30)),
            ("4th", date(2020, 10, 1), date(2020, 12, 31)),
        ],
    )
    def test_extract_explicit_quarter_year_without_of(
        self, monkeypatch, quarter, expected_start, expected_end
    ):
        """Issue #2388: recall dropped the explicit year when "of" was omitted."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        cleaned, (start_ts, end_ts) = extract_time_expression(
            f"notes about backups {quarter} quarter 2020"
        )
        assert cleaned == "notes about backups"
        assert datetime.fromtimestamp(start_ts).date() == expected_start  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == expected_end  # noqa: DTZ006

    @pytest.mark.parametrize(
        "quarter", ["first", "second", "third", "fourth", "1st", "2nd", "3rd", "4th"]
    )
    def test_extract_explicit_quarter_year_with_or_without_of(
        self, monkeypatch, quarter
    ):
        """Both quarter-year spellings select the same year and clean the query."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        without_of = extract_time_expression(f"notes {quarter} quarter 2020")
        with_of = extract_time_expression(f"notes {quarter} quarter of 2020")
        assert without_of == with_of

    @pytest.mark.parametrize(
        ("query", "cleaned", "iso_date"),
        [
            ("second quarter 2020-05-01", "", "2020-05-01"),
            ("notes second quarter 2020-05-01", "notes", "2020-05-01"),
            (
                "second quarter 2020-05-01 about backups",
                "about backups",
                "2020-05-01",
            ),
            (
                "notes second quarter 2020-05-01 about backups",
                "notes about backups",
                "2020-05-01",
            ),
            ("notes 4th quarter 2020-05-01", "notes", "2020-05-01"),
            ("notes 2nd quarter 05/01/2020", "notes", "2020-05-01"),
        ],
    )
    def test_extract_quarter_keeps_following_full_date(
        self, monkeypatch, query, cleaned, iso_date
    ):
        """The quarter match must not swallow the year of a following date."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        assert extract_time_expression(query) == (
            cleaned,
            parse_time_expression(iso_date),
        )

    def test_between_month_names_across_new_year(self, monkeypatch):
        """Issue #2030: a cross-year month range came back inverted and matched nothing."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        for query, first, last in (
            ("between november and january", date(2025, 11, 1), date(2026, 1, 31)),
            ("between october and march", date(2025, 10, 1), date(2026, 3, 31)),
            ("between december and february", date(2025, 12, 1), date(2026, 2, 28)),
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert start_ts <= end_ts, query
            assert datetime.fromtimestamp(start_ts).date() == first, query  # noqa: DTZ006
            assert datetime.fromtimestamp(end_ts).date() == last, query  # noqa: DTZ006

        # Same-year ranges keep their year.
        start_ts, end_ts = parse_time_expression("between january and march")
        assert datetime.fromtimestamp(start_ts).date() == date(2026, 1, 1)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2026, 3, 31)  # noqa: DTZ006

    def test_between_month_names_before_the_end_month(self, monkeypatch):
        """Before the end month occurs, both months stay in last year (#2030 review)."""
        _freeze_clock(monkeypatch, date(2026, 2, 15))
        start_ts, end_ts = parse_time_expression("between january and march")
        assert datetime.fromtimestamp(start_ts).date() == date(2025, 1, 1)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2025, 3, 31)  # noqa: DTZ006

        start_ts, end_ts = parse_time_expression("between november and january")
        assert datetime.fromtimestamp(start_ts).date() == date(2025, 11, 1)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2026, 1, 31)  # noqa: DTZ006

    def test_cross_year_reanchor_keeps_explicit_month_years(self, monkeypatch):
        """Only a bare month name moves to the previous year (#2030 review)."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        # An explicit start year is not rewritten to the end's year, so this
        # inverted window still falls back to the single-expression parse.
        start_ts, _ = parse_time_expression("from January 2026 to March 2024")
        assert datetime.fromtimestamp(start_ts).year == 2026  # noqa: DTZ006
        start_ts, _ = parse_time_expression("between january 2026 and march 2024")
        assert datetime.fromtimestamp(start_ts).year == 2026  # noqa: DTZ006

        # Both years ahead of the current year: must not discard the start's
        # future year and mistakenly accept an inverted range.
        for q in (
            "between January 2028 and March 2027",
            "from January 2028 to March 2027",
        ):
            _, end_ts = parse_time_expression(q)
            # Falls back to single-expression parse (January), not March 2027
            assert datetime.fromtimestamp(end_ts).month == 1  # noqa: DTZ006

    def test_yearless_end_month_anchors_to_start_year(self, monkeypatch):
        """Issue #2304: bare end month after a dated start resolves forward."""
        _freeze_clock(monkeypatch, date(2026, 12, 21))
        for query, first, last in (
            ("between january 2025 and march", date(2025, 1, 1), date(2025, 3, 31)),
            ("from january 2025 to march", date(2025, 1, 1), date(2025, 3, 31)),
            (
                "between november 2024 and february",
                date(2024, 11, 1),
                date(2025, 2, 28),
            ),
            ("from november 2024 to february", date(2024, 11, 1), date(2025, 2, 28)),
            ("from november 2023 to february", date(2023, 11, 1), date(2024, 2, 29)),
            ("between march 2025 and march", date(2025, 3, 1), date(2025, 3, 31)),
            ("from march 2025 to march", date(2025, 3, 1), date(2025, 3, 31)),
            ("between jan 2025 and march", date(2025, 1, 1), date(2025, 3, 31)),
            ("from 15 jan 2025 to march", date(2025, 1, 15), date(2025, 3, 31)),
            ("between jan 15, 2025 and march", date(2025, 1, 15), date(2025, 3, 31)),
            ("from 2025-01-15 to march", date(2025, 1, 15), date(2025, 3, 31)),
            ("between 1/15/2025 and march", date(2025, 1, 15), date(2025, 3, 31)),
            ("from first quarter of 2025 to may", date(2025, 1, 1), date(2025, 5, 31)),
            # Mirror and explicit-year ranges keep their existing behavior.
            ("between march and may 2025", date(2025, 3, 1), date(2025, 5, 31)),
            (
                "between january 2025 and march 2026",
                date(2025, 1, 1),
                date(2026, 3, 31),
            ),
            (
                "between november 2025 and february",
                date(2025, 11, 1),
                date(2026, 2, 28),
            ),
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert datetime.fromtimestamp(start_ts).date() == first, query
            assert datetime.fromtimestamp(end_ts).date() == last, query

        # Relative start keeps the bare end at its most recent occurrence.
        rel_start, rel_end = parse_time_expression(
            "between 18 months ago and november"
        )
        assert datetime.fromtimestamp(rel_start).date() == date(2025, 6, 1)
        assert datetime.fromtimestamp(rel_end).date() == date(2026, 11, 30)

    def test_yearless_end_month_never_creates_future_window(self, monkeypatch):
        """A yearless end month only shortens; it never jumps past today (#1347)."""
        _freeze_clock(monkeypatch, date(2026, 2, 15))
        start_ts, end_ts = parse_time_expression("between january 2024 and march")
        assert datetime.fromtimestamp(start_ts).date() == date(2024, 1, 1)
        assert datetime.fromtimestamp(end_ts).date() == date(2024, 3, 31)

        # March 2026 is ahead of 2026-02-15, so bare "march" stays 2025-03;
        # the inverted range falls back to the explicit start month.
        for query in (
            "between january 2026 and march",
            "from january 2026 to march",
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert datetime.fromtimestamp(start_ts).date() == date(2026, 1, 1), query
            assert datetime.fromtimestamp(end_ts).date() == date(2026, 1, 31), query

        # An explicit future start year also must not drag a bare end month into
        # the future.
        _freeze_clock(monkeypatch, date(2026, 12, 21))
        for query in (
            "between january 2027 and march",
            "from january 2027 to march",
        ):
            start_ts, end_ts = parse_time_expression(query)
            assert datetime.fromtimestamp(start_ts).date() == date(2027, 1, 1), query
            assert datetime.fromtimestamp(end_ts).date() == date(2027, 1, 31), query

    def test_extract_yearless_end_month_range(self, monkeypatch):
        """Recall extraction shares the yearless end-month anchoring."""
        _freeze_clock(monkeypatch, date(2026, 12, 21))
        for query, first, last in (
            (
                "find notes between january 2025 and march about auth",
                date(2025, 1, 1),
                date(2025, 3, 31),
            ),
            (
                "find notes from january 2025 to march about auth",
                date(2025, 1, 1),
                date(2025, 3, 31),
            ),
        ):
            cleaned, (start_ts, end_ts) = extract_time_expression(query)
            assert cleaned == "find notes about auth", query
            assert datetime.fromtimestamp(start_ts).date() == first, query
            assert datetime.fromtimestamp(end_ts).date() == last, query

    def test_extract_between_month_years(self):
        """Extraction keeps complete month-year endpoints and removes them cleanly (#2086)."""
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "find meetings between January 2024 and March 2024 about budget"
        )
        assert cleaned == "find meetings about budget"
        assert datetime.fromtimestamp(start_ts) == datetime(2024, 1, 1, 0, 0, 0)
        end_dt = datetime.fromtimestamp(end_ts)
        assert (end_dt.year, end_dt.month, end_dt.day) == (2024, 3, 31)

        from_cleaned, (from_start, from_end) = extract_time_expression(
            "find meetings from January 2024 to March 2024 about budget"
        )
        assert from_cleaned == "find meetings about budget"
        assert (from_start, from_end) == (start_ts, end_ts)

    def test_extract_month_name_keeps_its_year(self, monkeypatch):
        """Issue #1997: recall searched the latest January and kept "2025" as text."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "memories from january 2025"
        )
        assert "memories" in cleaned
        assert "2025" not in cleaned
        assert datetime.fromtimestamp(start_ts).date() == date(2025, 1, 1)
        assert datetime.fromtimestamp(end_ts).date() == date(2025, 1, 31)

        _, bare_month = extract_time_expression("memories from january")
        assert bare_month == parse_time_expression("january")

    def test_extract_month_day_year(self, monkeypatch):
        """Recall kept "5, 2025" as search text."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        for query, cleaned, iso_query in (
            ("budget notes November 5, 2025", "budget notes", "2025-11-05"),
            (
                "budget notes from november 1, 2025 to november 10th, 2025",
                "budget notes",
                "from 2025-11-01 to 2025-11-10",
            ),
            (
                "budget notes between november 1 2025 and november 10 2025",
                "budget notes",
                "between 2025-11-01 and 2025-11-10",
            ),
        ):
            assert extract_time_expression(query) == (
                cleaned,
                parse_time_expression(iso_query),
            ), query

    def test_month_name_does_not_take_the_year_of_an_iso_date(self, monkeypatch):
        """A month name right before an ISO date took that date's year as its own."""
        _freeze_clock(monkeypatch, date(2026, 12, 10))
        for query in ("notes from march 1995-07-17", "notes from march 10 , 1995-07-17"):
            assert extract_time_expression(query)[1] == parse_time_expression(
                "1995-07-17"
            ), query

    def test_extract_time_expression(self):
        """Test extracting time expressions from queries"""
        # Test extraction with semantic content
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "find meetings from last week about project updates"
        )
        
        assert "meetings" in cleaned
        assert "project updates" in cleaned
        assert "last week" not in cleaned
        assert start_ts is not None
        assert end_ts is not None
        
        # Test multiple time expressions
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "yesterday in the morning I had coffee"
        )
        
        assert "coffee" in cleaned
        assert "yesterday" not in cleaned
        assert "in the morning" not in cleaned

    def test_extract_keeps_the_morning_window(self):
        """`yesterday morning` is the morning, not the whole day plus the word morning."""
        cleaned, (start_ts, end_ts) = extract_time_expression("notes from yesterday morning")
        assert "notes" in cleaned
        assert "yesterday" not in cleaned
        assert "morning" not in cleaned
        direct_start, direct_end = parse_time_expression("yesterday morning")
        assert (start_ts, end_ts) == (direct_start, direct_end)
        assert datetime.fromtimestamp(start_ts).hour == 5
        assert datetime.fromtimestamp(end_ts).hour == 11

        ago_cleaned, (ago_start, ago_end) = extract_time_expression("3 days ago morning")
        assert ago_cleaned == ""
        assert (ago_start, ago_end) == parse_time_expression("3 days ago morning")

    def test_extract_reverse_daypart_and_overnight_window(self):
        """Reverse-order dayparts are removed and night crosses midnight."""
        today = date.today()
        cleaned, (start_ts, end_ts) = extract_time_expression("notes morning today")
        assert cleaned == "notes"
        assert datetime.fromtimestamp(start_ts) == datetime(
            today.year, today.month, today.day, 5
        )
        assert datetime.fromtimestamp(end_ts) == datetime(
            today.year, today.month, today.day, 11, 59, 59
        )

        cleaned, (start_ts, end_ts) = extract_time_expression("notes night yesterday")
        assert cleaned == "notes"
        yesterday = today - timedelta(days=1)
        assert datetime.fromtimestamp(start_ts) == datetime(
            yesterday.year, yesterday.month, yesterday.day, 22
        )
        assert datetime.fromtimestamp(end_ts) == datetime(
            today.year, today.month, today.day, 4, 59, 59
        )

    def test_extract_recently_does_not_leave_ly(self):
        """`recently` was matched as `recent`, so the search text kept `ly`."""
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "what did we decide recently about auth"
        )
        assert cleaned == "what did we decide about auth"
        assert start_ts is not None and end_ts is not None
        assert 6 <= (end_ts - start_ts) / 86400 <= 8

        lately_cleaned, (lately_start, _) = extract_time_expression(
            "lately the auth service failed"
        )
        assert lately_cleaned == "the auth service failed"
        assert lately_start is not None

    @pytest.mark.parametrize(
        "query", ["last 2 weekdays", "last 3 monthly reports", "blast 2 weeks"]
    )
    def test_last_n_periods_requires_whole_words(self, query):
        assert parse_time_expression(query) == (None, None)
        assert extract_time_expression(query) == (query, (None, None))

    def test_extract_last_n_periods(self, monkeypatch):
        """Issue #2267: `last 2 weeks` was not extracted, so another word set the window."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        two_weeks = parse_time_expression("last 2 weeks")
        assert datetime.fromtimestamp(two_weeks[0]) == datetime(2026, 10, 26)  # noqa: DTZ006

        # "recent" alone is 7 days, "during summer" the season.
        for query, search_text in (
            ("recent auth notes from the last 2 weeks", "auth notes from the"),
            ("project progress in the last 2 weeks during summer", "project progress in the"),
        ):
            cleaned, window = extract_time_expression(query)
            assert window == two_weeks, query
            assert cleaned == search_text

        # Nothing but the time expression: time-only recall, no search text.
        for query in ("last 3 days", "last 6 months", "last 1 year"):
            cleaned, window = extract_time_expression(query)
            assert cleaned == "", query
            assert window == parse_time_expression(query)

    def test_day_before_yesterday_is_two_days_ago(self, monkeypatch):
        """Issue #2029: "day before yesterday" was parsed as yesterday."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        start_ts, end_ts = parse_time_expression("day before yesterday")
        assert datetime.fromtimestamp(start_ts) == datetime(2026, 11, 13)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts) == datetime(  # noqa: DTZ006
            2026, 11, 13, 23, 59, 59, 999999
        )

        start_ts, end_ts = parse_time_expression("day before yesterday morning")
        assert datetime.fromtimestamp(start_ts) == datetime(2026, 11, 13, 5)  # noqa: DTZ006
        assert datetime.fromtimestamp(end_ts).date() == date(2026, 11, 13)  # noqa: DTZ006

        # Plain "yesterday" is unchanged.
        start_ts, _ = parse_time_expression("yesterday")
        assert datetime.fromtimestamp(start_ts).date() == date(2026, 11, 14)  # noqa: DTZ006

    def test_extract_day_before_yesterday(self, monkeypatch):
        """Issue #2029: extraction kept "day before" in the search text."""
        _freeze_clock(monkeypatch, date(2026, 11, 15))
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "notes from the day before yesterday about auth"
        )
        assert "day" not in cleaned
        assert "before" not in cleaned
        assert "yesterday" not in cleaned
        assert "auth" in cleaned
        assert (start_ts, end_ts) == parse_time_expression("day before yesterday")

        cleaned, (start_ts, end_ts) = extract_time_expression(
            "notes day before yesterday evening"
        )
        assert cleaned == "notes"
        assert (start_ts, end_ts) == parse_time_expression("day before yesterday evening")

    def test_edge_cases(self):
        """Test edge cases and error handling"""
        # Test empty string
        start_ts, end_ts = parse_time_expression("")
        assert start_ts is None
        assert end_ts is None
        
        # Test invalid date format
        start_ts, end_ts = parse_time_expression("13/32/2024")  # Invalid month and day
        assert start_ts is None
        assert end_ts is None
        
        # Test nonsense string
        start_ts, end_ts = parse_time_expression("random gibberish text")
        assert start_ts is None
        assert end_ts is None
    
    def test_this_period_expressions(self):
        """Test 'this X' period expressions"""
        # This week
        start_ts, end_ts = parse_time_expression("this week")
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)
        
        # Should include today
        today = date.today()
        assert start_dt.date() <= today <= end_dt.date()
        
        # This month
        start_ts, end_ts = parse_time_expression("this month")
        start_dt = datetime.fromtimestamp(start_ts)
        assert start_dt.month == datetime.now().month
        assert start_dt.year == datetime.now().year
    
    def test_recent_expressions(self):
        """Test 'recent' and similar expressions"""
        start_ts, end_ts = parse_time_expression("recently")
        assert start_ts is not None
        assert end_ts is not None
        
        # Should default to last 7 days
        days_diff = (end_ts - start_ts) / (24 * 3600)
        assert 6 <= days_diff <= 8  # Allow for some time variance


class TestBareSeasonAndMonthContext:
    """A bare season or month name is a date filter only with time context."""

    @pytest.mark.parametrize(
        "query",
        [
            "Spring Boot config",
            "fallback config",
            "March of the Penguins notes",
            "what may happen next",
            "notes on fall protection",
            "notes next spring",
            "next march",
        ],
    )
    def test_without_context_it_is_search_text(self, query):
        """No context word, or only next before it, leaves the query as search text."""
        assert extract_time_expression(query) == (query, (None, None))

    @pytest.mark.parametrize(
        "query, cleaned, period",
        [
            ("notes in spring", "notes", "spring"),
            ("Notes DURING summer", "Notes", "summer"),
            ("notes since march", "notes", "march"),
            ("notes last march", "notes", "march"),
            ("Notes Last March", "Notes", "march"),
            ("notes until june", "notes", "june"),
            ("notes this march", "notes", "march"),
            ("Spring Boot config in spring", "Spring Boot config", "spring"),
        ],
    )
    def test_time_context_keeps_the_filter(self, query, cleaned, period):
        assert extract_time_expression(query) == (
            cleaned,
            parse_time_expression(period),
        )

    @pytest.mark.parametrize(
        "query, cleaned, period",
        [
            (
                "plugin spring boot config in spring",
                "plugin spring boot config",
                "spring",
            ),
            ("login march notes in march", "login march notes", "march"),
            ("notes in spring and plugin spring", "notes and plugin spring", "spring"),
        ],
    )
    def test_only_the_matched_span_leaves_the_search_text(self, query, cleaned, period):
        """The accepted "in spring" also ends "plugin spring": cut by position, not by text."""
        assert extract_time_expression(query) == (
            cleaned,
            parse_time_expression(period),
        )

    @pytest.mark.parametrize(
        "query", ["january", "January", "spring", "Autumn", "  march  "]
    )
    def test_a_query_that_is_only_the_word_still_filters(self, query):
        cleaned, window = extract_time_expression(query)
        assert cleaned == ""
        assert window[0] is not None and window[1] is not None
        assert window == parse_time_expression(query)

    def test_explicit_dates_need_no_context(self):
        cleaned, window = extract_time_expression("notes march 2024")
        assert cleaned == "notes"
        assert window == parse_time_expression("march 2024")

        cleaned, window = extract_time_expression("notes from january to march")
        assert cleaned == "notes"
        assert window == parse_time_expression("from january to march")

    @pytest.mark.parametrize(
        "query",
        [
            "changes in spring boot config",
            "bug in Spring Boot",
            "migrate from Spring Boot 2",
            "changes in the spring boot docs",
            "history of the spring boot project",
            "docs in spring.io",
            "config in spring-boot",
            "notes in spring android build",
            "config in spring order",
            "the spring release notes",
            "notes about the summer sale",
        ],
    )
    def test_a_name_after_the_context_word_is_search_text(self, query):
        """A context word before "Spring Boot" does not make it a date."""
        assert extract_time_expression(query) == (query, (None, None))

    @pytest.mark.parametrize(
        "query, cleaned, period",
        [
            ("notes in spring", "notes", "spring"),
            ("notes in spring and auth", "notes and auth", "spring"),
            ("notes in spring or auth", "notes or auth", "spring"),
            ("notes in SPRING AND auth", "notes AND auth", "spring"),
        ],
    )
    def test_end_of_query_and_or_after_the_word_is_a_date(self, query, cleaned, period):
        assert extract_time_expression(query) == (
            cleaned,
            parse_time_expression(period),
        )

    @pytest.mark.parametrize(
        "query, period",
        [
            ("what did we ship in march?", "march"),
            ("notes in spring, auth", "spring"),
            ("notes in spring.", "spring"),
            ("notes (in spring)", "spring"),
        ],
    )
    def test_punctuation_after_the_word_is_a_date(self, query, period):
        cleaned, window = extract_time_expression(query)
        assert window == parse_time_expression(period)
        assert period not in cleaned.lower()
        assert cleaned.startswith(("notes", "what did we ship"))

    @pytest.mark.parametrize(
        "query, cleaned, period",
        [
            ("notes in march about docker", "notes about docker", "march"),
            ("in march we chose sqlite", "we chose sqlite", "march"),
            ("notes in june for auth", "notes for auth", "june"),
            ("notes during summer with docker", "notes with docker", "summer"),
            ("notes in march on auth", "notes on auth", "march"),
            ("since march I have used sqlite", "I have used sqlite", "march"),
            ("notes in march i chose sqlite", "notes i chose sqlite", "march"),
            ("Notes IN MARCH ABOUT docker", "Notes ABOUT docker", "march"),
        ],
    )
    def test_a_word_that_carries_the_request_on_keeps_the_filter(
        self, query, cleaned, period
    ):
        """about, for, with, on, we and I after the word continue the request."""
        assert extract_time_expression(query) == (
            cleaned,
            parse_time_expression(period),
        )

    @pytest.mark.parametrize(
        "query",
        [
            "in Spring Boot",
            "after fall detection",
            "notes in Spring Boot about docker",
            "from Spring Web docs",
            "before fall onboarding",
            "after fall injury report",
        ],
    )
    def test_a_name_stays_search_text_when_nothing_continues_the_request(self, query):
        """Only whole words continue the request: Web, onboarding and injury do not."""
        assert extract_time_expression(query) == (query, (None, None))

    @pytest.mark.parametrize(
        "query, cleaned, period",
        [
            ("what happened in the spring", "what happened", "spring"),
            ("notes during the summer", "notes", "summer"),
            ("notes end of march", "notes end", "march"),
            ("notes early march", "notes", "march"),
            ("notes mid march", "notes", "march"),
            ("notes mid-march", "notes", "march"),
            ("notes late march", "notes", "march"),
            ("notes past spring", "notes", "spring"),
            ("Notes EARLY March", "Notes", "march"),
        ],
    )
    def test_article_and_period_words_keep_the_filter(self, query, cleaned, period):
        """"in the spring", "end of march", "early march", "past spring" are dates."""
        assert extract_time_expression(query) == (
            cleaned,
            parse_time_expression(period),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestWeekendExpressions:
    """'weekend' must not be read as 'week' (Mon-Sun)."""

    @staticmethod
    def _days(result):
        start, end = result
        return datetime.fromtimestamp(start).date(), datetime.fromtimestamp(end).date()

    @pytest.mark.parametrize(
        "today, expected",
        [
            (date(2026, 12, 23), (date(2026, 12, 19), date(2026, 12, 20))),  # Wednesday
            (date(2026, 12, 27), (date(2026, 12, 19), date(2026, 12, 20))),  # Sunday
        ],
    )
    def test_last_weekend_is_previous_saturday_and_sunday(
        self, monkeypatch, today, expected
    ):
        _freeze_clock(monkeypatch, today)
        assert self._days(parse_time_expression("last weekend")) == expected

    @pytest.mark.parametrize(
        "today, expected",
        [
            (date(2026, 12, 23), (date(2026, 12, 26), date(2026, 12, 27))),  # Wednesday
            (date(2026, 12, 27), (date(2026, 12, 26), date(2026, 12, 27))),  # Sunday
        ],
    )
    def test_this_weekend_is_saturday_and_sunday_of_this_week(
        self, monkeypatch, today, expected
    ):
        _freeze_clock(monkeypatch, today)
        assert self._days(parse_time_expression("this weekend")) == expected

    def test_extract_removes_weekend_from_search_text(self, monkeypatch):
        _freeze_clock(monkeypatch, date(2026, 12, 23))
        cleaned, result = extract_time_expression("notes from last weekend")
        assert cleaned == "notes from"
        assert self._days(result) == (date(2026, 12, 19), date(2026, 12, 20))


class TestLastWeekdayAndThisMorning:
    """The documented "last Tuesday", "last Tuesday morning" and "this morning"."""

    @pytest.fixture(autouse=True)
    def _wednesday(self, monkeypatch):
        _freeze_clock(monkeypatch, date(2026, 12, 23))

    @staticmethod
    def _window(result):
        return tuple(
            datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") for ts in result
        )

    @pytest.mark.parametrize(
        "query, day",
        [
            ("last Thursday", "2026-12-17"),
            ("last Friday", "2026-12-18"),
            ("last Saturday", "2026-12-19"),
            ("last Sunday", "2026-12-20"),
            ("last Monday", "2026-12-21"),
            ("last Tuesday", "2026-12-22"),
            ("last Wednesday", "2026-12-16"),  # today is a Wednesday
        ],
    )
    def test_last_weekday_is_the_most_recent_one_before_today(self, query, day):
        expected = (f"{day} 00:00", f"{day} 23:59")
        assert self._window(parse_time_expression(query)) == expected
        cleaned, window = extract_time_expression(f"notes {query} about docker")
        assert cleaned == "notes about docker"
        assert self._window(window) == expected

    @pytest.mark.parametrize(
        "query, expected",
        [
            ("this morning", ("2026-12-23 05:00", "2026-12-23 11:59")),
            ("This afternoon", ("2026-12-23 13:00", "2026-12-23 17:59")),
            ("this evening", ("2026-12-23 18:00", "2026-12-23 21:59")),
            ("last Tuesday morning", ("2026-12-22 05:00", "2026-12-22 11:59")),
            ("Last night", ("2026-12-22 22:00", "2026-12-23 04:59")),
            (
                "from last night to this morning",
                ("2026-12-22 22:00", "2026-12-23 11:59"),
            ),
            (
                "between last Monday and last night",
                ("2026-12-21 00:00", "2026-12-23 04:59"),
            ),
            (
                "from 2026-12-20 to last night",
                ("2026-12-20 00:00", "2026-12-23 04:59"),
            ),
            (
                "between 12/20/2026 and last night",
                ("2026-12-20 00:00", "2026-12-23 04:59"),
            ),
            (
                "from last week to last night",
                ("2026-12-14 00:00", "2026-12-23 04:59"),
            ),
            (
                "from 2026-12-20 to last Tuesday",
                ("2026-12-20 00:00", "2026-12-22 23:59"),
            ),
            (
                "from last week to last Tuesday morning",
                ("2026-12-14 00:00", "2026-12-22 11:59"),
            ),
            (
                "between last week and this morning",
                ("2026-12-14 00:00", "2026-12-23 11:59"),
            ),
            (
                "from last Monday to this morning",
                ("2026-12-21 00:00", "2026-12-23 11:59"),
            ),
            (
                "between last Friday and last Monday",
                ("2026-12-18 00:00", "2026-12-21 23:59"),
            ),
        ],
    )
    def test_dayparts_and_ranges(self, query, expected):
        assert self._window(parse_time_expression(query)) == expected
        cleaned, window = extract_time_expression(f"notes {query}")
        assert cleaned == "notes"
        assert self._window(window) == expected

    @pytest.mark.parametrize(
        "query, other_time",
        [
            ("last Monday, March 2, 2026", "2026-03-02"),
            ("last Friday december 5 2025", "2025-12-05"),
            ("last Friday in early march", "march"),
            ("last Friday of march", "march"),
            ("last Friday in the summer", "summer"),
            ("last week and this morning", "last week"),
            ("last night in early march", "march"),
            ("from 2026-12-20 to last night of the trip", "2026-12-20"),
            ("from 2026-12-20 to last Friday of the month", "2026-12-20"),
        ],
    )
    def test_another_time_in_the_query_wins(self, query, other_time):
        expected = parse_time_expression(other_time)
        assert expected[0] is not None
        assert parse_time_expression(query) == expected
        assert extract_time_expression(query)[1] == expected

    @pytest.mark.parametrize(
        "query",
        [
            "from last Monday to last Friday",
            "between last Monday and last Friday",
            "from this morning to last night",
            "between this morning and last night",
        ],
    )
    def test_a_range_that_runs_backwards_is_not_cut_to_one_day(self, query):
        assert parse_time_expression(query) == (None, None)
        assert extract_time_expression(query) == (query, (None, None))

    @pytest.mark.parametrize(
        "query",
        [
            "Tuesday deploys",
            "last mondays",
            "last friday of the month",
            "last night of the trip",
        ],
    )
    def test_other_text_stays_search_text(self, query):
        assert extract_time_expression(query) == (query, (None, None))


class TestNamedPeriodWithYear:
    """Regression tests for seasons and holidays followed by an explicit year."""

    def test_season_with_year(self):
        start_ts, end_ts = parse_time_expression("summer 2023")
        assert datetime.fromtimestamp(start_ts).date() == date(2023, 6, 21)
        assert datetime.fromtimestamp(end_ts).date() == date(2023, 9, 22)

        cleaned, (ext_start, ext_end) = extract_time_expression("notes from summer 2023")
        assert cleaned.strip() == "notes from"
        assert (ext_start, ext_end) == (start_ts, end_ts)

    def test_winter_with_year(self):
        start_ts, end_ts = parse_time_expression("winter 2024")
        assert datetime.fromtimestamp(start_ts).date() == date(2024, 12, 21)
        assert datetime.fromtimestamp(end_ts).date() == date(2025, 3, 19)

    def test_holiday_with_year(self):
        start_ts, end_ts = parse_time_expression("christmas 2023")
        assert datetime.fromtimestamp(start_ts).date() == date(2023, 12, 22)
        assert datetime.fromtimestamp(end_ts).date() == date(2023, 12, 28)

        cleaned, (ext_start, ext_end) = extract_time_expression("christmas 2023")
        assert cleaned.strip() == ""
        assert (ext_start, ext_end) == (start_ts, end_ts)

    def test_between_named_periods_with_years(self):
        cleaned, (start_ts, end_ts) = extract_time_expression(
            "between summer 2023 and christmas 2023"
        )
        assert cleaned.strip() == ""
        assert datetime.fromtimestamp(start_ts).date() == date(2023, 6, 21)
        assert datetime.fromtimestamp(end_ts).date() == date(2023, 12, 28)

