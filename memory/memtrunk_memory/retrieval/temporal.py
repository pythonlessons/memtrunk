"""Deterministic query time-window extraction.

Parses explicit time references out of a recall query ("last week", "in March
2023", "two days ago", "on May 5") into a concrete ``(start_iso, end_iso)``
window relative to a *now* anchor, so recall can hard-filter its candidate pool
to the referenced period — the field's research (LongMemEval; Zep's temporal
handling) puts this at +7–11% on temporal questions.

Pure functions, no I/O, English-only (matches the shipped reranker's stance).
Precision over recall: a query with no *unambiguous* time reference returns
None and recall behaves exactly as before — a wrong window is strictly worse
than no window, so every pattern requires disambiguating context (month names
only match with a preposition/day/year attached: "in May", "May 5", "May 2023"
— never bare "may", which is usually the modal verb).

Both window edges are padded by one day: haystack timestamps and the *now*
anchor may sit in different timezones, and LongMemEval-style "N days ago"
arithmetic is calendar-fuzzy — the pad absorbs both without admitting rows a
human would call out-of-window.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from itertools import accumulate

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_MONTH_ALT = "|".join(_MONTHS)

# Explicit dates: 2023-05-14 / 2023/05/14
_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
# "May 5", "May 5th, 2023", "5 May 2023" — month name with an adjacent day.
_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*(?:,\s*)?(\d{{4}}))?\b", re.I
)
_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_ALT})(?:\s*(?:,\s*)?(\d{{4}}))?\b", re.I
)
# "in March", "in March 2023", "during August", "since June 2024" — month with a
# preposition (the context that rules out modal "may").
_PREP_MONTH_RE = re.compile(
    rf"\b(?:in|during|since|of|for)\s+({_MONTH_ALT})(?:\s+(\d{{4}}))?\b", re.I
)
# "May 2023" — month name directly followed by a year is unambiguous even bare.
_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_ALT})\s+(\d{{4}})\b", re.I)
# Relative: "3 days ago", "two weeks ago", "a month ago"
_WORD_NUMS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_AGO_RE = re.compile(
    rf"\b(\d{{1,3}}|{'|'.join(_WORD_NUMS)})\s+(day|week|month|year)s?\s+ago\b", re.I
)
_NAMED_RE = re.compile(
    r"\b(yesterday|today|last\s+night|last\s+week|this\s+week|last\s+month|"
    r"this\s+month|last\s+year|this\s+year|last\s+weekend)\b",
    re.I,
)

_PAD = timedelta(days=1)


def _parse_now(now: str) -> datetime:
    dt = datetime.fromisoformat(now.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _day(anchor: datetime) -> datetime:
    return anchor.replace(hour=0, minute=0, second=0, microsecond=0)


def _month_start(anchor: datetime) -> datetime:
    return _day(anchor).replace(day=1)


def _add_months(dt: datetime, months: int) -> datetime:
    month_index = dt.month - 1 + months
    year = dt.year + month_index // 12
    return dt.replace(year=year, month=month_index % 12 + 1, day=1)


def _recent_month(now: datetime, month: int, year: int | None) -> tuple[datetime, datetime]:
    """[start, end) of the given month — the most recent past occurrence when no
    year is given (a query about "in March" asked in January means LAST March)."""
    if year is None:
        year = now.year if month <= now.month else now.year - 1
    start = datetime(year, month, 1, tzinfo=now.tzinfo)
    return start, _add_months(start, 1)


def _named_window(phrase: str, now: datetime) -> tuple[datetime, datetime]:
    day = _day(now)
    monday = day - timedelta(days=day.weekday())
    if phrase in ("yesterday", "last night"):
        return day - timedelta(days=1), day
    if phrase == "today":
        return day, day + timedelta(days=1)
    if phrase == "last week":
        return monday - timedelta(days=7), monday
    if phrase == "this week":
        return monday, day + timedelta(days=1)
    if phrase == "last weekend":
        # The Sat+Sun before this week's Monday.
        return monday - timedelta(days=2), monday
    if phrase == "last month":
        this_month = _month_start(now)
        return _add_months(this_month, -1), this_month
    if phrase == "this month":
        return _month_start(now), day + timedelta(days=1)
    if phrase == "last year":
        jan1 = datetime(now.year, 1, 1, tzinfo=now.tzinfo)
        return jan1.replace(year=now.year - 1), jan1
    # "this year"
    return datetime(now.year, 1, 1, tzinfo=now.tzinfo), day + timedelta(days=1)


def _ago_window(count: int, unit: str, now: datetime) -> tuple[datetime, datetime]:
    day = _day(now)
    if unit == "day":
        start = day - timedelta(days=count)
        return start, start + timedelta(days=1)
    if unit == "week":
        # The full calendar week containing (now - N weeks).
        target = day - timedelta(weeks=count)
        monday = target - timedelta(days=target.weekday())
        return monday, monday + timedelta(days=7)
    if unit == "month":
        target = _add_months(_month_start(now), -count)
        return target, _add_months(target, 1)
    # year
    start = datetime(now.year - count, 1, 1, tzinfo=now.tzinfo)
    return start, start.replace(year=start.year + 1)


def has_relative_offset(text: str) -> bool:
    """True when *text* names a relative offset ("3 days ago", "two weeks ago").

    Exposes the one ``_AGO_RE`` table to memory/retrieval/query_construction.py's
    question-type
    classifier, which wants this specific high-precision signal WITHOUT the rest of
    parse_time_window's deliberately broader reference set (bare month names and
    "last week"-style phrases fire on counting questions just as often as on
    temporal-reasoning ones).
    """
    return _AGO_RE.search(text) is not None


def parse_time_window(query: str, *, now: str) -> tuple[str, str] | None:
    """Extract an explicit time window from *query* relative to *now* (ISO-8601).

    Returns ``(start_iso, end_iso)`` — both UTC "Z" strings, padded ±1 day — or
    None when the query carries no unambiguous time reference (or *now* is
    unparseable). Multiple references produce their envelope (min start, max
    end), which covers "between March and May" for free.
    """
    try:
        anchor = _parse_now(now)
    except (ValueError, AttributeError):
        return None

    windows: list[tuple[datetime, datetime]] = []

    for match in _NAMED_RE.finditer(query):
        phrase = re.sub(r"\s+", " ", match.group(1).lower())
        windows.append(_named_window(phrase, anchor))

    for match in _AGO_RE.finditer(query):
        raw_count, unit = match.group(1).lower(), match.group(2).lower()
        count = _WORD_NUMS.get(raw_count) or int(raw_count)
        windows.append(_ago_window(count, unit, anchor))

    for match in _ISO_DATE_RE.finditer(query):
        year, month, day_num = (int(g) for g in match.groups())
        try:
            start = datetime(year, month, day_num, tzinfo=anchor.tzinfo)
        except ValueError:
            continue
        windows.append((start, start + timedelta(days=1)))

    seen_spans: set[tuple[int, int]] = set()
    for pattern, groups in (
        (_MONTH_DAY_RE, ("month", "day", "year")),
        (_DAY_MONTH_RE, ("day", "month", "year")),
    ):
        for match in pattern.finditer(query):
            seen_spans.add(match.span())
            parts = dict(zip(groups, match.groups()))
            month = _MONTHS[parts["month"].lower()]
            parsed_year = int(parts["year"]) if parts["year"] else None
            try:
                day_num = int(parts["day"])
                month_start, _month_end = _recent_month(anchor, month, parsed_year)
                start = month_start.replace(day=day_num)
            except ValueError:
                continue
            windows.append((start, start + timedelta(days=1)))

    # A sorted start list and the furthest end so far answer "is this position in a span" with one
    # bisection.
    covered = sorted(seen_spans)
    starts = [start for start, _end in covered]
    reach = list(accumulate((end for _start, end in covered), max))
    for pattern in (_PREP_MONTH_RE, _MONTH_YEAR_RE):
        for match in pattern.finditer(query):
            # Skip month mentions already consumed as a month+day date above.
            position = match.start(1)
            if (at := bisect_right(starts, position)) and position < reach[at - 1]:
                continue
            month = _MONTHS[match.group(1).lower()]
            parsed_year = int(match.group(2)) if match.group(2) else None
            windows.append(_recent_month(anchor, month, parsed_year))

    if not windows:
        return None

    start = min(w[0] for w in windows) - _PAD
    end = max(w[1] for w in windows) + _PAD

    def _iso(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    return _iso(start), _iso(end)


__all__ = ["has_relative_offset", "parse_time_window"]
