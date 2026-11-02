"""Booking deep-links (step U3) — pure URL construction, no API.

Builds Google Flights / Google Hotels search URLs from the finished
itinerary so the traveller can open a pre-filled search in one click.
Dates follow the hotel tool's existing convention (check-in =
today + 14) — these are search pre-fills the user can adjust on
Google, not claims about the trip. Missing origin/destination means
no link (never a broken or misleading one).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

CHECK_IN_OFFSET_DAYS = 14  # same convention as tools/hotel_tool.py


def _now() -> datetime:
    return datetime.now(timezone.utc)


def trip_dates(days: Any) -> tuple[str, str]:
    """(check_in, check_out) ISO dates: today+14 → +N-1 nights."""
    try:
        n = max(int(days or 2), 1)
    except (TypeError, ValueError):
        n = 2
    check_in = (_now() + timedelta(days=CHECK_IN_OFFSET_DAYS)).date()
    check_out = check_in + timedelta(days=max(n - 1, 1))
    return check_in.isoformat(), check_out.isoformat()


def google_flights_url(
    origin: str, destination: str, days: Any = None
) -> str | None:
    """Pre-filled Google Flights search, or None without both endpoints."""
    o = (origin or "").strip()
    d = (destination or "").strip()
    if not o or not d:
        return None
    start, end = trip_dates(days)
    query = f"Flights from {o} to {d} on {start} through {end}"
    return f"https://www.google.com/travel/flights?hl=en&q={quote(query)}"


def google_hotels_url(destination: str, days: Any = None) -> str | None:
    """Pre-filled Google Hotels search, or None without a destination."""
    d = (destination or "").strip()
    if not d:
        return None
    start, end = trip_dates(days)
    query = f"hotels in {d} from {start} to {end}"
    return f"https://www.google.com/travel/search?hl=en&q={quote(query)}"


def build_booking_links(
    origin: str = "", destination: str = "", days: Any = None
) -> dict[str, str | None]:
    """Links dict for the assembler / report pages."""
    return {
        "flights": google_flights_url(origin, destination, days),
        "hotels": google_hotels_url(destination, days),
    }
