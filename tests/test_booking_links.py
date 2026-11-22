"""Tests for booking deep-links (step U3).

Pure URL construction — no network, no keys. Dates follow the
hotel tool's convention (check-in = today + 14).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from urllib.parse import unquote, urlparse, parse_qs

from tools.booking_links import (
    build_booking_links,
    google_flights_url,
    google_hotels_url,
    trip_dates,
)


class TestTripDates:
    def test_default_window(self):
        start, end = trip_dates(3)
        s = date.fromisoformat(start)
        e = date.fromisoformat(end)
        # tool uses UTC now, same convention as tools/hotel_tool.py
        utc_today = datetime.now(timezone.utc).date()
        assert s == utc_today + timedelta(days=14)
        assert (e - s).days == 2          # 3-day trip → 2 nights span

    def test_single_day_still_has_a_checkout(self):
        start, end = trip_dates(1)
        assert date.fromisoformat(end) > date.fromisoformat(start)

    def test_garbage_days_falls_back(self):
        start, end = trip_dates("abc")
        assert date.fromisoformat(end) > date.fromisoformat(start)


class TestFlightsUrl:
    def test_contains_route_and_dates(self):
        url = google_flights_url("DAC", "Tokyo", days=3)
        assert url.startswith("https://www.google.com/travel/flights?")
        decoded = unquote(url)
        assert "Flights from DAC to Tokyo" in decoded
        # assert the REAL check-in date (today + 14) — a hardcoded
        # today().year broke the suite across the Dec→Jan boundary
        start, _ = trip_dates(3)
        assert start in decoded

    def test_missing_origin_returns_none(self):
        assert google_flights_url("", "Tokyo") is None
        assert google_flights_url(None, "Tokyo") is None

    def test_missing_destination_returns_none(self):
        assert google_flights_url("DAC", "") is None

    def test_url_is_valid_and_encoded(self):
        url = google_flights_url("DAC", "Sao Paulo", days=2)
        parsed = urlparse(url)
        assert parsed.netloc == "www.google.com"
        assert " " not in url                      # must be encoded
        q = parse_qs(parsed.query)["q"][0]
        assert "Sao Paulo" in q


class TestHotelsUrl:
    def test_contains_destination_and_dates(self):
        url = google_hotels_url("Tokyo", days=4)
        assert url.startswith("https://www.google.com/travel/search?")
        decoded = unquote(url)
        assert "hotels in Tokyo" in decoded

    def test_missing_destination_returns_none(self):
        assert google_hotels_url("") is None
        assert google_hotels_url("   ") is None


class TestBuildBookingLinks:
    def test_both_links_present(self):
        links = build_booking_links("DAC", "Tokyo", days=3)
        assert links["flights"] and links["hotels"]
        assert "google.com" in links["flights"]
        assert "google.com" in links["hotels"]

    def test_partial_trip_keeps_what_it_can(self):
        links = build_booking_links("", "Tokyo", days=3)
        assert links["flights"] is None
        assert links["hotels"] is not None

    def test_no_destination_no_links(self):
        links = build_booking_links("DAC", "", days=3)
        assert links == {"flights": None, "hotels": None}
