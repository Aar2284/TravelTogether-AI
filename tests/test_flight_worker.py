"""Tests for the Flight Worker (eval fixes, 2026-12-13).

The worker must build its search route from the parsed plan
(origin/destination), never from free-text user phrasing — the tool's
from/to parser breaks on real sentence order ("in Goa from Dhaka") and
silently returns an unfiltered global list.

U6: the Kiwi.com fare lookup is stubbed offline in every test. A fare
replaces the status-only items with ONE gate-verifiable item; when the
fare tool fails (or raises), the worker keeps today's behavior and
never breaks the trip.
"""

from __future__ import annotations

from backend.workers import flight_worker as fw

_STATUS_RAW = (
    "Live flights from DAC to NRT\n\n---\n\n"
    "Airline: Cathay Pacific\nFlight: CX063\nStatus: scheduled\n\n"
    "Departure:\n- Airport: Hazrat Shahjalal Intl\n- IATA: DAC\n"
    "Arrival:\n- Airport: Narita Intl\n- IATA: NRT"
)


def _state(**over):
    base = {
        "origin": "DAC",
        "destination": "TYO",
        "user_query": "5 days in Tokyo from Dhaka, budget 3000 USD",
        "budget_total": 3000,
        "currency": "USD",
        "days": 7,
        "agent_log": [],
        "llm_calls": 3,
    }
    base.update(over)
    return base


def _fare():
    return {
        "price": 816.0,
        "currency": "USD",
        "quoted_currency": "USD",
        "booking_url": "https://kiwi.com/u/abc",
        "carrier": "Cathay Pacific",
        "stops": 1,
        "departure": "2026-12-29T23:15:00",
        "source": "kiwi.com search-flight (MCP)",
    }


def _capture(monkeypatch, raw="Flight API error: none", fare=None):
    seen: dict = {}

    def fake_search(query, limit=5):
        seen["query"] = query
        return raw

    def fake_fare(dep, arr, days=None, currency=""):
        seen["fare_args"] = (dep, arr, days, currency)
        return fare

    monkeypatch.setattr(fw, "search_flights", fake_search)
    monkeypatch.setattr(fw, "search_fare", fake_fare)
    return seen


def test_route_built_from_state_not_user_query(monkeypatch):
    seen = _capture(monkeypatch)
    fw.flight_worker(_state(), emit=lambda t, d: None)
    assert seen["query"] == "flights from DAC to TYO"


def test_route_falls_back_to_query_when_plan_missing(monkeypatch):
    seen = _capture(monkeypatch)
    fw.flight_worker(
        _state(origin="", destination=""), emit=lambda t, d: None
    )
    assert seen["query"] == "5 days in Tokyo from Dhaka, budget 3000 USD"


def test_llm_calls_preserved(monkeypatch):
    _capture(monkeypatch)
    out = fw.flight_worker(_state(llm_calls=5), emit=lambda t, d: None)
    assert out["llm_calls"] == 5


def test_fare_replaces_status_items(monkeypatch):
    seen = _capture(monkeypatch, raw=_STATUS_RAW, fare=_fare())
    out = fw.flight_worker(_state(), emit=lambda t, d: None)

    items = out["flight_items"]
    assert len(items) == 1  # one verifiable item, not N unknowns
    item = items[0]
    assert item["cost"] == 816.0
    assert item["currency"] == "USD"
    assert item["booking_url"] == "https://kiwi.com/u/abc"
    assert "DAC → NRT" in item["description"]
    assert "Cathay Pacific" in item["description"]
    # metro code TYO resolved to NRT before the fare lookup
    assert seen["fare_args"] == ("DAC", "NRT", 7, "USD")


def test_no_fare_keeps_status_items(monkeypatch):
    _capture(monkeypatch, raw=_STATUS_RAW, fare=None)
    out = fw.flight_worker(_state(), emit=lambda t, d: None)

    items = out["flight_items"]
    assert len(items) == 1
    assert items[0]["cost"] is None  # gate counts it unverified
    assert items[0]["status"] == "scheduled"


def test_fare_exception_never_breaks_trip(monkeypatch):
    _capture(monkeypatch, raw=_STATUS_RAW)

    def boom(*args, **kwargs):
        raise RuntimeError("mcp down")

    monkeypatch.setattr(fw, "search_fare", boom)
    out = fw.flight_worker(_state(), emit=lambda t, d: None)
    assert out["flight_items"][0]["cost"] is None  # graceful fallback


def test_fare_works_even_when_aviationstack_errors(monkeypatch):
    # Status tool returned an error string → no blocks, but the fare
    # lookup is independent and still gives the gate a real price.
    _capture(monkeypatch, raw="Flight API error: key invalid", fare=_fare())
    out = fw.flight_worker(_state(), emit=lambda t, d: None)
    assert len(out["flight_items"]) == 1
    assert out["flight_items"][0]["cost"] == 816.0
