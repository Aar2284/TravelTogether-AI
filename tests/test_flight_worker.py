"""Tests for the Flight Worker (eval fixes, 2026-12-13).

The worker must build its search route from the parsed plan
(origin/destination), never from free-text user phrasing — the tool's
from/to parser breaks on real sentence order ("in Goa from Dhaka") and
silently returns an unfiltered global list.
"""

from __future__ import annotations

from backend.workers import flight_worker as fw


def _state(**over):
    base = {
        "origin": "DAC",
        "destination": "TYO",
        "user_query": "5 days in Tokyo from Dhaka, budget 3000 USD",
        "budget_total": 3000,
        "currency": "USD",
        "agent_log": [],
        "llm_calls": 3,
    }
    base.update(over)
    return base


def _capture(monkeypatch, raw="Flight API error: none"):
    seen: dict = {}

    def fake_search(query, limit=5):
        seen["query"] = query
        return raw

    monkeypatch.setattr(fw, "search_flights", fake_search)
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
