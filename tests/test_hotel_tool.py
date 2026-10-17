"""Tests for the budgeted SerpAPI hotel tool (step 3C.1).

Covers: destination cache (0 spend), 240/month hard cap, month rollover,
conservative pre-increment on API failure, graceful None fallback, and
the hotel worker's Tavily context-only fallback (cost forced to None).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from tools import hotel_tool
from tools.hotel_tool import (
    BUDGET_CAP,
    SerpBudgetExceeded,
    budget_status,
    search_hotels_serp,
)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point budget/cache files at tmp and guarantee a key is set."""
    monkeypatch.setattr(
        hotel_tool, "BUDGET_FILE", tmp_path / "serp_budget.json"
    )
    monkeypatch.setattr(hotel_tool, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("SERP_API_KEY", "test-serp-key")
    return tmp_path


def _ok_payload() -> dict:
    return {
        "properties": [
            {
                "name": "Beach Hut",
                "address": "Baga Road, Goa",
                "rate_per_night": {"extracted_lowest": 45, "lowest": "$45"},
                "overall_rating": 4.6,
                "property_type": "hotel",
            },
            {
                "name": "No Price Inn",
                "rate_per_night": {},
                "overall_rating": 4.0,
            },
            {
                "name": "Bad Data Stay",
                "rate_per_night": {"extracted_lowest": "lots"},
            },
        ]
    }


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self._status = status

    def raise_for_status(self):
        if self._status >= 400:
            raise RuntimeError(f"HTTP {self._status}")

    def json(self):
        return self._payload


def _patch_get(monkeypatch, payload=None, status=200, error=None):
    calls = {"n": 0, "params": None}

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        calls["params"] = params
        if error is not None:
            raise error
        return _Resp(payload if payload is not None else _ok_payload(), status)

    monkeypatch.setattr(hotel_tool.requests, "get", fake_get)
    return calls


# ---------------------------------------------------------------------
# Success path: parse, budget increment, cache hit on repeat
# ---------------------------------------------------------------------

def test_success_parses_costs_and_caches(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)

    items = search_hotels_serp("Goa", nights=3)
    assert items is not None and len(items) == 3
    # per-night 45 × 3 nights = total stay cost (pipeline contract)
    assert items[0]["cost"] == 135.0
    assert items[0]["nights"] == 3
    assert items[0]["currency"] == "USD"
    assert items[0]["source"] == "serpapi"
    assert items[1]["cost"] is None          # no extracted figure
    assert items[1]["nights"] == 3
    assert items[2]["cost"] is None          # non-numeric never trusted
    assert budget_status()["used"] == 1
    assert calls["n"] == 1

    # Google Hotels requires stay dates → params must carry them
    p = calls["params"]
    assert p["check_in_date"] and p["check_out_date"]
    ci = datetime.fromisoformat(p["check_in_date"]).date()
    co = datetime.fromisoformat(p["check_out_date"]).date()
    assert (co - ci).days == 3               # stay length matches nights

    # repeat search → cache hit, zero extra spend, no HTTP
    again = search_hotels_serp("Goa", nights=3)
    assert again == items
    assert calls["n"] == 1
    assert budget_status()["used"] == 1


def test_cache_records_are_written(isolated, monkeypatch):
    _patch_get(monkeypatch)
    search_hotels_serp("Goa")
    path = isolated / "hotels_goa.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["items"][0]["name"] == "Beach Hut"
    assert "saved_at" in data


def test_expired_cache_costs_a_new_search(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    old = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
    (isolated / "hotels_goa.json").write_text(
        json.dumps({"saved_at": old, "items": [{"name": "Old"}]}),
        encoding="utf-8",
    )
    items = search_hotels_serp("Goa")
    assert items[0]["name"] == "Beach Hut"   # fresh fetch, not Old
    assert calls["n"] == 1
    assert budget_status()["used"] == 1


# ---------------------------------------------------------------------
# Budget cap + month rollover
# ---------------------------------------------------------------------

def test_budget_exhausted_returns_none_without_http(isolated, monkeypatch):
    (isolated / "serp_budget.json").write_text(
        json.dumps({"month": budget_status()["month"], "used": BUDGET_CAP}),
        encoding="utf-8",
    )
    calls = _patch_get(monkeypatch)
    assert search_hotels_serp("Goa") is None
    assert calls["n"] == 0                    # zero spend when exhausted
    assert budget_status()["used"] == BUDGET_CAP


def test_reserve_slot_raises_at_cap(isolated):
    (isolated / "serp_budget.json").write_text(
        json.dumps({"month": budget_status()["month"], "used": BUDGET_CAP}),
        encoding="utf-8",
    )
    with pytest.raises(SerpBudgetExceeded):
        hotel_tool._reserve_slot()


def test_month_rollover_resets_counter(isolated):
    (isolated / "serp_budget.json").write_text(
        json.dumps({"month": "2020-01", "used": BUDGET_CAP}),
        encoding="utf-8",
    )
    status = budget_status()
    assert status["month"] != "2020-01"
    assert status["used"] == 0
    assert status["remaining"] == BUDGET_CAP


def test_api_failure_still_counts_conservatively(isolated, monkeypatch):
    """A failed request may still bill — the slot stays consumed."""
    _patch_get(monkeypatch, error=RuntimeError("boom"))
    assert search_hotels_serp("Goa") is None
    assert budget_status()["used"] == 1


def test_missing_key_returns_none(isolated, monkeypatch):
    monkeypatch.delenv("SERP_API_KEY")
    calls = _patch_get(monkeypatch)
    assert search_hotels_serp("Goa") is None
    assert calls["n"] == 0


def test_empty_destination_returns_none(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    assert search_hotels_serp("  ") is None
    assert calls["n"] == 0


def test_api_key_never_leaks_into_events(isolated, monkeypatch):
    """Failed request URLs contain the key — events must redact it."""
    leaky = RuntimeError(
        "400 Client Error for url "
        "https://serpapi.com/search.json?api_key=test-serp-key&q=x"
    )
    _patch_get(monkeypatch, error=leaky)
    events = []
    assert search_hotels_serp("Goa", emit=lambda t, d: events.append((t, d))) is None
    assert events, "expected a failure event"
    joined = " ".join(d for _, d in events)
    assert "test-serp-key" not in joined       # never the raw key
    assert "***" in joined                     # redaction marker present


# ---------------------------------------------------------------------
# Hotel worker fallback: Tavily context only, prices stripped
# ---------------------------------------------------------------------

def test_hotel_worker_fallback_strips_tavily_prices(monkeypatch):
    from backend.workers import hotel_worker as hw

    monkeypatch.setattr(
        hw, "search_hotels_serp",
        lambda dest, nights=None, emit=None: None,
    )
    monkeypatch.setattr(
        hw,
        "tavily_search",
        lambda q: "1. **Seaside Resort**\n   http://x\n   Great hotel, $120 per night.",
    )
    events = []
    state = {
        "user_query": "Goa trip",
        "destination": "Goa",
        "budget_total": 1500,
        "currency": "USD",
        "llm_calls": 0,
    }
    out = hw.hotel_worker(state, emit=lambda t, d: events.append((t, d)))

    items = out["hotel_items"]
    assert len(items) == 1
    assert items[0]["cost"] is None           # snippet price ignored
    assert items[0]["currency"] is None
    assert "context only" in items[0]["source"]
    assert any("Tavily stay names only" in d for _, d in events)


def test_hotel_worker_uses_serp_items_when_available(monkeypatch):
    from backend.workers import hotel_worker as hw

    serp_items = [
        {
            "type": "hotel", "name": "Beach Hut", "location": "Goa",
            "nights": None, "cost": 45.0, "currency": "USD",
            "why": "4.6★", "source": "serpapi",
        }
    ]
    monkeypatch.setattr(
        hw, "search_hotels_serp",
        lambda dest, nights=None, emit=None: serp_items,
    )
    # Tavily must NOT be called on the SerpAPI path
    monkeypatch.setattr(
        hw,
        "tavily_search",
        lambda q: (_ for _ in ()).throw(AssertionError("tavily called")),
    )
    state = {
        "user_query": "Goa trip", "destination": "Goa",
        "budget_total": 1500, "currency": "USD", "llm_calls": 0,
    }
    out = hw.hotel_worker(state, emit=lambda t, d: None)
    assert out["hotel_items"] == serp_items
    assert "Beach Hut" in out["hotel_results"]
    assert out["hotel_results"].count("**") >= 1
