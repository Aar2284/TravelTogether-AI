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
    def __init__(self, payload, status=200, text=None):
        self._payload = payload
        self._status = status
        self.status_code = status
        self.text = (
            text if text is not None
            else (json.dumps(payload) if payload else "")
        )

    def raise_for_status(self):
        if self._status >= 400:
            raise RuntimeError(f"HTTP {self._status}")

    def json(self):
        return self._payload


def _unsupported_resp(currency: str) -> _Resp:
    """A Google-style 400 for a currency the engine rejects."""
    return _Resp(
        {},
        status=400,
        text=f'{{"error": "Unsupported `{currency}` for currency."}}',
    )


def _patch_get(monkeypatch, payload=None, status=200, error=None, sequence=None):
    calls = {"n": 0, "params": []}
    queue = list(sequence or [])

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        calls["params"].append(params)
        if queue:
            step = queue.pop(0)
            if isinstance(step, Exception):
                raise step
            return step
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
    p = calls["params"][0]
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
    path = isolated / "hotels_goa_usd.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["items"][0]["name"] == "Beach Hut"
    assert "saved_at" in data


def test_expired_cache_costs_a_new_search(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    old = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
    (isolated / "hotels_goa_usd.json").write_text(
        json.dumps({"saved_at": old, "items": [{"name": "Old"}]}),
        encoding="utf-8",
    )
    items = search_hotels_serp("Goa")
    assert items[0]["name"] == "Beach Hut"   # fresh fetch, not Old
    assert calls["n"] == 1
    assert budget_status()["used"] == 1


# ---------------------------------------------------------------------
# Trip-currency pricing (3C.1b): native prices + per-currency cache
# ---------------------------------------------------------------------

def test_currency_param_sent_and_stamped(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    items = search_hotels_serp("Goa", nights=2, currency="BDT")
    assert calls["params"][0]["currency"] == "BDT"
    assert items[0]["currency"] == "BDT"     # native trip-currency price
    assert items[0]["cost"] == 90.0          # 45 × 2 nights, BDT figures
    assert budget_status()["used"] == 1


def test_cache_isolated_per_currency(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    search_hotels_serp("Goa", nights=2, currency="BDT")
    assert (isolated / "hotels_goa_bdt.json").exists()

    # USD is a DIFFERENT cache entry → must cost one new search
    usd_items = search_hotels_serp("Goa", nights=2, currency="USD")
    assert calls["n"] == 2
    assert (isolated / "hotels_goa_usd.json").exists()
    assert usd_items[0]["currency"] == "USD"

    # BDT entry still fresh → cache hit, no third search
    bdt_again = search_hotels_serp("Goa", nights=2, currency="BDT")
    assert calls["n"] == 2
    assert bdt_again[0]["currency"] == "BDT"


# ---------------------------------------------------------------------
# Unsupported currency fallback (Google rejects e.g. BDT) → USD + FX
# ---------------------------------------------------------------------

def _patch_fx(monkeypatch, result=120.0):
    """Mock currency_tool.convert (used by hotel_tool for USD → trip ccy)."""
    seen = {"n": 0}

    def fake_convert(amount, src, dst, emit=None):
        seen["n"] += 1
        if result is None:
            return None
        return round(amount * result, 2)

    monkeypatch.setattr(hotel_tool.currency_tool, "convert", fake_convert)
    return seen


def test_unsupported_currency_falls_back_to_usd_then_fx(isolated, monkeypatch):
    fx = _patch_fx(monkeypatch, result=120.0)
    calls = _patch_get(
        monkeypatch,
        sequence=[_unsupported_resp("BDT"), _Resp(_ok_payload())],
    )
    items = search_hotels_serp("Goa", nights=2, currency="BDT")

    # first attempt BDT rejected, retry succeeded in USD
    assert calls["n"] == 2
    assert calls["params"][0]["currency"] == "BDT"
    assert calls["params"][1]["currency"] == "USD"
    # 45 × 2 nights = 90 USD → ×120 = 10800 BDT
    assert items[0]["cost"] == 10800.0
    assert items[0]["currency"] == "BDT"
    assert "daily reference rate" in items[0]["fx"]
    assert fx["n"] == 1
    # two slots consumed (attempt + retry), fact remembered, result cached
    assert budget_status()["used"] == 2
    assert (isolated / "serp_unsupported_ccy.json").exists()
    assert (isolated / "hotels_goa_bdt.json").exists()


def test_learned_currency_skips_the_failed_attempt(isolated, monkeypatch):
    # seed the learned fact from the previous test's scenario
    (isolated / "serp_unsupported_ccy.json").write_text(
        json.dumps({"unsupported": ["BDT"]}), encoding="utf-8"
    )
    fx = _patch_fx(monkeypatch, result=120.0)
    calls = _patch_get(monkeypatch)   # single ok response
    items = search_hotels_serp("Goa", nights=2, currency="BDT")

    # no wasted BDT attempt — straight to USD, one credit
    assert calls["n"] == 1
    assert calls["params"][0]["currency"] == "USD"
    assert items[0]["currency"] == "BDT"
    assert budget_status()["used"] == 1
    assert fx["n"] == 1

    # and the converted result is now cached (0 credits next time)
    again = search_hotels_serp("Goa", nights=2, currency="BDT")
    assert again == items
    assert calls["n"] == 1
    assert budget_status()["used"] == 1


def test_fx_failure_leaves_price_unverified(isolated, monkeypatch):
    _patch_fx(monkeypatch, result=None)          # rates unavailable
    (isolated / "serp_unsupported_ccy.json").write_text(
        json.dumps({"unsupported": ["BDT"]}), encoding="utf-8"
    )
    calls = _patch_get(monkeypatch)
    items = search_hotels_serp("Goa", nights=2, currency="BDT")

    # USD price could not be converted → unverified, not a USD sum
    assert items[0]["cost"] is None
    assert items[0]["currency"] is None
    assert "conversion unavailable" in items[0]["fx"]
    # failed conversion is NOT cached (next run may retry the FX)
    assert not (isolated / "hotels_goa_bdt.json").exists()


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
        lambda dest, nights=None, currency=None, emit=None: None,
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
            "nights": None, "cost": 45.0, "currency": "BDT",
            "why": "4.6★", "source": "serpapi",
        }
    ]
    seen: dict = {}

    def fake_serp(dest, nights=None, currency=None, emit=None):
        seen.update(dest=dest, nights=nights, currency=currency)
        return serp_items

    monkeypatch.setattr(hw, "search_hotels_serp", fake_serp)
    # Tavily must NOT be called on the SerpAPI path
    monkeypatch.setattr(
        hw,
        "tavily_search",
        lambda q: (_ for _ in ()).throw(AssertionError("tavily called")),
    )
    state = {
        "user_query": "Goa trip", "destination": "Goa", "days": 3,
        "budget_total": 1500, "currency": "BDT", "llm_calls": 0,
    }
    out = hw.hotel_worker(state, emit=lambda t, d: None)
    assert out["hotel_items"] == serp_items
    # trip currency is what gets requested (native BDT prices, no FX)
    assert seen["currency"] == "BDT"
    assert seen["nights"] == 2                 # max(days - 1, 1)
    assert "Beach Hut" in out["hotel_results"]
    assert out["hotel_results"].count("**") >= 1


# ---------------------------------------------------------------------
# Stay selection (eval fixes, 2026-12-13): the gate SUMS what it is
# given, so the worker must present ONE stay, not every option.
# ---------------------------------------------------------------------

def _serp_item(name, cost, why):
    return {
        "type": "hotel", "name": name, "location": None, "nights": None,
        "cost": cost, "currency": "USD" if cost is not None else None,
        "why": why, "source": "serpapi",
    }


class TestSelectStay:
    def test_single_item_unchanged(self):
        from backend.workers import hotel_worker as hw
        items = [_serp_item("Only", 100.0, "4.5\u2605 guest rating")]
        assert hw._select_stay(items, {"budget_total": 1000}) is items

    def test_all_unverified_passed_through(self):
        from backend.workers import hotel_worker as hw
        items = [_serp_item("A", None, "x"), _serp_item("B", None, "y")]
        out = hw._select_stay(items, {"budget_total": 1000})
        assert out == items

    def test_picks_one_affordable_best_rated(self):
        from backend.workers import hotel_worker as hw
        items = [
            _serp_item("Cheap", 100.0, "3.9\u2605 guest rating"),
            _serp_item("Nice", 400.0, "4.8\u2605 guest rating"),
            _serp_item("Cheapest", 50.0, "3.0\u2605 guest rating"),
        ]
        out = hw._select_stay(items, {"budget_remaining": 500})
        assert len(out) == 1
        assert out[0]["name"] == "Nice"

    def test_nothing_affordable_picks_cheapest(self):
        from backend.workers import hotel_worker as hw
        items = [
            _serp_item("A", 900.0, "4\u2605 guest rating"),
            _serp_item("B", 700.0, "4\u2605 guest rating"),
        ]
        out = hw._select_stay(items, {"budget_remaining": 500})
        assert len(out) == 1
        assert out[0]["name"] == "B"  # gate gets the cheapest to reject

    def test_budget_remaining_preferred_over_total(self):
        from backend.workers import hotel_worker as hw
        items = [
            _serp_item("Fits", 80.0, "4\u2605 guest rating"),
            _serp_item("Over", 500.0, "5\u2605 guest rating"),
        ]
        out = hw._select_stay(
            items, {"budget_remaining": 100, "budget_total": 1000}
        )
        assert out[0]["name"] == "Fits"


# ---------------------------------------------------------------------
# U7 P1: atomic counter, loud corrupt-file reset, concurrent reserves
# ---------------------------------------------------------------------

def test_corrupt_budget_file_warns_and_resets(isolated, capsys):
    """A torn/unreadable counter must reset LOUDLY, not silently
    reopen the paid-API cap."""
    (isolated / "serp_budget.json").write_text("{not json", encoding="utf-8")
    status = budget_status()
    assert status["used"] == 0
    captured = capsys.readouterr()
    assert "WARNING" in captured.out
    assert "corrupt" in captured.out
    # file is valid JSON again after the reset
    data = json.loads(
        (isolated / "serp_budget.json").read_text(encoding="utf-8")
    )
    assert data["month"] == status["month"]


def test_budget_write_is_atomic_no_tmp_leftover(isolated):
    hotel_tool._reserve_slot()
    budget_file = isolated / "serp_budget.json"
    assert budget_file.exists()
    assert not budget_file.with_name(budget_file.name + ".tmp").exists()
    data = json.loads(budget_file.read_text(encoding="utf-8"))
    assert data["used"] == 1


def test_concurrent_reserves_do_not_lose_increments(isolated):
    """4 threads × 20 reserves = 80 — unlocked read-modify-write
    loses increments; the lock must keep the total exact."""
    import threading

    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(20):
                hotel_tool._reserve_slot()
        except BaseException as exc:  # noqa: BLE001 — collected for assert
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert budget_status()["used"] == 80
