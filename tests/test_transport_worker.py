"""Tests for the Transport Worker (step 3C.2).

Same-country trips get live train search + flagged road estimates;
international trips get one honest unpriced transfer line. Every
``cost`` stays None — estimates live in ``estimated_cost`` and never
enter verified sums.
"""

from __future__ import annotations

import pytest

from backend.workers import transport_worker as tw
from backend.workers.transport_worker import transport_worker


def _state(**over):
    base = {
        "origin": "DAC",
        "destination": "CXB",
        "days": 3,
        "currency": "BDT",
        "transport_modes": ["flight"],
        "same_country": True,
        "agent_log": [],
    }
    base.update(over)
    return base


@pytest.fixture
def no_net(monkeypatch):
    """Deterministic tools: no Tavily, no FX network."""
    monkeypatch.setattr(
        tw, "search_train", lambda o, d, emit=None: "Train 07:30 daily"
    )
    monkeypatch.setattr(
        tw,
        "fx_convert",
        lambda amount, src, dst, emit=None: (
            round(amount * 100, 2) if (src, dst) == ("USD", "BDT") else None
        ),
    )
    monkeypatch.setattr(
        tw,
        "transport_option",
        lambda mode, o, d, emit=None: {
            "mode": mode,
            "cost": 45.0,
            "currency": "USD",
            "estimated": True,
            "assumptions": "test assumptions",
            "road_distance_km": 300.0,
        },
    )
    return monkeypatch


class TestSameCountryTrip:
    def test_train_and_taxi_items(self, no_net):
        out = transport_worker(_state())
        items = out["transport_items"]
        modes = [i["mode"] for i in items]
        assert modes == ["train", "taxi"]  # own_vehicle not requested
        assert out["transport_results"] == "Train 07:30 daily"

    def test_every_cost_is_none(self, no_net):
        out = transport_worker(_state())
        for item in out["transport_items"]:
            assert item["cost"] is None

    def test_estimate_is_flagged_and_fx_converted(self, no_net):
        out = transport_worker(_state())
        taxi = [i for i in out["transport_items"] if i["mode"] == "taxi"][0]
        assert taxi["estimated"] is True
        assert taxi["estimated_cost"] == 4500.0  # 45 USD × 100 → BDT
        assert taxi["currency"] == "BDT"
        assert taxi["assumptions"] == "test assumptions"

    def test_own_vehicle_only_when_requested(self, no_net):
        out = transport_worker(_state(transport_modes=["flight", "own_vehicle"]))
        modes = [i["mode"] for i in out["transport_items"]]
        assert modes == ["train", "taxi", "own_vehicle"]

    def test_fx_failure_keeps_usd_estimate(self, no_net):
        no_net.setattr(tw, "fx_convert", lambda *a, **k: None)
        out = transport_worker(_state())
        taxi = [i for i in out["transport_items"] if i["mode"] == "taxi"][0]
        assert taxi["estimated_cost"] == 45.0
        assert taxi["currency"] == "USD"
        assert taxi["cost"] is None  # still never verified

    def test_same_currency_skips_fx(self, no_net):
        def _fail(*a, **k):
            raise AssertionError("fx_convert must not run for same currency")

        no_net.setattr(tw, "fx_convert", _fail)
        out = transport_worker(_state(currency="USD"))
        taxi = [i for i in out["transport_items"] if i["mode"] == "taxi"][0]
        assert taxi["estimated_cost"] == 45.0
        assert taxi["currency"] == "USD"


class TestInternationalTrip:
    def test_single_unpriced_transfer_line(self, no_net):
        out = transport_worker(_state(same_country=False))
        items = out["transport_items"]
        assert len(items) == 1
        assert items[0]["mode"] == "transfer"
        assert items[0]["cost"] is None
        assert "estimated" not in items[0]

    def test_no_road_estimates_across_borders(self, no_net):
        out = transport_worker(
            _state(same_country=False, transport_modes=["taxi"])
        )
        modes = [i["mode"] for i in out["transport_items"]]
        assert "taxi" not in modes

    def test_train_still_searched_when_requested(self, no_net):
        out = transport_worker(
            _state(same_country=False, transport_modes=["train"])
        )
        items = out["transport_items"]
        assert [i["mode"] for i in items] == ["train"]
        assert items[0]["cost"] is None
        assert out["transport_results"] == "Train 07:30 daily"


class TestReturnValue:
    def test_state_keys_and_log(self, no_net):
        out = transport_worker(_state())
        assert out["current_agent"] == "transport_worker"
        assert out["llm_calls"] == 0
        assert isinstance(out["transport_results"], str)
        assert out["agent_log"], "agent_log must be populated"
        assert out["agent_log"][-1]["agent"] == "transport_worker"

    def test_llm_calls_preserved_not_clobbered(self, no_net):
        out = transport_worker(_state(llm_calls=7))
        assert out["llm_calls"] == 7
