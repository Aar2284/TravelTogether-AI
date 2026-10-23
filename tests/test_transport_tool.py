"""Tests for the transport tool (step 4.4 / 3C.2).

Covers: IATA/city resolution, same-country ground truth, haversine
road distance, taxi/fuel estimate math with assumptions, live train
search (mocked Tavily) and the mode dispatcher.
"""

from __future__ import annotations

from tools import transport_tool
from tools.transport_tool import (
    airport_coords,
    ground_distance_km,
    resolve_iata,
    same_country,
    search_train,
    transport_option,
)


class TestAirportLookup:
    def test_iata_code_resolves(self):
        assert resolve_iata("dac") == "DAC"

    def test_city_name_resolves(self):
        assert resolve_iata("dhaka") is not None

    def test_unknown_token_is_none(self):
        assert resolve_iata("Nowhereville") is None

    def test_empty_token_is_none(self):
        assert resolve_iata("") is None

    def test_airport_coords_shape(self):
        coords = airport_coords("DAC")
        assert coords is not None
        assert coords["iata"] == "DAC"
        assert coords["country"]
        assert isinstance(coords["lat"], float)
        assert isinstance(coords["lon"], float)


class TestSameCountry:
    def test_same_country_true(self):
        # Dhaka + Chittagong — both Bangladesh
        assert same_country("DAC", "CXB") is True

    def test_same_country_false(self):
        assert same_country("DAC", "NRT") is False

    def test_unknown_origin_is_none(self):
        assert same_country("ZZZZ99", "DAC") is None

    def test_unknown_destination_is_none(self):
        assert same_country("DAC", "Nowhereville") is None


class TestDistanceAndEstimates:
    def test_road_distance_exceeds_straight_line(self):
        dist = ground_distance_km("DAC", "CXB")
        assert dist is not None
        assert dist["road_distance_km"] > dist["straight_line_km"]
        assert dist["origin"]["iata"] == "DAC"
        assert dist["destination"]["iata"] == "CXB"

    def test_unknown_coords_returns_none(self):
        assert ground_distance_km("DAC", "ZZZZ99") is None

    def test_taxi_estimate_shape(self):
        est = transport_option("taxi", "DAC", "CXB")
        assert isinstance(est, dict)
        assert est["estimated"] is True
        assert est["currency"] == "USD"
        assert est["cost"] > 0
        assert est["assumptions"]

    def test_own_vehicle_cheaper_than_taxi(self):
        taxi = transport_option("taxi", "DAC", "CXB")
        own = transport_option("own_vehicle", "DAC", "CXB")
        assert own["cost"] < taxi["cost"]

    def test_estimate_unknown_coords_is_error(self):
        out = transport_option("taxi", "DAC", "ZZZZ99")
        assert isinstance(out, dict)
        assert "error" in out

    def test_unsupported_mode_is_error(self):
        out = transport_option("teleport", "DAC", "CXB")
        assert "error" in out


class TestTrainSearch:
    def test_train_returns_tavily_text(self, monkeypatch):
        monkeypatch.setattr(
            transport_tool,
            "tavily_search",
            lambda q: "Mongla Express departs 07:30 daily",
        )
        out = search_train("Dhaka", "Cox's Bazar")
        assert "Mongla" in out

    def test_train_failure_returns_empty(self, monkeypatch):
        def _boom(query):
            raise RuntimeError("tavily down")

        monkeypatch.setattr(transport_tool, "tavily_search", _boom)
        assert search_train("Dhaka", "Cox's Bazar") == ""

    def test_train_empty_results_returns_empty(self, monkeypatch):
        monkeypatch.setattr(transport_tool, "tavily_search", lambda q: "")
        assert search_train("Dhaka", "Cox's Bazar") == ""

    def test_train_missing_endpoints_returns_empty(self):
        assert search_train("", "Cox's Bazar") == ""

    def test_dispatcher_train_uses_search(self, monkeypatch):
        monkeypatch.setattr(
            transport_tool, "tavily_search", lambda q: "schedule here"
        )
        assert transport_option("train", "Dhaka", "Cox's Bazar") == "schedule here"
