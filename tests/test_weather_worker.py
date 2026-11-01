"""Tests for the Weather Worker (step U2).

Observational stage: forecast for the trip window, never gated,
never fatal. All network is mocked — keyless and offline.
"""

from __future__ import annotations

import pytest

from backend.workers import weather_worker as ww
from backend.workers.weather_worker import destination_coords, weather_worker


def _state(**over):
    base = {
        "origin": "DAC",
        "destination": "Tokyo",
        "days": 3,
        "currency": "USD",
        "agent_log": [],
        "llm_calls": 7,
    }
    base.update(over)
    return base


def _forecast(n=3):
    return [
        {
            "date": f"2026-12-1{4 + i}",
            "code": 0,
            "icon": "☀️",
            "label": "Clear",
            "temp_max": 20.0 + i,
            "temp_min": 10.0 + i,
            "rain_prob": 10,
        }
        for i in range(n)
    ]


@pytest.fixture
def no_net(monkeypatch):
    """Airport index resolves Tokyo; fetch returns a fixed forecast."""
    monkeypatch.setattr(
        ww, "airport_coords", lambda token: {"lat": 35.55, "lon": 139.78}
        if token in ("Tokyo", "TYO", "NRT", "HND")
        else None
    )
    monkeypatch.setattr(
        ww, "fetch_weather", lambda lat, lon, days: _forecast(days)
    )
    return monkeypatch


class TestDestinationCoords:
    def test_airport_index_hit(self, no_net):
        assert destination_coords("Tokyo")["lat"] == 35.55

    def test_city_code_falls_back_to_flight_resolver(self, monkeypatch):
        monkeypatch.setattr(ww, "airport_coords", lambda t: None)
        monkeypatch.setattr(
            ww, "resolve_location_to_iata", lambda t: "NRT" if t == "TYO" else None
        )
        assert destination_coords("TYO") is None  # coords still None after resolver

    def test_empty_destination_returns_none(self, no_net):
        assert destination_coords("") is None
        assert destination_coords("   ") is None


class TestWeatherWorker:
    def test_returns_weather_days(self, no_net):
        out = weather_worker(_state())
        assert len(out["weather_days"]) == 3
        assert out["weather_days"][0]["icon"] == "☀️"

    def test_preserves_llm_calls(self, no_net):
        out = weather_worker(_state())
        assert out["llm_calls"] == 7

    def test_emits_start_and_thought(self, no_net):
        events = []
        weather_worker(_state(), emit=lambda t, d: events.append((t, d)))
        kinds = [t for t, _ in events]
        assert "agent_start" in kinds
        assert "agent_thought" in kinds

    def test_no_coords_degrades_to_empty(self, monkeypatch):
        monkeypatch.setattr(ww, "airport_coords", lambda t: None)
        monkeypatch.setattr(ww, "resolve_location_to_iata", lambda t: None)
        events = []
        out = weather_worker(_state(destination="Atlantis"),
                             emit=lambda t, d: events.append((t, d)))
        assert out["weather_days"] == []
        assert any("without a forecast" in d for _, d in events)

    def test_fetch_failure_degrades_to_empty(self, monkeypatch):
        monkeypatch.setattr(
            ww, "airport_coords", lambda t: {"lat": 1.0, "lon": 2.0}
        )
        monkeypatch.setattr(ww, "fetch_weather", lambda *a, **k: None)
        events = []
        out = weather_worker(_state(), emit=lambda t, d: events.append((t, d)))
        assert out["weather_days"] == []
        assert any(t == "agent_retry" for t, _ in events)

    def test_exception_inside_worker_never_raises(self, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("bad payload")

        monkeypatch.setattr(ww, "airport_coords", _boom)
        out = weather_worker(_state())
        assert out["weather_days"] == []
