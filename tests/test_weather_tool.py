"""Tests for the Open-Meteo weather tool (step U2).

Network is always mocked — the suite runs keyless and offline.
"""

from __future__ import annotations

import pytest

from tools import weather_tool


def _payload():
    return {
        "daily": {
            "date": ["2026-12-14", "2026-12-15"],
            "weathercode": [0, 61],
            "temperature_2m_max": [24.5, 19.0],
            "temperature_2m_min": [15.2, 12.0],
            "precipitation_probability_max": [5, 80],
        }
    }


class _Resp:
    def __init__(self, payload, error=False):
        self._payload = payload
        self._error = error

    def raise_for_status(self):
        if self._error:
            raise RuntimeError("http 500")

    def json(self):
        return self._payload


@pytest.fixture
def no_net(monkeypatch):
    def _ok(url, params=None, timeout=None):
        assert "open-meteo.com" in url
        assert params["start_date"] and params["end_date"]
        return _Resp(_payload())

    monkeypatch.setattr(weather_tool.requests, "get", _ok)
    return monkeypatch


class TestFetchWeather:
    def test_parses_daily_forecast(self, no_net):
        out = weather_tool.fetch_weather(18.5, 73.8, days=2)
        assert out is not None
        assert len(out) == 2
        assert out[0]["icon"] == "☀️"          # WMO 0 → clear
        assert out[0]["label"] == "Clear"
        assert out[0]["temp_max"] == 24.5
        assert out[1]["icon"] == "🌧"          # WMO 61 → rain
        assert out[1]["rain_prob"] == 80

    def test_network_failure_returns_none(self, monkeypatch):
        def _boom(url, params=None, timeout=None):
            raise ConnectionError("offline")

        monkeypatch.setattr(weather_tool.requests, "get", _boom)
        assert weather_tool.fetch_weather(1.0, 2.0, days=3) is None

    def test_http_error_returns_none(self, monkeypatch):
        monkeypatch.setattr(
            weather_tool.requests,
            "get",
            lambda *a, **k: _Resp({}, error=True),
        )
        assert weather_tool.fetch_weather(1.0, 2.0, days=3) is None

    def test_missing_daily_returns_none(self, monkeypatch):
        monkeypatch.setattr(
            weather_tool.requests,
            "get",
            lambda *a, **k: _Resp({"hourly": {}}),
        )
        assert weather_tool.fetch_weather(1.0, 2.0, days=3) is None

    def test_unknown_code_gets_neutral_icon(self, monkeypatch):
        payload = _payload()
        payload["daily"]["weathercode"] = [999, 61]
        monkeypatch.setattr(
            weather_tool.requests,
            "get",
            lambda *a, **k: _Resp(payload),
        )
        out = weather_tool.fetch_weather(1.0, 2.0, days=2)
        assert out is not None
        assert out[0]["icon"] == "🌡"
        assert out[0]["label"] == "Unknown"

    def test_days_clamped_to_at_least_one(self, monkeypatch):
        seen: list[dict] = []

        def _ok(url, params=None, timeout=None):
            seen.append(params or {})
            return _Resp(_payload())

        monkeypatch.setattr(weather_tool.requests, "get", _ok)
        weather_tool.fetch_weather(1.0, 2.0, days=0)
        assert seen and seen[0]["start_date"] == seen[0]["end_date"]
