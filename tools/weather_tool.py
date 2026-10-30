"""Weather via Open-Meteo (step U2) — keyless, free, no account.

Daily forecast for the trip window (today → today+N-1) at the
destination's coordinates. WMO weather codes are mapped to an icon +
short label; every value comes straight from the API — nothing is
estimated. Failure returns ``None`` so the worker can degrade to a
trip without forecast instead of breaking the plan.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import requests

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes → (icon, label)
_WMO: dict[int, tuple[str, str]] = {
    0: ("☀️", "Clear"),
    1: ("🌤", "Mostly clear"),
    2: ("⛅", "Partly cloudy"),
    3: ("☁️", "Overcast"),
    45: ("🌫", "Fog"),
    48: ("🌫", "Rime fog"),
    51: ("🌦", "Light drizzle"),
    53: ("🌦", "Drizzle"),
    55: ("🌦", "Dense drizzle"),
    56: ("🌦", "Freezing drizzle"),
    57: ("🌦", "Freezing drizzle"),
    61: ("🌧", "Light rain"),
    63: ("🌧", "Rain"),
    65: ("🌧", "Heavy rain"),
    66: ("🌧", "Freezing rain"),
    67: ("🌧", "Freezing rain"),
    71: ("🌨", "Light snow"),
    73: ("🌨", "Snow"),
    75: ("🌨", "Heavy snow"),
    77: ("🌨", "Snow grains"),
    80: ("🌧", "Rain showers"),
    81: ("🌧", "Rain showers"),
    82: ("🌧", "Violent showers"),
    85: ("🌨", "Snow showers"),
    86: ("🌨", "Snow showers"),
    95: ("⛈", "Thunderstorm"),
    96: ("⛈", "Thunderstorm"),
    99: ("⛈", "Thunderstorm"),
}


def _icon(code: Any) -> tuple[str, str]:
    try:
        return _WMO.get(int(code), ("🌡", "Unknown"))
    except (TypeError, ValueError):
        return ("🌡", "Unknown")


def fetch_weather(
    lat: float, lon: float, days: int, timeout: float = 10.0
) -> list[dict[str, Any]] | None:
    """Daily forecast for the next ``days`` days, or None on failure."""
    try:
        n = max(int(days), 1)
    except (TypeError, ValueError):
        n = 1
    start = date.today()
    end = start + timedelta(days=n - 1)
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": (
            "weathercode,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max"
        ),
        "timezone": "auto",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }
    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None

    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return None
    dates = daily.get("date") or []
    codes = daily.get("weathercode") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    rain = daily.get("precipitation_probability_max") or []
    if not dates:
        return None

    out: list[dict[str, Any]] = []
    for i, day_iso in enumerate(dates):
        code = codes[i] if i < len(codes) else None
        icon, label = _icon(code)
        item: dict[str, Any] = {
            "date": str(day_iso),
            "code": code,
            "icon": icon,
            "label": label,
            "temp_max": highs[i] if i < len(highs) else None,
            "temp_min": lows[i] if i < len(lows) else None,
            "rain_prob": rain[i] if i < len(rain) else None,
        }
        out.append(item)
    return out
