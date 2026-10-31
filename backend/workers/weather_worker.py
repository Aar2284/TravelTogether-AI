"""Weather Worker (step U2) — forecast woven into the trip plan.

Observational stage: it never books anything and never touches the
budget gate, so it runs between the Transport Worker and the
Assembler. Destination coordinates come from the airport index
(with the flight-tool resolver as fallback for city codes like TYO);
no coordinates or a failed forecast simply means the trip ships
without weather — the plan must never fail over a forecast.
"""

from __future__ import annotations

from typing import Any

from tools.flight_tool import resolve_location_to_iata
from tools.transport_tool import airport_coords
from tools.weather_tool import fetch_weather

from backend.workers.base import EventEmit, default_emit, log_event


def destination_coords(destination: str) -> dict[str, Any] | None:
    """Lat/lon for the destination — airport index first, then the
    flight-tool resolver (handles city codes like TYO → NRT)."""
    token = (destination or "").strip()
    if not token:
        return None
    coords = airport_coords(token)
    if coords:
        return coords
    code = resolve_location_to_iata(token)
    if code and code != token.upper():
        coords = airport_coords(code)
        if coords:
            return coords
    return None


def weather_worker(
    state: dict[str, Any], emit: EventEmit | None = None
) -> dict[str, Any]:
    """Fetch the daily forecast for the trip window (U2)."""
    emit = emit or default_emit
    destination = str(state.get("destination") or "").strip()
    try:
        days = max(int(state.get("days") or 1), 1)
    except (TypeError, ValueError):
        days = 1

    emit("agent_start", "Weather Worker is checking the forecast…")

    try:
        coords = destination_coords(destination)
    except Exception:
        coords = None
    if not coords:
        emit(
            "agent_thought",
            f"No coordinates for '{destination}' — trip continues "
            "without a forecast.",
        )
        return _result([], state)

    weather = fetch_weather(float(coords["lat"]), float(coords["lon"]), days)
    if weather is None:
        emit(
            "agent_retry",
            "Forecast lookup failed — trip continues without weather.",
        )
        return _result([], state)

    first = weather[0] if weather else {}
    emit(
        "agent_thought",
        f"Forecast for {destination}: "
        + ", ".join(
            f"{d['icon']} {d['label']}" for d in weather[:3]
        )
        + (f" (day 1: {first.get('temp_min')}–{first.get('temp_max')}°)"
           if first else ""),
    )
    return _result(weather, state)


def _result(weather_days: list[dict[str, Any]], state: dict[str, Any]) -> dict:
    return {
        "weather_days": weather_days,
        "current_agent": "weather_worker",
        "agent_log": log_event(state, "weather_worker", "forecast", "done"),
        "llm_calls": state.get("llm_calls", 0),
    }
