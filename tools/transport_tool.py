"""Transport tool (step 1.13) — train search + ground-transport estimates.

- **train** — live route/schedule search via the existing Tavily key.
- **taxi / own_vehicle** — haversine distance between two airports
  (``airportsdata`` IATA coords) converted to a road distance and a
  transparent, clearly-flagged cost estimate.

Honesty rule (same as the Budget Worker): ground costs are *estimates*
built from published assumptions — every result carries
``estimated: True`` and an ``assumptions`` string. They are never
presented as real quotes, and the budget gate never treats them as
verified prices.
"""

from __future__ import annotations

from typing import Any, Callable

import airportsdata

from tools.tavily_tool import tavily_search

EventEmit = Callable[[str, str], None]

# Assumption set for ground estimates (rough global averages, USD).
ROAD_FACTOR = 1.3          # straight line → road distance
TAXI_BASE_USD = 3.00
TAXI_RATE_USD_PER_KM = 1.60
FUEL_L_PER_100KM = 8.0
FUEL_PRICE_USD_PER_L = 1.50

_IATA: dict[str, dict[str, Any]] | None = None
_CITY_INDEX: dict[str, list[str]] | None = None


# ---------------------------------------------------------------------
# Airport lookup
# ---------------------------------------------------------------------

def _indexes() -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Lazy IATA + city-name indexes (built once per process)."""
    global _IATA, _CITY_INDEX
    if _IATA is None:
        _IATA = dict(airportsdata.load("IATA"))
        city: dict[str, list[str]] = {}
        for code, entry in _IATA.items():
            name = str(entry.get("city") or "").strip().lower()
            if name:
                city.setdefault(name, []).append(code)
        for codes in city.values():
            codes.sort()  # deterministic pick (JFK over LGA, etc.)
        _CITY_INDEX = city
    return _IATA, _CITY_INDEX  # type: ignore[return-value]


def resolve_iata(token: str) -> str | None:
    """Accept an IATA code ('DAC'), ICAO, or city name ('Tokyo')."""
    token = (token or "").strip()
    if not token:
        return None
    iata, cities = _indexes()
    if token.upper() in iata:
        return token.upper()
    hits = cities.get(token.lower())
    return hits[0] if hits else None


def airport_coords(token: str) -> dict[str, Any] | None:
    """``{iata, name, city, country, lat, lon}`` or None."""
    code = resolve_iata(token)
    if not code:
        return None
    entry = _indexes()[0][code]
    return {
        "iata": code,
        "name": entry.get("name"),
        "city": entry.get("city"),
        "country": entry.get("country"),
        "lat": float(entry.get("lat") or 0),
        "lon": float(entry.get("lon") or 0),
    }


def same_country(origin: str, destination: str) -> bool | None:
    """True/False when both airports resolve, None when unknown.

    Ground truth for skipping flights (step 3C.2): same-country trips
    are ground-transport trips. Unresolvable tokens → None (callers
    fall back to running the Flight Worker — never guess).
    """
    src = airport_coords(origin)
    dst = airport_coords(destination)
    if not src or not dst:
        return None
    a = str(src.get("country") or "").strip().lower()
    b = str(dst.get("country") or "").strip().lower()
    if not a or not b:
        return None
    return a == b


# ---------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    from math import asin, cos, radians, sin, sqrt

    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(a))


def ground_distance_km(origin: str, destination: str) -> dict[str, Any] | None:
    """Straight-line km + resolved airports between two tokens."""
    src = airport_coords(origin)
    dst = airport_coords(destination)
    if not src or not dst:
        return None
    km = haversine_km(src["lat"], src["lon"], dst["lat"], dst["lon"])
    return {
        "origin": src,
        "destination": dst,
        "straight_line_km": round(km, 1),
        "road_distance_km": round(km * ROAD_FACTOR, 1),
    }


# ---------------------------------------------------------------------
# Estimates (taxi / own vehicle) — flagged, assumption-driven
# ---------------------------------------------------------------------

def _estimate(mode: str, origin: str, destination: str) -> dict[str, Any]:
    dist = ground_distance_km(origin, destination)
    if dist is None:
        return {
            "mode": mode,
            "error": (
                f"Could not resolve airport coords for "
                f"'{origin}' -> '{destination}'"
            ),
            "estimated": True,
        }

    road_km = dist["road_distance_km"]
    if mode == "taxi":
        cost = round(TAXI_BASE_USD + road_km * TAXI_RATE_USD_PER_KM, 2)
        assumptions = (
            f"road factor {ROAD_FACTOR} × ${TAXI_RATE_USD_PER_KM:.2f}/km "
            f"+ ${TAXI_BASE_USD:.2f} base fare (rough global average, USD)"
        )
    else:  # own_vehicle — fuel only
        cost = round(road_km * FUEL_L_PER_100KM / 100 * FUEL_PRICE_USD_PER_L, 2)
        assumptions = (
            f"road factor {ROAD_FACTOR}, {FUEL_L_PER_100KM} L/100km, "
            f"${FUEL_PRICE_USD_PER_L:.2f}/L fuel (rough averages, USD)"
        )

    return {
        **dist,
        "mode": mode,
        "cost": cost,
        "currency": "USD",
        "estimated": True,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------
# Train search (live, Tavily)
# ---------------------------------------------------------------------

def search_train(origin: str, destination: str, emit: EventEmit | None = None) -> str:
    """Live train route/schedule search. Returns '' on failure."""
    def _noop(event_type: str, detail: str) -> None:
        return None

    emit = emit or _noop
    origin = (origin or "").strip()
    destination = (destination or "").strip()
    if not origin or not destination:
        return ""
    emit("agent_start", f"Transport: searching trains {origin} → {destination}…")
    try:
        out = tavily_search(f"train from {origin} to {destination} schedule route")
    except Exception as exc:
        emit("agent_retry", f"Train search failed: {exc}")
        return ""
    if not out:
        emit("agent_retry", "Train search returned no results.")
        return ""
    emit("agent_thought", f"Train options found for {origin} → {destination}.")
    return out


# ---------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------

def transport_option(
    mode: str,
    origin: str,
    destination: str,
    emit: EventEmit | None = None,
) -> dict[str, Any] | str:
    """Transport lookup by mode.

    - ``train``            → formatted live search string (or ``""``)
    - ``taxi``/``own_vehicle`` → estimate dict (``estimated: True``)
    - anything else        → ``{"error": ...}``
    """
    mode = (mode or "").strip().lower()
    if mode == "train":
        return search_train(origin, destination, emit=emit)
    if mode in ("taxi", "own_vehicle"):
        return _estimate(mode, origin, destination)
    return {
        "mode": mode,
        "error": f"Unsupported transport mode '{mode}' "
        "(expected train | taxi | own_vehicle)",
        "estimated": True,
    }
