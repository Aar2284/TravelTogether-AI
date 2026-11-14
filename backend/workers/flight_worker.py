"""Flight Worker (step 1.7).

Finds live flight options via ``tools.flight_tool`` and structures them
for the shared trip-state.

- Emits status events through an optional ``emit(event_type, detail)``
  callback so the UI can show "what the agent is doing right now".
- Never invents a price: AviationStack has none, so cost stays ``None``
  on status-only items — UNLESS Kiwi.com's keyless MCP (step U6,
  ``tools/kiwi_tool.py``) returns a real fare, which replaces the
  status items with one gate-verifiable item. On tool failure the
  worker emits ``agent_error`` and raises ``WorkerError`` so the
  manager can run the step-back / recheck path; a failed FARE lookup
  never raises — it just keeps the unverified status items.
"""

from __future__ import annotations

from typing import Any

from tools.flight_tool import parse_route, search_flights
from tools.kiwi_tool import search_fare

from backend.prompts import sanitize
from backend.workers.base import EventEmit, WorkerError, default_emit, log_event


def parse_flight_text(raw: str) -> list[dict[str, Any]]:
    """Turn the flight tool's text blocks into structured items.

    cost is always None here — AviationStack reports live status data,
    not ticket prices. Real fares (if any) must come from a real source;
    we never estimate them.
    """
    if not raw or raw.startswith(("Flight API error", "No live flight data")):
        return []

    items: list[dict[str, Any]] = []
    for block in raw.split("\n\n---\n\n"):
        block = block.strip()
        # drop route headers like "Live flights from DAC to NRT"
        if "Airline:" in block:
            block = block[block.index("Airline:") :].strip()
        if not block or not block.startswith("Airline:"):
            continue
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                fields[key.strip().lower()] = value.strip()
        departure = ""
        arrival = ""
        for line in block.splitlines():
            if line.startswith("- Airport:"):
                if not departure:
                    departure = line.split(":", 1)[1].strip()
                else:
                    arrival = line.split(":", 1)[1].strip()
        description = (
            f"{fields.get('airline', 'Unknown')} "
            f"{fields.get('flight', '')}".strip()
        )
        if departure or arrival:
            description += f" ({departure} → {arrival})"
        items.append(
            {
                "type": "flight",
                "description": description,
                "cost": None,  # no real price available — gate will recheck
                "currency": None,
                "status": fields.get("status", "unknown"),
                "scheduled": fields.get("scheduled", ""),
            }
        )
    return items


def _fare_item(dep: str, arr: str, fare: dict[str, Any]) -> dict[str, Any]:
    """One gate-verifiable flight item built from a Kiwi.com fare."""
    stops = fare.get("stops")
    stop_txt = ""
    if isinstance(stops, int) and not isinstance(stops, bool):
        stop_txt = "direct" if stops == 0 else f"{stops} stop" + ("s" if stops != 1 else "")
    detail = ", ".join(b for b in (str(fare.get("carrier") or "").strip(), stop_txt) if b)
    return {
        "type": "flight",
        "description": f"{dep} → {arr} return" + (f" — {detail}" if detail else ""),
        "cost": fare.get("price"),          # real number → Budget Worker verifies
        "currency": fare.get("currency"),
        "booking_url": fare.get("booking_url"),
        "source": fare.get("source"),
        "status": "fare quoted",
        "scheduled": str(fare.get("departure") or ""),
    }


def flight_worker(
    state: dict[str, Any],
    emit: EventEmit | None = None,
) -> dict[str, Any]:
    """Search flights for the trip and update the shared state."""
    emit = emit or default_emit
    query = sanitize(state.get("user_query", ""))
    budget = state.get("budget_total") or 0

    # Route built from the parsed plan, not free text: user phrasing
    # ("in Goa from Dhaka") breaks the tool's from/to parser and
    # silently returns an unfiltered global flight list.
    origin = str(state.get("origin") or "").strip()
    destination = str(state.get("destination") or "").strip()
    route_query = (
        f"flights from {origin} to {destination}"
        if origin and destination
        else query
    )

    emit("agent_start", "Flight Worker is searching live flight options…")
    emit(
        "agent_thought",
        f"Route lookup for '{route_query[:80]}' "
        f"(budget {budget:,.0f} {state.get('currency', '')})",
    )

    try:
        raw = search_flights(route_query, limit=5)
    except Exception as exc:  # network / tool blow-up
        emit("agent_error", f"Flight search failed: {exc}")
        raise WorkerError(f"flight tool failed: {exc}") from exc

    items = parse_flight_text(raw)

    # Real fare (U6): Kiwi.com's keyless MCP. Status blocks above stay
    # untouched for display; when a fare comes back it REPLACES the
    # status-only items so the Budget Worker gets one verifiable price
    # instead of N permanent unknowns. Failure keeps the old behavior —
    # a fare lookup error must never break the trip.
    fare = None
    dep_iata, arr_iata = parse_route(route_query)
    if dep_iata and arr_iata:
        try:
            fare = search_fare(
                dep_iata,
                arr_iata,
                days=state.get("days"),
                currency=state.get("currency"),
            )
        except Exception:  # network / protocol blow-up in the tool
            fare = None

    if fare:
        items = [_fare_item(dep_iata, arr_iata, fare)]
        emit(
            "agent_thought",
            f"Real fare found — {fare['currency']} {fare['price']:,.0f} "
            f"return, {fare['carrier']} (Kiwi.com); the Budget Worker "
            "can verify this number.",
        )
    else:
        emit(
            "agent_thought",
            f"Collected {len(items)} status option(s); no fare returned — "
            "prices stay unverified until a real source provides them.",
        )

    # Do NOT auto-accept: present options, let the gate decide.
    # The worker only reports what it found.
    if items:
        emit("agent_start", "Flight Worker handed options to the Budget Worker…")
    else:
        emit(
            "agent_thought",
            "No live flight blocks returned — Budget Worker will flag "
            "for recheck.",
        )

    return {
        "flight_results": raw,
        "flight_items": items,
        "current_agent": "flight_worker",
        "agent_log": log_event(state, "flight_worker", "search_flights", "done"),
        "llm_calls": state.get("llm_calls", 0),
    }
