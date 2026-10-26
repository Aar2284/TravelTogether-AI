"""Transport Worker (step 3C.2) — ground transport wired into the graph.

Same-country trips never fly: the manager marks the trip and the graph
skips the Flight Worker; this worker then provides live train search
(Tavily) and clearly-flagged taxi / fuel estimates (haversine). Trips
that cross a border get one honest unpriced transfer line — distance
math across borders would be invented, so it never happens.

Honesty rules (shared with the Budget Worker):
- ``cost`` stays ``None`` on every item this worker produces — Tavily
  snippets and haversine math are never verified prices.
- Estimates carry ``estimated: True`` + ``estimated_cost`` +
  ``assumptions``, so the UI can render ``≈ X (est.)`` while the
  verified budget sums, the gate and the charts never see them.
"""

from __future__ import annotations

from typing import Any

from backend.workers.base import EventEmit, default_emit, log_event
from tools.currency_tool import convert as fx_convert
from tools.transport_tool import search_train, transport_option


def transport_worker(
    state: dict[str, Any], emit: EventEmit | None = None
) -> dict[str, Any]:
    """Plan ground transport: live train search + flagged road estimates."""
    emit = emit or default_emit

    origin = str(state.get("origin") or "").strip()
    destination = str(state.get("destination") or "").strip()
    modes = [
        str(m).strip().lower() for m in (state.get("transport_modes") or [])
    ]
    is_same = bool(state.get("same_country"))
    currency = str(state.get("currency") or "USD").strip().upper() or "USD"

    emit("agent_start", "Transport Worker is planning ground transport…")

    items: list[dict[str, Any]] = []
    results = ""

    # ---- live train search ------------------------------------------
    # Same-country ground leg, or the user explicitly asked for trains.
    if (is_same or "train" in modes) and origin and destination:
        text = search_train(origin, destination, emit=emit)
        if text:
            results = text
            items.append(
                {
                    "mode": "train",
                    "description": f"Train {origin} → {destination}",
                    "cost": None,
                    "currency": None,
                    "why": "Live schedule search — fare not verified.",
                    "source": "tavily",
                }
            )

    # ---- road estimates (one country only) ---------------------------
    # Door-to-door distance math only makes sense inside one country;
    # taxi is the default intercity/airport leg, own_vehicle on request.
    if is_same and origin and destination:
        road_modes = ["taxi"]
        if "own_vehicle" in modes:
            road_modes.append("own_vehicle")
        for mode in road_modes:
            est = transport_option(mode, origin, destination, emit=emit)
            if not isinstance(est, dict) or est.get("error"):
                continue
            if est.get("cost") is None:
                continue
            cost = float(est["cost"])
            ccy = str(est.get("currency") or "USD").upper()
            if ccy != currency:
                converted = fx_convert(cost, ccy, currency, emit=emit)
                if converted is not None:
                    cost = round(converted, 2)
                    ccy = currency
                # conversion failed → keep the USD figure + its own
                # currency label; still an estimate, never verified
            road = est.get("road_distance_km")
            items.append(
                {
                    "mode": mode,
                    "description": (
                        f"{mode.replace('_', ' ').title()} "
                        f"{origin} → {destination}"
                        + (f" ({road} km road)" if road else "")
                    ),
                    "cost": None,
                    "estimated_cost": cost,
                    "currency": ccy,
                    "estimated": True,
                    "assumptions": est.get("assumptions"),
                    "why": "Distance-based estimate — not a quote.",
                    "source": "haversine estimate",
                }
            )

    # ---- fallback: one honest unpriced line --------------------------
    # International (no distance math across borders), or every lookup
    # failed. Never invent a price for a transfer.
    if not items:
        items.append(
            {
                "mode": "transfer",
                "description": (
                    f"Local transfers around "
                    f"{destination or 'your destination'}"
                ),
                "cost": None,
                "currency": None,
                "why": "Ask your hotel for the fare — not verified here.",
                "source": "transfer note",
            }
        )

    flagged = sum(1 for item in items if item.get("estimated"))
    emit(
        "agent_thought",
        f"{len(items)} ground transport option(s), "
        f"{flagged} flagged estimate(s) — no invented prices.",
    )

    return {
        "transport_results": results,
        "transport_items": items,
        "current_agent": "transport_worker",
        "agent_log": log_event(
            state, "transport_worker", "ground_transport", "done"
        ),
        "llm_calls": state.get("llm_calls", 0),
    }
