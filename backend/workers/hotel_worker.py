"""Hotel Worker (steps 1.8 / 3C.1).

Finds stay options and structures them for the shared trip-state.

- **Primary source: SerpAPI Google Hotels** (real extracted prices) behind
  a monthly budget cap (240 of 250 free) + 7-day destination cache —
  see ``tools/hotel_tool.py``.
- **Fallback: Tavily context only** (budget exhausted / API error / no
  key): stay names and location context, ``cost`` forced to ``None`` —
  Tavily snippet prices are unreliable and are never trusted.
- Same ``emit(event_type, detail)`` callback contract as the Flight
  Worker so the UI can show live agent activity.
- Never invents a price: ``cost`` stays ``None`` unless a real figure
  came back from search results — the Budget Worker then raises
  ``needs_recheck``.
- On tool failure, emits ``agent_error`` and raises ``WorkerError`` so
  the manager can run the step-back / recheck path.
"""

from __future__ import annotations

import re
from typing import Any

from tools.hotel_tool import search_hotels_serp, search_results_text
from tools.tavily_tool import tavily_search

from backend.prompts import sanitize
from backend.workers.base import (
    EventEmit,
    WorkerError,
    default_emit,
    extract_prices,
    first_price,
    log_event,
)


def parse_hotel_snippets(raw: str, max_items: int = 4) -> list[dict[str, Any]]:
    """Structure Tavily result lines into hotel items.

    Input lines look like: ``1. **Title**\\n   url\\n   snippet``
    """
    if not raw:
        return []

    items: list[dict[str, Any]] = []
    chunks = re.split(r"\n\s*\d+\.\s+", "\n" + raw)
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        title_match = re.match(r"\*\*(.+?)\*\*", chunk)
        title = title_match.group(1) if title_match else chunk.splitlines()[0][:80]
        price = first_price(chunk)
        items.append(
            {
                "type": "hotel",
                "name": title,
                "location": None,
                "nights": None,          # filled by manager from trip days
                "cost": price,           # None unless a REAL price was found
                "currency": None,
                "why": "Found via web search for this trip.",
                "source": chunk[:300],
            }
        )
        if len(items) >= max_items:
            break
    return items


def _select_stay(
    items: list[dict[str, Any]], state: dict[str, Any]
) -> list[dict[str, Any]]:
    """Present ONE stay to the gate, not every option.

    The Budget Worker sums every item it is given — a list of priced
    options reads as booking all of them at once and always blows the
    budget. Pick the best-rated option that fits the remaining budget
    (cheapest breaks ties); when nothing fits, still show the cheapest
    so the gate can reject it honestly with the math.
    """
    priced = [i for i in items if i.get("cost") is not None]
    if len(items) <= 1 or not priced:
        return items  # single pick, or all-unverified (gate passes context)
    remaining = state.get("budget_remaining")
    if not isinstance(remaining, (int, float)) or isinstance(remaining, bool):
        remaining = state.get("budget_total") or 0
    try:
        remaining = float(remaining)
    except (TypeError, ValueError):
        remaining = 0.0
    affordable = [i for i in priced if float(i["cost"]) <= remaining]
    pool = affordable or priced

    def _key(item: dict[str, Any]) -> tuple[float, float]:
        match = re.search(r"([\d.]+)\s*\u2605", str(item.get("why") or ""))
        rating = float(match.group(1)) if match else 0.0
        return (-rating, float(item["cost"]))

    return [min(pool, key=_key)]


def hotel_worker(
    state: dict[str, Any],
    emit: EventEmit | None = None,
) -> dict[str, Any]:
    """Search stays for the trip and update the shared state."""
    emit = emit or default_emit
    query = sanitize(state.get("user_query", ""))
    budget = state.get("budget_total") or 0
    destination = state.get("destination") or ""

    emit("agent_start", "Hotel Worker is searching stays…")
    emit(
        "agent_thought",
        f"Looking for stays in {destination or 'the destination'} "
        f"(budget {budget:,.0f} {state.get('currency', '')})",
    )

    search_query = f"best hotels {query}".strip()

    # N-day trip → N-1 nights (min 1) — used for stay-date params and
    # converting SerpAPI per-night rates into total stay cost.
    try:
        nights = max(int(state.get("days") or 2) - 1, 1)
    except (TypeError, ValueError):
        nights = 2

    # --- primary: SerpAPI Google Hotels (budgeted + cached) -----------
    # Prices requested natively in the trip's currency (no FX conversion).
    trip_currency = (state.get("currency") or "USD").strip().upper() or "USD"
    items: list[dict[str, Any]] | None = None
    try:
        items = search_hotels_serp(
            destination, nights=nights, currency=trip_currency, emit=emit
        )
    except Exception as exc:                     # never break the trip
        emit("agent_retry", f"SerpAPI hotel search failed: {exc}")
        items = None

    raw = ""
    if items is not None:
        # SerpAPI path: real extracted prices (or None per property).
        items = _select_stay(items, state)
        raw = search_results_text(destination, items)
    else:
        # Fallback: Tavily context only — names + location, no prices.
        try:
            raw = tavily_search(search_query)
        except Exception as exc:
            emit("agent_error", f"Hotel search failed: {exc}")
            raise WorkerError(f"hotel tool failed: {exc}") from exc
        items = parse_hotel_snippets(raw)
        for item in items:
            item["cost"] = None
            item["currency"] = None
            item["source"] = "tavily (context only — price not verified)"
        if items:
            emit(
                "agent_thought",
                "SerpAPI unavailable — using Tavily stay names only; "
                "all prices flagged unverified.",
            )

    priced = sum(1 for item in items if item["cost"] is not None)
    emit(
        "agent_thought",
        f"Collected {len(items)} option(s); {priced} with verified "
        "prices — Budget Worker must gate before accepting.",
    )

    if items:
        emit("agent_start", "Hotel Worker handed options to the Budget Worker…")
    else:
        emit(
            "agent_thought",
            "No usable options returned — Budget Worker will flag "
            "for recheck.",
        )

    return {
        "hotel_results": raw,
        "hotel_items": items,
        "current_agent": "hotel_worker",
        "agent_log": log_event(state, "hotel_worker", "hotel_search", "done"),
        "llm_calls": state.get("llm_calls", 0),
    }
