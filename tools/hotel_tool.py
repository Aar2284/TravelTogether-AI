"""SerpAPI hotel search (step 3C.1) — Google Hotels on a strict budget.

Free tier: 250 searches/month. We hard-cap at ``BUDGET_CAP`` (240) with a
persistent counter file so a server restart can never overspend, and we
increment *before* each HTTP request (conservative — a failed request may
still bill). A 7-day destination cache sits in front of the budget:
repeat destinations (and the hotel worker's up-to-3 recheck runs) cost
zero searches.

Returns:
- ``list[dict]`` — hotel items (same shape as ``parse_hotel_snippets``);
  ``cost`` is a real extracted Google Hotels figure or ``None``.
- ``[]`` — the API answered, nothing found (also cached).
- ``None`` — budget exhausted / missing key / API error. The caller
  falls back to Tavily context-only (names, no prices) so a trip never
  breaks and a price is never invented.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

from tools import currency_tool

load_dotenv()

EventEmit = Callable[[str, str], None]

SERP_ENDPOINT = "https://serpapi.com/search.json"
BUDGET_CAP = 240                      # of 250 free — 10/month headroom
CACHE_TTL_DAYS = 7
BUDGET_FILE = Path("data/cache/serp_budget.json")
CACHE_DIR = Path("data/cache")


class SerpBudgetExceeded(Exception):
    """Monthly SerpAPI search budget is used up."""


def _redact(text: str, key: str) -> str:
    """Strip the API key from any message (URLs contain it)."""
    if key:
        text = text.replace(key, "***")
    return text


def _noop(event_type: str, detail: str) -> None:
    return None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _month_key() -> str:
    return _now().strftime("%Y-%m")


# ---------------------------------------------------------------------
# Persistent budget counter (best-effort file IO — never raises)
# ---------------------------------------------------------------------

def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, data: Any) -> None:
    """Atomic best-effort write (tmp file + ``os.replace``) — a crash
    mid-write can never leave a torn JSON behind (U7 P1: a corrupt
    budget file used to silently reset the paid-API cap)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, path)
    except Exception:
        pass  # best-effort


# Serialises read-modify-write on the budget counter so concurrent
# trips in the same process can't lose an increment (U7 P1).
_BUDGET_LOCK = threading.Lock()


def budget_status() -> dict[str, Any]:
    """``{month, used, cap, remaining}`` with automatic month rollover."""
    month = _month_key()
    data = None
    if BUDGET_FILE.exists():
        try:
            data = json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
        except Exception:
            # Loudly flag the reset instead of silently reopening the
            # paid-API cap (atomic writes make this path rare).
            print(
                f"[hotel_tool] WARNING: corrupt {BUDGET_FILE} — "
                "resetting SerpAPI counter (cap accounting was lost)."
            )
    if not isinstance(data, dict) or data.get("month") != month:
        data = {"month": month, "used": 0}
        _save_json(BUDGET_FILE, data)
    try:
        used = int(data.get("used") or 0)
    except (TypeError, ValueError):
        used = 0
    return {
        "month": month,
        "used": used,
        "cap": BUDGET_CAP,
        "remaining": max(BUDGET_CAP - used, 0),
    }


def _reserve_slot() -> int:
    """Claim one search *before* the HTTP call. Raises when at cap.

    The whole read-modify-write runs under ``_BUDGET_LOCK`` (U7 P1).
    """
    with _BUDGET_LOCK:
        status = budget_status()
        if status["used"] >= BUDGET_CAP:
            raise SerpBudgetExceeded(
                f"SerpAPI budget exhausted: {status['used']}/{status['cap']} "
                f"used in {status['month']}"
            )
        used = status["used"] + 1
        _save_json(BUDGET_FILE, {"month": status["month"], "used": used})
        return used


# ---------------------------------------------------------------------
# Destination cache (7-day TTL — repeat trips cost 0 searches)
# ---------------------------------------------------------------------

def _slug(destination: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", destination.lower()).strip("-") or "unknown"


def _cache_path(destination: str, currency: str = "USD") -> Path:
    # Per-currency: a cached USD price must never leak into a BDT trip.
    ccy = re.sub(r"[^a-z0-9]+", "", (currency or "USD").lower()) or "usd"
    return CACHE_DIR / f"hotels_{_slug(destination)}_{ccy}.json"


def _cache_get(destination: str, currency: str = "USD") -> list[dict] | None:
    data = _load_json(_cache_path(destination, currency), None)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    try:
        saved = datetime.fromisoformat(str(data.get("saved_at")))
    except Exception:
        return None
    if saved.tzinfo is None:
        saved = saved.replace(tzinfo=timezone.utc)
    if _now() - saved > timedelta(days=CACHE_TTL_DAYS):
        return None
    return data["items"]


def _cache_put(destination: str, items: list[dict], currency: str = "USD") -> None:
    _save_json(
        _cache_path(destination, currency),
        {"saved_at": _now().isoformat(), "items": items},
    )


# ---------------------------------------------------------------------
# Currencies Google Hotels rejects (e.g. BDT) — learned once, then we
# go straight to USD + FX conversion for that currency (0 wasted credits)
# ---------------------------------------------------------------------

_UNSUPPORTED_FILENAME = "serp_unsupported_ccy.json"


def _unsupported_path() -> Path:
    return CACHE_DIR / _UNSUPPORTED_FILENAME   # dynamic: honors patched CACHE_DIR


def _unsupported_currencies() -> set[str]:
    data = _load_json(_unsupported_path(), {})
    vals = data.get("unsupported") if isinstance(data, dict) else None
    if not isinstance(vals, list):
        return set()
    return {str(v).strip().upper() for v in vals if str(v).strip()}


def _mark_unsupported(currency: str) -> None:
    ccy = (currency or "").strip().upper()
    if not ccy:
        return
    known = _unsupported_currencies()
    if ccy in known:
        return
    known.add(ccy)
    _save_json(_unsupported_path(), {"unsupported": sorted(known)})


# ---------------------------------------------------------------------
# SerpAPI Google Hotels → shared hotel-item shape
# ---------------------------------------------------------------------

def _parse_properties(payload: dict, currency: str = "USD") -> list[dict[str, Any]]:
    """Only numbers SerpAPI itself extracted become ``cost``; else None."""
    # Prefer the currency the request echoed back; else the one we asked for.
    echoed = ((payload.get("search_parameters") or {}).get("currency")) or ""
    currency = (str(echoed).strip() or currency or "USD").upper()
    items: list[dict[str, Any]] = []
    for prop in (payload.get("properties") or [])[:6]:
        if not isinstance(prop, dict):
            continue
        rate = prop.get("rate_per_night") or {}
        cost = rate.get("extracted_lowest")
        if cost is None:
            cost = rate.get("extracted_average")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost < 0:
            cost = None
        else:
            cost = float(cost)
        rating = prop.get("overall_rating")
        why_bits = []
        if isinstance(rating, (int, float)):
            why_bits.append(f"{rating}★ guest rating")
        hotel_class = prop.get("hotel_class")
        if hotel_class:
            why_bits.append(str(hotel_class))
        prop_type = prop.get("property_type")
        if prop_type:
            why_bits.append(str(prop_type))

        items.append(
            {
                "type": "hotel",
                "name": prop.get("name") or "",
                "location": prop.get("address") or None,
                "nights": None,        # filled by manager from trip days
                "cost": cost,          # extracted figure or None — never invented
                "currency": currency if cost is not None else None,
                "why": " · ".join(why_bits) or "Listed on Google Hotels.",
                "source": "serpapi",
            }
        )
    return items


def _format_results(items: list[dict[str, Any]]) -> str:
    """Readable ``hotel_results`` string for the API response."""
    lines = []
    for i, item in enumerate(items, 1):
        price = (
            f"{item['cost']:,.0f} {item['currency']}"
            if item.get("cost") is not None
            else "price unverified"
        )
        loc = f" — {item['location']}" if item.get("location") else ""
        lines.append(f"{i}. **{item['name']}**{loc}\n   {price} · {item['why']}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def search_hotels_serp(
    destination: str,
    nights: int | None = None,
    currency: str = "USD",
    emit: EventEmit | None = None,
) -> list[dict[str, Any]] | None:
    """Search stays for *destination* under the monthly budget.

    Google Hotels requires stay dates: check-in is fixed at **today+14**
    (no trip dates are collected), check-out = check-in + ``nights``
    (default 2). Returned ``cost`` is converted to the **total stay
    cost** (per-night rate × nights) to match the pipeline contract.

    ``currency`` is passed straight to Google Hotels so prices come back
    **native in the trip's currency** (no FX conversion); the cache is
    keyed per currency so a USD entry never serves a BDT trip. Codes
    Google rejects (e.g. BDT) are learned once, then fetched in USD and
    converted at the daily reference rate (``tools/currency_tool.py``) —
    conversion failure leaves the price unverified, never a wrong-
    currency sum.

    Cache hit → 0 credits. Budget exhausted / error / no key → ``None``
    (caller falls back to Tavily context-only).
    """
    emit = emit or _noop
    destination = (destination or "").strip()
    if not destination:
        return None
    currency = (currency or "USD").strip().upper() or "USD"
    try:
        nights = max(int(nights or 2), 1)
    except (TypeError, ValueError):
        nights = 2

    key = os.getenv("SERP_API_KEY") or ""
    if not key:
        emit("agent_retry", "SERP_API_KEY not set — skipping SerpAPI hotels.")
        return None

    # 1) cache first — zero spend (keyed by destination AND currency)
    cached = _cache_get(destination, currency)
    if cached is not None:
        emit(
            "agent_thought",
            f"Hotel cache hit for {destination} ({currency}) "
            f"({len(cached)} stays) — 0 API credits used.",
        )
        return cached

    # Google Hotels rejects some codes (e.g. BDT). Learn once per
    # currency, then go straight to USD + FX conversion — no more
    # wasted credits on a known-unsupported code.
    effective = currency
    needs_fx = False
    if currency != "USD" and currency in _unsupported_currencies():
        effective, needs_fx = "USD", True

    # 2) budget gate — reserve before the request
    try:
        used = _reserve_slot()
    except SerpBudgetExceeded as exc:
        emit("agent_retry", f"{exc} — using Tavily context only (no prices).")
        return None

    # 3) the single well-formed query (Google Hotels needs stay dates)
    check_in = (_now() + timedelta(days=14)).date()
    check_out = check_in + timedelta(days=nights)

    def _query(cur: str):
        """One SerpAPI call. Returns (payload, unsupported_currency)."""
        resp = requests.get(
            SERP_ENDPOINT,
            params={
                "engine": "google_hotels",
                "q": f"hotels in {destination}",
                "api_key": key,
                "hl": "en",
                "gl": "us",
                "currency": cur,
                "check_in_date": check_in.isoformat(),
                "check_out_date": check_out.isoformat(),
            },
            timeout=15,
        )
        if resp.status_code >= 400:
            body = str(getattr(resp, "text", "") or "")
            if "Unsupported" in body and "currency" in body:
                return None, True
            resp.raise_for_status()
        payload = resp.json()
        return (payload if isinstance(payload, dict) else {}), False

    try:
        payload, unsupported = _query(effective)
        if unsupported:
            _mark_unsupported(effective)      # remembered forever
            needs_fx = True
            effective = "USD"
            used = _reserve_slot()            # second slot for the retry
            payload, unsupported = _query("USD")
            if unsupported:
                raise RuntimeError("USD rejected by Google Hotels")
    except SerpBudgetExceeded as exc:
        emit("agent_retry", f"{exc} — using Tavily context only (no prices).")
        return None
    except Exception as exc:
        # never leak the key into events/logs (URLs contain it)
        msg = _redact(str(exc), key)
        emit("agent_retry", f"SerpAPI hotel search failed: {msg}")
        return None

    items = _parse_properties(payload, effective)
    # per-night rate → total stay cost (pipeline contract), stamp nights
    for item in items:
        item["nights"] = nights
        if item["cost"] is not None:
            item["cost"] = round(item["cost"] * nights, 2)

    # 4) USD prices → trip currency at the daily reference rate.
    #    Conversion failure → cost None (unverified), NEVER a USD
    #    number summed against a BDT budget.
    fx_failed = False
    if needs_fx:
        for item in items:
            if item["cost"] is None:
                item["currency"] = None
                continue
            converted = currency_tool.convert(
                item["cost"], "USD", currency, emit=emit
            )
            if converted is None:
                fx_failed = True
                item["cost"] = None
                item["currency"] = None
                item["fx"] = f"USD price; {currency} conversion unavailable"
            else:
                item["cost"] = converted
                item["currency"] = currency
                item["fx"] = f"USD price × daily reference rate → {currency}"

    # cache empty results too (no re-burn) — but not a failed conversion
    if not fx_failed:
        _cache_put(destination, items, currency)
    emit(
        "agent_thought",
        f"SerpAPI: {len(items)} stay(s) for {destination} in {currency} "
        f"({nights} night(s) total"
        + (", FX-converted" if needs_fx else "")
        + f") — {used}/{BUDGET_CAP} searches used this month.",
    )
    return items


def search_results_text(
    destination: str,
    items: list[dict[str, Any]] | None,
) -> str:
    """Formatted ``hotel_results`` text for state/API responses."""
    if items is None:
        return ""
    return _format_results(items)
