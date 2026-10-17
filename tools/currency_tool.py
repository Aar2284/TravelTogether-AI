"""Currency conversion (step 3C.1b) — keyless daily FX rates.

Uses ExchangeRate-API's open-access endpoint (no API key, no signup):
https://open.er-api.com/v6/latest/USD

Honesty rules (same as the Budget Worker):
- Rates are fetched once and cached on disk for 24h — a *daily
  reference rate*, never presented as a live tick.
- ``convert()`` returns ``None`` on ANY failure (network, unknown
  currency, stale data) — callers must treat ``None`` as "cannot
  verify" and never substitute an invented number.
- Attribution: their terms require a discreet credit on pages that
  show converted rates ("Rates by ExchangeRate-API") — rendered in
  chat.html + trip.html footers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

load_dotenv()

EventEmit = Callable[[str, str], None]

RATES_ENDPOINT = "https://open.er-api.com/v6/latest/USD"
RATES_TTL_SECONDS = 24 * 60 * 60          # data refreshes once a day
RATES_FILE = Path("data/cache/rates.json")

TIMEOUT = 10


def _noop(event_type: str, detail: str) -> None:
    return None


def _load_cache() -> dict[str, Any] | None:
    """Read the disk cache if present and fresh (best-effort)."""
    try:
        if not RATES_FILE.exists():
            return None
        data = json.loads(RATES_FILE.read_text(encoding="utf-8"))
        rates = data.get("rates")
        fetched = float(data.get("fetched_at") or 0)
        if not isinstance(rates, dict) or not rates:
            return None
        import time

        if time.time() - fetched > RATES_TTL_SECONDS:
            return None
        return data
    except Exception:
        return None


def _save_cache(rates: dict[str, Any]) -> None:
    """Persist rates with a fetch timestamp (best-effort, never raises)."""
    try:
        import time

        RATES_FILE.parent.mkdir(parents=True, exist_ok=True)
        RATES_FILE.write_text(
            json.dumps(
                {"fetched_at": time.time(), "rates": rates},
                indent=1,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def get_rates(emit: EventEmit | None = None, force: bool = False) -> dict[str, float] | None:
    """USD-based rates dict, cached on disk for 24h. ``None`` on failure."""
    emit = emit or _noop
    if not force:
        cached = _load_cache()
        if cached is not None:
            return cached["rates"]
    try:
        resp = requests.get(RATES_ENDPOINT, timeout=TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        emit("agent_retry", f"FX rates fetch failed: {exc}")
        return None
    if not isinstance(payload, dict) or payload.get("result") != "success":
        emit("agent_retry", "FX rates fetch returned an error payload.")
        return None
    rates = payload.get("rates")
    if not isinstance(rates, dict) or not rates:
        return None
    _save_cache(rates)
    emit("agent_thought", "Updated daily reference exchange rates.")
    return rates


def convert(
    amount: float,
    src: str,
    dst: str,
    emit: EventEmit | None = None,
) -> float | None:
    """Convert *amount* from *src* to *dst* at the daily reference rate.

    Same currency → the amount unchanged. Any failure → ``None``.
    """
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return None
    src = (src or "").strip().upper()
    dst = (dst or "").strip().upper()
    if not src or not dst:
        return None
    if src == dst:
        return round(value, 2)
    rates = get_rates(emit=emit)
    if not rates:
        return None
    try:
        src_rate = float(rates[src])   # units of src per 1 USD
        dst_rate = float(rates[dst])   # units of dst per 1 USD
    except (KeyError, TypeError, ValueError):
        return None
    if src_rate <= 0:
        return None
    return round(value * dst_rate / src_rate, 2)


def rate_status() -> dict[str, Any]:
    """Observability: cache freshness + coverage (for /health, tests)."""
    cached = _load_cache()
    if cached is None:
        return {"cached": False, "fresh": False, "currencies": 0}
    import time

    age = time.time() - float(cached.get("fetched_at") or 0)
    return {
        "cached": True,
        "fresh": age <= RATES_TTL_SECONDS,
        "age_seconds": round(age),
        "currencies": len(cached.get("rates") or {}),
    }
