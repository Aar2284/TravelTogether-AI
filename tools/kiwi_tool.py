"""Flight fares via Kiwi.com's keyless MCP server (step U6).

AviationStack (``tools/flight_tool.py``) returns live flight *status*
but never a price, so flights used to ship as "price unverified" and
added 0 to the verified budget total. This tool queries Kiwi.com's
public MCP endpoint — ``https://mcp.kiwi.com``, no API key, no signup —
for a real return fare and returns the cheapest itinerary found.

Protocol: JSON-RPC 2.0 over Streamable-HTTP (``initialize`` then
``tools/call`` on the single ``search-flight`` tool), responses framed
as ``text/event-stream``. Implemented directly on ``requests`` — no MCP
SDK dependency.

Honesty rules (same as the Budget Worker / other tools):
- ``search_fare()`` returns ``None`` on ANY failure (network, protocol,
  zero results, unconvertible currency). The caller keeps the old
  status-only items and the gate marks them unverified — we never
  invent or approximate a fare.
- The price is a Kiwi.com search result at query time, not a held
  quote; the returned booking link is where the traveller confirms it.
- Only ``search-flight`` is ever called; ``feedback-to-devs`` is never
  used.
"""

from __future__ import annotations

import json
import time
from datetime import date
from typing import Any

import requests

from tools import currency_tool
from tools.booking_links import trip_dates

MCP_ENDPOINT = "https://mcp.kiwi.com/"
PROTOCOL_VERSION = "2025-11-25"
CLIENT_INFO = {"name": "tripmate", "version": "1.0"}
TIMEOUT_SECONDS = 15

# The server intermittently answers a healthy request with
# {"error": "Something went wrong."} (sub-5 ms, throttling/burst
# protection) — a later attempt succeeds. Retry a bounded number of
# times with backoff; a genuine zero-itinerary result has NO error
# field and returns immediately without sleeping.
_MAX_ATTEMPTS = 3
_RETRY_DELAYS = (10.0, 20.0)

_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": PROTOCOL_VERSION,
}


def _parse_response(text: str, content_type: str) -> dict[str, Any] | None:
    """Extract the JSON-RPC message from a plain-JSON or SSE answer."""
    if not text:
        return None
    if "application/json" in (content_type or ""):
        try:
            msg = json.loads(text)
        except ValueError:
            return None
        return msg if isinstance(msg, dict) else None
    # Streamable-HTTP default: "event: message" + "data: {...}" frames.
    fallback: dict[str, Any] | None = None
    for frame in text.replace("\r\n", "\n").split("\n\n"):
        datas = [
            ln[5:].lstrip()
            for ln in frame.splitlines()
            if ln.startswith("data:")
        ]
        if not datas:
            continue
        try:
            msg = json.loads("".join(datas))
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        if "id" in msg:  # the actual RPC response wins
            return msg
        fallback = fallback or msg
    return fallback


def _post(payload: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC POST → parsed message, or None on any failure."""
    try:
        resp = requests.post(
            MCP_ENDPOINT,
            json=payload,
            headers=_HEADERS,
            timeout=TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException:
        return None
    return _parse_response(resp.text, resp.headers.get("content-type", ""))


def _rpc(
    method: str, params: dict[str, Any], msg_id: int | None
) -> dict[str, Any] | None:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
    if msg_id is not None:
        payload["id"] = msg_id
    msg = _post(payload)
    if msg_id is None:
        return {}  # notification: no response expected
    if msg is None or "error" in msg:
        return None
    return msg


def _tools_call(name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
    """Handshake + one tool call → the ``result`` object, or None."""
    init = _rpc(
        "initialize",
        {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        },
        msg_id=1,
    )
    if not init or not isinstance(init.get("result"), dict):
        return None
    _rpc("notifications/initialized", {}, msg_id=None)  # best-effort
    msg = _rpc("tools/call", {"name": name, "arguments": arguments}, msg_id=2)
    if not msg:
        return None
    result = msg.get("result")
    if not isinstance(result, dict) or result.get("isError"):
        return None
    return result


def _cheapest(data: dict[str, Any]) -> dict[str, Any] | None:
    """Lowest numeric-price itinerary, or None when none is priced."""
    best: dict[str, Any] | None = None
    best_price = 0.0
    for itinerary in data.get("itineraries") or []:
        if not isinstance(itinerary, dict):
            continue
        price = itinerary.get("price")
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            continue
        if price < 0:
            continue
        if best is None or price < best_price:
            best, best_price = itinerary, float(price)
    return best


def _fetch_fares(arguments: dict[str, Any]) -> dict[str, Any] | None:
    """One search-flight call → parsed payload (may carry ``error``)."""
    result = _tools_call("search-flight", arguments)
    if not result:
        return None
    text = None
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            break
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _dmy(iso_date: str) -> str:
    """Kiwi's departureDate format is dd/mm/yyyy."""
    year, month, day = iso_date.split("-")
    return f"{day}/{month}/{year}"


def _nights_between(start_iso: str, end_iso: str) -> int:
    try:
        return (date.fromisoformat(end_iso) - date.fromisoformat(start_iso)).days
    except ValueError:
        return 0


def search_fare(
    fly_from: str,
    fly_to: str,
    days: Any = None,
    currency: str = "",
) -> dict[str, Any] | None:
    """Cheapest round-trip fare for the route, or ``None``.

    ``days`` drives the return leg through the shared today+14
    convention (``tools.booking_links.trip_dates``) — no trip dates are
    collected anywhere, same as the hotel tool and the booking links.
    """
    origin = (fly_from or "").strip().upper()
    dest = (fly_to or "").strip().upper()
    if not origin or not dest or origin == dest:
        return None

    target_ccy = (currency or "").strip().upper() or "USD"
    check_in, check_out = trip_dates(days)
    arguments: dict[str, Any] = {
        "flyFrom": origin,
        "flyTo": dest,
        "departureDate": _dmy(check_in),
        "adults": 1,
        "currency": target_ccy,
    }
    nights = _nights_between(check_in, check_out)
    if nights > 0:
        arguments["nights_in_dst_from"] = nights
        arguments["nights_in_dst_to"] = nights

    data: dict[str, Any] | None = None
    for attempt in range(_MAX_ATTEMPTS):
        if attempt:
            time.sleep(_RETRY_DELAYS[attempt - 1])
        data = _fetch_fares(arguments)
        # Retry only transient failures: a protocol-level None or the
        # server's {"error": ...} payload. A real empty result (count 0,
        # no error) breaks out immediately — nothing to wait for.
        if data is not None and not data.get("error"):
            break

    if not data or data.get("error") or not data.get("resultsCount"):
        return None

    best = _cheapest(data)
    if best is None:
        return None

    price = float(best["price"])
    found_ccy = str(data.get("currency") or target_ccy).strip().upper()
    if found_ccy != target_ccy:
        # Daily reference rate from the existing keyless FX tool; a
        # failed conversion means "cannot verify" → None, never a guess.
        converted = currency_tool.convert(price, found_ccy, target_ccy)
        if converted is None:
            return None
        price = float(converted)

    outbound = best.get("outbound") or {}
    inbound = best.get("inbound") or {}
    segments = outbound.get("segments") or []
    carrier = ""
    if segments and isinstance(segments[0], dict):
        carrier = str(
            segments[0].get("carrierName") or segments[0].get("carrier") or ""
        )

    return {
        "price": price,
        "currency": target_ccy,
        "quoted_currency": found_ccy,
        "booking_url": str(best.get("bookingUrl") or ""),
        "carrier": carrier or "Unknown airline",
        "route_out": list(outbound.get("route") or []),
        "route_in": list(inbound.get("route") or []),
        "stops": outbound.get("stops"),
        "departure": outbound.get("departureTime"),
        "arrival": outbound.get("arrivalTime"),
        "return_departure": inbound.get("departureTime"),
        "duration_seconds": best.get("totalDurationSeconds"),
        "source": "kiwi.com search-flight (MCP)",
    }


if __name__ == "__main__":
    print(search_fare("DAC", "NRT", days=7, currency="USD"))
