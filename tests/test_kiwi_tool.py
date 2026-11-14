"""Tests for the Kiwi.com MCP fare tool (step U6).

The real endpoint is network-only; here every JSON-RPC exchange is
faked so the suite stays offline. What matters: SSE / plain-JSON
parsing, cheapest-itinerary selection, dd/mm/yyyy + nights arguments,
honest ``None`` on every failure mode, and currency conversion through
the existing keyless FX tool when Kiwi answers in a different currency.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tools import kiwi_tool
from tools.booking_links import trip_dates
from tools.kiwi_tool import search_fare


@pytest.fixture(autouse=True)
def sleeps(monkeypatch) -> list:
    """Record retry delays instead of actually waiting (autouse)."""
    record: list = []
    monkeypatch.setattr(kiwi_tool.time, "sleep", record.append)
    return record


def _sse(message: dict) -> str:
    return f"event: message\ndata: {json.dumps(message)}\n\n"


def _response(text: str, content_type: str = "text/event-stream", ok: bool = True):
    resp = SimpleNamespace(text=text, headers={"content-type": content_type})

    def raise_for_status():
        if not ok:
            raise kiwi_tool.requests.exceptions.HTTPError("500")

    resp.raise_for_status = raise_for_status
    return resp


def _init_ok() -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocolVersion": "2025-11-25",
            "serverInfo": {"name": "kiwicom-flight-search"},
        },
    }


def _tool_result(payload: dict) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
    }


def _itinerary(price, booking: str, carrier: str = "Cathay Pacific") -> dict:
    return {
        "price": price,
        "tripType": "return",
        "totalDurationSeconds": 105900,
        "bookingUrl": booking,
        "outbound": {
            "route": ["DAC", "HKG", "NRT"],
            "departureTime": "2026-12-29T23:15:00",
            "arrivalTime": "2026-12-30T15:30:00",
            "stops": 1,
            "segments": [{"carrierName": carrier}],
        },
        "inbound": {
            "route": ["NRT", "HKG", "DAC"],
            "departureTime": "2027-01-05T08:50:00",
        },
    }


def _payload(itins: list, currency: str = "USD", count: int | None = None) -> dict:
    return {
        "query": "DAC → NRT",
        "currency": currency,
        "resultsCount": len(itins) if count is None else count,
        "itineraries": itins,
        "searchTimeMs": 1810,
    }


def _error_payload() -> dict:
    """The server's throttled/degraded answer shape (seen live)."""
    return {
        "query": "DAC → NRT",
        "currency": None,
        "passengers": None,
        "resultsCount": 0,
        "itineraries": [],
        "searchTimeMs": 4,
        "error": "Something went wrong.",
    }


def _frame(message: dict, content_type: str) -> str:
    if "application/json" in content_type:
        return json.dumps(message)
    return _sse(message)


def _install(monkeypatch, *, init=None, call=None, call_seq=None, text=None,
             ok=True, content_type: str = "text/event-stream") -> list:
    """Fake ``requests.post`` routed by JSON-RPC id; returns call log."""
    calls: list[dict] = []
    call_index = {"n": 0}

    def fake_post(url, json=None, headers=None, timeout=None):
        payload = json or {}
        calls.append(payload)
        mid = payload.get("id")
        if text is not None:
            return _response(text, content_type=content_type, ok=ok)
        if mid == 1:
            body = init or _init_ok()
        elif mid is None:  # notifications/initialized → empty ack
            return _response("", content_type=content_type, ok=ok)
        elif call_seq is not None:  # per-attempt tools/call responses
            body = call_seq[min(call_index["n"], len(call_seq) - 1)]
            call_index["n"] += 1
        else:
            body = call
        if body is None:
            return _response("", content_type=content_type, ok=ok)
        return _response(_frame(body, content_type), content_type=content_type, ok=ok)

    monkeypatch.setattr(kiwi_tool.requests, "post", fake_post)
    return calls


def test_happy_path_returns_cheapest_itinerary(monkeypatch, sleeps):
    payload = _payload([
        _itinerary(950.0, "https://kiwi.com/b/mid"),
        _itinerary(816.0, "https://kiwi.com/b/cheap"),
        _itinerary("free", "https://kiwi.com/b/junk"),  # unpriced → skipped
    ])
    _install(monkeypatch, call=_tool_result(payload))

    fare = search_fare("dac", "nrt", days=7, currency="usd")

    assert fare is not None
    assert fare["price"] == 816.0
    assert fare["currency"] == "USD"
    assert fare["quoted_currency"] == "USD"
    assert fare["carrier"] == "Cathay Pacific"
    assert fare["booking_url"] == "https://kiwi.com/b/cheap"
    assert fare["route_out"] == ["DAC", "HKG", "NRT"]
    assert fare["route_in"] == ["NRT", "HKG", "DAC"]
    assert fare["stops"] == 1
    assert fare["departure"] == "2026-12-29T23:15:00"
    assert "kiwi.com" in fare["source"]
    assert sleeps == []  # healthy answer → no retry delay


def test_arguments_use_dmy_date_and_nights(monkeypatch):
    calls = _install(
        monkeypatch, call=_tool_result(_payload([_itinerary(500.0, "https://kiwi.com/b")]))
    )

    search_fare("DAC", "NRT", days=7, currency="USD")

    tool_calls = [c for c in calls if c.get("id") == 2]
    assert len(tool_calls) == 1
    assert tool_calls[0]["params"]["name"] == "search-flight"
    args = tool_calls[0]["params"]["arguments"]

    check_in, check_out = trip_dates(7)
    year, month, day = check_in.split("-")
    assert args["departureDate"] == f"{day}/{month}/{year}"  # dd/mm/yyyy
    assert args["nights_in_dst_from"] == 6 and args["nights_in_dst_to"] == 6
    assert args["flyFrom"] == "DAC" and args["flyTo"] == "NRT"
    assert args["adults"] == 1
    assert args["currency"] == "USD"

    methods = [c.get("method") for c in calls]
    assert methods[0] == "initialize"
    assert "notifications/initialized" in methods


def test_zero_results_returns_none(monkeypatch, sleeps):
    calls = _install(monkeypatch, call=_tool_result(_payload([])))
    assert search_fare("DAC", "NRT", days=7, currency="USD") is None
    assert sleeps == []  # genuine empty result → no waiting
    assert len([c for c in calls if c.get("id") == 2]) == 1  # one attempt


def test_retries_after_server_error_payload(monkeypatch, sleeps):
    good = _tool_result(_payload([_itinerary(816.0, "https://kiwi.com/b")]))
    calls = _install(
        monkeypatch,
        call_seq=[_tool_result(_error_payload()), good],
    )

    fare = search_fare("DAC", "NRT", days=7, currency="USD")

    assert fare is not None and fare["price"] == 816.0
    assert sleeps == [10.0]  # one backoff, then success
    assert len([c for c in calls if c.get("id") == 2]) == 2


def test_persistent_error_gives_up_after_max_attempts(monkeypatch, sleeps):
    err = _tool_result(_error_payload())
    calls = _install(monkeypatch, call_seq=[err, err, err])

    assert search_fare("DAC", "NRT", days=7, currency="USD") is None
    assert sleeps == [10.0, 20.0]  # bounded backoff, then honest None
    assert len([c for c in calls if c.get("id") == 2]) == 3


def test_http_error_returns_none(monkeypatch):
    _install(monkeypatch, ok=False)
    assert search_fare("DAC", "NRT", days=7, currency="USD") is None


def test_garbage_body_returns_none(monkeypatch):
    _install(monkeypatch, text="<<< definitely not sse or json >>>")
    assert search_fare("DAC", "NRT", days=7, currency="USD") is None


def test_initialize_failure_short_circuits(monkeypatch):
    calls = _install(
        monkeypatch,
        init={"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "no"}},
    )
    assert search_fare("DAC", "NRT", days=7, currency="USD") is None
    assert not any(c.get("id") == 2 for c in calls)  # tools/call never sent


def test_tool_level_error_returns_none(monkeypatch):
    msg = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"isError": True, "content": [{"type": "text", "text": "boom"}]},
    }
    _install(monkeypatch, call=msg)
    assert search_fare("DAC", "NRT", days=7, currency="USD") is None


def test_plain_json_content_type_supported(monkeypatch):
    payload = _payload([_itinerary(777.0, "https://kiwi.com/b/json")])
    _install(monkeypatch, call=_tool_result(payload), content_type="application/json")
    fare = search_fare("DAC", "NRT", days=7, currency="USD")
    assert fare is not None and fare["price"] == 777.0


def test_missing_or_equal_route_returns_none(monkeypatch):
    calls = _install(monkeypatch, call=_tool_result(_payload([])))
    assert search_fare("", "NRT", days=7, currency="USD") is None
    assert search_fare("DAC", "DAC", days=7, currency="USD") is None
    assert calls == []  # never hit the network


def test_currency_mismatch_converts_via_fx_tool(monkeypatch):
    payload = _payload([_itinerary(700.0, "https://kiwi.com/b/eur")], currency="EUR")
    _install(monkeypatch, call=_tool_result(payload))

    seen = {}

    def fake_convert(amount, src, dst, emit=None):
        seen["args"] = (amount, src, dst)
        return 900.0

    monkeypatch.setattr(kiwi_tool.currency_tool, "convert", fake_convert)

    fare = search_fare("DAC", "NRT", days=7, currency="USD")
    assert fare is not None
    assert fare["price"] == 900.0
    assert fare["quoted_currency"] == "EUR"
    assert seen["args"] == (700.0, "EUR", "USD")


def test_currency_convert_failure_returns_none(monkeypatch):
    payload = _payload([_itinerary(700.0, "https://kiwi.com/b/eur")], currency="EUR")
    _install(monkeypatch, call=_tool_result(payload))
    monkeypatch.setattr(kiwi_tool.currency_tool, "convert", lambda *a, **k: None)
    assert search_fare("DAC", "NRT", days=7, currency="USD") is None
