"""Tests for the keyless FX conversion tool (step 3C.1b).

Covers: same-currency passthrough (no HTTP), USD-based conversion math,
24h disk cache (repeat converts cost zero fetches), stale-cache refresh,
and the honesty rule — ANY failure returns ``None``, never an invented
rate.
"""

from __future__ import annotations

import json
import time

import pytest

from tools import currency_tool


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(currency_tool, "RATES_FILE", tmp_path / "rates.json")
    return tmp_path


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self._status = status

    def raise_for_status(self):
        if self._status >= 400:
            raise RuntimeError(f"HTTP {self._status}")

    def json(self):
        return self._payload


def _patch_get(monkeypatch, payload=None, status=200, error=None):
    calls = {"n": 0}

    def fake_get(url, timeout=None):
        calls["n"] += 1
        if error is not None:
            raise error
        return _Resp(
            payload
            if payload is not None
            else {
                "result": "success",
                "rates": {"USD": 1.0, "BDT": 120.0, "EUR": 0.9},
            },
            status,
        )

    monkeypatch.setattr(currency_tool.requests, "get", fake_get)
    return calls


def test_same_currency_passthrough_never_fetches(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    assert currency_tool.convert(100, "BDT", "BDT") == 100.0
    assert currency_tool.convert(45.5, "usd", "USD") == 45.5
    assert calls["n"] == 0


def test_convert_usd_to_target(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    # 10 USD × 120 BDT/USD = 1200 BDT
    assert currency_tool.convert(10, "USD", "BDT") == 1200.0
    assert calls["n"] == 1
    assert (isolated / "rates.json").exists()      # disk cache written

    # second convert → disk cache, zero new HTTP
    assert currency_tool.convert(20, "USD", "BDT") == 2400.0
    assert calls["n"] == 1


def test_convert_back_to_usd(isolated, monkeypatch):
    _patch_get(monkeypatch)
    # 1200 BDT ÷ 120 = 10 USD
    assert currency_tool.convert(1200, "BDT", "USD") == 10.0


def test_convert_between_non_usd_currencies(isolated, monkeypatch):
    _patch_get(monkeypatch)
    # 90 EUR → USD: 90 × 1 / 0.9 = 100 USD → BDT: 100 × 120 = 12000
    assert currency_tool.convert(90, "EUR", "BDT") == 12000.0


def test_network_failure_returns_none(isolated, monkeypatch):
    _patch_get(monkeypatch, error=RuntimeError("net down"))
    assert currency_tool.convert(10, "USD", "BDT") is None


def test_unknown_currency_returns_none(isolated, monkeypatch):
    _patch_get(monkeypatch)
    assert currency_tool.convert(10, "USD", "XYZ") is None


def test_error_payload_returns_none(isolated, monkeypatch):
    _patch_get(
        monkeypatch,
        payload={"result": "error", "error-type": "unsupported-code"},
    )
    assert currency_tool.get_rates() is None
    assert currency_tool.convert(10, "USD", "BDT") is None


def test_stale_cache_triggers_refetch(isolated, monkeypatch):
    calls = _patch_get(monkeypatch)
    (isolated / "rates.json").write_text(
        json.dumps(
            {"fetched_at": time.time() - 25 * 3600, "rates": {"USD": 1, "BDT": 99.0}}
        ),
        encoding="utf-8",
    )
    # 25h-old cache is stale → fresh rates (120), not the stale 99
    assert currency_tool.convert(10, "USD", "BDT") == 1200.0
    assert calls["n"] == 1


def test_rate_status_reports_cache(isolated, monkeypatch):
    assert currency_tool.rate_status()["cached"] is False
    _patch_get(monkeypatch)
    currency_tool.get_rates()
    status = currency_tool.rate_status()
    assert status["cached"] is True
    assert status["fresh"] is True
    assert status["currencies"] == 3
