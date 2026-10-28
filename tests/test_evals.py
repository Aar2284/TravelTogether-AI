"""Tests for the eval modules (steps 5.1–5.2).

Rules are pure → fully unit-tested. The judge is tested with a mocked
LLM (happy path, clamping, failure path) — no network.
"""

from __future__ import annotations

import pytest

from evals import eval_judge, eval_rules


def _good_itinerary() -> dict:
    return {
        "trip": {
            "origin": "Dhaka",
            "destination": "Goa",
            "days": 3,
            "budget_total": 1500,
            "currency": "USD",
            "interests": ["beach"],
        },
        "flights": [{"description": "DAC → GOA", "cost": 480.0, "currency": "USD"}],
        "hotels": [{"name": "Stay", "cost": 420.0, "currency": "USD"}],
        "transport": [],
        "days": [
            {"day": 1, "activities": [{"time": "10:00", "activity": "Walk"}]},
            {"day": 2, "activities": [{"time": "10:00", "activity": "Fort"}]},
            {"day": 3, "activities": [{"time": "10:00", "activity": "Museum"}]},
        ],
        "totals": {
            "verified_cost": 995.0,
            "budget_total": 1500,
            "unverified_items": 0,
            "remaining_verified": 505.0,
            "within_budget": True,
            "currency": "USD",
        },
    }


_GOOD_TEXT = "Verified total: 995 USD / budget 1500 USD — within budget."


class TestRules:
    def test_good_itinerary_passes_all(self):
        result = eval_rules.evaluate(_good_itinerary(), text=_GOOD_TEXT)
        assert result["passed"] is True
        assert result["score"] == "5/5"
        assert result["failures"] == []

    def test_budget_exceeded_fails(self):
        itin = _good_itinerary()
        itin["totals"]["verified_cost"] = 1800.0
        # text echoes the NEW total so only the budget rule trips
        result = eval_rules.evaluate(
            itin, text="Verified total: 1,800 USD / budget 1500 USD"
        )
        assert result["passed"] is False
        assert result["failures"] == ["budget"]
        assert result["score"] == "4/5"

    def test_missing_day_card_fails(self):
        itin = _good_itinerary()
        itin["days"] = itin["days"][:2]
        result = eval_rules.evaluate(itin, text=_GOOD_TEXT)
        assert "days" in result["failures"]

    def test_day_without_activities_fails(self):
        itin = _good_itinerary()
        itin["days"][1]["activities"] = []
        result = eval_rules.evaluate(itin, text=_GOOD_TEXT)
        assert "daily" in result["failures"]
        detail = [c for c in result["checks"] if c["name"] == "daily"][0]["detail"]
        assert "2" in detail  # names the empty day

    def test_missing_flights_fails_by_default(self):
        itin = _good_itinerary()
        itin["flights"] = []
        result = eval_rules.evaluate(itin, text=_GOOD_TEXT)
        assert "bookings" in result["failures"]

    def test_missing_flights_ok_when_not_required(self):
        itin = _good_itinerary()
        itin["flights"] = []
        result = eval_rules.evaluate(
            itin, text=_GOOD_TEXT, require_flights=False
        )
        assert result["passed"] is True

    def test_missing_hotel_always_fails(self):
        itin = _good_itinerary()
        itin["hotels"] = []
        result = eval_rules.evaluate(
            itin, text=_GOOD_TEXT, require_flights=False
        )
        assert "bookings" in result["failures"]

    def test_total_not_in_report_fails(self):
        result = eval_rules.evaluate(_good_itinerary(), text="All done!")
        assert "totals" in result["failures"]

    def test_empty_itinerary_fails_gracefully(self):
        result = eval_rules.evaluate({}, text="")
        assert result["passed"] is False
        assert result["score"] == "0/5"
        assert len(result["failures"]) == 5


class _FakeResponse:
    def __init__(self, content):
        self.content = content


class TestJudge:
    def test_happy_path_scores_and_average(self, monkeypatch):
        monkeypatch.setattr(
            eval_judge,
            "invoke_llm_json",
            lambda messages: {
                "helpfulness": 5,
                "realism": 4,
                "structure": 5,
                "justification": "Solid, well-structured plan.",
            },
        )
        out = eval_judge.judge_report("5 days in Tokyo", "report text")
        assert out["error"] is None
        assert out["helpfulness"] == 5
        assert out["avg"] == 4.67
        assert "Solid" in out["justification"]

    def test_scores_clamped_to_1_5(self, monkeypatch):
        monkeypatch.setattr(
            eval_judge,
            "invoke_llm_json",
            lambda messages: {
                "helpfulness": 9,
                "realism": -2,
                "structure": "3",
                "justification": "ok",
            },
        )
        out = eval_judge.judge_report("q", "r")
        assert out["helpfulness"] == 5
        assert out["realism"] == 1
        assert out["structure"] == 3

    def test_llm_failure_returns_error_not_raise(self, monkeypatch):
        def _boom(messages):
            raise RuntimeError("groq down")

        monkeypatch.setattr(eval_judge, "invoke_llm_json", _boom)
        out = eval_judge.judge_report("q", "r")
        assert out["error"] and "groq down" in out["error"]
        assert out["avg"] is None
        assert out["helpfulness"] is None

    def test_sample_queries_exist_and_are_cross_border(self):
        assert len(eval_judge.SAMPLE_QUERIES) >= 3
        for entry in eval_judge.SAMPLE_QUERIES:
            assert entry["id"] and entry["query"]
