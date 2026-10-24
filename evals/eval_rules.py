"""Deterministic eval rules (step 5.1) — hard requirements for a run.

Pure functions over ``itinerary_json`` + the rendered report text — no
network, no LLM. Used by ``evals/run_evals.py`` and unit tests.

Rules (IMPLEMENTATION 5.1):
  1. ``budget``   — verified spend ≤ budget limit
  2. ``days``     — exactly N day cards for an N-day trip
  3. ``daily``    — every day card has ≥ 1 activity
  4. ``bookings`` — flights + hotel included (same-country trips skip
                    flights by design — pass ``require_flights=False``)
  5. ``totals``   — totals block complete AND the report echoes the
                    verified total figure
"""

from __future__ import annotations

from typing import Any

_EPSILON = 0.01


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _fmt(value: float) -> str:
    return f"{value:,.0f}"


def check_budget(itinerary: dict[str, Any]) -> dict[str, Any]:
    totals = itinerary.get("totals") or {}
    verified = totals.get("verified_cost")
    budget = totals.get("budget_total")
    if not _is_num(verified) or not _is_num(budget):
        return {
            "name": "budget",
            "passed": False,
            "detail": "totals missing verified_cost/budget_total",
        }
    passed = verified <= budget + _EPSILON
    return {
        "name": "budget",
        "passed": passed,
        "detail": (
            f"verified {_fmt(verified)} ≤ budget {_fmt(budget)}"
            if passed
            else f"verified {_fmt(verified)} EXCEEDS budget {_fmt(budget)}"
        ),
    }


def check_days(itinerary: dict[str, Any]) -> dict[str, Any]:
    trip = itinerary.get("trip") or {}
    days = itinerary.get("days") or []
    expected = trip.get("days")
    if not _is_num(expected) or expected < 1:
        return {
            "name": "days",
            "passed": False,
            "detail": "trip.days missing or invalid",
        }
    passed = len(days) == int(expected)
    return {
        "name": "days",
        "passed": passed,
        "detail": (
            f"{len(days)} day card(s) for a {int(expected)}-day trip"
            if passed
            else f"expected {int(expected)} day card(s), found {len(days)}"
        ),
    }


def check_daily_activities(itinerary: dict[str, Any]) -> dict[str, Any]:
    days = itinerary.get("days") or []
    if not days:
        return {
            "name": "daily",
            "passed": False,
            "detail": "no day cards at all",
        }
    empty = [
        card.get("day", i + 1)
        for i, card in enumerate(days)
        if not (card.get("activities") or [])
    ]
    if empty:
        return {
            "name": "daily",
            "passed": False,
            "detail": "day(s) with no activities: " + ", ".join(map(str, empty)),
        }
    return {
        "name": "daily",
        "passed": True,
        "detail": f"all {len(days)} day(s) have ≥1 activity",
    }


def check_bookings(
    itinerary: dict[str, Any], require_flights: bool = True
) -> dict[str, Any]:
    flights = itinerary.get("flights") or []
    hotels = itinerary.get("hotels") or []
    problems = []
    if require_flights and not flights:
        problems.append("no flights")
    if not hotels:
        problems.append("no hotel")
    if problems:
        return {
            "name": "bookings",
            "passed": False,
            "detail": "; ".join(problems),
        }
    parts = [f"{len(flights)} flight(s)" if require_flights else "flights skipped"]
    parts.append(f"{len(hotels)} stay(s)")
    return {"name": "bookings", "passed": True, "detail": " + ".join(parts)}


def check_totals_displayed(
    itinerary: dict[str, Any], text: str
) -> dict[str, Any]:
    totals = itinerary.get("totals") or {}
    verified = totals.get("verified_cost")
    budget = totals.get("budget_total")
    if not _is_num(verified) or not _is_num(budget):
        return {
            "name": "totals",
            "passed": False,
            "detail": "totals block incomplete",
        }
    text = text or ""
    # Reports render money as f"{value:,.0f}" — accept that or the
    # plain integer form so minor formatting changes don't fail the rule.
    figures = {_fmt(verified), str(int(verified))}
    echoed = any(fig in text for fig in figures)
    if not echoed:
        return {
            "name": "totals",
            "passed": False,
            "detail": f"report never mentions the verified total {_fmt(verified)}",
        }
    return {
        "name": "totals",
        "passed": True,
        "detail": f"report echoes verified total {_fmt(verified)}",
    }


def evaluate(
    itinerary: dict[str, Any],
    text: str = "",
    require_flights: bool = True,
) -> dict[str, Any]:
    """Run every rule. Returns score, per-check details, failures."""
    checks = [
        check_budget(itinerary),
        check_days(itinerary),
        check_daily_activities(itinerary),
        check_bookings(itinerary, require_flights=require_flights),
        check_totals_displayed(itinerary, text),
    ]
    n_passed = sum(1 for c in checks if c["passed"])
    return {
        "passed": n_passed == len(checks),
        "score": f"{n_passed}/{len(checks)}",
        "n_passed": n_passed,
        "n_checks": len(checks),
        "checks": checks,
        "failures": [c["name"] for c in checks if not c["passed"]],
    }
