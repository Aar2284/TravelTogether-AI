"""Tests for the graph wiring (step 4.3 / 3C.2).

Covers: pipeline/NEXT_AFTER consistency, same-country trips skipping
the flight worker, transport running before the assembler, and budget
rejection routing through replan back to the rejecting worker.
"""

from __future__ import annotations

from backend import graph as g
from backend.graph import (
    NEXT_AFTER,
    WORKER_PIPELINE,
    build_graph,
    route_after_gate,
    route_after_manager,
    route_after_replan,
)


def _plan(**over):
    plan = {
        "origin": "DAC",
        "destination": "CXB",
        "days": 3,
        "budget_total": 500.0,
        "currency": "USD",
        "interests": ["food"],
        "transport_modes": ["flight"],
        "same_country": False,
        "destination_brief": "",
        "llm_calls": 1,
    }
    plan.update(over)
    return plan


def _stub(calls, name, items_key, items):
    """Recording stub worker. *items* may be a list or a callable."""
    def fn(state, emit=None):
        calls.append(name)
        payload = items(state) if callable(items) else list(items)
        return {items_key: payload, "current_agent": name, "llm_calls": 0}
    return fn


def _flight(state):
    return [{"description": "DAC → CXB", "cost": 100.0, "currency": "USD"}]


def _hotel(state):
    return [{"name": "Test Stay", "nights": 3, "cost": 20.0, "currency": "USD"}]


def _activity(state):
    return [{"activity": "Walk", "cost": 10.0, "currency": "USD"}]


def _transport(state):
    return [
        {
            "mode": "taxi",
            "description": "Taxi DAC → CXB",
            "cost": None,
            "estimated_cost": 4500.0,
            "currency": "BDT",
            "estimated": True,
        }
    ]


def _run(monkeypatch, plan_over=None, flight_items=_flight, budget=500.0):
    """Build a stub graph, invoke it, return (result, calls, events)."""
    calls: list[str] = []
    events: list[tuple[str, str]] = []

    plan = _plan(budget_total=budget, **(plan_over or {}))
    monkeypatch.setattr(g, "parse_request", lambda q, emit=None: dict(plan))
    monkeypatch.setattr(g, "save_trip", lambda state: None)

    worker_fns = {
        "flight_worker": _stub(calls, "flight_worker", "flight_items", flight_items),
        "hotel_worker": _stub(calls, "hotel_worker", "hotel_items", _hotel),
        "activity_worker": _stub(
            calls, "activity_worker", "activity_items", _activity
        ),
        "transport_worker": _stub(
            calls, "transport_worker", "transport_items", _transport
        ),
    }
    graph = build_graph(
        worker_fns=worker_fns, emit=lambda t, d: events.append((t, d))
    )
    result = graph.invoke({"user_query": "test trip", "llm_calls": 0})
    return result, calls, events


class TestPipelineConstants:
    def test_pipeline_order_ends_with_transport(self):
        names = [name for name, _, _ in WORKER_PIPELINE]
        assert names == [
            "flight_worker",
            "hotel_worker",
            "activity_worker",
            "transport_worker",
        ]

    def test_next_after_chain(self):
        assert NEXT_AFTER["activity_worker"] == "transport_worker"
        assert NEXT_AFTER["transport_worker"] == "assembler"
        assert NEXT_AFTER["flight_worker"] == "hotel_worker"
        assert NEXT_AFTER["hotel_worker"] == "activity_worker"

    def test_transport_category_and_items_key(self):
        entry = [e for e in WORKER_PIPELINE if e[0] == "transport_worker"]
        assert entry == [("transport_worker", "transport", "transport_items")]


class TestRouters:
    def test_manager_routes_same_country_to_hotel(self):
        assert route_after_manager({"same_country": True}) == "hotel_worker"

    def test_manager_routes_international_to_flight(self):
        assert route_after_manager({"same_country": False}) == "flight_worker"

    def test_manager_defaults_to_flight_when_unknown(self):
        assert route_after_manager({}) == "flight_worker"

    def test_gate_approved_transport_goes_to_assembler(self):
        state = {"gate_decision": "approved", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "assembler"

    def test_gate_recheck_transport_reruns_transport(self):
        state = {"gate_decision": "needs_recheck", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "transport_worker"

    def test_gate_reject_transport_goes_to_replan(self):
        state = {"gate_decision": "rejected", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "replan"

    def test_gate_skip_transport_goes_to_assembler(self):
        state = {"gate_decision": "skip", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "assembler"

    def test_replan_returns_to_rejecting_worker(self):
        state = {"current_worker": "transport_worker"}
        assert route_after_replan(state) == "transport_worker"


class TestFullRuns:
    def test_same_country_skips_flight(self, monkeypatch):
        result, calls, _ = _run(monkeypatch, plan_over={"same_country": True})
        assert "flight_worker" not in calls
        assert calls == [
            "hotel_worker",
            "activity_worker",
            "transport_worker",
        ]
        assert result["phase"] == "done"
        assert result["itinerary_json"]["trip"]["destination"] == "CXB"

    def test_international_runs_flight_and_transport(self, monkeypatch):
        result, calls, _ = _run(monkeypatch)
        assert "flight_worker" in calls
        assert calls[-1] == "transport_worker"
        assert result["phase"] == "done"

    def test_transport_items_survive_into_itinerary(self, monkeypatch):
        result, _, _ = _run(monkeypatch, plan_over={"same_country": True})
        itin = result["itinerary_json"]
        assert itin["transport"], "transport must reach the itinerary"
        assert itin["transport"][0]["cost"] is None
        assert itin["transport"][0]["estimated"] is True

    def test_budget_reject_routes_replan_then_recovers(self, monkeypatch):
        calls: list[str] = []
        plan = _plan(budget_total=200.0)
        monkeypatch.setattr(g, "parse_request", lambda q, emit=None: dict(plan))
        monkeypatch.setattr(g, "save_trip", lambda state: None)
        attempts = {"n": 0}

        def _replan(state, gate_result, emit=None):
            calls.append("replan")
            return {
                "cheaper_flight": "economy only",
                "cheaper_hotel": "hostels",
                "cheaper_activities": "free walks",
                "cheaper_transport": "skip taxis",
                "note": "cheaper picks",
            }

        monkeypatch.setattr(g, "build_replan_instructions", _replan)

        def expensive_then_cheap(state):
            attempts["n"] += 1
            cost = 9999.0 if attempts["n"] == 1 else 100.0
            return [{"description": "DAC → CXB", "cost": cost, "currency": "USD"}]

        worker_fns = {
            "flight_worker": _stub(
                calls, "flight_worker", "flight_items", expensive_then_cheap
            ),
            "hotel_worker": _stub(calls, "hotel_worker", "hotel_items", _hotel),
            "activity_worker": _stub(
                calls, "activity_worker", "activity_items", _activity
            ),
            "transport_worker": _stub(
                calls, "transport_worker", "transport_items", _transport
            ),
        }
        graph = build_graph(worker_fns=worker_fns, emit=lambda t, d: None)
        result = graph.invoke({"user_query": "test trip", "llm_calls": 0})

        assert "replan" in calls, "budget rejection must route through replan"
        assert calls.count("flight_worker") == 2  # rejected + retried
        assert result["phase"] == "done"
        assert result["itinerary_json"]["totals"]["within_budget"] is True
