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
        # real workers preserve the running count — stubs must too
        return {
            items_key: payload,
            "current_agent": name,
            "llm_calls": state.get("llm_calls", 0),
        }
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
        assert NEXT_AFTER["transport_worker"] == "weather_worker"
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

    def test_gate_approved_transport_goes_to_weather(self):
        state = {"gate_decision": "approved", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "weather_worker"

    def test_gate_recheck_transport_reruns_transport(self):
        state = {"gate_decision": "needs_recheck", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "transport_worker"

    def test_gate_reject_transport_goes_to_replan(self):
        state = {"gate_decision": "rejected", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "replan"

    def test_gate_skip_transport_goes_to_weather(self):
        state = {"gate_decision": "skip", "current_worker": "transport_worker"}
        assert route_after_gate(state) == "weather_worker"

    def test_replan_returns_to_rejecting_worker(self):
        state = {"current_worker": "transport_worker"}
        assert route_after_replan(state) == "transport_worker"

    def test_manager_routes_refinement_target_directly(self):
        state = {"refine_target": "activity_worker", "same_country": False}
        assert route_after_manager(state) == "activity_worker"

    def test_refine_flights_on_same_country_does_not_bypass_skip(self):
        # U7 P1: "recheck flights" on a domestic trip must not enter
        # the flight worker (3C.2: same-country trips never fly).
        state = {"refine_target": "flight_worker", "same_country": True}
        assert route_after_manager(state) == "hotel_worker"

    def test_refine_flights_international_still_targets_flight(self):
        state = {"refine_target": "flight_worker", "same_country": False}
        assert route_after_manager(state) == "flight_worker"

    def test_gate_targeted_worker_goes_straight_to_assembler(self):
        state = {
            "gate_decision": "approved",
            "current_worker": "hotel_worker",
            "refine_target": "hotel_worker",
        }
        assert route_after_gate(state) == "assembler"

    def test_gate_targeted_recheck_stays_on_worker(self):
        state = {
            "gate_decision": "needs_recheck",
            "current_worker": "hotel_worker",
            "refine_target": "hotel_worker",
        }
        assert route_after_gate(state) == "hotel_worker"

    def test_gate_untargeted_chain_unchanged_by_refine_flag(self):
        state = {
            "gate_decision": "approved",
            "current_worker": "transport_worker",
            "refine_target": "",          # full pipeline run
        }
        assert route_after_gate(state) == "weather_worker"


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


class TestFollowupRefinement:
    """U5: a follow-up turn patches the plan and re-runs one worker."""

    def _invoke(self, graph, thread, **state_over):
        base = {"user_query": "3 days Dhaka to Cox's Bazar", "llm_calls": 0}
        base.update(state_over)
        return graph.invoke(base, config={"configurable": {"thread_id": thread}})

    def _graph(self, monkeypatch, calls):
        from langgraph.checkpoint.memory import InMemorySaver

        plan = _plan()
        monkeypatch.setattr(g, "parse_request", lambda q, emit=None: dict(plan))
        monkeypatch.setattr(g, "save_trip", lambda state: None)
        monkeypatch.setattr(
            g,
            "plan_refinement",
            lambda state, instr, emit=None: {
                "target": "hotel_worker",
                "instruction": (
                    "hotels in Cox's Bazar for a 3 day trip, "
                    "budget 500 USD — swap to a hostel"
                ),
            },
        )
        worker_fns = {
            "flight_worker": _stub(calls, "flight_worker", "flight_items", _flight),
            "hotel_worker": _stub(calls, "hotel_worker", "hotel_items", _hotel),
            "activity_worker": _stub(
                calls, "activity_worker", "activity_items", _activity
            ),
            "transport_worker": _stub(
                calls, "transport_worker", "transport_items", _transport
            ),
        }
        return build_graph(
            worker_fns=worker_fns,
            emit=lambda t, d: None,
            checkpointer=InMemorySaver(),
        )

    def test_followup_reruns_only_target_worker(self, monkeypatch):
        calls: list[str] = []
        graph = self._graph(monkeypatch, calls)

        self._invoke(graph, "fu_thread_1")            # turn 1: full pipeline
        first = list(calls)
        calls.clear()

        result = self._invoke(
            graph, "fu_thread_1", followup=True,
            user_query="swap the hotel to a hostel",
        )

        assert first == [
            "flight_worker", "hotel_worker", "activity_worker", "transport_worker",
        ]
        assert calls == ["hotel_worker"], "only the patched worker re-runs"
        assert result["phase"] == "done"
        assert result["itinerary_json"]["hotels"], "fresh stay after re-run"

    def test_followup_clears_routing_fields_and_patches_query(self, monkeypatch):
        calls: list[str] = []
        graph = self._graph(monkeypatch, calls)
        self._invoke(graph, "fu_thread_2")

        result = self._invoke(
            graph, "fu_thread_2", followup=True, user_query="swap to a hostel"
        )

        assert result["refine_target"] == ""
        assert result["refine_instruction"] == ""
        assert result["followup"] is False
        # workers searched with the LLM-rewritten instruction
        assert "hostel" in result["user_query"]

    def test_followup_clears_only_target_category(self, monkeypatch):
        calls: list[str] = []
        graph = self._graph(monkeypatch, calls)
        self._invoke(graph, "fu_thread_3")

        result = self._invoke(
            graph, "fu_thread_3", followup=True, user_query="swap hotel"
        )

        chosen = result["chosen_items"]
        # target re-ran and produced fresh picks…
        assert chosen["hotels"]
        # …untouched categories survived from turn 1
        assert chosen["flights"] and chosen["activities"] and chosen["transport"]

    def test_followup_counts_exactly_one_patch_call(self, monkeypatch):
        calls: list[str] = []
        graph = self._graph(monkeypatch, calls)
        self._invoke(graph, "fu_thread_4")
        t2 = self._invoke(
            graph, "fu_thread_4", followup=True, user_query="cheaper"
        )
        # per-turn counter: the refinement patch costs exactly 1 LLM call
        assert t2["llm_calls"] == 1


class TestP1SafetyFixes:
    """U7 P1: catch-all worker failures + refinement staleness."""

    def test_unexpected_worker_exception_degrades_instead_of_dying(
        self, monkeypatch
    ):
        """A non-WorkerError exception must retry→skip, not kill the run."""
        plan = _plan()
        monkeypatch.setattr(g, "parse_request", lambda q, emit=None: dict(plan))
        monkeypatch.setattr(g, "save_trip", lambda state: None)

        boom_calls: list[str] = []

        def boom(state, emit=None):
            boom_calls.append("boom")
            raise RuntimeError("connection exploded key=LEAKED123")

        events: list[tuple[str, str]] = []
        worker_fns = {
            "flight_worker": boom,
            "hotel_worker": _stub([], "hotel_worker", "hotel_items", _hotel),
            "activity_worker": _stub(
                [], "activity_worker", "activity_items", _activity
            ),
            "transport_worker": _stub(
                [], "transport_worker", "transport_items", _transport
            ),
        }
        graph = build_graph(
            worker_fns=worker_fns, emit=lambda t, d: events.append((t, d))
        )
        result = graph.invoke({"user_query": "test trip", "llm_calls": 0})

        # run completed (graceful skip of flights), not an exception
        assert result["phase"] == "done"
        assert len(boom_calls) == g.MAX_RUNS_PER_WORKER  # retried then skipped
        skip_logs = [
            e for e in result["error_log"] if e["action_taken"] == "graceful_skip"
        ]
        assert skip_logs and skip_logs[0]["agent"] == "flight_worker"
        # redacted: raw key never reaches an emitted event
        assert not any("LEAKED123" in d for _, d in events)
        assert any("key=***" in d for _, d in events)

    def test_refinement_days_shrink_prunes_activities_and_remaining(
        self, monkeypatch
    ):
        """Shorter plan: stale day>new_days activities are dropped and
        budget_remaining is recomputed from the CLEARED picks."""
        from backend.graph import _refinement_update

        monkeypatch.setattr(
            g,
            "plan_refinement",
            lambda state, instr, emit=None: {
                "target": "hotel_worker",
                "instruction": "shorter trip",
                "days": 3,
            },
        )
        state = {
            "user_query": "make it 3 days",
            "destination": "CXB",
            "days": 5,
            "budget_total": 500.0,
            "chosen_items": {
                "flights": [{"description": "f", "cost": 100.0}],
                "hotels": [{"name": "h", "cost": 200.0}],
                "activities": [
                    {"activity": "day4", "day": 4, "cost": 10.0},
                    {"activity": "day5", "day": 5, "cost": 10.0},
                ],
                "transport": [],
            },
            "llm_calls": 0,
        }
        update = _refinement_update(state, emit=lambda t, d: None)

        assert update["days"] == 3
        # target category cleared…
        assert update["chosen_items"]["hotels"] == []
        # …stale long-trip activities pruned (root cause of IndexError)…
        assert update["chosen_items"]["activities"] == []
        # …remaining recomputed from what SURVIVED (flights only)
        assert update["budget_remaining"] == 400.0
