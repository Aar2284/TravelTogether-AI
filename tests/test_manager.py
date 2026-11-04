"""Tests for the Planner Manager (step 4.2).

Three areas from the implementation plan:
- **parsing** — ``parse_request`` two-phase flow, normalisation, failure
  defaults (LLM + destination brief monkeypatched; no network);
- **delegation order** — ``run_manager`` runs Flight → Hotel → Activity
  sequentially and gates each result;
- **re-plan path** — needs_recheck retries the same worker, budget
  rejection asks for cheaper options (max 2) and skips gracefully.
"""

from types import SimpleNamespace

import pytest

import backend.manager as manager
from backend.manager import (
    _items_total_cost,
    _llm_parse,
    _merge_plan,
    _normalise_items,
    _safe_float,
    _safe_int,
    _safe_string_list,
    build_replan_instructions,
    delegate_and_gate,
    parse_request,
    run_manager,
)


@pytest.fixture(autouse=True)
def _stub_visa(monkeypatch):
    """U4: parse_request must never hit the network in tests."""
    monkeypatch.setattr(
        manager,
        "visa_check",
        lambda origin, destination, emit=None: {
            "found": False,
            "origin_country": "",
            "destination_country": "",
            "summary": "",
            "sources": [],
        },
    )


# ---------------------------------------------------------------- helpers

class FakeLLM:
    """Callable stand-in for invoke_llm returning canned responses."""

    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self.contents) - 1)
        content = self.contents[idx]
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(content=content)


def collector():
    events = []

    def emit(event_type, detail):
        events.append((event_type, str(detail)))

    return events, emit


def base_plan(**overrides):
    plan = {
        "origin": "Dhaka",
        "destination": "Goa",
        "days": 5,
        "budget_total": 1000.0,
        "currency": "USD",
        "interests": ["beach"],
        "transport_modes": ["flight"],
        "destination_brief": "",
        "rationale": "",
        "llm_calls": 1,
    }
    plan.update(overrides)
    return plan


def stub_worker(items_key, items, calls=None, name=""):
    def worker(state, emit=None):
        if calls is not None:
            calls.append(name or items_key)
        return {items_key: items, "agent_log": []}

    return worker


# =====================================================================
# Parsing
# =====================================================================

class TestParseRequest:
    def test_phase_one_only_when_no_brief(self, monkeypatch):
        llm = FakeLLM(['{"origin": "Dhaka", "destination": "Goa", "days": 5, '
                       '"budget_total": 1000, "currency": "USD", '
                       '"interests": ["beach"]}'])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        events, emit = collector()
        plan = parse_request("5 days in Goa", emit=emit)

        assert plan["origin"] == "Dhaka"
        assert plan["destination"] == "Goa"
        assert plan["days"] == 5
        assert plan["budget_total"] == 1000.0
        assert plan["llm_calls"] == 1
        assert len(llm.calls) == 1  # no grounded re-parse
        assert events[0][0] == "agent_start"
        assert any("Parsed trip" in d for t, d in events if t == "agent_thought")
        assert not any("Re-parsing" in d for t, d in events)

    def test_phase_two_when_brief_available(self, monkeypatch):
        llm = FakeLLM([
            '{"origin": "Dhaka", "destination": "Goa", "days": 5, '
            '"budget_total": 1000}',
            '{"interests": ["beach", "nightlife"], "rationale": "refined"}',
        ])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "Goa: beaches, Portuguese heritage.")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        events, emit = collector()
        plan = parse_request("5 days in Goa", emit=emit)

        assert len(llm.calls) == 2
        assert plan["llm_calls"] == 2
        assert plan["interests"] == ["beach", "nightlife"]  # merged
        assert plan["rationale"] == "refined"
        assert plan["destination_brief"] == "Goa: beaches, Portuguese heritage."
        assert any("Re-parsing" in d for t, d in events)

    def test_grounded_content_includes_brief(self, monkeypatch):
        llm = FakeLLM(['{"destination": "Goa"}', '{"days": 7}'])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "BRIEF-FACTS")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        parse_request("go", emit=lambda *a: None)

        second_human = llm.calls[1][1].content  # phase-2 human message
        assert "BRIEF-FACTS" in second_human

    def test_visa_info_attached_with_final_route(self, monkeypatch):
        llm = FakeLLM(['{"origin": "Dhaka", "destination": "Goa"}'])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")
        seen = {}

        def _visa(origin, destination, emit=None):
            seen["o"], seen["d"] = origin, destination
            return {"found": False, "origin_country": "",
                    "destination_country": "", "summary": "", "sources": []}

        monkeypatch.setattr(manager, "visa_check", _visa)

        plan = parse_request("go", emit=lambda *a: None)

        assert plan["visa_info"]["found"] is False
        assert seen["o"] == "Dhaka"
        assert seen["d"] == "Goa"


class TestPlanRefinement:
    """U5: LLM patch for follow-up turns — target + instruction."""

    def _state(self):
        return {
            "origin": "DAC",
            "destination": "CXB",
            "days": 3,
            "budget_total": 500.0,
            "currency": "USD",
            "interests": ["food"],
        }

    def test_parses_valid_patch(self, monkeypatch):
        llm = FakeLLM([
            '{"target": "hotel_worker", '
            '"instruction": "hotels in Cox\'s Bazar, budget hostels, '
            '3 days, 500 USD", "days": null, "budget_total": null}'
        ])
        monkeypatch.setattr(manager, "invoke_llm", llm)

        patch = manager.plan_refinement(self._state(), "swap the hotel")

        assert patch["target"] == "hotel_worker"
        assert "hostel" in patch["instruction"]
        assert "days" not in patch and "budget_total" not in patch

    def test_days_and_budget_changes_captured(self, monkeypatch):
        llm = FakeLLM([
            '{"target": "all", "instruction": "5 day trip, more budget", '
            '"days": 5, "budget_total": 900}'
        ])
        monkeypatch.setattr(manager, "invoke_llm", llm)

        patch = manager.plan_refinement(self._state(), "5 days instead")

        assert patch["days"] == 5
        assert patch["budget_total"] == 900.0

    def test_invalid_target_degrades_to_all(self, monkeypatch):
        llm = FakeLLM(['{"target": "kitchen_sink", "instruction": "x"}'])
        monkeypatch.setattr(manager, "invoke_llm", llm)

        patch = manager.plan_refinement(self._state(), "do everything")

        assert patch["target"] == "all"

    def test_llm_failure_returns_empty(self, monkeypatch):
        monkeypatch.setattr(
            manager, "invoke_llm",
            lambda messages: (_ for _ in ()).throw(RuntimeError("429")),
        )
        assert manager.plan_refinement(self._state(), "cheaper") == {}

    def test_garbage_json_returns_empty(self, monkeypatch):
        llm = FakeLLM(["not json at all"])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        assert manager.plan_refinement(self._state(), "cheaper") == {}

    def test_phase_two_omitted_keys_do_not_clobber_phase_one(self, monkeypatch):
        # phase-2 often returns only refinements (interests/rationale);
        # its normalisation defaults must NOT overwrite phase-1 days/budget
        llm = FakeLLM([
            '{"origin": "Dhaka", "destination": "Goa", "days": 5, '
            '"budget_total": 1000, "currency": "USD"}',
            '{"interests": ["beach", "food"], "rationale": "refined"}',
        ])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "brief")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        plan = parse_request("5 days in Goa", emit=lambda *a: None)

        assert plan["days"] == 5            # not reset to default 3
        assert plan["budget_total"] == 1000.0
        assert plan["origin"] == "Dhaka"
        assert plan["interests"] == ["beach", "food"]  # refined values applied

    def test_history_appended_to_query(self, monkeypatch):
        llm = FakeLLM(['{"destination": "Goa"}'])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "")
        monkeypatch.setattr(manager, "profile_lines",
                            lambda: "Past trip: Goa, 2025")

        parse_request("go again", emit=lambda *a: None)

        human = llm.calls[0][1].content
        assert "go again" in human
        assert "Past trip: Goa" in human

    def test_llm_failure_returns_defaults(self, monkeypatch):
        llm = FakeLLM([RuntimeError("no key")])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        events, emit = collector()
        plan = parse_request("anything", emit=emit)

        assert plan["origin"] == ""
        assert plan["days"] == 3
        assert plan["budget_total"] == 0.0
        assert plan["currency"] == "USD"
        assert plan["transport_modes"] == ["flight"]
        assert plan["llm_calls"] == 1
        assert any(t == "agent_error" and "Could not parse" in d
                   for t, d in events)

    def test_non_json_response_gives_defaults(self, monkeypatch):
        llm = FakeLLM(["definitely not json"])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        plan = parse_request("x", emit=lambda *a: None)

        assert plan["destination"] == ""
        assert plan["days"] == 3

    def test_list_content_is_joined(self, monkeypatch):
        # some providers return content as a list of parts
        llm = FakeLLM([[{"text": '{"origin": "DXB", "days": 4}'}]])
        monkeypatch.setattr(manager, "invoke_llm", llm)
        monkeypatch.setattr(manager, "destination_brief",
                            lambda *a, **k: "")
        monkeypatch.setattr(manager, "profile_lines", lambda: "")

        plan = parse_request("x", emit=lambda *a: None)

        assert plan["origin"] == "DXB"
        assert plan["days"] == 4


class TestNormalisePlan:
    def test_defaults_applied(self):
        plan = manager._normalize_plan({})
        assert plan["origin"] == ""
        assert plan["days"] == 3
        assert plan["budget_total"] == 0.0
        assert plan["currency"] == "USD"
        assert plan["interests"] == []
        assert plan["transport_modes"] == ["flight"]
        assert plan["llm_calls"] == 1

    def test_values_kept(self):
        plan = manager._normalize_plan(
            {"origin": "DAC", "days": 9, "budget_total": 500,
             "currency": "BDT", "interests": ["food"],
             "transport_modes": ["train"]}
        )
        assert plan["origin"] == "DAC"
        assert plan["days"] == 9
        assert plan["budget_total"] == 500.0
        assert plan["currency"] == "BDT"
        assert plan["interests"] == ["food"]
        assert plan["transport_modes"] == ["train"]


class TestMergePlan:
    def test_overlays_non_empty_values(self):
        base = {"days": 5, "interests": ["beach"], "origin": "DAC"}
        merged = manager._merge_plan(base, {"days": 7, "origin": "DXB"})
        assert merged["days"] == 7
        assert merged["origin"] == "DXB"

    def test_skips_empty_strings_and_lists(self):
        base = {"origin": "DAC", "interests": ["beach"]}
        merged = manager._merge_plan(base, {"origin": "", "interests": []})
        assert merged["origin"] == "DAC"
        assert merged["interests"] == ["beach"]

    def test_skips_zero_and_negative_numbers(self):
        base = {"budget_total": 1000.0, "days": 5}
        merged = manager._merge_plan(base, {"budget_total": 0, "days": -2})
        assert merged["budget_total"] == 1000.0
        assert merged["days"] == 5

    def test_never_merges_llm_calls_or_brief(self):
        base = {"llm_calls": 1, "destination_brief": "keep me"}
        merged = manager._merge_plan(
            base, {"llm_calls": 9, "destination_brief": "clobber"}
        )
        assert merged["llm_calls"] == 1
        assert merged["destination_brief"] == "keep me"


class TestLlmParse:
    def test_exception_returns_empty_and_emits(self):
        events, emit = collector()
        monkey_llm = FakeLLM([RuntimeError("boom")])

        # _llm_parse reads invoke_llm from its module globals
        original = manager.invoke_llm
        manager.invoke_llm = monkey_llm
        try:
            result = _llm_parse("query", emit)
        finally:
            manager.invoke_llm = original

        assert result == {}
        assert any(t == "agent_error" and "Could not parse" in d
                   for t, d in events)

    def test_non_dict_json_returns_empty(self):
        original = manager.invoke_llm
        manager.invoke_llm = FakeLLM(['["not", "a", "dict"]'])
        try:
            assert _llm_parse("q", lambda *a: None) == {}
        finally:
            manager.invoke_llm = original


# =====================================================================
# Helpers
# =====================================================================

class TestCoercions:
    def test_safe_int(self):
        assert _safe_int("7") == 7
        assert _safe_int(0) == 1          # floor at 1
        assert _safe_int(-3) == 1
        assert _safe_int(None, default=3) == 3
        assert _safe_int("abc", default=3) == 3

    def test_safe_float(self):
        assert _safe_float("12.5") == 12.5
        assert _safe_float(None, default=0.0) == 0.0
        assert _safe_float("x", default=2.5) == 2.5

    def test_safe_string_list(self):
        assert _safe_string_list(["a", "", None]) == ["a"]
        assert _safe_string_list("solo") == ["solo"]
        assert _safe_string_list(None) == []
        assert _safe_string_list(None, default=["flight"]) == ["flight"]


class TestNormaliseItems:
    def test_none_is_empty(self):
        assert _normalise_items(None, "flights") == []

    def test_flat_list_kept(self):
        items = [{"cost": 1}, {"cost": 2}]
        assert _normalise_items(items, "flights") == items

    def test_activity_days_dict_flattened(self):
        raw = {
            "days": [
                {"day": 1, "activities": [{"activity": "Beach", "cost": 10}]},
                {"day": 2, "activities": [{"activity": "Market", "cost": 5}]},
            ]
        }
        items = _normalise_items(raw, "activities")
        assert len(items) == 2
        assert items[0]["day"] == 1
        assert items[1]["day"] == 2
        assert items[0]["activity"] == "Beach"

    def test_single_dict_wrapped(self):
        assert _normalise_items({"cost": 9}, "hotels") == [{"cost": 9}]

    def test_garbage_is_empty(self):
        assert _normalise_items("nope", "flights") == []


class TestItemsTotalCost:
    def test_sums_real_costs(self):
        assert _items_total_cost([{"cost": 10}, {"cost": 20.5}]) == 30.5

    def test_any_missing_price_returns_none(self):
        # one unverified item → gate gets None → it decides, no guessing
        assert _items_total_cost([{"cost": 10}, {"cost": None}]) is None

    def test_empty_is_zero(self):
        assert _items_total_cost([]) == 0.0

    def test_bool_cost_treated_as_missing(self):
        assert _items_total_cost([{"cost": True}]) is None


# =====================================================================
# delegate_and_gate
# =====================================================================

class TestDelegateAndGate:
    def test_approved_result_returned(self):
        events, emit = collector()
        state = {"budget_total": 1000, "chosen_items": {}}
        worker = stub_worker("flight_items", [{"cost": 300}])

        result = delegate_and_gate(worker, "flight_worker", state,
                                   "flights", "flight_items", emit=emit)

        assert result["gate_result"]["approved"] is True
        assert result["items"] == [{"cost": 300}]
        assert result["worker_update"]["flight_items"] == [{"cost": 300}]
        assert any(t == "budget_update" and "approved" in d
                   for t, d in events)

    def test_over_budget_emits_rejection(self):
        events, emit = collector()
        state = {"budget_total": 100, "chosen_items": {}}
        worker = stub_worker("hotel_items", [{"cost": 500}])

        result = delegate_and_gate(worker, "hotel_worker", state,
                                   "hotels", "hotel_items", emit=emit)

        assert result["gate_result"]["approved"] is False
        assert any(t == "agent_error" and "rejected" in d
                   for t, d in events)

    def test_no_items_is_recheck(self):
        events, emit = collector()
        state = {"budget_total": 1000, "chosen_items": {}}
        worker = stub_worker("flight_items", [])

        result = delegate_and_gate(worker, "flight_worker", state,
                                   "flights", "flight_items", emit=emit)

        assert result["gate_result"]["needs_recheck"] is True
        assert result["items"] == []
        assert "No flights results" in result["gate_result"]["reason"]
        assert any(t == "agent_retry" for t, d in events)

    def test_state_not_mutated(self):
        state = {"budget_total": 1000, "chosen_items": {"flights": []}}
        before = dict(state["chosen_items"])
        worker = stub_worker("flight_items", [{"cost": 300}])

        delegate_and_gate(worker, "flight_worker", state,
                          "flights", "flight_items", emit=lambda *a: None)

        assert state["chosen_items"] == before

    def test_activity_days_shape_normalised_before_gate(self):
        events, emit = collector()
        state = {"budget_total": 1000, "chosen_items": {}}
        raw = {"days": [
            {"day": 1, "activities": [{"activity": "Beach", "cost": 20}]},
            {"day": 2, "activities": [{"activity": "Tour", "cost": 30}]},
        ]}
        worker = stub_worker("activity_items", raw)

        result = delegate_and_gate(worker, "activity_worker", state,
                                   "activities", "activity_items", emit=emit)

        assert len(result["items"]) == 2
        assert result["items"][0]["day"] == 1
        assert result["gate_result"]["approved"] is True
        assert result["gate_result"]["running_total"] == 50.0


# =====================================================================
# Delegation order (run_manager with stub workers + stub parse)
# =====================================================================

def stub_parse(monkeypatch, **overrides):
    monkeypatch.setattr(manager, "parse_request",
                        lambda q, emit=None: base_plan(**overrides))


class TestDelegationOrder:
    def test_flight_then_hotel_then_activity(self, monkeypatch):
        stub_parse(monkeypatch)
        order = []
        workers = {
            "flight_worker": stub_worker("flight_items", [{"cost": 100}],
                                         order, "flight"),
            "hotel_worker": stub_worker("hotel_items", [{"cost": 100}],
                                        order, "hotel"),
            "activity_worker": stub_worker(
                "activity_items",
                {"days": [{"day": 1, "activities": [{"cost": 10}]}]},
                order, "activity"),
        }
        events, emit = collector()

        state = run_manager("trip", worker_fns=workers, emit=emit)

        assert order == ["flight", "hotel", "activity"]
        assert state["phase"] == "assembling"
        assert state["budget_approved"] is True
        assert state["chosen_items"]["flights"] == [{"cost": 100}]
        assert state["chosen_items"]["hotels"] == [{"cost": 100}]
        assert len(state["chosen_items"]["activities"]) == 1
        assert any("assembling your itinerary" in d for t, d in events)

    def test_chosen_items_seeded_empty_categories(self, monkeypatch):
        stub_parse(monkeypatch)
        workers = {
            "flight_worker": stub_worker("flight_items", [{"cost": 100}]),
            "hotel_worker": stub_worker("hotel_items", []),
            "activity_worker": stub_worker("activity_items", []),
        }
        state = run_manager("trip", worker_fns=workers,
                            emit=lambda *a: None)

        assert "transport" in state["chosen_items"]
        assert state["chosen_items"]["transport"] == []
        assert state["current_agent"] == "manager"


class TestRecheckPath:
    def test_empty_worker_retried_three_times(self, monkeypatch):
        stub_parse(monkeypatch)
        calls = []
        workers = {
            "flight_worker": stub_worker("flight_items", [], calls, "flight"),
            "hotel_worker": stub_worker("hotel_items", [{"cost": 100}]),
            "activity_worker": stub_worker("activity_items", []),
        }
        events, emit = collector()

        state = run_manager("trip", worker_fns=workers, emit=emit)

        # 1 initial + 2 rechecks = 3 attempts (MAX_REPLAN + 1)
        assert calls == ["flight", "flight", "flight"]
        assert state["chosen_items"]["flights"] == []
        assert any(t == "status" and "Recalculating flights" in d
                   for t, d in events)
        # hotel + activity succeeded → still assembles
        assert state["phase"] == "assembling"

    def test_all_workers_empty_fails_gracefully(self, monkeypatch):
        stub_parse(monkeypatch)
        workers = {
            "flight_worker": stub_worker("flight_items", []),
            "hotel_worker": stub_worker("hotel_items", []),
            "activity_worker": stub_worker("activity_items", []),
        }
        events, emit = collector()

        state = run_manager("trip", worker_fns=workers, emit=emit)

        assert state["phase"] == "failed"
        assert state["budget_approved"] is False
        assert any("couldn't build an itinerary" in d for t, d in events)


class TestReplanPath:
    def test_rejection_asks_for_cheaper_and_retries(self, monkeypatch):
        stub_parse(monkeypatch)
        replan_calls = []

        def fake_replan(state, gate_result, emit=None):
            replan_calls.append(gate_result.get("reason", ""))
            return {
                "cheaper_flight": "economy, 1-stop",
                "cheaper_hotel": "",
                "cheaper_activities": "",
                "max_nights_hint": None,
                "note": "Trimming the flight budget.",
            }

        monkeypatch.setattr(manager, "build_replan_instructions", fake_replan)

        attempts = {"n": 0}

        def flaky_flight(state, emit=None):
            attempts["n"] += 1
            cost = 2000 if attempts["n"] == 1 else 300
            return {"flight_items": [{"cost": cost}], "agent_log": []}

        workers = {
            "flight_worker": flaky_flight,
            "hotel_worker": stub_worker("hotel_items", [{"cost": 100}]),
            "activity_worker": stub_worker("activity_items", []),
        }
        events, emit = collector()

        state = run_manager("trip", worker_fns=workers, emit=emit)

        assert attempts["n"] == 2          # rejected once, then approved
        assert len(replan_calls) == 1
        assert "[Budget constraint: economy, 1-stop]" in state["user_query"]
        assert state["chosen_items"]["flights"] == [{"cost": 300}]
        assert state["replan_count"] == 1
        assert state["phase"] == "assembling"
        assert any(t == "status" and "Trimming" in d for t, d in events)

    def test_replan_exhausted_skips_gracefully(self, monkeypatch):
        stub_parse(monkeypatch)
        replan_calls = []

        def fake_replan(state, gate_result, emit=None):
            replan_calls.append(1)
            return {"cheaper_flight": "cheapest only",
                    "cheaper_hotel": "", "cheaper_activities": "",
                    "max_nights_hint": None, "note": "n"}

        monkeypatch.setattr(manager, "build_replan_instructions", fake_replan)

        flight_calls = {"n": 0}

        def always_over(state, emit=None):
            flight_calls["n"] += 1
            return {"flight_items": [{"cost": 9999}], "agent_log": []}

        workers = {
            "flight_worker": always_over,
            "hotel_worker": stub_worker("hotel_items", [{"cost": 100}]),
            "activity_worker": stub_worker("activity_items", []),
        }
        events, emit = collector()

        state = run_manager("trip", worker_fns=workers, emit=emit)

        # 1 initial + 2 replans = 3 attempts, 2 replan LLM calls
        assert flight_calls["n"] == 3
        assert len(replan_calls) == 2
        assert state["chosen_items"]["flights"] == []
        assert state["replan_count"] == 2
        # graceful skip recorded, trip still assembles (hotel approved)
        assert state["error_log"][0]["action_taken"] == "graceful_skip"
        assert state["phase"] == "assembling"
        assert any("Could not fit flights within budget" in d
                   for t, d in events)

    def test_replan_failure_still_defaults_note(self, monkeypatch):
        monkeypatch.setattr(manager, "invoke_llm",
                            FakeLLM([RuntimeError("llm down")]))
        events, emit = collector()

        result = build_replan_instructions(
            {"budget_total": 100, "currency": "USD", "destination": "Goa",
             "days": 5},
            {"reason": "over", "suggestion": "cheaper"},
            emit=emit,
        )

        assert result["cheaper_flight"] == ""
        assert result["note"] == "Adjusting plan to fit your budget."
        assert any(t == "agent_error" and "Replan LLM call failed" in d
                   for t, d in events)

    def test_replan_success_maps_fields(self, monkeypatch):
        monkeypatch.setattr(
            manager, "invoke_llm",
            FakeLLM(['{"cheaper_flight": "economy", "cheaper_hotel": '
                     '"hostel", "max_nights_hint": 4, "note": "trimmed"}']),
        )
        events, emit = collector()

        result = build_replan_instructions(
            {"budget_total": 500, "currency": "USD", "destination": "Goa",
             "days": 6},
            {"reason": "over", "suggestion": "hint"},
            emit=emit,
        )

        assert result["cheaper_flight"] == "economy"
        assert result["cheaper_hotel"] == "hostel"
        assert result["max_nights_hint"] == 4
        assert result["note"] == "trimmed"
        assert events[0][0] == "agent_start"
        assert any(t == "agent_thought" and "trimmed" in d
                   for t, d in events)
