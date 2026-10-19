"""Tests for the Budget Worker (step 4.1) — the gatekeeper.

The gate is the project's honesty guarantee: only verified prices are
summed, over-budget additions are rejected with a cheaper suggestion,
and genuinely empty searches ask for a recheck. These tests pin all
three behaviours, plus the unverified-price pass-through that stopped
the old recheck loop from spinning forever.
"""

from backend.workers.budget_worker import (
    CATEGORIES,
    gate,
    missing_costs,
    real_cost,
    running_total,
)


class TestRealCost:
    def test_float_passes_through(self):
        assert real_cost({"cost": 19.99}) == 19.99

    def test_int_becomes_float(self):
        assert real_cost({"cost": 500}) == 500.0
        assert isinstance(real_cost({"cost": 500}), float)

    def test_zero_is_real(self):
        assert real_cost({"cost": 0}) == 0.0

    def test_none_is_not_real(self):
        assert real_cost({"cost": None}) is None

    def test_missing_key_is_not_real(self):
        assert real_cost({}) is None

    def test_negative_is_not_real(self):
        assert real_cost({"cost": -5}) is None

    def test_bool_is_not_real(self):
        assert real_cost({"cost": True}) is None

    def test_numeric_string_is_not_real(self):
        # strings must never sneak into arithmetic as "verified"
        assert real_cost({"cost": "120"}) is None


class TestMissingCosts:
    def test_verified_only_is_empty(self):
        chosen = {"flights": [{"cost": 100}], "hotels": [{"cost": 50}]}
        assert missing_costs(chosen) == []

    def test_unverified_category_reported_once(self):
        chosen = {
            "flights": [{"cost": None}, {"cost": None}],
            "hotels": [{"cost": 40}],
        }
        assert missing_costs(chosen) == ["flights"]

    def test_multiple_categories_in_order(self):
        chosen = {"hotels": [{"cost": None}], "flights": [{"cost": None}]}
        # reported in CATEGORIES order, not dict order
        assert missing_costs(chosen) == ["flights", "hotels"]

    def test_empty_and_none_choices(self):
        assert missing_costs({}) == []
        assert missing_costs(None) == []


class TestRunningTotal:
    def test_empty_is_zero(self):
        assert running_total({}) == 0.0
        assert running_total(None) == 0.0

    def test_sums_verified_across_all_categories(self):
        chosen = {
            "flights": [{"cost": 300}],
            "hotels": [{"cost": 200}],
            "activities": [{"cost": 50}],
            "transport": [{"cost": 25}],
        }
        assert running_total(chosen) == 575.0

    def test_unverified_items_add_nothing(self):
        chosen = {"flights": [{"cost": None}, {"cost": 100}], "hotels": [{"cost": None}]}
        assert running_total(chosen) == 100.0

    def test_int_and_float_mix(self):
        chosen = {"hotels": [{"cost": 10}, {"cost": 20.5}]}
        assert running_total(chosen) == 30.5


class TestGateApprove:
    def test_within_budget_approved(self):
        result = gate(1000, {}, {"category": "flights", "items": [{"cost": 400}]})
        assert result["approved"] is True
        assert result["needs_recheck"] is False
        assert result["running_total"] == 400.0
        assert result["remaining"] == 600.0

    def test_exact_budget_is_approved(self):
        # boundary: projected == budget must pass (<=)
        result = gate(500, {}, {"category": "hotels", "items": [{"cost": 500}]})
        assert result["approved"] is True
        assert result["remaining"] == 0.0

    def test_running_total_includes_already_chosen(self):
        chosen = {"flights": [{"cost": 500}], "hotels": [{"cost": 300}]}
        result = gate(1000, chosen, {"category": "activities", "items": [{"cost": 100}]})
        assert result["approved"] is True
        assert result["running_total"] == 900.0
        assert result["remaining"] == 100.0

    def test_explicit_addition_cost_used_directly(self):
        # addition may carry its own cost (workers sometimes pre-sum)
        result = gate(1000, {}, {"category": "flights", "items": [], "cost": 250})
        assert result["approved"] is True
        assert result["running_total"] == 250.0

    def test_empty_items_with_explicit_cost_is_not_recheck(self):
        result = gate(1000, {}, {"category": "transport", "items": [], "cost": 0})
        assert result["needs_recheck"] is False
        assert result["approved"] is True

    def test_fractional_costs_rounded_to_two(self):
        result = gate(100, {}, {"category": "activities", "items": [{"cost": 33.333}]})
        assert result["running_total"] == 33.33


class TestGateReject:
    def test_over_budget_rejected(self):
        result = gate(1000, {}, {"category": "flights", "items": [{"cost": 1200}]})
        assert result["approved"] is False
        assert result["needs_recheck"] is False
        assert result["running_total"] == 1200.0
        assert result["remaining"] == -200.0

    def test_rejection_reason_shows_the_math(self):
        result = gate(1000, {}, {"category": "flights", "items": [{"cost": 1300}]})
        assert "1,300" in result["reason"]
        assert "over" in result["reason"]

    def test_rejection_carries_cheaper_suggestion(self):
        result = gate(1000, {}, {"category": "flights", "items": [{"cost": 1300}]})
        assert "economy" in result["suggestion"]

    def test_rejection_includes_chosen_spend(self):
        chosen = {"flights": [{"cost": 800}]}
        result = gate(1000, chosen, {"category": "hotels", "items": [{"cost": 400}]})
        assert result["approved"] is False
        # 800 + 400 = 1200 projected
        assert result["running_total"] == 1200.0
        assert result["remaining"] == -200.0

    def test_hotel_hint_used_for_hotels(self):
        result = gate(10, {}, {"category": "hotels", "items": [{"cost": 99}]})
        assert "guesthouses" in result["suggestion"]


class TestGateRecheck:
    def test_empty_search_triggers_recheck(self):
        result = gate(1000, {}, {"category": "flights", "items": []})
        assert result["needs_recheck"] is True
        assert result["approved"] is False

    def test_empty_search_reason_mentions_unconfirmed(self):
        result = gate(1000, {}, {"category": "hotels", "items": []})
        assert "price could not be confirmed" in result["reason"]

    def test_recheck_suggestion_lists_category(self):
        result = gate(1000, {}, {"category": "activities", "items": []})
        assert "activities" in result["suggestion"]


class TestGateUnverifiedPassthrough:
    def test_all_unverified_items_approved_not_looped(self):
        # AviationStack never returns fares — must NOT spin needs_recheck
        result = gate(
            1000,
            {},
            {"category": "flights", "items": [{"cost": None}, {"cost": None}]},
        )
        assert result["approved"] is True
        assert result["needs_recheck"] is False
        assert result["running_total"] == 0.0
        assert result["unverified_count"] == 2

    def test_unverified_never_invented_in_total(self):
        chosen = {"flights": [{"cost": None}]}
        result = gate(1000, chosen, {"category": "hotels", "items": [{"cost": 300}]})
        # the unverified flight contributes 0 — not a guess
        assert result["running_total"] == 300.0
        assert result["unverified_count"] == 1

    def test_mixed_verified_and_unverified_addition(self):
        result = gate(
            1000,
            {},
            {
                "category": "activities",
                "items": [{"cost": 100}, {"cost": None}],
            },
        )
        assert result["approved"] is True
        assert result["running_total"] == 100.0
        assert result["unverified_count"] == 1

    def test_unverified_count_combines_chosen_and_addition(self):
        chosen = {"transport": [{"cost": None}]}
        result = gate(
            1000,
            chosen,
            {"category": "flights", "items": [{"cost": 200}, {"cost": None}]},
        )
        assert result["unverified_count"] == 2

    def test_mixed_approve_reason_flags_unverified(self):
        # verified prices present + some unverified → "price unverified" flag
        result = gate(
            1000,
            {},
            {"category": "flights", "items": [{"cost": 300}, {"cost": None}]},
        )
        assert result["approved"] is True
        assert "price unverified" in result["reason"]

    def test_all_unverified_reason_mentions_unverified(self):
        result = gate(
            1000,
            {},
            {"category": "flights", "items": [{"cost": None}]},
        )
        assert result["approved"] is True
        assert "unverified prices" in result["reason"]


class TestGateCategoryFallback:
    def test_unknown_category_falls_back_to_activities(self):
        # unknown category must still get a sensible hint, not crash
        result = gate(10, {}, {"category": "spaceships", "items": [{"cost": 99}]})
        assert result["approved"] is False
        assert "walking tours" in result["suggestion"]

    def test_categories_tuple_is_stable(self):
        assert CATEGORIES == ("flights", "hotels", "activities", "transport")


class TestEstimatedCosts:
    """``estimated: True`` items (ground-transport estimates) are
    assumptions — the gate must never count them as verified spend."""

    def test_real_cost_rejects_estimated(self):
        assert real_cost({"mode": "taxi", "cost": 45.0, "estimated": True}) is None
        assert real_cost({"mode": "taxi", "cost": 45.0}) == 45.0

    def test_running_total_skips_estimated(self):
        total = running_total(
            {
                "transport": [
                    {"cost": 45.0, "estimated": True},
                    {"cost": 12.0},
                ]
            }
        )
        assert total == 12.0

    def test_gate_approves_estimated_as_unverified(self):
        item = {"mode": "taxi", "cost": 45.0, "estimated": True}
        result = gate(1000, {}, {"category": "transport", "items": [item]})
        assert result["approved"] is True
        assert result["needs_recheck"] is False
        assert result["running_total"] == 0.0       # estimate adds nothing
        assert result["unverified_count"] == 1

    def test_estimated_never_triggers_recheck(self):
        item = {"cost": 999.0, "estimated": True}
        result = gate(1000, {}, {"category": "transport", "items": [item]})
        assert result["needs_recheck"] is False
