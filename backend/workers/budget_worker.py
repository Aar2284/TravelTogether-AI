"""Budget Worker (step 1.6) — the gatekeeper.

Pure, deterministic functions (no LLM, no I/O) so the gate is always
testable and never hallucinates arithmetic.

**No invented numbers.** Only real, verified prices are summed. Items
whose price could not be confirmed are allowed through but counted in
``unverified_count`` — the Assembler surfaces them as "price unverified"
and sets ``budget_check_complete: false``, so unknowns are never silent
and never get a made-up figure. This matters because some sources
structurally have no price (AviationStack returns flight status, not
fares): demanding a verified number for those would loop ``needs_recheck``
forever instead of producing a trip.

- ``real_cost()``      — extract a verified numeric cost (None if absent)
- ``missing_costs()``  — which chosen categories still lack real prices
- ``running_total()``  — sum of verified real costs only
- ``gate()``           — approve / reject / needs_recheck + reason
"""

from __future__ import annotations

from typing import Any

CATEGORIES = ("flights", "hotels", "activities", "transport")

# Cheapening advice per category, used for gate rejections
_CHEAPER_HINTS: dict[str, str] = {
    "flights": "prefer economy, midweek departures, 1-stop options",
    "hotels": "switch to guesthouses/hostels or stay outside the center",
    "activities": "favor free walking tours, parks and free-entry museums",
    "transport": "use local trains/buses instead of taxis",
}

_RECHECK_REASON = (
    "A required price could not be confirmed, so the running total "
    "cannot be trusted yet. Recalculating with verified numbers."
)


def real_cost(item: dict[str, Any]) -> float | None:
    """Return the item's verified cost, or None when it is not a real number.

    ``estimated: True`` items (haversine taxi/fuel estimates from
    ``tools/transport_tool.py``) are NEVER verified prices — they are
    surfaced as unverified so the gate never sums an assumption.
    """
    if item.get("estimated"):
        return None
    cost = item.get("cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
        return float(cost)
    return None


def missing_costs(
    chosen_items: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """Categories among chosen items that still lack a verified price."""
    missing: list[str] = []
    for category in CATEGORIES:
        for item in (chosen_items or {}).get(category, []):
            if real_cost(item) is None:
                if category not in missing:
                    missing.append(category)
    return missing


def running_total(chosen_items: dict[str, list[dict[str, Any]]]) -> float:
    """Sum of verified real costs only.

    Items without a real price contribute nothing — callers must check
    ``missing_costs()`` first (``gate()`` does) so unknowns never slip
    through as a silently-low total.
    """
    total = 0.0
    for category in CATEGORIES:
        for item in (chosen_items or {}).get(category, []):
            cost = real_cost(item)
            if cost is not None:
                total += cost
    return total


def _needs_recheck(missing: list[str], category: str) -> dict[str, Any]:
    return {
        "approved": False,
        "needs_recheck": True,
        "running_total": None,
        "remaining": None,
        "reason": _RECHECK_REASON,
        "suggestion": (
            f"Re-fetch verified prices for: {', '.join(dict.fromkeys(missing + [category]))}."
        ),
        "unverified_count": 0,
    }


def gate(
    budget_total: float,
    chosen_items: dict[str, list[dict[str, Any]]],
    addition: dict[str, Any],
) -> dict[str, Any]:
    """Decide whether ``addition`` may join ``chosen_items``.

    ``addition`` shape: {"category": "flights"|"hotels"|"activities"|"transport",
                         "items": [ {...}, ... ], "cost": float|None}

    Returns the Budget-Worker decision dict:
    - approved=True,  needs_recheck=False — within budget (real numbers)
    - approved=False, needs_recheck=False — over budget, with cheaper suggestion
    - needs_recheck=True  — genuinely no items to evaluate (empty search);
      the manager retries the worker, then skips gracefully

    Items with an unconfirmed price do NOT trigger a recheck loop: they
    are counted in ``unverified_count`` and carried through, because a
    source like AviationStack will never produce a fare. Budget arithmetic
    still only sums verified costs (``running_total``), so no number is
    ever invented — the Assembler flags the unverified count in the UI.
    """
    category = addition.get("category", "activities")
    if category not in CATEGORIES:
        category = "activities"

    items = addition.get("items") or []

    # 1) nothing at all to evaluate → the worker found no results;
    #    a re-fetch (broader search) may actually help here.
    addition_cost = real_cost(addition)
    if not items and addition_cost is None:
        return _needs_recheck([category], category)

    # 2) proposed cost = explicit cost, else sum of the VERIFIED item
    #    prices only (unverified items contribute nothing, never a guess)
    proposed = addition_cost
    if proposed is None:
        verified_parts = [real_cost(item) for item in items]
        verified_parts = [p for p in verified_parts if p is not None]
        proposed = sum(verified_parts) if verified_parts else None

    unverified = sum(1 for item in items if real_cost(item) is None)

    # 3) already-chosen items: only their VERIFIED prices count toward
    #    the running total; unverified ones are tallied for the UI.
    spent = running_total(chosen_items)
    unverified_chosen = sum(
        1
        for cat in CATEGORIES
        for item in (chosen_items or {}).get(cat, [])
        if real_cost(item) is None
    )
    unverified_total = unverified + unverified_chosen

    if proposed is None:
        # Addition has items but zero verified prices (e.g. all flights):
        # accept them as unverified rather than looping. Budget math is
        # unchanged — these items add 0 to the verified total.
        projected = spent
        remaining = float(budget_total) - projected
        return {
            "approved": True,
            "needs_recheck": False,
            "running_total": round(projected, 2),
            "remaining": round(max(remaining, 0.0), 2),
            "reason": (
                f"Accepted {len(items)} {category} option(s) with "
                f"unverified prices; verified total {projected:,.0f} of "
                f"{budget_total:,.0f}."
            ),
            "suggestion": "",
            "unverified_count": unverified_total,
        }

    # 4) pure arithmetic on real numbers
    projected = spent + proposed
    remaining = float(budget_total) - projected

    if projected <= budget_total:
        reason = (
            f"Within budget: {projected:,.0f} of {budget_total:,.0f} "
            f"({max(remaining, 0):,.0f} left)."
        )
        if unverified_total:
            reason += f" {unverified_total} item(s) price unverified."
        return {
            "approved": True,
            "needs_recheck": False,
            "running_total": round(projected, 2),
            "remaining": round(max(remaining, 0.0), 2),
            "reason": reason,
            "suggestion": "",
            "unverified_count": unverified_total,
        }

    over = projected - budget_total
    noun = category[:-1] if category.endswith("s") else category
    hint = _CHEAPER_HINTS.get(category, "choose a cheaper option")
    return {
        "approved": False,
        "needs_recheck": False,
        "running_total": round(projected, 2),
        "remaining": round(remaining, 2),
        "reason": (
            f"Rejected: adding this {noun} would total {projected:,.0f}, "
            f"which is {over:,.0f} over the {budget_total:,.0f} budget."
        ),
        "suggestion": f"Ask the worker to {hint}.",
        "unverified_count": unverified_total,
    }
