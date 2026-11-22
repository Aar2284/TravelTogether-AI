"""LangGraph StateGraph (step 1.11).

Wires the manager-worker architecture from steps 1.6–1.10 into a
conditional graph, matching the topology in IMPLEMENTATION.md:

    START → manager → flight_worker → budget_gate ─┬─ approved → hotel_worker → budget_gate ─┬─ approved → activity_worker → budget_gate ─┬─ approved → assembler → END
                                                   ├─ needs_recheck → (same worker)         ├─ …                                    ├─ …
                                                   ├─ rejected → replan → (same worker)     │                                        │
                                                   └─ skip → next node                     └─ skip → next                           └─ skip → assembler

Routing rules (mirrors ``run_manager``'s replan loop):
- **approved** — accept items, move to the next stage.
- **needs_recheck** — a price is missing/placeholder: re-run the SAME
  worker (no LLM replan), up to ``MAX_REPLAN + 1`` total runs.
- **rejected** — over budget: go through the ``replan`` node (LLM
  cheaper-alternative instructions), then re-run the SAME worker,
  max 2 re-plans.
- **skip** — attempts exhausted: gracefully drop that category and
  continue (partial trips still assemble; a trip with nothing left
  fails gracefully in the assembler).

The graph is a pure factory — pass ``worker_fns`` / ``emit`` in tests
or to plug in the WebSocket event bridge (step 2.2).
"""

from __future__ import annotations

import time
import traceback
import uuid
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from backend.manager import (
    MAX_REPLAN,
    build_replan_instructions,
    delegate_and_gate,
    parse_request,
    plan_refinement,
)
from backend.profile import save_trip
from backend.state import TripState
from backend.workers.assembler import assemble_itinerary
from backend.workers.base import (
    EventEmit,
    WorkerError,
    default_emit,
    log_event,
)
from backend.workers.budget_worker import running_total
from tools.common import redact, truncate

# 1 initial run + MAX_REPLAN re-runs per worker (same as run_manager)
MAX_RUNS_PER_WORKER = MAX_REPLAN + 1

# Sequential delegation order — no parallel workers (decision log).
WORKER_PIPELINE: tuple[tuple[str, str, str], ...] = (
    ("flight_worker", "flights", "flight_items"),
    ("hotel_worker", "hotels", "hotel_items"),
    ("activity_worker", "activities", "activity_items"),
    ("transport_worker", "transport", "transport_items"),
)

# Where to go after the current stage is settled (approved or skipped).
NEXT_AFTER: dict[str, str] = {
    "flight_worker": "hotel_worker",
    "hotel_worker": "activity_worker",
    "activity_worker": "transport_worker",
    "transport_worker": "weather_worker",   # observational, not gated (U2)
}

# Replan hints per worker → key in the REPLAN_SYSTEM JSON output.
_REPLAN_HINT_KEY: dict[str, str] = {
    "flight_worker": "cheaper_flight",
    "hotel_worker": "cheaper_hotel",
    "activity_worker": "cheaper_activities",
    "transport_worker": "cheaper_transport",
}


# =====================================================================
# Nodes
# =====================================================================

def _make_weather_node(weather_fn: Callable[..., dict[str, Any]], emit: EventEmit):
    """Observational stage (U2): never gated, never fatal.

    A failed forecast degrades to ``weather_days: []`` — the trip
    must not break over weather.
    """

    def weather_node(state: dict[str, Any]) -> dict[str, Any]:
        try:
            update = dict(weather_fn(state, emit=emit) or {})
        except Exception as exc:
            emit(
                "agent_retry",
                "Weather Worker failed — continuing without forecast: "
                + truncate(redact(exc), 200),
            )
            update = {}
        update.setdefault("weather_days", [])
        update.setdefault("current_agent", "weather_worker")
        update.setdefault("llm_calls", state.get("llm_calls", 0))
        return update

    return weather_node


def _refinement_update(state: dict[str, Any], emit: EventEmit) -> dict[str, Any]:
    """Follow-up turn (U5): LLM patches the plan → targeted re-run.

    Clears the target worker's picks (or all of them for "all"), resets
    gate/attempt bookkeeping, and routes straight back into the graph.
    Never raises — an LLM failure degrades to a full re-run with the
    raw instruction.
    """
    instruction = str(state.get("user_query") or "").strip()
    emit("agent_start", "Planner Manager is applying your follow-up…")

    patch = plan_refinement(state, instruction, emit=emit)
    target = str(patch.get("target") or "all")
    target_worker = target if target != "all" else ""
    refined = str(patch.get("instruction") or instruction)

    chosen = dict(state.get("chosen_items") or {})
    if target_worker:
        for name, category, _ in WORKER_PIPELINE:
            if name == target_worker:
                chosen[category] = []
    else:
        chosen = {category: [] for _, category, _ in WORKER_PIPELINE}

    update: dict[str, Any] = {
        "followup": False,               # consumed this turn
        "refine_target": target_worker,  # "" → full pipeline
        "refine_instruction": refined,
        "user_query": refined,           # workers search with this
        "chosen_items": chosen,
        "worker_attempts": 0,
        "gate_decision": "",
        "replan_count": 0,
        "phase": "delegating",
        "llm_calls": int(state.get("llm_calls") or 0) + (1 if patch else 0),
    }
    days = patch.get("days")
    old_days = int(state.get("days") or 1)
    if isinstance(days, int) and days >= 1:
        update["days"] = days
        if days < old_days:
            # Root cause of the assembler IndexError (U7 P1): a shorter
            # plan must drop activities booked for the removed days.
            chosen["activities"] = [
                a
                for a in (chosen.get("activities") or [])
                if not (
                    isinstance(a, dict)
                    and isinstance(a.get("day"), int)
                    and a["day"] > days
                )
            ]
    budget = patch.get("budget_total")
    effective_budget = float(state.get("budget_total") or 0)
    if isinstance(budget, (int, float)) and budget > 0:
        effective_budget = float(budget)
        update["budget_total"] = effective_budget
    # Recompute remaining from the CLEARED picks — the old plan's
    # remaining would starve the re-run worker (U7 P1).
    update["budget_remaining"] = round(
        effective_budget - running_total(chosen), 2
    )

    emit(
        "agent_thought",
        f"Refinement target: {target_worker or 'full pipeline'} — "
        f"{refined[:140]}",
    )
    return update


def _make_manager_node(emit: EventEmit):
    """Parse the free-text request and seed the trip state."""

    def manager_node(state: dict[str, Any]) -> dict[str, Any]:
        # Follow-up turn (U5): patch the existing plan and target one
        # worker for a re-run instead of parsing a fresh trip.
        if state.get("followup") and str(state.get("destination") or "").strip():
            return _refinement_update(state, emit)
        plan = parse_request(state.get("user_query", ""), emit=emit)
        return {
            "origin": plan["origin"],
            "destination": plan["destination"],
            "days": plan["days"],
            "budget_total": plan["budget_total"],
            "currency": plan["currency"],
            "interests": plan["interests"],
            "transport_modes": plan["transport_modes"],
            "same_country": bool(plan.get("same_country")),
            "destination_brief": plan.get("destination_brief") or "",
            "visa_info": plan.get("visa_info"),
            "budget_remaining": plan["budget_total"],
            "chosen_items": {
                "flights": [],
                "hotels": [],
                "activities": [],
                "transport": [],
            },
            "current_agent": "manager",
            "current_worker": "",
            "gate_decision": "",
            "worker_attempts": 0,
            "replan_count": 0,
            "budget_approved": False,
            "phase": "delegating",
            "llm_calls": int(state.get("llm_calls") or 0)
            + int(plan.get("llm_calls", 1)),
            "agent_log": log_event(state, "manager", "parse_request", "done"),
            "error_log": list(state.get("error_log") or []),
        }

    return manager_node


def _make_worker_node(
    worker_name: str,
    category: str,
    items_key: str,
    worker_fn: Callable[..., dict[str, Any]],
    emit: EventEmit,
):
    """Run one worker + Budget Worker gate, then record the decision.

    Also owns attempt bookkeeping (``worker_attempts``) and the
    WorkerError → retry path, so the router downstream stays a pure
    function of ``gate_decision``.
    """

    def worker_node(state: dict[str, Any]) -> dict[str, Any]:
        # Attempts count runs of THIS worker; a stage switch resets to 1.
        fresh = state.get("current_worker") != worker_name
        attempts = 1 if fresh else int(state.get("worker_attempts") or 0) + 1

        try:
            result = delegate_and_gate(
                worker_fn=worker_fn,
                worker_name=worker_name,
                state=state,
                category=category,
                items_key=items_key,
                emit=emit,
            )
        except Exception as exc:
            # U7 P1: catch ALL failures (not just WorkerError) — an
            # unexpected exception degrades to the same retry/skip path
            # instead of killing the run. Tracebacks stay server-side;
            # clients get a redacted, bounded message.
            if not isinstance(exc, WorkerError):
                traceback.print_exc()
            detail = truncate(redact(exc), 300)
            emit("agent_retry", f"{worker_name} tool error — retrying: {detail}")
            result = {
                "worker_update": {
                    "agent_log": log_event(
                        state, worker_name, "tool_failure", "retry"
                    )
                },
                "gate_result": {
                    "approved": False,
                    "needs_recheck": True,
                    "running_total": None,
                    "remaining": None,
                    "reason": f"Tool failure: {detail}",
                    "suggestion": f"Retry {worker_name} with a broader search.",
                },
                "items": [],
            }

        gate_result = result["gate_result"]
        worker_update = result["worker_update"]

        update: dict[str, Any] = {
            key: value
            for key, value in worker_update.items()
            if key != "agent_log"
        }

        # Workers return the FULL log via log_event — adopt it as base.
        base_log = worker_update.get("agent_log")
        if base_log is None:
            base_log = list(state.get("agent_log") or [])
        log_state = {**state, "agent_log": list(base_log)}

        chosen = dict(state.get("chosen_items") or {})
        exhausted = attempts >= MAX_RUNS_PER_WORKER

        if gate_result.get("approved"):
            decision = "approved"
            chosen[category] = list(result["items"])
            update["budget_remaining"] = gate_result.get(
                "remaining", state.get("budget_remaining")
            )
            update["agent_log"] = log_event(
                log_state, "manager", f"gate_{category}", "approved"
            )
            attempts_out = 0

        elif gate_result.get("needs_recheck"):
            if exhausted:
                decision = "skip"
                chosen[category] = []
                update["error_log"] = list(state.get("error_log") or []) + [
                    {
                        "agent": worker_name,
                        "error": f"{category} never produced verified numbers",
                        "action_taken": "graceful_skip",
                        "ts": _now(),
                    }
                ]
                update["agent_log"] = log_event(
                    log_state, "manager", f"gate_{category}", "skipped"
                )
                attempts_out = 0
            else:
                decision = "needs_recheck"
                update["agent_log"] = log_event(
                    log_state, "manager", f"recheck_{category}", "retry"
                )
                attempts_out = attempts

        else:  # rejected on budget
            update["budget_reject_reason"] = str(
                gate_result.get("reason") or "Over budget"
            )
            update["last_gate_result"] = dict(gate_result)
            if exhausted:
                decision = "skip"
                chosen[category] = []
                update["error_log"] = list(state.get("error_log") or []) + [
                    {
                        "agent": worker_name,
                        "error": (
                            f"{category} budget overflow after "
                            f"{MAX_REPLAN} replan attempt(s)"
                        ),
                        "action_taken": "graceful_skip",
                        "ts": _now(),
                    }
                ]
                update["agent_log"] = log_event(
                    log_state, "manager", f"gate_{category}", "skipped"
                )
                attempts_out = 0
            else:
                decision = "rejected"
                update["agent_log"] = log_event(
                    log_state, "manager", f"replan_{category}", "retry"
                )
                attempts_out = attempts

        update["chosen_items"] = chosen
        update["current_worker"] = worker_name
        update["gate_decision"] = decision
        update["worker_attempts"] = attempts_out
        update["current_agent"] = worker_name

        # Last stage settled → hand over to the assembly phase (weather
        # runs inside that phase, before the assembler node).
        if decision in ("approved", "skip") and NEXT_AFTER[worker_name] in (
            "assembler",
            "weather_worker",
        ):
            update["phase"] = "assembling"

        return update

    return worker_node


def budget_gate_node(state: dict[str, Any]) -> dict[str, Any]:
    """Budget gate — pure routing checkpoint.

    The actual gate() call happens inside each worker node (via
    ``delegate_and_gate``); this node exists so the graph topology
    matches the plan and the UI can highlight "budget gate deciding".
    """
    return {"current_agent": "budget_gate"}


def _make_replan_node(emit: EventEmit):
    """Ask the LLM for cheaper alternatives, then return to the worker."""

    def replan_node(state: dict[str, Any]) -> dict[str, Any]:
        gate_result = dict(state.get("last_gate_result") or {})
        if not gate_result:
            gate_result = {
                "reason": state.get("budget_reject_reason", "Over budget"),
                "suggestion": "",
            }

        replan = build_replan_instructions(state, gate_result, emit=emit)

        update: dict[str, Any] = {
            "replan_count": int(state.get("replan_count") or 0) + 1,
            "llm_calls": int(state.get("llm_calls") or 0) + 1,
            "phase": "replanning",
            "current_agent": "manager",
            "agent_log": log_event(
                state,
                "manager",
                f"replan_{state.get('current_worker') or 'trip'}",
                "retry",
            ),
        }

        hint_key = _REPLAN_HINT_KEY.get(state.get("current_worker") or "", "")
        if hint_key and replan.get(hint_key):
            update["user_query"] = (
                f"{state.get('user_query', '')} "
                f"[Budget constraint: {replan[hint_key]}]"
            )

        emit("status", f"💡 {replan.get('note', 'Adjusting plan…')}")
        return update

    return replan_node


def _make_assembler_node(emit: EventEmit):
    """Merge gated items into itinerary_json — or fail gracefully."""

    def assembler_node(state: dict[str, Any]) -> dict[str, Any]:
        chosen = state.get("chosen_items") or {}
        has_any = any(
            chosen.get(cat) for cat in ("flights", "hotels", "activities")
        )

        if not has_any:
            emit(
                "agent_error",
                "I'm sorry — I couldn't build an itinerary within your "
                "budget. Try increasing your budget or shortening the trip.",
            )
            return {
                "phase": "failed",
                "budget_approved": False,
                "current_agent": "manager",
                "refine_target": "",
                "refine_instruction": "",
                "agent_log": log_event(
                    state, "manager", "orchestration", "failed"
                ),
            }

        update = assemble_itinerary(state)
        update["phase"] = "done"
        update["budget_approved"] = True
        # refinement turn is over — clear U5 routing fields
        update["refine_target"] = ""
        update["refine_instruction"] = ""

        # Remember the trip for future personalization (step 1.12)
        save_trip(state)
        return update

    return assembler_node


# =====================================================================
# Routers (pure functions of state)
# =====================================================================

def route_after_gate(state: dict[str, Any]) -> str:
    """Decide the next node from the last gate decision."""
    decision = state.get("gate_decision") or ""
    worker = state.get("current_worker") or ""

    # Targeted refinement (U5): once the patched worker settles, go
    # straight to assembly — don't walk the rest of the pipeline.
    if (
        state.get("refine_target")
        and state.get("refine_target") == worker
        and decision in ("approved", "skip")
    ):
        return "assembler"

    if decision == "approved":
        return NEXT_AFTER.get(worker, "assembler")
    if decision == "needs_recheck":
        # Re-run the same worker to fetch verified numbers.
        return worker if worker in NEXT_AFTER else "assembler"
    if decision == "rejected":
        # Cheaper-alternatives round, then the same worker retries.
        return "replan" if worker in NEXT_AFTER else "assembler"
    # "skip" (or anything unexpected) — move on; never loop forever.
    return NEXT_AFTER.get(worker, "assembler")


def route_after_replan(state: dict[str, Any]) -> str:
    """After replan instructions, return to the worker that was rejected."""
    worker = state.get("current_worker") or ""
    return worker if worker in NEXT_AFTER else "assembler"


def route_after_manager(state: dict[str, Any]) -> str:
    """Refinement target first (U5); else same-country skips flights."""
    target = state.get("refine_target") or ""
    if target in ("flight_worker", "hotel_worker", "activity_worker", "transport_worker"):
        # Same-country trips never fly (3C.2) — a "recheck flights"
        # follow-up on a domestic trip must not bypass the skip (U7 P1).
        if target == "flight_worker" and state.get("same_country"):
            return "hotel_worker"
        return target
    return "hotel_worker" if state.get("same_country") else "flight_worker"


# =====================================================================
# Graph factory
# =====================================================================

def build_graph(
    worker_fns: dict[str, Callable[..., dict[str, Any]]] | None = None,
    emit: EventEmit | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Build and compile the trip-planning StateGraph.

    Parameters
    ----------
    worker_fns : dict, optional
        Map of worker name → callable. Defaults to the real workers;
        tests pass stubs.
    emit : callable, optional
        Event bridge (Phase 2 pipes these to the WebSocket).
    checkpointer : optional
        LangGraph checkpointer for thread-scoped multi-turn trips.
    """
    emit = emit or default_emit

    production = worker_fns is None
    if worker_fns is None:
        from backend.workers.activity_worker import activity_worker
        from backend.workers.flight_worker import flight_worker
        from backend.workers.hotel_worker import hotel_worker
        from backend.workers.transport_worker import transport_worker

        worker_fns = {
            "flight_worker": flight_worker,
            "hotel_worker": hotel_worker,
            "activity_worker": activity_worker,
            "transport_worker": transport_worker,
        }

    graph = StateGraph(TripState)

    graph.add_node("manager", _make_manager_node(emit))
    for worker_name, category, items_key in WORKER_PIPELINE:
        worker_fn = worker_fns.get(worker_name)
        if worker_fn is None:
            # Partial stub maps (tests) omit later stages — an empty
            # result lets the gate exhaust its rechecks and skip.
            def _empty(
                state: dict[str, Any],
                _name: str = worker_name,
                _key: str = items_key,
            ) -> dict[str, Any]:
                return {_key: [], "current_agent": _name, "llm_calls": 0}

            worker_fn = _empty
        graph.add_node(
            worker_name,
            _make_worker_node(
                worker_name, category, items_key, worker_fn, emit
            ),
        )
    graph.add_node("budget_gate", budget_gate_node)
    graph.add_node("replan", _make_replan_node(emit))
    graph.add_node("assembler", _make_assembler_node(emit))

    # Weather stage (U2): observational, never gated, never fatal.
    # Production gets the real worker; tests get a no-network stub
    # (or their own via worker_fns["weather_worker"]).
    if production:
        from backend.workers.weather_worker import weather_worker

        weather_fn = weather_worker
    else:
        weather_fn = worker_fns.get("weather_worker")

        if weather_fn is None:
            def weather_fn(  # noqa: F811 — test default, no network
                state: dict[str, Any], emit: EventEmit | None = None
            ) -> dict[str, Any]:
                return {
                    "weather_days": [],
                    "llm_calls": state.get("llm_calls", 0),
                }

    graph.add_node("weather_worker", _make_weather_node(weather_fn, emit))

    # Static edges
    graph.add_edge(START, "manager")
    # Same-country trips never see the flight worker (step 3C.2);
    # refinement targets (U5) may enter at any worker directly.
    graph.add_conditional_edges(
        "manager",
        route_after_manager,
        {
            name: name
            for name in (
                "flight_worker",
                "hotel_worker",
                "activity_worker",
                "transport_worker",
            )
        },
    )
    for worker_name, _, _ in WORKER_PIPELINE:
        graph.add_edge(worker_name, "budget_gate")
    graph.add_edge("weather_worker", "assembler")
    graph.add_edge("assembler", END)

    # Conditional routing
    gate_targets = {
        name: name
        for name in (
            "flight_worker",
            "hotel_worker",
            "activity_worker",
            "transport_worker",
            "weather_worker",
            "replan",
            "assembler",
        )
    }
    graph.add_conditional_edges("budget_gate", route_after_gate, gate_targets)
    graph.add_conditional_edges(
        "replan",
        route_after_replan,
        {
            name: name
            for name in (
                "flight_worker",
                "hotel_worker",
                "activity_worker",
                "transport_worker",
                "assembler",
            )
        },
    )

    return graph.compile(checkpointer=checkpointer)


def _now() -> float:
    return time.time()


# =====================================================================
# Checkpointer (PG → in-memory fallback, mirrors legacy backend.py)
# =====================================================================

def _default_checkpointer() -> Any:
    """PostgresSaver when DATABASE_URL is real, else InMemorySaver."""
    try:
        import os

        from dotenv import load_dotenv

        load_dotenv()
        database_url = os.getenv("DATABASE_URL") or ""
        if not database_url:
            raise ValueError("DATABASE_URL is missing.")
        if "user:password@" in database_url or "your_" in database_url:
            raise ValueError("DATABASE_URL still contains placeholder values.")
        if "sslmode=" not in database_url:
            separator = "&" if "?" in database_url else "?"
            database_url = f"{database_url}{separator}sslmode=require"

        import psycopg
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row

        conn = psycopg.connect(database_url, autocommit=True, row_factory=dict_row)
        checkpointer = PostgresSaver(conn)
        checkpointer.setup()
        print("Connected to PostgreSQL. Using PostgresSaver checkpointer.")
        return checkpointer
    except Exception as exc:
        from langgraph.checkpoint.memory import InMemorySaver

        print(
            f"PostgreSQL unavailable ({exc}). "
            "Falling back to InMemorySaver checkpointer."
        )
        return InMemorySaver()


# =====================================================================
# Default compiled graph + FastAPI entry point (legacy-compatible)
# =====================================================================

def _render_answer(result: dict[str, Any]) -> str:
    """Deterministic markdown answer from ``itinerary_json`` (no LLM)."""
    itinerary = result.get("itinerary_json")
    if not itinerary:
        return (
            "I'm sorry — I couldn't build an itinerary within your "
            "budget. Try increasing your budget or shortening the trip."
        )

    trip = itinerary.get("trip", {})
    currency = trip.get("currency") or ""
    lines = [
        f"# Your trip: {trip.get('origin')} → {trip.get('destination')}",
        "",
        f"**{trip.get('days')} days** · budget "
        f"{trip.get('budget_total')} {currency} · interests: "
        f"{', '.join(trip.get('interests') or []) or '—'}",
        "",
    ]

    for card in itinerary.get("days", []):
        head = f"## Day {card.get('day')}"
        wx = card.get("weather") or {}
        if wx.get("icon"):
            bits = [str(wx.get("icon")), str(wx.get("label") or "")]
            if wx.get("temp_max") is not None:
                bits.append(f"{wx.get('temp_min')}–{wx.get('temp_max')}°")
            head += " · " + " ".join(b for b in bits if b and b != "None")
        lines.append(head)
        for act in card.get("activities", []):
            cost = act.get("cost")
            if cost is None:
                cost_str = " — price unverified"
            else:
                cost_str = f" — {cost} {act.get('currency') or currency}"
            when = act.get("time") or ""
            lines.append(f"- {when} {act.get('activity')}{cost_str}")
        lines.append("")

    # Grounded destination facts (step 1.12) — visibly in the answer
    brief = str(result.get("destination_brief") or "").strip()
    if brief:
        excerpt = brief[:800]
        if len(brief) > 800:
            excerpt = excerpt.rsplit(" ", 1)[0] + "…"
        lines.append("## Good to know")
        lines.append(excerpt)
        lines.append("")

    totals = itinerary.get("totals", {})
    lines.append(
        f"**Verified total:** {totals.get('verified_cost')} {currency}"
        f" / budget {totals.get('budget_total')} {currency}"
    )
    if totals.get("unverified_items"):
        lines.append(
            f"_⚠ {totals['unverified_items']} item(s) price unverified_"
        )
    lines.append(
        "✅ Within budget" if totals.get("within_budget") else "❌ Over budget"
    )
    return "\n".join(lines)


def _render_debrief(result: dict[str, Any]) -> str:
    """Short conversational reply for the chat bubble (UX rework 3B.3b).

    Deterministic (no LLM) and deliberately NOT the report: it tells the
    user what the team *did and found* — counts, budget verdict, what is
    waiting on the left surface. The full day-by-day report lives there.
    """
    itinerary = result.get("itinerary_json")
    if not itinerary:
        return (
            "I'm sorry — I couldn't build an itinerary within your "
            "budget. Try raising the budget or shortening the trip, "
            "then send it again and I'll recheck."
        )

    trip = itinerary.get("trip", {})
    totals = itinerary.get("totals", {})
    currency = trip.get("currency") or ""
    days = trip.get("days") or 1
    origin = trip.get("origin") or ""
    dest = trip.get("destination") or "your destination"
    route = f"{origin} → {dest}" if origin else str(dest)

    activities = sum(
        1
        for card in itinerary.get("days") or []
        for act in card.get("activities") or []
        if act.get("kind") == "activity"
    )
    flights = len(itinerary.get("flights") or [])
    stays = len(itinerary.get("hotels") or [])

    def _n(value: float) -> str:
        return f"{value:,.0f}"

    verified = float(totals.get("verified_cost") or 0)
    budget = float(totals.get("budget_total") or 0)
    unverified = int(totals.get("unverified_items") or 0)

    parts = [
        f"Done — your {days}-day {route} trip is ready.",
        "",
        f"I checked {flights} live flight option(s) and {stays} stay(s), "
        f"slotted {activities} activities across {days} days, then ran "
        f"everything past the budget gate: {_n(verified)} {currency} of "
        f"{_n(budget)} {currency} verified so far"
        + (
            f", {unverified} price(s) still unverified — flagged, not guessed."
            if unverified
            else ", every price verified."
        ),
        "",
    ]

    if totals.get("within_budget"):
        parts.append(
            f"✅ Within budget — {_n(max(budget - verified, 0))} {currency} "
            "left to spare."
        )
    else:
        over = max(verified - budget, 0)
        parts.append(
            f"❌ Over budget by {_n(over)} {currency} on verified costs — "
            "trim a few picks and I'll recheck."
        )
    parts.append("")
    parts.append(
        "Your day-by-day plan, budget charts and local tips are open on "
        "the left — open any day to see the hour-by-hour detail."
    )
    return "\n".join(parts)


# Default compiled graph (real workers, PG/in-memory checkpointer).
# Phase 2 builds a fresh one per socket with the WS event bridge.
checkpointer = _default_checkpointer()
travel_graph = build_graph(checkpointer=checkpointer)


def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
    followup: bool = False,
) -> dict[str, Any]:
    """Synchronous entry point used by ``app.py`` (legacy contract).

    Runs the full graph for one user request and returns the same shape
    the old monolithic backend produced, plus ``itinerary_json``.
    ``followup=True`` resumes the thread and patches the existing plan
    (step U5) instead of starting a fresh trip.
    """
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}

    state: dict[str, Any] = {
        "messages": [HumanMessage(content=user_input)],
        "user_query": user_input,
        "llm_calls": 0,
    }
    if followup:
        state["followup"] = True

    result = travel_graph.invoke(state, config=config)

    messages = list(result.get("messages") or [])
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage):
        # Mocked/legacy-style result already carries the final answer.
        answer = str(last.content)
    else:
        answer = _render_answer(result)

    return {
        "thread_id": thread_id,
        "answer": answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "itinerary": answer,
        "itinerary_json": result.get("itinerary_json"),
        "llm_calls": result.get("llm_calls", 0),
    }
