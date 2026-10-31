"""Shared trip-state — the single source of truth every worker reads/writes.

The manager seeds this state from the user request, each worker appends
its findings, and the Budget Worker is the only component allowed to
change budget_remaining / reject additions.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage


class TripState(TypedDict, total=False):
    # ---- input (seeded by manager) ----
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    origin: str                      # e.g. "DAC"
    destination: str                 # e.g. "Tokyo"
    days: int
    budget_total: float
    currency: str                    # e.g. "BDT"
    interests: list[str]             # e.g. ["food", "temples"]
    transport_modes: list[str]       # subset of ["flight", "train", "taxi", "own_vehicle"]
    same_country: bool               # True → skip flights, ground transport only (3C.2)

    # ---- shared memory (workers write, budget gates) ----
    budget_remaining: float
    chosen_items: dict[str, list[dict[str, Any]]]
    # chosen_items shape:
    # {
    #   "flights":  [{type, description, cost}],
    #   "hotels":   [{name, nights, cost, location}],
    #   "activities": [{day, time, activity, cost}],
    #   "transport": [{mode, description, cost}],
    # }

    # ---- worker outputs ----
    flight_results: str
    hotel_results: str
    activity_results: str
    transport_results: str
    flight_items: list[dict[str, Any]]       # structured findings, await gate
    hotel_items: list[dict[str, Any]]
    activity_items: dict[str, Any]           # {"days": [...]} shape
    transport_items: list[dict[str, Any]]
    weather_days: list[dict[str, Any]]   # daily forecast (U2, observational)
    itinerary_json: dict[str, Any]           # {"days": [{day, activities:[...]}], "total_cost": float}
    itinerary: str                           # final markdown rendering

    # ---- coordination / observability ----
    current_agent: str               # which worker is running right now
    agent_log: list[dict[str, Any]]  # [{agent, action, status, ts}]
    error_log: list[dict[str, Any]]  # [{agent, error, action_taken, ts}]
    replan_count: int
    budget_approved: bool
    budget_reject_reason: str
    phase: str                       # "parsing" | "delegating" | "replanning" | "assembling" | "done"

    # ---- graph routing (step 1.11) ----
    current_worker: str              # "flight_worker" | "hotel_worker" | "activity_worker"
    gate_decision: str               # "approved" | "needs_recheck" | "rejected" | "skip"
    worker_attempts: int             # runs of current_worker (max = MAX_REPLAN + 1)
    last_gate_result: dict[str, Any] # full gate output, consumed by the replan node

    # ---- conversational refinement (U5) ----
    followup: bool                   # this invoke patches an existing trip
    refine_target: str               # "" (full pipeline) | worker name to re-run
    refine_instruction: str          # patched search instruction for the target

    # ---- grounding (step 1.12) ----
    destination_brief: str           # sourced facts from tools/knowledge_tool.py
    visa_info: dict[str, Any] | None # grounded entry rules (U4) or None

    # ---- bookkeeping ----
    llm_calls: int
