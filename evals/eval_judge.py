"""LLM-as-judge eval (step 5.2) — scores full runs 1–5.

For each sample query the runner runs the real agent, then this module
asks the LLM to score the resulting report on:

- ``helpfulness`` — actionable, complete, answers the actual request
- ``realism``     — plausible prices/places, estimates flagged, no
                    invented certainty
- ``structure``   — day-by-day layout, totals, budget verdict present

Scores are integers 1–5 with a one-line justification. Any LLM failure
returns ``error`` with ``None`` scores — the runner never crashes.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from backend.llm import invoke_llm_json, truncate

JUDGE_SYSTEM = """\
You are a strict travel-planning evaluator. You will see one trip
request and one trip report produced by an AI travel planner.

Score each dimension with an INTEGER from 1 (worst) to 5 (best):

- helpfulness: Does the report fully answer the request? Are the days,
  bookings, budget verdict and next steps clear and actionable?
- realism: Are prices, distances and schedules plausible for the
  destination? Are estimates flagged as estimates (never presented as
  quotes)? No hallucinated certainty.
- structure: Is it well organised — day-by-day plan, totals, budget
  status, grounded "good to know" facts? Would it read well as a
  professional deliverable?

Return ONLY a JSON object:
{"helpfulness": <1-5>, "realism": <1-5>, "structure": <1-5>,
 "justification": "<one sentence overall verdict>"}
"""

# Sample queries (step 5.2) — cross-border so flights apply (3C.2
# same-country trips skip flights by design). Destinations chosen with
# direct DAC service in the flight data (Goa has none — the bookings
# rule would fail for a route that genuinely does not exist).
SAMPLE_QUERIES: list[dict[str, str]] = [
    {
        "id": "tokyo",
        "query": (
            "5 days in Tokyo from Dhaka, budget 3000 USD, "
            "temples and street food"
        ),
    },
    {
        "id": "colombo",
        "query": (
            "4 days in Colombo from Dhaka, budget 1500 USD, "
            "beaches and nightlife"
        ),
    },
    {
        "id": "bangkok",
        "query": (
            "3 days in Bangkok from Dhaka, budget 1200 USD, "
            "markets and street food"
        ),
    },
]

_SCORE_KEYS = ("helpfulness", "realism", "structure")


def _clamp_score(value: Any) -> int | None:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return max(1, min(5, score))


def judge_report(query: str, report: str) -> dict[str, Any]:
    """Score one report 1–5 on helpfulness / realism / structure."""
    prompt = (
        f"Trip request:\n{query.strip()}\n\n"
        f"Trip report to evaluate:\n{truncate(report or '', 3000)}"
    )
    try:
        data = invoke_llm_json(
            [
                SystemMessage(content=JUDGE_SYSTEM),
                HumanMessage(content=prompt),
            ]
        )
        if not isinstance(data, dict):
            raise ValueError(f"judge returned {type(data).__name__}, not an object")

        scores = {key: _clamp_score(data.get(key)) for key in _SCORE_KEYS}
        present = [s for s in scores.values() if s is not None]
        avg = round(sum(present) / len(present), 2) if present else None
        return {
            **scores,
            "avg": avg,
            "justification": str(data.get("justification") or ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "helpfulness": None,
            "realism": None,
            "structure": None,
            "avg": None,
            "justification": "",
            "error": str(exc),
        }
