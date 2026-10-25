"""Eval runner (step 5.3) — rules + optional LLM judge over sample queries.

Usage (from the repo root):

  python evals/run_evals.py                 # rules on cached trips (or demo fixture)
  python evals/run_evals.py --live          # generate trips with the real agent, cached
  python evals/run_evals.py --live --judge  # + LLM-as-judge scores
  python evals/run_evals.py --live --fresh  # ignore the trip cache and regenerate

Writes ``evals/results/results.json`` + ``results.md`` and prints a
table. Exit code 1 when any rules check fails (CI-friendly).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from evals.eval_judge import SAMPLE_QUERIES, judge_report  # noqa: E402
from evals.eval_rules import evaluate  # noqa: E402

RESULTS_DIR = ROOT / "evals" / "results"
TRIPS_DIR = RESULTS_DIR / "trips"

# Offline fallback so the runner always demonstrates (labelled fixture).
_FIXTURE: dict[str, Any] = {
    "trip": {
        "origin": "Dhaka",
        "destination": "Goa",
        "days": 3,
        "budget_total": 1500,
        "currency": "USD",
        "interests": ["beach", "food"],
    },
    "flights": [{"description": "DAC → GOA via Kolkata", "cost": 480.0, "currency": "USD"}],
    "hotels": [{"name": "Casa Marjorna, Baga Beach", "cost": 420.0, "currency": "USD"}],
    "transport": [],
    "days": [
        {"day": 1, "summary": "Arrive", "activities": [
            {"time": "14:00", "activity": "Airport transfer", "cost": 25.0, "currency": "USD", "kind": "transport"},
            {"time": "17:30", "activity": "Baga sunset walk", "cost": 0.0, "currency": "USD", "kind": "activity"},
        ]},
        {"day": 2, "summary": "Forts", "activities": [
            {"time": "10:00", "activity": "Fort Aguada", "cost": 5.0, "currency": "USD", "kind": "activity"},
            {"time": "19:00", "activity": "Latin Quarter dinner", "cost": 40.0, "currency": "USD", "kind": "activity"},
        ]},
        {"day": 3, "summary": "Old Goa, fly home", "activities": [
            {"time": "08:30", "activity": "Basilica of Bom Jesus", "cost": 0.0, "currency": "USD", "kind": "activity"},
            {"time": "16:30", "activity": "Airport return", "cost": 25.0, "currency": "USD", "kind": "transport"},
        ]},
    ],
    "totals": {
        "verified_cost": 995.0,
        "budget_total": 1500,
        "unverified_items": 1,
        "remaining_verified": 505.0,
        "within_budget": True,
        "currency": "USD",
    },
}
_FIXTURE_ANSWER = (
    "Done — your 3-day Dhaka → Goa trip is ready.\n\n"
    "995 USD of 1,500 USD verified so far, 1 price still unverified — "
    "flagged, not guessed.\n\n✅ Within budget — 505 USD left to spare."
)


def _load_or_generate(entry: dict[str, str], live: bool, fresh: bool) -> dict[str, Any]:
    cache = TRIPS_DIR / f"{entry['id']}.json"
    if cache.exists() and not fresh:
        data = json.loads(cache.read_text(encoding="utf-8"))
        data["source"] = "cache"
        return data
    if not live:
        return {
            "query": entry["query"],
            "answer": _FIXTURE_ANSWER,
            "itinerary": _FIXTURE,
            "llm_calls": 0,
            "source": "fixture",
        }

    from backend import run_travel_agent  # heavy import — only when live

    print(f"\n=== live run: {entry['id']} ===", flush=True)
    result = run_travel_agent(entry["query"])
    data = {
        "query": entry["query"],
        "answer": result.get("answer") or "",
        "itinerary": result.get("itinerary_json"),
        "llm_calls": result.get("llm_calls", 0),
        "source": "live",
    }
    TRIPS_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def _table(rows: list[dict[str, Any]]) -> str:
    header = f"{'id':<10} {'source':<8} {'rules':<7} {'judge avg':<10} failures"
    lines = [header, "-" * len(header)]
    for row in rows:
        rules = row["rules"]
        judge = row.get("judge") or {}
        avg = (
            f"{judge['avg']:.2f}"
            if judge.get("avg") is not None
            else (f"err" if judge.get("error") else "-")
        )
        failures = ", ".join(rules["failures"]) or "—"
        lines.append(
            f"{row['id']:<10} {row['source']:<8} {rules['score']:<7} {avg:<10} {failures}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TripMate eval runner")
    parser.add_argument("--live", action="store_true", help="run the real agent per query")
    parser.add_argument("--judge", action="store_true", help="LLM-as-judge scoring")
    parser.add_argument("--fresh", action="store_true", help="ignore cached trips")
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for entry in SAMPLE_QUERIES:
        trip = _load_or_generate(entry, live=args.live, fresh=args.fresh)
        if not trip.get("itinerary"):
            print(f"!! {entry['id']}: no itinerary produced — skipping", flush=True)
            continue
        rules = evaluate(trip["itinerary"], text=trip.get("answer") or "")
        row: dict[str, Any] = {
            "id": entry["id"],
            "query": entry["query"],
            "source": trip["source"],
            "llm_calls": trip.get("llm_calls", 0),
            "rules": rules,
        }
        if args.judge:
            print(f"judging {entry['id']}…", flush=True)
            row["judge"] = judge_report(entry["query"], trip.get("answer") or "")
        rows.append(row)

    if not rows:
        print("No results — run with --live first.", file=sys.stderr)
        return 2

    table = _table(rows)
    print("\n" + table + "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live" if args.live else "offline",
        "judge": args.judge,
        "rows": rows,
    }
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Eval results",
        "",
        f"- generated: {payload['generated_at']}",
        f"- mode: {payload['mode']}, judge: {args.judge}",
        "",
        "| id | source | rules | judge avg | failures |",
        "|----|--------|-------|-----------|----------|",
    ]
    for row in rows:
        judge = row.get("judge") or {}
        avg = f"{judge['avg']:.2f}" if judge.get("avg") is not None else "—"
        failures = ", ".join(row["rules"]["failures"]) or "—"
        md.append(
            f"| {row['id']} | {row['source']} | {row['rules']['score']} "
            f"| {avg} | {failures} |"
        )
    (RESULTS_DIR / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    all_passed = all(row["rules"]["passed"] for row in rows)
    print(f"results → {RESULTS_DIR / 'results.json'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
