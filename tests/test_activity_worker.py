"""Tests for the Activity Worker's day distribution (eval fixes, 2026-12-13).

Empty day cards are a core eval failure ("every day has activities"),
so leftovers must fill bare days before any day is left with zero
activities — while keeping cost None (no faked prices).
"""

from __future__ import annotations

from backend.workers.activity_worker import build_days, parse_activity_snippets


def _cand(activity: str, cost=None, source: str = ""):
    return {"activity": activity, "cost": cost, "source": source}


class TestLeftoverFill:
    def test_empty_days_filled_from_leftovers(self):
        cands = [
            _cand("Beaches morning walk"),
            _cand("City museum"),
            _cand("Old fort tour"),
        ]
        out = build_days(cands, days=3, interests=["beaches"])
        assert out["matched_count"] == 1
        for card in out["days"]:
            assert card["activities"], f"day {card['day']} must not be empty"
        assert out["unscheduled"] == []

    def test_fillers_pass_cost_through_and_stay_untagged(self):
        cands = [
            _cand("Beaches morning walk"),
            _cand("City museum", cost=20.0),
        ]
        out = build_days(cands, days=2, interests=["beaches"])
        filler = out["days"][1]["activities"][0]
        assert filler["activity"] == "City museum"
        assert filler["cost"] == 20.0  # same passthrough as matched items
        assert filler["interest_tag"] is None

    def test_leftovers_returned_when_days_sufficient(self):
        cands = [
            _cand("Beaches walk"),
            _cand("Unrelated museum"),
            _cand("Unrelated fort"),
        ]
        out = build_days(cands, days=1, interests=["beaches"])
        # day 1: matched first, then topped up with leftovers (max 3)
        assert len(out["days"][0]["activities"]) == 3
        assert out["unscheduled"] == []

    def test_no_leftovers_no_invention(self):
        out = build_days([_cand("Beaches walk")], days=3, interests=["beaches"])
        assert out["days"][0]["activities"]
        assert out["days"][1]["activities"] == []
        assert out["days"][2]["activities"] == []


class TestParseSnippets:
    def test_junk_titles_dropped(self):
        raw = (
            "1. **Sunset Walk**\n   http://x\n   nice evening\n"
            "2. 5\n   debris\n"
            "3. **10**\n   bare number\n"
            "4. **Old Fort Tour**\n   http://y\n   history\n"
        )
        out = parse_activity_snippets(raw)
        names = [c["activity"] for c in out]
        assert "Sunset Walk" in names
        assert "Old Fort Tour" in names
        assert "5" not in names
        assert "10" not in names
