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


class TestPolish:
    def test_rewrites_titles(self, monkeypatch):
        import backend.workers.activity_worker as aw

        monkeypatch.setattr(
            aw,
            "invoke_llm_json",
            lambda msgs, **k: [
                "Meiji Shrine Visit",
                "Tsukiji Outer Market Tour",
            ],
        )
        cands = [
            {
                "activity": "Tokyo Itinerary 5 Days Budget: How to Explore "
                "Tokyo Cheaply in 2026 | ItiMaker Travel Blog",
                "cost": None,
                "source": "u",
            },
            {"activity": "25 Best Things to Do in Tokyo 2026", "cost": 5.0, "source": "u"},
        ]
        out, called = aw.polish_activity_titles(cands)
        assert called is True
        assert out[0]["activity"] == "Meiji Shrine Visit"
        assert out[1]["activity"] == "Tsukiji Outer Market Tour"
        assert out[0]["cost"] is None   # other fields untouched
        assert out[1]["cost"] == 5.0

    def test_llm_failure_keeps_originals(self, monkeypatch):
        import backend.workers.activity_worker as aw

        def boom(*a, **k):
            raise RuntimeError("no key")

        monkeypatch.setattr(aw, "invoke_llm_json", boom)
        cands = [{"activity": "Some Activity Title", "cost": 5.0, "source": "x"}]
        out, called = aw.polish_activity_titles(cands)
        assert called is False
        assert out[0]["activity"] == "Some Activity Title"
        assert out[0]["cost"] == 5.0

    def test_wrong_length_keeps_originals(self, monkeypatch):
        import backend.workers.activity_worker as aw

        monkeypatch.setattr(aw, "invoke_llm_json", lambda msgs, **k: ["only one"])
        cands = [
            {"activity": "First Activity Here", "cost": None, "source": ""},
            {"activity": "Second Activity Here", "cost": None, "source": ""},
        ]
        out, called = aw.polish_activity_titles(cands)
        assert called is True  # the model WAS invoked
        assert [c["activity"] for c in out] == [
            "First Activity Here",
            "Second Activity Here",
        ]

    def test_junk_entry_falls_back_per_item(self, monkeypatch):
        import backend.workers.activity_worker as aw

        monkeypatch.setattr(
            aw, "invoke_llm_json", lambda msgs, **k: ["", "Valid New Name"]
        )
        cands = [
            {"activity": "First Activity Here", "cost": None, "source": ""},
            {"activity": "Second Activity Here", "cost": None, "source": ""},
        ]
        out, called = aw.polish_activity_titles(cands)
        assert called is True
        assert out[0]["activity"] == "First Activity Here"  # junk ? original
        assert out[1]["activity"] == "Valid New Name"

    def test_worker_calls_polish_and_counts_llm(self, monkeypatch):
        import backend.workers.activity_worker as aw

        monkeypatch.setattr(
            aw, "tavily_search", lambda q: "1. **Sunset Beach Walk**\n   u\n   nice"
        )
        monkeypatch.setattr(
            aw, "invoke_llm_json", lambda msgs, **k: ["Sunset Beach Walk"]
        )
        out = aw.activity_worker(
            {
                "user_query": "beach trip",
                "destination": "Goa",
                "days": 2,
                "interests": ["beaches"],
                "budget_total": 1000,
                "currency": "USD",
                "llm_calls": 3,
                "agent_log": [],
            },
            emit=lambda t, d: None,
        )
        assert out["llm_calls"] == 4  # polish call counted
        acts = out["activity_items"]["days"][0]["activities"]
        assert acts[0]["activity"] == "Sunset Beach Walk"
