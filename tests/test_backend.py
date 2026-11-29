from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

import backend


class TestTruncate:
    def test_short_text_unchanged(self):
        assert backend.truncate("hello", 100) == "hello"

    def test_none_becomes_empty(self):
        assert backend.truncate(None) == ""

    def test_long_text_truncated(self):
        text = "word " * 500
        result = backend.truncate(text, 100)
        # may exceed max_chars by up to len("...")
        assert len(result) <= 103
        assert result.endswith("...")

    def test_truncates_on_word_boundary(self):
        text = "alpha beta gamma delta"
        result = backend.truncate(text, 10)
        assert " " not in result.rstrip(".")
        assert result.endswith("...")


class TestTravelGraph:
    def test_graph_compiled(self):
        assert backend.travel_graph is not None

    def test_checkpointer_assigned(self):
        assert backend.checkpointer is not None

    def test_state_fields_present(self):
        state = backend.TravelState.__annotations__
        for field in (
            "messages",
            "user_query",
            "flight_results",
            "hotel_results",
            "itinerary",
            "llm_calls",
        ):
            assert field in state


class TestRunTravelAgent:
    def test_generates_thread_id_when_missing(self, monkeypatch):
        mock_result = {
            "messages": [AIMessage(content="final answer")],
            "flight_results": "flights",
            "hotel_results": "hotels",
            "itinerary": "day 1",
            "llm_calls": 4,
        }

        monkeypatch.setattr(
            backend.travel_graph,
            "invoke",
            lambda state, config=None: mock_result,
        )

        result = backend.run_travel_agent("Plan a trip")

        assert result["thread_id"].startswith("user_")
        assert result["answer"] == "final answer"
        assert result["llm_calls"] == 4

    def test_uses_provided_thread_id(self, monkeypatch):
        mock_result = {
            "messages": [AIMessage(content="ok")],
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0,
        }

        captured = {}

        def fake_invoke(state, config=None):
            captured["config"] = config
            return mock_result

        monkeypatch.setattr(backend.travel_graph, "invoke", fake_invoke)

        backend.run_travel_agent("Plan a trip", thread_id="abc123")

        assert captured["config"]["configurable"]["thread_id"] == "abc123"


class TestInvokeLlm:
    def test_returns_on_success(self):
        from backend.llm import set_llm

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="ok")
        set_llm(mock_llm)
        try:
            result = backend.invoke_llm(["msg"])
            assert result.content == "ok"
            mock_llm.invoke.assert_called_once()
        finally:
            set_llm(None)

    def test_retries_on_rate_limit(self, monkeypatch):
        from backend.llm import set_llm

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            Exception("429 rate_limit exceeded"),
            AIMessage(content="recovered"),
        ]
        set_llm(mock_llm)
        import backend.llm as llm_mod

        monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
        try:
            result = backend.invoke_llm(["msg"])
            assert result.content == "recovered"
            assert mock_llm.invoke.call_count == 2
        finally:
            set_llm(None)

    def test_raises_after_max_retries(self, monkeypatch):
        from backend.llm import set_llm

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("429 rate_limit")
        set_llm(mock_llm)
        import backend.llm as llm_mod

        monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
        try:
            try:
                backend.invoke_llm(["msg"], retries=2)
                raise AssertionError("expected exception")
            except Exception as e:
                assert "429" in str(e)
            assert mock_llm.invoke.call_count == 2
        finally:
            set_llm(None)


class TestAssemblerEstimatedTotals:
    """Assembler totals must agree with the gate: ``estimated`` items
    are unverified — never summed into ``verified_cost``."""

    def _state(self):
        return {
            "days": 2,
            "currency": "USD",
            "budget_total": 1000,
            "chosen_items": {
                "flights": [
                    {"description": "DXB flight", "cost": 300.0, "currency": "USD"}
                ],
                "hotels": [
                    {"name": "Seaside Stay", "cost": 200.0, "currency": "USD"}
                ],
                "activities": [],
                "transport": [
                    {
                        "mode": "taxi",
                        "description": "Road transfer",
                        "cost": 45.0,
                        "currency": "USD",
                        "estimated": True,
                        "assumptions": "haversine road estimate",
                    }
                ],
            },
        }

    def test_estimated_transport_excluded_from_verified(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state())
        totals = out["itinerary_json"]["totals"]
        # 300 + 200 verified; the 45 estimate must NOT be summed
        assert totals["verified_cost"] == 500.0
        assert totals["unverified_items"] == 1
        assert totals["budget_check_complete"] is False

    def test_estimate_kept_for_display_but_not_on_day_line(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state())
        itinerary = out["itinerary_json"]
        # payload keeps the estimate for the UI's "(est.)" chip…
        assert itinerary["transport"][0]["estimated"] is True
        assert itinerary["transport"][0]["cost"] == 45.0
        # …but the day-line shows it as unverified (cost None)
        day1 = itinerary["days"][0]
        transport_lines = [a for a in day1["activities"] if a["kind"] == "transport"]
        assert transport_lines and transport_lines[0]["cost"] is None


class TestAssemblerWeather:
    """U2: the forecast rides along on each matching day card."""

    def _state(self, weather):
        return {
            "days": 2,
            "currency": "USD",
            "budget_total": 1000,
            "chosen_items": {"flights": [], "hotels": [], "activities": [],
                             "transport": []},
            "weather_days": weather,
        }

    def _wx(self, day):
        return {"date": day, "icon": "☀️", "label": "Clear",
                "temp_max": 22.0, "temp_min": 12.0}

    def test_weather_attached_to_matching_day_cards(self):
        from backend.workers.assembler import assemble_itinerary

        w = [self._wx("2026-12-14"), self._wx("2026-12-15")]
        out = assemble_itinerary(self._state(w))
        itin = out["itinerary_json"]
        assert itin["days"][0]["weather"]["icon"] == "☀️"
        assert itin["days"][1]["weather"]["temp_max"] == 22.0
        assert itin["weather"] == w

    def test_missing_weather_leaves_cards_clean(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state([]))
        itin = out["itinerary_json"]
        assert "weather" not in itin["days"][0]
        assert itin["weather"] == []

    def test_short_weather_list_only_covers_first_days(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state([self._wx("2026-12-14")]))
        itin = out["itinerary_json"]
        assert "weather" in itin["days"][0]
        assert "weather" not in itin["days"][1]


class TestAssemblerBookingLinks:
    """U3: the finished itinerary carries one-click Google searches."""

    def _state(self, **over):
        base = {
            "origin": "DAC",
            "destination": "Tokyo",
            "days": 3,
            "currency": "USD",
            "budget_total": 1000,
            "chosen_items": {"flights": [], "hotels": [], "activities": [],
                             "transport": []},
        }
        base.update(over)
        return base

    def test_links_attached_to_itinerary(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state())
        links = out["itinerary_json"]["booking_links"]
        assert links["flights"] and "google.com" in links["flights"]
        assert links["hotels"] and "google.com" in links["hotels"]

    def test_missing_destination_yields_none_links(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state(destination=""))
        links = out["itinerary_json"]["booking_links"]
        assert links == {"flights": None, "hotels": None}


class TestAssemblerVisa:
    """U4: grounded entry rules ride along on the report."""

    def _state(self, visa_info):
        return {
            "origin": "DAC",
            "destination": "Tokyo",
            "days": 3,
            "currency": "USD",
            "budget_total": 1000,
            "chosen_items": {"flights": [], "hotels": [], "activities": [],
                             "transport": []},
            "visa_info": visa_info,
        }

    def test_visa_attached_when_present(self):
        from backend.workers.assembler import assemble_itinerary

        visa = {"found": True, "summary": "Visa required.",
                "sources": [{"title": "T", "url": "https://e.com"}]}
        out = assemble_itinerary(self._state(visa))
        assert out["itinerary_json"]["visa"] == visa

    def test_visa_none_stays_none(self):
        from backend.workers.assembler import assemble_itinerary

        out = assemble_itinerary(self._state(None))
        assert out["itinerary_json"]["visa"] is None


class TestAssemblerDayClamp:
    """U7 P1: a refinement that shrinks the trip must not crash the
    assembler with stale long-trip activities (day 7 on a 3-day plan)."""

    def _state(self, activities, days=3):
        return {
            "origin": "DAC",
            "destination": "CXB",
            "days": days,
            "currency": "USD",
            "budget_total": 1000,
            "chosen_items": {
                "flights": [],
                "hotels": [],
                "activities": activities,
                "transport": [],
            },
        }

    def test_activity_beyond_days_count_is_clamped(self):
        from backend.workers.assembler import assemble_itinerary

        state = self._state(
            [
                {"activity": "Day 1 walk", "day": 1, "cost": 5.0},
                {"activity": "Stale day 7 tour", "day": 7, "cost": 10.0},
            ],
            days=3,
        )
        out = assemble_itinerary(state)  # must not raise IndexError
        itin = out["itinerary_json"]
        day3 = itin["days"][2]
        names = [a["activity"] for a in day3["activities"]]
        assert "Stale day 7 tour" in names  # landed on the last day

    def test_all_activities_within_range_unchanged(self):
        from backend.workers.assembler import assemble_itinerary

        state = self._state(
            [
                {"activity": "A", "day": 1, "cost": 1.0},
                {"activity": "B", "day": 3, "cost": 2.0},
            ],
            days=3,
        )
        out = assemble_itinerary(state)
        itin = out["itinerary_json"]
        day1 = [a["activity"] for a in itin["days"][0]["activities"]]
        day3 = [a["activity"] for a in itin["days"][2]["activities"]]
        assert "A" in day1 and "B" in day3
