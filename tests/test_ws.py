"""Tests for the WebSocket trip planner (step 4.6).

Covers: handshake/accept, protocol validation (bad JSON, wrong type,
non-dict, empty/overlong message), the full event sequence with mocked
workers (live events → message chunks → done), auto vs explicit thread
ids, TRIP_STORE persistence, graph failure → error event, and multiple
starts on one socket.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import backend.events as events_mod
from app import MAX_WS_MESSAGE_CHARS, TRIP_STORE, app as fastapi_app


@pytest.fixture
def client():
    with TestClient(fastapi_app) as c:
        yield c


def _fake_result() -> dict:
    return {
        "itinerary_json": {
            "trip": {
                "origin": "DAC",
                "destination": "CXB",
                "days": 3,
                "budget_total": 500,
                "currency": "USD",
                "interests": ["food"],
            },
            "flights": [
                {"description": "DAC → CXB", "cost": 100.0, "currency": "USD"}
            ],
            "hotels": [{"name": "Stay", "cost": 20.0, "currency": "USD"}],
            "transport": [],
            "days": [
                {
                    "day": 1,
                    "summary": "Arrive",
                    "activities": [
                        {
                            "time": "10:00",
                            "activity": "Walk",
                            "cost": 5.0,
                            "currency": "USD",
                            "kind": "activity",
                        }
                    ],
                }
            ],
            "totals": {
                "verified_cost": 125.0,
                "budget_total": 500,
                "unverified_items": 0,
                "remaining_verified": 375.0,
                "within_budget": True,
                "currency": "USD",
            },
        },
        "phase": "done",
        "llm_calls": 7,
    }


class _FakeGraph:
    """Emits the live events a real run would, then returns a result."""

    def __init__(self, emit):
        self._emit = emit or (lambda t, d: None)

    def invoke(self, state, config=None):
        self._emit("agent_start", "Planner Manager is understanding your request…")
        self._emit("agent_thought", "Parsed trip: DAC → CXB, 3 day(s)")
        self._emit("budget_update", "✅ hotels approved — within budget")
        self._emit("status", "All workers done — assembling your itinerary…")
        return _fake_result()


@pytest.fixture
def fake_graph(monkeypatch):
    """Swap the real graph for one with mocked workers."""

    def _build(emit=None, checkpointer=None, worker_fns=None):
        return _FakeGraph(emit)

    monkeypatch.setattr(events_mod, "build_graph", _build)
    return _build


def _drain(ws) -> list[dict]:
    """Collect events until a terminal done/error."""
    events = []
    while True:
        ev = ws.receive_json()
        events.append(ev)
        if ev["type"] in ("done", "error"):
            return events


class TestHandshakeAndValidation:
    def test_connect_is_accepted(self, client):
        with client.websocket_connect("/ws/trip"):
            pass  # reaching here = server accepted the handshake

    def test_rejects_non_start_type(self, client):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json({"type": "ping"})
            msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "start" in msg["detail"]

    def test_rejects_non_dict_payload(self, client):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json(["start", "trip"])
            msg = ws.receive_json()
        assert msg["type"] == "error"

    def test_rejects_invalid_json(self, client):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_text("not-json{")
            msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "Invalid JSON" in msg["detail"]

    def test_rejects_empty_message(self, client):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json({"type": "start", "message": "   "})
            msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "empty" in msg["detail"].lower()

    def test_rejects_overlong_message(self, client):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json(
                {"type": "start", "message": "x" * (MAX_WS_MESSAGE_CHARS + 1)}
            )
            msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "too long" in msg["detail"].lower()

    def test_validation_errors_do_not_close_socket(self, client, fake_graph):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "error"
            # socket still alive → a valid start now runs normally
            ws.send_json({"type": "start", "message": "3 days Dhaka to Cox's Bazar"})
            events = _drain(ws)
        assert events[-1]["type"] == "done"


class TestEventSequence:
    def test_live_events_then_chunks_then_done(self, client, fake_graph):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json(
                {"type": "start", "message": "3 days Dhaka to Cox's Bazar"}
            )
            events = _drain(ws)

        types = [e["type"] for e in events]

        # live agent events arrive first, in emission order
        assert types[0] == "agent_start"
        for live in ("agent_thought", "budget_update", "status"):
            assert live in types
        assert types.index("agent_start") < types.index("agent_thought")
        assert types.index("agent_thought") < types.index("status")

        # exactly one terminal event, last; message chunks before it
        assert types[-1] == "done"
        assert types.count("done") == 1
        first_msg = types.index("message")
        assert all(t == "message" for t in types[first_msg:-1])

        # chunks concatenate to the answer; final flag on last chunk only
        chunks = [e for e in events if e["type"] == "message"]
        assert chunks
        assert chunks[-1]["final"] is True
        assert all(not c["final"] for c in chunks[:-1])

        done = events[-1]
        assert done["answer"] == "".join(c["content"] for c in chunks)
        assert done["report"]
        assert done["llm_calls"] == 7
        assert done["phase"] == "done"
        assert done["itinerary_json"]["trip"]["destination"] == "CXB"
        assert done["thread_id"].startswith("user_")  # auto-generated

    def test_explicit_thread_id_saved_to_trip_store(self, client, fake_graph):
        try:
            with client.websocket_connect("/ws/trip") as ws:
                ws.send_json(
                    {
                        "type": "start",
                        "message": "3 days Dhaka to Cox's Bazar",
                        "thread_id": "ws_test_46",
                    }
                )
                events = _drain(ws)

            done = events[-1]
            assert done["type"] == "done"
            assert done["thread_id"] == "ws_test_46"

            stored = TRIP_STORE.get("ws_test_46")
            assert stored is not None, "done event must persist the trip"
            assert stored["itinerary"]["trip"]["destination"] == "CXB"
            assert stored["answer"] == done["report"]
            assert stored["llm_calls"] == 7
            assert stored["saved_at"]
        finally:
            TRIP_STORE.pop("ws_test_46", None)

    def test_multiple_starts_on_one_socket(self, client, fake_graph):
        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json({"type": "start", "message": "first trip"})
            first = _drain(ws)
            ws.send_json({"type": "start", "message": "second trip"})
            second = _drain(ws)

        assert first[-1]["type"] == "done"
        assert second[-1]["type"] == "done"
        assert first[-1]["thread_id"] != second[-1]["thread_id"]


class TestGraphFailure:
    def test_graph_exception_yields_error_not_done(self, client, monkeypatch):
        class _Boom:
            def invoke(self, state, config=None):
                raise RuntimeError("worker exploded")

        monkeypatch.setattr(
            events_mod, "build_graph", lambda **kwargs: _Boom()
        )

        with client.websocket_connect("/ws/trip") as ws:
            ws.send_json({"type": "start", "message": "anything"})
            events = _drain(ws)

        assert events[-1]["type"] == "error"
        assert "worker exploded" in events[-1]["detail"]
        assert not any(e["type"] == "done" for e in events)
