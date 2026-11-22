"""Event plumbing (steps 2.1–2.2): workers → async queue → WS push.

Workers already emit through the plain ``emit(event_type, detail)``
callback they received since step 1.7. ``EventBridge`` adapts that
callback — which runs on worker threads inside ``asyncio.to_thread`` —
onto an asyncio queue via ``call_soon_threadsafe``, so the WebSocket
handler can await events in order and push them to the client.

Event types pushed to the client (the WS protocol):
``agent_start``, ``agent_thought``, ``agent_error``, ``agent_retry``,
``budget_update``, ``status`` (all with ``detail``), then ``message``
chunks of the short chat debrief, then ``done`` (carrying both the
debrief in ``answer`` and the full markdown report in ``report``),
or ``error`` on failure.
"""

from __future__ import annotations

import asyncio
import traceback
import uuid
from typing import Any, AsyncIterator

from langchain_core.messages import HumanMessage

from backend.graph import _render_answer, _render_debrief, build_graph, checkpointer
from tools.common import redact, truncate

_CHUNK_CHARS = 60
_CHUNK_DELAY_S = 0.015   # ~4k chars/s — typing-effect friendly
_POLL_TIMEOUT_S = 0.05


class EventBridge:
    """Thread-safe adapter: ``emit()`` from worker threads → asyncio queue."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def emit(self, event_type: str, detail: str) -> None:
        """Callback handed to ``build_graph(emit=...)``. Thread-safe."""
        event = {"type": str(event_type), "detail": str(detail)}
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, event)
        except RuntimeError:
            pass  # event loop already closed — nothing left to push to

    async def get(self) -> dict[str, Any]:
        return await self._queue.get()

    def empty(self) -> bool:
        return self._queue.empty()

    def get_nowait(self) -> dict[str, Any]:
        return self._queue.get_nowait()


async def stream_trip(
    message: str,
    thread_id: str | None = None,
    followup: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    """Run one trip on a worker thread and yield WS events in order.

    Sequence: live agent/budget/status events (as they happen) →
    ``message`` chunks of the short chat debrief → ``done`` (debrief in
    ``answer``, full report in ``report``). Any failure yields ``error``
    instead of ``done``. ``followup=True`` (step U5) resumes the thread
    through the checkpointer and patches the existing plan.
    """
    thread_id = thread_id or f"user_{uuid.uuid4().hex}"
    bridge = EventBridge()
    # Fresh graph per run so its emit closes over this bridge.
    graph = build_graph(emit=bridge.emit, checkpointer=checkpointer)

    state: dict[str, Any] = {
        "messages": [HumanMessage(content=message)],
        "user_query": message,
        "llm_calls": 0,
    }
    if followup:
        state["followup"] = True
    config = {"configurable": {"thread_id": thread_id}}

    task = asyncio.create_task(asyncio.to_thread(graph.invoke, state, config))

    try:
        # Pump live events while the graph runs on its worker thread.
        while not task.done():
            try:
                yield await asyncio.wait_for(bridge.get(), timeout=_POLL_TIMEOUT_S)
            except asyncio.TimeoutError:
                continue
        # Drain anything emitted right at the end.
        while not bridge.empty():
            yield bridge.get_nowait()

        try:
            result = task.result()
        except Exception as exc:
            traceback.print_exc()  # full detail stays server-side
            yield {"type": "error", "detail": truncate(redact(exc), 300)}
            return

        # Short conversational debrief as streamed chunks (what the chat
        # types out) — the full report goes to `done.report` and is shown
        # on the left surface / /trip page, never echoed in the bubble.
        report = _render_answer(result) or ""
        debrief = _render_debrief(result) or report
        if not debrief:
            yield {"type": "message", "content": "", "final": True}
        for start in range(0, len(debrief), _CHUNK_CHARS):
            chunk = debrief[start : start + _CHUNK_CHARS]
            yield {
                "type": "message",
                "content": chunk,
                "final": start + _CHUNK_CHARS >= len(debrief),
            }
            await asyncio.sleep(_CHUNK_DELAY_S)

        yield {
            "type": "done",
            "thread_id": thread_id,
            "answer": debrief,
            "report": report,
            "llm_calls": result.get("llm_calls", 0),
            "phase": result.get("phase"),
            "itinerary_json": result.get("itinerary_json"),
        }
    finally:
        if not task.done():
            task.cancel()  # client disconnected mid-run; thread finishes detached
