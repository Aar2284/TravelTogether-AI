"""FastAPI app — REST endpoints + streaming WebSocket trip planner.

WS protocol (/ws/trip):
  client → server:
    {"type": "start", "message": str, "thread_id": str | null}
  server → client events:
    agent_start | agent_thought | agent_error | agent_retry |
    budget_update | status          → {"type": ..., "detail": str}
    message (chunks)                → {"type": "message", "content": str, "final": bool}
    done                            → {"type": "done", "thread_id": ..., "answer": <debrief>,
                                       "report": <full markdown>, "llm_calls": N, "phase": ...,
                                       "itinerary_json": ...}
    error                           → {"type": "error", "detail": str}
"""

from pathlib import Path
from datetime import datetime
import traceback
import uvicorn

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend import run_travel_agent
from backend.events import stream_trip
from tools.common import redact, truncate

BASE_DIR = Path(__file__).resolve().parent

MAX_WS_MESSAGE_CHARS = 4000

# Finished trips by thread id — powers the shareable /trip/{thread_id}
# report page (step 3.7). In-memory: survives restarts only as long as
# the process does (checkpointer has the full state either way).
TRIP_STORE: dict[str, dict] = {}

app = FastAPI(
    title="TripMate AI",
    description="LangGraph Multi-Agent Travel Planner with FastAPI Frontend",
    version="1.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)


@app.middleware("http")
async def static_no_cache(request: Request, call_next):
    """Never let the browser pair fresh HTML with a stale stylesheet
    (that mismatch broke the chat layout once — UX rework 3B.3b)."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/chat", response_class=HTMLResponse)
async def chat(request: Request, thread_id: str | None = None):
    """Chat page (step 2.3). Full UI lands in Phase 3.2; ``thread_id`` is
    accepted here so the landing → ``/chat?thread_id=...`` redirect works."""
    return templates.TemplateResponse(
        request=request,
        name="chat.html",
        context={"thread_id": thread_id or ""},
    )


@app.get("/trip/{thread_id}", response_class=HTMLResponse)
async def trip_report(request: Request, thread_id: str):
    """Read-only shareable trip report (step 3.7)."""
    trip = TRIP_STORE.get(thread_id)
    if not trip or not trip.get("itinerary"):
        return HTMLResponse(
            status_code=404,
            content=(
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<title>Trip not found — TripMate AI</title>"
                "<link rel='stylesheet' href='/static/style.css'></head>"
                "<body class='trip-page'><div class='trip-missing'>"
                "<h1>Trip not found</h1>"
                "<p>This trip link isn't available — the planning server "
                "may have restarted, or the link is wrong.</p>"
                "<p><a href='/'>← Back to TripMate AI</a></p>"
                "</div></body></html>"
            ),
        )
    return templates.TemplateResponse(
        request=request,
        name="trip.html",
        context={
            "thread_id": thread_id,
            "itinerary": trip["itinerary"],
            "answer": trip.get("answer") or "",
            "llm_calls": trip.get("llm_calls", 0),
            "saved_at": trip.get("saved_at") or "",
        },
    )


@app.post("/api/travel")
def travel_planner(request_data: TravelRequest):
    """Sync ``def`` on purpose: the LangGraph run is blocking, so
    FastAPI executes it on its threadpool instead of stalling the
    event loop (U7 P1)."""
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        result = run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id,
        )

        if result.get("itinerary_json"):
            TRIP_STORE[result["thread_id"]] = {
                "itinerary": result["itinerary_json"],
                "answer": result.get("answer") or "",
                "llm_calls": result.get("llm_calls", 0),
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }

        return JSONResponse(
            content={
                "success": True,
                "thread_id": result["thread_id"],
                "answer": result["answer"],
                "flight_results": result["flight_results"],
                "hotel_results": result["hotel_results"],
                "itinerary": result["itinerary"],
                "llm_calls": result["llm_calls"],
            }
        )

    except Exception as e:
        print("ERROR:", e)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                # full traceback stays server-side; client gets a
                # redacted, bounded message (U7 P1)
                "error": truncate(redact(e), 300),
            },
        )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AI Travel Planner API is running",
        "ws": "/ws/trip",
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


@app.websocket("/ws/trip")
async def ws_trip(websocket: WebSocket):
    await websocket.accept()
    while True:
        try:
            data = await websocket.receive_json()
        except WebSocketDisconnect:
            return
        except Exception:
            await websocket.send_json(
                {"type": "error", "detail": "Invalid JSON. Send {\"type\": \"start\", \"message\": ...}."}
            )
            continue

        if not isinstance(data, dict) or data.get("type") not in (
            "start",
            "followup",
        ):
            await websocket.send_json(
                {"type": "error", "detail": "Expected {\"type\": \"start\", \"message\": ..., \"thread_id\": ...}."}
            )
            continue

        message = str(data.get("message") or "").strip()
        if not message:
            await websocket.send_json(
                {"type": "error", "detail": "Message cannot be empty."}
            )
            continue
        if len(message) > MAX_WS_MESSAGE_CHARS:
            await websocket.send_json(
                {"type": "error", "detail": f"Message too long (max {MAX_WS_MESSAGE_CHARS} characters)."}
            )
            continue

        thread_id = data.get("thread_id")
        thread_id = str(thread_id) if thread_id else None
        is_followup = data.get("type") == "followup"
        if is_followup and not thread_id:
            await websocket.send_json(
                {"type": "error", "detail": "A follow-up needs an existing thread_id."}
            )
            continue

        try:
            async for event in stream_trip(
                message, thread_id=thread_id, followup=is_followup
            ):
                if event.get("type") == "done" and event.get("thread_id"):
                    TRIP_STORE[str(event["thread_id"])] = {
                        "itinerary": event.get("itinerary_json"),
                        # full markdown report for /trip (the chat bubble
                        # keeps only the short debrief from event["answer"])
                        "answer": event.get("report") or event.get("answer") or "",
                        "llm_calls": event.get("llm_calls", 0),
                        "saved_at": datetime.now().isoformat(timespec="seconds"),
                    }
                await websocket.send_json(event)
        except WebSocketDisconnect:
            raise
        except Exception as exc:
            traceback.print_exc()
            try:
                await websocket.send_json(
                    {"type": "error", "detail": truncate(redact(exc), 300)}
                )
            except Exception:
                pass  # socket already gone


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
