"""FastAPI surface: static page, task list, health, one websocket for runs.

One generation at a time (the model card's rule and a hard requirement for a
single-GPU container). A run happens on a worker thread; events are bridged to
the socket through a queue so the page sees tokens as they are produced.
"""
from __future__ import annotations

import asyncio
import os
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .engine import env_mode, build_engine
from .game import run_task
from .tasks import TASKS, TASKS_BY_ID

STATE: dict = {"engine": None, "error": None, "boot": None}
LOCK = asyncio.Lock()
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    mode = env_mode()
    model_dir = os.environ.get("SLAYER_MODEL_DIR", "vendor/slayer")
    try:
        STATE["engine"] = await asyncio.to_thread(build_engine, mode, model_dir)
        STATE["boot"] = f"loaded {mode} from {model_dir}"
    except Exception as exc:  # the page still needs to load and explain itself
        STATE["error"] = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title="Slayer Tool World", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/tasks")
async def tasks() -> list[dict]:
    return [
        {"id": t.id, "title": t.title, "goal": t.goal, "tools": t.tools,
         "needs_tool": t.needs_tool, "why": t.why}
        for t in TASKS
    ]


@app.get("/api/health")
async def health() -> JSONResponse:
    engine = STATE["engine"]
    return JSONResponse({
        "mode": engine.mode if engine else None,
        "label": engine.label if engine else None,
        "device": engine.device if engine else None,
        "dtype": engine.dtype if engine else None,
        "params": engine.params if engine else None,
        "tasks": len(TASKS),
        "error": STATE["error"],
    })


def _totals(rows: list[dict]) -> dict:
    return {
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(rows),
        "decision_ok": sum(1 for r in rows if r["decision_ok"]),
        "guards": sum(len(r["guards"]) for r in rows),
        "calls": sum(r["calls"] for r in rows),
    }


async def _stream(ws: WebSocket, task) -> dict | None:
    engine = STATE["engine"]
    out: queue.Queue = queue.Queue()
    cancel = threading.Event()

    def work() -> None:
        try:
            row = run_task(task, engine.factory(task), engine.chat, out.put, cancel)
            out.put({"type": "__row", "row": row})
        except Exception as exc:  # report, never kill the socket silently
            out.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            out.put(None)

    threading.Thread(target=work, daemon=True).start()
    row = None
    while True:
        event = await asyncio.to_thread(out.get)
        if event is None:
            break
        if event.get("type") == "__row":
            row = event["row"]
            continue
        try:
            await ws.send_json(event)
        except Exception:
            cancel.set()
            break
    return row


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") != "run":
                continue
            if STATE["engine"] is None:
                await ws.send_json({"type": "error", "message": STATE["error"] or "model not loaded"})
                continue
            target = msg.get("task", "all")
            ids = [t.id for t in TASKS] if target == "all" else [target]
            rows: list[dict] = []
            for task_id in ids:
                task = TASKS_BY_ID.get(task_id)
                if task is None:
                    await ws.send_json({"type": "error", "message": f"unknown task {task_id!r}"})
                    continue
                async with LOCK:
                    row = await _stream(ws, task)
                if row is None:
                    continue
                rows.append(row)
                await ws.send_json(row)
                await ws.send_json({"type": "score", "rows": rows, "totals": _totals(rows)})
            await ws.send_json({"type": "done", "totals": _totals(rows)})
    except WebSocketDisconnect:
        return
