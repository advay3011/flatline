"""Flatline Step 3: the collector. Monitors POST here, it saves to SQLite and streams live.

Start it:  flatline collector --port 8765 --db runs/flatline.db
"""

import asyncio
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .db import DB


def create_app(db_path="runs/flatline.db"):
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    db = DB(db_path)
    app = FastAPI(title="Flatline collector")
    app.state.db = db
    clients = set()

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/records")
    async def records(batch: list[dict]):
        n = db.insert(batch)
        dead = []
        for ws in clients:  # push the same batch to every open dashboard
            try:
                await ws.send_json(batch)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)
        return {"saved": n}

    @app.get("/runs")
    def runs():
        return db.runs()

    @app.get("/runs/{run}")
    def run_summary(run: str):
        return db.counts(run)

    @app.get("/runs/{run}/steps")
    def steps(run: str, since_step: int = 0):
        return db.steps(run, since_step)

    @app.get("/runs/{run}/gpu")
    def gpu(run: str, since_t: float = 0.0):
        return db.gpu_stats(run, since_t)

    @app.websocket("/live")
    async def live(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        try:
            while True:
                await asyncio.sleep(3600)  # stay open; data is pushed from /records
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            clients.discard(ws)

    return app
