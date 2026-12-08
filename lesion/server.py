"""Local web server: one engine, one job at a time, events fanned out over a WebSocket."""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Optional, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engine import Engine

STATIC = Path(__file__).parent / "static"

MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
]


class Lab:
    def __init__(self, engine: Engine, model_id: str):
        self.engine = engine
        self.models = MODELS if model_id in MODELS else [model_id] + MODELS
        self.initial_model = model_id
        self.clients: Set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.job: Optional[threading.Thread] = None
        self.job_kind = ""
        self.ready = False
        self.status = "Starting…"
        self.last_sweep: Optional[dict] = None
        self._gate = threading.Lock()

    # events from worker threads -> every connected browser
    def emit(self, msg: dict) -> None:
        if msg.get("t") in ("status", "error"):
            self.status = msg["msg"]
        if msg.get("t") == "error":
            print(f"[lesion] {msg['msg']}", flush=True)
        if msg.get("t") == "sweep":
            self.last_sweep = msg
        if self.loop is None:
            return
        data = json.dumps(msg)
        for ws in list(self.clients):
            asyncio.run_coroutine_threadsafe(self._send(ws, data), self.loop)

    async def _send(self, ws: WebSocket, data: str) -> None:
        try:
            await ws.send_text(data)
        except Exception:
            self.clients.discard(ws)

    def hello(self) -> dict:
        state = self.engine.snapshot() if self.ready else {}
        return {"t": "hello", "ready": self.ready, "status": self.status, "models": self.models,
                "busy": self.job_kind if self.job and self.job.is_alive() else "",
                "sweep": self.last_sweep if self.ready else None, **state}

    def start(self, kind: str, fn: Callable[[], None]) -> None:
        """Run `fn` on the worker thread, cancelling whatever is running."""
        def work():
            with self._gate:
                try:
                    fn()
                except Exception as exc:  # surfaced in the UI rather than killing the server
                    self.emit({"t": "error", "msg": f"{type(exc).__name__}: {exc}"})
                finally:
                    self.emit({"t": "idle"})

        self.engine.stop.set()
        self.job_kind = kind
        self.job = threading.Thread(target=work, daemon=True)
        self.job.start()

    def load(self, model_id: str) -> None:
        def fn():
            self.ready = False
            self.last_sweep = None
            self.engine.load(model_id, self.emit)
            self.ready = True
            self.emit(self.hello())
        self.start("load", fn)

    def handle(self, msg: dict) -> None:
        op, eng = msg.get("op"), self.engine
        if op == "load":
            if msg.get("model") in self.models:
                self.load(msg["model"])
            return
        if not self.ready:
            return
        if op == "run":
            prompt = str(msg.get("prompt", "")).strip()[:2000]
            if prompt:
                tokens = max(8, min(400, int(msg.get("max_tokens", 120))))
                temp = max(0.0, min(1.5, float(msg.get("temperature", 0.6))))
                self.start("run", lambda: eng.run(prompt, self.emit, tokens, temp))
        elif op == "sweep":
            prompt = str(msg.get("prompt", "")).strip()[:2000]
            if prompt:
                self.start("sweep", lambda: eng.sweep(prompt, self.emit))
        elif op == "stop":
            eng.stop.set()
        elif op == "cut":
            eng.set_cut(int(msg["layer"]), bool(msg.get("attn")), bool(msg.get("mlp")))
            self.emit({"t": "state", **eng.snapshot()})
        elif op == "cuts":
            eng.set_cuts(msg.get("cuts", []))
            self.emit({"t": "state", **eng.snapshot()})
        elif op == "steer":
            toward, away = str(msg.get("toward", ""))[:2000], str(msg.get("away", ""))[:2000]
            strength = float(msg.get("strength", 0.0))
            if (toward, away) == (eng.steer.toward, eng.steer.away):
                eng.set_steer(toward, away, strength)          # strength only: safe mid-run
                self.emit({"t": "state", **eng.snapshot()})
            else:
                def fn():
                    eng.set_steer(toward, away, strength)
                    self.emit({"t": "state", **eng.snapshot()})
                self.start("steer", fn)


def build_app(lab: Lab, open_url: Optional[str] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        lab.loop = asyncio.get_running_loop()
        lab.load(lab.initial_model)
        if open_url:
            threading.Timer(1.0, webbrowser.open, args=(open_url,)).start()
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        return lab.hello()

    @app.websocket("/ws")
    async def socket(ws: WebSocket):
        await ws.accept()
        lab.clients.add(ws)
        try:
            await ws.send_text(json.dumps(lab.hello()))
            while True:
                try:
                    lab.handle(json.loads(await ws.receive_text()))
                except (ValueError, KeyError, TypeError):
                    continue
        except WebSocketDisconnect:
            pass
        finally:
            lab.clients.discard(ws)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="lesion", description="Lesion Lab: switch off parts of a small LLM and measure the damage.")
    ap.add_argument("--model", default=MODELS[0], help="Hugging Face model id or local path")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--port", type=int, default=8642)
    ap.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()

    lab = Lab(Engine(args.device), args.model)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Lesion Lab → {url}")
    uvicorn.run(build_app(lab, None if args.no_open else url), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
