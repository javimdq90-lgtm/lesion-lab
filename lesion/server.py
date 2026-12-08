"""Web server: one shared model, a job queue, and events over a WebSocket.

Local mode (default): every browser tab shares one surgery state, any model in the
menu can be loaded, and the server listens on 127.0.0.1 only.

Public mode (`--public`): every visitor gets their own surgery state, jobs from
all visitors wait in one queue for the single model, the model is fixed, and
request sizes are capped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import webbrowser
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Tuple

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engine import Engine, Session

STATIC = Path(__file__).parent / "static"

MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
]

PUBLIC_MAX_VISITORS = 40
PUBLIC_MAX_TOKENS = 100
PUBLIC_MAX_PROMPT = 400


class Visitor:
    def __init__(self, ws: Optional[WebSocket], session: Session):
        self.ws = ws
        self.session = session
        self.sweep: Optional[dict] = None


Job = Tuple[Visitor, str, Callable[[], None]]


class Lab:
    def __init__(self, engine: Engine, model_id: str, public: bool = False):
        self.engine = engine
        self.public = public
        self.models = [model_id] if public else (MODELS if model_id in MODELS else [model_id] + MODELS)
        self.initial_model = model_id
        self.max_tokens = PUBLIC_MAX_TOKENS if public else 400
        self.max_prompt = PUBLIC_MAX_PROMPT if public else 2000

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.visitors: Dict[WebSocket, Visitor] = {}
        self.shared = Visitor(None, engine.s)          # local mode: everyone edits this one
        self.ready = False
        self.status = "Starting…"

        self.queue: Deque[Job] = deque()
        self.running: Optional[Job] = None
        self.cond = threading.Condition()
        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------ messaging

    def _post(self, ws: WebSocket, msg: dict) -> None:
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self._send(ws, json.dumps(msg)), self.loop)

    async def _send(self, ws: WebSocket, data: str) -> None:
        try:
            await ws.send_text(data)
        except Exception:
            self.drop(ws)

    def emit(self, who: Visitor, msg: dict) -> None:
        """To one visitor in public mode; to every tab in local mode."""
        kind = msg.get("t")
        if kind == "sweep":
            who.sweep = msg
        if kind == "error":
            print(f"[lesion] {msg['msg']}", flush=True)
        for ws in ([who.ws] if self.public and who.ws else list(self.visitors)):
            self._post(ws, msg)

    def broadcast(self, msg: dict) -> None:
        if msg.get("t") in ("status", "error"):
            self.status = msg["msg"]
        for ws in list(self.visitors):
            self._post(ws, msg)

    def hello(self, who: Visitor) -> dict:
        state = self.engine.snapshot(who.session) if self.ready else {}
        return {"t": "hello", "ready": self.ready, "status": self.status, "models": self.models,
                "public": self.public, "max_tokens": self.max_tokens, "busy": self._busy(who),
                "sweep": who.sweep if self.ready else None, **state}

    # ---------------------------------------------------------------- queue

    def _busy(self, who: Visitor) -> str:
        with self.cond:
            if self.running and self.running[0] is who:
                return self.running[1]
            return next((kind for v, kind, _ in self.queue if v is who), "")

    def _announce_positions(self) -> None:
        """Tell everyone still waiting how many jobs are ahead of theirs. Call with the lock held."""
        ahead = 1 if self.running else 0
        for v, _kind, _fn in self.queue:
            if v.ws:
                self._post(v.ws, {"t": "queue", "ahead": ahead})
            ahead += 1

    def submit(self, who: Visitor, kind: str, fn: Callable[[], None]) -> None:
        """Queue a job. A visitor has at most one: a new one replaces their old one."""
        with self.cond:
            self.queue = deque(j for j in self.queue if j[0] is not who)
            if self.running and self.running[0] is who:
                who.session.stop.set()
            self.queue.append((who, kind, fn))
            self._announce_positions()
            self.cond.notify()

    def cancel(self, who: Visitor) -> None:
        with self.cond:
            was_queued = any(j[0] is who for j in self.queue)
            self.queue = deque(j for j in self.queue if j[0] is not who)
            who.session.stop.set()
            if was_queued:
                self._announce_positions()
        if was_queued:
            self.emit(who, {"t": "idle"})

    def _worker(self) -> None:
        while True:
            with self.cond:
                while not self.queue:
                    self.cond.wait()
                job = self.queue.popleft()
                self.running = job
                self._announce_positions()
            who, _kind, fn = job
            try:
                fn()
            except Exception as exc:        # shown in the UI rather than killing the worker
                msg = {"t": "error", "msg": f"{type(exc).__name__}: {exc}"}
                self.broadcast(msg) if who is self.shared and not self.ready else self.emit(who, msg)
            finally:
                with self.cond:
                    self.running = None
                self.emit(who, {"t": "idle"})

    # ------------------------------------------------------------- requests

    def load(self, model_id: str) -> None:
        def fn():
            self.ready = False
            self.engine.load(model_id, self.broadcast)
            self.shared = Visitor(None, self.engine.s)
            for v in self.visitors.values():
                v.sweep = None
                if not self.public:
                    v.session = self.shared.session
            self.ready = True
            for ws, v in list(self.visitors.items()):
                self._post(ws, self.hello(v))
        self.submit(self.shared, "load", fn)

    def join(self, ws: WebSocket) -> Optional[Visitor]:
        if self.public and len(self.visitors) >= PUBLIC_MAX_VISITORS:
            return None
        if self.public:
            who = Visitor(ws, Session())
        else:
            who = Visitor(ws, self.shared.session)
            who.sweep = self.shared.sweep
        self.visitors[ws] = who
        return who

    def drop(self, ws: WebSocket) -> None:
        who = self.visitors.pop(ws, None)
        if who and self.public:
            self.cancel(who)

    def handle(self, who: Visitor, msg: dict) -> None:
        op, eng, s = msg.get("op"), self.engine, who.session
        target = who if self.public else self.shared
        say = lambda m: self.emit(who, m)
        state = lambda: say({"t": "state", **eng.snapshot(s)})

        if op == "load":
            if not self.public and msg.get("model") in self.models:
                self.load(msg["model"])
            return
        if not self.ready:
            return
        if op == "run":
            prompt = str(msg.get("prompt", "")).strip()[: self.max_prompt]
            if prompt:
                tokens = max(8, min(self.max_tokens, int(msg.get("max_tokens", 120))))
                temp = max(0.0, min(1.5, float(msg.get("temperature", 0.6))))
                self.submit(target, "run", lambda: eng.run(prompt, say, tokens, temp, session=s))
        elif op == "sweep":
            prompt = str(msg.get("prompt", "")).strip()[: self.max_prompt]
            if prompt:
                def fn():
                    eng.sweep(prompt, say, session=s)
                    self.shared.sweep = who.sweep if not self.public else None
                self.submit(target, "sweep", fn)
        elif op == "stop":
            self.cancel(target)
        elif op == "cut":
            eng.set_cut(int(msg["layer"]), bool(msg.get("attn")), bool(msg.get("mlp")), session=s)
            state()
        elif op == "cuts":
            eng.set_cuts(list(msg.get("cuts", []))[:256], session=s)
            state()
        elif op == "steer":
            toward, away = str(msg.get("toward", ""))[:2000], str(msg.get("away", ""))[:2000]
            strength = float(msg.get("strength", 0.0))
            if eng.same_examples(s, toward, away):
                eng.set_steer(toward, away, strength, session=s)        # strength only: safe mid-run
                state()
            else:
                def fn():
                    eng.set_steer(toward, away, strength, session=s)
                    state()
                self.submit(target, "steer", fn)


def build_app(lab: Lab, open_url: Optional[str] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        lab.loop = asyncio.get_running_loop()
        lab.load(lab.initial_model)
        if open_url:
            threading.Timer(1.0, webbrowser.open, args=(open_url,)).start()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        return {"ready": lab.ready, "status": lab.status, "public": lab.public,
                "visitors": len(lab.visitors), "queued": len(lab.queue)}

    @app.websocket("/ws")
    async def socket(ws: WebSocket):
        await ws.accept()
        who = lab.join(ws)
        if who is None:
            await ws.send_text(json.dumps({"t": "error", "msg": "The demo is full right now. Please try again in a few minutes."}))
            await ws.close()
            return
        try:
            await ws.send_text(json.dumps(lab.hello(who)))
            while True:
                raw = await ws.receive_text()
                if len(raw) > 20_000:
                    continue
                try:
                    lab.handle(lab.visitors.get(ws, who), json.loads(raw))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
        except WebSocketDisconnect:
            pass
        finally:
            lab.drop(ws)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="lesion", description="Lesion Lab: switch off parts of a small LLM and measure the damage.")
    ap.add_argument("--model", default=MODELS[0], help="Hugging Face model id or local path")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--port", type=int, default=8642)
    ap.add_argument("--host", default=None, help="address to listen on (default 127.0.0.1, or 0.0.0.0 with --public)")
    ap.add_argument("--public", action="store_true",
                    help="hosted demo: per-visitor state, shared job queue, fixed model, capped requests")
    ap.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()

    host = args.host or ("0.0.0.0" if args.public else "127.0.0.1")
    lab = Lab(Engine(args.device), args.model, public=args.public)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Lesion Lab → {url}" + ("  (public mode)" if args.public else ""), flush=True)
    uvicorn.run(build_app(lab, None if (args.no_open or args.public) else url),
                host=host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
